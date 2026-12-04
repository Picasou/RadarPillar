from __future__ import annotations

import argparse
import copy
from collections import deque
from pathlib import Path

from .schemas import Cfg, VDS, FRAME, Trk, PTs
from .utils.common import (load_data_cfg, c_points_overlay, wrap180)
from .utils.rw_struct import struct_write, Raw_TrkHead, Raw_Trk
from . import loader
from . import detector
from . import matcher
from . import updater
from . import manager
from . import evaluator
from . import visualizer
from .frame_logger import FrameLogger


def _trk_head(frame_cnt: int, num: int):
    """帧头构造: Raw_TrkHead.frame_cnt 契约 uint16, 超限钳位防静默回绕; 返回 (head, 是否钳位)"""
    clamped = False
    if frame_cnt > 0xFFFF:
        frame_cnt, clamped = 0xFFFF, True
    h = Raw_TrkHead()
    h.version, h.frame_cnt, h.trk_num, h.reserved = 1, frame_cnt, num, 0
    return h, clamped


class Tracker:
    """
    全链路编排
    """
    def __init__(self, cfg_path: str) -> None:
        # 参数初始化
        self.cfg = Cfg.get_cfg(cfg_path)
        self.cfg.isvalid()
        self.mode = self.cfg.RUN.mode   # 0=display 1=just_model 2=full
        self.do_save = (self.cfg.RUN.save == 1)
        self.save_det = (self.cfg.RUN.save_det == 1)
        if self.save_det and self.mode == 0:
            print('[tracker] warning: RUN.save_det=1 但 mode=0 无检测推理, 不落 0300/0301')
        self.eval_mode = self.cfg.EVALUATE.type   # 0=off 1=online 2=offline
        if self.eval_mode and self.cfg.RUN.mode != 2:
            print('[tracker] warning: EVALUATE.type=%d 仅在 RUN.mode=2 下生效, 本次评估关闭'% self.eval_mode)
        self.is_visualize = (self.cfg.VISUAL.enable == 1)
        self.trks: list[Trk] = []
        self.accum_frames = self.cfg.RUN.accum_frames
        # 在线滚动窗口: 最近 accum_frames 帧点云(末位为当前帧), 供多帧叠加
        self.pt_window: deque[FRAME] = deque(maxlen=self.accum_frames)

        import yaml as _yaml
        with open(self.cfg.MODEL.cfg, 'r', encoding='utf-8') as f:
            _mcfg = _yaml.safe_load(f) or {}
        self.point_cloud_range = (
            (_mcfg.get('DATA_CONFIG') or {}).get('POINT_CLOUD_RANGE')
            or load_data_cfg().POINT_CLOUD_RANGE)  # type: ignore[attr-defined]

        # 模块初始化
        # 点云来源分流: bin=0100/0101 回灌 | rosbag=548 ros2bag 适配 (不读写 0100/0101)
        if getattr(self.cfg.DATA, 'source', 'bin') == 'rosbag':
            from .rosbag_loader import RosbagLoader
            self.loader = RosbagLoader(self.cfg)
        else:
            self.loader = loader.Loader(self.cfg)
        self.detector  = None if self.mode == 0 else detector.Detector(self.cfg)
        self.class_names = (self.detector.class_names if self.detector else None)
        self.updater   = updater.Updater(self.cfg)
        self.matcher   = matcher.Matcher(self.cfg)
        self.manager   = manager.TrackerManager(self.cfg)
        self.flog      = FrameLogger(self.cfg, self.manager, self.loader.relpath)   # 逐帧回灌日志 (LOG.enable=1 且 mode=2)
        self.evaluator = evaluator.Evaluator(self.cfg, class_names=self.class_names)
        self.visualizer = visualizer.Visualizer(self.cfg, class_names=self.class_names)
        # 落盘 type 域映射: pcdet 1-based label → 源 0201 枚举 (数字类名即源枚举值; 名字类名无映射原样落)
        self.label2src = ({i + 1: int(n.strip()) for i, n in enumerate(self.class_names)
                           if n.strip().isdigit()}) if self.class_names else {}
        # 出界删轨边界 = 检测 point_cloud_range (航迹出了检测域再无量测, 只能 coast 成幽灵)
        self.manager.set_bound(self.point_cloud_range)

    def run(self) -> None:
        history = []
        for path in self.cfg.DATA.paths:
            seq = self._run_seq(path)
            if seq is not None:
                history.append(seq)

        if self.eval_mode == 1 and self.mode == 2:
            self.evaluator.on_dataset_end()
        if self.eval_mode == 2 and self.mode == 2:
            self.evaluator.evaluate(history)

    def _run_seq(self, path: str) -> tuple | None:
        """
        单序列全流程:
        初始化 → 帧循环 → 收尾; 无有效帧或无 GT(mode=2) 返回 None, 否则返回 (path, seq_history)
        """
        frames = self.loader.getframes(path)
        vds    = self.loader.getvds(path)
        if not frames.Lst:
            return None

        trk_rows = []
        det_rows = []   # 模型输出逐帧暂存 (save_det=1 时序列跑完落 0300/0301)
        self.trks = []
        seq_history = []
        self.pt_window.clear()  # 重置: 在线点云窗口, 防跨序列泄漏
        self.updater.reset()    # 重置: 类型后验 / IMM bank
        has_gt_seq = self.loader.has_gt(path)

        if self.eval_mode == 1 and self.mode == 2 and has_gt_seq:
            self.evaluator.on_seq_start(path)

        if self.is_visualize:
            self.visualizer.begin_seq(Path(path).name, path,
                                      is_test=Path(path).name in (self.cfg.VISUAL.test_val or []))

        self.flog.begin_seq(path, len(frames.Lst))

        for i, frame in enumerate(frames.Lst):

            objs = self.tracker_step(frame, self.trks, vds, i)
            if self.save_det and self.mode >= 1:
                # 推理后即暂存本帧模型输出 (deepcopy 防后续链路改写), 序列跑完统一落盘
                det_rows.append((frame.frame_cnt, [copy.deepcopy(o) for o in objs]))

            if self.mode == 2:
                live = [t for t in self.trks if t.obstacle_prob]
                if self.eval_mode == 1 and has_gt_seq:
                    self.evaluator.online(frame, [evaluator.snap_trk(t) for t in live])
                elif self.eval_mode == 2 and has_gt_seq:
                    seq_history.append((frame.gts, [evaluator.snap_trk(t) for t in live]))
                if self.do_save:
                    trk_rows.append((frame.frame_cnt, [copy.deepcopy(t) for t in live]))
            elif self.do_save and self.mode == 1:
                trk_rows.append((frame.frame_cnt, [copy.deepcopy(t) for t in objs]))

        if self.do_save and trk_rows:
            self.write(path, trk_rows)
        if self.save_det and det_rows:
            self.write_det(path, det_rows)

        if self.is_visualize:
            self.visualizer.on_seq_end()
        self.flog.end_seq()
        if self.eval_mode == 1 and self.mode == 2 and has_gt_seq:
            self.evaluator.on_seq_end(path)

        return (path, seq_history) if (self.mode == 2 and has_gt_seq) else None

    def get_points(self, frame: FRAME, vds: VDS) -> PTs:
        # 点云叠加
        self.pt_window.append(frame)
        lst = c_points_overlay(list(self.pt_window), vds, self.accum_frames)
        return PTs(num=len(lst), Lst=lst)

    def tracker_step(self, frame: FRAME, trks: list[Trk], vds: VDS, i: int) -> list:
        # 1. 加载数据
        frame.proc.points = self.get_points(frame, vds)

        # 2. 检测
        objs = []
        if self.mode >= 1 and self.detector is not None:
            objs = self.detector.run(frame, frame.proc.points)

        if self.mode == 2:
            # 逐帧日志快照①: predict 前 trk 存活集 (未经过 predict, 属性取值快照)
            pre_snaps = self.flog.snap_pre(trks) if self.flog.enabled else None
            # 3. 预测
            self.updater.predict(trks, frame.vdd, vds.cycle_s)
            # 4. 关联
            matches = self.matcher.run(trks, objs)
            # 逐帧日志快照②: matched 对 (tid/obj号/gap/双方属性, trk=预测态, updater 改状态前)
            match_pairs = self.flog.snap_matches(matches, objs) if self.flog.enabled else None
            # 5. 更新
            self.updater.run(matches, vds.cycle_s)
            # 6. 管理
            self.manager.run(matches, trks, vds.cycle_s)
            # 逐帧日志落盘: 生命周期事件 (出生/丢弃/删除/合并) 均为 manager 决策现场记录
            if self.flog.enabled:
                self.flog.log_frame(i, pre_snaps, objs, match_pairs,
                                    matches.unmatched_trks, trks,
                                    events={'births': self.manager.last_births,
                                            'drops': self.manager.last_drops,
                                            'deletes': self.manager.last_deletes,
                                            'merges': self.manager.last_merges})

        # 7. 可视化
        if self.is_visualize:
            self.visualizer.run(frame, objs, trks if self.mode == 2 else [], i)

        return objs

    def write(self, seq_path: str, trk_rows: list) -> None:
        out_dir = Path(seq_path) / self.loader.relpath
        if self.cfg.RUN.overlap == 1:
            suffix = '00000'
        else:
            # 另存按 mode 分名: 检测/跟踪输出互不覆盖互不误跳 (mode=2 先跑不再拦掉 mode=1 出盘)
            suffix = '00001' if self.mode == 1 else '00002'
        rec_file = out_dir / ('0201.%s.bin' % suffix)
        head_file = out_dir / ('0200.%s.bin' % suffix)
        self._dump_rows(rec_file, head_file, trk_rows)

    def write_det(self, seq_path: str, det_rows: list) -> None:
        """
        模型输出落盘: 逐帧 Obj → 0300/0301 (头/记录结构与目标结构体完全一致, 与 RUN.save 独立)
        """
        out_dir = Path(seq_path) / self.loader.relpath
        if self.cfg.RUN.overlap == 1:
            suffix = '00000'
        else:
            suffix = '00001' if self.mode == 1 else '00002'
        self._dump_rows(out_dir / ('0301.%s.bin' % suffix),
                        out_dir / ('0300.%s.bin' % suffix), det_rows, label='dets')

    def _dump_rows(self, rec_file: Path, head_file: Path, rows: list, label: str = 'trks') -> None:
        """
        (frame_cnt, items) 行集落盘: 帧头 + 逐项 Raw_Trk; 同名直接覆盖 (旧结果靠 suffix/dirs 保留)
        """
        # save=1 恒写: 另存文件同名直接覆盖, 旧结果保留靠 suffix/dirs, 不靠跳过
        heads, records = [], []
        fc_warned = False
        for frame_cnt, items in rows:
            h, clamped = _trk_head(frame_cnt, len(items))
            if clamped and not fc_warned:
                print('[tracker] warning: frame_cnt 超 uint16 上限 65535, 钳位落盘')
                fc_warned = True
            heads.append(h)
            # frame_cnt 透传源 0100 头绝对帧号 (对齐源 rt 流约定, 供下游按帧号对齐)
            records.extend((self._trk_to_raw(t) if isinstance(t, Trk) else self._obj_to_raw(t))
                           for t in items)
        struct_write(str(rec_file), records, heads=heads, head_filepath=str(head_file))
        drop = manager.TrackerManager._pool_dropped
        print('[replay] %d 帧 %d 目标%s' % (
            len(heads), len(records), (' (ID池丢弃 %d)' % drop) if drop else ''))

    def _trk_to_raw(self, t: Trk) -> Raw_Trk:
        """Trk → Raw_Trk: 量化口径对齐数据源实测 (位置/速度/加速度/朝向/尺寸 ×100, std ×10000, 概率/状态直存)"""
        r = Raw_Trk()
        r.id = int(t.id)
        r.x_m, r.y_m, r.z_m = (int(round(v * 100)) for v in (t.x_m, t.y_m, t.z_m))
        r.vx_mps, r.vy_mps = (int(round(v * 100)) for v in (t.vx_mps, t.vy_mps))
        r.ax_mps2, r.ay_mps2 = (int(round(v * 100)) for v in (t.ax_mps2, t.ay_mps2))
        r.heading_deg = int(round(wrap180(t.heading_deg) * 100))
        r.width_m, r.length_m, r.height_m = (int(round(v * 100)) for v in
                                             (t.width_m, t.length_m, t.height_m))
        r.type = self.label2src.get(int(t.type), int(t.type))
        r.type_confi = int(t.type_confi)
        r.lifetime_s = int(round(t.lifetime_s * 100))
        r.motion_status = int(t.motion_status)
        r.measurement_status = int(t.measurement_status)
        r.existence_prob = int(t.existence_prob)
        r.obstacle_prob = int(t.obstacle_prob)
        r.passable_status = int(t.passable_status)
        # 本链路经 ego 运动补偿, 输出为绝对量 (0=absolute)
        r.rel_vel, r.rel_acc = 0, 0
        r.vx_std_mps, r.vy_std_mps = (max(0, min(65535, int(round(v * 10000))))
                                      for v in (t.vx_std_mps, t.vy_std_mps))
        r.xy_vel_cov = int(round(t.xy_vel_cov * 10000)) & 0xFFFF
        r.ax_std_mps2, r.ay_std_mps2 = (max(0, min(65535, int(round(v * 10000))))
                                        for v in (t.ax_std_mps2, t.ay_std_mps2))
        r.xy_acc_cov = int(round(t.xy_acc_cov * 10000)) & 0xFFFF
        r.x_std_m, r.y_std_m, r.z_std_m = (max(0, min(65535, int(round(v * 10000))))
                                           for v in (t.x_std_m, t.y_std_m, t.z_std_m))
        r.xy_pos_cov = int(round(t.xy_pos_cov * 10000)) & 0xFFFF
        r.heading_std = int(round(t.heading_std_deg))
        r.yaw_rate_degs = int(round(t.yaw_rate_degs * 100))
        r.yaw_rate_std = int(round(t.yaw_rate_std_degs))
        r.length_std, r.width_std, r.height_std = (int(round(v)) for v in
                                                   (t.length_std_m, t.width_std_m,
                                                    t.height_std_m))
        return r

    def _obj_to_raw(self, t) -> Raw_Trk:
        """Obj(检测) → Raw_Trk: 结构与目标结构体一致; id 透传帧内检测编号, 航迹级字段无来源置 0"""
        r = Raw_Trk()
        r.id = int(t.id)
        r.x_m, r.y_m = int(round(t.x * 100)), int(round(t.y * 100))
        r.z_m = int(round(t.z * 100))
        r.vx_mps, r.vy_mps = int(round(t.vx * 100)), int(round(t.vy * 100))
        r.ax_mps2, r.ay_mps2 = 0, 0
        r.heading_deg = int(round(wrap180(t.heading) * 100))
        r.width_m, r.length_m = int(round(t.width * 100)), int(round(t.length * 100))
        r.height_m = int(round(t.height * 100))
        r.type = self.label2src.get(int(t.type), int(t.type))
        r.type_confi = int(round(t.score * 100))
        return r


def main():
    """
    模块入口: 解析 --cfg 并实例化/运行 Tracker (需 python -m tracker.tracker 方式启动)
    """
    parser = argparse.ArgumentParser(description='run tracker full chain on seq data')
    parser.add_argument('--cfg', type=str,  default=str(Path(__file__).parent / 'cfg' / 'cfg.yaml'))
    args = parser.parse_args()

    trk = Tracker(args.cfg)
    trk.run()


if __name__ == '__main__':
    main()
