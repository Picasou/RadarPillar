"""
跟踪核心: track_init (上下文 + 子模块初始化) / track_step (完整单帧处理) + Tracker 兼容壳.
算法顺序与参数同原 checker_py/tracker.py::tracker_step, 未做任何改动.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

from tracker.python.schemas import Cfg, FRAME, Trk, VDS
from tracker.python.utils.common import load_data_cfg
from tracker.python.modules import detector, loader, manager, matcher, updater
from tracker.python.modules.output import Output
from tracker.python.modules.preprocess import Preprocess
from tracker.python.eval import evaluator, visualizer
from tracker.python.eval.frame_logger import FrameLogger


class TrackCtx:
    """跟踪上下文: 配置 + 子模块 + 航迹容器, 由 track_init 一次性构建, 序列生命周期内复用."""
    pass


def track_init(cfg_path: str) -> TrackCtx:
    """
    跟踪初始化: cfg_path → TrackCtx (配置校验 / 子模块构建 / 模型加载 / 出界边界)
    """
    ctx = TrackCtx()
    # 参数初始化
    ctx.cfg = Cfg.get_cfg(cfg_path)
    ctx.cfg.isvalid()
    ctx.mode = ctx.cfg.RUN.mode   # 0=display 1=just_model 2=full
    ctx.do_save = (ctx.cfg.RUN.save == 1)
    ctx.save_det = (ctx.cfg.RUN.save_det == 1)
    if ctx.save_det and ctx.mode == 0:
        print('[tracker] warning: RUN.save_det=1 但 mode=0 无检测推理, 不落 0300/0301')
    ctx.eval_mode = ctx.cfg.EVALUATE.type   # 0=off 1=online 2=offline
    if ctx.eval_mode and ctx.cfg.RUN.mode != 2:
        print('[tracker] warning: EVALUATE.type=%d 仅在 RUN.mode=2 下生效, 本次评估关闭'% ctx.eval_mode)
    ctx.is_visualize = (ctx.cfg.VISUAL.enable == 1)
    ctx.trks: list[Trk] = []
    ctx.accum_frames = ctx.cfg.RUN.accum_frames
    # 预处理: 在线滚动窗口 (最近 accum_frames 帧点云, 末位为当前帧), 供多帧叠加
    ctx.preprocess = Preprocess(ctx.accum_frames)

    with open(ctx.cfg.MODEL.cfg, 'r', encoding='utf-8') as f:
        mcfg = yaml.safe_load(f) or {}
    ctx.point_cloud_range = (
        (mcfg.get('DATA_CONFIG') or {}).get('POINT_CLOUD_RANGE')
        or load_data_cfg().POINT_CLOUD_RANGE)  # type: ignore[attr-defined]

    # 子模块初始化
    # 点云来源分流: bin=0100/0101 回灌 | rosbag=548 ros2bag 适配 (不读写 0100/0101)
    if getattr(ctx.cfg.DATA, 'source', 'bin') == 'rosbag':
        from tracker.python.modules.rosbag_loader import RosbagLoader
        ctx.loader = RosbagLoader(ctx.cfg)
    else:
        ctx.loader = loader.Loader(ctx.cfg)
    ctx.detector = None if ctx.mode == 0 else detector.Detector(ctx.cfg)
    ctx.class_names = (ctx.detector.class_names if ctx.detector else None)
    ctx.updater = updater.Updater(ctx.cfg)
    ctx.matcher = matcher.Matcher(ctx.cfg)
    ctx.manager = manager.TrackerManager(ctx.cfg)
    ctx.flog = FrameLogger(ctx.cfg, ctx.manager, ctx.loader.relpath)   # 逐帧回灌日志 (LOG.enable=1 且 mode=2)
    ctx.evaluator = evaluator.Evaluator(ctx.cfg, class_names=ctx.class_names)
    ctx.visualizer = visualizer.Visualizer(ctx.cfg, class_names=ctx.class_names)
    # 落盘 type 域映射: pcdet 1-based label → 源 0201 枚举 (数字类名即源枚举值; 名字类名无映射原样落)
    ctx.label2src = ({i + 1: int(n.strip()) for i, n in enumerate(ctx.class_names)
                      if n.strip().isdigit()}) if ctx.class_names else {}
    # 出界删轨边界 = 检测 point_cloud_range (航迹出了检测域再无量测, 只能 coast 成幽灵)
    ctx.manager.set_bound(ctx.point_cloud_range)
    ctx.output = Output(ctx.cfg, ctx.label2src, ctx.loader.relpath)
    return ctx


def seq_begin(ctx: TrackCtx) -> None:
    """
    序列开始: 航迹容器 / 点云窗口 / 滤波状态重置, 防跨序列泄漏
    """
    ctx.trks = []
    ctx.preprocess.reset()     # 重置: 在线点云窗口
    ctx.updater.reset()        # 重置: 类型后验 / IMM bank


def track_step(ctx: TrackCtx, frame: FRAME, vds: VDS, i: int) -> list:
    """
    完整单帧处理: 点云叠加 → 检测 → 预测 → 关联 → 更新 → 管理 → 逐帧日志/可视化; 返回本帧检测 Objs
    """
    # 1. 加载数据
    frame.proc.points = ctx.preprocess.run(frame, vds)

    # 2. 检测
    objs = []
    if ctx.mode >= 1 and ctx.detector is not None:
        objs = ctx.detector.run(frame, frame.proc.points)

    if ctx.mode == 2:
        # 逐帧日志快照①: predict 前 trk 存活集 (未经过 predict, 属性取值快照)
        pre_snaps = ctx.flog.snap_pre(ctx.trks) if ctx.flog.enabled else None
        # 3. 预测
        ctx.updater.predict(ctx.trks, frame.vdd, vds.cycle_s)
        # 4. 关联
        matches = ctx.matcher.run(ctx.trks, objs)
        # 逐帧日志快照②: matched 对 (tid/obj号/gap/双方属性, trk=预测态, updater 改状态前)
        match_pairs = ctx.flog.snap_matches(matches, objs) if ctx.flog.enabled else None
        # 5. 更新
        ctx.updater.run(matches, vds.cycle_s)
        # 6. 管理
        ctx.manager.run(matches, ctx.trks, vds.cycle_s)
        # 逐帧日志落盘: 生命周期事件 (出生/丢弃/删除/合并) 均为 manager 决策现场记录
        if ctx.flog.enabled:
            ctx.flog.log_frame(i, pre_snaps, objs, match_pairs,
                               matches.unmatched_trks, ctx.trks,
                               events={'births': ctx.manager.last_births,
                                       'drops': ctx.manager.last_drops,
                                       'deletes': ctx.manager.last_deletes,
                                       'merges': ctx.manager.last_merges})

    # 7. 可视化
    if ctx.is_visualize:
        ctx.visualizer.run(frame, objs, ctx.trks if ctx.mode == 2 else [], i)

    return objs


class Tracker:
    """
    兼容壳: 旧调用方 (tools/scripts 的 python -m tracker.checker_py.tracker) 经此复用新链路, 不含算法
    """
    def __init__(self, cfg_path: str) -> None:
        ctx = track_init(cfg_path)
        self.ctx = ctx
        # 原公开属性平移 (脚本/测试按属性名读取)
        self.cfg, self.mode, self.do_save, self.save_det = ctx.cfg, ctx.mode, ctx.do_save, ctx.save_det
        self.eval_mode, self.is_visualize = ctx.eval_mode, ctx.is_visualize
        self.accum_frames, self.point_cloud_range = ctx.accum_frames, ctx.point_cloud_range
        self.loader, self.detector, self.class_names = ctx.loader, ctx.detector, ctx.class_names
        self.updater, self.matcher, self.manager, self.flog = ctx.updater, ctx.matcher, ctx.manager, ctx.flog
        self.evaluator, self.visualizer, self.label2src = ctx.evaluator, ctx.visualizer, ctx.label2src

    # 委托属性: 兼容按 self.trks / self.pt_window 读写的旧用法 (始终指向 ctx 的同一对象)
    @property
    def trks(self):
        return self.ctx.trks

    @trks.setter
    def trks(self, value):
        self.ctx.trks = value

    @property
    def pt_window(self):
        return self.ctx.preprocess.pt_window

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
        单序列全流程: 初始化 → 帧循环 → 收尾; 无有效帧或无 GT(mode=2) 返回 None, 否则返回 (path, seq_history)
        """
        frames = self.loader.getframes(path)
        vds    = self.loader.getvds(path)
        if not frames.Lst:
            return None

        trk_rows = []
        det_rows = []   # 模型输出逐帧暂存 (save_det=1 时序列跑完落 0300/0301)
        seq_history = []
        seq_begin(self.ctx)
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

    def tracker_step(self, frame: FRAME, trks: list[Trk], vds: VDS, i: int) -> list:
        return track_step(self.ctx, frame, vds, i)

    def write(self, seq_path: str, trk_rows: list) -> None:
        self.ctx.output.write(seq_path, trk_rows)

    def write_det(self, seq_path: str, det_rows: list) -> None:
        self.ctx.output.write_det(seq_path, det_rows)


def main():
    """
    模块入口: 解析 --cfg 并实例化/运行 Tracker (需 python -m tracker.python.tracker 方式启动)
    """
    parser = argparse.ArgumentParser(description='run tracker full chain on seq data')
    parser.add_argument('--cfg', type=str, default=str(Path(__file__).parent / 'cfg' / 'cfg.yaml'))
    args = parser.parse_args()

    trk = Tracker(args.cfg)
    trk.run()


if __name__ == '__main__':
    main()
