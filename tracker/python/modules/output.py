"""
0200/0201 (航迹) 与 0300/0301 (模型检测输出) 定点落盘.
量化口径对齐数据源实测 (位置/速度/加速度/朝向/尺寸 ×100, std ×10000, 概率/状态直存).
"""
from __future__ import annotations

from pathlib import Path

from tracker.python.schemas import Trk
from tracker.python.utils.common import wrap180
from tracker.python.utils.rw_struct import struct_write, Raw_TrkHead, Raw_Trk
import tracker.python.modules.manager as manager


def _trk_head(frame_cnt: int, num: int):
    """
    帧头构造: Raw_TrkHead.frame_cnt 契约 uint16, 超限钳位防静默回绕; 返回 (head, 是否钳位)
    """
    clamped = False
    if frame_cnt > 0xFFFF:
        frame_cnt, clamped = 0xFFFF, True
    h = Raw_TrkHead()
    h.version, h.frame_cnt, h.trk_num, h.reserved = 1, frame_cnt, num, 0
    return h, clamped


class Output:
    """
    in : (seq_path, trk_rows[(frame_cnt, items)]) / det_rows
    out: <seq>/radar.default/0200|0201.<suffix>.bin (结构体同源 0100/0101 头+记录布局)
    """

    def __init__(self, cfg, label2src: dict, relpath: str = 'radar.default') -> None:
        self.overlap = cfg.RUN.overlap
        self.mode = cfg.RUN.mode
        self.relpath = relpath
        self.label2src = label2src

    def write(self, seq_path: str, trk_rows: list) -> None:
        """
        航迹落盘: overlap=1 覆盖原始 00000, 否则按 mode 另存 (mode=1→00001, mode=2→00002)
        """
        rec_file, head_file = self._paths(seq_path, '0201', '0200')
        self._dump_rows(rec_file, head_file, trk_rows)

    def write_det(self, seq_path: str, det_rows: list) -> None:
        """
        模型输出落盘: 逐帧 Obj → 0300/0301 (头/记录结构与目标结构体完全一致, 与 RUN.save 独立)
        """
        rec_file, head_file = self._paths(seq_path, '0301', '0300')
        self._dump_rows(rec_file, head_file, det_rows, label='dets')

    def _paths(self, seq_path: str, rec_tag: str, head_tag: str) -> tuple[Path, Path]:
        """
        落盘路径: overlap=1 → 00000; 另存按 mode 分名 (检测/跟踪输出互不覆盖互不误跳)
        """
        out_dir = Path(seq_path) / self.relpath
        if self.overlap == 1:
            suffix = '00000'
        else:
            suffix = '00001' if self.mode == 1 else '00002'
        return out_dir / ('%s.%s.bin' % (rec_tag, suffix)), out_dir / ('%s.%s.bin' % (head_tag, suffix))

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
        """
        Trk → Raw_Trk: 位置/速度/加速度/朝向/尺寸 ×100, std ×10000, 概率/状态直存
        """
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
        """
        Obj(检测) → Raw_Trk: 结构与目标结构体一致; id 透传帧内检测编号, 航迹级字段无来源置 0
        """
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
