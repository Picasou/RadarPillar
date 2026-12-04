#!/usr/bin/env python3
"""回灌副本点云物化: rosbag 20Hz 点云 → 原生 0100/0101 流 (供 AUTOSIL 可视化导出).

回灌只写 0200/0201 航迹, 0100/0101 恒 0 字节 → AUTOSIL 原生加载器判「无可用帧」。
本脚本按 tracker 同口径 (loader._load_PTs 反变换) 把 rosbag 点云写回原生整型流:
  range  = m * 100, doppler = m/s * 100, azimuth/elevation = deg * 100
帧号与 0200 头逐帧对齐 (20Hz 直出帧序 0..n-1), det_num 为该帧点数。

用法: python3 tools/scripts/data/materialize_pts_native.py <副本会话目录> [--force]
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, '/mnt/d/Code/AUTOSIL')

from tracker.checker_py.utils.rw_struct import struct_write, Raw_DetHead, Raw_Det  # noqa: E402

DET_TOPIC = '/ars548/detections'
RAD2DEG100 = 180.0 / np.pi * 100.0


def _clamp_i16(v: np.ndarray) -> np.ndarray:
    """整型饱和: int16 越界钳位 (azimuth/doppler 极端值防回绕)."""
    return np.clip(np.round(v), -32768, 32767).astype(np.int16)


def materialize(session: Path, force: bool = False) -> tuple[int, int]:
    """
    单会话物化: rosbag 点云 → 0100/0101, 返回 (帧数, 总点数); 已存在且非空则跳过
    """
    from Code.core.load import rosbag2_loader as r2l

    rad = session / 'radar.default'
    f100, f101 = rad / '0100.00000.bin', rad / '0101.00000.bin'
    if not force and f100.exists() and f100.stat().st_size > 0:
        return (-1, -1)                      # 已物化

    bag_dir = session / 'ros2bag'
    if not bag_dir.is_dir():
        raise FileNotFoundError(f'缺 ros2bag: {bag_dir}')
    ses = r2l.Rosbag2Loader([str(bag_dir)], {DET_TOPIC: 'radar_point'}).load()
    if not ses.frames:
        raise RuntimeError(f'rosbag 无帧: {bag_dir}')

    # 帧轴必须是 10Hz: AUTOSIL 的 struct 声明 sample_rate_hz=10, ts = frame_cnt×100ms,
    # 直接写 20Hz 全帧会让时间轴翻倍, 与本会话的 2021/航迹/相机全部错位。
    # 与 tracker 的 resample_100ms 同口径: round(ts/100ms) 网格槽保留最近邻一帧。
    grid: dict[int, dict] = {}
    for rf in ses.frames:
        ts_ms = float(rf.get('timestamp') or 0.0)
        k = int(round(ts_ms / 100.0))
        prev = grid.get(k)
        if prev is None or abs(ts_ms - k * 100.0) < abs(float(prev.get('timestamp') or 0.0) - k * 100.0):
            grid[k] = rf
    picked = [(k, grid[k]) for k in sorted(grid)]
    # 首槽非零时整轴回退, 与 2021/航迹序号同基
    if picked and picked[0][0] != 0:
        k0 = picked[0][0]
        picked = [(k - k0, rf) for k, rf in picked]
    # 收敛到原生流条数 (2021), 与 tracker fit_native_count 同口径
    vdd = rad / '2021.00000.bin'
    n_target = vdd.stat().st_size // 84 if vdd.exists() else 0
    if n_target and len(picked) > n_target:
        picked = picked[:n_target]
    elif n_target and len(picked) < n_target:
        picked = picked + [(picked[-1][0] + 1 + i, None) for i in range(n_target - len(picked))]

    heads, recs = [], []
    n_pts = 0
    for k, rf in picked:
        arr = None
        if rf is not None:
            for v in rf.values():
                if hasattr(v, 'dtype') and v.dtype.names == r2l.ROSBAG2_RADAR_POINT_FIELDS:
                    arr = v
                    break
        if arr is None:
            arr = np.zeros(0, dtype=[(n, np.float64) for n in r2l.ROSBAG2_RADAR_POINT_FIELDS])

        h = Raw_DetHead()
        h.version, h.frame_cnt, h.det_num, h.reserved = 1, k, int(arr.shape[0]), 0
        heads.append(h)

        n = int(arr.shape[0]); n_pts += n
        if n:
            rec = Raw_Det()
            for m in range(n):
                rec.id = int(arr['id'][m]) & 0xFFFF
                rec.flags = int(arr['flags'][m]) & 0xFFFF
                rec.range = int(round(float(arr['range_m'][m]) * 100))
                rec.doppler = int(_clamp_i16(np.array([float(arr['doppler_mps'][m]) * 100.0]))[0])
                rec.azimuth = int(_clamp_i16(np.array([float(arr['ang_rad'][m]) * RAD2DEG100]))[0])
                rec.elevation = int(_clamp_i16(np.array([float(arr['elv_rad'][m]) * RAD2DEG100]))[0])
                rec.rcs = int(np.clip(round(float(arr['rcs'][m])), -32768, 32767))
                rec.snr = int(np.clip(round(float(arr['snr'][m])), -32768, 32767))
                rec.doppler_anti_amb_confi = int(np.clip(round(float(arr['doppler_anti_amb_confi'][m])), -128, 127))
                rec.exist_confi = int(np.clip(round(float(arr['exist_confidence'][m])), 0, 255))
                rec.frame = int(np.clip(round(float(arr['frame'][m])), -32768, 32767))
                rec.beam = int(np.clip(round(float(arr['beam'][m])), 0, 255))
                rec.extra_cnt = int(np.clip(round(float(arr['extra_cnt'][m])), 0, 255))
                recs.append(rec)

    struct_write(str(f101), recs, heads, str(f100))
    return (len(heads), n_pts)


def main() -> None:
    ap = argparse.ArgumentParser(description='回灌副本点云物化 (rosbag → 原生 0100/0101)')
    ap.add_argument('sessions', nargs='+', help='副本会话目录 (可多个)')
    ap.add_argument('--force', action='store_true', help='已有非空 0100 也重写')
    a = ap.parse_args()
    for s in a.sessions:
        p = Path(s)
        frames, pts = materialize(p, a.force)
        if frames < 0:
            print(f'[materialize] 跳过 (已存在): {p.name}')
        else:
            print(f'[materialize] {p.name}: {frames} 帧 / {pts} 点 -> 0100+0101')


if __name__ == '__main__':
    main()
