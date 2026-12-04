#!/usr/bin/env python3
"""回灌副本目标校验: 检查 tracker 落盘的检测 0300/0301 是否就绪 (+ 清空 3001..4071 残留).

AUTOSIL 的雷达目标框走 `radar.default/0300.*.bin` + `0301.*.bin`。回灌时由 tracker
的 `RUN.save_det=1` 直接写出模型**检测**结果 (与 0200/0201 的跟踪航迹独立), 本脚本
不再做任何复制——早期版本把航迹复制成 0300/0301 是错的, 视频里画的会是航迹而非检测。

用法: python3 tools/scripts/data/materialize_tgt_native.py <副本会话目录>
"""
from __future__ import annotations
import argparse
from pathlib import Path

# AUTOSIL 会把 radar.default 下 3001..4071 当作其它目标通道, 残留非空文件会误导渲染
_OTHER_TGT_STEMS = ('3001', '3011', '3021', '3031', '4001', '4011', '4021',
                    '4031', '4041', '4051', '4061', '4071')


def materialize(session: Path, force: bool = False) -> tuple[int, int]:
    """
    单会话检测流校验: 返回 (帧数, 记录数); 0300/0301 缺失或为空则报错, 不臆造数据
    """
    rad = session / 'radar.default'
    det_h, det_r = rad / '0300.00000.bin', rad / '0301.00000.bin'
    if not det_h.exists() or det_h.stat().st_size == 0:
        raise FileNotFoundError(
            f'缺检测输出 0300/0301 (回灌需 RUN.save_det=1): {session}')

    # 清除非空残留 (3001..4071), 检测流本身保持 tracker 原样
    for stem in _OTHER_TGT_STEMS:
        for p in rad.glob(f'{stem}.*.bin'):
            if p.stat().st_size > 0:
                p.write_bytes(b'')

    n_frames = det_h.stat().st_size // 8                # Raw_DetHead 8B
    n_recs = det_r.stat().st_size // 64 if det_r.exists() else 0   # Raw_Det 64B
    return n_frames, n_recs


def main() -> None:
    ap = argparse.ArgumentParser(description='回灌副本检测流校验 (0300/0301 由 tracker save_det 写出)')
    ap.add_argument('sessions', nargs='+', help='副本会话目录 (可多个)')
    ap.add_argument('--force', action='store_true', help='保留兼容参数 (当前无重建动作)')
    a = ap.parse_args()
    bad = 0
    for s in a.sessions:
        p = Path(s)
        try:
            frames, recs = materialize(p, a.force)
            print(f'[check-det] {p.name}: {frames} 帧 / {recs} 检测 -> 0300+0301')
        except FileNotFoundError as e:
            print(f'[check-det] FAIL {p.name}: {e}')
            bad += 1
    raise SystemExit(1 if bad else 0)


if __name__ == '__main__':
    main()
