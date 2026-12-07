"""rosbag 路径最小验证入口: 单 session 适配加载 + 单模型逐帧检测."""
from __future__ import annotations

import argparse
import time

import numpy as np

from tracker.python.schemas import Cfg
from tracker.python.modules.rosbag_loader import RosbagLoader


def _load_stats(frames, vds) -> None:
    """
    加载口径体检: 帧数/点数/ego/GT 覆盖统计打印
    """
    pts_n = [f.pts.num for f in frames.Lst]
    spd = np.array([f.vdd.speed_ms for f in frames.Lst])
    yaw = np.array([f.vdd.yaw_rate for f in frames.Lst])
    gt_n = [f.gts.num for f in frames.Lst]
    vds_line = (f'vds: z_pos={vds.z_pos_m:.3f} cycle_s={vds.cycle_s} '
                f'xpos={vds.x_pos_m:.3f} ypos={vds.y_pos_m:.3f}')
    print(f'[run_rosbag] {vds_line}')
    print(f'[run_rosbag] frames={frames.num}  pts/frame min={min(pts_n)} '
          f'med={int(np.median(pts_n))} max={max(pts_n)}')
    print(f'[run_rosbag] vdd: speed[{spd.min():.2f},{spd.max():.2f}]m/s '
          f'nonzero={int((np.abs(spd) > 1e-6).sum())}/{frames.num}  '
          f'yaw[{yaw.min():.3f},{yaw.max():.3f}]rad/s')
    print(f'[run_rosbag] gts: 有GT帧={sum(1 for g in gt_n if g > 0)} '
          f'均值={float(np.mean(gt_n)):.1f}/帧' if gt_n else '[run_rosbag] gts: 无')


def _detect_stats(cfg: Cfg, frames, max_frames: int) -> None:
    """
    单模型逐帧检测: 输出逐帧目标数与汇总 (模型来自 cfg.MODEL)
    """
    from tracker.python.modules.detector import Detector    # 惰性导入: torch/pcdet 重依赖

    det = Detector(cfg)
    lst = frames.Lst[:max_frames] if max_frames > 0 else frames.Lst
    t0 = time.time()
    counts, scores = [], []
    for i, frame in enumerate(lst):
        objs = det.run(frame, frame.pts)
        counts.append(len(objs))
        scores.extend(o.score for o in objs)
        if (i + 1) % 500 == 0:
            print(f'[rosbag] {i + 1}/{len(lst)} det={len(objs)}')
    dt = time.time() - t0
    scores = np.array(scores) if scores else np.zeros(0)
    print(f'[run_rosbag] detect: frames={len(lst)} 总目标={sum(counts)} '
          f'均帧目标={float(np.mean(counts)):.1f} '
          f'score[min={scores.min() if scores.size else 0:.2f},'
          f'med={float(np.median(scores)) if scores.size else 0:.2f},'
          f'max={scores.max() if scores.size else 0:.2f}] '
          f'耗时={dt:.1f}s ({len(lst) / max(dt, 1e-9):.1f}fps)')


def main() -> None:
    """
    模块入口: python -m tracker.checker_py.run_rosbag --cfg <cfg> --session <dir>
    """
    ap = argparse.ArgumentParser(description='548 rosbag -> checker_py 适配验证')
    ap.add_argument('--cfg', required=True, help='checker_py 配置 yaml (取 MODEL/RUN 段)')
    ap.add_argument('--session', required=True, help='548 会话目录 (含 ros2bag/)')
    ap.add_argument('--max-frames', type=int, default=0, help='检测帧数上限 (0=全程)')
    ap.add_argument('--no-detector', action='store_true', help='只验加载, 不跑模型')
    args = ap.parse_args()

    cfg = Cfg.get_cfg(args.cfg)
    cfg.isvalid()
    ld = RosbagLoader(cfg)

    t0 = time.time()
    frames = ld.getframes(args.session)
    vds = ld.getvds(args.session)
    print(f'[run_rosbag] session: {args.session}  加载耗时={time.time() - t0:.1f}s')
    if not frames.Lst:
        raise SystemExit('[run_rosbag] 0 帧加载失败')
    _load_stats(frames, vds)

    if not args.no_detector:
        _detect_stats(cfg, frames, args.max_frames)


if __name__ == '__main__':
    main()
