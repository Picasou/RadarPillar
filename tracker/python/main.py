"""
Python 参考链路总入口: 解析 --cfg → track_init 一次 → 遍历 DATA.paths 逐帧 track_step → 落盘 0200/0201 → 收尾评估.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from tracker.python.eval import evaluator
from tracker.python.tracker import TrackCtx, seq_begin, track_init, track_step


def run_seq(ctx: TrackCtx, path: str) -> tuple | None:
    """
    单序列全流程: 加载帧 → 帧循环 (track_step) → 落盘 → 收尾; 无有效帧或无 GT(mode=2) 返回 None, 否则返回 (path, seq_history)
    """
    frames = ctx.loader.getframes(path)
    vds    = ctx.loader.getvds(path)
    if not frames.Lst:
        return None

    trk_rows = []
    det_rows = []   # 模型输出逐帧暂存 (save_det=1 时序列跑完落 0300/0301)
    seq_history = []
    seq_begin(ctx)
    has_gt_seq = ctx.loader.has_gt(path)

    if ctx.eval_mode == 1 and ctx.mode == 2 and has_gt_seq:
        ctx.evaluator.on_seq_start(path)

    if ctx.is_visualize:
        ctx.visualizer.begin_seq(Path(path).name, path,
                                 is_test=Path(path).name in (ctx.cfg.VISUAL.test_val or []))

    ctx.flog.begin_seq(path, len(frames.Lst))

    for i, frame in enumerate(frames.Lst):
        objs = track_step(ctx, frame, vds, i)
        if ctx.save_det and ctx.mode >= 1:
            # 推理后即暂存本帧模型输出 (deepcopy 防后续链路改写), 序列跑完统一落盘
            det_rows.append((frame.frame_cnt, [copy.deepcopy(o) for o in objs]))

        if ctx.mode == 2:
            live = [t for t in ctx.trks if t.obstacle_prob]
            if ctx.eval_mode == 1 and has_gt_seq:
                ctx.evaluator.online(frame, [evaluator.snap_trk(t) for t in live])
            elif ctx.eval_mode == 2 and has_gt_seq:
                seq_history.append((frame.gts, [evaluator.snap_trk(t) for t in live]))
            if ctx.do_save:
                trk_rows.append((frame.frame_cnt, [copy.deepcopy(t) for t in live]))
        elif ctx.do_save and ctx.mode == 1:
            trk_rows.append((frame.frame_cnt, [copy.deepcopy(t) for t in objs]))

    if ctx.do_save and trk_rows:
        ctx.output.write(path, trk_rows)
    if ctx.save_det and det_rows:
        ctx.output.write_det(path, det_rows)

    if ctx.is_visualize:
        ctx.visualizer.on_seq_end()
    ctx.flog.end_seq()
    if ctx.eval_mode == 1 and ctx.mode == 2 and has_gt_seq:
        ctx.evaluator.on_seq_end(path)

    return (path, seq_history) if (ctx.mode == 2 and has_gt_seq) else None


def main() -> None:
    """
    模块入口: python -m tracker.python.main --cfg <cfg.yaml>
    """
    parser = argparse.ArgumentParser(description='run Python reference tracker chain on seq data')
    parser.add_argument('--cfg', type=str,
                        default=str(Path(__file__).parent / 'cfg' / 'cfg.yaml'))
    args = parser.parse_args()

    ctx = track_init(args.cfg)
    history = []
    for path in ctx.cfg.DATA.paths:
        seq = run_seq(ctx, path)
        if seq is not None:
            history.append(seq)

    if ctx.eval_mode == 1 and ctx.mode == 2:
        ctx.evaluator.on_dataset_end()
    if ctx.eval_mode == 2 and ctx.mode == 2:
        ctx.evaluator.evaluate(history)


if __name__ == '__main__':
    main()
