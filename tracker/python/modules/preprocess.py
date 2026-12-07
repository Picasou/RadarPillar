"""
预处理: 点云叠加 (在线滚动窗口 + ego 运动补偿 + 极坐标自洽回写).
"""
from __future__ import annotations

from collections import deque

from tracker.python.schemas import FRAME, PTs, VDS
from tracker.python.utils.common import c_points_overlay


class Preprocess:
    """
    in : frame (单帧原始点云)
    out: PTs (当前帧原样在前 + 历史帧 ego 补偿后叠加; accum_frames=1 即不叠加)
    """

    def __init__(self, accum_frames: int) -> None:
        self.accum_frames = accum_frames
        # 在线滚动窗口: 最近 accum_frames 帧点云(末位为当前帧), 供多帧叠加
        self.pt_window: deque[FRAME] = deque(maxlen=accum_frames)

    def reset(self) -> None:
        """
        序列边界重置: 清空点云窗口, 防跨序列泄漏
        """
        self.pt_window.clear()

    def run(self, frame: FRAME, vds: VDS) -> PTs:
        """
        点云叠加: 当前帧入窗 → 窗口内历史帧 ego 补偿后与当前帧拼接
        """
        self.pt_window.append(frame)
        lst = c_points_overlay(list(self.pt_window), vds, self.accum_frames)
        return PTs(num=len(lst), Lst=lst)
