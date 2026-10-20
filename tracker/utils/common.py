"""通用工具: loader 使用的 ego 补偿."""
from __future__ import annotations

import numpy as np

IS_TURNING_THRESHOLD = 1e-4


def c_state_compensate(x, y, vx, vy, vdd, cycle_s):
    """
    obj 状态从上一周期 ego 系推到当前 ego 系 (4 维)。vdd=None 时透传。
    """
    if vdd is None:
        return x, y, vx, vy
    dx    = vdd.speed_ms * cycle_s
    wt    = vdd.yaw_rate * cycle_s
    if abs(vdd.yaw_rate) < IS_TURNING_THRESHOLD:
        return x - dx, y, vx, vy
    cos_wt = np.cos(wt)
    sin_wt = np.sin(wt)
    dx_pos = x - dx
    return (
        dx_pos * cos_wt + y * sin_wt,
        -dx_pos * sin_wt + y * cos_wt,
        vx * cos_wt + vy * sin_wt,
        -vx * sin_wt + vy * cos_wt,
    )
