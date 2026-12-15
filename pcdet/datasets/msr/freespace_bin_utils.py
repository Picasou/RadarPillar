"""FREESPACE bin 读取与热图栅格化(item71 阶段 0)。

bin 布局: 8B 头 4×u16 (len, ?, n_lines, ?) + n×14B 点 (u16 id + f32 x/y/z);
点记录等价于 '<BBfff' (line_id u8, seq u8, x/y/z f32): id 低 8 位为 line_id、高 8 位为 seq。
栅格化规则与 fs548_prepare.py(Fix 1 版)逐位一致:
  - 折线加密步长 ≤0.5 m; 中心格 1.0 + 四邻格 0.5; valid 按"线覆盖的列"整列置 1
  - clip_y=False: |y|>20 的加密点丢弃不堆边行; 整条在 ROI 外的线为空
网格 200×80 口径: x 0–200 m 格 2 m(100 列), y ±20 m 格 1 m(40 行)。
注意 fs548 网格是 40×100(行×列), 与这里一致(H=40, W=100)。
"""
import math
import struct

import numpy as np

# 网格: 与 fs548_prepare.py 同参数(GRID_H=40 行 × GRID_W=100 列)
GRID_W, GRID_H = 100, 40
X_MIN, X_MAX, X_STEP = 0.0, 200.0, 2.0
Y_MIN, Y_MAX, Y_STEP = -20.0, 20.0, 1.0
INTERP_STEP = 0.5          # 折线插值步长上限 (m)
FS_POINT_DTYPE = np.dtype([('id', '<u2'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
FS_HEADER_SIZE = 8


def read_freespace_bin(path):
    """
    FREESPACE/<id>.bin → [(x, y), ...] 按 id 分组还原折线(每条线一条)

    点 id 低 8 位是 line_id、高 8 位是线内 seq(实测: 0,256,512=线0; 1,257,513=线1),
    与 Code/core/dataset_prepare/freespace.py 的 POINT_FORMAT '<BBfff' 一致。
    """
    data = path.read_bytes()
    if len(data) < FS_HEADER_SIZE:
        return []
    pts = np.frombuffer(data, dtype=FS_POINT_DTYPE, offset=FS_HEADER_SIZE)
    if pts.shape[0] == 0:
        return []
    lines = {}
    for pid, x, y in zip(pts['id'], pts['x'], pts['y']):
        lines.setdefault(int(pid) & 0xFF, []).append((float(x), float(y)))
    return [lines[k] for k in sorted(lines)]


def densify_line(pts, step=INTERP_STEP):
    """
    折线加密: [(x,y),...] → 相邻点线性插值, 步长 ≤ step (m); 与 fs548_prepare 同实现
    """
    out = []
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        out.append((x0, y0))
        d = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(math.ceil(d / step)))
        for k in range(1, n):
            t = k / n
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    if pts:
        out.append(pts[-1])
    return out


def rasterize_line(pts, clip_y=False):
    """
    单条线(原始顶点) → 中心格 set{(row,col)}: 与 fs548_prepare.rasterize_line(Fix 1)同规则

    线级判定用原始顶点; 逐点裁剪在加密之后; clip_y=False 时越界点丢弃。
    """
    if not pts:
        return set()
    in_x = [(x, y) for x, y in pts if X_MIN <= x < X_MAX]
    if not in_x or all(abs(y) > Y_MAX for _, y in in_x):
        return set()
    cells = set()
    for x, y in densify_line(pts, INTERP_STEP):
        if not (X_MIN <= x < X_MAX):
            continue
        if not clip_y and abs(y) > Y_MAX:
            continue
        yc = max(Y_MIN, min(Y_MAX, y))
        col = int(x / X_STEP)
        row = int((yc + 20.0) / Y_STEP)
        if row >= GRID_H:
            row = GRID_H - 1
        cells.add((row, col))
    return cells


def rasterize_frame(lines, clip_y=False):
    """
    一帧所有线 → (map(40,100) float32 {0,0.5,1}, valid(40,100) float32 {0,1}, n_lines)

    中心 1.0 + 四邻 0.5(重叠取 max); valid 按"有中心格的列"整列置 1。
    """
    gt = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    valid = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
    n_lines = 0
    for line in lines:
        cells = rasterize_line(line, clip_y=clip_y)
        if not cells:
            continue
        n_lines += 1
        for r, c in cells:
            gt[r, c] = 1.0
            valid[:, c] = 1
        for r, c in cells:
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < GRID_H and 0 <= cc < GRID_W and gt[rr, cc] < 1.0:
                    gt[rr, cc] = max(gt[rr, cc], 0.5)
    return gt, valid.astype(np.float32), n_lines


def load_freespace_gt(path):
    """
    FREESPACE/<id>.bin → (map float32 {0,0.5,1} (40,100), valid float32 {0,1} (40,100))

    MsrDataset.__getitem__ 的 FREESPACE_GT_DIR 分支入口; 输出布局与 LABELS_MAP npz 分支一致。
    """
    return rasterize_frame(read_freespace_bin(path))[:2]
