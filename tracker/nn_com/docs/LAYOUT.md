# nn_com 内存布局约定

> 与 PyTorch NCHW 对齐，任何算子不得自行改序。改动须同步本文件。

## 1. 稠密特征图

```
idx = c*H*W + h*W + w        // 通道优先, 行主序, 与 torch NCHW 一致
```

目标模型单支 `H=80` 对应 y、`W=200` 对应 x。`Nnc_Tensor_t {data, c, h, w}` 只描述形状，数据长度 = `c*h*w`。

## 2. 坐标系

雷达自车 ego frame，单位米：

| 轴 | 范围 | 说明 |
|---|---|---|
| x | 0 … 200 | 车头方向 |
| y | −20 … +20 | 左正 |
| z | −10 … +10 | 上正 |

## 3. 柱网格

- `w ↔ x`：格宽 1.0 m，格 `w` 覆盖 `[w, w+1)` 米。
- `h ↔ y`：格宽 0.5 m，格 `h` 覆盖 `[-20 + h*0.5, -20 + (h+1)*0.5)`。
- 格中心：`x = w*1.0 + 0.5`，`y = -20 + (h+0.5)*0.5 = h*0.5 - 19.75`。
  VFE 的 pillar 中心即 `(x*VOXEL_X + 0.5, y*VOXEL_Y - 19.75, 0)`。
- 点云范围检查一律 **半开区间** `[min, max)`，与 `points_in_boxes` / `transform_points_to_voxels` 一致。
- 格索引用 `floorf((p - min) / voxel)`。
- torch 的 `voxel_coords` 是 `(batch, z, y, x)` 且 z 恒 0；C 侧 pillar 只存 `(x_idx, y_idx)`。

## 4. 柱与点

`Nnc_Pillar_t {y, x, n, idx[16]}`：

- 柱按 **首现序**（输入点序第一次落在该格）排列，`idx[i]` 是原始点云的行号。
- 每柱只收前 16 个点（输入序），超出丢弃；整帧柱数超过 `NNC_MAX_PILLARS` 时新柱丢弃。
- `n` 是实际保留点数，`n < 16` 的尾部是 pad 行，VFE 按「特征整行 0」处理。

## 5. 权重

- `conv2d`：`(Cout, Cin, Kh, Kw)`，PyTorch 原生。
- `convtranspose2d`：`(Cin, Cout, Kh, Kw)`，PyTorch `ConvTranspose2d` 原生（通道序与 conv2d 相反）。
- 线性层（vfe / attention）：`(out, in)`，PyTorch `nn.Linear` 原生。
- BN 在导出时折叠：`s = γ/√(var+eps)`，`W' = W*s`，`b' = (bias − μ)*s + β`（无卷积 bias 时 `bias=0`）。
  eps 逐模块读：backbone `1e-3`，head `1e-5`，VFE `1e-3`。
- 全部 f32 小端、C 序。板上用 `xxd -i` 或 `objcopy -I binary` 转 C 数组。

## 6. 稀疏张量（第 3 步）

- 坐标 `(N, 2)` 的 `u16 x/y`，特征 `(N, C)` 同行序。
- **规范行序**由 `nnc_sparse_build` 定义：按 `(y*W + x)` 升序；规则表 `pair` 的行号相对该规范序。
- 数值算子：`nnc_sparse_subm` **保持输入行序**（spconv SubM 的 `out_indices` 即输入序，输入行序任意但须唯一）；
  `nnc_sparse_strided` 的输出坐标按 `(y*Wout + x)` 升序（与 spconv `out_indices` 实测一致）。
  不追 spconv `indice_pairs` 的行序（原子自增分配槽位，同进程连跑都不逐位相同）。
- 规则表每个 kernel offset 输出 `(in_idx, out_idx)` 对；对拍只要求每个 kv 内集合相等。
- `grid` 是输入画布尺寸；链式用例沿用 80×200 画布，`Hout/Wout` 按该画布计算。
- `nnc_sparse_from_dense` 的活跃集 **按坐标表继承**，不按特征非零判定（BN+ReLU 后活跃格可能全零）。

## 7. 对齐

- 进 NEON 的缓冲 64 B 对齐（`NNC_ALIGNED`），指针入口 `NNC_ASSUME_ALIGNED16(p)`。
- `Nnc_Ctx_t` 内的大数组本身带 `aligned(64)`，因此 `static NNC_ALIGNED Nnc_Ctx_t gNnc;` 即可满足。
- 目标工具链带 `-mstrict-align`：`vld1q_f32` 在未对齐时会被编译器拆成标量指令静默退化，对齐不是优化而是正确性前提。
