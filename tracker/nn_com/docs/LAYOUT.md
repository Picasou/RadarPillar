# nn_com 内存布局约定

> 与 PyTorch NCHW 对齐，任何算子不得自行改序。改动须同步本文件。

## 1. 稠密特征图

```
idx = c*H*W + h*W + w        // 通道优先, 行主序, 与 torch NCHW 一致
```

目标模型单支 `H=80` 对应 y、`W=200` 对应 x。`Nnc_Tensor_t {data, c, h, w, cap}`：`c/h/w` 描述当前形状，
数据长度 = `c*h*w`；`cap` 是 `data` 的元素容量，走表调度时形状由 `nnc_net_run` 回写、用它校验不越界（`API.md` §4.1）。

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

### 6.1 走表调度时的稀疏表示

- 特征 `(num,C)` → 张量 `{data=f32, c=C, h=num, w=1}`；坐标 `(num,2) u16 x/y` → 张量 `{data=u16, c=1, h=num, w=2}`。
- ctx 内坐标**双缓冲** `sparseCoordBuf[2][NNC_SPARSE_ROWS_MAX*2]`：输入在槽 `sparseSel^1`，输出写槽 `sparseSel`，
  每个稀疏层后翻转。strided 卷积边算边读输入坐标，入/出坐标不能同块。
- 规则表 `sparseNumPerLoc[9]` / `sparsePair[9*ROWS*2]` / `sparsePairOff[10]` 只由 `NNC_OP_SPARSE_BUILD` 产出；
  数值卷积不消费规则表（自带格映射），与 301 用例的直调路径一致。
- 张量形状逐层由 `nnc_net_run` 回写；调用方只绑 `data` 与 `cap`（见 `API.md` §4.1）。

## 7. 对齐

- 进 NEON 的缓冲 64 B 对齐（`NNC_ALIGNED`），指针入口 `NNC_ASSUME_ALIGNED16(p)`。
- `Nnc_Ctx_t` 内的大数组本身带 `aligned(64)`，因此 `static NNC_ALIGNED Nnc_Ctx_t gNnc;` 即可满足。
- 目标工具链带 `-mstrict-align`：`vld1q_f32` 在未对齐时会被编译器拆成标量指令静默退化，对齐不是优化而是正确性前提。

## 8. 整网算子表（`msrv2_pp64_ch2d_veltrunk_gt548_normal`）

目标模型 backbone 是 `BaseBEVBackbone`（稠密 `nn.Conv2d`+BN），**不含 spconv 层**；稀疏算子是等价对照实现，不在这张表里。
层序以模型代码与 `golden/net/weights.meta` 为准，共 **31 个 op**：

```
[0] pillarize  [1] vfe(12→32)  [2] attention(原地)  [3] scatter → (32,80,200)
blk0 : [4] k3s2 prepad1 32→64 (40,100)   [5..7]  k3s1 pad1 64→64
blk1 : [8] k3s2 prepad1 64→64 (20,50)    [9..13] k3s1 pad1 64→64
blk2 : [14] k3s2 prepad1 64→64 (10,25)   [15..19] k3s1 pad1 64→64
deblock: [20] k1 1x1 conv2d 64→64 (40,100)   [21] convtranspose k2 20x50→40x100   [22] convtranspose k4 10x25→40x100
[23] concat(deblock0,1,2) → (192,40,100)
head : [24] shared k3s1 pad1 192→64   [25] trunk k3s1 pad1 64→64
       [26] hm 1x1 →1ch  [27] reg 1x1 →2ch  [28] vel 1x1 →2ch   (无 ReLU)
[29] concat(hm, reg, vel) → logits (5,40,100)
[30] decode_nms_ellipse → ctx->det
```

**空间尺寸**：scatter 80×200 → blk0 40×100 → blk1 20×50 → blk2 10×25；三个 deblock 都上采样回 **40×100**，
head 全程工作在 40×100（`OUT_SIZE_FACTOR=2`，解码 `x_step=2 m, y_step=1 m`）。

### 8.1 buf 分配（16 个，数据内存由调用方提供，共 12.8 MiB）

| buf | backbone 阶段 | head 阶段复用 | 容量（元素） |
|---|---|---|---|
| 0 | 点云 `(N,6)`（外部数据） | — | N×6 |
| 1 | vfe / attention 输出 `(32, M)` | — | 3096×32 |
| 2 | scatter 出口 `(32,80,200)` | — | 512 000 |
| 3 | blk0_l0 出 / l1 入 `(64,40,100)` | — | 256 000 |
| 4 | blk0 奇数步 / blk0 出口 / deblock0 入 / blk1_l0 入 | — | 256 000 |
| 5 | blk0_l2 出 / l3 入 | hm 输出 `(1,40,100)` | 256 000 |
| 6 | blk1 偶数步 | reg 输出 `(2,40,100)` | 64 000 |
| 7 | blk1 奇数步 / blk1 出口 / deblock1 入 | vel 输出 `(2,40,100)` | 64 000 |
| 8, 9 | blk2 偶/奇数步（出口 9） | — | 16 000 |
| 10, 11, 12 | deblock0 / 1 / 2 出口 `(64,40,100)` | 11 复用为 head_shared 出 / trunk 入 | 256 000 |
| 13 | — | concat 出口 `(192,40,100)` | 768 000 |
| 14 | — | head_trunk 输出 `(64,40,100)` | 256 000 |
| 15 | — | logits `(5,40,100)` | 20 000 |

同一 buf 在不同 op 中形状不同，靠 `nnc_net_run` 的形状回写衔接（`API.md` §4.1）。
`verify/nnc_net_ops.c` 的 `netConv[24]` 表即此分配的实现，`netNode[16]` 是对拍节点。
