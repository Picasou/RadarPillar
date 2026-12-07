# nn_com API

> 纯 C 推理算子库。所有对外符号 `nnc_` 前缀，返回 `u8_t`（`TRUE`/`FALSE`），失败置 ctx 为 Fault。
> 无全局大数组：工作区全部在 `Nnc_Ctx_t` 内，调用方 `static NNC_ALIGNED Nnc_Ctx_t gNnc;` 后传入。

## 1. 上下文

```c
static NNC_ALIGNED Nnc_Ctx_t gNnc;

nnc_init(&gNnc);            /* 清零, state=Ready */
/* 填 gNnc.buf[0..15] / gNnc.ops / gNnc.param / gNnc.opNum */
nnc_net_run(&gNnc);         /* 顺序执行算子表, 任一失败 -> state=Fault 且不再执行 */
```

| 成员 | 用途 |
|---|---|
| `buf[16]` | 张量缓冲，`Nnc_Tensor_t {f32_t* data; c,h,w; cap;}`，`data` 须 64 B 对齐；`cap` 是 `data` 的元素容量（§4.1） |
| `ops[64]` / `opNum` | 算子表（§4） |
| `param` | 参数表：`conv[64]` / `vfe[4]` / `attn[4]` / `dec[4]` / `ell[4]`（ellipse 解码）/ `sparse[32]`（稀疏调度），由 `Nnc_OpEntry_t.param` 索引 |
| `pillar[3096]` / `pillarNum` | pillarize 输出，vfe/scatter 输入 |
| `det[40]` / `detNum` | decode 输出（circle 与 ellipse 共用） |
| `sparseCoordBuf[2][3096*2]` | 稀疏调度的层间坐标双缓冲（u16 x/y），`sparseSel` 选当前输出槽 |
| `sparseNumPerLoc[9]` / `sparsePair[27864*2]` / `sparsePairOff[10]` | `NNC_OP_SPARSE_BUILD` 的规则表输出 |
| `sparseSel` / `sparseHasCoord` / `sparseNum` | 稀疏层间状态：输出槽选择、是否有可继承坐标、可继承的行数；每次 `nnc_net_run` 入口复位 |
| `suppressed[4096]` | NMS 抑制标记（circle / ellipse 共用，移出栈以控制栈深） |
| 其余 | 内部工作区（`cellToPillar`、`attn*`、`im2col`、`convOut`、`cand`、`sparseMapIn/Out`），调用方不碰 |
| `vfeWt` / `vfeFeat` / `vfeOut` | NEON VFE 的转置权重（12×32）、逐柱特征与线性输出 |
| `attnWt` | NEON attention 的转置线性权重（qkv/out/ff1/ff2 共 6144 f32） |
| `im2col` 复用 | attention 借它作 `m×D` 中间区，convtranspose 与稀疏卷积借它作 `(Cout,Cin)` 权重重排区；互不并发 |

工作区容量由 `nnc_cfg.h` 决定：`NNC_IM2COL_COLS=64`、`NNC_IM2COL_CIN_MAX=192`、`NNC_CONV_COUT_MAX=128`、
`NNC_ATTN_MAX_M=512`（`-DNNC_ATTN_MAX_M=` 可覆盖，库与调用方必须同值）、`NNC_MAX_PILLARS=3096`、
`NNC_SPARSE_ROWS_MAX=3096`、`NNC_SPARSE_PAIR_MAX=9*3096`。`sizeof(Nnc_Ctx_t)` = **1,456,320 B（1.39 MiB）**，
分区占比见 `PERF.md`。

**容量限制**：`NNC_ATTN_MAX_M=512` 小于 `NNC_MAX_PILLARS=3096`，柱数超过 512 时 `nnc_attention` 返回 FALSE、
整网置 Fault（不越界写）。目标数据集 testing 最大 347 柱、training 最大 409 柱，不触发；
换数据集须先确认最大柱数，必要时用 `-DNNC_ATTN_MAX_M=` 重编（attn 工作区随 M 线性）。

## 2. 调用关系

```
nnc_pillarize ──> ctx->pillar
                     ├──> nnc_vfe ──> feat[M][32]
                     │                    └──> nnc_attention (原地)
                     └──> nnc_scatter(feat) ──> (32,80,200)
nnc_conv2d / nnc_convtranspose2d / nnc_concat / nnc_add ──> backbone/deblock/head
nnc_decode_nms(logits) ──> ctx->det
```

## 3. 算子

签名与约束见 `include/nnc_ops.h` 的注释块（每个对外函数都有）。补充要点：

### 3.1 nnc_conv2d

- `pad_total = prepad + pad`，两者都是零填充，`Hout = (H + 2*pad_total - K)/s + 1`。
  目标模型里 stride-2 卷积是 `ZeroPad2d(1)+Conv2d(k3,s2,p0)` → `prepad=1,pad=0`；
  stride-1 卷积是 `Conv2d(k3,s1,p1)` → `prepad=0,pad=1`。
- 权重 `(Cout,Cin,Kh,Kw)`，PyTorch 原生；`b` 是 **BN 折叠后** 的 bias（`b' = (bias - mean)*s + beta`，无卷积 bias 时 `bias=0`）。
- 折叠后语义 = `relu(conv(x, W') + b')`；`relu=0` 时只做 `conv+b'`（head 的三个 1×1 final 用）。
- 累积：im2col 列序 `(cin, kh, kw)`，GEMM 按 k 升序累加，逐次乘加不融合。
- 分块：按 **输出行 × 64 列** 分块（`NNC_IM2COL_COLS`），im2col 缓冲 442 KiB 覆盖最大层（Cin=192）。

### 3.2 nnc_convtranspose2d

- 只覆盖 `k == s`（2 或 4），块间不重叠：`out[c][h*k+r][w*k+c]`。
- 权重 `(Cin,Cout,K,K)` —— 注意与 conv2d 的通道序相反，这是 PyTorch `ConvTranspose2d` 原生布局。

### 3.3 nnc_vfe

- 12 维特征 `[x,y,z,dop_x,dop_y,rcs, x-mean, y-mean, z-mean, x-cx, y-cy, z-cz]`。
- pad 行（`i >= n`）整行特征为 0，线性层无 bias → 其 raw 输出恒 0。
  所以 `max` 的初值取 `n<16 ? 0 : -FLT_MAX`，最后统一 `+b'` 再 ReLU —— 与 torch「先 ReLU 再 max（含 pad 行）」逐位等价。
- `w` 是 `(Cout,Cin)` 折叠权重（`W' = W * γ/√(var+eps)`），`b' = β - μ*s`。

### 3.4 nnc_attention

- 单头、`D=32`、`F=32`、`lnEps=1e-5`、GELU 用精确 erf 版。
- 权重为 PyTorch 原生布局，`wqkv` 按 `MultiheadAttention.in_proj_weight` 的 `[Wq; Wk; Wv]` 顺序取（`3D×D`）。
- 行流式 softmax，不物化 `M×M`；`M ≤ NNC_ATTN_MAX_M`。

### 3.5 nnc_decode_nms

- 输入 `logits (5,H,W)` = `[hm(1), reg_dx, reg_dy, vel_vx, vel_vy]`，hm 为 objectness（classless, `hm=1`）。
- `x = (w + reg_dx)*x_step + x_min`，`y = (h + reg_dy)*y_step + y_min`。
- 分数 `sigmoid(hm) > score_thres`，范围 `x∈[limMinX,limMaxX] ∧ y∈[limMinY,limMaxY]`。
- 排序：分数降序、同分 cell 升序；NMS：`wx*dx² + wy*dy² <= nms_thres` 抑制；保留前 `post_max` 个。
- 输出 `Nnc_Det_t {x,y,vx,vy,score}`。

### 3.6 nnc_sparse_build

- 输入坐标 `(num,2)` 的 `u16 x/y`，**允许任意行序**，重复坐标返回 FALSE。
- 先按 `(y*W+x)` 升序排序去重（格 → 排序行号的直接索引表），再对 `k×k` 个 offset
  生成 `(in_idx, out_idx)` 对。`kv = ky*3 + kx`，`kv0`（左上）= 输入在输出左上。
- `subm=1`：要求 `s=1`，活跃集 = 输入活跃集，`numOut=num`；**9 个 offset 全量生成**
  （spconv Native 只生成一半靠 CUDA kernel 反向复用，C 侧不学）。
- `subm=0`：输出活跃集 = 所有输入格经 9 个 offset 可达格的并集（stride 2 只取对齐格，
  含 `pad=1` 的边界），坐标按 `(y*Wout+x)` 升序。
- 输出：`outCoords (numOut,2)`、`numPerLoc[9]`、`pair (total,2)`（kv 主序）、`pairOff[10]`。
  每个 kv 内 pair 按输入排序行号升序；对拍只要求 pair 集合相等（行序不要求）。
- `Hout=(H+2*pad-3)/s+1`，`Wout` 同理；`H*W` 与 `Hout*Wout` 受 `NNC_SPARSE_CELL_MAX=16000` 限制。

### 3.7 nnc_sparse_subm

- 语义 = `SubMConv2d(3,3,stride=1,padding=1)`，BN 已折叠，可选 ReLU。
- 输入 `in (num,cin)`、`coords (num,2)`，行序任意但须唯一；输出 `out (num,cout)`，
  `outCoords = 输入坐标`，**行序 = 输入行序**（spconv SubM 保持输入行序）。
- 算法：每个 offset 把权重展平成 `(cout,cin)` 连续块，对每个输入行 gather 后走
  `nnc_gemm_ref`（n=1），scatter-add 到目标输出行；最后 `+bias` 与 ReLU。
- 9 个 offset 全量参与；权重 `p->wgt (cout,cin,3,3)`，bias `p->bias[cout]`。

### 3.8 nnc_sparse_strided

- 语义 = `SparseConv2d(3,3,stride=2,padding=1)`，其余同 SubM。
- 输出活跃集与坐标由规则表并集生成，按 `(y*Wout+x)` 升序；
  `Hout=(H+2-3)/2+1`，即 80→40、200→100（网格仍按调用方给的 `h/w` 画布算边界）。
- `numOut` 由数据决定，调用方须按 `≤9*num` 给足 `out` 与 `outCoords` 容量。

### 3.9 nnc_sparse_to_dense

- `in (num,C)` + `coords (num,2)` → `out (C,H,W)`，先整体清零再逐行写
  `out->data[c*H*W + y*W + x]`；坐标越界返回 FALSE。

### 3.10 nnc_sparse_from_dense

- `in (C,H,W)` + `coords (num,2)` → `out (num,C)`，行序 = 坐标表行序。
- 活跃集 **按坐标表继承**，不按特征非零判定（BN+ReLU 后活跃格可能全零）。

### 3.11 nnc_decode_nms_ellipse

- 对应 `pcdet/models/model_utils/centernet_utils.py` 的 `velocity_ellipse_nms`
  （`msrv2_pp64_ch2d_veltrunk_gt548_normal.yaml`：`NMS_TYPE=velocity_ellipse`）。circle 版 `nnc_decode_nms` 语义不变。
- 候选收集与 circle 相同：`sigmoid(hm) > scoreThres`，`x/y ∈ [limMin, limMax]`（闭区间）。
- 排序：分数降序，**同分按 cell 降序**——对应 numpy `scores.argsort()[::-1]`
  （默认 stable 升序再反转，同分组内索引降序；实测确认）。注意 circle 是同分 cell **升序**。
- 胜者速度 `speed = sqrt(vx²+vy²)`：`speed` 非有限、`== 0` 或 `< minSpeed` → 回退圆形，
  `dx²+dy² <= fallbackR²` 抑制；否则把偏移旋转到胜者速度坐标系，
  `(u/(ellLen/2))² + (v/(ellWid/2))² <= ellThres` 抑制。只抑制排序中排在其后的候选。
- 仅存活者发起抑制（A 抑制 B 后，B 不再抑制 C）。保留前 `postMax` 个。
- 参数合法性同 PyTorch：`ellThres/ellLen/ellWid/fallbackR` 有限且 `> 0`，`minSpeed >= 0`；否则返回 FALSE。
- 精度：候选与排序 FP32；`u/v` 的归一化在 **double** 中完成（numba 里 `inv_len` 是 float64 标量）。
- 目标模型参数：thresh 1.5、长轴 5.0、短轴 2.0、minSpeed 0.5、fallbackR 1.0、postMax 40。

## 4. 算子表

```c
typedef struct {
    Nnc_OpId_t op;
    u16_t in[3];   /* 输入 buf id, 未用填 NNC_BUF_NONE */
    u16_t out;     /* 输出 buf id, 无输出填 NNC_BUF_NONE */
    u16_t param;   /* 参数块 id, 指向 Nnc_Ctx_t.param 内同类型表 */
} Nnc_OpEntry_t;
```

`nnc_net_run` 的取参约定：

| op | in[0] | in[1] | in[2] | out | param |
|---|---|---|---|---|---|
| `NNC_OP_PILLARIZE` | 点云张量 `{h=N, w=6}` | — | — | `NNC_BUF_NONE` | — |
| `NNC_OP_VFE` | 点云张量 | — | — | `{c=32, h=容量, w=1}` → 回写 `h=pillarNum` | `vfe[i]` |
| `NNC_OP_ATTENTION` | `{c=D,h=M}`，原地写回 | — | — | `NNC_BUF_NONE` | `attn[i]` |
| `NNC_OP_SCATTER` | `{c=C,h=M,w=1}` | — | — | `{c=C,h=H,w=W}`（调用方给，画布不推导） | — |
| `NNC_OP_CONV2D` | `{c=Cin,h=H,w=W}` | — | — | 形状自动推导 | `conv[i]` |
| `NNC_OP_CONVTRANSPOSE2D` | 同上 | — | — | `{Cout, H*k, W*k}` 自动推导 | `conv[i]` |
| `NNC_OP_ADD` | `a` | `b` | — | 同形（调用方给） | — |
| `NNC_OP_CONCAT` | `in[0..2]` 依次，遇 `NNC_BUF_NONE` 止 | | | `{ΣCi, H, W}` 自动推导 | — |
| `NNC_OP_DECODE_NMS` | `{c=5,h=H,w=W}` | — | — | `NNC_BUF_NONE`，写 `ctx->det` | `dec[i]` |
| `NNC_OP_DECODE_NMS_ELLIPSE` | `{c=5,h=H,w=W}` | — | — | `NNC_BUF_NONE`，写 `ctx->det` | `ell[i]` |
| `NNC_OP_SPARSE_BUILD` | 坐标 `{h=num, w=2}`（u16） | — | — | `NNC_BUF_NONE`，写规则表 | `sparse[i]` |
| `NNC_OP_SPARSE_SUBM` / `NNC_OP_SPARSE_STRIDED` | 特征 `{c=Cin, h=num, w=1}` | 坐标 `{h=num, w=2}`，或 `NNC_BUF_NONE` 继承 | — | `{Cout, numOut, 1}` 自动推导 | `sparse[i]` |
| `NNC_OP_SPARSE_TO_DENSE` | 特征 `{c=C, h=num, w=1}` | 坐标，或 `NNC_BUF_NONE` 继承 | — | `{C, H, W}`：`h/w` 调用方给（目标画布），`c` 回写 | `sparse[i]`（用 `h/w` 以外字段时可填 0） |
| `NNC_OP_SPARSE_FROM_DENSE` | 稠密 `{c=C,h=H,w=W}` | 坐标，或 `NNC_BUF_NONE` 继承 | — | `{C, num, 1}` 自动推导 | — |

### 4.1 形状回写与容量 `cap`

- 调用方只需给每个 buf 绑定 `data` 与 **`cap`（元素容量）**；vfe / conv / convtranspose / concat / 稀疏各分支
  在执行前由输入形状与层参数推导输出形状，校验 `c*h*w <= cap` 后回写 `out->c/h/w`，下游 op 直接读。
  因此同一个 buf 可在不同 op 中呈现不同形状（整网表里 buf 3..9 在 backbone 阶段是特征图，head 阶段复用为 hm/reg/vel）。
- **兼容规则**：`cap == 0` 表示调用方未声明容量，此时以 *当前* `c*h*w` 为容量——推导出的形状必须与调用方填的一致，
  与引入 `cap` 之前的旧行为完全相同。
- 容量不足、形状无法推导（`hout/wout == 0`）、`data == NULL` 一律返回 FALSE 并置 Fault，不写任何数据。

### 4.2 稀疏调度的层间坐标继承

- 稀疏特征用 `{c=C, h=num, w=1}` 表示 `(num,C)`；坐标用 `{c=1, h=num, w=2}`，`data` 为 `u16 x/y`。
- `in[1] != NNC_BUF_NONE`：本层坐标显式给定，net_run 把它拷入 ctx 的坐标输入槽。
- `in[1] == NNC_BUF_NONE`：继承**上一稀疏层**的输出坐标（已在输入槽），要求行数与该层输出一致，否则 Fault。
  典型链：l0 给坐标（strided），l1..lN 全部继承（subm）。
- `NNC_OP_SPARSE_BUILD` 是**旁路算子**：只产出规则表（`sparseNumPerLoc` / `sparsePair` / `sparsePairOff`）与
  规范序坐标，**不参与坐标链**——规范序与特征行序无关，不能作为下一层的输入坐标。
- `NNC_OP_SPARSE_TO_DENSE` 之后坐标链作废（不再是稀疏张量）；`FROM_DENSE` 之后可继续继承（坐标即其输出行序）。
- 层间状态（`sparseSel` / `sparseHasCoord` / `sparseNum`）在每次 `nnc_net_run` 入口复位。

### 4.3 Fault 语义

- `opNum > NNC_MAX_OPS`、op 未知（超出 `Nnc_OpId_t`）、param 越界、buf id 非法（非 `NNC_BUF_NONE` 且 `>= NNC_NUM_BUF`）、
  算子返回 FALSE → 立即停止，`state = Nnc_State_Fault`，**其后的 op 不再执行**。
- `state != Ready` 时 `nnc_net_run` 直接返回 FALSE；`nnc_init` 可把 Fault 的 ctx 复位为 Ready
  （注意 `nnc_init` 同时清空 `buf[].data`，须重新绑定）。
- 参数越界检查在读参数块**之前**进行，不会越界访问 `ctx->param`。
- `verify/nnc_net_sched.c` / `nnc_net_robust*.c` 逐条覆盖上述路径。

稀疏算子（`NNC_OP_SPARSE_*`）的 ref 实现已就绪；`nnc_net_run` 的稀疏调度尚未接线
（需要参数块与坐标缓冲区，第 4 步补），当前仍返回 FALSE。

## 5. 对拍用例格式（golden）

- `verify/cases.txt`：一行一个用例 `op <prefix>`，空行与 `#` 忽略。
- `<prefix>` 对应 `<prefix>.meta` 与 `.in.bin`；浮点用例另有 `.out.bin` / `.w.bin`，
  稀疏用例另有 `coords.bin` / `out_coords.bin` / `num_per_loc.bin` / `pairs.bin` / `pair_off.bin`（见 §5.2）。
  也接受「目录」写法：`op golden/conv2d/block0_l0`（目录存在时取 `<dir>/<basename>` 作前缀）。
- `.meta` 扁平文本 `key v1 v2 ...`，`#` 开头为注释。`strtod` 解析，`op` 为字符串。

公共键：

```
op conv2d                       # 算子名
shape_in 1 64 40 100            # 每 4 个整数一组, 可重复多组 (add/concat 用)
shape_out 1 64 40 100
dtype f32
tol_abs 1e-05                   # 负数 = 极端值用例, 只验 NaN/Inf 分类
tol_rel 1e-04
```

各算子专用键：

| op | 键 |
|---|---|
| conv2d / convtranspose2d | `k s prepad pad relu` |
| attention | `ffn`（FFN 宽度）；`shape_in 1 <D> <M> 1` |
| decode_nms | `hm score_thres nms_thres nms_wx nms_wy post_max x_step y_step x_min y_min limit_min <x> <y> limit_max <x> <y>` |
| decode_nms_ellipse | `hm score_thres post_max x_step y_step x_min y_min limit_min <x> <y> limit_max <x> <y> ell_thresh ell_len ell_wid ell_min_speed ell_fallback_r`（清单 `verify/cases_ellipse.txt`） |
| sparse_build | `k stride pad subm grid <H> <W> grid_out <Ho> <Wo> n_in <n> n_out <n> order sorted_yw pair_layout kv_major_sorted` |
| sparse_subm / sparse_strided / sparse_chain | `k stride pad subm relu grid <H> <W> order sorted_yw` |
| sparse_to_dense | `grid <H> <W> out_mode dense\|sparse` |
| sparse_from_dense | `grid <H> <W> active_from coords` |

### 5.1 `.in.bin` / `.w.bin` / `.out.bin` 布局（小端、C 序；未注明者 f32）

| op | in.bin | w.bin | out.bin |
|---|---|---|---|
| `conv2d` | `(Cin,H,W)` | `(Cout,Cin,K,K)` 后接 `b[Cout]` | `(Cout,Hout,Wout)` |
| `convtranspose2d` | `(Cin,H,W)` | `(Cin,Cout,K,K)` 后接 `b[Cout]` | `(Cout,H*K,W*K)` |
| `add` | `a` 后接 `b`，各 `(C,H,W)` | — | `(C,H,W)` |
| `concat` | 各输入依次拼接 | — | `(ΣCi,H,W)` |
| `attention` | `(M,D)` | `wqkv,bqkv,wout,bout,ln1w,ln1b,wff1,bff1,wff2,bff2,ln2w,ln2b` 依次 | `(M,D)` |
| `vfe` | pillar blob（见下，payload = voxels `[M][16][6]`） | `(32,12)` 后接 `b[32]` | `(M,32)` |
| `pillarize` | 点云 `(N,6)` | — | pillar blob（payload = voxels） |
| `scatter` | pillar blob（payload = feat `[M][C]`） | — | `(C,H,W)`，H/W 取 `shape_out[2..3]` |
| `decode_nms` | logits `(5,H,W)` | — | `u32 num` 后接 `f32[num][5]`（x,y,vx,vy,score） |
| `decode_nms_ellipse` | logits `(5,H,W)` | — | 同 `decode_nms`；速度可为 NaN/Inf（异常速度用例，原样输出） |
| `sparse_build` | `f32 (num,2)` 输入坐标（整数以 f32 存） | — | 见 §5.2：`out_coords.bin` / `num_per_loc.bin` / `pairs.bin` / `pair_off.bin` |
| `sparse_subm` / `sparse_strided` / `sparse_chain` | `in.bin` feat `f32 (num,cin)`；`coords.bin` `u16 (num,2)` | `(cout,cin,3,3)` 后接 `b[cout]` | `out.bin f32 (numOut,cout)`；`out_coords.bin u16 (numOut,2)` |
| `sparse_to_dense` | `in.bin f32 (num,C)`；`coords.bin u16 (num,2)` | — | `out_mode dense`：`(C,H,W)`；`out_mode sparse`：只存活跃行 `f32 (num,C)`，行序 = coords |
| `sparse_from_dense` | `in.bin f32 (C,H,W)`；`coords.bin u16 (num,2)` | — | `f32 (num,C)`，行序 = coords |

`shape_in` 可写成多行（`add` 每个输入一行），解析时逐行累积，最多 8 组。

**pillar blob**：

```
u32 m              # 柱数
u32 elemBytes      # 每柱载荷字节数 (vfe: 16*6*4=384; scatter: C*4)
f32 payload[m][elemBytes/4]
u16 coord[m][2]    # (x_idx, y_idx)
u16 n[m]           # 每柱有效点数
```

vfe 用例里 blob 的 payload 直接当点云用：第 `m` 柱第 `i` 点的索引是 `m*16+i`，因此与 torch 的
`voxels / voxel_num_points / voxel_coords` 一一对应，无需重跑 pillarize。

### 5.2 稀疏用例布局

`sparse_build`（规则表，整数）：

```
in.bin          f32 (num,2)      # 输入坐标 x,y, 行序任意
out_coords.bin  u16 (numOut,2)   # 规范行序, 按 (y*Wout+x) 升序
num_per_loc.bin u32 [9]          # 每个 kv 的 pair 数
pairs.bin       u32 (total,2)    # kv 主序; 每项 (in_idx, out_idx), 相对排序后的行号
pair_off.bin    u32 [10]         # kv 段起始, pair_off[9] = total
```

`sparse_subm` / `sparse_strided` / `sparse_chain`（数值）：

```
in.bin          f32 (num,cin)     # 特征, 与 coords 同行序
coords.bin      u16 (num,2)       # 输入坐标 x,y, 行序任意 (唯一)
w.bin           f32 (cout,cin,3,3) 后接 f32 b[cout]   # BN 已折叠
out.bin         f32 (numOut,cout)
out_coords.bin  u16 (numOut,2)    # subm: 行序 = 输入行序; strided: 按 (y*Wout+x) 升序
```

`grid <H> <W>` 是**输入**画布尺寸（spconv `SparseConvTensor` 的 spatial shape），
链式用例中后续层仍沿用 80×200 画布，因此 `Hout/Wout` 按该画布计算（如 40×100、20×50）。

`sparse_to_dense` / `sparse_from_dense`：坐标 `u16 (num,2)` 与特征同序；
`grid` 给稠密网格 `H W`；`sparse_to_dense` 的 `out_mode sparse` 只在活跃坐标处比特征。

### 5.3 整网用例布局（`golden/net/`，第 4 步）

由 `tools/export/nnc_export_net.py` 导出（复用 `nnc_export_golden.py` 的数据路径、BN 折叠与 hook，不改既有 301 用例）。

```
weights.bin                        # 所有折叠权重与 bias 拼成一个 f32 数组
weights.meta                       # seg <name> <off> <cnt>          每段偏移/长度 (f32 元素)
                                   # layer <name> <kind> <k> <s> <prepad> <pad> <relu> <cin> <cout> 0 0
                                   # vfe_cin vfe_cout attn_d attn_f attn_ln_eps
                                   # dec_hm dec_score_thres dec_post_max dec_x_step dec_y_step dec_x_min dec_y_min
                                   # dec_limit_min <x> <y> dec_limit_max <x> <y>
                                   # ell_thresh ell_len ell_wid ell_min_speed ell_fallback_r
frame_<id>.pts.bin                 # 点云 (N,6) f32 = 范围掩膜前的 pts6 (C 侧 pillarize 自己过滤)
frame_<id>.ref.bin                 # 关键节点参考拼接成一个 f32 数组
frame_<id>.meta                    # frame / split / n_pts / tol_abs / tol_rel
                                   # node <name> <off> <c> <h> <w>   节点在 ref.bin 中的偏移与形状
                                   # shape_out 1 1 <n> 5 / n_dets <n>
frame_<id>.det.bin                 # u32 num 后接 f32[num][5]: PyTorch 整网 + velocity_ellipse NMS 的检测框
```

对拍节点（16 个，按整网执行序）：`vfe_out attn_out scatter blk0 blk1 blk2 deblock0 deblock1 deblock2 concat
head_shared head_trunk hm reg vel logits`。帧清单 `verify/cases_net.txt`：
`frame <id> <split> <n_pts> <n_pillars>`。

## 6. 判定（SPEC §8）

| 项 | 判定 |
|---|---|
| 整数（柱数、坐标、点数、检测数） | 逐位相等 |
| 稀疏 `out_coords` / `num_per_loc` / `pair_off` | 逐位相等 |
| 稀疏 `pairs` | 每个 kv 内 `(in_idx,out_idx)` 集合相等，行序不要求 |
| FP32 vs GPU golden | `|d| <= 1e-5 + 1e-4*|ref|` |
| FP32 vs 同设备 golden | `|d| <= 1e-5 + 1e-5*|ref|` |
| NEON vs ref（qemu） | 同上 |
| `tol_abs < 0` | 只验 NaN / Inf 分类一致 |
| `sparse_to_dense`（`out_mode sparse`）/ `sparse_from_dense` | 只在活跃坐标处逐元素比对（特征可能全零，活跃集按坐标表） |
| `decode_nms_ellipse` | 检测框数量相等 + 同序逐项 `|d| <= 1e-5 + 1e-4*|ref|`；双方同为 NaN 或同号 Inf 视为相等 |
| 整网 backbone 中间节点（`vfe_out`…`concat`，12 个） | `|d| <= 1e-5 + 1e-4*|ref|`（同逐层 golden） |
| 整网 head 段（`head_shared`…`logits`，6 个） | `|d| <= 1e-4 + 1e-4*|ref|` |
| 整网最终输出 | 检测框数量相等 + 同序逐项 `|d| <= 1e-5 + 1e-4*|ref|` |
| 整网一次跑完 vs 分段跑 | logits 逐位相等 |

**整网 head 段容差的依据**：逐层 golden 的 `atol=1e-5` 对应单层舍入；整网端到端经 24 层卷积/BN 折叠/attention，
舍入误差随深度累积（实测中间节点 max_abs 从 7e-7 单调增长到 head_trunk 的 1.3e-5，两个真实帧各有 1 个元素达
1.2e-5 / 1.7e-5）。head 输出值域为 hm ~10、vel ~18，`atol=1e-4` 是 1e-5~1e-2 的相对量，远小于 score 阈值 0.2
的任何判定边界；最终一致性由 NMS 后检测框逐项匹配兜底（沿用逐层容差，实测最大偏差 1.5e-5）。

报告：`verify/report_<arch>.txt`（301 逐层），`verify/report_net_<arch>.txt`（整网各节），
每行 `节 / 用例 / 说明 / PASS|FAIL`，末行汇总。

## 7. 构建与验证

```
make ARCH=x86_64              # build/x86_64/{libnnc.a, nnc_test, nnc_bench, nnc_net_test}
make ARCH=aarch64             # build/aarch64/
make ARCH=x86_64 run          # -> verify/report_x86_64.txt            (301 逐层对拍)
make ARCH=aarch64 run         # qemu-aarch64-static -cpu cortex-a53 -L <sysroot>
make ARCH=x86_64 runnet       # -> verify/report_net_x86_64.txt         (整网对拍, 全部帧)
make ARCH=aarch64 runnet      # 同上, qemu; 默认只跑前 3 帧 (NET_FRAMES=3, 其余各节全跑)
make ARCH=aarch64 scan        # 禁用指令扫描 (只扫本库产物)
make ARCH=<arch> noalloc      # nm 确认 libnnc.a 不引用 malloc/free/calloc/realloc
make check                    # 一条命令全量: 双架构净构建(零告警) + 301 + NEON 92 + scan + noalloc + 整网
```

`make check`（`verify/run_check.sh`）任一步失败即非零退出，约 2 分钟。实测结果（2026-12-07）：
x86_64 净构建零告警、301/301/0 SKIP、整网 137/137；aarch64（qemu cortex-a53）净构建零告警、301/301、
NEON vs ref 92/92、指令扫描零命中、无动态内存分配、整网 117/117。

golden 的 `*.bin` 不入库。新工作树未重导/硬链接时：`nnc_test` 全部 SKIP（汇总 `SKIP N`），`nnc_net_test` 对缺失的用例
逐条记 `SKIP` 并以非零码退出（不崩溃；汇总行带 `SKIP N`），`make check` 两步都判失败。汇总行须同时满足 `FAIL 0, SKIP 0`。

**复跑整网对拍**（改了库代码后）：`cd tracker/nn_com && make check`。
**重导 golden**（换了 ckpt 或数据）：`python tools/export/nnc_export_net.py --ckpt <best.pth>`
（在仓库根目录执行，约 7 s；须先装好 pcdet 的编译产物与 spconv）。

`src/ref` 全部 `-ffp-contract=off`；`src/neon` 保持默认。aarch64 flags 额外带
`-mno-outline-atomics -mbranch-protection=none`（GCC 12 拼写，见 `nn_com.mak` 注释）。
