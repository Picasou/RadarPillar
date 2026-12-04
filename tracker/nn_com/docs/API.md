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
| `buf[16]` | 张量缓冲，`Nnc_Tensor_t {f32_t* data; c,h,w;}`，`data` 须 64 B 对齐 |
| `ops[64]` / `opNum` | 算子表（§5） |
| `param` | 参数表：`conv[64]` / `vfe[4]` / `attn[4]` / `dec[4]`，由 `Nnc_OpEntry_t.param` 索引 |
| `pillar[3096]` / `pillarNum` | pillarize 输出，vfe/scatter 输入 |
| `det[40]` / `detNum` | decode 输出 |
| 其余 | 内部工作区（`cellToPillar`、`attn*`、`im2col`、`convOut`、`cand`、`sparseMapIn/Out`），调用方不碰 |
| `vfeWt` / `vfeFeat` / `vfeOut` | NEON VFE 的转置权重（12×32）、逐柱特征与线性输出 |
| `attnWt` | NEON attention 的转置线性权重（qkv/out/ff1/ff2 共 6144 f32） |
| `im2col` 复用 | attention 借它作 `m×D` 中间区，convtranspose 借它作 `(Cout,Cin)` 权重重排区；两者与 conv2d 不并发 |

工作区容量由 `nnc_cfg.h` 决定：`NNC_IM2COL_COLS=64`、`NNC_IM2COL_CIN_MAX=192`、`NNC_CONV_COUT_MAX=128`、
`NNC_ATTN_MAX_M=1024`（`-DNNC_ATTN_MAX_M=` 可覆盖，库与调用方必须同值）、`NNC_MAX_PILLARS=3096`。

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

## 4. 算子表

```c
typedef struct {
    Nnc_OpId_t op;
    u16_t in[3];   /* 输入 buf id, 未用填 NNC_BUF_NONE */
    u16_t out;     /* 输出 buf id */
    u16_t param;   /* 参数块 id */
} Nnc_OpEntry_t;
```

`nnc_net_run` 的取参约定：

| op | in[0] | in[1] | out | param |
|---|---|---|---|---|
| `NNC_OP_PILLARIZE` | 点云张量 `{h=N, w=6}` | — | `NNC_BUF_NONE` | — |
| `NNC_OP_VFE` | 点云张量 | — | `{c=32,h=M,w=1}` | `vfe[i]` |
| `NNC_OP_ATTENTION` | `{c=D,h=M}`，原地写回 | — | 可填 `in[0]` | `attn[i]` |
| `NNC_OP_SCATTER` | `{c=C,h=M,w=1}` | — | `{c=C,h=H,w=W}` | — |
| `NNC_OP_CONV2D` | `{c=Cin,h=H,w=W}` | — | 输出张量 | `conv[i]` |
| `NNC_OP_CONVTRANSPOSE2D` | 同上 | — | 同上 | `conv[i]` |
| `NNC_OP_ADD` | `a` | `b` | 同形 | — |
| `NNC_OP_CONCAT` | `in[0..2]` 依次 | | 拼接输出 | — |
| `NNC_OP_DECODE_NMS` | `{c=5,h=H,w=W}` | — | `NNC_BUF_NONE`，写 `ctx->det` | `dec[i]` |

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

报告 `verify/report_<arch>.txt`，每行 `算子 / 用例 / max_abs / 通过数 / PASS`，末行汇总。

## 7. 构建

```
make ARCH=x86_64              # build/x86_64/{libnnc.a, nnc_test, nnc_bench}
make ARCH=aarch64             # build/aarch64/
make ARCH=x86_64 run          # -> verify/report_x86_64.txt
make ARCH=aarch64 run         # qemu-aarch64-static -cpu cortex-a53 -L <sysroot>
make ARCH=aarch64 scan        # 禁用指令扫描 (只扫本库产物)
```

`src/ref` 全部 `-ffp-contract=off`；`src/neon` 保持默认。aarch64 flags 额外带
`-mno-outline-atomics -mbranch-protection=none`（GCC 12 拼写，见 `nn_com.mak` 注释）。
