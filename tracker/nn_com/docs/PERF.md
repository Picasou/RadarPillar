# nn_com 性能（2026-12-04）

> **x86 数据，对 A53 无可迁移性。** x86 是 AVX2 + 乱序 + 大缓存，A53 是顺序双发射 + NEON + 小 SRAM。
> 下列数字只用于版本间相对比较；A53 的周期数必须上板实测（第 4 步）。

## 每算子（x86_64，ref 实现，gcc 11.4 -O2）

| 算子 | MAC | 访存字节 | 算术强度 | 时间 | 有效 GFLOPS |
|---|---:|---:|---:|---:|---:|
| gemm 64×200×576 | 7.37e6 | 6.60e5 | 11.2 | 3.00 ms | 4.92 |
| conv2d 32×80×200 k3s2 | 7.37e7 | 3.15e6 | 23.4 | 32.94 ms | 4.48 |
| conv2d 192×80×200 k3s1 | 1.77e9 | 1.68e7 | 105.2 | 846.87 ms | 4.18 |
| convT 64×40×100 k2s2 | 6.55e7 | 5.19e6 | 12.6 | 32.81 ms | 4.00 |
| attention M512 D32 | 1.99e7 | 2.62e5 | 76.0 | 7.28 ms | 5.47 |

ref 是纯标量实现，上表是**正确性基线**，不是优化目标。NEON 版本（第 2 步）应显著高于此。

## NEON 内核（第 2 步，2026-12-04）

> 本节只有**静态结构**与**理论**推断；qemu 的耗时不是性能数据，A53 实测留第 4 步。

### 微内核

- 4 行 × 8 列：8 个 `float32x4_t` 累加器 + 8 个 B 向量 + 2 个 A 向量 = 26 个 NEON 寄存器。
  8×8（16 累加器 + 16 B 向量）会超过 32 个寄存器，GCC 12.2 在 `-mstrict-align` 下大量
  `stp q`/`ldp q` 溢出，已实测弃用；4×8 无 q 溢出。
- 内层每个 k-block(8)：64 `fmla`（`vfmaq_laneq_f32`）+ 8 条 `ld1 {v.4s,v.4s}`（B 行）
  + 4 条 `ld1 {v.4s,v.4s}`（A 行）。`-mstrict-align` 下 `vld1q_f32` 会退化成 6 条标量指令，
  所以 A/B 行一律走 `vld1q_f32_x2`，写回走 `vst1q_f32_x2`（单条 `st1`）。
- N 尾：4×4 kernel（`vld1q_lane_f32` 取列，1..4 列共用）；M<4 与 N<4 的残余走标量。
- 理论下界：A53 单核 4 MAC/cycle，主块每 64 MAC 用 16 条 `fmla`，其余整数/访存指令可双发射隐藏。

### 各算子的 NEON 覆盖与收益判断

| 算子 | NEON 做法 | A53 预期收益 | 依据 |
|---|---|---|---|
| conv2d | im2col 标量 + 微内核 + bias/ReLU | 高（kernel-bound，约 3–4× vs ref） | 192ch 层 1.77 GMAC 占端到端大头 |
| convtranspose2d | 每个 (kh,kw) 一次 (Cout×Cin) 重排 + 整块 GEMM，再散写 | 高 | GEMM 占 cin·cout·k²·npix，散写只占 1/k² |
| vfe | 权重整帧转置一次，逐柱 [n×12]@[12×32] 走微内核，`vmaxq` 归约 | 中（每柱 MAC 少，但柱数多） | 每柱 16·32·12 = 6.1 kMAC，3000 柱 ≈ 18 MMAC |
| attention | QKV/out_proj/FFN 四个线性层整批走微内核；scores/AV 向量化；softmax/LN 保持 ref | 中 | 线性层约 6 MMAC@M=1024（M 为实际柱数，下同）；scores+AV 各 33.5 MMAC 已向量化 |

### 在 A53 上收益有限的部分（原因）

- **attention 的 softmax**：`expf` 是标量 libm 调用，M=1024 时约 1e6 次（次数随 M² 增长；目标数据集
  真实帧柱数最大 409，对应约 1.7e5 次），按每次 20–40 cycle
  估算约 20–40 Mcycle，向量化收益被它吃掉；换多项式近似 exp 会破坏与 ref 的 1e-5 判据，
  本轮不做。
- **decode_nms / pillarize / scatter / add / concat**：访存/标量逻辑为主，MAC 很少，本轮保持 ref；
  scatter 的逐柱写与 decode 的排序在 A53 上不是瓶颈。
- **attention 行内 M=1 的线性层**已被整批化绕开；若回退为逐行，M=1 在微内核里只能走标量尾。

### 第 2 步验收（qemu，正确性）

- `make ARCH=x86_64 run`：301 用例 **165 PASS / 0 FAIL**（136 SKIP 为稀疏，第 3 步）
- `make ARCH=aarch64 run`：同 165 PASS；另 **92 用例 neon vs ref 直接对拍全 PASS**
  （判据 `|d| <= 1e-5 + 1e-5*|ref|`，真实帧最大偏差 1.43e-6，合成 ±100 极端值 1.53e-5）
- `make ARCH=aarch64 scan`：`sdot|udot|fadd.8h|fmul.8h|fmla.8h|fcmla|fjcvtz|paciasp|bti` 零命中
- 两架构 clean build 零警告（`-Wall -Wextra -Werror=sign-compare -Werror=old-style-declaration`）

## 第 4 步：资源占用与栈（2026-12-07，编译期/静态测量）

> 本节是**静态占用**，与性能无关；A53 的耗时仍要上板测。数字由 `nnc_net_test` 的 audit 节与 `-fstack-usage` 得出。

### `sizeof(Nnc_Ctx_t)` = 1,456,320 B（1.39 MiB）

| 区 | 字节 | 占比 | 说明 |
|---|---:|---:|---|
| attn 工作区 | 346.0 KiB | 24.3% | `attnQkv[512×96]` + `attnKt[32×512]` + `attnVp[512×32]` + `attnRow` + `attnWt`；随 `NNC_ATTN_MAX_M` 线性 |
| im2col + convOut | 464.0 KiB | 32.6% | `im2col[64×1728]`（最大层 cin×k×k=1728）+ `convOut[128×64]` |
| 稀疏规则表 | 217.8 KiB | 15.3% | `sparsePair[9×3096×2]` u32 + `sparsePairOff` + `sparseNumPerLoc` |
| pillar | 133.0 KiB | 9.4% | 3096 × `Nnc_Pillar_t`（44 B） |
| det + cand | 96.8 KiB | 6.8% | 候选 4096 × 24 B |
| cellToPillar + sparseMap | 125.0 KiB | 8.8% | 16000 × (s32 + u16 + u16) |
| 稀疏坐标双缓冲 | 24.2 KiB | 1.7% | `sparseCoordBuf[2][3096×2]` u16 |
| 其余（param / ops / buf / vfe / suppressed） | ~15 KiB | 1.1% | |

**整网 buf（不在 ctx 内，调用方提供）**：16 个 buf 共 **13,404,288 B = 12.8 MiB**（f32），
其中 concat 出口 `(192,40,100)` 768 K 元素占最大头，分配表见 `LAYOUT.md` §8.1。

**对 SRAM 规划的影响**：ctx 1.39 MiB 在"< 1.9 MiB"的上限内，再加 12.8 MiB 的 buf 装不下。有 DDR 的板子上
ctx 可留 SRAM、整网 buf 放 DDR，或把 buf 按阶段分块流式复用（concat/deblock 段）；
**目标板 MAW0101-F2H 是 10 MB SRAM、无 DDR**，这条路走不通，见下方"F2H 可装性"。
attn 工作区由 `NNC_ATTN_MAX_M` 决定，默认已按真实最大柱数 409 配到 512（原 1024，668 KiB / 38.3%）：
元素数 `M×161 + 6144`（QKV 96 + Kt 32 + Vp 32 + Row 1 每行，另加 NEON 转置权重 6144），M=512 时 346 KiB。
若换到柱数更多的数据集须同步上调（`-DNNC_ATTN_MAX_M=`，每 1024 行 +644 KiB）。
稀疏规则表 218 KiB 只在用 `NNC_OP_SPARSE_BUILD` 时需要；目标模型是稠密 backbone，若确认不用稀疏链可裁掉。

### 栈（`-fstack-usage`，库内无递归）

| 函数 | x86_64 | aarch64 | 说明 |
|---|---:|---:|---|
| `nnc_attention_ref` | 1024 B | 1088 B | 5 个 32 元素局部数组；**A53 实际走 NEON 版** |
| `nnc_attention_neon` | — | 592 B | A53 真实路径 |
| `nnc_vfe_ref` | 288 B | 208 B | `vmax[32]` + `feat[12]` |
| `nnc_sparse_conv_ref` | 256 B (dynamic,bounded) | 240 B | 无 alloca；x86 gcc 对 switch 块作用域变量的标注，上界 256 |
| `nnc_net_run` | 256 B (dynamic,bounded) | 208 B | 同上 |
| `nnc_conv2d_ref` / `_neon` | 224 B | 208 / 224 B | |
| `nnc_decode_nms` / `_ellipse` | 144 B | 144 B | `suppressed[4096]` 已移入 ctx（原先每帧 4 KiB+ 栈） |

最深调用链 `nnc_net_run → nnc_attention → nnc_gemm`，**栈峰值 < 1.4 KiB（x86）/ < 0.9 KiB（aarch64）**。
`Nnc_Ctx_t` 本身须由调用方 `static` 分配，不要放在栈上。

## A53 上板判据（待填实测）

- 单核 FP32 理论上界：4 MAC/cycle × 1.2 GHz = **9.6 GFLOPS**（待板上微基准确认）
- 每算子目标：`实测周期 / 理论周期 ≥ 50%`（gather 类 ≥ 30%）
- 端到端目标：整帧 ≤ 100 ms（10Hz）
- 上板后要补的列：实测 time、cycles、`cycles/theoretical`、cache miss

## 已知的 A53 约束（来自 SDK 核实，item 13）

- A53 无 SDOT/UDOT：INT8 只省内存和带宽，不省算力
- 软件 CFAR 占 CORE2/CORE3，推理默认只有 CORE0/CORE1
- 模型可用 SRAM 按 < 1.9 MiB 规划；concat 层 INT8 下 3000 KiB 已超过全部 2452 KiB，上板必须分块
- FP32 整网实测静态占用：`Nnc_Ctx_t` 1.39 MiB + buf 12.8 MiB（见上"第 4 步"）；有 DDR 的板子 buf 放 DDR

### F2H 可装性（MAW0101-F2H：10 MB SRAM、无 DDR）

- 应用区 9696 KiB，其中 BBIP 占 7788 KiB；扣掉 FreeRTOS 堆/栈/代码后模型预算 **< 1.9 MiB**（item 13/25 口径）。
  与上文"全部 2452 KiB"不矛盾, 是两套口径: 2452 = 整片 SRAM 10240 − BBIP 7788, 归应用整体
  （含代码/BSS/堆/栈/tracker, 见 `边缘计算评估.md` §3）; 应用区 9696 − BBIP 7788 = 1908 KiB ≈ 1.86 MiB,
  与"< 1.9 MiB"一致。注意 2452 对应的是 10240 而非 9696（两者相差 544 KiB）, 两数不可直接相减互推;
  两套口径结论一致: 模型可用不足 1.9 MiB。
- 当前完整整网（FP32）静态占用：ctx **1.39 MiB** + 激活 buf **12.8 MiB** + 权重 **3.1 MiB**（`weights.bin`
  3,253,652 B）≈ **17.3 MiB**，约为预算的 9 倍。`NNC_ATTN_MAX_M` 1024→512 只省下 ctx 里的 322 KiB，
  不改变"装不下"的结论。
- 结论：当前完整整网在 F2H 上装不下，需要极小 student 或换硬件。
