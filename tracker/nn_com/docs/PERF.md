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
| attention | QKV/out_proj/FFN 四个线性层整批走微内核；scores/AV 向量化；softmax/LN 保持 ref | 中 | 线性层约 6 MMAC@M=1024；scores+AV 各 33.5 MMAC 已向量化 |

### 在 A53 上收益有限的部分（原因）

- **attention 的 softmax**：`expf` 是标量 libm 调用，M=1024 时约 1e6 次，按每次 20–40 cycle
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

## A53 上板判据（待填实测）

- 单核 FP32 理论上界：4 MAC/cycle × 1.2 GHz = **9.6 GFLOPS**（待板上微基准确认）
- 每算子目标：`实测周期 / 理论周期 ≥ 50%`（gather 类 ≥ 30%）
- 端到端目标：整帧 ≤ 100 ms（10Hz）
- 上板后要补的列：实测 time、cycles、`cycles/theoretical`、cache miss

## 已知的 A53 约束（来自 SDK 核实，item 13）

- A53 无 SDOT/UDOT：INT8 只省内存和带宽，不省算力
- 软件 CFAR 占 CORE2/CORE3，推理默认只有 CORE0/CORE1
- 模型可用 SRAM 按 < 1.9 MiB 规划；concat 层 INT8 下 3000 KiB 已超过全部 2452 KiB，上板必须分块
