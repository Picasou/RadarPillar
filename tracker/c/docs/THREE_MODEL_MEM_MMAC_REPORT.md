# item70：三模型内存/算力统计（FP32-B32 稀疏 / INT8 系）

> 2026-12-13 · 工作树 `tracker-c-single` · 接替 ctx_5956e2f7879b
> 前提：PyTorch↔C 对拍一致（item66 结论，未破坏）；同权重随机初始化模型、真实帧 `00001276`（286 点）
> 口径：x86_64 生产链 `Trk_ModelOpenBranches/Trk_ModelRunBranches`，bench 100 iter 稳态 `/usr/bin/time -v` ru_maxrss + memprobe `/proc/self/status` 分解；MiB = 字节 / 1,048,576，两位小数

## 一、口径澄清（重要）

item70 文案的「INT8+B32 稀疏三分段」与盘面实物不一致，经确认按以下口径汇总：

- 盘面上唯一可跑的 INT8 包 `tracker/c/model/gt548_three_branch` 是 **INT8 + B64 通道 + 三分段几何的 dense 包**
  （v2 typed，op 表只有 PILLARIZE/VFE/ATTN/SCATTER_U8/CONV/CONVT/CONCAT/DEQUANT，**无任何稀疏算子**）。
  作为「**INT8+B64 dense（非稀疏，对照用）**」单列一行，不混入三模型行。
- 真正的稀疏三分段包（slayer 12 层/支）都是 legacy/扩展格式 f32：FP32+B32（item66）、FP32+B64（本轮补测）。
- **INT8 稀疏（B32 或 B64）无法实测**，原因两条：
  1. `nn_com` 稀疏算子（`nnc_sparse_subm/strided/to_dense`）只有 f32 实现，整型稀疏卷积内核未落地；
  2. `quant_pack.py` 的 PTQ 规范图 `build_graph` 从 `scatter_q` 起步、只含 24 个 dense conv 类层，不含稀疏层，
     无法对稀疏链产出量化 manifest。
  不以推算值冒充实测；可测部分（权重混合精度换算）单列并注明假设。

## 二、实测内存汇总（稳态 RSS，MiB）

bench 100 iter `ru_maxrss`；memprobe 稳态（after_51frames）与之一致；core=1/4 对常驻内存无影响。dets 数正常（FP32 稀疏包 40=后处理上限，随机权重下预期；INT8 dense 包 1，随机量化权重退化，非内存问题）；reuse 两档 close 后 RSS 均回落，51 帧稳态无增长，无泄漏。

| 模型（包） | 权重/支 | 激活/支 | reuse=0 RSS | reuse=1 RSS | reuse 省 | 备注 |
|---|---:|---:|---:|---:|---:|---|
| **FP32+B32 稀疏三分段**（item66/fp32，legacy） | 0.81 | 1.30–2.00（逐 buf 和） | **14.32–14.33** | **6.79–6.95** | ≈7.4 | 三支同权重（sha 同）；legacy 逐 buf 切分 |
| **FP32+B64 稀疏三分段**（.tmp/item70/b64/fp32，legacy） | 2.79 | 2.20–4.86（逐 buf 和） | **25.52–25.67** | **13.16–13.38** | ≈12.4 | 本轮新导出+实测 |
| **INT8+B64 dense 三分段几何（非稀疏，对照用）**（tracker/c/model/gt548_three_branch，v2） | 0.82 | 0.84/1.34/0.84（arena） | **10.01–10.22** | **6.96–7.21** | ≈3.0 | dense≠sparse，与上行不可直接比 |

> 前一 worker 报的 INT8-shipped reuse=0 11.85–11.95 / reuse=1 8.79–8.84 MiB 与本轮同 binary 复核值（11.86–11.95 / 8.78–8.84，memprobe 稳态）一致；bench 口径（10.01/6.96）略低是 ru_maxrss 与 VmRSS 的采样差。引用时以「INT8+B64 dense」标注。

### 内存分解（reuse=0，三支各持，MiB）

| 分解 | FP32+B32 稀疏 | FP32+B64 稀疏 | INT8+B64 dense（对照） |
|---|---:|---:|---:|
| 权重（3 支） | 2.44 | 8.36 | 2.45 |
| 激活（3 支各持） | 4.90 | 9.87 | 3.01（arena 和） |
| 激活（复用，取最大支） | 0.82 | 1.64 | 1.34（middle arena） |
| Ctx 3 支（pillar/map/pair 静态区，631,680 B/支） | 1.81 | 1.81 | 1.81 |
| attention 共享 scratch | （ctx 内） | （ctx 内） | 0.34（arena 内，352,256 B） |
| 进程基座（代码+栈+堆碎片） | ≈4.2 | ≈4.2 | ≈4.2 |

> FP32+B32 reuse=1（6.79）反而低于 INT8 dense reuse=1（6.96）：legacy 包复用按「逐 buf 取最大支」≈0.82 MiB，
> 而 INT8 v2 arena 是按 middle 支整块 1.34 MiB 对齐预留（含 canary/量化 tile），复用后仍更大；
> INT8 的收益在权重（0.82 vs 2.79 B64 / 与 B32 f32 持平）和激活 dtype（u8 arena 更小），不在复用档的绝对值。

## 三、INT8 稀疏「可测部分」——权重混合精度换算（非实测）

假设条件（注明）：**conv 尾部 24 层量化为 INT8**（s8 权重 ×0.5 + s32 bias + 每层 12 B 量化参数），
**稀疏层（12 层/支）/VFE/attention 保持 f32**（无整型内核可用）。激活/工作区无整型稀疏数据流，**沿用 FP32 稀疏实测值，是上界估计**。

| 模型 | 权重换算/支 | 三支合计 | 对应 FP32 版 |
|---|---:|---:|---:|
| INT8+B32 稀疏（换算） | 0.56 MiB（conv 0.11 + sparse_f32 0.42 + vfe/attn 0.03） | 1.69 MiB | 2.44 MiB |
| INT8+B64 稀疏（换算） | 2.01 MiB（conv 0.36 + sparse_f32 1.62 + vfe/attn 0.03） | 6.03 MiB | 8.36 MiB |

> 稀疏层 f32 权重占换算后包的大头（B32 占 75%、B64 占 80%）——整型稀疏内核落地前，INT8 稀疏包的权重收益被锁死；
> 若后续稀疏层也 INT8，可再省（B64 稀疏权重理论上限 ≈ conv 部分 ×0.5 + 稀疏 ×0.5 ≈ 4.2 MiB 三支）。整型稀疏内核落地后补实测。

## 四、算力（MMAC/帧，hook 实测）

与 item66 P1 同口径：dense Conv/ConvT 按 `cin·cout·k²·Hout·Wout`；spconv SubM 按 `rows·k²·cin·cout`、
SparseConv 按有效目标对数；VFE 按实际点数；attention 按 `4MD²+2MD²+2M²D`。帧 00001276（286 点）。

| 模型 | near | middle | far | **合计 MMAC/帧** | vs 425 MMAC/10Hz 预算 |
|---|---:|---:|---:|---:|---:|
| B32 稀疏三分段（FP32 与 INT8 算力相同，MAC 数不随 dtype 变） | 56.10 | 115.67 | 18.27 | **190.04** | **0.45×**（余量 234.96） |
| B64 稀疏三分段（同上） | 123.28 | 267.77 | 40.76 | **431.82** | **1.02×**（超 6.82，超预算） |

> 425 MMAC/10Hz 预算按 4 核 @10 Hz 的向量算力折算。INT8 在 A53 无 SDOT/UDOT，整型内核不提供额外算力倍增，
> 故 INT8 版本与 FP32 同 MMAC 数；若部署目标有 INT8 向量单元（4×），conv 部分有效算力可折 4 倍（B64 conv 381.66 → 95.4 等效，总 145.6，0.34×）。

## 五、结论（对照 done-means）

1. **FP32+B32 稀疏三分段：已实测**。reuse=0 14.32–14.33 MiB / reuse=1 6.79–6.95 MiB；MMAC 190.04/帧 = 预算 0.45×，达标。
2. **INT8+B32 稀疏三分段：无法实测**（整型稀疏内核缺失 + PTQ 图不含稀疏层）。权重换算 0.56 MiB/支（假设 conv 尾 INT8、稀疏保持 f32）；激活/工作区沿用 FP32 实测为上界。
3. **INT8+B64 稀疏三分段：无法实测**（同上）。权重换算 2.01 MiB/支；FP32+B64 稀疏包实测 reuse=0 25.52–25.67 / reuse=1 13.16–13.38 MiB 可作内存上界参照；MMAC 431.82/帧 = 预算 1.02×，**超预算**——B64 通道需要靠 INT8 4× 向量单元或继续走 B32。
4. 对照行：INT8+B64 **dense** 三分段几何包（盘面唯一可跑 INT8，非稀疏）实测 reuse=0 10.01–10.22 / reuse=1 6.96–7.21 MiB，仅说明 dense INT8 的内存水位，不代表稀疏三分段。

## 附：测量原始数据

- FP32+B32：`fp32_bench_m{0,1}_c{1,4}.{out,time}`（bench）；memprobe 稳态 VmRSS 16,144–16,316 / 9,688–9,740 KiB
- FP32+B64：`b64_bench_m{0,1}_c{1,4}.{out,time}`；memprobe 31,436–31,464 / 21,784–21,960 KiB
- INT8 dense：`int8_bench_m{0,1}_c{1,4}.{out,time}`；memprobe 11,856–11,940 / 8,756–8,832 KiB
- MMAC：`.tmp/2026-12-13/item70/pt_mac.json`（B32，190,036,672 MAC）、`.tmp/2026-12-13/item70/b64/b64_stats.json`（B64，431,816,384 MAC）
- 权重账本：`mem_ledger.py` / `int8w.py` 输出（包 cfg 解析，与 weights.bin 实际字节核对一致）
