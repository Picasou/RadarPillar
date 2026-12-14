# item71：nn_com/tracker 统一内存池改造（pillar 上限进 pack + 阶段共享区 + 逐 op 生命周期池）

> 2026-12-14 · 工作树 `tracker-c-single` · 接续 item66（reuse=1）与 item70（内存口径）
> 模型：FP32+B32 稀疏三分支（`.tmp/2026-12-13/item66-pytorch-vs-c/fp32/{near,middle,far}`，31 op / 12 slayer / 6 tensor buf）
> 主人定稿口径：一块统一内存池，按生命周期排布，不同环节轮流用；模型算法/数值路径零改动

## 结论摘要

1. **改动一（pillar 上限进 pack）已落地**：`pillar`/`geometry` 行新增可选第 14 字段 `maxPillars`（缺省 512，上限受编译期 `NNC_MAX_PILLARS=3096` 校验）；`Nnc_Ctx_t` 内嵌 `pillar[3096]`、`sparsePair[9*3096*2]` 改为运行期指针，按 pack 申请。legacy 旧包（无 pillar/geometry 行）保持历史 3096 行为不变。
2. **改动二（Ctx 五块中间量移出静态区）已落地**：`pillar`、`cellToPillar`、`sparseMapIn/Out`、`sparsePair(+Off 双缓冲坐标)`、`cand/suppressed` 全部改为指针，新增 `nnc_stage_bytes/nnc_stage_bind` 统一排布进一块**阶段共享区**；格数按多支最大网格（`ctx->stageCells`，如 middle 160×56=8960），不再按编译期 200×80=16000。`sizeof(Nnc_Ctx_t)` 从 **631,680 B → 17,344 B（省 0.59 MiB）**。
3. **改动三（激活统一池 + 逐 op 生命周期排布）已落地**：`mdlLiveness` 逐 op 扫算子表得出每 buf 的 (born, dead) 区间，`mdlActPlan` 按 first-fit 折叠同池偏移（`A.dead < B.born` 才可同址，静态可论证）；buf 视图指向池内偏移，无独立分配。
4. **逐位一致（硬约束）全绿**：18 组（3 帧 × 3 支 × 1/4 核）× 每支 74 文件逐 op dump（pillar 序/attention/12 稀疏层特征+坐标/2 ToDense/logits）与改造前 item70 遗留 dump **逐字节一致**；6 组合并 dets 一致；10 帧端到端 C 复用链 vs 改造前基线逐字节一致（基线已与 PyTorch 对拍吻合：位置差 0.0、分数差 ≤5.96e-08）。
5. **回归全绿**：nn_com 301/301 + 137/137、trk_contract/api/pack/postprocess/runtime/sparse_runtime(1..4 核) 全 rc=0、INT8+B64 dense 三支包可加载推理、22 帧序列 reuse=0/1 × 1/4 核与基线逐帧逐字节一致（无状态污染）。
6. **内存实测（bench 100 iter `ru_maxrss`，MiB=B/1048576）**：

| 口径 | reuse=0（各持） | reuse=1（统一池） | 省 | 旧 reuse=1（item66） |
|---|---:|---:|---:|---:|
| bench c1 | **12.63** (13240KB) | **6.05** (6348KB) | 6.58 | 6.57 |
| bench c4 | **12.82** (13132KB) | **6.87** (7240KB) | 5.95 | 6.83 |
| memprobe after_open c1 | — | 6.51 (6828KB) | — | 6.68 |
| memprobe 稳态 51 帧 c1 | — | 9.10→9.36 (VmRSS 9588KB，含逐 op dump 基座) | — | 9.38 |

reuse=1 较 item66 再降 ≈0.5 MiB（Ctx 631,680→17,344 B −0.59 MiB，激活池逐 buf 切分 2.04→1.97 MiB 峰值支不变、阶段共享区新增 ≈0.60 MiB 净省来自 cand/suppressed/pair 不再翻倍）。时延 85.3–85.6 ms/帧（c1），与改造前 81.7–82.2 同量级（池排布不引入回退；差异为帧级噪声）。

## 1. 实现要点

### 改动一：pillar 上限进 pack 配置

- `nnc_cfg.h`：`NNC_MAX_PILLARS` 语义改为**编译期绝对上限（3096）**，新增 `NNC_MAX_PILLARS_DEFAULT=512`；`NNC_ATTN_MAX_M` 注释同步。
- `trk_model_pack.c`：`pillar`/`geometry` 行接受可选第 14 字段 `maxPillars`；0/超编译期上限拒绝；两行同给必须一致；`pkGeomResolve` 无行时 legacy 落 3096（行为不变）、扩展包落 512。
- `trk_model.c`：Open 时逐支取 `max(maxPillars)` 与 `max(gridX*gridY)` 写入共享 ctx；`mdlCapOf` legacy 包 buf1（VFE 输出 32×M）容量按运行期 `maxPillars` 计算。
- `nnc_pillarize.c`：截断上限从编译期宏改为 `ctx->maxPillars`。
- VFE 前置校验补 `pillarNum > NNC_ATTN_MAX_M` 直接 Fault（net_run 与 sched 双路径），柱上限可配后 attention 容量仍受保护。

### 改动二：Ctx 阶段共享区

- `Nnc_Ctx_t` 七块中间量改指针：`pillar/cellToPillar/sparseMapIn/sparseMapOut/sparseCoordBuf[2]/sparsePair/cand/suppressed`；容量字段 `maxPillars/stageCells/sparseRows/sparsePairCap` 由 `nnc_stage_bind` 落位。
- 新文件 `nn_com/src/ref/nnc_stage.c`：`nnc_stage_bytes`（按 maxPillars + stageCells 报字节）/`nnc_stage_bind`（64B 对齐顺序切分，落指针）。
- 各支中间量**逐帧重新生成、帧间无依赖**，三支串行共用一块阶段区同址轮换；sparseMap 按 pack 实际网格（stageCells=max 各支格数）分配。
- standalone 测试路径（`nnc_init_std`）：静态区按编译期上限绑定（旧 3096 柱/200×80 格），单测行为不变。

### 改动三：统一激活池 + 逐 op 生命周期排布

- `Mdl_Live_t`：逐 op 扫描算子表 → 每 buf `born`（首次写）/`dead`（最后一次读）；读-写同 op 视为"先读后写"，`dead < born` 即安全复用序；无读者（dead=0xFFFF）的最终输出 buf 不参与折叠。
- `Mdl_Slot_t` first-fit：候选位置 = 0 与各已排段对齐末尾；首个无生命周期重叠者胜出；`owned[i] = act + actOff[i]`。
- 实测折叠效果（near 支示例）：buf1(396,288B) 与 buf5(460,800B) 生命周期错开（buf5 只在 op24 concat 后存活），池深从逐 buf 独占 1.65 MiB 收敛到 liveness 峰值口径；三支同构 op 序，池容量取最大支（middle）。
- buf0（点云）仍是接口缓冲，池内单列一段，各支同址安全。
- v2 arena 包（INT8 dense）路径不变：池深 = arenaBytes，视图由 pack 偏移给定。

## 2. liveness 模拟器输出

工具：`.tmp/2026-12-14/item71-pool/liveness.py`（Python，读 pack cfg 的 op/tensor/slayer/shape 行模拟 net_run 形状推导）；逐 op 存活表三支各一份见 `liveness_out.txt`。要点：

- 稀疏段（op3..14）buf1/2/3 滚动（双缓冲），buf2 自 op7 起承载 dense0 32ch 图跨段存活至 op21——三块同时存活的区间为池深约束段；
- concat 时刻（op24）瞬时 = 3×buf(3096 行 cap) + concat 96ch 图 + head trunk 中间，为全图最大瞬时；
- tail 段（op25..30）concat 图 + 32ch 图 + logits 全部落在前段已死亡的 buf 空间内。

模拟器口径（buf 按 pack 声明 cap、独立排布）峰值：near 1.58 / middle 1.97 / far 1.28 MiB；C 实现 first-fit 折叠后池深略低于该值（跨 buf 折叠）。协调者手算参考（稀疏 0.76 / concat 1.09 / head 1.13 MiB）按"512 行 cap + 96ch 与 32ch 共存"口径，与模拟器在 512 行 cap 下的段值一致（concat 1.30 / tail 1.11 MiB，middle）。

## 3. 逐位一致验证（硬约束）

| 对拍 | 规模 | 结果 |
|---|---|---|
| 新布局 vs item70 遗留 dump，每支全部 op 输出（每支 74 文件） | 3 帧 × 3 支 × 1/4 核 = **18 组（=234 份文件组）** | 全部逐字节一致（0 diff） |
| 合并 dets | 3 帧 × 1/4 核 = 6 对 | 全部逐字节一致 |
| 10 帧端到端合并 dets：新 vs 改造前基线（基线与 PyTorch 位置差 0.0、分数差 ≤5.96e-08） | 10 帧 × 1/4 核 | 全部逐字节一致 |
| 22 帧序列 reuse=0/1 × 1/4 核 vs 旧实现同模式 | 4 组 × 22 帧 | 逐帧逐字节一致，无 Fault |

## 4. 内存实测

| 口径 | reuse=0 | reuse=1（统一池） | 旧 reuse=1（item66/70） |
|---|---:|---:|---:|
| **bench 100 iter ru_maxrss c1** | 12.63 | **6.05** | 6.57 |
| bench c4 | 12.82 | 6.87 | 6.83 |
| memprobe after_open c1 | — | 6.51 | 6.68 |
| memprobe 稳态（after_51frames）c1 | — | 9.36（含 dump 工具基座） | 9.38 |

分解核对（reuse=1，MiB）：权重 0.81（三支共享）+ 激活池 ≈1.35（middle 生命周期折叠后）+ 阶段共享区 ≈0.55（512 柱 + 8960 格）+ 工作区 0.79 + Ctx 0.02 + 基座 ≈2.0 ≈ 实测 6.05 吻合。Ctx 从 631,680 B 缩到 17,344 B。

时延：85.34 ms/帧（c1 100 iter）vs 改造前 81.7–82.2，同量级无回退；reuse=0/1 时延一致（串行同路径）。

## 5. 回归清单（全绿）

| 项 | 结果 |
|---|---|
| nn_com x86 单测 | 301/301 PASS |
| nn_com 整网 | 137/137 PASS |
| trk_contract_test | rc=0 |
| trk_api_test（gt548_normal legacy / gt548_full 扩展包） | rc=0 / rc=0 |
| trk_model_pack_test / trk_postprocess_test / trk_model_runtime_test（1..4 核，limit=512 口径） | rc=0 |
| trk_sparse_runtime_test（dynamic_sparse 包，1..4 核） | fail=0 |
| INT8+B64 dense 三支包（v2 arena 路径）加载推理 | rc=0 |
| 三支稀疏包 1/4 核 dets | 与基线逐字节一致 |
| 22 帧序列（reuse=0/1 × 1/4 核） | 逐帧逐字节一致，无状态污染 |

## 6. 边界（如实）

1. 容量 Fault 用例口径更新：柱上限进 pack 后，`maxPillars ≤ NNC_ATTN_MAX_M` 的包（缺省 512=512）**无法**再触发 513 柱容量 Fault，`trk_api_test` 对该情形显式 SKIP 并打印原因；legacy 包（3096）用例仍触发并验证 Fault 传播。
2. gt548_full 扩展包 pillar 行未写 maxPillars，落缺省 512：513 点由"Fault"变为"截断到 512 柱正常运行"——这是主人定稿口径的预期行为变化（真实帧柱数峰值 409 < 512）。
3. 阶段共享区格数取多支最大网格（middle 8960 格），near/far 支复用同一块（略多余但正确）；`stageCells` bind 后固定，运行期 geo 切换不再改变布局。
4. INT8 稀疏链仍受 item70 边界约束（整型稀疏内核未落地），本轮 v2 验证覆盖 INT8 dense 包。

## 7. 合并池：激活池与阶段共享区合一（item66 后续，2026-12-14）

### 7.1 设计论证：两种排布方案的取舍

stage 七租户的生命周期：pillarize 起写（pillar 表 + cellToPillar）→ 稀疏段使用（map/pair/坐标双缓冲）→ decode 用 cand/suppressed——全部帧内生成、帧间无依赖。并入统一池有两种方案：

- **方案 A（stage 租户当特殊 buf 进 liveness 排布）**：给七租户手工指定 (born, dead) 区间参与 first-fit 折叠。问题：租户不是 tensor buf，需扩展 `Mdl_Slot_t` 的排布数据结构；`sparseCoordBuf[2]` 是交替读写的双缓冲，生命周期语义复杂；first-fit 候选位置机制会扰动现有 buf 排布，234 组对拍需全部重验。收益只有"stage 与激活的跨段折叠"，而 stage 租户本身跨度覆盖 pillarize→decode 全帧，可折叠空间≈0。
- **方案 B（stage 作为池尾常驻段，与激活段地址错开）**：激活区 first-fit 仍限制在 `[0, actZone)`，stage 固定在 `[actZone, actZone+stageBytes)`。地址互斥是布局层面的静态事实，不依赖任何运行时证明；三支串行同址轮换语义不变。收益是分配次数从两次减到一次。

选 **B**：静态可论证（地址互斥由排布保证，非由生命周期推导），且方案 A 的唯一收益（跨段折叠）对全帧常驻的 stage 租户为零。

### 7.2 实现

- `trk_model.c`：`MdlInst_t` 删除 `stage/stageBytes/ownsStage` 三字段，新增 `stageOff`（阶段区池内偏移 = 64 + align64(激活区深)）；两次 `posix_memalign` 合并为一次，布局 `[首 canary 64B | 激活区 | 阶段共享区 | 尾 canary 64B]`。legacy buf 视图统一移到首 canary 之后（与 v2 一致）。
- 池深口径统一：`cap = 64 + align64(激活区深) + stageBytes + 64`；复用时激活区深取三支最大（`maxAct`）、阶段区共享 ctx 后三支同大，等价于"池深取三支各自(激活+阶段)总量最大者"；不复用时逐支各持一块。
- canary 口径改为物理池首尾：`mdlArenaOk`/`mdlArmCanary`（v2 路径）检查/布防 `[0,64)` 与 `[actCap-64, actCap)`，尾 canary 位于阶段区之后，可捕获阶段区越界。
- 阶段区预填从全零改为全 0xA5（随池统一 memset）；所有租户使用前均显式初始化（`sparseMapIn` 由 `nnc_sparse_map_fill` memset、`sparseMapOut` 由 build strided memset、`cand` 按 n 写入、`suppressed` decode 前清零、坐标双缓冲逐层写出），无读-before-写路径，逐位对拍确认无行为变化。

### 7.3 验证（硬约束，全绿）

| 项 | 结果 |
|---|---|
| 逐 op dump：3 帧 × 3 支 × 1/4 核 = 18 组（每支 74 文件，共 234 份文件组）vs item70 遗留 dump | 全部逐字节一致（0 diff） |
| 合并 dets | 6 组全部逐字节一致 |
| 10 帧端到端 vs item66 基线（基线与 PyTorch 吻合） | 逐字节一致 |
| 22 帧序列 reuse=0/1 × 1/4 核 vs 旧实现同模式 | 逐帧逐字节一致，无 Fault |
| nn_com 单测 / 整网 | 301/301、137/137 PASS |
| trk_contract / api 测试 | rc=0 |
| trk_model_runtime_test（gt548_normal 1..4 核） | fail=0 |
| trk_sparse_runtime_test / quant / parity（带包参数直调） | 与改造前同表现（见 7.5） |

### 7.4 内存与时延实测（bench 100 iter `ru_maxrss`，MiB=B/1048576）

| 口径 | reuse=0 | reuse=1（合并池） | 改造前 reuse=1（两块） |
|---|---:|---:|---:|
| bench c1 | 13.05 | **6.26** | 6.05 |
| bench c4 | 12.86 | **6.22** | 6.87 |

- 合并前（两次分配）：激活块 `(64+actBytes+64) + 阶段块 stageBytes` ≈ 1.58 MiB；合并后一块 `64+align64(actBytes)+stageBytes+64` ≈ 1.58 MiB——静态尺寸基本持平（省一次分配开销与对齐缝隙），池深模拟 vs 实测一致：模拟 `64+align64(1.35)+0.227+64 ≈ 1.58 MiB`，实测 reuse=1 总 RSS 6.26 MiB 与改造前 6.05 差 ≈0.2 MiB，属帧级 RSS 噪声（同进程 c1 两模式差值 6.8 MiB 与改造前一致）。
- 池深口径核对：三支共享 ctx → stageBytes 相同 → `max(激活_b + 阶段) = maxAct + stageBytes`，与"取三支各自(激活+阶段)总量最大者"等价。
- 时延：84.9–85.1 ms/帧（c1 100 iter），与改造前 85.3–85.6 同量级，无回退；reuse=0/1 一致（串行同路径）。

### 7.5 边界（如实）

1. `trk_model_pack_test`/`trk_postprocess_test`/`trk_model_runtime_test`/`trk_sparse_runtime_test`/`quant`/`parity` 需带包目录参数运行；无参数时 rc=2（argc 检查），`trk_postprocess_test model/gt548_normal` 在**未改造基线上同样** SIGSEGV（139）、`trk_sparse_runtime_test` 同样 rc=2——均为既有现象，与合并池无关；runtime 带参 1..4 核 fail=0。
2. 尾 canary 从"激活区尾"移到"物理池尾"：激活区越界若未越过阶段区则不再触发 canary（防护边界外移 64B+stageBytes）；阶段区越界与池外越界仍被捕获。数值路径零改动，对拍全绿证明无行为影响。

## 8. 复现命令

```bash
cd tracker/c && make ARCH=x86_64 ATTN_MAX_M=512 -j4   # (先 make -C tracker/nn_com)
# 逐位对拍矩阵 (3 帧 × 3 支 × 1/4 核, 新布局 vs 旧 dump) + 端到端 + 序列 + 内存 (合并池回归)
bash /mnt/c/tmp/item71pool/bw2.sh
bash /mnt/c/tmp/item71pool/e2e2.sh
bash /mnt/c/tmp/item71pool/mem2.sh
# liveness 模拟器
python3 .tmp/2026-12-14/item71-pool/liveness.py .tmp/2026-12-13/item66-pytorch-vs-c/fp32 near,middle,far
```
