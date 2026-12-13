# UINT8 量化模型与 PyTorch/C 逐位验证报告

**日期**: 2026-12-09（2026-12-10 item59 arena 重排；item60 attention scratch 入 arena + scatter_q 就地复用；item61 Quantize 融进 Scatter + concat 就地复用）｜**范围**: item51｜**结论**: 24 个卷积类层全部量化；x86 独立整网 22 正常帧 × 1..4 核在 quantized 边界及之后全部 UINT8 节点逐字节一致；1 个超容量帧按预期 Fault 并可恢复。item61 把 Quantize 融进 Scatter（填图直接写 UINT8、空格写 zp，删除 2,048,000 B f32 填图缓冲）、concat 输出 768,000 B 就地覆盖三个 deblock 输入的连续区间（前向安全拷贝），arena 从 2,444,288 降到 1,969,152 B（−475,136；距点容量下界 1,969,128 B 仅 24 B，来自对齐），总常驻内存 3,378,112 → 2,902,976 B；整网全局峰值已被 pts(1,572,840)+VFE(396,288)=1,969,128 B 卡住，在 pts cap 512 不变的前提下不可再降。权重与全部中间/输出逐位不变（22 帧 ×4 核 A/B 0 差异）。ARM（QEMU cortex-a53）3 帧整数执行与独立参考一致；跨架构浮点前置存在 libm/FMA 级差异，单独报告。未训练、未上板。

## 1. 模型与量化边界

| 项 | 值 |
|---|---|
| 原 checkpoint | `/home/admin/projects/RadarPillar/output/train_log/msr/202611222331_rpillar_msrv2_pp64_ch2d_veltrunk_gt548_normal_msrv2_pp64_ch2d_veltrunk_gt548_normal/best.pth` |
| 原 ONNX（只读树） | `nn-com-netrun/tracker/nn_com/build/onnx/gt548_full.onnx`，sha256 `48194239a0babe0657890a2a491eea5dfaa0967c029b7b5f46fda74a4a6d3790` |
| 折叠权重 sha256 | `31de9ca8043a659e4cd01ca72b7e80cc4f02eab17eefcfb036961b2018c650d1`（24 层 weight+bias 确定性摘要） |
| PTQ 校准 | 12 个训练源序列各 1 帧；与验证帧的源序列无交集；不使用 testing 调参 |
| 验证帧 | 22 正常帧（18 真实 + 4 合成边界）+ 1 预期超容量 Fault；默认 attention 上限 512 |
| 量化模型包 | `tracker/c/model/gt548_uint8/`（format 2：`trk_model.cfg`/`meta_flat.txt`/`weights.bin`/`memory_plan.json`），33 op / 24 层 / 134 段 / 32 逻辑 tensor（item61：SCATTER+QUANTIZE 融合为 SCATTER_U8，34→33 op）；weights 854,976 B，sha256 `50be1ce4fb182bad5788e81b8880601fc783bfe754464bdcbae34fee0867f0f7`（item60/61 未变）；cfg sha256 `c6147c23a3e261daec92b40299332fc9c3f60326d34d5a56010a8f9d04cb5b69`，meta sha256 `94cbcb34f679d691b102c9af920e60f62c0141afc643242f614852ffbed17d7a`，arena 1,969,152 B（item61；item60 2,444,288 / cfg `27a8a0a5…`；item59 2,560,000 / cfg `eab9e50d…`；item51 4,017,152 / cfg `ceb742fe…`）。声明行：`scratch 0 352256 3 3 0`（attention 共享工作区入 arena）、`alias_concat 22 3 7 14 21`（concat 输出 buf22 就地覆盖 deblock 输出 buf3/7/14/21 所在连续区间；item60 的 `alias 3 2` 行被融合删除——scatter f32 缓冲已不存在） |

量化范围是**混合精度**，不称“全算子整型”：

- 量化：21 层主干/上采样/neck + 3 个最终 hm/reg/vel 头，共 24 个 Conv/ConvTranspose 类层；激活与三个头原始输出为 UINT8；权重为逐输出通道对称 INT8（范围 [-127,127]，对称 zp=0）；bias 与累加为 INT32。
- 保留 FP32：点云几何、Pillarize、VFE、Attention、Scatter 与三个 head 的 Dequantize/logits 拼接；`NNC_OP_QUANTIZE` 在 Scatter 之后，`NNC_OP_DEQUANTIZE` 在三个头之后。
- 三个 head 各自 scale/zero_point（hm zp=255、reg zp=51、vel zp=128）；ConvTranspose 权重输出通道轴为 axis1。
- 重新量化为版本化定点契约（`quant_math_version 1`）：RNE、饱和、s32 累加、逐通道 multiplier/shift；量化 Concat 的比例参数由转换器离线生成并写入包，板端不重算。

## 2. 三种比较（分别结论）

### 2.1 相同量化输入子图（内核级）

同一冻结 UINT8 输入（首帧 `00001408`，C 运算顺序前置量化得到 `scatter_q`），独立 `torch.int64` 参考与 C 整数内核（`nnc_qconv_run`，tile 64/8/64，逻辑核 1..4）逐节点比较：25 个 UINT8 节点全部 0 字节差，每核 scratch 前后 64 B canary 未破坏。该结果只证明整数内核，不替代整网。

证据：`.tmp/2026-12-09/uint8-item51/evidence_x86_final/summary.json` 的 `comparison_1_subgraph`。

### 2.2 同一原始点云独立整网（生产 loader/binder）

两侧各自从同一 `frame_*.pts.bin`（6 列 f32）独立执行：

- PyTorch 侧：`quant_front.py` 按 C 运算顺序重写浮点前置（含 libm `expf/erff`），量化后经独立 `torch.int64` 图执行；不调用 C、不注入中间 tensor。
- C 侧：生产 `Trk_ModelPackLoad/Trk_ModelOpen/Trk_ModelExecute`（`tracker/c`）直接消费 v2 包；测试侧仅在 op 完成后立即 dump，生产不常驻中间张量。

x86 结果（22 正常帧 × 1/2/3/4 核）：

- 首个量化边界 `scatter` f32（32×80×200 = 512,000 元素）逐位一致；`scatter_q` 与 24 层 + `neck_concat` 共 26 个 UINT8 节点逐字节一致，0 差异；无 1 字节不一致。
- 超容量合成帧（`frame_syn_over_capacity`）在 1..4 核全部返回 Fault（非零退出），与正常帧分开统计；同一上下文随后回放正常帧可恢复（core 1/4 实测 `RECOVER`，state=Ready）。

证据：`evidence_x86_final/summary.json`、`evidence_x86_final.log`。

### 2.3 相对原 FP32 的精度（不设合格阈值）

同一 C 运算顺序前置输入下，UINT8 头反量化与 FP32 折叠图的逐元素误差（22 帧）：

- 三头合计 max |Δ| 最大 4.83，均值 2.75；RMSE 最大 0.335，均值 0.256（hm logits 量纲占主导）。
- 检测：同输入、同阈值、同 NMS/后处理，22 帧合计量化 146 个、FP32 231 个检测（数量差主要来自分数阈值附近的量化翻转）；按 xy 最近邻、2.0 m 门限可匹配 33 对，匹配对上 max|Δ| = (x 1.63, y 1.80, vx 13.04, vy 1.83, score 0.66) m 或 m/s。详见 `evidence_x86_final/detection_match.json` 与 `detection_vs_fp32`。
- 航迹：本轮未对这批零散帧构建带 GT 的航迹指标（无对应评测器），不宣称 MOTA/IDF1；NMS、跟踪算法与阈值未做任何修改，不用它们追平量化误差。

## 3. 实现与内存计划

### 3.1 代码

- 数值契约：`tracker/nn_com/include/nnc_quant.h`、`src/ref/nnc_quant.c`（RNE/requant/Q/DQ）。
- 整数后端：`src/ref/nnc_gemm_quant.c`、`src/neon/nnc_gemm_quant_neon.c`（A53 baseline，s8→s16 及时扩展，无 SDOT/UDOT/I8MM）、`src/ref/nnc_conv2d_quant.c`（Conv 与 k=s ConvTranspose 共用入口，空间/输出通道/K 分块，bias 与 requant 每输出一次）。
- 量化图算子：`src/ref/nnc_quant_ops.c`（Q/DQ、量化 Concat 单次 RNE）。
- 工作区：`src/ref/nnc_workspace.c` + `Nnc_Workspace_t` 视图；`Nnc_Ctx_t` 不再内嵌 im2col/convOut/vfe*/attn* 数组。
- 生产接入：`tracker/c/inc/trk_model_pack.h`、`src/trk_model_pack.c`（v2 严格校验 + 寿命完整性）、`src/trk_model.c`（arena/qparams/qconcat 绑定与 canary）、`src/trk_sched.c`（每核小 workspace，量化卷积按核分块）。
- item60 内存复用：`quant_pack.py` 的离线规划支持 `scratch`（带寿命的共享工作区条目）与 `alias`（显式物理别名，按物理组装箱、峰值按组内当时存活成员最大值计）；`trk_model_pack.c` 解析并校验两类声明；`trk_model.c` 把 attention 共享区绑定到 arena 区间；`nnc_quant_ops.c` 的 `nnc_quantize` 在输入输出同址时按 `ctx->ws.tile` 分块（先读 f32 块再写 u8），旧包走原逐元素路径。
- PyTorch 参考与 PTQ：`tracker/nn_com/tools/{quant_ref.py,quant_front.py,quantize_gt548.py,quant_pack.py}`；验证入口 `tools/scripts/test/verify_uint8_model.py`。

### 3.2 内存（实测口径）

| 区 | 字节 | 说明 |
|---|---|---|
| 模型权重/只读参数 | 854,976 | 单一 blob，多核只读共享，不复制 |
| 激活 arena | 1,969,152 | 32 个逻辑 tensor + 1 个 attention scratch 条目 + 1 条 concat 别名按字节/64B 对齐 liveness 离线装箱；item60 为 2,444,288 B（−475,136）；与点容量下界 1,969,128 B 差 24 B（对齐余量） |
| 并发存活峰值 | 1,969,128 | 全局峰值在 0 基 op 1：输入 pts 1,572,840 + VFE 396,288；填图段（op3）峰值 VFE 396,288 + scatter_q u8 512,000 = 908,288，neck concat 段（op23）峰值 768,000（别名下输出覆盖输入区间，不再叠加） |
| arena 与下界差 | 24 | 下界 1,969,128 B 由 pts+VFE 点容量卡住（pts cap 512 契约，削减属契约变更仅作建议）；24 B 为 64B 对齐余量 |
| 共享 attention 区 | 0（arena 内 352,256） | item60 起 `scratch` 条目进 arena，寿命 = attention op（cfg 槽位 [3,3]） |
| 每核工作区（v2） | 78,848 | 阶段 scratch union 67,584 + 量化 tile 11,264（64 位置 × 8 通道 × 64 K） |
| 总常驻动态内存 | 2,902,976 | weights 854,976 + arena 1,969,152 + 每核 78,848；item60 为 3,378,112 B（省 475,136 B = f32 填图缓冲 2,048,000 − 新增 u8 512,000 − concat 输出 768,000 + 别名后无叠加的净效应，以规划器实测为准） |
| `sizeof(Nnc_Ctx_t)` | 631,616 | 重构前 1,456,320；多核不再复制 |
| 进程 RSS（1/2/3/4 核） | 6,452 / 6,836 / 6,836 / 6,836 KiB | `/usr/bin/time -v` 单次实测，含代码/栈/文件缓存抖动；同机 item60 包 6,892 / 7,220 / 7,072 / 7,180 KiB，降低约 0.24–0.38 MiB |

- arena 复用：13 个不同物理 offset 承载 33 个逻辑 tensor，6 个 offset 被复用（offset 0 被 13 个逻辑 tensor 先后使用）；活跃区间相交在 loader 中被拒绝。
- 别名/越界：arena 前后各 64 B canary；每核工作区块前后各 64 B canary，每次推理后检查；ASan+UBSan 覆盖整数数学、912 项卷积边界、单核与 4 核生产帧（x86_64 ref 路径；NEON 由 QEMU 行为对拍覆盖，未在 ARM 上开 sanitizer）。
- 线程：平台每 worker 使用默认 pthread 栈（虚拟预留 8 MiB/线程，RSS 仅触页部分），未计入 arena；实板栈预算需另测。

### 3.3 离线 arena 规划（item59）

- 旧算法是**按算子创建顺序的首次适配**：候选位置只有 0 和各块尾端，先到先得。`Scatter_output_0`（f32，2,048,000 B）排在输入 `pts`（1,572,840 B）与 VFE（396,288 B）之后，落在 offset 1,969,152，把 arena 顶到 4,017,152 B；此后 `pts` 与 scatter 都死亡，但长寿命的 deblock/neck_concat 链已被低地址的短命块占住，无法回填这两段大空洞。
- 新算法是离线 DSA（dynamic storage allocation）启发式：对每个 tensor，先求“与它寿命相交的已放置 tensor”的物理字节区间并集，作为禁止区间；在禁止区间之间做 64 B 对齐装箱。共尝试 5 种顺序（size 降序、size+寿命、寿命降序、起始 op、结束 op）× 2 种适配（最低地址 first-fit、最小空洞 best-fit），每个候选再跑一遍单调压紧（从高地址到低地址逐个尝试下移），最后取 `(arena, Σoffset)` 最小者；每一步都用 `validate_arena` 校验寿命/对齐/重叠。算法确定性，无随机。
- 结果：`size`/`size_life` 四种组合都达到 **2,560,000 B**，等于按声明寿命计算的最大并发存活字节和（下界），差距 **0 B**；其余三种顺序仍是 4,017,152 B。选中 `size + lowest + squeeze`。
- 为什么能到下界：峰值两个块（2,048,000 + 512,000）都是 64 B 的整数倍，可以首尾相接；其余 tensor 的寿命都与这两块错开，能放进 `pts`/VFE 死亡后的窗口。4,000 B 的 `head_hm` 不是 64 的倍数，起始地址对齐、下一块按 64 B 上取整（256,000 → 260,032），仍在头部区间的余量内。8,261,128 B 逻辑 tensor 压进 2,560,000 B，复用 3.23×。
- item59 未做 Q 就地复用（峰值维持 2,560,000 B）；item60 以显式别名实现，见 3.4。
- 局限：该装箱是启发式而非 NP 最优；本图恰好达到下界，换模型后必须重新复算并报告差距，不能外推。
- loader 强化：`pkValidateV2` 新增寿命完整性检查——每个 present tensor 必须有真实生产者（图输入或某 op 输出），且除声明输出外必须被至少一个 op 消费；原有的重叠/越界/64 B 对齐/first>last/op 内活跃检查不变。v1 与 FP32 包走原校验路径，行为未变。

### 3.4 item60：attention scratch 入 arena 与 scatter_q 就地复用

- 新格式行（可选；旧包无此行语义不变）：`scratch <id> <bytes> <first> <last> <offset>`（id 0 = attention 共享工作区）与 `alias <dst> <src>`（dst 复用 src 物理存储）。
- planner：alias 对视为一个物理组（寿命并集、尺寸取大者、成员同址），scratch 作为普通带寿命条目参与 5 顺序 × 2 适配 + 压紧；峰值按“组内当时存活成员的最大字节计一次”，因此下界本身也随别名下降。
- A-only（仅 scratch）：arena 仍 2,560,000 B（attention 槽位附近的 pts/VFE 窗口足够容纳 352,256 B），下界不变；总内存 −352,256 B。实测 A-only 包 arena=2,560,000，core1/4 全部 dump 与旧包逐位相同。
- A+B：峰值降到 op 3 的 VFE 396,288 + scatter f32 2,048,000 = 2,444,288 B；size/size_life/life 六种组合都达到该值，选中 `size + lowest + 压紧`，gap 0；start/end 顺序仍是 4,017,152。
- 两项均达成预期、无放弃项：A 未抬高 arena 峰值；B 在不改公开 ABI（`trk_api.h`/`trk_types.h`）的前提下以可选声明实现，旧 v2 包与 v1/FP32 行为不变。
- loader 别名规则（其余重叠继续拒绝）：dst 必须是由 QUANTIZE 消费 src 产生的 u8（同 c/h/w），src 为 f32 且非图输入；`dst.offset==src.offset`、`dst.bytes<=src.bytes`、`dst.first==src.last`；每个张量至多参与一条别名；该对必须恰有一条 Q 边。
- loader scratch 规则：offset 64B 对齐、区间在 arena 内、寿命覆盖唯一的 attention op、与任何寿命相交的张量物理不重叠；binder 另校验 scratch 字节数等于本构建的 `nnc_workspace_shared_bytes`（352,256，ATTN_MAX_M=512 档）。
- 量化内核：`nnc_quantize` 检测输入输出同址后，以每核 tile 容量/4（2816 元素）为块，先 memcpy f32 块再写对应 u8；语义与逐元素一致，本模型全部中间/输出与旧包逐位相同。
- 兼容性：无 scratch 行的旧包仍独立分配共享区；v1/FP32 路径不变。测试 runner 的 Q 输入 f32 dump 改为在生产 op 完成时落盘（别名下 Q 之后已被覆写），文件名与字节口径不变。
- 限制：别名只支持 Quantize 输入/输出这一种形态（当前模型仅此一处）；scratch 尺寸与 `NNC_ATTN_MAX_M` 编译档绑定，1024 档需重新生成包（loader/Open 会拒绝尺寸不符）。

### 3.5 item61：Quantize 融进 Scatter 与 concat 就地复用

- **SCATTER→QUANTIZE 融合**：转换器把相邻的 Scatter（f32 填图）+ QuantizeLinear 合成为 `SCATTER_U8`（op 15/17 模式之外的新融合形态，format 2 新增可选语义），填图时直接按 qparams 算浮点值并 RNE 量化写 UINT8，空格写 zero_point（不是 0）；数值契约与"先写 f32 scatter、再逐元素 Q"逐位相同（同一浮点值、同一 RNE/scale/zp）。删除 2,048,000 B 的 f32 填图缓冲，填图段峰值变为 VFE 396,288 + scatter_q u8 512,000 = **908,288 B**。item60 的 `alias 3 2` 行随之消失（src 已不存在）。
- **concat 就地复用**：新可选声明 `alias_concat <dst> <src...>`——concat 输出（buf22，768,000 B）声明覆盖三个 deblock 输出（buf3/7/14/21）所在的连续物理区间；内核按通道做**前向安全拷贝**（先读后写同一位置，自低地址向高地址逐通道搬移，读的区间恒在已写区间之前或同址未触及处）。声明仅在 loader 严格校验后允许：区间连续、dst.bytes == Σsrc.bytes、寿命恰好衔接、声明处之外的重叠一律拒绝。
- **planner**：concat 别名组按物理区间连续装箱（输出与输入同组、寿命衔接处无叠加）；融合删除 f32 中间张量后整体重排。结果 arena **1,969,152 B**，距点容量下界 **1,969,128 B**（pts 1,572,840 + VFE 396,288，均在 op1 同时存活）差 24 B 对齐余量；spec 原定的 neck 段 1,536,000 / 融合段 908,288 arena 目标在不削减 pts cap（512）的前提下不可达——全局峰值已被 pts+VFE 卡住，属目标口径更正（协调者 msg_6e9b53dd91af），按实际结果收口。
- **loader 校验矩阵扩展**（负测 80/80 全过）：融合 SCATTER_U8 仅允许出现在该边；`alias_concat` 缺失/重复声明/区间不连续/尺寸不等/寿命不衔接均拒绝；旧包（item60 的 alias 行）与新格式互不干扰，v1/FP32 路径不变。
- **兼容性**：无新行的旧 v2 包按原语义执行（concat 走独立输出缓冲）；内存计划 JSON 记录 `concat_aliases` 与 `lower_bound_bytes`，便于复算。

## 4. ARM（QEMU cortex-a53，正确性 only）

- 整数数学 25 项 + 卷积/反卷积边界 912 项（tail/pad/stride、zp 0/128/255、s8/u8、ConvT k2/k4 axis1、K 分块 1/5/32、tile 1×1×1/7×3×5/16×8×32、1..4 核、workspace 少 1 字节拒绝、canary）在 x86_64 与 aarch64 均通过。
- 3 个真实帧（`00001408` M=152、`00008696` M=409、`00024955` M=346）× 1..4 核经生产路径执行；每核输出一致。
- **UINT8 结果**：`scatter_q` + 24 层 + `neck_concat` 共 26 个 UINT8 节点与冻结的独立 PyTorch 参考逐字节一致（3 帧 × 4 核，0 差异）。
- **浮点前置差异单列**：ARM 浮点前置（NEON attention 的 FMA GEMM 与 ARM libm）与 x86 C 顺序前置在 Q 边界前分别有 3,844 / 10,544 / 9,109 个 f32 元素不同（共 512,000），最大为几个 ulp；这些浮点差在本批 3 帧上未翻转任何量化边界（`scatter_q` 0 字节差），但跨架构不保证永远如此，属于已知限制。
- 以 ARM 自己的 Q 边界为输入，独立整数图重算 26 个 UINT8 节点与 ARM 生产输出 0 字节差（3 帧全部）；`quantize(ARM f32)` 与 ARM `scatter_q` 也 0 差。
- item60 复验（同 3 帧 × 1..4 核，含 arena scratch 与就地 Q）：整数节点 0 差、四核一致、`quantize(ARM f32)` 0 差；浮点前置差异计数与 item59 相同（3,844 / 10,544 / 9,109）。
- item61 复验（同 3 帧 × 1..4 核，融合 SCATTER_U8 + concat 就地复用）：整数节点 0 差、四核一致、`quantize(ARM f32)` 0 差；浮点前置差异计数与 item59/60 相同（3,844 / 10,544 / 9,109），属前置代码未改的预期。
- 未跑 22 帧/393 帧，不代表板端性能；QEMU 不作 10Hz/内存可行性承诺。

证据：`evidence_arm_final/summary.json`、`attribution.json`、`detection_match.json`。

## 5. 复跑入口

```bash
# PTQ（已有产物时拒绝覆盖）
/home/admin/anaconda3/bin/python tracker/nn_com/tools/quantize_gt548.py \
  --cfg <原yaml> --ckpt <原checkpoint> \
  --calib-list .tmp/2026-12-09/uint8-item51/calib_list.json \
  --eval-list .tmp/2026-12-09/uint8-item51/eval_list.json \
  --onnx <只读gt548_full.onnx> --out <新目录>

# 生成 v2 包
/home/admin/anaconda3/bin/python tracker/nn_com/tools/onnx_to_pack.py \
  --onnx <只读gt548_full.onnx> --out tracker/c/model/gt548_uint8 \
  --layer-names <gt548_full.layers.json> --meta-json <gt548_full.meta.json> \
  --quant-manifest <ptq/manifest.json>

# 构建
make -C tracker/nn_com ARCH=x86_64
make -C tracker/c ARCH=x86_64

# x86 三口径验收（22 正常帧 ×1..4 核 + 1 Fault）
/home/admin/anaconda3/bin/python tools/scripts/test/verify_uint8_model.py \
  --checkpoint <原checkpoint> --quant-manifest <ptq/manifest.json> \
  --pack tracker/c/model/gt548_uint8 \
  --runner tracker/c/build/x86_64/trk_model_quant_test \
  --frame-list .tmp/2026-12-09/uint8-item51/eval_list.json \
  --cores 1,2,3,4 --out <证据目录> --fp32-pack tracker/c/model/gt548_full

# 整数数学/卷积边界（双架构）
make -C tracker/nn_com ARCH=x86_64 quant
make -C tracker/nn_com ARCH=aarch64 quant

# v2 坏包负测
/home/admin/anaconda3/bin/python tools/scripts/test/verify_c_model_pack.py \
  --runner tracker/c/build/x86_64/trk_model_pack_test \
  --pack tracker/c/model/gt548_full --v2-pack tracker/c/model/gt548_uint8 \
  --legacy tracker/c/model/gt548_normal --workdir <任务目录>

# FP32 全量回归（旧 golden/ABI 不变）
make -C tracker/nn_com check

# item60 一条命令链（生成/对照 v2 包 → A-only 运行 → x86 22帧×4核 → ARM 3帧×4核+归属
#   → FP32 make check+API → v1/v2 坏包负测(含 alias/scratch) → pack 全量回归
#   → ASan/UBSan → RSS → 新旧包 A/B 全部 dump → 内存统计）
.tmp/2026-12-10/uint8-item60/run_all.sh
cat .tmp/2026-12-10/uint8-item60/chain_status.txt

# item61 一条命令链（生成融合包 → 与旧包结构对照 → x86 22帧×4核 → ARM 3帧×4核+归属
#   → FP32 make check/API → v1/v2 坏包负测(新包融合+concat别名, 旧包Q别名) → pack 回归
#   → ASan/UBSan → RSS → 新旧包 A/B 全部 u8 dump → 内存统计；可分段 bash run_all.sh p3 p4 ...）
.tmp/2026-12-10/uint8-item61/run_all.sh
cat .tmp/2026-12-10/uint8-item61/chain_status.txt
```

item59 链（历史，仍可复跑）：`.tmp/2026-12-10/uint8-item59/run_all.sh`。

arena 复算（不生成包，只跑新的离线规划并打印下界差距）：

```bash
/home/admin/anaconda3/bin/python .tmp/2026-12-10/uint8-item60/plan_stats.py
```

## 6. 回归结果（串行实测）

| 项 | 结果 |
|---|---|
| `make -C tracker/nn_com check` | 8/8 步通过：双架构净构建零告警；x86 301/301 + aarch64 301/301 算子对拍；x86 整网 137/137、aarch64 整网 117/117；禁用指令扫描零命中；libnnc 无动态分配 |
| 禁指令扫描 | 覆盖 `sdot/udot/smmla/ummla/usmmla/sqrdmlah` 等 A53 非 baseline 指令，零命中（本轮把 I8MM 族加入扫描正则） |
| 坏包负测 | v1 + v2 共 72/72 退出码符合预期（dtype/scale/zp/axis/字节长度/偏移/活跃区间别名/定义前使用/寿命结束后读/无生产者/meta/qws 计划等；item59 新增 3 例；item60 新增 11 例：alias 未声明同址、方向反、无 Q 边、偏移不符、重复声明与 scratch 越界/未对齐/尺寸 0/寿命不覆盖 attention/与活跃张量重叠/重复声明） |
| item59 arena 复排布 | 新 arena 2,560,000 B（item51 4,017,152 B，−35.7%）；并发峰值 2,560,000 B；达到声明寿命下界，差距 0 B；8,261,128 B 逻辑 tensor 复用 3.23×；weights.bin 逐位未变 |
| item59 v2 复验 | x86 22 正常帧 ×1..4 核 0 字节差 + 1 容量 Fault 按预期；子图 25 节点 ×1..4 核 0 差；ARM 3 帧 ×1..4 核以 ARM 自身 Q 边界为种子，25 个整数节点 0 差；跨架构 f32 前置差 3,844/10,544/9,109（共 512,000，按原口径单列）；RSS 1..4 核 7,596/7,652/7,788/7,980 KiB（重复测量 7.4–8.0 MiB）；ASan/UBSan 0 报错 |
| item59 新旧包 A/B | 同一真实帧 1/4 核全部中间 dump + dets 逐位一致（56/56 文件，`ab_compare.log`）；weights.bin 逐位不变，cfg 仅 offset 与 arena 行变化 |
| item60 arena 再压缩 | A-only：arena 2,560,000 B 不变、总内存 −352,256 B；A+B：arena 与并发峰值均为 2,444,288 B（VFE 396,288 + scatter f32 2,048,000），下界差 0 B，复用 3.38×；总常驻 3,378,112 B（item59 3,846,080，−467,968） |
| item60 v2 复验 | x86 22 正常帧 ×1..4 核 0 字节差 + 1 容量 Fault 按预期；子图 25 节点 ×1..4 核 0 差；ARM 3 帧 ×1..4 核整数节点 0 差、四核一致，f32 前置差 3,844/10,544/9,109（与 item59 相同，单列）；ASan/UBSan 0 报错 |
| item60 新旧包 A/B | 22 正常帧 ×1..4 核全部中间 dump（含 Q 输入 f32）+ dets 共 2,436 文件 / 539,627,680 B 逐位一致，0 差异；weights.bin 逐位不变，meta 仅 `arena_bytes` 一行变化，cfg 变化为 arena + 17 条 offset + `scratch`/`alias` 两行 |
| item60 A-only 运行 | item59 布局 + scratch 行（arena 2,560,000、scratch offset 0）经生产 loader/binder，core1/4 全部 dump 与旧包逐位一致 |
| item60 RSS | 1..4 核 6,828 / 7,116 / 7,132 / 7,252 KiB；同机旧包 7,440 / 7,752 / 7,456 / 7,788 KiB |
| 生产 v1 parity（双架构 1..4 核） | x86：23/23 帧（22 正常 + 1 容量负测）+ 6 组合成 case ×4 核，`failures=0`；aarch64：前 2/23 帧 0 失败后因另一 worker 启动训练任务、为避免争抢 CPU 主动停止（非 PASS，未完成的覆盖单列）；ARM 回归改由 `make check` 的 aarch64 301+117 与 pack 回归 3/帧覆盖 |
| converter/pack 全量回归 | `PASS 46, FAIL 0`；x86 23/23 帧（22 logits + 1 容量 Fault），aarch64 控制帧数 3/23（与既有 ARM 3 帧政策一致），旧 pack 逐位、golden 容差、阈值/权重/形状门禁全部通过 |
| 稀疏动态运行时 | 用 `.tmp` 重建的 2 输入 `dynamic_sparse` 派生包，x86/aarch64 1..4 核 A/B/行数变化/空帧/坏坐标/Fault 恢复 `fail=0` |
| 量化数学/卷积边界 | `make ... quant`：数学 25 项、卷积/反卷积 912 项，x86_64 与 aarch64(QEMU) 均通过 |
| tracker 契约/API | 双架构 `make test MODEL_DIR=./model/gt548_full` 通过（含 coreNum/后端白名单、空帧、Fault 恢复） |

注 1：FP32 aarch64 对拍最初暴露了 attention 工作区别名缺陷（NEON 整批中间区与行缓冲同址），修复后 301 全通过；该缺陷由本轮的工作区重构引入，已由既有 golden 回归捕获并修正。

注 2：生产 parity 的稀疏合成用例暴露了 v1 每核工作区未计入稀疏算子借用 im2col/convOut 的问题（3 个稀疏用例 × 多核失败），修复 `wsCoreGroups` 后 parity x86 全部用例 0 失败，aarch64 见 `regress2.log`；`trk_sparse_runtime_test` 用重建的 2 输入 `dynamic_sparse` 派生包（仅测试侧 `.tmp`）在 x86/aarch64 1..4 核全部 fail=0。

回归原始日志：`.tmp/2026-12-09/uint8-item51/fp32_make_check.log`、`regress2.log`、`packtest.log`、`parity_evidence.md`、`final_x86.log`、`final_arm.log`、`detmatch.log`、`arm_attr.log`。

item59 日志：`.tmp/2026-12-10/uint8-item59/chain_status.txt`（一条命令链的逐步退出码）、`chain_*.log`、`evidence_x86/summary.json`、`evidence_arm/attribution.json`、`packtest_x86.log`、`packtest_arm.log`、`genpack.log`、`diffpacks.log`、`plan_stats.log`。

item60 日志：`.tmp/2026-12-10/uint8-item60/chain_status.txt`（一条命令链的逐步退出码）、`chain_*.log`、`evidence_x86/summary.json`、`evidence_arm/attribution.json`、`compare_packs.log`、`chain_aonly.log`、`chain_ab.log`（2,436 文件 0 差异）、`chain_plan_stats.log`（A-only/AB 下界与总内存）、`asan.log`、`rss.log`。

item61 日志：`.tmp/2026-12-10/uint8-item61/chain_status.txt`（一条命令链 p0–p10 逐步退出码，全程 rc=0；过程现场备份 `chain_status.raw.txt`）、`chain_*.log`、`evidence_x86/summary.json`、`evidence_arm/attribution.json`（整数 0 差 + f32 前置差 3,844/10,544/9,109 单列）、`compare_packs.log`（op 34→33、arena 2,444,288→1,969,152、weights identical）、`chain_ab.log`（22 帧 ×4 核 26 个 u8 节点 2,288 文件 / 359,392,000 B 逐位一致）、`chain_plan_stats.log`（下界/分段峰值/总内存）、`asan.log`、`rss.log`。

| 项 | 结果 |
|---|---|
| item61 融合+concat 复用 | SCATTER+QUANTIZE→SCATTER_U8 融合与 `alias_concat 22 3 7 14 21` 落地；arena 2,444,288 → **1,969,152 B**（−475,136），距点容量下界 1,969,128 B 差 24 B（对齐）；填图段峰值 908,288、neck concat 段峰值 768,000；全局峰值 = op1 pts+VFE = 1,969,128 B（点容量卡住，spec 的 1,536,000/908,288 arena 目标在 pts cap 512 不变下不可达，口径更正后按实际收口）；总常驻 3,378,112 → **2,902,976 B**；weights.bin 逐位不变 |
| item61 v2 复验 | x86 22 正常帧 ×1..4 核 0 字节差 + 1 容量 Fault 按预期；子图 25 节点 ×1..4 核 0 差；ARM 3 帧 ×1..4 核整数节点 0 差、四核一致、`quantize(ARM f32)` 0 差，f32 前置差 3,844/10,544/9,109（单列）；ASan/UBSan 0 报错；RSS 1..4 核 6,452/6,836/6,836/6,836 KiB（item60 包同机 6,892/7,220/7,072/7,180） |
| item61 新旧包 A/B | 22 正常帧 ×1..4 核全部 u8 节点 dump + dets 共 2,288 文件 / 359,392,000 B 逐位一致，0 差异；weights.bin 逐位不变；genpack 与已安装包 `diff -r` 一致 |
| item61 坏包负测 | 新包 v1+v2 共 80/80（含融合 SCATTER_U8 边约束与 alias_concat 缺失/重复/区间/尺寸/寿命正负例）、旧包 72/72（item60 alias 行仍走原路径）、ARM 80/80 |

注 3：`trk_sparse_runtime_test` 的原 item41 工作目录已不在树内；本轮以只读 `sparse_chain_pack` 复制并补 `input 1 u16` 行重建测试包，未修改只读源。

## 7. 未完成 / 限制

- 未训练、未更新 BN、未换 student；量化模型只是库正确性验证载体，不替代板端小模型。
- 未上板；不声称实板 10Hz、整机内存或 4 倍加速。
- 默认 attention 上限 512；未构建 1024 主机档、未回放 393 帧（若需要应使用独立 1024 档并单列，不能混报本档）。
- 跨架构浮点前置存在 libm/FMA 级差异，ARM 整网输出与 x86 不逐位相同；整数段分别对独立参考逐位验证。
- 航迹级 GT 指标未实现；检测差异为同后处理下的客观对比，不设精度合格门槛。
- arena 规划是确定性启发式（5 顺序 × 2 适配 + 压紧），非 NP 最优；本模型当前 arena 1,969,152 B 已贴点容量下界（1,969,128 B，差 24 B 对齐余量），换模型或改图后需重新复算并报告差距，不能外推。
- 显式别名实现两种形态：Quantize 输入/输出（item60，同址、dst≤src、写入恰在 src 寿命终点）与 concat 输出覆盖输入连续区间（item61，区间连续、dst.bytes==Σsrc.bytes、前向安全拷贝）；其他重叠仍被 loader 拒绝。alias 组装箱用寿命并集，属保守处理。
- 全局内存峰值已被输入 pts（1,572,840 B）+ VFE（396,288 B）的点容量卡住；进一步下降需削减 pts cap（512→更小，属模型契约变更，未实施，仅作建议）。
- arena 内 scratch 尺寸与 `NNC_ATTN_MAX_M` 编译档绑定（默认 512 → 352,256 B）；1024 档需重新生成包，否则 loader/Open 拒绝，不能混用两档包。
