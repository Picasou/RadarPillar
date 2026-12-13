# 完整雷达柱检测基础模型包接入验证报告（gt548_normal）

> 2026-12-08，item 41；未 commit/push，未训练，未改 golden/公开 ABI/只读依赖源。
> 本报告明确分离默认部署验证档（512）与 host 兼容性验证档（1024），QEMU 不代表上板性能。

## 问题与原因

旧生产 loader 静默忽略扩展行，硬编码前置段/固定 buffer 布局，且 buffer 0 永远绑定外部点云。
完整 ONNX 转换包会复用 buffer 0，模型终点为 logits，不能沿用旧 31-op 的尾部 NMS 假设。
旧接口还把模型 Fault 当成零检测，掩盖真实容量失败。

本次改为严格描述与容量/ownership 计划，模型执行和应用后处理分离，每帧复位动态状态，
使用既有 `TRK_ERROR` 传播错误；旧包保留显式 legacy 兼容路径，不改变跟踪算法或数值 golden。

## 两档判定

| 验证档 | 容量宏 | 结论与边界 |
|---|---|---|
| 默认部署验证档（512） | `NNC_ATTN_MAX_M=512` | 22正常帧、1预期Fault与专项验证；路边91帧通过；切入302帧在第130帧容量Fault，不计完整393帧通过 |
| host 兼容性验证档（1024） | `NNC_ATTN_MAX_M=1024` | 独立目录完整重编，用于原1024容量旧C基线兼容性对拍；不决定F2H部署容量 |

实际全量统计：路边91帧最大M=355，超过512为0；切入302帧最大M=595，超过512为2帧，
首超限序号130/source frame52563，M=564，1850点；另一帧为序号132/source52565，M=595，1918点。
不存在超过1024的帧。
默认512档 `Trk_Step` 返回 `TRK_ERROR`，CLI exit5，已完成129帧；不截断/丢弃柱，不忽略失败。

## 实际执行记录

### 实现前失败测试

旧加载器实际运行初轮14项，PASS2/FAIL12：完整新包、未知行、重复op、坏版本、缺tensor/vfe/shape、
dtype和参数/容量错误等被错误接受；权重越界拒绝。补测稀疏slayer/cinit也记录旧加载器忽略行为。
不是只编写用例而不执行。

### 默认512档

所有实现收敛后串行重跑完成，最终命令链 exit0；结果与首轮一致：

- x86_64/aarch64：每架构23帧清单，**22正常帧** logits 与 `nnc_pack_run` 位模式相同，
  core1/2/3/4各22/22；另 **1容量Fault**，不计入正常输出。
- 新显式后处理与旧31-op包 detections 每架构22/22逐字节、顺序相同；PyTorch logits
  逐元素 `abs(d)<=1e-4+1e-4*abs(ref)` 每架构22/22。
- 9种合成图每架构 ×4核 =36执行通过；其中3种稀疏图坐标/行数12/12逐位。
- loader 43项正负测（版本/未知重复缺项/权重hash/范围/容量/dtype/epsilon/几何/meta形状/稀疏等）。
- 独立后处理：同分cell降序、低速fallback、速度ellipse、坏shape与零检测。
- 运行时：M=0/512/513、超点容量、坏输入shape、Fault后恢复，1/2/3/4核。
- 动态稀疏机制：坐标A/B、行数变化、空帧、坏坐标、Fault恢复，1/2/3/4核；不是trained稀疏模型精度。
- 稀疏↔稠密合成回环：双架构×四核8/8，生产输出与host输出和原输入位模式相同，坐标逐位，exit0。
- ASAN+UBSAN：应用加载/释放、运行时、动态稀疏、后处理四专项exit0；nn_com静态库本身未instrument，
  不能将该结论表述为整库全路径sanitizer覆盖。

### host1024档

独立 `build/x86_64_m1024/`，nn_com/tracker/scheduler/调用方均 `-DNNC_ATTN_MAX_M=1024`。
运行时 M=0/1024/1025、Fault恢复与错误传播四核通过，不能用512档负测替代本档边界。
首轮旧/新包 ×core1/2/3/4 ×两序列共16次真实CLI回放全部exit0，
每次0200/0201与修改前旧C基线逐字节相同；每包每核覆盖完整393帧，不截断柱。
代码收敛后再次净构建独立1024目录，最终重复上述16次回放仍全部exit0且逐字节一致；
API/contract/loader43/后处理/动态稀疏/1024与1025边界四核均exit0。原基线哈希：

| 序列 | 帧/0201记录 | 0201 SHA256 |
|---|---|---|
| 路边静止 | 91 / 151 | `0508c4f06b7f9594183ff0b9ab42f15be01e16157595d8ad217dce2ffcca98ea` |
| 切入切出 | 302 / 645 | `375d4120d501f914e7d17fc58be4ac1e2f9e7087a584313ef9848fb9c9584d2e` |

### nn_com 独立harness

首次 `make check` exit2：源依赖的7个已验收net辅助文件未同步，导致旧汇总为115用例/137PASS、
没有SKIP字段，与新run_check严格匹配不符；数值日志FAIL0但**不能算check通过**。
逐文件比较并补齐源快照后，第二轮 `make check` **8/8、exit0**：
双架构零告警、x86_64 301/301、整网137/137；aarch64 301/301、NEON/ref164/164、
整网117/117（默认3整网帧）、指令扫描零命中、两架构libnnc.a无动态内存引用。
完整pack两架构全23帧另列，不能用check的ARM3帧冒充全帧。

首次应用首帧曾exit139：nn_com头部容量变化，但旧Make没有头依赖，造成旧对象的Nnc_Ctx_t布局混链。
净构建恢复后通过，已补头依赖，并用两档独立目录/一致容量宏阻止重现；不隐藏初次失败。

## Python跨实现393帧

使用原模型checkpoint和当前工作树Python tracker，输入/输出均为任务副本，无训练。
环境缺pcdet.version和viz_common，使用已安装pcdet及显式可视化import路径恢复，未改Python源。
最终Python CLI exit0。

| 序列 | 帧头/目标数/id | 0201记录完全相同 | 差异 |
|---|---|---:|---|
| 路边静止91帧 | 相同 | 151/151 | 0200/0201逐字节相同 |
| 切入切出302帧 | 相同 | 627/645 | vx×3、heading×4、x×1各最大1量化单位；yawRate×13最大13单位（0.13°/s） |

上述为实际全序列量化结果，不能称全部差异≤1或C/Python逐字节全等。
旧C与Python已存在的算法/浮点差不在本次改动中修补；不修改golden或跟踪器来追平报告。

## 内存

| 项 | 默认512档 | host1024档 |
|---|---:|---:|
| 单个Nnc_Ctx_t | 1,456,320 B | 1,786,048 B |
| 4核上下文合计 | 5,825,280 B | 7,144,192 B |
| 新包tensor ownership合计 | 9,137,128 B | 9,137,128 B |
| 新包权重 | 3,253,696 B | 3,253,696 B |
| 模型层单核合计（ctx+tensor+权重） | 13,847,144 B | 14,176,872 B |
| 模型层4核合计（4ctx+tensor+权重） | 18,216,104 B | 19,535,016 B |

不含pack描述、tracker状态、前端、线程栈、allocator或回放缓存，非板端RSS/性能估算。
本任务仅报告上述静态分配/context/回放正确性，不是F2H运行时安全余量或实时性能。
旧报告中的1.9MiB模型净预算、425MMAC算力上限、1.51MiB小模型可上板结论已撤回，
不得沿用为已证结论；本任务不重新审计硬件，也不据此恢复任何小模型训练路线。
1024档每ctx增加329,728B，4核增加1,318,912B。
legacy包在本实现包含独立输入副本，tensor合计14,977,128B，非旧报告不分配buf0的13,404,288B。
新包只分配6个复用buffer，较本实现legacy tensor减少5,840,000B，未作额外跨buffer内存池优化。

## 最终串行命令与证据

证据归档在 `docs/model_pack_evidence_20261208/`，`evidence_index.json`列出每个小型日志/JSON/CSV的SHA256；
不包含golden、大型输入或build目录。`final_commands.json`记录默认512各命令真实退出码，
`final1024_commands.json`记录host兼容档命令，不能混合计数。

| 命令/覆盖 | 档 | 实际结果 |
|---|---|---|
| `make -C tracker/nn_com check ATTN_MAX_M=512 TEST_CWD=<只读staging>` | 默认512 | 8/8，exit0 |
| `test_onnx_pack.py --arch x86_64,aarch64 --arm-frames 0 --golden-net <只读路径> --reuse-onnx-dir <只读ONNX>` | 默认512 | PASS47/FAIL0，exit0；每架构22正常+1Fault，权重14段/24层逐位 |
| C两架构构建/contract/API旧新包/独立后处理/runtime/sparse runtime | 默认512 | 各命令exit0；M0/512/513、四核恢复覆盖 |
| `verify_c_model_pack.py ... --arch <两架构>` | 默认512 | 每架构43/43，exit0 |
| `verify_c_model_parity.py ... --arch x86_64,aarch64 --cores 1,2,3,4` | 默认512 | 最终exit0；每架构22正常×4核逐位、1预期Fault、9合成×4核及12坐标逐位，FAIL0 |
| 原容量旧新包 ×两序列×四核真实CLI回放 | host1024 | 最终净重编后16/16 exit0、0200/0201与原基线逐字节；每包每核完整393帧 |
| 净构建/contract/API旧新包/loader43/后处理/动态稀疏/runtime四核 | host1024（x86_64） | 各命令exit0；M0/1024/1025，未扩为ARM host兼容档 |

## 文件交付范围

- 生产：`inc/trk_model_pack.h`、`src/trk_model_pack.c`、`src/trk_model.c`、
  `inc/trk_postprocess.h`、`src/trk_postprocess.c`、`src/trk_api.c`、`src/trk_sched.c`、
  `inc/trk_internal.h`与`makefile`。
- 测试：既有API测试补错误传播；新增pack/parity/runtime/postprocess/sparse runtime/pillar统计C入口，
  `tools/scripts/test/verify_c_model_{pack,parity}.py`与`verify_c_model_profiles.sh`。
- 模型：`model/gt548_full/{trk_model.cfg,meta_flat.txt,weights.bin}`。
- 文档：API/DELIVERY、MODEL_PACK/REPORT/MANIFEST及小型证据目录。
- 依赖：31项同步来源详见manifest（含3个模型包文件）；只带必需计算/转换/验证文件，
  不复制golden/build大目录、不删除目标独有文件。

授权文件完整清单保存在证据目录`modified_files.json`，不包括前任未提交两文件与证据自身。

## 限制与复跑入口

- 默认512档不能完成该切入302帧；host1024通过只证明兼容，不证明F2H可行。
- trained动态稀疏完整模型尚无精度结论；当前验证是生产绑定机制与合成/静态坐标链。
- 稀疏多核为明确串行回退；NEON attention沿用单核，不能声称所有热点已并行。
- 未上板，QEMU仅正确性，不报A53/F2H性能。
- `MODEL_PACK.md`给出构建/复跑命令，`MODEL_PACK_MANIFEST.json`记录31个同步文件的源与目标哈希、
只读完整ONNX/sidecar来源以及本地适配理由。计算实现和头文件与源快照完全一致，
本地差异仅构建/测试路径与退出码可靠性适配。前任未提交的`MEM_ANALYSIS.md`与`tools/mem_analysis.py`保持原内容。

## 独立运行验证：真实 CLI

**结论：PASS（遵守默认512容量限制；不代表512完成393帧）。**

1. 正常路径：默认512档完整新包回放路边91帧，exit0，151条航迹。
2. 容量探测：同一CLI回放切入，完成129帧后输出 `model: 推理Fault N=1850 M=564 attention_limit=512`，
   `step: 模型 Fault, 本帧不更新航迹`，exit5；没有静默零检测成功。
3. 坏包探测：在任务副本cfg追加未知行，真实CLI初始化拒绝，exit3；未写原数据集。
4. host1024档最终新旧包393帧×四核正常回放，全部exit0，0200/0201与原基线逐字节。

CLI原始输出见证据目录的`surface*.log`与`final1024_replay/replay*.log`。
默认512不能完成该切入数据是已确认限制，不以host1024通过掩盖。

## 独立检查记录

- 实际入口使用 `trk_replay <cfg> --seq <副本>`，不以内部函数调用代替全链路回放。host1024首轮16次回放已保留各自CLI输出；默认512真实容量失败单列。
- GCC `-fanalyzer -Wall -Wextra -fsyntax-only` 检查全部应用src，exit0无诊断，不能替代runtime证据。
- 代码检查重点覆盖 buffer0调用方ownership、每帧shape/坐标状态、Fault传播、未知/重复/缺失描述和decode只调用一次。
- 计算依赖头/源码与只读源manifest逐文件hash一致；本任务仅改应用适配、构建与harness接入。
