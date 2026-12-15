# item75 ② 整型稀疏内核 + 量化参数泛化报告

**日期**: 2026-12-15｜**工作树**: `tracker-c-single`｜**范围**: item75 ②（C 库 + v1 扩展包 + Python 工具链）
**结论**: 量化参数已泛化为 `{u8,s8,u16,s16}` dtype；新增整型稀疏 5 算子（`SPARSE_BUILD` 复用既有 u16 规则表实现，`SPARSE_SUBM/STRIDED` 新整型核，`TO_DENSE/FROM_DENSE` 量化保持）；v1 扩展包以 `qseg/qtensor/slayer_q/qlayer` 承载稀疏与稠密量化，v2 保持 `nSparse==0` 不变。原有回归全部不变（nn_com 301/301、net 137/137、234 组逐位对拍、tracker 基线），新增整型稀疏对 `quant_ref` 逐位对拍 3003/3003，端到端随机权重测试包（全链 u8 稀疏 + u8 稠密及 s8/u16/s16 档）经生产 loader/binder/net_run 逐 op 与 `quant_ref` 一致。

## 1. 问题与改动总览

- **原状**：`Nnc_QConvParam_t`/量化算子按 u8 写死，requant 仅输出 u8；稀疏算子仅 f32；v2 包 `pkValidateV2` 硬断言 `nSparse==0`，INT8 稀疏模型无法进 C 运行时（item71 PTQ 报告已标注此内核缺口）。
- **改动**：
  1. **量化参数泛化**：`nnc_quant.h/.c` 新增 `Nnc_QDType_t {U8,S8,U16,S16}`、`nnc_requantize_q`（RNE + zeroPoint + ReLU 下界 + 按档饱和，按档写 1/2 字节）、`nnc_quantize_q`/`nnc_dequantize_q`；旧 `nnc_requantize_s32`/`nnc_quantize_f32`/`nnc_dequantize_u8` 原样保留且 u8 档委托旧函数，逐位不变。`Nnc_QConvParam_t.dtype` 追加在结构体尾部（旧 u8 调用方前缀 ABI 不变；`test_quant.py` ctypes 同步补字段）。`nnc_conv2d_quant.c` 保留原 u8 通路，`s8/u16/s16` 走独立宽档标量通路；`nnc_quant_ops.c` 的 Q/DQ、量化 Concat、稀疏↔稠密量化均按 dtype 泛化（u8 路径等价）。`Nnc_Tensor_t.zeroPoint` 改为 `s32_t` 以容纳有符号零点。
  2. **整型稀疏 5 算子**：
     - `nnc_sparse_build.c` 无需改动（坐标/行号天然 u16 整数，规则表与 dtype 无关）；新增单测验证并确认 u16 容量（`NNC_MAX_CELLS=16000 <= 65535`、行上限 3096、单轴 200/120）。
     - `nnc_sparse_quant.c`：SubM/strided 共用整型核，复用 `nnc_sparse_map_fill`/`nnc_sparse_out_coords_shape`，按与 f32 核一致的 gather 方向（输出格 `(ox,oy)` 在核位 `kv=(ky,kx)` 接收输入 `ix=ox*s+kx-pad, iy=oy*s+ky-pad`，仅活跃输入格贡献；strided 输出坐标为格升序并集，subm 保持输入坐标序）；量化输入去 zp × s8 逐输出通道权重 → `int64` 累加（u16 全值域大 K 下避免保守 s32 界误拒）→ 检查落在 s32 契约内 → `nnc_requantize_q` 饱和写回；支持 `{u8,s8,u16,s16}`，权重布局 `(cout,cin,3,3)`。
     - `nnc_quant_ops.c`：`nnc_sparse_to_dense_quant`/`nnc_sparse_from_dense_quant` 按 dtype 1/2 字节保持读写，空格写输出 zeroPoint（反量化后为 0）。
     - `nnc_net_run.c`：量化分派由 `dtype==U8` 扩为 `nnc_dtype_is_quant()`，张量零/缩放来自张量元数据，容量统一按逻辑元素口径；稀疏整型路径校验 `qsparse` 参数 dtype 与 op/subm 一致性；稠密 `net_qconv` 校验参数 dtype 与张量一致。
  3. **pack 格式**：v1 扩展包新增行（旧包无这些行，校验语义不变）：
     - `qseg <id> <offBytes> <cnt> <s8|s32|u32>`：量化权重/参数段（字节偏移，64B 对齐，与 f32 `seg` 元素偏移并存，校验段字节区间不重叠且在 `weights.bin` 内）；
     - `qtensor <buf> <u8|s8|u16|s16> <c> <h> <w> <cap> <scaleHex> <zp>`：量化张量（cap 为逻辑元素容量，`bytes=c*h*w*elem`）；
     - `slayer_q <sparseIdx> <dtype> <multSeg> <shiftSeg> <scalesSeg>`：稀疏量化层 requant 段与档位（与输入/输出 `qtensor` 档一致，wSeg/bSeg 必须为 `s8`/`s32` qseg，校验 mult>=1/shift<=62/scales>0/零点范围/溢出界）；
     - `qlayer <layerIdx> <axis> <multSeg> <shiftSeg> <scalesSeg>`：稠密量化层（ax0=Conv2D、ax1=ConvTranspose2D），v1 量化稠密层要求 meta 带 `qws_*` tile 计划；
     - `input <buf> u8|s8|u16q|s16` 输入档 token。
     - `trk_model_pack.c` 对应解析/校验；`trk_model.c` 新增 v1 量化绑定（`mdlQSeg`/`mdlTensorElem`/qconv/qsparse/张量 dtype+scale+zp 复位），量化层跳过 f32 段绑定；顺手修复激活池 liveness 一处既有隐患：`cinit` 常量坐标 buf 原 `born=0xFFFF` 会被折叠与输入 buf 同址并被输入拷贝覆盖，现与输入一样 `born=0`（由 ONNX 流程调试暴露）。
  4. **Python 工具链**：
     - `quant_ref.py` 增加任意档 requant/quant/dequant、整数稀疏卷积（subm/strided）、to/from dense、通用整数卷积独立参考；
     - `int_sparse_pack.py`：按 item71 口径（激活 percentile/absmax 量化、s8 逐输出通道对称权重、s32 bias、定点 RNE requant）生成量化参数与 v1 扩展包；支持随机权重全链测试包（`build_chain_pack`：SUBM→STRIDED→TO_DENSE→CONV2D→FROM_DENSE）、单层测试包（`build_single_pack`）以及从 `onnx_to_pack` 转换结果构建（`build_from_conversion`）；
     - `onnx_to_pack.py` 新增 `--int-sparse-spec`/`--int-sparse-dtype`（稀疏/稠密量化链，当前要求量化输入；含 VFE/Attention/f32 前端的整网 pack 待 item71 新模型/后续扩展）；
     - `gen_int_sparse_pack.py`、`int_sparse_bridge.c`、`test_int_sparse.py`、`test_int_sparse_pack.py`、`test_onnx_int_sparse.py`；C 侧新增 `tracker/c/test/trk_int_sparse_test.c` 与 makefile 目标。

### v1 扩展 vs 放宽 v2 的选择论证（维持 v2 `nSparse==0`）

选择 **v1 扩展包承载稀疏量化，v2 维持 `nSparse==0`**：
- v2 的 arena/lifetime/alias/scratch/`tensor2` 全部围绕稠密 u8 链设计，放宽需同时新增稀疏跨 layout 张量（稀疏 `(C,rows,1)` 与稠密 `(C,H,W)` 的 cap/bytes 口径）、稀疏规则表/坐标生命周期、混合 dtype 的 arena 重叠与 alias 校验，且会改动 v2 已验收的负测矩阵（80/80 等）；改动面大且风险集中在生产 v2 加载器。
- v1 扩展包已具备 `slayer/shape/cinit/vfe/attn/pillar` 与生产 loader/binder/net_run/1..4 核路径（FP32 三分支即走此路径）；新增 `qseg/qtensor/slayer_q/qlayer` 是纯增量行，旧 v1 包逐位不变，v2 校验代码零改动（`pkValidateV2` 的 `p->nSparse` 硬断言保持原样）。
- 代价/边界：当前 v1 量化仅支持 conv/稀疏链（`CONCAT/ADD/SCATTER` 在 v1 量化张量上明确拒绝，`Quantize/Dequantize` op 未纳入 v1 校验），量化输入需由包输入或 `qtensor` 边界给定；因此模型若为 f32 前端 + 量化稀疏/稠密尾，后续需在 v1 增加 Quantize 边界 op 或待 v2 稀疏元数据方案。本报告如实标注，不在本轮假报全模型 INT8 包。

## 2. 验证结果

| 项 | 结果 |
|---|---|
| nn_com 单测 `nnc_test` | 301/301 PASS（不变） |
| nn_com 整网 `nnc_net_test` | 137/137 PASS（不变；`sizeof(Nnc_Ctx_t)` 17344→20416 B，`qsparse[32]` 占 +3072 B，资源审计同步更新） |
| 量化数学 `nnc_quant_test` | 25/25 PASS |
| 量化内核 `nnc_quant_kernel_test` | **13240/13240 PASS**（原 1045 + 新增 dtype requant/quant/dequant、宽档稠密 conv、稀疏 5 算子、拒绝路径、独立 int64 参考；修复了旧用例 LCG 低 2 位短周期导致 4×4 画布坐标重复的测试缺陷） |
| 234 组逐位对拍（3 帧 ×3 支 ×1/4 核，每支 74 文件 + 合并 dets vs item70 基线） | `branches_checked=18 fail=0`，全部逐字节一致 |
| tracker 回归 | contract rc=0；api full/normal rc=0；pack full/normal/uint8/sparse rc=0；sparse_runtime 1..4 核 fail=0；v2 quant 包（gt548_uint8）core1/core4 26 份 dump 逐字节一致、reopen rc=0；three_branch v2 8 帧 ×1/4 核 all_pass |
| 整型稀疏对 `quant_ref`（`test_int_sparse.py`） | **3003 checks / 0 failed**：requant/quant/dequant 四档全组合、宽档稠密 conv（s8/u16/s16）、稀疏 5 算子随机/边界/空集/拒绝路径逐字节一致；36 个 golden 稀疏用例 ×2 档（u8/u16）共 72 组 0 字节差且 outCoords 与 f32 golden 一致 |
| 稀疏整型 vs f32 容差（item71 PTQ 口径：u8 激活/s8 逐通道权重/s32 bias/定点 RNE） | **u8**：rel_l2 min/mean/max = 1.10% / 1.85% / **2.98%**（≤5% 口径，item71 logits 1~4%），命中率（|err|≤max(4·out_scale,5%·max|ref|)）36/36 用例 **100%**；**u16**：rel_l2 0.54% / 0.73% / **1.19%**（≤2%，剩余误差来自 s8 权重），命中率 100%；**u16 近无损专项**（s8 精确整数权重、mult=1/shift=0，仅 u16 激活/输出舍入）rel_l2 max **4.25e-08**（≤1e-3） |
| 端到端随机测试包（`test_int_sparse_pack.py`） | **19 checks / 0 failed**：u8/s8/u16/s16 ×（全链 5 op 稀疏+稠密，1/4 核输出逐字节一致 + 单层包）逐 op vs `quant_ref` 0 字节差；坏包负测 3/3：缺 `slayer_q` 拒绝、`qtensor` 与 `slayer_q` 档不匹配拒绝、v2 包夹带 `slayer`（nSparse>0）拒绝 |
| ONNX 流程（`test_onnx_int_sparse.py`） | **3/3 通过**：`sparse_subm/sparse_strided/sparse_chain` ONNX → `onnx_to_pack --int-sparse-spec` → v1 quant pack → C runner，逐 op 输出/坐标与 `quant_ref` 一致，1/4 核一致 |

### 既有/环境相关失败（非本轮引入，如实列出）

- `trk_postprocess_test`（gt548_full/normal）：SIGSEGV(139)，`UNIFIED_POOL_REPORT.md §7.5` 已记录为合并池之前既有现象。
- `trk_model_runtime_test ./model/gt548_full`：fail=1；`gt548_full` 的 `pillar` 行缺 `maxPillars`（缺省 512），513 点不触发 Fault（该测试按 legacy/上限语义编写）；`gt548_normal` fail=0。`pp/runtime/sparse_runtime` 均需带包参数（无参 rc=2 为既有）。
- `test_quant.py`：11/12 通过（含 `test_c_kernels_match_torch_int64`）；`test_real_schema_reader` 因环境缺 `/mnt/d/DataSet/548/.../POINTS/struct.json` 报 FileNotFoundError，与代码无关。
- 本轮未跑 aarch64/QEMU 与 ASan（未改浮点路径；整型稀疏核为纯整数标量，NEON 未新增）。

## 3. 边界与未完成项

1. v1 扩展包量化仅支持 `SPARSE_SUBM/STRIDED/TO_DENSE/FROM_DENSE` 与 `CONV2D`（`qlayer` 校验支持 ConvTranspose2D axis1 但 `onnx_to_pack` 流程暂只生成 CONV2D）；`CONCAT/ADD/SCATTER` 上的量化张量在 v1 明确拒绝；v1 未含 `Quantize/Dequantize` op，因此 f32 前端 + 量化尾的整网 pack 留待 item71 新模型落地（或后续在 v1 增加 Quantize 边界 op / 评估 v2 稀疏元数据）。
2. u16/s16 为同模板预留：C 内核与 v1 pack 已支持并有单测/端到端对拍；未进入 v2 `tensor2`（v2 维持 u8 dense 现状），未在真实板端测时延/内存收益。
3. 整型稠密宽档 (`s8/u16/s16`) 走标量参考通路，未做 NEON 优化/多核并行；u8 稠密仍走原 int16 tile GEMM 路径（逐位不变）。
4. 量化精度结论仅为单层/薄链随机权重与 golden 稀疏层；不代表 item71 完整 4 支模型 INT8 掉点（见 item71 PTQ 报告）。

## 4. 复现命令（仓库根目录）

```bash
# 构建
make -C tracker/nn_com ARCH=x86_64 ATTN_MAX_M=512 -j4
make -C tracker/c    ARCH=x86_64 ATTN_MAX_M=512 all -j4

# nn_com 全量回归
cd tracker/nn_com && ./build/x86_64/nnc_test verify/report_x86_64.txt \
  && ./build/x86_64/nnc_quant_test && ./build/x86_64/nnc_quant_kernel_test \
  && ./build/x86_64/nnc_net_test verify/report_net_x86_64.txt 0 && cd ../..

# 新增整型稀疏对 quant_ref（随机 + golden 容差）与 v1 包端到端 / ONNX 流程
/home/admin/anaconda3/bin/python tracker/nn_com/tools/test_int_sparse.py
/home/admin/anaconda3/bin/python tracker/nn_com/tools/test_int_sparse_pack.py
/home/admin/anaconda3/bin/python tracker/nn_com/tools/test_onnx_int_sparse.py

# 单层 / 全链随机测试包单独生成
/home/admin/anaconda3/bin/python tracker/nn_com/tools/gen_int_sparse_pack.py \
  --out-dir .tmp/item75-pack --mode chain --dtype u8
# 运行: tracker/c/build/x86_64/trk_int_sparse_test <pack> <pack>/input_feat.bin <pack>/input_coords.bin 1 <out_dir>

# 234 组逐位对拍（三分支 FP32 包 vs item70 基线）
bash /mnt/c/tmp/item71pool/bw2.sh

# tracker 基线（带包参数）
cd tracker/c && build/x86_64/trk_contract_test && build/x86_64/trk_api_test ./model/gt548_normal \
  && build/x86_64/trk_model_pack_test ./model/gt548_full \
  && build/x86_64/trk_model_pack_test ./model/gt548_uint8 \
  && build/x86_64/trk_sparse_runtime_test \
     /home/admin/orca/workspaces/RadarPillar/nn-com-netrun/tracker/nn_com/build/onnx_pack/sparse_chain_pack \
     /home/admin/orca/workspaces/RadarPillar/tracker-c-single/.tmp/2026-12-09/uint8-item51/dynamic_sparse \
     /home/admin/orca/workspaces/RadarPillar/nn-com-netrun/tracker/nn_com/build/onnx_pack/cases/sparse_chain.in.bin
```

证据目录：`.tmp/2026-12-15/item75-int-sparse/evidence/`（回归日志与 JSON 摘要；临时编辑脚本已清理）。
