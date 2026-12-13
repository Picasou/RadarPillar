# tracker C API

> 1..4 核端到端跟踪库。回放点云 → 特征 → `nn_com` 模型 logits → 显式检测后处理 → 跟踪 → 0201 航迹。
> 对外头 `inc/trk_api.h`，全部符号 `Trk_` 前缀，C99；应用初始化与首次多核执行分配内存，后续帧复用。`nn_com` 库内无动态内存引用。

## 1. 生命周期

```c
#include "trk_api.h"

Trk_Cfg_t cfg;
Trk_CfgLoad("trk.cfg", &cfg);          /* 或 Trk_CfgDefault 后逐项填 */
if (!Trk_Init(&cfg)) { /* 失败 */ }

Trk_In_t in;                            /* 每帧填 dets / vds / vdd */
Trk_Obj_t objs[TRK_MAX_OBJS];
Trk_t     trks[TRK_MAX_TRKS];
Trk_Out_t out = { .objs = objs, .trks = trks };
Trk_Status_t st = Trk_Step(&in, &out);  /* out.objs / out.trks 由调用方提供 */

Trk_Timing_t tm;
Trk_GetTiming(&tm);
Trk_Deinit();
```

| 函数 | 说明 |
|---|---|
| `Trk_Init(cfg)` | 读 cfg + 模型包，建 nn_com 上下文；`coreNum` 不在 1..4 / 非 `native` 后端 / 非 KF 滤波 → 拒绝返回 `FALSE` |
| `Trk_Step(in, out)` | 单帧；`in->dets` 指向 `Trk_Det_t[detNum]`，`out->objs/trks` 缓冲由调用方提供且**不会被清空** |
| `Trk_GetTiming(out)` | 最近一帧的 load / preprocess / inference / tracker / total（ms） |
| `Trk_Deinit()` | 释放模型与工作区；重复调用安全 |
| `Trk_Version()` | 版本串 |

`Trk_Status_t`：`TRK_OK` 正常；`TRK_NO_FRAME` 当前帧无有效输入；`TRK_END` 序列结束；`TRK_ERROR` 运行错误（未初始化、输入指针不符、模型/容量 Fault）。单帧推理失败立即返回错误，不更新该帧航迹；下一帧重置模型状态，可恢复。零检测与错误严格区分。

## 2. 输入输出契约

- `Trk_Det_t` 24 B、`Trk_DetHead_t` 8 B：与源 0100 / 0101 布局逐字节一致。
- `Trk_t` 64 B：与源 0201 `Raw_Trk` 逐字节一致，字段偏移在头文件内用 `TRK_STATIC_ASSERT` 锁定
  （偏移 35 / 57 为对齐 pad，恒写 0）。
- `Trk_Out_t`：`objs` 是检测目标（浮点），`trks` 是上桌航迹（定点），`trkNum` 为其中 `obstacle_prob != 0` 的条数。
- `Trk_Vds_t` / `Trk_Vdd_t`：安装参数与自车运动；`Trk_Step` 只用 `vdd.speedMps / yawRateRadps`，
  `vds.cycleS` 当前固定 0.1 s（与 Python 参考一致）。

## 3. 配置 `trk.cfg`

ini 格式（`key = value`，`#` 注释），键见 `inc/trk_cfg.h`。`Trk_Cfg_t` 只承载平台/模型/阈值类参数；
滤波与管理的细节参数（KF 的 `q_acc` / `R`、`birth_heat` / `death_heat` / `prob_output`、合并门限、
type markov、速度量测链）不在结构体内，取值在 `src/trk_api.c::apiFillParam` 固化，
与 `tracker/python/cfg/cfg.yaml` 当前配置一致（见 DELIVERY.md「参数对齐」）。

## 4. 模型包

`Trk_Init` 只读转换产物，目录（缺省 `model/<name>/`）含三个文件，由 `tools/export_model_pack.py` 生成：

| 文件 | 内容 |
|---|---|
| `trk_model.cfg` | 扁平文本。`op <序号> <op> <in0> <in1> <in2> <out> <param>` 算子表（31 条，buf 255 = 无）；`seg <段号> <off> <cnt>` 权重段（62 段，`weights.bin` 内 f32 偏移/长度）；`layer <名> <op> <k> <s> <prepad> <pad> <relu> <cin> <cout> <bufIn> <bufOut> <wSeg> <bSeg>` conv 类层（24 条） |
| `weights.bin` | BN 已折叠的权重与 bias，单个 f32 数组，文件长度 64 B 对齐 |
| `meta_flat.txt` | `weights_bytes / weights_f32 / weights_sha256`；网格与解码标量 `grid voxel pcr vfe_* attn_* dec_* ell_*` |

上述为旧模型包的兼容格式。新完整模型包由 `tracker/nn_com/tools/onnx_to_pack.py` 生成，
支持 `slayer/vfe/attn/pillar/tensor/shape/cinit/input/output`，30 op 止于 logits。
严格校验版本、重复/未知/缺失描述、dtype、权重 SHA256/段范围与长度、参数引用、静态拓扑与容量、几何和全部后处理阈值。
扩展格式按段引用绑定参数，不硬编码前 14 段；只有明确 legacy 分支保留旧布局约定。
详细格式、运行边界、双容量构建和复跑命令见 [MODEL_PACK.md](MODEL_PACK.md)。

## 5. 流水线（单帧，单核顺序）

```
Trk_FeatureBuild    Trk_Det_t[] → pts6 (N,6) = [x,y,z,dop_x_gnd,dop_y_gnd,rcs]   对齐 build_msr_features
      │             ROI 内无点 → 跳过推理（同 detector.run 的 in_roi 判定）
Trk_ModelRun        模型图：pillarize→vfe→attention→scatter→24 conv→2 concat→logits
Trk_PostprocessRun  trk_postprocess.c：绑定包阈值，调用 nnc_decode_nms_ellipse 一次（legacy尾部已执行则不重复）
apiDetsToObjs       score ≥ cfg.scoreThres；heading = atan2(vy,vx)；type = 1
Trk_FilterPredict   ego 补偿 → CV 外推 → P = FPFᵀ + Q
Trk_MatchRun        欧氏代价表 → 唯一边直接配对 → 冲突子图 KM
Trk_UpdateRun       KF 量测更新（Joseph）→ 类型 / 尺寸 / 航向 → history
Trk_ManageCreate    未关联观测建轨（近距抑制、近轨抑制、ID 1..500 最小空闲）
Trk_ManageDelete    中心出界 / coast ≥ death_heat
Trk_ManageMerge     马氏判距 < merge_dist 合并（存活者 = 寿命长者，平龄 id 小者）
Trk_ManageOutput    存在概率记分，三条件锁存 obstacle_prob；航向取速度方向
Trk_OutFromState    → Trk_t 64 B（银行家舍入、位级回绕，对齐 _trk_to_raw）
```

## 6. 构建与测试

```
cd tracker/nn_com && make ARCH=x86_64 && make ARCH=aarch64     # 先出 libnnc.a
cd tracker/c
make ARCH=x86_64                    # build/x86_64/{libtrk.a, trk_replay, trk_contract_test, trk_api_test}
make ARCH=aarch64                   # Xilinx GCC 12.2 交叉构建
make contract                       # ABI 契约：24 B / 64 B + 全部字段偏移
make apitest                        # 核数 / 后端 / 空指针 / 容量Fault传播与恢复（aarch64 经 qemu）
make run SEQ=<序列目录>              # 回放落 0200/0201.<suffix>.bin，打印分段计时
```
