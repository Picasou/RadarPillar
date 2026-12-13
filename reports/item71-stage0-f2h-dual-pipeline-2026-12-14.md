# item71 阶段 0 报告：380m 分段检测 + freespace 双头训练管线（就绪，未启动训练）

日期：2026-12-14 ｜ 分支：`iHoward_PC/f2h-two-route-pilot` ｜ 状态：**准备件全部完成，按主人 HOLD 指令未启动任何训练（含冒烟）**

---

## 一、做了什么（什么问题 → 做了什么 → 什么结果）

**问题**：检测 backbone 覆盖扩到 380 m、freespace 保持 200×80 口径不动、实验 A（两阶段）/B（联合 λ=1.0）双路线训练前的全部数据与管线准备。

**结果**：管线就绪并通过单元级验证；数据格式全部破译并对拍通过；训练方案待主人确认后放行。

### 1. 数据准备（pkl + FREESPACE bin 读取）

| 项 | 结果 |
|---|---|
| pkl 生成 | `tools/scripts/data/create_gt548_infos.py` + `create_gt548_v3_infos.sh`；**23,125 帧全量**（training 20,762 / testing 2,363，与 IMAGESETS 行数一致，0 缺 POINTS / 0 缺 FREESPACE）；每帧 info 含 point_cloud / image / param(ego) / annos(LABELS bin 解析) / freespace 存在性 |
| 10 帧抽查 | annos（xyzwlh/heading/type/vel）与 LABELS bin 逐字段一致，ego_speed/yaw_rate 与 PARAMS_DYNAMIC 一致，**PASS** |
| FREESPACE bin 格式 | 8B 头（4×u16）+ 14B/点（u16 线id+序号 + f32 x/y/z）；实测每帧 0–33 条线，**线最远 102.9 m** |
| 栅格化 | `pcdet/datasets/msr/freespace_bin_utils.py`，规则与 fs548_prepare.py（Fix 1 版）逐位一致：0.5 m 插值、中心格 1.0 + 四邻 0.5、clip_y=False、200×80 口径（40 行×100 列，2×1 m 格）；**全量 23,125 帧与 golden 对拍 PASS** |
| MsrDataset 集成 | `__getitem__` 增 `FREESPACE_GT_DIR` 分支：`'FREESPACE'` → bin 直读栅格化；目录无 bin 时回落 LABELS_MAP npz（fs548 兼容）；输出 `gt_boundary_map{0,0.5,1}` + `gt_boundary_valid{0,1}` (40,100) |

### 2. 模型（RadarPillarDual 双头）

- **检测基座**：三支分段 TransformBackboneSparse（near 0–34 / middle 30–184 / **far 180–380**，格 1.0×0.5 / 1.0×0.8 / 2.0×1.0 m，共享权重）——沿用户已验证划分，唯一改动 far 300→380（BEV 格数 64→100）。
- **fs 特征支（新增第 4 路）**：分桶 x[0,200] y±20、voxel(1.0, 0.5) m → BEV (80,200) → backbone 输出 **(40,100) = 2×1 m 格，与 fs GT 栅格逐格对齐**；vfe/attention/scatter/backbone 与检测三支共享权重（`_tie_weights`），只出特征不出检测框。
- **fs 头**：fs548 `FreespaceHeatmapHead` + `HeatmapFocalLoss` 照搬（focal α2β4 + dice×2 + NEIGHBOR_IGNORE + valid 列掩码 + SE）；IN_CHANNELS=96（吃 fs 支 96ch backbone 输出）。
- **loss**：`loss = det_loss + FS_WEIGHT × fs_loss`（λ=1.0 起步）；`FREEZE_BACKBONE=true` 时检测全部参数 requires_grad=False + BN 固定 eval（只训 fs 头 28,297 参数，已验证）。
- **多类别 head（新增 `TransformCenterHeadMulti`）**：TrunkVel 8-cat（offset2+log_lw2+sin_cos2+vel2）+ 分支核心区归属 + spatial_mask；**逐类 velocity_ellipse NMS**（与 classless 基线同口径）+ 多类别三支合并（`_merge_predictions` 双格式兼容）。
- **类别映射（框尺寸实测标定）**：type 1=vehicle→Car（n=10,037，len~4.4 m）、2=pedestrian（n=5,044）、3=cyclist（bicycle/motorcycle，n=3,741，len~1.9 m）、5=large_vehicle→Truck（n=173，len~8.4 m）；**type 7=other（n=163，0.85%）不训练**，数据侧按 CLASS_NAMES 过滤剔除。

### 3. GPU 单元冒烟（非训练进程，仅前向/反向验证）

| 项 | 结果 |
|---|---|
| 模型构建 | 242,805 参数（含 fs 头 28,297）；hm 4 通道 |
| 训练前向 | `total_loss=6335.8（det）+ 13.4（fs）`，tb 分键 near/middle/far 的 hm/loc/vel + fs_loss |
| 反向 | fs 头梯度非零；FREEZE_BACKBONE 后仅 fs 头可训、基座 BN 全 eval（87 个 BN 复核 0 个漏冻） |
| eval 前向 | `freespace_map (1,1,40,100)`；pred 输出 pred_boxes(N,9)/pred_scores/pred_labels |
| DataLoader | batch 组装全键齐全（三支 + fs 支 voxels + gt_boundary_map/valid），连续两个 batch OK |

### 4. 实验 A/B 管线（脚本就绪，未启动）

| 实验 | 配置 | 脚本 |
|---|---|---|
| A 阶段1（只训检测） | `gt548_radarpillar_380_expA_stage1_det.yaml`（无 fs 头） | `SH/train_gt548_radarpillar_380_expA_stage1_det.sh` |
| A 阶段2（冻结基座训 fs） | `gt548_radarpillar_380_expA_stage2_fs.yaml`（FREEZE_BACKBONE=true，载入阶段1 ckpt） | `SH/train_gt548_radarpillar_380_expA_stage2_fs.sh` |
| B（联合 λ=1.0） | `gt548_radarpillar_380_expB_joint.yaml` | `SH/train_gt548_radarpillar_380_expB_joint.sh` |

同 seed=42（train.py 硬编码 `set_random_seed(42)`）、同 epoch 预算（A1/B 100 ep，A2 50 ep）、同 batch=8（OOM 降 4）。

---

## 二、数据现实（必须知晓）

1. **far 支监督稀薄**：全库 19,158 框，x≥180 仅 857 框（4.5%），x≥234 有 347 框、最远 304.9 m（任务书原写 234 m，实测 305 m）。**far 234–380 m 段完全没有目标监督**，评测只报 0–305 m 或收紧到 0–234 m（见待确认清单 Q4）。
2. **freespace 有效监督 0–110 m**：线真值最远 ~103 m，110–200 m 段由 valid 列掩码剔除，与 fs548 口径一致，不会学坏。
3. **type 7（other）163 框不训练**：数量极少（0.85%）且框尺寸分布与 StaticObject 接近，并入会污染 4 类监督（待确认清单 Q3）。

---

## 三、待主人确认的训练方案清单

| # | 项 | 建议（默认值） | 备选 |
|---|---|---|---|
| Q1 | **放行顺序** | 先两份冒烟（expA1 / expB 各 2 epoch，loss 下降 + 无 NaN + 显存核查）→ 看结果再放正式 | 直接放正式 |
| Q2 | **超参** | seed=42、batch=8、LR 0.003 adam_onecycle、100 ep（A2 50 ep）与基线一致 | 改动请指明 |
| Q3 | **type 7（other）** | 不训练（0.85%，过滤剔除） | 并入 Car/vehicle |
| Q4 | **评测口径** | 4 类 IoU AP（bev: Car/Truck 0.5，Ped/Cyc 0.25；3d: 全类 0.25，msr 同款）+ 中心距全类兜底；距离报 0–305 m 全程 + 0–234 m 两档 | 只报 0–234 |
| Q5 | **fs 评测协议** | fs548 同款 R@1/F1/假段（沿用 fs548 评估脚本，200×80 口径 0–110 m 有效区） | — |
| Q6 | **NMS 口径** | head 级 + 三支合并级均 velocity_ellipse（与 classless 基线可比）；不再用 rotated IoU NMS | rotated IoU |
| Q7 | **MERGE_FORWARD** | 冒烟先 false（逐支串行）；合并前向（true）在本次 GPU 冒烟中触发 spconv device assert，需先修再启用（当前默认 false，不影响正确性只影响速度） | 直接 true |
| Q8 | **显存** | batch=8 起（item69 基线 103 ms/iter 口径），OOM 降 4 | — |

---

## 四、遗留与风险

1. **MERGE_FORWARD=true 的 spconv assert 未修**（Q7）：逐支串行已验证可用；合并前向是性能优化项，建议冒烟后再修。
2. **fs 头 IN_CHANNELS=96**（吃 backbone 拼接 96ch）：与 fs548 的 IN_CHANNELS=32（trunk）不同，参数量 27.9K→~28K（头本体 96×32×9），与 fs548 头实现一致但输入更宽；如需严格对齐 fs548 trunk-32 口径可加 1×1 降维（待确认，默认不加）。
3. **多类别 eval 链路未端到端跑过**（训练被 HOLD）：数据集侧 `EVAL_NAME_ALIASES`（gt548 type-id→类索引）已接好，IoU AP 数值正确性待首次真实 eval 验证。
4. **freespace_map 在 batch_dict 里返回**（RadarPillarDual eval 路径），tracker/可视化取用时的接口约定待后续对齐。

## 五、产物清单（全部已提交工作树，单 commit）

- 数据：`tools/scripts/data/create_gt548_infos.py`、`create_gt548_v3_infos.sh`、`pcdet/datasets/msr/freespace_bin_utils.py`
- 数据集：`pcdet/datasets/msr/msr_dataset.py`（FREESPACE_GT_DIR 分支 + EVAL_NAME_ALIASES）、`pcdet/datasets/kitti/kitti_object_eval_python/eval.py`（name_aliases 参数化 + GT548_NAME_ALIASES）
- 模型：`pcdet/models/detectors/radarpillar_dual.py`（新增）、`pcdet/models/dense_heads/transform_center_head_multi.py`（新增）、`freespace_heatmap_head.py`/`freespace_losses.py`（自 fs548 照搬）、`radarnext_center_head_trunk.py`（+last_trunk 缓存）、`transform_backbone.py`（多类别合并）
- 配置：`experiments/MC_DATASET/YAML/gt548_radarpillar_380{,_expA_stage1_det,_expA_stage2_fs,_expB_joint}.yaml`
- 脚本：`experiments/MC_DATASET/SH/train_gt548_radarpillar_380_exp{A_stage1_det,A_stage2_fs,B_joint}.sh`
