# tracker C 交付说明

## 2026-12-08：完整模型包与显式检测后处理接入（item 41）

新完整雷达柱检测基础模型包（gt548_normal，对应目录 `model/gt548_full`）已接入生产 loader，
30-op 模型图止于 logits；`src/trk_postprocess.c` 绑定全部 metadata 阈值后显式调用 nn_com ellipse NMS，
旧 31-op 包走明确 legacy 分支且不重复后处理。

- 扩展描述严格解析与容量/参数/权重完整性校验，不静默跳过未知或半缺描述。
- buffer 0 与其它复用 buffer 均有独立 owner，点云复制、每帧动态形状/坐标链复位，Fault 与零检测区分。
- 稀疏合成图经过同一生产加载绑定路径，动态坐标/行数变化可恢复；多核稀疏图明确串行回退。
- 默认部署验证档保持 512；另有独立输出目录的 1024 host 兼容性档，不代表 F2H 容量选择。
- 路边91帧最大柱数355；切入302帧最大595、2帧超过512，首超限为序号130/source52563、M564。
  因此512档切入回放 exit5，不能声称该档完成393帧。

格式、内存与支持边界见 [MODEL_PACK.md](MODEL_PACK.md)，最终命令/退出码/覆盖数与限制见
[MODEL_PACK_REPORT.md](MODEL_PACK_REPORT.md)，同步来源 SHA256 见 `MODEL_PACK_MANIFEST.json`。
0101/0201公开 ABI、golden 和只读依赖源保持不变；未训练、未 commit/push、未上板，不给 A53/F2H 性能承诺。

---

## 历史交付（2026-12-07，item 35；以下数值与限制以当时版本为准）

## 代码在哪

`RadarPillar/tracker/c/`（纯 C99，GNU make，依赖 `tracker/nn_com` 的 `libnnc.a`）：

```
inc/     trk_types.h  trk_cfg.h  trk_api.h  trk_model_pack.h     对外头（ABI 见 trk_api.h）
         trk_internal.h  trk_tracker.h                              内部头（模块接口 + 航迹全精度状态）
src/     trk_util.c       日志 / 角度归一 / ego 补偿 / 时钟
         trk_cfg.c        Trk_CfgDefault / Trk_CfgLoad（ini）
         trk_model_pack.c 模型包解析（op / seg / layer 行 + meta 标量 + weights.bin）
         trk_model.c      native 后端：模型包 → nn_com 上下文 → 单帧整网推理
         trk_replay.c     0100/0101/2021/2031 回放（delay=1 配 vdd）
         trk_feature.c    Trk_Det_t → pts6 = [x,y,z,dop_x_gnd,dop_y_gnd,rcs]
         trk_hist.c       trk_filter.c  trk_match.c  trk_update.c  trk_manage.c  trk_output.c
         trk_api.c        Trk_Init / Trk_Step / Trk_GetTiming / Trk_Deinit
         trk_main.c       回放驱动 trk_replay
test/    trk_contract_test.c   trk_api_test.c
tools/   export_model_pack.py  PyTorch ckpt → 模型包
model/   gt548_normal/{trk_model.cfg, weights.bin, meta_flat.txt}
trk.cfg  回放配置
docs/    API.md  DELIVERY.md
```

## 实现了什么

**范围（严格单核）**

- `coreNum != 1` 在 `Trk_Init` 被拒绝；全链路无 pthread / 线程池 / barrier。
- 模型后端只实现 `native`（nn_com + 模型包）；`ONNX / VART / TRT` 只留枚举，`Trk_Init` 拒绝。
- 滤波只实现 KF（`dim=4`，Joseph form）；`ABF / EKF / IMM` 只留枚举。

**头文件与 ABI**

- `Trk_Det_t` 24 B、`Trk_t` 64 B，与源 0101 / 0201 布局逐字节一致；全部字段偏移用
  `TRK_STATIC_ASSERT`（负长度数组，C99 无 `static_assert`）在头文件内锁定，偏移 35 / 57 的 pad 恒写 0。
- 与任务草案的一处偏差：`trk_types.h` 的 `u64_t / s64_t` 改为 `long long`。草案用 `uint64_t`
  （LP64 下是 `unsigned long`），与 nn_com `nnc_types.h` 的 `unsigned long long` 冲突无法共编译；两者均 64 位，ABI 等价。

**模型包**

- `export_model_pack.py` 复用 `tools/export/nnc_export_golden.py` 的 BN 折叠，按 nn_com 31 op 执行序导出：
  31 op / 24 conv 类层 / 62 权重段 / 813413 f32（3.25 MB，64 B 对齐）。
- 与 nn_com golden `weights.bin` 按段名配对 **62/62 逐位一致**（段登记顺序不同：golden 为
  blk16→head5→deblock3，本包为执行序 blk16→deblock3→head5，不影响 C 端按段号引用）。

**流水线**

特征 → nn_com 整网 → 检测筛选 → KF 预测 → 欧氏 + KM 关联 → 更新 → 管理（建轨 / 删轨 / 合并 / 输出锁存）→ 0201 定点。
算法逐一对照 `tracker/python/modules/{filter,updater,matcher,manager,output}.py` 重写，未复制 aries 代码。

## 构建与测试结果

| 项 | 命令 | 结果 |
|---|---|---|
| 构建 x86_64 | `make ARCH=x86_64` | 零告警 |
| 构建 aarch64 | `make ARCH=aarch64`（Xilinx GCC 12.2） | 零告警 |
| ABI 契约 | `make contract`（双架构，aarch64 经 qemu cortex-a53） | PASS：8 B / 24 B / 64 B + 60 余项偏移 |
| 模型包权重 vs nn_com golden | 按段名逐位 | 62/62 一致 |
| 整网推理 vs PyTorch golden | nn_com 全部 23 帧 + Fault 恢复 | 24/24 PASS；18 真实帧检测数全等，最大绝对误差 1.526e-05 |
| API 边界 | `make apitest`（双架构） | PASS：`coreNum` 2/4/0 拒绝、ONNX/VART/TRT 拒绝、IMM 拒绝、空指针、空帧、重复 Deinit |
| 特征编码 vs Python | 91 帧 87854 点 | ROI 掩膜 100% 一致；数值差 ≤3 ulp（99.23% ≤1 ulp），100% 在 nn_com 容差内 |
| 量化口径 vs Python | 29 个边界值（含负 .5 / 回绕 / 负数 `&0xFFFF`） | 29/29 一致 |
| **整链** Python vs C | 6 序列 591 帧 1392 条航迹，见下 | 结构 100% 一致；1379 条（99.07%）逐位相同，其余 13 条各 1 字段差 ±1 量化单位 |

**整链对比**：Python 参考走原 `track_init` + `run_seq` 落 0201，C 走 `trk_replay` 落 0201，
逐帧逐目标比 38 字段。任务要求的 `路边静止` 全 91 帧；另取 5 个不同场景各前 100 帧
（x86 ref 推理约 0.7 s/帧，长序列单次跑不完）：

| 序列 | 帧数 | 航迹记录 | 逐位相同 | 有差异的字段 |
|---|---|---|---|---|
| 路边静止 | 91 | 151 | 151（100%） | 无，0201 文件逐字节相同 |
| 直线跟车 20kph | 100 | 183 | 182 | vx ×1 |
| 切入切出 | 100 | 202 | 194 | vx ×1，heading ×1，yaw_rate ×6 |
| 二轮车行人接近 | 100 | 243 | 243（100%） | 无，0201 文件逐字节相同 |
| 隧道+横穿 | 100 | 434 | 433 | yaw_rate ×1 |
| 路口横穿 | 100 | 179 | 176 | heading ×3 |
| 合计 | 591 | 1392 | 1379（99.07%） | 13 个字段值，最大差 1 个量化单位 |

- 6 个序列的帧头、每帧航迹数、航迹 id 分配**全部一致**：检测 → 关联 → 建轨 / 删轨 / 合并的
  决策序列在 C 与 Python 间没有分叉。
- 差异只出现在 `vx` / `heading` / `yaw_rate_degs`，均为 ±1 个量化单位（1 cm/s、0.01°、0.01°/s），
  其余 35 个字段零差异。
- 成因是 f64 末位差落在定点舍入边界上：对首例做探针，Python 侧真实值 `vx×100 = 1351.50019`，
  离 `.5` 边界仅 1.9e-4，C 侧的末位差使其落到另一侧。差异不沿时间扩散（`yaw_rate` 是 α-β 积分状态，
  一次 ±1 会保持到被覆盖，但始终停在 ±1 不增长）。

任务要求的 `路边静止`：

```
frames: py=91 c=91
帧头/目标数不一致的帧: 0
目标总数: py=151 c=151
0201 文件逐字节相同: True
配对记录: 151, 完全一致: 151 (100.00%)
RESULT: PASS (逐目标 38 字段全等)
```

## 多核调度（第二阶段，2026-12-07）

- `trk_platform`：常驻线程池 + `pthread_barrier` + `sched_setaffinity`；`coreNum` 1..4，
  `coreMask=0` 自动取低 coreNum 位。`coreNum==1` 不建线程、仍走 `nnc_net_run` 原路径。
- `trk_sched`：复刻 `nnc_net_run` 的逐 op 校验/形状回写，按输出行/柱/像素块并行：
  vfe（柱）、attention（x86 标量三阶段；NEON 保持单核）、scatter、conv2d（输出行）、
  convtranspose2d（输入像素块）、concat（通道）、add（元素）。稀疏算子未纳入调度，遇到即失败。
- 设计原则与逐字节一致的依据见 `docs/SCHED_DESIGN.md`。
- 每 worker 持有独立 `Nnc_Ctx_t` scratch（约 1.8 MB/线程），主线程直接用模型上下文。

**回归（两序列 91 + 302 帧，0201 sha256 前 16 位）**

| coreNum | 路边静止 0201 sha | 切入切出 0201 sha | 一致性 |
|---|---|---|---|
| 基线（89ddbd1 单核） | `0508c4f06b7f9594` | `375d4120d501f914` | 基准 |
| 1 | `0508c4f06b7f9594` | `375d4120d501f914` | 逐字节相同 |
| 2 | `0508c4f06b7f9594` | `375d4120d501f914` | 逐字节相同 |
| 3 | `0508c4f06b7f9594` | `375d4120d501f914` | 逐字节相同 |
| 4 | `0508c4f06b7f9594` | `375d4120d501f914` | 逐字节相同 |

- `contract / apitest` 双架构 PASS（apitest 覆盖 coreNum 2/4 成功、0/5 拒绝）；
  x86_64 与 aarch64 均零告警。
- nn_com 未做任何修改（golden 用例与整网对拍口径不受影响；本工作树内 golden `.bin`
  被 gitignore 未落盘，`nnc_test` 全 SKIP，故以 `git diff` 为空作为 301 golden 不变的依据）。

**整帧耗时与加速比**（同一配置、回放平均 total ms，含推理与非极大值后处理）

| coreNum | 路边静止 91 帧 | 加速比 | 切入切出 302 帧 | 加速比 |
|---|---:|---:|---:|---:|
| 1 | 632.03 | 1.00× | 632.65 | 1.00× |
| 2 | 321.38 | 1.97× | 320.88 | 1.97× |
| 3 | 234.39 | 2.70× | 226.95 | 2.79× |
| 4 | 169.23 | 3.73× | 168.40 | 3.76× |

x86 落的是 nn_com `ref` 标量实现，近线性加速；板端 NEON 路径的瓶颈分布不同，
以板端实测为准。

## 计时（x86_64 主机，nn_com ref 标量实现）

```
[timing] 平均(ms) load=0.000 preprocess=0.045 inference=702.645 tracker=0.160 total=702.849
[timing] 最大(ms) preprocess=1.262 inference=746.422 tracker=0.446 total=746.580
```

推理占 99.9%：x86 落的是 nn_com `src/ref` 标量实现，仅为对拍用，**不代表板端性能**。
tracker 部分（filter + match + update + manage + 输出）单帧 0.16 ms。

## 参数对齐

`Trk_Cfg_t`（任务给定草案）只含平台 / 模型 / 阈值类字段。滤波与管理细节不在结构体内，
取值在 `src/trk_api.c::apiFillParam` 固化，与 `tracker/python/cfg/cfg.yaml` 当前值一致：

| 项 | 值 | 来源 |
|---|---|---|
| KF | `dim=4 q_acc=5.0 R=diag(0.5,0.5,2.0,2.0)` | `FILTER.para.para_kf` |
| MATCH | 欧氏，`thresh` 取 `cfg.matchThresh` | `MATCH` |
| MANAGER | `birth_heat=3 death_heat=3 prob_output=80 merge_dist=1.0 merge_len=5 merge_wid=2` | `MANAGER` + dataclass 默认 |
| 近距建轨抑制 | `birth_min_range=2.0`，`birth_pos_std=0.5 birth_vel_std=5.0` | `MANAGER` |
| adapter | `smooth=1 markov=1 p_stay=0.95 accuracy=0.7`（5 类） | `MANAGER.adapter` |
| VELOCITY | `enable=1 window_s=1.0` | `VELOCITY` 默认 |

这些参数若要可配，需扩 `Trk_Cfg_t` 或在 `trk.cfg` 增键——留待下一阶段。

## 对拍过程中修掉的问题

- **`Trk_Step` 清空了调用方的输出缓冲指针**：入口 `memset(out)` 把 `out->objs / trks` 清成 NULL，
  导致航迹输出全零（帧数与条数正确、内容全 0）。整链对比首次运行即暴露，已改为保存指针后清零再恢复。
- **模型关闭后悬空指针导致 double free**：`Trk_ModelClose` 释放 buf 后未置 NULL，重复 Init 时二次释放。
  x86 glibc 的 tcache 掩盖了它，aarch64 qemu 下直接 `double free or corruption` 崩溃，由 aarch64 apitest 发现。
- **Raw_Vdd / Raw_Vds 字段偏移**：手算的偏移多处错误（`wheelbase`、安装位置、`orientation`），
  用 ctypes 实测纠正后再写进代码。
- **特征 z 列**：`build_msr_features` 用 `range·sin(elv)` 重算 z，不含 `vds.zPosM`
  （loader 算好的 `z_m` 在特征编码时被丢弃）；最初多加了 zPos，z 列全错 0.35 m，对拍后去除。

## 已知问题与限制

- **多核边界**：稀疏算子未纳入调度（遇到即失败）；NEON 下 attention 保持单核（约 2% 占比，
  拆行会改变批 GEMM 行尾路径、破坏逐字节一致）；该结论见 `SCHED_DESIGN.md`。
- **未上板**：aarch64 只做了交叉构建 + qemu 下的契约 / API 测试，整链回放未在 qemu 跑（ref 实现过慢，无性能含义）。
- **后端单一**：仅 `native` + KF；ORT / VART / TensorRT、ABF / EKF / IMM 未实现。
- **滤波 / 管理参数固化**：见「参数对齐」，`trk.cfg` 目前不能配这些项。
- **`cycleS` 固定 0.1 s**：与 Python 参考一致（`_load_vds` 硬编码）；非 10 Hz 序列需改。
- **特征数值与 Python 有 ≤3 ulp 差**：glibc 标量 libm 与 numpy SIMD libm 的三角函数末位舍入不同，不可避免；
  实测不影响最终输出（整链逐字节一致）。
- **推理容量**：柱数超过 `NNC_ATTN_MAX_M=1024` 时该帧推理失败、无检测（优雅降级，不崩）。
