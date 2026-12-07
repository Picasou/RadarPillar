# nn_com 交付说明（2026-12-07）

## 代码在哪

`RadarPillar/tracker/nn_com/`（纯 C，GNU make，风格照 `aries_tracker/tracker` 的 `src/model/*`）：

```
include/   nnc_types.h  nnc_cfg.h  nnc_com.h  nnc_ops.h  nnc.h
src/ref/   稠密算子（pillarize vfe attention scatter conv2d convtranspose2d
          concat add decode_nms decode_nms_ellipse gemm net_run）+ 稀疏算子
          （sparse_build sparse_subm sparse_strided sparse_to_dense sparse_from_dense）
src/neon/  gemm 微内核 + conv2d / convtranspose2d / vfe / attention 的 NEON 实现
src/port/  计时
verify/    nnc_test.c  nnc_bench.c  cases.txt  cases_ellipse.txt  cases_net.txt
           nnc_net_test.c + nnc_net_{common,plan,test}.h + nnc_net_{params,ops,case,dense,ellipse,
           sparse,sched,robust,robust2,audit}.c  run_check.sh
           report_x86_64.txt  report_aarch64.txt  report_net_<arch>.txt
golden/    15 个算子目录 301 个用例 + decode_nms_ellipse/ 38 个 + net/ 23 帧，共约 350 MB
docs/      API.md  LAYOUT.md  HOWTO_ADD_OP.md  PERF.md  DELIVERY.md
```

导出脚本：`tools/export/nnc_export_golden.py`（GPU 逐层 hook，BN 折叠，生成 301 用例）；
`tools/export/nnc_export_net.py`（第 4 步：velocity_ellipse 解码 + 稠密整网多帧，复用前者的工具函数）。

## 实现了什么

**第 1 步（完成）**

- 稠密算子全套 + 算子表调度 `nnc_net_run`
- 标准答案：301 用例，覆盖目标模型 `msrv2_pp64_ch2d_veltrunk` 的每一层（3 个 block 13 个卷积、3 个 deblock、concat、head shared/trunk/3 个 final）+ 边界与合成用例
- 对拍：x86 与 aarch64（qemu `-cpu cortex-a53`）均 **165 PASS / 0 FAIL**；当时 136 SKIP
  （120 个稀疏 + 16 个 add 因 `shape_in` 多行未累积被误 SKIP），第 3 步已全部清零
- 指令扫描：`sdot|udot|f16 算术|fcmla|paciasp|bti` 零命中
- 构建：x86_64 与 aarch64 均零警告；`ref/` 统一 `-ffp-contract=off` 保证与 torch 求和序一致

**第 2 步（完成）**

- NEON 内核：4×8 FP32 微内核（26 个 NEON 寄存器、`vld1q_f32_x2` 单指令访存、`vfmaq_laneq`），
  conv2d / convtranspose2d / vfe / attention 全部走 NEON；x86 仍落 ref
- 对拍：aarch64 qemu `-cpu cortex-a53` 下 301 用例 **165 PASS / 0 FAIL**，
  另加 **92 用例 neon vs ref 直接对拍（atol 1e-5 + rtol 1e-5）全 PASS**；x86 回归同 165 PASS
- 指令扫描 `sdot|udot|f16 算术|fcmla|pacfv|paciasp|bti` 零命中；两架构零警告

**第 3 步（完成）**

- 稀疏算子 ref：`sparse_build / sparse_subm / sparse_strided / sparse_to_dense / sparse_from_dense`
- `sparse_build` 定义式规则表：按 `(y*W+x)` 排序去重 + 9 个 offset 全量 `(in_idx,out_idx)` pair
  （kv 主序，pair 行号相对规范序）；subm / strided 共用 gather → `nnc_gemm_ref` → scatter-add
- 对拍：**301 用例 301 PASS / 0 FAIL / 0 SKIP**（x86 与 aarch64 qemu 相同），
  其中 120 个稀疏用例（build 48 / subm 22 / strided 14 / chain 32 / to_dense 3 / from_dense 1）
- 稀疏 `out_coords` / `num_per_loc` / `pair_off` 逐位相等，pair 集合相等；特征最大绝对误差 5.7e-6
- 顺带修复 `nnc_test` 的 `shape_in` 多行累积（`add` 16 例此前被误 SKIP）
- 稀疏算子走标量 ref（无 NEON），指令扫描仍零命中

**第 4 步（完成，2026-12-07）：net_run 接稀疏调度 + 整网算子表 + PyTorch 整网对拍**

- **调度**：`nnc_net_run` 接入 `NNC_OP_SPARSE_BUILD / SUBM / STRIDED / TO_DENSE / FROM_DENSE` 与新增的
  `NNC_OP_DECODE_NMS_ELLIPSE`；ctx 增加稀疏参数块 `sparse[32]`、坐标双缓冲、规则表缓冲（`API.md` §1/§4）。
- **形状回写**：`Nnc_Tensor_t` 增加 `cap`；vfe / conv / convtranspose / concat / 稀疏各分支由输入推导输出形状、
  按 `cap` 校验后回写，调用方不再需要预知中间形状（`cap==0` 回退旧行为）。这是整网表能"一次跑完"的前提。
- **新算子 `nnc_decode_nms_ellipse`**：`velocity_ellipse` NMS（当前 yaml 口径），circle 版不动；
  并列分数 cell 降序（对应 `argsort()[::-1]`，实测），椭圆归一化用 double。
- **整网算子表**：按 `BaseBEVBackbone` + `RadarNeXtCenterHead2DVelTrunk` 的真实层序建 **31 个 op**
  （`LAYOUT.md` §8）。注意：目标模型 backbone 是**稠密**的，`Backbone` 不含 spconv 层；
  稀疏算子作为完备性能力保留并由稀疏链走表验证。
- **整网对拍（PyTorch 整网为标准答案，同 ckpt / 同数据 / TF32 off）**：22 帧，16 个节点逐层对拍全过。
  12 个 session 各 1 帧 + 全库 pillar 最少/最多帧 + 2 个 training 帧 + 4 个合成边界帧（空点云 / 单柱 /
  全在范围外 / 单柱 20 点）。柱数 0 / 1 / 54 … 409 全部逐位相等；检测框（velocity_ellipse NMS 后）
  **数量全等、同序逐项一致，最大偏差 1.5e-5**；logits 最大绝对误差 2.5e-5 ~ 9.9e-5、均值 ~2e-6；
  整网一次 `nnc_net_run` 跑完与分段跑 logits **逐位相同**；buf 尾部守卫确认无越界写。
- **稀疏链走表**：`sparse_chain` 的 l0(strided) → l1..l3(subm) 4 层经 net_run 一次跑通，坐标层间自动继承
  （golden 的 `l0.out_coords` 与 `l1.coords` 逐位相等即继承依据）；另含 BUILD 旁路、TO_DENSE / FROM_DENSE 走表。
- **调度与健壮性**：27 条调度用例（未知 op / 各类 param 越界 / buf id 非法 / 缺输入 / data=NULL /
  容量不足 / cap=0 兼容 / 非 Ready / opNum 超限 / Fault 后不再执行 / 重复 init / 重复运行逐位相同）
  + 33 条算子直调健壮性（空输入、单点、坐标越界、非法形状、NULL、容量上限）。
- **`make check`** 一条命令全量（约 2 分钟）：双架构净构建零告警 → 301 → NEON 92 → 指令扫描 →
  `libnnc.a` 无 `malloc/free/calloc/realloc` → 整网。实测 **8 步 0 失败**：
  x86_64 `301/301` + `nnc_net_test 137/137`；aarch64（qemu cortex-a53）`301/301` + `NEON 92/92` +
  `117/117`。
- **资源**：`sizeof(Nnc_Ctx_t)` = **1.39 MiB**；整网 16 个 buf 另需 **12.8 MiB**（不在 ctx 内）；
  库内栈峰值 < 1.4 KiB、无递归。明细见 `PERF.md`。
- **本轮修掉的库缺陷**（都有对应用例锁定）：
  1. `nnc_pillarize` 对 NaN 坐标点的处理依赖 `(s32_t)NaN` 的未定义行为——原"越界则排除"的否定式判断漏过 NaN，
     x86 上转成 `INT_MIN` 被后续检查拦住，**A53 上转成 0 被收进 (0,0) 柱**。改为肯定式"在范围内"判断。
  2. net_run 稀疏分支与 concat 分支不回写输出形状（`h/w`），且要求调用方预填 `out->c/w`，与稠密 conv 不一致。
  3. net_run 的 VFE 分支要求 `out->h == pillarNum`，而柱数运行时才知，整网表无法预先满足。
  4. `nnc_decode_nms` 的 `suppressed[4096]` 从栈移入 ctx（语义不变，栈帧从 4 KiB+ 降到 144 B）。

## 性能

见 `docs/PERF.md`。x86 只有 ref 基线（4–5.5 GFLOPS），**A53 数字要上板测**。
理论参照：A53 单核 9.6 GFLOPS 上界；端到端目标 ≤ 100 ms/帧。qemu 的耗时无性能含义。

## 导出时修的三个脚本 bug（已修，`nnc_export_golden.py.bak` 是改前备份）

1. `Capture` hook 存张量引用而不是克隆 → 下游 `PillarAttention` 原地改写，导致 `vfe.out` 抓到的其实是注意力输出（差 1.769）。改为 hook 触发时 `detach().clone()`。
2. `synth_vfe` 的 `syn_n1` 坐标写成 1 维（配套 count 是 3 个）→ 改为 3 个二维坐标。
3. `synth_scatter` 两处 `(x,y)` 的 y 越界（网格 y<8）→ 改为 `[15,7]`、`[9,3]`。
4. `deblock0` 是 `ConvTranspose2d(k=1,s=1)`，C 侧按 K=1 反卷积不产出 → 按 spec 改为按 1×1 `conv2d` 导出（权重 `(Cin,Cout,1,1)→(Cout,Cin,1,1)`）。

## 已知问题与限制

- **A53 性能未测**：不上板，只有 qemu 正确性回归；整网在 A53 上的耗时、周期数、cache miss 都待上板补。
- **内存**：`Nnc_Ctx_t` 1.39 MiB + 整网 buf 12.8 MiB + 权重 3.1 MiB ≈ 17.3 MiB。有 DDR 的板子上
  ctx 留 SRAM、buf 放 DDR；**目标板 MAW0101-F2H 是 10 MB SRAM、无 DDR**，扣除 BBIP（7788 KiB）与
  FreeRTOS 堆/栈/代码后模型预算 < 1.9 MiB，当前完整整网在 F2H 上**装不下**，需极小 student 或换硬件
  （`PERF.md` "F2H 可装性"）。ctx 内 attn 工作区已由 `NNC_ATTN_MAX_M` 1024→512 从 668 KiB（38.3%）
  压到 346 KiB（24.3%），剩余大头是 im2col+convOut（464 KiB）与稀疏规则表（218 KiB，稠密 backbone 不用）。
- **柱数上限不一致**：`NNC_ATTN_MAX_M=512` < `NNC_MAX_PILLARS=3096`，柱数 > 512 时 attention 拒绝、
  整网 Fault（优雅失败、不越界写，有对拍用例锁定）。目标数据集 testing 最大 347、training 最大 409，不触发；
  若换数据集须先确认最大柱数，或用 `-DNNC_ATTN_MAX_M=` 重编（attn 工作区按 `M×161 + 6144` 元素随 M 线性，
  每 1024 行约 +644 KiB；相对当前 512，调到 3096 时 ctx 增大约 1.6 MiB）。
- **aarch64 整网对拍只跑前 3 帧**（`NET_FRAMES_ARM`，qemu 约 19 s/帧）；ellipse / 稀疏 / 调度 / 健壮性 / 审计各节两架构都全跑。
- **整网 head 段容差放宽到 `atol=1e-4`**（backbone 中间层仍是 1e-5），依据见 `API.md` §6；最终输出由检测框逐项匹配兜底。
- 真实数据没有空点云帧、也没有接近 3096 柱的帧（testing 54–347），这两类边界只有合成用例。
- 稀疏 golden 覆盖有限：`sparse_chain` 只有 2 帧（00039549 / 00024955），`sparse_build` 只有前 8 帧。
- `DEFAULT_FRAMES` 里的 `expect`（pillar 数）是旧扫描值，与训练 root 不符，导出时打 `[warn]`；测试帧本身已用 dataloader 逐张量断言，以实际值为准。
- stride-2 的 `out_indices` 行序由 golden 覆盖（C 侧输出与之逐位相等），未在导出脚本里单独写断言。
- golden 的 `*.bin` 被 `.gitignore` 忽略，新工作树须重导或从已有工作树硬链接，否则 `nnc_test` 全部 SKIP、
  `nnc_net_test` 对缺失用例逐条记 SKIP 并以非零码退出（不崩溃），`make check` 判失败。
