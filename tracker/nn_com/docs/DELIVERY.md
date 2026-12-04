# nn_com 交付说明（2026-12-04）

## 代码在哪

`RadarPillar/tracker/nn_com/`（纯 C，GNU make，风格照 `aries_tracker/tracker` 的 `src/model/*`）：

```
include/   nnc_types.h  nnc_cfg.h  nnc_com.h  nnc_ops.h  nnc.h
src/ref/   稠密算子（pillarize vfe attention scatter conv2d convtranspose2d
          concat add decode_nms gemm net_run）+ 稀疏算子
          （sparse_build sparse_subm sparse_strided sparse_to_dense sparse_from_dense）
src/neon/  gemm 微内核 + conv2d / convtranspose2d / vfe / attention 的 NEON 实现
src/port/  计时
verify/    nnc_test.c  nnc_bench.c  cases.txt  report_x86_64.txt  report_aarch64.txt
golden/    15 个算子目录、301 个用例、86 MB
docs/      API.md  LAYOUT.md  HOWTO_ADD_OP.md  PERF.md  DELIVERY.md
```

导出脚本：`tools/export/nnc_export_golden.py`（GPU 逐层 hook，BN 折叠，生成 golden 与 cases.txt）。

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

## 性能

见 `docs/PERF.md`。当前只有 x86 的 ref 基线（4–5.5 GFLOPS），**A53 数字要上板测**。
理论参照：A53 单核 9.6 GFLOPS 上界；端到端目标 ≤ 100 ms/帧。

## 导出时修的三个脚本 bug（已修，`nnc_export_golden.py.bak` 是改前备份）

1. `Capture` hook 存张量引用而不是克隆 → 下游 `PillarAttention` 原地改写，导致 `vfe.out` 抓到的其实是注意力输出（差 1.769）。改为 hook 触发时 `detach().clone()`。
2. `synth_vfe` 的 `syn_n1` 坐标写成 1 维（配套 count 是 3 个）→ 改为 3 个二维坐标。
3. `synth_scatter` 两处 `(x,y)` 的 y 越界（网格 y<8）→ 改为 `[15,7]`、`[9,3]`。
4. `deblock0` 是 `ConvTranspose2d(k=1,s=1)`，C 侧按 K=1 反卷积不产出 → 按 spec 改为按 1×1 `conv2d` 导出（权重 `(Cin,Cout,1,1)→(Cout,Cin,1,1)`）。

## 已知问题

- `DEFAULT_FRAMES` 里的 `expect`（pillar 数）是旧扫描值，与训练 root 不符，导出时打 `[warn]`；测试帧本身已用 dataloader 逐张量断言，以实际值为准。
- stride-2 的 `out_indices` 行序由 golden 覆盖（C 侧输出与之逐位相等），未在导出脚本里单独写断言。
- `nnc_net_run` 尚未接线稀疏算子（参数块与坐标缓冲区留第 4 步）。
