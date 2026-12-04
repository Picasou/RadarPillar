# 稀疏 spike 结论（2026-12-04）

环境：RTX 3070 Ti，torch 2.4.1+cu124，spconv-cu118 2.3.8，`algo = ConvAlgo.Native`。
输入：真实 548 帧的 pillar 坐标（n≈1893）+ 合成坐标集。同一输入连跑 5 次。

## 结论

| 问题 | 结论 |
|---|---|
| `out_indices` 是否稳定 | **逐位稳定**，5/5 次相同 |
| `indice_num_per_loc` 是否稳定 | **逐位稳定** |
| `indice_pairs` 行序是否稳定 | **不稳定**（GPU 用原子自增分配槽位），但 pair 的**集合** {(in_idx, out_idx)} 稳定 |
| `out_indices` 行序规律 | 按 `(y*W + x)` **升序**、无重复；按 `(x*H + y)` 升序为 False |
| kv 顺序 | kv0（ky=0,kx=0）= 输入在输出左上：`out(y,x)` 取 `in(y-1,x-1)`。one-hot 权重要写 `weight[co, ky, kx, 0] = 1`（布局 `(Cout,ky,kx,Cin)`） |

## 对实现的影响

1. **C 侧可以直接对下标**：nn_com 定义的“行序 = 按 (y*W+x) 升序”与 spconv 的 `out_indices` 一致，不需要按坐标映射。
2. **判据**：`indice_num_per_loc` 逐位相等 + pair 集合相等；不要求 pair 行序逐位。
3. **SubM 的额外发现**：spconv Native 的 SubM 只为 kernel 的一半 offset 生成 pair（kv4–kv8 计数为 0），CUDA kernel 内部反向复用。C 侧**不照抄**这个技巧，按 9 个 offset 全量生成（规则表约 2 倍，语义清楚）。

## 已导出的稀疏 golden

| 目录 | 用例 | 内容 |
|---|---:|---|
| `sparse_build` | 48 | 输入坐标 + 期望输出坐标 + `indice_num_per_loc` + pair 表（kv-major）；含 subm / strided、真实帧与合成（M=0/1/8/64/512/1024/dense2048） |
| `sparse_subm` | 22 | SubM 3×3 输出特征与坐标 |
| `sparse_strided` | 14 | stride-2 输出特征与坐标（padding=1） |
| `sparse_to_dense` | 3 | 稀疏 → 稠密 |
| `sparse_from_dense` | 1 | 稠密 → 稀疏（活跃集按坐标表继承） |
| `sparse_chain` | 32 | 两层真实帧的逐层链路（blk0/blk1/blk2 各层） |

## 未验证

- stride-2 的 `out_indices` 行序**没有单独写断言**（合成的 strided 用例里由 golden 覆盖，但没像 s1 那样显式核对“按 (y*W+x) 升序”）。
- C 侧稀疏算子尚未实现（第 3 步），所以 `verify` 里这 136 个用例目前是 SKIP。
