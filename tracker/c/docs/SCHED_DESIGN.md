# 多核调度设计（coreNum 1..4）

## 目标

`coreNum==1` 保持 `nnc_net_run` 原路径；`coreNum>1` 由 `Trk_SchedRun` 按同一算子表执行，
结果与单核逐字节一致（不靠容差）。

## 分层

- `trk_platform`：常驻 worker 线程池 + `pthread_barrier` + `sched_setaffinity`；
  `Trk_PlatRun(fn, arg, n)` 把 `[0,n)` 均分给 coreNum 个线程，主线程也参与并等 barrier。
- `trk_sched`：复刻 `nnc_net_run` 的逐 op 校验与形状回写，仅把输出可分的 op 换成并行实现。

## 切分策略（只拆互不相交的输出，不改每个元素的累加顺序）

| op | 切分 |
|---|---|
| pillarize / decode / 稀疏 | 单核（无行可分或模型不用） |
| vfe | 按 pillar 行，调用原 `nnc_vfe` 子区间 |
| attention | x86 标量拆三阶段（qkv 行 / kv 列 / 行 softmax+FFN）；NEON 保持整段单核 |
| scatter | 先并行清零，再按 pillar 行写（格唯一，无重叠） |
| conv2d | 按输出行；im2col+GEMM 调用与单核同块 |
| convtranspose2d | 按输入像素块（64 对齐），每块与单核同 GEMM |
| concat / add | 按输出通道 / 元素 |

## 为什么 attention 在 NEON 上不拆

NEON 版把行批 GEMM 与逐行 softmax 混在一起，批 GEMM 的行尾走标量收尾；拆行会改变尾行
参与的计算路径，无法逐字节一致。其整网占比约 2%，保留单核整段调用。

## 工作区

每个 worker 持有独立 `Nnc_Ctx_t` scratch（im2col/convOut/vfe*/attnRow），主线程直接用
模型上下文；共享的中间张量（qkv/kt/vp/特征）仍写在模型上下文内，按行/列写不相交区间。

## 边界

稀疏算子（build/subm/strided/to_dense/from_dense）未纳入多核调度，遇到即失败并打日志；
需要时按上表原则扩展。
