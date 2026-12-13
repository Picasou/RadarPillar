# UINT8 item51 执行契约

批准依据：`frolicking-noodling-leaf.md`，不修改其 24 层、真实 checkpoint、独立端到端逐位、共享 arena 与每核小 workspace 目标。

## 数值与边界

- mixed FP32 前置；24 个 Conv/ConvTranspose 的 activation 与三个 head 输出 UINT8。
- 逐输出通道对称 INT8 权重 [-127,127]，Conv axis0，ConvTranspose axis1；INT32 bias/accumulator。
- math_version=1：f32 Q 使用 f32 除法，RNE 后加整数 zero_point 并饱和。padding 对应真实零。
- requant 使用 INT64 乘积、离线正 Q31 multiplier 与右移 0..62，一次 RNE，最后饱和。bias 只在完整 K 累加后加入一次。
- 参数、保守累加界或运行结果超 INT32 则拒绝，不 wrap、不修改阈值。
- Python 宽整数 Fraction 小 case 与 torch.int64 图是独立参考，不能读取 C 输出生成期望。

## 依赖与顺序

基线指纹 → 数学 TDD → 原 checkpoint fold/真实 CPU 校准 → 小 tile 算子 → typed v2/arena → 首帧 → x86/ARM 有界矩阵 → FP32 回归。

所有临时大产物与证据：`.tmp/2026-12-09/uint8-item51/`。原数据、旧 golden 与只读源树不改。保留未提交改动，不 commit、不训练、不上板。

## Ruling

- 用户要求单 worker，禁止使用技能中默认子代理、worktree、提交/清理步骤。
- executing-plans/TDD/debugging/verification 技能未在本会话可调用 Skill 列表中；已从现有 WSL plugin cache 直接读取其完整规范并遵循，不安装依赖。
- CPU torch 2.4.1+cu124 与 ONNX 1.22.0 已有；使用 CPU，不申请 GPU。
- 原计划中的签名为建议：以 `nnc_quant.h` 为唯一 C 数学声明；合法返回 1，非法返回 0。
- 基线保存范围、HEAD/status/diff 与真实输入 hash 见 `baseline.json`；既有内容不 reset/clean。
