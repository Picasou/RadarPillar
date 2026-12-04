# 新增一个算子

按顺序做完六步，每步都要过。

## 1. 声明

- `include/nnc_com.h`：`Nnc_OpId_t` 加枚举值（追加在末尾，不动已有编号）；新参数结构放 `struct` 节，
  参数表进 `Nnc_Params_t` 并给 `NNC_MAX_*_PARAM` 容量；工作区数组进 `Nnc_Ctx_t` 且带 `NNC_ALIGNED`。
- `include/nnc_ops.h`：函数原型，上方必须有注释块（格式见 SPEC §6）：

```c
/* nnc_xxx: 一句话语义
 * 输入   ...
 * 输出   ...
 * 权重   ...
 * 约束   ...
 * 精度   ...
 * 依据   golden/xxx/<case>.meta */
u8_t nnc_xxx(Nnc_Ctx_t* ctx, ...);
```

- 内部辅助函数同样加 `nnc_` 前缀、**不写 static**，声明进 `nnc_com.h` 的 `internal` 节。

## 2. ref 实现

- 新建 `src/ref/nnc_xxx.c`，文件头 `// 名词: 概述`，分节
  `/*____________________ data ____*/` → `function` → `interface`。
- 风格：4 空格缩进、无 tab、Allman 大括号、LF；指针 `T* p`；循环变量与常量带 `u` 后缀、浮点带 `f`。
- 数值口径：复刻 torch —— 先乘后加、不融合 FMA、k 升序累加。`src/ref` 统一 `-ffp-contract=off`，
  不要手写 `fma`/`fmaf`。
- 禁止在 `src/ref`、`src/neon`、`include/` 引 `<stdio.h>` / `<stdlib.h>`；libm 只用
  `sqrtf/expf/floorf/fabsf/fminf/fmaxf/erff/cosf/sinf/atan2f/logf`。
- 每次入口都做参数/容量检查，失败返回 `FALSE`；不要断言。

## 3. golden

- 导出脚本 `tools/export/nnc_export_golden.py` 加该算子分支：`torch.randn` 合成 + 真实帧，
  种子写进 `.meta`，BN 逐模块折叠（eps 读 `bn.eps`）。
- 布局按 `docs/API.md` §5.1 的表补一行，`.meta` 键按 §5 补。
- 用例进 `verify/cases.txt`。

## 4. 对拍

- `verify/nnc_test.c` 加 `run_xxx()`，在 `run_case()` 里注册名字。
- 整数逐位、FP32 用 `atol + rtol*|ref|`（`cmp_f32`）；极端值用例在 `.meta` 里写 `tol_abs -1`。
- `make ARCH=x86_64 run`，`verify/report_x86_64.txt` 必须全 PASS。

## 5. NEON

- 新建 `src/neon/nnc_xxx_neon.c`，整体 `#if defined(__aarch64__)` 包住；x86 落一份空编译单元。
- 在 `nn_com.mak` 的 `NNC_SOURCES` 里加文件；分派用 `NNC_USE_NEON`（`nnc_cfg.h` 自动对 aarch64 定义）。
- 只允许 ARMv8.0-A：禁 SDOT/UDOT、禁 `__fp16` 算术、禁 FCMLA/FJCVTZ、禁指针鉴权。
- `make ARCH=aarch64 run` 全 PASS 且 `make ARCH=aarch64 scan` 零命中。

## 6. 文档

- `docs/API.md` 算子表与布局表各补一行；有新的容量/内存需求写进 `NNC_CFG` 与 API §1。
- 若算子改变了执行序或缓冲复用关系，同步 `docs/LAYOUT.md` 与（有的话）`DEPLOY.md`。
