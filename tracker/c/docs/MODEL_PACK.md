# 完整雷达柱检测基础模型包接入（gt548_normal）

## 职责边界

- `tracker/nn_com/`：纯计算与模型图执行；完整模型图止于 `logits (5,40,100)`。
- `tracker/c/src/trk_model_pack.c`：生产包解析、完整性与布局校验。
- `tracker/c/src/trk_model.c`：模型生命周期、参数/运行时 tensor 绑定、ownership 与错误传播。
- `tracker/c/src/trk_postprocess.c`：唯一应用层检测后处理入口；读取全部 `dec_*` / `ell_*`，
  `Trk_PostprocessRun` 调用 `nnc_decode_nms_ellipse`。算法兼容实现仍在
  `tracker/nn_com/src/ref/nnc_decode_nms_ellipse.c`，不在 `trk_main.c`。
- 后处理完成后交既有 filter / matcher / manager。0101 为 24 B、0201 为 64 B，公开 ABI 不改。

新完整包（`model/gt548_full`）为 30 op、24 conv 类层、62 段，权重文件 3,253,696 B，
SHA256 `6a5a89db72d57d068c22af7ac3039f52a50391c3ea8058cf245511b79beda8a3`。
来源为同机只读依赖工作树 `nn-com-netrun` 的已验收完整 ONNX 转换产物，不训练、不选择新模型。
旧完整包（`model/gt548_normal`）31 op 的尾部 ellipse decode 保留；新路径显式后处理一次，
旧路径不重复后处理。

## 三文件格式

`trk_model.cfg`、`meta_flat.txt`、`weights.bin` 必须同时存在。权重为 f32，文件尾部对齐 64 B；
`seg` 的 offset/count 单位是 f32 元素。常量坐标存 f32 段，校验有限、整数、u16 范围后转换。

```text
op <序号> <op> <in0> <in1> <in2> <out> <param>
seg <段号> <off> <cnt>
layer <名> <op> <k> <s> <prepad> <pad> <relu> <cin> <cout> <bufIn> <bufOut> <wSeg> <bSeg>
slayer <名> <op> <k> <s> <pad> <relu> <subm> <cin> <cout> <gridH> <gridW> <bufIn> <bufCoord> <bufOut> <wSeg> <bSeg>
vfe <idx> <cin> <cout> <wSeg> <bSeg>
attn <idx> <d> <f> <lnEpsHex> <12个seg id>
pillar <gridX> <gridY> <voxelX> <voxelY> <voxelZ> <pcr0..5> <maxPts>
tensor <buf> <f32|u16> <c> <h> <w> <cap>
shape <op> <buf> <c> <h> <w>
cinit <buf> <seg> <cnt>
input <buf> <f32|u16>
output <buf>
```

`255` 表示无 buffer；attn epsilon 为 f32 十六进制位模式，当前支持 `3727c5ac`（1e-5）。
`shape` 是导出记录和静态容量校验依据，**不是每帧强制写回形状**。
未知行、重复 id/名称、缺项、坏整数、未知 dtype、不合法参数引用、权重 SHA256 不符、
段重叠/越界、静态 shape/capacity 不符、几何/阈值缺失均明确拒绝。
没有扩展描述时只认可明确的既有 legacy 布局，不接受半缺扩展包伪装 legacy。

后处理 metadata 不附模型 op：`dec_h/w/hm`、`dec_score_thres`、`dec_post_max`、
`dec_x_step/y_step/x_min/y_min`、`dec_limit_min/max`、
`ell_thresh/len/wid/min_speed/fallback_r` 必须齐全且有限、合法；不静默补默认阈值。

## 运行时内存与错误

每个物理 buffer 按 `tensor` 最大容量分配并记录独立 owner，包括 buffer 0。
输入点云复制到包拥有的内存；最后一次消费后同一 buffer id 可复用，不能覆写或释放调用方输入。
每帧恢复 tensor 初始形状、cinit 和坐标链状态，再由算子推导实际输出形状。
重复 Open/Close、加载中途失败、上帧 Fault 后恢复均走同一释放/复位路径。

`Trk_ModelRun` 内部失败哨兵与零检测分离；公开 `Trk_Step` 返回既有 `TRK_ERROR`，
不会返回零检测同时声称模型成功，也不更新错误帧航迹。
点数超 65535 或柱数超过该构建档上限直接 Fault，不截断点/柱。

新完整包 6 个 f32 buffer 容量分别为 393210、99072、512000、256000、256000、768000 元素，
合计 **9,137,128 B**；权重另占 **3,253,696 B**。
本实现 legacy 包固定 tensor 含独立输入副本合计 **14,977,128 B**，
不能沿用旧报告“不分配 buffer0”的 13,404,288 B 口径。
主模型上下文大小：512 档 **1,456,320 B**，1024 档 **1,786,048 B**。
多核首次执行按需给每额外 worker 分配一个同大小 scratch context，后续帧复用；
含稀疏 op 的整图串行回退不申请额外 worker scratch。
4 核 dense 路径上下文总差为 **1,318,912 B**。
这些值不包含 tracker 状态、前端点云、日志或回放落盘缓存，不是板端峰值/RSS 保证，
也不是 F2H 运行时安全余量或实时性能。旧有净预算/算力上限/小模型可上板估算已撤回，
本任务不引用其作为资源可行性依据、不恢复训练路线。

## 支持边界与双容量档

默认部署验证档保持 **`NNC_ATTN_MAX_M=512`**；attention 单头 post-norm、D/F=32/32、epsilon=1e-5。
几何固定：+x 前方、+y 左正，单位米；grid=200×80、voxel=(1,0.5,20)、
PCR=(0,-20,-10,200,20,10)，每柱 16 点。

另有 **host 兼容性验证档（1024）**，仅用于与原 1024 容量旧 C 基线完整回放对拍。
它不改变默认值，不是 F2H 的容量决定，也不意味着满足 F2H 内存或性能约束。

| 档 | 构建参数 | nn_com / tracker 输出目录 |
|---|---|---|
| 默认部署验证档（512） | `ATTN_MAX_M=512`（默认） | `build/<arch>/` |
| host 兼容性验证档（1024） | `ATTN_MAX_M=1024` | `build/<arch>_m1024/` |

两库、scheduler、测试调用方均显式编入同一容量宏；不得混链。
每档独立 obj/lib/runner；先完成正在运行的回归，再 clean/rebuild。两个档串行验收。

稀疏 `slayer/cinit` 通过相同生产 loader/binder；支持显式坐标和后继坐标继承。
1..4 核下含稀疏 op 的图目前**明确整图串行回退**到 `nnc_net_run`，不是已并行的稀疏热点。
动态坐标合成验证只证明行数/坐标链/Fault 恢复机制，不代表 trained 稀疏完整模型精度已部署。
不支持任意 ONNX、多头/pre-norm/mask attention、动态 batch、未知 op 或 SparseBuild 值 op。

### 全量真实回放容量统计

| 序列 | 帧数 | 最大 M | M>512 | 首个超限 |
|---|---:|---:|---:|---|
| 路边静止 | 91 | 355 | 0 | 无 |
| 切入切出 | 302 | 595 | 2 | 序号130，源帧52563，M=564，1850点 |

因此默认 512 档切入切出回放在第 130 帧返回 `TRK_ERROR`，CLI exit 5；
已完成 129 帧，不能表述为本档完成 393 帧。历史抽样最大 409 不能外推到全序列。

## 复跑

从仓库根开始，所有输出用独立 `.tmp/<日期>/<任务>/`；不写原数据集。

```bash
# 默认档，先nn_com后tracker；aarch64同命令替换ARCH
make -C tracker/nn_com ARCH=x86_64 ATTN_MAX_M=512
make -C tracker/c ARCH=x86_64 ATTN_MAX_M=512
make -C tracker/c test ARCH=x86_64 ATTN_MAX_M=512 MODEL_DIR=./model/gt548_full

# host兼容档，不能只重编tracker而沿用512库
make -C tracker/nn_com ARCH=x86_64 ATTN_MAX_M=1024
make -C tracker/c ARCH=x86_64 ATTN_MAX_M=1024
make -C tracker/c test ARCH=x86_64 ATTN_MAX_M=1024 MODEL_DIR=./model/gt548_full

python3 tools/scripts/test/verify_c_model_pack.py \
  --runner tracker/c/build/x86_64/trk_model_pack_test \
  --pack tracker/c/model/gt548_full --sparse <只读合成sparse_chain_pack> --workdir <任务目录>

/home/admin/anaconda3/bin/python tools/scripts/test/verify_c_model_parity.py \
  --golden <只读nn_com/golden> --cases <已验收onnx_pack目录> \
  --workdir <任务目录>/parity512 --arch x86_64,aarch64 --cores 1,2,3,4

# 真实393帧兼容回放另用1024档，并传修改前baseline.json所在目录
/home/admin/anaconda3/bin/python tools/scripts/test/verify_c_model_parity.py \
  --golden <只读nn_com/golden> --cases <已验收onnx_pack目录> \
  --workdir <任务目录>/host1024 --attn-max-m 1024 \
  --replay-only --replay --baseline <基线目录>
```

`trk_replay_pillars <序列副本>` 可不运行模型统计每帧实际柱数。
`trk_model_runtime_test <包>` 随构建档验证 M=0/limit/limit+1 和 Fault 恢复。
`trk_postprocess_test <包>` 验证同分排序、低速 fallback、ellipse 和坏 shape。
双架构专项和全帧可统一运行 `tools/scripts/test/verify_c_model_profiles.sh <512|1024> <golden目录> <onnx_pack目录> <任务目录>`；
同一时间只跑一个档。`nn_com make check` 若目标没有 golden，可通过 `TEST_CWD=<staging>` 使用只读 golden symlink，
staging 的 `verify` 指向本工作树 verify；不复制/修改 golden。
完整覆盖与退出码见 `MODEL_PACK_REPORT.md`，依赖同步清单见 `MODEL_PACK_MANIFEST.json`。
