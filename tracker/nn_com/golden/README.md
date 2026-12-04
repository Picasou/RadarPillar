# nn_com golden（标准答案）

来源：`msrv2_pp64_ch2d_veltrunk`（ckpt `output/train_log/msr/202611222331_.../best.pth`），
GPU 推理逐层 hook 抓取；数据 root `train_548_dataset/gt548_normal`（与训练一致）。
导出脚本：`tools/export/nnc_export_golden.py`。生成时间 2026-12-04。总大小 86 MB。

## 目录

| 目录 | 用例 | 大小 | 说明 |
|---|---:|---:|---|
| `pillarize` | 21 | 2.7M | 点云 → pillar（含真实帧与合成） |
| `vfe` | 19 | 3.0M | 12 维特征 → 折叠 Linear → BN → ReLU → max，含 pad 行 |
| `attention` | 18 | 936K | PillarAttention（单头 + FFN + LN），原地 |
| `scatter` | 17 | 32M | pillar → (C,H,W) |
| `conv2d` | 37 | 21M | backbone 3 层 13 个卷积 + head shared/trunk + 3 个 1×1 final + deblock0（k=1 按 1×1 卷积）+ 合成 |
| `convtranspose2d` | 18 | 9.6M | deblock1/deblock2（k=s=2/4）+ 合成 |
| `concat` | 16 | 7.0M | 通道拼接（192ch） |
| `add` | 16 | 7.2M | 逐元素相加（Fix 3 add / add32） |
| `decode_nms` | 19 | 1.7M | sigmoid + 阈值 + range mask + circle NMS |
| `sparse_build` | 48 | 3.1M | 规则表：输出坐标 + pair + indice_num_per_loc |
| `sparse_subm` | 22 | 2.3M | SubM 3×3 |
| `sparse_strided` | 14 | 2.7M | stride 2 |
| `sparse_to_dense` | 3 | 48K | 稀疏 → 稠密 |
| `sparse_from_dense` | 1 | 20K | 稠密 → 稀疏 |
| `sparse_chain` | 32 | 5.0M | 两层逐层链路 |

## 文件格式

每个用例 `<op>/<case>.{in.bin,out.bin,w.bin,meta}`：

- `.bin`：f32 小端、C 序；布局见 `../docs/API.md` 第 5 节
- `.meta`：扁平文本 `key v1 v2 ...`，`#` 开头为注释；公共键 `op shape_in shape_out dtype tol_abs tol_rel`，算子专用键见 API.md
- `tol_abs` 为负表示极端值用例，只验 NaN/Inf 分类
- `../verify/cases.txt`：一行一个 `<op> <case_dir>`

## 注意

- `real_*` 是真实帧；`syn_*` 是合成；`real_raw_*` 用于稀疏链路
- pillar 数比早期 `DEFAULT_FRAMES` 里的 `expect` 少 1–12 个（旧期望值过期）；测试帧已用 dataloader 逐张量断言，以实际 voxel 数为准
- 导出时固定 `cudnn.allow_tf32=False`、`deterministic=True`、`benchmark=False`
