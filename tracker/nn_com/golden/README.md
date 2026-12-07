# nn_com golden（标准答案）

来源：`msrv2_pp64_ch2d_veltrunk`（ckpt `output/train_log/msr/202611222331_.../best.pth`），
GPU 推理逐层 hook 抓取；数据 root `train_548_dataset/gt548_normal`（与训练一致）。
导出脚本：`tools/export/nnc_export_golden.py`（301 逐层用例，2026-12-04）、
`tools/export/nnc_export_net.py`（第 4 步：ellipse + 整网，2026-12-07）。总大小约 350 MB。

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
| `decode_nms_ellipse` | 38 | 3.3M | velocity_ellipse NMS（第 4 步）：15 合成 + 23 帧真实 logits |
| `net` | 23 帧 | 263M | 稠密整网权重包 + 每帧点云/节点参考/检测框（第 4 步） |
| `sparse_build` | 48 | 3.1M | 规则表：输出坐标 + pair + indice_num_per_loc |
| `sparse_subm` | 22 | 2.3M | SubM 3×3 |
| `sparse_strided` | 14 | 2.7M | stride 2 |
| `sparse_to_dense` | 3 | 48K | 稀疏 → 稠密 |
| `sparse_from_dense` | 1 | 20K | 稠密 → 稀疏 |
| `sparse_chain` | 32 | 5.0M | 逐层链路 |

## 文件格式

每个用例 `<op>/<case>.{in.bin,out.bin,w.bin,meta}`：

- `.bin`：f32 小端、C 序；布局见 `../docs/API.md` 第 5 节
- `.meta`：扁平文本 `key v1 v2 ...`，`#` 开头为注释；公共键 `op shape_in shape_out dtype tol_abs tol_rel`，算子专用键见 API.md
- `tol_abs` 为负表示极端值用例，只验 NaN/Inf 分类
- `../verify/cases.txt`：一行一个 `<op> <case_dir>`（301 逐层用例）
- `../verify/cases_ellipse.txt`：ellipse 解码用例；`../verify/cases_net.txt`：整网帧清单
- `net/` 的布局（`weights.bin/.meta`、`frame_<id>.pts/ref/det.bin`、`frame_<id>.meta`）见 `../docs/API.md` §5.3

## 整网帧（`net/`）

18 个真实帧：12 个 session 的中位 pillar 帧各 1（00001408 00002159 00003507 00004920 00005523 00006441 00007384
00009208 00010496 00011968 00022422 00024913）+ 00039615、00050057，全库 pillar 最少 00018854（54）、
最多 00024933（347），以及与 301 逐层用例同帧的 training 帧 00008696（409）、00024955（346）。
5 个合成边界帧：`syn_empty`（空点云）、`syn_one_pillar`、`syn_all_outside`、`syn_one_pillar_20pts`、
`syn_over_capacity`（3096 柱，超过 attention 的 `NNC_ATTN_MAX_M=512`，作容量边界用例：整网应置 Fault）。

## 注意

- `real_*` 是真实帧；`syn_*` 是合成；`real_raw_*` 用于稀疏链路
- pillar 数比早期 `DEFAULT_FRAMES` 里的 `expect` 少 1–12 个（旧期望值过期）；测试帧已用 dataloader 逐张量断言，以实际 voxel 数为准
- 导出时固定 `cudnn.allow_tf32=False`、`deterministic=True`、`benchmark=False`
- **`*.bin` 被 `.gitignore` 忽略**，版本库里只有 `.meta`。新工作树要么重导（`nnc_export_golden.py` + `nnc_export_net.py`），
  要么从已有工作树硬链接，否则 `nnc_test` 301 个用例全部 SKIP、`nnc_net_test` 对缺失用例逐条记 SKIP 并以非零码退出
  （不崩溃；`make check` 两步都判失败）
- `decode_nms_ellipse` 的参考答案直接走模型自带 `head.predict()`（含 `velocity_ellipse_nms`）；
  `net/` 的检测框是 PyTorch 整网（`model(batch)`）的输出，不是逐层拼接
