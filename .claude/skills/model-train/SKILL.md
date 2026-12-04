---
name: model-train
description: Use when the user asks to train models ("训练 X", "跑 X"). User gives tag list only; skill auto-finds each model's train script + cfg, generates a per-model _full.sh (train+eval+pickbest[max+median]+resbag), runs them serially in tmux (parent=/init, survives Claude session sleep) with skip+retry, then emits a cross-experiment report. 4 protections + hardenings. cc-connect 环境下自动推送进度/结果卡/盖章可视化图到锁定对话（锁文件 /tmp/<TASK>.ccsession，一批多模型同对话；发图禁 Read/禁 base64，只走 cc_push.sh）。
---

# model-train

训练任务编排 skill。**用户只说要训练哪些模型（tag 列表）**，skill 自动找每个模型的训练脚本 + cfg，从模板生成 `_full.sh`（train+eval+pickbest[max+median]+resbag 一条龙），串行调度（marker 记录训练次数，不用于跳过 + retry），全跑完出跨实验综合报告。4 类保护 + 硬化自动生效。

## 完整工作流

```
① 生成  你说 --tasks "n2,n3"
         skill 找 train_rpillar_<tag>.sh + <tag>.yaml
         从 templates/full_chain.template.sh 生成每个 _full.sh
         生成 workflow 调度器, tmux 启动

② 运行  (tmux, 全程保护: tmux保活 / watchdog救场 / brief汇报)
         每模型串行跑 _full.sh:
           a. train → b. eval 末 N ckpt → c. pickbest(max+median双落) → d. resbag
         落 marker; 挂了重试 N 次; 每次执行

③ 收尾  全模型跑完 → make_conclusion.py 出数据表 + 套报告模板 → 综合报告
```

## 入口

```bash
# 你只给 tag 列表
bash scripts/generate_workflow.sh --tasks "n2,n3" --max-retry 3
# 或文件 (每行一个 tag)
bash scripts/generate_workflow.sh --tasks-file tags.txt
```

参数:
- `--tasks` / `--tasks-file` 必填（纯 tag，逗号分隔或每行一个）
- `--max-retry` 整链重试次数 (默认 3)
- `--epochs` / `--bs` 训练超参 (默认 80 / 8)
- `--train-dir` / `--yaml-dir` 覆盖路径约定 (默认 `experiments/SH` / `experiments/YAML`)
- `--dataset` 数据集 (默认 vod)
- `--task` 自定义任务名

约定：tag=n2 → `experiments/SH/train_rpillar_n2.sh` + `experiments/YAML/n2.yaml`。

## 中间脚本隔离规则（硬性）

**生成的 workflow、`_full.sh` 等中间脚本一律落 `.tmp/model-train/<task>/`，绝不进正式目录**（项目根 / `experiments/` / `tools/` 等）。正式目录只放源码与用户资产。任务用完后 `.tmp/` 随手清。

- `workflow_<task>.sh` → `.tmp/model-train/<task>/`
- `train_<tag>_full.sh` → `.tmp/model-train/<task>/`
- 综合报告（`_report_<task>.md`）→ `output/train_log/<dataset>/`（这是结果产物，不是中间脚本，正常落 output）

## skill 调用方 (agent) 的下一步

```bash
SKILL=/path/to/.claude/skills/model-train
WORKFLOW=/path/to/workflow_<task>.sh

# 1. tmux 启动 (parent=/init)
bash $SKILL/helpers/tmux_spawn.sh rpillar_<TASK> /path/to/project \
    "bash $WORKFLOW 2>&1 | tee /tmp/<TASK>.log"

# 2. cron 装 brief + 进度推送 + watchdog (错开递进)
( crontab -l 2>/dev/null
  echo "*/10 * * * * bash $SKILL/scripts/brief.sh <TASK> >> /tmp/<TASK>.brief.out 2>&1"
  echo "*/10 * * * * sleep 20 && bash $SKILL/scripts/push_progress.sh <TASK> >> /tmp/<TASK>.push.log 2>&1"
  echo "*/10 * * * * sleep 30 && bash $SKILL/helpers/watchdog.sh <TASK> <WORKFLOW>"
) | crontab -

# 3. 对话锁定由 generate_workflow.sh 自动完成，此处不重复写锁。
# 生成器会保留已存在的锁，避免重跑/换会话覆盖正在运行批次的目标。
```

> **必须用 CronCreate 装会话内汇报（用户明确要求）：每 10min 向用户推送进度**（读 `/tmp/<TASK>.brief.out` 尾部 + 当前 epoch，2-4 行）。用 session 级 cron（非 durable），且 prompt 里必须带自毁条件：检测到 `/tmp/<TASK>.done`（全批完成）或用户确认叫停后，报告最后一次并 `CronDelete` 自己 —— 保证训练结束自动停止汇报、不留空转任务。
> **例外：存在 `/tmp/<TASK>.ccsession` 锁文件时（cc-connect 环境跑），进度已由 `push_progress.sh` 经 cron 直推锁定对话，此时跳过会话内 CronCreate 汇报**，防止同一对话双推；终端直跑（无锁文件）才走 CronCreate。

## cc-connect 推送与对话锁定

- **汇报目标锁** `/tmp/<TASK>.ccsession`：cc-connect 调用时锁当前对话；电脑本地调用时自动选择同工程可用会话；也支持 `CC_TARGET_PROJECT`+`CC_TARGET_SESSION` 显式指定。一次训练任务（一批多个模型）从锁定到收尾只推这一个对话，全程不漂移；无可用目标时保留本地终端汇报并明确跳过远程推送。
- **推送内容三类**：进度（crontab 调 `scripts/push_progress.sh`，简报 ≤6 行，md5 去重不刷屏）、结果卡（每模型 resbag 后自动推一行：tag · best_ep / mAP R40 三类+mean / params / flops，来自 model_store.yaml）、可视化图（直接取落袋 `resbag/viz/` 按 split 各抽 5 张，PIL 在 /tmp 副本盖 `tag · best_epN` 章，**不重新生成可视化**）
- **出口唯一**：所有推送都走 `helpers/cc_push.sh`（内部 `cc-connect send -p <锁定的project> -s <锁定的session>`）；无锁文件静默跳过；批次结束 workflow 自动推总结（pass/fail/报告路径）
- **失败不阻塞**：推送任何环节失败只 WARN，训练链路照常

## 发图/汇报行为规则（硬性）

- 发送图片**只允许 Bash 调 `helpers/cc_push.sh`**（内部走 cc-connect send 接口），模型全程不接触图片字节
- **严禁**对任何 `.png`/`.jpg` 等图片文件使用 Read 工具查看或确认内容，**严禁**将图片以 base64 或文件引用形式放进 prompt 或工具结果 —— 纯文本模型，读取图片直接 400 导致任务终止
- 发送前校验**只用数值手段**：脚本检查文件存在、非零大小、分辨率可读；不要求模型肉眼确认
- 发送成功后，模型仅以一句文字向用户报告「已发送 + 文件路径」

## 4 类保护机制

| 机制 | 文件 | 作用 |
|---|---|---|
| **tmux_spawn** | `helpers/tmux_spawn.sh` | 进程挂 /init, 跨 Claude session 存活 |
| **watchdog** | `helpers/watchdog.sh` | driver 死了 → 10min 内 tmux 自动重启 |
| **brief** | `scripts/brief.sh` | cron 10min 写 ep/loss/ETA + DRIVER 健康 + GPU 显存 |
| **done_notifier** | `helpers/done_notifier.sh` | 监听完成 + 校验所有 marker + 触发 post-task hook |

## 硬化 (H2-H5)

| # | 硬化 | 文件 | 堵盲区 |
|---|---|---|---|
| H1 | workflow 循环 marker 记录训练次数，不用于跳过 + 整链 retry N 次 | 生成的 `workflow_<task>.sh` (`run_model`) | 单模型偶发失败 |
| H2 | watchdog 启动检查 cron, 死了自动启 | `helpers/watchdog.sh` | cron 守护进程死 |
| H3 | brief 扫 nvidia-smi, 显存 >7G 告警 | `scripts/brief.sh` | GPU OOM 无痕 |
| H4 | done_notifier 校验所有 marker 齐才标 complete | `helpers/done_notifier.sh` | 部分任务空洞 |
| H5 | generate_workflow.sh 末尾 `bash -n` 语法检查 | `scripts/generate_workflow.sh` | 生成脚本有语法 bug |
| H6 | retry/重启 复用 OUTPUT_ROOT（按目录名尾匹配 `_${MODEL}_${TAG}` 找回, `<TAG>.root` 在 OUTPUT_ROOT 内），train.py auto-resume 接管 → 中断自动续训 | `templates/full_chain.template.sh` | 断电后整链从头重训烧数小时 |
| H7 | auto-resume 自 mtime 新到旧校验 ckpt 可加载，损坏自动回退更早 | `tools/train.py` | 断电截断"正在写的最新 ckpt"，resume 撞上即崩 |
| H8 | 维护锁：`touch /tmp/<TASK>.maintenance` 后 watchdog 跳过，手术完删锁 | `helpers/watchdog.sh` | 人工抢救与 watchdog 自愈打架→双训练 |

## 结构

| 层 | 谁 | 干啥 |
|---|---|---|
| 模板 | `templates/full_chain.template.sh` | 链逻辑只写一份；按 tag 渲染出各 `_full.sh` |
| 链 | 生成的 `train_<tag>_full.sh` | train（`--skip_eval`）+ eval 末 N ckpt + pickbest（**max + median 双落**：`best.pth` + `best_median.pth`）+ resbag + 落 marker |
| 调度 | 生成的 `workflow_<task>.sh`（`run_model`） | 退出码契约 + 整链 retry N 次，串行调 `_full.sh`（marker 记录训练次数，不用于跳过自含在 `_full.sh` 开头） |
| 报告 | `make_conclusion.py` + `实验报告模板.md` | 数据表（喂模板核心结果段）+ 模板骨架 |

marker = `<OUTPUT_ROOT>/<TAG>.done`，只记录该 tag 的训练链完成次数和最后时间（`_full.sh` 末尾更新，绝不用于判断是否训练）；`.root` 同目录用于断点恢复；`/tmp/<TASK>.done` 表示整批结束。done_notifier 的 MARKERS_FILE 不参与本 skill 的训练决策。pickbest 口径 = `Car_3d/moderate_R40`。

## 任务 spec 格式

每项一个 `_full.sh` 路径（TAG 从文件名推，完成标记在各自 OUTPUT_ROOT 内，`_full.sh` 自检跳过）：

```bash
--tasks "experiments/SH/train_n2_full.sh,experiments/SH/train_n3_full.sh"
```

全模型跑完后，workflow 自动调 `make_conclusion.py` 聚合所有 model_store.yaml，出 `output/train_log/<dataset>/_conclusion_<task>.md`（对比表 + 最优 + 异常）。

## 手动操作

```bash
tmux attach -t rpillar_<TASK>            # 看实时 (Ctrl-b d 退出)
tmux kill-session -t rpillar_<TASK>      # 杀
tail -f /tmp/<TASK>.brief.out             # 简报
bash helpers/watchdog.sh <TASK>           # 手动重启
```

**人工手术（kill session 换内容/续训抢救）前必做**，否则 ≤10min 内 watchdog 会抢跑重启：

```bash
touch /tmp/<TASK>.maintenance            # 上维护锁, watchdog 跳过
# ... 手术 (kill session → 换脚本 → 重启) ...
rm -f /tmp/<TASK>.maintenance            # 手术完解锁
```

**强制全新重训某 tag**（默认 retry 会按目录名尾匹配续用旧 OUTPUT_ROOT 续训）：`FRESH=1 bash train_<tag>_full.sh`，或删该 tag 的整个旧 OUTPUT_ROOT。

## 任务用完清理（workflow done 后必须执行）

```bash
crontab -l | grep -v "<TASK>" | crontab -       # 撤 OS cron
tmux kill-session -t rpillar_<TASK>             # 杀 tmux
rm -f /tmp/<TASK>.* /tmp/<TASK>.brief.out       # 清临时 (含 ccsession 锁文件)
rm -rf /tmp/<TASK>_push                          # 清盖章图副本
rm -f workflow_<task>.sh                         # 清 workflow
# 训练产物 (output/) 保留, 是用户资产
```

> **如果用 CronCreate 设过 session 级汇报 cron，必须用 CronDelete 逐个撤掉。** 用 CronList 查残留。不撤干净会导致任务结束后无限空转汇报。

## 不能保证的 (诚实声明)

- 训练**收敛**到目标指标 (cfg + 数据 + seed 决定)
- driver **永不死** (10min 内救)
- 训练**永不 OOM** (H3 告警 + H1 retry 覆盖大部分, 偶发仍可能)

## 报告体系

- **resbag README**（单模型）：落袋时 resbag.py 自动写，存证 + 该模型数据。
- **综合报告**（多实验，全跑完自动生成）：`make_conclusion.py` 聚合所有 model_store.yaml 出数据表（mAP/参数/算力对比 + 最优 + 异常），附 `实验报告模板.md` 骨架。判断段（结论/gap 归因）由 LLM/人填。落 `output/train_log/<dataset>/_report_<task>.md`。