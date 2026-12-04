#!/bin/bash
# scripts/push_progress.sh — 训练进度直推 cc-connect 锁定对话 (crontab 驱动, brief.sh 之后跑)
#
# 用法 (crontab 每 10min, 错开 brief 20s):
#   bash scripts/push_progress.sh <TASK> >> /tmp/<TASK>.push.log 2>&1
#
# 行为: 取 /tmp/<TASK>.brief.out 最后一个简报块截 ≤6 行推送; 内容与上次相同 (md5) 或
# 任务已 done 或无锁文件则跳过, 不刷屏。

set -uo pipefail

TASK="${1:?task name required}"
BRIEF_OUT="/tmp/${TASK}.brief.out"
MD5_FILE="/tmp/${TASK}.push.md5"
HERE="$(cd "$(dirname "$0")" && pwd)"

[ -f "/tmp/${TASK}.ccsession" ] || { echo "[push_progress] 无锁文件, skip"; exit 0; }
[ -f "/tmp/${TASK}.done" ] && { echo "[push_progress] 任务已完成, skip"; exit 0; }
[ -f "$BRIEF_OUT" ] || { echo "[push_progress] 无简报 $BRIEF_OUT, skip"; exit 0; }

# brief 持续追加且不保证空行，直接取最新几行，避免重复推送历史首段
BLOCK="$(tail -n 8 "$BRIEF_OUT")"
[ -n "$BLOCK" ] || { echo "[push_progress] 简报块为空, skip"; exit 0; }

CUR_MD5="$(printf '%s' "$BLOCK" | md5sum | cut -d' ' -f1)"
if [ -f "$MD5_FILE" ] && [ "$(cat "$MD5_FILE" 2>/dev/null)" = "$CUR_MD5" ]; then
    echo "[push_progress] 简报无变化, skip"
    exit 0
fi

if printf '%s\n' "[${TASK}] $(date '+%H:%M') 进度" "$BLOCK" | \
    timeout 70 bash "$HERE/../helpers/cc_push.sh" "$TASK" --stdin; then
    tmp_md5="${MD5_FILE}.tmp.$$"
    printf '%s' "$CUR_MD5" > "$tmp_md5" && mv -f "$tmp_md5" "$MD5_FILE"
else
    rm -f "${MD5_FILE}.tmp.$$"
    echo "[push_progress] 发送失败, 保留下次重试"
    exit 1
fi
