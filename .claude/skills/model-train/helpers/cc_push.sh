#!/bin/bash
# helpers/cc_push.sh — cc-connect 推送唯一出口 (对话锁定 + 图片数值校验)
#
# 用法:
#   bash helpers/cc_push.sh <TASK> -m "text"
#   bash helpers/cc_push.sh <TASK> --stdin < file
#   bash helpers/cc_push.sh <TASK> -m "text" --image a.png --image b.png
#
# 对话锁定: 目标对话只认 /tmp/<TASK>.ccsession 锁文件 (内容两行: CC_PROJECT=xx / CC_SESSION_KEY=xx),
# 技能启动时写一次, 整个任务周期 (含多模型批次) 所有推送固定发往同一个对话, 绝不跟随
# cc-connect 的 "first active session" 漂移; 无锁文件 (终端直跑) 静默跳过, 不推。
#
# 发图行为规则 (硬性):
#   - 本脚本是模型发图的唯一途径, 经 Bash 调用, 模型全程不接触图片字节
#     (禁 Read 图片, 禁 base64/文件引用入 prompt 或工具结果 —— 纯文本模型读图即 400)
#   - 发送前校验只用数值手段: 文件存在 / 非零大小 / file 可读出分辨率 (只输出数字与路径),
#     不要求模型肉眼确认
#
# CC_PUSH_DRYRUN=1 只打印将发送的内容, 不真发 (自测用)

set -uo pipefail

TASK="${1:?task name required}"
shift
[ $# -gt 0 ] || { echo "[cc_push] 用法: cc_push.sh <TASK> -m text [--image x.png]... | --stdin"; exit 2; }

LOCK="/tmp/${TASK}.ccsession"
if [ ! -f "$LOCK" ]; then
    echo "[cc_push] 无锁文件 $LOCK (终端直跑), skip"
    exit 0
fi
CC_PROJECT="$(awk -F '\t' '$1 == "CC_PROJECT" {print substr($0, index($0, FS) + 1); exit}' "$LOCK")"
CC_SESSION_KEY="$(awk -F '\t' '$1 == "CC_SESSION_KEY" {print substr($0, index($0, FS) + 1); exit}' "$LOCK")"
[ -n "$CC_PROJECT" ] && [ -n "$CC_SESSION_KEY" ] || {
    echo "[cc_push] 锁文件字段无效 $LOCK"; exit 1;
}

CC_BIN="$(command -v cc-connect || true)"
[ -x "$CC_BIN" ] || CC_BIN="$HOME/.npm-global/bin/cc-connect"
[ -x "$CC_BIN" ] || { echo "[cc_push] cc-connect 不可执行"; exit 127; }

# ---- 收集参数; --image 的值同时拿去做数值校验 ----
FWD=()
IMAGES=()
while [ $# -gt 0 ]; do
    if [ "$1" = "--image" ]; then
        [ $# -ge 2 ] || { echo "[cc_push] --image 缺路径"; exit 2; }
        FWD+=("--image" "$2"); IMAGES+=("$2"); shift 2
    else
        FWD+=("$1"); shift
    fi
done

BAD=0
for f in "${IMAGES[@]}"; do
    if [ ! -f "$f" ]; then echo "[cc_push] 校验失败: 不存在 $f"; BAD=1; continue; fi
    SZ=$(stat -c '%s' "$f")
    [ "$SZ" -gt 0 ] || { echo "[cc_push] 校验失败: 零字节 $f"; BAD=1; continue; }
    DIM=$(file -b "$f" | grep -oE '[0-9]+ ?x ?[0-9]+' | head -1 || true)
    if [ -z "$DIM" ]; then echo "[cc_push] 校验失败: 读不出分辨率 $f"; BAD=1; continue; fi
    echo "[cc_push] 校验通过: $f ${SZ}B ${DIM/x/×}"
done
[ "$BAD" -eq 0 ] || exit 1

if [ "${CC_PUSH_DRYRUN:-0}" = "1" ]; then
    echo "[cc_push] DRYRUN -> ${CC_PROJECT}/${CC_SESSION_KEY} : ${FWD[*]+"${FWD[*]}"}"
    exit 0
fi

timeout 60 "$CC_BIN" send -p "$CC_PROJECT" -s "$CC_SESSION_KEY" "${FWD[@]+"${FWD[@]}"}"
RC=$?
[ "$RC" -eq 0 ] && echo "[cc_push] SENT -> ${CC_PROJECT}/${CC_SESSION_KEY} (images=${#IMAGES[@]})" \
               || echo "[cc_push] SEND FAILED rc=${RC}"
exit "$RC"
