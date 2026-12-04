#!/usr/bin/env bash
# tools/scripts/test/cc_send_videos.sh — cc-connect 视频批量推送 (清单门禁 + 逐条真实发送)
#
# 用法:
#   bash tools/scripts/test/cc_send_videos.sh <TASK> <manifest.yaml> [--dry-run]
#     TASK      锁任务名; 目标对话取 /tmp/<TASK>.ccsession (与 helpers/cc_push.sh 同一锁源, 不漂移)
#     manifest  YAML 清单, schema:
#       videos:                     # 必须, 条数默认恰 4 (CC_SEND_EXPECT_COUNT 可覆写)
#         - path: <视频路径>         # 必须 (相对路径按仓库根解析)
#           model: <模型名>          # 必须, 须在允许清单 (CC_SEND_ALLOWED_MODELS 逗号分隔可覆写)
#           session: <序列名>        # 可选
#           autosil_export: <路径>   # 必须, AUTOSIL 真实导出证据文件 (bin/report/log)
#           verification: <路径>     # 必须, GT 与雷达目标验证记录文件
#           note: 中文补充           # 可选
# 门禁 (全部通过才发第一条; 任一失败立即退出不发):
#   锁存在且 CC_PROJECT/CC_SESSION_KEY 完整 / 条数符合 / 视频存在非零且探针可读可解码
#   (优先 ffprobe; 本机无 ffprobe 时回退 imageio_ffmpeg 自带 ffmpeg 全解码, 探针类型入日志)
#   / model 在允许清单且允许清单内模型全部出现 / autosil 与 verification 证据文件存在非零
# 发送: 逐条 bash helpers/cc_push.sh <TASK> -m 中文说明 --video <绝对路径>, 记录真实 rc;
#   单条失败不中断后续条目, 但最终退出码非 0, 汇总消息如实报数; 全程追加日志 .tmp/<TASK>_send.log
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

die() { echo "[cc_send_videos] 门禁失败: $*" >&2; exit 1; }

[ ! -f .tmp/replay_task/CRITICAL_A1_SOURCE.txt ] || die "A1输入来源尚待修正重跑和重导，禁止发送旧视频"

TASK="${1:-}"; MANIFEST="${2:-}"; DRYRUN=0
[ "$#" -ge 2 ] || { sed -n '2,12p' "$0" >&2; exit 2; }
shift 2
for a in "$@"; do [ "$a" = "--dry-run" ] && DRYRUN=1; done
[ -n "$TASK" ] && [ -n "$MANIFEST" ] || die "TASK/MANIFEST 为空"
[ -f "$MANIFEST" ] || die "清单不存在 $MANIFEST"

LOCK="/tmp/${TASK}.ccsession"
[ -f "$LOCK" ] || die "锁文件不存在 $LOCK"
CC_PROJECT="$(awk -F '\t' '$1=="CC_PROJECT"{print substr($0,index($0,FS)+1);exit}' "$LOCK")"
CC_SESSION_KEY="$(awk -F '\t' '$1=="CC_SESSION_KEY"{print substr($0,index($0,FS)+1);exit}' "$LOCK")"
[ -n "$CC_PROJECT" ] && [ -n "$CC_SESSION_KEY" ] || die "锁文件字段无效 $LOCK"
echo "[cc_send_videos] 锁目标: ${CC_PROJECT} / ${CC_SESSION_KEY}"

LOG=".tmp/${TASK}_send.log"
mkdir -p .tmp
echo "==== $(date '+%F %T') manifest=$MANIFEST dryrun=$DRYRUN ===-" >> "$LOG"

# ---- 校验段: python 解析清单 + 逐条硬门禁, 产出制表符分隔的发送计划 ----
PLAN="$(CC_SEND_ALLOWED_MODELS="${CC_SEND_ALLOWED_MODELS:-msrv2_pp64_ch2d_veltrunk_wreg_hm_a1_1027,msrv2_pp64_ch2d_veltrunk_wreg_hm_548_1027}" \
CC_SEND_EXPECT_COUNT="${CC_SEND_EXPECT_COUNT:-4}" \
python3 - "$MANIFEST" <<'PY'
import csv, os, re, shutil, subprocess, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', newline='')
import yaml

manifest, root = sys.argv[1], os.getcwd()
allow = os.environ['CC_SEND_ALLOWED_MODELS'].split(',')
expect = int(os.environ['CC_SEND_EXPECT_COUNT'])

def fail(msg):
    print(f'FAIL\t{msg}', end='')
    sys.exit(0)

data = yaml.safe_load(open(manifest, encoding='utf-8')) or {}
videos = data.get('videos')
if not isinstance(videos, list) or not videos:
    fail(f'清单无 videos 列表: {manifest}')
if len(videos) != expect:
    fail(f'视频条数 {len(videos)} != 要求 {expect}')

def probe(path):
    """探针校验: 返回 (ok, 摘要); 优先 ffprobe, 回退 imageio ffmpeg 全解码"""
    ffprobe = shutil.which('ffprobe')
    if ffprobe:
        p = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0',
                            '-show_entries', 'format=duration:stream=codec_name,width,height',
                            '-of', 'csv=p=0', path], capture_output=True, text=True, timeout=300)
        if p.returncode != 0 or not p.stdout.strip():
            return False, f'ffprobe rc={p.returncode} {p.stderr.strip()[:120]}'
        parts = p.stdout.strip().splitlines()
        dur = parts[-1].strip()
        try:
            ok_dur = float(dur) > 0
        except ValueError:
            ok_dur = False
        return (ok_dur, f'ffprobe {parts[0]} dur={dur}s') if ok_dur else (False, f'ffprobe 时长无效 {dur!r}')
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        return False, f'ffprobe 与 imageio_ffmpeg 均不可用: {e}'
    p = subprocess.run([ffmpeg, '-hide_banner', '-v', 'info', '-i', path, '-f', 'null', '-'],
                       capture_output=True, text=True, timeout=1800)
    out = p.stderr or ''
    m = re.search(r'Duration:\s*(\S+),', out)
    v = re.search(r'Video:\s*(\S+).*?,\s*(\d+x\d+)', out)
    if p.returncode != 0 or not m or m.group(1).startswith('N/A'):
        tail = [l for l in out.splitlines() if l.strip()][-3:]
        return False, f'ffmpeg(rc={p.returncode}) 解码失败: {" | ".join(tail)[:160]}'
    return True, f'ffmpeg全解码 {v.group(1) if v else "?"} {v.group(2) if v else "?"} dur={m.group(1)}'

rows, seen_models = [], set()
for i, ent in enumerate(videos, 1):
    def get(*keys):
        for k in keys:
            if ent.get(k):
                return ent[k]
        return ''
    path = get('path', 'video', 'file')
    model = get('model', 'model_name')
    session = get('session', 'seq', 'sequence')
    autosil = get('autosil_export', 'autosil', 'sil_export')
    verif = get('verification', 'verify', 'gt_verify', 'verification_record')
    note = str(get('note', 'comment') or '')
    if not path: fail(f'第{i}条缺 path')
    if not model: fail(f'第{i}条缺 model')
    if not autosil: fail(f'第{i}条缺 autosil_export')
    if not verif: fail(f'第{i}条缺 verification')
    if model not in allow: fail(f'第{i}条 model={model} 不在允许清单 {allow}')
    ap = path if os.path.isabs(path) else os.path.join(root, path)
    for kind, q in (('视频', ap), ('autosil', autosil if os.path.isabs(autosil) else os.path.join(root, autosil)),
                    ('verification', verif if os.path.isabs(verif) else os.path.join(root, verif))):
        if not os.path.isfile(q): fail(f'第{i}条 {kind} 文件不存在: {q}')
        if os.path.getsize(q) <= 0: fail(f'第{i}条 {kind} 文件零字节: {q}')
    ok, summ = probe(ap)
    if not ok: fail(f'第{i}条 视频探针不通过: {ap} ({summ})')
    seen_models.add(model)
    rows.append([str(i), ap, model, str(session), os.path.basename(autosil), os.path.basename(verif), summ, note])

missing = [m for m in allow if m not in seen_models]
if missing: fail(f'允许清单中模型未全部出现, 缺: {missing}')
w = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n')
for r in rows:
    w.writerow(['OK'] + r)
PY
)" || die "校验器异常退出"

echo "$PLAN" >> "$LOG"
echo "$PLAN" | head -1 | grep -q '^OK' || { echo "$PLAN" | head -1 >&2; die "校验未通过, 不发送"; }

N=$(echo "$PLAN" | wc -l)
echo "[cc_send_videos] 门禁通过: ${N} 条视频, 探针均通过, 模型覆盖完整"
if [ "$DRYRUN" -eq 1 ]; then
    echo "[cc_send_videos] DRYRUN: 不发送"
    exit 0
fi

# ---- 发送段: 逐条经 cc_push.sh (同锁同会话), 记录真实 rc ----
FAILED=0; SENT=0
while IFS=$'\t' read -r st idx path model session autosil_b verif_b probe_summ note; do
    [ "$st" = "OK" ] || continue
    msg="replay18 视频 ${idx}/${N}: 模型 ${model} 序列 ${session}
${probe_summ}
AUTOSIL 导出: ${autosil_b}
GT/雷达目标验证: ${verif_b}
${note}"
    if bash .claude/skills/model-train/helpers/cc_push.sh "$TASK" -m "$msg" --video "$path"; then
        SENT=$((SENT+1)); echo "SEND_OK rc=0 idx=${idx} path=${path}" | tee -a "$LOG"
    else
        rc=$?
        FAILED=$((FAILED+1)); echo "SEND_FAIL rc=${rc} idx=${idx} path=${path}" | tee -a "$LOG"
    fi
done <<< "$PLAN"

SUMMARY="replay18 视频推送结束: 成功 ${SENT}/${N}, 失败 ${FAILED}"
if [ "$FAILED" -eq 0 ]; then
    bash .claude/skills/model-train/helpers/cc_push.sh "$TASK" -m "$SUMMARY" \
        && echo "SEND_OK rc=0 summary" | tee -a "$LOG" \
        || { rc=$?; FAILED=$((FAILED+1)); echo "SEND_FAIL rc=${rc} summary" | tee -a "$LOG"; }
else
    bash .claude/skills/model-train/helpers/cc_push.sh "$TASK" -m "$SUMMARY (存在失败, 见日志)" \
        || echo "SEND_FAIL rc=$? summary" | tee -a "$LOG"
fi
echo "[cc_send_videos] ${SUMMARY}; 日志: ${LOG}"
[ "$FAILED" -eq 0 ] || exit 1
exit 0
