#!/bin/bash
# scripts/push_results.sh — 单模型结果卡 + 落袋可视化图推送 (副本盖模型 tag 章)
#
# 用法 (full_chain step5.5 在 resbag 后自动调; 可手动):
#   bash scripts/push_results.sh <TASK> <OUTPUT_ROOT> <TAG>
#
# 行为:
#   1. 从 OUTPUT_ROOT/model_store.yaml 提炼一行结果卡 (mAP R40 三类+mean / params / flops / best_ep)
#   2. 从 OUTPUT_ROOT/resbag/viz/ 按 split 各抽 PUSH_NUM(默认5) 张 —— 直接取落袋图,
#      不重新生成可视化; PIL 在 /tmp 副本上盖 "<TAG> · best_epN" 章, 原图不动
#   3. 经 helpers/cc_push.sh 数值校验后, 结果卡 + 盖章图一条消息发出
#   模型全程不接触图片字节; 无锁文件整段跳过; 发送失败不阻塞训练链路。

set -uo pipefail

TASK="${1:?task required}"; OUTPUT_ROOT="${2:?output_root required}"; TAG="${3:?tag required}"
case "$TASK" in ""|*..*|*/*) echo "[push_results] 非法 TASK"; exit 2;; esac
case "$TAG" in ""|*..*|*/*) echo "[push_results] 非法 TAG"; exit 2;; esac
PUSH_NUM="${PUSH_NUM:-5}"
HERE="$(cd "$(dirname "$0")" && pwd)"

[ -f "/tmp/${TASK}.ccsession" ] || { echo "[push_results] 无锁文件, skip"; exit 0; }
RESDIR="${OUTPUT_ROOT}/resbag"
[ -d "$RESDIR" ] || { echo "[push_results] 无落袋 ${RESDIR}, skip"; exit 0; }

# ---- 结果卡 (纯文本提炼, 失败不阻塞) ----
CARD="$(python3 - "$OUTPUT_ROOT" "$TAG" <<'PY'
import re, sys
try:
    import yaml
except Exception:
    yaml = None
root, tag = sys.argv[1], sys.argv[2]
best_ep = ""
try:
    m = re.search(r"best[_ ]?epoch\D{0,4}(\d+)", open(root + "/resbag/README.md").read())
    best_ep = f" · best_ep{m.group(1)}" if m else ""
except Exception:
    pass
try:
    d = (yaml.safe_load(open(root + "/model_store.yaml")) if yaml else None) or {}
    r40 = d.get("map_r40") or {}
    pct = lambda x: f"{float(x)*100:.1f}" if x is not None else "N/A"
    print(f"[{tag}]{best_ep} {d.get('dataset','?')} | mAP R40(moderate): "
          f"Car {pct(r40.get('car'))} / Ped {pct(r40.get('pedestrian'))} / Cyc {pct(r40.get('cyclist'))}"
          f" | mean {pct(r40.get('mean'))}"
          f" | {d.get('params_m','?')}M params {d.get('flops_g','?')}G flops")
except Exception as e:
    print(f"[{tag}] 结果卡解析失败: {e}")
PY
)"
[ -n "$CARD" ] || CARD="[${TAG}] 结果卡生成失败"

# ---- 抽样 + 盖章 (PIL 只在脚本内碰像素, 输出仅数字与路径) ----
PUSH_DIR="/tmp/${TASK}_push/${TAG}"
case "$PUSH_DIR" in /tmp/*) ;; *) echo "[push_results] 非法路径"; exit 1 ;; esac
rm -rf "$PUSH_DIR"; mkdir -p "$PUSH_DIR"
STAMP="${TAG}"
BEST_EP="$(grep -oE 'best[_ ]?epoch[^0-9]{0,4}[0-9]+' "${RESDIR}/README.md" 2>/dev/null \
           | grep -oE '[0-9]+' | head -1 || true)"
[ -n "$BEST_EP" ] && STAMP="${TAG} · best_ep${BEST_EP}"

python3 - "$RESDIR/viz" "$PUSH_DIR" "$STAMP" "$PUSH_NUM" <<'PY'
import os, re, sys
from PIL import Image, ImageDraw, ImageFont
viz, out, stamp, num = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
if not os.path.isdir(viz):
    print(f"[push_results] 无 viz 目录 {viz}"); sys.exit(0)
splits = {}
for fn in sorted(os.listdir(viz)):
    m = re.match(r"(.+)_bev_.+\.png$", fn)
    if m: splits.setdefault(m.group(1), []).append(fn)
fnt = None
for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",):
    if os.path.exists(p):
        fnt = ImageFont.truetype(p, 26); break
fnt = fnt or ImageFont.load_default()
total = 0
for sp, files in sorted(splits.items()):
    n = len(files)
    idx = sorted({round(i * (n - 1) / max(num - 1, 1)) for i in range(min(num, n))})
    for i in idx:
        src = os.path.join(viz, files[i])
        dst = os.path.join(out, f"{sp}_{files[i]}")
        im = Image.open(src).convert("RGB")
        dr = ImageDraw.Draw(im)
        tb = dr.textbbox((0, 0), stamp, font=fnt)
        tw, th = tb[2] - tb[0] + 16, tb[3] - tb[1] + 12
        x0, y0 = 10, im.height - th - 10
        dr.rectangle([x0, y0, x0 + tw, y0 + th], fill=(0, 0, 0))
        dr.text((x0 + 8, y0 + 4), stamp, fill=(255, 255, 255), font=fnt)
        im.save(dst)
        total += 1
        print(f"[push_results] stamped {sp} {im.width}x{im.height} -> {dst}")
print(f"[push_results] 盖章 {total} 张 ({len(splits)} split × ≤{num})")
PY

# ---- 发送: 结果卡 + 盖章图一条消息; 带图失败退化纯文本 ----
IMGS=()
while IFS= read -r f; do IMGS+=(--image "$f"); done < <(find "$PUSH_DIR" -name '*.png' | sort)
if [ ${#IMGS[@]} -gt 0 ]; then
    if bash "$HERE/../helpers/cc_push.sh" "$TASK" -m "$CARD" "${IMGS[@]}"; then
        exit 0
    fi
    echo "[push_results] 带图发送失败, 退化纯文本结果卡"
fi
bash "$HERE/../helpers/cc_push.sh" "$TASK" -m "$CARD"
