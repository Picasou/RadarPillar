#!/usr/bin/env bash
# 回灌副本 → MP4 (每模型随机抽 N 个序列), 供 cc-connect 发送
#
# 前置: 回灌已完成 (0200/0201 就绪); 本脚本先物化 0100/0101(点云) 与 0300/0301(目标),
#       因为 AUTOSIL 原生加载器读 0100/0101 点云 + 0300/0301 目标, 回灌只写 0200/0201。
#
# 用法: bash tools/scripts/test/export_replay_videos.sh [--per-model 3] [--seed 20261122] [--max-frames 0]
# 产物: /mnt/d/DataSet/548/DataSet/.test/video/<模型名>_<序列名>.mp4
set -uo pipefail
cd "$(dirname "$0")/../../.."   # 工程根

DST=/mnt/d/DataSet/548/DataSet/.test
VID=$DST/video
SEL=.tmp/gt548-fullchain/selection.json
MODELS=.tmp/gt548-fullchain/models.json
PER_MODEL=3
SEED=20261122
MAX_FRAMES=0
PY_WIN="/mnt/d/conda/envs/autosil/python.exe"
AUTOSIL_ROOT=/mnt/d/Code/AUTOSIL

while [ $# -gt 0 ]; do
    case "$1" in
        --per-model)  PER_MODEL="$2"; shift 2 ;;
        --seed)       SEED="$2"; shift 2 ;;
        --max-frames) MAX_FRAMES="$2"; shift 2 ;;
        *) echo "[video] 未知参数 $1"; exit 2 ;;
    esac
done

mkdir -p "$VID"
[ -f "$SEL" ] || { echo "[video] 缺抽样清单 $SEL"; exit 1; }

# 显示图层: 只留 ars548 点云 + radar_target 目标 + 相机; 其余话题路与 GT 全关
# ars548_point = rosbag /ars548/detections 物化后的点云 (与 SIL/训练同源)
DISPLAY_JSON='{"point":{"radar_point":{"enabled":false},"lidar_point":{"enabled":false},"lidar_2_point":{"enabled":false},"apollo_point":{"enabled":false},"xhh_ars548_point":{"enabled":false},"ars548_point":{"enabled":true}},"target":{"ars548_target":{"enabled":false},"lidar_target":{"enabled":false},"dgps_target":{"enabled":false},"gt_radar_target":{"enabled":false},"gt_lidar_target":{"enabled":false},"gt_dgps_target":{"enabled":false},"radar_target":{"enabled":true}}}'

# ---- 1) 每模型随机抽 N 个已完成序列 ----
mapfile -t JOBS < <(python3 - "$DST" "$SEL" "$PER_MODEL" "$SEED" <<'PY'
import json, random, sys
from pathlib import Path
dst, sel_p, n, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sel = json.loads(Path(sel_p).read_text(encoding='utf-8'))
names = [u['name'] for u in sel['units']]
for model_dir in sorted(p for p in dst.iterdir() if p.is_dir() and p.name != 'video' and not p.name.startswith('.')):
    done = [nm for nm in names
            if (model_dir / nm / 'radar.default' / '0200.00000.bin').is_file()
            and (model_dir / nm / 'radar.default' / '0200.00000.bin').stat().st_size > 0]
    if not done:
        continue
    ordered = sorted(done)
    random.Random(seed).shuffle(ordered)
    for nm in ordered[:n]:
        print(f'{model_dir.name}\t{nm}')
PY
)
[ ${#JOBS[@]} -gt 0 ] || { echo "[video] 无可用回灌副本 (回灌未完成?)"; exit 1; }
echo "[video] 待导出 ${#JOBS[@]} 条"

# ---- 2) 物化点云/目标流 + 导出 ----
FAIL=0
for job in "${JOBS[@]}"; do
    model="${job%%$'\t'*}"; seq="${job#*$'\t'}"
    sess="$DST/$model/$seq"
    out="$VID/${model}_${seq}.mp4"
    echo "[video] $model / $seq"
    python3 tools/scripts/data/materialize_pts_native.py "$sess" >/dev/null 2>&1 || { echo "  FAIL 物化点云"; FAIL=$((FAIL+1)); continue; }
    python3 tools/scripts/data/materialize_tgt_native.py "$sess" >/dev/null 2>&1 || { echo "  FAIL 校验检测流(需 save_det=1)"; FAIL=$((FAIL+1)); continue; }

    win_sess="D:\\DataSet\\548\\DataSet\\.test\\${model}\\${seq}"
    win_out="D:\\DataSet\\548\\DataSet\\.test\\video\\${model}_${seq}.mp4"
    # 图层口径: 只要 rosbag ars548/detections 点云 + radar.default 目标(radar_target)
    # + camera.frontmiddle 相机。其余话题路 (xhh_ars548/apollo/lidar_2) 与 GT 图层必须关,
    # 否则叠加 lidar 点云与 rosbag 自带 object_list 框, 画面不是我们要的。
    args=(--input "$win_sess" --output "$win_out" --fps 20 --json --display "$DISPLAY_JSON")
    [ "$MAX_FRAMES" -gt 0 ] && args+=(--max-frames "$MAX_FRAMES")
    res=$(cd "$AUTOSIL_ROOT" && timeout 1800 "$PY_WIN" -m Code.core.cli visual-export run "${args[@]}" 2>&1)
    rc=$?
    if [ "$rc" -eq 0 ] && printf '%s' "$res" | grep -q '"status": "ok"'; then
        sz=$(stat -c '%s' "$out" 2>/dev/null || echo 0)
        echo "  PASS  ${out}  $((sz/1024/1024))MB"
    else
        echo "  FAIL rc=$rc"
        printf '%s\n' "$res" | grep -aE "error|失败" | head -3
        FAIL=$((FAIL+1))
    fi
done

echo "[video] 完成: $(( ${#JOBS[@]} - FAIL ))/${#JOBS[@]} 成功, 失败 $FAIL -> $VID"
[ "$FAIL" -eq 0 ]
