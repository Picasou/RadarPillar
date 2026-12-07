#!/usr/bin/env bash
# gt548 九模型批量回灌: 3变体 × 3数据(gt548_normal/det_nosie/obj_nosie)
# 数据: new dataset/gt 固定种子抽 20 序列 → .test/<model>/<seq> 独立副本 → checker_py(mode=2) 回灌
# 用法: bash tools/scripts/test/replay_gt548_9models.sh [--no-skip] [--reselect] [--limit N] [model_filter]
#   --no-skip     忽略 done 标记重跑
#   --reselect    重新抽样 (默认复用 .tmp/replay_gt548_9/selection.txt)
#   --limit N     每个模型只跑前 N 个序列 (冒烟用)
#   model_filter  可选, 只跑名字含该子串的模型
set -uo pipefail
cd /home/admin/projects/RadarPillar   # 工程根

SRC="/mnt/d/DataSet/548/DataSet/new dataset/gt"          # 源序列 (工程外绝对路径)
DST="/mnt/d/DataSet/548/DataSet/new dataset/.test"       # 独立副本根: <model>/<seq>
LOGDIR=.tmp/replay_gt548_9                               # cfg/log/done/抽样清单
CFGDIR=$LOGDIR/cfg; LOGS=$LOGDIR/logs; DONE=$LOGDIR/done; SEL=$LOGDIR/selection.txt
SEED=20261120                                            # 固定抽样种子
N_SEL=20
mkdir -p "$CFGDIR" "$LOGS" "$DONE"

MODELS=(
  msrv2_pp64_ch2d_veltrunk_gt548_normal
  msrv2_pp64_ch2d_veltrunk_wreg_gt548_normal
  msrv2_pp64_ch2d_veltrunk_wreg_hm_gt548_normal
  msrv2_pp64_ch2d_veltrunk_gt548_det_nosie
  msrv2_pp64_ch2d_veltrunk_wreg_gt548_det_nosie
  msrv2_pp64_ch2d_veltrunk_wreg_hm_gt548_det_nosie
  msrv2_pp64_ch2d_veltrunk_gt548_obj_nosie
  msrv2_pp64_ch2d_veltrunk_wreg_gt548_obj_nosie
  msrv2_pp64_ch2d_veltrunk_wreg_hm_gt548_obj_nosie
)
run_of() {
  case "$1" in
    msrv2_pp64_ch2d_veltrunk_gt548_normal)          echo 202611190049_rpillar_msrv2_pp64_ch2d_veltrunk_gt548_normal_msrv2_pp64_ch2d_veltrunk_gt548_normal;;
    msrv2_pp64_ch2d_veltrunk_wreg_gt548_normal)     echo 202611190350_rpillar_msrv2_pp64_ch2d_veltrunk_wreg_gt548_normal_msrv2_pp64_ch2d_veltrunk_wreg_gt548_normal;;
    msrv2_pp64_ch2d_veltrunk_wreg_hm_gt548_normal)  echo 202611190635_rpillar_msrv2_pp64_ch2d_veltrunk_wreg_hm_gt548_normal_msrv2_pp64_ch2d_veltrunk_wreg_hm_gt548_normal;;
    msrv2_pp64_ch2d_veltrunk_gt548_det_nosie)       echo 202611190917_rpillar_msrv2_pp64_ch2d_veltrunk_gt548_det_nosie_msrv2_pp64_ch2d_veltrunk_gt548_det_nosie;;
    msrv2_pp64_ch2d_veltrunk_wreg_gt548_det_nosie)  echo 202611191207_rpillar_msrv2_pp64_ch2d_veltrunk_wreg_gt548_det_nosie_msrv2_pp64_ch2d_veltrunk_wreg_gt548_det_nosie;;
    msrv2_pp64_ch2d_veltrunk_wreg_hm_gt548_det_nosie) echo 202611191722_rpillar_msrv2_pp64_ch2d_veltrunk_wreg_hm_gt548_det_nosie_msrv2_pp64_ch2d_veltrunk_wreg_hm_gt548_det_nosie;;
    msrv2_pp64_ch2d_veltrunk_gt548_obj_nosie)       echo 202611192123_rpillar_msrv2_pp64_ch2d_veltrunk_gt548_obj_nosie_msrv2_pp64_ch2d_veltrunk_gt548_obj_nosie;;
    msrv2_pp64_ch2d_veltrunk_wreg_gt548_obj_nosie)  echo 202611200125_rpillar_msrv2_pp64_ch2d_veltrunk_wreg_gt548_obj_nosie_msrv2_pp64_ch2d_veltrunk_wreg_gt548_obj_nosie;;
    msrv2_pp64_ch2d_veltrunk_wreg_hm_gt548_obj_nosie) echo 202611200345_rpillar_msrv2_pp64_ch2d_veltrunk_wreg_hm_gt548_obj_nosie_msrv2_pp64_ch2d_veltrunk_wreg_hm_gt548_obj_nosie;;
    *) return 1;;
  esac
}

NO_SKIP=0; RESELECT=0; LIMIT=0; MODEL_FILTER=""
for a in "$@"; do
  case "$a" in
    --no-skip) NO_SKIP=1 ;;
    --reselect) RESELECT=1 ;;
    --limit) LIMIT_NEXT=1 ;;
    *) if [ "${LIMIT_NEXT:-0}" = 1 ]; then LIMIT="$a"; LIMIT_NEXT=0; else MODEL_FILTER="$a"; fi ;;
  esac
done
if [ -n "$MODEL_FILTER" ]; then
  FILTERED=(); for m in "${MODELS[@]}"; do [[ "$m" == *"$MODEL_FILTER"* ]] && FILTERED+=("$m"); done
  [ ${#FILTERED[@]} -gt 0 ] || { echo "model_filter=$MODEL_FILTER 未匹配任何模型"; exit 2; }
  MODELS=("${FILTERED[@]}")
fi

# ---- 抽样: 固定种子, 只取结构完整且帧数>50 的序列; 清单落盘复用 ----
if [ "$RESELECT" -eq 1 ] || [ ! -s "$SEL" ]; then
  python3 - "$SRC" "$SEL" "$SEED" "$N_SEL" <<'PY' || exit 2
import random, sys
from pathlib import Path
src, out, seed, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
valid = []
for d in sorted(p for p in src.iterdir() if p.is_dir()):
    rad, gt = d / 'radar.default', d / 'gt.default'
    need = [rad / '0100.00000.bin', rad / '0101.00000.bin', rad / '2021.00000.bin',
            gt / 'gt_radar_1200.00000.bin', gt / 'gt_radar_1201.00000.bin']
    if not all(p.exists() for p in need):
        continue
    frames = need[0].stat().st_size // 8
    if frames <= 50:
        continue
    valid.append((d.name, frames, sum(p.stat().st_size for p in d.rglob('*') if p.is_file())))
if len(valid) < n:
    sys.exit(f'有效序列不足: {len(valid)} < {n}')
random.Random(seed).shuffle(valid)
sel = valid[:n]
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(''.join(f'{name}\t{frames}\t{size}\n' for name, frames, size in sel))
print(f'[select] seed={seed} 从 {len(valid)} 条有效序列抽出 {n} 条 -> {out}')
total = sum(v[2] for v in sel)
print(f'[select] 单模型副本约 {total/1e9:.2f} GB, 9 模型约 {total*9/1e9:.2f} GB')
PY
fi
mapfile -t SESSIONS < <(cut -f1 "$SEL")
[ ${#SESSIONS[@]} -gt 0 ] || { echo "抽样清单为空: $SEL"; exit 2; }
[ "$LIMIT" -gt 0 ] && SESSIONS=("${SESSIONS[@]:0:$LIMIT}")
echo "[select] 序列数=${#SESSIONS[@]}  首个=${SESSIONS[0]}"

# ---- 预检: ckpt/YAML 齐备, 模型 NMS 上限=40, manager ID 池 1-500 ----
for m in "${MODELS[@]}"; do
  run=$(run_of "$m") || { echo "unknown model $m"; exit 2; }
  ck="output/train_log/msr/$run/best.pth"
  [ -f "$ck" ] || { echo "缺 ckpt: $ck"; exit 2; }
  [ -f "experiments/MC_DATASET/YAML/$m.yaml" ] || { echo "缺 YAML: experiments/MC_DATASET/YAML/$m.yaml"; exit 2; }
  grep -q "NMS_POST_MAXSIZE: 40" "experiments/MC_DATASET/YAML/$m.yaml" \
    || { echo "$m NMS_POST_MAXSIZE != 40"; exit 2; }
done
grep -q "range(1, 501)" tracker/python/modules/manager.py || { echo "manager ID 池非 1-500"; exit 2; }
echo "[precheck] ${#MODELS[@]} 模型 ckpt/YAML 齐备, NMS40, ID500 就绪"

expected=$((${#MODELS[@]} * ${#SESSIONS[@]}))
fail=0; total=0
for m in "${MODELS[@]}"; do
  run=$(run_of "$m")
  for s in "${SESSIONS[@]}"; do
    total=$((total+1))
    tag="${m}_${s}"
    T="$DST/$m/$s"
    echo "[$(date +%H:%M:%S)] == [$total/$expected] $tag"

    # ---- 副本就绪: 已有合法副本复用; 空壳重建; 非空未知内容拒绝 ----
    if [ -d "$T" ]; then
      if [ -d "$T/radar.default" ] && [ -d "$T/gt.default" ]; then
        echo "  副本已存在, 复用: $T"
      elif [ -z "$(ls -A "$T" 2>/dev/null)" ]; then
        rmdir "$T"
      else
        echo "  拒绝: 目标非空且非会话副本结构, 需人工核实: $T"; fail=$((fail+1)); continue
      fi
    fi
    if [ ! -d "$T" ]; then
      mkdir -p "$DST/$m"
      echo "  复制 $SRC/$s -> $T ..."
      cp -a "$SRC/$s" "$T" || { echo "  复制失败"; fail=$((fail+1)); continue; }
    fi

    # ---- done 标记跳过 (断点续跑) ----
    if [ "$NO_SKIP" -eq 0 ] && [ -f "$DONE/$tag.ok" ]; then
      echo "  已验证通过 (done/$tag.ok), 跳过"; continue
    fi

    # ---- 生成 per-run cfg (mode=2 落盘/覆盖副本 0200/0201; bin 源; 欧氏 2m 评估关闭) ----
    cfg="$CFGDIR/checker_$tag.yaml"
    python3 - "$m" "$run" "$T" "$cfg" <<'PY' || { fail=$((fail+1)); continue; }
from pathlib import Path
import sys, yaml
model, run, sess, out = sys.argv[1:5]
cfg = yaml.safe_load(Path('tracker/checker_py/cfg_checker_py.yaml').read_text())
cfg['DATA']['paths'] = [sess]
cfg['DATA']['source'] = 'bin'
cfg['MODEL']['cfg'] = str(Path(f'experiments/MC_DATASET/YAML/{model}.yaml').resolve())
cfg['MODEL']['ckpt'] = str(Path(f'output/train_log/msr/{run}/best.pth').resolve())
cfg['MODEL']['device'] = 'cuda'
cfg['RUN']['mode'] = 2; cfg['RUN']['save'] = 1; cfg['RUN']['overlap'] = 1
cfg['RUN']['save_det'] = 1   # 另存模型输出 0300/0301.00000.bin (与 0200/0201 结构一致)
cfg['LOG'] = dict(enable=1, level='full', dir='')
cfg['MANAGER'].update(merge_method='mahalanobis', merge_dist=2.2, merge_len_m=5.0, merge_wid_m=2.0)
cfg['MATCH']['gap_type'] = 1; cfg['MATCH']['gap_dim'] = 2; cfg['MATCH']['thresh'] = 4.0
Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

    # ---- 回灌运行 + 结构校验 (bin 源: frame_cnt 透传 0100 绝对帧号) ----
    log="$LOGS/$tag.log"
    if PYTHONPATH=.:tools/utils/visual_utils python3 -m tracker.checker_py.tracker --cfg "$cfg" > "$log" 2>&1 \
       && python3 tools/scripts/test/verify_replay_548.py --copy "$T" --src "$SRC/$s" --axis native >> "$log" 2>&1; then
      touch "$DONE/$tag.ok"; echo "  PASS -> $log"
    else
      echo "  FAIL, 见 $log"; fail=$((fail+1))
    fi
  done
done

echo "================ 汇总: $((expected-fail))/$expected 通过, 失败 $fail ==============="
[ "$fail" -eq 0 ] || exit 1
