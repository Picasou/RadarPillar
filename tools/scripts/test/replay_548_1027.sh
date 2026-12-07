#!/usr/bin/env bash
# 548_1027 批量回灌: 6 模型 × 3 会话 → .test/<model>/<session> 独立副本 + checker_py 回灌 + 结构校验
# 点云来源: a1 系=bin (训练同源 0100/0101 十赫兹 bin); 548 系=rosbag (20Hz→100ms 网格重采样)
# 用法: bash tools/scripts/test/replay_548_1027.sh [--no-skip] [model_filter]
#   --no-skip     忽略 done 标记重跑
#   model_filter  可选, 只跑名字含该子串的模型 (如 msrv2_pp64_ch2d_veltrunk_wreg_hm_548_1027)
set -uo pipefail
cd /home/admin/projects/RadarPillar   # 工程根

SRC=/mnt/d/DataSet/548/DataSet/548            # 源会话 (工程外绝对路径)
DST=/mnt/d/DataSet/548/DataSet/.test          # 独立副本根: <model>/<session>
LOGDIR=.tmp/replay_task                       # 工程内: cfg/log/done 标记
CFGDIR=$LOGDIR/cfg; LOGS=$LOGDIR/logs; DONE=$LOGDIR/done
mkdir -p "$CFGDIR" "$LOGS" "$DONE"

MODELS=(
  msrv2_pp64_ch2d_veltrunk_a1_1027
  msrv2_pp64_ch2d_veltrunk_wreg_a1_1027
  msrv2_pp64_ch2d_veltrunk_wreg_hm_a1_1027
  msrv2_pp64_ch2d_veltrunk_548_1027
  msrv2_pp64_ch2d_veltrunk_wreg_548_1027
  msrv2_pp64_ch2d_veltrunk_wreg_hm_548_1027
)
SESSIONS=(12026-10-23-12-40-48 12026-10-23-14-54-43 12026-10-23-17-01-05)
run_of() {
  case "$1" in
    msrv2_pp64_ch2d_veltrunk_a1_1027)        echo 202610282354_rpillar_msrv2_pp64_ch2d_veltrunk_a1_1027_msrv2_pp64_ch2d_veltrunk_a1_1027;;
    msrv2_pp64_ch2d_veltrunk_wreg_a1_1027)   echo 202610290009_rpillar_msrv2_pp64_ch2d_veltrunk_wreg_a1_1027_msrv2_pp64_ch2d_veltrunk_wreg_a1_1027;;
    msrv2_pp64_ch2d_veltrunk_wreg_hm_a1_1027) echo 202610290011_rpillar_msrv2_pp64_ch2d_veltrunk_wreg_hm_a1_1027_msrv2_pp64_ch2d_veltrunk_wreg_hm_a1_1027;;
    msrv2_pp64_ch2d_veltrunk_548_1027)       echo 202610290014_rpillar_msrv2_pp64_ch2d_veltrunk_548_1027_msrv2_pp64_ch2d_veltrunk_548_1027;;
    msrv2_pp64_ch2d_veltrunk_wreg_548_1027)  echo 202610290016_rpillar_msrv2_pp64_ch2d_veltrunk_wreg_548_1027_msrv2_pp64_ch2d_veltrunk_wreg_548_1027;;
    msrv2_pp64_ch2d_veltrunk_wreg_hm_548_1027) echo 202610290018_rpillar_msrv2_pp64_ch2d_veltrunk_wreg_hm_548_1027_msrv2_pp64_ch2d_veltrunk_wreg_hm_548_1027;;
    *) return 1;;
  esac
}
NO_SKIP=0; MODEL_FILTER=""
for a in "$@"; do
  case "$a" in
    --no-skip) NO_SKIP=1 ;;
    *) MODEL_FILTER="$a" ;;
  esac
done
if [ -n "$MODEL_FILTER" ]; then
  FILTERED=(); for m in "${MODELS[@]}"; do [[ "$m" == *"$MODEL_FILTER"* ]] && FILTERED+=("$m"); done
  [ ${#FILTERED[@]} -gt 0 ] || { echo "model_filter=$MODEL_FILTER 未匹配任何模型"; exit 2; }
  MODELS=("${FILTERED[@]}")
fi

# ---- 预检: ckpt/YAML 齐备, 模型 NMS 上限=40, manager ID 池 1-500 ----
for m in "${MODELS[@]}"; do
  run=$(run_of "$m") || { echo "unknown model $m"; exit 2; }
  ck="output/train_log/msr/$run/best.pth"
  [ -f "$ck" ] || { echo "缺 ckpt: $ck"; exit 2; }
  [ -f "experiments/MC_DATASET/YAML/$m.yaml" ] || { echo "缺 YAML: $m"; exit 2; }
  grep -q "NMS_POST_MAXSIZE: 40" "experiments/MC_DATASET/YAML/$m.yaml" \
    || { echo "$m NMS_POST_MAXSIZE != 40"; exit 2; }
done
grep -q "range(1, 501)" tracker/python/modules/manager.py || { echo "manager ID 池非 1-500"; exit 2; }
echo "[precheck] ${#MODELS[@]} 模型就绪 (NMS40/ID500)"

expected=$((${#MODELS[@]} * ${#SESSIONS[@]}))
fail=0; total=0
for m in "${MODELS[@]}"; do
  run=$(run_of "$m")
  for s in "${SESSIONS[@]}"; do
    total=$((total+1))
    tag="${m}_${s}"
    T="$DST/$m/$s"
    echo "[$(date +%H:%M:%S)] == [$total/$expected] $tag"

    # ---- 副本就绪: 已有合法副本复用; 非空未知内容拒绝; 空壳重建 ----
    if [ -d "$T" ]; then
      if [ -d "$T/radar.default" ] && [ -d "$T/gt.default" ] && [ -d "$T/ros2bag" ]; then
        :   # 副本已就绪
      elif [ -z "$(ls -A "$T" 2>/dev/null)" ]; then
        rmdir "$T"
      else
        echo "  拒绝: 目标非空且非会话副本结构, 需人工核实: $T"; fail=$((fail+1)); continue
      fi
    fi
    if [ ! -d "$T" ]; then
      mkdir -p "$DST/$m"
      echo "  复制 -> $T"
      cp -a "$SRC/$s" "$T" || { echo "  复制失败"; fail=$((fail+1)); continue; }
    fi

    # ---- done 标记跳过 (断点续跑) ----
    if [ "$NO_SKIP" -eq 0 ] && [ -f "$DONE/$tag.ok" ]; then
      echo "  已完成, 跳过"; continue
    fi

    # ---- 生成 per-run cfg (mode=2 落盘/覆盖副本 0200/0201; 欧氏 2m) ----
    # 点云来源分流 (主会话 2026-11-02 拍板): a1 系模型 → bin (训练同源 AUTOSIL
    # 0100/0101 十赫兹 bin 点云, frame_cnt 透传原生计数); 548 系模型 → rosbag
    # (/ars548/detections 20Hz 经 loader 100ms 网格重采样, 帧数与原生流一致)
    src_axis=grid; src_mode=rosbag
    case "$m" in *_a1_1027) src_mode=bin; src_axis=native;; esac
    cfg="$CFGDIR/checker_$tag.yaml"
    python3 - "$m" "$run" "$T" "$cfg" "$src_mode" <<'PY' || { fail=$((fail+1)); continue; }
from pathlib import Path
import sys, yaml
model, run, sess, out, src_mode = sys.argv[1:6]
cfg = yaml.safe_load(Path('tracker/checker_py/cfg_checker_py.yaml').read_text())
cfg['DATA']['paths'] = [sess]
cfg['DATA']['source'] = src_mode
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

    # ---- 回灌运行 ----
    log="$LOGS/$tag.log"
    if PYTHONPATH=.:tools/utils/visual_utils python3 -m tracker.checker_py.tracker --cfg "$cfg" > "$log" 2>&1 \
       && python3 tools/scripts/test/verify_replay_548.py --copy "$T" --src "$SRC/$s" --axis "$src_axis" >> "$log" 2>&1; then
      touch "$DONE/$tag.ok"; echo "  PASS"
      # a1 bin 重跑日志别名: 导出侧门禁按 cfg/*.bin_rerun.log 计数 (末行含 tracker 成功)
      [ "$src_axis" = native ] && cp "$log" "$CFGDIR/${tag}.bin_rerun.log"
    else
      echo "  FAIL -> $log"; fail=$((fail+1))
    fi
  done
done

echo "[batch] $((expected-fail))/$expected 通过, 失败 $fail"
[ "$fail" -eq 0 ] || exit 1
