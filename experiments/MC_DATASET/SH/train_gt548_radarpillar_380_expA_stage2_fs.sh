#!/bin/bash
# item71 实验 A 阶段2: 冻结基座只训 freespace 头(基座 ckpt = 阶段1 产物)
# tag=gt548_radarpillar_380_expA_stage2_fs | FREEZE_BACKBONE=true(28,297 参数可训, BN 全 eval)
# 必须传 PRETRAINED_MODEL=<阶段1 ckpt 路径>
# 冒烟: EPOCHS=2 EXTRA_TAG=gt548_380_expA2_smoke PRETRAINED_MODEL=<ckpt> bash 本脚本
#!/bin/bash

FIX_RANDOM_SEED=True
MAX_CKPT_SAVE_NUM=5
RUN_MODE=${RUN_MODE:-background}

SET_CFGS=("OPTIMIZATION.early_stop.enabled" "False" "OPTIMIZATION.LR_WARMUP" "False")

CFG_FILE="experiments/MC_DATASET/YAML/gt548_radarpillar_380_expA_stage2_fs.yaml"
BATCH_SIZE=${BATCH_SIZE:-8}          # 冻结基座只训 fs 头, bs=8 无 OOM; OOM 降 4
WORKERS=${WORKERS:-4}
EPOCHS=${EPOCHS:-50}
GPU=${GPU:-0}
# 基座 ckpt(阶段1 产物)必传
PRETRAINED_MODEL=${PRETRAINED_MODEL:?"必须传 PRETRAINED_MODEL=<实验A阶段1 ckpt 路径>"}
EXTRA_TAG=${EXTRA_TAG:-"gt548_radarpillar_380_expA_stage2_fs"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"output/train_log/msr/$(date +%Y%m%d%H%M)_${EXTRA_TAG}"}

cd "$(dirname "$0")/../../.."
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate base
fi
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export CUDA_VISIBLE_DEVICES="$GPU"

ARGS=(
    --cfg_file "$CFG_FILE"
    --batch_size "$BATCH_SIZE"
    --workers "$WORKERS"
    --epochs "$EPOCHS"
    --extra_tag "$EXTRA_TAG"
    --output_root "$OUTPUT_ROOT"
    --pretrained_model "$PRETRAINED_MODEL"
    --fix_random_seed
)
[ -n "$CKPT" ]                    && ARGS+=(--ckpt "$CKPT")
[ -n "$CKPT_SAVE_INTERVAL" ]      && ARGS+=(--ckpt_save_interval "$CKPT_SAVE_INTERVAL")
[ -n "$MAX_CKPT_SAVE_NUM" ]       && ARGS+=(--max_ckpt_save_num "$MAX_CKPT_SAVE_NUM")
[ "$MERGE_ALL_ITERS_TO_ONE_EPOCH" = True ] && ARGS+=(--merge_all_iters_to_one_epoch)
[ -n "$START_EPOCH" ]             && ARGS+=(--start_epoch "$START_EPOCH")
[ "$SAVE_TO_FILE" = True ]        && ARGS+=(--save_to_file)
[ "$USE_WANDB" = True ]           && ARGS+=(--use_wandb)
[ ${#SET_CFGS[@]} -gt 0 ]         && ARGS+=(--set "${SET_CFGS[@]}")

LOG_DIR="${OUTPUT_ROOT}/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/train_$(date +%Y%m%d-%H%M%S).log"

echo "log=$LOG"
echo "PRETRAINED_MODEL=$PRETRAINED_MODEL"
echo "EPOCHS=$EPOCHS BATCH=$BATCH_SIZE EXTRA_TAG=$EXTRA_TAG GPU=$GPU"
if [ "$RUN_MODE" = "background" ]; then
    setsid --fork python -u tools/train.py "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null
    PID=$(pgrep -n -f "tools/train.py")
    echo "PID=$PID, log=$LOG"
    echo "跟踪: tail -f $LOG"
else
    python -u tools/train.py "${ARGS[@]}" 2>&1 | tee "$LOG"
fi
