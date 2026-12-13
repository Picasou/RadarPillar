#!/bin/bash
# item71 实验 A 阶段1: gt548_normal 380m 三支分段检测从头训(无 fs 头)
# tag=gt548_radarpillar_380_expA_stage1_det | 数据 23,125 帧(train 20,762 / test 2,363)
# seed=42(FIX_RANDOM_SEED), 与实验 B 同 seed 同 epoch 预算
# 冒烟: EPOCHS=2 EXTRA_TAG=gt548_380_expA1_smoke bash 本脚本
#!/bin/bash

# —— 可选 ——
# [续训] CKPT="output/.../ckpt/checkpoint_epoch_12.pth"
FIX_RANDOM_SEED=True
# [ckpt 保存间隔]
# CKPT_SAVE_INTERVAL=1
# [最多 ckpt 数]
MAX_CKPT_SAVE_NUM=5
# [运行模式] foreground=前台 tee; background=setsid 后台
RUN_MODE=${RUN_MODE:-background}

SET_CFGS=("OPTIMIZATION.early_stop.enabled" "False" "OPTIMIZATION.LR_WARMUP" "False")

# —— 必改 ——
CFG_FILE="experiments/MC_DATASET/YAML/gt548_radarpillar_380_expA_stage1_det.yaml"
BATCH_SIZE=${BATCH_SIZE:-8}          # RTX 3070 Ti 8GB; OOM 降 4
WORKERS=${WORKERS:-4}
EPOCHS=${EPOCHS:-100}
GPU=${GPU:-0}
CKPT=${CKPT:-}
PRETRAINED_MODEL=${PRETRAINED_MODEL:-}
EXTRA_TAG=${EXTRA_TAG:-"gt548_radarpillar_380_expA_stage1_det"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"output/train_log/msr/$(date +%Y%m%d%H%M)_${EXTRA_TAG}"}

# ============================================================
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
    --fix_random_seed
)
[ -n "$CKPT" ]                    && ARGS+=(--ckpt "$CKPT")
[ -n "$PRETRAINED_MODEL" ]        && ARGS+=(--pretrained_model "$PRETRAINED_MODEL")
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
echo "EPOCHS=$EPOCHS BATCH=$BATCH_SIZE EXTRA_TAG=$EXTRA_TAG GPU=$GPU"
if [ "$RUN_MODE" = "background" ]; then
    setsid --fork python -u tools/train.py "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null
    PID=$(pgrep -n -f "tools/train.py")
    echo "PID=$PID, log=$LOG"
    echo "跟踪: tail -f $LOG"
else
    python -u tools/train.py "${ARGS[@]}" 2>&1 | tee "$LOG"
fi
