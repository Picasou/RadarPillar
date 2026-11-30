# transform backbone 评估入口 (MsrDataset.evaluation, 中心距口径)
#!/usr/bin/env bash
# 用法: bash experiments/MC_DATASET/SH/test_msrv2_transform_backbone_veltrunk_gt548_normal.sh [run_dir] [ckpt]
#   run_dir 默认取最新的 output/train_log/msr/*_msrv2_transform_backbone_veltrunk_gt548_normal
#   ckpt   默认 best.pth (model-train skill pickbest 产物); 也可传 ckpt/checkpoint_epoch_N.pth
# 例: bash experiments/MC_DATASET/SH/test_msrv2_transform_backbone_veltrunk_gt548_normal.sh output/train_log/msr/202611301500_msrv2_transform_backbone_veltrunk_gt548_normal best.pth

set -euo pipefail
cd "$(dirname "$0")/../../.."   # 工程根

TAG="msrv2_transform_backbone_veltrunk_gt548_normal"
CFG_FILE="experiments/MC_DATASET/YAML/${TAG}.yaml"
RUN_DIR="${1:-$(ls -1d output/train_log/msr/*_${TAG} 2>/dev/null | tail -n1)}"
CKPT="${2:-best.pth}"
[ -n "$RUN_DIR" ] || { echo "[test] ERROR: 未找到 run_dir (${TAG})" >&2; exit 1; }
[ -f "${RUN_DIR}/${CKPT}" ] || { echo "[test] ERROR: ckpt 不存在 ${RUN_DIR}/${CKPT}" >&2; exit 1; }

# conda 自探测(与 train 脚本同口径)
if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
else
    for _c in "$HOME/anaconda3" "$HOME/miniconda3" /opt/conda; do
        [ -f "$_c/etc/profile.d/conda.sh" ] && { source "$_c/etc/profile.d/conda.sh"; break; }
    done
fi
find_conda_env() {
    local try_envs=("${DESIRED_ENV:-base}" "base")
    local installed
    installed="$(conda env list 2>/dev/null | awk 'NF && $1 != "#" {print $1}')"
    for env in "${try_envs[@]}"; do
        echo "$installed" | grep -qx "$env" && { echo "$env"; return 0; }
    done
    return 1
}
TARGET_ENV="$(find_conda_env)" || { echo "[test] ERROR: 无可用 conda env" >&2; exit 1; }
conda activate "$TARGET_ENV"

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONPATH=tools

echo "[test] cfg=${CFG_FILE}"
echo "[test] ckpt=${RUN_DIR}/${CKPT}"
python -u tools/test.py \
    --cfg_file "${CFG_FILE}" \
    --ckpt "${RUN_DIR}/${CKPT}" \
    --batch_size "${BATCH_SIZE:-4}" \
    --workers "${WORKERS:-2}" \
    --output_root "${RUN_DIR}" \
    --extra_tag "eval_${CKPT%.pth}"
