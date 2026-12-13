#!/bin/bash
# 548_DATASETv3 gt548_normal infos pkl 生成 (item71 阶段 0)
# 公盘只读: pkl 直接写回数据根(与 INFO_PATH 解析一致); 数据文件本身不改
# 用法: bash tools/scripts/data/create_gt548_v3_infos.sh [--workers N]
# 产物: <DATA_PATH>/{msr_infos_training,msr_infos_testing,msr_infos_val,msr_infos_trainval}.pkl
set -uo pipefail
cd "$(dirname "$0")/../../.."   # 工程根

DATA_PATH=/mnt/d/DataSet/548/548_DATASETv3/dataset/gt548_normal
WORKERS=8
while [ $# -gt 0 ]; do
    case "$1" in
        --workers) WORKERS="$2"; shift 2 ;;
        *) echo "[create_gt548_v3] 未知参数 $1"; exit 2 ;;
    esac
done

[ -d "$DATA_PATH" ] || { echo "[create_gt548_v3] 数据目录不存在: $DATA_PATH"; exit 1; }

if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate base
fi
export PYTHONPATH="$(pwd):tools"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

echo "[create_gt548_v3] data=$DATA_PATH workers=$WORKERS"
python -u tools/scripts/data/create_gt548_infos.py \
    --data_path "$DATA_PATH" \
    --workers "$WORKERS"
