#!/bin/bash
# gt548 normal 变体 infos pkl 生成 (gt_sampling 已禁用 → 跳过 gt_database, 只产 4 个 pkl)
# 用法: bash tools/scripts/data/create_msr_data_gt548.sh [--workers N]
# 产物: <DATA_PATH>/{msr_infos_training,msr_infos_testing,msr_infos_val,msr_infos_trainval}.pkl
set -uo pipefail
cd "$(dirname "$0")/../../.."   # 工程根

CFG=tools/cfgs/dataset/msrv2_gt548_normal/msrv2_dataset.yaml
DATA_PATH=/mnt/d/DataSet/548/DataSet/train_548_dataset/gt548_normal
WORKERS=8
while [ $# -gt 0 ]; do
    case "$1" in
        --workers) WORKERS="$2"; shift 2 ;;
        *) echo "[create_gt548] 未知参数 $1"; exit 2 ;;
    esac
done

[ -d "$DATA_PATH" ] || { echo "[create_gt548] 数据目录不存在: $DATA_PATH"; exit 1; }

if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate base
fi
export PYTHONPATH=tools
# protobuf7 撞 tensorboardX (pcdet.config 链路会 import), 同训练脚本口径
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

echo "[create_gt548] cfg=$CFG"
echo "[create_gt548] data=$DATA_PATH workers=$WORKERS"

python -u tools/scripts/data/create_msr_data.py \
    --cfg_file "$CFG" \
    --data_path "$DATA_PATH" \
    --workers "$WORKERS" \
    --skip_gt_database
