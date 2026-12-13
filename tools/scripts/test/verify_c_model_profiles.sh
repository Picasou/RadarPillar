#!/usr/bin/env bash
# 完整模型包部署验证: 明确512默认/1024 host档, 两库同宏且独立build目录, 串行执行
# 用法: bash tools/scripts/test/verify_c_model_profiles.sh <512|1024> <golden目录> <onnx_pack目录> <任务目录>
set -euo pipefail
SD=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SD/../../.." && pwd)
cd "$ROOT"
LIMIT=${1:?需容量档512或1024}
GOLDEN=${2:?需只读golden目录}
CASES=${3:?需已验收onnx_pack目录}
WORK=${4:?需独立任务目录}
case "$LIMIT" in 512) SUFFIX=;; 1024) SUFFIX=_m1024;; *) printf '容量档只接受512或1024\n' >&2; exit 2;; esac
PY=/home/admin/anaconda3/bin/python
[ -x "$PY" ] || PY=$(command -v python3)
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
for ARCH in x86_64 aarch64; do
    make -C tracker/nn_com "ARCH=$ARCH" "ATTN_MAX_M=$LIMIT"
    make -C tracker/c "ARCH=$ARCH" "ATTN_MAX_M=$LIMIT"
    make -C tracker/c test "ARCH=$ARCH" "ATTN_MAX_M=$LIMIT" MODEL_DIR=./model/gt548_full
    RUN=()
    if [ "$ARCH" = aarch64 ]; then
        RUN=(qemu-aarch64-static -cpu cortex-a53 -L /home/admin/sdk_axu4ev/sysroots/cortexa72-cortexa53-xilinx-linux)
    fi
    BIN="tracker/c/build/$ARCH$SUFFIX"
    "${RUN[@]}" "$BIN/trk_postprocess_test" tracker/c/model/gt548_full
    "${RUN[@]}" "$BIN/trk_model_runtime_test" tracker/c/model/gt548_full
    "$PY" tools/scripts/test/verify_c_model_pack.py --runner "$BIN/trk_model_pack_test" \
      --pack tracker/c/model/gt548_full --sparse "$CASES/sparse_chain_pack" --arch "$ARCH" --workdir "$WORK"
done
"$PY" tools/scripts/test/verify_c_model_parity.py --golden "$GOLDEN" --cases "$CASES" \
  --workdir "$WORK/parity" --attn-max-m "$LIMIT" --arch x86_64,aarch64 --cores 1,2,3,4
printf '容量档%s验证完成；1024仅host兼容，512不保证302帧切入完整回放。\n' "$LIMIT"
