#!/usr/bin/env bash
# 动态目标加权 4-cat vel trunk 三模型冒烟: 单测 + 1-epoch 全量训练 + test.py eval 全链路。
# 模型: base(无加权) / wreg(方案1) / wreg_hm(方案1+2); 数据=MSRv2 全量(22374)。
# 产物在 .tmp/20261023_veltrunk/smoke/<tag>/; train 走 --skip_eval(生产流程即 test.py 单独 eval)。
# 用法: ./smoke_veltrunk.sh [仅跑指定 tag, 如 msrv2_pp64_ch2d_veltrunk]
set -euo pipefail
cd "$(dirname "$0")/../../.."   # 工程根
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python   # protobuf7 撞 tensorboardX 坑

SMOKE_DIR=".tmp/20261026_veltrunk_classless"
TAGS=(msrv2_pp64_ch2d_veltrunk msrv2_pp64_ch2d_veltrunk_wreg msrv2_pp64_ch2d_veltrunk_wreg_hm)
if [ -n "${1:-}" ]; then
  TAGS=("${@}")
fi

echo "===== [0/2] pytest 单测 ====="
PYTHONPATH=tools python -m pytest tests/rpin/test_veltrunk_head.py tests/msr/test_msr_center_eval.py -q

PASS=(); FAIL=()
for tag in "${TAGS[@]}"; do
  out="${SMOKE_DIR}/smoke/${tag}"
  rm -rf "${out}"                  # classless smoke 不复用旧 checkpoint
  ckpt="${out}/ckpt/checkpoint_epoch_1.pth"
  mkdir -p "${out}"
  echo ""
  echo "===== [smoke] ${tag}: train 1 epoch (全量 MSRv2, bs=8) ====="
  if PYTHONPATH=tools python tools/train.py \
      --cfg_file "experiments/MC_DATASET/YAML/${tag}.yaml" \
      --batch_size 8 --workers 2 --epochs 1 --fix_random_seed --skip_eval \
      --output_root "${out}" > "${out}/train_stdout.log" 2>&1; then
    :
  else
    echo "[FAIL] ${tag}: train.py 非零退出"
    tail -15 "${out}/train_stdout.log"
    FAIL+=("${tag}"); continue
  fi

  log=$(ls "${out}"/log_train_*.txt 2>/dev/null | head -1 || true)
  verdict=""
  [ -z "${log}" ] && verdict="无 log_train 文件; "
  grep -qiE "loss[:=] *(nan|inf)" "${out}/train_stdout.log" "${log}" 2>/dev/null && verdict="${verdict}loss NaN/Inf; "
  grep -q "Traceback" "${out}/train_stdout.log" && verdict="${verdict}train Traceback; "
  [ -f "${ckpt}" ] || verdict="${verdict}无 epoch1 ckpt; "

  if [ -n "${verdict}" ]; then
    echo "[FAIL] ${tag}: ${verdict}"
    tail -5 "${log:-${out}/train_stdout.log}"
    FAIL+=("${tag}"); continue
  fi

  echo "----- [smoke] ${tag}: loss 量级 (聚合 loss 首/尾 + tb 逐 key 末值) -----"
  tr '\r' '\n' < "${out}/train_stdout.log" | grep -oE "loss=[0-9.]+" | sed -n '1p;$p' | sed 's/^/    /' || true
  # tb 逐 key 末值: TFRecord 解帧 + tensorboardX pb2(base 无 tensorboard 包, 勿 pip 安装动 protobuf)
  for ev in "${out}"/tensorboard/events*; do
    [ -s "${ev}" ] || continue
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python python - "$ev" << 'PYEV' 2>/dev/null || true
import struct, sys
from tensorboardX.proto.event_pb2 import Event
out = {}
with open(sys.argv[1], 'rb') as f:
    while True:
        hdr = f.read(12)
        if len(hdr) < 12:
            break
        length, = struct.unpack('<Q', hdr[:8])
        payload = f.read(length)
        f.read(4)
        ev = Event()
        ev.ParseFromString(payload)
        for v in ev.summary.value:
            if v.HasField('simple_value'):
                out.setdefault(v.tag, []).append((ev.step, v.simple_value))
for k in ('0_hm_loss', '0_loc_loss', '0_vel_loss'):
    for tag, vals in out.items():
        if k in tag and vals:
            print('    %s: last=%.4f' % (tag, vals[-1][1]))
PYEV
  done

  echo "----- [smoke] ${tag}: test.py eval (predict/circle-NMS/eval 链路) -----"
  if PYTHONPATH=tools python tools/test.py \
      --cfg_file "experiments/MC_DATASET/YAML/${tag}.yaml" \
      --ckpt "${ckpt}" \
      --batch_size 8 --workers 2 \
      --output_root "${out}" --extra_tag "eval_smoke" \
      > "${out}/eval_stdout.log" 2>&1; then
    result_json=$(find "${out}/eval" -name results.json -print -quit)
    result_pkl=$(find "${out}/eval" -name result.pkl -print -quit)
    verdict=""
    [ -n "${result_json}" ] || verdict="缺少 results.json; "
    [ -n "${result_pkl}" ] || verdict="${verdict}缺少 result.pkl; "
    if [ -n "${result_json}" ]; then
      python - "${result_json}" <<'PYJSON' || verdict="${verdict}classless protocol 校验失败; "
import json, sys
r = json.load(open(sys.argv[1]))
assert r['protocol'] == 'msr_center_distance_v1'
assert r['class_agnostic'] is True and r['iou_used'] is False
PYJSON
    fi
    if [ -n "${verdict}" ]; then
      echo "[FAIL] ${tag}: ${verdict}"
      tail -15 "${out}/eval_stdout.log"
      FAIL+=("${tag}"); continue
    fi
    tail -4 "${out}/eval_stdout.log" | sed 's/^/    /'
    echo "[PASS] ${tag}"
    PASS+=("${tag}")
  else
    echo "[FAIL] ${tag}: test.py eval 非零退出"
    tail -15 "${out}/eval_stdout.log"
    FAIL+=("${tag}")
  fi
done

echo ""
echo "===== SMOKE SUMMARY: PASS ${#PASS[@]} / $(( ${#PASS[@]} + ${#FAIL[@]} )) ====="
[ ${#PASS[@]} -gt 0 ] && printf '  PASS: %s\n' "${PASS[*]}"
[ ${#FAIL[@]} -gt 0 ] && printf '  FAIL: %s\n' "${FAIL[*]}"
[ ${#FAIL[@]} -eq 0 ]
