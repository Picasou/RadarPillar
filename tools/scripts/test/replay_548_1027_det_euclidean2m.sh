#!/usr/bin/env bash
# 548_1027 检测直出回灌 (RUN.mode=1): wreg_hm_548_1027 模型 + 普通(无权重)欧氏 2m circle NMS
# 与 replay_548_1027.sh (mode=2 跟踪链) 平行: 不走 tracker, 检测 Obj 直写副本 0200/0201 (id 恒 0)
# 模型 YAML: 由原 YAML 派生独立副本 (本任务目录), 仅改 head circle NMS 权重 X/Y=1/1
#   (dist = dx^2+dy^2 <= 4 即普通欧氏半径 2m), NMS_THRESH=4 / POST_MAXSIZE=40 保持不动
# 点云来源: rosbag (/ars548/detections 20Hz -> 100ms 网格重采样, 帧数与原生流一致)
# 用法: bash tools/scripts/test/replay_548_1027_det_euclidean2m.sh [--no-skip]
#   --no-skip  忽略 done 标记重跑 (重跑仅覆盖新副本 0200/0201, 源会话不动)
set -uo pipefail
cd /home/admin/projects/RadarPillar   # 工程根

MODEL=msrv2_pp64_ch2d_veltrunk_wreg_hm_548_1027
RUN=202610290018_rpillar_msrv2_pp64_ch2d_veltrunk_wreg_hm_548_1027_msrv2_pp64_ch2d_veltrunk_wreg_hm_548_1027
SRC=/mnt/d/DataSet/548/DataSet/548            # 源会话 (工程外绝对路径, 只读)
DST=/mnt/d/DataSet/548/DataSet/.test          # 独立副本根: <model>_det_euclidean2m/<session>
TAG=${MODEL}_det_euclidean2m
SESSIONS=(12026-10-23-12-40-48 12026-10-23-14-54-43 12026-10-23-17-01-05)

LOGDIR=.tmp/replay_det_euclidean2m            # 工程内: 独立模型 YAML/cfg/log/done 标记
CFGDIR=$LOGDIR/cfg; LOGS=$LOGDIR/logs; DONE=$LOGDIR/done
mkdir -p "$CFGDIR" "$LOGS" "$DONE"

BASE_YAML=experiments/MC_DATASET/YAML/$MODEL.yaml   # 原模型 YAML 只读不动
DET_YAML=$CFGDIR/$TAG.yaml                           # 独立模型 YAML (归档于本任务目录)
CKPT=output/train_log/msr/$RUN/best.pth

NO_SKIP=0
[ "${1:-}" = "--no-skip" ] && NO_SKIP=1

# ---- 预检: 源/ckpt/原 YAML 齐备; 目标根不得覆盖未知旧内容 ----
[ -f "$CKPT" ] || { echo "缺 ckpt: $CKPT"; exit 2; }
[ -f "$BASE_YAML" ] || { echo "缺 YAML: $BASE_YAML"; exit 2; }
grep -q "NMS_POST_MAXSIZE: 40" "$BASE_YAML" || { echo "原 YAML NMS_POST_MAXSIZE != 40"; exit 2; }
for s in "${SESSIONS[@]}"; do
  [ -d "$SRC/$s" ] || { echo "缺源会话: $SRC/$s"; exit 2; }
done
if [ -e "$DST/$TAG" ] && [ ! -d "$DST/$TAG" ]; then
  echo "目标存在且非目录: $DST/$TAG"; exit 2
fi
if [ -d "$DST/$TAG" ]; then
  bad=0
  for ch in "$DST/$TAG"/*; do
    [ -e "$ch" ] || continue
    case "$(basename "$ch")" in
      12026-10-23-12-40-48|12026-10-23-14-54-43|12026-10-23-17-01-05) ;;
      *) bad=1; echo "  未知内容: $ch" ;;
    esac
  done
  [ "$bad" -eq 0 ] || { echo "拒绝: $DST/$TAG 存在未知旧内容, 需人工核实"; exit 2; }
fi
echo "[precheck] ckpt/原YAML/3 源会话齐备, 目标根干净: $DST/$TAG"

# ---- 独立模型 YAML: 仅改 DENSE_HEAD.NMS_CONFIG 权重 1/1, 其余键逐字保留 ----
python3 - "$BASE_YAML" "$DET_YAML" <<'PY' || exit 2
import sys, yaml
from pathlib import Path
base, out = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(Path(base).read_text())
nms = cfg['MODEL']['DENSE_HEAD']['NMS_CONFIG']
assert nms['NMS_TYPE'] == 'circle', "NMS_TYPE 非 circle: %s" % nms['NMS_TYPE']
assert float(nms['NMS_THRESH']) == 4.0, "NMS_THRESH 非 4: %s" % nms['NMS_THRESH']
assert int(nms['NMS_POST_MAXSIZE']) == 40, "NMS_POST_MAXSIZE 非 40: %s" % nms['NMS_POST_MAXSIZE']
nms['NMS_WEIGHT_X'] = 1.0
nms['NMS_WEIGHT_Y'] = 1.0
Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
chk = yaml.safe_load(Path(out).read_text())['MODEL']['DENSE_HEAD']['NMS_CONFIG']
assert float(chk['NMS_WEIGHT_X']) == 1.0 and float(chk['NMS_WEIGHT_Y']) == 1.0
print('[yaml] %s: WEIGHT_X/Y=1/1, THRESH=%s, POST_MAXSIZE=%s (dist=dx^2+dy^2<=4 -> 欧氏半径 2m)'
      % (out, chk['NMS_THRESH'], chk['NMS_POST_MAXSIZE']))
PY

# ---- 配置真实加载校验: 走 pcdet cfg_from_yaml_file 同链路 merge, 断言 head NMS 生效值 ----
PYTHONPATH=. python3 - "$DET_YAML" > "$LOGS/config_check.log" 2>&1 <<'PY'
import sys
sys.path.insert(0, '.')
from pcdet.config import cfg as g, cfg_from_yaml_file
cfg_from_yaml_file(sys.argv[1], g)
nms = g.MODEL.DENSE_HEAD.NMS_CONFIG
assert float(nms.NMS_WEIGHT_X) == 1.0, 'NMS_WEIGHT_X=%s' % nms.NMS_WEIGHT_X
assert float(nms.NMS_WEIGHT_Y) == 1.0, 'NMS_WEIGHT_Y=%s' % nms.NMS_WEIGHT_Y
assert float(nms.NMS_THRESH) == 4.0, 'NMS_THRESH=%s' % nms.NMS_THRESH
assert int(nms.NMS_POST_MAXSIZE) == 40, 'NMS_POST_MAXSIZE=%s' % nms.NMS_POST_MAXSIZE
assert list(g.CLASS_NAMES) == ['Object']
print('[cfg-check] pcdet 实际加载: wx=%s wy=%s thresh=%s post=%s -> 欧氏半径 %.1fm'
      % (nms.NMS_WEIGHT_X, nms.NMS_WEIGHT_Y, nms.NMS_THRESH, nms.NMS_POST_MAXSIZE,
         float(nms.NMS_THRESH) ** 0.5))
PY
rc_cfg=$?
if [ $rc_cfg -ne 0 ]; then
  echo "配置加载校验失败, 见 $LOGS/config_check.log"; cat "$LOGS/config_check.log"; exit 2
fi
cat "$LOGS/config_check.log"

expected=${#SESSIONS[@]}
fail=0; total=0
for s in "${SESSIONS[@]}"; do
  total=$((total+1))
  T="$DST/$TAG/$s"
  echo "[$(date +%H:%M:%S)] == [$total/$expected] $TAG/$s"

  # ---- 副本就绪: 已有合法副本复用; 非空未知内容拒绝; 空壳重建 ----
  if [ -d "$T" ]; then
    if [ -d "$T/radar.default" ] && [ -d "$T/gt.default" ] && [ -d "$T/ros2bag" ]; then
      echo "  副本已存在, 复用: $T"
    elif [ -z "$(ls -A "$T" 2>/dev/null)" ]; then
      rmdir "$T"
    else
      echo "  拒绝: 目标非空且非会话副本结构, 需人工核实: $T"; fail=$((fail+1)); continue
    fi
  fi
  if [ ! -d "$T" ]; then
    mkdir -p "$DST/$TAG"
    echo "  复制 $SRC/$s -> $T ..."
    cp -a "$SRC/$s" "$T" || { echo "  复制失败"; fail=$((fail+1)); continue; }
  fi

  # ---- done 标记跳过 (断点续跑) ----
  if [ "$NO_SKIP" -eq 0 ] && [ -f "$DONE/${TAG}_${s}.ok" ]; then
    echo "  已验证通过 (done/${TAG}_${s}.ok), 跳过"; continue
  fi

  # ---- 生成 per-run cfg (mode=1 检测直出/保存/覆盖副本 0200/0201; rosbag 点云) ----
  cfg="$CFGDIR/checker_${TAG}_${s}.yaml"
  python3 - "$T" "$cfg" "$DET_YAML" "$CKPT" <<'PY' || { fail=$((fail+1)); continue; }
import sys, yaml
from pathlib import Path
sess, out, det_yaml, ckpt = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
cfg = yaml.safe_load(Path('tracker/checker_py/cfg_checker_py.yaml').read_text())
cfg['DATA']['paths'] = [sess]
cfg['DATA']['source'] = 'rosbag'
cfg['MODEL']['cfg'] = str(Path(det_yaml).resolve())
cfg['MODEL']['ckpt'] = str(Path(ckpt).resolve())
cfg['MODEL']['device'] = 'cuda'
cfg['RUN']['mode'] = 1; cfg['RUN']['save'] = 1; cfg['RUN']['overlap'] = 1
Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False))
mc = yaml.safe_load(Path(out).read_text())
assert mc['RUN']['mode'] == 1 and mc['RUN']['save'] == 1 and mc['RUN']['overlap'] == 1, mc['RUN']
assert mc['DATA']['source'] == 'rosbag' and mc['DATA']['paths'] == [sess], mc['DATA']
assert Path(mc['MODEL']['cfg']) == Path(det_yaml).resolve()
assert Path(mc['MODEL']['ckpt']).is_file()
print('[cfg] mode=1 save=1 overlap=1 source=rosbag | model=%s' % det_yaml)
PY

  # ---- 回灌运行 (mode=1, 不走 tracker) ----
  log="$LOGS/${TAG}_${s}.log"
  PYTHONPATH=.:tools/utils/visual_utils python3 -m tracker.checker_py.tracker --cfg "$cfg" > "$log" 2>&1
  rc_run=$?

  # ---- 内联结构校验 (mode=1 口径; verify_replay_548 为 tracker 模式 ID 1-500, 不适用) ----
  if [ $rc_run -eq 0 ]; then
    PYTHONPATH=. python3 - "$T" "$SRC/$s" >> "$log" 2>&1 <<'PY'
import hashlib, math, sys
from pathlib import Path
sys.path.insert(0, '.')
from tracker.checker_py.utils.rw_struct import struct_read, Raw_TrkHead, Raw_Trk

copy, src = Path(sys.argv[1]), Path(sys.argv[2])
print('== verify(mode=1 det) %s' % copy)
rad = copy / 'radar.default'
f0200, f0201 = rad / '0200.00000.bin', rad / '0201.00000.bin'
f2021, fgt = rad / '2021.00000.bin', copy / 'gt.default' / 'gt_radar_1200.00000.bin'
missing = [str(f) for f in (f0200, f0201, f2021, fgt) if not f.exists()]
if missing:
    print('  FAIL 缺文件: %s' % missing); sys.exit(1)

heads = struct_read(str(f0200), Raw_TrkHead)
recs = struct_read(str(f0201), Raw_Trk)
n_out, n_gt, n_vdd = len(heads), fgt.stat().st_size // 8, f2021.stat().st_size // 84
fails = []

# 1) 帧数与原生流一致 (GT/2021), 不得双倍
if n_out == n_gt == n_vdd and n_out > 0:
    print('  ok 帧数一致: 0200=GT=2021=%d' % n_out)
else:
    fails.append('帧数不一致: 0200=%d GT=%d 2021=%d (须三方相等且>0)' % (n_out, n_gt, n_vdd))

# 2) 帧号轴: rosbag 网格重采样序号连续 0..n-1
fc = [int(h.frame_cnt) for h in heads]
if fc == list(range(n_out)):
    print('  ok frame_cnt 连续 0..%d (grid 轴)' % (n_out - 1))
else:
    bad_fc = [(i, c) for i, c in enumerate(fc) if c != i][:5]
    fails.append('frame_cnt 非连续 0..%d: 首个坏点 %s' % (n_out - 1, bad_fc))

# 3) 记录数守恒: sum(trk_num) == 0201 记录数
n_sum = sum(int(h.trk_num) for h in heads)
if n_sum == len(recs):
    print('  ok 记录守恒: %d dets / %d 帧' % (n_sum, n_out))
else:
    fails.append('记录数不守恒: sum(trk_num)=%d != 0201 记录=%d' % (n_sum, len(recs)))

# 4) mode=1 检测直出: id 恒 0
ids_bad = sum(1 for r in recs if int(r.id) != 0)
if ids_bad == 0:
    print('  ok ID 全 0: %d 条记录 (mode=1 检测直出)' % len(recs))
else:
    fails.append('ID 非 0: %d 条 (mode=1 须全 0)' % ids_bad)

# 5) classless 真实字段: 无尺寸/朝向头 -> lwh/z 必 0, type 恒 1
viol = sum(1 for r in recs if any((int(r.width_m), int(r.length_m), int(r.height_m), int(r.z_m)))
           or int(r.type) != 1)
if viol == 0:
    tc = [int(r.type_confi) for r in recs]
    print('  ok classless 真实字段: lwh/z 全 0, type 恒 1, type_confi min=%d max=%d'
          % (min(tc, default=0), max(tc, default=0)))
else:
    fails.append('classless 伪称有效字段 (lwh/z/type) 违例 %d 条' % viol)

# 6) heading = atan2(vy,vx), 与量化后的 vx/vy 对拍 (速度/角度量化容差, 低速跳过)
h_err = 0
for r in recs:
    vx, vy = int(r.vx_mps), int(r.vy_mps)
    speed = math.hypot(vx, vy)
    if speed <= 1:
        continue
    expected = math.degrees(math.atan2(vy, vx))
    actual = int(r.heading_deg) / 100.0
    err = abs((actual - expected + 180) % 360 - 180)
    if err > math.degrees(math.asin(min(1.0, math.sqrt(0.5) / speed))) + 0.011:
        h_err += 1
n_low = sum(1 for r in recs if math.hypot(int(r.vx_mps), int(r.vy_mps)) <= 1)
if h_err == 0:
    print('  ok heading: atan2(vy,vx) 含量化容差 (%d 条低速<=0.01m/s 跳过)' % n_low)
else:
    fails.append('heading != atan2(vy,vx): %d 条超容差' % h_err)

# 7) 帧目标数 <= 40 (mode=1 直出=NMS_POST_MAXSIZE 硬上限, 越界即失败)
mx = max((int(h.trk_num) for h in heads), default=0)
over = sum(1 for h in heads if int(h.trk_num) > 40)
if over == 0:
    print('  ok 帧目标数 <=40: max=%d' % mx)
else:
    fails.append('帧目标数超 40: %d 帧 (max=%d, NMS 硬上限)' % (over, mx))

# 8) 输入流完整性: GT/2021 须与源会话 sha256 一致 (回灌只允许动副本 0200/0201)
integ_ok = True
for rel in ('gt.default/gt_radar_1200.00000.bin',
            'gt.default/gt_radar_1201.00000.bin',
            'radar.default/2021.00000.bin'):
    a, b = copy / rel, src / rel
    if not (a.exists() and b.exists()) or \
       hashlib.sha256(a.read_bytes()).hexdigest() != hashlib.sha256(b.read_bytes()).hexdigest():
        integ_ok = False
        fails.append('输入流被改动/缺文件: %s 与源不一致' % rel)
if integ_ok:
    print('  ok 输入流完整性: GT/2021 与源会话 sha256 一致')

for m in fails:
    print('  FAIL ' + m)
if fails:
    print('== RESULT FAIL'); sys.exit(1)
print('== RESULT PASS')
PY
    rc_vfy=$?
  else
    rc_vfy=1
  fi

  if [ $rc_run -eq 0 ] && [ $rc_vfy -eq 0 ]; then
    touch "$DONE/${TAG}_${s}.ok"; echo "  PASS -> $log"
  else
    echo "  FAIL (run=$rc_run verify=$rc_vfy), 见 $log"; fail=$((fail+1))
  fi
done

echo "================ 汇总: $((expected-fail))/$expected 通过, 失败 $fail ==============="
[ "$fail" -eq 0 ] || exit 1
