#!/usr/bin/env bash
# ============================================================================
# NMS1.5 + 运动一致双方向merge回灌: wreg_hm_548_1027 × 3 序列 (协议复刻, 单模型专用)
# ----------------------------------------------------------------------------
# 与旧批量脚本 (replay_548_1027.sh) 的区别/红线:
#   - 禁止调用旧脚本 (其会重设 MATCH.gap_type=1); 本脚本逐字节复用原 checker cfg,
#     gap 协议固化 前2序列 gap_type=1(euc) + 末序列 gap_type=2(mah), 预检强校验
#   - 一切产物落 目标根 backup_velocity_ellipse_<时戳>/ (生成cfg/执行日志/快照/
#     manifest/STATUS), 不写 .tmp/replay_task 任何旧证据, 不覆盖已有 backup
#   - 运行前备份: 各会话 0200/0201/frame_log_mode2.log + 原模型YAML(主agent快照
#     .tmp/velocity_ellipse_nms_original.yaml) + 新模型YAML + 原checker cfg + 原运行
#     记录; manifest SHA256; 会话不可动文件全量 hash 快照(含 ros2bag 大文件)
#   - 运行后校验: 输入hash不变 / frame_log 头与原版逐项一致(source/frame/filter/
#     match thresh/manager 可核对项) / det<=40 且数值有限; 任一失败立即停止,
#     保留备份, 不自动删数据
# 用法:
#   bash tools/scripts/test/replay_548_nms15_merge.sh [--prepare-only]
#     --prepare-only  仅预检+备份+生成cfg+快照+manifest, 不回灌
# ============================================================================
set -uo pipefail

# ---- 工程根: 按脚本路径定位 (不依赖调用方 cwd) ----
SD=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || exit 1
ROOT=$(cd "$SD/../../.." && pwd) || exit 1
cd "$ROOT" || exit 1

PY=/home/admin/anaconda3/bin/python
MODEL=msrv2_pp64_ch2d_veltrunk_wreg_hm_548_1027
RUNID=202610290018_rpillar_${MODEL}_${MODEL}
CKPT="$ROOT/output/train_log/msr/$RUNID/best.pth"
LIVE_YAML="$ROOT/experiments/MC_DATASET/YAML/$MODEL.yaml"       # 新YAML (velocity_ellipse, 主agent已改)
ORIG_YAML="/mnt/d/DataSet/548/DataSet/.test/msrv2_pp64_ch2d_veltrunk_wreg_hm_548_1027/backup_nms15_merge_20261103_164303/source/experiments/MC_DATASET/YAML/$MODEL.yaml"       # 原YAML快照 (主agent创建, circle NMS)
SRC_ROOT=/mnt/d/DataSet/548/DataSet/548                          # 工程外: 源会话 (verify --src)
TARGET_ROOT=/mnt/d/DataSet/548/DataSet/.test/$MODEL              # 工程外: 回灌副本根 (备份亦落此)
SESSIONS=(12026-10-23-12-40-48 12026-10-23-14-54-43 12026-10-23-17-01-05)
GAPS=(1 1 2)                                                     # 协议: 前2 gap1(euc) 末 gap2(mah)
OLD_CFG_DIR=.tmp/replay_task/cfg                                 # 原 checker cfg (只读)
OLD_LOG_DIR=.tmp/replay_task/logs                                # 原运行记录 Nov2 批 (只读)
OLD_LOG_TOP=.tmp/replay_task                                     # 原运行记录 Oct30 批 (只读)
MUT=(radar.default/0200.00000.bin radar.default/0201.00000.bin radar.default/frame_log_mode2.log)  # 回灌会覆写的3件

PREPARE_ONLY=0
usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[ $# -le 1 ] || usage
if [ $# -eq 1 ]; then [ "$1" = "--prepare-only" ] && PREPARE_ONLY=1 || usage; fi

BACKUP=""
die() { echo "[FATAL] $*" >&2; [ -n "$BACKUP" ] && echo "[FATAL] 备份保留于: $BACKUP (不删数据, 请人工核查)" >&2; exit 1; }

# ============================================================================
# 预检 (不写任何文件): 依赖/协议配置逐项核对, 失败即止
# ============================================================================
echo "[precheck] 工程根: $ROOT"
[ -x "$PY" ] || die "python 不存在: $PY"
[ -f "tracker/checker_py/tracker.py" ] || die "缺 tracker.checker_py.tracker 模块"
[ -f "tools/scripts/test/verify_replay_548.py" ] || die "缺 verify_replay_548.py"
[ -f "$CKPT" ] || die "缺 ckpt: $CKPT"
[ -f "$LIVE_YAML" ] || die "缺新YAML: $LIVE_YAML"
grep -q "NMS_POST_MAXSIZE: 40" "$LIVE_YAML" || die "新YAML NMS_POST_MAXSIZE != 40"
if [ ! -f "$ORIG_YAML" ]; then
  ORIG_YAML="$TARGET_ROOT/backup_velocity_ellipse_20261103_153413/model_yaml/original_$MODEL.yaml"
fi
[ -f "$ORIG_YAML" ] || die "缺原YAML快照: $ORIG_YAML"
grep -q "range(1, 501)" tracker/python/modules/manager.py || die "manager ID 池非 1-500"

# 每会话: 原 checker cfg 协议核对 + 原 frame_log 头交叉核对 + 原运行记录帧数
declare -a EXP_FRAMES=()
for i in "${!SESSIONS[@]}"; do
  s="${SESSIONS[$i]}"; t="$TARGET_ROOT/$s"
  cfg="$OLD_CFG_DIR/checker_${MODEL}_${s}.yaml"
  [ -f "$cfg" ] || die "缺原 checker cfg: $cfg"
  for d in radar.default gt.default ros2bag; do [ -d "$t/$d" ] || die "缺目录: $t/$d"; done
  for f in "${MUT[@]}"; do [ -s "$t/$f" ] || die "缺/空 原产物: $t/$f"; done
  [ -d "$SRC_ROOT/$s" ] || die "缺源会话: $SRC_ROOT/$s"
  log_new="$OLD_LOG_DIR/${MODEL}_${s}.log"; log_old="$OLD_LOG_TOP/${MODEL}_${s}.log"
  [ -f "$log_new" ] || [ -f "$log_old" ] || die "缺原运行记录: $log_new / $log_old"
  out=$("$PY" - "$cfg" "$t" "${GAPS[$i]}" "$LIVE_YAML" "$CKPT" "$log_new" "$log_old" <<'PY'
import re, sys, yaml
from pathlib import Path
cfg_p, t, gap, live_yaml, ckpt, log_new, log_old = sys.argv[1:8]
gap = int(gap)
c = yaml.safe_load(Path(cfg_p).read_text())
def chk(cond, msg):
    if not cond:
        print(f'[precheck][FAIL] {cfg_p}: {msg}')
        sys.exit(1)
chk(c['DATA']['source'] == 'rosbag', f"DATA.source={c['DATA']['source']} != rosbag")
chk(c['DATA']['paths'] == [t], f"DATA.paths={c['DATA']['paths']} != [{t}]")
chk(c['MODEL']['cfg'] == live_yaml, f"MODEL.cfg={c['MODEL']['cfg']}")
chk(c['MODEL']['ckpt'] == ckpt, f"MODEL.ckpt={c['MODEL']['ckpt']}")
chk(c['MODEL']['device'] == 'cuda' and c['MODEL']['score_thresh'] == 0.1, 'MODEL.device/score_thresh')
chk((c['RUN']['mode'], c['RUN']['save'], c['RUN']['overlap']) == (2, 1, 1), 'RUN.mode/save/overlap')
chk(c['FILTER']['type'] == 2, f"FILTER.type={c['FILTER']['type']} != 2(KF)")
chk(c['MATCH']['gap_type'] == gap, f"MATCH.gap_type={c['MATCH']['gap_type']} != 协议{gap}")
chk(c['MATCH']['gap_dim'] == 2 and c['MATCH']['thresh'] == 4.0, 'MATCH.gap_dim/thresh')
m = c['MANAGER']
chk((m['birth_heat'], m['death_heat'], m['merge_dist'], m['birth_min_range'], m['dt']) == (3, 3, 2.2, 2.0, 0.1), 'MANAGER 五项')
chk(c['LOG'] == dict(enable=1, level='full', dir=''), f"LOG={c['LOG']}")
# 原 frame_log 头 (标题+4条SEQ-CFG, 其中第5行 frames=): cfg ↔ 头逐项交叉核对
head = []
for ln in Path(t, 'radar.default/frame_log_mode2.log').read_text(errors='replace').splitlines()[:8]:
    if ln.startswith('====') or ln.startswith('[SEQ-CFG]'):
        head.append(ln)
    if len(head) == 5:
        break
chk(len(head) == 5, f'原 frame_log 头不完整({len(head)}行): {head}')
fname = {1: 'abf', 2: 'KF', 3: 'EKF', 4: 'IMM'}[c['FILTER']['type']]
gname = {1: 'euc', 2: 'mah'}[gap]
chk(head[2] == f'[SEQ-CFG] filter={fname}  match={gname}_xy thresh={c["MATCH"]["thresh"]}m  dt={m["dt"]}s',
    f'头filter/match行不符: {head[2]}')
chk(head[3] == f'[SEQ-CFG] birth_heat={m["birth_heat"]}  death_heat={m["death_heat"]}  merge_dist={m["merge_dist"]}m'
               f'  birth_min_range={m["birth_min_range"]}m  score_thresh={c["MODEL"]["score_thresh"]}',
    f'头manager行不符: {head[3]}')
mf = re.search(r'frames=(\d+)', head[4])
chk(mf is not None, f'头缺 frames=: {head[4]}')
frames = int(mf.group(1))
chk(frames > 0, '头 frames<=0')
# 原运行记录 [tracker] 帧数 与 头一致 (logs/ 批优先, 缺则 Oct30 批)
tl = None
for lg in (log_new, log_old):
    if lg and Path(lg).exists():
        mm = re.search(r'\[tracker\] (\d+) frames', Path(lg).read_text(errors='replace'))
        if mm:
            tl = int(mm.group(1))
            break
chk(tl == frames, f'原运行记录帧数 {tl} != 头 frames={frames}')
print(f'OK frames={frames}')
PY
  ) || die "协议核对失败: $s"
  EXP_FRAMES+=("${out#*frames=}")
  echo "[precheck] $s gap=${GAPS[$i]} source=rosbag frames=${EXP_FRAMES[$i]} 头/记录一致"
done
echo "[precheck] 通过: 依赖齐备, 原 cfg 协议 1/1/2 与原 log 头逐项核对一致"
"$PY" - "$LIVE_YAML" <<'CHECK'
import sys, yaml
from pathlib import Path
from tracker.checker_py.schemas import CfgManager
n=yaml.safe_load(Path(sys.argv[1]).read_text())['MODEL']['DENSE_HEAD']['NMS_CONFIG']
assert n['NMS_TYPE']=='velocity_ellipse' and n['NMS_ELLIPSE_THRESH']==1.5
m=CfgManager(birth_heat=3, death_heat=3, dt=0.1, history_horizon=10, adapter={})
assert m.merge_heading_tol_deg==45.0 and m.merge_speed_tol_mps==2.0
print('[precheck] NMS1.5 / merge方向45度、速度差2m/s; 原death_heat=3和merge_dist=2.2不变')
CHECK
[ $? -eq 0 ] || die "本轮参数校验失败"


# ============================================================================
# 备份 (目标根独立带时戳 backup 目录, 不覆盖已有)
# ============================================================================
TS=$(date +%Y%m%d_%H%M%S)
BACKUP="$TARGET_ROOT/backup_nms15_merge_run_$TS"
[ -e "$BACKUP" ] && die "backup 目录已存在, 拒绝覆盖: $BACKUP"
mkdir -p "$BACKUP/sessions" "$BACKUP/model_yaml" "$BACKUP/orig_checker_cfg" \
         "$BACKUP/orig_run_records" "$BACKUP/cfg_run" "$BACKUP/run_logs" "$BACKUP/snapshots" \
  || die "建 backup 失败: $BACKUP"
exec > >(tee -a "$BACKUP/script_console.log") 2>&1   # 控制台全量留档 backup
echo "[backup] $BACKUP"
cp -a "/mnt/d/DataSet/548/DataSet/.test/msrv2_pp64_ch2d_veltrunk_wreg_hm_548_1027/backup_nms15_merge_20261103_164303/source" "$BACKUP/baseline_source" || die "原源码归档失败"
mkdir -p "$BACKUP/new_source"
cp -a tracker/checker_py "$BACKUP/new_source/" || die "新源码归档失败"
cp -a tracker/python "$BACKUP/new_source/" || die "新源码归档失败"   # checker_py 现为 shim, 唯一实现在 tracker/python
GIT_REV=$(git -C "$ROOT" describe --always --dirty 2>/dev/null || echo unknown)
cp "$0" "$BACKUP/invoked_script.sh" || die "脚本自留档失败"

for i in "${!SESSIONS[@]}"; do
  s="${SESSIONS[$i]}"; t="$TARGET_ROOT/$s"
  d="$BACKUP/sessions/$s"; mkdir -p "$d/radar.default"
  for f in "${MUT[@]}"; do cp -p "$t/$f" "$d/$f" || die "备份失败: $t/$f"; done
  # 生成 cfg = 原 checker cfg 逐字节复用 (保证配置完全不变, 绝不经旧脚本重生成)
  cp -p "$OLD_CFG_DIR/checker_${MODEL}_${s}.yaml" "$BACKUP/cfg_run/" || die "cfg 复制失败: $s"
  cmp -s "$OLD_CFG_DIR/checker_${MODEL}_${s}.yaml" "$BACKUP/cfg_run/checker_${MODEL}_${s}.yaml" \
    || die "生成 cfg 与原 cfg 不一致: $s"
  cp -p "$OLD_CFG_DIR/checker_${MODEL}_${s}.yaml" "$BACKUP/orig_checker_cfg/" || die "原cfg备份失败"
  # 两批原运行记录同名, 加前缀区分: logs_=Nov2批(产出当前副本产物) / root_=Oct30批(写源会话的旧运行)
  if [ -f "$OLD_LOG_DIR/${MODEL}_${s}.log" ]; then
    cp -p "$OLD_LOG_DIR/${MODEL}_${s}.log" "$BACKUP/orig_run_records/logs_${MODEL}_${s}.log" || die "原运行记录备份失败: logs_ $s"
  fi
  if [ -f "$OLD_LOG_TOP/${MODEL}_${s}.log" ]; then
    cp -p "$OLD_LOG_TOP/${MODEL}_${s}.log" "$BACKUP/orig_run_records/root_${MODEL}_${s}.log" || die "原运行记录备份失败: root_ $s"
  fi
done
cp -p "$ORIG_YAML" "$BACKUP/model_yaml/original_$MODEL.yaml" || die "原YAML备份失败"
cp -p "$LIVE_YAML" "$BACKUP/model_yaml/new_$MODEL.yaml"       || die "新YAML备份失败"

# 快照: 会话内除 3 件可覆写产物外全部文件 hash (含 ros2bag 大文件, 全量) + 运行输入(YAML/ckpt)
snap_session() {
  local s=$1 out=$2
  ( cd "$TARGET_ROOT/$s" && find . -type f \
      ! -path "./${MUT[0]}" ! -path "./${MUT[1]}" ! -path "./${MUT[2]}" \
      -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum ) > "$out"
}
for s in "${SESSIONS[@]}"; do
  snap_session "$s" "$BACKUP/snapshots/$s.pre.sha256" || die "快照失败: $s"
  echo "[snapshot] $s pre: $(wc -l < "$BACKUP/snapshots/$s.pre.sha256") 文件"
done
( cd "$ROOT" && sha256sum "$LIVE_YAML" "$CKPT" "$ORIG_YAML" ) > "$BACKUP/snapshots/inputs.sha256" \
  || die "运行输入快照失败"
make_manifest() {
  ( cd "$BACKUP" && find . -type f ! -name MANIFEST.sha256 \
      ! -name script_console.log -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum ) > "$BACKUP/MANIFEST.sha256"
}
make_manifest || die "manifest 生成失败"
echo "[backup] 完成: 3 会话产物 + 原cfg/记录 + 双YAML + 快照, manifest=$(wc -l < "$BACKUP/MANIFEST.sha256") 条"

if [ "$PREPARE_ONLY" -eq 1 ]; then
  {
    echo "STATUS: PREPARE_ONLY OK"
    echo "backup: $BACKUP"
    echo "git: $GIT_REV"
    echo "sessions: ${SESSIONS[*]}"
    echo "gaps: ${GAPS[*]} (前2 gap1 末 gap2)"
    echo "frames: ${EXP_FRAMES[*]}"
  } > "$BACKUP/STATUS.txt"
  make_manifest
  echo "[done] --prepare-only 结束 (未回灌). 正式运行:"
  echo "       bash tools/scripts/test/replay_548_nms15_merge.sh   (将另建新时戳 backup)"
  sleep 1
  exit 0
fi

# ============================================================================
# 回灌运行 (逐序列: tracker → 结构校验 → 逐项后检), 任一失败立即停止
# ============================================================================
fail_stop() {
  echo "[FAIL-STOP] $*"
  echo "[FAIL-STOP] 备份保留: $BACKUP (不删数据)"
  { echo "STATUS: FAIL"; echo "reason: $*"; echo "backup: $BACKUP"; echo "git: $GIT_REV"; } > "$BACKUP/STATUS.txt"
  make_manifest
  sleep 1
  exit 1
}

declare -a NEW_TRKS=()
for i in "${!SESSIONS[@]}"; do
  s="${SESSIONS[$i]}"; t="$TARGET_ROOT/$s"; rlog="$BACKUP/run_logs/${MODEL}_${s}.log"
  echo "[run $((i+1))/3] $s gap=${GAPS[$i]} 期望帧数=${EXP_FRAMES[$i]}"
  PYTHONPATH=.:tools/utils/visual_utils "$PY" -m tracker.checker_py.tracker \
      --cfg "$BACKUP/cfg_run/checker_${MODEL}_${s}.yaml" > "$rlog" 2>&1 \
    || fail_stop "tracker 失败: $s (见 $rlog)"
  "$PY" tools/scripts/test/verify_replay_548.py --copy "$t" --src "$SRC_ROOT/$s" --axis grid >> "$rlog" 2>&1 \
    || fail_stop "verify_replay_548 失败: $s (见 $rlog)"

  # 后检: frame_log 头与原版逐行一致 / [tracker] 帧数=原 / det<=40 且有限 / 0200 结构
  chk_out=$("$PY" - "$t" "$BACKUP/sessions/$s/radar.default/frame_log_mode2.log" \
      "$rlog" "${EXP_FRAMES[$i]}" <<'PY'
import re, sys
from pathlib import Path
t, orig_fl, rlog, exp_frames = sys.argv[1:5]
exp_frames = int(exp_frames)
def header(p):
    h = []
    for ln in Path(p).read_text(errors='replace').splitlines()[:8]:
        if ln.startswith('====') or ln.startswith('[SEQ-CFG]'):
            h.append(ln)
        if len(h) == 5:
            break
    return h
hn = header(t + '/radar.default/frame_log_mode2.log')
ho = header(orig_fl)
assert len(hn) == 5 and len(ho) == 5, f'头行数异常 new={len(hn)} orig={len(ho)}'
assert hn == ho, f'frame_log 头与原版不一致:\n  new={hn}\n  orig={ho}'
frames = int(re.search(r'frames=(\d+)', hn[4]).group(1))
assert frames == exp_frames, f'头 frames={frames} != 原版 {exp_frames}'
rl = Path(rlog).read_text(errors='replace')
mm = re.search(r'\[tracker\] (\d+) frames, (\d+) trks', rl)
assert mm, '运行日志缺 [tracker] 汇总行'
assert int(mm.group(1)) == exp_frames, f'[tracker] 帧数 {mm.group(1)} != 原版 {exp_frames}'
trks = int(mm.group(2))
assert re.search(r'^== RESULT PASS$', rl, re.M), 'verify_replay_548 非 PASS'
text = Path(t + '/radar.default/frame_log_mode2.log').read_text(errors='replace')
dets = [int(n) for n in re.findall(r'^\[DET\] objs=(\d+)$', text, re.M)] or \
       [int(n) for n in re.findall(r'^\[DET\] *$\nobjs=\s*(\d+)$', text, re.M)]  # 新模板: [DET]与objs分两行
assert len(dets) == exp_frames, f'DET 行数 {len(dets)} != 帧数 {exp_frames}'
assert all(0 <= d <= 40 for d in dets), f'det 超 NMS40 上限: max={max(dets)}'
assert not re.search(r'(?<![A-Za-z])(nan|[iI]nf(?:inity)?)(?![A-Za-z])', text), 'frame_log 含非有限值(nan/inf)'
sz = Path(t + '/radar.default/0200.00000.bin').stat().st_size
assert sz % 8 == 0 and sz // 8 == exp_frames, f'0200 帧数 {sz // 8} != {exp_frames}'
print(f'OK trks={trks} det_max={max(dets)} frames={exp_frames}')
PY
  ) || fail_stop "后检失败: $s"
  NEW_TRKS+=("$(sed -n 's/.*trks=\([0-9]*\).*/\1/p' <<<"$chk_out")")
  echo "[run] $s PASS: header一致 [$chk_out]"
done

# ============================================================================
# 终检: 会话不可动文件 hash 不变 + 运行输入 (新YAML/ckpt) 不变
# ============================================================================
for s in "${SESSIONS[@]}"; do
  snap_session "$s" "$BACKUP/snapshots/$s.post.sha256" || fail_stop "终检快照失败: $s"
  if ! diff -q "$BACKUP/snapshots/$s.pre.sha256" "$BACKUP/snapshots/$s.post.sha256" >/dev/null; then
    diff "$BACKUP/snapshots/$s.pre.sha256" "$BACKUP/snapshots/$s.post.sha256" | head -20
    fail_stop "输入hash变化: $s 会话不可动文件被改动"
  fi
  echo "[final] $s 输入hash不变 ($(wc -l < "$BACKUP/snapshots/$s.post.sha256") 文件)"
done
( cd "$ROOT" && sha256sum "$LIVE_YAML" "$CKPT" "$ORIG_YAML" ) > "$BACKUP/snapshots/inputs.post.sha256"
diff -q "$BACKUP/snapshots/inputs.sha256" "$BACKUP/snapshots/inputs.post.sha256" >/dev/null \
  || fail_stop "运行输入被改动 (YAML/ckpt), 见 snapshots/inputs*.sha256"

SUMMARY=$(paste -d'/' <(printf '%s\n' "${SESSIONS[@]}") <(printf '%s\n' "${GAPS[@]}") \
  <(printf '%s\n' "${EXP_FRAMES[@]}") <(printf '%s\n' "${NEW_TRKS[@]}") | tr '\n' ' ')
{
  echo "STATUS: PASS"
  echo "backup: $BACKUP"
  echo "git: $GIT_REV"
  echo "model_yaml: original(ellipse1.0) + new(ellipse1.5)+dual_merge"
  echo "session/gap/frames/trks: $SUMMARY"
  echo "checks: header一致 + verify PASS + det<=40有限 + 输入hash不变"
} > "$BACKUP/STATUS.txt"
make_manifest
echo "================ 汇总: 3/3 序列通过 ================"
echo "  备份/记录: $BACKUP (STATUS.txt / MANIFEST.sha256)"
echo "  协议: 前2 gap1(euc) 末 gap2(mah), frame_log 头与原版逐项一致, det<=40 且有限, 输入hash不变"
sleep 1
