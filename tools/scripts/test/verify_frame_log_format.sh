#!/usr/bin/env bash
# ============================================================================
# frame_log 模板一致性验证: tracker/doc/frame_log_template.md (权威) ↔ frame_logger 输出
# ----------------------------------------------------------------------------
# 轻量 CPU 模拟对象 (无模型/GPU/点云), 覆盖:
#   - full 帧块与模板逐行一致 (模板占位符 .format 生成期望文本, 锁定行尾空格/分隔线/缩进)
#   - slim 行与模板一致; 空帧 (全 0 计数) 结构
#   - snap_matches 预测态快照不被 updater/manager 帧末改写污染 (MAT 三行明细)
#   - 事件区 (COAST/NEW/DROP/DEAD/MERGE) 单独标题行 + 下一行明细, 事件均显式传入
#     (NEW/DROP/DEAD 原因与位置来自决策现场记录; DEAD 含 merged-> 终止摘要 + 决策位置/断粮)
#   - 守恒校验 post=pre+new-dead (new=全部实际出生, dead=删除+合并终止)
#   - 多位 ID/超宽负值不截断; 同类记录列起点对齐; LOG.enable=0 不落盘
#   - pytest tracker/tests/test_manager_merge.py + 语法编译
# 产物仅 .tmp/frame_log_verify/, 成功即清理 (失败保留排查)
# 用法: bash tools/scripts/test/verify_frame_log_format.sh
# ============================================================================
set -uo pipefail

# ---- 工程根: 按脚本路径定位 (不依赖调用方 cwd) ----
SD=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || exit 1
ROOT=$(cd "$SD/../../.." && pwd) || exit 1
cd "$ROOT" || exit 1

PY=/home/admin/anaconda3/bin/python
[ -x "$PY" ] || PY=$(command -v python3) || { echo "[FATAL] 无可用 python"; exit 1; }

TMP=.tmp/frame_log_verify
rm -rf "$TMP" && mkdir -p "$TMP"

echo "[1/3] 模板一致性 (full/slim/空帧/快照污染/事件/列对齐/关闭日志)"
"$PY" - "$TMP" <<'PYEOF'
import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path('.').resolve()))
from tracker.checker_py.frame_logger import FrameLogger

TMP = Path(sys.argv[1])
CLS = ['Car', 'Pedestrian']

# ---------- 权威模板行提取 (占位符原样保留, .format 生成期望文本) ----------
tpl = Path('tracker/doc/frame_log_template.md').read_text(encoding='utf-8')

def code_lines(block):
    inside, out = False, []
    for l in block.splitlines():
        if l.strip() == '```text':
            inside = True
            continue
        if inside and l.strip() == '```':
            break
        if inside:
            out.append(l)
    return out

FT = code_lines(tpl.split('## full', 1)[1].split('## slim', 1)[0])
ST = code_lines(tpl.split('## slim', 1)[1])

def pick(pred, tag):
    ms = [l for l in FT if pred(l)]
    assert len(ms) == 1, f'模板行定位失败 {tag}: 命中 {len(ms)}'
    return ms[0]

EQS = [l for l in FT if set(l) == {'='}]
PLUSES = [l for l in FT if set(l) == {'+'}]
assert len(EQS) == 2 and len(set(EQS)) == 1 and len(EQS[0]) == 50, 'eq 分隔线须两条等长 50'
assert len(PLUSES) == 6 and len(set(PLUSES)) == 1 and len(PLUSES[0]) == 35, 'plus 分隔线须六条等长 35'
T_EQ, T_PLUS = EQS[0], PLUSES[0]
t_frame = pick(lambda l: 'FRAME {' in l, 'FRAME头')
assert t_frame == ' ' * 18 + 'FRAME {frame:06d} | {time:9.2f}s ', 'FRAME 头前导/行尾空格与模板不符'
t_pre_h = pick(lambda l: l.strip() == '[PRE]', '[PRE]标题')
t_det_h = pick(lambda l: l.strip() == '[DET]', '[DET]标题')
t_mat_h = pick(lambda l: l.strip() == '[MAT]', '[MAT]标题')
assert (t_pre_h, t_det_h, t_mat_h) == ('[PRE]', '[DET] ', '[MAT] '), '小节标题行尾空格与模板不符'
t_pre_cnt = pick(lambda l: l.startswith('trks={pre_count'), 'PRE计数')
t_det_cnt = pick(lambda l: l.startswith('objs={det_count'), 'DET计数')
t_mat_cnt = pick(lambda l: l.startswith('matched={matched_count'), 'MAT计数')
t_pre_row = pick(lambda l: l.startswith('  trk#{id:3d} age=') and 'type=' in l, 'PRE行')
obj_tpls = [l for l in FT if l.startswith('  obj#{id:3d} score=')]
assert len(obj_tpls) == 2 and obj_tpls[0] == obj_tpls[1], 'obj 行模板须两条一致 (DET 与 MAT obj 共格式)'
t_obj_row = obj_tpls[0]
t_mat_pair = pick(lambda l: '<->' in l, 'MAT对行')
t_mat_trk = pick(lambda l: l.startswith('  trk#{id:3d} age=') and 'type=' not in l, 'MAT trk明细')
t_coast = pick(lambda l: l.strip() == '(COAST)', '(COAST)标题')
t_new = pick(lambda l: l.strip() == '(NEW)', '(NEW)标题')
t_drop = pick(lambda l: l.strip() == '(DROP)', '(DROP)标题')
t_dead = pick(lambda l: l.strip() == '(DEAD)', '(DEAD)标题')
t_merge = pick(lambda l: l.strip() == '(MERGE)', '(MERGE)标题')
assert all(t == f'({n}) ' for t, n in [(t_coast, 'COAST'), (t_new, 'NEW'),
                                        (t_drop, 'DROP'), (t_dead, 'DEAD'), (t_merge, 'MERGE')]), \
    '事件标题须为 "(XXX) " 单独一行 (含行尾空格)'
t_coast_row = pick(lambda l: l.startswith('trk#{id:3d} pos='), 'COAST明细')
t_new_row = pick(lambda l: l.startswith('obj#{obj_id:3d} ->'), 'NEW明细')
t_drop_row = pick(lambda l: '未建轨' in l, 'DROP明细')
t_dead_row = pick(lambda l: l.startswith('trk#{id:3d} ('), 'DEAD明细')
t_merge_row = pick(lambda l: l.startswith('trk#{young_id:3d} ->'), 'MERGE明细')
t_out_h = pick(lambda l: l.startswith('[OUT]'), 'OUT标题')
t_out_row = pick(lambda l: l.startswith('  trk#{id:3d} pos='), 'OUT行')
t_slim = ST[0]

# ---------- 轻量模拟对象 (属性名对齐 Trk/Det 真实 schema) ----------
class TTrk:
    def __init__(self, **kw):
        base = dict(id=0, lifetime_s=0.0, x_m=0.0, y_m=0.0, z_m=0.0, vx_mps=0.0, vy_mps=0.0,
                    heading_deg=0.0, length_m=0.0, width_m=0.0, height_m=0.0, type=1,
                    type_confi=0, obstacle_prob=0, measurement_status=0, existence_prob=0)
        base.update(kw)
        self.__dict__.update(base)

class TObj:
    def __init__(self, **kw):
        base = dict(x=0.0, y=0.0, z=0.0, vx=0.0, vy=0.0, doppler=0.0, heading=0.0,
                    length=0.0, width=0.0, height=0.0, type=1, score=0.0)
        base.update(kw)
        self.__dict__.update(base)

def make_flog(level='full', enable=1, logdir=None):
    cfg = SimpleNamespace(
        RUN=SimpleNamespace(mode=2),
        LOG=SimpleNamespace(enable=enable, level=level, dir=str(logdir) if logdir else ''),
        MANAGER=SimpleNamespace(dt=0.1, adapter={'type_markov': {'class_names': CLS}},
                                birth_heat=3, death_heat=3, merge_dist=2.2, birth_min_range=2.0),
        MODEL=SimpleNamespace(cfg='m.yaml', ckpt='/m/resbag/best.pth', score_thresh=0.2),
        FILTER=SimpleNamespace(type=2),
        MATCH=SimpleNamespace(gap_type=2, gap_dim=2, thresh=3.0))
    mgr = SimpleNamespace(death_heat=3, birth_min_range=2.0, merge_dist=2.2,
                          bound=None, last_merges=[])
    return FrameLogger(cfg, mgr, relpath='radar.default')

def read_log(dir_):
    logs = sorted(Path(dir_).glob('*_run/*.log'))
    assert logs, '序列日志未落盘'
    return logs[-1].read_text(encoding='utf-8')

def frame_block(text):
    lines = text.splitlines()
    i = lines.index(T_EQ)          # 第一个 50 '=' 帧头分隔线 (序列头为 16 '=')
    return lines[:i], lines[i:]

# ---------- 场景: golden full (5 trk / 3 obj / 1匹配 / 1新建 / 1滑行 / 1删除+2合并终止 / 1掉点) ----------
fl = make_flog(logdir=TMP / 'golden')
fl.begin_seq('golden_seq', 7)

A = TTrk(id=7, lifetime_s=8.40, x_m=10.0, y_m=20.0, vx_mps=1.0, vy_mps=0.0, heading_deg=5.0,
         length_m=4.0, width_m=2.0, height_m=1.5, type=1, type_confi=80,
         obstacle_prob=0, measurement_status=0, existence_prob=90)
B = TTrk(id=123, lifetime_s=0.04, x_m=200.0, y_m=-45.6, vx_mps=12.34, vy_mps=-5.67,
         heading_deg=359.9, length_m=12.0, width_m=2.6, height_m=3.4, type=2, type_confi=100,
         obstacle_prob=0, measurement_status=1, existence_prob=55)
C = TTrk(id=45, lifetime_s=0.30, x_m=1.0, y_m=1.0, heading_deg=0.0, length_m=1.0, width_m=1.0,
         height_m=1.0, type=1, type_confi=60, obstacle_prob=0, measurement_status=2, existence_prob=20)
M1 = TTrk(id=2, lifetime_s=2.00, x_m=0.5, y_m=0.2, vx_mps=4.0, vy_mps=0.0, heading_deg=0.0,
          length_m=4.0, width_m=2.0, height_m=1.5, type=1, type_confi=70,
          obstacle_prob=0, measurement_status=1, existence_prob=50)
M2 = TTrk(id=40, lifetime_s=1.00, x_m=-0.4, y_m=-0.1, vx_mps=3.0, vy_mps=0.0, heading_deg=0.0,
          length_m=4.0, width_m=2.0, height_m=1.5, type=1, type_confi=65,
          obstacle_prob=0, measurement_status=0, existence_prob=45)
objs = [TObj(x=5.5, y=-5.5, vx=1.0, vy=-1.0, length=4.5, width=1.9, height=1.4,
             type=1, score=0.85, heading=-90.0),
        TObj(x=30.25, y=8.75, z=0.5, length=4.0, width=2.0, height=1.5, type=1, score=0.91),
        TObj(x=1.0, y=0.0, length=1.0, width=1.0, height=1.0, type=1, score=0.30)]

pre_snaps = fl.snap_pre([A, B, C, M1, M2])               # 快照①: predict 前
# --- 模拟 predict (A 进入预测态) ---
A.lifetime_s, A.x_m, A.y_m, A.vx_mps, A.vy_mps = 8.50, -12.34, 56.78, -3.5, 2.25
A.heading_deg, A.length_m, A.width_m, A.height_m = -15.5, 4.32, 1.83, 1.52
matches = SimpleNamespace(matched=[(A, objs[0])], unmatched_objs=[objs[1], objs[2]],
                          unmatched_trks=[B, C])
pairs = fl.snap_matches(matches, objs)                   # 快照②: trk=预测态
gap = pairs[0][2]
assert abs(gap - math.hypot(-12.34 - 5.5, 56.78 + 5.5)) < 1e-9, 'gap 应取预测态位置'
# --- 模拟 update+manager (A 改写 / B 滑行+1 / C 断粮删除 / M1,M2 合并终止 / D 新建自 objs[1]) ---
A.lifetime_s, A.x_m, A.y_m = 99.9, 99.99, -88.88
A.vx_mps, A.vy_mps, A.heading_deg = 12.0, -6.0, 45.0
A.length_m, A.width_m, A.height_m = 9.9, 9.9, 9.9
A.obstacle_prob, A.type_confi, A.existence_prob = 1, 95, 77
B.measurement_status = 2                                 # 模拟 updater 滑行 +1 (帧末真实值)
D = TTrk(id=500, x_m=30.25, y_m=8.75, z_m=0.5, type=1)
EV = {'births': [{'trk_id': 500, 'obj': objs[1]}],
      'drops': [{'obj': objs[2], 'reason': 'near_ego<birth_min_range'}],
      'deletes': [{'trk_id': 45, 'reason': 'meas_streak=3 >= death_heat=3',
                   'x': C.x_m, 'y': C.y_m, 'streak': 3}],
      'merges': [dict(surv_id=1, young_id=2, basis='dual', d_old=2.7077, d_young=1.7998,
                      used=1.7998, ang_diff_deg=45.0, spd_diff_mps=0.0,
                      young_x=0.5, young_y=0.2, young_streak=1),
                 dict(surv_id=3, young_id=40, basis='euclidean', d_old=1.2, d_young=None,
                      used=1.2, ang_diff_deg=None, spd_diff_mps=None,
                      young_x=-0.4, young_y=-0.1, young_streak=0)]}
fl.log_frame(12, pre_snaps, objs, pairs, matches.unmatched_trks, [A, B, D], events=EV)
fl.end_seq()

text = read_log(TMP / 'golden')
head, body = frame_block(text)
# 序列头 (begin_seq 未改): 标题 + 4 行 [SEQ-CFG] + 空行
assert head[0].startswith('================ SEQ golden_seq ') and head[0].endswith(' ================'), head[0]
assert head[1] == '[SEQ-CFG] model=m  ckpt=/m/resbag/best.pth', head[1]
assert head[2] == '[SEQ-CFG] filter=KF  match=mah_xy thresh=3.0m  dt=0.1s', head[2]
assert head[3] == '[SEQ-CFG] birth_heat=3  death_heat=3  merge_dist=2.2m  birth_min_range=2.0m  score_thresh=0.2', head[3]
assert head[4] == '[SEQ-CFG] frames=7' and head[5] == '', '序列头结构'

exp = [T_EQ, t_frame.format(frame=12, time=1.2), T_EQ]
exp += [T_PLUS, t_pre_h, t_pre_cnt.format(pre_count=5), T_PLUS]
exp += [t_pre_row.format(id=7, age=8.40, x=10.0, y=20.0, vx=1.0, vy=0.0, heading=5.0,
                         length=4.0, width=2.0, height=1.5, type='Car', type_conf=80,
                         streak=0, exist_prob=90),
        t_pre_row.format(id=123, age=0.04, x=200.0, y=-45.6, vx=12.34, vy=-5.67, heading=359.9,
                         length=12.0, width=2.6, height=3.4, type='Pedestrian', type_conf=100,
                         streak=1, exist_prob=55),
        t_pre_row.format(id=45, age=0.30, x=1.0, y=1.0, vx=0.0, vy=0.0, heading=0.0,
                         length=1.0, width=1.0, height=1.0, type='Car', type_conf=60,
                         streak=2, exist_prob=20),
        t_pre_row.format(id=2, age=2.00, x=0.5, y=0.2, vx=4.0, vy=0.0, heading=0.0,
                         length=4.0, width=2.0, height=1.5, type='Car', type_conf=70,
                         streak=1, exist_prob=50),
        t_pre_row.format(id=40, age=1.00, x=-0.4, y=-0.1, vx=3.0, vy=0.0, heading=0.0,
                         length=4.0, width=2.0, height=1.5, type='Car', type_conf=65,
                         streak=0, exist_prob=45),
        '']
exp += [T_PLUS, t_det_h, t_det_cnt.format(det_count=3), T_PLUS]
exp += [t_obj_row.format(id=i, score=o.score, x=o.x, y=o.y, vx=o.vx, vy=o.vy, length=o.length,
                         width=o.width, height=o.height, type='Car', heading=o.heading)
        for i, o in enumerate(objs)] + ['']
exp += [T_PLUS, t_mat_h, t_mat_cnt.format(matched_count=1, new_count=1, coast_count=1, dead_count=3), T_PLUS]
exp += [t_mat_pair.format(trk_id=7, obj_id=0, gap=gap),
        t_mat_trk.format(id=7, age=8.50, x=-12.34, y=56.78, vx=-3.5, vy=2.25, heading=-15.5,
                         length=4.32, width=1.83, height=1.52),
        t_obj_row.format(id=0, score=0.85, x=5.5, y=-5.5, vx=1.0, vy=-1.0, length=4.5,
                         width=1.9, height=1.4, type='Car', heading=-90.0),
        '']
exp += [t_coast, t_coast_row.format(id=123, x=200.0, y=-45.6, vx=12.34, vy=-5.67,
                                    type='Pedestrian', obst=0, streak=2, death_heat=3, merge_note='')]
exp += [t_new, t_new_row.format(obj_id=1, trk_id=500)]
exp += [t_drop, t_drop_row.format(obj_id=2, reason='near_ego<birth_min_range')]
exp += [t_dead, t_dead_row.format(id=2, reason='merged->trk#1', x=0.5, y=0.2, streak=1),
        t_dead, t_dead_row.format(id=40, reason='merged->trk#3', x=-0.4, y=-0.1, streak=0),
        t_dead, t_dead_row.format(id=45, reason='meas_streak=3 >= death_heat=3', x=1.0, y=1.0, streak=3)]
exp += [t_merge, t_merge_row.format(young_id=2, survivor_id=1, basis='dual', used=1.7998,
                                    merge_thresh=2.2, d_old=2.7077, d_young='1.80',
                                    angle='45.0°', speed_diff='0.0m/s'),
        t_merge, t_merge_row.format(young_id=40, survivor_id=3, basis='euclidean', used=1.2,
                                    merge_thresh=2.2, d_old=1.2, d_young='-', angle='-', speed_diff='-')]
exp += ['']
exp += [t_out_h.format(out_count=1),
        t_out_row.format(id=7, x=99.99, y=-88.88, vx=12.0, vy=-6.0, heading=45.0, type='Car',
                         type_conf=95, obst=1, exist_prob=77),
        '']
if body != exp:
    import difflib
    print('[FAIL] full 帧块与模板不一致 (diff 实际 vs 期望):')
    for d in difflib.unified_diff(exp, body, 'expected(template)', 'actual(logger)', lineterm=''):
        print(repr(d))
    sys.exit(1)
print('  [ok] full 帧块与模板逐行一致 (含行尾空格/三行 MAT/事件标题行)')

# 快照防污染: MAT 明细=预测态, 非 update 后改写值
mat_trk_line = [l for l in body if l.startswith('  trk#') and ' age=' in l and 'P_ex=' not in l][0]
assert '-12.34' in mat_trk_line and '56.78' in mat_trk_line, 'MAT 须取预测态快照'
assert '99.99' not in mat_trk_line, 'MAT 快照被 updater 帧末改写污染'
assert pairs[0][3][1] == -12.34, 'snap_matches trk 快照 x 被污染'
print('  [ok] snap_matches 预测态快照不受帧末改写污染')

# 列起点对齐: 同类记录同列; PRE↔MAT-trk / DET↔MAT-obj 跨组同列
def col_starts(rows, labels, tag):
    out = {}
    for lab in labels:
        cs = {l.index(lab + '=') for l in rows}
        assert len(cs) == 1, f'列起点不齐 {tag}.{lab}: {cs}'
        out[lab] = cs.pop()
    return out

g_pre = col_starts([l for l in body if l.startswith('  trk#') and ' age=' in l and 'P_ex=' in l],
                   ['age', 'pos', 'vel', 'hdg', 'size', 'type', 'streak', 'P_ex'], 'PRE')
g_obj = col_starts([l for l in body if l.startswith('  obj#')],
                   ['score', 'pos', 'vel', 'size', 'type', 'hdg'], 'obj')
g_mat = col_starts([l for l in body if l.startswith('  trk#') and ' age=' in l and 'P_ex=' not in l],
                   ['age', 'pos', 'vel', 'hdg', 'size'], 'MAT-trk')
g_out = col_starts([l for l in body if l.startswith('  trk#') and 'P_ex=' in l and ' age=' not in l],
                   ['pos', 'vel', 'hdg', 'type', 'obst', 'P_ex'], 'OUT')
assert g_pre['pos'] == g_mat['pos'] and g_pre['vel'] == g_mat['vel'], 'PRE↔MAT trk 列不齐'
obj_rows = [l for l in body if l.startswith('  obj#')]
det_first = obj_rows[0]
assert det_first.index('score=') == obj_rows[-1].index('score=') \
    and det_first.index('score=') == g_obj['score'], 'DET↔MAT obj 列不齐'
print('  [ok] 同类记录及跨组 (PRE↔MAT-trk, DET↔MAT-obj) 列起点对齐')

# ---------- 场景: slim + 空帧 ----------
EV0 = {'births': [], 'drops': [], 'deletes': [], 'merges': []}
fs = make_flog(level='slim', logdir=TMP / 'slim')
fs.begin_seq('slim_seq', 2)
fs.log_frame(12, pre_snaps, objs, pairs, matches.unmatched_trks, [A, B, D], events=EV)
fs.log_frame(0, [], [], [], [], [], events=EV0)
fs.end_seq()
sl = read_log(TMP / 'slim').splitlines()
want1 = t_slim.format(frame=12, time=1.2, pre_count=5, det_count=3, matched_count=1,
                      new_count=1, coast_count=1, dead_count=3, out_count=1)
want0 = t_slim.format(frame=0, time=0.0, pre_count=0, det_count=0, matched_count=0,
                      new_count=0, coast_count=0, dead_count=0, out_count=0)
assert sl[6] == want1, f'slim 行不符:\n  got {sl[6]!r}\n  want {want1!r}'
assert sl[7] == want0, f'slim 空帧行不符:\n  got {sl[7]!r}\n  want {want0!r}'
print('  [ok] slim 行与模板一致 (含全 0 空帧)')

# ---------- 场景: full 空帧结构 ----------
fe = make_flog(logdir=TMP / 'empty')
fe.begin_seq('empty_seq', 1)
fe.log_frame(0, [], [], [], [], [], events=EV0)
fe.end_seq()
_, be = frame_block(read_log(TMP / 'empty'))
exp0 = [T_EQ, t_frame.format(frame=0, time=0.0), T_EQ,
        T_PLUS, t_pre_h, t_pre_cnt.format(pre_count=0), T_PLUS, '',
        T_PLUS, t_det_h, t_det_cnt.format(det_count=0), T_PLUS, '',
        T_PLUS, t_mat_h, t_mat_cnt.format(matched_count=0, new_count=0, coast_count=0, dead_count=0),
        T_PLUS, '', '',
        t_out_h.format(out_count=0), '']
if be != exp0:
    print('[FAIL] 空帧结构不符:', repr(be))
    sys.exit(1)
print('  [ok] full 空帧结构正确 (无事件行, 无异常)')

# ---------- 场景: 多位 ID + 超宽负值不截断 ----------
fo = make_flog(logdir=TMP / 'wide')
fo.begin_seq('wide_seq', 1)
E = TTrk(id=1000, lifetime_s=1.0, x_m=-123456.7, y_m=0.5, vx_mps=-100.5, vy_mps=99.25,
         heading_deg=-1234.5, length_m=99.4, width_m=9.9, height_m=9.9, type=9,
         type_confi=100, existence_prob=100, measurement_status=0)
sn = fo.snap_pre([E])
fo.log_frame(0, sn, [], [], [E], [E], events=EV0)
fo.end_seq()
bw = read_log(TMP / 'wide')
pre_w = [l for l in bw.splitlines() if 'trk#1000' in l and 'age=' in l][0]
assert '(-123456.70,' in pre_w and 'vel=( -100.50,' in pre_w and 'hdg=-1234.5°' in pre_w, pre_w
assert 'type=9 ' in pre_w, f'越界类型应回退原值: {pre_w}'
print('  [ok] 4 位 ID / 超宽负值 / 越界类型不截断不崩溃')

# ---------- 场景: LOG.enable=0 不落盘 ----------
off_dir = TMP / 'off'
fz = make_flog(enable=0, logdir=off_dir)
fz.begin_seq('off_seq', 1)
fz.log_frame(0, [], [], [], [], [])
fz.end_seq()
assert not list(TMP.glob('off/**/*')), '关闭日志不应写任何文件'
assert not off_dir.exists(), '关闭日志不应创建目录'
print('  [ok] LOG.enable=0 不创建目录不写文件')
print('[PASS] 模板一致性全部通过')
PYEOF
if [ $? -ne 0 ]; then echo "[FATAL] 模板一致性验证失败, 产物保留: $TMP"; exit 1; fi

echo "[2/3] pytest: tracker/tests/test_manager_merge.py"
"$PY" -m pytest tracker/tests/test_manager_merge.py -q
if [ $? -ne 0 ]; then echo "[FATAL] pytest 失败"; exit 1; fi

echo "[3/3] 语法编译: frame_logger.py / tracker.py / test_manager_merge.py"
"$PY" - <<'PYEOF'
import os
import py_compile
import tempfile
files = ['tracker/checker_py/frame_logger.py', 'tracker/checker_py/tracker.py',
         'tracker/tests/test_manager_merge.py']
with tempfile.TemporaryDirectory() as td:
    for f in files:
        py_compile.compile(f, cfile=os.path.join(td, os.path.basename(f) + '.pyc'), doraise=True)
print('[PASS] syntax OK:', ' '.join(files))
PYEOF
if [ $? -ne 0 ]; then echo "[FATAL] 语法编译失败"; exit 1; fi

rm -rf "$TMP"
echo "[done] frame_log 模板一致性验证全部通过 (临时产物已清理)"
