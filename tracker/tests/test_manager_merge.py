"""manager 合并/生命周期事件单测: 马氏/欧式判距 + 双航向放宽 + 幸存者恢复 + 决策现场事件日志
(出生/丢弃/删除/合并事件 → frame_logger 渲染 NEW/DROP/DEAD/MERGE/COAST)."""
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tracker.checker_py.schemas import Trk, TrkHistory, CfgManager, Cfg, Obj
from tracker.checker_py.manager import TrackerManager, PROB_GAIN
from tracker.checker_py.frame_logger import FrameLogger

CHK_CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       'checker_py', 'cfg_checker_py.yaml')


def make_trk(id=1, x=0.0, y=0.0, vx=5.0, vy=0.0, lifetime_s=10.0,
             measurement_status=0, existence_prob=90, heading_deg=0.0):
    return Trk(
        x_m=x, y_m=y, z_m=0, vx_mps=vx, vy_mps=vy, doppler_mps=0,
        ax_mps2=0, ay_mps2=0, heading_deg=heading_deg, yaw_rate_degs=0,
        id=id, width_m=2, height_m=1.5, length_m=4, lifetime_s=lifetime_s,
        x_std_m=0, y_std_m=0, z_std_m=0, vx_std_mps=0, vy_std_mps=0,
        ax_std_mps2=0, ay_std_mps2=0, xy_pos_cov=0, xy_vel_cov=0, xy_acc_cov=0,
        width_std_m=0, height_std_m=0, length_std_m=0,
        heading_std_deg=0, yaw_rate_std_degs=0,
        type=1, type_confi=80, obstacle_prob=0, existence_prob=existence_prob,
        motion_status=1, measurement_status=measurement_status, passable_status=0,
        rel_vel=0, rel_acc=0, cov=np.zeros((4, 4)), history=TrkHistory())


def make_obj(x=0.0, y=0.0, vx=0.0, vy=0.0, length=4.0, width=2.0, height=1.5,
             type=1, score=0.9):
    """
    观测构造: 生成 schemas.Obj (与 detector 输出同 schema, 供 manager 创建/日志回配源观测).
    """
    return Obj(x=x, y=y, z=0.0, vx=vx, vy=vy, doppler=0.0, length=length, width=width,
               height=height, heading=0.0, type=type, score=score)


def make_mgr(merge_method='mahalanobis', merge_dist=1.5, heading_tol=None, speed_tol=None,
             death_heat=3, birth_min_range=None):
    ns = SimpleNamespace(
        birth_heat=3, death_heat=death_heat, prob_output=80, dt=0.1,
        merge_method=merge_method, merge_dist=merge_dist)
    if heading_tol is not None:      # 缺省不注入 → 验证 manager 端 getattr 默认回退
        ns.merge_heading_tol_deg = heading_tol
    if speed_tol is not None:
        ns.merge_speed_tol_mps = speed_tol
    if birth_min_range is not None:
        ns.birth_min_range = birth_min_range
    return TrackerManager(SimpleNamespace(MANAGER=ns))


def test_maha_along_heading_lenient():
    """沿航向 3m: maha=3/2.5=1.2<1.5 → 合并; 4m: 1.6>1.5 → 不合并 (欧式 3m 更不会合并)."""
    mgr = make_mgr()
    old, young = make_trk(id=1), make_trk(id=2, x=3.0, lifetime_s=2.0, measurement_status=1)
    trks = [old, young]
    mgr._man_merge_trks(trks)
    assert len(trks) == 1 and trks[0].id == 1

    old, young = make_trk(id=1), make_trk(id=2, x=4.0, lifetime_s=2.0)
    trks = [old, young]
    mgr._man_merge_trks(trks)
    assert len(trks) == 2


def test_maha_lateral_strict_and_heading_rotation():
    """横向 2m: maha=2/1=2>1.5 → 不合并; 航向转 90° 后世界系 x 偏移变为横向, 1.2m 即合并."""
    mgr = make_mgr()
    trks = [make_trk(id=1), make_trk(id=2, y=2.0, lifetime_s=2.0)]
    mgr._man_merge_trks(trks)
    assert len(trks) == 2

    trks = [make_trk(id=1, vx=0.0, vy=5.0), make_trk(id=2, x=1.2, lifetime_s=2.0)]
    mgr._man_merge_trks(trks)
    assert len(trks) == 1 and trks[0].id == 1


def test_survivor_policy_and_recovery():
    """寿命长者存活; 幸存者断粮清零恢复可观测; 帧末记分按量测 +PROB_GAIN."""
    mgr = make_mgr()
    old = make_trk(id=1, lifetime_s=10.0, measurement_status=3, existence_prob=60)
    young = make_trk(id=2, x=1.0, lifetime_s=2.0)
    trks = [old, young]
    mgr._man_merge_trks(trks)
    assert len(trks) == 1 and trks[0].id == 1
    assert trks[0].measurement_status == 0
    mgr._man_output_utils(trks[0], cycle_s=0.1)
    assert trks[0].existence_prob == 60 + PROB_GAIN


def test_equal_lifetime_id_tiebreak():
    """平龄: id 小者存活."""
    mgr = make_mgr()
    trks = [make_trk(id=2, lifetime_s=5.0), make_trk(id=1, x=1.0, lifetime_s=5.0)]
    mgr._man_merge_trks(trks)
    assert len(trks) == 1 and trks[0].id == 1


def test_euclidean_mode():
    """欧式模式: 中心距 1.2m<1.5 合并; 沿航向 3m 不合并 (马氏模式会合并, 度量可配)."""
    mgr = make_mgr(merge_method='euclidean', merge_dist=1.5)
    trks = [make_trk(id=1), make_trk(id=2, x=1.2, lifetime_s=2.0)]
    mgr._man_merge_trks(trks)
    assert len(trks) == 1 and trks[0].id == 1

    trks = [make_trk(id=1), make_trk(id=2, x=3.0, lifetime_s=2.0)]
    mgr._man_merge_trks(trks)
    assert len(trks) == 2


# ---------- 双航向放宽 (dual): 原 survivor 马氏为基础, 满足一致性时取 young 航向距离 ----------
# 公共几何: survivor id=1 原点 v=(5,0) (椭圆 σL=2.5/σW=1.0 沿 x); young id=2 (0.5,2.7) lt=2
#   原 maha d_old=sqrt(0.04+7.29)=2.708>2.2 → 原 single 规则不合并
#   young 航向 45° 时 d_young≈1.800<2.2 → 放宽后合并
def _dual_pair(young_vx, young_vy):
    return [make_trk(id=1, vx=5.0, vy=0.0, lifetime_s=10.0),
            make_trk(id=2, x=0.5, y=2.7, vx=young_vx, vy=young_vy, lifetime_s=2.0)]


def test_dual_heading_relaxation_merges():
    """方向差 45°/模差 0: 原 maha 2.708 不合并, young 航向距离 1.800<2.2 → 放宽合并, 事件 basis=dual."""
    mgr = make_mgr(merge_dist=2.2)
    trks = _dual_pair(3.5355, 3.5355)
    mgr._man_merge_trks(trks)
    assert len(trks) == 1 and trks[0].id == 1
    ev = mgr.last_merges[0]
    assert ev['surv_id'] == 1 and ev['young_id'] == 2 and ev['basis'] == 'dual'
    assert ev['d_old'] == pytest.approx(2.7077, abs=1e-3) and ev['d_old'] > 2.2
    assert ev['d_young'] == pytest.approx(1.7998, abs=1e-3) and ev['used'] == pytest.approx(ev['d_young'])
    assert ev['ang_diff_deg'] == pytest.approx(45.0, abs=1e-6)
    assert ev['spd_diff_mps'] == pytest.approx(0.0, abs=1e-3)   # young 速度 5.00005, 容差 1e-3


def test_dual_blocked_by_direction():
    """方向差 90°>45°: 不放宽, d_old 2.708>2.2 不合并 (若漏查方向将误并)."""
    mgr = make_mgr(merge_dist=2.2)
    trks = _dual_pair(0.0, 5.0)
    mgr._man_merge_trks(trks)
    assert len(trks) == 2 and mgr.last_merges == []


def test_dual_blocked_by_speed_magnitude_gap():
    """方向差 45° 合规但速度模差 3>2: 不放宽 → 不合并."""
    mgr = make_mgr(merge_dist=2.2)
    trks = _dual_pair(5.657, 5.657)
    mgr._man_merge_trks(trks)
    assert len(trks) == 2 and mgr.last_merges == []


def test_dual_blocked_by_low_speed():
    """young 速度 0.283<0.5 (航向无定义): 不放宽 → 不合并; survivor 低速同理."""
    mgr = make_mgr(merge_dist=2.2)
    trks = _dual_pair(0.2, 0.2)
    mgr._man_merge_trks(trks)
    assert len(trks) == 2

    trks = [make_trk(id=1, vx=0.4, vy=0.0, lifetime_s=10.0),
            make_trk(id=2, x=0.5, y=2.7, vx=3.5355, vy=3.5355, lifetime_s=2.0)]
    mgr._man_merge_trks(trks)
    assert len(trks) == 2


def test_dual_blocked_by_nan_velocity():
    """young 速度非有限: 不放宽 (d_young 不算) → d_old 2.708>2.2 不合并."""
    mgr = make_mgr(merge_dist=2.2)
    trks = _dual_pair(float('nan'), 3.5355)
    mgr._man_merge_trks(trks)
    assert len(trks) == 2 and mgr.last_merges == []


def test_dual_tolerance_configurable():
    """门限可配: heading_tol=90 → 90° 情形 d_young=1.19 合并; speed_tol=4 → 模差 3 情形合并."""
    mgr = make_mgr(merge_dist=2.2, heading_tol=90.0)
    trks = _dual_pair(0.0, 5.0)
    mgr._man_merge_trks(trks)
    assert len(trks) == 1 and mgr.last_merges[0]['basis'] == 'dual'
    assert mgr.last_merges[0]['d_young'] == pytest.approx(1.1902, abs=1e-3)

    mgr = make_mgr(merge_dist=2.2, speed_tol=4.0)
    trks = _dual_pair(5.657, 5.657)
    mgr._man_merge_trks(trks)
    assert len(trks) == 1 and mgr.last_merges[0]['basis'] == 'dual'


def test_mgr_tolerance_fallback_defaults():
    """cfg 未提供新字段: manager 回退默认 heading_tol=45°/speed_tol=2m/s."""
    mgr = make_mgr()
    assert mgr.merge_heading_tol_deg == 45.0 and mgr.merge_speed_tol_mps == 2.0


def test_last_merges_records_single_basis_and_clears():
    """原 maha 达标合并: 事件 basis=single (used=d_old); 每帧清空."""
    mgr = make_mgr(merge_dist=1.5)
    trks = [make_trk(id=1), make_trk(id=2, x=3.0, lifetime_s=2.0)]
    mgr._man_merge_trks(trks)
    ev = mgr.last_merges[0]
    assert ev['basis'] == 'single' and ev['used'] == pytest.approx(ev['d_old'])
    assert ev['d_young'] is not None          # 双方速度合规 → young 航向距离照算入日志
    mgr._man_merge_trks(trks)                 # 只剩 1 轨 → 本帧无事件, 清空
    assert mgr.last_merges == []


def test_last_merges_euclidean_event():
    """欧式合并也记事件: basis=euclidean, d_young/方向/模差为 None (欧氏路径不放宽)."""
    mgr = make_mgr(merge_method='euclidean', merge_dist=1.5)
    trks = [make_trk(id=1), make_trk(id=2, x=1.2, lifetime_s=2.0)]
    mgr._man_merge_trks(trks)
    ev = mgr.last_merges[0]
    assert ev['basis'] == 'euclidean' and ev['d_young'] is None
    assert ev['ang_diff_deg'] is None and ev['spd_diff_mps'] is None
    assert ev['used'] == pytest.approx(1.2)


def test_dead_survivor_candidate_does_not_chain_delete():
    """嵌套循环守卫: a 已被更老轨收编后不得再当配对候选, 防其继续误删其他活轨 (欧式 3 轨链)."""
    mgr = make_mgr(merge_method='euclidean', merge_dist=2.0)
    a = make_trk(id=1, x=0.0, lifetime_s=10.0)     # 中龄: 并入 B
    b = make_trk(id=2, x=1.0, lifetime_s=20.0)     # 最老: 幸存
    c = make_trk(id=3, x=-1.5, lifetime_s=5.0)     # 最年轻: 距 B 2.5m 不合并, 应存活
    trks = [a, b, c]
    mgr._man_merge_trks(trks)
    assert {t.id for t in trks} == {2, 3}          # 无守卫时 C 会被已死的 A 连带误删, 只剩 B
    assert len(mgr.last_merges) == 1               # 仅 A→B 一条真实事件, 无死轨猜测事件
    assert mgr.last_merges[0]['surv_id'] == 2 and mgr.last_merges[0]['young_id'] == 1


# ---------- schemas: 双航向放宽门限字段 ----------
def test_schema_merge_tolerance_defaults():
    """CfgManager 新字段默认 heading_tol=45° / speed_tol=2m/s (旧 YAML 无该键不破)."""
    m = CfgManager(birth_heat=3, death_heat=3, dt=0.1, history_horizon=4.0, adapter={})
    assert m.merge_heading_tol_deg == 45.0 and m.merge_speed_tol_mps == 2.0


def test_schema_merge_tolerance_validation():
    """isvalid 校验: heading_tol∈[0,180], speed_tol≥0, 越界抛 ValueError."""
    cfg = Cfg.get_cfg(CHK_CFG)
    assert cfg.isvalid()
    for bad in (-1.0, 181.0):
        cfg.MANAGER.merge_heading_tol_deg = bad
        with pytest.raises(ValueError):
            cfg.isvalid()
    cfg.MANAGER.merge_heading_tol_deg = 45.0
    cfg.MANAGER.merge_speed_tol_mps = -0.1
    with pytest.raises(ValueError):
        cfg.isvalid()
    cfg.MANAGER.merge_speed_tol_mps = 2.0
    assert cfg.isvalid()


# ---------- frame_logger: (MERGE) 事件行 (不改头, 旧签名兼容) ----------
def make_flog(tmp_dir, mgr, level='full'):
    """
    组装最小 FrameLogger cfg: mode=2 + LOG.enable=1, 落 tmp_dir 集中目录.
    """
    cfg = SimpleNamespace(
        RUN=SimpleNamespace(mode=2),
        LOG=SimpleNamespace(enable=1, level=level, dir=str(tmp_dir)),
        MANAGER=SimpleNamespace(dt=0.1, adapter={'type_markov': {'class_names': ['Car']}},
                                birth_heat=3, death_heat=3, merge_dist=2.2, birth_min_range=2.0),
        MODEL=SimpleNamespace(cfg='m.yaml', ckpt='/m/resbag/best.pth', score_thresh=0.2),
        FILTER=SimpleNamespace(type=2),
        MATCH=SimpleNamespace(gap_type=2, gap_dim=2, thresh=3.0))
    return FrameLogger(cfg, mgr, relpath='radar.default')


def _read_seq_log(tmp_dir):
    logs = sorted(tmp_dir.glob('*_run/*.log'))
    assert logs, '序列日志未落盘'
    return logs[-1].read_text(encoding='utf-8')


def _collapse_merge_lines(text):
    """
    折叠 (MERGE) 明细行 (标题行下一行) 定宽补空格: 多事件并一行, 便于内容断言.
    """
    lines = text.splitlines()
    return ' '.join(' '.join(lines[i + 1].split()) for i, l in enumerate(lines[:-1])
                    if l.strip() == '(MERGE)')


def test_frame_logger_merge_line(tmp_path):
    """log_frame 事件区附 (MERGE) 标题+明细行: 双方 id/basis/used/d_old/d_young/方向模差; 表头保持旧格式."""
    mgr = make_mgr(merge_dist=2.2)
    flog = make_flog(tmp_path, mgr)
    surv, young = make_trk(id=1), make_trk(id=2, lifetime_s=2.0)
    EV = {'births': [], 'drops': [], 'deletes': [], 'merges': [dict(
        surv_id=1, young_id=2, basis='dual', d_old=2.7077, d_young=1.7998,
        used=1.7998, ang_diff_deg=45.0, spd_diff_mps=0.0,
        young_x=0.0, young_y=0.0, young_streak=0)]}
    flog.begin_seq('seqA', 1)
    flog.log_frame(0, flog.snap_pre([surv, young]), [], [], [], [surv], events=EV)
    flog.end_seq()
    text = _read_seq_log(tmp_path)
    assert '(MERGE) \n' in text          # 单独标题行 (含模板行尾空格)
    # 定宽折叠后: 右对齐 id(3d) 与 7.2f 补位在各留一个空格
    assert _collapse_merge_lines(text) == \
        'trk# 2 -> trk# 1 basis=dual used= 1.80< 2.20 d_old= 2.71 d_young= 1.80 ang= 45.0° dv= 0.0m/s'
    # 表头不改: 原 [SEQ-CFG] 行原样, 不出现新字段
    assert '[SEQ-CFG] birth_heat=3  death_heat=3  merge_dist=2.2m  birth_min_range=2.0m  score_thresh=0.2\n' in text
    assert 'merge_heading_tol' not in text


def test_frame_logger_merge_line_fallback_and_compat(tmp_path):
    """events 缺省回读 manager.last_* (真实事件源); 旧式无 young_* 字段 merge 事件容错; None 字段打 '-'."""
    mgr = make_mgr(merge_dist=2.2)
    mgr.last_merges = [dict(surv_id=3, young_id=4, basis='euclidean', d_old=1.2,
                            d_young=None, used=1.2, ang_diff_deg=None, spd_diff_mps=None)]
    surv, young = make_trk(id=3), make_trk(id=4, x=1.2, lifetime_s=2.0)
    flog = make_flog(tmp_path, mgr)
    flog.begin_seq('seqB', 1)
    flog.log_frame(0, flog.snap_pre([surv, young]), [], [], [], [surv])      # 缺省回读 manager 事件
    flog.end_seq()
    text = _read_seq_log(tmp_path)
    assert _collapse_merge_lines(text) == \
        'trk# 4 -> trk# 3 basis=euclidean used= 1.20< 2.20 d_old= 1.20 d_young= - ang= - dv= -'
    # 旧式 merge 事件缺 young_* 字段: DEAD merged 行位置/断粮回退 0, 不崩
    assert 'trk#  4 (merged->trk#3' in text and '(     0.00,     0.00) streak=  0' in text


# ---------- 生命周期事件: 出生/丢弃/删除 决策现场记录 ----------
def test_create_events_birth_and_drop_reasons():
    """创建阶段现场记录: 出生记 trk_id+源观测; 近距/近轨各记真实原因 (近轨含抑制轨 id)."""
    mgr = make_mgr()                       # birth_min_range 默认 2.0
    trks = [make_trk(id=1, x=50.0, y=0.0)]
    o_near_ego = make_obj(x=1.0, y=0.0)    # 距 ego 1m < 2 → 近距抑制
    o_near_trk = make_obj(x=50.5, y=0.0)   # 距 trk#1 0.5m < 外接半径 → 近轨抑制
    o_ok = make_obj(x=80.0, y=30.0)        # 正常出生
    mgr._man_create_trks([o_near_ego, o_near_trk, o_ok], trks, 0.1)
    assert [(b['trk_id'], b['obj']) for b in mgr.last_births] == [(2, o_ok)]
    assert [(d['obj'], d['reason']) for d in mgr.last_drops] == \
        [(o_near_ego, 'near_ego<birth_min_range'), (o_near_trk, 'near_existing_trk(trk#1)')]


def test_create_drop_id_pool_full():
    """ID 池 (1-500) 满: 新观测被拒, 现场记 id_pool_full 真实原因 (不再 'id_pool_full/other' 含糊)."""
    mgr = make_mgr()
    trks = [make_trk(id=i, x=i * 20.0) for i in range(1, 501)]   # 500 条占满 ID 池
    o = make_obj(x=5000.0, y=5000.0)                             # 远离所有轨, 非抑制路径
    mgr._man_create_trks([o], trks, 0.1)
    assert mgr.last_births == [] and len(trks) == 500
    assert mgr.last_drops == [{'obj': o, 'reason': 'id_pool_full'}]


def test_create_drop_reason_survives_dependent_trk_removal():
    """近轨抑制原因现场定格: 抑制轨随后被删除/合并, 原因仍指向决策时刻的 trk, 不被追溯改写."""
    mgr = make_mgr(death_heat=3)
    suppressor = make_trk(id=1, x=50.0, measurement_status=3)     # 本帧将断粮删除
    o = make_obj(x=50.5, y=0.0)
    mgr._man_create_trks([o], [suppressor], 0.1)
    assert mgr.last_drops[0]['reason'] == 'near_existing_trk(trk#1)'
    mgr._man_delete_trks([suppressor])                            # 依赖轨随后删除
    assert mgr.last_drops[0]['reason'] == 'near_existing_trk(trk#1)'


def test_delete_events_reason_and_priority():
    """删除事件: 断粮记真实计数, 决策时刻位置入事件; 出界优先于断粮 (判定顺序保留)."""
    mgr = make_mgr(death_heat=3)
    mgr.set_bound([0, -50, -5, 100, 50, 5])   # point_cloud_range → xy 边界 x[0,100] y[-50,50]
    starve = make_trk(id=1, x=10.0, measurement_status=3)
    oob_starve = make_trk(id=2, x=200.0, y=200.0, measurement_status=5)   # 出界且断粮同时满足
    inside = make_trk(id=3, x=20.0, measurement_status=1)
    trks = [starve, oob_starve, inside]
    mgr._man_delete_trks(trks)
    assert [t.id for t in trks] == [3]
    ev1, ev2 = mgr.last_deletes
    assert ev1['trk_id'] == 1 and ev1['reason'] == 'meas_streak=3 >= death_heat=3'
    assert ev1['streak'] == 3 and (ev1['x'], ev1['y']) == (10.0, 0.0)
    assert ev2['trk_id'] == 2 and ev2['reason'] == '出界'
    assert ev2['streak'] == 5 and (ev2['x'], ev2['y']) == (200.0, 200.0)


def test_events_clear_per_stage_across_frames():
    """阶段入口清空: 下一帧无事件时列表为空, 无跨帧残留 (兼容直接调阶段方法的既有测试模式)."""
    mgr = make_mgr()
    trks = [make_trk(id=1, x=50.0)]
    mgr._man_create_trks([make_obj(x=80.0, y=0.0)], trks, 0.1)
    assert len(mgr.last_births) == 1
    mgr._man_create_trks([], trks, 0.1)                    # 第二帧: 无观测 → 事件清空
    assert mgr.last_births == [] and mgr.last_drops == []
    mgr._man_delete_trks(trks)
    assert mgr.last_deletes == []                          # 无死亡无残留
    mgr._man_merge_trks(trks)
    assert mgr.last_merges == []


def test_merge_disabled_no_merge_events(tmp_path):
    """merge_dist<=0 关闭合并: 无合并事件, 重复轨共存, dead 只含删除 (统计不虚增)."""
    mgr = make_mgr(merge_dist=0)
    flog = make_flog(tmp_path, mgr)
    A = make_trk(id=1, x=0.0, lifetime_s=10.0)
    B = make_trk(id=2, x=1.0, lifetime_s=2.0)
    trks = [A, B]
    pre_snaps = flog.snap_pre(trks)
    mgr.run(SimpleNamespace(matched=[], unmatched_objs=[], unmatched_trks=[]), trks, 0.1)
    assert mgr.last_merges == [] and {t.id for t in trks} == {1, 2}
    flog.begin_seq('seqMO', 1)
    flog.log_frame(0, pre_snaps, [], [], [], trks)
    flog.end_seq()
    text = _read_seq_log(tmp_path)
    assert '(MERGE)' not in text and '(DEAD)' not in text
    assert 'matched=  0  new=  0  coasting=  0  dead=  0' in text


# ---------- 同帧复合事件: birth→merge / birth→出界删除 / 多出生+重复坐标 ----------
def test_same_frame_birth_then_merge_renders_new_and_merge(tmp_path):
    """同帧出生即合并: NEW+MERGE+DEAD merged 同现, 源观测不落 DROP; COAST 幸存者显示帧末真实断粮+恢复说明."""
    mgr = make_mgr(merge_dist=1.5)
    flog = make_flog(tmp_path, mgr)
    old = make_trk(id=1, x=50.0, lifetime_s=10.0, measurement_status=1)   # 滑行中 (1<3 不删)
    o = make_obj(x=52.5, y=0.0, vx=5.0)      # 出近轨抑制圈 (2.5>2.236), 入合并门 (maha 1.0<1.5)
    trks = [old]
    objs = [o]
    pre_snaps = flog.snap_pre(trks)
    matches = SimpleNamespace(matched=[], unmatched_objs=[o], unmatched_trks=[old])
    mgr.run(matches, trks, 0.1)
    flog.begin_seq('seqBM', 1)
    flog.log_frame(0, pre_snaps, objs, [], matches.unmatched_trks, trks)   # 缺省回读 manager 事件
    flog.end_seq()
    text = _read_seq_log(tmp_path)
    assert '(NEW) \nobj#  0 -> trk#  2' in text              # 出生留痕 (帧末已不在也照显)
    assert '(MERGE) \ntrk#  2 -> trk#  1' in text            # 合并关联明细
    assert 'trk#  2 (merged->trk#1' in text                  # DEAD merged 终止摘要
    assert '(DROP)' not in text                              # 源观测不得标 DROP
    assert 'matched=  0  new=  1  coasting=  1  dead=  1' in text   # new=出生数, dead=合并终止
    assert 'streak=  0/  3 merge恢复: 并入trk#2 断粮清零' in text    # 帧末真实值 0, 非帧前+1
    assert [t.id for t in trks] == [1]                       # tracking 行为不变: 只剩幸存者


def test_same_frame_birth_then_oob_delete(tmp_path):
    """同帧出生即出界删除 (创建先于删除): NEW + DEAD 出界 同现, 统计守恒 (new=1 dead=1 post=0)."""
    mgr = make_mgr()
    mgr.set_bound([0, -50, -5, 100, 50, 5])  # xy 边界 x[0,100] y[-50,50]
    flog = make_flog(tmp_path, mgr)
    o = make_obj(x=120.0, y=0.0)             # bound 外 (x>100), 距 ego 远, 无近轨
    trks = []
    pre_snaps = flog.snap_pre(trks)
    matches = SimpleNamespace(matched=[], unmatched_objs=[o], unmatched_trks=[])
    mgr.run(matches, trks, 0.1)
    flog.begin_seq('seqOB', 1)
    flog.log_frame(0, pre_snaps, [o], [], [], trks)
    flog.end_seq()
    text = _read_seq_log(tmp_path)
    assert '(NEW) \nobj#  0 -> trk#  1' in text
    assert 'trk#  1 (出界' in text and '(   120.00,     0.00) streak=  0' in text
    assert 'matched=  0  new=  1  coasting=  0  dead=  1' in text
    assert trks == []


def test_multiple_births_and_duplicate_coord_obj(tmp_path):
    """多条新生各配源观测; 重复坐标观测被近轨抑制 (压在先建轨身位内), 不冒充出生也不漏记."""
    mgr = make_mgr()
    flog = make_flog(tmp_path, mgr)
    o1 = make_obj(x=30.0, y=0.0)
    o2 = make_obj(x=80.0, y=20.0)
    o3 = make_obj(x=30.0, y=0.0)             # 与 o1 同坐标 → 压在新建 trk#1 身位内
    objs = [o1, o2, o3]
    trks = []
    pre_snaps = flog.snap_pre(trks)
    matches = SimpleNamespace(matched=[], unmatched_objs=objs, unmatched_trks=[])
    mgr.run(matches, trks, 0.1)
    flog.begin_seq('seqMB', 1)
    flog.log_frame(0, pre_snaps, objs, [], [], trks)
    flog.end_seq()
    text = _read_seq_log(tmp_path)
    assert '(NEW) \nobj#  0 -> trk#  1' in text
    assert '(NEW) \nobj#  1 -> trk#  2' in text
    assert '(DROP) \nobj#  2 未建轨 (near_existing_trk(trk#1)' in text
    assert 'matched=  0  new=  2  coasting=  0  dead=  0' in text
    assert {t.id for t in trks} == {1, 2}


def test_matched_young_and_multi_merge_one_frame(tmp_path):
    """匹配轨也可作为 young 被合并; 同帧多条合并事件各自留痕, dead 按不同轨迹计数."""
    mgr = make_mgr(merge_method='euclidean', merge_dist=2.0)
    flog = make_flog(tmp_path, mgr)
    A = make_trk(id=1, x=0.0, lifetime_s=30.0)     # 最老: 幸存
    B = make_trk(id=2, x=1.0, lifetime_s=20.0)     # 本帧有匹配, 仍作为 young 并入 A
    C = make_trk(id=3, x=-1.5, lifetime_s=10.0)    # 距 A 1.5<2.0 并入 A
    trks = [A, B, C]
    pre_snaps = flog.snap_pre(trks)
    matches = SimpleNamespace(matched=[(B, make_obj(x=1.0))], unmatched_objs=[],
                              unmatched_trks=[A, C])
    mgr.run(matches, trks, 0.1)
    flog.begin_seq('seqMM', 1)
    flog.log_frame(0, pre_snaps, [], [], matches.unmatched_trks, trks)
    flog.end_seq()
    text = _read_seq_log(tmp_path)
    assert 'trk#  2 (merged->trk#1' in text and 'trk#  3 (merged->trk#1' in text
    assert len([l for l in text.splitlines() if l.strip() == '(MERGE)']) == 2
    assert 'matched=  0  new=  0  coasting=  1  dead=  2' in text
    assert 'merge恢复: 并入trk#2+trk#3 断粮清零' in text     # 多 young 并入同一幸存者
    assert [t.id for t in trks] == [1]


def test_cross_frame_id_reuse_events_per_frame(tmp_path):
    """跨帧 ID 复用: 前帧死亡与后帧新生同 id, 事件按帧隔离 (后帧 NEW 不被前帧 DEAD 干扰)."""
    mgr = make_mgr()
    mgr.set_bound([0, -50, -5, 100, 50, 5])  # xy 边界 x[0,100] y[-50,50]
    flog = make_flog(tmp_path, mgr)
    flog.begin_seq('seqID', 2)
    o1 = make_obj(x=120.0, y=0.0)             # 帧 0: 出生即出界删除 (id 1)
    trks = []
    mgr.run(SimpleNamespace(matched=[], unmatched_objs=[o1], unmatched_trks=[]), trks, 0.1)
    flog.log_frame(0, flog.snap_pre([]), [o1], [], [], trks)
    o2 = make_obj(x=30.0, y=0.0)              # 帧 1: 池空后 id 1 复用再出生
    pre1 = flog.snap_pre(trks)
    mgr.run(SimpleNamespace(matched=[], unmatched_objs=[o2], unmatched_trks=[]), trks, 0.1)
    flog.log_frame(1, pre1, [o2], [], [], trks)
    flog.end_seq()
    text = _read_seq_log(tmp_path)
    blocks = text.split('FRAME ')
    assert 'trk#  1 (出界' in blocks[1]
    assert '(NEW) \nobj#  0 -> trk#  1' in blocks[2]
    assert '(DEAD)' not in blocks[2]
    assert [t.id for t in trks] == [1]


# ---------- 事件源缺失/不守恒: 显式报错, 不静默推断 ----------
def test_log_frame_missing_event_source_raises(tmp_path):
    """无真实事件源: manager 缺生命周期事件属性时显式报错; 事件字典缺键同样报错."""
    stub = SimpleNamespace(death_heat=3, merge_dist=1.5, bound=None, last_merges=[])
    flog = make_flog(tmp_path, stub)
    flog.begin_seq('seqX', 1)
    with pytest.raises(RuntimeError, match='缺少真实事件源'):
        flog.log_frame(0, [], [], [], [], [])
    with pytest.raises(ValueError, match='事件源不完整'):
        flog.log_frame(0, [], [], [], [], [], events={'births': []})
    flog.end_seq()


def test_log_frame_conservation_guard(tmp_path):
    """事件与轨迹集不守恒 (事件源缺失/伪造): log_frame 显式报错."""
    mgr = make_mgr()
    flog = make_flog(tmp_path, mgr)
    flog.begin_seq('seqG', 1)
    with pytest.raises(RuntimeError, match='不守恒'):
        flog.log_frame(0, [], [], [], [], [make_trk(id=9)])   # 凭空多出的 trk 无出生事件
    flog.end_seq()


# ---------- full/slim 同口径 + 逐帧守恒 + 观测分类完整互斥 ----------
def _run_sim_frame(mgr, flogs, idx, trks, matched_pairs, unmatched_objs, unmatched_trks):
    """
    单帧迷你仿真: 快照→模拟 updater 量测/滑行→manager.run→各 logger 落盘, 返回 (事件, objs, pre 快照).
    """
    objs = [o for _, o in matched_pairs] + list(unmatched_objs)
    pre_snaps = flogs[0].snap_pre(trks)
    for t, _ in matched_pairs:               # 模拟 updater: 匹配清断粮+寿命, 未匹配 +1
        t.measurement_status, t.lifetime_s = 0, t.lifetime_s + 0.1
    for t in unmatched_trks:
        t.measurement_status += 1
    mgr.run(SimpleNamespace(matched=matched_pairs, unmatched_objs=unmatched_objs,
                            unmatched_trks=unmatched_trks), trks, 0.1)
    ev = {'births': mgr.last_births, 'drops': mgr.last_drops,
          'deletes': mgr.last_deletes, 'merges': mgr.last_merges}
    for fl in flogs:
        fl.log_frame(idx, pre_snaps, objs, [], unmatched_trks, trks, events=ev)
    return ev, objs, pre_snaps


def test_full_slim_consistency_and_obj_partition(tmp_path):
    """full/slim 同口径逐帧一致且守恒 post=pre+new-dead; 观测 matched/create/drop 分类完整且互斥."""
    mgr = make_mgr(merge_dist=1.5)
    mgr.set_bound([0, -50, -5, 100, 50, 5])  # xy 边界 x[0,100] y[-50,50]
    ff = make_flog(tmp_path / 'full', mgr, level='full')
    fs = make_flog(tmp_path / 'slim', mgr, level='slim')
    trks = []
    ff.begin_seq('seqSim', 3)
    fs.begin_seq('seqSim', 3)

    oA, oB = make_obj(x=30.0, y=0.0), make_obj(x=80.0, y=0.0)
    ev0, objs0, pre0 = _run_sim_frame(mgr, [ff, fs], 0, trks, [], [oA, oB], [])
    assert len(ev0['births']) == 2 and not ev0['deletes'] and not ev0['merges']

    trk1, trk2 = trks
    oA2, oC = make_obj(x=31.0, y=0.0), make_obj(x=120.0, y=0.0)   # C 出界: 出生即删
    ev1, objs1, pre1 = _run_sim_frame(mgr, [ff, fs], 1, trks, [(trk1, oA2)], [oC], [trk2])
    assert len(ev1['births']) == 1 and len(ev1['deletes']) == 1

    oB2 = make_obj(x=81.0, y=0.0)
    ev2, objs2, pre2 = _run_sim_frame(mgr, [ff, fs], 2, trks, [(trk2, oB2)], [], [trk1])
    assert not ev2['births'] and not ev2['deletes'] and not ev2['merges']
    ff.end_seq()
    fs.end_seq()

    # 逐帧: 守恒 + 观测分类完整互斥 (matched/birth/drop 恰好划分全部观测)
    obj_no = lambda objs, o: next(i for i, x in enumerate(objs) if x is o)   # noqa: E731
    for ev, objs, pre, matched_objs in (
            (ev0, objs0, pre0, []), (ev1, objs1, pre1, [oA2]), (ev2, objs2, pre2, [oB2])):
        m_idx = {obj_no(objs, o) for o in matched_objs}
        b_idx = {obj_no(objs, b['obj']) for b in ev['births']}
        d_idx = {obj_no(objs, d['obj']) for d in ev['drops']}
        assert not (m_idx & b_idx) and not (m_idx & d_idx) and not (b_idx & d_idx), '分类互斥'
        assert m_idx | b_idx | d_idx == set(range(len(objs))), '分类完整'
    for pre, ev, post in zip([pre0, pre1, pre2], [ev0, ev1, ev2], [2, 2, 2]):
        assert post == len(pre) + len(ev['births']) - (len(ev['deletes']) + len(ev['merges']))

    # full 与 slim 逐帧计数一致 (pre/det/match/new/coast/dead/out)
    full_cnt, cur = {}, None
    for l in _read_seq_log(tmp_path / 'full').splitlines():
        if l.startswith('                  FRAME '):
            cur = int(l.split()[1])
            full_cnt[cur] = {}
        elif cur is not None and l.startswith('trks='):
            full_cnt[cur]['pre'] = int(l.split('=')[1])
        elif cur is not None and l.startswith('objs='):
            full_cnt[cur]['det'] = int(l.split('=')[1])
        elif cur is not None and l.startswith('matched='):
            for k, v in re.findall(r'(\w+)=\s*(\d+)', l):
                full_cnt[cur][{'coasting': 'coast', 'matched': 'match'}.get(k, k)] = int(v)
        elif cur is not None and l.startswith('[OUT]'):
            full_cnt[cur]['out'] = int(l.split('=')[1])
    slim_cnt = {}
    for l in _read_seq_log(tmp_path / 'slim').splitlines():
        if l.startswith('frame '):
            kv = dict(re.findall(r'(\w+)=\s*(\d+)', l))
            slim_cnt[int(l.split()[1])] = {k: int(v) for k, v in kv.items() if k != 't'}
    assert full_cnt == slim_cnt, 'full 与 slim 逐帧计数不一致'
    assert full_cnt[0]['new'] == 2 and full_cnt[1]['new'] == 1 and full_cnt[1]['dead'] == 1
    assert full_cnt[2]['new'] == 0 and full_cnt[2]['dead'] == 0
