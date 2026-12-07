"""验证 visualizer: cfg.VISUAL 解析/校验 + 角点几何 + PNG/GIF 落盘."""
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tracker.python.schemas import Cfg, FRAME, FrameProc, GT, GTs, Objs, Obj, PT, PTs, Trk, TrkHistory, VDD
from tracker.python.eval import visualizer
from tracker.python.eval.visualizer import Visualizer
from viz_common import draw_box_bev

CFG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'python', 'cfg', 'cfg.yaml')


def make_cfg(**visual_overrides):
    """
    测试配置: 真实 cfg.yaml 加载后按需覆写 VISUAL 字段
    """
    cfg = Cfg.get_cfg(CFG_PATH)
    for k, v in visual_overrides.items():
        setattr(cfg.VISUAL, k, v)
    return cfg


def make_trk(x, y, heading_deg=30.0, type_idx=1, tid=7, obstacle_prob=1):
    return Trk(
        x_m=x, y_m=y, z_m=0, vx_mps=1.0, vy_mps=0.0, doppler_mps=0,
        ax_mps2=0, ay_mps2=0, heading_deg=heading_deg, yaw_rate_degs=0,
        id=tid, width_m=2, height_m=1, length_m=4, lifetime_s=1.0,
        x_std_m=0, y_std_m=0, z_std_m=0, vx_std_mps=0, vy_std_mps=0,
        ax_std_mps2=0, ay_std_mps2=0, xy_pos_cov=0, xy_vel_cov=0, xy_acc_cov=0,
        width_std_m=0, height_std_m=0, length_std_m=0,
        heading_std_deg=0, yaw_rate_std_degs=0,
        type=type_idx, type_confi=80, obstacle_prob=obstacle_prob, existence_prob=90,
        motion_status=1, measurement_status=0, passable_status=0,
        rel_vel=0, rel_acc=0, cov=np.zeros((4, 4)), history=TrkHistory(),
    )


def make_frame(n_pts=20):
    rng = np.random.default_rng(0)
    x = rng.uniform(5, 40, n_pts)
    y = rng.uniform(-15, 15, n_pts)
    dop = rng.uniform(-8, 8, n_pts)
    pts = PTs(num=n_pts, Lst=[
        PT(beam=0, extra_cnt=0, exist_confidence=0, doppler_anti_amb_confi=0,
           id=0, flags=0, rcs=int(v), snr=0, frame=0,
           range_m=float(np.hypot(x[i], y[i])), ang_rad=float(np.arctan2(y[i], x[i])),
           elv_rad=0.0, doppler_mps=float(dop[i]),
           x_m=float(x[i]), y_m=float(y[i]), z_m=float(rng.uniform(-1, 1)))
        for i, v in enumerate(rng.uniform(-10, 10, n_pts))])
    frame = FRAME(
        gts=GTs(num=1, Lst=[GT(x=20, y=5, z=0, vx=0, vy=0, length=4, width=2,
                                height=1.5, heading=0.5, type=1, isghost=0, ispassable=1)]),
        pts=PTs(num=0, Lst=[]),
        vdd=VDD(speed_ms=10.0, yaw_rate=0.0, gear=0),
        objs=Objs(num=1, Lst=[Obj(id=0, x=25, y=-5, vx=0, vy=0, doppler=0,
                                   length=4, width=2, heading=-0.3, type=2, score=0.9)]),
        proc=FrameProc(points=pts),
    )
    return frame


# ---------------- cfg 解析与校验 ----------------

def test_cfg_visual_parse_and_valid():
    cfg = Cfg.get_cfg(CFG_PATH)
    assert cfg.isvalid()
    assert cfg.VISUAL.enable == 0
    assert cfg.VISUAL.save == [2, 3]
    assert set(cfg.VISUAL.show) == {'points', 'tracks', 'objs', 'gts'}


def test_cfg_visual_save_out_of_range():
    cfg = make_cfg(save=[4])
    with pytest.raises(ValueError):
        cfg.isvalid()


# ---------------- 复用件 draw_box_bev 冒烟 ----------------

def test_draw_box_bev_artists():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    draw_box_bev(ax, [0, 0, 0, 4, 2, 1.5, 0.0], '#f1c40f', linestyle='-',
                 linewidth=1.2, swap_xy=True)
    # 边线 Polygon + 朝向线 共 2 个 artist; swap_xy 后 u=y 取 ±dy/2, v=x 取 ±dx/2
    assert len(ax.patches) == 1 and len(ax.lines) == 1
    corners = ax.patches[0].get_xy()[:4]
    assert np.allclose(np.abs(corners).max(0), [1.0, 2.0])
    plt.close(fig)


# ---------------- 出图落盘 ----------------

def test_run_png(tmp_path, monkeypatch):
    monkeypatch.setattr(visualizer, 'OUT_ROOT', tmp_path)
    viz = Visualizer(make_cfg(enable=1, save=[2]))
    viz.begin_seq('seqA')
    viz.run(make_frame(), make_frame().objs.Lst, [make_trk(20, 5)], 0)
    png = tmp_path / 'seqA' / '000000.png'
    assert png.exists()


def test_run_enable_off(tmp_path, monkeypatch):
    monkeypatch.setattr(visualizer, 'OUT_ROOT', tmp_path)
    viz = Visualizer(make_cfg(enable=0, save=[1, 3]))
    viz.begin_seq('seqA')
    viz.run(make_frame(), make_frame().objs.Lst, [make_trk(20, 5)], 0)
    viz.on_seq_end()
    assert not (tmp_path / 'seqA').exists()
    assert not list(tmp_path.glob('*.gif'))


def test_gif(tmp_path, monkeypatch):
    monkeypatch.setattr(visualizer, 'OUT_ROOT', tmp_path)
    viz = Visualizer(make_cfg(enable=1, save=[1]))
    viz.begin_seq('seqB')
    viz.run(make_frame(), make_frame().objs.Lst, [make_trk(20, 5)], 0)
    viz.run(make_frame(), make_frame().objs.Lst, [make_trk(21, 6)], 1)
    viz.on_seq_end()
    gif = tmp_path / 'seqB' / 'seqB.gif'
    assert gif.exists()
    with Image.open(gif) as im:
        assert im.n_frames == 2


def test_mp4(tmp_path, monkeypatch):
    monkeypatch.setattr(visualizer, 'OUT_ROOT', tmp_path)
    viz = Visualizer(make_cfg(enable=1, save=[3]))
    viz.begin_seq('seqD')
    viz.run(make_frame(), make_frame().objs.Lst, [make_trk(20, 5)], 0)
    viz.run(make_frame(), make_frame().objs.Lst, [make_trk(21, 6)], 1)
    viz.on_seq_end()
    mp4 = tmp_path / 'seqD' / 'seqD.mp4'
    assert mp4.exists() and mp4.stat().st_size > 0
    assert not list(tmp_path.glob('*.gif'))       # 只存 MP4, 不产 GIF


def test_save0_no_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(visualizer, 'OUT_ROOT', tmp_path)
    viz = Visualizer(make_cfg(enable=1, save=[]))
    viz.begin_seq('seqC')
    viz.run(make_frame(), make_frame().objs.Lst, [make_trk(20, 5)], 0)
    viz.on_seq_end()
    assert list(tmp_path.iterdir()) == []


def test_test_val_black_border(tmp_path, monkeypatch):
    monkeypatch.setattr(visualizer, 'OUT_ROOT', tmp_path)
    # 命中 test/val: 边框像素为黑
    viz = Visualizer(make_cfg(enable=1, save=[2]))
    viz.begin_seq('seqD', is_test=True)
    viz.run(make_frame(), make_frame().objs.Lst, [make_trk(20, 5)], 0)
    im = np.asarray(Image.open(tmp_path / 'seqD' / '000000.png').convert('L'))
    assert im[2, 2] < 50 and im[2, -3] < 50            # 左上/右上角黑
    # 非命中: 无黑边
    viz2 = Visualizer(make_cfg(enable=1, save=[2]))
    viz2.begin_seq('seqE')
    viz2.run(make_frame(), make_frame().objs.Lst, [make_trk(20, 5)], 0)
    im2 = np.asarray(Image.open(tmp_path / 'seqE' / '000000.png').convert('L'))
    assert im2[2, 2] > 200                             # 左上角白
