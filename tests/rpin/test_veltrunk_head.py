"""RadarNeXtCenterHead2DVelTrunk 契约测试: w(s) 权重函数 + 加权 loss 回归锚点
(w_min=w_max=1 与旧 loss 逐位一致) + 4-cat target/flip 一致性 + predict 模板填充
+ circle NMS 抑制。CPU 友好, 跑法: python -m pytest tests/rpin/test_veltrunk_head.py -q
"""
import os
import sys

import numpy as np
import pytest
import torch
from easydict import EasyDict

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, '..', '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from pcdet.models.dense_heads.radarnext_losses import (
    FastFocalLoss, RegLoss, SpeedWeightedFocalLoss, SpeedWeightedRegLoss, speed_weight)


# ---------------------------------------------------------------------------
# w(s): 单调递增 + 封顶 + 凹性
# ---------------------------------------------------------------------------
def test_speed_weight_monotonic_and_cap():
    vel = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.5, 2.0], [3.0, 4.0], [6.0, 8.0]])
    w = speed_weight(vel, w_min=0.5, w_max=1.5, v_cap=5.0, gamma=0.7)
    # s = [0, 1, 2.5, 5, 10] → 封顶后 [0.5, .., .., 1.5, 1.5]
    assert w[0].item() == pytest.approx(0.5)
    assert w[3].item() == pytest.approx(1.5)
    assert w[4].item() == pytest.approx(1.5)          # v_cap 封顶
    assert torch.all(w[1:] >= w[:-1])                  # 单调不减
    # 凹性: s=2.5 (半程) 的增量 > 线性一半
    assert w[2] - w[0] > 0.5 * (w[3] - w[0])


def test_speed_weight_zero_speed_floor():
    w = speed_weight(torch.zeros(3, 2), w_min=0.5, w_max=1.5, v_cap=5.0, gamma=0.7)
    assert torch.allclose(w, torch.full_like(w, 0.5))  # 静态目标恒 w_min


# ---------------------------------------------------------------------------
# 回归锚点: w_min=w_max=1 时加权 loss ≡ 旧 loss（逐位）
# ---------------------------------------------------------------------------
def _rand_reg_inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    B, D, H, W, M = 2, 4, 8, 10, 16
    output = torch.randn(B, D, H, W, generator=g)
    target = torch.randn(B, M, D, generator=g)
    ind = torch.stack([torch.randint(0, H * W, (M,), generator=g) for _ in range(B)])
    mask = (torch.rand(B, M, generator=g) > 0.3).long()
    return output, mask, ind, target


def test_speed_reg_equivalence_when_unit_weight():
    output, mask, ind, target = _rand_reg_inputs()
    old = RegLoss()(output, mask.clone(), ind, target.clone())
    new = SpeedWeightedRegLoss(w_min=1.0, w_max=1.0)(
        output, mask.clone(), ind, target.clone())
    assert torch.equal(old, new)                        # 逐位一致


def test_speed_focal_equivalence_when_unit_weight():
    g = torch.Generator().manual_seed(1)
    B, C, H, W, M = 2, 3, 6, 6, 12
    out = torch.sigmoid(torch.randn(B, C, H, W, generator=g)).clamp(1e-4, 1 - 1e-4)
    hm = (torch.rand(B, C, H, W, generator=g) > 0.95).float()
    ind = torch.stack([torch.randint(0, H * W, (M,), generator=g) for _ in range(B)])
    mask = (torch.rand(B, M, generator=g) > 0.3).long()
    cat = torch.stack([torch.randint(0, C, (M,), generator=g) for _ in range(B)])
    vel = torch.randn(B, M, 2, generator=g)

    old = FastFocalLoss()(out, hm, ind, mask, cat)
    new = SpeedWeightedFocalLoss(w_min=1.0, w_max=1.0)(out, hm, ind, mask, cat, vel)
    assert old.item() == pytest.approx(new.item(), rel=1e-6)


def test_speed_reg_weighted_scales_dynamic_up():
    """动态目标 w>1、静态 w<1: 同误差下加权 loss 介于两组之间且偏动态。"""
    B, D, H, W, M = 1, 4, 4, 4, 2
    output = torch.zeros(B, D, H, W)
    ind = torch.tensor([[0, 1]])
    mask = torch.ones(B, M).long()
    # 两目标同误差(target 全 0, pred 全 0 → loss 0)不行; 给 target 非零
    target = torch.zeros(B, M, D)
    target[0, 0, 0] = 1.0            # 目标0: 静态 (vel 0)
    target[0, 1, 0] = 1.0            # 目标1: 动态
    target[0, 1, 2] = 4.0            # vx=4 → s=4 → w 接近 w_max
    loss = SpeedWeightedRegLoss(w_min=0.5, w_max=1.5, v_cap=5.0, gamma=0.7)(
        output, mask, ind, target)
    # 手工核对: w0=0.5, w1=0.5+1.0*(4/5)^0.7≈1.348
    w1 = 0.5 + 1.0 * (4.0 / 5.0) ** 0.7
    manual = (1.0 * 0.5 + 1.0 * w1) / (0.5 + w1 + 1e-4)   # 分母含 epsilon, 同实现
    assert loss[0].item() == pytest.approx(manual, rel=1e-5)


def test_speed_reg_wmin_positive_guard():
    with pytest.raises(AssertionError):
        SpeedWeightedRegLoss(w_min=0.0)


# ---------------------------------------------------------------------------
# head: 4-cat target + flip vy 一致性 + predict 模板 + circle NMS
# ---------------------------------------------------------------------------
def _vel_head(**overrides):
    from pcdet.models.dense_heads import RadarNeXtCenterHead2DVelTrunk
    cfg = EasyDict(dict(
        NAME='RadarNeXtCenterHead2DVelTrunk',
        TASKS=[{'num_class': 1, 'class_names': ['Object']}],
        COMMON_HEADS={'reg': [2, 2], 'vel': [2, 2]},
        CODE_WEIGHTS=[1.0] * 4,
        WEIGHT=1.0,
        OUT_SIZE_FACTOR=2,
        SHARE_CONV_CHANNEL=64,
        INIT_BIAS=-2.19,
        SCORE_THRESHOLD=0.2,
        NMS_CONFIG=EasyDict(NMS_TYPE='circle', NMS_THRESH=1.3,
                            NMS_PRE_MAXSIZE=4096, NMS_POST_MAXSIZE=500),
        MAX_OBJS=50,
    ))
    cfg.update(overrides)
    grid_size = [200, 80, 1]
    pcr = [0.0, -20.0, -10.0, 200.0, 20.0, 10.0]
    head = RadarNeXtCenterHead2DVelTrunk(
        cfg, input_channels=8, num_class=1, class_names=['Object'],
        grid_size=grid_size, point_cloud_range=pcr)
    return head


def _one_gt(x, y, vx, vy, label=0):
    """10 列 gt 单目标 [x,y,z,l,w,h,rot,vx,vy,cls(1-based)]。"""
    return torch.tensor([[x, y, -1.0, 4.0, 2.0, 1.5, 0.3, vx, vy, label + 1]],
                        dtype=torch.float32)


def test_head_targets_4cat_and_flip_consistency():
    head = _vel_head()
    head.eval()
    gt = _one_gt(50.0, 5.0, 2.0, -1.0).unsqueeze(0)          # (1,1,10)
    hm, ab, ind, msk, ch, cat, gb = head.get_targets(gt)
    ab0 = ab[0][0, 0]                                        # (4,)
    assert ab0.shape[-1] == 4
    assert ab0[2].item() == pytest.approx(2.0)               # vx 直传
    assert ab0[3].item() == pytest.approx(-1.0)              # vy 直传
    assert msk[0][0, 0] == 1

    # x 轴镜像(y→-y, vy→-vy, 增强器已同步 vy): Δy 取反 + vy 取反, Δx/vx 不变
    gt_flip = _one_gt(50.0, -5.0, 2.0, 1.0).unsqueeze(0)
    _, ab_f, _, msk_f, _, _, _ = head.get_targets(gt_flip)
    abf = ab_f[0][0, 0]
    assert abf[0].item() == pytest.approx(ab0[0].item())     # Δx
    assert abf[1].item() == pytest.approx(-ab0[1].item())    # Δy
    assert abf[2].item() == pytest.approx(ab0[2].item())     # vx
    assert abf[3].item() == pytest.approx(-ab0[3].item())    # vy


def test_head_rejects_missing_velocity():
    head = _vel_head()
    gt8 = torch.tensor([[50.0, 5.0, -1.0, 4.0, 2.0, 1.5, 0.3, 1.0]]).unsqueeze(0)
    with pytest.raises(ValueError, match='USE_GT_VELOCITY'):
        head.get_targets(gt8)


def test_head_loss_keys_and_base_loss_wiring():
    """base 配置(无 SPEED_* 键): crit_reg/crit 保持旧类; loss 拆 loc/vel 两键。"""
    from pcdet.models.dense_heads.radarnext_losses import FastFocalLoss, RegLoss
    head = _vel_head()
    assert isinstance(head.crit, FastFocalLoss)
    assert isinstance(head.crit_reg, RegLoss)

    preds = head.tasks  # 只验 task 头键
    from pcdet.models.dense_heads.radarnext_center_head_trunk import TrunkSepHead
    assert isinstance(preds[0], TrunkSepHead)

    # loss_by_feat 冒烟: 随机 preds + 真 gt
    B, C = 1, 8
    spatial = torch.randn(B, C, 40, 100)
    gt = torch.cat([_one_gt(50.0, 5.0, 2.0, -1.0)] * B, dim=0).unsqueeze(0) \
        if B > 1 else _one_gt(50.0, 5.0, 2.0, -1.0).unsqueeze(0)
    head.train()
    batch = {'spatial_features_2d': spatial, 'gt_boxes': gt}
    head(batch)
    loss, tb = head.get_loss()
    assert '0_hm_loss' in tb and '0_loc_loss' in tb and '0_vel_loss' in tb
    assert torch.isfinite(loss)


def test_head_loss_weighted_wiring():
    """组1/组2 配置: SPEED_* 键注入对应加权 loss 类。"""
    from pcdet.models.dense_heads.radarnext_losses import (
        SpeedWeightedFocalLoss, SpeedWeightedRegLoss)
    head1 = _vel_head(SPEED_REG_WEIGHT=EasyDict(W_MIN=0.5, W_MAX=1.5, V_CAP=5.0, GAMMA=0.7))
    assert isinstance(head1.crit_reg, SpeedWeightedRegLoss)
    assert isinstance(head1.crit, FastFocalLoss)

    head2 = _vel_head(SPEED_REG_WEIGHT=EasyDict(W_MIN=0.5, W_MAX=1.5, V_CAP=5.0, GAMMA=0.7),
                      SPEED_HM_WEIGHT=EasyDict(W_MIN=0.5, W_MAX=1.5, V_CAP=5.0, GAMMA=0.7))
    assert isinstance(head2.crit_reg, SpeedWeightedRegLoss)
    assert isinstance(head2.crit, SpeedWeightedFocalLoss)


def test_head_predict_xyvxvy_and_global_circle_nms():
    """eval forward emits only XYVXVY and score, with no class/box fields."""
    head = _vel_head()
    head.eval()
    spatial = torch.randn(1, 8, 40, 100)
    with torch.no_grad():
        pred = head({'spatial_features_2d': spatial})['pred_dicts'][0]
    assert set(pred) == {'pred_xyvxvy', 'pred_scores'}
    assert pred['pred_xyvxvy'].shape[1] == 4
    assert pred['pred_scores'].shape[0] == pred['pred_xyvxvy'].shape[0]


def test_circle_nms_suppression_semantics():
    """circle NMS thresh 语义 = 距离平方: 1.5 m 内双峰保 1 个, 2.5 m 外保 2 个。"""
    from pcdet.models.model_utils.centernet_utils import _circle_nms
    dets = torch.tensor([[0.0, 0.0, 0.9],
                         [1.0, 0.0, 0.8],      # 距 1.0 m → 1.0 m² < 1.3 抑制
                         [2.5, 0.0, 0.7]])     # 距 2.5 m → 6.25 m² > 1.3 保留
    keep = _circle_nms(dets, min_radius=1.3)
    assert set(keep.tolist()) == {0, 2}


# ---------------------------------------------------------------------------
# velocity_ellipse NMS: 高分候选速度方向定长轴, 半轴 L/2 W/2,
# 归一化马氏平方 <= THRESH 抑制; 低速/非有限速度回退圆形(FALLBACK_RADIUS)
# ---------------------------------------------------------------------------
def _ve_dets(rows):
    """rows → (N,5) float32 [x, y, score, vx, vy]。"""
    return torch.tensor(rows, dtype=torch.float32)


def _ve_nms(rows, **kw):
    from pcdet.models.model_utils.centernet_utils import _velocity_ellipse_nms
    kw.setdefault('post_max_size', 83)
    return _velocity_ellipse_nms(_ve_dets(rows), **kw)


def test_velocity_ellipse_axis_aligned_suppression():
    """胜者速度沿 +x: 长半轴 2.5 / 短半轴 1.0 各方向分别判定抑制与保留。"""
    keep = _ve_nms([
        [0.0, 0.0, 0.90, 2.0, 0.0],
        [2.4, 0.0, 0.80, 2.0, 0.0],    # u=2.4 → (2.4/2.5)²=0.92 ≤ 1 抑制
        [2.6, 0.0, 0.70, 2.0, 0.0],    # u=2.6 → 1.08 > 1 保留
        [0.0, 1.1, 0.60, 2.0, 0.0],    # v=1.1 → 1.21 > 1 保留
        [0.0, 0.9, 0.50, 2.0, 0.0],    # v=0.9 → 0.81 ≤ 1 抑制
    ])
    assert set(keep.tolist()) == {0, 2, 3}


def test_velocity_ellipse_rotation_along_velocity_y():
    """胜者速度沿 +y: 长轴跟随旋转到 y 向, 原短轴落到 x 向。"""
    keep = _ve_nms([
        [0.0, 0.0, 0.90, 0.0, 2.0],
        [0.0, 2.4, 0.80, 0.0, 2.0],    # 沿速度方向 2.4 → 抑制
        [1.1, 0.0, 0.70, 0.0, 2.0],    # 垂直速度方向 1.1 → 保留
    ])
    assert set(keep.tolist()) == {0, 2}


def test_velocity_ellipse_rotation_diagonal_orthogonal():
    """45° 速度方向: 沿对角线远处抑制, 沿正交对角线近处保留。"""
    s = 2.4 / 2 ** 0.5   # 沿 (1,1)/√2 方向 2.4 m
    t11 = 1.1 / 2 ** 0.5  # 沿 (1,-1)/√2 正交方向 1.1 m
    keep = _ve_nms([
        [0.0, 0.0, 0.90, 1.0, 1.0],
        [s, s, 0.80, 1.0, 1.0],        # 长轴方向 2.4 → 抑制
        [t11, -t11, 0.70, 1.0, 1.0],   # 正交方向 1.1 → 保留
    ])
    assert set(keep.tolist()) == {0, 2}


def test_velocity_ellipse_low_speed_fallback_circle():
    """胜者 speed 0.3 < MIN_SPEED 0.5: 回退 r=1.0 圆形而非长轴椭圆。"""
    keep = _ve_nms([
        [0.0, 0.0, 0.90, 0.3, 0.0],
        [0.9, 0.0, 0.80, 1.0, 0.0],    # 距 0.9 → 0.81 ≤ 1.0² 抑制
        [2.0, 0.0, 0.70, 1.0, 0.0],    # 椭圆本会抑制(2.0<2.5), 回退圆 2.0>1.0 → 保留
        [0.0, 6.0, 0.60, 1.0, 0.0],    # 远处独立保留(不落入任何胜者抑制域)
    ])
    assert set(keep.tolist()) == {0, 2, 3}


def test_velocity_ellipse_nonfinite_velocity_fallback():
    """NaN / Inf 速度: 均回退圆形, 长轴不生效。"""
    for bad_v in (float('nan'), float('inf')):
        keep = _ve_nms([
            [0.0, 0.0, 0.90, bad_v, 0.0],
            [0.9, 0.0, 0.80, 1.0, 0.0],    # 距 0.9 → 抑制
            [2.0, 0.0, 0.70, 1.0, 0.0],    # 椭圆本会抑制, 回退后保留
        ])
        assert set(keep.tolist()) == {0, 2}, f'bad_v={bad_v}'


def test_velocity_ellipse_boundary_inclusive():
    """边界含等号: 椭圆 d²=thresh 与回退圆 dist²=r² 恰好相等均抑制。"""
    keep_ell = _ve_nms([
        [0.0, 0.0, 0.90, 2.0, 0.0],
        [2.5, 0.0, 0.80, 2.0, 0.0],    # u=2.5 → d²=1.0 == thresh → 抑制
    ])
    assert keep_ell.tolist() == [0]

    keep_circ = _ve_nms([
        [0.0, 0.0, 0.90, 0.3, 0.0],
        [1.0, 0.0, 0.80, 1.0, 0.0],    # dist²=1.0 == 1.0² → 抑制
    ])
    assert keep_circ.tolist() == [0]


def test_velocity_ellipse_empty_input():
    """空输入: 返回空 keep 张量。"""
    from pcdet.models.model_utils.centernet_utils import _velocity_ellipse_nms
    keep = _velocity_ellipse_nms(torch.zeros(0, 5))
    assert keep.numel() == 0


def test_velocity_ellipse_order_and_post_max_size():
    """远距互不抑制: keep 按分数降序, post_max_size 截断。"""
    rows = [[i * 10.0, 0.0, 0.9 - 0.1 * i, 2.0, 0.0] for i in range(4)]
    keep_all = _ve_nms(rows, post_max_size=83)
    assert keep_all.tolist() == [0, 1, 2, 3]
    keep_cap = _ve_nms(rows, post_max_size=2)
    assert keep_cap.tolist() == [0, 1]


def test_velocity_ellipse_invalid_position_filtered_and_index_mapped():
    """非法位置(非有限 x/y)直接筛掉: 不保留也不当方向决定者, keep 映射回原索引。"""
    keep = _ve_nms([
        [0.0, 0.0, 0.90, 2.0, 0.0],         # idx0 胜者
        [float('nan'), 5.0, 0.95, 2.0, 0.0],  # idx1 分数最高但位置非法 → 筛掉
        [0.5, 0.0, 0.80, 2.0, 0.0],         # idx2 被 idx0 椭圆抑制
        [10.0, 10.0, 0.70, 2.0, 0.0],       # idx3 保留
    ])
    assert set(keep.tolist()) == {0, 3}


def test_velocity_ellipse_param_validation():
    """非法参数明确 ValueError。"""
    with pytest.raises(ValueError, match='NMS_ELLIPSE_LENGTH'):
        _ve_nms([[0.0, 0.0, 0.9, 2.0, 0.0]], ellipse_length=0.0)
    with pytest.raises(ValueError, match='NMS_ELLIPSE_WIDTH'):
        _ve_nms([[0.0, 0.0, 0.9, 2.0, 0.0]], ellipse_width=-1.0)
    with pytest.raises(ValueError, match='NMS_ELLIPSE_THRESH'):
        _ve_nms([[0.0, 0.0, 0.9, 2.0, 0.0]], thresh=0.0)
    with pytest.raises(ValueError, match='NMS_ELLIPSE_MIN_SPEED'):
        _ve_nms([[0.0, 0.0, 0.9, 2.0, 0.0]], min_speed=-0.1)
    with pytest.raises(ValueError, match='NMS_ELLIPSE_FALLBACK_RADIUS'):
        _ve_nms([[0.0, 0.0, 0.9, 2.0, 0.0]], fallback_radius=0.0)


def test_head_predict_velocity_ellipse_contract():
    """NMS_TYPE=velocity_ellipse: eval 输出契约不变(仅 XYVXVY+score, 4 列)。"""
    head = _vel_head(NMS_CONFIG=EasyDict(
        NMS_TYPE='velocity_ellipse', NMS_THRESH=1.3,
        NMS_ELLIPSE_LENGTH=5.0, NMS_ELLIPSE_WIDTH=2.0, NMS_ELLIPSE_THRESH=1.0,
        NMS_ELLIPSE_MIN_SPEED=0.5, NMS_ELLIPSE_FALLBACK_RADIUS=1.0,
        NMS_PRE_MAXSIZE=4096, NMS_POST_MAXSIZE=500))
    head.eval()
    spatial = torch.randn(1, 8, 40, 100)
    with torch.no_grad():
        pred = head({'spatial_features_2d': spatial})['pred_dicts'][0]
    assert set(pred) == {'pred_xyvxvy', 'pred_scores'}
    assert pred['pred_xyvxvy'].shape[1] == 4
    assert pred['pred_scores'].shape[0] == pred['pred_xyvxvy'].shape[0]


def test_head_velocity_ellipse_dispatches_new_nms(monkeypatch):
    """NMS_TYPE=velocity_ellipse 时 post_processing 分派新核: dets 5 列+参数透传。"""
    from pcdet.models.model_utils import centernet_utils
    head = _vel_head(SCORE_THRESHOLD=0.1, NMS_CONFIG=EasyDict(
        NMS_TYPE='velocity_ellipse', NMS_THRESH=1.3,
        NMS_ELLIPSE_LENGTH=5.0, NMS_ELLIPSE_WIDTH=2.0, NMS_ELLIPSE_THRESH=1.0,
        NMS_ELLIPSE_MIN_SPEED=0.5, NMS_ELLIPSE_FALLBACK_RADIUS=1.0,
        NMS_PRE_MAXSIZE=4096, NMS_POST_MAXSIZE=500))
    head.eval()
    seen = {}

    def _spy(dets, **kw):
        seen['ncols'] = tuple(dets.shape)[1]
        seen['kw'] = kw
        return torch.arange(dets.shape[0])

    monkeypatch.setattr(centernet_utils, '_velocity_ellipse_nms', _spy)
    spatial = torch.ones(1, 8, 40, 100)   # 常数输入 → sigmoid 全 cell 超阈值, NMS 必被调用
    with torch.no_grad():
        head({'spatial_features_2d': spatial})
    assert seen.get('ncols') == 5                       # [x, y, score, vx, vy]
    assert seen['kw']['ellipse_length'] == 5.0
    assert seen['kw']['ellipse_width'] == 2.0
    assert seen['kw']['thresh'] == 1.0
    assert seen['kw']['min_speed'] == 0.5
    assert seen['kw']['fallback_radius'] == 1.0
    assert seen['kw']['post_max_size'] == 500


def test_head_circle_type_keeps_old_path(monkeypatch):
    """NMS_TYPE 缺省/circle: 仍走 _circle_nms, 不触碰新核。"""
    from pcdet.models.model_utils import centernet_utils
    head = _vel_head(SCORE_THRESHOLD=0.1)
    head.eval()
    seen = {}
    orig_circle = centernet_utils._circle_nms

    def _spy_circle(boxes, min_radius, **kw):
        seen['circle'] = boxes.shape[1]
        return orig_circle(boxes, min_radius, **kw)

    def _fail_ve(*a, **kw):
        raise AssertionError('circle 路径不应调用 velocity_ellipse 核')

    monkeypatch.setattr(centernet_utils, '_circle_nms', _spy_circle)
    monkeypatch.setattr(centernet_utils, '_velocity_ellipse_nms', _fail_ve)
    spatial = torch.ones(1, 8, 40, 100)
    with torch.no_grad():
        head({'spatial_features_2d': spatial})
    assert seen.get('circle') == 3


def test_velocity_ellipse_zero_speed_with_zero_threshold():
    """
    零速边界: min_speed=0 时仍回退圆形, 不发生除零
    """
    assert _ve_nms([[0., 0., .9, 0., 0.], [2., 0., .8, 1., 0.]], min_speed=0.).tolist() == [0, 1]


def test_velocity_ellipse_nonfinite_scores_filtered():
    """
    异常分数过滤: 非有限分数不参与排序与抑制
    """
    assert _ve_nms([[0., 0., float('nan'), 1., 0.], [0., 0., .8, 1., 0.],
                    [5., 0., float('inf'), 1., 0.]]).tolist() == [1]


def test_velocity_ellipse_threshold_one_point_five():
    """
    门限1.5: 长短轴边界内抑制, 边界外保留
    """
    for x, y in [(3.0, 0.0), (0.0, 1.2)]:
        rows = [[0., 0., .9, 2., 0.], [x, y, .8, 2., 0.]]
        assert _ve_nms(rows, thresh=1.0).tolist() == [0, 1]
        assert _ve_nms(rows, thresh=1.5).tolist() == [0]
    for x, y in [(3.1, 0.0), (0.0, 1.25)]:
        assert _ve_nms([[0., 0., .9, 2., 0.], [x, y, .8, 2., 0.]], thresh=1.5).tolist() == [0, 1]
