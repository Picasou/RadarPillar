"""rosbag_loader 100ms 网格重采样单测: 20Hz 折叠/最近邻选帧/原生帧数收敛/补齐与空点云."""
import os
import sys
import warnings

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tracker.checker_py.rosbag_loader import RosbagLoader
from tracker.checker_py.schemas import VDS


def _vds():
    return VDS(wheelbase_m=4.5, x_pos_m=0.0, y_pos_m=0.0, z_pos_m=1.2,
               rotation_rad=0.0, cycle_s=0.1, oritation=0)


def _frames(ts_list):
    """合成 rosbag 帧字典: 只带 timestamp (重采样纯函数唯一消费字段)"""
    return [{'timestamp': t, 'marker': i} for i, t in enumerate(ts_list)]


# 实测 548 会话首段时间戳 (20.003Hz): 0.0, 53.14, 92.5, 162.46, 198.9, 251.36 ...
TS_548_HEAD = [0.0, 53.14, 92.5, 162.46, 198.9, 251.36, 295.2, 351.7,
               400.1, 452.8, 495.3, 553.0]


class TestResample100ms:
    def test_20hz_collapsed_to_one_per_slot(self):
        picked = RosbagLoader.resample_100ms(_frames(TS_548_HEAD))
        ks = [k for k, _rf in picked]
        assert len(ks) == len(set(ks))                      # 每槽至多一帧 (无双倍帧)
        assert ks == sorted(ks)                             # 槽序单调
        assert ks == [0, 1, 2, 3, 4, 5, 6]                  # 12 帧 @20Hz -> 7 槽

    def test_nearest_to_grid_boundary_wins(self):
        picked = dict(RosbagLoader.resample_100ms(_frames(TS_548_HEAD)))
        assert picked[1]['timestamp'] == 92.5               # |92.5-100|=7.5 胜 |53-100|=47
        assert picked[2]['timestamp'] == 198.9              # |198.9-200|=1.1 胜 |162.46-200|
        assert picked[3]['timestamp'] == 295.2              # |295.2-300|=4.8 胜 |251.36-300|
        assert picked[5]['timestamp'] == 495.3

    def test_10hz_passthrough_identity(self):
        ts = [float(i) * 100.0 for i in range(8)]
        picked = RosbagLoader.resample_100ms(_frames(ts))
        assert [k for k, _rf in picked] == list(range(8))
        assert [rf['timestamp'] for _k, rf in picked] == ts

    def test_empty_frames(self):
        assert RosbagLoader.resample_100ms([]) == []


class TestNativeFrameCount:
    def test_none_when_no_native_streams(self):
        assert RosbagLoader.native_frame_count(0, 0) is None

    def test_min_when_both_present(self):
        assert RosbagLoader.native_frame_count(708, 708) == 708
        assert RosbagLoader.native_frame_count(709, 708) == 708
        assert RosbagLoader.native_frame_count(0, 631) == 631

    def test_single_stream(self):
        assert RosbagLoader.native_frame_count(504, 0) == 504


class TestFitNativeCount:
    def _picked(self, n, k0=0):
        return [(k0 + i, {'timestamp': float(k0 + i) * 100.0}) for i in range(n)]

    def test_truncate_to_native(self):
        out = RosbagLoader.fit_native_count(self._picked(709), 708)   # 实测: 网格 709 槽 vs 原生 708
        assert len(out) == 708
        assert out[-1][0] == 707                                    # 截掉尾槽, 帧数与原生一致

    def test_no_constraint_when_none(self):
        p = self._picked(12)
        assert RosbagLoader.fit_native_count(p, None) == p

    def test_pad_tail_with_empty_slots(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            out = RosbagLoader.fit_native_count(self._picked(706), 708)
        assert len(out) == 708
        assert [k for k, _rf in out] == list(range(708))            # k 连续无洞
        assert all(rf is None for _k, rf in out[706:])              # 补齐帧无点云
        assert any('少于原生流' in str(x.message) for x in w)

    def test_exact_length_untouched(self):
        p = self._picked(504)
        assert RosbagLoader.fit_native_count(p, 504) == p


class TestEmptyPtsGuard:
    def test_to_pts_none_gives_empty(self):
        pts = RosbagLoader._to_pts(None, _vds())
        assert pts.num == 0 and pts.Lst == []
