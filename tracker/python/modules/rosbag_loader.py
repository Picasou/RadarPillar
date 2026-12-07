"""548 rosbag 会话 → checker_py 帧适配加载器.

点云解码复用 AUTOSIL Rosbag2Loader (Code/core/load/rosbag2_loader.py),
主话题 /ars548/detections (20Hz, PointCloud2) 先重采样到 100ms 网格
(每槽一条最近邻帧, 与原生 0100/0200/GT/2021 十赫兹帧轴一致, 不输出
双倍帧); ego 车速/横摆角速度取会话 radar.default/2021.00000.bin 的
Raw_Vdd 记录 (~100ms/条), 按网格序号对齐; 全程不读写 0100/0101 bin.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np

from . import loader as _bin_loader
from tracker.python.schemas import FRAME, FRAMEs, GTs, Objs, PT, PTs, VDD, VDS

# AUTOSIL Code 包根 (rosbag2_loader + config/rosbag2/*.msg 所在); 仅 rosbag 路径注入
AUTOSIL_CODE_ROOT = '/mnt/d/Code/AUTOSIL'
DET_TOPIC = '/ars548/detections'    # 主话题: 帧轴与点云唯一来源
VDD_PERIOD_S = 0.1                  # 输出帧轴周期: 原生会话各流 (0100/0200/GT/2021) 均 100ms/帧


def _import_rosbag2_loader(root: str = AUTOSIL_CODE_ROOT):
    """
    AUTOSIL rosbag2_loader 惰性导入: 注入 Code 包根后返回模块 (bin 路径零依赖)
    """
    if root not in sys.path:
        sys.path.insert(0, root)
    from Code.core.load import rosbag2_loader
    return rosbag2_loader


class RosbagLoader(_bin_loader.Loader):
    """
    in : 548 会话目录 (ros2bag/ + radar.default/2021|2031 + gt.default)
    out: FRAMEs (pts←rosbag detections; vdd/gts←2021/GT bin 按帧序对齐; objs 恒空)

    DATA.rosbag_native_hz 决定输出帧轴:
      10 = 重采样到 100ms 网格, 帧数与原生 GT/2021 流一致 (训练同源口径, 默认)
      20 = 原始 rosbag 帧序直出; VDD(10Hz) 按 i//2 分频对齐, 需同步 RUN.vds.cycle_s=0.05
    """

    def getframes(self, path: str) -> FRAMEs:
        r2l = _import_rosbag2_loader()
        bag_dir = os.path.join(path, 'ros2bag')
        if not os.path.isdir(bag_dir):
            raise FileNotFoundError(f'[rosbag_loader] 会话缺 ros2bag 目录: {bag_dir}')

        session = r2l.Rosbag2Loader([bag_dir], {DET_TOPIC: 'radar_point'}).load()
        if not session.frames:
            return FRAMEs(num=0, Lst=[])

        data_path = os.path.join(path, self.relpath)
        vds = self.getvds(path)
        vdd_list = self._load_VDD(data_path)
        gts_list = self._load_GTs(data_path)
        delay = self.cfg.RUN.delay    # 与 bin 路径同语义: 点云配 vdd[网格序-delay]
        native_hz = int(getattr(self.cfg.DATA, 'rosbag_native_hz', 10))
        if native_hz not in (10, 20):
            raise ValueError(f'DATA.rosbag_native_hz 须为 10 或 20, got {native_hz}')

        if native_hz == 20:
            # 原始 20Hz 直出: 不重采样, 不向原生流收敛; 帧号 = rosbag 帧序 0..n-1
            picked = list(enumerate(session.frames))
            print(f'[rosbag] {len(session.frames)}@{session.frame_rate_hz:.0f}Hz -> 直出 {len(picked)} 帧')
        else:
            # 20Hz rosbag 帧轴 → 100ms 网格 (每槽一条), 帧数收敛到原生流 (GT/2021) 条数
            picked = self.resample_100ms(session.frames)
            if picked and picked[0][0] != 0:
                # 首帧落槽 >0 (如首帧 ts 51ms 归槽 1): 同步起录前提下整轴回退, 保 k 与 GT/2021 序号同基
                k0 = picked[0][0]
                warnings.warn(f'[rosbag_loader] 网格首槽 k={k0} 非零, 整轴回退 {k0} 槽对齐原生流序号',
                              RuntimeWarning, stacklevel=2)
                picked = [(k - k0, rf) for k, rf in picked]
            n_target = self.native_frame_count(len(gts_list), len(vdd_list))
            picked = self.fit_native_count(picked, n_target)
            print(f'[rosbag] {len(session.frames)}@{session.frame_rate_hz:.0f}Hz -> 100ms {len(picked)} 帧 (GT={len(gts_list)} VDD={len(vdd_list)})')

        # 对齐前提: rosbag 首帧 ≈ 2021/GT 流起始 (同一 AUTOSIL 采集会话同步起录)
        frames = []
        for i, (k, rf) in enumerate(picked):
            arr = (self._radar_points(rf, r2l.ROSBAG2_RADAR_POINT_FIELDS)
                   if rf is not None else None)
            if native_hz == 20:
                # VDD 只有 ~10Hz (每 2 帧一条), 20Hz 帧轴上按 i//2 索引; GT 同理按需降频取
                j = i // 2 - delay
                gt = gts_list[i // 2] if (i // 2) < len(gts_list) else GTs(num=0, Lst=[])
            else:
                j = k - delay
                gt = gts_list[k] if 0 <= k < len(gts_list) else GTs(num=0, Lst=[])
            frames.append(FRAME(
                gts=gt,
                pts=self._to_pts(arr, vds),
                vdd=(vdd_list[j] if 0 <= j < len(vdd_list)
                     else VDD(speed_ms=0.0, yaw_rate=0.0, gear=0)),
                objs=Objs(),
                frame_cnt=k,
            ))
        return FRAMEs(num=len(frames), Lst=frames)

    # ---- 100ms 网格重采样 (纯函数, 供单测) ----

    @staticmethod
    def resample_100ms(frames: list) -> list[tuple[int, dict]]:
        """
        20Hz 帧轴重采样: 每个 round(ts/100ms) 网格槽保留一条距槽边界最近的帧
        """
        best: dict[int, tuple[float, dict]] = {}
        grid_ms = 1000.0 * VDD_PERIOD_S    # 100ms 网格周期 (ms)
        for rf in frames:
            ts_ms = float(rf['timestamp'])
            k = int(round(ts_ms / grid_ms))
            dev = abs(ts_ms - k * grid_ms)
            if k not in best or dev < best[k][0]:
                best[k] = (dev, rf)
        return [(k, best[k][1]) for k in sorted(best)]

    @staticmethod
    def native_frame_count(n_gts: int, n_vdd: int) -> int | None:
        """
        原生帧数基准: GT/2021 流条数 (两者皆备取较小; 均缺失返回 None 不约束)
        """
        cands = [n for n in (n_gts, n_vdd) if n > 0]
        return min(cands) if cands else None

    @staticmethod
    def fit_native_count(picked: list[tuple[int, dict]], n_target: int | None) -> list[tuple[int, dict]]:
        """
        网格帧列收敛到原生帧数: 超出截尾, 缺失尾部补空槽 (k 延续, 帧字典置 None 由调用侧落空点云)
        """
        if n_target is None:
            return picked
        out = list(picked[:n_target])
        if len(out) < n_target:
            warnings.warn(f'[rosbag_loader] 网格帧 {len(picked)} 少于原生流 {n_target}, '
                          f'尾部 {n_target - len(picked)} 帧按空点云补齐',
                          RuntimeWarning, stacklevel=2)
            last_k = out[-1][0] if out else -1
            out += [(last_k + 1 + i, None) for i in range(n_target - len(out))]
        return out

    @staticmethod
    def _radar_points(rf: dict, fields: tuple) -> np.ndarray:
        """
        rosbag 帧字典取主路点云数组: 按 dtype 字段集唯一命中 (normalize 后键名动态)
        """
        for v in rf.values():
            if hasattr(v, 'dtype') and v.dtype.names == fields:
                return v
        raise KeyError('[rosbag_loader] rosbag 帧内未找到雷达点云数组 (dtype 不匹配)')

    @staticmethod
    def _to_pts(arr: np.ndarray, vds: VDS) -> PTs:
        """
        点云数组 → PTs: 极坐标→直角与 bin 路径 _load_PTs 同口径 (z 加安装高度)
        """
        if arr is None:
            return PTs(num=0, Lst=[])   # 网格补齐帧: 无点云
        n = int(arr.shape[0])
        if n == 0:
            return PTs(num=0, Lst=[])
        r = arr['range_m']
        theta = arr['ang_rad']
        phi = arr['elv_rad']
        cos_phi = np.cos(phi)
        x = r * cos_phi * np.cos(theta)
        y = r * cos_phi * np.sin(theta)
        z = r * np.sin(phi) + vds.z_pos_m
        # rcs/snr 保留 rosbag 浮点原值 (bin 路径受整型量化, 此处不损失); 其余为真整数字段
        lst = [PT(
            beam=int(arr['beam'][m]),
            extra_cnt=int(arr['extra_cnt'][m]),
            exist_confidence=int(arr['exist_confidence'][m]),
            doppler_anti_amb_confi=int(arr['doppler_anti_amb_confi'][m]),
            id=int(arr['id'][m]),
            flags=int(arr['flags'][m]),
            rcs=float(arr['rcs'][m]),
            snr=float(arr['snr'][m]),
            frame=int(arr['frame'][m]),
            range_m=float(r[m]),
            ang_rad=float(theta[m]),
            elv_rad=float(phi[m]),
            doppler_mps=float(arr['doppler_mps'][m]),
            x_m=float(x[m]),
            y_m=float(y[m]),
            z_m=float(z[m]),
        ) for m in range(n)]
        return PTs(num=n, Lst=lst)
