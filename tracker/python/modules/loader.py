from __future__ import annotations
import os
import warnings
import numpy as np

from tracker.python.schemas import (Cfg, VDS, VDD, PT, PTs, GT, GTs,
                      Obj, Objs, FRAME, FRAMEs)
from tracker.python.utils.rw_struct import (struct_read,
                              Raw_DetHead, Raw_Det,
                              Raw_TrkHead, Raw_Trk,
                              Raw_Vdd, Raw_Vds)
from tracker.python.utils.common import c_state_compensate

# AUTOSIL GT_RADAR_TARGET v2.0 bin 布局 (头 8B + 记录 27B 紧凑无 pad, 标度 ×0.01)
_GT_HEAD_DTYPE = np.dtype([('version', '<u2'), ('frame_cnt', '<u2'),
                           ('trk_num', '<u2'), ('reserved', '<u2')])
_GT_REC_DTYPE = np.dtype([('id', '<u2'), ('x', '<i2'), ('y', '<i2'), ('z', '<i2'),
                          ('vx', '<i2'), ('vy', '<i2'), ('heading', '<i2'),
                          ('width', '<u2'), ('length', '<u2'), ('height', '<u2'),
                          ('type', 'u1'), ('type_confi', 'u1'), ('is_ghost', 'u1'),
                          ('is_unpassable', 'u1'), ('is_attention', 'u1'),
                          ('point_count', 'u1'), ('point_quality', 'u1')])



class Loader:
    """
    in : 数据目录 path (含 radar.default/0100|0101|0200|0201|2021|2031 bin)
    out: FRAMEs (逐帧 gts/pts/vdd/objs), VDS (静态参数)
    """

    def __init__(self, cfg: Cfg) -> None:
        self.cfg = cfg
        self.relpath = 'radar.default'
        # GT 布局可配: 目录/头/记录名 (默认沿用源格式)
        self.gt_dir = cfg.DATA.gt_dir
        self.gt_head = cfg.DATA.gt_head
        self.gt_rec = cfg.DATA.gt_rec

    # ---- 公共接口 ----

    def getframes(self, path: str) -> FRAMEs:
        data_path = os.path.join(path, self.relpath)
        vds = self.getvds(path)
        pts_list, cnt_list = self._load_PTs(data_path, vds)
        gts_list = self._load_GTs(data_path)
        vdd_list = self._load_VDD(data_path)
        objs_list = self._load_objs(data_path, vds)

        # 点云帧数为唯一基准: 0200/0201 输入流与回灌输出同文件, 历史残留会变短, 不得参与定帧数
        n = len(pts_list)
        if n != len(vdd_list) or n != len(objs_list):
            warnings.warn(
                f"[loader] 帧级长度不一致, 以点云 {n} 帧为准, 短流后段补空 "
                f"(pts={len(pts_list)}, vdd={len(vdd_list)}, objs={len(objs_list)})",
                RuntimeWarning, stacklevel=2
            )

        frames = []
        delay = self.cfg.RUN.delay   # 雷达滞后帧数: 点云 i 配 vdd[i-delay] (对齐 ego 环形缓冲 use_idx)
        for i in range(n):
            j = i - delay
            frame = FRAME(
                gts=gts_list[i] if i < len(gts_list) else GTs(num=0, Lst=[]),
                pts=pts_list[i],
                vdd=vdd_list[j] if 0 <= j < len(vdd_list) else VDD(speed_ms=0.0, yaw_rate=0.0, gear=0),
                objs=objs_list[i] if i < len(objs_list) else Objs(),
                frame_cnt=cnt_list[i] if i < len(cnt_list) else 0
            )
            frames.append(frame)
        return FRAMEs(num=len(frames), Lst=frames)

    def getvds(self, path: str) -> VDS:
        data_path = os.path.join(path, self.relpath)
        vds_file = self._find_vds_file(data_path)
        if vds_file is not None:
            return self._load_vds(vds_file)
        return self._vds_from_cfg()

    def has_gt(self, path: str) -> bool:
        """
        GT 存在性: 配置 GT 目录下头/记录齐备 → True (评估只对有 GT 序列生效)
        """
        gt_dir = os.path.join(path, self.gt_dir)
        return (os.path.exists(os.path.join(gt_dir, self.gt_head))
                and os.path.exists(os.path.join(gt_dir, self.gt_rec)))

    # ---- 内部方法 ----

    def _load_PTs(self, path: str, vds: VDS) -> tuple[list[PTs], list[int]]:
        """
        点云加载: (逐帧 PTs, 源 0100 头绝对帧号) 双列输出
        """
        file_0100 = os.path.join(path, '0100.00000.bin')
        file_0101 = os.path.join(path, '0101.00000.bin')
        if not os.path.exists(file_0100) or not os.path.exists(file_0101):
            return [], []

        det_head_list = struct_read(file_0100, Raw_DetHead)
        det_list = struct_read(file_0101, Raw_Det)

        z_pos = vds.z_pos_m
        pts_list, cnt_list = [], []
        offset, limit = 0, len(det_list)
        for head in det_head_list:
            num = head.det_num
            if offset + num > limit:
                num = limit - offset
            if num < 0:
                break
            pts = []
            for j in range(num):
                d = det_list[offset + j]
                r     = d.range / 100
                theta = np.radians(d.azimuth / 100)
                phi   = np.radians(d.elevation / 100)
                cos_phi = np.cos(phi)
                pt = PT(
                    beam=d.beam,
                    extra_cnt=d.extra_cnt,
                    exist_confidence=d.exist_confi,
                    doppler_anti_amb_confi=d.doppler_anti_amb_confi,
                    id=d.id,
                    flags=d.flags,
                    rcs=d.rcs,
                    snr=d.snr,
                    frame=d.frame,
                    range_m=r,
                    ang_rad=theta,
                    elv_rad=phi,
                    doppler_mps=d.doppler / 100,
                    x_m=r * cos_phi * np.cos(theta),
                    y_m=r * cos_phi * np.sin(theta),
                    z_m=r * np.sin(phi) + z_pos,
                )
                pts.append(pt)
            pts_list.append(PTs(num=len(pts), Lst=pts))
            cnt_list.append(head.frame_cnt)
            offset += head.det_num
        return pts_list, cnt_list

    def _load_objs(self, path: str, vds: VDS) -> list[Objs]:
        file_0200 = os.path.join(path, '0200.00000.bin')
        file_0201 = os.path.join(path, '0201.00000.bin')
        if not os.path.exists(file_0200) or not os.path.exists(file_0201):
            return []

        trk_head_list = struct_read(file_0200, Raw_TrkHead)
        trk_list = struct_read(file_0201, Raw_Trk)

        vdd_path = os.path.join(path, '2021.00000.bin')
        vdd_raw_list = struct_read(vdd_path, Raw_Vdd) if os.path.exists(vdd_path) else []

        objs_list = []
        offset, limit = 0, len(trk_list)
        for frame_i, head in enumerate(trk_head_list):
            num = head.trk_num
            if offset + num > limit:
                num = limit - offset
            if num < 0:
                break

            cycle_s = vds.cycle_s
            v_raw = vdd_raw_list[frame_i] if frame_i < len(vdd_raw_list) else None
            v = VDD(
                speed_ms=v_raw.hostVelocity_mps,
                yaw_rate=v_raw.vehicleYawRate_radps,
                gear=v_raw.driveGearEngaged,
            ) if v_raw is not None else None

            objs = []
            for j in range(num):
                t = trk_list[offset + j]
                x, y, vx, vy = c_state_compensate(
                    t.x_m / 100.0, t.y_m / 100.0,
                    t.vx_mps / 100.0, t.vy_mps / 100.0,
                    v, cycle_s
                )
                objs.append(Obj(
                    id=t.id,
                    x=x, y=y, vx=vx, vy=vy,
                    z=t.z_m / 100.0,
                    length=t.length_m / 100.0,
                    width=t.width_m / 100.0,
                    height=t.height_m / 100.0,
                    heading=t.heading_deg / 100.0,
                    type=t.type,
                    isghost=0,
                    ispassable=0,
                ))
            objs_list.append(Objs(num=len(objs), Lst=objs))
            offset += head.trk_num
        return objs_list

    def _load_GTs(self, path: str) -> list[GTs]:
        """
        GT 加载: 配置 GT 目录下头+记录 (DATA.gt_dir/gt_head/gt_rec); 无标注 -> warning + 空 (评估由 has_gt 拦截)
        """
        gt_dir = os.path.join(os.path.dirname(path), self.gt_dir)
        f_head = os.path.join(gt_dir, self.gt_head)
        f_rec = os.path.join(gt_dir, self.gt_rec)
        if not (os.path.exists(f_head) and os.path.exists(f_rec)):
            warnings.warn(f"[loader] 无 GT 标注 ({gt_dir}), 该序列不参与评估",
                          RuntimeWarning, stacklevel=2)
            return []

        heads = np.frombuffer(open(f_head, 'rb').read(), dtype=_GT_HEAD_DTYPE)
        data = open(f_rec, 'rb').read()
        rec_n = sum(int(h['trk_num']) for h in heads)
        if rec_n == 0:
            recs = np.zeros(0, dtype=_GT_REC_DTYPE)
        else:
            # 布局自适应: 27B 紧凑 / 28B 旧格式(尾部 1B pad, DATASETv1), stride 由头内 trk_num 总和推定
            stride = len(data) / rec_n
            assert stride in (27.0, 28.0) and rec_n * int(stride) == len(data), \
                f"[loader] GT 记录布局非 27/28B: {f_rec} ({stride:.2f} B/rec)"
            if int(stride) == 28:
                raw = np.frombuffer(data, dtype=np.uint8).reshape(rec_n, 28)[:, :27]
                data = np.ascontiguousarray(raw).tobytes()
            recs = np.frombuffer(data, dtype=_GT_REC_DTYPE)

        gts_list = []
        offset, limit = 0, len(recs)
        for head in heads:
            num = int(head['trk_num'])
            if offset + num > limit:
                num = limit - offset
            if num < 0:
                break
            gts = []
            for j in range(num):
                r = recs[offset + j]
                gts.append(GT(
                    id=int(r['id']),
                    x=r['x'] * 0.01, y=r['y'] * 0.01, z=r['z'] * 0.01,
                    vx=r['vx'] * 0.01, vy=r['vy'] * 0.01,
                    length=r['length'] * 0.01, width=r['width'] * 0.01,
                    height=r['height'] * 0.01, heading=r['heading'] * 0.01,
                    type=int(r['type']), type_confi=int(r['type_confi']),
                    isghost=int(r['is_ghost']), ispassable=1 - int(r['is_unpassable']),
                    is_attention=int(r['is_attention']),
                    point_count=int(r['point_count']),
                    point_quality=int(r['point_quality']),
                ))
            gts_list.append(GTs(num=len(gts), Lst=gts))
            offset += int(head['trk_num'])
        return gts_list

    def _load_VDD(self, path: str) -> list[VDD]:
        file_2021 = os.path.join(path, '2021.00000.bin')
        if not os.path.exists(file_2021):
            return []
        vdd_raw_list = struct_read(file_2021, Raw_Vdd)
        return [VDD(speed_ms=b.hostVelocity_mps,
                    yaw_rate=b.vehicleYawRate_radps,
                    gear=b.driveGearEngaged)
                for b in vdd_raw_list]

    def _find_vds_file(self, path: str):
        vds_file = os.path.join(path, '2031.00000.bin')
        return vds_file if os.path.exists(vds_file) else None

    def _load_vds(self, vds_file) -> VDS:
        vds_raw_list = struct_read(vds_file, Raw_Vds, 1)
        if not vds_raw_list:
            return self._vds_from_cfg()
        b = vds_raw_list[0]
        return VDS(
            wheelbase_m=b.wheelbase_m,
            x_pos_m=b.xpos,
            y_pos_m=b.ypos,
            z_pos_m=b.zpos,
            rotation_rad=b.rotation,
            cycle_s=0.1,
            oritation=b.orientation
        )

    def _vds_from_cfg(self) -> VDS:
        v = self.cfg.RUN.vds
        return VDS(
            wheelbase_m=v.wheelbase_m,
            x_pos_m=v.x_pos_m,
            y_pos_m=v.y_pos_m,
            z_pos_m=v.z_pos_m,
            rotation_rad=0.0,
            cycle_s=v.cycle_s,
            oritation=0,
        )