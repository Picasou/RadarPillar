"""轨迹管理: 航迹集合的创建/删除/输出 (存在概率记分 + 上桌锁存)."""
from __future__ import annotations

import numpy as np

from tracker.python.schemas import Cfg, Trk, TrkHistory
from tracker.python.utils.common import wrap180

PROB_INIT = 55    # 存在概率出生分
PROB_GAIN = 10    # 量测到加分/帧
PROB_LOSS = 15    # 断粮扣分/帧

_MERGE_MIN_SPEED = 0.5  # 航向退化阈值 (m/s): 低速速度航向无定义, 回退 heading_deg 字段


class TrackerManager:
    """
    in : Matches, trks, cycle_s
    out: 原地维护 trks
            create: 未关联观测 → 新航迹 (近距抑制 + ID 1-100 最小空闲, 满则告警丢弃)
            delete: 断粮满 death_heat 帧 / 中心出界 剔除
            merge : 中心距 < merge_dist 的重复航迹合并 (优者留)
            output: 存在概率记分 + 三条件满足锁存输出标志 (obstacle_prob)
    """

    _pool_warned = False      # 类级: ID 池满只提示一次
    _pool_dropped = 0         # 类级: 累计丢弃观测数

    def __init__(self, cfg: Cfg) -> None:
        self.birth_heat = cfg.MANAGER.birth_heat   # 上桌存活门槛 (帧)
        self.death_heat = cfg.MANAGER.death_heat   # 断粮删轨阈值 (帧)
        self.prob_output = cfg.MANAGER.prob_output # 上桌存在概率线
        self.birth_pos_std = getattr(cfg.MANAGER, 'birth_pos_std', 0.5)   # 出生位置标准差 (m)
        self.birth_vel_std = getattr(cfg.MANAGER, 'birth_vel_std', 5.0)   # 出生速度标准差 (m/s)
        self.merge_dist = getattr(cfg.MANAGER, 'merge_dist', 1.5)         # 重复航迹合并门限: 马氏 (无量纲) / 欧式 (m)
        self.merge_method = getattr(cfg.MANAGER, 'merge_method', 'mahalanobis')  # 合并判距度量: mahalanobis | euclidean
        self.merge_len_m = getattr(cfg.MANAGER, 'merge_len_m', 5.0)       # 马氏门限默认车长 (m), 模型无尺寸输出 → 默认 5:2
        self.merge_wid_m = getattr(cfg.MANAGER, 'merge_wid_m', 2.0)       # 马氏门限默认车宽 (m)
        self.merge_heading_tol_deg = getattr(cfg.MANAGER, 'merge_heading_tol_deg', 45.0)  # 双航向放宽: 双方速度方向差门限 (deg)
        self.merge_speed_tol_mps = getattr(cfg.MANAGER, 'merge_speed_tol_mps', 2.0)      # 双航向放宽: 双方速度模差门限 (m/s)
        self.birth_min_range = getattr(cfg.MANAGER, 'birth_min_range', 2.0)  # 近距建轨抑制 (m)
        self.bound = None                          # (x_lo, x_hi, y_lo, y_hi) 出界删轨边界, None=关
        self.last_merges: list[dict] = []          # 本帧真实合并事件 (阶段入口清, 供 frame_logger (MERGE) 事件行)
        self.last_births: list[dict] = []          # 本帧真实出生事件 (创建成功即记 trk_id+源观测, 阶段入口清)
        self.last_drops: list[dict] = []           # 本帧真实观测丢弃事件 (近距/近轨/ID池满即记原因, 阶段入口清)
        self.last_deletes: list[dict] = []         # 本帧真实删除事件 (出界/断粮即记原因+位置+断粮数, 阶段入口清)

    def set_bound(self, point_cloud_range) -> None:
        """
        出界边界设置: 模型 point_cloud_range [x_lo,y_lo,z_lo,x_hi,y_hi,z_hi] → xy 边界 (航迹中心出界即删)
        """
        if point_cloud_range is not None and len(point_cloud_range) == 6:
            self.bound = (point_cloud_range[0], point_cloud_range[3],
                          point_cloud_range[1], point_cloud_range[4])

    def run(self, matches, trks: list, cycle_s: float) -> None:
        self._man_create_trks(matches.unmatched_objs, trks, cycle_s)
        self._man_delete_trks(trks)
        self._man_merge_trks(trks)
        self._man_output_trks(trks, cycle_s)

    def _man_create_trks(self, objs: list, trks: list, cycle_s: float) -> None:
        """
        航迹创建: 未关联观测 → 新航迹 (近距抑制 + 近轨抑制 + 出生计 1 帧), 原地追加 trks; ID 池满告警;
        出生/丢弃事件决策现场记录 (last_births/last_drops, 阶段入口清)
        """
        self.last_births = []
        self.last_drops = []
        used = {trk.id for trk in trks}
        pool_full = 0
        for obj in objs:
            if self.birth_min_range > 0 and float(np.hypot(obj.x, obj.y)) < self.birth_min_range:
                self.last_drops.append({'obj': obj, 'reason': 'near_ego<birth_min_range'})
                continue                          # 近距抑制: 近场杂波/自车回波不建轨
            near = self._near_existing_trk(obj, trks)
            if near is not None:
                self.last_drops.append({'obj': obj, 'reason': 'near_existing_trk(trk#%d)' % near.id})
                continue                          # 近轨抑制: 质心跳变观测压在已有轨身位内, 不建分叉轨
            trk = self._man_create_utils(obj, used, cycle_s)
            if trk is not None:
                used.add(trk.id)
                trks.append(trk)
                self.last_births.append({'trk_id': trk.id, 'obj': obj})
            else:
                self.last_drops.append({'obj': obj, 'reason': 'id_pool_full'})
                pool_full += 1
        if pool_full:
            TrackerManager._pool_dropped += pool_full
            if not TrackerManager._pool_warned:
                TrackerManager._pool_warned = True
                print('[manager] ID 池已满, 后续丢弃静默计数 (总丢弃见收尾日志)')

    def _man_create_utils(self, obj, used: set, cycle_s: float) -> Trk | None:
        """
        航迹创建工具: 分配 1-100 空闲 ID + 实例化 Trk; ID 满则 None
        """
        tid = next((i for i in range(1, 501) if i not in used), None)
        if tid is None:
            return None
        trk = Trk(
            x_m=obj.x, y_m=obj.y, z_m=obj.z,
            vx_mps=obj.vx, vy_mps=obj.vy,
            doppler_mps=obj.doppler,
            ax_mps2=0, ay_mps2=0,
            heading_deg=obj.heading, yaw_rate_degs=0,
            id=tid, width_m=obj.width, height_m=obj.height, length_m=obj.length, lifetime_s=cycle_s,
            x_std_m=self.birth_pos_std, y_std_m=self.birth_pos_std, z_std_m=0,
            vx_std_mps=self.birth_vel_std, vy_std_mps=self.birth_vel_std,
            ax_std_mps2=0, ay_std_mps2=0, xy_pos_cov=0, xy_vel_cov=0, xy_acc_cov=0,
            width_std_m=0, height_std_m=0, length_std_m=0,
            heading_std_deg=0, yaw_rate_std_degs=0,
            type=obj.type, type_confi=0, obstacle_prob=0, existence_prob=PROB_INIT,
            motion_status=0, measurement_status=0, passable_status=obj.ispassable,
            rel_vel=0, rel_acc=0,
            cov=np.diag([self.birth_pos_std ** 2, self.birth_pos_std ** 2,
                         self.birth_vel_std ** 2, self.birth_vel_std ** 2]),
            history=TrkHistory(),
        )
        trk.det_score = float(getattr(obj, 'score', 0.0))   # 最近检测置信度 (AMOTA 扫描用)
        trk.history.push(obj.x, obj.y, 0.0, 0.0, obj.heading)   # 出生状态入史 (帧 0): 速度量测链差分起点
        return trk

    def _near_existing_trk(self, obj, trks: list):
        """
        近轨抑制判定: 观测与轨中心距 < 两者外接半径较小者 → 观测压在已有轨身位内不建新轨; 返回抑制轨 (None=不抑制)
        """
        r_obj = 0.5 * np.hypot(obj.length, obj.width)
        for t in trks:
            if np.hypot(obj.x - t.x_m, obj.y - t.y_m) < min(r_obj, 0.5 * np.hypot(t.length_m, t.width_m)):
                return t
        return None

    def _man_delete_trks(self, trks: list) -> None:
        """
        航迹删除: 断粮满 death_heat 帧 / 中心出界 剔除; 删除事件决策现场记录 (last_deletes, 阶段入口清)
        """
        self.last_deletes = []
        kept = []
        for t in trks:
            reason = self._man_delete_utils(t)     # None=保留, 其余=删除原因
            if reason is None:
                kept.append(t)
            else:
                self.last_deletes.append({'trk_id': t.id, 'reason': reason,
                                          'x': t.x_m, 'y': t.y_m, 'streak': t.measurement_status})
        trks[:] = kept

    def _man_delete_utils(self, trk: Trk) -> str | None:
        """
        航迹删除工具: 中心出 bound 即删 (出界优先), 断粮计数达 death_heat 判死; 返回删除原因 (None=保留)
        """
        if self.bound is not None:
            x_lo, x_hi, y_lo, y_hi = self.bound
            if not (x_lo <= trk.x_m <= x_hi and y_lo <= trk.y_m <= y_hi):
                return '出界'
        if trk.measurement_status >= self.death_heat:
            return 'meas_streak=%d >= death_heat=%d' % (trk.measurement_status, self.death_heat)
        return None

    def _man_merge_trks(self, trks: list) -> None:
        """
        航迹合并: 判距 (merge_method: mahalanobis/euclidean, 马氏含双航向放宽) < merge_dist 的重复航迹对只留寿命长者
        (平龄 id 小者留); 幸存者断粮计数清零恢复可观测, 帧末记分按量测 +PROB_GAIN; 真实合并事件记 last_merges (阶段入口清)
        """
        self.last_merges = []
        if self.merge_dist <= 0 or len(trks) < 2:
            return
        dead, recovered = set(), set()
        for i, a in enumerate(trks):
            if id(a) in dead:
                continue
            for j in range(i + 1, len(trks)):
                if id(a) in dead:    # a 已并入更老轨: 死轨退出配对候选, 防其继续把其他活轨连带误删
                    break
                b = trks[j]
                if id(b) in dead:
                    continue
                # 存活者 = 寿命长者 (lifecnt 小的直接删, 老目标存活); 平龄 id 小者留
                if (a.lifetime_s, -a.id) >= (b.lifetime_s, -b.id):
                    survivor, younger = a, b
                else:
                    survivor, younger = b, a
                dist, d_old, d_young, ang_diff, spd_diff = self._merge_pair_dist(survivor, younger)
                if dist < self.merge_dist:
                    dead.add(id(younger))
                    recovered.add(id(survivor))
                    self.last_merges.append({
                        'surv_id': survivor.id, 'young_id': younger.id,
                        'basis': ('euclidean' if self.merge_method != 'mahalanobis'
                                  else ('dual' if d_young is not None and d_young < d_old else 'single')),
                        'd_old': d_old, 'd_young': d_young, 'used': dist,
                        'ang_diff_deg': ang_diff, 'spd_diff_mps': spd_diff,
                        'young_x': younger.x_m, 'young_y': younger.y_m,
                        'young_streak': younger.measurement_status,
                    })
        if not dead:
            return
        for trk in trks:
            if id(trk) in recovered:
                trk.measurement_status = 0   # coasting 恢复可观测: 断粮清零, output 记分走量测 +PROB_GAIN
        trks[:] = [t for t in trks if id(t) not in dead]

    def _merge_pair_dist(self, survivor: Trk, other: Trk) -> tuple:
        """
        成对判距: 返回 (生效距离, 原判距, young航向距离|None, 方向差°|None, 速度模差|None);
        双航向放宽仅 mahalanobis 且双方速度一致时取 min(原, young航向), 其余回原 single/欧式规则
        """
        if self.merge_method != 'mahalanobis':
            d = float(np.hypot(survivor.x_m - other.x_m, survivor.y_m - other.y_m))
            return d, d, None, None, None
        d_old = self._merge_maha_dist(survivor, other)
        eligible, ang_diff, spd_diff = self._merge_dual_eligible(survivor, other)
        if not eligible:
            return d_old, d_old, None, ang_diff, spd_diff
        d_young = self._merge_maha_dist(other, survivor)   # 椭圆改按 young 航向取向 (速度达门槛, 不走低速回退)
        return min(d_old, d_young), d_old, d_young, ang_diff, spd_diff

    def _merge_dual_eligible(self, survivor: Trk, other: Trk) -> tuple:
        """
        双航向放宽资格: 双方速度分量 finite 且模 ≥ _MERGE_MIN_SPEED, 方向差 ≤ merge_heading_tol_deg 且模差 ≤ merge_speed_tol_mps;
        速度达门槛但超限 → (False, 实测方向差, 实测模差) 供日志归因, 低速/非有限 → (False, None, None)
        """
        vv = (survivor.vx_mps, survivor.vy_mps, other.vx_mps, other.vy_mps)
        if not all(np.isfinite(v) for v in vv):
            return False, None, None
        sp_s = float(np.hypot(survivor.vx_mps, survivor.vy_mps))
        sp_o = float(np.hypot(other.vx_mps, other.vy_mps))
        if sp_s < _MERGE_MIN_SPEED or sp_o < _MERGE_MIN_SPEED:
            return False, None, None
        ang = abs(wrap180(float(np.degrees(np.arctan2(survivor.vy_mps, survivor.vx_mps)
                                             - np.arctan2(other.vy_mps, other.vx_mps)))))
        spd = abs(sp_s - sp_o)
        return (ang <= self.merge_heading_tol_deg and spd <= self.merge_speed_tol_mps), ang, spd

    def _merge_maha_dist(self, survivor: Trk, other: Trk) -> float:
        """
        成对马氏距离: 协方差取存活者航向系下 merge_len:merge_wid 椭圆 (纵半长/横半宽为 1σ, heading 旋转);
        航向 = 存活者速度方向, 低速退化回 heading_deg 字段
        """
        speed = float(np.hypot(survivor.vx_mps, survivor.vy_mps))
        psi = (np.arctan2(survivor.vy_mps, survivor.vx_mps) if speed >= _MERGE_MIN_SPEED
               else np.deg2rad(survivor.heading_deg))
        c, s = np.cos(psi), np.sin(psi)
        sl2, sw2 = (self.merge_len_m * 0.5) ** 2, (self.merge_wid_m * 0.5) ** 2
        sxx = sl2 * c * c + sw2 * s * s          # S = R(ψ)·diag(σL²,σW²)·R(ψ)ᵀ
        syy = sl2 * s * s + sw2 * c * c
        sxy = (sl2 - sw2) * c * s
        d = np.array([survivor.x_m - other.x_m, survivor.y_m - other.y_m])
        return float(np.sqrt(d @ np.linalg.solve(np.array([[sxx, sxy], [sxy, syy]]), d)))

    def _man_output_trks(self, trks: list, cycle_s: float) -> None:
        """
        航迹输出: 记存在概率分 + 三条件满足锁存输出标志 (obstacle_prob)
        """
        for trk in trks:
            # 目标属性记录速度航向，回灌输出沿用该字段（零速度 atan2(0,0)=0）。
            trk.heading_deg = float(np.degrees(np.arctan2(trk.vy_mps, trk.vx_mps)))
            self._man_output_utils(trk, cycle_s)

    def _man_output_utils(self, trk: Trk, cycle_s: float) -> None:
        """
        航迹输出工具: 当帧量测 +PROB_GAIN / 断粮 -PROB_LOSS; 没断粮+活满 birth_heat+存在概率达线 → obstacle_prob=1
        """
        trk.existence_prob = min(100, max(0, trk.existence_prob +
                                    (PROB_GAIN if trk.measurement_status == 0 else -PROB_LOSS)))
        if (trk.obstacle_prob == 0
                and trk.measurement_status == 0
                and trk.lifetime_s >= self.birth_heat * cycle_s - 1e-6
                and trk.existence_prob >= self.prob_output):
            trk.obstacle_prob = 1
