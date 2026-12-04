"""
逐帧回灌日志: mode2 下每序列一份文件, 序列头关键配置 + 逐帧 PRE/DET/MAT/事件区/OUT
(格式逐行对齐 tracker/doc/frame_log_template.md, 定宽=最小宽度, 超范围值不截断;
事件区只渲染 manager 决策现场记录的生命周期事件, 不做事后推断归因)。
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

_SEP_EQ = '=' * 50    # FRAME 头分隔线 (模板定长)
_SEP_PLUS = '+' * 35  # PRE/DET/MAT 小节分隔线 (模板定长)


class FrameLogger:
    """
    逐帧日志落盘: 跟踪链各阶段快照 + manager 决策现场生命周期事件 → 文本块 (埋点在 Tracker.tracker_step)。
    """

    def __init__(self, cfg, manager, relpath: str = 'radar.default') -> None:
        # 参数集中: 事件归因与表头直接读权威源 (manager 实例 > cfg)
        self.enabled = (cfg.RUN.mode == 2 and cfg.LOG.enable == 1)
        self.level = cfg.LOG.level
        self.dt = cfg.MANAGER.dt
        self._relpath = relpath   # 数据流子目录 (对齐 loader.relpath, 0201 同级)
        self.manager = manager
        tm = cfg.MANAGER.adapter.get('type_markov', {})
        self.class_names = tm.get('class_names', [])
        self._model_cfg = cfg.MODEL.cfg
        # 模型名取 ckpt 路径的训练目录段 (.../<训练folder>/resbag/best.pth), 比 cfg 文件名更可读
        ck = Path(cfg.MODEL.ckpt)
        self._ckpt = cfg.MODEL.ckpt
        self._model_name = ck.parent.parent.name if ck.parent.name == 'resbag' else ck.parent.name
        self._ftr = (cfg.FILTER.type, cfg.MATCH.gap_type, cfg.MATCH.gap_dim, cfg.MATCH.thresh,
                     cfg.MANAGER.birth_heat, cfg.MANAGER.death_heat, cfg.MANAGER.merge_dist,
                     cfg.MANAGER.birth_min_range, cfg.MODEL.score_thresh)
        # dir 空=日志随数据走 (写 <序列>/frame_log_mode2.log); 非空=集中存放 <dir>/<时间戳_run>/
        self._dir = cfg.LOG.dir.strip()
        self._fh = None
        self._seq_frames = 0

    # ---------- 类型枚举 → 语义名 (obj.type/trk.type 为 1-based 位置索引) ----------
    def _cls(self, t: int) -> str:
        """
        类型语义化: 1-based 枚举 → class_names 表项, 越界回退原值。
        """
        return self.class_names[t - 1] if 1 <= t <= len(self.class_names) else str(t)

    # ---------- 序列生命周期 ----------
    def begin_seq(self, seq_path: str, n_frames: int) -> None:
        """
        序列开表: 建 <dir>/<时间戳_run>/<序列名>.log 并写关键配置头。
        """
        if not self.enabled:
            return
        if self._dir:
            self._root = Path(self._dir) / (datetime.now().strftime('%Y%m%d-%H%M%S') + '_run')
            self._root.mkdir(parents=True, exist_ok=True)
            out = self._root / (Path(seq_path).name + '.log')
        else:
            # 随数据目录: <序列>/<relpath>/frame_log_mode2.log (0201 同目录同批同源)
            out = Path(seq_path) / self._relpath / 'frame_log_mode2.log'
        out.parent.mkdir(parents=True, exist_ok=True)   # 纯 rosbag 会话无 radar.default 目录
        self._fh = open(out, 'w', encoding='utf-8')
        self._seq_frames = 0
        ftype, gap_type, gap_dim, thresh, bh, dh, md, bmr, st = self._ftr
        fname = {1: 'abf', 2: 'KF', 3: 'EKF', 4: 'IMM'}.get(ftype, str(ftype))
        gname = {1: 'euc', 2: 'mah'}.get(gap_type, str(gap_type))
        self._fh.write(f"================ SEQ {Path(seq_path).name} ================\n")
        self._fh.write(f"[SEQ-CFG] model={self._model_name}  ckpt={self._ckpt}\n")
        self._fh.write(f"[SEQ-CFG] filter={fname}  match={gname}_xy{'+' if gap_dim == 3 else ''}"
                       f" thresh={thresh}m  dt={self.dt}s\n")
        self._fh.write(f"[SEQ-CFG] birth_heat={bh}  death_heat={dh}  merge_dist={md}m"
                       f"  birth_min_range={bmr}m  score_thresh={st}\n")
        self._fh.write(f"[SEQ-CFG] frames={n_frames}\n\n")

    def end_seq(self) -> None:
        """
        序列收表: 关闭句柄。
        """
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    # ---------- 帧内快照 (埋点处按阶段调用, 状态随时序变化必须当场取值) ----------
    def snap_pre(self, trks: list) -> list:
        """
        predict 前快照: 逐 trk 取值元组 (predict 原地改状态, 引用无效)。
        """
        return [(t.id, t.lifetime_s, t.x_m, t.y_m, t.vx_mps, t.vy_mps, t.heading_deg,
                 t.length_m, t.width_m, t.height_m, t.type, t.type_confi,
                 t.obstacle_prob, t.measurement_status, t.existence_prob) for t in trks]

    def snap_matches(self, matches, objs: list) -> list:
        """
        matcher 后快照: matched 对 (tid, obj帧内号, gap, trk预测态属性元组, obj属性元组),
        须在 updater 改状态前取值 (trk=预测态, 供帧末 MAT 三行明细防更新污染)。
        """
        idx = {id(o): i for i, o in enumerate(objs)}
        return [(t.id, idx.get(id(o), -1),
                 math.hypot(t.x_m - o.x, t.y_m - o.y),
                 (t.lifetime_s, t.x_m, t.y_m, t.vx_mps, t.vy_mps, t.heading_deg,
                  t.length_m, t.width_m, t.height_m),
                 (o.score, o.x, o.y, o.vx, o.vy, o.length, o.width, o.height, o.type, o.heading))
                for t, o in matches.matched]

    # ---------- 整帧落盘 ----------
    def log_frame(self, idx: int, pre_snaps: list, objs: list, match_pairs: list,
                  unmatched_trks: list, post_trks: list, events: dict | None = None) -> None:
        """
        整帧写块: manager.run 后一次成文; 生命周期事件 (births/drops/deletes/merges) 全部来自决策现场记录,
        events 缺省回读 manager.last_* (无真实事件源显式报错, 不回退到推断归因);
        new=本帧全部实际出生 (含同帧被合并/删除), dead=删除+合并终止, full/slim 同口径且守恒 post=pre+new-dead;
        MAT 三行取 snap_matches 预测态快照, 不受 updater/manager 帧末改写污染。
        """
        if not self.enabled or self._fh is None:
            return
        if events is None:
            try:
                events = {'births': self.manager.last_births, 'drops': self.manager.last_drops,
                          'deletes': self.manager.last_deletes, 'merges': self.manager.last_merges}
            except AttributeError as e:
                raise RuntimeError(
                    'log_frame 缺少真实事件源: manager 未记录本帧生命周期事件 '
                    '(last_births/last_drops/last_deletes/last_merges), 拒绝回退到推断归因') from e
        missing = [k for k in ('births', 'drops', 'deletes', 'merges') if k not in events]
        if missing:
            raise ValueError('log_frame 事件源不完整, 缺少: %s' % missing)
        self._seq_frames += 1
        births, drops = events['births'], events['drops']
        deletes, merges = events['deletes'], events['merges']
        post_ids = {t.id for t in post_trks}
        n_m = len(match_pairs)
        n_new, n_dead = len(births), len(deletes) + len(merges)
        if len(post_trks) != len(pre_snaps) + n_new - n_dead:
            raise RuntimeError('生命周期事件不守恒: post(%d) != pre(%d)+new(%d)-dead(%d), 事件源缺失或伪造'
                               % (len(post_trks), len(pre_snaps), n_new, n_dead))
        out_trks = [t for t in post_trks if t.obstacle_prob == 1]
        coast_trks = [t for t in unmatched_trks if t.id in post_ids]   # COAST: 未匹配且帧末存活
        merge_in = {}                                                  # 幸存者 id -> 被并入的 young id 列表
        for m in merges:
            merge_in.setdefault(m['surv_id'], []).append(m['young_id'])
        obj_no = {id(o): i for i, o in enumerate(objs)}
        n_coast = len(coast_trks)
        t_sec = idx * self.dt

        if self.level == 'slim':
            self._fh.write(f"frame {idx:06d} (t={t_sec:9.2f}s): "
                           f"pre={len(pre_snaps):3d} det={len(objs):3d} match={n_m:3d} new={n_new:3d} "
                           f"coast={n_coast:3d} dead={n_dead:3d} out={len(out_trks):3d}\n")
            return

        # ---------- full ----------
        # 列宽约定 (对齐 frame_log_template.md, 等宽字体纵向成列): id/编号=3d右对齐 age=8.2f
        # pos=9.2f vel=8.2f hdg=7.1f size=5.1f score=5.2f gap=7.2f type=<13s(+3d) —— 全段共用
        self._fh.write(f"{_SEP_EQ}\n")
        self._fh.write(f"{'':18s}FRAME {idx:06d} | {t_sec:9.2f}s \n")
        self._fh.write(f"{_SEP_EQ}\n")

        # [PRE]: predict 前航迹快照 (pre_snaps 在 predict 前取值)
        self._fh.write(f"{_SEP_PLUS}\n[PRE]\ntrks={len(pre_snaps):3d} \n{_SEP_PLUS}\n")
        for s in pre_snaps:
            tid, age, x, y, vx, vy, hdg, ln, w, h, tp, tc, obst, streak, pex = s
            self._fh.write(f"  trk#{tid:3d} age={age:8.2f}s pos=({x:9.2f},{y:9.2f}) "
                           f"vel=({vx:8.2f},{vy:8.2f}) hdg={hdg:7.1f}° size=({ln:5.1f},{w:5.1f},{h:5.1f}) "
                           f"type={self._cls(tp):<13s}({tc:3d})  streak={streak:3d} P_ex={pex:3d}\n")
        self._fh.write('\n')

        # [DET]: 本帧检测 (帧内号 0 起, 与 MAT obj 号同轴)
        self._fh.write(f"{_SEP_PLUS}\n[DET] \nobjs={len(objs):3d}\n{_SEP_PLUS}\n")
        for i, o in enumerate(objs):
            self._fh.write(f"  obj#{i:3d} score={o.score:5.2f} pos=({o.x:9.2f},{o.y:9.2f}) "
                           f"vel=({o.vx:8.2f},{o.vy:8.2f}) size=({o.length:5.1f},{o.width:5.1f},{o.height:5.1f}) "
                           f"type={self._cls(o.type):<13s} hdg={o.heading:7.1f}° \n")
        self._fh.write('\n')

        # [MAT]: 每个 matched 对三行 (对/gap + trk 预测态明细 + obj 明细, 均为更新前快照)
        self._fh.write(f"{_SEP_PLUS}\n[MAT] \n"
                       f"matched={n_m:3d}  new={n_new:3d}  coasting={n_coast:3d}  dead={n_dead:3d}\n"
                       f"{_SEP_PLUS}\n")
        for tid, oi, gap, ts, osnap in match_pairs:
            age, x, y, vx, vy, hdg, ln, w, h = ts
            sc, ox, oy, ovx, ovy, oln, ow, oh, otp, ohdg = osnap
            self._fh.write(f"  trk#{tid:3d} <-> obj#{oi:3d} gap={gap:7.2f}m\n")
            self._fh.write(f"  trk#{tid:3d} age={age:8.2f}s pos=({x:9.2f},{y:9.2f}) "
                           f"vel=({vx:8.2f},{vy:8.2f}) hdg={hdg:7.1f}° size=({ln:5.1f},{w:5.1f},{h:5.1f})\n")
            self._fh.write(f"  obj#{oi:3d} score={sc:5.2f} pos=({ox:9.2f},{oy:9.2f}) "
                           f"vel=({ovx:8.2f},{ovy:8.2f}) size=({oln:5.1f},{ow:5.1f},{oh:5.1f}) "
                           f"type={self._cls(otp):<13s} hdg={ohdg:7.1f}° \n")
        self._fh.write('\n')

        # 事件区: 每事件一行标题 (XXX) + 下一行明细 (全部来自 manager 决策现场记录, 不做事后推断)
        # COAST: 本帧未匹配且帧末存活; streak 为帧末真实断粮计数, 被 merge 恢复者附断粮清零说明
        for t in coast_trks:
            youngs = merge_in.get(t.id)
            note = ('' if youngs is None else
                    ' merge恢复: 并入' + '+'.join('trk#%d' % y for y in youngs) + ' 断粮清零')
            self._fh.write(f"(COAST) \ntrk#{t.id:3d} pos=({t.x_m:9.2f},{t.y_m:9.2f}) "
                           f"vel=({t.vx_mps:8.2f},{t.vy_mps:8.2f}) type={self._cls(t.type):<13s} "
                           f"obst={t.obstacle_prob:1d} streak={t.measurement_status:3d}/{self.manager.death_heat:3d}{note}\n")
        for b in births:
            oi = obj_no.get(id(b['obj']), -1)
            if oi < 0:
                raise ValueError('出生事件源观测不在本帧 objs (trk#%d)' % b['trk_id'])
            self._fh.write(f"(NEW) \nobj#{oi:3d} -> trk#{b['trk_id']:3d}\n")
        for d in drops:
            oi = obj_no.get(id(d['obj']), -1)
            if oi < 0:
                raise ValueError('丢弃事件源观测不在本帧 objs (%s)' % d['reason'])
            self._fh.write(f"(DROP) \nobj#{oi:3d} 未建轨 ({d['reason']:<48s})\n")
        # DEAD: 终止摘要 = 删除事件 (真实原因 + 决策时刻位置/断粮) + 合并终止 (merged->幸存者), 按 id 排序;
        # 合并终止与 (MERGE) 关联明细配套展示, 不重复计数
        deads = sorted([(d['trk_id'], d['reason'], d['x'], d['y'], d['streak']) for d in deletes]
                       + [(m['young_id'], 'merged->trk#%d' % m['surv_id'],
                          m.get('young_x', 0.0), m.get('young_y', 0.0), m.get('young_streak', 0))
                          for m in merges])
        for tid, why, x, y, streak in deads:
            self._fh.write(f"(DEAD) \ntrk#{tid:3d} ({why:<48s}) pos=({x:9.2f},{y:9.2f}) streak={streak:3d}\n")
        # 合并事件 (young -> surv; basis: single=原 maha | dual=young 航向放宽 | euclidean=欧式)
        for m in merges:
            dy = '-' if m['d_young'] is None else f"{m['d_young']:.2f}"
            ang = '-' if m['ang_diff_deg'] is None else f"{m['ang_diff_deg']:.1f}°"
            dv = '-' if m['spd_diff_mps'] is None else f"{m['spd_diff_mps']:.1f}m/s"
            self._fh.write(f"(MERGE) \ntrk#{m['young_id']:3d} -> trk#{m['surv_id']:3d}"
                           f"  basis={m['basis']:<9s}  used={m['used']:7.2f}<{self.manager.merge_dist:7.2f}"
                           f"  d_old={m['d_old']:7.2f}  d_young={dy:>7s}  ang={ang:>8s}  dv={dv:>9s}\n")
        self._fh.write('\n')

        # [OUT]: 帧末可输出航迹 (post 状态)
        self._fh.write(f"[OUT]  ---- trks={len(out_trks):3d}\n")
        for t in out_trks:
            self._fh.write(f"  trk#{t.id:3d} pos=({t.x_m:9.2f},{t.y_m:9.2f}) "
                           f"vel=({t.vx_mps:8.2f},{t.vy_mps:8.2f}) hdg={t.heading_deg:7.1f}° "
                           f"type={self._cls(t.type):<13s}({t.type_confi:3d}) obst={t.obstacle_prob:1d} P_ex={t.existence_prob:3d}\n")
        self._fh.write('\n')
