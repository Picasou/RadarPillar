#!/usr/bin/env python3
"""回灌副本结构校验: 0200/0201 帧数与原生流一致 + 帧号轴契约 + ID 池合法 + classless 真实字段.

帧号轴 (--axis): grid  = rosbag 重采样输出, frame_cnt 为 100ms 网格序号 0..n-1
                 native= bin 回灌输出, frame_cnt 透传源 0100 头绝对帧号 (逐帧相等)
"""
from __future__ import annotations
import argparse
import hashlib
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tracker.checker_py.utils.rw_struct import struct_read, Raw_TrkHead, Raw_Trk, Raw_DetHead  # noqa: E402


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def verify(copy: Path, src: Path | None, check_integrity: bool,
           axis: str = 'grid', classless: bool = True) -> tuple[bool, list[str]]:
    """
    单副本校验: 返回 (ok, 明细行); 任一硬断言失败即 ok=False
    """
    lines: list[str] = []
    ok = True

    rad = copy / 'radar.default'
    f0200, f0201 = rad / '0200.00000.bin', rad / '0201.00000.bin'
    f2021 = rad / '2021.00000.bin'
    gt_head = copy / 'gt.default' / 'gt_radar_1200.00000.bin'
    for f in (f0200, f0201, f2021, gt_head):
        if not f.exists():
            return False, [f'FAIL 缺文件: {f}']

    heads = struct_read(str(f0200), Raw_TrkHead)
    recs = struct_read(str(f0201), Raw_Trk)
    n_out, n_gt = len(heads), gt_head.stat().st_size // 8
    n_vdd = f2021.stat().st_size // 84            # Raw_Vdd 84B/条 (实测口径)

    # 1) 帧数与原生流一致 (GT/2021), 不得双倍
    if n_out != n_gt or n_out != n_vdd:
        ok = False
        lines.append(f'FAIL 帧数不一致: 0200={n_out} GT={n_gt} 2021={n_vdd} (须三方相等)')
    else:
        lines.append(f'ok 帧数一致: 0200=GT=2021={n_out}')

    # 2) 帧号轴契约: grid=网格序号 0..n-1 | native=源 0100 头绝对帧号逐帧透传
    fc = [int(h.frame_cnt) for h in heads]
    if axis == 'native':
        f0100 = rad / '0100.00000.bin'
        if not f0100.exists():
            ok = False
            lines.append(f'FAIL native 轴校验缺 0100: {f0100}')
        else:
            ref = [int(h.frame_cnt) for h in struct_read(str(f0100), Raw_DetHead)]
            if n_out != len(ref):
                ok = False
                lines.append(f'FAIL native 轴帧数: 0200={n_out} != 0100={len(ref)}')
            elif fc != ref:
                ok = False
                bad = [(i, c, r) for i, (c, r) in enumerate(zip(fc, ref)) if c != r][:5]
                lines.append(f'FAIL frame_cnt 未透传 0100 绝对帧号: 首个坏点 {bad}')
            else:
                lines.append(f'ok frame_cnt 透传 0100 绝对帧号: {fc[0]}..{fc[-1]} (逐帧相等)')
    else:
        if fc != list(range(n_out)):
            ok = False
            bad = [(i, c) for i, c in enumerate(fc) if c != i][:5]
            lines.append(f'FAIL frame_cnt 非连续 0..{n_out - 1}: 首个坏点 {bad}')
        else:
            lines.append('ok frame_cnt 连续 0..%d' % (n_out - 1))

    # 3) 记录数守恒: sum(trk_num) == 0201 记录数
    n_sum = sum(int(h.trk_num) for h in heads)
    if n_sum != len(recs):
        ok = False
        lines.append(f'FAIL 记录数不守恒: sum(trk_num)={n_sum} != 0201 记录={len(recs)}')
    else:
        lines.append(f'ok 记录守恒: {n_sum} trks / {n_out} 帧')

    # 4) ID 池 1-500 (manager 契约)
    ids = {int(r.id) for r in recs}
    bad_ids = sorted(i for i in ids if not (1 <= i <= 500))
    if bad_ids:
        ok = False
        lines.append(f'FAIL ID 越界 (池 1-500): {bad_ids[:10]}')
    else:
        lines.append(f'ok ID 池合法: {len(ids)} 个唯一 ID, 范围 [{min(ids) if ids else "-"},{max(ids) if ids else "-"}]')

    # 5) classless 真实字段: 模型无分类/尺寸头 → 尺寸/z 必须为 0，朝向由速度计算, type 恒 1, 不得伪称有效
    #    classless=False (有尺寸/分类头的模型) 跳过, 其 lwh/type 本就应当有真实值
    if classless:
        viol_size = sum(1 for r in recs if any((int(r.width_m), int(r.length_m), int(r.height_m),
                                                int(r.z_m))))
        viol_type = sum(1 for r in recs if int(r.type) != 1)
        if viol_size or viol_type:
            ok = False
            lines.append(f'FAIL classless 伪称有效字段: 尺寸/z 违例 {viol_size} 条, type!=1 {viol_type} 条')
        else:
            lines.append('ok classless 真实字段: lwh/z 全 0, type 恒 1 '
                         f'(type_confi 分布 min={min((int(r.type_confi) for r in recs), default=0)} '
                         f'max={max((int(r.type_confi) for r in recs), default=0)})')
    else:
        lines.append('skip classless 字段校验 (模型自带尺寸/分类头)')

    # heading 与量化后的 vx/vy 对拍；速度量化误差按向量模长给出角度容差。
    # classless 模型的 heading 由速度反算; 有 heading 头的模型两者独立, 不做此校验
    if classless:
        heading_errors = 0
        for r in recs:
            vx, vy = int(r.vx_mps), int(r.vy_mps)
            speed = math.hypot(vx, vy)
            if speed <= 1:
                continue
            expected = math.degrees(math.atan2(vy, vx))
            actual = int(r.heading_deg) / 100.0
            error = abs((actual - expected + 180) % 360 - 180)
            tolerance = math.degrees(math.asin(min(1.0, math.sqrt(0.5) / speed))) + 0.011
            heading_errors += error > tolerance
        if heading_errors:
            ok = False
            lines.append(f'FAIL 速度航向校验: {heading_errors} 条不一致')
        else:
            lines.append('ok heading: atan2(vy,vx)，考虑速度/角度量化误差')
    else:
        lines.append('skip 速度航向校验 (模型自带朝向头)')

    # 6) 帧目标数: NMS_POST_MAXSIZE=40 (检测域); 跟踪域允许短暂超出 (coast 存活), 超出只告警
    mx = max((int(h.trk_num) for h in heads), default=0)
    over = sum(1 for h in heads if int(h.trk_num) > 40)
    lines.append(f'info 帧目标数: max={mx}, >40 帧数={over} (NMS40 检测上限, 跟踪 coast 可短暂超出)')

    # 7) 输入流完整性: GT/2021 须与源会话逐字节一致 (回灌只允许动 0200/0201)
    if check_integrity and src is not None:
        for rel in ('gt.default/gt_radar_1200.00000.bin',
                    'gt.default/gt_radar_1201.00000.bin',
                    'radar.default/2021.00000.bin'):
            a, b = copy / rel, src / rel
            if not a.exists() or not b.exists():
                ok = False
                lines.append(f'FAIL 完整性缺文件: {rel}')
            elif _sha256(a) != _sha256(b):
                ok = False
                lines.append(f'FAIL 输入流被改动: {rel} 与源会话不一致')
        lines.append('ok 输入流完整性: GT/2021 与源会话逐字节一致' if ok else '')

    return ok, [l for l in lines if l]


def main() -> None:
    ap = argparse.ArgumentParser(description='548 回灌副本校验 (帧数/帧号轴/ID/classless 字段)')
    ap.add_argument('--copy', required=True, help='副本会话目录 (.test/<model>/<session>)')
    ap.add_argument('--src', default=None, help='源会话目录 (输入流完整性比对)')
    ap.add_argument('--axis', default='grid', choices=('grid', 'native'),
                    help='帧号轴: grid=rosbag 重采样 0..n-1 | native=bin 透传 0100 绝对帧号')
    ap.add_argument('--no-integrity', action='store_true', help='跳过源比对 (无源时)')
    ap.add_argument('--no-classless', action='store_true',
                    help='模型自带尺寸/分类/朝向头: 跳过 classless 与速度航向校验')
    a = ap.parse_args()
    ok, lines = verify(Path(a.copy), Path(a.src) if a.src else None, not a.no_integrity,
                       a.axis, classless=not a.no_classless)
    print(f'== verify {a.copy}')
    for l in lines:
        print('  ' + l)
    print('== RESULT', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
