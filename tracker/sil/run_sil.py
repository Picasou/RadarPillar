"""SIL 总入口: 编译 C 链 → 逐序列回灌 → 读回 0201 → evaluator 评估."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from tracker.python.schemas import Cfg
from tracker.python.modules import loader
from tracker.python.eval.evaluator import Evaluator
from tracker.python.utils.rw_struct import Raw_TrkHead, Raw_Trk, struct_read

ARIES = Path(__file__).resolve().parent.parent / 'aries_tracker'
BIN = ARIES / 'tracker' / 'build' / 'tracker'
META = ARIES / 'tracker' / 'src' / 'model' / 'weights' / 'meta.json'

# Trk_Type_t → det label 逆映射 (与 tracker.c MODEL_LBL2TRK 双射互逆; 表外值→0 仅计 FP)
TRK2DET = {1: 1, 4: 2, 2: 3, 6: 4, 7: 5}


def build(cfg: Cfg) -> None:
    """C 链编译: x86 + REPLAY + 选定后端."""
    cmd = ['make', 'TARGET_OS=linux', 'ARCH=x86_64', 'REPLAY=1',
           f'MODEL_BACKEND={cfg.SIL.backend}', '-j4']
    print('[sil] build:', ' '.join(cmd))
    subprocess.run(cmd, cwd=str(ARIES / 'tracker'), check=True)


def replay(cfg: Cfg, seq: str) -> bool:
    """单序列回灌: 参数全部来自 cfg; overlap=0 且产物已存在时跳过, 返回是否实际执行."""
    # 生效后缀: overlap=1 覆盖原始 00000, 否则另存 SIL.out_suffix
    suffix = '00000' if cfg.RUN.overlap == 1 else cfg.SIL.out_suffix
    if cfg.RUN.overlap != 1 and (Path(seq) / 'radar.default' / f'0200.{suffix}.bin').exists():
        print(f'[sil] skip (exists): {seq} 0200.{suffix}.bin')
        return False
    v = cfg.RUN.vds
    model = cfg.SIL.onnx_path if cfg.SIL.backend == 'ORT' else cfg.SIL.xmodel_path
    cmd = [str(BIN), '--seq', seq, '--suffix', suffix,
           '--cycle-s', str(v.cycle_s), '--delay', str(cfg.RUN.delay),
           '--orientation', str(v.oritation), '--xpos', str(v.x_pos_m),
           '--ypos', str(v.y_pos_m), '--zpos', str(v.z_pos_m),
           '--wheelbase', str(v.wheelbase_m), '--rotation', str(v.rotation_rad)]
    # weights 恒传绝对路径: harness 缺省 ./src/model/weights 是相对路径, 子进程 cwd 不同会加载失败
    weights = cfg.SIL.weights_dir or str(ARIES / 'tracker' / 'src' / 'model' / 'weights')
    cmd += ['--weights', weights]
    if model:
        cmd += ['--model', model]
    subprocess.run(cmd, check=True)
    return True


def read_trks(seq: str, cfg: Cfg) -> list[list]:
    """0200/0201 落盘 → 逐帧 Trk 鸭子对象 (反量化 + 类别逆映射 + obstacle 过滤)."""
    d = Path(seq) / 'radar.default'
    suffix = '00000' if cfg.RUN.overlap == 1 else cfg.SIL.out_suffix
    heads = struct_read(str(d / f'0200.{suffix}.bin'), Raw_TrkHead)
    recs = struct_read(str(d / f'0201.{suffix}.bin'), Raw_Trk)
    frames, off = [], 0
    for h in heads:
        n = h.trk_num
        trks = []
        for r in recs[off:off + n]:
            # 不做 obstacle_prob 过滤: ADP 输出前已有门控(hys/motion/寿命),
            # 且 C 端 existence<60 强制清零 obstacle(P1: 模型 z 负触发高度门失真)
            trks.append(SimpleNamespace(
                id=int(r.id), type=TRK2DET.get(int(r.type), 0),
                x_m=r.x_m / 100.0, y_m=r.y_m / 100.0,
                vx_mps=r.vx_mps / 100.0, vy_mps=r.vy_mps / 100.0,
                det_score=r.type_confi / 100.0))
        frames.append(trks)
        off += n
    return frames


def evaluate(cfg: Cfg) -> dict:
    """GT(loader) + C 航迹(0201) → evaluator.evaluate 离线入口."""
    class_names = json.loads(META.read_text())['class_names']
    ld = loader.Loader(cfg)
    ev = Evaluator(cfg, class_names=class_names)
    history = []
    for seq in cfg.DATA.paths:
        frames = ld.getframes(seq)
        trk_frames = read_trks(seq, cfg)
        n = min(len(frames.Lst), len(trk_frames))
        if len(frames.Lst) != len(trk_frames):
            print(f'[sil] warning: {seq} 帧数不一致 gt={len(frames.Lst)} c={len(trk_frames)}, 取前 {n}')
        history.append((seq, [(frames.Lst[i].gts, trk_frames[i]) for i in range(n)]))
    return ev.evaluate(history)


def main() -> None:
    """
    模块入口: python -m tracker.sil.run_sil --cfg <cfg>
    """
    ap = argparse.ArgumentParser(description='run C-tracker SIL: build -> replay -> evaluate')
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--no-build', action='store_true')
    args = ap.parse_args()

    cfg = Cfg.get_cfg(args.cfg)
    cfg.isvalid()
    if cfg.SIL.build and not args.no_build:
        build(cfg)
    produced = []
    for seq in cfg.DATA.paths:
        if replay(cfg, seq):
            produced.append(seq)
    res = evaluate(cfg)
    # save=0: 航迹bin不留档 (C 链恒写, 读回评估后删本次产出; 跳过的旧产物不动)
    if cfg.RUN.save == 0:
        suffix = '00000' if cfg.RUN.overlap == 1 else cfg.SIL.out_suffix
        for seq in produced:
            for num in ('0200', '0201'):
                p = Path(seq) / 'radar.default' / f'{num}.{suffix}.bin'
                if p.exists():
                    p.unlink()
                    print('[sil] removed (save=0):', p)
    out = Path(args.cfg).with_suffix('.sil_report.json')
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    print('[sil] report ->', out)
    ds = res.get('dataset', {})
    keys = [k for k in ('AMOTA', 'AMOTP', 'MOTA', 'MOTP', 'IDSW', 'IDF1', 'HOTA', 'IDS', 'FP', 'FN') if k in ds]
    print('[sil] dataset:', {k: ds[k] for k in keys} or ds)


if __name__ == '__main__':
    main()
