#!/usr/bin/env python3
"""v1 扩展包端到端: 全链 u8 稀疏 + u8 稠密测试包经生产 loader/binder/net_run 执行,
逐 op 输出与 quant_ref 独立参考逐字节对拍; 1/4 核一致; 单层包与坏包负测.

前置: make -C tracker/nn_com ARCH=x86_64 && make -C tracker/c ARCH=x86_64
用法: python test_int_sparse_pack.py [--runner <trk_int_sparse_test>] [--dtypes u8,s8,u16,s16]
"""
import argparse
import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
TOOLS = ROOT / 'tracker/nn_com/tools'
WORK = ROOT / '.tmp/2026-12-15/item75-int-sparse/e2e'
PY = sys.executable
ELEM = {'u8': 1, 's8': 1, 'u16': 2, 's16': 2}


def run(cmd):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True)


def gen_pack(out_dir, mode, dtype, seed=548):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    r = run([PY, TOOLS / 'gen_int_sparse_pack.py', '--out-dir', out_dir, '--mode', mode,
             '--dtype', dtype, '--seed', seed])
    if r.returncode != 0:
        raise SystemExit('gen pack failed:\n' + r.stdout[-1500:] + r.stderr[-2500:])
    return out_dir


def run_runner(runner, pack, out_dir, core):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    r = run([runner, pack, pack / 'input_feat.bin', pack / 'input_coords.bin', core, out_dir])
    return r


def verify_expected(pack_dir, out_dir):
    """对照 expected/manifest.json 逐 op 比较输出字节/形状/坐标"""
    edir = pack_dir / 'expected'
    man = json.loads((edir / 'manifest.json').read_text())
    problems = []
    for rec in man:
        op, buf, dtype = rec['op'], rec['buf'], rec['dtype']
        exp = (edir / f'op{op:02d}_buf{buf:02d}.bin').read_bytes()
        gotf = out_dir / f'op{op:02d}_buf{buf:02d}.bin'
        if not gotf.exists():
            problems.append(f'op{op} buf{buf}: missing dump')
            continue
        got = gotf.read_bytes()
        if got != exp:
            problems.append(f'op{op} buf{buf}: bytes differ got={len(got)} exp={len(exp)}')
        shpf = out_dir / f'op{op:02d}_buf{buf:02d}.shape'
        if shpf.exists():
            c, h, w, el = [int(x) for x in shpf.read_text().split()]
            if [c, h, w] != list(rec['shape']) or el != ELEM[dtype]:
                problems.append(f'op{op} buf{buf}: shape {c},{h},{w},{el} != {rec["shape"]}')
        else:
            problems.append(f'op{op} buf{buf}: missing shape')
        if 'coords_bytes' in rec:
            expc = (edir / f'op{op:02d}_coords.bin').read_bytes()
            gotc = (out_dir / f'op{op:02d}_coords.bin').read_bytes() if (
                out_dir / f'op{op:02d}_coords.bin').exists() else None
            if gotc != expc:
                problems.append(f'op{op}: coords differ got={None if gotc is None else len(gotc)} '
                                f'exp={len(expc)}')
    return problems


def compare_dirs(a, b, ignore=('.log',)):
    probs = []
    af = {p.name for p in a.glob('*') if p.is_file() and not p.name.endswith(ignore)}
    bf = {p.name for p in b.glob('*') if p.is_file() and not p.name.endswith(ignore)}
    if af != bf:
        probs.append(f'file set differ {sorted(af ^ bf)}')
    for n in sorted(af & bf):
        if (a / n).read_bytes() != (b / n).read_bytes():
            probs.append(f'{n} differs')
    return probs


def negative_tests(runner, base, work):
    """坏包负测: 缺失 slayer_q / 张量档不匹配 / v2 夹带 slayer"""
    res = {}
    # 1) 删除 slayer_q 行: 量化张量的稀疏层缺量化参数, loader 必须拒绝
    p1 = work / 'neg_no_slayer_q'
    if p1.exists():
        shutil.rmtree(p1)
    shutil.copytree(base, p1)
    cfg = (p1 / 'trk_model.cfg').read_text().splitlines()
    cfg = [l for l in cfg if not l.startswith('slayer_q ')]
    (p1 / 'trk_model.cfg').write_text('\n'.join(cfg) + '\n')
    r = run_runner(runner, p1, work / 'run_neg1', 1)
    res['missing_slayer_q_rejected'] = r.returncode != 0
    # 2) qtensor 档与 slayer_q 不一致: loader 必须拒绝
    p2 = work / 'neg_qtype_mismatch'
    if p2.exists():
        shutil.rmtree(p2)
    shutil.copytree(base, p2)
    cfg = (p2 / 'trk_model.cfg').read_text().replace('qtensor 2 u8 ', 'qtensor 2 s8 ', 1)
    (p2 / 'trk_model.cfg').write_text(cfg)
    r = run_runner(runner, p2, work / 'run_neg2', 1)
    res['qtype_mismatch_rejected'] = r.returncode != 0
    # 3) v2 包夹带 slayer: v2 维持 nSparse==0, loader 必须拒绝
    v2src = ROOT / 'tracker/c/model/gt548_uint8'
    p3 = work / 'neg_v2_sparse'
    if p3.exists():
        shutil.rmtree(p3)
    shutil.copytree(v2src, p3)
    cfg = (p3 / 'trk_model.cfg').read_text()
    cfg += 'slayer foo 10 3 1 1 1 1 4 6 6 7 0 1 134 135\n'
    (p3 / 'trk_model.cfg').write_text(cfg)
    r = run_runner(runner, p3, work / 'run_neg3', 1)
    res['v2_sparse_rejected'] = r.returncode != 0
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--runner', default=str(ROOT / 'tracker/c/build/x86_64/trk_int_sparse_test'))
    ap.add_argument('--dtypes', default='u8,s8,u16,s16')
    ap.add_argument('--work', default=str(WORK))
    ap.add_argument('--report', default=None)
    a = ap.parse_args(argv)
    runner = pathlib.Path(a.runner)
    if not runner.exists():
        raise SystemExit(f'缺少 runner: {runner} (先 make -C tracker/c ARCH=x86_64)')
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    dtypes = [x.strip() for x in a.dtypes.split(',') if x.strip()]
    checks = 0
    fails = 0
    details = {}
    base_u8 = None
    for dt in dtypes:
        # 全链 (稀疏+稠密) 1/4 核
        pack = gen_pack(work / f'chain_{dt}', 'chain', dt)
        if dt == 'u8':
            base_u8 = pack
        o1 = work / f'chain_{dt}_c1'
        o4 = work / f'chain_{dt}_c4'
        r1 = run_runner(runner, pack, o1, 1)
        r4 = run_runner(runner, pack, o4, 4)
        for res, core, out in ((r1, 1, o1), (r4, 4, o4)):
            checks += 1
            if res.returncode != 0:
                fails += 1
                details[f'chain_{dt}_c{core}_run'] = res.stderr[-500:]
                continue
            probs = verify_expected(pack, out)
            if probs:
                fails += 1
                details[f'chain_{dt}_c{core}_verify'] = probs
        # 1/4 核逐字节一致
        probs = compare_dirs(o1, o4)
        checks += 1
        if probs:
            fails += 1
            details[f'chain_{dt}_core_determinism'] = probs
        # 单层测试包
        spack = gen_pack(work / f'single_{dt}', 'single', dt)
        so = work / f'single_{dt}_c1'
        sr = run_runner(runner, spack, so, 1)
        checks += 1
        if sr.returncode != 0:
            fails += 1
            details[f'single_{dt}_run'] = sr.stderr[-500:]
        else:
            probs = verify_expected(spack, so)
            if probs:
                fails += 1
                details[f'single_{dt}_verify'] = probs
    neg = negative_tests(runner, base_u8, work)
    for k, v in neg.items():
        checks += 1
        if not v:
            fails += 1
            details['negative_' + k] = 'expected rejection but runner succeeded'
    summary = dict(checks=checks, failed=fails, dtypes=dtypes, negative=neg, details=details)
    if a.report:
        pathlib.Path(a.report).write_text(json.dumps(summary, indent=1) + '\n')
    print('[int_sparse_pack] checks=%d failed=%d negative=%s' % (
        checks, fails, json.dumps(neg)))
    if fails:
        print(json.dumps(details, indent=1)[:3000])
    return 0 if fails == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
