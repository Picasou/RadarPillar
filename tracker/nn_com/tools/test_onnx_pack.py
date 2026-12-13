#!/usr/bin/env python3
"""onnx_to_pack 端到端测试: 生成 ONNX → 转 pack → C runner (x86_64 / aarch64 qemu) 对拍.

覆盖:
  dense_ops       Conv/BN/ReLU/ConvTranspose/Add/Concat → ORT 参考
  linear_gemm     Gemm+bias+ReLU (M=1) → ORT 参考
  linear_matmul   MatMul+Add+ReLU (M=1) → ORT 参考
  sparse_subm/strided/chain  自定义 nnc 域稀疏 op → golden 参考
  attn_split/proj/custom  两种标准 attention 链与整块 custom op → ORT 参考 + 不兼容模式负测
  gt548_dense     真实 ckpt → dense ONNX → pack; 与旧 pack 逐层权重/输出对比 + ORT 对比
  gt548_full      点云 → 完整 ONNX → pack → logits; 前置14段/24 conv层权重及新旧输出逐位对比

用法 (仓库根目录):
    /home/admin/anaconda3/bin/python tracker/nn_com/tools/test_onnx_pack.py \
        [--arch x86_64,aarch64] [--skip-gt548]
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / 'tracker/nn_com/tools'
PY = sys.executable
QEMU = 'qemu-aarch64-static'
SYSROOT = '/home/admin/sdk_axu4ev/sysroots/cortexa72-cortexa53-xilinx-linux'
GT548_CKPT = ('/home/admin/projects/RadarPillar/output/train_log/msr/'
              '202611222331_rpillar_msrv2_pp64_ch2d_veltrunk_gt548_normal_'
              'msrv2_pp64_ch2d_veltrunk_gt548_normal/best.pth')
GT548_ONNX = ROOT / 'tracker/nn_com/build/onnx/gt548_dense.onnx'
REF_PACK = ROOT / 'tracker/c/model/gt548_normal'
WORK = ROOT / 'tracker/nn_com/build/onnx_pack'

PASS = 0
FAIL = 0


def ok(name, detail=''):
    global PASS
    PASS += 1
    print(f'[pass] {name} {detail}')


def bad(name, detail=''):
    global FAIL
    FAIL += 1
    print(f'[FAIL] {name} {detail}')


def run(cmd, cwd=None):
    return subprocess.run([str(c) for c in cmd], cwd=str(cwd or ROOT),
                          capture_output=True, text=True)


def build(arch):
    r = run(['make', 'ARCH=' + arch], cwd=ROOT / 'tracker/nn_com')
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit(f'构建 {arch} 失败')


def convert(onnx_path, out_dir, name, extra=None):
    t0 = time.perf_counter()
    cmd = [PY, TOOLS / 'onnx_to_pack.py', '--onnx', onnx_path, '--out', out_dir,
           '--name', name]
    if extra:
        cmd += extra
    r = run(cmd)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        print(r.stdout[-1500:])
        print(r.stderr[-1500:])
        raise SystemExit(f'转换 {name} 失败')
    return dt, r.stdout.strip()


def pack_cmd(arch, pack_dir):
    binp = ROOT / f'tracker/nn_com/build/{arch}/nnc_pack_run'
    cmd = [binp, pack_dir]
    if arch == 'aarch64':
        cmd = [QEMU, '-cpu', 'cortex-a53', '-L', SYSROOT] + cmd
    return cmd


def run_pack(arch, pack_dir, inp, out, extra=None):
    cmd = pack_cmd(arch, pack_dir) + ['--in', inp, '--out', out]
    if extra:
        cmd += extra
    r = run(cmd)
    if r.returncode != 0:
        print(r.stdout[-1000:])
        print(r.stderr[-1000:])
        return False, r.stderr
    return True, r.stdout.strip()


def cmp_f32(name, got_path, ref_path, tol):
    got = np.fromfile(got_path, dtype=np.float32)
    ref = np.fromfile(ref_path, dtype=np.float32)
    if got.shape != ref.shape:
        bad(name, f'形状 {got.shape} vs {ref.shape}')
        return None
    d = float(np.max(np.abs(got - ref))) if got.size else 0.0
    if d <= tol:
        ok(name, f'max_abs {d:.3g} <= {tol:g}')
    else:
        bad(name, f'max_abs {d:.3g} > {tol:g}')
    return d


def cmp_coords(name, got_path, ref_path):
    got = np.fromfile(got_path, dtype=np.uint16)
    ref = np.fromfile(ref_path, dtype=np.uint16)
    if got.shape != ref.shape:
        bad(name, f'坐标数量 {got.size // 2} vs {ref.size // 2}')
        return
    if np.array_equal(got, ref):
        ok(name, f'{got.size // 2} 行逐位')
    else:
        bad(name, '坐标不一致')


def parse_pack(pack_dir):
    segs, layers = {}, {}
    for ln in (Path(pack_dir) / 'trk_model.cfg').read_text().splitlines():
        t = ln.split()
        if not t or t[0].startswith('#'):
            continue
        if t[0] == 'seg':
            segs[int(t[1])] = (int(t[2]), int(t[3]))
        elif t[0] == 'layer':
            layers[t[1]] = dict(op=int(t[2]), k=int(t[3]), s=int(t[4]), pre=int(t[5]),
                                pad=int(t[6]), relu=int(t[7]), cin=int(t[8]), cout=int(t[9]),
                                w=int(t[12]), b=int(t[13]))
    w = np.fromfile(Path(pack_dir) / 'weights.bin', dtype=np.float32)
    return segs, layers, w


def compare_gt548_weights(new_pack):
    if not REF_PACK.exists():
        print(f'[skip] 旧 pack 不存在: {REF_PACK}')
        return
    so, lo, wo = parse_pack(REF_PACK)
    sn, ln, wn = parse_pack(new_pack)
    names = [n for n in ln if n.startswith(('blk', 'deblock', 'head'))]
    max_d = 0.0
    bad_layer = []
    for n in names:
        if n not in lo:
            bad_layer.append((n, 'missing'))
            continue
        for key in ('w', 'b'):
            a = wo[so[lo[n][key]][0]:so[lo[n][key]][0] + so[lo[n][key]][1]]
            b = wn[sn[ln[n][key]][0]:sn[ln[n][key]][0] + sn[ln[n][key]][1]]
            if a.shape != b.shape:
                bad_layer.append((n, key, a.shape, b.shape))
                continue
            max_d = max(max_d, float(np.max(np.abs(a - b))) if a.size else 0.0)
            if not np.array_equal(a.view(np.uint32), b.view(np.uint32)):
                bad_layer.append((n, key, '位模式不一致'))
    if bad_layer or len(names) != 24:
        bad('gt548 逐层权重', f'{len(names)} 层, 差异 {bad_layer[:4]}')
    else:
        ok('gt548 逐层权重', f'{len(names)} 层权重/bias 位模式相同, max_abs {max_d:.3g}')
    # conv 参数 (k/s/pad/relu/cin/cout); prepad/pad 拆分可能不同, 只比总量
    diff = []
    for n in names:
        if n not in lo:
            continue
        a, b = lo[n], ln[n]
        if (a['op'], a['k'], a['s'], a['pre'] + a['pad'], a['relu'], a['cin'], a['cout']) != \
           (b['op'], b['k'], b['s'], b['pre'] + b['pad'], b['relu'], b['cin'], b['cout']):
            diff.append(n)
    if diff:
        bad('gt548 层形状', str(diff[:4]))
    else:
        ok('gt548 层形状', f'{len(names)} 层 k/s/pad_total/relu/cin/cout 一致')


def make_gt548_slice(ref_pack, out_dir):
    """从旧 31-op pack 切出 dense 子图 (op 4..29), 供 nnc_pack_run 运行."""
    ops, segs, layers = [], [], []
    for ln in (Path(ref_pack) / 'trk_model.cfg').read_text().splitlines():
        t = ln.split()
        if not t or t[0].startswith('#'):
            continue
        if t[0] == 'op' and int(t[2]) in (4, 5, 6, 7):
            ops.append(ln)
        elif t[0] == 'seg':
            segs.append(ln)
        elif t[0] == 'layer':
            layers.append(ln)
    if len(ops) != 26:
        raise SystemExit(f'旧 pack dense op 数 {len(ops)} != 26')
    caps = {2: (32, 80, 200), 3: (64, 40, 100), 4: (64, 40, 100), 5: (64, 40, 100),
            6: (64, 20, 50), 7: (64, 20, 50), 8: (64, 10, 25), 9: (64, 10, 25),
            10: (64, 40, 100), 11: (64, 40, 100), 12: (64, 40, 100),
            13: (192, 40, 100), 14: (5, 40, 100), 15: (64, 40, 100)}
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    lines = ['# 旧 gt548 pack 的 dense 切片 (测试用, 自动生成)'] + ops + segs + layers
    for b, (c, h, w) in caps.items():
        lines.append(f'tensor {b} f32 {c} {h} {w} {c * h * w}')
    lines.append('input 2 f32')
    lines.append('output 14')
    (out / 'trk_model.cfg').write_text('\n'.join(lines) + '\n')
    shutil.copy(Path(ref_pack) / 'weights.bin', out / 'weights.bin')
    (out / 'meta_flat.txt').write_text('pack_name gt548_dense_slice\n')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='onnx_to_pack 端到端测试')
    ap.add_argument('--arch', default='x86_64,aarch64')
    ap.add_argument('--skip-gt548', action='store_true')
    ap.add_argument('--skip-full', action='store_true', help='跳过整网 (点云→logits) 用例')
    ap.add_argument('--arm-frames', type=int, default=3, help='aarch64/qemu 整网帧数上限, 0=全部')
    ap.add_argument('--workdir', default=str(WORK))
    ap.add_argument('--golden-net', default=str(ROOT / 'tracker/nn_com/golden/net'), help='只读整网golden路径')
    ap.add_argument('--reuse-onnx-dir', help='复用已有gt548_dense/full.onnx及sidecar，不重导模型')
    args = ap.parse_args(argv)
    archs = [a.strip() for a in args.arch.split(',') if a.strip()]
    work = Path(args.workdir)
    cases_dir = work / 'cases'
    work.mkdir(parents=True, exist_ok=True)

    for a in archs:
        build(a)

    r = run([PY, TOOLS / 'make_test_onnx.py', '--workdir', cases_dir,
             '--golden', Path(args.golden_net).parent])
    if r.returncode != 0:
        print(r.stdout[-1500:])
        print(r.stderr[-1500:])
        raise SystemExit('生成测试 ONNX 失败')
    print(r.stdout.strip())

    manifest = json.loads((cases_dir / 'case_manifest.json').read_text())
    for case in manifest['cases']:
        name = case['name']
        pack = work / (name + '_pack')
        dt, stdout = convert(case['onnx'], pack, name)
        m = {a: (None, None) for a in archs}
        for a in archs:
            out = work / f'{name}.{a}.out.bin'
            good, msg = run_pack(a, pack, case['inp'], out)
            if not good:
                bad(f'{name}/{a} 运行', msg)
                continue
            d = cmp_f32(f'{name}/{a} 特征', out, case['ref'], case['tol'])
            coords = case.get('ref_coords')
            if coords:
                cout = work / f'{name}.{a}.coords.bin'
                good2, msg2 = run_pack(a, pack, case['inp'], out,
                                       extra=['--out-coords', cout])
                if not good2:
                    bad(f'{name}/{a} 坐标 dump', msg2)
                else:
                    cmp_coords(f'{name}/{a} 坐标', cout, coords)
        print(f'[conv] {name}: {dt * 1e3:.1f} ms, {sum(f.stat().st_size for f in pack.iterdir())} B')

    # 负测: 结构看似 attention 但 QKV 切分/scale/eps 改变时不得静默折成不同语义.
    import onnx
    from onnx import numpy_helper
    for label in ('slice_bounds', 'ln_eps', 'scale', 'custom_width'):
        source = 'attn_custom.onnx' if label == 'custom_width' else 'attn_split.onnx'
        model = onnx.load(str(cases_dir / source))
        if label == 'slice_bounds':
            for t in model.graph.initializer:
                if t.name == 'st0':
                    t.CopyFrom(numpy_helper.from_array(np.array([1], np.int64), t.name))
        elif label == 'ln_eps':
            for node in model.graph.node:
                if node.op_type == 'LayerNormalization':
                    for attr in node.attribute:
                        if attr.name == 'epsilon':
                            attr.f = 1e-3
        elif label == 'scale':
            for node in model.graph.node:
                if list(node.output) == ['sc_s']:
                    node.input[0], node.input[1] = node.input[1], node.input[0]
        else:
            for attr in model.graph.node[0].attribute:
                if attr.name == 'd':
                    attr.i = 16
        path = cases_dir / f'reject_{label}.onnx'
        onnx.save(model, str(path))
        result = run([PY, TOOLS / 'onnx_to_pack.py', '--onnx', path,
                      '--out', work / f'reject_{label}_pack'])
        (ok if result.returncode == 2 and '[error]' in result.stderr else bad)(
            f'attention 拒绝不兼容 {label}', f'exit={result.returncode}')

    if not args.skip_gt548:
        if not args.reuse_onnx_dir and not Path(GT548_CKPT).exists():
            print(f'[skip] gt548 ckpt 不存在: {GT548_CKPT}')
        else:
            dense_onnx = Path(args.reuse_onnx_dir) / 'gt548_dense.onnx' if args.reuse_onnx_dir else GT548_ONNX
            r = (subprocess.CompletedProcess([], 0, '', '') if args.reuse_onnx_dir else
                 run([PY, TOOLS / 'export_dense_onnx.py', '--ckpt', GT548_CKPT, '--out', dense_onnx]))
            if r.returncode != 0:
                print(r.stdout[-1500:])
                print(r.stderr[-1500:])
                bad('gt548 ONNX 导出')
            else:
                ok('gt548 ONNX 复用' if args.reuse_onnx_dir else 'gt548 ONNX 导出', f'{dense_onnx.stat().st_size} B')
                pack = work / 'gt548_dense_pack'
                layers_json = dense_onnx.with_suffix('.layers.json')
                dt, _ = convert(dense_onnx, pack, 'gt548_dense',
                                ['--layer-names', layers_json])
                print(f'[conv] gt548_dense: {dt * 1e3:.1f} ms, '
                      f'{sum(f.stat().st_size for f in pack.iterdir())} B')
                compare_gt548_weights(pack)

                rng = np.random.RandomState(1234)
                x = rng.randn(1, 32, 80, 200).astype(np.float32)
                inp = work / 'gt548.in.bin'
                x.tofile(inp)
                import onnxruntime as ort
                sess = ort.InferenceSession(str(dense_onnx),
                                            providers=['CPUExecutionProvider'])
                y = sess.run(None, {'spatial_features': x})[0].astype(np.float32)
                ort_ref = work / 'gt548.ort.bin'
                y.tofile(ort_ref)
                # 新 pack vs ORT (跨实现, 深网累计舍入按 1e-4 记, 同时打印实际值)
                for a in archs:
                    out = work / f'gt548.{a}.out.bin'
                    good, msg = run_pack(a, pack, inp, out)
                    if not good:
                        bad(f'gt548/{a} 运行', msg)
                        continue
                    cmp_f32(f'gt548/{a} vs ORT', out, ort_ref, 1e-4)
                # 旧 dense 切片: 同 nnc 执行, 应 <=1e-6
                if REF_PACK.exists():
                    sl = make_gt548_slice(REF_PACK, work / 'gt548_old_slice')
                    for a in archs:
                        out = work / f'gt548_old.{a}.bin'
                        good, msg = run_pack(a, sl, inp, out)
                        if not good:
                            bad(f'gt548_old/{a} 运行', msg)
                            continue
                        cmp_f32(f'gt548/{a} vs 旧 pack 切片', work / f'gt548.{a}.out.bin',
                                out, 1e-6)

    if not args.skip_gt548 and not args.skip_full:
        test_gt548_full(archs, work, args)

    print(f'\n===== pack 测试: PASS {PASS}, FAIL {FAIL} =====')
    return 0 if FAIL == 0 else 1


def make_old_full_slice(ref_pack, out_dir):
    """旧 31-op pack 去掉末尾 decode op 的切片 (测试用): 点云 → logits 的 30 个 op.

    旧格式不带 vfe/attn 参数行 (旧 loader 按硬编码段号 0–13 填), 这里按同一约定补上等价行,
    权重与算子表不动, 只为让 nnc_pack_run 能加载. decode 的调用按职责边界在 tracker/c.
    """
    caps = {0: (1, 65535, 6), 1: (32, 3096, 1), 2: (32, 80, 200), 3: (64, 40, 100), 4: (64, 40, 100),
            5: (64, 40, 100), 6: (64, 40, 100), 7: (64, 40, 100), 8: (64, 20, 50), 9: (64, 10, 25),
            10: (64, 40, 100), 11: (64, 40, 100), 12: (64, 40, 100), 13: (192, 40, 100),
            14: (5, 40, 100), 15: (64, 40, 100)}
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    lines = []
    for ln in (Path(ref_pack) / 'trk_model.cfg').read_text().splitlines():
        t = ln.split()
        if t and not t[0].startswith('#') and t[0] == 'op' and int(t[1]) == 30:
            continue
        lines.append(ln)
    for b, (c, h, w) in caps.items():
        lines.append(f'tensor {b} f32 {c} {h} {w} {c * h * w}')
    eps_bits = int(np.float32(1e-5).view(np.uint32))
    lines.append('vfe 0 12 32 0 1')
    lines.append('attn 0 32 32 %08x %s' % (eps_bits, ' '.join(str(i) for i in range(2, 14))))
    lines.append('pillar 200 80 1 0.5 20 0 -20 -10 200 20 10 16')
    lines.append('input 0 f32')
    lines.append('output 14')
    (out / 'trk_model.cfg').write_text('\n'.join(lines) + '\n')
    shutil.copy(Path(ref_pack) / 'weights.bin', out / 'weights.bin')
    (out / 'meta_flat.txt').write_text('pack_name gt548_old_full_slice\n')
    return out


def net_frames(golden_net):
    """golden/net 的帧清单 [(frame, pts 路径, 点数)], 按帧名排序."""
    out = []
    for p in sorted(Path(golden_net).glob('frame_*.pts.bin')):
        name = p.name[len('frame_'):-len('.pts.bin')]
        out.append((name, p, p.stat().st_size // 24))
    return out


def test_gt548_full(archs, work, args):
    """整网: 点云 → logits. 新 pack 的权重段逐位 == golden/net, 输出逐位 == 旧 pack, 并在 golden 容差内."""
    golden_net = Path(args.golden_net)
    if not args.reuse_onnx_dir and not Path(GT548_CKPT).exists():
        print(f'[skip] gt548 ckpt 不存在: {GT548_CKPT}')
        return
    if not (golden_net / 'weights.bin').exists():
        print(f'[skip] golden/net 不存在: {golden_net}')
        return
    full_onnx = Path(args.reuse_onnx_dir) / 'gt548_full.onnx' if args.reuse_onnx_dir else GT548_ONNX.with_name('gt548_full.onnx')
    r = (subprocess.CompletedProcess([], 0, '', '') if args.reuse_onnx_dir else
         run([PY, TOOLS / 'export_full_onnx.py', '--ckpt', GT548_CKPT, '--out', full_onnx]))
    if r.returncode != 0:
        print(r.stdout[-1500:])
        print(r.stderr[-1500:])
        bad('gt548 整网 ONNX 导出')
        return
    ok('gt548 整网 ONNX 复用' if args.reuse_onnx_dir else 'gt548 整网 ONNX 导出', f'{full_onnx.stat().st_size} B')

    pack = work / 'gt548_full_pack'
    dt, _ = convert(full_onnx, pack, 'gt548_full',
                    ['--layer-names', full_onnx.with_suffix('.layers.json'),
                     '--meta-json', full_onnx.with_suffix('.meta.json')])
    print(f'[conv] gt548_full: {dt * 1e3:.1f} ms, '
          f'{sum(f.stat().st_size for f in pack.iterdir())} B')
    compare_full_weights(pack, golden_net)
    meta = {}
    for ln in (pack / 'meta_flat.txt').read_text().splitlines():
        t = ln.split()
        if t and t[0].startswith(('dec_', 'ell_')):
            meta[t[0]] = [float(v) for v in t[1:]]
    expected = json.loads(full_onnx.with_suffix('.meta.json').read_text())
    expected = {k: np.asarray(v).reshape(-1) for k, v in expected.items()
                if k.startswith(('dec_', 'ell_'))}
    (ok if set(meta) == set(expected) and all(np.array_equal(
        np.asarray(meta[k], np.float32), np.asarray(v, np.float32))
        for k, v in expected.items()) else bad)('gt548_full 后处理阈值',
                                               f'{len(meta)} 个 dec_*/ell_* 键仅存元数据')
    kinds = [int(ln.split()[2]) for ln in (pack / 'trk_model.cfg').read_text().splitlines()
             if ln.startswith('op ')]
    (ok if kinds[:4] == [0, 1, 2, 3] and len(kinds) == 30 and
     not set(kinds).intersection({8, 14}) else bad)('gt548_full 算子边界',
                                                 '30 op, Pillarize/VFE/attention/scatter → logits, 无 decode')

    # 逐帧: 同实现要求位模式一致; PyTorch golden 按 API.md 的 logits/head 逐元素容差比较.
    # 容量负测单列, 必须确认新旧 runner 都在 net_run 中进入 Fault, 不能计作 logits 逐位通过.
    frames = net_frames(golden_net)
    if not frames:
        bad('gt548_full 帧清单', 'golden/net 没有点云帧')
        return
    old_slice = make_old_full_slice(REF_PACK, work / 'gt548_old_full_slice') if REF_PACK.exists() else None
    for a in archs:
        run_frames = frames if a == 'x86_64' or args.arm_frames == 0 else frames[:args.arm_frames]
        n_out = sum('over_capacity' not in name for name, _, _ in run_frames)
        n_over = len(run_frames) - n_out
        n_bit = n_tol = n_fault = 0
        worst = 0.0
        for name, pts, n in run_frames:
            out = work / f'full_{name}.{a}.bin'
            extra = ['--in', pts, '--in-shape', f'1,{n},6', '--out', out]
            rnew = run(pack_cmd(a, pack) + extra)
            rold = None
            if old_slice is not None:
                ob = work / f'full_{name}.old.{a}.bin'
                rold = run(pack_cmd(a, old_slice) + extra[:-1] + [ob])
            if 'over_capacity' in name:
                fault = rnew.returncode == 1 and 'nnc_net_run 失败 (state=2)' in rnew.stderr
                if rold is not None:
                    fault &= rold.returncode == 1 and 'nnc_net_run 失败 (state=2)' in rold.stderr
                n_fault += fault
                if not fault:
                    print(f'    {name}: 容量负测未按预期 Fault: {rnew.stderr.strip()[:120]}')
                continue
            if rnew.returncode != 0:
                print(f'    {name}: 新 pack 运行失败 {rnew.stderr.strip()[:120]}')
                continue
            # golden: frame meta 的 logits 节点给出 ref.bin 内的偏移.
            shape = None
            for ln in (golden_net / f'frame_{name}.meta').read_text().splitlines():
                t = ln.split()
                if t and t[0] == 'node' and t[1] == 'logits':
                    shape = tuple(int(v) for v in t[2:6])
            if shape is None:
                bad(f'gt548_full/{a}/{name}', 'golden 缺少 logits 节点')
                continue
            off, c, h, w = shape
            ref = np.fromfile(golden_net / f'frame_{name}.ref.bin', dtype=np.float32)
            ref = ref[off:off + c * h * w]
            got = np.fromfile(out, dtype=np.float32)
            same_shape = got.shape == ref.shape and got.size == c * h * w
            d = float(np.max(np.abs(got - ref))) if same_shape else float('inf')
            worst = max(worst, d)
            close = same_shape and np.all(np.isfinite(got)) and np.all(
                np.abs(got - ref) <= 1e-4 + 1e-4 * np.abs(ref))
            n_tol += close
            if not close:
                print(f'    {name}: golden 容差不通过, max_abs={d:.3g}')
            if rold is not None:
                if rold.returncode == 0:
                    old = np.fromfile(ob, dtype=np.float32)
                    equal = got.shape == old.shape and np.array_equal(
                        got.view(np.uint32), old.view(np.uint32))
                    n_bit += equal
                    if not equal:
                        print(f'    {name}: 新旧 pack 的 logits 位模式不一致')
                else:
                    print(f'    {name}: 旧 pack 运行失败 {rold.stderr.strip()[:120]}')
        (ok if n_tol == n_out else bad)(
            f'gt548_full/{a} vs golden 整网容差',
            f'{n_tol}/{n_out} 帧 (逐元素 atol 1e-4, rtol 1e-4, max_abs {worst:.3g})')
        if old_slice is not None:
            (ok if n_bit == n_out else bad)(f'gt548_full/{a} vs 旧 pack 逐位',
                                          f'{n_bit}/{n_out} 帧输出位模式相同')
        if n_over:
            (ok if n_fault == n_over else bad)(f'gt548_full/{a} 容量负测',
                                              f'{n_fault}/{n_over} 帧新旧 pack 均 Fault')
        print(f'[coverage] gt548_full/{a}: {len(run_frames)}/{len(frames)} 帧, '
              f'logits {n_out}, 容量负测 {n_over}')


def compare_full_weights(new_pack, golden_net):
    """整网权重: 前置段 0–13 逐位 == golden/net/weights.bin; conv 层逐位 == 旧 pack."""
    segs, layers, w = parse_pack(new_pack)
    wg = np.fromfile(golden_net / 'weights.bin', dtype=np.float32)
    gs = {}
    for ln in (golden_net / 'weights.meta').read_text().splitlines():
        t = ln.split()
        if t and t[0] == 'seg':
            gs[t[1]] = (int(t[2]), int(t[3]))
    names = ['vfe_w', 'vfe_b', 'attn_wqkv', 'attn_bqkv', 'attn_wout', 'attn_bout', 'attn_ln1w',
             'attn_ln1b', 'attn_wff1', 'attn_bff1', 'attn_wff2', 'attn_bff2', 'attn_ln2w', 'attn_ln2b']
    diff = []
    for i, nm in enumerate(names):
        o, c = segs[i]
        go, gc = gs[nm]
        if c != gc or not np.array_equal(w[o:o + c].view(np.uint32),
                                         wg[go:go + gc].view(np.uint32)):
            diff.append(nm)
    if diff:
        bad('gt548_full 前置权重段 0–13', f'与 golden/net 不一致: {diff[:4]}')
    else:
        ok('gt548_full 前置权重段 0–13', '14 段与 golden/net 逐位相同')
    if REF_PACK.exists():
        compare_gt548_weights(new_pack)


if __name__ == '__main__':
    sys.exit(main())
