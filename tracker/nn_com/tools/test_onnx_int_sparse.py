#!/usr/bin/env python3
"""onnx_to_pack 稀疏量化路径端到端: ONNX → v1 扩展量化包 → C 生产运行时,
逐 op 输出与 quant_ref 独立参考逐字节对拍 (单层 subm/strided 与两层 chain).

前置: make -C tracker/nn_com ARCH=x86_64 && make -C tracker/c ARCH=x86_64
用法: python test_onnx_int_sparse.py [--runner <trk_int_sparse_test>] [--work <dir>]
"""
import argparse
import json
import pathlib
import shutil
import struct
import subprocess
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
TOOLS = ROOT / 'tracker/nn_com/tools'
WORK = ROOT / '.tmp/2026-12-15/item75-int-sparse/onnx_e2e'
PY = sys.executable
sys.path.insert(0, str(TOOLS))
import quant_ref  # noqa: E402
import int_sparse_pack as isp  # noqa: E402

QT = {'u8': 0, 's8': 1, 'u16': 2, 's16': 3}
TOK = {0: 'u8', 1: 's8', 2: 'u16', 3: 's16'}
NP_DT = {'u8': '<u1', 's8': 'i1', 'u16': '<u2', 's16': '<i2'}
ELEM = {'u8': 1, 's8': 1, 'u16': 2, 's16': 2}


def run(cmd):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True)


def parse_pack(pack):
    cfg = (pack / 'trk_model.cfg').read_text().splitlines()
    blob = (pack / 'weights.bin').read_bytes()
    tensors, ops, layers, slayers = {}, [], [], []
    segs, slayer_q, qlayer, cinits = {}, {}, {}, {}
    for ln in cfg:
        t = ln.split()
        if not t or t[0].startswith('#'):
            continue
        if t[0] == 'tensor':
            tensors[int(t[1])] = dict(kind=t[2], c=int(t[3]), h=int(t[4]), w=int(t[5]),
                                      cap=int(t[6]), qtype=None, scale=1.0, zp=0)
        elif t[0] == 'qtensor':
            zp = int(t[8])
            scale = struct.unpack('<f', struct.pack('<I', int(t[7], 16)))[0]
            tensors[int(t[1])] = dict(kind='q', c=int(t[3]), h=int(t[4]), w=int(t[5]),
                                      cap=int(t[6]), qtype=QT[t[2]], scale=scale, zp=zp)
        elif t[0] == 'op':
            ops.append(dict(idx=int(t[1]), code=int(t[2]), ins=[int(t[3]), int(t[4]), int(t[5])],
                            out=int(t[6]), param=int(t[7])))
        elif t[0] == 'layer':
            layers.append(dict(name=t[1], code=int(t[2]), k=int(t[3]), s=int(t[4]),
                               prepad=int(t[5]), pad=int(t[6]), relu=int(t[7]), cin=int(t[8]),
                               cout=int(t[9]), bufIn=int(t[10]), bufOut=int(t[11]),
                               wseg=int(t[12]), bseg=int(t[13])))
        elif t[0] == 'slayer':
            slayers.append(dict(name=t[1], code=int(t[2]), k=int(t[3]), s=int(t[4]),
                                pad=int(t[5]), relu=int(t[6]), subm=int(t[7]), cin=int(t[8]),
                                cout=int(t[9]), gh=int(t[10]), gw=int(t[11]),
                                bufIn=int(t[12]), bufCoord=int(t[13]), bufOut=int(t[14]),
                                wseg=int(t[15]), bseg=int(t[16])))
        elif t[0] == 'seg':
            segs[int(t[1])] = dict(off=int(t[2]), cnt=int(t[3]), dtype='f32')
        elif t[0] == 'qseg':
            segs[int(t[1])] = dict(off=int(t[2]), cnt=int(t[3]), dtype=t[4])
        elif t[0] == 'slayer_q':
            slayer_q[int(t[1])] = dict(dtype=QT[t[2]], mult=int(t[3]), shift=int(t[4]),
                                       scales=int(t[5]))
        elif t[0] == 'qlayer':
            qlayer[int(t[1])] = dict(axis=int(t[3]), mult=int(t[4]), shift=int(t[5]),
                                     scales=int(t[6]))
        elif t[0] == 'cinit':
            cinits[int(t[1])] = dict(seg=int(t[2]), cnt=int(t[3]))

    def seg_bytes(sid):
        s = segs[sid]
        if s['dtype'] == 'f32':
            return blob[s['off'] * 4:(s['off'] + s['cnt']) * 4]
        dt = {'s8': 'i1', 's32': '<i4', 'u32': '<u4'}[s['dtype']]
        return blob[s['off']:s['off'] + s['cnt'] * np.dtype(dt).itemsize]

    def seg_f32(sid):
        return np.frombuffer(seg_bytes(sid), dtype='<f4').astype(np.float32)

    def seg_get(sid, kind):
        dt = {'s8': np.int8, 's32': np.int32, 'u32': np.uint32}[kind]
        return np.frombuffer(seg_bytes(sid), dtype=dt).astype(np.int64)

    coords = {}
    for buf, ci in cinits.items():
        arr = seg_f32(ci['seg']).astype(np.int64).reshape(-1, 2)
        coords[buf] = torch.from_numpy(arr)
    return dict(tensors=tensors, ops=ops, layers=layers, slayers=slayers, segs=segs,
                slayer_q=slayer_q, qlayer=qlayer, coords=coords, seg_get=seg_get,
                seg_f32=seg_f32)


def expected_run(pk, input_buf, input_q, dtype):
    """按 pack 整数参数顺序执行, 返回 {opidx: (value_flat_bytes, dtype, shape, coords_or_None)}"""
    tensors = pk['tensors']
    values = {input_buf: torch.as_tensor(input_q, dtype=torch.int64)}
    cur_coords = None
    cc_buf = None
    out = {}
    for op in pk['ops']:
        code = op['code']
        i0, i1, o = op['ins'][0], op['ins'][1], op['out']
        # 坐标来源: 显式 cinit / 继承
        if i1 != 255 and i1 in pk['coords']:
            cur_coords = pk['coords'][i1].clone()
        if code in (10, 11):
            sl = pk['slayers'][op['param']]
            sq = pk['slayer_q'][op['param']]
            dtok = TOK[sq['dtype']]
            x = values[i0]
            wq = torch.from_numpy(pk['seg_get'](sl['wseg'], 's8')).reshape(
                sl['cout'], sl['cin'], 3, 3)
            bq = torch.from_numpy(pk['seg_get'](sl['bseg'], 's32'))
            mult = pk['seg_get'](sq['mult'], 's32').tolist()
            shift = pk['seg_get'](sq['shift'], 'u32').tolist()
            in_zp = tensors[i0]['zp']
            out_zp = tensors[o]['zp']
            y, oc = quant_ref.integer_sparse_conv(
                x, wq, bq, cur_coords, sl['gh'], sl['gw'], in_zp, stride=sl['s'],
                pad=sl['pad'], relu=bool(sl['relu']), subm=bool(sl['subm']), multiplier=mult,
                shift=shift, out_zp=out_zp, out_dtype=dtok)
            cur_coords = oc
            values[o] = y.to(torch.int64)
            out[op['idx']] = (values[o], dtok, oc)
        elif code == 12:
            dtok = TOK[tensors[o]['qtype']]
            y = quant_ref.integer_sparse_to_dense(values[i0], cur_coords, tensors[o]['h'],
                                                  tensors[o]['w'], tensors[o]['zp'], dtok)
            values[o] = y.to(torch.int64)
            out[op['idx']] = (values[o], dtok, cur_coords)
        elif code == 13:
            dtok = TOK[tensors[o]['qtype']]
            y = quant_ref.integer_sparse_from_dense(values[i0], cur_coords)
            values[o] = y.to(torch.int64)
            out[op['idx']] = (values[o], dtok, cur_coords)
        elif code == 4:
            ly = pk['layers'][op['param']]
            ql = pk['qlayer'][op['param']]
            dtok = TOK[tensors[o]['qtype']]
            wq = torch.from_numpy(pk['seg_get'](ly['wseg'], 's8')).reshape(
                ly['cout'], ly['cin'], ly['k'], ly['k'])
            bq = torch.from_numpy(pk['seg_get'](ly['bseg'], 's32'))
            acc = quant_ref.integer_conv_any(values[i0], wq, bq, tensors[i0]['zp'],
                                             stride=ly['s'], pad=ly['pad'] + ly['prepad'])
            y = quant_ref.requantize_tensor_dtype(
                acc, pk['seg_get'](ql['mult'], 's32').tolist(),
                pk['seg_get'](ql['shift'], 'u32').tolist(), tensors[o]['zp'], bool(ly['relu']),
                dtok)
            values[o] = y.to(torch.int64)
            out[op['idx']] = (values[o], dtok, None)
        else:
            raise SystemExit(f'unsupported op {code}')
        cc_buf = cur_coords
    return out


def test_case(work, runner, name, onnx_src, spec_in, coords, feat_f32, dtype='u8'):
    case_dir = work / name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)
    shutil.copyfile(onnx_src, case_dir / 'case.onnx')
    amax = float(np.abs(feat_f32).max()) if feat_f32.size else 0.0
    half = 127.5 if dtype == 'u8' else 32767.5
    lo, hi = quant_ref.dtype_range(dtype)
    mid = (lo + hi + 1) // 2
    scale = max(amax / half if amax > 0 else 1.0, 1e-12)
    spec = dict(dtype=dtype, inputs={spec_in: dict(scale=scale, zp=mid)}, layers={})
    (case_dir / 'spec.json').write_text(json.dumps(spec))
    pack = case_dir / 'pack'
    r = run([PY, TOOLS / 'onnx_to_pack.py', '--onnx', case_dir / 'case.onnx', '--out', pack,
             '--name', name, '--int-sparse-spec', case_dir / 'spec.json'])
    if r.returncode != 0:
        raise SystemExit('onnx_to_pack failed:\n' + r.stdout[-1500:] + r.stderr[-2000:])
    qin = quant_ref.quantize_tensor_dtype(torch.from_numpy(feat_f32.astype(np.float32)), scale,
                                          mid, dtype)
    (case_dir / 'input_feat.bin').write_bytes(quant_ref.pack_quant_tensor(qin, dtype))
    (case_dir / 'input_coords.bin').write_bytes(b'\0\0')
    pk = parse_pack(pack)
    in_buf = [op['idx'] for op in pk['ops']]
    # 找到量化输入 buf (input line)
    inbuf = None
    for ln in (pack / 'trk_model.cfg').read_text().splitlines():
        if ln.startswith('input '):
            inbuf = int(ln.split()[1])
    qin_rows = qin.to(torch.int64).reshape(-1, int(pk['tensors'][inbuf]['c']))
    exp = expected_run(pk, inbuf, qin_rows, dtype)
    problems = []
    outs = {}
    for core in (1, 4):
        od = case_dir / f'out_c{core}'
        if od.exists():
            shutil.rmtree(od)
        od.mkdir()
        rr = run([runner, pack, case_dir / 'input_feat.bin', case_dir / 'input_coords.bin',
                  core, od])
        if rr.returncode != 0:
            problems.append(f'core{core} run rc={rr.returncode} {rr.stderr[-300:]}')
            continue
        outs[core] = od
        for op in pk['ops']:
            oi, o = op['idx'], op['out']
            val, dtok, co = exp[oi]
            raw = quant_ref.pack_quant_tensor(val, dtok)
            f = od / f'op{oi:02d}_buf{o:02d}.bin'
            if not f.exists() or f.read_bytes() != raw:
                problems.append(f'core{core} op{oi} buf{o} bytes mismatch')
            sf = od / f'op{oi:02d}_buf{o:02d}.shape'
            if sf.exists():
                c, h, w, el = [int(x) for x in sf.read_text().split()]
                t = pk['tensors'][o]
                if [c, h, w] != [t['c'], t['h'], t['w']] or el != ELEM[dtok]:
                    problems.append(f'core{core} op{oi} shape {c},{h},{w},{el} vs '
                                    f'{t["c"]},{t["h"]},{t["w"]}')
            else:
                problems.append(f'core{core} op{oi} missing shape')
            if co is not None:
                cf = od / f'op{oi:02d}_coords.bin'
                want = co.numpy().astype(np.uint16).tobytes() if co.numel() else b''
                if not cf.exists() or cf.read_bytes() != want:
                    problems.append(f'core{core} op{oi} coords mismatch')
    if 1 in outs and 4 in outs:
        for f in outs[1].iterdir():
            g = outs[4] / f.name
            if not g.exists() or g.read_bytes() != f.read_bytes():
                problems.append(f'core1/4 differ {f.name}')
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--runner', default=str(ROOT / 'tracker/c/build/x86_64/trk_int_sparse_test'))
    ap.add_argument('--work', default=str(WORK))
    ap.add_argument('--report', default=None)
    a = ap.parse_args(argv)
    runner = pathlib.Path(a.runner)
    if not runner.exists():
        raise SystemExit(f'缺少 runner {runner}')
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    cases_dir = work / 'cases'
    if not (cases_dir / 'case_manifest.json').exists():
        r = run([PY, TOOLS / 'make_test_onnx.py', '--workdir', cases_dir])
        if r.returncode != 0:
            raise SystemExit('make_test_onnx failed:\n' + r.stderr[-2000:])
    import onnx
    from onnx import numpy_helper
    man = json.loads((cases_dir / 'case_manifest.json').read_text())['cases']
    byname = {c['name']: c for c in man}
    checks = 0
    fails = 0
    details = {}
    for name, onnx_name in (('sparse_subm_e2e', 'sparse_subm'), ('sparse_strided_e2e', 'sparse_strided'),
                            ('sparse_chain_e2e', 'sparse_chain')):
        c = byname[onnx_name]
        model = onnx.load(str(c['onnx']))
        coords = None
        for init in model.graph.initializer:
            if init.name == 'coords':
                coords = np.asarray(numpy_helper.to_array(init))
        in_name = model.graph.input[0].name
        feat = np.fromfile(c['inp'], dtype='<f4')
        probs = test_case(work, runner, name, c['onnx'], in_name, coords, feat)
        checks += 1
        if probs:
            fails += 1
            details[name] = probs
    report = dict(checks=checks, failed=fails, details=details)
    if a.report:
        pathlib.Path(a.report).write_text(json.dumps(report, indent=1) + '\n')
    print('[onnx_int_sparse] checks=%d failed=%d' % (checks, fails))
    if fails:
        print(json.dumps(details, indent=1)[:3000])
    return 0 if fails == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
