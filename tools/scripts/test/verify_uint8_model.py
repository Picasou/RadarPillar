#!/usr/bin/env python3
"""UINT8 三口径验证: 同量化输入子图 / 同点云独立整网 / 相对 FP32 精度。

用法:
  verify_uint8_model.py --checkpoint CKPT --quant-manifest ptq/manifest.json \
      --pack tracker/c/model/gt548_uint8 --runner <trk_model_quant_test> \
      --frame-list eval_list.json --cores 1,2,3,4 --out <证据目录> \
      [--fp32-pack tracker/c/model/gt548_full] [--skip-subgraph] [--skip-precision]
"""
import argparse
import ctypes as ct
import hashlib
import json
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tracker/nn_com/tools'))
from quant_ref import run_integer_graph, multiplier_shift, quantize_f32, dequantize_u8
from quant_front import front_c, load_front_params
from quantize_gt548 import float_graph


class Param(ct.Structure):
    _fields_ = [('cin', ct.c_uint32), ('cout', ct.c_uint32), ('h', ct.c_uint32), ('w', ct.c_uint32),
                ('k', ct.c_uint32), ('stride', ct.c_uint32), ('pad', ct.c_uint32),
                ('transposed', ct.c_uint32), ('signedInput', ct.c_uint32), ('zeroPoint', ct.c_int32),
                ('outZeroPoint', ct.c_int32), ('relu', ct.c_uint32), ('weight', ct.c_void_p),
                ('bias', ct.c_void_p), ('multiplier', ct.c_void_p), ('shift', ct.c_void_p)]


def sha(data):
    """
    字节摘要: bytes/ndarray → sha256
    """
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def build_libquant(nnc_root, out):
    """
    编译整数内核共享库: 同量化输入子图比较用 (不调用生产 loader)
    """
    out.mkdir(parents=True, exist_ok=True)
    libpath = out / 'libquant.so'
    srcs = ['src/ref/nnc_quant.c', 'src/ref/nnc_conv2d_quant.c', 'src/ref/nnc_gemm_quant.c',
            'src/neon/nnc_gemm_quant_neon.c']
    subprocess.run(['gcc', '-O2', '-std=c99', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                    '-I', str(nnc_root / 'include'), *[str(nnc_root / s) for s in srcs],
                    '-lm', '-o', str(libpath)], check=True)
    lib = ct.CDLL(str(libpath))
    lib.nnc_qworkspace_bytes.argtypes = [ct.c_uint32] * 3
    lib.nnc_qworkspace_bytes.restype = ct.c_size_t
    lib.nnc_qconv_run.argtypes = [ct.POINTER(Param), ct.c_void_p, ct.c_void_p, ct.c_void_p,
                                  ct.c_size_t, *([ct.c_uint32] * 5)]
    lib.nnc_requantize_s32.argtypes = [ct.c_int32, ct.c_int32, ct.c_uint32, ct.c_int32, ct.c_uint8,
                                       ct.POINTER(ct.c_uint8)]
    return lib


def run_subgraph(spec, qin, lib, cores, out):
    """
    同量化输入子图: 独立 torch int64 参考 vs C 整数内核, 逐节点逐字节
    """
    heads, reference = run_integer_graph(torch.from_numpy(qin), spec, capture=True)
    values = {'scatter_q': qin}
    different = []
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for op in spec['ops']:
        name = op['name']
        if op['kind'] == 'concat':
            arrays = []
            for source in op['inputs']:
                iq, oq = spec['edges'][source], spec['edges'][name]
                m, r = multiplier_shift(iq['scale'] / oq['scale'])
                x = values[source]
                arr = np.empty_like(x)
                for index in range(x.size):
                    q = ct.c_uint8()
                    ok = lib.nnc_requantize_s32(int(x.flat[index]) - iq['zp'], m, r, oq['zp'], 0,
                                                ct.byref(q))
                    if not ok:
                        raise RuntimeError('concat requant rejected')
                    arr.flat[index] = q.value
                arrays.append(arr)
            actual = np.concatenate(arrays, axis=0)
        else:
            x = values[op['inputs'][0]]
            w = op['weight'].numpy()
            b = op['bias'].numpy()
            m = np.asarray(op['multiplier'], dtype=np.int32)
            r = np.asarray(op['shift'], dtype=np.uint32)
            shape = reference[name].shape
            actual = np.empty(tuple(shape), dtype=np.uint8)
            iq, oq = spec['edges'][op['inputs'][0]], spec['edges'][name]
            p = Param(x.shape[0], shape[0], x.shape[1], x.shape[2], w.shape[-1], op['stride'],
                      op['pad'], op['kind'] == 'convt', 0, iq['zp'], oq['zp'], op['relu'],
                      w.ctypes.data, b.ctypes.data, m.ctypes.data, r.ctypes.data)
            size = lib.nnc_qworkspace_bytes(64, 8, 64)
            for core in range(cores):
                scratch = (ct.c_uint8 * (size + 128))()
                ct.memset(scratch, 0xa5, size + 128)
                ok = lib.nnc_qconv_run(ct.byref(p), x.ctypes.data, actual.ctypes.data,
                                       ct.addressof(scratch) + 64, size, 64, 8, 64, core, cores)
                if not ok:
                    raise RuntimeError('C integer Conv rejected ' + name)
                if bytes(scratch[:64]) != b'\xa5' * 64 or bytes(scratch[size + 64:]) != b'\xa5' * 64:
                    raise RuntimeError('workspace canary ' + name)
        expected = reference[name].numpy()
        bad = np.argwhere(actual != expected)
        if len(bad):
            index = tuple(int(v) for v in bad[0])
            different.append(dict(node=name, index=list(index), c=int(actual[index]),
                                  reference=int(expected[index]), different=int(len(bad))))
        values[name] = actual
        np.ascontiguousarray(actual).tofile(out / (name + '.c.u8.bin'))
        np.ascontiguousarray(expected).tofile(out / (name + '.ref.u8.bin'))
    return dict(comparison='same_quantized_input_subgraph', nodes=len(reference), cores=cores,
                differences=different, all_match=not different,
                elapsed_s=round(time.monotonic() - start, 3),
                workspace_bytes_per_core=lib.nnc_qworkspace_bytes(64, 8, 64),
                execution='same frozen UINT8 input; C kernels vs independent torch int64 reference')


def pack_maps(pack_dir):
    """
    解析 v2 包: 逻辑节点名 ↔ buffer id, Q 边界节点
    """
    layers = {}
    tensors = {}
    ops = []
    qconcat_ops = set()
    for line in (pack_dir / 'trk_model.cfg').read_text().splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == 'layer':
            layers[t[1]] = dict(op=int(t[2]), bufIn=int(t[10]), bufOut=int(t[11]))
        elif t[0] == 'tensor2':
            tensors[int(t[1])] = dict(dtype=int(t[2]), c=int(t[3]), h=int(t[4]), w=int(t[5]),
                                      bytes=int(t[6]))
        elif t[0] == 'op':
            ops.append(dict(idx=int(t[1]), op=int(t[2]), ins=[int(x) for x in t[3:6]],
                            out=int(t[6]), param=int(t[7])))
        elif t[0] == 'qconcat':
            qconcat_ops.add(int(t[1]))
    buf2name = {}
    for name, info in layers.items():
        buf2name[info['bufOut']] = name
    q_buf = None
    for op in ops:
        if op['op'] == 15:  # QUANTIZE: f32 前置 dump 名按输入 buf, u8 节点按输出 buf
            q_buf = op['ins'][0]
            buf2name[op['out']] = 'scatter_q'
        if op['op'] == 17:  # SCATTER_U8 融合: 无 f32 填图缓冲, 直接产出 scatter_q
            buf2name[op['out']] = 'scatter_q'
        if op['op'] == 6 and op['idx'] in qconcat_ops and tensors.get(op['out'], {}).get('dtype') == 1:
            buf2name[op['out']] = 'neck_concat'
    return layers, tensors, ops, buf2name, q_buf


def c_run(runner, pack, points, core, out, dets=False):
    """
    生产 runner 执行一帧: 返回 (rc, stdout)
    """
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(runner), str(pack), str(points), str(core), str(out)]
    if dets:
        cmd.append('dets')
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def compare_dumps(dump_dir, buf2name, tensors, ref_nodes, qin, q_buf, bev):
    """
    逐节点比较 C dump 与独立参考: 返回差异列表与节点证据
    """
    evidence = {}
    diffs = []
    for buf, name in sorted(buf2name.items()):
        t = tensors.get(buf)
        if t is None:
            continue
        path = dump_dir / ('%02u_u8.bin' % buf)
        if name == 'scatter_q':
            expected = np.asarray(qin).ravel()
        elif name in ref_nodes:
            expected = np.asarray(ref_nodes[name].numpy()).ravel()
        else:
            diffs.append(dict(node=name, reason='missing reference'))
            continue
        if not path.exists():
            diffs.append(dict(node=name, reason='missing C dump'))
            continue
        actual = np.fromfile(path, dtype=np.uint8)
        if actual.size != expected.size:
            diffs.append(dict(node=name, reason='size', c=int(actual.size),
                              reference=int(expected.size)))
            continue
        bad = np.argwhere(actual != expected)
        item = dict(node=name, buffer=buf, bytes=int(actual.size),
                    c_sha256=sha(actual), ref_sha256=sha(expected))
        if len(bad):
            index = tuple(int(v) for v in bad[0])
            item.update(different=int(len(bad)), first_index=list(index),
                        c=int(actual[index]), reference=int(expected[index]))
            diffs.append(item)
        evidence[name] = item
    # Q 边界前的 f32 前置: 独立按 C 运算顺序重放
    if q_buf is not None:
        qin_path = dump_dir / ('%02u_qin_f32.bin' % q_buf)
        if not qin_path.exists():
            diffs.append(dict(node='scatter_f32', reason='missing C dump'))
        else:
            actual = np.fromfile(qin_path, dtype=np.uint32)
            expected = bev.view(np.uint32).ravel()
            bad = np.argwhere(actual != expected)
            item = dict(node='scatter_f32', bytes=int(actual.size * 4),
                        c_sha256=sha(actual), ref_sha256=sha(expected))
            if len(bad):
                index = int(bad[0][0])
                a32 = np.frombuffer(actual[index:index + 1].tobytes(), dtype=np.float32)[0]
                b32 = np.frombuffer(expected[index:index + 1].tobytes(), dtype=np.float32)[0]
                item.update(different=int(len(bad)), first_index=[index],
                            c_float=float(a32), ref_float=float(b32),
                            c_bits='%08x' % int(actual[index]),
                            ref_bits='%08x' % int(expected[index]))
                diffs.append(item)
            evidence['scatter_f32'] = item
    return evidence, diffs


def fp32_precision(bev, quant, ref_nodes, ops):
    """
    相对 FP32 的精度: 三个 head 与 logits 的 DQ 误差 (不设合格阈值)
    """
    f32 = float_graph(torch.from_numpy(bev), ops)
    result = {}
    total = [0.0, 0.0, 0]
    for head in ('hm', 'reg', 'vel'):
        q = ref_nodes['head_' + head]
        qp = quant['edges']['head_' + head]
        dq = dequantize_u8(q, qp['scale'], qp['zp']).numpy()
        base = f32['head_' + head].numpy()
        diff = dq - base
        result['head_' + head] = dict(max_abs=float(np.abs(diff).max()),
                                      rmse=float(np.sqrt((diff ** 2).mean())),
                                      count=int(diff.size))
        total[0] = max(total[0], result['head_' + head]['max_abs'])
        total[1] += float((diff ** 2).sum())
        total[2] += int(diff.size)
    result['all_max_abs'] = total[0]
    result['all_rmse'] = float(np.sqrt(total[1] / max(total[2], 1)))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=pathlib.Path, required=True)
    ap.add_argument('--quant-manifest', type=pathlib.Path, required=True)
    ap.add_argument('--pack', type=pathlib.Path, required=True)
    ap.add_argument('--runner', type=pathlib.Path, required=True)
    ap.add_argument('--frame-list', type=pathlib.Path, required=True)
    ap.add_argument('--cores', default='1,2,3,4')
    ap.add_argument('--out', type=pathlib.Path, required=True)
    ap.add_argument('--fp32-pack', type=pathlib.Path, default=None)
    ap.add_argument('--max-pillars', type=int, default=512)
    ap.add_argument('--skip-subgraph', action='store_true')
    ap.add_argument('--skip-precision', action='store_true')
    ap.add_argument('--keep-dumps', action='store_true')
    args = ap.parse_args()

    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.quant_manifest.read_text())
    spec = torch.load(args.quant_manifest.parent / 'quant_spec.pt', map_location='cpu',
                      weights_only=False)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)['model_state']
    params = load_front_params(state)
    layers, tensors, ops, buf2name, q_buf = pack_maps(args.pack)
    cores = [int(x) for x in args.cores.split(',')]
    frames = json.loads(args.frame_list.read_text())

    summary = dict(
        checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(
            args.checkpoint.read_bytes()).hexdigest(),
        pack=str(args.pack), pack_weights_sha256=hashlib.sha256(
            (args.pack / 'weights.bin').read_bytes()).hexdigest(),
        quant_manifest=str(args.quant_manifest), cores=cores,
        comparison_1_subgraph=None, comparison_2_end_to_end=[], comparison_3_fp32={},
        notes=dict(subgraph='same frozen UINT8 input, kernel-level',
                   end_to_end='independent raw point cloud; no intermediate injection',
                   fp32='DUT vs original FP32 graph on same C-order front input; no pass threshold'),
    )

    if not args.skip_subgraph:
        lib = build_libquant(ROOT / 'tracker/nn_com', args.out / 'libquant')
        first = next((f for f in frames if 'over_capacity' not in f['frame']), frames[0])
        pts = np.fromfile(first['points'], dtype=np.float32).reshape(-1, 6)
        bev, m = front_c(pts, params, args.max_pillars)
        qp = spec['edges']['scatter_q']
        qin = quantize_f32(torch.from_numpy(bev), qp['scale'], qp['zp']).numpy()
        results = []
        for c in cores:
            target = args.out / 'subgraph' / ('core%d' % c)
            results.append(run_subgraph(spec, qin, lib, c, target))
        summary['comparison_1_subgraph'] = dict(frame=first['frame'], M=m, results=results,
                                                all_match=all(r['all_match'] for r in results))

    failed = False
    if not args.skip_precision:
        ops_graph = [op for op in spec['ops'] if op['kind'] != 'concat']
        # 与 PTQ 规范图一致: 直接使用 quantize_gt548.build_graph 的顺序
        from quantize_gt548 import build_graph
        ops_graph = build_graph(state)

    for item in frames:
        frame = item['frame']
        points = pathlib.Path(item['points'])
        expect_fault = 'over_capacity' in frame
        pts = np.fromfile(points, dtype=np.float32).reshape(-1, 6)
        rec = dict(frame=frame, points=str(points), input_sha256=sha(pts), expected='fault' if expect_fault else 'match')
        t0 = time.monotonic()
        try:
            bev, m = front_c(pts, params, args.max_pillars)
            front_ok = True
        except OverflowError as err:
            bev, m, front_ok = None, None, False
            rec['front_error'] = str(err)
        rec['M'] = m
        if front_ok:
            qp = spec['edges']['scatter_q']
            qin_t = quantize_f32(torch.from_numpy(bev), qp['scale'], qp['zp'])
            qin = qin_t.numpy()
            _, ref_nodes = run_integer_graph(qin_t, spec, capture=True)
            if not args.skip_precision:
                rec['fp32_precision'] = fp32_precision(bev, spec, ref_nodes, ops_graph)
        rec['cores'] = {}
        for c in cores:
            dump = args.out / 'frames' / frame / ('core%d' % c)
            rc, out, err = c_run(args.runner, args.pack, points, c, dump,
                                 dets=(c == cores[0]))
            crec = dict(rc=rc, stdout=out, stderr=err)
            if expect_fault:
                crec['status'] = 'fault_as_expected' if rc != 0 else 'UNEXPECTED_PASS'
                if rc == 0:
                    failed = True
            else:
                if rc != 0 or bev is None:
                    crec['status'] = 'runner_failed'
                    failed = True
                else:
                    evidence, diffs = compare_dumps(dump, buf2name, tensors, ref_nodes, qin, q_buf, bev)
                    crec['nodes'] = evidence
                    crec['differences'] = diffs
                    crec['status'] = 'match' if not diffs else 'mismatch'
                    if diffs:
                        failed = True
            if (not args.keep_dumps) and crec.get('status') == 'match':
                for f in dump.glob('*.bin'):
                    if f.name != 'dets.bin':   # 检测对比随后读取, 不能提前删
                        f.unlink()
            rec['cores']['core%d' % c] = crec
        # FP32 vs quant 检测差异 (同 C 后处理, 仅 core1)
        if not expect_fault and args.fp32_pack is not None and front_ok:
            qd = args.out / 'frames' / frame / ('core%d' % cores[0]) / 'dets.bin'
            fdir = args.out / 'frames' / frame / 'fp32'
            rc1, out1, err1 = c_run(args.runner, args.fp32_pack, points, cores[0], fdir, dets=True)
            fd = fdir / 'dets.bin'
            det = dict(fp32_rc=rc1)
            if qd.exists() and fd.exists():
                qa = np.fromfile(qd, dtype=np.float32)
                fa = np.fromfile(fd, dtype=np.float32)
                # Nnc_Det_t = 5×f32 (x,y,vx,vy,score)
                det['quant_dets'] = int(qa.size // 5)
                det['fp32_dets'] = int(fa.size // 5)
                det['count_delta'] = det['quant_dets'] - det['fp32_dets']
                if qa.size == fa.size and qa.size and qa.size % 5 == 0:
                    d = (qa.reshape(-1, 5) - fa.reshape(-1, 5))
                    det['max_abs_per_field'] = [float(x) for x in np.abs(d).max(axis=0)]
                det['quant_sha256'] = sha(qa)
                det['fp32_sha256'] = sha(fa)
            rec['detection_vs_fp32'] = det
        rec['elapsed_s'] = round(time.monotonic() - t0, 3)
        summary['comparison_2_end_to_end'].append(rec)
        print('%s M=%s fault=%s %s' % (frame, m, expect_fault,
              {k: v.get('status') for k, v in rec['cores'].items()}), flush=True)

    normal = [r for r in summary['comparison_2_end_to_end'] if r['expected'] == 'match']
    faults = [r for r in summary['comparison_2_end_to_end'] if r['expected'] == 'fault']
    summary['totals'] = dict(
        frames=len(summary['comparison_2_end_to_end']), normal=len(normal), fault=len(faults),
        normal_all_match=all(all(c.get('status') == 'match' for c in r['cores'].values()) for r in normal),
        fault_all_expected=all(all(c.get('status') == 'fault_as_expected' for c in r['cores'].values()) for r in faults),
        frames_with_any_diff=[r['frame'] for r in normal
                              if any(c.get('status') != 'match' for c in r['cores'].values())])
    if not args.skip_precision and normal:
        summary['comparison_3_fp32'] = dict(
            per_frame={r['frame']: r.get('fp32_precision') for r in normal if 'fp32_precision' in r},
            note='UINT8 heads DQ vs FP32 graph, same raw points; thresholds/NMS unchanged; no pass gate')
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['totals'], indent=2))
    return 0 if (not failed and summary['totals']['normal_all_match'] and
                 summary['totals']['fault_all_expected']) else 1


if __name__ == '__main__':
    sys.exit(main())
