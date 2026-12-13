#!/usr/bin/env python3
"""生成 onnx_to_pack 的测试用例: dense (ORT 参考) + 稀疏 (golden 参考).

产物写到 workdir (默认 tracker/nn_com/build/onnx_pack/cases):
    dense_ops.onnx / linear_gemm.onnx / linear_matmul.onnx   (ORT 可跑)
    sparse_subm.onnx / sparse_strided.onnx / sparse_chain.onnx  (自定义 nnc 域)
    case_manifest.json  每例的输入 bin / 期望输出 / 容差
用法:
    /home/admin/anaconda3/bin/python tracker/nn_com/tools/make_test_onnx.py [--workdir DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[3]
GOLDEN = ROOT / 'tracker/nn_com/golden'


def _init(name, arr):
    return numpy_helper.from_array(np.ascontiguousarray(arr), name)


def _vi(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def _save(graph, path):
    opsets = [helper.make_opsetid('', 17)]
    if any(n.domain == 'nnc' for n in graph.node):
        opsets.append(helper.make_opsetid('nnc', 1))
    model = helper.make_model(graph, opset_imports=opsets)
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def build_dense(path, inp, ref):
    rng = np.random.RandomState(7)
    x = rng.randn(1, 8, 8, 10).astype(np.float32)
    nodes = []
    inits = []

    def bn_relu(prefix, cin, src):
        g = (1.0 + 0.1 * rng.randn(cin)).astype(np.float32)
        b = (0.05 * rng.randn(cin)).astype(np.float32)
        mu = (0.05 * rng.randn(cin)).astype(np.float32)
        var = (1.0 + 0.1 * rng.randn(cin)).astype(np.float32)
        inits.extend([_init(prefix + '_g', g), _init(prefix + '_b', b),
                      _init(prefix + '_mu', mu), _init(prefix + '_var', var)])
        nodes.append(helper.make_node('BatchNormalization',
                                      [src, prefix + '_g', prefix + '_b', prefix + '_mu',
                                       prefix + '_var'], [prefix + '_bn'], epsilon=1e-5))
        nodes.append(helper.make_node('Relu', [prefix + '_bn'], [prefix + '_out']))
        return prefix + '_out'

    def conv(prefix, src, cin, cout, k, s, pad, transpose=False):
        shape = (cin, cout, k, k) if transpose else (cout, cin, k, k)
        w = (rng.randn(*shape) * 0.1).astype(np.float32)
        inits.append(_init(prefix + '_w', w))
        op = 'ConvTranspose' if transpose else 'Conv'
        nodes.append(helper.make_node(op, [src, prefix + '_w'], [prefix + '_c'],
                                      kernel_shape=[k, k], strides=[s, s],
                                      pads=[pad, pad, pad, pad], group=1))
        return prefix + '_c'

    c1 = bn_relu('c1', 8, conv('c1', 'x', 8, 8, 3, 1, 1))
    c2 = bn_relu('c2', 8, conv('c2', c1, 8, 8, 3, 2, 1))       # 8x8x10 → 4x5
    c3 = bn_relu('c3', 8, conv('c3', c2, 8, 8, 2, 2, 0, True))  # 4x5 → 8x10
    c4 = bn_relu('c4', 8, conv('c4', c3, 8, 8, 1, 1, 0))
    nodes.append(helper.make_node('Add', [c3, c4], ['add_out']))
    nodes.append(helper.make_node('Concat', ['add_out', c3, c4], ['cat_out'], axis=1))
    w6 = (rng.randn(8, 24, 3, 3) * 0.1).astype(np.float32)
    b6 = (0.05 * rng.randn(8)).astype(np.float32)
    inits.extend([_init('c6_w', w6), _init('c6_b', b6)])
    nodes.append(helper.make_node('Conv', ['cat_out', 'c6_w', 'c6_b'], ['y'],
                                  kernel_shape=[3, 3], strides=[1, 1],
                                  pads=[1, 1, 1, 1], group=1))
    graph = helper.make_graph(nodes, 'dense_ops', [_vi('x', [1, 8, 8, 10])],
                              [_vi('y', [1, 8, 8, 10])], initializer=inits)
    _save(graph, path)
    x.tofile(inp)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    y = sess.run(None, {'x': x})[0]
    y.astype(np.float32).tofile(ref)


def _linear_case(path, inp, ref, matmul):
    rng = np.random.RandomState(11)
    K, N = 16, 8
    x = rng.randn(1, K).astype(np.float32)
    W = (rng.randn(K, N) * 0.2).astype(np.float32)
    b = (0.05 * rng.randn(N)).astype(np.float32)
    if matmul:
        nodes = [helper.make_node('MatMul', ['x', 'W'], ['mm']),
                 helper.make_node('Add', ['mm', 'b'], ['add']),
                 helper.make_node('Relu', ['add'], ['y'])]
        inits = [_init('W', W), _init('b', b)]
    else:
        nodes = [helper.make_node('Gemm', ['x', 'Wt', 'b'], ['g'], alpha=1.0, beta=1.0,
                                  transA=0, transB=1),
                 helper.make_node('Relu', ['g'], ['y'])]
        inits = [_init('Wt', W.T.copy()), _init('b', b)]
    graph = helper.make_graph(nodes, 'linear', [_vi('x', [1, K])],
                              [_vi('y', [1, N])], initializer=inits)
    _save(graph, path)
    x.tofile(inp)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    y = sess.run(None, {'x': x})[0]
    y.astype(np.float32).tofile(ref)


def build_attn_std(path, inp, ref, case='real_00061388', split_form=True):
    """由 golden/attention/<case> 的 12 段权重搭标准 op 链 attention ONNX (ORT 可跑, 作参考).

    split_form=True: 单 Gemm + 3 个 Slice (torch F.linear + chunk 的导出形态);
    split_form=False: 三个独立 Gemm 投影 (转换器须拼成 wqkv).
    输入/输出 (M,d) (ORT 的 Gemm 只吃 2-D; 匹配器对 2-D/3-D 都支持); 布局同 nn_com 的 feat (M,d).
    """
    pre = GOLDEN / 'attention' / case
    d = f = 32
    w = np.fromfile(str(pre) + '.w.bin', dtype=np.float32)
    sizes = [3 * d * d, 3 * d, d * d, d, d, d, f * d, f, d * f, d, d, d]
    names = ['wqkv', 'bqkv', 'wout', 'bout', 'ln1w', 'ln1b', 'wff1', 'bff1', 'wff2', 'bff2',
             'ln2w', 'ln2b']
    parts, off = {}, 0
    for n, sz in zip(names, sizes):
        parts[n] = w[off:off + sz].copy()
        off += sz
    x = np.fromfile(str(pre) + '.in.bin', dtype=np.float32).reshape(-1, d)   # (M,d) 行优先
    m = x.shape[0]
    inits, nodes = [], []

    def lin(src, wmat, b, name):
        """y = x·Wᵀ + b; wmat 为 (N,K) 或其展平 (nn_com/PyTorch 布局), Gemm(transB=1) 正好吃 (N,K)."""
        wmat = np.ascontiguousarray(wmat.reshape(b.size, -1))
        inits.extend([_init(name + '_w', wmat), _init(name + '_b', b)])
        out = name + '_out'
        nodes.append(helper.make_node('Gemm', [src, name + '_w', name + '_b'], [out],
                                      alpha=1.0, beta=1.0, transA=0, transB=1))
        return out

    if split_form:
        # 形态 A: 一次投影 + chunk(3) 的三个 Slice (torch 导出形态); 沿最后一维 (axis=1) 切
        wqkv = parts['wqkv'].reshape(3 * d, d)
        qkv = lin('feat', wqkv, parts['bqkv'], 'qkv')
        for i, out in enumerate(('q_s', 'k_s', 'v_s')):
            nodes.append(helper.make_node('Slice', [qkv, f'st{i}', f'en{i}', 'axq'], [out]))
            inits.extend([_init(f'st{i}', np.array([i * d], np.int64)),
                          _init(f'en{i}', np.array([(i + 1) * d], np.int64))])
        inits.append(_init('axq', np.array([1], np.int64)))   # 2-D (M,3d): 沿最后一维切
        q, k, v = 'q_s', 'k_s', 'v_s'
    else:
        wqkv = parts['wqkv'].reshape(3 * d, d)
        bqkv = parts['bqkv'].reshape(3, d)
        q = lin('feat', wqkv[0:d], bqkv[0], 'q')
        k = lin('feat', wqkv[d:2 * d], bqkv[1], 'k')
        v = lin('feat', wqkv[2 * d:], bqkv[2], 'v')
    nodes.append(helper.make_node('Transpose', [k], ['kt'], perm=[1, 0]))
    nodes.append(helper.make_node('MatMul', [q, 'kt'], ['sc']))
    inits.append(_init('sqrt_d', np.array(np.float32(np.sqrt(d)), np.float32)))
    nodes.append(helper.make_node('Div', ['sc', 'sqrt_d'], ['sc_s']))
    nodes.append(helper.make_node('Softmax', ['sc_s'], ['sm'], axis=1))
    nodes.append(helper.make_node('MatMul', ['sm', v], ['av']))
    o = lin('av', parts['wout'], parts['bout'], 'o')
    nodes.append(helper.make_node('Add', ['feat', o], ['r1']))
    inits.extend([_init('ln1w', parts['ln1w']), _init('ln1b', parts['ln1b'])])
    nodes.append(helper.make_node('LayerNormalization', ['r1', 'ln1w', 'ln1b'], ['x1'], axis=1,
                                  epsilon=float(np.float32(1e-5))))
    h = lin('x1', parts['wff1'], parts['bff1'], 'ff1')
    # 精确 GELU: 0.5 * h * (1 + Erf(h / sqrt(2)))
    inits.extend([_init('c_half', np.array(0.5, np.float32)),
                  _init('c_one', np.array(1.0, np.float32)),
                  _init('c_sqrt2', np.array(np.float32(np.sqrt(2.0)), np.float32))])
    nodes += [helper.make_node('Div', [h, 'c_sqrt2'], ['g_div']),
              helper.make_node('Erf', ['g_div'], ['g_erf']),
              helper.make_node('Add', ['g_erf', 'c_one'], ['g_p1']),
              helper.make_node('Mul', [h, 'g_p1'], ['g_m']),
              helper.make_node('Mul', ['g_m', 'c_half'], ['g'])]
    o2 = lin('g', parts['wff2'], parts['bff2'], 'ff2')
    nodes.append(helper.make_node('Add', ['x1', o2], ['r2']))
    inits.extend([_init('ln2w', parts['ln2w']), _init('ln2b', parts['ln2b'])])
    nodes.append(helper.make_node('LayerNormalization', ['r2', 'ln2w', 'ln2b'], ['y'], axis=1,
                                  epsilon=float(np.float32(1e-5))))
    graph = helper.make_graph(nodes, 'attn_std', [_vi('feat', [m, d])], [_vi('y', [m, d])],
                              initializer=inits)
    _save(graph, path)
    x.tofile(inp)
    import onnxruntime as ort
    y = ort.InferenceSession(str(path), providers=['CPUExecutionProvider']).run(None, {'feat': x})[0]
    y.astype(np.float32).reshape(-1).tofile(ref)
    return m


def _read_meta(p):
    d = {}
    for ln in Path(p).read_text().splitlines():
        t = ln.split()
        if t and not t[0].startswith('#'):
            d[t[0]] = t[1:]
    return d


def _layer_golden(prefix):
    """读一份稀疏 golden 层: 返回 dict(feat, coords, w, b, out, outc, grid, meta)."""
    pre = Path(prefix)
    meta = _read_meta(pre.with_suffix('.meta'))
    feat = np.fromfile(str(pre) + '.in.bin', dtype=np.float32)
    coords = np.fromfile(str(pre) + '.coords.bin', dtype=np.uint16).reshape(-1, 2)
    wb = np.fromfile(str(pre) + '.w.bin', dtype=np.float32)
    out = np.fromfile(str(pre) + '.out.bin', dtype=np.float32)
    shape_out = [int(v) for v in meta['shape_out'][1:]]
    cout = shape_out[0]
    cin = int(meta['shape_in'][1])
    w = wb[:cout * cin * 9].reshape(cout, cin, 3, 3)
    b = wb[cout * cin * 9:cout * cin * 9 + cout]
    outc = np.fromfile(str(pre) + '.out_coords.bin', dtype=np.uint16).reshape(-1, 2)
    grid = [int(v) for v in meta['grid']]
    return dict(feat=feat.reshape(-1, cin), coords=coords, w=w, b=b, out=out,
                outc=outc, grid=grid, meta=meta, cin=cin, cout=cout)


def build_sparse(prefix, path, mode, second=None):
    """由 golden 层构造自定义稀疏 ONNX; mode=subm|strided|chain."""
    g0 = _layer_golden(prefix)
    num, cin = g0['feat'].shape
    nodes = []
    inits = [
        _init('coords', np.ascontiguousarray(g0['coords'], dtype=np.int64)),
        _init('w0', g0['w']), _init('b0', g0['b']),
    ]
    if mode == 'chain':
        g1 = _layer_golden(second)
        inits += [_init('w1', g1['w']), _init('b1', g1['b'])]
        nodes.append(helper.make_node(
            'SparseStrided', ['feat', 'w0', 'b0', 'coords'], ['h0'], domain='nnc',
            grid_h=g0['grid'][0], grid_w=g0['grid'][1], kernel_shape=[3, 3], strides=[2, 2],
            pads=[1, 1], relu=int(g0['meta'].get('relu', ['0'])[0])))
        nodes.append(helper.make_node(
            'SparseSubm', ['h0', 'w1', 'b1'], ['y'], domain='nnc',
            grid_h=g1['grid'][0], grid_w=g1['grid'][1], kernel_shape=[3, 3], strides=[1, 1],
            pads=[1, 1], relu=int(g1['meta'].get('relu', ['0'])[0]), inherit_coords=1))
        out_shape = g1['out'].size // g1['cout']
        graph_out = _vi('y', [1, g1['cout'], out_shape, 1])
        expected = g1['out']
        expected_c = g1['outc']
    else:
        op = 'SparseSubm' if mode == 'subm' else 'SparseStrided'
        st = 1 if mode == 'subm' else 2
        nodes.append(helper.make_node(
            op, ['feat', 'w0', 'b0', 'coords'], ['y'], domain='nnc',
            grid_h=g0['grid'][0], grid_w=g0['grid'][1], kernel_shape=[3, 3], strides=[st, st],
            pads=[1, 1], relu=int(g0['meta'].get('relu', ['0'])[0])))
        out_shape = g0['out'].size // g0['cout']
        graph_out = _vi('y', [1, g0['cout'], out_shape, 1])
        expected = g0['out']
        expected_c = g0['outc']
    graph = helper.make_graph(nodes, 'sparse_' + mode,
                              [_vi('feat', [1, cin, num, 1])], [graph_out],
                              initializer=inits)
    _save(graph, path)
    return expected, expected_c, g0['feat'], (cin, num)


def main(argv=None):
    global GOLDEN
    ap = argparse.ArgumentParser(description='生成 onnx_to_pack 测试用例')
    ap.add_argument('--workdir', default=str(ROOT / 'tracker/nn_com/build/onnx_pack/cases'))
    ap.add_argument('--golden', default=str(GOLDEN), help='只读golden目录')
    args = ap.parse_args(argv)
    GOLDEN = Path(args.golden)
    wd = Path(args.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    plan = []

    build_dense(wd / 'dense_ops.onnx', wd / 'dense_ops.in.bin', wd / 'dense_ops.ref.bin')
    plan.append(dict(name='dense_ops', onnx=str(wd / 'dense_ops.onnx'),
                     inp=str(wd / 'dense_ops.in.bin'),
                     shape=[8, 8, 10], ref=str(wd / 'dense_ops.ref.bin'), tol=1e-5))

    _linear_case(wd / 'linear_gemm.onnx', wd / 'linear_gemm.in.bin',
                 wd / 'linear_gemm.ref.bin', matmul=False)
    plan.append(dict(name='linear_gemm', onnx=str(wd / 'linear_gemm.onnx'),
                     inp=str(wd / 'linear_gemm.in.bin'),
                     shape=[16, 1, 1], ref=str(wd / 'linear_gemm.ref.bin'), tol=1e-5))
    _linear_case(wd / 'linear_matmul.onnx', wd / 'linear_matmul.in.bin',
                 wd / 'linear_matmul.ref.bin', matmul=True)
    plan.append(dict(name='linear_matmul', onnx=str(wd / 'linear_matmul.onnx'),
                     inp=str(wd / 'linear_matmul.in.bin'),
                     shape=[16, 1, 1], ref=str(wd / 'linear_matmul.ref.bin'), tol=1e-5))

    for mode, prefix in (('subm', GOLDEN / 'sparse_subm/syn_m64'),
                         ('strided', GOLDEN / 'sparse_strided/syn_m64')):
        onnx_path = wd / f'sparse_{mode}.onnx'
        exp, expc, feat, fshape = build_sparse(prefix, onnx_path, mode)
        feat.astype(np.float32).tofile(wd / f'sparse_{mode}.in.bin')
        exp.tofile(wd / f'sparse_{mode}.ref.bin')
        expc.tofile(wd / f'sparse_{mode}.ref_coords.bin')
        plan.append(dict(name=f'sparse_{mode}', onnx=str(onnx_path),
                         inp=str(wd / f'sparse_{mode}.in.bin'),
                         shape=list(fshape), ref=str(wd / f'sparse_{mode}.ref.bin'),
                         ref_coords=str(wd / f'sparse_{mode}.ref_coords.bin'), tol=1e-5))
    chain0 = GOLDEN / 'sparse_chain/real_00039549_blk0_l0'
    chain1 = GOLDEN / 'sparse_chain/real_00039549_blk0_l1'
    onnx_path = wd / 'sparse_chain.onnx'
    exp, expc, feat, fshape = build_sparse(chain0, onnx_path, 'chain', second=chain1)
    feat.astype(np.float32).tofile(wd / 'sparse_chain.in.bin')
    exp.tofile(wd / 'sparse_chain.ref.bin')
    expc.tofile(wd / 'sparse_chain.ref_coords.bin')
    plan.append(dict(name='sparse_chain', onnx=str(onnx_path),
                     inp=str(wd / 'sparse_chain.in.bin'),
                     shape=list(fshape), ref=str(wd / 'sparse_chain.ref.bin'),
                     ref_coords=str(wd / 'sparse_chain.ref_coords.bin'), tol=1e-5))

    # 标准 op 链 attention: 形态 A (单 Gemm + Slice) / 形态 B (三个独立 Gemm); 参考 = ORT
    for name, split_form in (('attn_split', True), ('attn_proj', False)):
        onnx_path = wd / f'{name}.onnx'
        m = build_attn_std(onnx_path, wd / f'{name}.in.bin', wd / f'{name}.ref.bin',
                           split_form=split_form)
        plan.append(dict(name=name, onnx=str(onnx_path), inp=str(wd / f'{name}.in.bin'),
                         shape=[32, m, 1], ref=str(wd / f'{name}.ref.bin'), tol=1e-5))

    # 同一份标准链权重/参考, 整块改写为 nnc::PillarAttention, 验证不支持的导出分解可用 custom op.
    model = onnx.load(str(wd / 'attn_split.onnx'))
    arrays = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    sources = ['qkv_w', 'qkv_b', 'o_w', 'o_b', 'ln1w', 'ln1b',
               'ff1_w', 'ff1_b', 'ff2_w', 'ff2_b', 'ln2w', 'ln2b']
    node = helper.make_node('PillarAttention', ['feat'] + sources, ['y'], domain='nnc',
                            name='custom_attention', d=32, f=32, epsilon=1e-5)
    graph = helper.make_graph([node], 'attn_custom', list(model.graph.input), list(model.graph.output),
                              initializer=[_init(n, arrays[n]) for n in sources])
    _save(graph, wd / 'attn_custom.onnx')
    plan.append(dict(name='attn_custom', onnx=str(wd / 'attn_custom.onnx'),
                     inp=str(wd / 'attn_split.in.bin'), shape=[32, m, 1],
                     ref=str(wd / 'attn_split.ref.bin'), tol=1e-5))

    manifest = dict(cases=plan)
    (wd / 'case_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'[cases] {len(plan)} -> {wd}')
    for c in plan:
        print(' ', c['name'], c['onnx'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
