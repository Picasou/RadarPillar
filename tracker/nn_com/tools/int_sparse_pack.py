"""v1 扩展包稀疏量化参数与测试包生成 (量化口径同 item71 PTQ / quant_ref).

v1 扩展包新增行 (C 侧 trk_model_pack.c 解析; v2 保持 nSparse==0):
  qseg <id> <offBytes> <cnt> <s8|s32|u32>   量化权重/参数段 (字节偏移)
  qtensor <buf> <u8|s8|u16|s16> <c> <h> <w> <cap> <scaleHex> <zp>
  slayer_q <sparseIdx> <dtype> <multSeg> <shiftSeg> <scalesSeg>
  qlayer <layerIdx> <axis> <multSeg> <shiftSeg> <scalesSeg>
  input <buf> <f32|u16|u8|s8|u16q|s16>
"""
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

import quant_ref

QTYPES = ('u8', 's8', 'u16', 's16')
INPUT_TOKEN = {'u8': 'u8', 's8': 's8', 'u16': 'u16q', 's16': 's16'}
NP_DT = {'u8': '<u1', 's8': 'i1', 'u16': '<u2', 's16': '<i2'}
OP_PILLARIZE, OP_VFE, OP_ATTENTION, OP_SCATTER = 0, 1, 2, 3
OP_CONV2D, OP_CONVTRANSPOSE2D, OP_CONCAT, OP_ADD = 4, 5, 6, 7
OP_SPARSE_BUILD, OP_SPARSE_SUBM, OP_SPARSE_STRIDED = 9, 10, 11
OP_SPARSE_TO_DENSE, OP_SPARSE_FROM_DENSE = 12, 13
NONE = 255


def dtype_elem(dt):
    return 2 if dt in ('u16', 's16') else 1


def f32_bits_hex(v):
    return '%08x' % int(np.asarray(v, dtype=np.float32).view(np.uint32))


def align64(n):
    return (n + 63) // 64 * 64


class PackBuilder:
    def __init__(self, name='int_sparse_test'):
        self.name = name
        self.tensors = []      # dict(buf,c,h,w,cap,kind,f32/u16/q dtype,scale,zp)
        self.ops = []          # (idx, opcode, in0, in1, in2, out, param)
        self.layers = []       # dict(name,opcode,k,s,prepad,pad,relu,cin,cout,bufIn,bufOut,wseg,bseg,quant)
        self.slayers = []      # dict(name,opcode,k,s,pad,relu,subm,cin,cout,gh,gw,bufIn,bufCoord,bufOut,wseg,bseg,quant)
        self.inputs = []       # (buf, token)
        self.outputs = []      # buf
        self.shapes = []       # (opidx, buf, c, h, w)
        self.segs = []         # dict(id,f32|q,data,dtype code,cnt,off)
        self.cinits = []       # (buf, rows, segId)
        self.meta_extra = []

    # ---- segments ----
    def add_f32_seg(self, arr):
        arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float32).reshape(-1))
        sid = len(self.segs)
        self.segs.append(dict(id=sid, kind='f32', data=arr, dtype=None, cnt=int(arr.size),
                              off=None))
        return sid

    def add_q_seg(self, arr, dtype_tok):
        dt = {'s8': 'i1', 's32': '<i4', 'u32': '<u4'}[dtype_tok]
        arr = np.ascontiguousarray(np.asarray(arr).astype(dt).reshape(-1))
        elem = 1 if dtype_tok == 's8' else 4
        sid = len(self.segs)
        self.segs.append(dict(id=sid, kind='q', data=arr, dtype=dtype_tok, cnt=int(arr.size),
                              elem=elem, off=None))
        return sid

    # ---- tensors ----
    def _add_tensor(self, buf, kind, c, h, w, cap=None, qdtype=None, scale=1.0, zp=0):
        if cap is None:
            cap = c * h * w
        self.tensors.append(dict(buf=buf, kind=kind, c=int(c), h=int(h), w=int(w), cap=int(cap),
                                 dtype=qdtype, scale=float(scale), zp=int(zp)))
        self.tensors.sort(key=lambda t: t['buf'])

    def add_f32_tensor(self, buf, c, h, w, cap=None):
        self._add_tensor(buf, 'f32', c, h, w, cap)

    def add_u16_tensor(self, buf, c, h, w, cap=None):
        if cap is None:
            cap = c * h * w
        self._add_tensor(buf, 'u16', c, h, w, cap)

    def add_q_tensor(self, buf, dtype, c, h, w, scale, zp, cap=None):
        if dtype not in QTYPES:
            raise ValueError('bad dtype')
        self._add_tensor(buf, 'q', c, h, w, cap, qdtype=dtype, scale=scale, zp=zp)

    def add_cinit(self, buf, rows, arr):
        """u16 坐标初值张量: tensor u16 (1,rows,2) + f32 段存坐标值 + cinit 行"""
        arr = np.asarray(arr, dtype=np.float32).reshape(rows, 2)
        self.add_u16_tensor(buf, 1, rows, 2, cap=rows * 2)
        sid = self.add_f32_seg(arr.reshape(-1))
        self.cinits.append((buf, rows, sid))

    # ---- ops/layers ----
    def add_op(self, opcode, ins, out, param=0):
        idx = len(self.ops)
        ins = list(ins) + [NONE] * (3 - len(ins))
        self.ops.append((idx, opcode, ins[0], ins[1], ins[2], out, param))
        return idx

    def add_shape(self, opidx, buf, c, h, w):
        self.shapes.append((opidx, buf, int(c), int(h), int(w)))

    def add_layer(self, name, opcode, k, s, prepad, pad, relu, cin, cout, bufIn, bufOut, wseg,
                  bseg, quant=None):
        idx = len(self.layers)
        self.layers.append(dict(name=name, opcode=opcode, k=k, s=s, prepad=prepad, pad=pad,
                                relu=relu, cin=cin, cout=cout, bufIn=bufIn, bufOut=bufOut,
                                wseg=wseg, bseg=bseg, quant=quant))
        return idx

    def add_slayer(self, name, opcode, k, s, pad, relu, subm, cin, cout, gh, gw, bufIn,
                   bufCoord, bufOut, wseg, bseg, quant=None):
        idx = len(self.slayers)
        self.slayers.append(dict(name=name, opcode=opcode, k=k, s=s, pad=pad, relu=relu,
                                 subm=subm, cin=cin, cout=cout, gh=gh, gw=gw, bufIn=bufIn,
                                 bufCoord=bufCoord, bufOut=bufOut, wseg=wseg, bseg=bseg,
                                 quant=quant))
        return idx

    def write(self, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        # f32 段在前 (元素偏移); qseg 在后 (64B 对齐字节偏移)
        blob = bytearray()
        f32_cnt = 0
        for s in self.segs:
            if s['kind'] == 'f32':
                s['off'] = f32_cnt
                f32_cnt += s['cnt']
                blob += s['data'].tobytes()
        f32_bytes = len(blob)
        blob += bytes(align64(len(blob)) - len(blob))
        for s in self.segs:
            if s['kind'] == 'q':
                blob += bytes(align64(len(blob)) - len(blob))
                s['off'] = len(blob)
                blob += s['data'].tobytes()
        blob += bytes(align64(len(blob)) - len(blob))
        (out_dir / 'weights.bin').write_bytes(bytes(blob))
        sha = hashlib.sha256(bytes(blob)).hexdigest()

        lines = ['# v1 扩展包 (整型稀疏量化测试包); 由 int_sparse_pack.py 生成']
        for idx, opc, i0, i1, i2, o, prm in self.ops:
            lines.append(f'op {idx} {opc} {i0} {i1} {i2} {o} {prm}')
        for idx, l in enumerate(self.layers):
            lines.append('layer %s %d %d %d %d %d %d %d %d %d %d %d %d' % (
                l['name'], l['opcode'], l['k'], l['s'], l['prepad'], l['pad'], l['relu'],
                l['cin'], l['cout'], l['bufIn'], l['bufOut'], l['wseg'], l['bseg']))
        for idx, sl in enumerate(self.slayers):
            lines.append('slayer %s %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d' % (
                sl['name'], sl['opcode'], sl['k'], sl['s'], sl['pad'], sl['relu'], sl['subm'],
                sl['cin'], sl['cout'], sl['gh'], sl['gw'], sl['bufIn'], sl['bufCoord'],
                sl['bufOut'], sl['wseg'], sl['bseg']))
        for idx, l in enumerate(self.layers):
            if l['quant'] is not None:
                q = l['quant']
                lines.append(f'qlayer {idx} {q["axis"]} {q["mult"]} {q["shift"]} {q["scales"]}')
        for idx, sl in enumerate(self.slayers):
            if sl['quant'] is not None:
                q = sl['quant']
                lines.append(f'slayer_q {idx} {q["dtype"]} {q["mult"]} {q["shift"]} {q["scales"]}')
        for s in self.segs:
            if s['kind'] == 'f32':
                lines.append(f'seg {s["id"]} {s["off"]} {s["cnt"]}')
        for s in self.segs:
            if s['kind'] == 'q':
                lines.append(f'qseg {s["id"]} {s["off"]} {s["cnt"]} {s["dtype"]}')
        for t in self.tensors:
            if t['kind'] == 'f32':
                lines.append('tensor %d f32 %d %d %d %d' % (t['buf'], t['c'], t['h'], t['w'],
                                                            t['cap']))
            elif t['kind'] == 'u16':
                lines.append('tensor %d u16 %d %d %d %d' % (t['buf'], t['c'], t['h'], t['w'],
                                                            t['cap']))
            else:
                lines.append('qtensor %d %s %d %d %d %d %s %d' % (
                    t['buf'], t['dtype'], t['c'], t['h'], t['w'], t['cap'],
                    f32_bits_hex(t['scale']), t['zp']))
        for opidx, buf, c, h, w in self.shapes:
            lines.append(f'shape {opidx} {buf} {c} {h} {w}')
        for buf, rows, sid in self.cinits:
            lines.append(f'cinit {buf} {sid} {rows * 2}')
        for buf, tok in self.inputs:
            lines.append(f'input {buf} {tok}')
        for buf in self.outputs:
            lines.append(f'output {buf}')
        (out_dir / 'trk_model.cfg').write_text('\n'.join(lines) + '\n', newline='\n')

        has_qconv = any(l['quant'] is not None for l in self.layers)
        meta = ['# nn_com v1 扩展包元数据; int_sparse_pack.py 生成',
                'pack_version 1', f'weights_bytes {len(blob)}', f'weights_f32 {f32_cnt}',
                f'weights_sha256 {sha}', f'n_ops {len(self.ops)}', f'n_segs {len(self.segs)}',
                f'n_layers {len(self.layers)}', f'n_slayers {len(self.slayers)}',
                f'n_bufs {len(self.tensors)}', 'conv_time_ms 0.0',
                f'pack_name {self.name}']
        t0 = self.tensors[0]
        meta.append(f'input_shape {t0["c"]} {t0["h"]} {t0["w"]}')
        tout = [t for t in self.tensors if t['buf'] == self.outputs[0]][0]
        meta.append(f'output_shape {tout["c"]} {tout["h"]} {tout["w"]}')
        if has_qconv:
            meta += ['qws_positions 64', 'qws_channels 8', 'qws_reduction 64']
        meta += self.meta_extra
        (out_dir / 'meta_flat.txt').write_text('\n'.join(meta) + '\n', newline='\n')
        return dict(weights_bytes=len(blob), weights_f32=f32_cnt, sha256=sha,
                    n_ops=len(self.ops), n_segs=len(self.segs), n_layers=len(self.layers),
                    n_slayers=len(self.slayers), n_bufs=len(self.tensors),
                    convert_time_ms=0.0)


def quantize_layer(w_f32, bias_f32, in_scale, out_scale, dtype, relu, in_zp, out_zp,
                   grid_h, grid_w, stride=1, pad=1, subm=True):
    """按 item71 口径生成一层稀疏/稠密量化参数: s8 逐输出通道权重, s32 bias, 定点 requant"""
    w = torch.as_tensor(w_f32, dtype=torch.float32)
    cout = int(w.shape[0])
    wmax = w.abs().amax(dim=(1, 2, 3))
    wscale = torch.where(wmax > 0, wmax / 127.0, torch.ones_like(wmax))
    wq = torch.round(w / wscale.reshape(-1, 1, 1, 1)).clamp(-127, 127).to(torch.int64)
    wq = torch.where(wmax.reshape(-1, 1, 1, 1) > 0, wq, torch.zeros_like(wq))
    bscale = (in_scale * wscale).clamp_min(1e-30)
    bq = torch.round(torch.as_tensor(bias_f32, dtype=torch.float32) / bscale).to(torch.int64)
    if bq.abs().max() > 2 ** 31 - 1:
        raise ValueError('bias int overflow')
    alphas = (in_scale * wscale / out_scale).tolist()
    ms = [quant_ref.multiplier_shift(float(a)) for a in alphas]
    return dict(wq=wq, bq=bq, wscale=wscale, mult=[m for m, r in ms],
                shift=[r for m, r in ms], relu=int(relu), in_zp=in_zp, out_zp=out_zp,
                in_scale=in_scale, out_scale=out_scale)


def strided_coords(coords, h, w, stride=2, pad=1, k=3):
    """输出格并集规范序坐标 (行主序)"""
    inset = {(int(x), int(y)) for x, y in coords}
    hout = (h + 2 * pad - k) // stride + 1
    wout = (w + 2 * pad - k) // stride + 1
    out = []
    for oy in range(hout):
        for ox in range(wout):
            hit = False
            for ky in range(k):
                for kx in range(k):
                    ix, iy = ox * stride + kx - pad, oy * stride + ky - pad
                    if (ix, iy) in inset:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                out.append((ox, oy))
    return out, hout, wout


def _rand_weights(rng, cout, cin, k=3):
    return torch.from_numpy(rng.uniform(-0.25, 0.25, (cout, cin, k, k)).astype(np.float32))


def _rand_bias(rng, cout):
    return torch.from_numpy(rng.uniform(-0.2, 0.2, (cout,)).astype(np.float32))


def _out_scale_for(in_scale, wscale, K, dtype):
    half = 127.5 if dtype == 'u8' else 32767.5
    # q 空间激活/权重随机满量程时, 让输出分布约覆盖半量程 (实测系数 ~90√K)
    return max(in_scale * float(wscale.mean()) * math.sqrt(K) * (90.0 * half / 127.5) /
               (half / 127.5), 1e-12)


def build_chain_pack(out_dir, dtype='u8', seed=548, name='int_sparse_chain'):
    """生成全链 u8(或指定档) 稀疏+稠密随机权重测试包与独立 quant_ref 期望输出"""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    lo, hi = quant_ref.dtype_range(dtype)
    mid = (lo + hi + 1) // 2
    elem = dtype_elem(dtype)
    pb = PackBuilder(name=name)
    grid_h, grid_w = 6, 7
    cin0, num = 4, 16
    coords = [(0, 0), (grid_w - 1, 0), (0, grid_h - 1), (grid_w - 1, grid_h - 1), (3, 3),
              (1, 1), (5, 2), (2, 4), (4, 0), (0, 3), (6, 4), (1, 5), (3, 0), (5, 5),
              (2, 1), (4, 3)]
    coords = sorted(set(coords))
    coords = coords[:num]
    while len(coords) < num:
        x, y = int(rng.integers(0, grid_w)), int(rng.integers(0, grid_h))
        if (x, y) not in coords:
            coords.append((x, y))
    coords = sorted(coords)
    co_t = torch.tensor(coords, dtype=torch.int64)
    out_coords_str, strided_h, strided_w = strided_coords(coords, grid_h, grid_w, 2, 1, 3)
    n_strided = len(out_coords_str)
    assert n_strided > 0

    # 输入张量: buf0 u8 特征 (cin0, num, 1); buf1 u16 坐标 (1, num, 2)
    x_real = torch.from_numpy(rng.uniform(-1.0, 1.0, (num, cin0)).astype(np.float32))
    q0, scale0, zp0 = _quant_act(x_real, dtype)
    pb.add_q_tensor(0, dtype, cin0, num, 1, scale0, zp0, cap=cin0 * num)
    pb.add_u16_tensor(1, 1, num, 2, cap=num * 2)
    pb.inputs = [(0, INPUT_TOKEN[dtype]), (1, 'u16')]

    # layer 0: SUBM 4->6 (6x7) relu=1
    w0 = _rand_weights(rng, 6, cin0)
    b0 = _rand_bias(rng, 6)
    out_scale0 = _out_scale_for(scale0, _wscale(w0), cin0 * 9, dtype)
    qp0 = quantize_layer(w0, b0, scale0, out_scale0, dtype, 1, zp0, mid, grid_h, grid_w,
                         stride=1, pad=1, subm=True)
    w_s0 = pb.add_q_seg(qp0['wq'].numpy(), 's8')
    b_s0 = pb.add_q_seg(qp0['bq'].numpy(), 's32')
    m_s0 = pb.add_q_seg(np.array(qp0['mult'], dtype=np.int32), 's32')
    r_s0 = pb.add_q_seg(np.array(qp0['shift'], dtype=np.uint32), 'u32')
    sc_s0 = pb.add_f32_seg(qp0['wscale'].numpy())
    pb.add_q_tensor(2, dtype, 6, num, 1, out_scale0, mid, cap=6 * 3096)
    pb.add_op(OP_SPARSE_SUBM, [0, 1], 2, 0)
    pb.add_shape(0, 2, 6, num, 1)
    pb.add_slayer('subm0', OP_SPARSE_SUBM, 3, 1, 1, 1, 1, cin0, 6, grid_h, grid_w, 0, 1, 2,
                  w_s0, b_s0, quant=dict(dtype=dtype, mult=m_s0, shift=r_s0, scales=sc_s0))

    # layer 1: STRIDED 6->8 (6x7 -> 3x4) relu=1
    cin1, cout1 = 6, 8
    w1 = _rand_weights(rng, cout1, cin1)
    b1 = _rand_bias(rng, cout1)
    out_scale1 = _out_scale_for(out_scale0, _wscale(w1), cin1 * 9, dtype)
    qp1 = quantize_layer(w1, b1, out_scale0, out_scale1, dtype, 1, mid, mid, grid_h, grid_w,
                         stride=2, pad=1, subm=False)
    w_s1 = pb.add_q_seg(qp1['wq'].numpy(), 's8')
    b_s1 = pb.add_q_seg(qp1['bq'].numpy(), 's32')
    m_s1 = pb.add_q_seg(np.array(qp1['mult'], dtype=np.int32), 's32')
    r_s1 = pb.add_q_seg(np.array(qp1['shift'], dtype=np.uint32), 'u32')
    sc_s1 = pb.add_f32_seg(qp1['wscale'].numpy())
    pb.add_q_tensor(3, dtype, cout1, n_strided, 1, out_scale1, mid, cap=cout1 * 3096)
    pb.add_op(OP_SPARSE_STRIDED, [2], 3, 1)
    pb.add_shape(1, 3, cout1, n_strided, 1)
    pb.add_slayer('strided1', OP_SPARSE_STRIDED, 3, 2, 1, 1, 0, cin1, cout1, grid_h, grid_w,
                  2, NONE, 3, w_s1, b_s1,
                  quant=dict(dtype=dtype, mult=m_s1, shift=r_s1, scales=sc_s1))

    # layer 2: TO_DENSE (cout1,3,4), 空格写 zp=mid
    pb.add_q_tensor(4, dtype, cout1, strided_h, strided_w, out_scale1, mid,
                    cap=cout1 * strided_h * strided_w)
    pb.add_op(OP_SPARSE_TO_DENSE, [3], 4, 2)
    pb.add_shape(2, 4, cout1, strided_h, strided_w)
    pb.add_slayer('to_dense2', OP_SPARSE_TO_DENSE, 3, 1, 1, 0, 1, cout1, cout1, strided_h,
                  strided_w, 3, NONE, 4, NONE, NONE)

    # layer 3: dense CONV2D (cout1=8 -> 5, 3x3, 3x4 -> 3x4) relu=1
    cin_d, cout_d = cout1, 5
    wd = _rand_weights(rng, cout_d, cin_d)
    bd = _rand_bias(rng, cout_d)
    out_scale_d = _out_scale_for(out_scale1, _wscale(wd), cin_d * 9, dtype)
    qpd = quantize_layer(wd, bd, out_scale1, out_scale_d, dtype, 1, mid, mid, strided_h,
                         strided_w, stride=1, pad=1, subm=False)
    w_sd = pb.add_q_seg(qpd['wq'].numpy(), 's8')
    b_sd = pb.add_q_seg(qpd['bq'].numpy(), 's32')
    m_sd = pb.add_q_seg(np.array(qpd['mult'], dtype=np.int32), 's32')
    r_sd = pb.add_q_seg(np.array(qpd['shift'], dtype=np.uint32), 'u32')
    sc_sd = pb.add_f32_seg(qpd['wscale'].numpy())
    pb.add_q_tensor(5, dtype, cout_d, strided_h, strided_w, out_scale_d, mid,
                    cap=cout_d * strided_h * strided_w)
    lidx = pb.add_layer('dense0', OP_CONV2D, 3, 1, 0, 1, 1, cin_d, cout_d, 4, 5, w_sd, b_sd,
                        quant=dict(axis=0, mult=m_sd, shift=r_sd, scales=sc_sd))
    pb.add_op(OP_CONV2D, [4], 5, lidx)
    pb.add_shape(3, 5, cout_d, strided_h, strided_w)

    # layer 4: FROM_DENSE 5 -> 5 (3x4 网格) 继承 strided 坐标链, relu=0
    pb.add_q_tensor(6, dtype, cout_d, n_strided, 1, out_scale_d, mid, cap=cout_d * 3096)
    pb.add_op(OP_SPARSE_FROM_DENSE, [5], 6, 3)
    pb.add_shape(4, 6, cout_d, n_strided, 1)
    pb.add_slayer('from_dense4', OP_SPARSE_FROM_DENSE, 3, 1, 1, 0, 1, cout_d, cout_d,
                  strided_h, strided_w, 5, NONE, 6, NONE, NONE)
    pb.outputs = [6]

    info = pb.write(out_dir)

    # ---- 独立 quant_ref 参考执行 (与 C 相同整数语义) ----
    out0, co0 = quant_ref.integer_sparse_conv(
        q0.to(torch.int64), qp0['wq'], qp0['bq'], co_t, grid_h, grid_w, zp0, stride=1, pad=1,
        relu=True, subm=True, multiplier=qp0['mult'], shift=qp0['shift'], out_zp=mid,
        out_dtype=dtype)
    # 注意: 中间层输入 zp 为 mid, 但第一层需要输入 zp0
    out1, co1 = quant_ref.integer_sparse_conv(
        out0, qp1['wq'], qp1['bq'], co0, grid_h, grid_w, mid, stride=2, pad=1, relu=True,
        subm=False, multiplier=qp1['mult'], shift=qp1['shift'], out_zp=mid, out_dtype=dtype)
    dense2 = quant_ref.integer_sparse_to_dense(out1, co1, strided_h, strided_w, mid, dtype)
    accd = quant_ref.integer_conv_any(dense2, qpd['wq'], qpd['bq'], mid, stride=1, pad=1)
    dense3 = quant_ref.requantize_tensor_dtype(accd, qpd['mult'], qpd['shift'], mid, True,
                                               dtype).to(torch.int64)
    out4 = quant_ref.integer_sparse_from_dense(dense3, co1)
    expected = [
        (0, 2, dtype, out0.to(torch.int64), co0, (6, num, 1)),
        (1, 3, dtype, out1.to(torch.int64), co1, (cout1, n_strided, 1)),
        (2, 4, dtype, dense2.to(torch.int64), co1, (cout1, strided_h, strided_w)),
        (3, 5, dtype, dense3.to(torch.int64), None, (cout_d, strided_h, strided_w)),
        (4, 6, dtype, out4.to(torch.int64), co1, (cout_d, n_strided, 1)),
    ]
    _write_expected(out_dir, expected, co1)
    inputs = dict(feat=q0, coords=co_t, dtype=dtype, num=num, cin=cin0)
    return info, inputs, dict(rows_strided=n_strided, strided_h=strided_h,
                              strided_w=strided_w, out0=out0, out4=out4)


def build_single_pack(out_dir, dtype='u8', seed=548, name='int_sparse_single'):
    """单层稀疏量化测试包 (subm): 仅 1 稀疏层, 便于单层 smoke/负测"""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    lo, hi = quant_ref.dtype_range(dtype)
    mid = (lo + hi + 1) // 2
    pb = PackBuilder(name=name)
    grid_h, grid_w = 6, 7
    cin, cout, num = 4, 6, 12
    coords = []
    seen = set()
    while len(coords) < num:
        xy = (int(rng.integers(0, grid_w)), int(rng.integers(0, grid_h)))
        if xy not in seen:
            seen.add(xy)
            coords.append(xy)
    coords = sorted(coords)
    co_t = torch.tensor(coords, dtype=torch.int64)
    x_real = torch.from_numpy(rng.uniform(-1.0, 1.0, (num, cin)).astype(np.float32))
    q0, scale0, zp0 = _quant_act(x_real, dtype)
    pb.add_q_tensor(0, dtype, cin, num, 1, scale0, zp0, cap=cin * num)
    pb.add_u16_tensor(1, 1, num, 2, cap=num * 2)
    pb.inputs = [(0, INPUT_TOKEN[dtype]), (1, 'u16')]
    w0 = _rand_weights(rng, cout, cin)
    b0 = _rand_bias(rng, cout)
    out_scale = _out_scale_for(scale0, _wscale(w0), cin * 9, dtype)
    qp = quantize_layer(w0, b0, scale0, out_scale, dtype, 1, zp0, mid, grid_h, grid_w,
                        stride=1, pad=1, subm=True)
    ws = pb.add_q_seg(qp['wq'].numpy(), 's8')
    bs = pb.add_q_seg(qp['bq'].numpy(), 's32')
    ms = pb.add_q_seg(np.array(qp['mult'], dtype=np.int32), 's32')
    rs = pb.add_q_seg(np.array(qp['shift'], dtype=np.uint32), 'u32')
    sc = pb.add_f32_seg(qp['wscale'].numpy())
    pb.add_q_tensor(2, dtype, cout, num, 1, out_scale, mid, cap=cout * 3096)
    pb.add_op(OP_SPARSE_SUBM, [0, 1], 2, 0)
    pb.add_shape(0, 2, cout, num, 1)
    pb.add_slayer('subm0', OP_SPARSE_SUBM, 3, 1, 1, 1, 1, cin, cout, grid_h, grid_w, 0, 1, 2,
                  ws, bs, quant=dict(dtype=dtype, mult=ms, shift=rs, scales=sc))
    pb.outputs = [2]
    info = pb.write(out_dir)
    out0, co0 = quant_ref.integer_sparse_conv(
        q0.to(torch.int64), qp['wq'], qp['bq'], co_t, grid_h, grid_w, zp0, stride=1, pad=1,
        relu=True, subm=True, multiplier=qp['mult'], shift=qp['shift'], out_zp=mid,
        out_dtype=dtype)
    _write_expected(out_dir, [(0, 2, dtype, out0.to(torch.int64), co0, (cout, num, 1))], co0)
    return info, dict(feat=q0, coords=co_t, dtype=dtype, num=num, cin=cin), dict(out=out0)


def _wscale(w):
    return torch.where(w.abs().amax(dim=(1, 2, 3)) > 0,
                       w.abs().amax(dim=(1, 2, 3)) / 127.0,
                       torch.ones(w.shape[0]))


def _quant_act(x, dtype):
    lo, hi = quant_ref.dtype_range(dtype)
    mid = (lo + hi + 1) // 2
    half = 127.5 if dtype == 'u8' else 32767.5
    amax = float(x.abs().max()) if x.numel() else 0.0
    scale = max(amax / half if amax > 0 else 1.0, 1e-12)
    q = quant_ref.quantize_tensor_dtype(x, scale, mid, dtype)
    return q, scale, mid


def _write_expected(out_dir, expected, coords):
    from pathlib import Path
    ed = out_dir / 'expected'
    ed.mkdir(parents=True, exist_ok=True)
    import json
    man = []
    for opidx, buf, dtype, vals, co, shape in expected:
        arr = torch.as_tensor(vals, dtype=torch.int64)
        raw = quant_ref.pack_quant_tensor(arr, dtype)
        (ed / f'op{opidx:02d}_buf{buf:02d}.bin').write_bytes(raw)
        (ed / f'op{opidx:02d}_buf{buf:02d}.txt').write_text(
            f'{shape[0]} {shape[1]} {shape[2]} {dtype}\n')
        rec = dict(op=opidx, buf=buf, dtype=dtype, shape=list(shape), bytes=len(raw))
        if co is not None:
            cbytes = co.numpy().astype(np.uint16).tobytes()
            (ed / f'op{opidx:02d}_coords.bin').write_bytes(cbytes)
            rec['coords_bytes'] = len(cbytes)
        man.append(rec)
    (ed / 'manifest.json').write_text(json.dumps(man, indent=1) + '\n')


def build_from_conversion(conv, spec, out_dir, dtype='u8', name=None):
    """onnx_to_pack 转换结果 → v1 扩展整型量化包 (稀疏量化 + 稠密量化, 当前要求 quant 输入).

    spec: {"dtype": "u8", "inputs": {"<graph_input>": {"scale": f, "zp": i}},
           "layers": {"<layer_name>": {"out_scale": f, "out_zp": i}}}
    仅支持 sparse(SUBM/STRIDED/TO_DENSE/FROM_DENSE) 与 CONV2D 连续量化图; 其他 op 明确拒绝.
    """
    out_dir = Path(out_dir)
    lo, hi = quant_ref.dtype_range(dtype)
    mid = (lo + hi + 1) // 2
    pb = PackBuilder(name=name or 'onnx_int_sparse')
    spec_inputs = spec.get('inputs', {}) or {}
    spec_layers = spec.get('layers', {}) or {}

    # 1) 输入张量 (必须先量化图输入; 坐标若为运行期输入则 u16)
    in_bufs = {}
    for nm in conv.graph_inputs:
        buf, dt, shp = conv.tensor_entry[nm]
        in_bufs[buf] = nm
        if nm not in spec_inputs:
            raise ConvertErrorLike(f'v1 quant pack requires quantized input spec for {nm}')
        q = spec_inputs[nm]
        scale = float(q.get('scale', 1.0))
        zp = int(q.get('zp', mid))
        pb.add_q_tensor(buf, dtype, shp[0], shp[1], shp[2], scale, zp, cap=conv.cap.get(buf))
        pb.inputs.append((buf, INPUT_TOKEN[dtype]))
    for nm in getattr(conv, 'coord_inputs', set()):
        if nm not in conv.tensor_entry:
            continue
        buf, dt, shp = conv.tensor_entry[nm]
        in_bufs[buf] = nm
        rows = int(shp[1])
        pb.add_u16_tensor(buf, 1, rows, 2, cap=conv.cap.get(buf, rows * 2))
        pb.inputs.append((buf, 'u16'))
    for nm, arr in getattr(conv, 'coord_inits', {}).items():
        buf, dt, shp = conv.tensor_entry[nm]
        rows = int(arr.shape[0])
        pb.add_cinit(buf, rows, arr)

    qmeta = {}   # buf -> (scale, zp)
    buf_c = {}
    for nm in conv.graph_inputs:
        buf, dt, shp = conv.tensor_entry[nm]
        q = spec_inputs[nm]
        qmeta[buf] = (float(q.get('scale', 1.0)), int(q.get('zp', mid)))
        buf_c[buf] = tuple(shp)
    for nm in getattr(conv, 'coord_inputs', set()):
        if nm in conv.tensor_entry:
            buf, dt, shp = conv.tensor_entry[nm]
            buf_c[buf] = (1, int(shp[1]), 2)

    w_ids = {}
    slayer_idx = 0
    layer_idx = 0
    out_buf = None
    for op in conv.ops:
        kind = op['kind']
        ins = list(op.get('in_buf', []))
        out = op.get('buf', NONE)
        if kind == 'sparse':
            sp = op['sparse']
            opcode = sp['op']
            in0 = ins[0]
            if in0 not in qmeta:
                raise ConvertErrorLike(f'sparse layer {sp["name"]} 输入不是量化张量')
            in_scale, in_zp = qmeta[in0]
            shape = tuple(op['shape'])
            if opcode in (OP_SPARSE_TO_DENSE, OP_SPARSE_FROM_DENSE):
                # 同档保持: dtype/scale/zp 继承输入
                pb.add_q_tensor(out, dtype, shape[0], shape[1], shape[2], in_scale, in_zp,
                                cap=conv.cap.get(out))
                qmeta[out] = (in_scale, in_zp)
                buf_c[out] = shape
                in1 = ins[1] if len(ins) > 1 else NONE
                pidx = pb.add_op(opcode, [in0, in1], out, slayer_idx)
                pb.add_shape(pidx, out, shape[0], shape[1], shape[2])
                pb.add_slayer(sp['name'], opcode, sp['k'], sp['s'], sp['pad'], sp['relu'],
                              sp['subm'], sp['cin'], sp['cout'], sp['grid_h'], sp['grid_w'], in0,
                              in1, out, NONE, NONE)
                slayer_idx += 1
                if conv.canon(conv.out_name) == op.get('output'):
                    out_buf = out
                continue
            # SUBM/STRIDED: 权重/偏置 f32 → s8/s32 + 定点 requant
            wf = np.asarray(conv.segs[sp['wseg']][1], dtype=np.float32).reshape(
                sp['cout'], sp['cin'], sp['k'], sp['k'])
            bf = np.asarray(conv.segs[sp['bseg']][1], dtype=np.float32).reshape(sp['cout'])
            lq = spec_layers.get(sp['name'], {})
            wsc = _wscale(torch.from_numpy(wf))
            out_scale = float(lq.get('out_scale', _out_scale_for(
                in_scale, wsc, sp['cin'] * sp['k'] * sp['k'], dtype)))
            out_zp = int(lq.get('out_zp', mid))
            qp = quantize_layer(wf, bf, in_scale, out_scale, dtype, sp['relu'], in_zp, out_zp,
                                sp['grid_h'], sp['grid_w'], stride=sp['s'], pad=sp['pad'],
                                subm=bool(sp['subm']))
            ws = pb.add_q_seg(qp['wq'].numpy(), 's8')
            bs = pb.add_q_seg(qp['bq'].numpy(), 's32')
            ms = pb.add_q_seg(np.array(qp['mult'], dtype=np.int32), 's32')
            rs = pb.add_q_seg(np.array(qp['shift'], dtype=np.uint32), 'u32')
            sc = pb.add_f32_seg(qp['wscale'].numpy())
            pb.add_q_tensor(out, dtype, shape[0], shape[1], shape[2], out_scale, out_zp,
                            cap=conv.cap.get(out))
            qmeta[out] = (out_scale, out_zp)
            buf_c[out] = shape
            in1 = ins[1] if len(ins) > 1 else NONE
            # 保留 cm 兼容 slayer 参数: bufCoord 由 op 的坐标输入决定
            pidx = pb.add_op(opcode, [in0, in1], out, slayer_idx)
            pb.add_shape(pidx, out, shape[0], shape[1], shape[2])
            pb.add_slayer(sp['name'], opcode, sp['k'], sp['s'], sp['pad'], sp['relu'],
                          sp['subm'], sp['cin'], sp['cout'], sp['grid_h'], sp['grid_w'], in0,
                          in1, out, ws, bs,
                          quant=dict(dtype=dtype, mult=ms, shift=rs, scales=sc))
            slayer_idx += 1
            if conv.canon(conv.out_name) == op.get('output'):
                out_buf = out
        elif kind == 'conv':
            ly = op['layer']
            if opcode_kind(ly['kind']) != OP_CONV2D:
                raise ConvertErrorLike(f'v1 quant pack 暂只支持 CONV2D: {ly["name"]}')
            in0 = ins[0]
            if in0 not in qmeta:
                raise ConvertErrorLike(f'conv {ly["name"]} 输入不是量化张量')
            in_scale, in_zp = qmeta[in0]
            shape = tuple(op['shape'])
            wf = np.asarray(conv.segs[ly['wseg']][1], dtype=np.float32).reshape(
                ly['cout'], ly['cin'], ly['k'], ly['k'])
            bf = np.asarray(conv.segs[ly['bseg']][1], dtype=np.float32).reshape(ly['cout'])
            lq = spec_layers.get(ly['name'], {})
            wsc = _wscale(torch.from_numpy(wf))
            out_scale = float(lq.get('out_scale', _out_scale_for(
                in_scale, wsc, ly['cin'] * ly['k'] * ly['k'], dtype)))
            out_zp = int(lq.get('out_zp', mid))
            qp = quantize_layer(wf, bf, in_scale, out_scale, dtype, ly['relu'], in_zp, out_zp,
                                0, 0, stride=ly['s'], pad=ly['pad'])
            ws = pb.add_q_seg(qp['wq'].numpy(), 's8')
            bs = pb.add_q_seg(qp['bq'].numpy(), 's32')
            ms = pb.add_q_seg(np.array(qp['mult'], dtype=np.int32), 's32')
            rs = pb.add_q_seg(np.array(qp['shift'], dtype=np.uint32), 'u32')
            sc = pb.add_f32_seg(qp['wscale'].numpy())
            pb.add_q_tensor(out, dtype, shape[0], shape[1], shape[2], out_scale, out_zp,
                            cap=conv.cap.get(out))
            qmeta[out] = (out_scale, out_zp)
            buf_c[out] = shape
            lidx = pb.add_layer(ly['name'], OP_CONV2D, ly['k'], ly['s'], ly['prepad'], ly['pad'],
                                ly['relu'], ly['cin'], ly['cout'], in0, out, ws, bs,
                                quant=dict(axis=0, mult=ms, shift=rs, scales=sc))
            pidx = pb.add_op(OP_CONV2D, [in0], out, lidx)
            pb.add_shape(pidx, out, shape[0], shape[1], shape[2])
            layer_idx += 1
            if conv.canon(conv.out_name) == op.get('output'):
                out_buf = out
        else:
            raise ConvertErrorLike(f'v1 quant pack 不支持 op kind={kind} (仅 sparse/conv)')
    if out_buf is None:
        raise ConvertErrorLike('未能定位图输出 buf')
    pb.outputs = [out_buf]
    return pb.write(out_dir)


class ConvertErrorLike(RuntimeError):
    pass


def opcode_kind(kind):
    if isinstance(kind, int):
        return kind
    return {'conv': OP_CONV2D, 'convt': OP_CONVTRANSPOSE2D}.get(str(kind), OP_CONV2D)
