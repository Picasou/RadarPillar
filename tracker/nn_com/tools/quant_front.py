"""按 C 参考实现运算顺序的独立浮点前置: 原始点云 → scatter f32。

只复现 nn_com 的数值运算顺序 (非调用 C): VFE 先逐点 pre-bias 累加取 max,
Attention 行流式 softmax (double 求和) 与 erf GELU, 以便量化边界可逐位对拍。
"""
import ctypes
import math
import numpy as np

F32 = np.float32
VOXEL_X = F32(1.0)
VOXEL_Y = F32(0.5)
VOXEL_Z = F32(20.0)
PCR_MIN_X = F32(0.0)
PCR_MIN_Y = F32(-20.0)
PCR_MIN_Z = F32(-10.0)
PCR_MAX_X = F32(200.0)
PCR_MAX_Y = F32(20.0)
PCR_MAX_Z = F32(10.0)
GRID_X = 200
GRID_Y = 80
MAX_PTS = 16
VFE_IN = 12
VFE_OUT = 32
ATTN_D = 32
ATTN_F = 32
ATTN_SCALE = F32(0.17677669529663687)
GELU_C = F32(0.70710678118)
LN_EPS = F32(1e-5)
CENTER_OFF_X = F32(0.5)
CENTER_OFF_Y = F32(-19.75)
CENTER_OFF_Z = F32(0.0)
SPATIAL_C, SPATIAL_H, SPATIAL_W = 32, 80, 200

_libm = ctypes.CDLL('libm.so.6')
_libm.expf.argtypes = [ctypes.c_float]
_libm.expf.restype = ctypes.c_float
_libm.erff.argtypes = [ctypes.c_float]
_libm.erff.restype = ctypes.c_float


def expf_array(x):
    """
    逐元素 expf: 调用 libm 单精度实现, 与 C 目标一致
    """
    flat = np.ascontiguousarray(x, dtype=np.float32).ravel()
    ef = _libm.expf
    out = np.frompyfunc(lambda v: ef(float(v)), 1, 1)(flat)
    return np.asarray(out, dtype=np.float32)


def erff_scalar(x):
    """
    标量 erff: 与 C erff 同库
    """
    return F32(_libm.erff(float(x)))


def pillarize(points, geo=None):
    """
    C 顺序体素化: 半开 ROI, 每柱前 maxPts 点, 首现序; geo 给定支几何
    """
    if geo is None:
        geo = dict(pcr=[float(PCR_MIN_X), float(PCR_MIN_Y), float(PCR_MIN_Z),
                        float(PCR_MAX_X), float(PCR_MAX_Y), float(PCR_MAX_Z)],
                   voxel=[float(VOXEL_X), float(VOXEL_Y), float(VOXEL_Z)],
                   grid=[GRID_X, GRID_Y], max_pts=int(MAX_PTS))
    pcr = geo['pcr']; voxel = geo['voxel']; gx, gy = int(geo['grid'][0]), int(geo['grid'][1])
    max_pts = int(geo.get('max_pts', MAX_PTS))
    cells = {}
    order = []
    limit = 3096
    for i in range(points.shape[0]):
        p = points[i]
        z, x, y = p[2], p[0], p[1]
        if not ((z >= pcr[2]) and (z < pcr[5]) and
                (x >= pcr[0]) and (x < pcr[3]) and
                (y >= pcr[1]) and (y < pcr[4])):
            continue
        xi = int(math.floor(float(F32(x - F32(pcr[0])) / F32(voxel[0]))))
        yi = int(math.floor(float(F32(y - F32(pcr[1])) / F32(voxel[1]))))
        if xi < 0 or xi >= gx or yi < 0 or yi >= gy:
            continue
        key = (yi, xi)
        if key not in cells:
            if len(order) >= limit:
                continue
            cells[key] = []
            order.append(key)
        if len(cells[key]) < max_pts:
            cells[key].append(i)
    return order, cells


def vfe(points, order, cells, w, b, geo=None):
    """
    C 顺序 VFE: 均值 → 12 维 → 逐点 pre-bias 累加 → max → +bias/ReLU
    """
    m = len(order)
    out = np.zeros((m, VFE_OUT), dtype=np.float32)
    w = np.ascontiguousarray(w, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    if geo is None:
        vx, vy = float(VOXEL_X), float(VOXEL_Y)
        cox, coy, coz = float(CENTER_OFF_X), float(CENTER_OFF_Y), float(CENTER_OFF_Z)
        max_pts = int(MAX_PTS)
    else:
        vx, vy = float(geo['voxel'][0]), float(geo['voxel'][1])
        cox = vx / 2 + float(geo['pcr'][0]); coy = vy / 2 + float(geo['pcr'][1])
        coz = float(geo['voxel'][2]) / 2 + float(geo['pcr'][2])
        max_pts = int(geo.get('max_pts', MAX_PTS))
    for mi, key in enumerate(order):
        yi, xi = key
        idx = cells[key]
        n = len(idx)
        mx = my = mz = F32(0.0)
        for i in idx:
            p = points[i]
            mx = F32(mx + p[0])
            my = F32(my + p[1])
            mz = F32(mz + p[2])
        if n > 0:
            mx = F32(mx / F32(n))
            my = F32(my / F32(n))
            mz = F32(mz / F32(n))
        cx = F32(F32(xi) * F32(vx) + F32(cox))
        cy = F32(F32(yi) * F32(vy) + F32(coy))
        cz = F32(coz)
        vmax = np.full(VFE_OUT, 0.0 if n < max_pts else -3.4028234663852886e38, dtype=np.float32)
        for i in idx:
            p = points[i]
            feat = np.empty(VFE_IN, dtype=np.float32)
            feat[0] = p[0]
            feat[1] = p[1]
            feat[2] = p[2]
            feat[3] = p[3]
            feat[4] = p[4]
            feat[5] = p[5]
            feat[6] = F32(p[0] - mx)
            feat[7] = F32(p[1] - my)
            feat[8] = F32(p[2] - mz)
            feat[9] = F32(p[0] - cx)
            feat[10] = F32(p[1] - cy)
            feat[11] = F32(p[2] - cz)
            acc = np.zeros(VFE_OUT, dtype=np.float32)
            for kk in range(VFE_IN):
                acc = acc + w[:, kk] * feat[kk]
            vmax = np.maximum(vmax, acc)
        y = vmax + b
        out[mi] = np.where(y > 0.0, y, np.float32(0.0))
    return out


def linear_rows(x, w, b):
    """
    C nnc_linear_row: k 升序 f32 累加后单次加 bias, 一次一行
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    w = np.ascontiguousarray(w, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    rows = x.shape[0]
    out = np.empty((rows, w.shape[0]), dtype=np.float32)
    for r in range(rows):
        acc = np.zeros(w.shape[0], dtype=np.float32)
        xr = x[r]
        for k in range(x.shape[1]):
            acc = acc + w[:, k] * xr[k]
        out[r] = acc + b
    return out


def layer_norm(x, eps, w, b):
    """
    C nnc_layer_norm: double 均值/方差, sqrtf, 双精度还原后转 f32
    """
    d = x.shape[-1]
    x64 = x.astype(np.float64)
    mean = 0.0
    for i in range(d):
        mean += float(x64[i])
    mean /= float(d)
    var = 0.0
    for i in range(d):
        dd = float(x64[i]) - mean
        var += dd * dd
    var /= float(d)
    inv = F32(1.0) / F32(np.sqrt(F32(F32(var) + eps)))
    y64 = ((x64 - mean) * float(inv)) * w.astype(np.float64) + b.astype(np.float64)
    return y64.astype(np.float32)


def gelu(x):
    """
    C nnc_gelu: 0.5f*x*(1.f+erff(x*C)) 的 f32 求值顺序
    """
    g = np.empty(x.shape[0], dtype=np.float32)
    for i in range(x.shape[0]):
        t1 = F32(x[i] * GELU_C)
        t2 = erff_scalar(t1)
        t3 = F32(F32(1.0) + t2)
        t4 = F32(F32(0.5) * x[i])
        g[i] = F32(t4 * t3)
    return g


def attention(feat, p):
    """
    C nnc_attention_ref 顺序: QKV → K^T/V → 行流式 softmax+AV → out/LN → FFN/LN
    """
    m = feat.shape[0]
    if m == 0:
        return feat
    qkv = linear_rows(feat, p['wqkv'], p['bqkv'])
    kt = (qkv[:, ATTN_D:2 * ATTN_D].T * ATTN_SCALE).copy()
    vp = np.ascontiguousarray(qkv[:, 2 * ATTN_D:])
    out = np.empty_like(feat)
    for i in range(m):
        qrow = qkv[i, :ATTN_D]
        row = np.zeros(m, dtype=np.float32)
        for c in range(ATTN_D):
            row = row + kt[c] * qrow[c]
        mx = row[0]
        for j in range(1, m):
            if row[j] > mx:
                mx = row[j]
        e = expf_array(row - mx)
        s = 0.0
        for j in range(m):
            s += float(e[j])
        inv = F32(1.0 / s)
        row = e * inv
        attn = np.zeros(ATTN_D, dtype=np.float32)
        for j in range(m):
            attn = attn + vp[j] * row[j]
        tmp = linear_rows(attn[None, :], p['wout'], p['bout'])[0]
        t = feat[i] + tmp
        x1 = layer_norm(t, p['lnEps'], p['ln1W'], p['ln1B'])
        h = linear_rows(x1[None, :], p['wff1'], p['bff1'])[0]
        g = gelu(h)
        tmp = linear_rows(g[None, :], p['wff2'], p['bff2'])[0]
        t = x1 + tmp
        out[i] = layer_norm(t, p['lnEps'], p['ln2W'], p['ln2B'])
    return out


def front_c(points, params, max_pillars=512, geo=None):
    """
    独立整网浮点前置: 原始 6 列点云 → (scatter f32, M), 与 C 运算顺序一致; geo 给定支几何
    """
    points = np.ascontiguousarray(points, dtype=np.float32)
    order, cells = pillarize(points, geo=geo)
    if len(order) > max_pillars:
        raise OverflowError('attention capacity M=%d > %d' % (len(order), max_pillars))
    if geo is None:
        sh, sw = SPATIAL_H, SPATIAL_W
    else:
        sw, sh = int(geo['grid'][0]), int(geo['grid'][1])
    bev = np.zeros((SPATIAL_C, sh, sw), dtype=np.float32)
    if not order:
        return bev, 0
    feat = vfe(points, order, cells, params['vfeW'], params['vfeB'], geo=geo)
    feat = attention(feat, params)
    for i, (yi, xi) in enumerate(order):
        bev[:, yi, xi] = feat[i]
    return bev, len(order)


def load_front_params(state):
    """
    从真实 checkpoint 生成前置参数: 与 exporter 相同的 BN 折叠
    """
    import torch
    def folded(conv, bn, axis=0, eps=1e-3):
        w = state[conv + '.weight'].clone()
        b = state.get(conv + '.bias', torch.zeros(w.shape[axis])).clone()
        scale = state[bn + '.weight'] / torch.sqrt(state[bn + '.running_var'] + eps)
        shape = [1] * w.ndim
        shape[axis] = len(scale)
        w *= scale.reshape(shape)
        b = (b - state[bn + '.running_mean']) * scale + state[bn + '.bias']
        return w.numpy(), b.numpy()
    vw, vb = folded('vfe.pfn_layers.0.linear', 'vfe.pfn_layers.0.norm')
    p = dict(vfeW=vw.astype(np.float32), vfeB=vb.astype(np.float32),
             wqkv=state['backbone_3d.attn.in_proj_weight'].numpy().astype(np.float32),
             bqkv=state['backbone_3d.attn.in_proj_bias'].numpy().astype(np.float32),
             wout=state['backbone_3d.attn.out_proj.weight'].numpy().astype(np.float32),
             bout=state['backbone_3d.attn.out_proj.bias'].numpy().astype(np.float32),
             ln1W=state['backbone_3d.norm1.weight'].numpy().astype(np.float32),
             ln1B=state['backbone_3d.norm1.bias'].numpy().astype(np.float32),
             wff1=state['backbone_3d.ffn.0.weight'].numpy().astype(np.float32),
             bff1=state['backbone_3d.ffn.0.bias'].numpy().astype(np.float32),
             wff2=state['backbone_3d.ffn.2.weight'].numpy().astype(np.float32),
             bff2=state['backbone_3d.ffn.2.bias'].numpy().astype(np.float32),
             ln2W=state['backbone_3d.norm2.weight'].numpy().astype(np.float32),
             ln2B=state['backbone_3d.norm2.bias'].numpy().astype(np.float32),
             lnEps=LN_EPS)
    return p
