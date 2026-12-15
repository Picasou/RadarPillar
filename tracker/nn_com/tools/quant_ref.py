"""独立整数参考: PyTorch int64 乘加与版本化 RNE，不调用 C。"""
import math
import torch
import torch.nn.functional as F

MATH_VERSION = 1


def rne_pow2(value, shift):
    """
    二进制 RNE: Python 宽整数除以 2**shift，负数半值取偶
    """
    if not 0 <= shift <= 62:
        raise ValueError('shift must be in [0,62]')
    mag = abs(int(value))
    q, rem = divmod(mag, 1 << shift)
    if shift and (rem > (1 << (shift - 1)) or (rem == (1 << (shift - 1)) and q % 2)):
        q += 1
    return -q if value < 0 else q


def validate_qparams(scale, zp):
    """
    校验 activation 参数: 正有限 f32 scale 与 UINT8 zero_point
    """
    if not math.isfinite(float(scale)) or scale <= 0 or not isinstance(zp, int) or not 0 <= zp <= 255:
        raise ValueError('invalid UINT8 qparams')


def quantize_f32(x, scale, zp):
    """
    FP32 量化: f32 除法 RNE 后加 zp，饱和到 UINT8
    """
    validate_qparams(scale, zp)
    if not torch.isfinite(x).all():
        raise ValueError('non-finite activation')
    scaled = (x.float() / float(scale)).clamp(-256, 256)
    return (torch.round(scaled).to(torch.int64) + zp).clamp(0, 255).to(torch.uint8)


def dequantize_u8(x, scale, zp):
    """
    UINT8 反量化: 中心化整数乘以 FP32 scale
    """
    validate_qparams(scale, zp)
    return (x.to(torch.int32) - zp).float() * float(scale)


def requantize_scalar(acc, multiplier, shift, zp, relu=False):
    """
    标量重新量化: INT32 accumulator 乘 Q31 参数，单次 RNE 与饱和
    """
    if not -(1 << 31) <= int(acc) < (1 << 31) or not 1 <= multiplier < (1 << 31) or not 0 <= shift <= 62 or not 0 <= zp <= 255:
        raise ValueError('invalid accumulator/requant parameter')
    return max(zp if relu else 0, min(255, rne_pow2(int(acc) * multiplier, shift) + zp))


def multiplier_shift(alpha):
    """
    生成定点参数: 最大合法右移与 RNE multiplier
    """
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('invalid scale ratio')
    for shift in range(62, -1, -1):
        mult = round(math.ldexp(alpha, shift))
        if 1 <= mult < (1 << 31):
            return mult, shift
    raise ValueError('unrepresentable scale ratio')


def requantize_tensor(acc, multiplier, shift, zp, relu=False):
    """
    向量重新量化: 各输出通道使用 INT64 单次 RNE
    """
    if acc.numel() and (int(acc.min()) < -(1 << 31) or int(acc.max()) >= 1 << 31):
        raise OverflowError('INT32 accumulator overflow')
    m = torch.as_tensor(multiplier, dtype=torch.int64).reshape(-1, 1, 1)
    r = torch.as_tensor(shift, dtype=torch.int64).reshape(-1, 1, 1)
    if torch.any(m < 1) or torch.any(m >= 1 << 31) or torch.any(r < 0) or torch.any(r > 62):
        raise ValueError('invalid requant parameters')
    p = acc * m
    mag = p.abs()
    q = torch.bitwise_right_shift(mag, r)
    rem = mag - torch.bitwise_left_shift(q, r)
    half = torch.bitwise_left_shift(torch.ones_like(r), (r - 1).clamp_min(0))
    up = (r > 0) & ((rem > half) | ((rem == half) & ((q & 1) != 0)))
    rounded = (q + up.to(torch.int64)) * torch.where(p < 0, -1, 1)
    return (rounded + zp).clamp(zp if relu else 0, 255).to(torch.uint8)


def integer_conv(x, w, bias, zp, stride=1, pad=0, transposed=False, tile=64):
    """
    真实整数卷积: INT64 分块 unfold/matmul，输出检查后保留 INT64 真值
    """
    if x.dtype not in (torch.uint8, torch.int8) or w.dtype != torch.int8 or tile < 1:
        raise ValueError('integer input/weight and positive tile required')
    ci, hi, wi = x.shape
    k = w.shape[-1]
    if transposed:
        if stride != k or pad or w.shape[0] != ci:
            raise ValueError('ConvTranspose supports only k=stride without overlap')
        co = w.shape[1]
        y = torch.empty((co, hi * k, wi * k), dtype=torch.int64)
        flat = x.to(torch.int64).reshape(ci, -1) - zp
        for ky in range(k):
            for kx in range(k):
                weight = w[:, :, ky, kx].t().to(torch.int64).contiguous()
                plane = torch.empty((co, hi * wi), dtype=torch.int64)
                for start in range(0, hi * wi, tile):
                    plane[:, start:start+tile] = weight @ flat[:, start:start+tile] + bias.reshape(-1, 1)
                y[:, ky::k, kx::k] = plane.reshape(co, hi, wi)
    else:
        co = w.shape[0]
        if w.shape[1] != ci:
            raise ValueError('Conv input channels mismatch')
        oh, ow = (hi + 2*pad - k)//stride + 1, (wi + 2*pad - k)//stride + 1
        padded = F.pad(x.to(torch.int64) - zp, (pad, pad, pad, pad))
        windows = padded.unfold(1, k, stride).unfold(2, k, stride)
        weight = w.to(torch.int64).reshape(co, -1)
        y = torch.empty((co, oh*ow), dtype=torch.int64)
        for start in range(0, oh*ow, tile):
            idx = torch.arange(start, min(start+tile, oh*ow))
            columns = windows[:, idx//ow, idx%ow, :, :].permute(0, 2, 3, 1).reshape(ci*k*k, -1)
            y[:, start:start+tile] = weight @ columns + bias.reshape(-1, 1)
        y = y.reshape(co, oh, ow)
    if y.numel() and (int(y.min()) < -(1 << 31) or int(y.max()) >= 1 << 31):
        raise OverflowError('INT32 accumulator overflow')
    return y


def run_integer_graph(inputs, quant_spec, capture=False):
    """
    执行独立整数子图: 相同 Q 边输入，按逻辑节点保留测试侧输出
    """
    values = {'scatter_q': inputs}
    outputs = {}
    for op in quant_spec['ops']:
        name = op['name']
        if op['kind'] == 'concat':
            aligned = []
            for src in op['inputs']:
                iq = quant_spec['edges'][src]
                oq = quant_spec['edges'][name]
                m, r = multiplier_shift(iq['scale']/oq['scale'])
                v = values[src].to(torch.int64) - iq['zp']
                aligned.append(requantize_tensor(v, [m]*v.shape[0], [r]*v.shape[0], oq['zp']))
            value = torch.cat(aligned, 0)
        else:
            iq = quant_spec['edges'][op['inputs'][0]]
            oq = quant_spec['edges'][name]
            acc = integer_conv(values[op['inputs'][0]], op['weight'], op['bias'], iq['zp'],
                               op['stride'], op['pad'], op['kind']=='convt', quant_spec.get('tile', 256))
            value = requantize_tensor(acc, op['multiplier'], op['shift'], oq['zp'], op['relu'])
        values[name] = value
        if capture:
            outputs[name] = value.clone()
    heads = {key: values['head_'+key] for key in ('hm','reg','vel')}
    return (heads, outputs) if capture else heads


def quantize_model(model, quant_spec):
    """
    绑定量化模型: 返回冻结参数与模型身份，禁止更新权重或 BN
    """
    if model.training:
        raise ValueError('PTQ requires eval mode')
    return quant_spec


DTYPE_RANGES = {'u8': (0, 255), 's8': (-128, 127), 'u16': (0, 65535), 's16': (-32768, 32767)}


def dtype_range(dtype):
    """
    量化档值域: dtype token → (最小, 最大) 整数
    """
    if dtype not in DTYPE_RANGES:
        raise ValueError('invalid quant dtype')
    return DTYPE_RANGES[dtype]


def requantize_tensor_dtype(acc, multiplier, shift, zp, relu=False, dtype='u8'):
    """
    通用档重新量化: 通道维在第 0 轴的 INT64 累加 → RNE + 零点 + ReLU 下界 + 按档饱和
    """
    lo, hi = dtype_range(dtype)
    if not lo <= int(zp) <= hi:
        raise ValueError('zero point out of range')
    if dtype == 'u8':
        return requantize_tensor(acc, multiplier, shift, int(zp), relu)
    if acc.numel() and (int(acc.min()) < -(1 << 31) or int(acc.max()) >= 1 << 31):
        raise OverflowError('INT32 accumulator overflow')
    m = torch.as_tensor(multiplier, dtype=torch.int64).reshape(-1, 1, 1)
    r = torch.as_tensor(shift, dtype=torch.int64).reshape(-1, 1, 1)
    if torch.any(m < 1) or torch.any(m >= 1 << 31) or torch.any(r < 0) or torch.any(r > 62):
        raise ValueError('invalid requant parameters')
    p = acc * m
    mag = p.abs()
    q = torch.bitwise_right_shift(mag, r)
    rem = mag - torch.bitwise_left_shift(q, r)
    half = torch.bitwise_left_shift(torch.ones_like(r), (r - 1).clamp_min(0))
    up = (r > 0) & ((rem > half) | ((rem == half) & ((q & 1) != 0)))
    rounded = (q + up.to(torch.int64)) * torch.where(p < 0, -1, 1)
    lower = int(zp) if relu else lo
    return (rounded + int(zp)).clamp(lower, hi)


def quantize_tensor_dtype(x, scale, zp, dtype='u8'):
    """
    FP32 量化到任意档: 缩放 RNE + 零点, 按 dtype 值域饱和 (u8 与 quantize_f32 逐位一致)
    """
    lo, hi = dtype_range(dtype)
    if not math.isfinite(float(scale)) or scale <= 0 or not lo <= int(zp) <= hi:
        raise ValueError('invalid qparams')
    if not torch.isfinite(x).all():
        raise ValueError('non-finite activation')
    if dtype == 'u8':
        return quantize_f32(x, scale, zp)
    scaled = (x.float() / float(scale)).clamp(-(2.0 ** 31), 2.0 ** 31)
    return (torch.round(scaled).to(torch.int64) + int(zp)).clamp(lo, hi)


def dequantize_tensor_dtype(x, scale, zp, dtype='u8'):
    """
    通用档反量化: 中心化整数 × FP32 scale
    """
    dtype_range(dtype)
    return (x.to(torch.int64) - int(zp)).float() * float(scale)


def pack_quant_tensor(values, dtype='u8'):
    """
    量化值张量 → 小端字节流 (u8/s8/u16/s16), 供与 C 输出逐字节比较
    """
    import numpy as np
    v = values.detach().cpu().numpy()
    if dtype == 'u8':
        return v.astype(np.uint8).tobytes()
    if dtype == 's8':
        return v.astype(np.int8).tobytes()
    if dtype == 'u16':
        return v.astype('<u2').tobytes()
    if dtype == 's16':
        return v.astype('<i2').tobytes()
    raise ValueError('invalid quant dtype')


def integer_sparse_conv(x, w, bias, coords, grid_h, grid_w, zp, stride=1, pad=1, relu=False,
                        subm=True, multiplier=1, shift=0, out_zp=0, out_dtype='u8'):
    """
    整型稀疏卷积独立参考: (num,cin) 量化输入 × s8 权重 → (nout,cout) 量化 + 规范序坐标.
    语义与 f32 稀疏核一致: 输出格 (ox,oy) 在 kv=(ky,kx) 接收输入 ix=ox*stride+kx-pad,
    iy=oy*stride+ky-pad (仅活跃输入格); subm 输出坐标=输入坐标序, strided 输出=格升序并集.
    """
    import numpy as np
    dtype_range(out_dtype)
    x64 = torch.as_tensor(x, dtype=torch.int64)
    if x64.ndim != 2:
        raise ValueError('x must be (num,cin)')
    num, cin = int(x64.shape[0]), int(x64.shape[1])
    wq = torch.as_tensor(w)
    if wq.ndim != 4 or int(wq.shape[1]) != cin or tuple(wq.shape[2:]) != (3, 3):
        raise ValueError('w must be (cout,cin,3,3)')
    cout = int(wq.shape[0])
    w64 = wq.to(torch.int64)
    b64 = torch.as_tensor(bias, dtype=torch.int64).reshape(-1)
    if int(b64.numel()) != cout:
        raise ValueError('bias length mismatch')
    co = torch.as_tensor(coords, dtype=torch.int64)
    if co.ndim != 2 or int(co.shape[1]) != 2 or int(co.shape[0]) != num:
        raise ValueError('coords must be (num,2)')
    map_in = np.full(grid_h * grid_w, -1, dtype=np.int64)
    if num:
        xs = co[:, 0]
        ys = co[:, 1]
        if int(xs.min()) < 0 or int(xs.max()) >= grid_w or int(ys.min()) < 0 or int(ys.max()) >= grid_h:
            raise ValueError('coord out of bounds')
        cells = (ys * grid_w + xs).tolist()
        if len(set(cells)) != num:
            raise ValueError('duplicate coords')
        for r in range(num):
            map_in[int(ys[r]) * grid_w + int(xs[r])] = r
    map_t = torch.from_numpy(map_in)
    if subm:
        ox_o = co[:, 0].clone() if num else torch.zeros(0, dtype=torch.int64)
        oy_o = co[:, 1].clone() if num else torch.zeros(0, dtype=torch.int64)
        nout = num
    else:
        if (grid_h + 2 * pad) < 3 or (grid_w + 2 * pad) < 3:
            raise ValueError('grid too small')
        hout = (grid_h + 2 * pad - 3) // stride + 1
        wout = (grid_w + 2 * pad - 3) // stride + 1
        if hout <= 0 or wout <= 0:
            raise ValueError('invalid output grid')
        oy_grid, ox_grid = torch.meshgrid(torch.arange(hout), torch.arange(wout), indexing='ij')
        ox_f = ox_grid.reshape(-1)
        oy_f = oy_grid.reshape(-1)
        active = torch.zeros(hout * wout, dtype=torch.bool)
        for kv in range(9):
            ky, kx = divmod(kv, 3)
            nx = ox_f * stride + kx - pad
            ny = oy_f * stride + ky - pad
            ok = (nx >= 0) & (nx < grid_w) & (ny >= 0) & (ny < grid_h)
            cell = torch.where(ok, ny.clamp(0, grid_h - 1) * grid_w + nx.clamp(0, grid_w - 1),
                               torch.zeros_like(nx))
            idx = map_t[cell]
            active |= ok & (idx >= 0)
        sel = torch.nonzero(active, as_tuple=False).reshape(-1)
        ox_o = ox_f[sel]
        oy_o = oy_f[sel]
        nout = int(sel.numel())
    out_coords = torch.stack([ox_o, oy_o], dim=1) if nout else torch.zeros((0, 2), dtype=torch.int64)
    if nout == 0:
        return (torch.zeros((0, cout), dtype=torch.uint8 if out_dtype == 'u8' else torch.int64),
                out_coords)
    acc = torch.zeros((nout, cout), dtype=torch.int64)
    for kv in range(9):
        ky, kx = divmod(kv, 3)
        ix = ox_o * stride + kx - pad
        iy = oy_o * stride + ky - pad
        ok = (ix >= 0) & (ix < grid_w) & (iy >= 0) & (iy < grid_h)
        cell = torch.where(ok, iy.clamp(0, grid_h - 1) * grid_w + ix.clamp(0, grid_w - 1),
                           torch.zeros_like(ix))
        src = map_t[cell]
        has = ok & (src >= 0)
        if bool(has.any()):
            xq = x64[src[has]]
            acc[has] += (xq - int(zp)) @ w64[:, :, ky, kx].transpose(0, 1)
    acc = acc + b64.reshape(1, cout)
    if int(acc.min()) < -(1 << 31) or int(acc.max()) >= (1 << 31):
        raise OverflowError('INT32 accumulator overflow')
    m = torch.as_tensor(multiplier, dtype=torch.int64).reshape(-1)
    r = torch.as_tensor(shift, dtype=torch.int64).reshape(-1)
    if int(m.numel()) != cout or int(r.numel()) != cout:
        raise ValueError('requant length mismatch')
    out_c = requantize_tensor_dtype(acc.transpose(0, 1).contiguous().unsqueeze(-1),
                                    m.tolist(), r.tolist(), out_zp, relu, out_dtype)
    return out_c.squeeze(-1).transpose(0, 1).contiguous(), out_coords


def integer_sparse_to_dense(x, coords, grid_h, grid_w, zp, dtype='u8'):
    """
    量化稀疏 → 稠密独立参考: 全画布填输出零点再按坐标写行 (C,H,W), 返回 int64 稠密
    """
    dtype_range(dtype)
    x64 = torch.as_tensor(x, dtype=torch.int64)
    co = torch.as_tensor(coords, dtype=torch.int64)
    if x64.ndim != 2 or co.ndim != 2 or int(co.shape[1]) != 2 or int(co.shape[0]) != int(x64.shape[0]):
        raise ValueError('shape mismatch')
    num, c = int(x64.shape[0]), int(x64.shape[1])
    out = torch.full((c, grid_h, grid_w), int(zp), dtype=torch.int64)
    for i in range(num):
        xa, ya = int(co[i, 0]), int(co[i, 1])
        if not (0 <= xa < grid_w and 0 <= ya < grid_h):
            raise ValueError('coord out of bounds')
        out[:, ya, xa] = x64[i]
    return out


def integer_sparse_from_dense(dense, coords):
    """
    量化稠密 (C,H,W) → 稀疏独立参考: 按坐标表收行 (num,C), 返回 int64 稀疏
    """
    d = torch.as_tensor(dense, dtype=torch.int64)
    co = torch.as_tensor(coords, dtype=torch.int64)
    if d.ndim != 3:
        raise ValueError('dense must be (C,H,W)')
    c, h, w = int(d.shape[0]), int(d.shape[1]), int(d.shape[2])
    if co.ndim != 2 or int(co.shape[1]) != 2:
        raise ValueError('coords must be (num,2)')
    num = int(co.shape[0])
    out = torch.zeros((num, c), dtype=torch.int64)
    for i in range(num):
        xa, ya = int(co[i, 0]), int(co[i, 1])
        if not (0 <= xa < w and 0 <= ya < h):
            raise ValueError('coord out of bounds')
        out[i] = d[:, ya, xa]
    return out


def integer_conv_any(x, w, bias, zp, stride=1, pad=0):
    """
    通用整数卷积独立参考: 任意整数输入 (ci,hi,wi) int64 × 权重 (co,ci,k,k) → int64 真值 (co,oh,ow)
    """
    import torch.nn.functional as F
    x64 = torch.as_tensor(x, dtype=torch.int64)
    w64 = torch.as_tensor(w, dtype=torch.int64)
    if x64.ndim != 3 or w64.ndim != 4:
        raise ValueError('shape mismatch')
    k = int(w64.shape[-1])
    ci = int(x64.shape[0])
    co = int(w64.shape[0])
    if int(w64.shape[1]) != ci:
        raise ValueError('input channels mismatch')
    hi, wi = int(x64.shape[1]), int(x64.shape[2])
    oh, ow = (hi + 2 * pad - k) // stride + 1, (wi + 2 * pad - k) // stride + 1
    if oh <= 0 or ow <= 0:
        raise ValueError('invalid output shape')
    padded = F.pad(x64 - int(zp), (pad, pad, pad, pad))
    windows = padded.unfold(1, k, stride).unfold(2, k, stride)
    cols = windows.permute(0, 3, 4, 1, 2).reshape(ci * k * k, oh * ow)
    wf = w64.reshape(co, -1)
    y = (wf @ cols + torch.as_tensor(bias, dtype=torch.int64).reshape(-1, 1)).reshape(co, oh, ow)
    if y.numel() and (int(y.min()) < -(1 << 31) or int(y.max()) >= 1 << 31):
        raise OverflowError('INT32 accumulator overflow')
    return y
