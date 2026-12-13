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
