#include "nnc_quant.h"
#include <math.h>
#include <limits.h>
#include <string.h>

int nnc_rne_pow2(int64_t value, uint32_t shift, int64_t* out)
{
    uint64_t mag, q, rem, half;
    if (!out || shift > 62u) return 0;
    if (!shift) { *out = value; return 1; }
    mag = value < 0 ? (uint64_t)(-(value + 1)) + 1u : (uint64_t)value;
    q = mag >> shift;
    rem = mag & (((uint64_t)1 << shift) - 1u);
    half = (uint64_t)1 << (shift - 1u);
    if (rem > half || (rem == half && (q & 1u))) ++q;
    *out = value < 0 ? -(int64_t)q : (int64_t)q;
    return 1;
}

int nnc_requantize_s32(int32_t acc, int32_t multiplier, uint32_t shift,
                       int32_t zeroPoint, uint8_t relu, uint8_t* out)
{
    int64_t rounded;
    int32_t lower;
    if (!out || multiplier < 1 || zeroPoint < 0 || zeroPoint > 255 ||
        !nnc_rne_pow2((int64_t)acc * multiplier, shift, &rounded)) return 0;
    rounded += zeroPoint;
    lower = relu ? zeroPoint : 0;
    *out = rounded < lower ? (uint8_t)lower : rounded > 255 ? 255 : (uint8_t)rounded;
    return 1;
}

// 通用 requant: u8 档与 nnc_requantize_s32 逐位一致 (同乘法/同 RNE/同 zp/同饱和),
// 其余档按 {s8,u16,s16} 值域饱和; relu 下界为 zeroPoint (零点), 无符号档同旧下界 0
int nnc_requantize_q(int32_t acc, int32_t multiplier, uint32_t shift,
                     int32_t zeroPoint, uint8_t relu, uint32_t dtype, void* out)
{
    int64_t rounded;
    int32_t lo, hi;

    if (!out || !nnc_qdtype_valid(dtype) || multiplier < 1 || shift > 62u)
    {
        return 0;
    }
    lo = nnc_qdtype_min(dtype);
    hi = nnc_qdtype_max(dtype);
    if (zeroPoint < lo || zeroPoint > hi)
    {
        return 0;
    }
    if (!nnc_rne_pow2((int64_t)acc * multiplier, shift, &rounded))
    {
        return 0;
    }
    rounded += zeroPoint;
    if (relu && (zeroPoint > lo))
    {
        lo = zeroPoint;
    }
    if (rounded < (int64_t)lo)
    {
        rounded = lo;
    }
    if (rounded > (int64_t)hi)
    {
        rounded = hi;
    }
    nnc_qstore(out, dtype, (int32_t)rounded);
    return 1;
}

int nnc_quantize_f32(float value, float scale, int32_t zeroPoint, uint8_t* out)
{
    float scaled;
    double base, fraction;
    int64_t rounded;
    if (!out || !isfinite(value) || !isfinite(scale) || scale <= 0.f ||
        zeroPoint < 0 || zeroPoint > 255) return 0;
    scaled = value / scale;
    if (scaled <= -256.f) { *out = 0; return 1; }
    if (scaled >= 256.f) { *out = 255; return 1; }
    base = floor((double)scaled);
    fraction = (double)scaled - base;
    rounded = (int64_t)base;
    if (fraction > .5 || (fraction == .5 && (rounded % 2))) ++rounded;
    rounded += zeroPoint;
    *out = rounded < 0 ? 0 : rounded > 255 ? 255 : (uint8_t)rounded;
    return 1;
}

int nnc_dequantize_u8(uint8_t value, float scale, int32_t zeroPoint, float* out)
{
    if (!out || !isfinite(scale) || scale <= 0.f || zeroPoint < 0 || zeroPoint > 255) return 0;
    *out = (float)((int32_t)value - zeroPoint) * scale;
    return 1;
}

// 通用量化: u8 档直接走旧函数 (逐位一致); 其余档按值域饱和, 大值先按界短路防 int64 溢出
int nnc_quantize_q(float value, float scale, int32_t zeroPoint, uint32_t dtype, void* out)
{
    double scaled, base, fraction;
    int64_t rounded;
    int32_t lo, hi;

    if (!out || !nnc_qdtype_valid(dtype))
    {
        return 0;
    }
    lo = nnc_qdtype_min(dtype);
    hi = nnc_qdtype_max(dtype);
    if (dtype == NNC_QDTYPE_U8)
    {
        uint8_t q;

        if (!nnc_quantize_f32(value, scale, zeroPoint, &q))
        {
            return 0;
        }
        ((uint8_t*)out)[0] = q;
        return 1;
    }
    if (!isfinite(value) || !isfinite(scale) || scale <= 0.f ||
        zeroPoint < lo || zeroPoint > hi)
    {
        return 0;
    }
    scaled = (double)(value / scale);
    if (scaled <= (double)(lo - zeroPoint) - 1.0)
    {
        nnc_qstore(out, dtype, lo);
        return 1;
    }
    if (scaled >= (double)(hi - zeroPoint) + 1.0)
    {
        nnc_qstore(out, dtype, hi);
        return 1;
    }
    base = floor(scaled);
    fraction = scaled - base;
    rounded = (int64_t)base;
    if (fraction > .5 || (fraction == .5 && (rounded % 2))) ++rounded;
    rounded += zeroPoint;
    if (rounded < (int64_t)lo)
    {
        rounded = lo;
    }
    if (rounded > (int64_t)hi)
    {
        rounded = hi;
    }
    nnc_qstore(out, dtype, (int32_t)rounded);
    return 1;
}

// 通用反量化: u8 档直接走旧函数 (逐位一致); 其余档按符号扩展后减 zp 乘 scale
int nnc_dequantize_q(const void* in, float scale, int32_t zeroPoint, uint32_t dtype, float* out)
{
    int32_t q;
    int32_t lo, hi;

    if (!in || !out || !nnc_qdtype_valid(dtype))
    {
        return 0;
    }
    if (dtype == NNC_QDTYPE_U8)
    {
        return nnc_dequantize_u8(((const uint8_t*)in)[0], scale, zeroPoint, out);
    }
    lo = nnc_qdtype_min(dtype);
    hi = nnc_qdtype_max(dtype);
    if (!isfinite(scale) || scale <= 0.f || zeroPoint < lo || zeroPoint > hi)
    {
        return 0;
    }
    q = nnc_qload(in, dtype);
    *out = (float)(q - zeroPoint) * scale;
    return 1;
}
