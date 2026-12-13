#include "nnc_quant.h"
#include <math.h>
#include <limits.h>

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
