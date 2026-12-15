#include "nnc_com.h"
#include <string.h>

// scatter: 清零后逐柱写入 (c,y,x)
// scatter_q: 融合 Scatter 与 QuantizeLinear, 填图时直接按 out 自身 qparams 量化写 u8;
// 空格写 zp, 与"先散 f32 再逐元素 Q"逐位相同 (0/±0 量化恒为 zp)

/*____________________ interface ______________________*/
u8_t nnc_scatter(Nnc_Ctx_t* ctx, const Nnc_Pillar_t* pillars, u32_t num,
                 const f32_t* feat, Nnc_Tensor_t* out)
{
    u32_t plane;
    u32_t m;
    u32_t c;

    (void)ctx;
    if ((pillars == NULL) || (feat == NULL) || (out == NULL) || (out->data == NULL))
    {
        return FALSE;
    }
    plane = out->h * out->w;
    memset(out->data, 0, sizeof(f32_t) * out->c * plane);

    for (m = 0u; m < num; m++)
    {
        s32_t x = pillars[m].x;
        s32_t y = pillars[m].y;
        u32_t base;
        const f32_t* src;

        if ((x < 0) || (x >= (s32_t)out->w) || (y < 0) || (y >= (s32_t)out->h))
        {
            return FALSE;
        }
        base = (u32_t)y * out->w + (u32_t)x;
        src = &feat[m * out->c];
        for (c = 0u; c < out->c; c++)
        {
            out->data[c * plane + base] = src[c];
        }
    }
    return TRUE;
}

/*____________________ interface ______________________*/
u8_t nnc_scatter_quant(Nnc_Ctx_t* ctx, const Nnc_Pillar_t* pillars, u32_t num,
                       const f32_t* feat, Nnc_Tensor_t* out)
{
    u32_t plane;
    u32_t m;
    u32_t c;
    u8_t* dst;

    (void)ctx;
    if ((pillars == NULL) || (feat == NULL) || (out == NULL) || (out->data == NULL) ||
        (out->dtype != NNC_DTYPE_U8) || (out->zeroPoint < 0) || (out->zeroPoint > 255))
    {
        return FALSE;
    }
    plane = out->h * out->w;
    dst = (u8_t*)out->data;
    // 空格 = quantize(0) = zp; 非有限值仍整层拒绝, 与独立 Quantize 一致
    memset(dst, (int)(out->zeroPoint & 0xFFu), out->c * plane);

    for (m = 0u; m < num; m++)
    {
        s32_t x = pillars[m].x;
        s32_t y = pillars[m].y;
        u32_t base;
        const f32_t* src;

        if ((x < 0) || (x >= (s32_t)out->w) || (y < 0) || (y >= (s32_t)out->h))
        {
            return FALSE;
        }
        base = (u32_t)y * out->w + (u32_t)x;
        src = &feat[m * out->c];
        for (c = 0u; c < out->c; c++)
        {
            if (!nnc_quantize_f32(src[c], out->scale, (s32_t)out->zeroPoint,
                                  &dst[c * plane + base]))
            {
                return FALSE;
            }
        }
    }
    return TRUE;
}
