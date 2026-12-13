#include "nnc_com.h"
#include "nnc_quant.h"
#include <string.h>

// 量化图算子: 由 nnc_net_run 调度, 与 FP32 路径共用同一算子表执行器
// 前置 (Pillarize/VFE/Attention/Scatter) 保持 FP32; 首个 Q 边之后全部 UINT8

// 逐元素量化: f32 → u8; 非有限值整层拒绝 (不默认为 0)
// 包内显式别名时输入输出同址: 先整块读入本核 tile, 再写对应 u8, 写不覆盖未读输入
u8_t nnc_quantize(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, Nnc_Tensor_t* out)
{
    u32_t n;
    u32_t i;
    u8_t* dst;

    if ((in == NULL) || (out == NULL) || (in->data == NULL) || (out->data == NULL) ||
        (in->dtype != NNC_DTYPE_F32) || (out->dtype != NNC_DTYPE_U8))
    {
        return FALSE;
    }
    n = in->c * in->h * in->w;
    // cap 为逻辑元素容量 (u8/f32 一致), 与包内 tensor2 的 c*h*w 同口径
    if ((n != out->c * out->h * out->w) || ((u64_t)n > in->cap) ||
        ((u64_t)n > out->cap))
    {
        return FALSE;
    }
    dst = (u8_t*)out->data;
    if ((const void*)in->data == (const void*)out->data)
    {
        u32_t block;
        u32_t off;

        if ((ctx == NULL) || (ctx->ws.tile == NULL) || (ctx->ws.capacity < 4u))
        {
            return FALSE;
        }
        block = (u32_t)(ctx->ws.capacity / 4u);
        for (off = 0u; off < n; off += block)
        {
            u32_t k = ((n - off) < block) ? (n - off) : block;

            memcpy(ctx->ws.tile, &in->data[off], (size_t)k * 4u);
            for (i = 0u; i < k; i++)
            {
                if (!nnc_quantize_f32(((const f32_t*)ctx->ws.tile)[i], out->scale,
                                      (s32_t)out->zeroPoint, dst + off + i))
                {
                    return FALSE;
                }
            }
        }
        return TRUE;
    }
    for (i = 0u; i < n; i++)
    {
        if (!nnc_quantize_f32(in->data[i], out->scale, (s32_t)out->zeroPoint, dst + i))
        {
            return FALSE;
        }
    }
    return TRUE;
}

// 逐元素反量化: u8 → f32, 读输入自带的 Q 参数
u8_t nnc_dequantize(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, Nnc_Tensor_t* out)
{
    u32_t n;
    u32_t i;

    (void)ctx;
    if ((in == NULL) || (out == NULL) || (in->data == NULL) || (out->data == NULL) ||
        (in->dtype != NNC_DTYPE_U8) || (out->dtype != NNC_DTYPE_F32))
    {
        return FALSE;
    }
    n = in->c * in->h * in->w;
    if ((n != out->c * out->h * out->w) || ((u64_t)n > in->cap) ||
        ((u64_t)n > out->cap))
    {
        return FALSE;
    }
    for (i = 0u; i < n; i++)
    {
        if (!nnc_dequantize_u8(((const u8_t*)in->data)[i], in->scale, (s32_t)in->zeroPoint,
                               &out->data[i]))
        {
            return FALSE;
        }
    }
    return TRUE;
}

// 量化 Concat: 各输入按离线定点参数对齐到输出 scale 后按通道拼接
// 同 Q 参数走字节拷贝; 不同则每个元素只做一次 RNE requant, 不各自先舍入再合并
// mult/shift 由转换器离线写入包, 板端不重算比例 (两侧同源以保证逐位)
u8_t nnc_concat_quant(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* const* in, u32_t num, Nnc_Tensor_t* out,
                      const s32_t* mult, const u32_t* shift)
{
    u32_t total = 0u;
    u32_t plane;
    u32_t off = 0u;
    u32_t n;
    u32_t i;

    (void)ctx;
    if ((in == NULL) || (out == NULL) || (out->data == NULL) || (mult == NULL) ||
        (shift == NULL) || (num == 0u) || (num > NNC_NUM_BUF) || (out->dtype != NNC_DTYPE_U8))
    {
        return FALSE;
    }
    if ((in[0] == NULL) || (in[0]->data == NULL))
    {
        return FALSE;
    }
    for (n = 0u; n < num; n++)
    {
        if ((in[n] == NULL) || (in[n]->data == NULL) || (in[n]->dtype != NNC_DTYPE_U8) ||
            (mult[n] < 1) || (shift[n] > 62u))
        {
            return FALSE;
        }
        if ((in[n]->h != in[0]->h) || (in[n]->w != in[0]->w))
        {
            return FALSE;
        }
        total += in[n]->c;
    }
    if ((out->c != total) || (out->h != in[0]->h) || (out->w != in[0]->w))
    {
        return FALSE;
    }
    plane = out->h * out->w;
    for (n = 0u; n < num; n++)
    {
        const u8_t* src = (const u8_t*)in[n]->data;
        u8_t* dst = (u8_t*)out->data + (size_t)off * plane;
        u32_t count = in[n]->c * plane;
        u8_t same = (u8_t)((in[n]->scale == out->scale) &&
                           (in[n]->zeroPoint == out->zeroPoint));

        // 就地复用: 声明别名时 dst 与该输入块同址, 逐元素先读后写即安全;
        // 一般重叠按 memmove 方向处理 (dst 在前正向, dst 在后反向)
        if ((dst == src) && (same != 0u))
        {
            /* 同参数字节原样, 同址即无需动作 */
        }
        else if (same != 0u)
        {
            memmove(dst, src, (size_t)count);
        }
        else if (dst <= src)
        {
            for (i = 0u; i < count; i++)
            {
                u8_t q;
                s32_t centered = (s32_t)src[i] - (s32_t)in[n]->zeroPoint;

                if (!nnc_requantize_s32(centered, mult[n], shift[n], (s32_t)out->zeroPoint, 0u, &q))
                {
                    return FALSE;
                }
                dst[i] = q;
            }
        }
        else
        {
            for (i = count; i > 0u; i--)
            {
                u8_t q;
                s32_t centered = (s32_t)src[i - 1u] - (s32_t)in[n]->zeroPoint;

                if (!nnc_requantize_s32(centered, mult[n], shift[n], (s32_t)out->zeroPoint, 0u, &q))
                {
                    return FALSE;
                }
                dst[i - 1u] = q;
            }
        }
        off += in[n]->c;
    }
    return TRUE;
}
