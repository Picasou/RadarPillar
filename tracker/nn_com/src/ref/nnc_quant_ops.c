#include "nnc_com.h"
#include "nnc_quant.h"
#include <string.h>

// 量化图算子: 由 nnc_net_run 调度, 与 FP32 路径共用同一算子表执行器
// 前置 (Pillarize/VFE/Attention/Scatter) 保持 FP32; 首个 Q 边之后为量化档 {u8,s8,u16,s16}

// 逐元素量化: f32 → 量化档 (u8 档与旧 nnc_quantize_f32 逐位一致); 非有限值整层拒绝 (不默认为 0)
// 包内显式别名时输入输出同址: 先整块读入本核 tile, 再写对应量化值, 写不覆盖未读输入
u8_t nnc_quantize(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, Nnc_Tensor_t* out)
{
    u32_t n;
    u32_t i;
    u32_t dtype;
    u32_t elem;
    u8_t* dst;

    if ((in == NULL) || (out == NULL) || (in->data == NULL) || (out->data == NULL) ||
        (in->dtype != NNC_DTYPE_F32) || !nnc_dtype_is_quant(out->dtype))
    {
        return FALSE;
    }
    dtype = nnc_tensor_qtype(out->dtype);
    elem = nnc_qdtype_bytes(dtype);
    n = in->c * in->h * in->w;
    // cap 为逻辑元素容量 (u8/f32/16 位一致), 与包内 tensor 的 c*h*w 同口径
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
                if (!nnc_quantize_q(((const f32_t*)ctx->ws.tile)[i], out->scale,
                                    out->zeroPoint, dtype, dst + (size_t)(off + i) * elem))
                {
                    return FALSE;
                }
            }
        }
        return TRUE;
    }
    for (i = 0u; i < n; i++)
    {
        if (!nnc_quantize_q(in->data[i], out->scale, out->zeroPoint, dtype,
                            dst + (size_t)i * elem))
        {
            return FALSE;
        }
    }
    return TRUE;
}

// 逐元素反量化: 量化档 → f32, 读输入自带的 Q 参数 (u8 档与旧实现逐位一致)
u8_t nnc_dequantize(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, Nnc_Tensor_t* out)
{
    u32_t n;
    u32_t i;
    u32_t dtype;
    u32_t elem;

    (void)ctx;
    if ((in == NULL) || (out == NULL) || (in->data == NULL) || (out->data == NULL) ||
        !nnc_dtype_is_quant(in->dtype) || (out->dtype != NNC_DTYPE_F32))
    {
        return FALSE;
    }
    dtype = nnc_tensor_qtype(in->dtype);
    elem = nnc_qdtype_bytes(dtype);
    n = in->c * in->h * in->w;
    if ((n != out->c * out->h * out->w) || ((u64_t)n > in->cap) ||
        ((u64_t)n > out->cap))
    {
        return FALSE;
    }
    for (i = 0u; i < n; i++)
    {
        if (!nnc_dequantize_q((const u8_t*)in->data + (size_t)i * elem, in->scale,
                              in->zeroPoint, dtype, &out->data[i]))
        {
            return FALSE;
        }
    }
    return TRUE;
}

// 整型 sparse_to_dense: 稀疏 (num,C) 量化 → 稠密 (C,H,W) 同档, 空格写输出 zp
// 语义与 f32 版逐位对应: 先全画布填 zp 再按坐标写值; dtype 保持不转换
u8_t nnc_sparse_to_dense_quant(Nnc_Ctx_t* ctx, const void* in, const u16_t* coords, u32_t num,
                               Nnc_Tensor_t* out)
{
    u32_t plane;
    u32_t i;
    u32_t elem;
    u32_t qtype;

    (void)ctx;
    if ((in == NULL) || (coords == NULL) || (out == NULL) || (out->data == NULL))
    {
        return FALSE;
    }
    if (!nnc_dtype_is_quant(out->dtype))
    {
        return FALSE;
    }
    qtype = nnc_tensor_qtype(out->dtype);
    if ((out->zeroPoint < nnc_qdtype_min(qtype)) || (out->zeroPoint > nnc_qdtype_max(qtype)))
    {
        return FALSE;
    }
    if ((out->c == 0u) || (out->h == 0u) || (out->w == 0u))
    {
        return FALSE;
    }
    plane = out->h * out->w;
    elem = nnc_qdtype_bytes(qtype);
    // 全画布填 zp (空格 = 输出零点, 与 Scatter_U8 空格语义一致)
    {
        u8_t* dst = (u8_t*)out->data;
        size_t n = (size_t)out->c * plane;
        size_t k;

        for (k = 0u; k < n; k++)
        {
            nnc_qstore(dst + k * elem, qtype, out->zeroPoint);
        }
    }
    for (i = 0u; i < num; i++)
    {
        u32_t x = (u32_t)coords[i * 2u];
        u32_t y = (u32_t)coords[i * 2u + 1u];
        u32_t base;
        u32_t c;

        if ((x >= out->w) || (y >= out->h))
        {
            return FALSE;
        }
        base = y * out->w + x;
        for (c = 0u; c < out->c; c++)
        {
            size_t off = ((size_t)c * plane + base) * elem;
            size_t src = ((size_t)i * out->c + c) * elem;

            memcpy((u8_t*)out->data + off, (const u8_t*)in + src, elem);
        }
    }
    return TRUE;
}

// 整型 sparse_from_dense: 稠密 (C,H,W) 量化 → 稀疏 (num,C) 同档, 按坐标表收行
u8_t nnc_sparse_from_dense_quant(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, const u16_t* coords,
                                 u32_t num, void* out)
{
    u32_t plane;
    u32_t i;
    u32_t elem;
    u32_t qtype;

    (void)ctx;
    if ((in == NULL) || (in->data == NULL) || (coords == NULL) || (out == NULL))
    {
        return FALSE;
    }
    if (!nnc_dtype_is_quant(in->dtype))
    {
        return FALSE;
    }
    qtype = nnc_tensor_qtype(in->dtype);
    elem = nnc_qdtype_bytes(qtype);
    if ((in->c == 0u) || (in->h == 0u) || (in->w == 0u))
    {
        return FALSE;
    }
    plane = in->h * in->w;
    for (i = 0u; i < num; i++)
    {
        u32_t x = (u32_t)coords[i * 2u];
        u32_t y = (u32_t)coords[i * 2u + 1u];
        u32_t base;
        u32_t c;

        if ((x >= in->w) || (y >= in->h))
        {
            return FALSE;
        }
        base = y * in->w + x;
        for (c = 0u; c < in->c; c++)
        {
            size_t src = ((size_t)c * plane + base) * elem;
            size_t dst = ((size_t)i * in->c + c) * elem;

            memcpy((u8_t*)out + dst, (const u8_t*)in->data + src, elem);
        }
    }
    return TRUE;
}

// 量化 Concat: 各输入按离线定点参数对齐到输出 scale 后按通道拼接
// 同 Q 参数走原值拷贝; 不同则每个元素只做一次 RNE requant, 不各自先舍入再合并
// mult/shift 由转换器离线写入包, 板端不重算比例 (两侧同源以保证逐位)
u8_t nnc_concat_quant(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* const* in, u32_t num, Nnc_Tensor_t* out,
                      const s32_t* mult, const u32_t* shift)
{
    u32_t total = 0u;
    u32_t plane;
    u32_t off = 0u;
    u32_t n;
    u32_t i;
    u32_t qtype;
    u32_t elem;

    (void)ctx;
    if ((in == NULL) || (out == NULL) || (out->data == NULL) || (mult == NULL) ||
        (shift == NULL) || (num == 0u) || (num > NNC_NUM_BUF) || !nnc_dtype_is_quant(out->dtype))
    {
        return FALSE;
    }
    if ((in[0] == NULL) || (in[0]->data == NULL))
    {
        return FALSE;
    }
    qtype = nnc_tensor_qtype(out->dtype);
    elem = nnc_qdtype_bytes(qtype);
    for (n = 0u; n < num; n++)
    {
        if ((in[n] == NULL) || (in[n]->data == NULL) || (in[n]->dtype != out->dtype) ||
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
        u8_t* dst = (u8_t*)out->data + (size_t)off * plane * elem;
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
            memmove(dst, src, (size_t)count * elem);
        }
        else if (dst <= src)
        {
            for (i = 0u; i < count; i++)
            {
                s32_t centered = nnc_qload(src + (size_t)i * elem, qtype) - in[n]->zeroPoint;

                if (!nnc_requantize_q(centered, mult[n], shift[n], out->zeroPoint, 0u, qtype,
                                      dst + (size_t)i * elem))
                {
                    return FALSE;
                }
            }
        }
        else
        {
            for (i = count; i > 0u; i--)
            {
                s32_t centered =
                    nnc_qload(src + (size_t)(i - 1u) * elem, qtype) - in[n]->zeroPoint;

                if (!nnc_requantize_q(centered, mult[n], shift[n], out->zeroPoint, 0u, qtype,
                                      dst + (size_t)(i - 1u) * elem))
                {
                    return FALSE;
                }
            }
        }
        off += in[n]->c;
    }
    return TRUE;
}
