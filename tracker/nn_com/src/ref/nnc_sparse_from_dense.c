#include "nnc_com.h"

// sparse_from_dense: 稠密 (C,H,W) → 稀疏 (num,C), 活跃集按坐标表继承

/*____________________ interface ______________________*/
u8_t nnc_sparse_from_dense_ref(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, const u16_t* coords,
                               u32_t num, f32_t* out)
{
    u32_t plane;
    u32_t i;

    (void)ctx;
    if ((in == NULL) || (in->data == NULL) || (coords == NULL) || (out == NULL))
    {
        return FALSE;
    }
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
            out[i * in->c + c] = in->data[c * plane + base];
        }
    }
    return TRUE;
}
