#include "nnc_com.h"
#include <string.h>

// sparse_to_dense: 稀疏 (num,C) → 稠密 (C,H,W), 先清零再逐行写

/*____________________ interface ______________________*/
u8_t nnc_sparse_to_dense_ref(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                             Nnc_Tensor_t* out)
{
    u32_t plane;
    u32_t i;

    (void)ctx;
    if ((in == NULL) || (coords == NULL) || (out == NULL) || (out->data == NULL))
    {
        return FALSE;
    }
    if ((out->c == 0u) || (out->h == 0u) || (out->w == 0u))
    {
        return FALSE;
    }
    plane = out->h * out->w;
    memset(out->data, 0, sizeof(f32_t) * (size_t)out->c * plane);
    for (i = 0u; i < num; i++)
    {
        u32_t x = (u32_t)coords[i * 2u];
        u32_t y = (u32_t)coords[i * 2u + 1u];
        u32_t base;
        u32_t c;
        const f32_t* src = &in[i * out->c];

        if ((x >= out->w) || (y >= out->h))
        {
            return FALSE;
        }
        base = y * out->w + x;
        for (c = 0u; c < out->c; c++)
        {
            out->data[c * plane + base] = src[c];
        }
    }
    return TRUE;
}
