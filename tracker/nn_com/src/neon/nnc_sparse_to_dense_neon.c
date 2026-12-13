#include "nnc_com.h"
#include <string.h>

// sparse_to_dense_neon: 稀疏 (num,C) → 稠密 (C,H,W), 先清零再逐行写
//   通道维 8 宽向量装载、按 plane 步长逐通道落位; 活跃格稀疏, 收益以省装载指令为主

#if defined(__aarch64__)
#include <arm_neon.h>

/*____________________ interface ______________________*/
u8_t nnc_sparse_to_dense_neon(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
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
        c = 0u;
        for (; (c + 8u) <= out->c; c += 8u)
        {
            float32x4x2_t v = vld1q_f32_x2(src + c);

            vst1q_lane_f32(out->data + (c + 0u) * plane + base, v.val[0], 0);
            vst1q_lane_f32(out->data + (c + 1u) * plane + base, v.val[0], 1);
            vst1q_lane_f32(out->data + (c + 2u) * plane + base, v.val[0], 2);
            vst1q_lane_f32(out->data + (c + 3u) * plane + base, v.val[0], 3);
            vst1q_lane_f32(out->data + (c + 4u) * plane + base, v.val[1], 0);
            vst1q_lane_f32(out->data + (c + 5u) * plane + base, v.val[1], 1);
            vst1q_lane_f32(out->data + (c + 6u) * plane + base, v.val[1], 2);
            vst1q_lane_f32(out->data + (c + 7u) * plane + base, v.val[1], 3);
        }
        for (; c < out->c; c++)
        {
            out->data[c * plane + base] = src[c];
        }
    }
    return TRUE;
}

#else
typedef int nnc_neon_unit_t;  // x86 下本文件为空单元
#endif
