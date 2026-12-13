#include "nnc_com.h"

// sparse_from_dense_neon: 稠密 (C,H,W) → 稀疏 (num,C), 活跃集按坐标表继承
//   通道维 8 宽 gather (LD1 单元素装载) 后整行存出; 活跃格稀疏, 收益以省存储指令为主

#if defined(__aarch64__)
#include <arm_neon.h>

/*____________________ interface ______________________*/
u8_t nnc_sparse_from_dense_neon(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, const u16_t* coords,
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
        f32_t* dst = out + i * in->c;

        if ((x >= in->w) || (y >= in->h))
        {
            return FALSE;
        }
        base = y * in->w + x;
        c = 0u;
        for (; (c + 8u) <= in->c; c += 8u)
        {
            float32x4x2_t v;

            v.val[0] = vdupq_n_f32(0.f);
            v.val[1] = vdupq_n_f32(0.f);
            v.val[0] = vld1q_lane_f32(in->data + (c + 0u) * plane + base, v.val[0], 0);
            v.val[0] = vld1q_lane_f32(in->data + (c + 1u) * plane + base, v.val[0], 1);
            v.val[0] = vld1q_lane_f32(in->data + (c + 2u) * plane + base, v.val[0], 2);
            v.val[0] = vld1q_lane_f32(in->data + (c + 3u) * plane + base, v.val[0], 3);
            v.val[1] = vld1q_lane_f32(in->data + (c + 4u) * plane + base, v.val[1], 0);
            v.val[1] = vld1q_lane_f32(in->data + (c + 5u) * plane + base, v.val[1], 1);
            v.val[1] = vld1q_lane_f32(in->data + (c + 6u) * plane + base, v.val[1], 2);
            v.val[1] = vld1q_lane_f32(in->data + (c + 7u) * plane + base, v.val[1], 3);
            vst1q_f32_x2(dst + c, v);
        }
        for (; c < in->c; c++)
        {
            dst[c] = in->data[c * plane + base];
        }
    }
    return TRUE;
}

#else
typedef int nnc_neon_unit_t;  // x86 下本文件为空单元
#endif
