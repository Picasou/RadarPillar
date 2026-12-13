#include "nnc_com.h"
#include <float.h>

// vfe_neon: 权重整帧转置一次, 每柱 [n x 12] @ [12 x 32] 走微内核, vmaxq 归约

#if defined(__aarch64__)
#include <arm_neon.h>

/*____________________ interface ______________________*/
u8_t nnc_vfe_neon(Nnc_Workspace_t* ws, const f32_t* pts, const Nnc_Pillar_t* pillars, u32_t num,
                  const Nnc_VfeParam_t* p, const Nnc_Geo_t* geo, f32_t* out)
{
    u32_t C;
    u32_t IN;
    u32_t T;
    u32_t m;

    if ((ws == NULL) || (pts == NULL) || (pillars == NULL) || (p == NULL) || (geo == NULL) ||
        (out == NULL) || !nnc_geo_valid(geo))
    {
        return FALSE;
    }
    C = p->cout;
    IN = p->cin;
    T = geo->maxPts;
    if ((C == 0u) || (C > NNC_VFE_OUT) || (IN != NNC_VFE_IN))
    {
        return FALSE;
    }
    // (cout,cin) -> (cin,cout), 每帧一次
    {
        u32_t o;
        u32_t k;

        for (o = 0u; o < C; o++)
        {
            const f32_t* wrow = &p->w[o * IN];

            for (k = 0u; k < IN; k++)
            {
                ws->vfeWt[k * C + o] = wrow[k];
            }
        }
    }

    for (m = 0u; m < num; m++)
    {
        const Nnc_Pillar_t* pl = &pillars[m];
        u32_t n = (u32_t)pl->n;
        f32_t mx = 0.f;
        f32_t my = 0.f;
        f32_t mz = 0.f;
        f32_t cx;
        f32_t cy;
        f32_t cz;
        f32_t* dst = &out[m * C];
        u32_t i;
        u32_t c;

        if (n > T)
        {
            n = T;
        }
        if (n > 0u)
        {
            for (i = 0u; i < n; i++)
            {
                const f32_t* p6 = &pts[(u32_t)pl->idx[i] * 6u];

                mx += p6[0];
                my += p6[1];
                mz += p6[2];
            }
            mx /= (f32_t)n;
            my /= (f32_t)n;
            mz /= (f32_t)n;
        }
        cx = (f32_t)pl->x * geo->voxel[0] + geo->centerOff[0];
        cy = (f32_t)pl->y * geo->voxel[1] + geo->centerOff[1];
        cz = geo->centerOff[2];

        // 只构造 n 个实点行; pad 行线性层输出恒 0, 由 max 初值等价覆盖
        for (i = 0u; i < n; i++)
        {
            const f32_t* p6 = &pts[(u32_t)pl->idx[i] * 6u];
            f32_t* feat = &ws->vfeFeat[i * IN];

            feat[0] = p6[0];
            feat[1] = p6[1];
            feat[2] = p6[2];
            feat[3] = p6[3];
            feat[4] = p6[4];
            feat[5] = p6[5];
            feat[6] = p6[0] - mx;
            feat[7] = p6[1] - my;
            feat[8] = p6[2] - mz;
            feat[9] = p6[0] - cx;
            feat[10] = p6[1] - cy;
            feat[11] = p6[2] - cz;
        }
        if (n > 0u)
        {
            nnc_gemm_neon_s(ws->vfeFeat, ws->vfeWt, ws->vfeOut, n, C, IN, C);
        }

        if ((C == NNC_VFE_OUT) && ((NNC_VFE_OUT % 8u) == 0u))
        {
            f32_t init = (n < T) ? 0.f : -FLT_MAX;
            u32_t c0;

            for (c0 = 0u; c0 < C; c0 += 8u)
            {
                float32x4x2_t vm;

                vm.val[0] = vdupq_n_f32(init);
                vm.val[1] = vdupq_n_f32(init);
                for (i = 0u; i < n; i++)
                {
                    float32x4x2_t v = vld1q_f32_x2(&ws->vfeOut[i * C + c0]);

                    vm.val[0] = vmaxq_f32(vm.val[0], v.val[0]);
                    vm.val[1] = vmaxq_f32(vm.val[1], v.val[1]);
                }
                {
                    float32x4x2_t bv = vld1q_f32_x2(&p->b[c0]);
                    float32x4_t zero = vdupq_n_f32(0.f);
                    float32x4x2_t res;

                    res.val[0] = vmaxq_f32(vaddq_f32(vm.val[0], bv.val[0]), zero);
                    res.val[1] = vmaxq_f32(vaddq_f32(vm.val[1], bv.val[1]), zero);
                    vst1q_f32_x2(&dst[c0], res);
                }
            }
        }
        else
        {
            f32_t init = (n < T) ? 0.f : -FLT_MAX;

            for (c = 0u; c < C; c++)
            {
                f32_t v = init;

                for (i = 0u; i < n; i++)
                {
                    f32_t vv = ws->vfeOut[i * C + c];

                    if (vv > v)
                    {
                        v = vv;
                    }
                }
                v += p->b[c];
                dst[c] = (v > 0.f) ? v : 0.f;
            }
        }
    }
    return TRUE;
}

#else
typedef int nnc_neon_unit_t;
#endif
