#include "nnc_com.h"
#include <float.h>
#include <string.h>

// vfe: 12 维特征 → 折叠 Linear → ReLU → max(含 pad 行)

/*____________________ interface ______________________*/
u8_t nnc_vfe_ref(Nnc_Workspace_t* ws, const f32_t* pts, const Nnc_Pillar_t* pillars, u32_t num,
                 const Nnc_VfeParam_t* p, const Nnc_Geo_t* geo, f32_t* out)
{
    u32_t C;
    u32_t IN;
    u32_t T;
    u32_t m;

    (void)ws;
    if ((pts == NULL) || (pillars == NULL) || (p == NULL) || (geo == NULL) || (out == NULL) ||
        !nnc_geo_valid(geo))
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

    for (m = 0u; m < num; m++)
    {
        const Nnc_Pillar_t* pl = &pillars[m];
        u32_t n = (u32_t)pl->n;
        f32_t vmax[NNC_VFE_OUT];
        f32_t feat[NNC_VFE_IN];
        f32_t mx = 0.f;
        f32_t my = 0.f;
        f32_t mz = 0.f;
        f32_t cx;
        f32_t cy;
        f32_t cz;
        f32_t* dst = &out[m * C];
        u32_t i;
        u32_t c;
        u32_t kk;

        if (n > T)
        {
            n = T;
        }
        if (n > 0u)
        {
            // 均值仅对保留点, 升序累加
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

        // pad 行先乘零再进 Linear, 其原值恒 0: n<T 时 max 初值取 0, n==T 时取 -FLT_MAX
        for (c = 0u; c < C; c++)
        {
            vmax[c] = (n < T) ? 0.f : -FLT_MAX;
        }
        for (i = 0u; i < n; i++)
        {
            const f32_t* p6 = &pts[(u32_t)pl->idx[i] * 6u];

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
            for (c = 0u; c < C; c++)
            {
                const f32_t* wrow = &p->w[c * IN];
                f32_t acc = 0.f;

                for (kk = 0u; kk < IN; kk++)  // k 升序累加
                {
                    acc += wrow[kk] * feat[kk];
                }
                if (acc > vmax[c])
                {
                    vmax[c] = acc;
                }
            }
        }
        for (c = 0u; c < C; c++)
        {
            f32_t y = vmax[c] + p->b[c];

            dst[c] = (y > 0.f) ? y : 0.f;
        }
    }
    return TRUE;
}

u8_t nnc_vfe(Nnc_Workspace_t* ws, const f32_t* pts, const Nnc_Pillar_t* pillars, u32_t num,
             const Nnc_VfeParam_t* p, const Nnc_Geo_t* geo, f32_t* out)
{
#if defined(NNC_USE_NEON)
    return nnc_vfe_neon(ws, pts, pillars, num, p, geo, out);
#else
    return nnc_vfe_ref(ws, pts, pillars, num, p, geo, out);
#endif
}
