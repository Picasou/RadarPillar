#include "nnc_com.h"

// attention_neon: 线性层改微内核 (QKV 整批), scores/AV 向量化, softmax/LN 保持 ref

#if defined(__aarch64__)
#include <arm_neon.h>
#include <math.h>

/*____________________ interface ______________________*/
u8_t nnc_attention_neon(Nnc_Ctx_t* ctx, f32_t* feat, u32_t m, const Nnc_AttnParam_t* p)
{
    u32_t D;
    u32_t F;
    f32_t* qkvT;
    f32_t* outT;
    f32_t* ff1T;
    f32_t* ff2T;
    f32_t* qkv;
    f32_t* kt;
    f32_t* vp;
    f32_t* row;
    f32_t* aout;
    u32_t i;
    u32_t j;
    u32_t c;

    if ((ctx == NULL) || (feat == NULL) || (p == NULL))
    {
        return FALSE;
    }
    D = p->d;
    F = p->f;
    if ((D == 0u) || (D > NNC_ATTN_D) || (F == 0u) || (F > NNC_ATTN_F))
    {
        return FALSE;
    }
    if (m > NNC_ATTN_MAX_M)
    {
        return FALSE;
    }
    if (m == 0u)
    {
        return TRUE;
    }
    qkvT = ctx->attnWt;
    outT = qkvT + (3u * D * D);
    ff1T = outT + (D * D);
    ff2T = ff1T + (D * F);
    qkv = ctx->attnQkv;
    kt = ctx->attnKt;
    vp = ctx->attnVp;
    row = ctx->attnRow;
    aout = ctx->im2col;  // 借用: m×D 注意力向量, 之后作 x1

    // 线性层权重转 k 主序 (out,in) -> (in,out), 每帧一次
    for (i = 0u; i < (3u * D); i++)
    {
        for (c = 0u; c < D; c++)
        {
            qkvT[c * (3u * D) + i] = p->wqkv[i * D + c];
        }
    }
    for (i = 0u; i < D; i++)
    {
        for (c = 0u; c < D; c++)
        {
            outT[c * D + i] = p->wout[i * D + c];
        }
    }
    for (i = 0u; i < F; i++)
    {
        for (c = 0u; c < D; c++)
        {
            ff1T[c * F + i] = p->wff1[i * D + c];
        }
    }
    for (i = 0u; i < D; i++)
    {
        for (c = 0u; c < F; c++)
        {
            ff2T[c * D + i] = p->wff2[i * F + c];
        }
    }

    // QKV 整批: qkv (m,3D) = feat (m,D) @ qkvT (D,3D) + bqkv
    nnc_gemm_neon_s(feat, qkvT, qkv, m, 3u * D, D, 3u * D);
    for (i = 0u; i < m; i++)
    {
        for (c = 0u; c < (3u * D); c++)
        {
            qkv[i * 3u * D + c] += p->bqkv[c];
        }
    }
    // K^T (scale 折入) + V pack
    for (j = 0u; j < m; j++)
    {
        for (c = 0u; c < D; c++)
        {
            kt[c * m + j] = qkv[j * 3u * D + D + c] * NNC_ATTN_SCALE;
            vp[j * D + c] = qkv[j * 3u * D + 2u * D + c];
        }
    }

    // 行流式: scores -> softmax -> AV, 不物化 M×M
    for (i = 0u; i < m; i++)
    {
        const f32_t* qrow = &qkv[i * 3u * D];
        f32_t attn[NNC_ATTN_D] NNC_ALIGNED;
        f32_t mx;
        double sum;
        f32_t inv;

        for (j = 0u; j < m; j++)
        {
            row[j] = 0.f;
        }
        for (c = 0u; c < D; c++)
        {
            f32_t qc = qrow[c];
            const f32_t* krow = &kt[c * m];
            u32_t jb = 0u;

            for (; (jb + 8u) <= m; jb += 8u)
            {
                float32x4x2_t kk = vld1q_f32_x2(krow + jb);
                float32x4x2_t rr = vld1q_f32_x2(row + jb);
                float32x4x2_t nn;

                nn.val[0] = vfmaq_n_f32(rr.val[0], kk.val[0], qc);
                nn.val[1] = vfmaq_n_f32(rr.val[1], kk.val[1], qc);
                vst1q_f32_x2(row + jb, nn);
            }
            for (; jb < m; jb++)
            {
                row[jb] += krow[jb] * qc;
            }
        }
        mx = row[0];
        for (j = 1u; j < m; j++)
        {
            if (row[j] > mx)
            {
                mx = row[j];
            }
        }
        // softmax 与 ref 同口径: expf + double 求和 + f32 倒数
        sum = 0.;
        for (j = 0u; j < m; j++)
        {
            f32_t e = expf(row[j] - mx);

            row[j] = e;
            sum += (double)e;
        }
        inv = (f32_t)(1.0 / sum);
        for (j = 0u; j < m; j++)
        {
            row[j] *= inv;
        }

        if (D == NNC_ATTN_D)
        {
            float32x4_t a0 = vdupq_n_f32(0.f);
            float32x4_t a1 = vdupq_n_f32(0.f);
            float32x4_t a2 = vdupq_n_f32(0.f);
            float32x4_t a3 = vdupq_n_f32(0.f);
            float32x4_t a4 = vdupq_n_f32(0.f);
            float32x4_t a5 = vdupq_n_f32(0.f);
            float32x4_t a6 = vdupq_n_f32(0.f);
            float32x4_t a7 = vdupq_n_f32(0.f);

            for (j = 0u; j < m; j++)
            {
                f32_t pv = row[j];
                const f32_t* vrow = &vp[j * D];
                float32x4x2_t v0 = vld1q_f32_x2(vrow);
                float32x4x2_t v1 = vld1q_f32_x2(vrow + 8);
                float32x4x2_t v2 = vld1q_f32_x2(vrow + 16);
                float32x4x2_t v3 = vld1q_f32_x2(vrow + 24);

                a0 = vfmaq_n_f32(a0, v0.val[0], pv);
                a1 = vfmaq_n_f32(a1, v0.val[1], pv);
                a2 = vfmaq_n_f32(a2, v1.val[0], pv);
                a3 = vfmaq_n_f32(a3, v1.val[1], pv);
                a4 = vfmaq_n_f32(a4, v2.val[0], pv);
                a5 = vfmaq_n_f32(a5, v2.val[1], pv);
                a6 = vfmaq_n_f32(a6, v3.val[0], pv);
                a7 = vfmaq_n_f32(a7, v3.val[1], pv);
            }
            {
                float32x4x2_t o0;
                float32x4x2_t o1;
                float32x4x2_t o2;
                float32x4x2_t o3;

                o0.val[0] = a0;
                o0.val[1] = a1;
                o1.val[0] = a2;
                o1.val[1] = a3;
                o2.val[0] = a4;
                o2.val[1] = a5;
                o3.val[0] = a6;
                o3.val[1] = a7;
                vst1q_f32_x2(&attn[0], o0);
                vst1q_f32_x2(&attn[8], o1);
                vst1q_f32_x2(&attn[16], o2);
                vst1q_f32_x2(&attn[24], o3);
            }
        }
        else
        {
            for (c = 0u; c < D; c++)
            {
                attn[c] = 0.f;
            }
            for (j = 0u; j < m; j++)
            {
                f32_t pv = row[j];
                const f32_t* vrow = &vp[j * D];
                u32_t cb = 0u;

                for (; (cb + 4u) <= D; cb += 4u)
                {
                    float32x4_t vv = vld1q_f32(vrow + cb);
                    float32x4_t aa = vld1q_f32(attn + cb);

                    aa = vfmaq_n_f32(aa, vv, pv);
                    vst1q_f32(attn + cb, aa);
                }
                for (; cb < D; cb++)
                {
                    attn[cb] += vrow[cb] * pv;
                }
            }
        }
        for (c = 0u; c < D; c++)
        {
            aout[i * D + c] = attn[c];
        }
    }

    // out_proj 整批 -> qkv 前 m×D
    nnc_gemm_neon_s(aout, outT, qkv, m, D, D, D);
    // 残差 + LN1 -> aout 作 x1
    for (i = 0u; i < m; i++)
    {
        f32_t t[NNC_ATTN_D] NNC_ALIGNED;

        for (c = 0u; c < D; c++)
        {
            t[c] = feat[i * D + c] + (qkv[i * D + c] + p->bout[c]);
        }
        nnc_layer_norm(t, &aout[i * D], D, p->lnEps, p->ln1W, p->ln1B);
    }
    // FFN 整批: h (m,F) = x1 @ ff1T + bff1, GELU 原地
    nnc_gemm_neon_s(aout, ff1T, qkv, m, F, D, F);
    for (i = 0u; i < m; i++)
    {
        for (c = 0u; c < F; c++)
        {
            qkv[i * F + c] = nnc_gelu(qkv[i * F + c] + p->bff1[c]);
        }
    }
    // y2 (m,D) = h @ ff2T + bff2, 写 kt 区 (scores 已用完)
    nnc_gemm_neon_s(qkv, ff2T, kt, m, D, F, D);
    for (i = 0u; i < m; i++)
    {
        f32_t t[NNC_ATTN_D] NNC_ALIGNED;

        for (c = 0u; c < D; c++)
        {
            t[c] = aout[i * D + c] + (kt[i * D + c] + p->bff2[c]);
        }
        nnc_layer_norm(t, &feat[i * D], D, p->lnEps, p->ln2W, p->ln2B);
    }
    return TRUE;
}

#else
typedef int nnc_neon_unit_t;
#endif
