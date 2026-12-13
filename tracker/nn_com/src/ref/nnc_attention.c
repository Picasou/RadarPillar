#include "nnc_com.h"
#include <math.h>
#include <string.h>

// attention: QKV → softmax·V → out_proj → 残差+LN → FFN → 残差+LN, 原地

/*____________________ function _____________________*/
void nnc_linear_row(const f32_t* x, f32_t* y, const f32_t* w, const f32_t* b, u32_t in, u32_t out)
{
    u32_t o;
    u32_t k;

    for (o = 0u; o < out; o++)
    {
        const f32_t* wrow = &w[o * in];
        f32_t acc = 0.f;

        for (k = 0u; k < in; k++)  // k 升序累加
        {
            acc += wrow[k] * x[k];
        }
        y[o] = acc + b[o];
    }
}

void nnc_layer_norm(const f32_t* x, f32_t* out, u32_t d, f32_t eps, const f32_t* w, const f32_t* b)
{
    double mean = 0.;
    double var = 0.;
    f32_t inv;
    u32_t i;

    for (i = 0u; i < d; i++)
    {
        mean += (double)x[i];
    }
    mean /= (double)d;
    for (i = 0u; i < d; i++)
    {
        double dd = (double)x[i] - mean;

        var += dd * dd;
    }
    var /= (double)d;  // 有偏估计 /d
    inv = 1.f / sqrtf((f32_t)var + eps);
    for (i = 0u; i < d; i++)
    {
        out[i] = (f32_t)(((double)x[i] - mean) * (double)inv * (double)w[i] + (double)b[i]);
    }
}

f32_t nnc_gelu(f32_t x)
{
    // 精确 erf 版, 对应 nn.GELU(approximate='none')
    return 0.5f * x * (1.f + erff(x * NNC_GELU_C));
}

/*____________________ interface ______________________*/
u8_t nnc_attention_ref(Nnc_Workspace_t* ws, f32_t* feat, u32_t m, const Nnc_AttnParam_t* p)
{
#define NNC_KTILE (64u)
    u32_t D;
    u32_t F;
    f32_t* qkv;
    f32_t* kt;
    f32_t* vp;
    f32_t* row;
    u32_t i;
    u32_t j;
    u32_t c;
    u32_t jt;
    u32_t je;

    if ((ws == NULL) || (feat == NULL) || (p == NULL))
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
    qkv = ws->attnQkv;
    kt = ws->attnKt;
    vp = ws->attnVp;
    row = ws->attnRow;

    // qkv 投影
    for (i = 0u; i < m; i++)
    {
        nnc_linear_row(&feat[i * D], &qkv[i * 3u * D], p->wqkv, p->bqkv, D, 3u * D);
    }
    // K^T(scale 折入) + V pack
    for (j = 0u; j < m; j++)
    {
        for (c = 0u; c < D; c++)
        {
            kt[c * m + j] = qkv[j * 3u * D + D + c] * NNC_ATTN_SCALE;
            vp[j * D + c] = qkv[j * 3u * D + 2u * D + c];
        }
    }

    // 行流式 softmax + AV, 不物化 M×M scores
    for (i = 0u; i < m; i++)
    {
        const f32_t* qrow = &qkv[i * 3u * D];
        f32_t attn[NNC_ATTN_D];
        f32_t x1[NNC_ATTN_D];
        f32_t tmp[NNC_ATTN_D];
        f32_t t[NNC_ATTN_D];
        f32_t h[NNC_ATTN_F];
        f32_t g[NNC_ATTN_F];
        f32_t mx;
        double sum;
        f32_t inv;

        for (j = 0u; j < m; j++)
        {
            row[j] = 0.f;
        }
        for (jt = 0u; jt < m; jt += NNC_KTILE)
        {
            je = ((jt + NNC_KTILE) < m) ? (jt + NNC_KTILE) : m;
            for (c = 0u; c < D; c++)
            {
                f32_t qc = qrow[c];
                const f32_t* krow = &kt[c * m];

                for (j = jt; j < je; j++)
                {
                    row[j] += krow[j] * qc;
                }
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

        for (c = 0u; c < D; c++)
        {
            attn[c] = 0.f;
        }
        for (jt = 0u; jt < m; jt += NNC_KTILE)
        {
            je = ((jt + NNC_KTILE) < m) ? (jt + NNC_KTILE) : m;
            for (j = jt; j < je; j++)
            {
                f32_t pv = row[j];
                const f32_t* vrow = &vp[j * D];

                for (c = 0u; c < D; c++)
                {
                    attn[c] += vrow[c] * pv;
                }
            }
        }

        nnc_linear_row(attn, tmp, p->wout, p->bout, D, D);
        for (c = 0u; c < D; c++)
        {
            t[c] = feat[i * D + c] + tmp[c];
        }
        nnc_layer_norm(t, x1, D, p->lnEps, p->ln1W, p->ln1B);

        nnc_linear_row(x1, h, p->wff1, p->bff1, D, F);
        for (c = 0u; c < F; c++)
        {
            g[c] = nnc_gelu(h[c]);
        }
        nnc_linear_row(g, tmp, p->wff2, p->bff2, F, D);
        for (c = 0u; c < D; c++)
        {
            t[c] = x1[c] + tmp[c];
        }
        nnc_layer_norm(t, &feat[i * D], D, p->lnEps, p->ln2W, p->ln2B);
    }
    return TRUE;
#undef NNC_KTILE
}

u8_t nnc_attention(Nnc_Workspace_t* ws, f32_t* feat, u32_t m, const Nnc_AttnParam_t* p)
{
#if defined(NNC_USE_NEON)
    return nnc_attention_neon(ws, feat, m, p);
#else
    return nnc_attention_ref(ws, feat, m, p);
#endif
}
