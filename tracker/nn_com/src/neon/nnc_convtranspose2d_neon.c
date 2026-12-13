#include "nnc_com.h"

// convtranspose2d_neon: 每个 (kh,kw) 先 1x1 GEMM 整块, 再按 k×k 块散写

#if defined(__aarch64__)
/*____________________ interface ______________________*/
u8_t nnc_convtranspose2d_neon(Nnc_Workspace_t* ws, const Nnc_Tensor_t* in, Nnc_Tensor_t* out,
                              const Nnc_ConvParam_t* p)
{
    u32_t cin;
    u32_t cout;
    u32_t k;
    u32_t npix;
    u32_t kh;
    u32_t kw;
    f32_t* wt;

    if ((ws == NULL) || (in == NULL) || (out == NULL) || (p == NULL))
    {
        return FALSE;
    }
    if ((in->data == NULL) || (out->data == NULL) || (p->w == NULL) || (p->b == NULL))
    {
        return FALSE;
    }
    cin = p->cin;
    cout = p->cout;
    k = p->k;
    if ((cin == 0u) || (cout == 0u) || (cin != in->c))
    {
        return FALSE;
    }
    if ((k != 2u) && (k != 4u))
    {
        return FALSE;
    }
    if (p->s != k)
    {
        return FALSE;
    }
    if ((out->c != cout) || (out->h != (in->h * k)) || (out->w != (in->w * k)))
    {
        return FALSE;
    }
    // 借用 im2col 作 (cout,cin) 权重重排区
    if (((u64_t)cout * (u64_t)cin) >
        (u64_t)(NNC_IM2COL_COLS * NNC_IM2COL_CIN_MAX * NNC_IM2COL_K_MAX * NNC_IM2COL_K_MAX))
    {
        return FALSE;
    }
    npix = in->h * in->w;
    wt = ws->im2col;

    for (kh = 0u; kh < k; kh++)
    {
        for (kw = 0u; kw < k; kw++)
        {
            u32_t o;
            u32_t c;
            u32_t p0;

            // (cin,cout,k,k) 抽面成 (cout,cin) 行主序, 供 GEMM 直接读
            for (o = 0u; o < cout; o++)
            {
                for (c = 0u; c < cin; c++)
                {
                    wt[o * cin + c] = p->w[((c * cout + o) * k + kh) * k + kw];
                }
            }
            for (p0 = 0u; p0 < npix; p0 += NNC_IM2COL_COLS)
            {
                u32_t cn = npix - p0;

                if (cn > NNC_IM2COL_COLS)
                {
                    cn = NNC_IM2COL_COLS;
                }
                // B = in->data 的列块: 行跨度是原图列数 npix
                nnc_gemm_neon_s(wt, &in->data[p0], ws->convOut, cout, cn, cin, npix);
                for (o = 0u; o < cout; o++)
                {
                    f32_t bias = p->b[o];
                    const f32_t* srcRow = &ws->convOut[o * cn];
                    u32_t ph = p0 / in->w;
                    u32_t pw = p0 % in->w;
                    u32_t j;

                    for (j = 0u; j < cn; j++)
                    {
                        f32_t y = srcRow[j] + bias;
                        u32_t oh = ph * k + kh;
                        u32_t ow = pw * k + kw;

                        if (p->relu != 0u)
                        {
                            y = (y > 0.f) ? y : 0.f;
                        }
                        out->data[(o * out->h + oh) * out->w + ow] = y;
                        pw++;
                        if (pw == in->w)
                        {
                            pw = 0u;
                            ph++;
                        }
                    }
                }
            }
        }
    }
    return TRUE;
}

#else
typedef int nnc_neon_unit_t;
#endif
