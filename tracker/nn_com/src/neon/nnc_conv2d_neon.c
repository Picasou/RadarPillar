#include "nnc_com.h"

// conv2d_neon: im2col 标量分块 + 微内核 + bias/ReLU epilogue

#if defined(__aarch64__)
/*____________________ interface ______________________*/
u8_t nnc_conv2d_neon(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, Nnc_Tensor_t* out,
                     const Nnc_ConvParam_t* p)
{
    u32_t cin;
    u32_t cout;
    u32_t k;
    u32_t s;
    u32_t pad;
    u32_t hout;
    u32_t wout;
    u32_t kkMax;
    u32_t ho;
    u32_t wo0;

    if ((ctx == NULL) || (in == NULL) || (out == NULL) || (p == NULL))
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
    s = p->s;
    if ((cin == 0u) || (cout == 0u) || (cin != in->c))
    {
        return FALSE;
    }
    if ((k != 1u) && (k != 3u))
    {
        return FALSE;
    }
    if ((s != 1u) && (s != 2u))
    {
        return FALSE;
    }
    if (cout > NNC_CONV_COUT_MAX)
    {
        return FALSE;
    }
    pad = p->prepad + p->pad;
    hout = nnc_conv_out_size(in->h, k, s, pad);
    wout = nnc_conv_out_size(in->w, k, s, pad);
    if ((hout == 0u) || (wout == 0u))
    {
        return FALSE;
    }
    if ((out->c != cout) || (out->h != hout) || (out->w != wout))
    {
        return FALSE;
    }
    kkMax = cin * k * k;
    if (kkMax > (NNC_IM2COL_CIN_MAX * NNC_IM2COL_K_MAX * NNC_IM2COL_K_MAX))
    {
        return FALSE;
    }

    for (ho = 0u; ho < hout; ho++)
    {
        for (wo0 = 0u; wo0 < wout; wo0 += NNC_IM2COL_COLS)
        {
            u32_t cn = wout - wo0;
            u32_t c;
            u32_t ky;
            u32_t kx;
            u32_t o;
            u32_t j;

            if (cn > NNC_IM2COL_COLS)
            {
                cn = NNC_IM2COL_COLS;
            }
            // im2col 与 ref 同序: col[kk][j], kk = (c*k + ky)*k + kx
            for (c = 0u; c < cin; c++)
            {
                const f32_t* src = &in->data[c * in->h * in->w];

                for (ky = 0u; ky < k; ky++)
                {
                    s32_t ih = (s32_t)(ho * s + ky) - (s32_t)pad;

                    for (kx = 0u; kx < k; kx++)
                    {
                        u32_t kk = (c * k + ky) * k + kx;
                        f32_t* dst = &ctx->im2col[kk * cn];
                        s32_t iw0 = (s32_t)(wo0 * s + kx) - (s32_t)pad;

                        for (j = 0u; j < cn; j++)
                        {
                            s32_t iw = iw0 + (s32_t)(j * s);

                            if ((ih >= 0) && (ih < (s32_t)in->h) && (iw >= 0) && (iw < (s32_t)in->w))
                            {
                                dst[j] = src[(u32_t)ih * in->w + (u32_t)iw];
                            }
                            else
                            {
                                dst[j] = 0.f;
                            }
                        }
                    }
                }
            }
            nnc_gemm_neon(p->w, ctx->im2col, ctx->convOut, cout, cn, kkMax);
            // epilogue: bias + 可选 ReLU, 标量 (cn 小, 相对 GEMM 可忽略)
            for (o = 0u; o < cout; o++)
            {
                f32_t bias = p->b[o];
                f32_t* dstRow = &out->data[(o * hout + ho) * wout + wo0];
                const f32_t* srcRow = &ctx->convOut[o * cn];

                for (j = 0u; j < cn; j++)
                {
                    f32_t y = srcRow[j] + bias;

                    if (p->relu != 0u)
                    {
                        y = (y > 0.f) ? y : 0.f;
                    }
                    dstRow[j] = y;
                }
            }
        }
    }
    return TRUE;
}

#else
typedef int nnc_neon_unit_t;
#endif
