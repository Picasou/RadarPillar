#include "nnc_com.h"

// convtranspose2d: k == s 时每个输入像素扩成 k×k 块, 先 1×1 GEMM 再按块写

/*____________________ interface ______________________*/
u8_t nnc_convtranspose2d_ref(Nnc_Workspace_t* ws, const Nnc_Tensor_t* in, Nnc_Tensor_t* out,
                             const Nnc_ConvParam_t* p)
{
    u32_t cin;
    u32_t cout;
    u32_t k;
    u32_t h;
    u32_t w;
    u32_t o;
    u32_t kh;
    u32_t kw;

    (void)ws;
    if ((in == NULL) || (out == NULL) || (p == NULL))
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
    if ((k != 2u) && (k != 4u))  // 本库只覆盖 k == s 的上采样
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

    for (h = 0u; h < in->h; h++)
    {
        for (w = 0u; w < in->w; w++)
        {
            for (o = 0u; o < cout; o++)
            {
                for (kh = 0u; kh < k; kh++)
                {
                    for (kw = 0u; kw < k; kw++)
                    {
                        f32_t acc = 0.f;
                        f32_t y;
                        u32_t c;

                        for (c = 0u; c < cin; c++)  // 权重 (cin,cout,k,k), cin 升序累加
                        {
                            acc += p->w[((c * cout + o) * k + kh) * k + kw] * in->data[(c * in->h + h) * in->w + w];
                        }
                        y = acc + p->b[o];
                        if (p->relu != 0u)
                        {
                            y = (y > 0.f) ? y : 0.f;
                        }
                        out->data[(o * out->h + (h * k + kh)) * out->w + (w * k + kw)] = y;
                    }
                }
            }
        }
    }
    return TRUE;
}

u8_t nnc_convtranspose2d(Nnc_Workspace_t* ws, const Nnc_Tensor_t* in, Nnc_Tensor_t* out,
                         const Nnc_ConvParam_t* p)
{
#if defined(NNC_USE_NEON)
    return nnc_convtranspose2d_neon(ws, in, out, p);
#else
    return nnc_convtranspose2d_ref(ws, in, out, p);
#endif
}
