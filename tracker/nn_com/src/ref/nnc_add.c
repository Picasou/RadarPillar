#include "nnc_com.h"

// add: 逐元素相加, out = a + b

/*____________________ interface ______________________*/
u8_t nnc_add(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* a, const Nnc_Tensor_t* b, Nnc_Tensor_t* out)
{
    u32_t n;
    u32_t i;

    (void)ctx;
    if ((a == NULL) || (b == NULL) || (out == NULL))
    {
        return FALSE;
    }
    if ((a->data == NULL) || (b->data == NULL) || (out->data == NULL))
    {
        return FALSE;
    }
    if ((a->c != b->c) || (a->h != b->h) || (a->w != b->w))
    {
        return FALSE;
    }
    if ((out->c != a->c) || (out->h != a->h) || (out->w != a->w))
    {
        return FALSE;
    }
    n = out->c * out->h * out->w;
    for (i = 0u; i < n; i++)
    {
        out->data[i] = a->data[i] + b->data[i];
    }
    return TRUE;
}
