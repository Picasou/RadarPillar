#include "nnc_com.h"
#include <string.h>

// concat: 通道拼接, in[0..num) 依次写入 out

/*____________________ interface ______________________*/
u8_t nnc_concat(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* const* in, u32_t num, Nnc_Tensor_t* out)
{
    u32_t total = 0u;
    u32_t plane;
    u32_t off = 0u;
    u32_t n;

    (void)ctx;
    if ((in == NULL) || (out == NULL) || (out->data == NULL) || (num == 0u) || (num > NNC_NUM_BUF))
    {
        return FALSE;
    }
    if ((in[0] == NULL) || (in[0]->data == NULL))
    {
        return FALSE;
    }
    for (n = 0u; n < num; n++)
    {
        if ((in[n] == NULL) || (in[n]->data == NULL))
        {
            return FALSE;
        }
        if ((in[n]->h != in[0]->h) || (in[n]->w != in[0]->w))
        {
            return FALSE;
        }
        total += in[n]->c;
    }
    if ((out->c != total) || (out->h != in[0]->h) || (out->w != in[0]->w))
    {
        return FALSE;
    }
    plane = out->h * out->w;
    for (n = 0u; n < num; n++)
    {
        memcpy(&out->data[off * plane], in[n]->data, sizeof(f32_t) * in[n]->c * plane);
        off += in[n]->c;
    }
    return TRUE;
}
