#include "nnc_com.h"

// sparse_strided: 稀疏 stride 2 卷积, 输出格由规则表并集生成后走共享核心

/*____________________ interface ______________________*/
u8_t nnc_sparse_strided_ref(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                            const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                            u32_t outCap, u32_t* numOut)
{
    if ((p == NULL) || (p->subm != 0u) || (p->s != 2u))
    {
        return FALSE;
    }
    return nnc_sparse_conv_ref(ctx, in, coords, num, p, out, outCoords, outCap, numOut);
}
