#include "nnc_com.h"

// sparse: 架构分派, aarch64 走 NEON 稀疏内核, 其余落 ref; ref 保留作基线

/*____________________ interface ______________________*/
u8_t nnc_sparse_subm(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                     const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                     u32_t outCap, u32_t* numOut)
{
    if ((p == NULL) || (p->subm == 0u))
    {
        return FALSE;
    }
#if defined(NNC_USE_NEON)
    return nnc_sparse_subm_neon(ctx, in, coords, num, p, out, outCoords, outCap, numOut);
#else
    return nnc_sparse_subm_ref(ctx, in, coords, num, p, out, outCoords, outCap, numOut);
#endif
}

u8_t nnc_sparse_strided(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                        const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                        u32_t outCap, u32_t* numOut)
{
    if ((p == NULL) || (p->subm != 0u) || (p->s != 2u))
    {
        return FALSE;
    }
#if defined(NNC_USE_NEON)
    return nnc_sparse_strided_neon(ctx, in, coords, num, p, out, outCoords, outCap, numOut);
#else
    return nnc_sparse_strided_ref(ctx, in, coords, num, p, out, outCoords, outCap, numOut);
#endif
}

u8_t nnc_sparse_to_dense(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                         Nnc_Tensor_t* out)
{
#if defined(NNC_USE_NEON)
    return nnc_sparse_to_dense_neon(ctx, in, coords, num, out);
#else
    return nnc_sparse_to_dense_ref(ctx, in, coords, num, out);
#endif
}

u8_t nnc_sparse_from_dense(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, const u16_t* coords,
                           u32_t num, f32_t* out)
{
#if defined(NNC_USE_NEON)
    return nnc_sparse_from_dense_neon(ctx, in, coords, num, out);
#else
    return nnc_sparse_from_dense_ref(ctx, in, coords, num, out);
#endif
}
