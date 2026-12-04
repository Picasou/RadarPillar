#include "nnc_com.h"

// gemm: 架构分派, aarch64 走 NEON 微内核, 其余落 ref

/*____________________ interface ______________________*/
void nnc_gemm(const f32_t* a, const f32_t* b, f32_t* y, u32_t m, u32_t n, u32_t k)
{
#if defined(NNC_USE_NEON)
    nnc_gemm_neon(a, b, y, m, n, k);
#else
    nnc_gemm_ref(a, b, y, m, n, k);
#endif
}
