#include "nnc_quant.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

void nnc_gemm_quant_neon(const int16_t* a, const int16_t* b, int32_t* output,
                         uint32_t m, uint32_t n, uint32_t k)
{
#if defined(__aarch64__)
    uint32_t o, pos, r;
    for (o = 0; o < m; ++o) {
        for (pos = 0; pos + 4u <= n; pos += 4u) {
            int32x4_t acc = vld1q_s32(output+o*n+pos);
            for (r = 0; r < k; ++r)
                acc = vmlal_n_s16(acc, vld1_s16(b+r*n+pos), a[o*k+r]);
            vst1q_s32(output+o*n+pos, acc);
        }
        for (; pos < n; ++pos) {
            int32_t acc = output[o*n+pos];
            for (r = 0; r < k; ++r) acc += (int32_t)a[o*k+r] * b[r*n+pos];
            output[o*n+pos] = acc;
        }
    }
#else
    nnc_gemm_quant_ref(a,b,output,m,n,k);
#endif
}
