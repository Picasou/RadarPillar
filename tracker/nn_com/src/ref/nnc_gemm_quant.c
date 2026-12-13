#include "nnc_quant.h"

void nnc_gemm_quant_ref(const int16_t* a, const int16_t* b, int32_t* output,
                        uint32_t m, uint32_t n, uint32_t k)
{
    uint32_t o, pos, r;
    for (o = 0; o < m; ++o)
        for (pos = 0; pos < n; ++pos) {
            int32_t acc = output[o*n + pos];
            for (r = 0; r < k; ++r) acc += (int32_t)a[o*k+r] * b[r*n+pos];
            output[o*n+pos] = acc;
        }
}
