#include "nnc_com.h"

// gemm: 标量参考实现, y(m,n) = a(m,k) * b(k,n), k 升序累加

/*____________________ interface ______________________*/
void nnc_gemm_ref(const f32_t* a, const f32_t* b, f32_t* y, u32_t m, u32_t n, u32_t k)
{
    u32_t i;
    u32_t j;
    u32_t kk;

    for (i = 0u; i < m; i++)
    {
        for (j = 0u; j < n; j++)
        {
            f32_t acc = 0.f;

            for (kk = 0u; kk < k; kk++)
            {
                acc += a[i * k + kk] * b[kk * n + j];
            }
            y[i * n + j] = acc;
        }
    }
}
