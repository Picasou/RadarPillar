#include "nnc_com.h"

// gemm_neon: AArch64 FP32 微内核, 4x8 主块 + 4x4 N 尾 + 标量收尾

#if defined(__aarch64__)
#include <arm_neon.h>

/*____________________ data _________________________*/
// -mstrict-align 下 vld1q_f32/vst1q_f32 会退化成 6/8 条标量指令; x2 恒为单条 ld1/st1
// 主块取 4 行 x 8 列: 8 累加器 + 8 个 B 向量 + 2 个 A 向量 = 26 个 NEON 寄存器, 不溢出
#define NNC_FMA_ROW4(cv0, cv1, rr)                                      \
    do                                                                  \
    {                                                                   \
        float32x4x2_t av = vld1q_f32_x2(pa + ((rr) * k) + kk);          \
        cv0 = vfmaq_laneq_f32(cv0, b0.val[0], av.val[0], 0);            \
        cv1 = vfmaq_laneq_f32(cv1, b0.val[1], av.val[0], 0);            \
        cv0 = vfmaq_laneq_f32(cv0, b1.val[0], av.val[0], 1);            \
        cv1 = vfmaq_laneq_f32(cv1, b1.val[1], av.val[0], 1);            \
        cv0 = vfmaq_laneq_f32(cv0, b2.val[0], av.val[0], 2);            \
        cv1 = vfmaq_laneq_f32(cv1, b2.val[1], av.val[0], 2);            \
        cv0 = vfmaq_laneq_f32(cv0, b3.val[0], av.val[0], 3);            \
        cv1 = vfmaq_laneq_f32(cv1, b3.val[1], av.val[0], 3);            \
        cv0 = vfmaq_laneq_f32(cv0, b4.val[0], av.val[1], 0);            \
        cv1 = vfmaq_laneq_f32(cv1, b4.val[1], av.val[1], 0);            \
        cv0 = vfmaq_laneq_f32(cv0, b5.val[0], av.val[1], 1);            \
        cv1 = vfmaq_laneq_f32(cv1, b5.val[1], av.val[1], 1);            \
        cv0 = vfmaq_laneq_f32(cv0, b6.val[0], av.val[1], 2);            \
        cv1 = vfmaq_laneq_f32(cv1, b6.val[1], av.val[1], 2);            \
        cv0 = vfmaq_laneq_f32(cv0, b7.val[0], av.val[1], 3);            \
        cv1 = vfmaq_laneq_f32(cv1, b7.val[1], av.val[1], 3);            \
    } while (0)

/*____________________ function _____________________*/
void nnc_gemm_scalar(const f32_t* a, const f32_t* b, f32_t* y, u32_t rows, u32_t cols,
                     u32_t k, u32_t yn, u32_t bn)
{
    u32_t r;
    u32_t j;
    u32_t kk;

    for (r = 0u; r < rows; r++)
    {
        for (j = 0u; j < cols; j++)
        {
            f32_t acc = 0.f;

            for (kk = 0u; kk < k; kk++)
            {
                acc += a[r * k + kk] * b[kk * bn + j];
            }
            y[r * yn + j] = acc;
        }
    }
}

void nnc_gemm_4x8(const f32_t* a, const f32_t* b, f32_t* y, u32_t k, u32_t yn, u32_t bn)
{
    const f32_t* pa = a;
    float32x4_t c00 = vdupq_n_f32(0.f);
    float32x4_t c01 = vdupq_n_f32(0.f);
    float32x4_t c10 = vdupq_n_f32(0.f);
    float32x4_t c11 = vdupq_n_f32(0.f);
    float32x4_t c20 = vdupq_n_f32(0.f);
    float32x4_t c21 = vdupq_n_f32(0.f);
    float32x4_t c30 = vdupq_n_f32(0.f);
    float32x4_t c31 = vdupq_n_f32(0.f);
    u32_t kk = 0u;

    for (; (kk + 8u) <= k; kk += 8u)
    {
        float32x4x2_t b0 = vld1q_f32_x2(b + (kk + 0u) * bn);
        float32x4x2_t b1 = vld1q_f32_x2(b + (kk + 1u) * bn);
        float32x4x2_t b2 = vld1q_f32_x2(b + (kk + 2u) * bn);
        float32x4x2_t b3 = vld1q_f32_x2(b + (kk + 3u) * bn);
        float32x4x2_t b4 = vld1q_f32_x2(b + (kk + 4u) * bn);
        float32x4x2_t b5 = vld1q_f32_x2(b + (kk + 5u) * bn);
        float32x4x2_t b6 = vld1q_f32_x2(b + (kk + 6u) * bn);
        float32x4x2_t b7 = vld1q_f32_x2(b + (kk + 7u) * bn);

        NNC_FMA_ROW4(c00, c01, 0u);
        NNC_FMA_ROW4(c10, c11, 1u);
        NNC_FMA_ROW4(c20, c21, 2u);
        NNC_FMA_ROW4(c30, c31, 3u);
    }
    for (; kk < k; kk++)
    {
        float32x4x2_t bv = vld1q_f32_x2(b + kk * bn);
        f32_t a0 = pa[0u * k + kk];
        f32_t a1 = pa[1u * k + kk];
        f32_t a2 = pa[2u * k + kk];
        f32_t a3 = pa[3u * k + kk];

        c00 = vfmaq_n_f32(c00, bv.val[0], a0);
        c01 = vfmaq_n_f32(c01, bv.val[1], a0);
        c10 = vfmaq_n_f32(c10, bv.val[0], a1);
        c11 = vfmaq_n_f32(c11, bv.val[1], a1);
        c20 = vfmaq_n_f32(c20, bv.val[0], a2);
        c21 = vfmaq_n_f32(c21, bv.val[1], a2);
        c30 = vfmaq_n_f32(c30, bv.val[0], a3);
        c31 = vfmaq_n_f32(c31, bv.val[1], a3);
    }
    {
        float32x4x2_t t0;
        float32x4x2_t t1;
        float32x4x2_t t2;
        float32x4x2_t t3;

        t0.val[0] = c00;
        t0.val[1] = c01;
        t1.val[0] = c10;
        t1.val[1] = c11;
        t2.val[0] = c20;
        t2.val[1] = c21;
        t3.val[0] = c30;
        t3.val[1] = c31;
        vst1q_f32_x2(y + 0u * yn, t0);
        vst1q_f32_x2(y + 1u * yn, t1);
        vst1q_f32_x2(y + 2u * yn, t2);
        vst1q_f32_x2(y + 3u * yn, t3);
    }
}

void nnc_gemm_4x4(const f32_t* a, const f32_t* b, f32_t* y, u32_t k, u32_t yn, u32_t bn,
                  u32_t cols)
{
    const f32_t* pa = a;
    float32x4_t c0 = vdupq_n_f32(0.f);
    float32x4_t c1 = vdupq_n_f32(0.f);
    float32x4_t c2 = vdupq_n_f32(0.f);
    float32x4_t c3 = vdupq_n_f32(0.f);
    u32_t kk;

    for (kk = 0u; kk < k; kk++)
    {
        const f32_t* brow = b + kk * bn;
        float32x4_t bv = vdupq_n_f32(0.f);
        f32_t a0 = pa[0u * k + kk];
        f32_t a1 = pa[1u * k + kk];
        f32_t a2 = pa[2u * k + kk];
        f32_t a3 = pa[3u * k + kk];

        // cols 1..4: 不足 4 列时重复最后一列, 只写回 cols 列
        bv = vld1q_lane_f32(brow + 0, bv, 0);
        bv = vld1q_lane_f32(brow + ((cols > 1u) ? 1u : 0u), bv, 1);
        bv = vld1q_lane_f32(brow + ((cols > 2u) ? 2u : (cols - 1u)), bv, 2);
        bv = vld1q_lane_f32(brow + (cols - 1u), bv, 3);
        c0 = vfmaq_n_f32(c0, bv, a0);
        c1 = vfmaq_n_f32(c1, bv, a1);
        c2 = vfmaq_n_f32(c2, bv, a2);
        c3 = vfmaq_n_f32(c3, bv, a3);
    }
    {
        f32_t tmp[4];

        vst1q_f32(tmp, c0);
        y[0u * yn + 0u] = tmp[0];
        if (cols > 1u)
        {
            y[0u * yn + 1u] = tmp[1];
        }
        if (cols > 2u)
        {
            y[0u * yn + 2u] = tmp[2];
        }
        if (cols > 3u)
        {
            y[0u * yn + 3u] = tmp[3];
        }
        vst1q_f32(tmp, c1);
        y[1u * yn + 0u] = tmp[0];
        if (cols > 1u)
        {
            y[1u * yn + 1u] = tmp[1];
        }
        if (cols > 2u)
        {
            y[1u * yn + 2u] = tmp[2];
        }
        if (cols > 3u)
        {
            y[1u * yn + 3u] = tmp[3];
        }
        vst1q_f32(tmp, c2);
        y[2u * yn + 0u] = tmp[0];
        if (cols > 1u)
        {
            y[2u * yn + 1u] = tmp[1];
        }
        if (cols > 2u)
        {
            y[2u * yn + 2u] = tmp[2];
        }
        if (cols > 3u)
        {
            y[2u * yn + 3u] = tmp[3];
        }
        vst1q_f32(tmp, c3);
        y[3u * yn + 0u] = tmp[0];
        if (cols > 1u)
        {
            y[3u * yn + 1u] = tmp[1];
        }
        if (cols > 2u)
        {
            y[3u * yn + 2u] = tmp[2];
        }
        if (cols > 3u)
        {
            y[3u * yn + 3u] = tmp[3];
        }
    }
}

void nnc_gemm_neon_s(const f32_t* a, const f32_t* b, f32_t* y, u32_t m, u32_t n, u32_t k,
                     u32_t bn)
{
    const f32_t* pa;
    f32_t* py;
    u32_t i = 0u;
    u32_t j;

    if ((a == NULL) || (b == NULL) || (y == NULL) || (m == 0u) || (n == 0u) || (k == 0u))
    {
        return;
    }
    pa = NNC_ASSUME_ALIGNED16(a);
    py = NNC_ASSUME_ALIGNED16(y);

    for (; (i + 4u) <= m; i += 4u)
    {
        j = 0u;
        for (; (j + 8u) <= n; j += 8u)
        {
            nnc_gemm_4x8(pa + i * k, b + j, py + i * n + j, k, n, bn);
        }
        if ((n - j) >= 4u)
        {
            nnc_gemm_4x4(pa + i * k, b + j, py + i * n + j, k, n, bn, 4u);
            j += 4u;
        }
        if (j < n)
        {
            nnc_gemm_4x4(pa + i * k, b + j, py + i * n + j, k, n, bn, n - j);
        }
    }
    if (i < m)
    {
        nnc_gemm_scalar(pa + i * k, b, py + i * n, m - i, n, k, n, bn);
    }
}

void nnc_gemm_neon(const f32_t* a, const f32_t* b, f32_t* y, u32_t m, u32_t n, u32_t k)
{
    nnc_gemm_neon_s(a, b, y, m, n, k, n);
}

#else
typedef int nnc_neon_unit_t;  // x86 下本文件为空单元
#endif
