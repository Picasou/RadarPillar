#include "nnc_com.h"
#include <string.h>

// sparse_subm_neon: SubM/stride 2 共用的 gather → 微内核 GEMM → scatter-add
//   每个 kv 把权重转置成 (cin,cout), 输入行按 32 行分块 gather 后走 nnc_gemm_neon 4x8 微内核,
//   再按输入行序 scatter-add 回输出行; FP32 累加序 (kv 升序, 行内 ci 升序) 与 ref 一致

#if defined(__aarch64__)
#include <arm_neon.h>

/*____________________ macros _________________________*/
// 输入行分块: 32 行 x 64 ch 的 A 块 + (cin,cout) 权重均放在 im2col 工作区内
#define NNC_SPARSE_TILE_ROWS    (32u)
#define NNC_SPARSE_IM2COL_ELEMS (NNC_IM2COL_COLS * NNC_IM2COL_CIN_MAX * NNC_IM2COL_K_MAX * \
                                 NNC_IM2COL_K_MAX)
#define NNC_SPARSE_YTILE_ELEMS  (NNC_CONV_COUT_MAX * NNC_IM2COL_COLS)

/*____________________ function _____________________*/
// 权重按 kv 转置: wgt[(co*cin+ci)*9+kv] → wt[ci*cout+co], 供 GEMM 的 B (cin,cout) 使用
static void sparse_wt_transpose(const f32_t* wgt, f32_t* wt, u32_t cin, u32_t cout, u32_t kv)
{
    u32_t co;
    u32_t ci;

    for (co = 0u; co < cout; co++)
    {
        const f32_t* src = wgt + ((size_t)co * cin) * 9u + kv;

        for (ci = 0u; ci < cin; ci++)
        {
            wt[ci * cout + co] = src[ci * 9u];
        }
    }
}

// 输入行拷贝到 A 分块 (8 宽向量)
static void sparse_copy_row(f32_t* dst, const f32_t* src, u32_t cin)
{
    u32_t ci = 0u;

    for (; (ci + 8u) <= cin; ci += 8u)
    {
        vst1q_f32_x2(dst + ci, vld1q_f32_x2(src + ci));
    }
    for (; ci < cin; ci++)
    {
        dst[ci] = src[ci];
    }
}

// 输出行 += Y 行 (8 宽向量)
static void sparse_out_add(f32_t* dst, const f32_t* src, u32_t cout)
{
    u32_t co = 0u;

    for (; (co + 8u) <= cout; co += 8u)
    {
        float32x4x2_t yv = vld1q_f32_x2(src + co);
        float32x4x2_t ov = vld1q_f32_x2(dst + co);
        float32x4x2_t rv;

        rv.val[0] = vaddq_f32(ov.val[0], yv.val[0]);
        rv.val[1] = vaddq_f32(ov.val[1], yv.val[1]);
        vst1q_f32_x2(dst + co, rv);
    }
    for (; (co + 4u) <= cout; co += 4u)
    {
        vst1q_f32(dst + co, vaddq_f32(vld1q_f32(dst + co), vld1q_f32(src + co)));
    }
    for (; co < cout; co++)
    {
        dst[co] += src[co];
    }
}

// 一个分块: GEMM (rows x cin) @ (cin x cout) → Y, 再按 jtile 的行序 scatter-add
static void sparse_flush(const f32_t* a, const f32_t* wt, f32_t* y, f32_t* out,
                         const u32_t* jtile, u32_t rows, u32_t cin, u32_t cout)
{
    u32_t q;

    nnc_gemm_neon(a, wt, y, rows, cout, cin);
    for (q = 0u; q < rows; q++)
    {
        sparse_out_add(out + jtile[q] * cout, y + q * cout, cout);
    }
}

// 收尾: +bias 与可选 ReLU, 8 宽向量
static void sparse_bias_relu(f32_t* out, const f32_t* bias, u32_t rows, u32_t cout, u8_t relu)
{
    const float32x4_t zero = vdupq_n_f32(0.f);
    u32_t r;

    for (r = 0u; r < rows; r++)
    {
        f32_t* y = out + r * cout;
        u32_t co = 0u;

        for (; (co + 8u) <= cout; co += 8u)
        {
            float32x4x2_t yv = vld1q_f32_x2(y + co);
            float32x4x2_t bv = vld1q_f32_x2(bias + co);

            yv.val[0] = vaddq_f32(yv.val[0], bv.val[0]);
            yv.val[1] = vaddq_f32(yv.val[1], bv.val[1]);
            if (relu != 0u)
            {
                yv.val[0] = vmaxq_f32(yv.val[0], zero);
                yv.val[1] = vmaxq_f32(yv.val[1], zero);
            }
            vst1q_f32_x2(y + co, yv);
        }
        for (; co < cout; co++)
        {
            f32_t yv = y[co] + bias[co];

            if (relu != 0u)
            {
                yv = (yv > 0.f) ? yv : 0.f;
            }
            y[co] = yv;
        }
    }
}

/*____________________ interface ______________________*/
u8_t nnc_sparse_conv_neon(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                          const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                          u32_t outCap, u32_t* numOut)
{
    u32_t cin;
    u32_t cout;
    u32_t k;
    u32_t s;
    u32_t pad;
    u32_t h;
    u32_t w;
    u32_t hout;
    u32_t wout;
    u32_t nout;
    u32_t kv;
    u32_t i;
    u32_t wtElems;
    u32_t wtElems4;
    u32_t tileRows;
    f32_t* wt;
    f32_t* tileA;
    f32_t* yTile;
    u32_t jtile[NNC_SPARSE_TILE_ROWS];

    if ((ctx == NULL) || (p == NULL) || (out == NULL) || (outCoords == NULL) ||
        (numOut == NULL))
    {
        return FALSE;
    }
    if ((in == NULL) || (coords == NULL))
    {
        if (num != 0u)
        {
            return FALSE;
        }
    }
    if (p->bias == NULL)
    {
        return FALSE;
    }
    cin = p->cin;
    cout = p->cout;
    k = p->k;
    s = p->s;
    pad = p->pad;
    h = p->h;
    w = p->w;
    if ((cin == 0u) || (cout == 0u) || (cout > NNC_CONV_COUT_MAX))
    {
        return FALSE;
    }
    if ((k != 3u) || ((s != 1u) && (s != 2u)))
    {
        return FALSE;
    }
    if ((p->subm != 0u) && (s != 1u))
    {
        return FALSE;
    }
    if ((h == 0u) || (w == 0u) || ((h * w) > NNC_SPARSE_CELL_MAX))
    {
        return FALSE;
    }
    if (num > NNC_SPARSE_CELL_MAX)
    {
        return FALSE;
    }
    if ((cin * cout) > NNC_SPARSE_IM2COL_ELEMS)
    {
        return FALSE;
    }
    if (num == 0u)
    {
        *numOut = 0u;
        return TRUE;
    }
    if (p->wgt == NULL)
    {
        return FALSE;
    }
    if (nnc_sparse_map_fill(coords, num, h, w, ctx->sparseMapIn) == FALSE)
    {
        return FALSE;
    }

    if (p->subm != 0u)
    {
        hout = h;
        wout = w;
        nout = num;
        if (nout > outCap)
        {
            return FALSE;
        }
        memcpy(outCoords, coords, sizeof(u16_t) * 2u * num);
        *numOut = nout;
    }
    else
    {
        if ((h + 2u * pad) < k)
        {
            return FALSE;
        }
        hout = (h + 2u * pad - k) / s + 1u;
        wout = (w + 2u * pad - k) / s + 1u;
        if ((hout * wout) > NNC_SPARSE_CELL_MAX)
        {
            return FALSE;
        }
        if (nnc_sparse_out_coords(ctx, p, hout, wout, outCoords, outCap, &nout) == FALSE)
        {
            return FALSE;
        }
        *numOut = nout;
    }
    if (nout == 0u)
    {
        return FALSE;
    }

    // 工作区: im2col = [wt (cin,cout) | A 分块], convOut = Y 分块
    wtElems = cin * cout;
    wtElems4 = (wtElems + 3u) & ~3u;   // A 起始保持 16 B 对齐
    if ((wtElems4 + cin) > NNC_SPARSE_IM2COL_ELEMS)
    {
        return nnc_sparse_conv_ref(ctx, in, coords, num, p, out, outCoords, outCap, numOut);
    }
    tileRows = (NNC_SPARSE_IM2COL_ELEMS - wtElems4) / cin;
    if (tileRows > NNC_SPARSE_TILE_ROWS)
    {
        tileRows = NNC_SPARSE_TILE_ROWS;
    }
    if (tileRows > (NNC_SPARSE_YTILE_ELEMS / cout))
    {
        tileRows = NNC_SPARSE_YTILE_ELEMS / cout;
    }
    wt = ctx->ws.im2col;
    tileA = ctx->ws.im2col + wtElems4;
    yTile = ctx->ws.convOut;

    memset(out, 0, sizeof(f32_t) * (size_t)nout * cout);

    for (kv = 0u; kv < (k * k); kv++)
    {
        u32_t ky = kv / k;
        u32_t kx = kv % k;
        u32_t t = 0u;

        sparse_wt_transpose(p->wgt, wt, cin, cout, kv);
        for (i = 0u; i < num; i++)
        {
            u32_t x = (u32_t)coords[i * 2u];
            u32_t y = (u32_t)coords[i * 2u + 1u];
            u32_t ox;
            u32_t oy;
            u16_t tv;

            if (nnc_sparse_target(x, y, ky, kx, s, pad, hout, wout, &ox, &oy) == FALSE)
            {
                continue;
            }
            if (p->subm != 0u)
            {
                tv = ctx->sparseMapIn[oy * w + ox];
            }
            else
            {
                tv = ctx->sparseMapOut[oy * wout + ox];
            }
            if (tv == NNC_SPARSE_EMPTY)
            {
                continue;
            }
            jtile[t] = (u32_t)tv - 1u;
            sparse_copy_row(tileA + t * cin, in + i * cin, cin);
            t++;
            if (t == tileRows)
            {
                sparse_flush(tileA, wt, yTile, out, jtile, t, cin, cout);
                t = 0u;
            }
        }
        if (t != 0u)
        {
            sparse_flush(tileA, wt, yTile, out, jtile, t, cin, cout);
        }
    }

    sparse_bias_relu(out, p->bias, nout, cout, p->relu);
    return TRUE;
}

u8_t nnc_sparse_subm_neon(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                          const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                          u32_t outCap, u32_t* numOut)
{
    if ((p == NULL) || (p->subm == 0u))
    {
        return FALSE;
    }
    return nnc_sparse_conv_neon(ctx, in, coords, num, p, out, outCoords, outCap, numOut);
}

#else
typedef int nnc_neon_unit_t;  // x86 下本文件为空单元
#endif
