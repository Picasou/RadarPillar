#include "nnc_com.h"
#include <string.h>

// sparse_subm: SubM 3×3 与 stride 2 共用的 gather → GEMM → scatter-add

/*____________________ function _____________________*/
// 输出格并集 → 规范序 outCoords (形状无关版): 参数直给, 供 f32 与整型稀疏核共用,
// 保证两版坐标逐位一致. 依赖调用方已填好的 ctx->sparseMapIn; 借 ctx->sparseMapOut 作格图
u8_t nnc_sparse_out_coords_shape(Nnc_Ctx_t* ctx, u32_t h, u32_t w, u32_t k, u32_t s,
                                 u32_t pad, u32_t hout, u32_t wout, u16_t* outCoords,
                                 u32_t outCap, u32_t* numOut)
{
    u16_t* mapOut = ctx->sparseMapOut;
    u32_t outCells = hout * wout;
    u32_t cell;
    u32_t kv;
    u32_t ky;
    u32_t kx;
    u32_t nout;

    memset(mapOut, 0xFF, sizeof(u16_t) * outCells);
    for (cell = 0u; cell < (h * w); cell++)
    {
        if (ctx->sparseMapIn[cell] == NNC_SPARSE_EMPTY)
        {
            continue;
        }
        for (kv = 0u; kv < (k * k); kv++)
        {
            u32_t ox;
            u32_t oy;

            ky = kv / k;
            kx = kv % k;
            if (nnc_sparse_target(cell % w, cell / w, ky, kx, s, pad,
                                  hout, wout, &ox, &oy) == TRUE)
            {
                mapOut[oy * wout + ox] = 0u;
            }
        }
    }
    nout = nnc_sparse_map_rank(mapOut, outCells);
    if (nout > outCap)
    {
        return FALSE;
    }
    for (cell = 0u; cell < outCells; cell++)
    {
        u32_t rank;

        if (mapOut[cell] == NNC_SPARSE_EMPTY)
        {
            continue;
        }
        rank = (u32_t)mapOut[cell] - 1u;
        outCoords[rank * 2u] = (u16_t)(cell % wout);
        outCoords[rank * 2u + 1u] = (u16_t)(cell / wout);
    }
    *numOut = nout;
    return TRUE;
}

// 输出格并集 → 规范序 outCoords; aarch64 的 sparse_*_neon 复用本函数, 保证坐标逐位一致
u8_t nnc_sparse_out_coords(Nnc_Ctx_t* ctx, const Nnc_SparseConvParam_t* p, u32_t hout,
                           u32_t wout, u16_t* outCoords, u32_t outCap, u32_t* numOut)
{
    return nnc_sparse_out_coords_shape(ctx, p->h, p->w, p->k, p->s, p->pad, hout, wout,
                                       outCoords, outCap, numOut);
}

/*____________________ interface ______________________*/
u8_t nnc_sparse_conv_ref(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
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
    u32_t ky;
    u32_t kx;
    u32_t i;
    f32_t* wt;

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
    if ((cin * cout) > (NNC_IM2COL_COLS * NNC_IM2COL_CIN_MAX * NNC_IM2COL_K_MAX * NNC_IM2COL_K_MAX))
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
    memset(out, 0, sizeof(f32_t) * (size_t)nout * cout);

    wt = ctx->ws.im2col;   // 借 im2col 作权重重排区 (cout×cin), 与 conv2d 不并发
    for (kv = 0u; kv < (k * k); kv++)
    {
        u32_t ci;
        u32_t co;

        ky = kv / k;
        kx = kv % k;
        // 展平成 (cout,cin) 连续块, 供 gemm_ref 按 n=1 左乘
        for (co = 0u; co < cout; co++)
        {
            for (ci = 0u; ci < cin; ci++)
            {
                wt[co * cin + ci] = p->wgt[(co * cin + ci) * (k * k) + kv];
            }
        }
        for (i = 0u; i < num; i++)
        {
            u32_t x = (u32_t)coords[i * 2u];
            u32_t y = (u32_t)coords[i * 2u + 1u];
            u32_t ox;
            u32_t oy;
            u32_t j;
            u16_t tv;
            u32_t co;

            if (nnc_sparse_target(x, y, ky, kx, s, pad, hout, wout, &ox, &oy) == FALSE)
            {
                continue;
            }
            if (p->subm != 0u)
            {
                tv = ctx->sparseMapIn[oy * w + ox];
                if (tv == NNC_SPARSE_EMPTY)
                {
                    continue;
                }
                j = (u32_t)tv - 1u;
            }
            else
            {
                tv = ctx->sparseMapOut[oy * wout + ox];
                if (tv == NNC_SPARSE_EMPTY)
                {
                    continue;
                }
                j = (u32_t)tv - 1u;
            }
            nnc_gemm_ref(wt, &in[i * cin], ctx->ws.convOut, cout, 1u, cin);
            for (co = 0u; co < cout; co++)
            {
                out[j * cout + co] += ctx->ws.convOut[co];
            }
        }
    }
    for (i = 0u; i < (nout * cout); i++)
    {
        f32_t yv = out[i] + p->bias[i % cout];

        if (p->relu != 0u)
        {
            yv = (yv > 0.f) ? yv : 0.f;
        }
        out[i] = yv;
    }
    return TRUE;
}

u8_t nnc_sparse_subm_ref(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                         const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                         u32_t outCap, u32_t* numOut)
{
    if ((p == NULL) || (p->subm == 0u))
    {
        return FALSE;
    }
    return nnc_sparse_conv_ref(ctx, in, coords, num, p, out, outCoords, outCap, numOut);
}
