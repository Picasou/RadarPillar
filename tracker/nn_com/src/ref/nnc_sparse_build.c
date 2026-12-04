#include "nnc_com.h"
#include <string.h>

// sparse_build: 坐标排序去重 + 每个 kernel offset 的 (in_idx,out_idx) 规则表

/*____________________ function _____________________*/
u8_t nnc_sparse_map_fill(const u16_t* coords, u32_t num, u32_t h, u32_t w, u16_t* map)
{
    u32_t i;

    memset(map, 0xFF, sizeof(u16_t) * h * w);
    for (i = 0u; i < num; i++)
    {
        u32_t x = (u32_t)coords[i * 2u];
        u32_t y = (u32_t)coords[i * 2u + 1u];
        u32_t cell;

        if ((x >= w) || (y >= h))
        {
            return FALSE;
        }
        cell = y * w + x;
        if (map[cell] != NNC_SPARSE_EMPTY)
        {
            return FALSE;   // 重复坐标
        }
        map[cell] = (u16_t)(i + 1u);
    }
    return TRUE;
}

u32_t nnc_sparse_map_rank(u16_t* map, u32_t cells)
{
    u32_t cell;
    u32_t rank = 0u;

    for (cell = 0u; cell < cells; cell++)
    {
        if (map[cell] != NNC_SPARSE_EMPTY)
        {
            map[cell] = (u16_t)(rank + 1u);
            rank++;
        }
    }
    return rank;
}

u8_t nnc_sparse_target(u32_t x, u32_t y, u32_t ky, u32_t kx, u32_t s, u32_t pad,
                       u32_t hout, u32_t wout, u32_t* outX, u32_t* outY)
{
    s32_t ny = (s32_t)y + (s32_t)pad - (s32_t)ky;
    s32_t nx = (s32_t)x + (s32_t)pad - (s32_t)kx;

    if ((ny < 0) || (nx < 0))
    {
        return FALSE;
    }
    if (s != 1u)
    {
        if ((((u32_t)ny % s) != 0u) || (((u32_t)nx % s) != 0u))
        {
            return FALSE;
        }
    }
    *outY = (u32_t)ny / s;
    *outX = (u32_t)nx / s;
    if ((*outY >= hout) || (*outX >= wout))
    {
        return FALSE;
    }
    return TRUE;
}

static u8_t sparse_build_subm(Nnc_Ctx_t* ctx, const Nnc_SparseBuildParam_t* p, u32_t num,
                              Nnc_SparseRule_t* rule)
{
    u32_t h = p->h;
    u32_t w = p->w;
    u32_t k = p->k;
    u32_t cells = h * w;
    u16_t* mapIn = ctx->sparseMapIn;
    u32_t cell;
    u32_t kv;
    u32_t ky;
    u32_t kx;
    u32_t pairCount = 0u;

    if (num > rule->outCap)
    {
        return FALSE;
    }
    for (cell = 0u; cell < cells; cell++)
    {
        u32_t rank;

        if (mapIn[cell] == NNC_SPARSE_EMPTY)
        {
            continue;
        }
        rank = (u32_t)mapIn[cell] - 1u;
        rule->outCoords[rank * 2u] = (u16_t)(cell % w);
        rule->outCoords[rank * 2u + 1u] = (u16_t)(cell / w);
    }
    rule->pairOff[0] = 0u;
    for (kv = 0u; kv < (k * k); kv++)
    {
        u32_t cnt = 0u;

        ky = kv / k;
        kx = kv % k;
        for (cell = 0u; cell < cells; cell++)
        {
            u32_t ox;
            u32_t oy;
            u32_t tcell;
            u16_t tv;

            if (mapIn[cell] == NNC_SPARSE_EMPTY)
            {
                continue;
            }
            if (nnc_sparse_target(cell % w, cell / w, ky, kx, 1u, p->pad, h, w,
                                  &ox, &oy) == FALSE)
            {
                continue;
            }
            tcell = oy * w + ox;
            tv = mapIn[tcell];
            if (tv == NNC_SPARSE_EMPTY)
            {
                continue;
            }
            if (pairCount >= rule->pairCap)
            {
                return FALSE;
            }
            rule->pair[pairCount * 2u] = (u32_t)mapIn[cell] - 1u;
            rule->pair[pairCount * 2u + 1u] = (u32_t)tv - 1u;
            pairCount++;
            cnt++;
        }
        rule->numPerLoc[kv] = cnt;
        rule->pairOff[kv + 1u] = pairCount;
    }
    rule->numOut = num;
    return TRUE;
}

static u8_t sparse_build_strided(Nnc_Ctx_t* ctx, const Nnc_SparseBuildParam_t* p,
                                 Nnc_SparseRule_t* rule)
{
    u32_t h = p->h;
    u32_t w = p->w;
    u32_t k = p->k;
    u32_t s = p->s;
    u32_t pad = p->pad;
    u32_t cells = h * w;
    u32_t hout;
    u32_t wout;
    u32_t outCells;
    u16_t* mapIn = ctx->sparseMapIn;
    u16_t* mapOut = ctx->sparseMapOut;
    u32_t cell;
    u32_t kv;
    u32_t ky;
    u32_t kx;
    u32_t pairCount = 0u;
    u32_t nout;

    if ((h + 2u * pad) < k)
    {
        return FALSE;
    }
    hout = (h + 2u * pad - k) / s + 1u;
    wout = (w + 2u * pad - k) / s + 1u;
    if ((hout == 0u) || (wout == 0u))
    {
        return FALSE;
    }
    outCells = hout * wout;
    if (outCells > NNC_SPARSE_CELL_MAX)
    {
        return FALSE;
    }
    memset(mapOut, 0xFF, sizeof(u16_t) * outCells);
    // 输出格 = 所有输入格经 9 个 offset 可达格的并集
    for (cell = 0u; cell < cells; cell++)
    {
        if (mapIn[cell] == NNC_SPARSE_EMPTY)
        {
            continue;
        }
        for (kv = 0u; kv < (k * k); kv++)
        {
            u32_t ox;
            u32_t oy;

            ky = kv / k;
            kx = kv % k;
            if (nnc_sparse_target(cell % w, cell / w, ky, kx, s, pad, hout, wout,
                                  &ox, &oy) == TRUE)
            {
                mapOut[oy * wout + ox] = 0u;
            }
        }
    }
    nout = nnc_sparse_map_rank(mapOut, outCells);
    if (nout > rule->outCap)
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
        rule->outCoords[rank * 2u] = (u16_t)(cell % wout);
        rule->outCoords[rank * 2u + 1u] = (u16_t)(cell / wout);
    }
    rule->pairOff[0] = 0u;
    for (kv = 0u; kv < (k * k); kv++)
    {
        u32_t cnt = 0u;

        ky = kv / k;
        kx = kv % k;
        for (cell = 0u; cell < cells; cell++)
        {
            u32_t ox;
            u32_t oy;
            u16_t tv;

            if (mapIn[cell] == NNC_SPARSE_EMPTY)
            {
                continue;
            }
            if (nnc_sparse_target(cell % w, cell / w, ky, kx, s, pad, hout, wout,
                                  &ox, &oy) == FALSE)
            {
                continue;
            }
            tv = mapOut[oy * wout + ox];
            if (tv == NNC_SPARSE_EMPTY)
            {
                continue;
            }
            if (pairCount >= rule->pairCap)
            {
                return FALSE;
            }
            rule->pair[pairCount * 2u] = (u32_t)mapIn[cell] - 1u;
            rule->pair[pairCount * 2u + 1u] = (u32_t)tv - 1u;
            pairCount++;
            cnt++;
        }
        rule->numPerLoc[kv] = cnt;
        rule->pairOff[kv + 1u] = pairCount;
    }
    rule->numOut = nout;
    return TRUE;
}

/*____________________ interface ______________________*/
u8_t nnc_sparse_build(Nnc_Ctx_t* ctx, const u16_t* coords, u32_t num,
                      const Nnc_SparseBuildParam_t* p, Nnc_SparseRule_t* rule)
{
    u32_t k;
    u32_t kv;

    if ((ctx == NULL) || (p == NULL) || (rule == NULL))
    {
        return FALSE;
    }
    if ((rule->outCoords == NULL) || (rule->numPerLoc == NULL) || (rule->pair == NULL) ||
        (rule->pairOff == NULL))
    {
        return FALSE;
    }
    if ((coords == NULL) && (num != 0u))
    {
        return FALSE;
    }
    k = p->k;
    if ((p->h == 0u) || (p->w == 0u) || (k != 3u))
    {
        return FALSE;
    }
    if ((p->s != 1u) && (p->s != 2u))
    {
        return FALSE;
    }
    if ((p->subm != 0u) && (p->s != 1u))
    {
        return FALSE;
    }
    if ((p->h * p->w) > NNC_SPARSE_CELL_MAX)
    {
        return FALSE;
    }
    if (num > NNC_SPARSE_CELL_MAX)
    {
        return FALSE;
    }
    if (num == 0u)
    {
        for (kv = 0u; kv < (k * k); kv++)
        {
            rule->numPerLoc[kv] = 0u;
            rule->pairOff[kv + 1u] = 0u;
        }
        rule->pairOff[0] = 0u;
        rule->numOut = 0u;
        return TRUE;
    }
    if (nnc_sparse_map_fill(coords, num, p->h, p->w, ctx->sparseMapIn) == FALSE)
    {
        return FALSE;
    }
    if (nnc_sparse_map_rank(ctx->sparseMapIn, p->h * p->w) != num)
    {
        return FALSE;
    }
    if (p->subm != 0u)
    {
        return sparse_build_subm(ctx, p, num, rule);
    }
    return sparse_build_strided(ctx, p, rule);
}
