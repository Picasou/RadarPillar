#include "nnc_com.h"
#include <math.h>
#include <string.h>

// decode_nms: sigmoid → 分数阈值 → 范围掩膜 → circle NMS, classless 无 topk

/*____________________ function _____________________*/
u8_t nnc_cand_before(const Nnc_Cand_t* a, const Nnc_Cand_t* b)
{
    // 分数降序, 同分按 cell 升序: 与 torch 稳定排序口径一致
    if (a->score > b->score)
    {
        return TRUE;
    }
    if (a->score < b->score)
    {
        return FALSE;
    }
    return (a->cell < b->cell) ? TRUE : FALSE;
}

/*____________________ interface ______________________*/
u8_t nnc_decode_nms(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* logits, const Nnc_DecodeParam_t* p,
                    Nnc_Det_t* dets, u32_t* detNum)
{
    u32_t hw;
    u32_t h;
    u32_t w;
    u32_t n;
    u32_t i;
    u32_t j;
    u32_t gap;
    u8_t* suppressed;

    if ((ctx == NULL) || (logits == NULL) || (p == NULL) || (dets == NULL) || (detNum == NULL))
    {
        return FALSE;
    }
    suppressed = ctx->suppressed;   // NMS 抑制标记在 ctx 内, 使用前按 n 清零
    if ((logits->data == NULL) || (p->h == 0u) || (p->w == 0u) || (p->hm != 1u))
    {
        return FALSE;
    }
    hw = p->h * p->w;
    if ((logits->c != (p->hm + 4u)) || (logits->h != p->h) || (logits->w != p->w))
    {
        return FALSE;
    }
    if ((hw > NNC_MAX_CANDS) || (p->postMax > NNC_MAX_DETS))
    {
        return FALSE;
    }
    *detNum = 0u;
    if (p->postMax == 0u)
    {
        return TRUE;
    }
    n = 0u;

    // 逐格 sigmoid + 偏移还原 + 阈值/范围掩膜, 保留候选
    for (h = 0u; h < p->h; h++)
    {
        for (w = 0u; w < p->w; w++)
        {
            u32_t idx = h * p->w + w;
            f32_t score = 1.f / (1.f + expf(-logits->data[idx]));
            f32_t x = (((f32_t)w + logits->data[1u * hw + idx]) * p->xStep) + p->xMin;
            f32_t y = (((f32_t)h + logits->data[2u * hw + idx]) * p->yStep) + p->yMin;
            Nnc_Cand_t* cd;

            if (!(score > p->scoreThres))
            {
                continue;
            }
            if (!((x >= p->limMinX) && (x <= p->limMaxX) && (y >= p->limMinY) && (y <= p->limMaxY)))
            {
                continue;
            }
            if (n >= NNC_MAX_CANDS)
            {
                return FALSE;
            }
            cd = &ctx->cand[n];
            cd->x = x;
            cd->y = y;
            cd->vx = logits->data[3u * hw + idx];
            cd->vy = logits->data[4u * hw + idx];
            cd->score = score;
            cd->cell = idx;
            n++;
        }
    }
    if (n == 0u)
    {
        return TRUE;
    }

    // 希尔排序: 复合键 (score 降序, cell 升序) 是全序, 结果与稳定性无关
    for (gap = n / 2u; gap > 0u; gap /= 2u)
    {
        for (i = gap; i < n; i++)
        {
            Nnc_Cand_t tmp = ctx->cand[i];

            j = i;
            while ((j >= gap) && (nnc_cand_before(&tmp, &ctx->cand[j - gap]) != FALSE))
            {
                ctx->cand[j] = ctx->cand[j - gap];
                j -= gap;
            }
            ctx->cand[j] = tmp;
        }
    }

    // 贪心 circle NMS: 中心距平方 ≤ nmsThres 抑制
    memset(suppressed, 0, sizeof(u8_t) * n);
    for (i = 0u; i < n; i++)
    {
        if (suppressed[i] != 0u)
        {
            continue;
        }
        dets[*detNum].x = ctx->cand[i].x;
        dets[*detNum].y = ctx->cand[i].y;
        dets[*detNum].vx = ctx->cand[i].vx;
        dets[*detNum].vy = ctx->cand[i].vy;
        dets[*detNum].score = ctx->cand[i].score;
        (*detNum)++;
        if (*detNum >= p->postMax)
        {
            break;
        }
        for (j = i + 1u; j < n; j++)
        {
            f32_t dx;
            f32_t dy;
            f32_t dist;

            if (suppressed[j] != 0u)
            {
                continue;
            }
            dx = ctx->cand[i].x - ctx->cand[j].x;
            dy = ctx->cand[i].y - ctx->cand[j].y;
            dist = p->nmsWx * (dx * dx) + p->nmsWy * (dy * dy);
            if (dist <= p->nmsThres)
            {
                suppressed[j] = 1u;
            }
        }
    }
    return TRUE;
}
