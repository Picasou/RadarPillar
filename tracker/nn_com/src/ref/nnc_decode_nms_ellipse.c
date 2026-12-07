#include "nnc_com.h"
#include <math.h>
#include <string.h>

// decode_nms_ellipse: sigmoid → 分数阈值 → 范围掩膜 → velocity_ellipse NMS, classless 无 topk

/*____________________ function _____________________*/
u8_t nnc_cand_before_ell(const Nnc_Cand_t* a, const Nnc_Cand_t* b)
{
    // 分数降序, 同分按 cell 降序: 对应 numpy scores.argsort()[::-1] (同分组内索引降序)
    if (a->score > b->score)
    {
        return TRUE;
    }
    if (a->score < b->score)
    {
        return FALSE;
    }
    return (a->cell > b->cell) ? TRUE : FALSE;
}

/*____________________ interface ______________________*/
u8_t nnc_decode_nms_ellipse(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* logits, const Nnc_EllipseParam_t* p,
                            Nnc_Det_t* dets, u32_t* detNum)
{
    const Nnc_DecodeParam_t* b;
    u32_t hw;
    u32_t h;
    u32_t w;
    u32_t n;
    u32_t i;
    u32_t j;
    u32_t gap;
    u8_t* suppressed;
    double invLen;
    double invWid;
    double fallbackSq;

    if ((ctx == NULL) || (logits == NULL) || (p == NULL) || (dets == NULL) || (detNum == NULL))
    {
        return FALSE;
    }
    b = &p->base;
    if ((logits->data == NULL) || (b->h == 0u) || (b->w == 0u) || (b->hm != 1u))
    {
        return FALSE;
    }
    hw = b->h * b->w;
    if ((logits->c != (b->hm + 4u)) || (logits->h != b->h) || (logits->w != b->w))
    {
        return FALSE;
    }
    if ((hw > NNC_MAX_CANDS) || (b->postMax > NNC_MAX_DETS))
    {
        return FALSE;
    }
    // 参数合法性同 pcdet _velocity_ellipse_nms: 全部有限且 > 0, minSpeed >= 0
    if (!(isfinite(p->ellThres) && (p->ellThres > 0.f)) ||
        !(isfinite(p->ellLen) && (p->ellLen > 0.f)) ||
        !(isfinite(p->ellWid) && (p->ellWid > 0.f)) ||
        !(isfinite(p->minSpeed) && (p->minSpeed >= 0.f)) ||
        !(isfinite(p->fallbackR) && (p->fallbackR > 0.f)))
    {
        return FALSE;
    }
    suppressed = ctx->suppressed;
    invLen = 1.0 / ((double)p->ellLen / 2.0);
    invWid = 1.0 / ((double)p->ellWid / 2.0);
    fallbackSq = (double)p->fallbackR * (double)p->fallbackR;
    *detNum = 0u;
    if (b->postMax == 0u)
    {
        return TRUE;
    }
    n = 0u;

    // 逐格 sigmoid + 偏移还原 + 阈值/范围掩膜; 位置非有限的候选在入核前丢弃
    for (h = 0u; h < b->h; h++)
    {
        for (w = 0u; w < b->w; w++)
        {
            u32_t idx = h * b->w + w;
            f32_t score = 1.f / (1.f + expf(-logits->data[idx]));
            f32_t x = (((f32_t)w + logits->data[1u * hw + idx]) * b->xStep) + b->xMin;
            f32_t y = (((f32_t)h + logits->data[2u * hw + idx]) * b->yStep) + b->yMin;
            Nnc_Cand_t* cd;

            if (!(score > b->scoreThres))
            {
                continue;
            }
            if (!((x >= b->limMinX) && (x <= b->limMaxX) && (y >= b->limMinY) && (y <= b->limMaxY)))
            {
                continue;
            }
            if (!(isfinite(x) && isfinite(y)))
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

    // 希尔排序: 复合键 (score 降序, cell 降序) 是全序, 结果与稳定性无关
    for (gap = n / 2u; gap > 0u; gap /= 2u)
    {
        for (i = gap; i < n; i++)
        {
            Nnc_Cand_t tmp = ctx->cand[i];

            j = i;
            while ((j >= gap) && (nnc_cand_before_ell(&tmp, &ctx->cand[j - gap]) != FALSE))
            {
                ctx->cand[j] = ctx->cand[j - gap];
                j -= gap;
            }
            ctx->cand[j] = tmp;
        }
    }

    // 贪心 velocity_ellipse NMS: 胜者速度方向为长轴; 低速/异常速度回退圆形
    memset(suppressed, 0, sizeof(u8_t) * n);
    for (i = 0u; i < n; i++)
    {
        f32_t vxi = ctx->cand[i].vx;
        f32_t vyi = ctx->cand[i].vy;
        f32_t speed = sqrtf((vxi * vxi) + (vyi * vyi));
        u8_t circular;

        if (suppressed[i] != 0u)
        {
            continue;
        }
        dets[*detNum].x = ctx->cand[i].x;
        dets[*detNum].y = ctx->cand[i].y;
        dets[*detNum].vx = vxi;
        dets[*detNum].vy = vyi;
        dets[*detNum].score = ctx->cand[i].score;
        (*detNum)++;
        if (*detNum >= b->postMax)
        {
            break;
        }
        circular = (u8_t)((!isfinite(speed)) || (speed == 0.f) || ((double)speed < (double)p->minSpeed));
        for (j = i + 1u; j < n; j++)
        {
            f32_t dx;
            f32_t dy;

            if (suppressed[j] != 0u)
            {
                continue;
            }
            dx = ctx->cand[j].x - ctx->cand[i].x;
            dy = ctx->cand[j].y - ctx->cand[i].y;
            if (circular != 0u)
            {
                // 回退圆: dist_sq <= fallback_radius^2 抑制 (float32 距离, float64 比较)
                f32_t distSq = (dx * dx) + (dy * dy);

                if ((double)distSq <= fallbackSq)
                {
                    suppressed[j] = 1u;
                }
            }
            else
            {
                // 旋转到胜者速度坐标系: u 沿速度, v 正交; 归一化在 float64 完成
                f32_t ux = vxi / speed;
                f32_t uy = vyi / speed;
                f32_t u = (dx * ux) + (dy * uy);
                f32_t v = (-dx * uy) + (dy * ux);
                double un = (double)u * invLen;
                double vn = (double)v * invWid;
                double dSq = (un * un) + (vn * vn);

                if (dSq <= (double)p->ellThres)
                {
                    suppressed[j] = 1u;
                }
            }
        }
    }
    return TRUE;
}
