#include "trk_postprocess.h"
#include <math.h>
#include <string.h>

static u8_t postF(const Trk_ModelPack_t *p, const char *key, u32_t idx, f32_t *out)
{
    f64_t v;
    if (!Trk_ModelPackGet(p, key, idx, &v) || !isfinite(v) || !isfinite((f32_t)v))
    {
        return FALSE;
    }
    *out = (f32_t)v;
    return TRUE;
}

static u8_t postU(const Trk_ModelPack_t *p, const char *key, u32_t *out)
{
    f64_t v;
    if (!Trk_ModelPackGet(p, key, 0u, &v) || !isfinite(v) || (v < 0.) || (v > 4294967295.) || (floor(v) != v))
    {
        return FALSE;
    }
    *out = (u32_t)v;
    return TRUE;
}

u8_t Trk_PostprocessBind(const Trk_ModelPack_t *pack, Nnc_EllipseParam_t *e)
{
    Nnc_DecodeParam_t *b;
    if ((pack == NULL) || (e == NULL))
    {
        return FALSE;
    }
    memset(e, 0, sizeof(*e));
    b = &e->base;
    if (!postU(pack, "dec_hm", &b->hm) || !postU(pack, "dec_h", &b->h) || !postU(pack, "dec_w", &b->w) ||
        !postU(pack, "dec_post_max", &b->postMax) || !postF(pack, "dec_score_thres", 0u, &b->scoreThres) ||
        !postF(pack, "dec_x_step", 0u, &b->xStep) || !postF(pack, "dec_y_step", 0u, &b->yStep) ||
        !postF(pack, "dec_x_min", 0u, &b->xMin) || !postF(pack, "dec_y_min", 0u, &b->yMin) ||
        !postF(pack, "dec_limit_min", 0u, &b->limMinX) || !postF(pack, "dec_limit_min", 1u, &b->limMinY) ||
        !postF(pack, "dec_limit_max", 0u, &b->limMaxX) || !postF(pack, "dec_limit_max", 1u, &b->limMaxY) ||
        !postF(pack, "ell_thresh", 0u, &e->ellThres) || !postF(pack, "ell_len", 0u, &e->ellLen) ||
        !postF(pack, "ell_wid", 0u, &e->ellWid) || !postF(pack, "ell_min_speed", 0u, &e->minSpeed) ||
        !postF(pack, "ell_fallback_r", 0u, &e->fallbackR))
    {
        return FALSE;
    }
    if ((b->hm != 1u) || !b->h || !b->w || ((u64_t)b->h * b->w > NNC_MAX_CANDS) ||
        (b->postMax > NNC_MAX_DETS) || (b->scoreThres < 0.f) || (b->scoreThres > 1.f) || !(b->xStep > 0.f) ||
        !(b->yStep > 0.f) || !(b->limMaxX > b->limMinX) || !(b->limMaxY > b->limMinY) ||
        !(e->ellThres > 0.f) || !(e->ellLen > 0.f) || !(e->ellWid > 0.f) || (e->minSpeed < 0.f) ||
        !(e->fallbackR > 0.f))
    {
        return FALSE;
    }
    b->nmsWx = 1.f;
    b->nmsWy = 1.f;
    return TRUE;
}

// 跨支全局 velocity_ellipse NMS: dets 已按各支顺序拼接 (每支内部已按分数降序)。
// 与 PyTorch _merge_predictions 一致: 全部候选按分数降序稳定排序 (同分保持支拼接序),
// 再贪心抑制; 分数相等时以 "先到先胜" 稳定, 与 numpy argsort[::-1] 在拼接序下的最终集合一致。
u32_t Trk_DetMergeEllipse(Nnc_Det_t *dets, u32_t n, const Nnc_EllipseParam_t *param,
                          Nnc_Det_t *out, u32_t cap)
{
    u32_t i, j, m = 0u;
    u32_t maxOut;
    double invLen, invWid, fallbackSq;
    static u8_t suppressed[TRK_MERGE_IN_MAX];

    if ((dets == NULL) || (out == NULL) || (param == NULL) || (n > TRK_MERGE_IN_MAX))
    {
        return 0u;
    }
    maxOut = (cap < param->base.postMax) ? cap : param->base.postMax;
    if ((maxOut == 0u) || (param->ellLen <= 0.f) || (param->ellWid <= 0.f) ||
        !(param->ellThres > 0.f) || (param->minSpeed < 0.f) || !(param->fallbackR > 0.f))
    {
        return 0u;
    }
    // 稳定选择排序 (score 降序, 同分保留拼接序): n 规模 = 三支 det 之和, 通常很小
    for (i = 1u; i < n; i++)
    {
        Nnc_Det_t key = dets[i];
        j = i;
        while ((j > 0u) && (dets[j - 1u].score < key.score))
        {
            dets[j] = dets[j - 1u];
            j--;
        }
        dets[j] = key;
    }
    invLen = 1.0 / ((double)param->ellLen / 2.0);
    invWid = 1.0 / ((double)param->ellWid / 2.0);
    fallbackSq = (double)param->fallbackR * (double)param->fallbackR;
    memset(suppressed, 0, sizeof(u8_t) * n);
    for (i = 0u; i < n; i++)
    {
        f32_t vxi, vyi, speed;
        u8_t circular;

        if (suppressed[i] != 0u)
        {
            continue;
        }
        out[m++] = dets[i];
        if (m >= maxOut)
        {
            break;
        }
        vxi = dets[i].vx;
        vyi = dets[i].vy;
        speed = sqrtf((vxi * vxi) + (vyi * vyi));
        circular = (u8_t)((!isfinite(speed)) || (speed == 0.f) ||
                          ((double)speed < (double)param->minSpeed));
        for (j = i + 1u; j < n; j++)
        {
            f32_t dx, dy;

            if (suppressed[j] != 0u)
            {
                continue;
            }
            dx = dets[j].x - dets[i].x;
            dy = dets[j].y - dets[i].y;
            if (circular != 0u)
            {
                f32_t distSq = (dx * dx) + (dy * dy);

                if ((double)distSq <= fallbackSq)
                {
                    suppressed[j] = 1u;
                }
            }
            else
            {
                f32_t ux = vxi / speed;
                f32_t uy = vyi / speed;
                f32_t u = (dx * ux) + (dy * uy);
                f32_t v = (-dx * uy) + (dy * ux);
                double un = (double)u * invLen;
                double vn = (double)v * invWid;

                if (((un * un) + (vn * vn)) <= (double)param->ellThres)
                {
                    suppressed[j] = 1u;
                }
            }
        }
    }
    return m;
}

u8_t Trk_PostprocessRun(Nnc_Ctx_t *ctx, const Nnc_Tensor_t *logits, const Nnc_EllipseParam_t *param)
{
    if (ctx == NULL)
    {
        return FALSE;
    }
    ctx->detNum = 0u;
    if ((logits == NULL) || (logits->cap == 0u) || ((u64_t)logits->c * logits->h * logits->w > logits->cap))
    {
        ctx->state = Nnc_State_Fault;
        return FALSE;
    }
    if (!nnc_decode_nms_ellipse(ctx, logits, param, ctx->det, &ctx->detNum))
    {
        ctx->detNum = 0u;
        ctx->state = Nnc_State_Fault;
        return FALSE;
    }
    return TRUE;
}
