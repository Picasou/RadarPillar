#include "trk_internal.h"
#include "trk_postprocess.h"
#include <stdlib.h>

static NNC_ALIGNED Nnc_Ctx_t ctx;

int main(int argc, char **argv)
{
    Trk_ModelPack_t pack = {0};
    Nnc_EllipseParam_t p;
    Nnc_Tensor_t t;
    Nnc_Det_t expected[NNC_MAX_DETS];
    u32_t n = 0u, i, fail = 0u, hw;
    f32_t *logits;

    if (argc != 2)
    {
        return 2;
    }
    if (!Trk_ModelPackLoad(argv[1], &pack) || !Trk_PostprocessBind(&pack, &p))
    {
        return 1;
    }
    nnc_init(&ctx);
    hw = p.base.h * p.base.w;
    logits = calloc((size_t)hw * 5u, sizeof(f32_t));
    if (!logits)
    {
        Trk_ModelPackRelease(&pack);
        return 2;
    }
    for (i = 0u; i < hw; i++)
    {
        logits[i] = -100.f;
    }
    memset(&t, 0, sizeof(t));
    t.data = logits;
    t.c = 5u;
    t.h = p.base.h;
    t.w = p.base.w;
    t.cap = hw * 5u;
    // 同分 cell 降序; cell0/1 距离0.5m, 零速下走 fallback circle
    logits[0] = 0.f;
    logits[1] = 0.f;
    logits[3] = 0.f;
    logits[hw + 1u] = -0.75f;
    logits[hw + 3u] = 0.5f;
    if (!nnc_decode_nms_ellipse(&ctx, &t, &p, expected, &n))
    {
        fail++;
    }
    if (!Trk_PostprocessRun(&ctx, &t, &p) || ctx.detNum != n ||
        memcmp(ctx.det, expected, n * sizeof(*expected)))
    {
        fail++;
    }
    if ((n != 2u) || (ctx.det[0].x != 7.f) || (ctx.det[1].x != 0.5f))
    {
        fail++;
    }
    // 速度方向 ellipse 与低速 fallback 均必须与兼容算法逐位相同
    logits[3u * hw + 3u] = 10.f;
    if (!nnc_decode_nms_ellipse(&ctx, &t, &p, expected, &n) || !Trk_PostprocessRun(&ctx, &t, &p) ||
        ctx.detNum != n || memcmp(ctx.det, expected, n * sizeof(*expected)))
    {
        fail++;
    }
    t.c = 4u;
    if (Trk_PostprocessRun(&ctx, &t, &p) || (ctx.state != Nnc_State_Fault) || ctx.detNum)
    {
        fail++;
    }
    t.c = 5u;
    ctx.state = Nnc_State_Ready;
    for (i = 0u; i < hw; i++)
    {
        logits[i] = -100.f;
    }
    if (!Trk_PostprocessRun(&ctx, &t, &p) || ctx.detNum)
    {
        fail++;
    }
    printf("[postprocess] 同分排序/低速fallback/ellipse/坏shape/零检测: fail=%u\n", fail);
    free(logits);
    Trk_ModelPackRelease(&pack);
    return fail ? 1 : 0;
}
