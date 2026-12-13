#include "trk_internal.h"
#include <stdlib.h>

static NNC_ALIGNED Nnc_Ctx_t ctx;

int main(int argc, char** argv)
{
    Trk_Cfg_t cfg;
    Trk_Vds_t vds;
    Trk_In_t in;
    f32_t* pts;
    u8_t* roi;
    u32_t index = 0u;
    if (argc != 2)
    {
        return 2;
    }
    Trk_CfgDefault(&cfg);
    if (!Trk_ReplayOpen(argv[1], &cfg, &vds))
    {
        return 1;
    }
    pts = malloc(1024u * 6u * 4u);
    roi = malloc(1024u);
    if (!pts || !roi)
    {
        free(pts);
        free(roi);
        Trk_ReplayClose();
        return 2;
    }
    nnc_init(&ctx);
    puts("index,frame,points,pillars");
    while (Trk_ReplayNext(&in))
    {
        Trk_FeatureBuild(&in, cfg.pointCloudRange, pts, roi, 1024u);
        if (!nnc_pillarize(&ctx, pts, in.detNum > 1024u ? 1024u : in.detNum, ctx.pillar, &ctx.pillarNum))
        {
            free(pts);
            free(roi);
            Trk_ReplayClose();
            return 1;
        }
        printf("%u,%u,%u,%u\n", ++index, (u32_t)in.frameCnt, (u32_t)in.detNum, ctx.pillarNum);
    }
    free(pts);
    free(roi);
    Trk_ReplayClose();
    return 0;
}
