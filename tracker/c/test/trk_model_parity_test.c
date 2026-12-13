#include "trk_internal.h"
#include "trk_postprocess.h"
#include <stdlib.h>

// 使用生产 loader/binder/scheduler; 每次执行后检查调用方输入未被复用写坏
static u8_t dump(const char *path, const void *data, size_t bytes)
{
    FILE *f = fopen(path, "wb");
    u8_t ok;
    if (!f)
    {
        return FALSE;
    }
    ok = (fwrite(data, 1u, bytes, f) == bytes) ? TRUE : FALSE;
    if (fclose(f))
    {
        ok = FALSE;
    }
    return ok;
}

int main(int argc, char **argv)
{
    Trk_Cfg_t cfg;
    Nnc_Tensor_t input;
    const Nnc_Ctx_t *ctx;
    Trk_ModelPack_t pack = {0};
    FILE *f;
    long bytes;
    u32_t i, b = 0u, c, h, w, core;
    u8_t detect;
    void *snapshot;
    int rc = 1;

    if (argc < 9)
    {
        fprintf(stderr, "usage: parity pack input c h w core logits coords [dets]\n");
        return 2;
    }
    c = (u32_t)strtoul(argv[3], NULL, 10);
    h = (u32_t)strtoul(argv[4], NULL, 10);
    w = (u32_t)strtoul(argv[5], NULL, 10);
    core = (u32_t)strtoul(argv[6], NULL, 10);
    detect = (u8_t)(argc > 9);
    f = fopen(argv[2], "rb");
    if (!f)
    {
        return 2;
    }
    if (fseek(f, 0, SEEK_END) || (bytes = ftell(f)) < 0 || fseek(f, 0, SEEK_SET))
    {
        fclose(f);
        return 2;
    }
    memset(&input, 0, sizeof(input));
    input.data = malloc(bytes ? (size_t)bytes : 4u);
    snapshot = malloc(bytes ? (size_t)bytes : 4u);
    if (!input.data || !snapshot)
    {
        fclose(f);
        free(input.data);
        free(snapshot);
        return 2;
    }
    if (fread(input.data, 1u, (size_t)bytes, f) != (size_t)bytes)
    {
        fclose(f);
        goto done;
    }
    fclose(f);
    memcpy(snapshot, input.data, (size_t)bytes);
    if ((u64_t)c * h * w * 4u != (u64_t)bytes)
    {
        goto done;
    }
    input.c = c;
    input.h = h;
    input.w = w;
    Trk_CfgDefault(&cfg);
    cfg.coreNum = (u16_t)core;
    cfg.coreMask = 0u;
    if (!Trk_ModelPackLoad(argv[1], &pack))
    {
        goto done;
    }
    if (!Trk_ModelOpen(argv[1], &cfg))
    {
        goto done;
    }
    if (pack.extended)
    {
        for (i = 0u; i < NNC_NUM_BUF; i++)
        {
            if (pack.output[i])
            {
                b = i;
            }
        }
    }
    else
    {
        b = pack.ops[pack.nOps - 1u].in[0];
    }
    // 同一上下文先走失败→空帧→正常输入, 抓上帧 Fault/shape 残留
    if (detect)
    {
        Nnc_Det_t dets[NNC_MAX_DETS];
        if (Trk_ModelRun(input.data, 65536u, dets, NNC_MAX_DETS) != TRK_MODEL_FAILED)
        {
            goto done;
        }
        if (Trk_ModelRun(NULL, 0u, dets, NNC_MAX_DETS) == TRK_MODEL_FAILED)
        {
            goto done;
        }
        if (Trk_ModelRun(input.data, h, dets, NNC_MAX_DETS) == TRK_MODEL_FAILED)
        {
            ctx = Trk_ModelContext();
            fprintf(stderr, "Fault state=%d\n", ctx ? (int)ctx->state : -1);
            goto done;
        }
        ctx = Trk_ModelContext();
        if (!dump(argv[9], ctx->det, ctx->detNum * sizeof(Nnc_Det_t)))
        {
            goto done;
        }
    }
    else
    {
        Nnc_Tensor_t bad = input;
        bad.c = 0xFFFFFFFFu;
        if (Trk_ModelExecute(&bad, 1u))
        {
            goto done;
        }
        if (!Trk_ModelExecute(&input, 1u))
        {
            ctx = Trk_ModelContext();
            fprintf(stderr, "Fault state=%d\n", ctx ? (int)ctx->state : -1);
            goto done;
        }
    }
    ctx = Trk_ModelContext();
    if (memcmp(snapshot, input.data, (size_t)bytes))
    {
        fprintf(stderr, "调用方输入被覆写\n");
        goto done;
    }
    if (!dump(argv[7], ctx->buf[b].data, (size_t)ctx->buf[b].c * ctx->buf[b].h * ctx->buf[b].w * 4u))
    {
        goto done;
    }
    if (ctx->sparseHasCoord && !dump(argv[8], ctx->sparseCoordBuf[ctx->sparseSel ^ 1u], ctx->sparseNum * 4u))
    {
        goto done;
    }
    printf("PASS core=%u out=%u shape=%ux%ux%u coords=%u dets=%u\n", core, b, ctx->buf[b].c, ctx->buf[b].h,
           ctx->buf[b].w, ctx->sparseNum, ctx->detNum);
    rc = 0;
done:
    Trk_ModelClose();
    Trk_ModelClose();
    Trk_ModelPackRelease(&pack);
    free(input.data);
    free(snapshot);
    return rc;
}
