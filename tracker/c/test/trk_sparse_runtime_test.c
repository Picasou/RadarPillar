#include "trk_internal.h"
#include <stdlib.h>

// 动态坐标机制验证, 不是 trained 稀疏完整模型的精度结论
int main(int argc, char **argv)
{
    Trk_ModelPack_t pk = {0};
    Trk_Cfg_t cfg;
    Nnc_Tensor_t inputs[2];
    f32_t *feat = NULL;
    u16_t *coords = NULL;
    void *ref = NULL;
    u16_t *refCoords = NULL;
    u32_t i, core, b = 0u, rows = 0u, coordBuf = 0u, fail = 0u;
    size_t bytes = 0u, coordBytes = 0u;
    FILE *fp;

    if (argc != 4)
    {
        return 2;
    }
    if (!Trk_ModelPackLoad(argv[1], &pk))
    {
        return 1;
    }
    for (i = 0u; i < NNC_NUM_BUF; i++)
    {
        if (pk.output[i])
        {
            b = i;
        }
        if (pk.cinits[i].present)
        {
            coordBuf = i;
            rows = pk.cinits[i].cnt / 2u;
        }
    }
    feat = malloc((size_t)pk.tensors[0].c * rows * 4u);
    coords = malloc(rows * 4u);
    if (!feat || !coords)
    {
        fail++;
        goto done;
    }
    fp = fopen(argv[3], "rb");
    if (!fp)
    {
        fail++;
        goto done;
    }
    if (fread(feat, 4u, (size_t)pk.tensors[0].c * rows, fp) != (size_t)pk.tensors[0].c * rows)
    {
        fclose(fp);
        fail++;
        goto done;
    }
    fclose(fp);
    memset(inputs, 0, sizeof(inputs));
    inputs[0].data = feat;
    inputs[0].c = pk.tensors[0].c;
    inputs[0].h = rows;
    inputs[0].w = 1u;
    inputs[1].data = (f32_t *)coords;
    inputs[1].c = 1u;
    inputs[1].h = rows;
    inputs[1].w = 2u;
    for (core = 1u; core <= 4u; core++)
    {
        const Nnc_Ctx_t *ctx;
        Trk_CfgDefault(&cfg);
        cfg.coreNum = (u16_t)core;
        cfg.coreMask = 0u;
        if (!Trk_ModelOpen(argv[2], &cfg))
        {
            fail++;
            continue;
        }
        for (i = 0u; i < rows * 2u; i++)
        {
            coords[i] = (u16_t)pk.weights[pk.segs[pk.cinits[coordBuf].seg].off + i];
        }
        inputs[0].h = rows;
        inputs[1].h = rows;
        if (!Trk_ModelExecute(inputs, 2u))
        {
            fail++;
            continue;
        }
        ctx = Trk_ModelContext();
        bytes = (size_t)ctx->buf[b].c * ctx->buf[b].h * ctx->buf[b].w * 4u;
        coordBytes = (size_t)ctx->sparseNum * 4u;
        free(ref);
        free(refCoords);
        ref = malloc(bytes ? bytes : 1u);
        refCoords = malloc(coordBytes ? coordBytes : 1u);
        if (!ref || !refCoords)
        {
            fail++;
            break;
        }
        memcpy(ref, ctx->buf[b].data, bytes);
        memcpy(refCoords, ctx->sparseCoordBuf[ctx->sparseSel ^ 1u], coordBytes);
        // 不同点数/坐标, 包内 shape 不能把行数强制改回静态记录
        inputs[0].h = 8u;
        inputs[1].h = 8u;
        for (i = 0u; i < 8u; i++)
        {
            coords[i * 2u] = (u16_t)(i * 2u);
            coords[i * 2u + 1u] = 1u;
        }
        if (!Trk_ModelExecute(inputs, 2u))
        {
            fail++;
        }
        inputs[1].h = 7u;
        if (Trk_ModelExecute(inputs, 2u))
        {
            fail++;
        }
        inputs[0].h = 0u;
        inputs[1].h = 0u;
        if (!Trk_ModelExecute(inputs, 2u) || Trk_ModelContext()->buf[b].h != 0u ||
            Trk_ModelContext()->sparseNum != 0u)
        {
            fail++;
        }
        inputs[0].h = 1u;
        inputs[1].h = 1u;
        coords[0] = 65535u;
        if (Trk_ModelExecute(inputs, 2u))
        {
            fail++;
        }
        inputs[0].h = rows;
        inputs[1].h = rows;
        for (i = 0u; i < rows * 2u; i++)
        {
            coords[i] = (u16_t)pk.weights[pk.segs[pk.cinits[coordBuf].seg].off + i];
        }
        if (!Trk_ModelExecute(inputs, 2u))
        {
            fail++;
        }
        ctx = Trk_ModelContext();
        if ((size_t)ctx->buf[b].c * ctx->buf[b].h * ctx->buf[b].w * 4u != bytes ||
            (size_t)ctx->sparseNum * 4u != coordBytes || memcmp(ref, ctx->buf[b].data, bytes) ||
            memcmp(refCoords, ctx->sparseCoordBuf[ctx->sparseSel ^ 1u], coordBytes))
        {
            fail++;
        }
        printf("[sparse runtime] core=%u A/B/行数变化/空帧/坏坐标/Fault恢复 fail=%u\n", core, fail);
        Trk_ModelClose();
    }
done:
    Trk_ModelClose();
    Trk_ModelPackRelease(&pk);
    free(feat);
    free(coords);
    free(ref);
    free(refCoords);
    return fail ? 1 : 0;
}
