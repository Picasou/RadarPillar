#include "trk_internal.h"
#include <stdlib.h>
#include <string.h>

// 整型稀疏+稠密混合 v1 扩展测试包运行器: 读两路量化/坐标输入, 生产 loader/binder/net_run 执行,
// 逐 op 输出落盘供 verify 脚本与 quant_ref 独立参考逐字节比较.
// 用法: trk_int_sparse_test <pack> <feat.bin> <coords.bin> <core> <out_dir>

typedef struct
{
    const Trk_ModelPack_t* pack;
    const char* dir;
    u8_t ok;
} IntArg_t;

static u32_t elemBytes(const Trk_TensorDesc_t* t)
{
    if (t->u16)
    {
        return 2u;
    }
    if (t->dtype == 1u)
    {
        switch (t->qtype)
        {
            case 0u:
            case 1u:
                return 1u;
            default:
                return 2u;
        }
    }
    return 4u;
}

static void dumpOp(void* varg, u32_t opIndex)
{
    IntArg_t* a = (IntArg_t*)varg;
    const Trk_OpEntry_t* e = &a->pack->ops[opIndex];
    const Nnc_Ctx_t* ctx = Trk_ModelContext();
    char path[1024];
    FILE* f;

    if ((a->ok == FALSE) || (ctx == NULL) || (e->out == 255u))
    {
        return;
    }
    {
        const Trk_TensorDesc_t* t = &a->pack->tensors[e->out];
        const Nnc_Tensor_t* ob = &ctx->buf[e->out];
        u32_t elem = elemBytes(t);
        size_t bytes = (size_t)ob->c * ob->h * ob->w * elem;

        snprintf(path, sizeof(path), "%s/op%02u_buf%02u.bin", a->dir, opIndex,
                 (u32_t)e->out);
        f = fopen(path, "wb");
        if ((f == NULL) || (fwrite(ob->data, 1u, bytes, f) != bytes))
        {
            a->ok = FALSE;
        }
        if (f != NULL)
        {
            fclose(f);
        }
        snprintf(path, sizeof(path), "%s/op%02u_buf%02u.shape", a->dir, opIndex,
                 (u32_t)e->out);
        f = fopen(path, "w");
        if (f != NULL)
        {
            fprintf(f, "%u %u %u %u\n", ob->c, ob->h, ob->w, elem);
            fclose(f);
        }
    }
    if ((e->op >= TRK_OP_SPARSE_SUBM) && (e->op <= TRK_OP_SPARSE_FROM_DENSE))
    {
        const u16_t* coords = ctx->sparseCoordBuf[ctx->sparseSel ^ 1u];
        size_t bytes = (size_t)ctx->sparseNum * 4u;

        snprintf(path, sizeof(path), "%s/op%02u_coords.bin", a->dir, opIndex);
        f = fopen(path, "wb");
        if ((f == NULL) || (fwrite(coords, 1u, bytes, f) != bytes))
        {
            a->ok = FALSE;
        }
        if (f != NULL)
        {
            fclose(f);
        }
    }
}

static u8_t loadFile(const char* path, void** buf, size_t* bytes)
{
    FILE* f = fopen(path, "rb");
    long sz;

    if (f == NULL)
    {
        return FALSE;
    }
    if (fseek(f, 0, SEEK_END) || ((sz = ftell(f)) < 0) || fseek(f, 0, SEEK_SET))
    {
        fclose(f);
        return FALSE;
    }
    *buf = malloc((size_t)sz ? (size_t)sz : 1u);
    if (*buf == NULL)
    {
        fclose(f);
        return FALSE;
    }
    if (fread(*buf, 1u, (size_t)sz, f) != (size_t)sz)
    {
        fclose(f);
        free(*buf);
        *buf = NULL;
        return FALSE;
    }
    fclose(f);
    *bytes = (size_t)sz;
    return TRUE;
}

int main(int argc, char** argv)
{
    Trk_ModelPack_t pack = {0};
    Trk_Cfg_t cfg;
    Nnc_Tensor_t inputs[2];
    void* feat = NULL;
    void* coords = NULL;
    size_t featBytes = 0u, coordBytes = 0u;
    IntArg_t arg;
    u32_t core;
    u32_t i, nIn = 0u, needCoord = 0u;
    int rc = 1;

    if (argc != 6)
    {
        fprintf(stderr, "usage: trk_int_sparse_test <pack> <feat.bin> <coords.bin> <core> <out_dir>\n");
        return 2;
    }
    core = (u32_t)strtoul(argv[4], NULL, 10);
    if (!Trk_ModelPackLoad(argv[1], &pack))
    {
        fprintf(stderr, "int_sparse: pack load failed\n");
        goto done;
    }
    for (i = 0u; i < TRK_PACK_MAX_BUFS; i++)
    {
        if (pack.input[i])
        {
            nIn++;
            if (pack.input[i] == 2u)
            {
                needCoord = 1u;
            }
        }
    }
    if ((nIn < 1u) || (nIn > 2u))
    {
        fprintf(stderr, "int_sparse: unsupported input count %u\n", nIn);
        goto done;
    }
    if (!loadFile(argv[2], &feat, &featBytes) ||
        ((needCoord != 0u) && !loadFile(argv[3], &coords, &coordBytes)))
    {
        fprintf(stderr, "int_sparse: input load failed\n");
        goto done;
    }
    memset(inputs, 0, sizeof(inputs));
    nIn = 0u;
    for (i = 0u; i < TRK_PACK_MAX_BUFS; i++)
    {
        if (pack.input[i])
        {
            const Trk_TensorDesc_t* t = &pack.tensors[i];
            size_t need = (size_t)t->c * t->h * t->w * elemBytes(t);
            u8_t isCoord = (u8_t)(pack.input[i] == 2u);

            if (need > (isCoord ? coordBytes : featBytes) ||
                ((pack.input[i] >= 3u) && ((t->dtype != 1u) || (pack.input[i] != (3u + t->qtype)))))
            {
                fprintf(stderr, "int_sparse: input kind/size mismatch buf=%u\n", i);
                goto done;
            }
            inputs[nIn].data = (f32_t*)(isCoord ? coords : feat);
            inputs[nIn].c = t->c;
            inputs[nIn].h = t->h;
            inputs[nIn].w = t->w;
            inputs[nIn].cap = t->cap;
            nIn++;
        }
    }
    arg.pack = &pack;
    arg.dir = argv[5];
    arg.ok = TRUE;
    Trk_CfgDefault(&cfg);
    cfg.coreNum = (u16_t)core;
    cfg.coreMask = 0u;
    if (!Trk_ModelOpen(argv[1], &cfg))
    {
        fprintf(stderr, "int_sparse: open failed\n");
        goto done;
    }
    Trk_ModelSetHook(dumpOp, &arg);
    if (!Trk_ModelExecute(inputs, nIn) || (arg.ok == FALSE))
    {
        fprintf(stderr, "int_sparse: execute/dump failed\n");
        goto done;
    }
    printf("PASS core=%u state=%d\n", core, (int)Trk_ModelContext()->state);
    rc = 0;
done:
    Trk_ModelClose();
    Trk_ModelPackRelease(&pack);
    free(feat);
    free(coords);
    return rc;
}
