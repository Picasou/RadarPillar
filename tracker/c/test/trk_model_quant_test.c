#include "trk_internal.h"
#include <stdlib.h>
#include <string.h>

// v2 UINT8 包经生产 loader/binder 执行: 逐 op 钩子把量化节点写测试侧文件,
// 供 verify_uint8_model.py 与独立 PyTorch 整数参考逐节点比较; 生产路径不常驻中间输出。
// 用法: trk_model_quant_test <pack> <points.bin> <core> <out_dir> [dets]

typedef struct
{
    const Trk_ModelPack_t* pack;
    const char* dir;
    u8_t qIn[TRK_PACK_MAX_BUFS];   // 被 Quantize 消费的 f32 张量: 在生产 op 完成时落盘
    u8_t f32All;                   // 1: 逐节点 dump 全部 f32 输出 (FP32 扩展包对拍用)
    u8_t ok;
} DumpArg_t;

static u8_t dump(const char* dir, const char* name, const void* data, size_t bytes)
{
    char path[1024];
    FILE* f;
    u8_t ok;
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    f = fopen(path, "wb");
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

// 每 op 完成即取走: Q 输入在其生产 op 完成时落盘 (别名时 Q 之后已被覆写);
// u8 节点按 op 输出落盘; arena 后续覆写不影响已落盘字节
static void dumpOp(void* varg, u32_t opIndex)
{
    DumpArg_t* a = (DumpArg_t*)varg;
    const Trk_OpEntry_t* e = &a->pack->ops[opIndex];
    const Nnc_Ctx_t* ctx = Trk_ModelContext();
    char name[64];

    if ((a->ok == FALSE) || (ctx == NULL))
    {
        return;
    }
    if ((a->f32All != 0u) && (e->op == TRK_OP_PILLARIZE))
    {
        // 柱表本身不落 buf: 单独落 (x,y) 供 C/PyTorch 柱序对拍
        u16_t xy[NNC_MAX_PILLARS * 2u];
        u32_t k;

        for (k = 0u; k < ctx->pillarNum; k++)
        {
            xy[k * 2u] = (u16_t)ctx->pillar[k].x;
            xy[k * 2u + 1u] = (u16_t)ctx->pillar[k].y;
        }
        snprintf(name, sizeof(name), "op%02u_pillar_xy.u16", opIndex);
        if (!dump(a->dir, name, xy, (size_t)ctx->pillarNum * 2u * sizeof(u16_t)))
        {
            a->ok = FALSE;
        }
        {
            char path[1024];
            FILE* fp;

            snprintf(path, sizeof(path), "%s/op%02u_pillar_n.txt", a->dir, opIndex);
            fp = fopen(path, "w");
            if (fp != NULL)
            {
                fprintf(fp, "%u\n", ctx->pillarNum);
                fclose(fp);
            }
        }
        return;
    }
    if (e->out == 255u)
    {
        return;
    }
    {
        const Trk_TensorDesc_t* t = &a->pack->tensors[e->out];

        if (!t->present)
        {
            return;
        }
        if (t->dtype == 1u)
        {
            snprintf(name, sizeof(name), "%02u_u8.bin", (u32_t)e->out);
            if (!dump(a->dir, name, ctx->buf[e->out].data, (size_t)t->bytes))
            {
                a->ok = FALSE;
            }
        }
        else if (a->qIn[e->out])
        {
            // 该张量随后被 Quantize 消费, 在此 (仍为 f32) 落盘
            snprintf(name, sizeof(name), "%02u_qin_f32.bin", (u32_t)e->out);
            if (!dump(a->dir, name, ctx->buf[e->out].data,
                      (size_t)t->c * t->h * t->w * 4u))
            {
                a->ok = FALSE;
            }
        }
        else if (a->f32All != 0u)
        {
            // FP32 扩展包逐节点 dump (TRK_DUMP_F32=1 开启): 按 op 序号命名 (buf 会被复用),
            // 形状取运行时 c*h*w; 坐标链当前行数另记为 "<op>_rows.txt"
            const Nnc_Tensor_t* ob = &ctx->buf[e->out];
            char extra[1024];
            FILE* fp;

            snprintf(name, sizeof(name), "op%02u_buf%02u_f32.bin", opIndex, (u32_t)e->out);
            if (!dump(a->dir, name, ob->data,
                      (size_t)ob->c * ob->h * ob->w * sizeof(f32_t)))
            {
                a->ok = FALSE;
                return;
            }
            snprintf(extra, sizeof(extra), "%s/op%02u_rows.txt", a->dir, opIndex);
            fp = fopen(extra, "w");
            if (fp != NULL)
            {
                fprintf(fp, "%u %u %u %u\n", ob->c, ob->h, ob->w, ctx->sparseNum);
                fclose(fp);
            }
            // 稀疏层/ToDense: 同时落当层坐标 (已在输入槽, 层后未翻转位置保持)
            if ((e->op >= TRK_OP_SPARSE_SUBM) && (e->op <= TRK_OP_SPARSE_FROM_DENSE))
            {
                snprintf(name, sizeof(name), "op%02u_coord_u16.bin", opIndex);
                if (!dump(a->dir, name, ctx->sparseCoordBuf[ctx->sparseSel ^ 1u],
                          (size_t)ctx->sparseNum * 2u * sizeof(u16_t)))
                {
                    a->ok = FALSE;
                }
            }
        }
    }
}

// 点云文件 → Nnc_Tensor_t (1,num,6); 失败返回 FALSE
static u8_t loadPoints(const char* path, Nnc_Tensor_t* input)
{
    FILE* f = fopen(path, "rb");
    long bytes;

    if (!f)
    {
        return FALSE;
    }
    if (fseek(f, 0, SEEK_END) || (bytes = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) ||
        (bytes % 24))
    {
        fclose(f);
        return FALSE;
    }
    free(input->data);
    input->data = malloc(bytes ? (size_t)bytes : 4u);
    if (!input->data)
    {
        fclose(f);
        return FALSE;
    }
    if (fread(input->data, 1u, (size_t)bytes, f) != (size_t)bytes)
    {
        fclose(f);
        return FALSE;
    }
    fclose(f);
    input->c = 1u;
    input->h = (u32_t)(bytes / 24);
    input->w = 6u;
    return TRUE;
}

int main(int argc, char** argv)
{
    Trk_Cfg_t cfg;
    Nnc_Tensor_t input;
    const Nnc_Ctx_t* ctx;
    Trk_ModelPack_t pack = {0};
    DumpArg_t dumpArg;
    u32_t core, i;
    u8_t detect;
    int rc = 1;

    if (argc < 5)
    {
        fprintf(stderr, "usage: quant_test pack points core out_dir [dets]\n");
        return 2;
    }
    core = (u32_t)strtoul(argv[3], NULL, 10);
    detect = (u8_t)(argc > 5);
    memset(&input, 0, sizeof(input));
    if (!loadPoints(argv[2], &input))
    {
        return 2;
    }
    Trk_CfgDefault(&cfg);
    cfg.coreNum = (u16_t)core;
    cfg.coreMask = 0u;
    if (!Trk_ModelPackLoad(argv[1], &pack))
    {
        fprintf(stderr, "quant_test: 包加载失败\n");
        goto done;
    }
    if (!Trk_ModelOpen(argv[1], &cfg))
    {
        fprintf(stderr, "quant_test: Open 失败\n");
        goto done;
    }
    dumpArg.pack = &pack;
    dumpArg.dir = argv[4];
    dumpArg.ok = TRUE;
    memset(dumpArg.qIn, 0, sizeof(dumpArg.qIn));
    for (i = 0u; i < pack.nOps; i++)
    {
        const Trk_OpEntry_t* e = &pack.ops[i];

        if ((e->op == TRK_OP_QUANTIZE) && (e->in[0] != 255u))
        {
            dumpArg.qIn[e->in[0]] = 1u;
        }
    }
    {
        const char* f32env = getenv("TRK_DUMP_F32");

        dumpArg.f32All = ((f32env != NULL) && (f32env[0] == '1')) ? 1u : 0u;
    }
    if ((pack.version == 2u) || (dumpArg.f32All != 0u))
    {
        Trk_ModelSetHook(dumpOp, &dumpArg);
    }
    if (!Trk_ModelExecute(&input, 1u))
    {
        ctx = Trk_ModelContext();
        fprintf(stderr, "quant_test: Execute Fault state=%d\n", ctx ? (int)ctx->state : -1);
        if ((argc > 6) && loadPoints(argv[6], &input) &&
            Trk_ModelExecute(&input, 1u))
        {
            // Fault 恢复: 下一正常帧在同一上下文上重新执行
            printf("RECOVER core=%u state=%d\n", core, (int)Trk_ModelContext()->state);
            rc = 0;
        }
        goto done;
    }
    // 图输入直接被 Quantize 消费时没有生产 op, 在 Execute 后落盘
    for (i = 0u; i < TRK_PACK_MAX_BUFS; i++)
    {
        const Trk_TensorDesc_t* t = &pack.tensors[i];

        if (pack.input[i] && dumpArg.qIn[i] && t->present)
        {
            char name[64];

            snprintf(name, sizeof(name), "%02u_qin_f32.bin", i);
            if (!dump(argv[4], name, Trk_ModelContext()->buf[i].data,
                      (size_t)t->c * t->h * t->w * 4u))
            {
                dumpArg.ok = FALSE;
            }
        }
    }
    if (!dumpArg.ok)
    {
        fprintf(stderr, "quant_test: dump 失败\n");
        goto done;
    }
    ctx = Trk_ModelContext();
    {
        u32_t out = 0u;
        for (i = 0u; i < NNC_NUM_BUF; i++)
        {
            if (pack.output[i])
            {
                out = i;
            }
        }
        if (detect)
        {
            Nnc_Det_t dets[NNC_MAX_DETS];
            u32_t n = Trk_ModelRun(input.data, input.h, dets, NNC_MAX_DETS);
            if (n == TRK_MODEL_FAILED || !dump(argv[4], "dets.bin", dets, n * sizeof(Nnc_Det_t)))
            {
                goto done;
            }
        }
        printf("PASS core=%u v=%u out=%u state=%d arena=%u tile=%lu\n", core, pack.version, out,
               (int)ctx->state, pack.arenaBytes, (unsigned long)ctx->ws.capacity);
    }
    if ((argc > 6) && (strcmp(argv[6], "reopen") == 0))
    {
        // 重复 Open/Close: 同一进程释放后重载同一 v2 包并再执行一帧
        Trk_ModelClose();
        if (!Trk_ModelOpen(argv[1], &cfg) || !Trk_ModelExecute(&input, 1u))
        {
            fprintf(stderr, "quant_test: 重复 Open/Close 失败\n");
            goto done;
        }
        printf("REOPEN core=%u state=%d\n", core, (int)Trk_ModelContext()->state);
    }
    rc = 0;
done:
    Trk_ModelClose();
    Trk_ModelPackRelease(&pack);
    free(input.data);
    return rc;
}
