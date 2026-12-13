#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nnc.h"

// nnc_pack_run: 跑 onnx_to_pack.py 生成的模型包, 用于 C 链路对拍 (host harness)
// 支持 op/seg/layer/slayer/tensor/shape/cinit/input/output/vfe/attn/pillar 行;
// decode 类 op 的调用按职责边界固定在 tracker/c (拿到 logits 之后), 本 harness 遇到即报错.

#define PK_MAX_OPS     (64u)
#define PK_MAX_LAYERS  (64u)
#define PK_MAX_SEGS    (256u)
#define PK_MAX_BUFS    (64u)
#define PK_MAX_SHAPES  (256u)
#define PK_MAX_FRONT   (4u)
#define PK_LINE_MAX    (512u)

typedef struct
{
    u32_t op;
    u32_t in[3];
    u32_t out;
    u32_t param;
} PkOp_t;

typedef struct
{
    char name[40];
    u32_t op, k, s, prepad, pad, relu, cin, cout, bufIn, bufOut, wSeg, bSeg;
} PkLayer_t;

typedef struct
{
    char name[40];
    u32_t op, k, s, pad, relu, subm, cin, cout, gridH, gridW;
    u32_t bufIn, bufCoord, bufOut, wSeg, bSeg;
} PkSparse_t;

typedef struct
{
    u32_t buf;
    char dtype[8];
    u32_t c, h, w, cap;
} PkTensor_t;

typedef struct
{
    u32_t opIdx, buf, c, h, w;
} PkShape_t;

typedef struct
{
    u32_t buf, seg, cnt;
} PkCinit_t;

typedef struct
{
    u32_t buf;
    char dtype[8];
} PkIo_t;

// 前置参数块: vfe 行与 attn 行共用 (attn 用 d/f/epsBits/seg[12], vfe 用 cin/cout/seg[0..1])
typedef struct
{
    u32_t idx;
    u32_t cin;               // vfe: cin; attn: d
    u32_t cout;              // vfe: cout; attn: f
    u32_t epsBits;           // attn: lnEps 的 f32 位模式 (cfg 里是十六进制文本)
    u32_t seg[12];           // attn: 12 个权重段; vfe: seg[0]=wSeg seg[1]=bSeg
} PkFront_t;

// pillar 行: pillarize 几何, 只用于与库的编译期常量核对 (算子本身读 NNC_PCR_*/NNC_VOXEL_*)
typedef struct
{
    u32_t gridX, gridY, maxPts;
    f32_t voxel[3], pcr[6];
} PkPillar_t;

static PkOp_t gOps[PK_MAX_OPS];
static PkLayer_t gLayers[PK_MAX_LAYERS];
static PkSparse_t gSparse[PK_MAX_LAYERS];
static PkTensor_t gTensors[PK_MAX_BUFS];
static PkShape_t gShapes[PK_MAX_SHAPES];
static PkCinit_t gCinits[PK_MAX_BUFS];
static PkIo_t gInputs[PK_MAX_BUFS];
static PkIo_t gOutputs[4];
static PkFront_t gVfe[PK_MAX_FRONT];
static PkFront_t gAttn[PK_MAX_FRONT];
static PkPillar_t gPillar;
static u32_t gNOps, gNLayers, gNSparse, gNTensors, gNShapes, gNCinits, gNInputs, gNOutputs;
static u32_t gNVfe, gNAttn, gNPillar;
static u32_t gSegOff[PK_MAX_SEGS];
static u32_t gSegCnt[PK_MAX_SEGS];

static f32_t* gWeights;
static Nnc_Ctx_t gCtx;
static void* gBufMem[PK_MAX_BUFS];
static u32_t gBufCap[PK_MAX_BUFS];
static int gBufU16[PK_MAX_BUFS];
static int gBufUsed[PK_MAX_BUFS];
static u8_t* gFileBytes;

// v2 typed 包: 字节偏移、logical tensor qparams、量化层/Concat 比例与 tile 计划
typedef struct
{
    u32_t present, dtype, c, h, w, bytes, offset, first, last, scaleBits, zeroPoint;
} PkT2_t;
typedef struct
{
    u32_t present, axis, multiplier, shift, scales;
} PkQL_t;
typedef struct
{
    u32_t present, n;
    long mult[3];
    long shift[3];
} PkQC_t;
static PkT2_t gT2[PK_MAX_BUFS];
static PkQL_t gQL[PK_MAX_LAYERS];
static PkQC_t gQC[PK_MAX_OPS];
static u32_t gSegDtype[PK_MAX_SEGS];
static u32_t gVersion, gArenaBytes, gQwsPos = 64u, gQwsCh = 8u, gQwsRed = 64u;
static u8_t* gArena;
static void* gQsMem;
static size_t gQsBytes;

/*____________________ function _____________________*/
static int pkFile(const char* path, u8_t** data, u32_t* bytes)
{
    FILE* fp = fopen(path, "rb");
    long n;

    *data = NULL;
    *bytes = 0u;
    if (fp == NULL)
    {
        return 0;
    }
    if ((fseek(fp, 0, SEEK_END) != 0) || ((n = ftell(fp)) < 0) || (fseek(fp, 0, SEEK_SET) != 0))
    {
        fclose(fp);
        return 0;
    }
    *data = (n > 0) ? (u8_t*)malloc((size_t)n) : NULL;
    if ((n > 0) && (*data == NULL))
    {
        fclose(fp);
        return 0;
    }
    if ((n > 0) && (fread(*data, 1u, (size_t)n, fp) != (size_t)n))
    {
        free(*data);
        *data = NULL;
        fclose(fp);
        return 0;
    }
    fclose(fp);
    *bytes = (u32_t)n;
    return 1;
}

static int pkInts(char** save, long* out, u32_t n)
{
    u32_t i;

    for (i = 0u; i < n; i++)
    {
        char* tok = strtok_r(NULL, " \t\r\n", save);

        if (tok == NULL)
        {
            return 0;
        }
        out[i] = strtol(tok, NULL, 10);
    }
    return 1;
}

static int pkParseCfg(const char* path)
{
    FILE* fp = fopen(path, "r");
    char line[PK_LINE_MAX];

    if (fp == NULL)
    {
        fprintf(stderr, "[pack] 无法打开 %s\n", path);
        return 0;
    }
    while (fgets(line, sizeof(line), fp) != NULL)
    {
        char* save = NULL;
        char* tok = strtok_r(line, " \t\r\n", &save);
        long v[16];

        if ((tok == NULL) || (tok[0] == '#'))
        {
            continue;
        }
        if ((strcmp(tok, "op") == 0) && (pkInts(&save, v, 7u) != 0))
        {
            if (gNOps >= PK_MAX_OPS) { fclose(fp); return 0; }
            gOps[gNOps].op = (u32_t)v[1];
            gOps[gNOps].in[0] = (u32_t)v[2];
            gOps[gNOps].in[1] = (u32_t)v[3];
            gOps[gNOps].in[2] = (u32_t)v[4];
            gOps[gNOps].out = (u32_t)v[5];
            gOps[gNOps].param = (u32_t)v[6];
            gNOps++;
        }
        else if ((strcmp(tok, "format") == 0) && (pkInts(&save, v, 1u) != 0))
        {
            gVersion = (u32_t)v[0];
        }
        else if ((strcmp(tok, "arena") == 0) && (pkInts(&save, v, 1u) != 0))
        {
            gArenaBytes = (u32_t)v[0];
        }
        else if ((strcmp(tok, "seg2") == 0) && (pkInts(&save, v, 5u) != 0))
        {
            if ((v[0] < 0) || (v[0] >= (long)PK_MAX_SEGS)) { fclose(fp); return 0; }
            gSegOff[v[0]] = (u32_t)v[1];
            gSegCnt[v[0]] = (u32_t)v[2];
            gSegDtype[v[0]] = (u32_t)v[4];
        }
        else if (strcmp(tok, "tensor2") == 0)
        {
            char* toks[11];
            u32_t k2;
            for (k2 = 0u; k2 < 11u; k2++)
            {
                toks[k2] = strtok_r(NULL, " \t\r\n", &save);
                if (toks[k2] == NULL) { fclose(fp); return 0; }
            }
            {
                long id = strtol(toks[0], NULL, 10);
                if ((id < 0) || (id >= (long)PK_MAX_BUFS)) { fclose(fp); return 0; }
                gT2[id].present = 1u;
                gT2[id].dtype = (u32_t)strtol(toks[1], NULL, 10);
                gT2[id].c = (u32_t)strtol(toks[2], NULL, 10);
                gT2[id].h = (u32_t)strtol(toks[3], NULL, 10);
                gT2[id].w = (u32_t)strtol(toks[4], NULL, 10);
                gT2[id].bytes = (u32_t)strtol(toks[5], NULL, 10);
                gT2[id].offset = (u32_t)strtol(toks[6], NULL, 10);
                gT2[id].first = (u32_t)strtol(toks[7], NULL, 10);
                gT2[id].last = (u32_t)strtol(toks[8], NULL, 10);
                gT2[id].scaleBits = (u32_t)strtoul(toks[9], NULL, 16);
                gT2[id].zeroPoint = (u32_t)strtol(toks[10], NULL, 10);
                if ((gNTensors <= (u32_t)id)) { gNTensors = (u32_t)id + 1u; }
            }
        }
        else if ((strcmp(tok, "qlayer") == 0) && (pkInts(&save, v, 5u) != 0))
        {
            if ((v[0] < 0) || (v[0] >= (long)PK_MAX_LAYERS)) { fclose(fp); return 0; }
            gQL[v[0]].present = 1u;
            gQL[v[0]].axis = (u32_t)v[1];
            gQL[v[0]].multiplier = (u32_t)v[2];
            gQL[v[0]].shift = (u32_t)v[3];
            gQL[v[0]].scales = (u32_t)v[4];
        }
        else if (strcmp(tok, "qconcat") == 0)
        {
            char* toks[7];
            long opi;
            u32_t k2;
            toks[0] = strtok_r(NULL, " \t\r\n", &save);
            if (toks[0] == NULL) { fclose(fp); return 0; }
            opi = strtol(toks[0], NULL, 10);
            if ((opi < 0) || (opi >= (long)PK_MAX_OPS)) { fclose(fp); return 0; }
            gQC[opi].present = 1u;
            for (k2 = 0u; k2 < 3u; k2++)
            {
                char* m = strtok_r(NULL, " \t\r\n", &save);
                char* r = strtok_r(NULL, " \t\r\n", &save);
                if ((m == NULL) || (r == NULL)) { break; }
                gQC[opi].mult[k2] = strtol(m, NULL, 10);
                gQC[opi].shift[k2] = strtol(r, NULL, 10);
            }
            gQC[opi].n = k2;
        }
        else if ((strcmp(tok, "seg") == 0) && (pkInts(&save, v, 3u) != 0))
        {
            if (v[0] < 0 || v[0] >= (long)PK_MAX_SEGS) { fclose(fp); return 0; }
            gSegOff[v[0]] = (u32_t)v[1];
            gSegCnt[v[0]] = (u32_t)v[2];
        }
        else if (strcmp(tok, "layer") == 0)
        {
            char* name = strtok_r(NULL, " \t\r\n", &save);

            if ((name == NULL) || (pkInts(&save, v, 12u) == 0) || gNLayers >= PK_MAX_LAYERS)
            {
                fclose(fp);
                return 0;
            }
            snprintf(gLayers[gNLayers].name, sizeof(gLayers[0].name), "%s", name);
            gLayers[gNLayers].op = (u32_t)v[0];
            gLayers[gNLayers].k = (u32_t)v[1];
            gLayers[gNLayers].s = (u32_t)v[2];
            gLayers[gNLayers].prepad = (u32_t)v[3];
            gLayers[gNLayers].pad = (u32_t)v[4];
            gLayers[gNLayers].relu = (u32_t)v[5];
            gLayers[gNLayers].cin = (u32_t)v[6];
            gLayers[gNLayers].cout = (u32_t)v[7];
            gLayers[gNLayers].bufIn = (u32_t)v[8];
            gLayers[gNLayers].bufOut = (u32_t)v[9];
            gLayers[gNLayers].wSeg = (u32_t)v[10];
            gLayers[gNLayers].bSeg = (u32_t)v[11];
            gNLayers++;
        }
        else if (strcmp(tok, "slayer") == 0)
        {
            char* name = strtok_r(NULL, " \t\r\n", &save);

            if ((name == NULL) || (pkInts(&save, v, 15u) == 0) || gNSparse >= PK_MAX_LAYERS)
            {
                fclose(fp);
                return 0;
            }
            snprintf(gSparse[gNSparse].name, sizeof(gSparse[0].name), "%s", name);
            gSparse[gNSparse].op = (u32_t)v[0];
            gSparse[gNSparse].k = (u32_t)v[1];
            gSparse[gNSparse].s = (u32_t)v[2];
            gSparse[gNSparse].pad = (u32_t)v[3];
            gSparse[gNSparse].relu = (u32_t)v[4];
            gSparse[gNSparse].subm = (u32_t)v[5];
            gSparse[gNSparse].cin = (u32_t)v[6];
            gSparse[gNSparse].cout = (u32_t)v[7];
            gSparse[gNSparse].gridH = (u32_t)v[8];
            gSparse[gNSparse].gridW = (u32_t)v[9];
            gSparse[gNSparse].bufIn = (u32_t)v[10];
            gSparse[gNSparse].bufCoord = (u32_t)v[11];
            gSparse[gNSparse].bufOut = (u32_t)v[12];
            gSparse[gNSparse].wSeg = (u32_t)v[13];
            gSparse[gNSparse].bSeg = (u32_t)v[14];
            gNSparse++;
        }
        else if (strcmp(tok, "tensor") == 0)
        {
            char* bufs = strtok_r(NULL, " \t\r\n", &save);
            char* dt = strtok_r(NULL, " \t\r\n", &save);
            long b;

            if ((bufs == NULL) || (dt == NULL) || (gNTensors >= 16u)) { fclose(fp); return 0; }
            b = strtol(bufs, NULL, 10);
            if ((b < 0) || (b >= 16) || (pkInts(&save, v, 4u) == 0)) { fclose(fp); return 0; }
            gTensors[gNTensors].buf = (u32_t)b;
            snprintf(gTensors[gNTensors].dtype, sizeof(gTensors[0].dtype), "%s", dt);
            gTensors[gNTensors].c = (u32_t)v[0];
            gTensors[gNTensors].h = (u32_t)v[1];
            gTensors[gNTensors].w = (u32_t)v[2];
            gTensors[gNTensors].cap = (u32_t)v[3];
            gNTensors++;
        }
        else if ((strcmp(tok, "shape") == 0) && (pkInts(&save, v, 5u) != 0))
        {
            if (gNShapes >= PK_MAX_SHAPES) { fclose(fp); return 0; }
            gShapes[gNShapes].opIdx = (u32_t)v[0];
            gShapes[gNShapes].buf = (u32_t)v[1];
            gShapes[gNShapes].c = (u32_t)v[2];
            gShapes[gNShapes].h = (u32_t)v[3];
            gShapes[gNShapes].w = (u32_t)v[4];
            gNShapes++;
        }
        else if ((strcmp(tok, "cinit") == 0) && (pkInts(&save, v, 3u) != 0))
        {
            if (gNCinits >= 16u) { fclose(fp); return 0; }
            gCinits[gNCinits].buf = (u32_t)v[0];
            gCinits[gNCinits].seg = (u32_t)v[1];
            gCinits[gNCinits].cnt = (u32_t)v[2];
            gNCinits++;
        }
        else if (strcmp(tok, "input") == 0)
        {
            char* bufs = strtok_r(NULL, " \t\r\n", &save);
            char* dt = strtok_r(NULL, " \t\r\n", &save);
            long b;

            if ((bufs == NULL) || (dt == NULL) || (gNInputs >= 16u)) { fclose(fp); return 0; }
            b = strtol(bufs, NULL, 10);
            if ((b < 0) || (b >= 16)) { fclose(fp); return 0; }
            gInputs[gNInputs].buf = (u32_t)b;
            snprintf(gInputs[gNInputs].dtype, sizeof(gInputs[0].dtype), "%s", dt);
            gNInputs++;
        }
        else if (strcmp(tok, "vfe") == 0)
        {
            // vfe <idx> <cin> <cout> <wSeg> <bSeg>
            if ((pkInts(&save, v, 5u) == 0) || (v[0] < 0) || (v[0] >= (long)PK_MAX_FRONT) ||
                (gNVfe >= PK_MAX_FRONT) || (v[3] < 0) || (v[4] < 0))
            {
                fclose(fp);
                return 0;
            }
            gVfe[gNVfe].idx = (u32_t)v[0];
            gVfe[gNVfe].cin = (u32_t)v[1];
            gVfe[gNVfe].cout = (u32_t)v[2];
            gVfe[gNVfe].seg[0] = (u32_t)v[3];
            gVfe[gNVfe].seg[1] = (u32_t)v[4];
            gNVfe++;
        }
        else if (strcmp(tok, "attn") == 0)
        {
            // attn <idx> <d> <f> <lnEpsHex> <12 个 seg>
            char* hex;

            if ((pkInts(&save, v, 3u) == 0) || (v[0] < 0) || (v[0] >= (long)PK_MAX_FRONT) ||
                (gNAttn >= PK_MAX_FRONT))
            {
                fclose(fp);
                return 0;
            }
            gAttn[gNAttn].idx = (u32_t)v[0];
            gAttn[gNAttn].cin = (u32_t)v[1];     // d
            gAttn[gNAttn].cout = (u32_t)v[2];    // f
            hex = strtok_r(NULL, " \t\r\n", &save);   // eps 是十六进制位模式, 不走 pkInts
            if (hex == NULL)
            {
                fclose(fp);
                return 0;
            }
            gAttn[gNAttn].epsBits = (u32_t)strtoul(hex, NULL, 16);
            if (pkInts(&save, v, 12u) == 0)
            {
                fclose(fp);
                return 0;
            }
            {
                u32_t s;

                for (s = 0u; s < 12u; s++)
                {
                    if (v[s] < 0)
                    {
                        fclose(fp);
                        return 0;
                    }
                    gAttn[gNAttn].seg[s] = (u32_t)v[s];
                }
            }
            gNAttn++;
        }
        else if (strcmp(tok, "pillar") == 0)
        {
            // pillar <gridX> <gridY> <voxelX> <voxelY> <voxelZ> <pcr0..5> <maxPts>
            char* tok2;
            int n = 0;

            (void)pkInts(&save, v, 2u);
            gPillar.gridX = (u32_t)v[0];
            gPillar.gridY = (u32_t)v[1];
            for (n = 0; n < 9; n++)
            {
                tok2 = strtok_r(NULL, " \t\r\n", &save);
                if (tok2 == NULL)
                {
                    fclose(fp);
                    return 0;
                }
                if (n < 3)
                {
                    gPillar.voxel[n] = strtof(tok2, NULL);
                }
                else
                {
                    gPillar.pcr[n - 3] = strtof(tok2, NULL);
                }
            }
            tok2 = strtok_r(NULL, " \t\r\n", &save);
            if (tok2 == NULL)
            {
                fclose(fp);
                return 0;
            }
            gPillar.maxPts = (u32_t)strtoul(tok2, NULL, 10);
            gNPillar++;
        }
        else if ((strcmp(tok, "output") == 0) && (pkInts(&save, v, 1u) != 0))
        {
            if (gNOutputs < 4u)
            {
                gOutputs[gNOutputs].buf = (u32_t)v[0];
                snprintf(gOutputs[gNOutputs].dtype, sizeof(gOutputs[0].dtype), "f32");
                gNOutputs++;
            }
        }
    }
    fclose(fp);
    return ((gNOps > 0u) && (gNTensors > 0u)) ? 1 : 0;
}

static int pkLoadWeights(const char* path)
{
    u32_t bytes = 0u;

    if (pkFile(path, &gFileBytes, &bytes) == 0)
    {
        return 0;
    }
    if ((bytes % 4u) != 0u)
    {
        free(gFileBytes);
        gFileBytes = NULL;
        return 0;
    }
    if (posix_memalign((void**)&gWeights, 64u, bytes ? bytes : 4u) != 0)
    {
        free(gFileBytes);
        gFileBytes = NULL;
        return 0;
    }
    memcpy(gWeights, gFileBytes, bytes);
    free(gFileBytes);
    gFileBytes = NULL;
    return 1;
}

static const f32_t* pkSeg(u32_t id, u32_t want)
{
    if ((id >= PK_MAX_SEGS) || (gSegCnt[id] != want))
    {
        return NULL;
    }
    if (gVersion == 2u)
    {
        return (const f32_t*)(const void*)(((const u8_t*)gWeights) + gSegOff[id]);
    }
    return gWeights + gSegOff[id];
}

static int pkAllocBufs(void)
{
    u32_t i;

    for (i = 0u; i < gNTensors; i++)
    {
        const PkTensor_t* t = &gTensors[i];
        u32_t elem = (strcmp(t->dtype, "u16") == 0) ? 2u : 4u;
        void* p = NULL;

        if (t->buf >= PK_MAX_BUFS)
        {
            return 0;
        }
        if (posix_memalign(&p, 64u, (size_t)t->cap * elem + 64u) != 0)
        {
            return 0;
        }
        memset(p, 0, (size_t)t->cap * elem + 64u);
        gBufMem[t->buf] = p;
        gBufU16[t->buf] = (strcmp(t->dtype, "u16") == 0) ? 1 : 0;
        gBufCap[t->buf] = t->cap;
        gBufUsed[t->buf] = 1;
        gCtx.buf[t->buf].data = (f32_t*)p;
        gCtx.buf[t->buf].cap = t->cap;
        if (gBufU16[t->buf] == 0)
        {
            gCtx.buf[t->buf].c = t->c;
            gCtx.buf[t->buf].h = t->h;
            gCtx.buf[t->buf].w = t->w;
        }
        else
        {
            gCtx.buf[t->buf].c = t->c;
            gCtx.buf[t->buf].h = t->h;
            gCtx.buf[t->buf].w = t->w;
        }
    }
    return 1;
}

static int pkFillParams(void)
{
    u32_t i;

    for (i = 0u; i < gNLayers; i++)
    {
        const PkLayer_t* ly = &gLayers[i];
        Nnc_ConvParam_t* p = &gCtx.param.conv[i];
        u64_t kk = (u64_t)ly->k * ly->k;
        u64_t wantW = (ly->op == (u32_t)NNC_OP_CONVTRANSPOSE2D) ?
                      ((u64_t)ly->cin * ly->cout * kk) : ((u64_t)ly->cout * ly->cin * kk);

        if ((ly->op != (u32_t)NNC_OP_CONV2D) && (ly->op != (u32_t)NNC_OP_CONVTRANSPOSE2D))
        {
            fprintf(stderr, "[pack] 层 %s op=%u 非 conv\n", ly->name, ly->op);
            return 0;
        }
        p->cin = ly->cin;
        p->cout = ly->cout;
        p->k = ly->k;
        p->s = ly->s;
        p->prepad = ly->prepad;
        p->pad = ly->pad;
        p->relu = (u8_t)ly->relu;
        p->w = pkSeg(ly->wSeg, (u32_t)wantW);
        p->b = pkSeg(ly->bSeg, ly->cout);
        if ((p->w == NULL) || (p->b == NULL))
        {
            fprintf(stderr, "[pack] 层 %s 权重段 %u/%u 不符\n", ly->name, ly->wSeg, ly->bSeg);
            return 0;
        }
    }
    for (i = 0u; i < gNSparse; i++)
    {
        const PkSparse_t* sp = &gSparse[i];
        Nnc_SparseParam_t* p = &gCtx.param.sparse[i];
        int isFb = ((sp->op == (u32_t)NNC_OP_SPARSE_FROM_DENSE) ||
                    (sp->op == (u32_t)NNC_OP_SPARSE_TO_DENSE));

        p->cin = sp->cin;
        p->cout = sp->cout;
        p->h = sp->gridH;
        p->w = sp->gridW;
        p->k = sp->k;
        p->s = sp->s;
        p->pad = sp->pad;
        p->relu = (u8_t)sp->relu;
        p->subm = (u8_t)sp->subm;
        if (isFb == 0)
        {
            u64_t wantW = (u64_t)sp->cout * sp->cin * 9u;
            p->wgt = pkSeg(sp->wSeg, (u32_t)wantW);
            p->bias = pkSeg(sp->bSeg, sp->cout);
            if ((p->wgt == NULL) || (p->bias == NULL))
            {
                fprintf(stderr, "[pack] 稀疏层 %s 权重段不符\n", sp->name);
                return 0;
            }
        }
        else
        {
            p->wgt = NULL;
            p->bias = NULL;
        }
    }
    for (i = 0u; i < gNVfe; i++)
    {
        const PkFront_t* fp = &gVfe[i];
        Nnc_VfeParam_t* p = &gCtx.param.vfe[fp->idx];

        if (fp->idx >= (u32_t)NNC_MAX_VFE_PARAM)
        {
            fprintf(stderr, "[pack] vfe 槽 %u 越界\n", fp->idx);
            return 0;
        }
        p->cin = fp->cin;
        p->cout = fp->cout;
        p->w = pkSeg(fp->seg[0], fp->cin * fp->cout);
        p->b = pkSeg(fp->seg[1], fp->cout);
        if ((p->w == NULL) || (p->b == NULL))
        {
            fprintf(stderr, "[pack] vfe %u 权重段 %u/%u 不符\n", fp->idx, fp->seg[0], fp->seg[1]);
            return 0;
        }
    }
    for (i = 0u; i < gNAttn; i++)
    {
        const PkFront_t* fp = &gAttn[i];
        Nnc_AttnParam_t* p = &gCtx.param.attn[fp->idx];
        const u32_t d = fp->cin;
        const u32_t f = fp->cout;
        const f32_t* seg[12];
        u32_t want[12];
        u32_t s;
        f32_t eps;

        if (fp->idx >= (u32_t)NNC_MAX_ATTN_PARAM)
        {
            fprintf(stderr, "[pack] attn 槽 %u 越界\n", fp->idx);
            return 0;
        }
        // 段长: wqkv 3d*d, bqkv 3d, wout d*d, bout d, ln1w d, ln1b d,
        //       wff1 f*d, bff1 f, wff2 d*f, bff2 d, ln2w d, ln2b d
        want[0] = 3u * d * d; want[1] = 3u * d; want[2] = d * d; want[3] = d;
        want[4] = d; want[5] = d; want[6] = f * d; want[7] = f;
        want[8] = d * f; want[9] = d; want[10] = d; want[11] = d;
        for (s = 0u; s < 12u; s++)
        {
            seg[s] = pkSeg(fp->seg[s], want[s]);
            if (seg[s] == NULL)
            {
                fprintf(stderr, "[pack] attn %u 权重段 %u (want %u) 不符\n", fp->idx, s, want[s]);
                return 0;
            }
        }
        // lnEps 以位模式存放, 按位还原 (与转换器写出的 f32 逐位相同)
        memcpy(&eps, &fp->epsBits, sizeof(eps));
        p->d = d;
        p->f = f;
        p->lnEps = eps;
        p->wqkv = seg[0]; p->bqkv = seg[1]; p->wout = seg[2]; p->bout = seg[3];
        p->ln1W = seg[4]; p->ln1B = seg[5]; p->wff1 = seg[6]; p->bff1 = seg[7];
        p->wff2 = seg[8]; p->bff2 = seg[9]; p->ln2W = seg[10]; p->ln2B = seg[11];
    }
    if (gNPillar != 0u)
    {
        // pillar 行的几何按 pack 覆盖本上下文的 ctx->geo (各支网格不同)
        if (!nnc_geo_set(&gCtx.geo, gPillar.gridX, gPillar.gridY, gPillar.maxPts,
                         gPillar.voxel, gPillar.pcr))
        {
            fprintf(stderr, "[pack] pillar 几何非法或超出静态容量 "
                            "(grid %ux%u voxel %g/%g/%g pcr %g..%g)\n",
                    gPillar.gridX, gPillar.gridY, (double)gPillar.voxel[0],
                    (double)gPillar.voxel[1], (double)gPillar.voxel[2],
                    (double)gPillar.pcr[0], (double)gPillar.pcr[3]);
            return 0;
        }
    }
    return 1;
}

static int pkFillOps(void)
{
    u32_t i;

    for (i = 0u; i < gNOps; i++)
    {
        const PkOp_t* o = &gOps[i];
        Nnc_OpEntry_t* e = &gCtx.ops[i];

        if (o->op > (u32_t)((gVersion == 2u) ? NNC_OP_DEQUANTIZE : NNC_OP_DECODE_NMS_ELLIPSE))
        {
            fprintf(stderr, "[pack] 未知 op %u\n", o->op);
            return 0;
        }
        // decode 类 op 的调用固定在 tracker/c (模型推理拿到 logits 之后), 本 harness 只到 logits
        if ((o->op == (u32_t)NNC_OP_DECODE_NMS) || (o->op == (u32_t)NNC_OP_DECODE_NMS_ELLIPSE))
        {
            fprintf(stderr, "[pack] op %u 是 decode 类算子: 其调用在 tracker/c, pack 只带权重与阈值\n",
                    o->op);
            return 0;
        }
        e->op = (Nnc_OpId_t)o->op;
        e->in[0] = (o->in[0] == 255u) ? NNC_BUF_NONE : (u16_t)o->in[0];
        e->in[1] = (o->in[1] == 255u) ? NNC_BUF_NONE : (u16_t)o->in[1];
        e->in[2] = (o->in[2] == 255u) ? NNC_BUF_NONE : (u16_t)o->in[2];
        e->out = (o->out == 255u) ? NNC_BUF_NONE : (u16_t)o->out;
        e->param = (u16_t)o->param;
    }
    gCtx.opNum = gNOps;
    return 1;
}

static int pkFillCinits(void)
{
    u32_t i;

    for (i = 0u; i < gNCinits; i++)
    {
        const PkCinit_t* c = &gCinits[i];
        const f32_t* src;
        u16_t* dst;
        u32_t j;

        if ((c->buf >= PK_MAX_BUFS) || (gBufU16[c->buf] == 0) ||
            ((src = pkSeg(c->seg, c->cnt)) == NULL))
        {
            fprintf(stderr, "[pack] cinit buf=%u seg=%u 不符\n", c->buf, c->seg);
            return 0;
        }
        dst = (u16_t*)gBufMem[c->buf];
        for (j = 0u; j < c->cnt; j++)
        {
            dst[j] = (u16_t)src[j];
        }
        gCtx.buf[c->buf].c = 1u;
        gCtx.buf[c->buf].h = c->cnt / 2u;
        gCtx.buf[c->buf].w = 2u;
    }
    return 1;
}

static int pkLoadInput(const char* path, long bufId, u32_t c, u32_t h, u32_t w)
{
    u32_t bytes = 0u;
    u8_t* data = NULL;
    u32_t b;
    u32_t need;

    if (path == NULL)
    {
        return 1;
    }
    if (pkFile(path, &data, &bytes) == 0)
    {
        fprintf(stderr, "[pack] 读输入失败 %s\n", path);
        return 0;
    }
    b = (bufId >= 0) ? (u32_t)bufId : gInputs[0].buf;
    if ((b >= PK_MAX_BUFS) || (gBufUsed[b] == 0))
    {
        free(data);
        return 0;
    }
    if ((u64_t)c * h * w > gBufCap[b])
    {
        fprintf(stderr, "[pack] 输入容量不足 (buf %u, %ux%ux%u, cap %u)\n", b, c, h, w, gBufCap[b]);
        free(data);
        return 0;
    }
    need = c * h * w * ((gBufU16[b] != 0) ? 2u : 4u);
    if (bytes != need)
    {
        fprintf(stderr, "[pack] 输入字节 %u != 期望 %u (buf %u, %ux%ux%u)\n", bytes, need, b, c, h, w);
        free(data);
        return 0;
    }
    memcpy(gBufMem[b], data, bytes);
    free(data);
    gCtx.buf[b].c = c;
    gCtx.buf[b].h = h;
    gCtx.buf[b].w = w;
    return 1;
}

static int pkDump(const char* path, u32_t b, int asU16)
{
    FILE* fp;
    u32_t n;

    if ((path == NULL) || (b >= PK_MAX_BUFS) || (gBufUsed[b] == 0))
    {
        return path == NULL;
    }
    n = gCtx.buf[b].c * gCtx.buf[b].h * gCtx.buf[b].w;
    if (n > gBufCap[b])
    {
        fprintf(stderr, "[pack] dump 越界 buf=%u n=%u cap=%u\n", b, n, gBufCap[b]);
        return 0;
    }
    fp = fopen(path, "wb");
    if (fp == NULL)
    {
        return 0;
    }
    if (asU16 != 0)
    {
        fwrite(gBufMem[b], 2u, n, fp);
    }
    else
    {
        fwrite(gBufMem[b], 4u, n, fp);
    }
    fclose(fp);
    return 1;
}

// meta_flat.txt: read v2 quant tile plan; loader must not guess defaults
static int pkLoadMetaPlan(const char* dir)
{
    char path[1024];
    FILE* fp;
    char line[512];

    snprintf(path, sizeof(path), "%s/meta_flat.txt", dir);
    fp = fopen(path, "r");
    if (fp == NULL)
    {
        return 0;
    }
    while (fgets(line, sizeof(line), fp) != NULL)
    {
        char key[64];
        double v;
        if (sscanf(line, "%63s %lf", key, &v) != 2)
        {
            continue;
        }
        if (strcmp(key, "qws_positions") == 0) { gQwsPos = (u32_t)v; }
        else if (strcmp(key, "qws_channels") == 0) { gQwsCh = (u32_t)v; }
        else if (strcmp(key, "qws_reduction") == 0) { gQwsRed = (u32_t)v; }
    }
    fclose(fp);
    return (gQwsPos && gQwsCh && gQwsRed) ? 1 : 0;
}

static const void* pkSegPtr(u32_t id)
{
    return (const void*)(((const u8_t*)gWeights) + gSegOff[id]);
}

// v2: typed logical tensors + qlayer/qconcat + shared arena + per-core tile
static int pkRunV2(const char* dir, const char* inFile, long inBuf, const char* outFile,
                   long outBuf)
{
    size_t shared, core;
    u32_t i, b;

    if (!gArenaBytes || (pkLoadMetaPlan(dir) == 0) ||
        (posix_memalign((void**)&gArena, 64u, gArenaBytes) != 0))
    {
        fprintf(stderr, "[pack] invalid v2 arena plan\n");
        return 0;
    }
    memset(gArena, 0, gArenaBytes);
    nnc_init(&gCtx);
    if (!pkFillOps() || !pkFillParams())
    {
        return 0;
    }
    for (i = 0u; i < gNLayers; i++)
    {
        const PkLayer_t* ly = &gLayers[i];
        const PkQL_t* ql = &gQL[i];
        const PkT2_t* ti = &gT2[ly->bufIn];
        const PkT2_t* to = &gT2[ly->bufOut];
        Nnc_QConvParam_t* p = &gCtx.param.qconv[i];
        u64_t wantW = (ly->op == (u32_t)NNC_OP_CONVTRANSPOSE2D) ?
                      ((u64_t)ly->cin * ly->cout * ly->k * ly->k) :
                      ((u64_t)ly->cout * ly->cin * ly->k * ly->k);

        if (!ql->present || !ti->present || !to->present ||
            (ly->wSeg >= PK_MAX_SEGS) || (gSegCnt[ly->wSeg] != wantW) ||
            (gSegDtype[ly->wSeg] != 2u) || (gSegDtype[ly->bSeg] != 3u) ||
            (gSegDtype[ql->multiplier] != 3u) || (gSegDtype[ql->shift] != 4u) ||
            (gSegDtype[ql->scales] != 0u) || (gSegCnt[ly->bSeg] != ly->cout) ||
            (gSegCnt[ql->multiplier] != ly->cout) || (gSegCnt[ql->shift] != ly->cout))
        {
            fprintf(stderr, "[pack] v2 layer %s quant seg mismatch\n", ly->name);
            return 0;
        }
        memset(p, 0, sizeof(*p));
        p->cin = ly->cin;
        p->cout = ly->cout;
        p->h = ti->h;
        p->w = ti->w;
        p->k = ly->k;
        p->stride = ly->s;
        p->pad = ly->pad;
        p->transposed = (u32_t)(ly->op == (u32_t)NNC_OP_CONVTRANSPOSE2D);
        p->zeroPoint = (int32_t)ti->zeroPoint;
        p->outZeroPoint = (int32_t)to->zeroPoint;
        p->relu = (u32_t)ly->relu;
        p->weight = (const int8_t*)pkSegPtr(ly->wSeg);
        p->bias = (const int32_t*)pkSegPtr(ly->bSeg);
        p->multiplier = (const int32_t*)pkSegPtr(ql->multiplier);
        p->shift = (const uint32_t*)pkSegPtr(ql->shift);
    }
    for (i = 0u; i < gNOps; i++)
    {
        if (gQC[i].present)
        {
            u32_t j;
            for (j = 0u; j < gQC[i].n && j < 3u; j++)
            {
                gCtx.param.qconcat[i].mult[j] = (int32_t)gQC[i].mult[j];
                gCtx.param.qconcat[i].shift[j] = (uint32_t)gQC[i].shift[j];
            }
        }
    }
    for (b = 0u; b < PK_MAX_BUFS; b++)
    {
        const PkT2_t* t = &gT2[b];
        Nnc_Tensor_t* tb = &gCtx.buf[b];
        if (!t->present)
        {
            continue;
        }
        tb->data = (f32_t*)(void*)(gArena + t->offset);
        tb->cap = t->c * t->h * t->w;
        tb->c = t->c;
        tb->h = t->h;
        tb->w = t->w;
        tb->dtype = t->dtype;
        memcpy(&tb->scale, &t->scaleBits, sizeof(tb->scale));
        tb->zeroPoint = t->zeroPoint;
        gBufMem[b] = tb->data;
        gBufCap[b] = tb->cap;
        gBufU16[b] = 0;
        gBufUsed[b] = 1;
    }
    gCtx.ws.positions = gQwsPos;
    gCtx.ws.channels = gQwsCh;
    gCtx.ws.reduction = gQwsRed;
    gCtx.ws.capacity = nnc_qworkspace_bytes(gQwsPos, gQwsCh, gQwsRed);
    shared = nnc_workspace_shared_bytes(&gCtx);
    core = nnc_workspace_core_bytes(&gCtx);
    if (!gCtx.ws.capacity || !core || (posix_memalign(&gQsMem, 64u, shared + core) != 0))
    {
        fprintf(stderr, "[pack] v2 workspace plan failed\n");
        return 0;
    }
    gQsBytes = shared + core;
    memset(gQsMem, 0, gQsBytes);
    if (!nnc_workspace_bind_shared(&gCtx, gQsMem) ||
        !nnc_workspace_bind_core(&gCtx, &gCtx.ws, (u8_t*)gQsMem + shared))
    {
        return 0;
    }
    {
        u32_t ib = (inBuf >= 0) ? (u32_t)inBuf : 0u;
        FILE* fp;
        long bytes;

        if ((inFile == NULL) || (ib >= PK_MAX_BUFS) || !gT2[ib].present || (gT2[ib].dtype != 0u))
        {
            fprintf(stderr, "[pack] v2 needs f32 input tensor\n");
            return 0;
        }
        fp = fopen(inFile, "rb");
        if (fp == NULL)
        {
            return 0;
        }
        if (fseek(fp, 0, SEEK_END) != 0 || (bytes = ftell(fp)) < 0 || (bytes % 24L))
        {
            fclose(fp);
            return 0;
        }
        fclose(fp);
        if (!pkLoadInput(inFile, (long)ib, 1u, (u32_t)(bytes / 24), 6u))
        {
            return 0;
        }
    }
    if (nnc_net_run(&gCtx) == FALSE)
    {
        fprintf(stderr, "[pack] v2 nnc_net_run failed (state=%d)\n", (int)gCtx.state);
        return 0;
    }
    {
        u32_t ob = (outBuf >= 0) ? (u32_t)outBuf
                                : ((gNOutputs > 0u) ? gOutputs[0].buf : gCtx.ops[gNOps - 1u].out);

        if (pkDump(outFile, ob, 0) == 0)
        {
            fprintf(stderr, "[pack] v2 output dump failed\n");
            return 0;
        }
        printf("[pack] v2 ok ops=%u layers=%u bufs=%u arena=%u ws_shared=%lu ws_core=%lu "
               "out_buf=%u shape=%ux%ux%u\n",
               gNOps, gNLayers, gNTensors, gArenaBytes, (unsigned long)shared,
               (unsigned long)core, ob, gCtx.buf[ob].c, gCtx.buf[ob].h, gCtx.buf[ob].w);
    }
    return 1;
}

int main(int argc, char** argv)
{
    const char* dir;
    char path[1024];
    long inBuf = -1;
    long outBuf = -1;
    long coordsBuf = -1;
    long coordsOutBuf = -1;
    const char* inFile = NULL;
    const char* coordsFile = NULL;
    const char* outFile = NULL;
    const char* coordsOutFile = NULL;
    long inShape[3] = { -1, -1, -1 };
    u32_t i;
    int ok;

    if (argc < 2)
    {
        fprintf(stderr, "用法: %s <pack_dir> [--in f] [--in-buf N] [--in-shape c,h,w]\n"
                        "       [--coords f] [--coords-buf N] [--out f] [--out-buf N]\n"
                        "       [--out-coords f] [--out-coords-buf N]\n", argv[0]);
        return 2;
    }
    dir = argv[1];
    for (i = 2u; i + 1u < (u32_t)argc; i += 2u)
    {
        if (strcmp(argv[i], "--in") == 0) { inFile = argv[i + 1u]; }
        else if (strcmp(argv[i], "--in-buf") == 0) { inBuf = strtol(argv[i + 1u], NULL, 10); }
        else if (strcmp(argv[i], "--coords") == 0) { coordsFile = argv[i + 1u]; }
        else if (strcmp(argv[i], "--coords-buf") == 0) { coordsBuf = strtol(argv[i + 1u], NULL, 10); }
        else if (strcmp(argv[i], "--out") == 0) { outFile = argv[i + 1u]; }
        else if (strcmp(argv[i], "--out-buf") == 0) { outBuf = strtol(argv[i + 1u], NULL, 10); }
        else if (strcmp(argv[i], "--out-coords") == 0) { coordsOutFile = argv[i + 1u]; }
        else if (strcmp(argv[i], "--out-coords-buf") == 0) { coordsOutBuf = strtol(argv[i + 1u], NULL, 10); }
        else if (strcmp(argv[i], "--in-shape") == 0)
        {
            if (sscanf(argv[i + 1u], "%ld,%ld,%ld", &inShape[0], &inShape[1], &inShape[2]) != 3)
            {
                fprintf(stderr, "[pack] --in-shape 须为 c,h,w\n");
                return 2;
            }
        }
        else
        {
            fprintf(stderr, "[pack] 未知参数 %s\n", argv[i]);
            return 2;
        }
    }
    snprintf(path, sizeof(path), "%s/trk_model.cfg", dir);
    if (pkParseCfg(path) == 0)
    {
        fprintf(stderr, "[pack] 解析 %s 失败\n", path);
        return 1;
    }
    snprintf(path, sizeof(path), "%s/weights.bin", dir);
    if (pkLoadWeights(path) == 0)
    {
        fprintf(stderr, "[pack] 读 %s 失败\n", path);
        return 1;
    }
    if (gVersion == 2u)
    {
        int rc = pkRunV2(dir, inFile, inBuf, outFile, outBuf);

        free(gArena);
        gArena = NULL;
        free(gQsMem);
        gQsMem = NULL;
        for (i = 0u; i < PK_MAX_BUFS; i++)
        {
            gBufMem[i] = NULL;
        }
        free(gWeights);
        return rc ? 0 : 1;
    }
    nnc_init_std(&gCtx);
    if ((pkAllocBufs() == 0) || (pkFillParams() == 0) || (pkFillOps() == 0) ||
        (pkFillCinits() == 0))
    {
        return 1;
    }
    if (inFile != NULL)
    {
        // --in-shape 显式给了形状就以它为准 (含 h=0 的空帧); 没给才用 tensor 行的默认形状
        const int explicit = (inShape[0] >= 0) && (inShape[1] >= 0) && (inShape[2] >= 0);
        u32_t b = (inBuf >= 0) ? (u32_t)inBuf : gInputs[0].buf;
        u32_t c = explicit ? (u32_t)inShape[0] : gCtx.buf[b].c;
        u32_t h = explicit ? (u32_t)inShape[1] : gCtx.buf[b].h;
        u32_t w = explicit ? (u32_t)inShape[2] : gCtx.buf[b].w;

        if (pkLoadInput(inFile, (long)b, c, h, w) == 0)
        {
            return 1;
        }
    }
    if (coordsFile != NULL)
    {
        u32_t b;
        u32_t bytes = 0u;
        u8_t* data = NULL;

        if (coordsBuf >= 0)
        {
            b = (u32_t)coordsBuf;
        }
        else
        {
            b = 16u;
            for (i = 0u; i < gNTensors; i++)
            {
                if (strcmp(gTensors[i].dtype, "u16") == 0)
                {
                    b = gTensors[i].buf;
                    break;
                }
            }
        }
        if ((b >= PK_MAX_BUFS) || (pkFile(coordsFile, &data, &bytes) == 0) || (gBufU16[b] == 0))
        {
            fprintf(stderr, "[pack] 读 coords 失败或 buf 非 u16\n");
            free(data);
            return 1;
        }
        if (bytes > gBufCap[b] * 2u)
        {
            free(data);
            return 1;
        }
        memcpy(gBufMem[b], data, bytes);
        free(data);
        gCtx.buf[b].c = 1u;
        gCtx.buf[b].h = bytes / 4u;
        gCtx.buf[b].w = 2u;
    }
    // 形状由 tensor 行预置; 卷积/拼接/稀疏输出由 net_run 运行时推导并回写
    ok = nnc_net_run(&gCtx);
    if (ok == FALSE)
    {
        fprintf(stderr, "[pack] nnc_net_run 失败 (state=%d)\n", (int)gCtx.state);
        return 1;
    }
    {
        u32_t ob = (outBuf >= 0) ? (u32_t)outBuf :
                   ((gNOutputs > 0u) ? gOutputs[0].buf : gCtx.ops[gNOps - 1u].out);
        u32_t cb = (coordsOutBuf >= 0) ? (u32_t)coordsOutBuf : 255u;

        if (pkDump(outFile, ob, 0) == 0)
        {
            fprintf(stderr, "[pack] 输出 dump 失败\n");
            return 1;
        }
        if (coordsOutFile != NULL)
        {
            if (cb != 255u)
            {
                if (pkDump(coordsOutFile, cb, 1) == 0)
                {
                    fprintf(stderr, "[pack] 坐标 dump 失败\n");
                    return 1;
                }
            }
            else if (gCtx.sparseHasCoord != 0u)
            {
                // 稀疏链输出坐标在 sparseCoordBuf[sparseSel ^ 1]
                const u16_t* cp = gCtx.sparseCoordBuf[(u32_t)gCtx.sparseSel ^ 1u];
                FILE* fp = fopen(coordsOutFile, "wb");

                if (fp == NULL)
                {
                    return 1;
                }
                fwrite(cp, 2u, (size_t)gCtx.sparseNum * 2u, fp);
                fclose(fp);
            }
        }
        printf("[pack] ok ops=%u layers=%u slayers=%u out_buf=%u shape=%ux%ux%u\n",
               gNOps, gNLayers, gNSparse, ob, gCtx.buf[ob].c, gCtx.buf[ob].h, gCtx.buf[ob].w);
    }
    for (i = 0u; i < PK_MAX_BUFS; i++)
    {
        free(gBufMem[i]);
        gBufMem[i] = NULL;
    }
    free(gWeights);
    return 0;
}
