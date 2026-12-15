#include "trk_model_pack.h"
#include "nnc.h"
#include "trk_postprocess.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <math.h>
#include <limits.h>

// 生产包解析: 每行精确匹配, 扩展描述必须完整; legacy 不借未知行隐式兼容
#define PACK_LINE_MAX (1024u)
#define PACK_TOK_MAX (32u)

static u8_t pkU(const char* s, u32_t* out, int base)
{
    char* end;
    unsigned long long v;

    if ((s == NULL) || (*s == '-') || (*s == '+'))
    {
        return FALSE;
    }
    errno = 0;
    v = strtoull(s, &end, base);
    if ((errno != 0) || (end == s) || (*end != '\0') || (v > UINT_MAX))
    {
        return FALSE;
    }
    *out = (u32_t)v;
    return TRUE;
}

static u8_t pkD(const char* s, f64_t* out)
{
    char* end;

    errno = 0;
    *out = strtod(s, &end);
    return ((errno == 0) && (end != s) && (*end == '\0') && isfinite(*out)) ? TRUE : FALSE;
}

static u8_t pkS(const char* s, s32_t* out)
{
    char* end;
    long long v;

    if ((s == NULL) || (*s == '+'))
    {
        return FALSE;
    }
    errno = 0;
    v = strtoll(s, &end, 10);
    if ((errno != 0) || (end == s) || (*end != '\0') || (v < (long long)S32_MIN) ||
        (v > (long long)S32_MAX))
    {
        return FALSE;
    }
    *out = (s32_t)v;
    return TRUE;
}

// 量化档 token (qtensor/slayer_q): u8=0, s8=1, u16=2, s16=3 (Nnc_QDType_t)
static u32_t pkQTypeCode(const char* s)
{
    if (strcmp(s, "u8") == 0)
    {
        return 0u;
    }
    if (strcmp(s, "s8") == 0)
    {
        return 1u;
    }
    if (strcmp(s, "u16") == 0)
    {
        return 2u;
    }
    if (strcmp(s, "s16") == 0)
    {
        return 3u;
    }
    return 99u;
}

static u32_t pkQBytes(u32_t qtype)
{
    return (qtype >= 2u) ? 2u : 1u;
}

static s32_t pkQMin(u32_t qtype)
{
    if (qtype == 1u)
    {
        return (s32_t)S8_MIN;
    }
    if (qtype == 3u)
    {
        return (s32_t)S16_MIN;
    }
    return 0;
}

static s32_t pkQMax(u32_t qtype)
{
    if (qtype == 1u)
    {
        return (s32_t)S8_MAX;
    }
    if (qtype == 2u)
    {
        return (s32_t)U16_MAX;
    }
    if (qtype == 3u)
    {
        return (s32_t)S16_MAX;
    }
    return (s32_t)U8_MAX;
}

// qseg/slayer_q 引用 seg 的 dtype 码 (与 v2 seg2 DTYPES 同源): s8=2, s32=3, u32=4
static u32_t pkSegDTypeToken(const char* s)
{
    if (strcmp(s, "s8") == 0)
    {
        return 2u;
    }
    if (strcmp(s, "s32") == 0)
    {
        return 3u;
    }
    if (strcmp(s, "u32") == 0)
    {
        return 4u;
    }
    return 99u;
}

static u32_t pkSegElem(u32_t dtype)
{
    return (dtype == 2u) ? 1u : 4u;
}

static u32_t pkTokens(char* line, char** t)
{
    char* save = NULL;
    char* s = strtok_r(line, " \t\r\n", &save);
    u32_t n = 0u;

    while ((s != NULL) && (*s != '#'))
    {
        if (n == PACK_TOK_MAX)
        {
            return PACK_TOK_MAX;
        }
        t[n++] = s;
        s = strtok_r(NULL, " \t\r\n", &save);
    }
    return n;
}

static u8_t pkNums(char** t, u32_t start, u32_t n, u32_t* v)
{
    u32_t i;

    for (i = 0u; i < n; i++)
    {
        if (!pkU(t[start + i], &v[i], 10))
        {
            return FALSE;
        }
    }
    return TRUE;
}

static u8_t pkBuf(u32_t b)
{
    return ((b < TRK_PACK_MAX_BUFS) || (b == TRK_PACK_BUF_NONE)) ? TRUE : FALSE;
}

// 稀疏坐标槽: 普通 buf / NONE / PILLAR (首层取本帧柱表)
static u8_t pkCoordBuf(u32_t b)
{
    return ((b < TRK_PACK_MAX_BUFS) || (b == TRK_PACK_BUF_NONE) ||
            (b == TRK_PACK_BUF_PILLAR)) ? TRUE : FALSE;
}

static u8_t pkParseCfg(const char* path, Trk_ModelPack_t* p)
{
    FILE* fp = fopen(path, "r");
    char line[PACK_LINE_MAX];
    u8_t opSeen[TRK_PACK_MAX_OPS] = {0}, segSeen[TRK_PACK_MAX_SEGS] = {0};
    u32_t i;
    u8_t ok = TRUE;

    if (fp == NULL)
    {
        return FALSE;
    }
    while (ok && (fgets(line, sizeof(line), fp) != NULL))
    {
        char* t[PACK_TOK_MAX];
        u32_t n, v[16], j;

        if ((strchr(line, '\n') == NULL) && !feof(fp))
        {
            ok = FALSE;
            break;
        }
        n = pkTokens(line, t);
        if (n == 0u)
        {
            continue;
        }
        ok = FALSE;
        if ((strcmp(t[0], "format") == 0) && n == 2u && pkU(t[1], &v[0], 10))
        {
            if (p->version || v[0] != 2u || p->nOps || p->nSegs) break;
            p->version = 2u;
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "arena") == 0) && n == 2u && pkU(t[1], &v[0], 10))
        {
            if (p->version != 2u || p->arenaBytes || !v[0] || v[0] % 64u) break;
            p->arenaBytes = v[0];
            ok = TRUE;
        }
        else if ((strcmp(t[0], "scratch") == 0) && (n == 6u) && pkNums(t, 1u, 5u, v))
        {
            Trk_ScratchDesc_t* s;
            if (p->version != 2u || v[0] != 0u || p->nScratch >= TRK_PACK_MAX_SCRATCH) break;
            s = &p->scratch[p->nScratch++];
            s->present = 1u;
            s->bytes = v[1];
            s->first = v[2];
            s->last = v[3];
            s->offset = v[4];
            ok = TRUE;
        }
        else if ((strcmp(t[0], "alias") == 0) && (n == 3u) && pkNums(t, 1u, 2u, v))
        {
            if (p->version != 2u || v[0] >= TRK_PACK_MAX_BUFS || v[1] >= TRK_PACK_MAX_BUFS ||
                v[0] == v[1] || p->nAlias >= TRK_PACK_MAX_ALIAS) break;
            p->alias[p->nAlias].present = 1u;
            p->alias[p->nAlias].dst = (u8_t)v[0];
            p->alias[p->nAlias].src = (u8_t)v[1];
            p->nAlias++;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "alias_concat") == 0) && (n >= 5u) && (n <= 6u) &&
                 pkNums(t, 1u, n - 1u, v))
        {
            // alias_concat <dst> <n> <src0..2>: 量化 concat 就地复用声明 (n = 源个数)
            Trk_AliasConcatDesc_t* a;

            if (p->version != 2u || p->nAliasConcat >= TRK_PACK_MAX_ALIAS_CONCAT ||
                v[0] >= TRK_PACK_MAX_BUFS || v[1] < 2u || v[1] > 3u || v[1] != (n - 3u))
            {
                break;
            }
            a = &p->aliasConcat[p->nAliasConcat];
            a->present = 1u;
            a->dst = (u8_t)v[0];
            a->n = (u8_t)v[1];
            for (j = 0u; j < v[1]; j++)
            {
                if (v[2u + j] >= TRK_PACK_MAX_BUFS || v[2u + j] == v[0])
                {
                    goto bad;
                }
                a->src[j] = (u8_t)v[2u + j];
            }
            p->nAliasConcat++;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "seg2") == 0) && n == 6u && pkNums(t, 1u, 5u, v))
        {
            Trk_SegDesc_t* s;
            if (p->version != 2u || v[0] >= TRK_PACK_MAX_SEGS || segSeen[v[0]] || !v[2]) break;
            s = &p->segs[v[0]];
            s->off = v[1]; s->cnt = v[2]; s->bytes = v[3]; s->dtype = v[4];
            segSeen[v[0]] = 1u;
            if (p->nSegs <= v[0]) p->nSegs = v[0]+1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "tensor2") == 0) && n == 12u && pkNums(t, 1u, 9u, v) &&
                 pkU(t[10], &v[10], 16) && pkU(t[11], &v[11], 10))
        {
            Trk_TensorDesc_t* b;
            if (p->version != 2u || v[0] >= TRK_PACK_MAX_BUFS || p->tensors[v[0]].present) break;
            b = &p->tensors[v[0]];
            b->present = 1u; b->dtype = v[1]; b->c = v[2]; b->h = v[3]; b->w = v[4];
            b->bytes = v[5]; b->offset = v[6]; b->first = v[7]; b->last = v[8];
            b->scaleBits = v[10]; b->zeroPoint = v[11];
            b->cap = b->c*b->h*b->w;
            p->nTensors++;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "qlayer") == 0) && n == 6u && pkNums(t, 1u, 5u, v))
        {
            Trk_QuantLayer_t* q;
            if (v[0] >= TRK_PACK_MAX_LAYERS || p->quant[v[0]].present) break;
            q = &p->quant[v[0]];
            q->present=1u; q->axis=v[1]; q->multiplier=v[2]; q->shift=v[3]; q->scales=v[4];
            if (p->version != 2u)
            {
                p->extended = 1u;
            }
            ok = TRUE;
        }
        else if ((strcmp(t[0], "qseg") == 0) && (n == 5u) && pkU(t[1], &v[0], 10) &&
                 pkU(t[2], &v[1], 10) && pkU(t[3], &v[2], 10))
        {
            u32_t sd = pkSegDTypeToken(t[4]);

            if ((p->version == 2u) || (v[0] >= TRK_PACK_MAX_SEGS) || segSeen[v[0]] ||
                (v[2] == 0u) || (sd < 2u) || (sd > 4u) ||
                ((u64_t)v[1] + (u64_t)v[2] * pkSegElem(sd) > 0xFFFFFFFFull))
            {
                break;
            }
            p->segs[v[0]].off = v[1];
            p->segs[v[0]].cnt = v[2];
            p->segs[v[0]].dtype = sd;
            p->segs[v[0]].bytes = v[2] * pkSegElem(sd);
            segSeen[v[0]] = 1u;
            if (p->nSegs <= v[0])
            {
                p->nSegs = v[0] + 1u;
            }
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "qtensor") == 0) && (n == 9u) && pkU(t[1], &v[0], 10) &&
                 pkU(t[3], &v[1], 10) && pkU(t[4], &v[2], 10) && pkU(t[5], &v[3], 10) &&
                 pkU(t[6], &v[4], 10) && pkU(t[7], &v[5], 16))
        {
            Trk_TensorDesc_t* b;
            s32_t zp = 0;
            u32_t qt = pkQTypeCode(t[2]);

            if ((p->version == 2u) || (v[0] >= TRK_PACK_MAX_BUFS) || p->tensors[v[0]].present ||
                (qt > 3u) || !pkS(t[8], &zp) || !v[1] || !v[2] || !v[3] || !v[4] ||
                ((u64_t)v[1] * v[2] * v[3] > (u64_t)v[4]) || (v[4] > 16777216u) ||
                ((u64_t)v[1] * v[2] * v[3] * pkQBytes(qt) > 0xFFFFFFFFull) ||
                (zp < pkQMin(qt)) || (zp > pkQMax(qt)))
            {
                break;
            }
            b = &p->tensors[v[0]];
            b->present = 1u;
            b->u16 = 0u;
            b->dtype = 1u;
            b->qtype = qt;
            b->c = v[1];
            b->h = v[2];
            b->w = v[3];
            b->cap = v[4];
            b->bytes = v[1] * v[2] * v[3] * pkQBytes(qt);
            b->offset = 0u;
            b->first = 0u;
            b->last = 0u;
            b->scaleBits = v[5];
            b->zeroPoint = (u32_t)zp;
            p->nTensors++;
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "slayer_q") == 0) && (n == 6u) && pkU(t[1], &v[0], 10) &&
                 pkU(t[3], &v[1], 10) && pkU(t[4], &v[2], 10) && pkU(t[5], &v[3], 10))
        {
            u32_t qt = pkQTypeCode(t[2]);

            if ((p->version == 2u) || (v[0] >= p->nSparse) || (qt > 3u) ||
                p->sparse[v[0]].hasQ)
            {
                break;
            }
            p->sparse[v[0]].hasQ = 1u;
            p->sparse[v[0]].qtype = qt;
            p->sparse[v[0]].multSeg = v[1];
            p->sparse[v[0]].shiftSeg = v[2];
            p->sparse[v[0]].scalesSeg = v[3];
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "qconcat") == 0) && (n >= 4u) && (n <= 8u) && ((n % 2u) == 0u))
        {
            // qconcat <op序号> <mult> <shift> ...: 每个输入一组, 1..3 组
            Trk_QuantConcat_t* q;
            if (p->version != 2u || !pkU(t[1], &v[0], 10) || v[0] >= TRK_PACK_MAX_OPS ||
                p->qconcat[v[0]].present) break;
            q = &p->qconcat[v[0]];
            q->present = 1u;
            q->n = (n - 2u) / 2u;
            for (j = 0u; j < q->n; j++)
            {
                // multiplier 为正 s32, shift 为 0..62 的 u32; 零值或超界即拒绝
                if (!pkU(t[2u + 2u * j], &v[1], 10) || !pkU(t[3u + 2u * j], &v[2], 10) ||
                    v[1] == 0u || v[1] > 2147483647u || v[2] > 62u)
                {
                    goto bad;
                }
                q->mult[j] = (s32_t)v[1];
                q->shift[j] = v[2];
            }
            ok = TRUE;
        }
        else if ((strcmp(t[0], "op") == 0) && (n == 8u) && pkNums(t, 1u, 7u, v))
        {
            Trk_OpEntry_t* e;
            if ((v[0] >= TRK_PACK_MAX_OPS) || opSeen[v[0]] || (v[1] > (p->version == 2u ? TRK_OP_SCATTER_U8 : TRK_OP_DECODE_NMS_ELLIPSE)) ||
                !pkBuf(v[2]) || !pkCoordBuf(v[3]) || !pkBuf(v[4]) || !pkBuf(v[5]) || (v[6] >= 255u))
            {
                break;
            }
            e = &p->ops[v[0]];
            e->op = (u8_t)v[1];
            e->in[0] = (u8_t)v[2];
            e->in[1] = (u8_t)v[3];
            e->in[2] = (u8_t)v[4];
            e->out = (u8_t)v[5];
            e->param = (u8_t)v[6];
            opSeen[v[0]] = 1u;
            if (p->nOps <= v[0])
            {
                p->nOps = v[0] + 1u;
            }
            ok = TRUE;
        }
        else if ((strcmp(t[0], "seg") == 0) && (n == 4u) && pkNums(t, 1u, 3u, v))
        {
            if (p->version == 2u || (v[0] >= TRK_PACK_MAX_SEGS) || segSeen[v[0]] || (v[2] == 0u))
            {
                break;
            }
            if (v[2] > (UINT_MAX / 4u))
            {
                break;
            }
            p->segs[v[0]].off = v[1];
            p->segs[v[0]].cnt = v[2];
            p->segs[v[0]].dtype = 0u;
            p->segs[v[0]].bytes = v[2] * 4u;
            segSeen[v[0]] = 1u;
            if (p->nSegs <= v[0])
            {
                p->nSegs = v[0] + 1u;
            }
            ok = TRUE;
        }
        else if ((strcmp(t[0], "layer") == 0) && (n == 14u) && pkNums(t, 2u, 12u, v))
        {
            Trk_LayerDesc_t* l;
            if ((p->nLayers >= TRK_PACK_MAX_LAYERS) || (strlen(t[1]) >= TRK_PACK_KEY_MAX) || (v[0] > 255u) ||
                (v[5] > 1u) || !pkBuf(v[8]) || !pkBuf(v[9]) || (v[10] >= TRK_PACK_MAX_SEGS) ||
                (v[11] >= TRK_PACK_MAX_SEGS))
            {
                break;
            }
            for (j = 0u; j < p->nLayers; j++)
            {
                if (strcmp(p->layers[j].name, t[1]) == 0)
                {
                    goto bad;
                }
            }
            l = &p->layers[p->nLayers++];
            strcpy(l->name, t[1]);
            l->op = (u8_t)v[0];
            l->k = v[1];
            l->s = v[2];
            l->prepad = v[3];
            l->pad = v[4];
            l->relu = (u8_t)v[5];
            l->cin = v[6];
            l->cout = v[7];
            l->bufIn = (u8_t)v[8];
            l->bufOut = (u8_t)v[9];
            l->wSeg = (u8_t)v[10];
            l->bSeg = (u8_t)v[11];
            ok = TRUE;
        }
        else if ((strcmp(t[0], "slayer") == 0) && (n == 17u) && pkNums(t, 2u, 15u, v) &&
                 pkCoordBuf(v[11]))
        {
            Trk_SparseDesc_t* s;
            if ((p->nSparse >= NNC_MAX_SPARSE_PARAM) || (strlen(t[1]) >= TRK_PACK_KEY_MAX) ||
                ((v[11] == TRK_PACK_BUF_PILLAR) && (v[10] == TRK_PACK_BUF_NONE)))
            {
                break;   // PILLAR 坐标要求首层确有特征输入
            }
            for (j = 0u; j < p->nSparse; j++)
            {
                if (strcmp(p->sparse[j].name, t[1]) == 0)
                {
                    goto bad;
                }
            }
            s = &p->sparse[p->nSparse++];
            strcpy(s->name, t[1]);
            s->op = v[0];
            s->k = v[1];
            s->s = v[2];
            s->pad = v[3];
            s->relu = v[4];
            s->subm = v[5];
            s->cin = v[6];
            s->cout = v[7];
            s->gridH = v[8];
            s->gridW = v[9];
            s->bufIn = v[10];
            s->bufCoord = v[11];
            s->bufOut = v[12];
            s->wSeg = v[13];
            s->bSeg = v[14];
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "tensor") == 0) && (n == 7u) && pkU(t[1], &v[0], 10) &&
                 pkNums(t, 3u, 4u, &v[1]))
        {
            Trk_TensorDesc_t* b;
            if ((v[0] >= TRK_PACK_MAX_BUFS) || p->tensors[v[0]].present ||
                ((strcmp(t[2], "f32") != 0) && (strcmp(t[2], "u16") != 0)))
            {
                break;
            }
            b = &p->tensors[v[0]];
            b->present = 1u;
            b->u16 = (u8_t)(strcmp(t[2], "u16") == 0);
            b->c = v[1];
            b->h = v[2];
            b->w = v[3];
            b->cap = v[4];
            p->nTensors++;
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "shape") == 0) && (n == 6u) && pkNums(t, 1u, 5u, v))
        {
            Trk_ShapeDesc_t* s;
            if ((v[0] >= TRK_PACK_MAX_SHAPES) || p->shapes[v[0]].present || (v[1] >= TRK_PACK_MAX_BUFS))
            {
                break;
            }
            s = &p->shapes[v[0]];
            s->present = 1u;
            s->buf = v[1];
            s->c = v[2];
            s->h = v[3];
            s->w = v[4];
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "cinit") == 0) && (n == 4u) && pkNums(t, 1u, 3u, v))
        {
            if ((v[0] >= TRK_PACK_MAX_BUFS) || p->cinits[v[0]].present)
            {
                break;
            }
            p->cinits[v[0]].present = 1u;
            p->cinits[v[0]].seg = v[1];
            p->cinits[v[0]].cnt = v[2];
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "input") == 0) && (n == 3u) && pkU(t[1], &v[0], 10))
        {
            if ((v[0] >= TRK_PACK_MAX_BUFS) || p->input[v[0]])
            {
                break;
            }
            if (strcmp(t[2], "f32") == 0)
            {
                p->input[v[0]] = 1u;
            }
            else if (strcmp(t[2], "u16") == 0)
            {
                p->input[v[0]] = 2u;
            }
            else if ((p->version != 2u) && (strcmp(t[2], "u8") == 0))
            {
                p->input[v[0]] = 3u;
            }
            else if ((p->version != 2u) && (strcmp(t[2], "s8") == 0))
            {
                p->input[v[0]] = 4u;
            }
            else if ((p->version != 2u) && (strcmp(t[2], "u16q") == 0))
            {
                p->input[v[0]] = 5u;
            }
            else if ((p->version != 2u) && (strcmp(t[2], "s16") == 0))
            {
                p->input[v[0]] = 6u;
            }
            else
            {
                break;
            }
            p->nInputs++;
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "output") == 0) && (n == 2u) && pkU(t[1], &v[0], 10))
        {
            if ((v[0] >= TRK_PACK_MAX_BUFS) || p->output[v[0]])
            {
                break;
            }
            p->output[v[0]] = 1u;
            p->nOutputs++;
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "vfe") == 0) && (n == 6u) && pkNums(t, 1u, 5u, v))
        {
            Trk_FrontDesc_t* f;
            if ((v[0] >= TRK_PACK_MAX_FRONT) || p->vfe[v[0]].present)
            {
                break;
            }
            f = &p->vfe[v[0]];
            f->present = 1u;
            f->cin = v[1];
            f->cout = v[2];
            f->seg[0] = v[3];
            f->seg[1] = v[4];
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "attn") == 0) && (n == 17u) && pkNums(t, 1u, 3u, v))
        {
            Trk_FrontDesc_t* f;
            if ((v[0] >= TRK_PACK_MAX_FRONT) || p->attn[v[0]].present)
            {
                break;
            }
            f = &p->attn[v[0]];
            f->present = 1u;
            f->cin = v[1];
            f->cout = v[2];
            if (!pkU(t[4], &f->epsBits, 16) || !pkNums(t, 5u, 12u, f->seg))
            {
                break;
            }
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "pillar") == 0) && ((n == 13u) || (n == 14u)) &&
                 pkNums(t, 1u, 2u, v) && pkU(t[12], &v[2], 10))
        {
            if (p->pillar.present)
            {
                break;
            }
            p->pillar.present = 1u;
            p->pillar.gridX = v[0];
            p->pillar.gridY = v[1];
            p->pillar.maxPts = v[2];
            // 第 14 字段 maxPillars 可选: 缺省 512; 0 与超编译期上限都拒绝
            if (n == 14u)
            {
                if (!pkU(t[13], &p->pillar.maxPillars, 10) ||
                    (p->pillar.maxPillars == 0u) ||
                    (p->pillar.maxPillars > NNC_MAX_PILLARS))
                {
                    break;
                }
            }
            else
            {
                p->pillar.maxPillars = NNC_MAX_PILLARS_DEFAULT;
            }
            for (j = 0u; j < 9u; j++)
            {
                f64_t d;
                if (!pkD(t[3u + j], &d) || !isfinite((f32_t)d))
                {
                    goto bad;
                }
                if (j < 3u)
                {
                    p->pillar.voxel[j] = (f32_t)d;
                }
                else
                {
                    p->pillar.pcr[j - 3u] = (f32_t)d;
                }
            }
            p->extended = 1u;
            ok = TRUE;
        }
        else if ((strcmp(t[0], "geometry") == 0) && ((n == 13u) || (n == 14u)) &&
                 pkNums(t, 1u, 3u, v))
        {
            // geometry <gridH> <gridW> <maxPts> <voxelX> <voxelY> <voxelZ> <pcr0..5> [maxPillars]
            // gridH = y 向格数 (scatter H), gridW = x 向格数 (scatter W)
            // 第 14 字段 maxPillars 可选: 缺省 512 (与 pillar 行同语义, 两行同给须一致)
            if (p->geometry.present)
            {
                break;
            }
            p->geometry.present = 1u;
            p->geometry.gridH = v[0];
            p->geometry.gridW = v[1];
            p->geometry.maxPts = v[2];
            if (n == 14u)
            {
                if (!pkU(t[13], &p->geometry.maxPillars, 10) ||
                    (p->geometry.maxPillars == 0u) ||
                    (p->geometry.maxPillars > NNC_MAX_PILLARS))
                {
                    break;
                }
            }
            else
            {
                p->geometry.maxPillars = NNC_MAX_PILLARS_DEFAULT;
            }
            for (j = 0u; j < 9u; j++)
            {
                f64_t d;
                if (!pkD(t[4u + j], &d) || !isfinite((f32_t)d))
                {
                    goto bad;
                }
                if (j < 3u)
                {
                    p->geometry.voxel[j] = (f32_t)d;
                }
                else
                {
                    p->geometry.pcr[j - 3u] = (f32_t)d;
                }
            }
            p->extended = 1u;
            ok = TRUE;
        }
    }
    if (ferror(fp))
    {
        ok = FALSE;
    }
    fclose(fp);
    if (!ok || !p->nOps)
    {
        return FALSE;
    }
    for (i = 0u; i < p->nOps; i++)
    {
        if (!opSeen[i])
        {
            return FALSE;
        }
    }
    for (i = 0u; i < p->nSegs; i++)
    {
        if (!segSeen[i])
        {
            return FALSE;
        }
    }
    return TRUE;
bad:
    fclose(fp);
    return FALSE;
}

static u8_t pkParseMeta(const char* path, Trk_ModelPack_t* p)
{
    FILE* fp = fopen(path, "r");
    char line[PACK_LINE_MAX];
    u8_t named = 0u;

    if (fp == NULL)
    {
        return FALSE;
    }
    while (fgets(line, sizeof(line), fp) != NULL)
    {
        char* t[PACK_TOK_MAX];
        u32_t n, i;
        if ((strchr(line, '\n') == NULL) && !feof(fp))
        {
            goto bad;
        }
        n = pkTokens(line, t);
        Trk_Scalar_t* sc;
        if (!n)
        {
            continue;
        }
        if (strcmp(t[0], "pack_name") == 0)
        {
            if (named || (n != 2u))
            {
                goto bad;
            }
            named = 1u;
            continue;
        }
        if (strcmp(t[0], "weights_sha256") == 0)
        {
            if (p->weightsSha[0] || (n != 2u) || (strlen(t[1]) != 64u) ||
                (strspn(t[1], "0123456789abcdef") != 64u))
            {
                goto bad;
            }
            strcpy(p->weightsSha, t[1]);
            continue;
        }
        if ((n < 2u) || (n > 7u) || (strlen(t[0]) >= TRK_PACK_KEY_MAX) ||
            (p->nScalars >= TRK_PACK_SCALAR_MAX))
        {
            goto bad;
        }
        for (i = 0u; i < p->nScalars; i++)
        {
            if (strcmp(p->scalars[i].key, t[0]) == 0)
            {
                goto bad;
            }
        }
        {
            static const struct
            {
                const char* key;
                u8_t count;
            } keys[] = {{"quant_math_version", 1u}, {"arena_bytes", 1u}, {"pack_version", 1u},    {"weights_bytes", 1u}, {"weights_f32", 1u},
                        {"n_ops", 1u},           {"n_segs", 1u},        {"n_layers", 1u},
                        {"n_slayers", 1u},       {"n_bufs", 1u},        {"conv_time_ms", 1u},
                        {"qws_positions", 1u},   {"qws_channels", 1u},  {"qws_reduction", 1u},
                        {"input_shape", 3u},     {"output_shape", 3u},  {"grid", 3u},
                        {"voxel", 3u},           {"pcr", 6u},           {"max_pts_pillar", 1u},
                        {"vfe_cin", 1u},         {"vfe_cout", 1u},      {"attn_d", 1u},
                        {"attn_f", 1u},          {"attn_ln_eps", 1u},   {"dec_h", 1u},
                        {"dec_w", 1u},           {"dec_hm", 1u},        {"dec_post_max", 1u},
                        {"dec_score_thres", 1u}, {"dec_x_step", 1u},    {"dec_y_step", 1u},
                        {"dec_x_min", 1u},       {"dec_y_min", 1u},     {"dec_limit_min", 2u},
                        {"dec_limit_max", 2u},   {"ell_thresh", 1u},    {"ell_len", 1u},
                        {"ell_wid", 1u},         {"ell_min_speed", 1u}, {"ell_fallback_r", 1u}};
            u32_t key;
            for (key = 0u; key < sizeof(keys) / sizeof(keys[0]); key++)
            {
                if (strcmp(t[0], keys[key].key) == 0)
                {
                    break;
                }
            }
            if ((key == sizeof(keys) / sizeof(keys[0])) || (n != keys[key].count + 1u))
            {
                goto bad;
            }
        }
        sc = &p->scalars[p->nScalars++];
        strcpy(sc->key, t[0]);
        sc->n = (u8_t)(n - 1u);
        for (i = 1u; i < n; i++)
        {
            if (!pkD(t[i], &sc->v[i - 1u]))
            {
                goto bad;
            }
        }
    }
    if (ferror(fp))
    {
        goto bad;
    }
    fclose(fp);
    return TRUE;
bad:
    fclose(fp);
    return FALSE;
}

static u8_t pkMetaEq(const Trk_ModelPack_t* p, const char* key, u32_t want, u8_t required)
{
    f64_t v;
    if (!Trk_ModelPackGet(p, key, 0u, &v))
    {
        return required ? FALSE : TRUE;
    }
    return (v == (f64_t)want) ? TRUE : FALSE;
}

static u8_t pkSeg(const Trk_ModelPack_t* p, u32_t s, u64_t want)
{
    return ((s < p->nSegs) && (p->segs[s].dtype == 0u) && (want <= UINT_MAX) &&
            (p->segs[s].cnt == want))
               ? TRUE
               : FALSE;
}

// 量化段引用: dtype 码与元素数匹配且字节区间在 weights 内 (v1 qseg 与 v2 seg2 同口径)
static u8_t pkQSeg(const Trk_ModelPack_t* p, u32_t s, u32_t dtype, u64_t want)
{
    return ((s < p->nSegs) && (p->segs[s].dtype == dtype) && (want <= UINT_MAX) &&
            (p->segs[s].cnt == want) &&
            ((u64_t)p->segs[s].off + (u64_t)p->segs[s].cnt * pkSegElem(dtype) <=
             (u64_t)p->weightsBytes))
               ? TRUE
               : FALSE;
}

// SHA256 只校验离线权重完整性, 不修改文件也不把 hash 当签名
static u32_t pkRor(u32_t x, u32_t n)
{
    return (x >> n) | (x << (32u - n));
}

static void pkSha(const u8_t* data, u32_t bytes, char out[65])
{
    static const u32_t k[64] = {0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
                                0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
                                0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
                                0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
                                0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
                                0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
                                0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
                                0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
                                0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
                                0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
                                0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    u32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    u64_t blocks = ((u64_t)bytes + 9u + 63u) / 64u, b;
    u32_t i;
    for (b = 0u; b < blocks; b++)
    {
        u32_t w[64] = {0}, v[8], a, c, d, e, f, g, j, q;
        for (i = 0u; i < 64u; i++)
        {
            u64_t pos = b * 64u + i;
            u8_t octet = 0u;
            if (pos < bytes)
            {
                octet = data[pos];
            }
            else if (pos == bytes)
            {
                octet = 0x80u;
            }
            else if (pos >= blocks * 64u - 8u)
            {
                octet = (u8_t)(((u64_t)bytes * 8u) >> ((blocks * 64u - 1u - pos) * 8u));
            }
            w[i / 4u] |= (u32_t)octet << (24u - 8u * (i % 4u));
        }
        for (i = 16u; i < 64u; i++)
        {
            u32_t s0 = pkRor(w[i - 15u], 7u) ^ pkRor(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            u32_t s1 = pkRor(w[i - 2u], 17u) ^ pkRor(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        memcpy(v, h, sizeof(v));
        a = v[0];
        c = v[1];
        d = v[2];
        e = v[3];
        f = v[4];
        g = v[5];
        j = v[6];
        q = v[7];
        for (i = 0u; i < 64u; i++)
        {
            u32_t s1 = pkRor(f, 6u) ^ pkRor(f, 11u) ^ pkRor(f, 25u);
            u32_t t1 = q + s1 + ((f & g) ^ ((~f) & j)) + k[i] + w[i];
            u32_t s0 = pkRor(a, 2u) ^ pkRor(a, 13u) ^ pkRor(a, 22u);
            u32_t t2 = s0 + ((a & c) ^ (a & d) ^ (c & d));
            q = j;
            j = g;
            g = f;
            f = e + t1;
            e = d;
            d = c;
            c = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += c;
        h[2] += d;
        h[3] += e;
        h[4] += f;
        h[5] += g;
        h[6] += j;
        h[7] += q;
    }
    for (i = 0u; i < 8u; i++)
    {
        snprintf(&out[i * 8u], 9u, "%08x", h[i]);
    }
}

// 解析运行时几何: geometry 行 > pillar 行 > 编译期默认 (200x80); 与 meta 标量逐项一致, 且不超静态容量
static u8_t pkGeomResolve(Trk_ModelPack_t* p)
{
    Trk_GeoDesc_t g;
    const f32_t vx[3] = {NNC_VOXEL_X, NNC_VOXEL_Y, NNC_VOXEL_Z};
    const f32_t pc[6] = {NNC_PCR_MIN_X, NNC_PCR_MIN_Y, NNC_PCR_MIN_Z,
                         NNC_PCR_MAX_X, NNC_PCR_MAX_Y, NNC_PCR_MAX_Z};
    u32_t i;
    f64_t v;

    memset(&g, 0, sizeof(g));
    if (p->extended && p->geometry.present)
    {
        g = p->geometry;
    }
    else if (p->extended && p->pillar.present)
    {
        // 旧扩展包只有 pillar 行: gridX = x 向格 (W), gridY = y 向格 (H)
        g.gridW = p->pillar.gridX;
        g.gridH = p->pillar.gridY;
        g.maxPts = p->pillar.maxPts;
        g.maxPillars = p->pillar.maxPillars;
        memcpy(g.voxel, p->pillar.voxel, sizeof(g.voxel));
        memcpy(g.pcr, p->pillar.pcr, sizeof(g.pcr));
        g.present = 1u;
    }
    else
    {
        // legacy 旧包: 保持历史行为 (柱上限 = 编译期 3096, 容量 Fault 可触发);
        // 新导出扩展包的 pillar/geometry 行不写 maxPillars 时才落缺省 512
        g.gridW = NNC_GRID_X;
        g.gridH = NNC_GRID_Y;
        g.maxPts = NNC_MAX_PTS_PILLAR;
        g.maxPillars = NNC_MAX_PILLARS;
        memcpy(g.voxel, vx, sizeof(g.voxel));
        memcpy(g.pcr, pc, sizeof(g.pcr));
        g.present = 1u;
    }
    // 同时给出 geometry 与 pillar 行时, 两者必须描述同一几何
    if (p->extended && p->geometry.present && p->pillar.present)
    {
        if ((p->pillar.gridX != g.gridW) || (p->pillar.gridY != g.gridH) ||
            (p->pillar.maxPts != g.maxPts) ||
            (p->pillar.maxPillars != p->geometry.maxPillars) ||
            (memcmp(p->pillar.voxel, g.voxel, sizeof(g.voxel)) != 0) ||
            (memcmp(p->pillar.pcr, g.pcr, sizeof(g.pcr)) != 0))
        {
            return FALSE;
        }
    }
    // 静态容量: 网格不超过编译期 cell 上限与单轴上限; 柱上限不超编译期绝对上限
    if (!g.gridW || !g.gridH || (g.gridW > NNC_MAX_GRID_X) || (g.gridH > NNC_MAX_GRID_Y) ||
        ((u64_t)g.gridW * g.gridH > NNC_MAX_CELLS) || !g.maxPts || (g.maxPts > NNC_MAX_PTS_PILLAR) ||
        !g.maxPillars || (g.maxPillars > NNC_MAX_PILLARS))
    {
        return FALSE;
    }
    // meta 与解析结果必须一致 (转换器从同一 cfg 写 meta)
    for (i = 0u; i < 3u; i++)
    {
        if (!Trk_ModelPackGet(p, "voxel", i, &v) || ((f32_t)v != g.voxel[i]))
        {
            return FALSE;
        }
    }
    for (i = 0u; i < 6u; i++)
    {
        if (!Trk_ModelPackGet(p, "pcr", i, &v) || ((f32_t)v != g.pcr[i]))
        {
            return FALSE;
        }
    }
    if (!pkMetaEq(p, "max_pts_pillar", g.maxPts, TRUE) ||
        !Trk_ModelPackGet(p, "grid", 0u, &v) || (v != (f64_t)g.gridW) ||
        !Trk_ModelPackGet(p, "grid", 1u, &v) || (v != (f64_t)g.gridH))
    {
        return FALSE;
    }
    p->geo = g;
    return TRUE;
}

static u8_t pkTypedSeg(const Trk_ModelPack_t* p, u32_t id, u32_t dtype, u64_t count)
{
    return id < p->nSegs && p->segs[id].dtype == dtype && p->segs[id].cnt == count;
}

// 显式别名声明: 仅用于跳过该对张量的"同时活跃不得重叠"检查, 规则本身另行校验
static u8_t pkAliasDeclared(const Trk_ModelPack_t* p, u32_t a, u32_t b)
{
    u32_t i, k;

    for (i = 0u; i < p->nAlias; i++)
    {
        if (((u32_t)p->alias[i].dst == a && (u32_t)p->alias[i].src == b) ||
            ((u32_t)p->alias[i].dst == b && (u32_t)p->alias[i].src == a))
        {
            return TRUE;
        }
    }
    for (i = 0u; i < p->nAliasConcat; i++)
    {
        const Trk_AliasConcatDesc_t* c = &p->aliasConcat[i];

        for (k = 0u; k < c->n; k++)
        {
            if (((u32_t)c->dst == a && (u32_t)c->src[k] == b) ||
                ((u32_t)c->dst == b && (u32_t)c->src[k] == a))
            {
                return TRUE;
            }
        }
    }
    return FALSE;
}

static u8_t pkValidateV2(Trk_ModelPack_t* p)
{
    u32_t i, j, used[TRK_PACK_MAX_LAYERS] = {0}, fusedOps = 0u;
    u8_t defined[TRK_PACK_MAX_BUFS] = {0};
    u8_t consumed[TRK_PACK_MAX_BUFS] = {0};
    char hash[65];
    pkSha((const u8_t*)p->weights, p->weightsBytes, hash);
    if (strcmp(hash,p->weightsSha) || !p->arenaBytes || p->arenaBytes > 64u*1024u*1024u ||
        !pkMetaEq(p,"pack_version",2u,TRUE) || !pkMetaEq(p,"quant_math_version",1u,TRUE) ||
        !pkMetaEq(p,"arena_bytes",p->arenaBytes,TRUE) || !pkMetaEq(p,"weights_bytes",p->weightsBytes,TRUE) ||
        !pkMetaEq(p,"n_ops",p->nOps,TRUE) || !pkMetaEq(p,"n_layers",p->nLayers,TRUE) ||
        !pkMetaEq(p,"n_segs",p->nSegs,TRUE) || !pkMetaEq(p,"n_bufs",p->nTensors,TRUE) ||
        p->nSparse || p->nInputs != 1u || p->nOutputs != 1u) return FALSE;
    {
        // 量化 conv 的 tile 工作区计划: 写入包内, loader 校验可计算, 板端不猜默认
        f64_t v;
        u32_t pos, ch, red;
        if (!Trk_ModelPackGet(p,"qws_positions",0u,&v) || v<1. || v>256. ||
            !Trk_ModelPackGet(p,"qws_channels",0u,&v) || v<1. || v>64. ||
            !Trk_ModelPackGet(p,"qws_reduction",0u,&v) || v<1. || v>256.) return FALSE;
        (void)Trk_ModelPackGet(p,"qws_positions",0u,&v); pos=(u32_t)v;
        (void)Trk_ModelPackGet(p,"qws_channels",0u,&v);  ch=(u32_t)v;
        (void)Trk_ModelPackGet(p,"qws_reduction",0u,&v); red=(u32_t)v;
        if (!nnc_qworkspace_bytes(pos, ch, red)) return FALSE;
    }
    for (i=0;i<p->nSegs;++i) {
        const Trk_SegDesc_t* s=&p->segs[i];
        u32_t elem=(s->dtype==1u || s->dtype==2u) ? 1u : 4u;
        if (s->dtype>4u || s->off%64u || (u64_t)s->cnt*elem != s->bytes ||
            (u64_t)s->off+s->bytes > p->weightsBytes) return FALSE;
        for (j=0;j<i;++j) if (s->off < (u64_t)p->segs[j].off+p->segs[j].bytes &&
            p->segs[j].off < (u64_t)s->off+s->bytes) return FALSE;
    }
    for (i=0;i<TRK_PACK_MAX_BUFS;++i) {
        const Trk_TensorDesc_t* t=&p->tensors[i];
        f32_t scale;
        if (!t->present) { if (p->input[i] || p->output[i]) return FALSE; continue; }
        memcpy(&scale,&t->scaleBits,4u);
        if (t->dtype>1u || !t->c || !t->h || !t->w || t->c>65535u || t->h>65535u || t->w>65535u ||
            (u64_t)t->c*t->h*t->w*(t->dtype==0u?4u:1u)!=t->bytes || t->offset%64u ||
            (u64_t)t->offset+t->bytes > p->arenaBytes || t->first>t->last || t->last>p->nOps+1u ||
            !isfinite(scale) || scale<=0.f || t->zeroPoint>255u ||
            (t->dtype==0u && (scale!=1.f || t->zeroPoint))) return FALSE;
        if (p->input[i]) { if (t->first!=0u || t->dtype!=0u) return FALSE; defined[i]=1u; }
        for (j=0;j<i;++j) {
            const Trk_TensorDesc_t* u=&p->tensors[j];
            if (u->present && t->first<=u->last && u->first<=t->last &&
                t->offset<(u64_t)u->offset+u->bytes && u->offset<(u64_t)t->offset+t->bytes &&
                !pkAliasDeclared(p,i,j)) return FALSE;
        }
    }
    // 别名规则: 仅允许 Quantize 的 f32 输入 → u8 输出同址, 且写入恰在源寿命终点
    for (i=0;i<p->nAlias;++i) {
        u32_t d=p->alias[i].dst, s=p->alias[i].src, k, qops=0u;
        const Trk_TensorDesc_t* td=&p->tensors[d];
        const Trk_TensorDesc_t* ts=&p->tensors[s];
        if (!td->present || !ts->present || p->input[s] || td->dtype!=1u || ts->dtype!=0u ||
            td->c!=ts->c || td->h!=ts->h || td->w!=ts->w || td->bytes>ts->bytes ||
            td->offset!=ts->offset || td->first!=ts->last) return FALSE;
        for (k=0;k<p->nOps;++k) {
            const Trk_OpEntry_t* e=&p->ops[k];
            if (e->op==TRK_OP_QUANTIZE && e->in[0]==s && e->out==d) qops++;
        }
        if (qops!=1u) return FALSE;
        for (k=0;k<i;++k) {
            if (p->alias[k].dst==d || p->alias[k].src==d ||
                p->alias[k].dst==s || p->alias[k].src==s) return FALSE;
        }
    }
    // concat 就地复用规则: dst 为 u8 concat 输出, 覆盖各 u8 输入按通道顺序的连续区间,
    // 各输入寿命恰在 dst 出生时结束; 只允许声明处, 且该 concat 边必须存在
    for (i=0;i<p->nAliasConcat;++i) {
        const Trk_AliasConcatDesc_t* a=&p->aliasConcat[i];
        const Trk_TensorDesc_t* td=&p->tensors[a->dst];
        const Trk_OpEntry_t* e;
        u32_t k, csum=0u, bsum=0u, prefix=0u, opIdx;
        if (!a->present || a->n<2u || a->n>3u || !td->present || p->input[a->dst] ||
            td->dtype!=1u || td->first==0u) return FALSE;
        for (k=0;k<a->n;++k) {
            u32_t sb=a->src[k], q;
            const Trk_TensorDesc_t* ts=&p->tensors[sb];
            if (sb>=TRK_PACK_MAX_BUFS || sb==a->dst || !ts->present || p->input[sb] ||
                ts->dtype!=1u || ts->h!=td->h || ts->w!=td->w || ts->last!=td->first ||
                ts->offset!=(u64_t)td->offset+prefix) return FALSE;
            csum+=ts->c; bsum+=ts->bytes; prefix+=ts->bytes;
            for (q=0;q<k;++q) if (a->src[q]==sb) return FALSE;
            for (q=0;q<i;++q) {
                const Trk_AliasConcatDesc_t* b=&p->aliasConcat[q];
                u32_t r;
                if (b->dst==a->dst) return FALSE;
                for (r=0;r<b->n;++r) if (b->src[r]==sb || b->dst==sb) return FALSE;
            }
            for (q=0;q<p->nAlias;++q) {
                if (p->alias[q].dst==sb || p->alias[q].src==sb ||
                    p->alias[q].dst==a->dst || p->alias[q].src==a->dst) return FALSE;
            }
        }
        if (csum!=td->c || bsum!=td->bytes || prefix!=td->bytes) return FALSE;
        opIdx=td->first-1u;
        if (opIdx>=p->nOps) return FALSE;
        e=&p->ops[opIdx];
        if (e->op!=TRK_OP_CONCAT || e->out!=a->dst || e->param) return FALSE;
        for (k=0;k<3u;++k) {
            u32_t want=(k<a->n)?a->src[k]:TRK_PACK_BUF_NONE;
            if (e->in[k]!=want) return FALSE;
        }
        if (!p->qconcat[opIdx].present || p->qconcat[opIdx].n!=a->n) return FALSE;
    }
    // 融合终检: 融合后 VFE 输出不得再被独立 Quantize 消费 (同一条边只允许一种形态)
    if (fusedOps) {
        for (i=0;i<p->nOps;++i) {
            if (p->ops[i].op==TRK_OP_QUANTIZE && p->ops[i].in[0]==p->ops[1].out) return FALSE;
        }
    }
    // scratch: arena 内共享 attention 工作区, 与任何活跃张量不得重叠
    if (p->nScratch) {
        const Trk_ScratchDesc_t* s=&p->scratch[0];
        u32_t attnOps=0u, attnSlot=0u;
        if (!s->present || !s->bytes || (s->offset%TRK_PACK_ALIGN) || s->first>s->last ||
            s->last>p->nOps+1u || (u64_t)s->offset+s->bytes>p->arenaBytes) return FALSE;
        for (i=0;i<p->nOps;++i) if (p->ops[i].op==TRK_OP_ATTENTION) { attnOps++; attnSlot=i+1u; }
        if (attnOps!=1u || s->first>attnSlot || s->last<attnSlot) return FALSE;
        for (i=0;i<TRK_PACK_MAX_BUFS;++i) {
            const Trk_TensorDesc_t* t=&p->tensors[i];
            if (!t->present) continue;
            if (t->first<=s->last && s->first<=t->last &&
                s->offset<(u64_t)t->offset+t->bytes && t->offset<(u64_t)s->offset+s->bytes) return FALSE;
        }
    }
    if (!pkGeomResolve(p) || !p->vfe[0].present || !p->attn[0].present ||
        !pkTypedSeg(p,p->vfe[0].seg[0],0u,384u) || !pkTypedSeg(p,p->vfe[0].seg[1],0u,32u)) return FALSE;
    {
        const u32_t want[12]={3072u,96u,1024u,32u,32u,32u,1024u,32u,1024u,32u,32u,32u};
        for (j=0;j<12u;++j) if (!pkTypedSeg(p,p->attn[0].seg[j],0u,want[j])) return FALSE;
    }
    for (i=0;i<p->nOps;++i) {
        const Trk_OpEntry_t* e=&p->ops[i];
        const Trk_TensorDesc_t* in=&p->tensors[e->in[0]];
        const Trk_TensorDesc_t* out=e->out==255u ? NULL : &p->tensors[e->out];
        if (e->in[0]==255u) return FALSE;
        for (j=0;j<3u;++j) {
            u32_t b=e->in[j];
            if (b!=255u && (!defined[b] || p->tensors[b].first>i+1u || p->tensors[b].last<i+1u)) return FALSE;
            if (b!=255u) consumed[b]=1u;
        }
        if (out && (!out->present || out->first>i+1u || out->last<i+1u)) return FALSE;
        if (i<4u) {
            u8_t fused3=(u8_t)((i==3u) && (e->op==TRK_OP_SCATTER_U8));
            if ((fused3==0u) && (e->op!=i)) return FALSE;
            if (e->param || in->dtype ||
                (fused3!=0u ? ((out==NULL) || (out->dtype!=1u)) : (out && out->dtype))) return FALSE;
            if ((i==0u && (e->out!=255u || in->c!=1u || in->w!=6u)) ||
                (i==1u && (!out || out->c!=32u || out->h<NNC_ATTN_MAX_M || out->h>65535u ||
                           out->w!=1u)) ||
                (i==2u && e->out!=e->in[0]) ||
                (i==3u && (!out || out->c!=32u || out->h!=(u32_t)p->geo.gridH ||
                           out->w!=(u32_t)p->geo.gridW))) return FALSE;
            // 融合仅允许 Scatter→Quantize 这一条边: 输入必须是 op1 (VFE) 的输出
            if ((fused3!=0u) && (e->in[0]!=p->ops[1].out)) return FALSE;
            fusedOps += (u32_t)fused3;
        } else if (e->op==TRK_OP_QUANTIZE || e->op==TRK_OP_DEQUANTIZE) {
            if (!out || e->param || in->c!=out->c || in->h!=out->h || in->w!=out->w ||
                in->dtype!=(e->op==TRK_OP_QUANTIZE?0u:1u) || out->dtype!=(e->op==TRK_OP_QUANTIZE?1u:0u)) return FALSE;
        } else if (e->op==TRK_OP_CONV2D || e->op==TRK_OP_CONVTRANSPOSE2D) {
            const Trk_LayerDesc_t* l;
            const Trk_QuantLayer_t* q;
            const int32_t *bias,*mult;
            const uint32_t* shift;
            const f32_t* scales;
            u32_t oh,ow,kbound;
            if (e->param>=p->nLayers) return FALSE;
            l=&p->layers[e->param]; q=&p->quant[e->param];
            if (!out || in->dtype!=1u || out->dtype!=1u || !q->present || l->op!=e->op ||
                l->bufIn!=e->in[0] || l->bufOut!=e->out || l->cin!=in->c || l->cout!=out->c ||
                l->cin>192u || !l->cin || l->cout>128u || !l->cout || l->prepad || l->pad>1u ||
                q->axis!=(e->op==TRK_OP_CONVTRANSPOSE2D?1u:0u) ||
                !pkTypedSeg(p,l->wSeg,2u,(u64_t)l->cin*l->cout*l->k*l->k) ||
                !pkTypedSeg(p,l->bSeg,3u,l->cout) || !pkTypedSeg(p,q->multiplier,3u,l->cout) ||
                !pkTypedSeg(p,q->shift,4u,l->cout) || !pkTypedSeg(p,q->scales,0u,l->cout)) return FALSE;
            if (e->op==TRK_OP_CONV2D) {
                if ((l->k!=1u && l->k!=3u) || (l->s!=1u && l->s!=2u) || in->h+2*l->pad<l->k || in->w+2*l->pad<l->k) return FALSE;
                oh=(in->h+2*l->pad-l->k)/l->s+1u; ow=(in->w+2*l->pad-l->k)/l->s+1u;
                kbound=l->cin*l->k*l->k;
            } else {
                if ((l->k!=2u && l->k!=4u) || l->s!=l->k || l->pad) return FALSE;
                oh=in->h*l->k; ow=in->w*l->k; kbound=l->cin;
            }
            if (out->h!=oh || out->w!=ow) return FALSE;
            bias=(const int32_t*)((const u8_t*)p->weights+p->segs[l->bSeg].off);
            mult=(const int32_t*)((const u8_t*)p->weights+p->segs[q->multiplier].off);
            shift=(const uint32_t*)((const u8_t*)p->weights+p->segs[q->shift].off);
            scales=(const f32_t*)((const u8_t*)p->weights+p->segs[q->scales].off);
            for (j=0;j<l->cout;++j) {
                u64_t ab=bias[j]<0 ? (u64_t)(-(s64_t)bias[j]) : (u64_t)bias[j];
                u32_t ax=in->zeroPoint>255u-in->zeroPoint ? in->zeroPoint : 255u-in->zeroPoint;
                if (!isfinite(scales[j]) || scales[j]<=0.f || mult[j]<1 || shift[j]>62u || ab+(u64_t)kbound*ax*128u>INT_MAX) return FALSE;
            }
            used[e->param]++;
        } else if (e->op==TRK_OP_SCATTER_U8) {
            // 融合算子只允许出现在 scatter 位 (op3), 且只融合 VFE 输出这一条边
            if (i!=3u || e->param || !out || in->dtype!=0u || out->dtype!=1u ||
                in->c!=NNC_SPATIAL_C || out->c!=NNC_SPATIAL_C ||
                out->h!=p->geo.gridH || out->w!=p->geo.gridW ||
                e->in[0]!=p->ops[1].out) return FALSE;
        } else if (e->op==TRK_OP_CONCAT) {
            u32_t channels=0u, ins=0u;
            const Trk_QuantConcat_t* qc=&p->qconcat[i];
            if (!out || e->param) return FALSE;
            for (j=0;j<3u;++j) if (e->in[j]!=255u) {
                const Trk_TensorDesc_t* t=&p->tensors[e->in[j]];
                if (t->dtype!=out->dtype || t->h!=out->h || t->w!=out->w) return FALSE;
                channels+=t->c; ins++;
            }
            if (out->c!=channels) return FALSE;
            // u8 Concat 必须带与输入数一致的离线比例参数; f32 Concat 不得携带
            if (out->dtype==1u) {
                if (!qc->present || qc->n!=ins) return FALSE;
            } else if (qc->present) return FALSE;
        } else return FALSE;
        if (e->op!=TRK_OP_CONCAT && (e->in[1]!=255u || e->in[2]!=255u)) return FALSE;
        if (e->op!=TRK_OP_CONCAT && p->qconcat[i].present) return FALSE;
        if (out) defined[e->out]=1u;
    }
    for (i=0;i<p->nLayers;++i) if (used[i]!=1u) return FALSE;
    for (i=0;i<TRK_PACK_MAX_BUFS;++i) if (p->output[i] && (!defined[i] || p->tensors[i].dtype!=0u || p->tensors[i].c!=5u)) return FALSE;
    // 寿命完整性: 每个 tensor 必须有真实生产者, 除图输出外必须被至少一个 op 消费
    for (i=0;i<TRK_PACK_MAX_BUFS;++i) {
        if (!p->tensors[i].present) continue;
        if (!defined[i] && !p->input[i]) return FALSE;
        if (!consumed[i] && !p->output[i]) return FALSE;
    }
    return TRUE;
}

static u8_t pkValidate(Trk_ModelPack_t* p)
{
    u32_t i, j, convUsed[TRK_PACK_MAX_LAYERS] = {0}, sparseUsed[32] = {0};
    u32_t frontUsed[2][TRK_PACK_MAX_FRONT] = {{0}};
    u8_t live[TRK_PACK_MAX_BUFS] = {0};
    Trk_TensorDesc_t cur[TRK_PACK_MAX_BUFS];
    u8_t pillar = 0u, hasPillar = 0u, coord = 0u;
    u32_t endWeights = 0u;
    u8_t frontVfe=0u, frontAttn=0u;
    char hash[65];

    memcpy(cur, p->tensors, sizeof(cur));
    pkSha((const u8_t*)p->weights, p->weightsBytes, hash);
    if (strcmp(hash, p->weightsSha) != 0)
    {
        return FALSE;
    }

    if (!pkMetaEq(p, "pack_version", TRK_PACK_VERSION, TRUE) ||
        !pkMetaEq(p, "weights_bytes", p->weightsBytes, TRUE) || !pkMetaEq(p, "n_ops", p->nOps, TRUE) ||
        !pkMetaEq(p, "n_segs", p->nSegs, TRUE) || !pkMetaEq(p, "n_layers", p->nLayers, p->extended) ||
        !pkMetaEq(p, "n_slayers", p->nSparse, p->extended) ||
        !pkMetaEq(p, "n_bufs", p->nTensors, p->extended) || !p->weightsSha[0])
    {
        return FALSE;
    }
    // 几何先解析: 后续 scatter/vfe 形状链按运行时 grid 校验.
    // 纯 dense 合成子图 (无 pillarize/pillar 行) 不涉及柱几何, 保持默认即可.
    if ((p->geometry.present || p->pillar.present || !p->extended) && !pkGeomResolve(p))
    {
        return FALSE;
    }
    for (i = 0u; i < p->nSegs; i++)
    {
        const Trk_SegDesc_t* s = &p->segs[i];
        u64_t lo, hi;

        if (s->dtype == 0u)
        {
            lo = (u64_t)s->off * 4u;
            hi = lo + (u64_t)s->cnt * 4u;
            if (endWeights < s->off + s->cnt)
            {
                endWeights = s->off + s->cnt;
            }
        }
        else
        {
            if ((s->dtype < 2u) || (s->dtype > 4u) ||
                (s->bytes != s->cnt * pkSegElem(s->dtype)))
            {
                return FALSE;
            }
            lo = s->off;
            hi = lo + (u64_t)s->cnt * pkSegElem(s->dtype);
        }
        if (hi > (u64_t)p->weightsBytes)
        {
            return FALSE;
        }
        for (j = 0u; j < i; j++)
        {
            const Trk_SegDesc_t* o = &p->segs[j];
            u64_t olo = (o->dtype == 0u) ? ((u64_t)o->off * 4u) : (u64_t)o->off;
            u64_t ohi = (o->dtype == 0u) ? (olo + (u64_t)o->cnt * 4u)
                                         : (olo + (u64_t)o->cnt * pkSegElem(o->dtype));

            if ((lo < ohi) && (olo < hi))
            {
                return FALSE;
            }
        }
    }
    if (!pkMetaEq(p, "weights_f32", endWeights, TRUE))
    {
        return FALSE;
    }
    for (i = 0u; i < p->nLayers; i++)
    {
        const Trk_LayerDesc_t* l = &p->layers[i];
        const Trk_QuantLayer_t* q = &p->quant[i];

        if (!l->cin || !l->cout || (l->k > 4u) || (l->s > 4u) || (l->cin > NNC_IM2COL_CIN_MAX) ||
            (l->cout > NNC_CONV_COUT_MAX) || (l->prepad > 1u) || (l->pad > 1u) ||
            (l->prepad + l->pad > 1u))
        {
            return FALSE;
        }
        if (q->present)
        {
            const Trk_TensorDesc_t* ti;
            const Trk_TensorDesc_t* to;
            const int32_t* mult;
            const uint32_t* shift;
            const f32_t* scales;
            u64_t kbound;

            if ((p->version == 2u) || (l->bufIn >= TRK_PACK_MAX_BUFS) ||
                (l->bufOut >= TRK_PACK_MAX_BUFS) ||
                ((l->op != TRK_OP_CONV2D) && (l->op != TRK_OP_CONVTRANSPOSE2D)) ||
                !pkQSeg(p, l->wSeg, 2u, (u64_t)l->cin * l->cout * l->k * l->k) ||
                !pkQSeg(p, l->bSeg, 3u, l->cout) ||
                !pkQSeg(p, q->multiplier, 3u, l->cout) ||
                !pkQSeg(p, q->shift, 4u, l->cout) || !pkSeg(p, q->scales, l->cout) ||
                (q->axis != (l->op == TRK_OP_CONVTRANSPOSE2D ? 1u : 0u)))
            {
                return FALSE;
            }
            ti = &p->tensors[l->bufIn];
            to = &p->tensors[l->bufOut];
            mult = (const int32_t*)(const void*)((const u8_t*)p->weights + p->segs[q->multiplier].off);
            shift = (const uint32_t*)(const void*)((const u8_t*)p->weights + p->segs[q->shift].off);
            scales = &p->weights[p->segs[q->scales].off];
            kbound = (l->op == TRK_OP_CONVTRANSPOSE2D) ? (u64_t)l->cin
                                                       : ((u64_t)l->cin * l->k * l->k);
            if (!ti->present || !to->present || (ti->dtype != 1u) || (to->dtype != 1u) ||
                (ti->qtype != to->qtype) || (ti->qtype > 3u) ||
                ((s32_t)ti->zeroPoint < pkQMin(ti->qtype)) ||
                ((s32_t)ti->zeroPoint > pkQMax(ti->qtype)) ||
                ((s32_t)to->zeroPoint < pkQMin(to->qtype)) ||
                ((s32_t)to->zeroPoint > pkQMax(to->qtype)))
            {
                return FALSE;
            }
            for (j = 0u; j < l->cout; j++)
            {
                const int32_t* bias =
                    (const int32_t*)(const void*)((const u8_t*)p->weights + p->segs[l->bSeg].off);
                u64_t ab = bias[j] < 0 ? (u64_t)(-(s64_t)bias[j]) : (u64_t)bias[j];
                u32_t lo = (u32_t)pkQMin(ti->qtype);
                u32_t hi = (u32_t)pkQMax(ti->qtype);
                u32_t zp = (u32_t)ti->zeroPoint;
                u32_t ax = ((hi - zp) > (zp - lo)) ? (hi - zp) : (zp - lo);

                if (!isfinite(scales[j]) || (scales[j] <= 0.f) || (mult[j] < 1) ||
                    (shift[j] > 62u) || (ab + kbound * ax * 128u > INT_MAX))
                {
                    return FALSE;
                }
            }
        }
        else if (!pkSeg(p, l->wSeg, (u64_t)l->cin * l->cout * l->k * l->k) ||
                 !pkSeg(p, l->bSeg, l->cout))
        {
            return FALSE;
        }
        if (l->op == TRK_OP_CONV2D)
        {
            if (((l->k != 1u) && (l->k != 3u)) || ((l->s != 1u) && (l->s != 2u)))
            {
                return FALSE;
            }
        }
        else if (l->op == TRK_OP_CONVTRANSPOSE2D)
        {
            if (((l->k != 2u) && (l->k != 4u)) || (l->s != l->k) || l->pad || l->prepad)
            {
                return FALSE;
            }
        }
        else
        {
            return FALSE;
        }
    }
    if (!p->extended)
    {
        // legacy 只认可既有固定布局与尾部 ellipse, 不把缺失扩展描述当旧包
        static const u8_t fixed[31][6] = {
            {0, 0, 255, 255, 255, 0},  {1, 0, 255, 255, 1, 0},    {2, 1, 255, 255, 255, 0},
            {3, 1, 255, 255, 2, 0},    {4, 2, 255, 255, 3, 0},    {4, 3, 255, 255, 4, 1},
            {4, 4, 255, 255, 5, 2},    {4, 5, 255, 255, 4, 3},    {4, 4, 255, 255, 6, 4},
            {4, 6, 255, 255, 7, 5},    {4, 7, 255, 255, 6, 6},    {4, 6, 255, 255, 7, 7},
            {4, 7, 255, 255, 6, 8},    {4, 6, 255, 255, 7, 9},    {4, 7, 255, 255, 8, 10},
            {4, 8, 255, 255, 9, 11},   {4, 9, 255, 255, 8, 12},   {4, 8, 255, 255, 9, 13},
            {4, 9, 255, 255, 8, 14},   {4, 8, 255, 255, 9, 15},   {4, 4, 255, 255, 10, 16},
            {5, 7, 255, 255, 11, 17},  {5, 9, 255, 255, 12, 18},  {6, 10, 11, 12, 13, 0},
            {4, 13, 255, 255, 11, 19}, {4, 11, 255, 255, 15, 20}, {4, 15, 255, 255, 5, 21},
            {4, 15, 255, 255, 6, 22},  {4, 15, 255, 255, 7, 23},  {6, 5, 6, 7, 14, 0},
            {14, 14, 255, 255, 255, 0}};
        if ((p->nOps != 31u) || (p->nLayers != 24u) || (p->nSegs != 62u) ||
            (p->ops[0].op != TRK_OP_PILLARIZE) || (p->ops[1].op != TRK_OP_VFE) ||
            (p->ops[2].op != TRK_OP_ATTENTION) || (p->ops[3].op != TRK_OP_SCATTER) ||
            (p->ops[30].op != TRK_OP_DECODE_NMS_ELLIPSE))
        {
            return FALSE;
        }
        for (i = 0u; i < 24u; i++)
        {
            const Trk_LayerDesc_t* l = &p->layers[i];
            u32_t cin = (i == 0u) ? 32u : ((i == 19u) ? 192u : 64u);
            u32_t cout = (i == 21u) ? 1u : ((i >= 22u) ? 2u : 64u);
            u32_t k = (i == 16u || i >= 21u) ? 1u : ((i == 17u) ? 2u : ((i == 18u) ? 4u : 3u));
            u32_t stride = (i == 0u || i == 4u || i == 10u) ? 2u : ((i == 17u) ? 2u : ((i == 18u) ? 4u : 1u));
            if ((l->cin != cin) || (l->cout != cout) || (l->k != k) || (l->s != stride) ||
                (l->relu != (i < 21u)) || (l->wSeg != 14u + 2u * i) || (l->bSeg != 15u + 2u * i) ||
                (l->pad + l->prepad != (k == 3u)))
            {
                return FALSE;
            }
        }
        for (i = 0u; i < 31u; i++)
        {
            const Trk_OpEntry_t* e = &p->ops[i];
            if ((e->op != fixed[i][0]) || (e->in[0] != fixed[i][1]) || (e->in[1] != fixed[i][2]) ||
                (e->in[2] != fixed[i][3]) || (e->out != fixed[i][4]) || (e->param != fixed[i][5]))
            {
                return FALSE;
            }
        }
    }
    else
    {
        if (!p->nTensors || !p->nInputs || !p->nOutputs)
        {
            return FALSE;
        }
        for (i = 0u; i < TRK_PACK_MAX_BUFS; i++)
        {
            const Trk_TensorDesc_t* t = &p->tensors[i];
            const Trk_CinitDesc_t* c = &p->cinits[i];
            if (t->present &&
                (!t->c || !t->w || !t->cap || (t->c > 65535u) || (t->h > 65535u) || (t->w > 65535u) ||
                 ((u64_t)t->c * t->h * t->w > t->cap) || (t->cap > 16777216u)))
            {
                return FALSE;
            }
            if ((p->input[i] || p->output[i] || c->present) && !t->present)
            {
                return FALSE;
            }
            if (t->present && (t->dtype == 1u))
            {
                f32_t sc;

                if (t->u16 || (t->qtype > 3u) ||
                    ((u64_t)t->c * t->h * t->w * pkQBytes(t->qtype) != (u64_t)t->bytes))
                {
                    return FALSE;
                }
                memcpy(&sc, &t->scaleBits, 4u);
                if (!isfinite(sc) || (sc <= 0.f) ||
                    ((s32_t)t->zeroPoint < pkQMin(t->qtype)) ||
                    ((s32_t)t->zeroPoint > pkQMax(t->qtype)))
                {
                    return FALSE;
                }
            }
            else if (t->present && (t->dtype != 0u))
            {
                return FALSE;
            }
            if (p->input[i])
            {
                u32_t kind = t->present
                                 ? (t->u16 ? 2u : ((t->dtype == 1u) ? (3u + t->qtype) : 1u))
                                 : 0u;

                if (p->input[i] != kind)
                {
                    return FALSE;
                }
            }
            if (c->present)
            {
                if (!t->u16 || (t->c != 1u) || (t->w != 2u) || (t->h > NNC_SPARSE_ROWS_MAX) ||
                    (c->cnt != t->h * 2u) || (c->cnt > t->cap) || (c->cnt % 2u) || !pkSeg(p, c->seg, c->cnt))
                {
                    return FALSE;
                }
                for (j = 0u; j < c->cnt; j++)
                {
                    f32_t v = p->weights[p->segs[c->seg].off + j];
                    if (!isfinite(v) || (v < 0.f) || (v > 65535.f) || (v != floorf(v)))
                    {
                        return FALSE;
                    }
                }
            }
            live[i] = (u8_t)(p->input[i] || c->present);
        }
    }
    for (i = 0u; i < p->nSparse; i++)
    {
        const Trk_SparseDesc_t* s = &p->sparse[i];
        if ((s->op < TRK_OP_SPARSE_SUBM) || (s->op > TRK_OP_SPARSE_FROM_DENSE) || !s->cin || !s->cout ||
            (s->cin > NNC_SPARSE_C_MAX) || (s->cout > NNC_SPARSE_C_MAX) || !s->gridH || !s->gridW ||
            ((u64_t)s->gridH * s->gridW > NNC_SPARSE_CELL_MAX) || !pkBuf(s->bufIn) || !pkCoordBuf(s->bufCoord) ||
            !pkBuf(s->bufOut) || (s->relu > 1u) || (s->subm > 1u))
        {
            return FALSE;
        }
        if (s->op >= TRK_OP_SPARSE_TO_DENSE &&
            ((s->wSeg != 255u) || (s->bSeg != 255u) || (s->k != 3u) || (s->s != 1u) || (s->pad != 1u) ||
             (s->relu != 0u) || (s->subm != 1u)))
        {
            return FALSE;
        }
        if (s->hasQ)
        {
            const int32_t* mult;
            const uint32_t* shift;
            const f32_t* scales;
            const int32_t* bias;
            const Trk_TensorDesc_t* ti = &p->tensors[s->bufIn];
            const Trk_TensorDesc_t* to = &p->tensors[s->bufOut];
            u64_t kbound = (u64_t)s->cin * 9u;

            if ((s->op != TRK_OP_SPARSE_SUBM) && (s->op != TRK_OP_SPARSE_STRIDED))
            {
                return FALSE;
            }
            if ((s->qtype > 3u) || (s->bufIn >= TRK_PACK_MAX_BUFS) ||
                (s->bufOut >= TRK_PACK_MAX_BUFS) || !ti->present || !to->present ||
                (ti->dtype != 1u) || (to->dtype != 1u) || (ti->qtype != s->qtype) ||
                (to->qtype != s->qtype) ||
                !pkQSeg(p, s->wSeg, 2u, (u64_t)s->cin * s->cout * 9u) ||
                !pkQSeg(p, s->bSeg, 3u, s->cout) || !pkQSeg(p, s->multSeg, 3u, s->cout) ||
                !pkQSeg(p, s->shiftSeg, 4u, s->cout) || !pkSeg(p, s->scalesSeg, s->cout))
            {
                return FALSE;
            }
            mult = (const int32_t*)(const void*)((const u8_t*)p->weights + p->segs[s->multSeg].off);
            shift = (const uint32_t*)(const void*)((const u8_t*)p->weights + p->segs[s->shiftSeg].off);
            scales = &p->weights[p->segs[s->scalesSeg].off];
            bias = (const int32_t*)(const void*)((const u8_t*)p->weights + p->segs[s->bSeg].off);
            for (j = 0u; j < s->cout; j++)
            {
                u64_t ab = bias[j] < 0 ? (u64_t)(-(s64_t)bias[j]) : (u64_t)bias[j];
                u32_t lo = (u32_t)pkQMin(s->qtype);
                u32_t hi = (u32_t)pkQMax(s->qtype);
                u32_t zp = (u32_t)ti->zeroPoint;
                u32_t ax = ((hi - zp) > (zp - lo)) ? (hi - zp) : (zp - lo);

                if ((mult[j] < 1) || (shift[j] > 62u) || !isfinite(scales[j]) ||
                    (scales[j] <= 0.f) || (ab + kbound * ax * 128u > INT_MAX))
                {
                    return FALSE;
                }
            }
        }
        if (s->op <= TRK_OP_SPARSE_STRIDED)
        {
            if ((s->k != 3u) || (s->pad != 1u) || (s->s != (s->op == TRK_OP_SPARSE_SUBM ? 1u : 2u)) ||
                (s->subm != (s->op == TRK_OP_SPARSE_SUBM ? 1u : 0u)))
            {
                return FALSE;
            }
            if (!s->hasQ)
            {
                if (!pkSeg(p, s->wSeg, (u64_t)s->cin * s->cout * 9u) ||
                    !pkSeg(p, s->bSeg, s->cout))
                {
                    return FALSE;
                }
            }
        }
        else if (s->hasQ)
        {
            return FALSE;
        }
    }
    for (i = 0u; i < p->nOps; i++)
    {
        const Trk_OpEntry_t* e = &p->ops[i];
        if (((e->op==TRK_OP_SCATTER)||(e->op==TRK_OP_ADD)||(e->op==TRK_OP_CONCAT)) && e->param!=0u)
        { return FALSE; }
        if ((e->in[0] == TRK_PACK_BUF_NONE) || (e->op == TRK_OP_SPARSE_BUILD))
        {
            return FALSE;
        }
        if (p->extended)
        {
            for (j = 0u; j < 3u; j++)
            {
                u32_t b = e->in[j];
                if (b == TRK_PACK_BUF_PILLAR)
                {
                    continue;   // 坐标来自本帧柱表, 不占 tensor 描述
                }
                if ((b != TRK_PACK_BUF_NONE) && (!p->tensors[b].present || !live[b]))
                {
                    return FALSE;
                }
            }
            if ((e->out != TRK_PACK_BUF_NONE) && !p->tensors[e->out].present)
            {
                return FALSE;
            }
            if ((e->op == TRK_OP_DECODE_NMS) || (e->op == TRK_OP_DECODE_NMS_ELLIPSE))
            {
                return FALSE;
            }
            if (e->out != TRK_PACK_BUF_NONE)
            {
                const Trk_ShapeDesc_t* s = &p->shapes[i];
                if (!s->present || (s->buf != e->out) || !s->c || !s->w || (s->c > 65535u) ||
                    (s->h > 65535u) || (s->w > 65535u) ||
                    ((u64_t)s->c * s->h * s->w > p->tensors[e->out].cap) || p->tensors[e->out].u16)
                {
                    return FALSE;
                }
                live[e->out] = 1u;
            }
            else if ((e->op != TRK_OP_PILLARIZE) || p->shapes[i].present)
            {
                return FALSE;
            }
        }
        if ((e->op == TRK_OP_CONV2D) || (e->op == TRK_OP_CONVTRANSPOSE2D))
        {
            const Trk_LayerDesc_t* l;
            if (e->param >= p->nLayers)
            {
                return FALSE;
            }
            l = &p->layers[e->param];
            convUsed[e->param]++;
            if ((l->op != e->op) || (l->bufIn != e->in[0]) || (l->bufOut != e->out) || (e->out == e->in[0]))
            {
                return FALSE;
            }
            if (p->extended)
            {
                u32_t inQ = (e->in[0] < TRK_PACK_MAX_BUFS && p->tensors[e->in[0]].dtype == 1u) ? 1u : 0u;
                u32_t outQ = (e->out < TRK_PACK_MAX_BUFS && p->tensors[e->out].dtype == 1u) ? 1u : 0u;

                if ((inQ != outQ) || (inQ != (p->quant[e->param].present ? 1u : 0u)))
                {
                    return FALSE;
                }
            }
        }
        else if ((e->op >= TRK_OP_SPARSE_SUBM) && (e->op <= TRK_OP_SPARSE_FROM_DENSE))
        {
            const Trk_SparseDesc_t* s;
            if (e->param >= p->nSparse)
            {
                return FALSE;
            }
            s = &p->sparse[e->param];
            sparseUsed[e->param]++;
            if ((s->op != e->op) || (s->bufIn != e->in[0]) || (s->bufCoord != e->in[1]) ||
                (s->bufOut != e->out) || (e->out == e->in[0]) || (e->out == e->in[1]))
            {
                return FALSE;
            }
            if ((e->in[1] != TRK_PACK_BUF_NONE) && (e->in[1] != TRK_PACK_BUF_PILLAR) &&
                !p->tensors[e->in[1]].u16)
            {
                return FALSE;
            }
            // 首层从 pillar 表取坐标: 必须先有 PILLARIZE, 且特征行数不得超稀疏行上限
            if ((e->in[1] == TRK_PACK_BUF_PILLAR) &&
                (!p->pillar.present || (s->op != TRK_OP_SPARSE_SUBM && s->op != TRK_OP_SPARSE_STRIDED)))
            {
                return FALSE;
            }
            if (p->extended)
            {
                u32_t inQ = (e->in[0] < TRK_PACK_MAX_BUFS && p->tensors[e->in[0]].dtype == 1u) ? 1u : 0u;
                u32_t outQ = (e->out < TRK_PACK_MAX_BUFS && p->tensors[e->out].dtype == 1u) ? 1u : 0u;
                u32_t convQ = (s->op <= TRK_OP_SPARSE_STRIDED) ? (s->hasQ ? 1u : 0u) : inQ;

                if ((inQ != outQ) || (inQ != convQ) ||
                    ((inQ != 0u) && ((e->in[0] >= TRK_PACK_MAX_BUFS) ||
                                     (e->out >= TRK_PACK_MAX_BUFS) ||
                                     (p->tensors[e->in[0]].qtype != p->tensors[e->out].qtype))))
                {
                    return FALSE;
                }
            }
        }
        else if ((e->op == TRK_OP_VFE) || (e->op == TRK_OP_ATTENTION))
        {
            u32_t a = (e->op == TRK_OP_ATTENTION);
            const Trk_FrontDesc_t* f;
            if (e->param >= TRK_PACK_MAX_FRONT)
            {
                return FALSE;
            }
            f = a ? &p->attn[e->param] : &p->vfe[e->param];
            frontUsed[a][e->param]++;
            if (p->extended && !f->present)
            {
                return FALSE;
            }
            if (p->extended && !a &&
                ((f->cin != NNC_VFE_IN) || (f->cout != NNC_VFE_OUT) ||
                 !pkSeg(p, f->seg[0], NNC_VFE_IN * NNC_VFE_OUT) || !pkSeg(p, f->seg[1], NNC_VFE_OUT)))
            {
                return FALSE;
            }
            if (p->extended && a)
            {
                const u32_t want[12] = {3072u, 96u, 1024u, 32u, 32u, 32u, 1024u, 32u, 1024u, 32u, 32u, 32u};
                f32_t eps;
                memcpy(&eps, &f->epsBits, 4u);
                if ((f->cin != NNC_ATTN_D) || (f->cout != NNC_ATTN_F) || (eps != NNC_ATTN_LN_EPS) ||
                    (e->out != e->in[0]))
                {
                    return FALSE;
                }
                for (j = 0u; j < 12u; j++)
                {
                    if (!pkSeg(p, f->seg[j], want[j]))
                    {
                        return FALSE;
                    }
                }
            }
        }
        else if (e->op == TRK_OP_PILLARIZE)
        {
            if (p->extended && !p->pillar.present)
            {
                return FALSE;
            }
        }
        else if (e->op == TRK_OP_DECODE_NMS_ELLIPSE)
        {
            if ((i + 1u != p->nOps) || (e->param != 0u))
            {
                return FALSE;
            }
        }
        else if ((e->op != TRK_OP_SCATTER) && (e->op != TRK_OP_ADD) && (e->op != TRK_OP_CONCAT))
        {
            return FALSE;
        }
        if (p->extended && ((e->op == TRK_OP_SCATTER) || (e->op == TRK_OP_ADD) ||
                            (e->op == TRK_OP_CONCAT)))
        {
            for (j = 0u; j < 3u; j++)
            {
                u32_t b = e->in[j];

                if ((b < TRK_PACK_MAX_BUFS) && ((b != 255u) && (b != 254u)) &&
                    p->tensors[b].present && (p->tensors[b].dtype == 1u) && (p->version != 2u))
                {
                    return FALSE;   // v1 扩展包量化仅支持 conv/稀疏链, concat/add/scatter 仍 f32
                }
            }
            if ((e->out < TRK_PACK_MAX_BUFS) && p->tensors[e->out].present &&
                (p->tensors[e->out].dtype == 1u) && (p->version != 2u))
            {
                return FALSE;
            }
        }
        if (p->extended)
        {
            const Trk_TensorDesc_t* in = &cur[e->in[0]];
            const Trk_ShapeDesc_t* sh = &p->shapes[i];
            u32_t oc = in->c, oh = in->h, ow = in->w;
            u32_t needInputs = 1u;
            if (in->u16)
            {
                return FALSE;
            }
            if (e->op == TRK_OP_PILLARIZE)
            {
                if (hasPillar || (i!=0u) || (in->c != 1u) || (in->w != 6u) || (in->h > 65535u) || (e->out != 255u) ||
                    (e->param != 0u))
                {
                    return FALSE;
                }
                pillar = 1u;
                hasPillar = 1u;
            }
            else if (e->op == TRK_OP_VFE)
            {
                if (!pillar || frontVfe || (i!=1u) || (in->c != 1u) || (in->w != 6u) || (e->out == e->in[0]))
                {
                    return FALSE;
                }
                frontVfe=1u;
                oc = NNC_VFE_OUT;
                // VFE 输出行数为静态容量 (各支 MAX_NUMBER_OF_VOXELS 可不同); 运行时以 pillarNum 为准,
                // 底限须能容纳 attention 上限, 上限受 u16 行号约束
                oh = cur[e->out].h;
                ow = 1u;
                if ((cur[e->out].c != oc) || (oh < NNC_ATTN_MAX_M) || (oh > 65535u))
                {
                    return FALSE;
                }
            }
            else if (e->op == TRK_OP_ATTENTION)
            {
                if (hasPillar && (!frontVfe || frontAttn || (i!=2u))) { return FALSE; }
                if (hasPillar) { frontAttn=1u; }
                if ((in->c != NNC_ATTN_D) || (in->w != 1u))
                {
                    return FALSE;
                }
            }
            else if (e->op == TRK_OP_SCATTER)
            {
                if (!pillar || !frontVfe || !frontAttn || (i!=3u) || (in->c != NNC_SPATIAL_C) || (in->w != 1u) || (e->out == e->in[0]))
                {
                    return FALSE;
                }
                oc = NNC_SPATIAL_C;
                oh = p->geo.gridH;
                ow = p->geo.gridW;
                if ((cur[e->out].c != oc) || (cur[e->out].h != oh) || (cur[e->out].w != ow))
                {
                    return FALSE;
                }
                pillar = 0u;
            }
            else if ((e->op == TRK_OP_CONV2D) || (e->op == TRK_OP_CONVTRANSPOSE2D))
            {
                const Trk_LayerDesc_t* l = &p->layers[e->param];
                if (in->c != l->cin)
                {
                    return FALSE;
                }
                oc = l->cout;
                if (e->op == TRK_OP_CONV2D)
                {
                    if ((in->h + l->pad * 2u + l->prepad * 2u < l->k) ||
                        (in->w + l->pad * 2u + l->prepad * 2u < l->k))
                    {
                        return FALSE;
                    }
                    oh = (in->h + 2u * (l->pad + l->prepad) - l->k) / l->s + 1u;
                    ow = (in->w + 2u * (l->pad + l->prepad) - l->k) / l->s + 1u;
                }
                else
                {
                    oh = in->h * l->k;
                    ow = in->w * l->k;
                }
            }
            else if ((e->op == TRK_OP_ADD) || (e->op == TRK_OP_CONCAT))
            {
                needInputs = 0u;
                oc = 0u;
                for (j = 0u; j < 3u; j++)
                {
                    u32_t b = e->in[j];
                    if (b == 255u)
                    {
                        break;
                    }
                    if (cur[b].u16 || (cur[b].h != oh) || (cur[b].w != ow) || (b == e->out))
                    {
                        return FALSE;
                    }
                    if ((e->op == TRK_OP_ADD) && (cur[b].c != in->c))
                    {
                        return FALSE;
                    }
                    oc += cur[b].c;
                    needInputs++;
                }
                if ((e->op == TRK_OP_ADD) && (needInputs != 2u))
                {
                    return FALSE;
                }
                if ((e->op == TRK_OP_CONCAT) && (needInputs < 1u))
                {
                    return FALSE;
                }
                if (e->op == TRK_OP_ADD)
                {
                    oc = in->c;
                    // nnc_add 不推导 shape; 仅接受当前输出形状已经一致的包
                    if ((cur[e->out].c != oc) || (cur[e->out].h != oh) || (cur[e->out].w != ow))
                    {
                        return FALSE;
                    }
                }
            }
            else if ((e->op >= TRK_OP_SPARSE_SUBM) && (e->op <= TRK_OP_SPARSE_FROM_DENSE))
            {
                const Trk_SparseDesc_t* s = &p->sparse[e->param];
                if (in->c != s->cin)
                {
                    return FALSE;
                }
                oc = s->cout;
                if (e->in[1] == TRK_PACK_BUF_PILLAR)
                {
                    // 首层: 坐标取自本帧 pillar 表, 行数 = pillarNum (运行时), 静态取上限;
                    // 触发坐标链成立, 后续层可继承
                    if ((in->w != 1u) || (in->h > (u32_t)NNC_SPARSE_ROWS_MAX) ||
                        ((e->op != TRK_OP_SPARSE_SUBM) && (e->op != TRK_OP_SPARSE_STRIDED)))
                    {
                        return FALSE;
                    }
                    oh = (e->op == TRK_OP_SPARSE_SUBM) ? in->h : sh->h;
                    ow = 1u;
                    coord = 1u;
                    needInputs = 2u;
                }
                else if (e->in[1] != 255u)
                {
                    u32_t b = e->in[1];
                    const Trk_CinitDesc_t* ci = &p->cinits[b];
                    if ((cur[b].c != 1u) || (cur[b].w != 2u) || (cur[b].h > NNC_SPARSE_ROWS_MAX))
                    {
                        return FALSE;
                    }
                    if (ci->present)
                    {
                        for (j = 0u; j < ci->cnt; j += 2u)
                        {
                            const f32_t* cp = &p->weights[p->segs[ci->seg].off + j];
                            if ((cp[0] >= s->gridW) || (cp[1] >= s->gridH))
                            {
                                return FALSE;
                            }
                        }
                    }
                    if ((e->op != TRK_OP_SPARSE_FROM_DENSE) && (cur[b].h != in->h))
                    {
                        return FALSE;
                    }
                    oh = cur[b].h;
                    coord = 1u;
                    needInputs = 2u;
                }
                else if (!coord)
                {
                    return FALSE;
                }
                // 已验收 converter 的继承层可保留原画布, 不能把记录的 grid 当坐标缩放指令
                if (e->op == TRK_OP_SPARSE_TO_DENSE)
                {
                    if ((in->w != 1u) || (s->cin != s->cout))
                    {
                        return FALSE;
                    }
                    // out 的静态声明可能被稀疏特征复用 (c,rows,1); 目标网格由本 op 的 shape 行
                    // 给出, 统一在尾部按 sh 校验, 这里只算期望形状
                    oh = s->gridH;
                    ow = s->gridW;
                    // 稀疏主干结束, 之后的稠密尾不再是 pillar 依赖图
                    pillar = 0u;
                }
                else if (e->op == TRK_OP_SPARSE_FROM_DENSE)
                {
                    if ((in->h != s->gridH) || (in->w != s->gridW) || (s->cin != s->cout))
                    {
                        return FALSE;
                    }
                    oh = sh->h;
                    ow = 1u;
                }
                else
                {
                    if ((in->w != 1u) || (in->h > NNC_SPARSE_ROWS_MAX) ||
                        ((u64_t)s->cout * NNC_SPARSE_ROWS_MAX > p->tensors[e->out].cap))
                    {
                        return FALSE;
                    }
                    // strided 的记录行数可大于输入数, runtime 仍按坐标规则重新计算
                    oh = (e->op == TRK_OP_SPARSE_SUBM) ? in->h : sh->h;
                    ow = 1u;
                }
            }
            if (needInputs < 3u)
            {
                for (j = needInputs; j < 3u; j++)
                {
                    if (e->in[j] != 255u)
                    {
                        return FALSE;
                    }
                }
            }
            if (e->out != 255u)
            {
                if ((sh->c != oc) || (sh->h != oh) || (sh->w != ow))
                {
                    return FALSE;
                }
                cur[e->out].c = oc;
                cur[e->out].h = oh;
                cur[e->out].w = ow;
            }
        }
    }
    if ((p->pillar.present && !hasPillar) || (hasPillar && (pillar || !frontVfe || !frontAttn)))
    {
        return FALSE;
    }
    if (hasPillar || !p->extended)
    {
        Nnc_EllipseParam_t e;
        if (!Trk_PostprocessBind(p, &e))
        {
            return FALSE;
        }
        if (p->extended)
        {
            if ((p->nInputs != 1u) || (p->nOutputs != 1u))
            {
                return FALSE;
            }
            for (i = 0u; i < TRK_PACK_MAX_BUFS; i++)
            {
                if (p->output[i] && ((cur[i].c != 5u) || (cur[i].h != e.base.h) || (cur[i].w != e.base.w)))
                {
                    return FALSE;
                }
            }
        }
    }
    for (i = 0u; i < p->nLayers; i++)
    {
        if (convUsed[i] != 1u)
        {
            return FALSE;
        }
    }
    for (i = 0u; i < p->nSparse; i++)
    {
        if (sparseUsed[i] != 1u)
        {
            return FALSE;
        }
    }
    if (p->extended)
    {
        if ((p->nInputs == 1u) && (p->nOutputs == 1u))
        {
            for (i = 0u; i < TRK_PACK_MAX_BUFS; i++)
            {
                if (p->input[i] || p->output[i])
                {
                    u32_t which;
                    for (which = 0u; which < 2u; which++)
                    {
                        const Trk_TensorDesc_t* t = which ? &cur[i] : &p->tensors[i];
                        const char* key = which ? "output_shape" : "input_shape";
                        const u32_t shape[3] = {t->c, t->h, t->w};
                        if ((which && !p->output[i]) || (!which && !p->input[i]))
                        {
                            continue;
                        }
                        for (j = 0u; j < 3u; j++)
                        {
                            f64_t v;
                            if (!Trk_ModelPackGet(p, key, j, &v) || (v != shape[j]))
                            {
                                return FALSE;
                            }
                        }
                    }
                }
            }
        }
        for (i = 0u; i < TRK_PACK_MAX_FRONT; i++)
        {
            if ((!!frontUsed[0][i] != !!p->vfe[i].present) || (!!frontUsed[1][i] != !!p->attn[i].present))
            {
                return FALSE;
            }
        }
        for (i = p->nOps; i < TRK_PACK_MAX_SHAPES; i++)
        {
            if (p->shapes[i].present)
            {
                return FALSE;
            }
        }
        for (i = 0u; i < TRK_PACK_MAX_BUFS; i++)
        {
            if (p->output[i] && !live[i])
            {
                return FALSE;
            }
        }
    }
    if (p->extended)
    {
        for (i = 0u; i < p->nLayers; i++)
        {
            if (p->quant[i].present)
            {
                f64_t v;
                u32_t pos, ch, red;

                if (!Trk_ModelPackGet(p, "qws_positions", 0u, &v) || v < 1. || v > 256. ||
                    !Trk_ModelPackGet(p, "qws_channels", 0u, &v) || v < 1. || v > 64. ||
                    !Trk_ModelPackGet(p, "qws_reduction", 0u, &v) || v < 1. || v > 256.)
                {
                    return FALSE;
                }
                (void)Trk_ModelPackGet(p, "qws_positions", 0u, &v); pos = (u32_t)v;
                (void)Trk_ModelPackGet(p, "qws_channels", 0u, &v);  ch = (u32_t)v;
                (void)Trk_ModelPackGet(p, "qws_reduction", 0u, &v); red = (u32_t)v;
                if (!nnc_qworkspace_bytes(pos, ch, red))
                {
                    return FALSE;
                }
                break;
            }
        }
    }
    p->version = TRK_PACK_VERSION;
    return TRUE;
}

u8_t Trk_ModelPackLoad(const char* dir, Trk_ModelPack_t* pack)
{
    char path[1024];
    FILE* fp;
    long bytes;

    if ((dir == NULL) || (pack == NULL))
    {
        return FALSE;
    }
    Trk_ModelPackRelease(pack);
    if (snprintf(path, sizeof(path), "%s/trk_model.cfg", dir) >= (int)sizeof(path) || !pkParseCfg(path, pack))
    {
        goto bad;
    }
    if (snprintf(path, sizeof(path), "%s/meta_flat.txt", dir) >= (int)sizeof(path) ||
        !pkParseMeta(path, pack))
    {
        goto bad;
    }
    snprintf(path, sizeof(path), "%s/weights.bin", dir);
    fp = fopen(path, "rb");
    if (fp == NULL)
    {
        goto bad;
    }
    if (fseek(fp, 0, SEEK_END) || ((bytes = ftell(fp)) < 0) || ((u64_t)bytes > UINT_MAX) || (bytes % 64L) ||
        fseek(fp, 0, SEEK_SET) || posix_memalign((void**)&pack->weights, 64u, bytes ? (size_t)bytes : 64u))
    {
        fclose(fp);
        goto bad;
    }
    pack->weightsBytes = (u32_t)bytes;
    pack->weightNum = (u32_t)bytes / 4u;
    if (fread(pack->weights, 1u, (size_t)bytes, fp) != (size_t)bytes)
    {
        fclose(fp);
        goto bad;
    }
    fclose(fp);
    if (!(pack->version == 2u ? pkValidateV2(pack) : pkValidate(pack)))
    {
        goto bad;
    }
    return TRUE;
bad:
    Trk_ModelPackRelease(pack);
    return FALSE;
}

void Trk_ModelPackRelease(Trk_ModelPack_t* pack)
{
    if (pack != NULL)
    {
        free(pack->weights);
        memset(pack, 0, sizeof(*pack));
    }
}

u8_t Trk_ModelPackGet(const Trk_ModelPack_t* pack, const char* key, u32_t idx, f64_t* out)
{
    u32_t i;
    if ((pack == NULL) || (key == NULL) || (out == NULL))
    {
        return FALSE;
    }
    for (i = 0u; i < pack->nScalars; i++)
    {
        if ((strcmp(pack->scalars[i].key, key) == 0) && (idx < pack->scalars[i].n))
        {
            *out = pack->scalars[i].v[idx];
            return TRUE;
        }
    }
    return FALSE;
}

const char* Trk_ModelPackVersion(void)
{
    return "trk_model_pack v1 (strict legacy/extended)";
}
