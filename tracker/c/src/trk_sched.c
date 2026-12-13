#include "trk_internal.h"
#include <float.h>
#include <stdlib.h>

// 多核调度: 按 nn_com 算子表顺序执行, 数据可分的算子按行/柱/像素块并行
// 逐字节一致原则: 每个输出元素的累加顺序与 nn_com 单核实现完全相同, 只拆互不相交的输出

/*____________________ macros _________________________*/
#define SCHED_KTILE  (64u)   // attention scores 分块宽度, 与 nnc_attention_ref 一致

/*____________________ data _________________________*/
// 每核小型工作区 (阶段 scratch union + 量化 tile); 主线程用 ctx->ws, 共享 attention 区
static Nnc_Workspace_t gThrWs[TRK_CORE_MAX];
static void* gThrMem[TRK_CORE_MAX];    // 每核块 [64B canary | tile/scratch | 64B canary]
static size_t gThrBytes[TRK_CORE_MAX];
static u32_t gThrNum;
#define SCHED_CANARY_BYTE (0xA5u)
#define SCHED_CANARY_LEN  (64u)

/*____________________ function _____________________*/
// 线程 tid 的工作区视图: 0 号即共享 ctx->ws (同一 tile 接口)
static Nnc_Workspace_t* schedWs(Nnc_Ctx_t* ctx, u32_t tid)
{
    return (tid == 0u) ? &ctx->ws : &gThrWs[tid];
}

// buf 有效容量, 与 nnc_net_run 的 net_cap 同口径
static u64_t schedCap(const Nnc_Tensor_t* t)
{
    if (t->cap != 0u)
    {
        return (u64_t)t->cap;
    }
    return (u64_t)t->c * (u64_t)t->h * (u64_t)t->w;
}

// 各并行任务共用的错误槽: 每线程只写自己的下标, barrier 后主线程汇总
typedef struct
{
    u8_t err[TRK_CORE_MAX];
} SchedArg_t;

static u8_t schedOk(const SchedArg_t* a)
{
    u32_t i;

    for (i = 0u; i < gThrNum; i++)
    {
        if (a->err[i] != 0u)
        {
            return FALSE;
        }
    }
    return TRUE;
}

/*____________________ vfe ____________________________*/
typedef struct
{
    SchedArg_t base;
    Nnc_Ctx_t* ctx;
    const f32_t* pts;
    const Nnc_Pillar_t* pillars;
    const Nnc_VfeParam_t* p;
    f32_t* out;
} VfeArg_t;

// 按柱并行: 每柱计算与单核逐位相同, 仅输出区间不同
static void schedVfeRows(void* va, u32_t tid, u32_t b, u32_t e)
{
    VfeArg_t* a = (VfeArg_t*)va;
    u32_t c = a->p->cout;

    if (nnc_vfe(schedWs(a->ctx, tid), a->pts, &a->pillars[b], e - b, a->p,
                &a->ctx->geo, &a->out[(size_t)b * (size_t)c]) == FALSE)
    {
        a->base.err[tid] = 1u;
    }
}

/*____________________ attention ______________________*/
// 仅 x86 标量路径拆分; aarch64 的 NEON 批量 GEMM 行尾走标量收尾,
// 拆行会改变尾行参与的计算路径, 无法逐字节一致, 故 NEON 下保持单核整段调用
#if !defined(NNC_USE_NEON)
typedef struct
{
    SchedArg_t base;
    Nnc_Ctx_t* ctx;
    f32_t* feat;
    const Nnc_AttnParam_t* p;
    u32_t m;
} AttnArg_t;

// 阶段1: QKV 投影, 按行
static void schedAttnQkv(void* va, u32_t tid, u32_t b, u32_t e)
{
    AttnArg_t* a = (AttnArg_t*)va;
    u32_t d = a->p->d;
    u32_t i;

    (void)tid;
    for (i = b; i < e; i++)
    {
        nnc_linear_row(&a->feat[i * d], &a->ctx->ws.attnQkv[i * 3u * d], a->p->wqkv, a->p->bqkv,
                       d, 3u * d);
    }
}

// 阶段2: K^T (scale 折入) + V pack, 按列
static void schedAttnKv(void* va, u32_t tid, u32_t b, u32_t e)
{
    AttnArg_t* a = (AttnArg_t*)va;
    u32_t d = a->p->d;
    u32_t m = a->m;
    u32_t j;
    u32_t c;

    (void)tid;
    for (j = b; j < e; j++)
    {
        for (c = 0u; c < d; c++)
        {
            a->ctx->ws.attnKt[c * m + j] = a->ctx->ws.attnQkv[j * 3u * d + d + c] * NNC_ATTN_SCALE;
            a->ctx->ws.attnVp[j * d + c] = a->ctx->ws.attnQkv[j * 3u * d + 2u * d + c];
        }
    }
}

// 阶段3: 行流式 softmax + AV + out_proj + 残差 LN + FFN, 按行
static void schedAttnRows(void* va, u32_t tid, u32_t b, u32_t e)
{
    AttnArg_t* a = (AttnArg_t*)va;
    const Nnc_AttnParam_t* p = a->p;
    u32_t m = a->m;
    u32_t d = p->d;
    u32_t f = p->f;
    f32_t* row = schedWs(a->ctx, tid)->attnRow;
    f32_t* kt = a->ctx->ws.attnKt;
    f32_t* vp = a->ctx->ws.attnVp;
    u32_t i;

    for (i = b; i < e; i++)
    {
        const f32_t* qrow = &a->ctx->ws.attnQkv[i * 3u * d];
        f32_t attn[NNC_ATTN_D];
        f32_t x1[NNC_ATTN_D];
        f32_t tmp[NNC_ATTN_D];
        f32_t t[NNC_ATTN_D];
        f32_t h[NNC_ATTN_F];
        f32_t g[NNC_ATTN_F];
        f32_t mx;
        double sum;
        f32_t inv;
        u32_t j;
        u32_t c;
        u32_t jt;
        u32_t je;

        for (j = 0u; j < m; j++)
        {
            row[j] = 0.f;
        }
        for (jt = 0u; jt < m; jt += SCHED_KTILE)
        {
            je = ((jt + SCHED_KTILE) < m) ? (jt + SCHED_KTILE) : m;
            for (c = 0u; c < d; c++)
            {
                f32_t qc = qrow[c];
                const f32_t* krow = &kt[c * m];

                for (j = jt; j < je; j++)
                {
                    row[j] += krow[j] * qc;
                }
            }
        }
        mx = row[0];
        for (j = 1u; j < m; j++)
        {
            if (row[j] > mx)
            {
                mx = row[j];
            }
        }
        sum = 0.;
        for (j = 0u; j < m; j++)
        {
            f32_t ex = expf(row[j] - mx);

            row[j] = ex;
            sum += (double)ex;
        }
        inv = (f32_t)(1.0 / sum);
        for (j = 0u; j < m; j++)
        {
            row[j] *= inv;
        }

        for (c = 0u; c < d; c++)
        {
            attn[c] = 0.f;
        }
        for (jt = 0u; jt < m; jt += SCHED_KTILE)
        {
            je = ((jt + SCHED_KTILE) < m) ? (jt + SCHED_KTILE) : m;
            for (j = jt; j < je; j++)
            {
                f32_t pv = row[j];
                const f32_t* vrow = &vp[j * d];

                for (c = 0u; c < d; c++)
                {
                    attn[c] += vrow[c] * pv;
                }
            }
        }

        nnc_linear_row(attn, tmp, p->wout, p->bout, d, d);
        for (c = 0u; c < d; c++)
        {
            t[c] = a->feat[i * d + c] + tmp[c];
        }
        nnc_layer_norm(t, x1, d, p->lnEps, p->ln1W, p->ln1B);

        nnc_linear_row(x1, h, p->wff1, p->bff1, d, f);
        for (c = 0u; c < f; c++)
        {
            g[c] = nnc_gelu(h[c]);
        }
        nnc_linear_row(g, tmp, p->wff2, p->bff2, f, d);
        for (c = 0u; c < d; c++)
        {
            t[c] = x1[c] + tmp[c];
        }
        nnc_layer_norm(t, &a->feat[i * d], d, p->lnEps, p->ln2W, p->ln2B);
    }
}

// 标量分阶段并行: qkv → kv pack → 行
static u8_t schedAttention(Nnc_Ctx_t* ctx, f32_t* feat, u32_t m, const Nnc_AttnParam_t* p)
{
    u32_t d = p->d;
    u32_t f = p->f;
    AttnArg_t a;

    if ((d == 0u) || (d > NNC_ATTN_D) || (f == 0u) || (f > NNC_ATTN_F) ||
        (m > NNC_ATTN_MAX_M))
    {
        return FALSE;
    }
    if (m == 0u)
    {
        return TRUE;
    }
    memset(&a, 0, sizeof(a));
    a.ctx = ctx;
    a.feat = feat;
    a.p = p;
    a.m = m;
    Trk_PlatRun(schedAttnQkv, &a, m);
    if (schedOk(&a.base) == FALSE)
    {
        return FALSE;
    }
    Trk_PlatRun(schedAttnKv, &a, m);
    if (schedOk(&a.base) == FALSE)
    {
        return FALSE;
    }
    Trk_PlatRun(schedAttnRows, &a, m);
    return schedOk(&a.base);
}
#endif

/*____________________ scatter ________________________*/
typedef struct
{
    SchedArg_t base;
    const Nnc_Pillar_t* pillars;
    const f32_t* feat;
    Nnc_Tensor_t* out;
} ScatArg_t;

static void schedScatterZero(void* va, u32_t tid, u32_t b, u32_t e)
{
    ScatArg_t* a = (ScatArg_t*)va;

    (void)tid;
    memset(&a->out->data[b], 0, sizeof(f32_t) * (size_t)(e - b));
}

static void schedScatterRows(void* va, u32_t tid, u32_t b, u32_t e)
{
    ScatArg_t* a = (ScatArg_t*)va;
    Nnc_Tensor_t* out = a->out;
    u32_t plane = out->h * out->w;
    u32_t m;

    (void)tid;
    for (m = b; m < e; m++)
    {
        s32_t x = a->pillars[m].x;
        s32_t y = a->pillars[m].y;
        u32_t base;
        const f32_t* src;
        u32_t c;

        if ((x < 0) || (x >= (s32_t)out->w) || (y < 0) || (y >= (s32_t)out->h))
        {
            a->base.err[tid] = 1u;
            return;
        }
        base = (u32_t)y * out->w + (u32_t)x;
        src = &a->feat[m * out->c];
        for (c = 0u; c < out->c; c++)
        {
            out->data[c * plane + base] = src[c];
        }
    }
}

static u8_t schedScatter(Nnc_Ctx_t* ctx, const Nnc_Pillar_t* pillars, u32_t num,
                         const f32_t* feat, Nnc_Tensor_t* out)
{
    ScatArg_t a;

    (void)ctx;
    memset(&a, 0, sizeof(a));
    a.pillars = pillars;
    a.feat = feat;
    a.out = out;
    Trk_PlatRun(schedScatterZero, &a, out->c * out->h * out->w);
    Trk_PlatRun(schedScatterRows, &a, num);
    return schedOk(&a.base);
}

// 融合 Scatter+Quantize 的零区: 按字节写 zp, 与逐元素量化 0 恒等
static void schedScatterQuantZero(void* va, u32_t tid, u32_t b, u32_t e)
{
    ScatArg_t* a = (ScatArg_t*)va;

    (void)tid;
    memset((u8_t*)a->out->data + b, (int)(a->out->zeroPoint & 0xFFu), (size_t)(e - b));
}

// 按柱并行量化填图: 各柱输出格互不相交, 与单核逐字节一致
static void schedScatterQuantRows(void* va, u32_t tid, u32_t b, u32_t e)
{
    ScatArg_t* a = (ScatArg_t*)va;
    Nnc_Tensor_t* out = a->out;
    u32_t plane = out->h * out->w;
    u8_t* dst = (u8_t*)out->data;
    u32_t m;

    for (m = b; m < e; m++)
    {
        s32_t x = a->pillars[m].x;
        s32_t y = a->pillars[m].y;
        u32_t base;
        const f32_t* src;
        u32_t c;

        if ((x < 0) || (x >= (s32_t)out->w) || (y < 0) || (y >= (s32_t)out->h))
        {
            a->base.err[tid] = 1u;
            return;
        }
        base = (u32_t)y * out->w + (u32_t)x;
        src = &a->feat[m * out->c];
        for (c = 0u; c < out->c; c++)
        {
            if (!nnc_quantize_f32(src[c], out->scale, (s32_t)out->zeroPoint,
                                  &dst[c * plane + base]))
            {
                a->base.err[tid] = 1u;
                return;
            }
        }
    }
}

static u8_t schedScatterQuant(Nnc_Ctx_t* ctx, const Nnc_Pillar_t* pillars, u32_t num,
                              const f32_t* feat, Nnc_Tensor_t* out)
{
    ScatArg_t a;

    (void)ctx;
    memset(&a, 0, sizeof(a));
    a.pillars = pillars;
    a.feat = feat;
    a.out = out;
    Trk_PlatRun(schedScatterQuantZero, &a, out->c * out->h * out->w);
    Trk_PlatRun(schedScatterQuantRows, &a, num);
    return schedOk(&a.base);
}

/*____________________ conv2d ________________________*/
typedef struct
{
    SchedArg_t base;
    Nnc_Ctx_t* ctx;
    const Nnc_Tensor_t* in;
    Nnc_Tensor_t* out;
    const Nnc_ConvParam_t* p;
    u32_t hout;
    u32_t wout;
} ConvArg_t;

// 按输出行并行: 每行内部 im2col 分块与 GEMM 调用与单核完全相同
static void schedConvRows(void* va, u32_t tid, u32_t ho0, u32_t ho1)
{
    ConvArg_t* a = (ConvArg_t*)va;
    Nnc_Workspace_t* tc = schedWs(a->ctx, tid);
    const Nnc_Tensor_t* in = a->in;
    const Nnc_ConvParam_t* p = a->p;
    u32_t cin = p->cin;
    u32_t cout = p->cout;
    u32_t k = p->k;
    u32_t s = p->s;
    u32_t pad = p->prepad + p->pad;
    u32_t hout = a->hout;
    u32_t wout = a->wout;
    u32_t kkMax = cin * k * k;
    u32_t ho;

    for (ho = ho0; ho < ho1; ho++)
    {
        u32_t wo0;

        for (wo0 = 0u; wo0 < wout; wo0 += NNC_IM2COL_COLS)
        {
            u32_t cn = wout - wo0;
            u32_t c;
            u32_t ky;
            u32_t kx;
            u32_t o;
            u32_t j;

            if (cn > NNC_IM2COL_COLS)
            {
                cn = NNC_IM2COL_COLS;
            }
            for (c = 0u; c < cin; c++)
            {
                const f32_t* src = &in->data[c * in->h * in->w];

                for (ky = 0u; ky < k; ky++)
                {
                    s32_t ih = (s32_t)(ho * s + ky) - (s32_t)pad;

                    for (kx = 0u; kx < k; kx++)
                    {
                        u32_t kk = (c * k + ky) * k + kx;
                        f32_t* dst = &tc->im2col[kk * cn];
                        s32_t iw0 = (s32_t)(wo0 * s + kx) - (s32_t)pad;

                        for (j = 0u; j < cn; j++)
                        {
                            s32_t iw = iw0 + (s32_t)(j * s);

                            if ((ih >= 0) && (ih < (s32_t)in->h) &&
                                (iw >= 0) && (iw < (s32_t)in->w))
                            {
                                dst[j] = src[(u32_t)ih * in->w + (u32_t)iw];
                            }
                            else
                            {
                                dst[j] = 0.f;
                            }
                        }
                    }
                }
            }
            nnc_gemm(p->w, tc->im2col, tc->convOut, cout, cn, kkMax);
            for (o = 0u; o < cout; o++)
            {
                f32_t bias = p->b[o];
                f32_t* dstRow = &a->out->data[(o * hout + ho) * wout + wo0];

                for (j = 0u; j < cn; j++)
                {
                    f32_t y = tc->convOut[o * cn + j] + bias;

                    if (p->relu != 0u)
                    {
                        y = (y > 0.f) ? y : 0.f;
                    }
                    dstRow[j] = y;
                }
            }
        }
    }
}

/*____________________ convtranspose2d ________________*/
typedef struct
{
    SchedArg_t base;
    Nnc_Ctx_t* ctx;
    const Nnc_Tensor_t* in;
    Nnc_Tensor_t* out;
    const Nnc_ConvParam_t* p;
    u32_t npix;
} ConvTArg_t;

// 按输入像素块并行: 每个 (kh,kw) 的 1×1 结果只写互不重叠的 k×k 输出块
static void schedConvTBlocks(void* va, u32_t tid, u32_t b, u32_t e)
{
    ConvTArg_t* a = (ConvTArg_t*)va;
    Nnc_Workspace_t* tc = schedWs(a->ctx, tid);
    const Nnc_ConvParam_t* p = a->p;
    const f32_t* in = a->in->data;
    u32_t cin = p->cin;
    u32_t cout = p->cout;
    u32_t k = p->k;
    u32_t npix = a->npix;
    f32_t* wt = tc->im2col;   // (cout,cin) 权重重排区, 借用 im2col
    f32_t* co = tc->convOut;
    u32_t blk;

    for (blk = b; blk < e; blk++)
    {
        u32_t p0 = blk * NNC_IM2COL_COLS;
        u32_t cn = npix - p0;
        u32_t kh;
        u32_t kw;

        if (cn > NNC_IM2COL_COLS)
        {
            cn = NNC_IM2COL_COLS;
        }
        for (kh = 0u; kh < k; kh++)
        {
            for (kw = 0u; kw < k; kw++)
            {
                u32_t o;
                u32_t c;
                u32_t j;

                for (o = 0u; o < cout; o++)
                {
                    for (c = 0u; c < cin; c++)
                    {
                        wt[o * cin + c] = p->w[((c * cout + o) * k + kh) * k + kw];
                    }
                }
#if defined(NNC_USE_NEON)
                // 与 nnc_convtranspose2d_neon 同一 GEMM 调用, B 行跨度是原图列数
                nnc_gemm_neon_s(wt, &in[p0], co, cout, cn, cin, npix);
#else
                // x86 标量: 与 nnc_convtranspose2d_ref 同序累加 (c 升序)
                for (o = 0u; o < cout; o++)
                {
                    for (j = 0u; j < cn; j++)
                    {
                        f32_t acc = 0.f;

                        for (c = 0u; c < cin; c++)
                        {
                            acc += wt[o * cin + c] * in[c * npix + p0 + j];
                        }
                        co[o * cn + j] = acc;
                    }
                }
#endif
                for (o = 0u; o < cout; o++)
                {
                    f32_t bias = p->b[o];
                    const f32_t* srcRow = &co[o * cn];
                    u32_t ph = p0 / a->in->w;
                    u32_t pw = p0 % a->in->w;

                    for (j = 0u; j < cn; j++)
                    {
                        f32_t y = srcRow[j] + bias;
                        u32_t oh = ph * k + kh;
                        u32_t ow = pw * k + kw;

                        if (p->relu != 0u)
                        {
                            y = (y > 0.f) ? y : 0.f;
                        }
                        a->out->data[(o * a->out->h + oh) * a->out->w + ow] = y;
                        pw++;
                        if (pw == a->in->w)
                        {
                            pw = 0u;
                            ph++;
                        }
                    }
                }
            }
        }
    }
}

/*____________________ concat / add __________________*/
typedef struct
{
    SchedArg_t base;
    const Nnc_Tensor_t* in[NNC_NUM_BUF];
    u32_t num;
    u32_t plane;
    f32_t* out;
} CatArg_t;

// 按输出通道并行: 每通道整块 memcpy, 与单核写入同字节
static void schedConcatCh(void* va, u32_t tid, u32_t ch0, u32_t ch1)
{
    CatArg_t* a = (CatArg_t*)va;
    u32_t n = 0u;
    u32_t base = 0u;
    u32_t ch;

    (void)tid;
    while ((n < a->num) && (ch0 >= (base + a->in[n]->c)))
    {
        base += a->in[n]->c;
        n++;
    }
    for (ch = ch0; ch < ch1; ch++)
    {
        const Nnc_Tensor_t* src = a->in[n];

        memcpy(&a->out[(size_t)ch * a->plane],
               &src->data[(size_t)(ch - base) * a->plane], sizeof(f32_t) * a->plane);
        if ((ch + 1u) == (base + src->c))
        {
            base += src->c;
            n++;
        }
    }
}

typedef struct
{
    SchedArg_t base;
    const f32_t* a;
    const f32_t* b;
    f32_t* out;
} AddArg_t;

static void schedAddElems(void* va, u32_t tid, u32_t b, u32_t e)
{
    AddArg_t* a = (AddArg_t*)va;
    u32_t i;

    (void)tid;
    for (i = b; i < e; i++)
    {
        a->out[i] = a->a[i] + a->b[i];
    }
}

/*____________________ quant conv ____________________*/
typedef struct
{
    SchedArg_t base;
    Nnc_Ctx_t* ctx;
    const Nnc_Tensor_t* in;
    Nnc_Tensor_t* out;
    const Nnc_QConvParam_t* p;
} QConvArg_t;

// 每核只用自己的小 tile 工作区, 块分配在 nnc_qconv_run 内按 (tid, coreNum) 静态划分
static void schedQConv(void* va, u32_t tid, u32_t b, u32_t e)
{
    QConvArg_t* a = (QConvArg_t*)va;
    Nnc_Workspace_t* ws = schedWs(a->ctx, tid);
    u32_t t;

    for (t = b; t < e; t++)
    {
        if (nnc_qconv_run(a->p, a->in->data, (u8_t*)a->out->data, ws->tile, ws->capacity,
                          ws->positions, ws->channels, ws->reduction, tid, gThrNum) == 0)
        {
            a->base.err[tid] = 1u;
        }
    }
}

/*____________________ dispatch _______________________*/
// 单个算子: 校验/形状回写与 nnc_net_run 一致, 可并行部分走 Trk_PlatRun
static u8_t schedOpRun(Nnc_Ctx_t* ctx, const Nnc_OpEntry_t* e)
{
    const Nnc_Tensor_t* in0 = NULL;
    const Nnc_Tensor_t* in1 = NULL;
    Nnc_Tensor_t* out = NULL;
    u8_t ok = TRUE;

    if ((e->in[0] != NNC_BUF_NONE) && (e->in[0] < NNC_NUM_BUF))
    {
        in0 = &ctx->buf[e->in[0]];
    }
    if ((e->in[1] != NNC_BUF_NONE) && (e->in[1] < NNC_NUM_BUF))
    {
        in1 = &ctx->buf[e->in[1]];
    }
    if (e->out < NNC_NUM_BUF)
    {
        out = &ctx->buf[e->out];
    }
    if (((e->in[0] != NNC_BUF_NONE) && (in0 == NULL)) ||
        ((e->in[1] != NNC_BUF_NONE) && (in1 == NULL)) ||
        ((e->out != NNC_BUF_NONE) && (out == NULL)))
    {
        return FALSE;
    }
    (void)in1;

    switch (e->op)
    {
        case NNC_OP_PILLARIZE:
            if ((in0 == NULL) || (in0->w != 6u))
            {
                return FALSE;
            }
            return nnc_pillarize(ctx, in0->data, in0->h, ctx->pillar, &ctx->pillarNum);

        case NNC_OP_VFE:
        {
            const Nnc_VfeParam_t* p;

            if (e->param >= NNC_MAX_VFE_PARAM)
            {
                return FALSE;
            }
            p = &ctx->param.vfe[e->param];
            if ((in0 == NULL) || (out == NULL) || (out->data == NULL) ||
                (out->c != p->cout) ||
                ((u64_t)ctx->pillarNum * (u64_t)out->c > schedCap(out)) ||
                (ctx->pillarNum > NNC_ATTN_MAX_M))
            {
                return FALSE;
            }
            out->h = ctx->pillarNum;
            out->w = 1u;
            {
                VfeArg_t a;

                memset(&a, 0, sizeof(a));
                a.ctx = ctx;
                a.pts = in0->data;
                a.pillars = ctx->pillar;
                a.p = p;
                a.out = out->data;
                Trk_PlatRun(schedVfeRows, &a, ctx->pillarNum);
                ok = schedOk(&a.base);
            }
            return ok;
        }

        case NNC_OP_ATTENTION:
        {
            const Nnc_AttnParam_t* p;

            if (e->param >= NNC_MAX_ATTN_PARAM)
            {
                return FALSE;
            }
            p = &ctx->param.attn[e->param];
            if ((in0 == NULL) || (in0->c != p->d))
            {
                return FALSE;
            }
#if defined(NNC_USE_NEON)
            return nnc_attention(&ctx->ws, in0->data, in0->h, p);
#else
            return schedAttention(ctx, in0->data, in0->h, p);
#endif
        }

        case NNC_OP_SCATTER:
            if ((in0 == NULL) || (out == NULL) || (in0->c != out->c))
            {
                return FALSE;
            }
            return schedScatter(ctx, ctx->pillar, ctx->pillarNum, in0->data, out);

        case NNC_OP_SCATTER_U8:
            if ((in0 == NULL) || (out == NULL) || (in0->dtype != NNC_DTYPE_F32) ||
                (out->dtype != NNC_DTYPE_U8) || (in0->c != out->c) ||
                (out->c != NNC_SPATIAL_C) || (out->h != ctx->geo.gridY) ||
                (out->w != ctx->geo.gridX))
            {
                return FALSE;
            }
            return schedScatterQuant(ctx, ctx->pillar, ctx->pillarNum, in0->data, out);

        case NNC_OP_CONV2D:
        case NNC_OP_CONVTRANSPOSE2D:
        {
            const Nnc_ConvParam_t* p;
            u32_t hout;
            u32_t wout;
            u64_t need;

            if (e->param >= NNC_MAX_CONV_PARAM)
            {
                return FALSE;
            }
            if ((in0 == NULL) || (out == NULL) || (out->data == NULL) ||
                (in0->data == NULL))
            {
                return FALSE;
            }
            // 量化输入走共享整数后端 + 本核小 tile, 与 FP32 路径同一算子表/几何校验
            if (in0->dtype != NNC_DTYPE_F32)
            {
                const Nnc_QConvParam_t* q = &ctx->param.qconv[e->param];
                QConvArg_t a;

                if (q->transposed != 0u)
                {
                    hout = in0->h * q->k;
                    wout = in0->w * q->k;
                }
                else
                {
                    hout = nnc_conv_out_size(in0->h, q->k, q->stride, q->pad);
                    wout = nnc_conv_out_size(in0->w, q->k, q->stride, q->pad);
                }
                need = (u64_t)q->cout * (u64_t)hout * (u64_t)wout;
                if ((hout == 0u) || (wout == 0u) || (need > schedCap(out)) ||
                    (in0->c != q->cin) || (out->c != q->cout))
                {
                    return FALSE;
                }
                out->h = hout;
                out->w = wout;
                memset(&a, 0, sizeof(a));
                a.ctx = ctx;
                a.in = in0;
                a.out = out;
                a.p = q;
                Trk_PlatRun(schedQConv, &a, gThrNum);
                return schedOk(&a.base);
            }
            p = &ctx->param.conv[e->param];
            if ((p->w == NULL) || (p->b == NULL) || (in0->c != p->cin))
            {
                return FALSE;
            }
            if (e->op == NNC_OP_CONV2D)
            {
                if ((p->k != 1u) && (p->k != 3u))
                {
                    return FALSE;
                }
                if ((p->s != 1u) && (p->s != 2u))
                {
                    return FALSE;
                }
                if (p->cout > NNC_CONV_COUT_MAX)
                {
                    return FALSE;
                }
                if ((p->cin * p->k * p->k) >
                    (NNC_IM2COL_CIN_MAX * NNC_IM2COL_K_MAX * NNC_IM2COL_K_MAX))
                {
                    return FALSE;
                }
                hout = nnc_conv_out_size(in0->h, p->k, p->s, p->prepad + p->pad);
                wout = nnc_conv_out_size(in0->w, p->k, p->s, p->prepad + p->pad);
            }
            else
            {
                if ((p->k != 2u) && (p->k != 4u))
                {
                    return FALSE;
                }
                if (p->s != p->k)
                {
                    return FALSE;
                }
                // 与 NEON 路径同口径: 权重重排区须装进 im2col 借用区
                if ((u64_t)p->cout * (u64_t)p->cin >
                    (u64_t)(NNC_IM2COL_COLS * NNC_IM2COL_CIN_MAX *
                            NNC_IM2COL_K_MAX * NNC_IM2COL_K_MAX))
                {
                    return FALSE;
                }
                hout = in0->h * p->k;
                wout = in0->w * p->k;
            }
            need = (u64_t)p->cout * (u64_t)hout * (u64_t)wout;
            if ((hout == 0u) || (wout == 0u) || (need > schedCap(out)))
            {
                return FALSE;
            }
            out->c = p->cout;
            out->h = hout;
            out->w = wout;
            if (e->op == NNC_OP_CONV2D)
            {
                ConvArg_t a;

                memset(&a, 0, sizeof(a));
                a.ctx = ctx;
                a.in = in0;
                a.out = out;
                a.p = p;
                a.hout = hout;
                a.wout = wout;
                Trk_PlatRun(schedConvRows, &a, hout);
                ok = schedOk(&a.base);
            }
            else
            {
                ConvTArg_t a;
                u32_t npix = in0->h * in0->w;
                u32_t nblk = (npix + NNC_IM2COL_COLS - 1u) / NNC_IM2COL_COLS;

                memset(&a, 0, sizeof(a));
                a.ctx = ctx;
                a.in = in0;
                a.out = out;
                a.p = p;
                a.npix = npix;
                Trk_PlatRun(schedConvTBlocks, &a, nblk);
                ok = schedOk(&a.base);
            }
            return ok;
        }

        case NNC_OP_QUANTIZE:
            if ((in0 == NULL) || (out == NULL))
            {
                return FALSE;
            }
            out->c = in0->c;
            out->h = in0->h;
            out->w = in0->w;
            return nnc_quantize(ctx, in0, out);

        case NNC_OP_DEQUANTIZE:
            if ((in0 == NULL) || (out == NULL))
            {
                return FALSE;
            }
            out->c = in0->c;
            out->h = in0->h;
            out->w = in0->w;
            return nnc_dequantize(ctx, in0, out);

        case NNC_OP_CONCAT:
        {
            CatArg_t a;
            u32_t num = 0u;
            u32_t totalC = 0u;
            u64_t need;
            u32_t b;

            memset(&a, 0, sizeof(a));
            for (b = 0u; b < 3u; b++)
            {
                if (e->in[b] == NNC_BUF_NONE)
                {
                    break;
                }
                if ((e->in[b] >= NNC_NUM_BUF) || (ctx->buf[e->in[b]].data == NULL))
                {
                    return FALSE;
                }
                a.in[num] = &ctx->buf[e->in[b]];
                totalC += a.in[num]->c;
                num++;
            }
            if ((out == NULL) || (out->data == NULL) || (num == 0u) ||
                (a.in[0]->h == 0u) || (a.in[0]->w == 0u))
            {
                return FALSE;
            }
            for (b = 0u; b < num; b++)
            {
                if ((a.in[b]->h != a.in[0]->h) || (a.in[b]->w != a.in[0]->w))
                {
                    return FALSE;
                }
            }
            need = (u64_t)totalC * (u64_t)a.in[0]->h * (u64_t)a.in[0]->w;
            if (need > schedCap(out))
            {
                return FALSE;
            }
            out->c = totalC;
            out->h = a.in[0]->h;
            out->w = a.in[0]->w;
            if (out->dtype == NNC_DTYPE_U8)
            {
                // 量化 Concat: 各输入按离线比例对齐, 单次 RNE; 逐字节与 nnc_net_run 一致
                u32_t opIndex = (u32_t)(e - ctx->ops);
                const Nnc_QConcatParam_t* qc = &ctx->param.qconcat[opIndex];

                return nnc_concat_quant(ctx, a.in, num, out, qc->mult, qc->shift);
            }
            a.num = num;
            a.plane = out->h * out->w;
            a.out = out->data;
            Trk_PlatRun(schedConcatCh, &a, totalC);
            ok = schedOk(&a.base);
            return ok;
        }

        case NNC_OP_ADD:
        {
            AddArg_t a;
            u32_t n;

            if ((in0 == NULL) || (in1 == NULL) || (out == NULL) ||
                (in0->data == NULL) || (in1->data == NULL) || (out->data == NULL))
            {
                return FALSE;
            }
            if ((in0->c != in1->c) || (in0->h != in1->h) || (in0->w != in1->w) ||
                (out->c != in0->c) || (out->h != in0->h) || (out->w != in0->w))
            {
                return FALSE;
            }
            memset(&a, 0, sizeof(a));
            a.a = in0->data;
            a.b = in1->data;
            a.out = out->data;
            n = out->c * out->h * out->w;
            Trk_PlatRun(schedAddElems, &a, n);
            ok = schedOk(&a.base);
            return ok;
        }

        case NNC_OP_DECODE_NMS:
            if (e->param >= NNC_MAX_DEC_PARAM)
            {
                return FALSE;
            }
            return nnc_decode_nms(ctx, in0, &ctx->param.dec[e->param], ctx->det, &ctx->detNum);

        case NNC_OP_DECODE_NMS_ELLIPSE:
            if (e->param >= NNC_MAX_ELL_PARAM)
            {
                return FALSE;
            }
            return nnc_decode_nms_ellipse(ctx, in0, &ctx->param.ell[e->param], ctx->det,
                                          &ctx->detNum);

        default:
            // 未知算子必须失败; 支持的稀疏图已在入口明确串行回退
            Trk_Log(TRK_LOG_ERR, "sched: op=%d 不支持多核调度", (int)e->op);
            return FALSE;
    }
}

// 按需分配每核小型工作区: 只含阶段 scratch union + tile, 前后各 64B canary
static u8_t schedEnsureWs(Nnc_Ctx_t* ctx, u32_t coreNum)
{
    u32_t i;
    size_t coreBytes = nnc_workspace_core_bytes(ctx);

    if (!coreBytes)
    {
        return FALSE;
    }
    if ((gThrNum == coreNum) && (gThrBytes[1] == coreBytes))
    {
        return TRUE;
    }
    Trk_SchedDeinit();
    for (i = 1u; i < coreNum; i++)
    {
        void* p = NULL;

        if (posix_memalign(&p, 64u, coreBytes + 2u * SCHED_CANARY_LEN) != 0)
        {
            Trk_SchedDeinit();
            return FALSE;
        }
        memset(p, SCHED_CANARY_BYTE, coreBytes + 2u * SCHED_CANARY_LEN);
        if (!nnc_workspace_bind_core(ctx, &gThrWs[i], (u8_t*)p + SCHED_CANARY_LEN))
        {
            free(p);
            Trk_SchedDeinit();
            return FALSE;
        }
        gThrMem[i] = p;
        gThrBytes[i] = coreBytes;
    }
    gThrNum = coreNum;
    return TRUE;
}

// 每核 canary 未越界: 推理后检查, 任一破坏即 Fault
static u8_t schedCanaryOk(void)
{
    u32_t i, j;

    for (i = 1u; i < gThrNum; i++)
    {
        const u8_t* p = (const u8_t*)gThrMem[i];
        for (j = 0u; j < SCHED_CANARY_LEN; j++)
        {
            if ((p[j] != SCHED_CANARY_BYTE) ||
                (p[SCHED_CANARY_LEN + gThrBytes[i] + j] != SCHED_CANARY_BYTE))
            {
                return FALSE;
            }
        }
    }
    return TRUE;
}

/*____________________ interface ______________________*/
u8_t Trk_SchedRun(Nnc_Ctx_t* ctx, u32_t coreNum, u32_t coreMask)
{
    u32_t i;
    u8_t ok = TRUE;

    if ((ctx == NULL) || (coreNum < 2u) || (coreNum > TRK_CORE_MAX))
    {
        return FALSE;
    }
    if (Trk_PlatCoreNum() != coreNum)
    {
        Trk_Log(TRK_LOG_ERR, "sched: 平台 coreNum=%u 与调度 coreNum=%u 不一致",
                Trk_PlatCoreNum(), coreNum);
        return FALSE;
    }
    (void)coreMask;
    if (ctx->state != Nnc_State_Ready)
    {
        return FALSE;
    }
    if (ctx->opNum > NNC_MAX_OPS)
    {
        ctx->state = Nnc_State_Fault;
        return FALSE;
    }
    // 新稀疏 op 先明确整图串行回退: 复用 nn_com 坐标继承状态机, 不伪装成并行完成
    for (i = 0u; i < ctx->opNum; i++)
    {
        if ((ctx->ops[i].op >= NNC_OP_SPARSE_BUILD) &&
            (ctx->ops[i].op <= NNC_OP_SPARSE_FROM_DENSE))
        {
            return nnc_net_run(ctx);
        }
    }
    if (schedEnsureWs(ctx, coreNum) == FALSE)
    {
        Trk_Log(TRK_LOG_ERR, "sched: 每核工作区分配失败");
        return FALSE;
    }
    ctx->sparseSel = 0u;
    ctx->sparseHasCoord = 0u;
    ctx->sparseNum = 0u;

    for (i = 0u; (i < ctx->opNum) && (ok != FALSE); i++)
    {
        ok = schedOpRun(ctx, &ctx->ops[i]);
        if ((ok != FALSE) && (ctx->hook != NULL))
        {
            ctx->hook(ctx->hookArg, i);   // 与 nnc_net_run 同一测试侧观察点
        }
    }
    if ((ok != FALSE) && !schedCanaryOk())
    {
        Trk_Log(TRK_LOG_ERR, "sched: 每核工作区 canary 越界");
        ok = FALSE;
    }
    if (ok == FALSE)
    {
        ctx->state = Nnc_State_Fault;
    }
    return ok;
}

void Trk_SchedDeinit(void)
{
    u32_t i;

    for (i = 1u; i < TRK_CORE_MAX; i++)
    {
        free(gThrMem[i]);
        gThrMem[i] = NULL;
        gThrBytes[i] = 0u;
        memset(&gThrWs[i], 0, sizeof(gThrWs[i]));
    }
    gThrNum = 0u;
}
