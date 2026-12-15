#include "trk_internal.h"
#include "trk_postprocess.h"
#include <stdlib.h>
#include <limits.h>

// 模型适配: pack → 统一内存池 (激活 + 阶段共享区合一) → logits; 后处理由专门应用层显式调用
// 三分支按分支名顺序串行执行, 两种内存模式 (Trk_ModelSetReuse / TRK_MODEL_REUSE):
//   复用 (默认): 三支共用一个 Nnc_Ctx_t、一块统一内存池、一份工作区、一份权重 (权重 SHA 相同才共享)
//   不复用:     每支各持 ctx/池/工作区/权重, 与三支各持的旧行为逐字节一致
// 统一池一次分配, 布局 [首 canary 64B | 激活区 | 阶段共享区 | 尾 canary 64B]:
//   激活区按 liveness 逐 buf 生命周期排布, buf 视图指向池内偏移, 不重叠但跨段复用;
//   阶段共享区 (pillar/map/pair/cand 等七块逐帧中间量) 是池尾常驻段, 与激活区地址互斥,
//   三支同址轮换, 由 nnc_stage_bind 落指针.
// 单支 API (Trk_ModelOpen/Execute/Run/InputBuf/Context) 只操作实例 0, 保持旧行为不变
#define MDL_CAP_SCATTER (NNC_SPATIAL_C * NNC_SPATIAL_H_DEFAULT * NNC_SPATIAL_W_DEFAULT)
static const u32_t mdlAttnWant[12] = {3072u, 96u, 1024u, 32u, 32u, 32u, 1024u, 32u, 1024u, 32u, 32u, 32u};

// 单个分支实例: 只持指针与描述; ctx/池/工作区物理块在 Open 阶段按复用模式统一分配
typedef struct
{
    Nnc_Ctx_t* ctx;         // 运行上下文 (复用模式下三支指向同一实例)
    Trk_ModelPack_t pack;
    void* owned[NNC_NUM_BUF];   // legacy/扩展包: 逐 buf 视图 (指向池内生命周期切分)
    u32_t actOff[NNC_NUM_BUF];  // 生命周期排布: buf 视图在池内字节偏移
    u8_t* act;              // 统一池基址 (首尾各 64B canary, 激活区紧跟首 canary)
    u32_t actBytes;         // 本支激活区深 (v2 = arenaBytes; 扩展包 = 生命周期切分深)
    u32_t actCap;           // 底层块容量 (= 2 canary + 激活区 + 阶段共享区)
    u32_t stageOff;         // 阶段共享区在池内偏移 (= 首 canary + align64(激活区深))
    void* wsMem;            // 阶段 scratch + 本核 tile 的共享/单核工作区
    u32_t wsBytes;
    u8_t ownsCtx, ownsAct, ownsWs;   // 复用模式下仅首支置位, 关闭时逐支回收
    u8_t weightsBorrowed;   // 1: pack.weights 指向首支共享块, 释放时不得 free
    u8_t loaded, post;
    u32_t out;              // 图输出 buf
    u32_t lastM;            // 最近一次该支推理的柱数 (复用 ctx 只存末支, 诊断时回填)
    char dir[TRK_PATH_MAX]; // 包目录 (日志/诊断)
} MdlInst_t;

// legacy 包逐 buf 容量: buf1 (VFE 输出 32xM) 的 M 按运行期 maxPillars, 其余编译期常量
static u32_t mdlCapOf(const MdlInst_t* m, u32_t i)
{
    static const u32_t base[NNC_NUM_BUF] = {
        65535u * 6u, 0u, MDL_CAP_SCATTER, 256000u, 256000u, 256000u, 64000u, 64000u,
        16000u,      16000u, 256000u, 256000u, 256000u, 768000u, 20000u, 256000u};

    if ((i == 1u) && (m->ctx != NULL))
    {
        return m->ctx->maxPillars * NNC_VFE_OUT;
    }
    return base[i];
}

static MdlInst_t gMdl[TRK_MAX_BRANCH];
static u32_t gMdlCount;                 // 已打开分支数 (0 = 未加载)
static u32_t gMdlCoreNum = 1u, gMdlCoreMask;
static u8_t gReuseWant = 1u;            // 调用方意愿 (Trk_ModelSetReuse / 环境变量)
static u8_t gMdlReuse = 1u;             // 本次 Open 实际生效的复用模式

#define MDL_CANARY_BYTE (0xA5u)
#define MDL_CANARY_LEN  (64u)

static u32_t mdlAlign64(u32_t v)
{
    return (v + (MDL_CANARY_LEN - 1u)) & ~(MDL_CANARY_LEN - 1u);
}

// seg2 的 off 是字节偏移, v1 的 f32 seg.off 是 f32 元素偏移
static const f32_t* mdlSeg(const Trk_ModelPack_t* pk, u32_t id, u32_t want)
{
    if ((id >= pk->nSegs) || (pk->segs[id].cnt != want))
    {
        return NULL;
    }
    if (pk->version == 2u)
    {
        return (const f32_t*)(const void*)((const u8_t*)pk->weights + pk->segs[id].off);
    }
    return &pk->weights[pk->segs[id].off];
}

// 量化段 (v1 qseg / v2 seg2): off 均为字节偏移, dtype 为 2=s8/3=s32/4=u32
static const void* mdlQSeg(const Trk_ModelPack_t* pk, u32_t id, u32_t dtype, u32_t want)
{
    if ((id >= pk->nSegs) || (pk->segs[id].dtype != dtype) || (pk->segs[id].cnt != want))
    {
        return NULL;
    }
    return (const void*)((const u8_t*)pk->weights + pk->segs[id].off);
}

// 扩展包单 buf 元素字节数: u8/s8=1, u16/s16 与坐标 u16=2, f32=4
static u32_t mdlTensorElem(const Trk_ModelPack_t* pk, u32_t i)
{
    if (!pk->extended)
    {
        return 4u;
    }
    if (pk->tensors[i].u16)
    {
        return 2u;
    }
    if (pk->tensors[i].dtype == 1u)
    {
        return (pk->tensors[i].qtype >= 2u) ? 2u : 1u;
    }
    return 4u;
}

// 段存在性与元素数检查 (dtype 已由 pkValidateV2 逐层校验)
static u8_t mdlSegN(const Trk_ModelPack_t* pk, u32_t id, u64_t want)
{
    return (id < pk->nSegs) && ((u64_t)pk->segs[id].cnt == want);
}

// 统一池 canary 完整性 (v2): 池首尾各 64B, 每次推理后检查, 越界即 Fault
static u8_t mdlArenaOk(const MdlInst_t* m)
{
    u32_t i;

    if (m->pack.version != 2u)
    {
        return TRUE;
    }
    if ((m->act == NULL) || (m->actCap < 2u * MDL_CANARY_LEN))
    {
        return FALSE;
    }
    for (i = 0u; i < MDL_CANARY_LEN; i++)
    {
        if ((m->act[i] != MDL_CANARY_BYTE) ||
            (m->act[m->actCap - MDL_CANARY_LEN + i] != MDL_CANARY_BYTE))
        {
            return FALSE;
        }
    }
    return TRUE;
}

// 每次推理前重新布防池首尾 canary (池尾位于阶段共享区之后)
static void mdlArmCanary(MdlInst_t* m)
{
    if ((m->pack.version == 2u) && (m->act != NULL) && (m->actCap >= 2u * MDL_CANARY_LEN))
    {
        memset(m->act, MDL_CANARY_BYTE, MDL_CANARY_LEN);
        memset(m->act + m->actCap - MDL_CANARY_LEN, MDL_CANARY_BYTE, MDL_CANARY_LEN);
    }
}

static u8_t mdlBindParams(MdlInst_t* m)
{
    const Trk_ModelPack_t* pk = &m->pack;
    Nnc_Ctx_t* ctx = m->ctx;
    u32_t i, j;

    for (i = 0u; i < pk->nLayers; i++)
    {
        const Trk_LayerDesc_t* l = &pk->layers[i];
        Nnc_ConvParam_t* p = &ctx->param.conv[i];
        p->cin = l->cin;
        p->cout = l->cout;
        p->k = l->k;
        p->s = l->s;
        p->prepad = l->prepad;
        p->pad = l->pad;
        p->relu = l->relu;
        if (pk->quant[i].present)
        {
            continue;   // 量化层由 mdlBindQuant 绑 s8/s32/定点参数, 不按 f32 解释 qseg
        }
        p->w = mdlSeg(pk, l->wSeg, l->cin * l->cout * l->k * l->k);
        p->b = mdlSeg(pk, l->bSeg, l->cout);
        if (!p->w || !p->b)
        {
            return FALSE;
        }
    }
    for (i = 0u; i < pk->nSparse; i++)
    {
        const Trk_SparseDesc_t* s = &pk->sparse[i];
        Nnc_SparseParam_t* p = &ctx->param.sparse[i];
        p->cin = s->cin;
        p->cout = s->cout;
        p->h = s->gridH;
        p->w = s->gridW;
        p->k = s->k;
        p->s = s->s;
        p->pad = s->pad;
        p->relu = (u8_t)s->relu;
        p->subm = (u8_t)s->subm;
        if ((s->op <= TRK_OP_SPARSE_STRIDED) && !s->hasQ)
        {
            p->wgt = mdlSeg(pk, s->wSeg, s->cin * s->cout * 9u);
            p->bias = mdlSeg(pk, s->bSeg, s->cout);
            if (!p->wgt || !p->bias)
            {
                return FALSE;
            }
        }
    }
    for (i = 0u; i < TRK_PACK_MAX_FRONT; i++)
    {
        const Trk_FrontDesc_t* v = &pk->vfe[i];
        const Trk_FrontDesc_t* a = &pk->attn[i];
        if (v->present || (!pk->extended && i == 0u))
        {
            Nnc_VfeParam_t* p = &ctx->param.vfe[i];
            p->cin = v->present ? v->cin : NNC_VFE_IN;
            p->cout = v->present ? v->cout : NNC_VFE_OUT;
            p->w = mdlSeg(pk, v->present ? v->seg[0] : 0u, p->cin * p->cout);
            p->b = mdlSeg(pk, v->present ? v->seg[1] : 1u, p->cout);
            if (!p->w || !p->b)
            {
                return FALSE;
            }
        }
        if (a->present || (!pk->extended && i == 0u))
        {
            Nnc_AttnParam_t* p = &ctx->param.attn[i];
            const f32_t* s[12];
            p->d = NNC_ATTN_D;
            p->f = NNC_ATTN_F;
            if (a->present)
            {
                memcpy(&p->lnEps, &a->epsBits, sizeof(p->lnEps));
            }
            else
            {
                f64_t d;
                if (!Trk_ModelPackGet(pk, "attn_ln_eps", 0u, &d) || ((f32_t)d != NNC_ATTN_LN_EPS))
                {
                    return FALSE;
                }
                p->lnEps = (f32_t)d;
            }
            for (j = 0u; j < 12u; j++)
            {
                s[j] = mdlSeg(pk, a->present ? a->seg[j] : 2u + j, mdlAttnWant[j]);
                if (!s[j])
                {
                    return FALSE;
                }
            }
            p->wqkv = s[0];
            p->bqkv = s[1];
            p->wout = s[2];
            p->bout = s[3];
            p->ln1W = s[4];
            p->ln1B = s[5];
            p->wff1 = s[6];
            p->bff1 = s[7];
            p->wff2 = s[8];
            p->bff2 = s[9];
            p->ln2W = s[10];
            p->ln2B = s[11];
        }
    }
    return TRUE;
}

// v2 量化绑定: 逐层 s8 权重 / s32 bias / 定点 requant 参数, 三个头各自 Q 参数
static u8_t mdlBindQuant(MdlInst_t* m)
{
    const Trk_ModelPack_t* pk = &m->pack;
    Nnc_Ctx_t* ctx = m->ctx;
    u32_t i, j;

    if (pk->version != 2u)
    {
        // v1 扩展包量化: 逐层 qlayer + slayer_q 参数绑定 (dtype 取 NNC_QDType_t)
        for (i = 0u; i < pk->nLayers; i++)
        {
            const Trk_LayerDesc_t* l = &pk->layers[i];
            const Trk_QuantLayer_t* q = &pk->quant[i];
            const Trk_TensorDesc_t* ti = &pk->tensors[l->bufIn];
            const Trk_TensorDesc_t* to = &pk->tensors[l->bufOut];
            Nnc_QConvParam_t* p = &ctx->param.qconv[i];

            if (!q->present)
            {
                continue;
            }
            if (!ti->present || !to->present || (ti->dtype != 1u) || (to->dtype != 1u) ||
                (ti->qtype != to->qtype) || (ti->qtype > 3u) ||
                !mdlQSeg(pk, l->wSeg, 2u, l->cin * l->cout * l->k * l->k) ||
                !mdlQSeg(pk, l->bSeg, 3u, l->cout) ||
                !mdlQSeg(pk, q->multiplier, 3u, l->cout) ||
                !mdlQSeg(pk, q->shift, 4u, l->cout) || !mdlSegN(pk, q->scales, l->cout))
            {
                return FALSE;
            }
            memset(p, 0, sizeof(*p));
            p->cin = l->cin;
            p->cout = l->cout;
            p->h = ti->h;
            p->w = ti->w;
            p->k = l->k;
            p->stride = l->s;
            p->pad = l->pad;
            p->transposed = (u32_t)(l->op == TRK_OP_CONVTRANSPOSE2D);
            p->signedInput = 0u;
            p->dtype = ti->qtype;
            p->zeroPoint = (s32_t)ti->zeroPoint;
            p->outZeroPoint = (s32_t)to->zeroPoint;
            p->relu = l->relu;
            p->weight = (const int8_t*)mdlQSeg(pk, l->wSeg, 2u, l->cin * l->cout * l->k * l->k);
            p->bias = (const int32_t*)mdlQSeg(pk, l->bSeg, 3u, l->cout);
            p->multiplier = (const int32_t*)mdlQSeg(pk, q->multiplier, 3u, l->cout);
            p->shift = (const uint32_t*)mdlQSeg(pk, q->shift, 4u, l->cout);
        }
        for (i = 0u; i < pk->nSparse; i++)
        {
            const Trk_SparseDesc_t* s = &pk->sparse[i];
            Nnc_QSparseParam_t* p = &ctx->param.qsparse[i];

            if (!s->hasQ)
            {
                continue;
            }
            if ((s->qtype > 3u) || (s->bufIn >= TRK_PACK_MAX_BUFS) ||
                (s->bufOut >= TRK_PACK_MAX_BUFS) ||
                !mdlQSeg(pk, s->wSeg, 2u, s->cin * s->cout * 9u) ||
                !mdlQSeg(pk, s->bSeg, 3u, s->cout) ||
                !mdlQSeg(pk, s->multSeg, 3u, s->cout) ||
                !mdlQSeg(pk, s->shiftSeg, 4u, s->cout) || !mdlSegN(pk, s->scalesSeg, s->cout))
            {
                return FALSE;
            }
            memset(p, 0, sizeof(*p));
            p->cin = s->cin;
            p->cout = s->cout;
            p->h = s->gridH;
            p->w = s->gridW;
            p->k = s->k;
            p->s = s->s;
            p->pad = s->pad;
            p->relu = (u8_t)s->relu;
            p->subm = (u8_t)s->subm;
            p->dtype = s->qtype;
            p->zeroPoint = (s32_t)pk->tensors[s->bufIn].zeroPoint;
            p->outZeroPoint = (s32_t)pk->tensors[s->bufOut].zeroPoint;
            p->wgt = (const int8_t*)mdlQSeg(pk, s->wSeg, 2u, s->cin * s->cout * 9u);
            p->bias = (const int32_t*)mdlQSeg(pk, s->bSeg, 3u, s->cout);
            p->multiplier = (const int32_t*)mdlQSeg(pk, s->multSeg, 3u, s->cout);
            p->shift = (const uint32_t*)mdlQSeg(pk, s->shiftSeg, 4u, s->cout);
        }
        return TRUE;
    }
    for (i = 0u; i < pk->nLayers; i++)
    {
        const Trk_LayerDesc_t* l = &pk->layers[i];
        const Trk_QuantLayer_t* q = &pk->quant[i];
        const Trk_TensorDesc_t* ti = &pk->tensors[l->bufIn];
        const Trk_TensorDesc_t* to = &pk->tensors[l->bufOut];
        Nnc_QConvParam_t* p = &ctx->param.qconv[i];

        // 段偏移均由 64B 对齐的 blob 基数加出, s32/u32 视图满足 4B 对齐
        if (!q->present || !ti->present || !to->present ||
            !mdlSegN(pk, l->wSeg, (u64_t)l->cin * l->cout * l->k * l->k) ||
            !mdlSegN(pk, l->bSeg, l->cout) ||
            !mdlSegN(pk, q->multiplier, l->cout) ||
            !mdlSegN(pk, q->shift, l->cout) ||
            !mdlSegN(pk, q->scales, l->cout))
        {
            return FALSE;
        }
        memset(p, 0, sizeof(*p));
        p->cin = l->cin;
        p->cout = l->cout;
        p->h = ti->h;
        p->w = ti->w;
        p->k = l->k;
        p->stride = l->s;
        p->pad = l->pad;
        p->transposed = (u32_t)(l->op == TRK_OP_CONVTRANSPOSE2D);
        p->signedInput = 0u;
        p->dtype = nnc_tensor_qtype(ti->dtype);
        p->zeroPoint = (s32_t)ti->zeroPoint;
        p->outZeroPoint = (s32_t)to->zeroPoint;
        p->relu = l->relu;
        p->weight = (const int8_t*)(const void*)((const u8_t*)pk->weights + pk->segs[l->wSeg].off);
        p->bias = (const int32_t*)(const void*)((const u8_t*)pk->weights + pk->segs[l->bSeg].off);
        p->multiplier =
            (const int32_t*)(const void*)((const u8_t*)pk->weights + pk->segs[q->multiplier].off);
        p->shift = (const uint32_t*)(const void*)((const u8_t*)pk->weights + pk->segs[q->shift].off);
    }
    for (i = 0u; i < pk->nOps; i++)
    {
        const Trk_QuantConcat_t* qc = &pk->qconcat[i];
        Nnc_QConcatParam_t* p = &ctx->param.qconcat[i];

        if (!qc->present)
        {
            continue;
        }
        for (j = 0u; j < qc->n; j++)
        {
            p->mult[j] = qc->mult[j];
            p->shift[j] = qc->shift[j];
        }
    }
    return TRUE;
}

static void mdlReset(MdlInst_t* m)
{
    const Trk_ModelPack_t* pk = &m->pack;
    Nnc_Ctx_t* ctx = m->ctx;
    u32_t i, j;

    ctx->state = Nnc_State_Ready;
    ctx->detNum = 0u;
    ctx->pillarNum = 0u;
    ctx->sparseSel = 0u;
    ctx->sparseHasCoord = 0u;
    ctx->sparseNum = 0u;
    if (pk->version == 2u)
    {
        // 单一 arena: 逻辑 tensor 只按 pack 偏移绑定视图, 复位 dtype/scale/zp
        for (i = 0u; i < NNC_NUM_BUF; i++)
        {
            Nnc_Tensor_t* b = &ctx->buf[i];
            const Trk_TensorDesc_t* t = &pk->tensors[i];

            if (!t->present)
            {
                memset(b, 0, sizeof(*b));
                b->scale = 1.f;
                continue;
            }
            // 尺寸探测阶段 act 可能尚未分配: 只置空视图, 不在此刻解引用
            b->data = (m->act == NULL)
                          ? NULL
                          : (f32_t*)(void*)(m->act + MDL_CANARY_LEN + (size_t)t->offset);
            b->cap = t->cap;
            b->c = t->c;
            b->h = t->h;
            b->w = t->w;
            b->dtype = t->dtype;
            memcpy(&b->scale, &t->scaleBits, sizeof(b->scale));
            b->zeroPoint = t->zeroPoint;
        }
        return;
    }
    for (i = 0u; i < NNC_NUM_BUF; i++)
    {
        Nnc_Tensor_t* b = &ctx->buf[i];
        b->data = m->owned[i];
        b->cap = pk->extended ? pk->tensors[i].cap : mdlCapOf(m, i);
        b->c = pk->extended ? pk->tensors[i].c : 0u;
        b->h = pk->extended ? pk->tensors[i].h : 0u;
        b->w = pk->extended ? pk->tensors[i].w : 0u;
        // 复用模式下 ctx 可能刚跑过其它支或 v2 支, dtype/scale/zp 必须显式复位
        b->dtype = NNC_DTYPE_F32;
        b->scale = 1.f;
        b->zeroPoint = 0;
        if (pk->extended && (pk->tensors[i].dtype == 1u))
        {
            b->dtype = nnc_qtype_tensor(pk->tensors[i].qtype);
            memcpy(&b->scale, &pk->tensors[i].scaleBits, sizeof(b->scale));
            b->zeroPoint = (s32_t)pk->tensors[i].zeroPoint;
        }
        // 尺寸探测阶段 owned[] 尚未切分 (NULL): 不写常量, 绑定完成后再写
        if (pk->cinits[i].present && (m->owned[i] != NULL))
        {
            const Trk_CinitDesc_t* c = &pk->cinits[i];
            const f32_t* src = mdlSeg(pk, c->seg, c->cnt);
            u16_t* dst = (u16_t*)b->data;
            for (j = 0u; j < c->cnt; j++)
            {
                dst[j] = (u16_t)src[j];
            }
            b->c = 1u;
            b->h = c->cnt / 2u;
            b->w = 2u;
        }
    }
    if (!pk->extended)
    {
        ctx->buf[1].c = NNC_VFE_OUT;
        ctx->buf[1].h = ctx->maxPillars;
        ctx->buf[1].w = 1u;
        ctx->buf[2].c = NNC_SPATIAL_C;
        ctx->buf[2].h = NNC_SPATIAL_H_DEFAULT;
        ctx->buf[2].w = NNC_SPATIAL_W_DEFAULT;
    }
}

// 绑定本支几何/参数/算子表/后处理/buf 视图; 每次推理前调用 (复用模式下 ctx 在支间轮换)
static u8_t mdlBindCtx(MdlInst_t* m)
{
    Trk_ModelPack_t* pk = &m->pack;
    Nnc_Ctx_t* ctx = m->ctx;
    u32_t i;
    u8_t pillar = 0u;

    // 运行时柱几何: 取自 pack 的 geometry/pillar 行 (旧包落回 200x80 默认);
    // maxPillars 是 Open 时按各支最大值定的运行期容量, bind 不回退 (指针容量固定)
    nnc_geo_default(&ctx->geo);
    if (pk->geo.present &&
        !nnc_geo_set(&ctx->geo, pk->geo.gridW, pk->geo.gridH, pk->geo.maxPts,
                     pk->geo.voxel, pk->geo.pcr))
    {
        return FALSE;
    }
    if (!mdlBindParams(m) || !mdlBindQuant(m))
    {
        return FALSE;
    }
    for (i = 0u; i < pk->nOps; i++)
    {
        const Trk_OpEntry_t* e = &pk->ops[i];
        Nnc_OpEntry_t* o = &ctx->ops[i];
        u32_t j;
        o->op = (Nnc_OpId_t)e->op;
        o->param = e->param;
        for (j = 0u; j < 3u; j++)
        {
            // 254 (PILLAR 坐标哨兵) 原样透传给 net_run; 255 才是"无此 buf"
            o->in[j] = (e->in[j] == 255u) ? NNC_BUF_NONE : e->in[j];
        }
        o->out = (e->out == 255u) ? NNC_BUF_NONE : e->out;
        if (e->op == TRK_OP_PILLARIZE)
        {
            pillar = 1u;
        }
    }
    ctx->opNum = pk->nOps;
    m->post = pillar;
    if (pillar && !Trk_PostprocessBind(pk, &ctx->param.ell[0]))
    {
        return FALSE;
    }
    if ((pk->version == 2u) || pk->extended)
    {
        // 量化 tile 计划随 pack 变化: 复用 ctx 时必须逐支重设, 否则工作区尺寸/切块错配
        f64_t v;
        u32_t pos, ch, red, hasQ = 0u;

        if (pk->version == 2u)
        {
            hasQ = 1u;
        }
        else
        {
            for (i = 0u; i < pk->nLayers; i++)
            {
                if (pk->quant[i].present)
                {
                    hasQ = 1u;
                    break;
                }
            }
        }
        if (hasQ != 0u)
        {
            if (!Trk_ModelPackGet(pk, "qws_positions", 0u, &v))
            {
                return FALSE;
            }
            pos = (u32_t)v;
            if (!Trk_ModelPackGet(pk, "qws_channels", 0u, &v))
            {
                return FALSE;
            }
            ch = (u32_t)v;
            if (!Trk_ModelPackGet(pk, "qws_reduction", 0u, &v))
            {
                return FALSE;
            }
            red = (u32_t)v;
            ctx->ws.capacity = nnc_qworkspace_bytes(pos, ch, red);
            if (!ctx->ws.capacity)
            {
                return FALSE;
            }
            ctx->ws.positions = pos;
            ctx->ws.channels = ch;
            ctx->ws.reduction = red;
        }
        else
        {
            ctx->ws.capacity = 0u;
        }
    }
    mdlReset(m);
    return TRUE;
}

// 工作区绑定: 共享 attention 区 + 本核 union + 量化 tile; 复用模式下各支同址重绑
static u8_t mdlBindWs(MdlInst_t* m)
{
    Nnc_Ctx_t* ctx = m->ctx;
    size_t shared = nnc_workspace_shared_bytes(ctx);
    size_t core = nnc_workspace_core_bytes(ctx);
    size_t pool = shared;
    u8_t* sharedMem = NULL;

    if (!core || (m->wsMem == NULL))
    {
        return FALSE;
    }
    if (m->pack.version == 2u && m->pack.nScratch)
    {
        // 包内 scratch: 尺寸必须与本构建的共享 attention 区一致, 区间落在 arena 内
        const Trk_ScratchDesc_t* s = &m->pack.scratch[0];

        if (!s->present || (s->bytes != shared) || (m->act == NULL) ||
            ((u64_t)s->offset + s->bytes > m->actBytes) || (m->wsBytes < core))
        {
            return FALSE;
        }
        sharedMem = m->act + MDL_CANARY_LEN + (size_t)s->offset;
        pool = 0u;
    }
    else if ((u64_t)m->wsBytes < (u64_t)shared + core)
    {
        return FALSE;
    }
    memset(m->wsMem, 0, (pool == 0u) ? core : (shared + core));
    return nnc_workspace_bind_shared(ctx, sharedMem ? (void*)sharedMem : m->wsMem) &&
           nnc_workspace_bind_core(ctx, &ctx->ws, (u8_t*)m->wsMem + pool);
}

// buf 生命周期: 逐 op 扫描算子表, 记录每 buf 的首次写 (出生) 与最后一次读 (死亡).
// 读-写同 op 视为"先读后写" (双缓冲滚动), 死亡时刻 = 最后一次读的 op 序号;
// 从未被写的 buf (纯输入) 只占接口区, 不参与池内复用.
typedef struct
{
    u32_t born[NNC_NUM_BUF];    // 首次写的 op 序号 (0xFFFF = 未写)
    u32_t dead[NNC_NUM_BUF];    // 最后一次读的 op 序号 (0xFFFF = 永不读, 仅最终输出)
    u32_t isInput[NNC_NUM_BUF]; // 图输入 buf: 帧间由调用方写入, 视为 op0 前出生
} Mdl_Live_t;

static void mdlLiveness(const Trk_ModelPack_t* pk, Mdl_Live_t* lv)
{
    u32_t i, j;

    for (i = 0u; i < NNC_NUM_BUF; i++)
    {
        lv->born[i] = 0xFFFFu;
        lv->dead[i] = 0xFFFFu;
        lv->isInput[i] = 0u;
    }
    for (i = 0u; i < pk->nInputs; i++)
    {
        // input[] 标记按 buf id
    }
    for (i = 0u; i < NNC_NUM_BUF; i++)
    {
        if (pk->input[i] || pk->cinits[i].present)
        {
            lv->isInput[i] = 1u;
            lv->born[i] = 0u;   // 帧输入/常量坐标初值在 op0 之前已存在, 不得与活跃 buf 折叠
        }
    }
    for (i = 0u; i < pk->nOps; i++)
    {
        const Trk_OpEntry_t* e = &pk->ops[i];
        for (j = 0u; j < 3u; j++)
        {
            u32_t b = e->in[j];
            if ((b != TRK_PACK_BUF_NONE) && (b != TRK_PACK_BUF_PILLAR) && (b < NNC_NUM_BUF))
            {
                lv->dead[b] = i;   // 持续更新 = 最后一次读
            }
        }
        if ((e->out != TRK_PACK_BUF_NONE) && (e->out < NNC_NUM_BUF) &&
            (lv->born[e->out] == 0xFFFFu))
        {
            lv->born[e->out] = i;
        }
    }
}

// 本支激活池字节与逐 buf 偏移: 按 (born, dead) 生命周期区间做顺序 first-fit 折叠.
// 生命周期不重叠的 buf 共享同一段池空间 — 与逐 buf 独立切分相比,
// 稀疏段滚动 buf / dense 段 32ch 图 / head 中间量按生命周期折叠, 池深显著缩小.
// 折叠规则 (静态可论证): buf A 可与 buf B 同址 当且仅当
//   A.dead < B.born (A 最后一次读严格早于 B 首次写) 或 B.dead < A.born.
// 读-写同 op 的算子先读后写 (库实现保证), 因此 dead < born 即为安全的先后序.
// 无读者 (dead=0xFFFF) 的 buf 是最终输出, 跨帧保留, 不参与折叠.
typedef struct
{
    u32_t off;
    u32_t bytes;
    u32_t born;
    u32_t dead;
} Mdl_Slot_t;

static u8_t mdlActPlan(const MdlInst_t* m, u32_t* actBytes, u32_t off[NNC_NUM_BUF])
{
    const Trk_ModelPack_t* pk = &m->pack;
    Mdl_Live_t lv;
    Mdl_Slot_t slots[NNC_NUM_BUF];
    u32_t nSlots = 0u;
    u32_t depth = 0u;
    u32_t i;

    if (pk->version == 2u)
    {
        // v2 包: 逻辑张量视图在 arena 内由 pack 偏移给定, 池深 = arenaBytes
        *actBytes = pk->arenaBytes;
        return (pk->arenaBytes != 0u) ? TRUE : FALSE;
    }
    mdlLiveness(pk, &lv);
    for (i = 0u; i < NNC_NUM_BUF; i++)
    {
        off[i] = 0u;
    }
    for (i = 0u; i < NNC_NUM_BUF; i++)
    {
        u32_t cap = pk->extended ? pk->tensors[i].cap : mdlCapOf(m, i);
        u32_t elem = mdlTensorElem(pk, i);
        u32_t bytes;
        u32_t cand[NNC_NUM_BUF + 1u];
        u32_t nCand = 0u;
        u32_t c;
        u8_t placed = 0u;

        if (cap == 0u)
        {
            continue;
        }
        bytes = mdlAlign64(cap * elem);
        // first-fit: 候选位置 = 0 与各已排段的对齐末尾 (顺序试, 取第一个无冲突者)
        cand[nCand++] = 0u;
        for (c = 0u; c < nSlots; c++)
        {
            u32_t tail = mdlAlign64(slots[c].off + slots[c].bytes);
            u32_t seen = 0u;
            u32_t t;

            for (t = 0u; t < nCand; t++)
            {
                if (cand[t] == tail)
                {
                    seen = 1u;
                    break;
                }
            }
            if (!seen)
            {
                cand[nCand++] = tail;
            }
        }
        for (c = 0u; (c < nCand) && (placed == 0u); c++)
        {
            u32_t slot = cand[c];
            u8_t ok = TRUE;
            u32_t k;

            for (k = 0u; k < nSlots; k++)
            {
                u32_t kend = slots[k].off + slots[k].bytes;
                u8_t addrOverlap = (u8_t)(((slot < kend) && ((slot + bytes) > slots[k].off)) ? 1u : 0u);
                // 生命周期不重叠: 双方都有读者且一方严格先亡于另一方出生
                u8_t seqOk = (u8_t)(((slots[k].dead != 0xFFFFu) && (lv.dead[i] != 0xFFFFu) &&
                                     ((slots[k].dead < lv.born[i]) || (lv.dead[i] < slots[k].born))) ? 1u : 0u);

                if (addrOverlap && (seqOk == 0u))
                {
                    ok = FALSE;
                    break;
                }
            }
            if (ok)
            {
                off[i] = slot;
                placed = 1u;
            }
        }
        if (placed == 0u)
        {
            return FALSE;   // first-fit 不可能失败 (池尾候选恒无冲突), 防御
        }
        slots[nSlots].off = off[i];
        slots[nSlots].bytes = bytes;
        slots[nSlots].born = lv.born[i];
        slots[nSlots].dead = lv.dead[i];
        nSlots++;
        if ((off[i] + bytes) > depth)
        {
            depth = off[i] + bytes;
        }
    }
    *actBytes = depth;
    return (depth != 0u) ? TRUE : FALSE;
}

// 按生命周期排布的偏移切分 owned[] 视图 (首 canary 之后指向池内偏移); buf0 是只读输入区, 各支同址安全
static void mdlCarve(MdlInst_t* m)
{
    const Trk_ModelPack_t* pk = &m->pack;
    u32_t i;

    for (i = 0u; i < NNC_NUM_BUF; i++)
    {
        u32_t cap = pk->extended ? pk->tensors[i].cap : mdlCapOf(m, i);

        m->owned[i] = (cap != 0u) ? (void*)(m->act + MDL_CANARY_LEN + m->actOff[i]) : NULL;
    }
}

static void mdlInstClose(MdlInst_t* m)
{
    if (m->weightsBorrowed)
    {
        m->pack.weights = NULL;   // 共享权重由首支释放, 本支只清指针
    }
    Trk_ModelPackRelease(&m->pack);
    if (m->ownsAct)
    {
        free(m->act);
    }
    if (m->ownsWs)
    {
        free(m->wsMem);
    }
    if (m->ownsCtx)
    {
        free(m->ctx);
    }
    memset(m, 0, sizeof(*m));
}

// 加载单支包 (复用模式下权重 SHA 与首支相同即共享); 失败时已释放本实例
static u8_t mdlBranchLoad(MdlInst_t* m, const char* dir)
{
    const Trk_ModelPack_t* first = (gMdlCount > 0u) ? &gMdl[0].pack : NULL;

    mdlInstClose(m);
    if ((dir == NULL) || (strlen(dir) >= sizeof(m->dir)) || !Trk_ModelPackLoad(dir, &m->pack))
    {
        return FALSE;
    }
    snprintf(m->dir, sizeof(m->dir), "%s", dir);
    if (gMdlReuse && (first != NULL) && (m->pack.weightsSha[0] != '\0') &&
        (strcmp(first->weightsSha, m->pack.weightsSha) == 0))
    {
        // 三支同权 (SHARE_WEIGHTS): 释放本支刚读入的副本, 指向首支权重
        free(m->pack.weights);
        m->pack.weights = first->weights;
        m->weightsBorrowed = 1u;
    }
    return TRUE;
}

u8_t Trk_ModelOpenBranches(const char* const dirs[], u32_t count, const Trk_Cfg_t* cfg)
{
    Trk_ModelPack_t* first;
    u32_t i, maxAct = 0u, maxWs = 0u;

    Trk_ModelClose();
    if ((cfg == NULL) || (dirs == NULL) || (count == 0u) || (count > TRK_MAX_BRANCH))
    {
        return FALSE;
    }
    // 复用只对多支有意义; 单支两项分配本就只有一份
    gMdlReuse = (u8_t)((gReuseWant != 0u) && (count > 1u));
    {
        // 环境变量是测试/对照入口: TRK_MODEL_REUSE=0 关闭 (与 SetReuse 等效)
        const char* env = getenv("TRK_MODEL_REUSE");

        if ((env != NULL) && (env[0] == '0'))
        {
            gMdlReuse = 0u;
        }
    }
    // 平台线程池全分支共用, 只初始化一次
    gMdlCoreNum = cfg->coreNum;
    gMdlCoreMask = cfg->coreMask;
    if ((gMdlCoreNum > 1u) && !Trk_PlatInit(gMdlCoreNum, gMdlCoreMask))
    {
        Trk_ModelClose();
        return FALSE;
    }
    for (i = 0u; i < count; i++)
    {
        if (!mdlBranchLoad(&gMdl[i], dirs[i]))
        {
            Trk_ModelClose();
            return FALSE;
        }
        gMdlCount = i + 1u;
    }
    first = &gMdl[0].pack;
    // 1) ctx: 复用一份, 否则逐支分配 (64B 对齐; sizeof(Nnc_Ctx_t) 本身为 64 的倍数)
    for (i = 0u; i < count; i++)
    {
        if (gMdlReuse && i > 0u)
        {
            gMdl[i].ctx = gMdl[0].ctx;
            continue;
        }
        if (posix_memalign((void**)&gMdl[i].ctx, 64u, sizeof(Nnc_Ctx_t)))
        {
            Trk_ModelClose();
            return FALSE;
        }
        gMdl[i].ownsCtx = 1u;
        nnc_init(gMdl[i].ctx);
    }
    // 2) 运行期容量 (maxPillars 进 pack 配置) 与激活池/阶段区尺寸; 工作区依赖绑定的算子表
    for (i = 0u; i < count; i++)
    {
        u32_t need = 0u;
        size_t ws;
        Trk_ModelPack_t* pk = &gMdl[i].pack;
        Nnc_Ctx_t* ctx = gMdl[i].ctx;

        // 柱上限: geometry 行 (或旧 pillar 行) 的 maxPillars; 多支同 ctx 时取最大支.
        // 阶段区格数: 多支各网格不同, 取 max(gridX*gridY), bind 后 geo 逐支切换不再改
        if (pk->geo.present && (pk->geo.maxPillars > ctx->maxPillars))
        {
            ctx->maxPillars = pk->geo.maxPillars;
        }
        {
            u32_t cells = pk->geo.present ? (pk->geo.gridW * pk->geo.gridH)
                                          : (u32_t)(NNC_GRID_X * NNC_GRID_Y);
            if (cells > ctx->stageCells)
            {
                ctx->stageCells = cells;
            }
        }
        if (!mdlActPlan(&gMdl[i], &need, gMdl[i].actOff))
        {
            Trk_ModelClose();
            return FALSE;
        }
        gMdl[i].actBytes = need;
        // 绑定一次以计算该支工作区 (mdlReset 在 act 未分配时只写 NULL 视图, 不执行算子)
        if (!mdlBindCtx(&gMdl[i]))
        {
            Trk_ModelClose();
            return FALSE;
        }
        ws = nnc_workspace_shared_bytes(gMdl[i].ctx) + nnc_workspace_core_bytes(gMdl[i].ctx);
        if (gMdl[i].pack.version == 2u && gMdl[i].pack.nScratch)
        {
            ws = nnc_workspace_core_bytes(gMdl[i].ctx);   // scratch 在 arena 内
        }
        if (ws > maxWs)
        {
            maxWs = (u32_t)ws;
        }
        if (need > maxAct)
        {
            maxAct = need;
        }
    }
    // 3) 统一池: 一次分配 [首 canary | 激活区 | 阶段共享区 | 尾 canary], 池深取三支
    //    各自 (激活+阶段) 总量最大者 (共享 ctx 时阶段区三支同大, 等价于 max 激活 + 阶段);
    //    复用一份, 否则逐支; 扩展包切 buf 视图
    for (i = 0u; i < count; i++)
    {
        u32_t cap;

        if (gMdlReuse && i > 0u)
        {
            gMdl[i].act = gMdl[0].act;
            gMdl[i].actCap = gMdl[0].actCap;
            gMdl[i].stageOff = gMdl[0].stageOff;
        }
        else
        {
            u32_t actZone = mdlAlign64(gMdlReuse ? maxAct : gMdl[i].actBytes);
            u32_t stageBytes = (u32_t)nnc_stage_bytes(gMdl[i].ctx);

            cap = MDL_CANARY_LEN + actZone + stageBytes + MDL_CANARY_LEN;
            if (posix_memalign((void**)&gMdl[i].act, 64u, cap))
            {
                Trk_ModelClose();
                return FALSE;
            }
            gMdl[i].actCap = cap;
            gMdl[i].stageOff = MDL_CANARY_LEN + actZone;
            gMdl[i].ownsAct = 1u;
            memset(gMdl[i].act, MDL_CANARY_BYTE, cap);
        }
        if (gMdl[i].pack.version != 2u)
        {
            mdlCarve(&gMdl[i]);
        }
        // 阶段共享区绑定 (池尾常驻段): pillar/map/pair/cand 指针落位 (复用 ctx 时逐支同址重绑)
        if (!nnc_stage_bind(gMdl[i].ctx, gMdl[i].act + gMdl[i].stageOff))
        {
            Trk_ModelClose();
            return FALSE;
        }
    }
    // 4) 工作区并分配/绑定: 复用一份, 否则逐支
    for (i = 0u; i < count; i++)
    {
        if (gMdlReuse && i > 0u)
        {
            gMdl[i].wsMem = gMdl[0].wsMem;
            gMdl[i].wsBytes = gMdl[0].wsBytes;
        }
        else
        {
            u32_t need = (gMdlReuse ? maxWs : 0u);
            if (!gMdlReuse)
            {
                size_t ws = nnc_workspace_shared_bytes(gMdl[i].ctx) +
                            nnc_workspace_core_bytes(gMdl[i].ctx);
                need = (gMdl[i].pack.version == 2u && gMdl[i].pack.nScratch)
                           ? (u32_t)nnc_workspace_core_bytes(gMdl[i].ctx)
                           : (u32_t)ws;
            }
            if ((need == 0u) || posix_memalign(&gMdl[i].wsMem, 64u, need))
            {
                Trk_ModelClose();
                return FALSE;
            }
            memset(gMdl[i].wsMem, 0, need);
            gMdl[i].wsBytes = need;
            gMdl[i].ownsWs = 1u;
        }
        if (!mdlBindCtx(&gMdl[i]) || !mdlBindWs(&gMdl[i]))
        {
            Trk_ModelClose();
            return FALSE;
        }
    }
    // 5) 逐支复绑并做图契约检查 (输出唯一 / 输入为点云 1×H×6)
    for (i = 0u; i < count; i++)
    {
        u32_t k;

        if (!mdlBindCtx(&gMdl[i]))
        {
            Trk_ModelClose();
            return FALSE;
        }
        if (gMdl[i].pack.extended)
        {
            if (gMdl[i].pack.nOutputs != 1u)
            {
                Trk_ModelClose();
                return FALSE;
            }
            for (k = 0u; k < NNC_NUM_BUF; k++)
            {
                if (gMdl[i].pack.output[k])
                {
                    gMdl[i].out = k;
                }
            }
        }
        else
        {
            gMdl[i].out = gMdl[i].pack.ops[gMdl[i].pack.nOps - 1u].in[0];
        }
        // 仅扩展包声明输入行; legacy v1 包输入固定为 buf0 点云, 不走 rows 校验
        if (gMdl[i].pack.extended && gMdl[i].post)
        {
            u32_t ni = 0u;
            for (k = 0u; k < NNC_NUM_BUF; k++)
            {
                if (gMdl[i].pack.input[k])
                {
                    const Trk_TensorDesc_t* t = &gMdl[i].pack.tensors[k];
                    if ((gMdl[i].pack.input[k] != 1u) || (t->c != 1u) || (t->w != 6u) ||
                        (t->h > 65535u))
                    {
                        Trk_ModelClose();
                        return FALSE;
                    }
                    ni++;
                }
            }
            if (ni != 1u)
            {
                Trk_ModelClose();
                return FALSE;
            }
        }
        gMdl[i].loaded = 1u;
    }
    // 末次绑定回首支: 打开后 Trk_ModelContext/InputBuf 语义与此前一致 (实例 0)
    (void)mdlBindCtx(&gMdl[0]);
    if ((gMdlCoreNum > 1u) && (first->nSparse > 0u))
    {
        Trk_Log(TRK_LOG_INFO, "model: 稀疏图采用 nn_com 串行回退, 未并行稀疏热点");
    }
    Trk_Log(TRK_LOG_INFO, "model: %s %s %u op, %u tensor, coreNum=%u attention_limit=%u reuse=%u",
            dirs[0], first->extended ? "扩展包" : "legacy包", first->nOps, first->nTensors,
            gMdlCoreNum, (u32_t)NNC_ATTN_MAX_M, (u32_t)gMdlReuse);
    return TRUE;
}

u8_t Trk_ModelOpen(const char* dir, const Trk_Cfg_t* cfg)
{
    const char* dirs[1];

    dirs[0] = dir;
    return Trk_ModelOpenBranches(dirs, 1u, cfg);
}

u32_t Trk_ModelBranchCount(void)
{
    return gMdlCount;
}

// 测试/对照用: 关闭复用得到"三支各持"基线; 须在 Open 前调用
void Trk_ModelSetReuse(u8_t on)
{
    gReuseWant = (on != 0u) ? 1u : 0u;
}

u8_t Trk_ModelReuseEnabled(void)
{
    return gMdlReuse;
}

// 分支图执行: inputs 按 input buf id 升序, 包持有内存绝不指向调用方
static u8_t mdlExec(MdlInst_t* m, const Nnc_Tensor_t* inputs, u32_t count)
{
    u32_t i, k = 0u;
    const Trk_ModelPack_t* pk = &m->pack;
    Nnc_Ctx_t* ctx = m->ctx;

    if (!m->loaded || (inputs == NULL))
    {
        return FALSE;
    }
    if (!mdlBindCtx(m) || !mdlBindWs(m))
    {
        return FALSE;
    }
    mdlArmCanary(m);
    if (count != (pk->extended ? pk->nInputs : 1u))
    {
        goto bad;
    }
    for (i = 0u; i < NNC_NUM_BUF; i++)
    {
        if ((pk->extended && pk->input[i]) || (!pk->extended && i == 0u))
        {
            Nnc_Tensor_t* dst = &ctx->buf[i];
            const Nnc_Tensor_t* src = &inputs[k++];
            u64_t n;
            u32_t elem = mdlTensorElem(pk, i);
            if ((src->c > 65535u) || (src->h > 65535u) || (src->w > 65535u))
            {
                goto bad;
            }
            n = (u64_t)src->c * src->h * src->w;
            if ((n > dst->cap) || ((n != 0u) && (src->data == NULL)) ||
                (src->c != dst->c && pk->extended) || (src->w != dst->w && pk->extended))
            {
                goto bad;
            }
            if (m->post && ((src->c != 1u) || (src->w != 6u) || (src->h > 65535u)))
            {
                goto bad;
            }
            if (n && (src->data != dst->data))   // 指向 arena 输入区时零拷贝, 其余外部输入仍复制
            {
                memcpy(dst->data, src->data, (size_t)n * elem);
            }
            dst->c = src->c;
            dst->h = src->h;
            dst->w = src->w;
        }
    }
    if (gMdlCoreNum > 1u)
    {
        if (!Trk_SchedRun(ctx, gMdlCoreNum, gMdlCoreMask))
        {
            goto bad;
        }
    }
    else if (!nnc_net_run(ctx))
    {
        goto bad;
    }
    if (!mdlArenaOk(m))
    {
        Trk_Log(TRK_LOG_ERR, "model: v2 arena canary 越界");
        goto bad;
    }
    m->lastM = ctx->pillarNum;
    return TRUE;
bad:
    ctx->state = Nnc_State_Fault;
    ctx->detNum = 0u;
    return FALSE;
}

u8_t Trk_ModelExecute(const Nnc_Tensor_t* inputs, u32_t count)
{
    return mdlExec(&gMdl[0], inputs, count);
}

u8_t Trk_ModelBranchExecute(u32_t idx, const Nnc_Tensor_t* inputs, u32_t count)
{
    return (idx < gMdlCount) ? mdlExec(&gMdl[idx], inputs, count) : FALSE;
}

const Nnc_Ctx_t* Trk_ModelContext(void)
{
    return (gMdlCount != 0u) ? gMdl[0].ctx : NULL;
}

const Nnc_Ctx_t* Trk_ModelBranchContext(u32_t idx)
{
    if (idx >= gMdlCount)
    {
        return NULL;
    }
    if (gMdlReuse && (idx > 0u))
    {
        // 共享 ctx: 绑定该支参数并回填末次柱数, 供逐支读取 M/state (只读诊断口径)
        if (!mdlBindCtx(&gMdl[idx]))
        {
            return NULL;
        }
        gMdl[idx].ctx->pillarNum = gMdl[idx].lastM;
    }
    return gMdl[idx].ctx;
}

// 输入区直通: 返回唯一图输入张量 (v2 包 = arena 内 pts 区, legacy 包 = buf0 独立内存);
// 调用方按每帧实际点数写 data[0..n*6), 推理直接消费该区, 不再复制; 未加载返回 FALSE
static u8_t mdlInputBuf(const MdlInst_t* m, Nnc_Tensor_t* out)
{
    const Trk_ModelPack_t* pk = &m->pack;
    u32_t i;

    if (!m->loaded || (out == NULL))
    {
        return FALSE;
    }
    for (i = 0u; i < NNC_NUM_BUF; i++)
    {
        if ((pk->extended && pk->input[i]) || (!pk->extended && (i == 0u)))
        {
            *out = m->ctx->buf[i];
            return TRUE;
        }
    }
    return FALSE;
}

u8_t Trk_ModelInputBuf(Nnc_Tensor_t* out)
{
    return mdlInputBuf(&gMdl[0], out);
}

u8_t Trk_ModelBranchInputBuf(u32_t idx, Nnc_Tensor_t* out)
{
    return (idx < gMdlCount) ? mdlInputBuf(&gMdl[idx], out) : FALSE;
}

void Trk_ModelSetHook(void (*hook)(void* arg, u32_t opIndex), void* arg)
{
    u32_t i;

    // 复用模式下三支共用一个 ctx, 设一次即可; 不复用时逐支设置, 供三支逐 op dump
    for (i = 0u; (i < gMdlCount) && (i < TRK_MAX_BRANCH); i++)
    {
        if (gMdl[i].ctx != NULL)
        {
            gMdl[i].ctx->hook = hook;
            gMdl[i].ctx->hookArg = arg;
        }
    }
}

// 单分支: 推理 + 该支解码; 返回检测数 (TRK_MODEL_FAILED 表示 Fault)
static u32_t mdlRunOne(u32_t idx, const f32_t* pts6, u32_t n, Nnc_Det_t* dets, u32_t cap)
{
    MdlInst_t* m = &gMdl[idx];
    Nnc_Tensor_t input;
    uint32_t i;

    if (!m->loaded || !m->post || (dets == NULL))
    {
        return TRK_MODEL_FAILED;
    }
    memset(&input, 0, sizeof(input));
    input.data = (f32_t*)pts6;
    input.c = 1u;
    input.h = n;
    input.w = 6u;
    if (!mdlExec(m, &input, 1u))
    {
        Trk_Log(TRK_LOG_ERR, "model: 分支%u 推理Fault N=%u M=%u attention_limit=%u", idx, n,
                m->ctx->pillarNum, (u32_t)NNC_ATTN_MAX_M);
        return TRK_MODEL_FAILED;
    }
    // legacy 已在尾部 decode; 扩展包止于 logits, 仅在这里显式后处理一次
    if (m->pack.extended && !Trk_PostprocessRun(m->ctx, &m->ctx->buf[m->out], &m->ctx->param.ell[0]))
    {
        return TRK_MODEL_FAILED;
    }
    if (m->ctx->detNum > cap)
    {
        m->ctx->detNum = 0u;
        m->ctx->state = Nnc_State_Fault;
        return TRK_MODEL_FAILED;
    }
    for (i = 0u; i < m->ctx->detNum; i++)
    {
        dets[i] = m->ctx->det[i];
    }
    m->lastM = m->ctx->pillarNum;
    return m->ctx->detNum;
}

u32_t Trk_ModelRun(const f32_t* pts6, u32_t n, Nnc_Det_t* dets, u32_t cap)
{
    return mdlRunOne(0u, pts6, n, dets, cap);
}

u32_t Trk_ModelBranchRun(u32_t idx, const f32_t* pts6, u32_t n, Nnc_Det_t* dets, u32_t cap)
{
    return (idx < gMdlCount) ? mdlRunOne(idx, pts6, n, dets, cap) : TRK_MODEL_FAILED;
}

// 多分支串行: 各支按自己几何执行/解码, 合并后过一次全局 velocity-ellipse NMS
u32_t Trk_ModelRunBranches(const f32_t* pts6, u32_t n, Nnc_Det_t* dets, u32_t cap)
{
    static Nnc_Det_t merged[TRK_MERGE_IN_MAX];
    u32_t total = 0u;
    u32_t b;

    if (!dets || (gMdlCount == 0u))
    {
        return TRK_MODEL_FAILED;
    }
    for (b = 0u; b < gMdlCount; b++)
    {
        u32_t got = mdlRunOne(b, pts6, n, &merged[total],
                              (u32_t)(TRK_MERGE_IN_MAX - total));
        if (got == TRK_MODEL_FAILED)
        {
            return TRK_MODEL_FAILED;
        }
        total += got;
    }
    // 全局合并参数取首支 (三支 GLOBAL_NMS 同源); 无候选或 cap=0 时直接返回 0
    if (cap == 0u)
    {
        return 0u;
    }
    if (total > 1u)
    {
        total = Trk_DetMergeEllipse(merged, total, &gMdl[0].ctx->param.ell[0], dets, cap);
    }
    else if (total == 1u)
    {
        dets[0] = merged[0];
    }
    return total;
}

void Trk_ModelClose(void)
{
    u32_t i;

    Trk_PlatDeinit();
    Trk_SchedDeinit();
    // 首支 (权重持有者) 先释放, 借用者只清指针
    for (i = 0u; i < TRK_MAX_BRANCH; i++)
    {
        mdlInstClose(&gMdl[i]);
    }
    gMdlCount = 0u;
    gMdlCoreNum = 1u;
    gMdlCoreMask = 0u;
}
