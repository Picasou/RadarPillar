#include "trk_internal.h"
#include <stdlib.h>

// 模型后端 (native): 模型包 → nn_com 上下文 → 单帧整网推理
// coreNum == 1: nnc_net_run 原路径 (单核顺序, 不建线程); coreNum > 1: Trk_SchedRun 多核调度
// buf 编号/容量与 nn_com verify/nnc_net_plan.h 的 NET_BUF_* / NET_CAP_* 保持一致

/*____________________ macros _________________________*/
#define MDL_BUF_PTS     (0u)    // 点云 (N,6), 指向调用方数据, 不分配
#define MDL_BUF_FEAT    (1u)    // vfe / attention 输出 (32,M)
#define MDL_BUF_SCATTER (2u)    // scatter 出口 (32,80,200)
#define MDL_CAP_FEAT    (NNC_MAX_PILLARS * NNC_VFE_OUT)
#define MDL_CAP_SCATTER (NNC_SPATIAL_C * NNC_SPATIAL_H * NNC_SPATIAL_W)
#define MDL_CAP_B0      (64u * 40u * 100u)
#define MDL_CAP_B1      (64u * 20u * 50u)
#define MDL_CAP_B2      (64u * 10u * 25u)
#define MDL_CAP_DB      (64u * 40u * 100u)
#define MDL_CAP_CAT     (192u * 40u * 100u)
#define MDL_CAP_LOGITS  (5u * 40u * 100u)
#define MDL_CAP_HSH     (64u * 40u * 100u)

// 各 buf 的元素容量, 下标即 buf id (buf 0 是外部点云, 容量 0)
static const u32_t mdlCap[NNC_NUM_BUF] = {
    0u, MDL_CAP_FEAT, MDL_CAP_SCATTER, MDL_CAP_B0, MDL_CAP_B0, MDL_CAP_B0,
    MDL_CAP_B1, MDL_CAP_B1, MDL_CAP_B2, MDL_CAP_B2, MDL_CAP_DB, MDL_CAP_DB,
    MDL_CAP_DB, MDL_CAP_CAT, MDL_CAP_LOGITS, MDL_CAP_HSH,
};

// attention 的 12 段: 段号 2..13, 顺序同 API.md §5.1
static const u32_t mdlAttnWant[12] = {
    3u * NNC_ATTN_D * NNC_ATTN_D, 3u * NNC_ATTN_D, NNC_ATTN_D * NNC_ATTN_D, NNC_ATTN_D,
    NNC_ATTN_D, NNC_ATTN_D, NNC_ATTN_F * NNC_ATTN_D, NNC_ATTN_F,
    NNC_ATTN_D * NNC_ATTN_F, NNC_ATTN_D, NNC_ATTN_D, NNC_ATTN_D
};

/*____________________ data _________________________*/
static NNC_ALIGNED Nnc_Ctx_t gMdlCtx;
static Trk_ModelPack_t gMdlPack;
static u8_t gMdlLoaded;
static u32_t gMdlCoreNum = 1u;   // 1: 单核原路径; >1: 调度层
static u32_t gMdlCoreMask;

/*____________________ function _____________________*/
// 段指针 + 越界校验
static const f32_t* mdlSeg(const Trk_ModelPack_t* pk, u32_t id, u32_t want)
{
    if ((id >= pk->nSegs) || (pk->segs[id].cnt != want))
    {
        return NULL;
    }
    return &pk->weights[pk->segs[id].off];
}

// 取标量写进 f32; 缺键返回 FALSE
static u8_t mdlF(const Trk_ModelPack_t* pk, const char* key, u32_t idx, f32_t* dst)
{
    f64_t v;

    if (Trk_ModelPackGet(pk, key, idx, &v) == FALSE)
    {
        return FALSE;
    }
    *dst = (f32_t)v;
    return TRUE;
}

// 取标量写进 u32; 非法 (负/超范围) 返回 FALSE
static u8_t mdlU(const Trk_ModelPack_t* pk, const char* key, u32_t idx, u32_t* dst)
{
    f64_t v;

    if ((Trk_ModelPackGet(pk, key, idx, &v) == FALSE) || (v < 0.0) || (v > 4294967295.0))
    {
        return FALSE;
    }
    *dst = (u32_t)v;
    return TRUE;
}

// 绑定各 buf 的数据与容量
static u8_t mdlBindBufs(void)
{
    u32_t i;

    for (i = 1u; i < NNC_NUM_BUF; i++)
    {
        void* p = NULL;

        if (posix_memalign(&p, 64u, sizeof(f32_t) * (size_t)mdlCap[i]) != 0)
        {
            return FALSE;
        }
        gMdlCtx.buf[i].data = (f32_t*)p;
        gMdlCtx.buf[i].cap = mdlCap[i];
        gMdlCtx.buf[i].c = 0u;
        gMdlCtx.buf[i].h = 0u;
        gMdlCtx.buf[i].w = 0u;
    }
    // VFE 输出 (32,M): 调用方填容量形状, net_run 运行时收紧为实际柱数
    gMdlCtx.buf[MDL_BUF_FEAT].c = NNC_VFE_OUT;
    gMdlCtx.buf[MDL_BUF_FEAT].h = NNC_MAX_PILLARS;
    gMdlCtx.buf[MDL_BUF_FEAT].w = 1u;
    // scatter 输出网格形状固定 (net_run 不推导)
    gMdlCtx.buf[MDL_BUF_SCATTER].c = NNC_SPATIAL_C;
    gMdlCtx.buf[MDL_BUF_SCATTER].h = NNC_SPATIAL_H;
    gMdlCtx.buf[MDL_BUF_SCATTER].w = NNC_SPATIAL_W;
    return TRUE;
}

/*____________________ interface ______________________*/
u8_t Trk_ModelOpen(const char* dir, const Trk_Cfg_t* cfg)
{
    const Trk_ModelPack_t* pk = &gMdlPack;
    u32_t i;

    if (cfg == NULL)
    {
        return FALSE;
    }
    Trk_ModelClose();
    if (Trk_ModelPackLoad(dir, &gMdlPack) == FALSE)
    {
        Trk_Log(TRK_LOG_ERR, "model: 模型包加载失败 (%s)", (dir != NULL) ? dir : "(null)");
        return FALSE;
    }
    nnc_init(&gMdlCtx);
    if ((pk->nOps > NNC_MAX_OPS) || (pk->nLayers > NNC_MAX_CONV_PARAM))
    {
        Trk_ModelClose();
        return FALSE;
    }
    // ---- 算子表 ----
    for (i = 0u; i < pk->nOps; i++)
    {
        gMdlCtx.ops[i].op = (Nnc_OpId_t)pk->ops[i].op;
        gMdlCtx.ops[i].in[0] = (pk->ops[i].in[0] == TRK_PACK_BUF_NONE) ? NNC_BUF_NONE : (u16_t)pk->ops[i].in[0];
        gMdlCtx.ops[i].in[1] = (pk->ops[i].in[1] == TRK_PACK_BUF_NONE) ? NNC_BUF_NONE : (u16_t)pk->ops[i].in[1];
        gMdlCtx.ops[i].in[2] = (pk->ops[i].in[2] == TRK_PACK_BUF_NONE) ? NNC_BUF_NONE : (u16_t)pk->ops[i].in[2];
        gMdlCtx.ops[i].out = (pk->ops[i].out == TRK_PACK_BUF_NONE) ? NNC_BUF_NONE : (u16_t)pk->ops[i].out;
        gMdlCtx.ops[i].param = (u16_t)pk->ops[i].param;
    }
    gMdlCtx.opNum = pk->nOps;
    // ---- conv 类参数块: op 行的 param 槽号即 conv[] 下标, 层按同一序号对齐 ----
    for (i = 0u; i < pk->nLayers; i++)
    {
        const Trk_LayerDesc_t* ly = &pk->layers[i];
        Nnc_ConvParam_t* p = &gMdlCtx.param.conv[i];
        const u8_t deconv = (u8_t)((ly->op == (u8_t)NNC_OP_CONVTRANSPOSE2D) ? 1u : 0u);
        const u64_t kk = (u64_t)ly->k * (u64_t)ly->k;
        const u64_t wantW = (deconv != 0u) ? ((u64_t)ly->cin * ly->cout * kk)
                                           : ((u64_t)ly->cout * ly->cin * kk);

        if ((ly->op != (u8_t)NNC_OP_CONV2D) && (deconv == 0u))
        {
            Trk_Log(TRK_LOG_ERR, "model: 层 %s 的 op=%u 非 conv 类", ly->name, ly->op);
            Trk_ModelClose();
            return FALSE;
        }
        p->cin = ly->cin;
        p->cout = ly->cout;
        p->k = ly->k;
        p->s = ly->s;
        p->prepad = ly->prepad;
        p->pad = ly->pad;
        p->relu = ly->relu;
        p->w = mdlSeg(pk, ly->wSeg, (u32_t)wantW);
        p->b = mdlSeg(pk, ly->bSeg, ly->cout);
        if ((p->w == NULL) || (p->b == NULL))
        {
            Trk_Log(TRK_LOG_ERR, "model: 层 %s 权重段不符", ly->name);
            Trk_ModelClose();
            return FALSE;
        }
    }
    // ---- vfe: 段 0 = w (32,12), 段 1 = b (32) ----
    gMdlCtx.param.vfe[0].cin = NNC_VFE_IN;
    gMdlCtx.param.vfe[0].cout = NNC_VFE_OUT;
    gMdlCtx.param.vfe[0].w = mdlSeg(pk, 0u, NNC_VFE_OUT * NNC_VFE_IN);
    gMdlCtx.param.vfe[0].b = mdlSeg(pk, 1u, NNC_VFE_OUT);
    if ((gMdlCtx.param.vfe[0].w == NULL) || (gMdlCtx.param.vfe[0].b == NULL))
    {
        Trk_Log(TRK_LOG_ERR, "model: vfe 权重段不符");
        Trk_ModelClose();
        return FALSE;
    }
    // ---- attention: 12 段, 段 2..13 ----
    {
        const f32_t* ap[12];
        u32_t j;

        for (j = 0u; j < 12u; j++)
        {
            ap[j] = mdlSeg(pk, 2u + j, mdlAttnWant[j]);
            if (ap[j] == NULL)
            {
                Trk_Log(TRK_LOG_ERR, "model: attention 段 %u 不符", j);
                Trk_ModelClose();
                return FALSE;
            }
        }
        gMdlCtx.param.attn[0].d = NNC_ATTN_D;
        gMdlCtx.param.attn[0].f = NNC_ATTN_F;
        gMdlCtx.param.attn[0].lnEps = (mdlF(pk, "attn_ln_eps", 0u, &gMdlCtx.param.attn[0].lnEps) == TRUE) ?
                                      gMdlCtx.param.attn[0].lnEps : NNC_ATTN_LN_EPS;
        gMdlCtx.param.attn[0].wqkv = ap[0];
        gMdlCtx.param.attn[0].bqkv = ap[1];
        gMdlCtx.param.attn[0].wout = ap[2];
        gMdlCtx.param.attn[0].bout = ap[3];
        gMdlCtx.param.attn[0].ln1W = ap[4];
        gMdlCtx.param.attn[0].ln1B = ap[5];
        gMdlCtx.param.attn[0].wff1 = ap[6];
        gMdlCtx.param.attn[0].bff1 = ap[7];
        gMdlCtx.param.attn[0].wff2 = ap[8];
        gMdlCtx.param.attn[0].bff2 = ap[9];
        gMdlCtx.param.attn[0].ln2W = ap[10];
        gMdlCtx.param.attn[0].ln2B = ap[11];
    }
    // ---- ellipse 解码参数 ----
    {
        Nnc_EllipseParam_t* e = &gMdlCtx.param.ell[0];
        Nnc_DecodeParam_t* b = &e->base;
        u32_t hm = 0u;

        if ((mdlU(pk, "dec_hm", 0u, &hm) == FALSE) || (hm != NNC_DEC_HM) ||
            (mdlU(pk, "dec_h", 0u, &b->h) == FALSE) || (mdlU(pk, "dec_w", 0u, &b->w) == FALSE) ||
            (mdlU(pk, "dec_post_max", 0u, &b->postMax) == FALSE) ||
            (b->postMax > NNC_MAX_DETS) || ((b->h * b->w) > NNC_MAX_CANDS) ||
            (mdlF(pk, "dec_score_thres", 0u, &b->scoreThres) == FALSE) ||
            (mdlF(pk, "dec_x_step", 0u, &b->xStep) == FALSE) ||
            (mdlF(pk, "dec_y_step", 0u, &b->yStep) == FALSE) ||
            (mdlF(pk, "dec_x_min", 0u, &b->xMin) == FALSE) ||
            (mdlF(pk, "dec_y_min", 0u, &b->yMin) == FALSE) ||
            (mdlF(pk, "dec_limit_min", 0u, &b->limMinX) == FALSE) ||
            (mdlF(pk, "dec_limit_min", 1u, &b->limMinY) == FALSE) ||
            (mdlF(pk, "dec_limit_max", 0u, &b->limMaxX) == FALSE) ||
            (mdlF(pk, "dec_limit_max", 1u, &b->limMaxY) == FALSE) ||
            (mdlF(pk, "ell_thresh", 0u, &e->ellThres) == FALSE) ||
            (mdlF(pk, "ell_len", 0u, &e->ellLen) == FALSE) ||
            (mdlF(pk, "ell_wid", 0u, &e->ellWid) == FALSE) ||
            (mdlF(pk, "ell_min_speed", 0u, &e->minSpeed) == FALSE) ||
            (mdlF(pk, "ell_fallback_r", 0u, &e->fallbackR) == FALSE))
        {
            Trk_Log(TRK_LOG_ERR, "model: 解码参数缺失或非法");
            Trk_ModelClose();
            return FALSE;
        }
        b->hm = hm;
        b->nmsThres = 0.f;   // ellipse 解码不用 circle 阈值
        b->nmsWx = 1.f;
        b->nmsWy = 1.f;
    }
    // ---- 网格一致性: nn_com 的 pillarize 用编译期常量, 模型包须与之相符 ----
    {
        u32_t gx = 0u;
        u32_t gy = 0u;

        if ((mdlU(pk, "grid", 0u, &gx) == FALSE) || (mdlU(pk, "grid", 1u, &gy) == FALSE) ||
            (gx != NNC_GRID_X) || (gy != NNC_GRID_Y))
        {
            Trk_Log(TRK_LOG_ERR, "model: 网格 %ux%u 与 nn_com %ux%u 不符", gx, gy, NNC_GRID_X, NNC_GRID_Y);
            Trk_ModelClose();
            return FALSE;
        }
    }
    if (mdlBindBufs() == FALSE)
    {
        Trk_ModelClose();
        return FALSE;
    }
    // 多核: 建线程池 (1 核不建, 走 nnc_net_run 原路径)
    gMdlCoreNum = (cfg->coreNum > 1u) ? (u32_t)cfg->coreNum : 1u;
    gMdlCoreMask = (u32_t)cfg->coreMask;
    if ((gMdlCoreNum > 1u) && (Trk_PlatInit(gMdlCoreNum, gMdlCoreMask) == FALSE))
    {
        Trk_Log(TRK_LOG_ERR, "model: 线程池初始化失败 (coreNum=%u, mask=0x%x)", gMdlCoreNum,
                gMdlCoreMask);
        Trk_ModelClose();
        return FALSE;
    }
    gMdlLoaded = 1u;
    Trk_Log(TRK_LOG_INFO, "model: %u op / %u 层 / %u 段, 权重 %u B, coreNum=%u", pk->nOps,
            pk->nLayers, pk->nSegs, pk->weightsBytes, gMdlCoreNum);
    return TRUE;
}

// 单帧推理: pts6 (N,6) → dets; 返回检测数 (推理失败返回 0, 状态复位)
u32_t Trk_ModelRun(const f32_t* pts6, u32_t n, Nnc_Det_t* dets, u32_t cap)
{
    u32_t i;

    if ((gMdlLoaded == 0u) || (pts6 == NULL) || (dets == NULL))
    {
        return 0u;
    }
    if (n > 65535u)   // 柱内点索引是 u16
    {
        n = 65535u;
    }
    // Fault 后 nnc_net_run 直接返回 FALSE: 每帧从 Ready 起跑, 上帧失败不影响本帧
    gMdlCtx.state = Nnc_State_Ready;
    gMdlCtx.detNum = 0u;
    gMdlCtx.buf[MDL_BUF_PTS].data = (f32_t*)pts6;
    gMdlCtx.buf[MDL_BUF_PTS].c = 1u;
    gMdlCtx.buf[MDL_BUF_PTS].h = n;
    gMdlCtx.buf[MDL_BUF_PTS].w = TRK_PTS_FEAT;
    gMdlCtx.buf[MDL_BUF_PTS].cap = n * TRK_PTS_FEAT;
    {
        u8_t ok;

        if (gMdlCoreNum > 1u)
        {
            ok = Trk_SchedRun(&gMdlCtx, gMdlCoreNum, gMdlCoreMask);
        }
        else
        {
            ok = nnc_net_run(&gMdlCtx);
        }
        if (ok == FALSE)
        {
            Trk_Log(TRK_LOG_INFO, "model: 本帧推理失败 (state=%d), 无检测", (int)gMdlCtx.state);
            return 0u;
        }
    }
    if (gMdlCtx.detNum > cap)
    {
        gMdlCtx.detNum = cap;
    }
    for (i = 0u; i < gMdlCtx.detNum; i++)
    {
        dets[i] = gMdlCtx.det[i];
    }
    return gMdlCtx.detNum;
}

void Trk_ModelClose(void)
{
    u32_t i;

    Trk_PlatDeinit();
    Trk_SchedDeinit();
    gMdlCoreNum = 1u;
    gMdlCoreMask = 0u;
    for (i = 1u; i < NNC_NUM_BUF; i++)
    {
        // 释放后必须置 NULL: Close 会被 Init/Deinit/Open 重复调用, 悬空指针会导致 double free
        free(gMdlCtx.buf[i].data);
        gMdlCtx.buf[i].data = NULL;
        gMdlCtx.buf[i].cap = 0u;
    }
    Trk_ModelPackRelease(&gMdlPack);
    gMdlLoaded = 0u;
}
