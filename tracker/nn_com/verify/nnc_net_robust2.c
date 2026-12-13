#include "nnc_net_test.h"

// 算子直调健壮性 (scatter / vfe / attention / conv / ellipse / 稀疏): 空输入 / 越界 / 非法形状 / NULL

#define R2_CAP (2048u)
#define R2_LG  (5u * 4u * 4u)   // ellipse 测试用 logits (5,4,4)

static f32_t* r2A;
static f32_t* r2B;
static u16_t* r2Coord;
static Nnc_Pillar_t* r2Pillar;

/*____________________ function _____________________*/
static u8_t r2_alloc(void)
{
    if (r2A == NULL)
    {
        r2A = (f32_t*)net_alloc64(sizeof(f32_t) * R2_CAP * 8u);
        r2B = (f32_t*)net_alloc64(sizeof(f32_t) * R2_CAP * 8u);
        r2Coord = (u16_t*)net_alloc64(sizeof(u16_t) * 2u * R2_CAP);
        r2Pillar = (Nnc_Pillar_t*)net_alloc64(sizeof(Nnc_Pillar_t) * 16u);
        if ((r2A == NULL) || (r2B == NULL) || (r2Coord == NULL) || (r2Pillar == NULL))
        {
            return FALSE;
        }
    }
    return TRUE;
}

void r2_free(void)
{
    free(r2A);
    free(r2B);
    free(r2Coord);
    free(r2Pillar);
    r2A = NULL;
    r2B = NULL;
    r2Coord = NULL;
    r2Pillar = NULL;
}

/*____________________ interface ______________________*/
u32_t net_test_robust_ops(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum)
{
    u32_t nFail = 0u;
    int ok;
    Nnc_Tensor_t feat;
    Nnc_Tensor_t out;
    Nnc_VfeParam_t vp;
    Nnc_EllipseParam_t ep;
    u32_t num = 0u;

#define R2_CASE(name_, cond_, fmt_)                                         \
    do                                                                      \
    {                                                                       \
        ok = (cond_) ? 1 : 0;                                               \
        net_line(sum, "robust", name_, ok, fmt_);                           \
        if (ok == 0)                                                        \
        {                                                                   \
            nFail++;                                                        \
        }                                                                   \
    } while (0)

    if (r2_alloc() == FALSE)
    {
        net_line(sum, "robust", "alloc", 0, "内存不足");
        return 1u;
    }

    // ---- scatter: 0 柱 → 全零图; 坐标越界 → FALSE
    nnc_init_std(ctx);
    feat.data = r2A;
    feat.c = 32u;
    feat.h = 0u;
    feat.w = 1u;
    feat.cap = R2_CAP * 8u;
    out.data = r2B;
    out.c = 32u;
    out.h = 8u;
    out.w = 8u;
    out.cap = R2_CAP * 8u;
    memset(r2B, 0x7F, sizeof(f32_t) * 32u * 64u);
    ok = (nnc_scatter(ctx, r2Pillar, 0u, r2A, &out) != FALSE);
    {
        u32_t i;

        for (i = 0u; (i < (32u * 64u)) && (ok != 0); i++)
        {
            if (r2B[i] != 0.f)
            {
                ok = 0;
            }
        }
    }
    R2_CASE("scatter_empty", ok, "0 柱: 输出全零且返回 TRUE");
    r2Pillar[0].x = 200;      // 越界 (网格 w=8)
    r2Pillar[0].y = 0;
    r2Pillar[0].n = 1u;
    R2_CASE("scatter_x_oob", nnc_scatter(ctx, r2Pillar, 1u, r2A, &out) == FALSE,
            "柱 x 越界返回 FALSE");
    r2Pillar[0].x = 7;
    r2Pillar[0].y = -1;       // 负坐标
    R2_CASE("scatter_y_neg", nnc_scatter(ctx, r2Pillar, 1u, r2A, &out) == FALSE,
            "柱 y 为负返回 FALSE");
    R2_CASE("scatter_null", (nnc_scatter(ctx, NULL, 1u, r2A, &out) == FALSE) &&
                                (nnc_scatter(ctx, r2Pillar, 1u, NULL, &out) == FALSE),
            "pillars/feat 为 NULL 返回 FALSE");

    // ---- vfe: NULL bias / cin 不符
    nnc_init_std(ctx);
    vp.cin = NNC_VFE_IN;
    vp.cout = NNC_VFE_OUT;
    vp.w = r2A;
    vp.b = NULL;
    R2_CASE("vfe_null_pillars", (nnc_vfe(&ctx->ws, r2A, NULL, 1u, &vp, &ctx->geo, r2B) == FALSE),
            "pillars=NULL 返回 FALSE");
    vp.b = r2A;
    vp.cin = 11u;
    R2_CASE("vfe_bad_cin", nnc_vfe(&ctx->ws, r2A, r2Pillar, 1u, &vp, &ctx->geo, r2B) == FALSE,
            "cin!=12 返回 FALSE");

    // ---- attention: M 超上限 / M=0
    {
        Nnc_AttnParam_t ap;

        memset(&ap, 0, sizeof(ap));
        ap.d = NNC_ATTN_D;
        ap.f = NNC_ATTN_F;
        ap.lnEps = NNC_ATTN_LN_EPS;
        ap.wqkv = r2A;
        ap.bqkv = r2A;
        ap.wout = r2A;
        ap.bout = r2A;
        ap.ln1W = r2A;
        ap.ln1B = r2A;
        ap.wff1 = r2A;
        ap.bff1 = r2A;
        ap.wff2 = r2A;
        ap.bff2 = r2A;
        ap.ln2W = r2A;
        ap.ln2B = r2A;
        nnc_init_std(ctx);
        ok = (nnc_attention(&ctx->ws, r2B, 0u, &ap) != FALSE);
        R2_CASE("attn_m0", ok, "M=0 返回 TRUE (空输入直接成功)");
        nnc_init_std(ctx);
        R2_CASE("attn_m_overflow", nnc_attention(&ctx->ws, r2B, NNC_ATTN_MAX_M + 1u, &ap) == FALSE,
                "M > NNC_ATTN_MAX_M 返回 FALSE");
    }

    // ---- conv2d: 非法 k / s / cin 不符 / 形状不符 / 权重 NULL
    {
        Nnc_ConvParam_t cp;

        memset(&cp, 0, sizeof(cp));
        cp.cin = 4u;
        cp.cout = 4u;
        cp.k = 2u;            // 只支持 1 / 3
        cp.s = 1u;
        cp.w = r2A;
        cp.b = r2B;
        feat.data = r2A;
        feat.c = 4u;
        feat.h = 4u;
        feat.w = 4u;
        feat.cap = R2_CAP * 8u;
        out.data = r2B;
        out.c = 4u;
        out.h = 3u;
        out.w = 3u;
        out.cap = R2_CAP * 8u;
        R2_CASE("conv_bad_k", nnc_conv2d(&ctx->ws, &feat, &out, &cp) == FALSE, "k=2 返回 FALSE");
        cp.k = 3u;
        cp.s = 3u;            // 只支持 1 / 2
        R2_CASE("conv_bad_s", nnc_conv2d(&ctx->ws, &feat, &out, &cp) == FALSE, "s=3 返回 FALSE");
        cp.s = 1u;
        out.h = 4u;           // 形状与推导不符
        R2_CASE("conv_bad_shape", nnc_conv2d(&ctx->ws, &feat, &out, &cp) == FALSE,
                "out 形状与推导不符返回 FALSE");
        out.h = 3u;
        cp.cin = 5u;
        R2_CASE("conv_cin_mismatch", nnc_conv2d(&ctx->ws, &feat, &out, &cp) == FALSE,
                "cin 与张量通道不符返回 FALSE");
        cp.cin = 4u;
        cp.w = NULL;
        R2_CASE("conv_null_w", nnc_conv2d(&ctx->ws, &feat, &out, &cp) == FALSE, "权重 NULL 返回 FALSE");
    }

    // ---- decode ellipse: 非法参数 / logits 形状不符 / NULL
    {
        Nnc_Tensor_t lg;

        memset(&ep, 0, sizeof(ep));
        ep.base.hm = 1u;
        ep.base.h = 4u;
        ep.base.w = 4u;
        ep.base.postMax = 4u;
        ep.base.scoreThres = 0.2f;
        ep.base.xStep = 2.f;
        ep.base.yStep = 1.f;
        ep.base.xMin = 0.f;
        ep.base.yMin = -20.f;
        ep.base.limMinX = 0.f;
        ep.base.limMinY = -20.f;
        ep.base.limMaxX = 200.f;
        ep.base.limMaxY = 20.f;
        ep.ellThres = 1.5f;
        ep.ellLen = 5.f;
        ep.ellWid = 2.f;
        ep.minSpeed = 0.5f;
        ep.fallbackR = 1.f;
        lg.data = r2A;
        lg.c = 5u;
        lg.h = 4u;
        lg.w = 4u;
        lg.cap = R2_LG;
        for (num = 0u; num < R2_LG; num++)
        {
            r2A[num] = -10.f;   // 全低分 → 空集
        }
        nnc_init_std(ctx);
        num = 99u;
        ok = (nnc_decode_nms_ellipse(ctx, &lg, &ep, ctx->det, &num) != FALSE) && (num == 0u);
        R2_CASE("ellipse_empty", ok, "全低分: 返回 TRUE 且 0 框");
        ep.ellLen = 0.f;        // 非法: 须 > 0
        R2_CASE("ellipse_bad_len", nnc_decode_nms_ellipse(ctx, &lg, &ep, ctx->det, &num) == FALSE,
                "ellLen=0 返回 FALSE");
        ep.ellLen = 5.f;
        ep.minSpeed = -1.f;     // 非法: 须 >= 0
        R2_CASE("ellipse_bad_minspd", nnc_decode_nms_ellipse(ctx, &lg, &ep, ctx->det, &num) == FALSE,
                "minSpeed<0 返回 FALSE");
        ep.minSpeed = 0.5f;
        ep.base.postMax = NNC_MAX_DETS + 1u;
        R2_CASE("ellipse_postmax_oob", nnc_decode_nms_ellipse(ctx, &lg, &ep, ctx->det, &num) == FALSE,
                "postMax > NNC_MAX_DETS 返回 FALSE");
        ep.base.postMax = 4u;
        lg.c = 6u;              // 通道数不符
        R2_CASE("ellipse_bad_ch", nnc_decode_nms_ellipse(ctx, &lg, &ep, ctx->det, &num) == FALSE,
                "logits 通道数不为 5 返回 FALSE");
        lg.c = 5u;
        R2_CASE("ellipse_null", (nnc_decode_nms_ellipse(ctx, NULL, &ep, ctx->det, &num) == FALSE) &&
                                    (nnc_decode_nms_ellipse(ctx, &lg, NULL, ctx->det, &num) == FALSE) &&
                                    (nnc_decode_nms_ellipse(ctx, &lg, &ep, NULL, &num) == FALSE) &&
                                    (nnc_decode_nms_ellipse(ctx, &lg, &ep, ctx->det, NULL) == FALSE),
                "logits/param/dets/detNum 为 NULL 返回 FALSE");
    }

    // ---- 稀疏: 重复坐标 / 坐标越界 / 0 行 / strided 参数非法
    {
        Nnc_SparseConvParam_t sp;

        memset(&sp, 0, sizeof(sp));
        sp.cin = 32u;
        sp.cout = 32u;
        sp.relu = 1u;
        sp.h = 8u;
        sp.w = 8u;
        sp.k = 3u;
        sp.s = 1u;
        sp.pad = 1u;
        sp.subm = 1u;
        sp.wgt = r2A;
        sp.bias = r2A;
        r2Coord[0] = 2;
        r2Coord[1] = 2;
        r2Coord[2] = 2;
        r2Coord[3] = 2;        // 与第一行重复
        nnc_init_std(ctx);
        R2_CASE("sparse_dup_coords",
                nnc_sparse_subm(ctx, r2B, r2Coord, 2u, &sp, r2B + 1024u, (u16_t*)(r2B + 4096u),
                                16u, &num) == FALSE, "重复坐标返回 FALSE");
        r2Coord[2] = 8;        // 越界 (w=8)
        r2Coord[3] = 2;
        R2_CASE("sparse_coord_oob",
                nnc_sparse_subm(ctx, r2B, r2Coord, 2u, &sp, r2B + 1024u, (u16_t*)(r2B + 4096u),
                                16u, &num) == FALSE, "坐标越界返回 FALSE");
        r2Coord[2] = 2;
        nnc_init_std(ctx);
        num = 99u;
        R2_CASE("sparse_zero_rows",
                nnc_sparse_subm(ctx, NULL, NULL, 0u, &sp, r2B + 1024u, (u16_t*)(r2B + 4096u),
                                16u, &num) != FALSE, "0 行返回 TRUE");
        sp.subm = 0u;
        sp.s = 1u;             // strided 只支持 s=2
        R2_CASE("sparse_bad_stride",
                nnc_sparse_strided(ctx, r2B, r2Coord, 1u, &sp, r2B + 1024u, (u16_t*)(r2B + 4096u),
                                   16u, &num) == FALSE, "strided 的 s!=2 返回 FALSE");
        sp.subm = 1u;
        R2_CASE("sparse_strided_is_subm",
                nnc_sparse_strided(ctx, r2B, r2Coord, 1u, &sp, r2B + 1024u, (u16_t*)(r2B + 4096u),
                                   16u, &num) == FALSE, "strided 的 subm=1 返回 FALSE");
    }
#undef R2_CASE
    r2_free();
    return nFail;
}
