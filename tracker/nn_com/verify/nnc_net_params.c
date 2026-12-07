#include "nnc_net_plan.h"

// 解析 weights.meta → 参数块 (vfe / attention / ellipse 解码)

/*____________________ function _____________________*/
// seg 行: "seg <name> <off> <cnt>"; line 的 token 依次是 <name>(非数值→0) <off> <cnt>
// 名字后必须紧跟空格, 防止 head_hm 匹配到 head_hm_w
u8_t net_seg(const Nnc_Meta_t* wm, const char* name, size_t wn, size_t* off, size_t* cnt)
{
    u32_t i;
    size_t len = strlen(name);

    for (i = 0u; i < wm->n; i++)
    {
        if ((strcmp(wm->key[i], "seg") != 0) || (strncmp(wm->line[i], name, len) != 0) ||
            (wm->line[i][len] != ' '))
        {
            continue;
        }
        if ((wm->nVal[i] != 3u) || (wm->val[i][1] < 0.0) || (wm->val[i][2] < 0.0))
        {
            return FALSE;
        }
        *off = (size_t)wm->val[i][1];
        *cnt = (size_t)wm->val[i][2];
        return ((*off + *cnt) <= wn) ? TRUE : FALSE;
    }
    return FALSE;
}

// 取 layer 行 (名字后的 token: <kind>(非数值→0) k s prepad pad relu cin cout 0 0)
u8_t net_layer_row(const Nnc_Meta_t* wm, const char* name, long* f, u8_t* isDeconv)
{
    u32_t i;
    size_t len = strlen(name);

    for (i = 0u; i < wm->n; i++)
    {
        if ((strcmp(wm->key[i], "layer") == 0) && (strncmp(wm->line[i], name, len) == 0) &&
            (wm->line[i][len] == ' '))
        {
            u32_t j;

            if (wm->nVal[i] != 11u)
            {
                return FALSE;
            }
            // f[0..6] = k s prepad pad relu cin cout
            for (j = 0u; j < 7u; j++)
            {
                f[j] = (long)wm->val[i][j + 2u];
            }
            *isDeconv = (strstr(wm->line[i], "convtranspose2d") != NULL) ? (u8_t)TRUE : (u8_t)FALSE;
            return TRUE;
        }
    }
    return FALSE;
}

// 单值数值行; 找不到返回 FALSE
static u8_t net_num(const Nnc_Meta_t* wm, const char* key, u32_t idx, double* out)
{
    s32_t r = net_meta_find(wm, key, 0u);

    if ((r < 0) || (wm->nVal[r] <= idx))
    {
        return FALSE;
    }
    *out = wm->val[r][idx];
    return TRUE;
}

// 取单值写进 f32_t
u8_t net_get_f(const Nnc_Meta_t* wm, const char* key, u32_t idx, f32_t* dst)
{
    double v;

    if (net_num(wm, key, idx, &v) == FALSE)
    {
        return FALSE;
    }
    *dst = (f32_t)v;
    return TRUE;
}

// 取单值写进 u32_t (向下取整, 负数视为非法)
u8_t net_get_u(const Nnc_Meta_t* wm, const char* key, u32_t idx, u32_t* dst)
{
    double v;

    if ((net_num(wm, key, idx, &v) == FALSE) || (v < 0.0) || (v > 4294967295.0))
    {
        return FALSE;
    }
    *dst = (u32_t)v;
    return TRUE;
}

/*____________________ interface ______________________*/
u8_t net_load_params(Nnc_Ctx_t* ctx, const Nnc_Meta_t* wm, const f32_t* wdata, size_t wn)
{
    size_t offW;
    size_t cntW;
    size_t offB;
    size_t cntB;
    double v;

    // ---- VFE
    if ((net_seg(wm, "vfe_w", wn, &offW, &cntW) == FALSE) ||
        (net_seg(wm, "vfe_b", wn, &offB, &cntB) == FALSE) ||
        (cntW != (NNC_VFE_OUT * NNC_VFE_IN)) || (cntB != NNC_VFE_OUT))
    {
        return FALSE;
    }
    ctx->param.vfe[0].cin = NNC_VFE_IN;
    ctx->param.vfe[0].cout = NNC_VFE_OUT;
    ctx->param.vfe[0].w = &wdata[offW];
    ctx->param.vfe[0].b = &wdata[offB];

    // ---- attention: 12 段权重, 顺序同 API.md §5.1 的 attention w.bin
    {
        static const char* an[12] = {"attn_wqkv", "attn_bqkv", "attn_wout", "attn_bout",
                                     "attn_ln1w", "attn_ln1b", "attn_wff1", "attn_bff1",
                                     "attn_wff2", "attn_bff2", "attn_ln2w", "attn_ln2b"};
        const u32_t d = NNC_ATTN_D;
        const u32_t fw = NNC_ATTN_F;
        const size_t want[12] = {3u * d * d, 3u * d, d * d, d, d, d, (size_t)fw * d, fw,
                                 (size_t)d * fw, d, d, d};
        const f32_t* ap[12];
        u32_t i;

        for (i = 0u; i < 12u; i++)
        {
            size_t o;
            size_t c;

            if ((net_seg(wm, an[i], wn, &o, &c) == FALSE) || (c != want[i]))
            {
                return FALSE;
            }
            ap[i] = &wdata[o];
        }
        ctx->param.attn[0].d = d;
        ctx->param.attn[0].f = fw;
        ctx->param.attn[0].lnEps = (net_num(wm, "attn_ln_eps", 0u, &v) == TRUE) ? (f32_t)v : NNC_ATTN_LN_EPS;
        ctx->param.attn[0].wqkv = ap[0];
        ctx->param.attn[0].bqkv = ap[1];
        ctx->param.attn[0].wout = ap[2];
        ctx->param.attn[0].bout = ap[3];
        ctx->param.attn[0].ln1W = ap[4];
        ctx->param.attn[0].ln1B = ap[5];
        ctx->param.attn[0].wff1 = ap[6];
        ctx->param.attn[0].bff1 = ap[7];
        ctx->param.attn[0].wff2 = ap[8];
        ctx->param.attn[0].bff2 = ap[9];
        ctx->param.attn[0].ln2W = ap[10];
        ctx->param.attn[0].ln2B = ap[11];
    }

    // ---- ellipse 解码参数 (base 同 circle, 其后 5 个椭圆参数)
    {
        Nnc_EllipseParam_t* e = &ctx->param.ell[0];
        Nnc_DecodeParam_t* b = &e->base;

        // 解码网格 = BEV 网格 / OUT_SIZE_FACTOR(2) = 40x100, 与 head 输出同形
        b->hm = NNC_DEC_HM;
        b->h = NNC_GRID_Y / 2u;
        b->w = NNC_GRID_X / 2u;
        b->nmsThres = 0.f;
        b->nmsWx = 1.f;
        b->nmsWy = 1.f;
        if ((net_num(wm, "dec_hm", 0u, &v) == FALSE) || ((u32_t)v != NNC_DEC_HM) ||
            (net_num(wm, "dec_score_thres", 0u, &v) == FALSE))
        {
            return FALSE;
        }
        b->scoreThres = (f32_t)v;
        if ((net_get_u(wm, "dec_post_max", 0u, &b->postMax) == FALSE) ||
            (net_get_f(wm, "dec_x_step", 0u, &b->xStep) == FALSE) ||
            (net_get_f(wm, "dec_y_step", 0u, &b->yStep) == FALSE) ||
            (net_get_f(wm, "dec_x_min", 0u, &b->xMin) == FALSE) ||
            (net_get_f(wm, "dec_y_min", 0u, &b->yMin) == FALSE) ||
            (net_get_f(wm, "dec_limit_min", 0u, &b->limMinX) == FALSE) ||
            (net_get_f(wm, "dec_limit_min", 1u, &b->limMinY) == FALSE) ||
            (net_get_f(wm, "dec_limit_max", 0u, &b->limMaxX) == FALSE) ||
            (net_get_f(wm, "dec_limit_max", 1u, &b->limMaxY) == FALSE) ||
            (net_get_f(wm, "ell_thresh", 0u, &e->ellThres) == FALSE) ||
            (net_get_f(wm, "ell_len", 0u, &e->ellLen) == FALSE) ||
            (net_get_f(wm, "ell_wid", 0u, &e->ellWid) == FALSE) ||
            (net_get_f(wm, "ell_min_speed", 0u, &e->minSpeed) == FALSE) ||
            (net_get_f(wm, "ell_fallback_r", 0u, &e->fallbackR) == FALSE))
        {
            return FALSE;
        }
    }
    return TRUE;
}
