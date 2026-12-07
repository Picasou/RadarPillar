#include "nnc_net_test.h"

// ellipse 解码用例对拍: 读 cases_ellipse.txt, 直调 nnc_decode_nms_ellipse, 比检测框

/*____________________ function _____________________*/
// 从 meta 填 ellipse 参数 (参数化, 不依赖编译期常量)
u8_t net_ellipse_param(const Nnc_Meta_t* m, Nnc_EllipseParam_t* p)
{
    s32_t r;

    memset(p, 0, sizeof(Nnc_EllipseParam_t));
    p->base.hm = 1u;
    p->base.nmsWx = 1.f;
    p->base.nmsWy = 1.f;
    if ((net_get_f(m, "x_step", 0u, &p->base.xStep) == FALSE) ||
        (net_get_f(m, "y_step", 0u, &p->base.yStep) == FALSE) ||
        (net_get_f(m, "x_min", 0u, &p->base.xMin) == FALSE) ||
        (net_get_f(m, "y_min", 0u, &p->base.yMin) == FALSE) ||
        (net_get_f(m, "score_thres", 0u, &p->base.scoreThres) == FALSE) ||
        (net_get_u(m, "post_max", 0u, &p->base.postMax) == FALSE) ||
        (net_get_f(m, "ell_thresh", 0u, &p->ellThres) == FALSE) ||
        (net_get_f(m, "ell_len", 0u, &p->ellLen) == FALSE) ||
        (net_get_f(m, "ell_wid", 0u, &p->ellWid) == FALSE) ||
        (net_get_f(m, "ell_min_speed", 0u, &p->minSpeed) == FALSE) ||
        (net_get_f(m, "ell_fallback_r", 0u, &p->fallbackR) == FALSE) ||
        (net_get_f(m, "limit_min", 0u, &p->base.limMinX) == FALSE) ||
        (net_get_f(m, "limit_min", 1u, &p->base.limMinY) == FALSE) ||
        (net_get_f(m, "limit_max", 0u, &p->base.limMaxX) == FALSE) ||
        (net_get_f(m, "limit_max", 1u, &p->base.limMaxY) == FALSE))
    {
        return FALSE;
    }
    if (((r = net_meta_find(m, "shape_in", 0u)) < 0) || (m->nVal[r] < 4u))
    {
        return FALSE;
    }
    p->base.h = (u32_t)m->val[r][2];
    p->base.w = (u32_t)m->val[r][3];
    return TRUE;
}

// 单个用例: logits → 直调 nnc_decode_nms_ellipse → 比检测框 (数量 + 同序逐项)
static u8_t net_ellipse_case(Nnc_Ctx_t* ctx, const char* prefix, double* maxAbs, u32_t* gotN,
                             u32_t* refN)
{
    char path[512];
    Nnc_File_t in;
    Nnc_File_t out;
    Nnc_Meta_t m;
    Nnc_EllipseParam_t p;
    Nnc_Tensor_t t;
    u32_t n = 0u;
    u32_t i;
    u8_t ok = TRUE;
    double atol;
    double rtol;

    snprintf(path, sizeof(path), "%s.meta", prefix);
    if (net_meta_load(path, &m) == FALSE)
    {
        return FALSE;
    }
    if (net_ellipse_param(&m, &p) == FALSE)
    {
        return FALSE;
    }
    {
        s32_t r = net_meta_find(&m, "tol_abs", 0u);

        if (r < 0)
        {
            return FALSE;
        }
        atol = m.val[r][0];
        r = net_meta_find(&m, "tol_rel", 0u);
        if (r < 0)
        {
            return FALSE;
        }
        rtol = m.val[r][0];
    }
    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in.data = NULL;
    if (net_read_file(path, &in) == FALSE)
    {
        return FALSE;
    }
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    out.data = NULL;
    if (net_read_file(path, &out) == FALSE)
    {
        net_free_file(&in);
        return FALSE;
    }
    t.data = (f32_t*)in.data;
    t.c = 5u;
    t.h = p.base.h;
    t.w = p.base.w;
    t.cap = 0u;
    if ((in.bytes != ((size_t)5u * t.h * t.w * 4u)) || (out.bytes < 4u))
    {
        ok = FALSE;
    }
    else if (nnc_decode_nms_ellipse(ctx, &t, &p, ctx->det, &ctx->detNum) == FALSE)
    {
        ok = FALSE;
    }
    else
    {
        memcpy(&n, out.data, 4u);
        *gotN = ctx->detNum;
        *refN = n;
        if ((n != ctx->detNum) || (out.bytes < (4u + ((size_t)n * 20u))))
        {
            ok = FALSE;
        }
        for (i = 0u; (i < n) && (ok != FALSE); i++)
        {
            const f32_t* r = (const f32_t*)(const void*)(out.data + 4u + (i * 20u));
            f32_t g[5] = {ctx->det[i].x, ctx->det[i].y, ctx->det[i].vx, ctx->det[i].vy,
                          ctx->det[i].score};
            u32_t j;

            for (j = 0u; j < 5u; j++)
            {
                double d;

                // 双方都是 NaN 或同号 Inf (异常速度用例) 视为相等; 只有一侧异常才是失配
                if ((isnan((double)g[j]) && isnan((double)r[j])) ||
                    (isinf((double)g[j]) && (((double)g[j]) == ((double)r[j]))))
                {
                    continue;
                }
                d = fabs((double)g[j] - (double)r[j]);
                if (d > *maxAbs)
                {
                    *maxAbs = d;
                }
                if (!(d <= atol + (rtol * fabs((double)r[j]))))
                {
                    ok = FALSE;
                    break;
                }
            }
        }
    }
    net_free_file(&in);
    net_free_file(&out);
    return ok;
}

/*____________________ interface ______________________*/
// 单个用例的 3 个文件 (meta / in / out) 是否齐全; 齐全返回 NULL, 否则返回首个缺失的后缀 (静态串)
static const char* net_ellipse_files_missing(const char* prefix)
{
    static const char* const suffix[3] = {".meta", ".in.bin", ".out.bin"};
    u32_t j;

    for (j = 0u; j < 3u; j++)
    {
        char path[520];   // prefix 上限 512 + 最长后缀 8, 留余量防格式截断告警

        snprintf(path, sizeof(path), "%s%s", prefix, suffix[j]);
        if (net_files_missing(1, path) != FALSE)
        {
            return suffix[j];
        }
    }
    return NULL;
}

u32_t net_test_ellipse(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum)
{
    FILE* fp = fopen("verify/cases_ellipse.txt", "r");
    char line[512];
    u32_t nFail = 0u;

    if (fp == NULL)
    {
        net_line(sum, "ellipse", "cases_ellipse.txt", 0, "用例清单缺失");
        return 1u;
    }
    while (fgets(line, sizeof(line), fp) != NULL)
    {
        char op[32];
        char field[400];
        char prefix[512];
        const char* miss;
        double maxAbs = 0.0;
        u32_t gotN = 0u;
        u32_t refN = 0u;
        u8_t ok;

        if ((line[0] == '#') || (line[0] == '\n') || (line[0] == '\r'))
        {
            continue;   // 注释/空行
        }
        if (sscanf(line, "%31s %399s", op, field) != 2)
        {
            continue;
        }
        // 清单一行 "op <prefix>", prefix 相对仓库根 (golden/decode_nms_ellipse/<case>)
        snprintf(prefix, sizeof(prefix), "%s", field);
        // 读取前先查存在性: 文件缺失记 SKIP 并继续后续用例, 不进入读取与对拍
        miss = net_ellipse_files_missing(prefix);
        if (miss != NULL)
        {
            net_skip(sum, "ellipse", field, "golden 缺失: %s%s", prefix, miss);
            continue;
        }
        ok = net_ellipse_case(ctx, prefix, &maxAbs, &gotN, &refN);
        if (ok != FALSE)
        {
            sum->pass++;
            fprintf(sum->rep, "ellipse %-34s max_abs %-11.3e det %u %s\n", field, maxAbs, gotN,
                    "PASS");
            printf("ellipse %-34s max_abs %-11.3e det %u PASS\n", field, maxAbs, gotN);
        }
        else
        {
            nFail++;
            sum->fail++;
            fprintf(sum->rep, "ellipse %-34s max_abs %-11.3e det %u/%u %s\n", field, maxAbs, gotN,
                    refN, "FAIL");
            printf("ellipse %-34s max_abs %-11.3e det %u/%u FAIL\n", field, maxAbs, gotN, refN);
        }
        sum->cases++;
    }
    fclose(fp);
    return nFail;
}
