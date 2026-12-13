#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "nnc.h"

// nnc_test: golden 对拍, 读 cases.txt + .in.bin/.out.bin/.w.bin/.meta, 按 SPEC §8 判定
// 用例二进制布局见 docs/API.md「对拍用例格式」一节

/*____________________ struct _________________________*/
typedef struct
{
    char op[32];
    long shapeIn[8][4];
    u32_t nIn;
    long shapeOut[4];
    long k;
    long s;
    long prepad;
    long pad;
    long relu;
    long stride;
    long subm;
    long gridH;
    long gridW;
    long ffn;
    long hm;
    long postMax;
    char outMode[16];
    double scoreThres;
    double nmsThres;
    double nmsWx;
    double nmsWy;
    double xStep;
    double yStep;
    double xMin;
    double yMin;
    double limMinX;
    double limMinY;
    double limMaxX;
    double limMaxY;
    double tolAbs;
    double tolRel;
} Nnc_CaseMeta_t;

// pillar blob: [u32 m][u32 elemBytes][payload m*elem][u16 coord m*2][u16 n m]
typedef struct
{
    u32_t m;
    u32_t elem;
    const f32_t* payload;
    const u16_t* coord;
    const u16_t* n;
} Nnc_Blob_t;

// 稀疏 pair 的集合比较键 (行序不要求)
typedef struct
{
    u32_t in;
    u32_t out;
} Nnc_PairKey_t;

/*____________________ data _________________________*/
static Nnc_Ctx_t gCtx;
static u32_t gCases;
static u32_t gPass;
static u32_t gFail;
static u32_t gSkip;
#if defined(NNC_USE_NEON)
static u32_t gNrCases;   // neon vs ref 额外对拍
static u32_t gNrPass;
static u32_t gNrFail;
#endif

/*____________________ function _____________________*/
static int file_exists(const char* path)
{
    FILE* f = fopen(path, "rb");

    if (f == NULL)
    {
        return 0;
    }
    fclose(f);
    return 1;
}

static unsigned char* load_bin(const char* path, size_t* bytes)
{
    FILE* f = fopen(path, "rb");
    long n;
    unsigned char* buf;

    *bytes = 0u;
    if (f == NULL)
    {
        return NULL;
    }
    if ((fseek(f, 0, SEEK_END) != 0) || ((n = ftell(f)) <= 0) || (fseek(f, 0, SEEK_SET) != 0))
    {
        fclose(f);
        return NULL;
    }
    buf = (unsigned char*)malloc((size_t)n);
    if (buf == NULL)
    {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1u, (size_t)n, f) != (size_t)n)
    {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *bytes = (size_t)n;
    return buf;
}

static void* aligned_alloc64(size_t bytes)
{
    void* p = NULL;

    if (bytes == 0u)
    {
        return NULL;
    }
    if (posix_memalign(&p, 64u, bytes) != 0)
    {
        return NULL;
    }
    memset(p, 0, bytes);
    return p;
}

static u32_t meta_nums(char* rest, double* v, u32_t cap)
{
    u32_t n = 0u;
    char* save = NULL;
    char* tok = strtok_r(rest, " \t\r\n", &save);

    while ((tok != NULL) && (n < cap))
    {
        v[n] = strtod(tok, NULL);
        n++;
        tok = strtok_r(NULL, " \t\r\n", &save);
    }
    return n;
}

static void meta_defaults(Nnc_CaseMeta_t* m)
{
    memset(m, 0, sizeof(Nnc_CaseMeta_t));
    m->relu = 1;
    m->stride = 1;
    m->gridH = (long)NNC_GRID_Y;
    m->gridW = (long)NNC_GRID_X;
    m->ffn = (long)NNC_ATTN_F;
    m->hm = (long)NNC_DEC_HM;
    m->postMax = (long)NNC_NMS_POST_MAX;
    m->scoreThres = (double)NNC_SCORE_THRES;
    m->nmsThres = (double)NNC_NMS_THRES;
    m->nmsWx = (double)NNC_NMS_WX;
    m->nmsWy = (double)NNC_NMS_WY;
    m->xStep = (double)NNC_DEC_X_STEP;
    m->yStep = (double)NNC_DEC_Y_STEP;
    m->xMin = (double)NNC_DEC_X_MIN;
    m->yMin = (double)NNC_DEC_Y_MIN;
    m->limMinX = (double)NNC_PCR_MIN_X;
    m->limMinY = (double)NNC_PCR_MIN_Y;
    m->limMaxX = (double)NNC_PCR_MAX_X;
    m->limMaxY = (double)NNC_PCR_MAX_Y;
    m->tolAbs = 1e-5;
    m->tolRel = 1e-4;
}

static int meta_load(const char* path, Nnc_CaseMeta_t* m)
{
    FILE* f = fopen(path, "r");
    char line[8192];

    if (f == NULL)
    {
        return 0;
    }
    while (fgets(line, sizeof(line), f) != NULL)
    {
        char* save = NULL;
        char* key;
        char* rest;
        double v[32];
        u32_t n;

        if ((line[0] == '#') || (line[0] == '\n') || (line[0] == '\r'))
        {
            continue;
        }
        key = strtok_r(line, " \t\r\n", &save);
        if (key == NULL)
        {
            continue;
        }
        rest = save;
        if (strcmp(key, "op") == 0)
        {
            if (rest != NULL)
            {
                char* val = strtok_r(rest, " \t\r\n", &save);

                if (val != NULL)
                {
                    snprintf(m->op, sizeof(m->op), "%s", val);
                }
            }
            continue;
        }
        if (rest == NULL)
        {
            continue;
        }
        if (strcmp(key, "out_mode") == 0)
        {
            char* val = strtok_r(rest, " \t\r\n", &save);

            if (val != NULL)
            {
                snprintf(m->outMode, sizeof(m->outMode), "%s", val);
            }
            continue;
        }
        n = meta_nums(rest, v, 32u);
        if (n == 0u)
        {
            continue;
        }
        if (strcmp(key, "shape_in") == 0)
        {
            // shape_in 可多行, 每行一组或数组 (add 每个输入一行)
            u32_t g = n / 4u;
            u32_t i;

            for (i = 0u; (i < g) && (m->nIn < 8u); i++)
            {
                m->shapeIn[m->nIn][0] = (long)v[i * 4u + 0u];
                m->shapeIn[m->nIn][1] = (long)v[i * 4u + 1u];
                m->shapeIn[m->nIn][2] = (long)v[i * 4u + 2u];
                m->shapeIn[m->nIn][3] = (long)v[i * 4u + 3u];
                m->nIn++;
            }
        }
        else if (strcmp(key, "shape_out") == 0)
        {
            u32_t i;

            for (i = 0u; (i < n) && (i < 4u); i++)
            {
                m->shapeOut[i] = (long)v[i];
            }
        }
        else if (strcmp(key, "k") == 0) { m->k = (long)v[0]; }
        else if (strcmp(key, "s") == 0) { m->s = (long)v[0]; }
        else if (strcmp(key, "prepad") == 0) { m->prepad = (long)v[0]; }
        else if (strcmp(key, "pad") == 0) { m->pad = (long)v[0]; }
        else if (strcmp(key, "relu") == 0) { m->relu = (long)v[0]; }
        else if (strcmp(key, "stride") == 0) { m->stride = (long)v[0]; }
        else if (strcmp(key, "subm") == 0) { m->subm = (long)v[0]; }
        else if (strcmp(key, "grid") == 0)
        {
            m->gridH = (long)v[0];
            if (n > 1u)
            {
                m->gridW = (long)v[1];
            }
        }
        else if (strcmp(key, "ffn") == 0) { m->ffn = (long)v[0]; }
        else if (strcmp(key, "hm") == 0) { m->hm = (long)v[0]; }
        else if (strcmp(key, "post_max") == 0) { m->postMax = (long)v[0]; }
        else if (strcmp(key, "score_thres") == 0) { m->scoreThres = v[0]; }
        else if (strcmp(key, "nms_thres") == 0) { m->nmsThres = v[0]; }
        else if (strcmp(key, "nms_wx") == 0) { m->nmsWx = v[0]; }
        else if (strcmp(key, "nms_wy") == 0) { m->nmsWy = v[0]; }
        else if (strcmp(key, "x_step") == 0) { m->xStep = v[0]; }
        else if (strcmp(key, "y_step") == 0) { m->yStep = v[0]; }
        else if (strcmp(key, "x_min") == 0) { m->xMin = v[0]; }
        else if (strcmp(key, "y_min") == 0) { m->yMin = v[0]; }
        else if (strcmp(key, "limit_min") == 0) { m->limMinX = v[0]; m->limMinY = (n > 1u) ? v[1] : v[0]; }
        else if (strcmp(key, "limit_max") == 0) { m->limMaxX = v[0]; m->limMaxY = (n > 1u) ? v[1] : v[0]; }
        else if (strcmp(key, "tol_abs") == 0) { m->tolAbs = v[0]; }
        else if (strcmp(key, "tol_rel") == 0) { m->tolRel = v[0]; }
        else { }
    }
    fclose(f);
    return 1;
}

static int resolve_prefix(const char* field, char* out, size_t cap)
{
    char probe[2048];

    snprintf(probe, sizeof(probe), "%s.in.bin", field);
    if (file_exists(probe) != 0)
    {
        snprintf(out, cap, "%s", field);
        return 1;
    }
    // 目录形式: <dir>/<basename> 作前缀
    {
        const char* base = strrchr(field, '/');

        if (base == NULL)
        {
            return 0;
        }
        base++;
        snprintf(probe, sizeof(probe), "%s/%s.in.bin", field, base);
        if (file_exists(probe) != 0)
        {
            snprintf(out, cap, "%s/%s", field, base);
            return 1;
        }
    }
    return 0;
}

static int blob_parse(const unsigned char* buf, size_t bytes, Nnc_Blob_t* b)
{
    u32_t m;
    u32_t elem;
    size_t need;

    if (bytes < 8u)
    {
        return 0;
    }
    memcpy(&m, buf, 4u);
    memcpy(&elem, buf + 4u, 4u);
    if ((elem == 0u) || (m > 65536u))
    {
        return 0;
    }
    need = 8u + ((size_t)m * elem) + ((size_t)m * 4u) + ((size_t)m * 2u);
    if (bytes < need)
    {
        return 0;
    }
    b->m = m;
    b->elem = elem;
    b->payload = (const f32_t*)(const void*)(buf + 8u);
    b->coord = (const u16_t*)(const void*)(buf + 8u + ((size_t)m * elem));
    b->n = (const u16_t*)(const void*)(buf + 8u + ((size_t)m * elem) + ((size_t)m * 4u));
    return 1;
}

static void line_out(FILE* rep, const char* op, const char* name, double maxAbs,
                     u32_t pass, u32_t total, int ok)
{
    fprintf(rep, "%-16s %-34s max_abs %-14.6g %u/%u %s\n", op, name, maxAbs, pass, total,
            (ok != 0) ? "PASS" : "FAIL");
    printf("%-16s %-34s max_abs %-14.6g %u/%u %s\n", op, name, maxAbs, pass, total,
           (ok != 0) ? "PASS" : "FAIL");
}

static void line_skip(FILE* rep, const char* op, const char* name, const char* why)
{
    fprintf(rep, "%-16s %-34s SKIP %s\n", op, name, why);
    printf("%-16s %-34s SKIP %s\n", op, name, why);
}

static u8_t cmp_f32(const f32_t* got, const f32_t* ref, size_t n, double atol, double rtol,
                    double* maxAbs, size_t* pass)
{
    size_t i;

    *maxAbs = 0.0;
    *pass = 0u;
    for (i = 0u; i < n; i++)
    {
        double r = (double)ref[i];
        double g = (double)got[i];

        if (atol < 0.0)
        {
            // 极端值用例: 只验 NaN / Inf 分类一致
            if ((isnan(r) != 0) && (isnan(g) != 0))
            {
                (*pass)++;
            }
            else if ((isinf(r) != 0) && (g == r))
            {
                (*pass)++;
            }
            else if ((isfinite(r) != 0) && (isfinite(g) != 0))
            {
                (*pass)++;
            }
            continue;
        }
        if (isnan(r) != 0)
        {
            if (isnan(g) != 0)
            {
                (*pass)++;
            }
            continue;
        }
        if (isinf(r) != 0)
        {
            if (g == r)
            {
                (*pass)++;
            }
            continue;
        }
        {
            double d = fabs(g - r);
            double lim = atol + (rtol * fabs(r));

            if (d > *maxAbs)
            {
                *maxAbs = d;
            }
            if (d <= lim)
            {
                (*pass)++;
            }
        }
    }
    return (*pass == n) ? TRUE : FALSE;
}

static u32_t min_u32(u32_t a, u32_t b)
{
    return (a < b) ? a : b;
}

static int pair_key_cmp(const void* a, const void* b)
{
    const Nnc_PairKey_t* x = (const Nnc_PairKey_t*)a;
    const Nnc_PairKey_t* y = (const Nnc_PairKey_t*)b;

    if (x->in != y->in)
    {
        return (x->in < y->in) ? -1 : 1;
    }
    if (x->out != y->out)
    {
        return (x->out < y->out) ? -1 : 1;
    }
    return 0;
}

static int pairs_same(const u32_t* a, const u32_t* b, u32_t count)
{
    Nnc_PairKey_t* ka;
    Nnc_PairKey_t* kb;
    u32_t i;
    int same = 1;

    if (count == 0u)
    {
        return 1;
    }
    ka = (Nnc_PairKey_t*)malloc(sizeof(Nnc_PairKey_t) * count);
    kb = (Nnc_PairKey_t*)malloc(sizeof(Nnc_PairKey_t) * count);
    if ((ka == NULL) || (kb == NULL))
    {
        free(ka);
        free(kb);
        return 0;
    }
    for (i = 0u; i < count; i++)
    {
        ka[i].in = a[i * 2u];
        ka[i].out = a[i * 2u + 1u];
        kb[i].in = b[i * 2u];
        kb[i].out = b[i * 2u + 1u];
    }
    qsort(ka, count, sizeof(Nnc_PairKey_t), pair_key_cmp);
    qsort(kb, count, sizeof(Nnc_PairKey_t), pair_key_cmp);
    for (i = 0u; i < count; i++)
    {
        if ((ka[i].in != kb[i].in) || (ka[i].out != kb[i].out))
        {
            same = 0;
            break;
        }
    }
    free(ka);
    free(kb);
    return same;
}

#if defined(NNC_USE_NEON)
// 同一用例 ref 再算一遍, 判据 atol 1e-5 + rtol 1e-5 (SPEC §8 neon vs ref)
static void neon_ref_line(FILE* rep, const char* op, const char* name, const f32_t* got,
                          const f32_t* ref, size_t n, u8_t refOk)
{
    double maxAbs = 0.0;
    size_t pass = 0u;
    u8_t ok = refOk;

    if (ok == TRUE)
    {
        ok = cmp_f32(got, ref, n, 1e-5, 1e-5, &maxAbs, &pass);
    }
    else
    {
        pass = 0u;
    }
    gNrCases++;
    if (ok == TRUE)
    {
        gNrPass++;
    }
    else
    {
        gNrFail++;
    }
    fprintf(rep, "%-16s %-34s neon-ref max_abs %-14.6g %u/%u %s\n", op, name, maxAbs,
            (u32_t)pass, (u32_t)n, (ok == TRUE) ? "PASS" : "FAIL");
    printf("%-16s %-34s neon-ref max_abs %-14.6g %u/%u %s\n", op, name, maxAbs, (u32_t)pass,
           (u32_t)n, (ok == TRUE) ? "PASS" : "FAIL");
}

// 稀疏卷积的 NEON vs ref: 特征按同判据, 输出行数与 outCoords 须逐位一致
static void neon_ref_sparse_line(FILE* rep, const char* op, const char* name, const f32_t* got,
                                 const f32_t* ref, size_t n, u8_t refOk, u8_t coordsOk)
{
    double maxAbs = 0.0;
    size_t pass = 0u;
    u8_t ok = refOk;

    if (ok == TRUE)
    {
        ok = cmp_f32(got, ref, n, 1e-5, 1e-5, &maxAbs, &pass);
    }
    if (coordsOk == FALSE)
    {
        ok = FALSE;
    }
    gNrCases++;
    if (ok == TRUE)
    {
        gNrPass++;
    }
    else
    {
        gNrFail++;
    }
    fprintf(rep, "%-16s %-34s neon-ref max_abs %-14.6g %u/%u coords %s %s\n", op, name, maxAbs,
            (u32_t)pass, (u32_t)n, (coordsOk == TRUE) ? "OK" : "DIFF",
            (ok == TRUE) ? "PASS" : "FAIL");
    printf("%-16s %-34s neon-ref max_abs %-14.6g %u/%u coords %s %s\n", op, name, maxAbs,
           (u32_t)pass, (u32_t)n, (coordsOk == TRUE) ? "OK" : "DIFF",
           (ok == TRUE) ? "PASS" : "FAIL");
}
#endif

/*____________________ function _____________________*/
static int run_pillarize(const Nnc_CaseMeta_t* m, const char* prefix, FILE* rep, const char* name)
{
    char path[2048];
    size_t inBytes;
    size_t outBytes;
    unsigned char* in;
    unsigned char* out;
    Nnc_Blob_t b;
    u32_t num = 0u;
    u32_t i;
    u32_t j;
    size_t checks = 0u;
    size_t good = 0u;
    double maxAbs = 0.0;
    int ok = 1;

    (void)m;
    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in = load_bin(path, &inBytes);
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    out = load_bin(path, &outBytes);
    if ((in == NULL) || (out == NULL) || ((inBytes % 24u) != 0u))
    {
        free(in);
        free(out);
        line_skip(rep, "pillarize", name, "case 文件缺失或点数不是 24 字节整数倍");
        return -1;
    }
    if (blob_parse(out, outBytes, &b) == 0)
    {
        free(in);
        free(out);
        line_skip(rep, "pillarize", name, "out.bin 不是 pillar blob");
        return -1;
    }
    if (nnc_pillarize(&gCtx, (const f32_t*)(const void*)in, (u32_t)(inBytes / 24u),
                      gCtx.pillar, &num) != TRUE)
    {
        ok = 0;
        line_out(rep, "pillarize", name, 0.0, 0u, 1u, 0);
        free(in);
        free(out);
        return 0;
    }
    checks++;
    if (num == b.m)
    {
        good++;
    }
    else
    {
        ok = 0;
    }
    for (i = 0u; (i < num) && (i < b.m); i++)
    {
        checks += 2u;
        if (gCtx.pillar[i].x == (s32_t)b.coord[i * 2u])
        {
            good++;
        }
        else
        {
            ok = 0;
        }
        if (gCtx.pillar[i].y == (s32_t)b.coord[i * 2u + 1u])
        {
            good++;
        }
        else
        {
            ok = 0;
        }
        checks++;
        if (gCtx.pillar[i].n == b.n[i])
        {
            good++;
        }
        else
        {
            ok = 0;
        }
        {
            u32_t cnt = (u32_t)b.n[i];

            if (cnt > NNC_MAX_PTS_PILLAR)
            {
                cnt = NNC_MAX_PTS_PILLAR;
            }
            for (j = 0u; j < cnt; j++)
            {
                const f32_t* got = &((const f32_t*)(const void*)in)[(u32_t)gCtx.pillar[i].idx[j] * 6u];
                const f32_t* ref = &b.payload[i * (b.elem / 4u) + j * 6u];
                u32_t c;

                for (c = 0u; c < 6u; c++)
                {
                    checks++;
                    if (got[c] == ref[c])
                    {
                        good++;
                    }
                    else
                    {
                        ok = 0;
                    }
                }
            }
        }
    }
    line_out(rep, "pillarize", name, maxAbs, (u32_t)good, (u32_t)checks, ok);
    free(in);
    free(out);
    return ok;
}

static int run_vfe(const Nnc_CaseMeta_t* m, const char* prefix, FILE* rep, const char* name)
{
    char path[2048];
    size_t inBytes;
    size_t outBytes;
    size_t wBytes;
    unsigned char* in;
    unsigned char* out;
    unsigned char* w;
    Nnc_Blob_t b;
    f32_t* pts;
    Nnc_Pillar_t* pillars;
    f32_t* got;
    Nnc_VfeParam_t p;
    u32_t i;
    u32_t j;
    double maxAbs = 0.0;
    size_t pass = 0u;
    size_t total;
    u8_t ok;

    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in = load_bin(path, &inBytes);
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    out = load_bin(path, &outBytes);
    snprintf(path, sizeof(path), "%s.w.bin", prefix);
    w = load_bin(path, &wBytes);
    if ((in == NULL) || (out == NULL) || (w == NULL))
    {
        free(in);
        free(out);
        free(w);
        line_skip(rep, "vfe", name, "case 文件缺失");
        return -1;
    }
    if ((blob_parse(in, inBytes, &b) == 0) || (b.elem != (NNC_MAX_PTS_PILLAR * 6u * 4u)))
    {
        free(in);
        free(out);
        free(w);
        line_skip(rep, "vfe", name, "in.bin 不是 voxel blob");
        return -1;
    }
    if (wBytes < ((size_t)(NNC_VFE_OUT * NNC_VFE_IN + NNC_VFE_OUT) * 4u))
    {
        free(in);
        free(out);
        free(w);
        line_skip(rep, "vfe", name, "w.bin 太小");
        return -1;
    }
    pts = (f32_t*)(void*)b.payload;  // 直接把 voxel 载荷当点云用
    pillars = (Nnc_Pillar_t*)aligned_alloc64(sizeof(Nnc_Pillar_t) * (b.m + 1u));
    got = (f32_t*)aligned_alloc64(sizeof(f32_t) * (size_t)(b.m + 1u) * NNC_VFE_OUT);
    if ((pillars == NULL) || (got == NULL))
    {
        free(in);
        free(out);
        free(w);
        free(pillars);
        free(got);
        line_skip(rep, "vfe", name, "内存不足");
        return -1;
    }
    for (i = 0u; i < b.m; i++)
    {
        u32_t cnt = (u32_t)b.n[i];

        if (cnt > NNC_MAX_PTS_PILLAR)
        {
            cnt = NNC_MAX_PTS_PILLAR;
        }
        pillars[i].x = (s32_t)b.coord[i * 2u];
        pillars[i].y = (s32_t)b.coord[i * 2u + 1u];
        pillars[i].n = (u16_t)cnt;
        for (j = 0u; j < NNC_MAX_PTS_PILLAR; j++)
        {
            pillars[i].idx[j] = (u16_t)(i * NNC_MAX_PTS_PILLAR + j);
        }
    }
    p.cin = NNC_VFE_IN;
    p.cout = NNC_VFE_OUT;
    p.w = (const f32_t*)(const void*)w;
    p.b = p.w + (NNC_VFE_OUT * NNC_VFE_IN);
    ok = nnc_vfe(&gCtx.ws, pts, pillars, b.m, &p, &gCtx.geo, got);
    if (ok != TRUE)
    {
        line_out(rep, "vfe", name, 0.0, 0u, 1u, 0);
        free(in);
        free(out);
        free(w);
        free(pillars);
        free(got);
        return 0;
    }
    total = (size_t)b.m * NNC_VFE_OUT;
    if (outBytes < (total * 4u))
    {
        total = outBytes / 4u;
    }
    ok = cmp_f32(got, (const f32_t*)(const void*)out, total, m->tolAbs, m->tolRel, &maxAbs, &pass);
    line_out(rep, "vfe", name, maxAbs, (u32_t)pass, (u32_t)total, ok);
#if defined(NNC_USE_NEON)
    {
        f32_t* gotRef = (f32_t*)aligned_alloc64(sizeof(f32_t) * (size_t)(b.m + 1u) * NNC_VFE_OUT);

        if (gotRef != NULL)
        {
            u8_t okRef = nnc_vfe_ref(&gCtx.ws, pts, pillars, b.m, &p, &gCtx.geo, gotRef);

            neon_ref_line(rep, "vfe", name, got, gotRef, total, okRef);
            free(gotRef);
        }
    }
#endif
    free(in);
    free(out);
    free(w);
    free(pillars);
    free(got);
    return (ok == TRUE) ? 1 : 0;
}

static int run_attention(const Nnc_CaseMeta_t* m, const char* prefix, FILE* rep, const char* name)
{
    char path[2048];
    size_t inBytes;
    size_t outBytes;
    size_t wBytes;
    unsigned char* in;
    unsigned char* out;
    unsigned char* w;
    Nnc_AttnParam_t p;
    u32_t d;
    u32_t f;
    u32_t mm;
    size_t needW;
    const f32_t* wf;
    double maxAbs = 0.0;
    size_t pass = 0u;
    size_t total;
    u8_t ok;
#if defined(NNC_USE_NEON)
    f32_t* inCopy = NULL;
#endif

    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in = load_bin(path, &inBytes);
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    out = load_bin(path, &outBytes);
    snprintf(path, sizeof(path), "%s.w.bin", prefix);
    w = load_bin(path, &wBytes);
    if ((in == NULL) || (out == NULL) || (w == NULL))
    {
        free(in);
        free(out);
        free(w);
        line_skip(rep, "attention", name, "case 文件缺失");
        return -1;
    }
    d = (u32_t)m->shapeIn[0][1];
    mm = (u32_t)m->shapeIn[0][2];
    f = (u32_t)m->ffn;
    if ((d == 0u) || (mm == 0u) || (f == 0u))
    {
        free(in);
        free(out);
        free(w);
        line_skip(rep, "attention", name, "meta 缺 shape_in/ffn");
        return -1;
    }
    needW = (size_t)(3u * d * d + 3u * d + d * d + d + 2u * d + f * d + f + d * f + d + 2u * d);
    if (wBytes < (needW * 4u))
    {
        free(in);
        free(out);
        free(w);
        line_skip(rep, "attention", name, "w.bin 太小");
        return -1;
    }
    wf = (const f32_t*)(const void*)w;
    p.d = d;
    p.f = f;
    p.lnEps = NNC_ATTN_LN_EPS;
    p.wqkv = wf;
    wf += 3u * d * d;
    p.bqkv = wf;
    wf += 3u * d;
    p.wout = wf;
    wf += d * d;
    p.bout = wf;
    wf += d;
    p.ln1W = wf;
    wf += d;
    p.ln1B = wf;
    wf += d;
    p.wff1 = wf;
    wf += f * d;
    p.bff1 = wf;
    wf += f;
    p.wff2 = wf;
    wf += d * f;
    p.bff2 = wf;
    wf += d;
    p.ln2W = wf;
    wf += d;
    p.ln2B = wf;
#if defined(NNC_USE_NEON)
    inCopy = (f32_t*)aligned_alloc64(inBytes);
    if (inCopy != NULL)
    {
        memcpy(inCopy, in, inBytes);
    }
#endif
    ok = nnc_attention(&gCtx.ws, (f32_t*)(void*)in, mm, &p);
    if (ok != TRUE)
    {
        line_out(rep, "attention", name, 0.0, 0u, 1u, 0);
#if defined(NNC_USE_NEON)
        free(inCopy);
#endif
        free(in);
        free(out);
        free(w);
        return 0;
    }
    total = ((size_t)mm * d <= (outBytes / 4u)) ? ((size_t)mm * d) : (outBytes / 4u);
    ok = cmp_f32((const f32_t*)(const void*)in, (const f32_t*)(const void*)out, total,
                 m->tolAbs, m->tolRel, &maxAbs, &pass);
    line_out(rep, "attention", name, maxAbs, (u32_t)pass, (u32_t)total, ok);
#if defined(NNC_USE_NEON)
    if (inCopy != NULL)
    {
        u8_t okRef = nnc_attention_ref(&gCtx.ws, inCopy, mm, &p);

        neon_ref_line(rep, "attention", name, (const f32_t*)(const void*)in, inCopy, total, okRef);
        free(inCopy);
    }
#endif
    free(in);
    free(out);
    free(w);
    return (ok == TRUE) ? 1 : 0;
}

static int run_scatter(const Nnc_CaseMeta_t* m, const char* prefix, FILE* rep, const char* name)
{
    char path[2048];
    size_t inBytes;
    size_t outBytes;
    unsigned char* in;
    unsigned char* out;
    Nnc_Blob_t b;
    Nnc_Pillar_t* pillars;
    Nnc_Tensor_t t;
    u32_t c;
    u32_t h;
    u32_t w;
    u32_t i;
    double maxAbs = 0.0;
    size_t pass = 0u;
    size_t total;
    u8_t ok;

    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in = load_bin(path, &inBytes);
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    out = load_bin(path, &outBytes);
    if ((in == NULL) || (out == NULL) || (blob_parse(in, inBytes, &b) == 0))
    {
        free(in);
        free(out);
        line_skip(rep, "scatter", name, "case 文件缺失或 in.bin 不是 blob");
        return -1;
    }
    c = b.elem / 4u;
    h = (u32_t)m->shapeOut[2];
    w = (u32_t)m->shapeOut[3];
    if ((c == 0u) || (h == 0u) || (w == 0u) || (outBytes < ((size_t)c * h * w * 4u)))
    {
        free(in);
        free(out);
        line_skip(rep, "scatter", name, "shape_out 与 out.bin 不符");
        return -1;
    }
    pillars = (Nnc_Pillar_t*)aligned_alloc64(sizeof(Nnc_Pillar_t) * (b.m + 1u));
    if (pillars == NULL)
    {
        free(in);
        free(out);
        line_skip(rep, "scatter", name, "内存不足");
        return -1;
    }
    for (i = 0u; i < b.m; i++)
    {
        pillars[i].x = (s32_t)b.coord[i * 2u];
        pillars[i].y = (s32_t)b.coord[i * 2u + 1u];
        pillars[i].n = b.n[i];
    }
    t.c = c;
    t.h = h;
    t.w = w;
    {
        f32_t* dst = (f32_t*)aligned_alloc64(sizeof(f32_t) * (size_t)c * h * w);

        if (dst == NULL)
        {
            free(in);
            free(out);
            free(pillars);
            line_skip(rep, "scatter", name, "内存不足");
            return -1;
        }
        t.data = dst;
        ok = nnc_scatter(&gCtx, pillars, b.m, b.payload, &t);
        total = (size_t)c * h * w;
        if (ok == TRUE)
        {
            ok = cmp_f32(dst, (const f32_t*)(const void*)out, total, m->tolAbs, m->tolRel, &maxAbs, &pass);
        }
        else
        {
            pass = 0u;
        }
        line_out(rep, "scatter", name, maxAbs, (u32_t)pass, (u32_t)total, ok);
        free(dst);
    }
    free(in);
    free(out);
    free(pillars);
    return (ok == TRUE) ? 1 : 0;
}

static int run_conv_like(const char* op, const Nnc_CaseMeta_t* m, const char* prefix,
                         FILE* rep, const char* name)
{
    char path[2048];
    size_t inBytes;
    size_t outBytes;
    size_t wBytes;
    unsigned char* in;
    unsigned char* out;
    unsigned char* w;
    Nnc_Tensor_t ti;
    Nnc_Tensor_t to;
    Nnc_ConvParam_t p;
    f32_t* got;
    u32_t cin;
    u32_t cout;
    u32_t h;
    u32_t ww;
    u32_t ho;
    u32_t wo;
    size_t nw;
    double maxAbs = 0.0;
    size_t pass = 0u;
    size_t total;
    u8_t ok;
    int ret;

    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in = load_bin(path, &inBytes);
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    out = load_bin(path, &outBytes);
    snprintf(path, sizeof(path), "%s.w.bin", prefix);
    w = load_bin(path, &wBytes);
    if ((in == NULL) || (out == NULL) || (w == NULL))
    {
        free(in);
        free(out);
        free(w);
        line_skip(rep, op, name, "case 文件缺失");
        return -1;
    }
    cin = (u32_t)m->shapeIn[0][1];
    h = (u32_t)m->shapeIn[0][2];
    ww = (u32_t)m->shapeIn[0][3];
    cout = (u32_t)m->shapeOut[1];
    ho = (u32_t)m->shapeOut[2];
    wo = (u32_t)m->shapeOut[3];
    if ((m->k <= 0) || (m->s <= 0) || (cin == 0u) || (cout == 0u))
    {
        free(in);
        free(out);
        free(w);
        line_skip(rep, op, name, "meta 缺 shape/k/s");
        return -1;
    }
    nw = ((size_t)m->k * (size_t)m->k * cin * cout) + cout;
    if (wBytes < (nw * 4u))
    {
        free(in);
        free(out);
        free(w);
        line_skip(rep, op, name, "w.bin 太小");
        return -1;
    }
    got = (f32_t*)aligned_alloc64(sizeof(f32_t) * (size_t)cout * ho * wo);
    if (got == NULL)
    {
        free(in);
        free(out);
        free(w);
        line_skip(rep, op, name, "内存不足");
        return -1;
    }
    ti.data = (f32_t*)(void*)in;
    ti.c = cin;
    ti.h = h;
    ti.w = ww;
    to.data = got;
    to.c = cout;
    to.h = ho;
    to.w = wo;
    p.cin = cin;
    p.cout = cout;
    p.k = (u32_t)m->k;
    p.s = (u32_t)m->s;
    p.prepad = (u32_t)m->prepad;
    p.pad = (u32_t)m->pad;
    p.relu = (u8_t)m->relu;
    p.w = (const f32_t*)(const void*)w;
    p.b = p.w + ((size_t)m->k * (size_t)m->k * cin * cout);
    if (strcmp(op, "conv2d") == 0)
    {
        ok = nnc_conv2d(&gCtx.ws, &ti, &to, &p);
    }
    else
    {
        ok = nnc_convtranspose2d(&gCtx.ws, &ti, &to, &p);
    }
    total = (size_t)cout * ho * wo;
    if (outBytes < (total * 4u))
    {
        total = outBytes / 4u;
    }
    if (ok == TRUE)
    {
        ok = cmp_f32(got, (const f32_t*)(const void*)out, total, m->tolAbs, m->tolRel, &maxAbs, &pass);
    }
    else
    {
        pass = 0u;
    }
    line_out(rep, op, name, maxAbs, (u32_t)pass, (u32_t)total, ok);
#if defined(NNC_USE_NEON)
    {
        f32_t* gotRef = (f32_t*)aligned_alloc64(sizeof(f32_t) * (size_t)cout * ho * wo);

        if (gotRef != NULL)
        {
            Nnc_Tensor_t toRef = to;
            u8_t okRef;

            toRef.data = gotRef;
            if (strcmp(op, "conv2d") == 0)
            {
                okRef = nnc_conv2d_ref(&gCtx.ws, &ti, &toRef, &p);
            }
            else
            {
                okRef = nnc_convtranspose2d_ref(&gCtx.ws, &ti, &toRef, &p);
            }
            neon_ref_line(rep, op, name, got, gotRef, total, okRef);
            free(gotRef);
        }
    }
#endif
    ret = (ok == TRUE) ? 1 : 0;
    free(in);
    free(out);
    free(w);
    free(got);
    return ret;
}

static int run_add(const Nnc_CaseMeta_t* m, const char* prefix, FILE* rep, const char* name)
{
    char path[2048];
    size_t inBytes;
    size_t outBytes;
    unsigned char* in;
    unsigned char* out;
    Nnc_Tensor_t ta;
    Nnc_Tensor_t tb;
    Nnc_Tensor_t to;
    f32_t* got;
    u32_t c;
    u32_t h;
    u32_t w;
    size_t plane;
    double maxAbs = 0.0;
    size_t pass = 0u;
    size_t total;
    u8_t ok;

    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in = load_bin(path, &inBytes);
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    out = load_bin(path, &outBytes);
    if ((in == NULL) || (out == NULL) || (m->nIn < 2u))
    {
        free(in);
        free(out);
        line_skip(rep, "add", name, "case 文件缺失或 meta 缺第二个 shape_in");
        return -1;
    }
    c = (u32_t)m->shapeIn[0][1];
    h = (u32_t)m->shapeIn[0][2];
    w = (u32_t)m->shapeIn[0][3];
    plane = (size_t)c * h * w;
    if ((plane == 0u) || (inBytes < (plane * 8u)))
    {
        free(in);
        free(out);
        line_skip(rep, "add", name, "in.bin 太小");
        return -1;
    }
    got = (f32_t*)aligned_alloc64(sizeof(f32_t) * plane);
    if (got == NULL)
    {
        free(in);
        free(out);
        line_skip(rep, "add", name, "内存不足");
        return -1;
    }
    ta.data = (f32_t*)(void*)in;
    ta.c = c;
    ta.h = h;
    ta.w = w;
    tb.data = ta.data + plane;
    tb.c = c;
    tb.h = h;
    tb.w = w;
    to.data = got;
    to.c = c;
    to.h = h;
    to.w = w;
    ok = nnc_add(&gCtx, &ta, &tb, &to);
    total = (outBytes / 4u < plane) ? (outBytes / 4u) : plane;
    if (ok == TRUE)
    {
        ok = cmp_f32(got, (const f32_t*)(const void*)out, total, m->tolAbs, m->tolRel, &maxAbs, &pass);
    }
    else
    {
        pass = 0u;
    }
    line_out(rep, "add", name, maxAbs, (u32_t)pass, (u32_t)total, ok);
    free(in);
    free(out);
    free(got);
    return (ok == TRUE) ? 1 : 0;
}

static int run_concat(const Nnc_CaseMeta_t* m, const char* prefix, FILE* rep, const char* name)
{
    char path[2048];
    size_t inBytes;
    size_t outBytes;
    unsigned char* in;
    unsigned char* out;
    Nnc_Tensor_t ts[8];
    Nnc_Tensor_t to;
    const Nnc_Tensor_t* list[8];
    f32_t* got;
    u32_t h;
    u32_t w;
    u32_t i;
    size_t off = 0u;
    size_t totalC = 0u;
    double maxAbs = 0.0;
    size_t pass = 0u;
    size_t total;
    u8_t ok;

    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in = load_bin(path, &inBytes);
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    out = load_bin(path, &outBytes);
    if ((in == NULL) || (out == NULL) || (m->nIn == 0u) || (m->nIn > 8u))
    {
        free(in);
        free(out);
        line_skip(rep, "concat", name, "case 文件缺失或 shape_in 组数非法");
        return -1;
    }
    h = (u32_t)m->shapeIn[0][2];
    w = (u32_t)m->shapeIn[0][3];
    for (i = 0u; i < m->nIn; i++)
    {
        ts[i].c = (u32_t)m->shapeIn[i][1];
        ts[i].h = h;
        ts[i].w = w;
        ts[i].data = ((f32_t*)(void*)in) + off;
        off += (size_t)ts[i].c * h * w;
        totalC += ts[i].c;
        list[i] = &ts[i];
    }
    if (inBytes < (off * 4u))
    {
        free(in);
        free(out);
        line_skip(rep, "concat", name, "in.bin 太小");
        return -1;
    }
    got = (f32_t*)aligned_alloc64(sizeof(f32_t) * (size_t)totalC * h * w);
    if (got == NULL)
    {
        free(in);
        free(out);
        line_skip(rep, "concat", name, "内存不足");
        return -1;
    }
    to.data = got;
    to.c = (u32_t)totalC;
    to.h = h;
    to.w = w;
    ok = nnc_concat(&gCtx, list, m->nIn, &to);
    total = (size_t)totalC * h * w;
    if (outBytes < (total * 4u))
    {
        total = outBytes / 4u;
    }
    if (ok == TRUE)
    {
        ok = cmp_f32(got, (const f32_t*)(const void*)out, total, m->tolAbs, m->tolRel, &maxAbs, &pass);
    }
    else
    {
        pass = 0u;
    }
    line_out(rep, "concat", name, maxAbs, (u32_t)pass, (u32_t)total, ok);
    free(in);
    free(out);
    free(got);
    return (ok == TRUE) ? 1 : 0;
}

static int run_decode(const Nnc_CaseMeta_t* m, const char* prefix, FILE* rep, const char* name)
{
    char path[2048];
    size_t inBytes;
    size_t outBytes;
    unsigned char* in;
    unsigned char* out;
    Nnc_Tensor_t ti;
    Nnc_DecodeParam_t p;
    Nnc_Det_t* got;
    u32_t num = 0u;
    u32_t refNum = 0u;
    u32_t i;
    double maxAbs = 0.0;
    size_t pass = 0u;
    size_t total = 0u;
    u8_t ok;
    int ret;

    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in = load_bin(path, &inBytes);
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    out = load_bin(path, &outBytes);
    if ((in == NULL) || (out == NULL) || (outBytes < 4u))
    {
        free(in);
        free(out);
        line_skip(rep, "decode_nms", name, "case 文件缺失");
        return -1;
    }
    p.hm = (u32_t)m->hm;
    p.h = (u32_t)m->shapeIn[0][2];
    p.w = (u32_t)m->shapeIn[0][3];
    p.scoreThres = (f32_t)m->scoreThres;
    p.xStep = (f32_t)m->xStep;
    p.yStep = (f32_t)m->yStep;
    p.xMin = (f32_t)m->xMin;
    p.yMin = (f32_t)m->yMin;
    p.limMinX = (f32_t)m->limMinX;
    p.limMinY = (f32_t)m->limMinY;
    p.limMaxX = (f32_t)m->limMaxX;
    p.limMaxY = (f32_t)m->limMaxY;
    p.nmsThres = (f32_t)m->nmsThres;
    p.nmsWx = (f32_t)m->nmsWx;
    p.nmsWy = (f32_t)m->nmsWy;
    p.postMax = (u32_t)m->postMax;
    if ((p.h == 0u) || (p.w == 0u))
    {
        free(in);
        free(out);
        line_skip(rep, "decode_nms", name, "meta 缺 shape_in");
        return -1;
    }
    if (inBytes < ((size_t)(p.hm + 4u) * p.h * p.w * 4u))
    {
        free(in);
        free(out);
        line_skip(rep, "decode_nms", name, "in.bin 太小");
        return -1;
    }
    ti.data = (f32_t*)(void*)in;
    ti.c = p.hm + 4u;
    ti.h = p.h;
    ti.w = p.w;
    got = (Nnc_Det_t*)aligned_alloc64(sizeof(Nnc_Det_t) * NNC_MAX_DETS);
    if (got == NULL)
    {
        free(in);
        free(out);
        line_skip(rep, "decode_nms", name, "内存不足");
        return -1;
    }
    ok = nnc_decode_nms(&gCtx, &ti, &p, got, &num);
    if (ok != TRUE)
    {
        line_out(rep, "decode_nms", name, 0.0, 0u, 1u, 0);
        free(in);
        free(out);
        free(got);
        return 0;
    }
    memcpy(&refNum, out, 4u);
    total++;
    if (num == refNum)
    {
        pass++;
    }
    else
    {
        ok = FALSE;
    }
    {
        const f32_t* refs = (const f32_t*)(const void*)(out + 4u);
        u32_t cnt = refNum;

        if ((size_t)(4u + (cnt * 5u * 4u)) > outBytes)
        {
            cnt = (u32_t)((outBytes - 4u) / 20u);
        }
        if (num < cnt)
        {
            cnt = num;
        }
        for (i = 0u; i < cnt; i++)
        {
            size_t j;

            for (j = 0u; j < 5u; j++)
            {
                double r = (double)refs[i * 5u + j];
                double g = (double)got[i].x;
                double d;
                double lim;

                if (j == 1u)
                {
                    g = (double)got[i].y;
                }
                else if (j == 2u)
                {
                    g = (double)got[i].vx;
                }
                else if (j == 3u)
                {
                    g = (double)got[i].vy;
                }
                else if (j == 4u)
                {
                    g = (double)got[i].score;
                }
                d = fabs(g - r);
                lim = m->tolAbs + (m->tolRel * fabs(r));
                if (d > maxAbs)
                {
                    maxAbs = d;
                }
                total++;
                if (d <= lim)
                {
                    pass++;
                }
                else
                {
                    ok = FALSE;
                }
            }
        }
    }
    line_out(rep, "decode_nms", name, maxAbs, (u32_t)pass, (u32_t)total, ok);
    ret = (ok == TRUE) ? 1 : 0;
    free(in);
    free(out);
    free(got);
    return ret;
}

static int run_sparse_build(const Nnc_CaseMeta_t* m, const char* prefix, FILE* rep,
                            const char* name)
{
    char path[2048];
    size_t inBytes = 0u;
    size_t ocBytes = 0u;
    size_t npBytes = 0u;
    size_t prBytes = 0u;
    size_t poBytes = 0u;
    unsigned char* in = NULL;
    unsigned char* oc = NULL;
    unsigned char* np = NULL;
    unsigned char* pr = NULL;
    unsigned char* po = NULL;
    u16_t* coords = NULL;
    u16_t* outCoords = NULL;
    u32_t* numPerLoc = NULL;
    u32_t* pairs = NULL;
    u32_t* pairOff = NULL;
    Nnc_SparseBuildParam_t p;
    Nnc_SparseRule_t rule;
    u32_t nIn = (u32_t)m->shapeIn[0][2];
    u32_t nOutRef;
    u32_t cap;
    u32_t nOut = 0u;
    u32_t kv;
    u32_t i;
    size_t checks = 0u;
    size_t good = 0u;
    int ok = 1;
    u8_t ret;

    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in = load_bin(path, &inBytes);
    snprintf(path, sizeof(path), "%s.out_coords.bin", prefix);
    oc = load_bin(path, &ocBytes);
    snprintf(path, sizeof(path), "%s.num_per_loc.bin", prefix);
    np = load_bin(path, &npBytes);
    snprintf(path, sizeof(path), "%s.pairs.bin", prefix);
    pr = load_bin(path, &prBytes);
    snprintf(path, sizeof(path), "%s.pair_off.bin", prefix);
    po = load_bin(path, &poBytes);
    if (((nIn != 0u) && ((in == NULL) || (inBytes < ((size_t)nIn * 8u)))) ||
        (np == NULL) || (npBytes < (9u * 4u)) || (po == NULL) || (poBytes < (10u * 4u)) ||
        ((ocBytes % 4u) != 0u) || ((prBytes % 8u) != 0u))
    {
        free(in);
        free(oc);
        free(np);
        free(pr);
        free(po);
        line_skip(rep, "sparse_build", name, "case 文件缺失或尺寸不符");
        return -1;
    }
    nOutRef = (u32_t)(ocBytes / 4u);
    cap = (nIn * 9u) + 16u;
    coords = (u16_t*)aligned_alloc64(sizeof(u16_t) * 2u * (size_t)(nIn + 1u));
    outCoords = (u16_t*)aligned_alloc64(sizeof(u16_t) * 2u * (size_t)cap);
    numPerLoc = (u32_t*)aligned_alloc64(sizeof(u32_t) * 9u);
    pairs = (u32_t*)aligned_alloc64(sizeof(u32_t) * 2u * (size_t)cap);
    pairOff = (u32_t*)aligned_alloc64(sizeof(u32_t) * 10u);
    if ((coords == NULL) || (outCoords == NULL) || (numPerLoc == NULL) || (pairs == NULL) ||
        (pairOff == NULL))
    {
        free(in);
        free(oc);
        free(np);
        free(pr);
        free(po);
        free(coords);
        free(outCoords);
        free(numPerLoc);
        free(pairs);
        free(pairOff);
        line_skip(rep, "sparse_build", name, "内存不足");
        return -1;
    }
    for (i = 0u; i < nIn; i++)
    {
        const f32_t* src = (const f32_t*)(const void*)in;

        coords[i * 2u] = (u16_t)(s32_t)src[i * 2u];
        coords[i * 2u + 1u] = (u16_t)(s32_t)src[i * 2u + 1u];
    }
    p.h = (u32_t)m->gridH;
    p.w = (u32_t)m->gridW;
    p.k = (m->k > 0) ? (u32_t)m->k : 3u;
    p.s = (u32_t)m->stride;
    p.pad = (u32_t)m->pad;
    p.subm = (m->subm != 0) ? (u8_t)TRUE : (u8_t)FALSE;
    rule.outCoords = outCoords;
    rule.outCap = cap;
    rule.numPerLoc = numPerLoc;
    rule.pair = pairs;
    rule.pairCap = cap;
    rule.pairOff = pairOff;
    rule.numOut = 0u;
    ret = nnc_sparse_build(&gCtx, (nIn != 0u) ? coords : NULL, nIn, &p, &rule);
    if (ret != TRUE)
    {
        line_out(rep, "sparse_build", name, 0.0, 0u, 1u, 0);
        free(in);
        free(oc);
        free(np);
        free(pr);
        free(po);
        free(coords);
        free(outCoords);
        free(numPerLoc);
        free(pairs);
        free(pairOff);
        return 0;
    }
    nOut = rule.numOut;
    checks++;
    if (nOut == nOutRef)
    {
        good++;
    }
    else
    {
        ok = 0;
    }
    {
        u32_t cnt = min_u32(nOut, nOutRef);
        const u16_t* ocp = (const u16_t*)(const void*)oc;

        for (i = 0u; i < (cnt * 2u); i++)
        {
            checks++;
            if (outCoords[i] == ocp[i])
            {
                good++;
            }
            else
            {
                ok = 0;
            }
        }
        if (nOut != nOutRef)
        {
            u32_t diff = (nOut > nOutRef) ? (nOut - nOutRef) : (nOutRef - nOut);

            checks += (size_t)diff * 2u;   // 多出或缺失的坐标全部记失败
        }
    }
    for (kv = 0u; kv < 9u; kv++)
    {
        checks++;
        if (numPerLoc[kv] == ((const u32_t*)(const void*)np)[kv])
        {
            good++;
        }
        else
        {
            ok = 0;
        }
    }
    for (kv = 0u; kv < 10u; kv++)
    {
        checks++;
        if (pairOff[kv] == ((const u32_t*)(const void*)po)[kv])
        {
            good++;
        }
        else
        {
            ok = 0;
        }
    }
    {
        const u32_t* gp = (const u32_t*)(const void*)pr;
        const u32_t* go = (const u32_t*)(const void*)po;
        u32_t totalPairs = (u32_t)(prBytes / 8u);

        for (kv = 0u; kv < 9u; kv++)
        {
            u32_t g0 = go[kv];
            u32_t g1 = go[kv + 1u];
            u32_t m0 = pairOff[kv];
            u32_t m1 = pairOff[kv + 1u];
            u32_t gcnt;

            if ((g1 < g0) || (g1 > totalPairs))
            {
                g1 = g0;
            }
            gcnt = g1 - g0;
            checks += gcnt;
            if (((m1 - m0) == gcnt) && (pairs_same(&pairs[m0 * 2u], &gp[g0 * 2u], gcnt) != 0))
            {
                good += gcnt;
            }
            else
            {
                ok = 0;
            }
        }
    }
    line_out(rep, "sparse_build", name, 0.0, (u32_t)good, (u32_t)checks, ok);
    free(in);
    free(oc);
    free(np);
    free(pr);
    free(po);
    free(coords);
    free(outCoords);
    free(numPerLoc);
    free(pairs);
    free(pairOff);
    return (ok != 0) ? 1 : 0;
}

static int run_sparse_conv(const char* op, const Nnc_CaseMeta_t* m, const char* prefix,
                           FILE* rep, const char* name)
{
    char path[2048];
    size_t inBytes = 0u;
    size_t cdBytes = 0u;
    size_t outBytes = 0u;
    size_t ocBytes = 0u;
    size_t wBytes = 0u;
    unsigned char* in = NULL;
    unsigned char* cd = NULL;
    unsigned char* out = NULL;
    unsigned char* oc = NULL;
    unsigned char* w = NULL;
    f32_t* got = NULL;
    u16_t* gotCoords = NULL;
    Nnc_SparseConvParam_t p;
    u32_t cin = (u32_t)m->shapeIn[0][1];
    u32_t nIn = (u32_t)m->shapeIn[0][2];
    u32_t cout = (u32_t)m->shapeOut[1];
    u32_t nOutRef = (u32_t)m->shapeOut[2];
    u32_t cap;
    u32_t nOut = 0u;
    u32_t cnt;
    u32_t i;
    size_t checks = 0u;
    size_t good = 0u;
    size_t totalF;
    size_t passF = 0u;
    double maxAbs = 0.0;
    int ok = 1;
    u8_t ret;

    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in = load_bin(path, &inBytes);
    snprintf(path, sizeof(path), "%s.coords.bin", prefix);
    cd = load_bin(path, &cdBytes);
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    out = load_bin(path, &outBytes);
    snprintf(path, sizeof(path), "%s.out_coords.bin", prefix);
    oc = load_bin(path, &ocBytes);
    snprintf(path, sizeof(path), "%s.w.bin", prefix);
    w = load_bin(path, &wBytes);
    if ((cin == 0u) || (cout == 0u) || (cd == NULL) ||
        (cdBytes < ((size_t)nIn * 4u)) || (out == NULL) ||
        (outBytes < ((size_t)nOutRef * cout * 4u)) || (oc == NULL) ||
        (ocBytes < ((size_t)nOutRef * 4u)) || (w == NULL) ||
        (wBytes < ((((size_t)9u * cin * cout) + cout) * 4u)) ||
        ((nIn != 0u) && ((in == NULL) || (inBytes < ((size_t)nIn * cin * 4u)))))
    {
        free(in);
        free(cd);
        free(out);
        free(oc);
        free(w);
        line_skip(rep, op, name, "case 文件缺失或尺寸不符");
        return -1;
    }
    cap = (nIn * 9u) + 16u;
    got = (f32_t*)aligned_alloc64(sizeof(f32_t) * (size_t)cap * cout);
    gotCoords = (u16_t*)aligned_alloc64(sizeof(u16_t) * 2u * (size_t)cap);
    if ((got == NULL) || (gotCoords == NULL))
    {
        free(in);
        free(cd);
        free(out);
        free(oc);
        free(w);
        free(got);
        free(gotCoords);
        line_skip(rep, op, name, "内存不足");
        return -1;
    }
    p.cin = cin;
    p.cout = cout;
    p.h = (u32_t)m->gridH;
    p.w = (u32_t)m->gridW;
    p.k = (m->k > 0) ? (u32_t)m->k : 3u;
    p.s = (u32_t)m->stride;
    p.pad = (u32_t)m->pad;
    p.relu = (u8_t)m->relu;
    p.subm = (m->subm != 0) ? (u8_t)TRUE : (u8_t)FALSE;
    p.wgt = (const f32_t*)(const void*)w;
    p.bias = p.wgt + ((size_t)9u * cin * cout);
    if (m->subm != 0)
    {
        ret = nnc_sparse_subm(&gCtx, (const f32_t*)(const void*)in,
                              (const u16_t*)(const void*)cd, nIn, &p, got, gotCoords, cap,
                              &nOut);
    }
    else
    {
        ret = nnc_sparse_strided(&gCtx, (const f32_t*)(const void*)in,
                                 (const u16_t*)(const void*)cd, nIn, &p, got, gotCoords, cap,
                                 &nOut);
    }
    if (ret != TRUE)
    {
        line_out(rep, op, name, 0.0, 0u, 1u, 0);
        free(in);
        free(cd);
        free(out);
        free(oc);
        free(w);
        free(got);
        free(gotCoords);
        return 0;
    }
    checks++;
    if (nOut == nOutRef)
    {
        good++;
    }
    else
    {
        ok = 0;
    }
    cnt = min_u32(nOut, nOutRef);
    for (i = 0u; i < (cnt * 2u); i++)
    {
        checks++;
        if (gotCoords[i] == ((const u16_t*)(const void*)oc)[i])
        {
            good++;
        }
        else
        {
            ok = 0;
        }
    }
    if (nOut != nOutRef)
    {
        u32_t diff = (nOut > nOutRef) ? (nOut - nOutRef) : (nOutRef - nOut);

        checks += (size_t)diff * 2u;
    }
    totalF = (size_t)cnt * cout;
    if (totalF != 0u)
    {
        u8_t fOk = cmp_f32(got, (const f32_t*)(const void*)out, totalF, m->tolAbs, m->tolRel,
                           &maxAbs, &passF);

        checks += totalF;
        good += passF;
        if (fOk != TRUE)
        {
            ok = 0;
        }
    }
    if (nOut < nOutRef)
    {
        checks += (size_t)(nOutRef - nOut) * cout;
    }
    line_out(rep, op, name, maxAbs, (u32_t)good, (u32_t)checks, ok);
#if defined(NNC_USE_NEON)
    {
        f32_t* gotRef = (f32_t*)aligned_alloc64(sizeof(f32_t) * (size_t)cap * cout);
        u16_t* coordsRef = (u16_t*)aligned_alloc64(sizeof(u16_t) * 2u * (size_t)cap);

        if ((gotRef != NULL) && (coordsRef != NULL))
        {
            u32_t nOutRef2 = 0u;
            u8_t okRef = nnc_sparse_conv_ref(&gCtx, (const f32_t*)(const void*)in,
                                             (const u16_t*)(const void*)cd, nIn, &p, gotRef,
                                             coordsRef, cap, &nOutRef2);
            size_t nCmp = (size_t)min_u32(nOut, nOutRef2) * cout;
            u8_t coordsOk = ((okRef == TRUE) && (nOut == nOutRef2) &&
                             (memcmp(gotCoords, coordsRef,
                                     sizeof(u16_t) * 2u * (size_t)nOut) == 0))
                                ? TRUE
                                : FALSE;

            neon_ref_sparse_line(rep, op, name, got, gotRef, nCmp, okRef, coordsOk);
        }
        free(gotRef);
        free(coordsRef);
    }
#endif
    free(in);
    free(cd);
    free(out);
    free(oc);
    free(w);
    free(got);
    free(gotCoords);
    return (ok != 0) ? 1 : 0;
}

static int run_sparse_to_dense(const Nnc_CaseMeta_t* m, const char* prefix, FILE* rep,
                               const char* name)
{
    char path[2048];
    size_t inBytes = 0u;
    size_t cdBytes = 0u;
    size_t outBytes = 0u;
    unsigned char* in = NULL;
    unsigned char* cd = NULL;
    unsigned char* out = NULL;
    Nnc_Tensor_t t;
    f32_t* got = NULL;
    f32_t* gather = NULL;
    u32_t c = (u32_t)m->shapeIn[0][1];
    u32_t n = (u32_t)m->shapeIn[0][2];
    u32_t h = (u32_t)m->gridH;
    u32_t w = (u32_t)m->gridW;
    int dense;
    size_t total;
    size_t checks;
    size_t pass = 0u;
    double maxAbs = 0.0;
    int ok = 1;
    u8_t ret;

    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in = load_bin(path, &inBytes);
    snprintf(path, sizeof(path), "%s.coords.bin", prefix);
    cd = load_bin(path, &cdBytes);
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    out = load_bin(path, &outBytes);
    dense = (strcmp(m->outMode, "dense") == 0);
    total = dense ? ((size_t)c * h * w) : ((size_t)n * c);
    if ((c == 0u) || (h == 0u) || (w == 0u) || (in == NULL) ||
        (inBytes < ((size_t)n * c * 4u)) || (cd == NULL) || (cdBytes < ((size_t)n * 4u)) ||
        (out == NULL) || (outBytes < (total * 4u)))
    {
        free(in);
        free(cd);
        free(out);
        line_skip(rep, "sparse_to_dense", name, "case 文件缺失或尺寸不符");
        return -1;
    }
    got = (f32_t*)aligned_alloc64(sizeof(f32_t) * (size_t)c * h * w);
    if (got == NULL)
    {
        free(in);
        free(cd);
        free(out);
        line_skip(rep, "sparse_to_dense", name, "内存不足");
        return -1;
    }
    t.data = got;
    t.c = c;
    t.h = h;
    t.w = w;
    ret = nnc_sparse_to_dense(&gCtx, (const f32_t*)(const void*)in,
                              (const u16_t*)(const void*)cd, n, &t);
    if (ret != TRUE)
    {
        line_out(rep, "sparse_to_dense", name, 0.0, 0u, 1u, 0);
        free(in);
        free(cd);
        free(out);
        free(got);
        return 0;
    }
    if (dense != 0)
    {
        ok = (cmp_f32(got, (const f32_t*)(const void*)out, total, m->tolAbs, m->tolRel,
                      &maxAbs, &pass) == TRUE) ? 1 : 0;
    }
    else
    {
        const u16_t* cp = (const u16_t*)(const void*)cd;
        u32_t i;
        u32_t k;

        gather = (f32_t*)aligned_alloc64(sizeof(f32_t) * (size_t)(n * c + 1u));
        if (gather == NULL)
        {
            line_skip(rep, "sparse_to_dense", name, "内存不足");
            free(in);
            free(cd);
            free(out);
            free(got);
            return -1;
        }
        for (i = 0u; i < n; i++)
        {
            u32_t x = (u32_t)cp[i * 2u];
            u32_t y = (u32_t)cp[i * 2u + 1u];

            for (k = 0u; k < c; k++)
            {
                f32_t v = 0.f;

                if ((x < w) && (y < h))
                {
                    v = got[(k * h + y) * w + x];
                }
                gather[i * c + k] = v;
            }
        }
        ok = (cmp_f32(gather, (const f32_t*)(const void*)out, total, m->tolAbs, m->tolRel,
                      &maxAbs, &pass) == TRUE) ? 1 : 0;
    }
    checks = total;
    line_out(rep, "sparse_to_dense", name, maxAbs, (u32_t)pass, (u32_t)checks, ok);
#if defined(NNC_USE_NEON)
    {
        f32_t* gotRef = (f32_t*)aligned_alloc64(sizeof(f32_t) * (size_t)c * h * w);

        if (gotRef != NULL)
        {
            Nnc_Tensor_t tr = t;
            u8_t okRef;

            tr.data = gotRef;
            okRef = nnc_sparse_to_dense_ref(&gCtx, (const f32_t*)(const void*)in,
                                            (const u16_t*)(const void*)cd, n, &tr);

            neon_ref_line(rep, "sparse_to_dense", name, got, gotRef, (size_t)c * h * w, okRef);
            free(gotRef);
        }
    }
#endif
    free(in);
    free(cd);
    free(out);
    free(got);
    free(gather);
    return ok;
}

static int run_sparse_from_dense(const Nnc_CaseMeta_t* m, const char* prefix, FILE* rep,
                                 const char* name)
{
    char path[2048];
    size_t inBytes = 0u;
    size_t cdBytes = 0u;
    size_t outBytes = 0u;
    unsigned char* in = NULL;
    unsigned char* cd = NULL;
    unsigned char* out = NULL;
    Nnc_Tensor_t ti;
    f32_t* got = NULL;
    u32_t c = (u32_t)m->shapeIn[0][1];
    u32_t h = (u32_t)m->shapeIn[0][2];
    u32_t w = (u32_t)m->shapeIn[0][3];
    u32_t n = (u32_t)m->shapeOut[2];
    size_t total = (size_t)n * c;
    size_t pass = 0u;
    double maxAbs = 0.0;
    u8_t ret;
    int ok;

    snprintf(path, sizeof(path), "%s.in.bin", prefix);
    in = load_bin(path, &inBytes);
    snprintf(path, sizeof(path), "%s.coords.bin", prefix);
    cd = load_bin(path, &cdBytes);
    snprintf(path, sizeof(path), "%s.out.bin", prefix);
    out = load_bin(path, &outBytes);
    if ((c == 0u) || (h == 0u) || (w == 0u) || (in == NULL) ||
        (inBytes < ((size_t)c * h * w * 4u)) || (cd == NULL) ||
        (cdBytes < ((size_t)n * 4u)) || (out == NULL) || (outBytes < (total * 4u)))
    {
        free(in);
        free(cd);
        free(out);
        line_skip(rep, "sparse_from_dense", name, "case 文件缺失或尺寸不符");
        return -1;
    }
    got = (f32_t*)aligned_alloc64(sizeof(f32_t) * (total + 1u));
    if (got == NULL)
    {
        free(in);
        free(cd);
        free(out);
        line_skip(rep, "sparse_from_dense", name, "内存不足");
        return -1;
    }
    ti.data = (f32_t*)(void*)in;
    ti.c = c;
    ti.h = h;
    ti.w = w;
    ret = nnc_sparse_from_dense(&gCtx, &ti, (const u16_t*)(const void*)cd, n, got);
    if (ret != TRUE)
    {
        line_out(rep, "sparse_from_dense", name, 0.0, 0u, 1u, 0);
        free(in);
        free(cd);
        free(out);
        free(got);
        return 0;
    }
    ok = (cmp_f32(got, (const f32_t*)(const void*)out, total, m->tolAbs, m->tolRel,
                  &maxAbs, &pass) == TRUE) ? 1 : 0;
    line_out(rep, "sparse_from_dense", name, maxAbs, (u32_t)pass, (u32_t)total, ok);
#if defined(NNC_USE_NEON)
    {
        f32_t* gotRef = (f32_t*)aligned_alloc64(sizeof(f32_t) * (total + 1u));

        if (gotRef != NULL)
        {
            u8_t okRef = nnc_sparse_from_dense_ref(&gCtx, &ti, (const u16_t*)(const void*)cd, n,
                                                   gotRef);

            neon_ref_line(rep, "sparse_from_dense", name, got, gotRef, total, okRef);
            free(gotRef);
        }
    }
#endif
    free(in);
    free(cd);
    free(out);
    free(got);
    return ok;
}

static int run_case(const char* op, const char* prefix, FILE* rep, const char* name)
{
    Nnc_CaseMeta_t m;
    char path[2048];
    int rc;

    meta_defaults(&m);
    snprintf(path, sizeof(path), "%s.meta", prefix);
    if (meta_load(path, &m) == 0)
    {
        line_skip(rep, op, name, "meta 打不开");
        return -1;
    }
    if (m.op[0] == '\0')
    {
        snprintf(m.op, sizeof(m.op), "%s", op);
    }
    if (strcmp(op, "pillarize") == 0)
    {
        rc = run_pillarize(&m, prefix, rep, name);
    }
    else if (strcmp(op, "vfe") == 0)
    {
        rc = run_vfe(&m, prefix, rep, name);
    }
    else if (strcmp(op, "attention") == 0)
    {
        rc = run_attention(&m, prefix, rep, name);
    }
    else if (strcmp(op, "scatter") == 0)
    {
        rc = run_scatter(&m, prefix, rep, name);
    }
    else if ((strcmp(op, "conv2d") == 0) || (strcmp(op, "convtranspose2d") == 0))
    {
        rc = run_conv_like(op, &m, prefix, rep, name);
    }
    else if (strcmp(op, "add") == 0)
    {
        rc = run_add(&m, prefix, rep, name);
    }
    else if (strcmp(op, "concat") == 0)
    {
        rc = run_concat(&m, prefix, rep, name);
    }
    else if (strcmp(op, "decode_nms") == 0)
    {
        rc = run_decode(&m, prefix, rep, name);
    }
    else if (strcmp(op, "sparse_build") == 0)
    {
        rc = run_sparse_build(&m, prefix, rep, name);
    }
    else if ((strcmp(op, "sparse_subm") == 0) || (strcmp(op, "sparse_strided") == 0) ||
             (strcmp(op, "sparse_chain") == 0))
    {
        rc = run_sparse_conv(op, &m, prefix, rep, name);
    }
    else if (strcmp(op, "sparse_to_dense") == 0)
    {
        rc = run_sparse_to_dense(&m, prefix, rep, name);
    }
    else if (strcmp(op, "sparse_from_dense") == 0)
    {
        rc = run_sparse_from_dense(&m, prefix, rep, name);
    }
    else
    {
        line_skip(rep, op, name, "本轮不支持该算子");
        rc = -1;
    }
    return rc;
}

int main(int argc, char** argv)
{
    const char* reportPath = (argc > 1) ? argv[1] : "verify/report_x86_64.txt";
    const char* casesPath = (argc > 2) ? argv[2] : "verify/cases.txt";
    FILE* cases;
    FILE* rep;
    char line[1024];

    nnc_init_std(&gCtx);
    rep = fopen(reportPath, "w");
    if (rep == NULL)
    {
        printf("[nnc_test] 报告打不开: %s\n", reportPath);
        return 1;
    }
    fprintf(rep, "# nn_com 对拍报告\n");
    fprintf(rep, "# 判定: fp32 |d| <= tol_abs + tol_rel*|ref|, 整数逐位; 容差见 SPEC §8\n");
    printf("[nnc_test] 用例表 %s, 报告 %s\n", casesPath, reportPath);

    cases = fopen(casesPath, "r");
    if (cases == NULL)
    {
        fprintf(rep, "# cases.txt 不存在, 未执行任何用例 (golden 未到位)\n");
        printf("[nnc_test] cases.txt 不存在 (%s), 未执行任何用例; golden 到位后再跑\n", casesPath);
        fclose(rep);
        return 0;
    }
    while (fgets(line, sizeof(line), cases) != NULL)
    {
        char op[32];
        char field[768];
        char prefix[1024];
        char name[128];
        const char* base;
        int rc;

        if ((line[0] == '#') || (line[0] == '\n') || (line[0] == '\r'))
        {
            continue;
        }
        if (sscanf(line, "%31s %767s", op, field) != 2)
        {
            continue;
        }
        if (resolve_prefix(field, prefix, sizeof(prefix)) == 0)
        {
            gSkip++;
            line_skip(rep, op, field, "用例前缀解析失败");
            continue;
        }
        base = strrchr(prefix, '/');
        base = (base == NULL) ? prefix : (base + 1);
        snprintf(name, sizeof(name), "%.120s", base);
        gCases++;
        rc = run_case(op, prefix, rep, name);
        if (rc > 0)
        {
            gPass++;
        }
        else if (rc == 0)
        {
            gFail++;
        }
        else
        {
            gSkip++;
        }
    }
    fclose(cases);
    fprintf(rep, "# 汇总: 用例 %u, PASS %u, FAIL %u, SKIP %u\n", gCases, gPass, gFail, gSkip);
    printf("[nnc_test] 汇总: 用例 %u, PASS %u, FAIL %u, SKIP %u\n", gCases, gPass, gFail, gSkip);
#if defined(NNC_USE_NEON)
    fprintf(rep, "# neon vs ref (atol 1e-5 + rtol 1e-5): 用例 %u, PASS %u, FAIL %u\n",
            gNrCases, gNrPass, gNrFail);
    printf("[nnc_test] neon vs ref: 用例 %u, PASS %u, FAIL %u\n", gNrCases, gNrPass, gNrFail);
#endif
    fclose(rep);
#if defined(NNC_USE_NEON)
    return ((gFail == 0u) && (gNrFail == 0u)) ? 0 : 1;
#else
    return (gFail == 0u) ? 0 : 1;
#endif
}
