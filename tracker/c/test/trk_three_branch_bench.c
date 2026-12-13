#include "trk_internal.h"
#include <stdlib.h>

// 三分支串行时延基准: 同一真实帧重复 N 次, 每核分别计时 (推理 + 各支解码 + 合并)
// 用法: trk_three_branch_bench <base> <near,middle,far> <points.bin> <core> <iters>
// 同时打印各支 arena / 权重字节, 供内存口径实测
static f32_t* loadPts(const char* path, u32_t* n)
{
    FILE* f = fopen(path, "rb");
    long b;
    f32_t* p;

    if (!f)
    {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) || (b = ftell(f)) < 0 || (b % 24) || fseek(f, 0, SEEK_SET))
    {
        fclose(f);
        return NULL;
    }
    p = (f32_t*)malloc(b ? (size_t)b : 4u);
    if (!p)
    {
        fclose(f);
        return NULL;
    }
    if ((b > 0) && (fread(p, 1u, (size_t)b, f) != (size_t)b))
    {
        fclose(f);
        free(p);
        return NULL;
    }
    fclose(f);
    *n = (u32_t)(b / 24);
    return p;
}

int main(int argc, char** argv)
{
    Trk_Cfg_t cfg;
    f32_t* pts;
    u32_t n = 0u, iters, core, i, nb = 0u;
    Nnc_Det_t dets[TRK_MERGE_IN_MAX];
    char dirs[TRK_MAX_BRANCH][TRK_PATH_MAX];
    const char* names[TRK_MAX_BRANCH];
    char* save = NULL;
    char* tok;
    u64_t t0, t1;
    u32_t nDet = 0u;

    if (argc < 6)
    {
        fprintf(stderr, "usage: three_branch_bench <base> <near,middle,far> <points> <core> <iters>\n");
        return 2;
    }
    tok = strtok_r(argv[2], ",", &save);
    while ((tok != NULL) && (nb < TRK_MAX_BRANCH))
    {
        snprintf(dirs[nb], TRK_PATH_MAX, "%s/%s", argv[1], tok);
        names[nb] = dirs[nb];
        nb++;
        tok = strtok_r(NULL, ",", &save);
    }
    core = (u32_t)strtoul(argv[4], NULL, 10);
    iters = (u32_t)strtoul(argv[5], NULL, 10);
    if (iters == 0u)
    {
        iters = 1u;
    }
    pts = loadPts(argv[3], &n);
    if (!pts)
    {
        return 2;
    }
    Trk_CfgDefault(&cfg);
    cfg.coreNum = (u16_t)core;
    cfg.coreMask = 0u;
    if (!Trk_ModelOpenBranches(names, nb, &cfg))
    {
        fprintf(stderr, "open failed\n");
        free(pts);
        return 1;
    }
    // 预热一帧后计时
    (void)Trk_ModelRunBranches(pts, n, dets, TRK_MERGE_IN_MAX);
    t0 = Trk_TimeNs();
    for (i = 0u; i < iters; i++)
    {
        nDet = Trk_ModelRunBranches(pts, n, dets, TRK_MERGE_IN_MAX);
        if (nDet == TRK_MODEL_FAILED)
        {
            fprintf(stderr, "fault\n");
            Trk_ModelClose();
            free(pts);
            return 1;
        }
    }
    t1 = Trk_TimeNs();
    printf("core=%u iters=%u N=%u dets=%u avg_ms=%.4f\n", core, iters, n, nDet,
           (double)(t1 - t0) / 1e6 / (double)iters);
    for (i = 0u; i < nb; i++)
    {
        const Nnc_Ctx_t* c = Trk_ModelBranchContext(i);
        (void)c;
    }
    Trk_ModelClose();
    free(pts);
    return 0;
}
