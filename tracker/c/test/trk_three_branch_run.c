#include "trk_internal.h"
#include <stdlib.h>

// 三分支串行推理 runner: 读 6 列点云 → Trk_ModelOpenBranches → Trk_ModelRunBranches → 落 dets
// 用法: trk_three_branch_run <baseDir> <near,middle,far> <points.bin> <core> <dets.bin>
// 每支也可单独落 logits/中间量, 供与 PyTorch 参考逐帧对拍 (debug=1)
static u8_t loadPts(const char* path, f32_t** out, u32_t* n)
{
    FILE* f = fopen(path, "rb");
    long b;

    if (!f)
    {
        return FALSE;
    }
    if (fseek(f, 0, SEEK_END) || (b = ftell(f)) < 0 || (b % 24) || fseek(f, 0, SEEK_SET))
    {
        fclose(f);
        return FALSE;
    }
    *out = (f32_t*)malloc(b ? (size_t)b : 4u);
    if (!*out)
    {
        fclose(f);
        return FALSE;
    }
    if ((b > 0) && (fread(*out, 1u, (size_t)b, f) != (size_t)b))
    {
        fclose(f);
        free(*out);
        *out = NULL;
        return FALSE;
    }
    fclose(f);
    *n = (u32_t)(b / 24);
    return TRUE;
}

int main(int argc, char** argv)
{
    Trk_Cfg_t cfg;
    f32_t* pts = NULL;
    u32_t n = 0u, i;
    Nnc_Det_t dets[TRK_MERGE_IN_MAX];
    u32_t nDet;
    FILE* f;
    char dirs[TRK_MAX_BRANCH][TRK_PATH_MAX];
    const char* names[TRK_MAX_BRANCH];
    u32_t nb = 0u;
    char* save = NULL;
    char* tok;

    if (argc < 6)
    {
        fprintf(stderr, "usage: three_branch_run <base> <near,middle,far> <points> <core> <dets>\n");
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
    if (!loadPts(argv[3], &pts, &n))
    {
        return 2;
    }
    Trk_CfgDefault(&cfg);
    cfg.coreNum = (u16_t)strtoul(argv[4], NULL, 10);
    cfg.coreMask = 0u;
    if (!Trk_ModelOpenBranches(names, nb, &cfg))
    {
        fprintf(stderr, "open failed\n");
        free(pts);
        return 1;
    }
    nDet = Trk_ModelRunBranches(pts, n, dets, TRK_MERGE_IN_MAX);
    if (nDet == TRK_MODEL_FAILED)
    {
        fprintf(stderr, "run fault\n");
        Trk_ModelClose();
        free(pts);
        return 1;
    }
    f = fopen(argv[5], "wb");
    if (!f)
    {
        Trk_ModelClose();
        free(pts);
        return 1;
    }
    if (nDet)
    {
        fwrite(dets, sizeof(Nnc_Det_t), nDet, f);
    }
    fclose(f);
    printf("PASS core=%s branches=%u N=%u dets=%u\n", argv[4], nb, n, nDet);
    for (i = 0u; i < nb; i++)
    {
        const Nnc_Ctx_t* c = Trk_ModelBranchContext(i);
        printf("  branch%u %s M=%u state=%d\n", i, names[i], c ? c->pillarNum : 0u,
               c ? (int)c->state : -1);
    }
    Trk_ModelClose();
    free(pts);
    return 0;
}
