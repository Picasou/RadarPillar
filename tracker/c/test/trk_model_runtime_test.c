#include "trk_internal.h"
#include <stdlib.h>

int main(int argc, char** argv)
{
    Trk_Cfg_t cfg;
    Trk_ModelPack_t pk = {0};
    f32_t* pts;
    Nnc_Det_t dets[NNC_MAX_DETS];
    Nnc_Tensor_t t;
    u32_t core, i, fail = 0u;
    u32_t gw, gh;
    f32_t vx, vy, px, py;

    if (argc != 2)
    {
        return 2;
    }
    // 点云按 pack 几何铺满互不相同的柱: 保证 M = 点数 (直到 attention 上限)
    if (!Trk_ModelPackLoad(argv[1], &pk))
    {
        return 2;
    }
    gw = pk.geo.present ? pk.geo.gridW : NNC_GRID_X;
    gh = pk.geo.present ? pk.geo.gridH : NNC_GRID_Y;
    vx = pk.geo.present ? pk.geo.voxel[0] : NNC_VOXEL_X;
    vy = pk.geo.present ? pk.geo.voxel[1] : NNC_VOXEL_Y;
    px = pk.geo.present ? pk.geo.pcr[0] : NNC_PCR_MIN_X;
    py = pk.geo.present ? pk.geo.pcr[1] : NNC_PCR_MIN_Y;
    Trk_ModelPackRelease(&pk);
    if ((u64_t)gw * gh < (NNC_ATTN_MAX_M + 1u))
    {
        fprintf(stderr, "[runtime] 网格 %ux%u 不足以铺 %u 个独立柱\n", gw, gh,
                (u32_t)(NNC_ATTN_MAX_M + 1u));
        return 2;
    }
    pts = calloc((NNC_ATTN_MAX_M + 1u) * 6u, sizeof(f32_t));
    if (!pts)
    {
        return 2;
    }
    for (i = 0u; i < (NNC_ATTN_MAX_M + 1u); i++)
    {
        u32_t xi = i % gw;          // 列优先: 512 个点内各柱唯一
        u32_t yi = i / gw;
        pts[i * 6u] = px + ((f32_t)xi + 0.5f) * vx;
        pts[i * 6u + 1u] = py + ((f32_t)yi + 0.5f) * vy;
    }
    for (core = 1u; core <= 4u; core++)
    {
        Trk_CfgDefault(&cfg);
        cfg.coreNum = (u16_t)core;
        cfg.coreMask = 0u;
        if (!Trk_ModelOpen(argv[1], &cfg))
        {
            fail++;
            continue;
        }
        if (Trk_ModelRun(NULL, 0u, dets, NNC_MAX_DETS) == TRK_MODEL_FAILED)
        {
            fail++;
        }
        if (Trk_ModelRun(pts, NNC_ATTN_MAX_M, dets, NNC_MAX_DETS) == TRK_MODEL_FAILED)
        {
            fail++;
        }
        if ((Trk_ModelRun(pts, (NNC_ATTN_MAX_M + 1u), dets, NNC_MAX_DETS) != TRK_MODEL_FAILED) ||
            (Trk_ModelContext()->state != Nnc_State_Fault))
        {
            fail++;
        }
        if (Trk_ModelRun(pts, 1u, dets, NNC_MAX_DETS) == TRK_MODEL_FAILED)
        {
            fail++;
        }
        if (Trk_ModelRun(pts, 65536u, dets, NNC_MAX_DETS) != TRK_MODEL_FAILED)
        {
            fail++;
        }
        memset(&t, 0, sizeof(t));
        t.data = pts;
        t.c = 1u;
        t.h = 1u;
        t.w = 5u;
        if (Trk_ModelExecute(&t, 1u))
        {
            fail++;
        }
        if (Trk_ModelRun(NULL, 0u, dets, NNC_MAX_DETS) == TRK_MODEL_FAILED)
        {
            fail++;
        }
        printf("[runtime] core=%u limit=%u sizeof_ctx=%lu M=0/limit/limit+1/Fault恢复/超点容量/坏shape "
               "fail=%u\n",
               core, (u32_t)NNC_ATTN_MAX_M, (unsigned long)sizeof(Nnc_Ctx_t), fail);
        Trk_ModelClose();
        Trk_ModelClose();
    }
    free(pts);
    return fail ? 1 : 0;
}
