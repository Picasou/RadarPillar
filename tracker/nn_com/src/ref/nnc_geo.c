#include "nnc_com.h"
#include <math.h>

// geo: 柱几何 (PCR/VOXEL/grid/maxPts) 的默认值、按 pack 参数填充与容量校验

/*____________________ interface ______________________*/
void nnc_geo_default(Nnc_Geo_t* geo)
{
    if (geo == NULL)
    {
        return;
    }
    geo->gridX = NNC_GRID_X;
    geo->gridY = NNC_GRID_Y;
    geo->maxPts = NNC_MAX_PTS_PILLAR;
    geo->voxel[0] = NNC_VOXEL_X;
    geo->voxel[1] = NNC_VOXEL_Y;
    geo->voxel[2] = NNC_VOXEL_Z;
    geo->pcr[0] = NNC_PCR_MIN_X;
    geo->pcr[1] = NNC_PCR_MIN_Y;
    geo->pcr[2] = NNC_PCR_MIN_Z;
    geo->pcr[3] = NNC_PCR_MAX_X;
    geo->pcr[4] = NNC_PCR_MAX_Y;
    geo->pcr[5] = NNC_PCR_MAX_Z;
    // 与 PillarVFE 同口径: voxel/2 + pcr_min
    geo->centerOff[0] = (geo->voxel[0] / 2.f) + geo->pcr[0];
    geo->centerOff[1] = (geo->voxel[1] / 2.f) + geo->pcr[1];
    geo->centerOff[2] = (geo->voxel[2] / 2.f) + geo->pcr[2];
    geo->present = 1u;
}

u8_t nnc_geo_set(Nnc_Geo_t* geo, u32_t gridX, u32_t gridY, u32_t maxPts,
                 const f32_t voxel[3], const f32_t pcr[6])
{
    u32_t i;

    if ((geo == NULL) || (voxel == NULL) || (pcr == NULL) || !gridX || !gridY || !maxPts ||
        (maxPts > NNC_MAX_PTS_PILLAR))
    {
        return FALSE;
    }
    // 静态容量: 网格不超过 cell 上限, 且单轴不超过各支最大格数
    if (((u64_t)gridX * (u64_t)gridY > NNC_MAX_CELLS) || (gridX > NNC_MAX_GRID_X) ||
        (gridY > NNC_MAX_GRID_Y))
    {
        return FALSE;
    }
    // 体素为正有限, PCR 为有限且 min < max
    for (i = 0u; i < 3u; i++)
    {
        if (!isfinite(voxel[i]) || !(voxel[i] > 0.f) ||
            !isfinite(pcr[i]) || !isfinite(pcr[i + 3u]) || !(pcr[i] < pcr[i + 3u]))
        {
            return FALSE;
        }
    }
    geo->gridX = gridX;
    geo->gridY = gridY;
    geo->maxPts = maxPts;
    for (i = 0u; i < 3u; i++)
    {
        geo->voxel[i] = voxel[i];
        geo->pcr[i] = pcr[i];
        geo->pcr[i + 3u] = pcr[i + 3u];
        geo->centerOff[i] = (voxel[i] / 2.f) + pcr[i];
    }
    geo->present = 1u;
    return TRUE;
}

u8_t nnc_geo_valid(const Nnc_Geo_t* geo)
{
    if ((geo == NULL) || !geo->present)
    {
        return FALSE;
    }
    return ((geo->gridX && geo->gridY && geo->maxPts && (geo->maxPts <= NNC_MAX_PTS_PILLAR) &&
             ((u64_t)geo->gridX * (u64_t)geo->gridY <= NNC_MAX_CELLS) &&
             (geo->gridX <= NNC_MAX_GRID_X) && (geo->gridY <= NNC_MAX_GRID_Y)) ? TRUE : FALSE);
}
