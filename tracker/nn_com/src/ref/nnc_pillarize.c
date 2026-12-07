#include "nnc_com.h"
#include <math.h>
#include <string.h>

// pillarize: 半开区间过滤, 每柱前 16 点, 首现序

/*____________________ interface ______________________*/
u8_t nnc_pillarize(Nnc_Ctx_t* ctx, const f32_t* pts, u32_t num,
                   Nnc_Pillar_t* pillars, u32_t* pillarNum)
{
    u32_t i;

    if ((ctx == NULL) || (pts == NULL) || (pillars == NULL) || (pillarNum == NULL))
    {
        return FALSE;
    }
    if (num > 65536u)  // 柱内点索引是 u16
    {
        return FALSE;
    }
    *pillarNum = 0u;
    memset(ctx->cellToPillar, 0xFF, sizeof(ctx->cellToPillar));  // 全 -1

    for (i = 0u; i < num; i++)
    {
        const f32_t* p = &pts[i * 6u];
        s32_t xi;
        s32_t yi;
        s32_t cell;
        s32_t idx;

        // 肯定式判断"在范围内": NaN 的任何比较为假 → 整体为假 → 被排除.
        // 不能写成"越界则排除"的否定式: NaN 会漏过, 随后 (s32_t)NaN 是未定义行为
        // (x86 得 INT_MIN 被后面的 <0 拦住, A53 得 0 → 被收进 (0,0) 柱)
        if (!((p[2] >= NNC_PCR_MIN_Z) && (p[2] < NNC_PCR_MAX_Z) &&
              (p[0] >= NNC_PCR_MIN_X) && (p[0] < NNC_PCR_MAX_X) &&
              (p[1] >= NNC_PCR_MIN_Y) && (p[1] < NNC_PCR_MAX_Y)))
        {
            continue;
        }
        xi = (s32_t)floorf((p[0] - NNC_PCR_MIN_X) / NNC_VOXEL_X);
        yi = (s32_t)floorf((p[1] - NNC_PCR_MIN_Y) / NNC_VOXEL_Y);
        if ((xi < 0) || (xi >= (s32_t)NNC_GRID_X) || (yi < 0) || (yi >= (s32_t)NNC_GRID_Y))
        {
            continue;
        }
        cell = yi * (s32_t)NNC_GRID_X + xi;
        idx = ctx->cellToPillar[cell];

        if (idx < 0)
        {
            if (*pillarNum >= NNC_MAX_PILLARS)
            {
                continue;  // 超上限丢弃
            }
            idx = (s32_t)(*pillarNum);
            ctx->cellToPillar[cell] = idx;
            pillars[idx].y = yi;
            pillars[idx].x = xi;
            pillars[idx].n = 0u;
            (*pillarNum)++;
        }

        if (pillars[idx].n < NNC_MAX_PTS_PILLAR)  // 输入序前 N 点
        {
            pillars[idx].idx[pillars[idx].n] = (u16_t)i;
            pillars[idx].n++;
        }
    }
    return TRUE;
}
