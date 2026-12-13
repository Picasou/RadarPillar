#include "nnc.h"
#include <string.h>

// 阶段共享区: pillar/cellToPillar/sparseMap/pair/坐标双缓冲/cand/suppressed 七块中间量,
// 全部逐帧重新生成、帧间无依赖, 统一排进一块内存 (统一内存池租户).
// 库内不分配; 调用方按 nnc_stage_bytes 申请后 bind. 容量取运行期 maxPillars 与 geo 网格,
// 不再按编译期 3096 柱 / 200x80 格预留.

#define ST_ALIGN 64u
#define ST_ALIGNU(v) (((v) + (ST_ALIGN - 1u)) & ~(size_t)(ST_ALIGN - 1u))

/*____________________ interface ______________________*/
size_t nnc_stage_bytes(const Nnc_Ctx_t* ctx)
{
    size_t rows = (ctx->maxPillars != 0u) ? ctx->maxPillars : NNC_MAX_PILLARS_DEFAULT;
    size_t cells = (ctx->stageCells != 0u)
                       ? ctx->stageCells
                       : ((size_t)ctx->geo.gridX * (size_t)ctx->geo.gridY);

    return ST_ALIGNU(sizeof(Nnc_Pillar_t) * rows) +              // pillar
           ST_ALIGNU(sizeof(s32_t) * cells) +                    // cellToPillar
           ST_ALIGNU(sizeof(u16_t) * cells) * 2u +               // sparseMapIn/Out
           ST_ALIGNU(sizeof(u16_t) * 2u * rows) * 2u +           // 坐标双缓冲
           ST_ALIGNU(sizeof(u32_t) * 2u * 9u * rows) +           // 规则表 pair
           ST_ALIGNU(sizeof(Nnc_Cand_t) * NNC_MAX_CANDS) +       // decode 候选
           ST_ALIGNU((size_t)NNC_MAX_CANDS);                     // NMS 抑制标记
}

u8_t nnc_stage_bind(Nnc_Ctx_t* ctx, void* base)
{
    u8_t* p = (u8_t*)base;
    size_t rows = (ctx->maxPillars != 0u) ? ctx->maxPillars : NNC_MAX_PILLARS_DEFAULT;
    size_t cells = (ctx->stageCells != 0u)
                       ? ctx->stageCells
                       : ((size_t)ctx->geo.gridX * (size_t)ctx->geo.gridY);

    if ((ctx == NULL) || (base == NULL) || (rows == 0u) || (cells == 0u))
    {
        return FALSE;
    }
    ctx->pillar = (Nnc_Pillar_t*)(void*)p;
    p += ST_ALIGNU(sizeof(Nnc_Pillar_t) * rows);
    ctx->cellToPillar = (s32_t*)(void*)p;
    p += ST_ALIGNU(sizeof(s32_t) * cells);
    ctx->sparseMapIn = (u16_t*)(void*)p;
    p += ST_ALIGNU(sizeof(u16_t) * cells);
    ctx->sparseMapOut = (u16_t*)(void*)p;
    p += ST_ALIGNU(sizeof(u16_t) * cells);
    ctx->sparseCoordBuf[0] = (u16_t*)(void*)p;
    p += ST_ALIGNU(sizeof(u16_t) * 2u * rows);
    ctx->sparseCoordBuf[1] = (u16_t*)(void*)p;
    p += ST_ALIGNU(sizeof(u16_t) * 2u * rows);
    ctx->sparsePair = (u32_t*)(void*)p;
    p += ST_ALIGNU(sizeof(u32_t) * 2u * 9u * rows);
    ctx->cand = (Nnc_Cand_t*)(void*)p;
    p += ST_ALIGNU(sizeof(Nnc_Cand_t) * NNC_MAX_CANDS);
    ctx->suppressed = (u8_t*)(void*)p;
    ctx->sparseRows = (u32_t)rows;
    ctx->sparsePairCap = 9u * (u32_t)rows;
    return TRUE;
}
