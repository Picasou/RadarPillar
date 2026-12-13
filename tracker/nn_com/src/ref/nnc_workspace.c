#include "nnc.h"
#include <string.h>

// 工作区规划: 共享 attention 区一份; 每核只增阶段 scratch (互不同时存活, 共用同一区间)
// 与量化 tile; 不再为每个线程复制整个 Nnc_Ctx_t。库内不分配, 由 binder/standalone 绑定。

#define WS_ALIGN 64u
#define WS_ALIGNU(v) (((v) + (WS_ALIGN - 1u)) & ~(size_t)(WS_ALIGN - 1u))
/* standalone harness 的阶段共享区: 编译期上限 (旧 3096 柱 / 200x80 格) 的静态布局 */
#define WS_STAGE_STD_BYTES                                                                        \
    (WS_ALIGNU(sizeof(Nnc_Pillar_t) * (size_t)NNC_MAX_PILLARS) +                                  \
     WS_ALIGNU(sizeof(s32_t) * (size_t)NNC_MAX_CELLS) +                                           \
     WS_ALIGNU(sizeof(u16_t) * (size_t)NNC_MAX_CELLS) * 2u +                                      \
     WS_ALIGNU(sizeof(u16_t) * 2u * (size_t)NNC_MAX_PILLARS) * 2u +                               \
     WS_ALIGNU(sizeof(u32_t) * 2u * 9u * (size_t)NNC_MAX_PILLARS) +                               \
     WS_ALIGNU(sizeof(Nnc_Cand_t) * (size_t)NNC_MAX_CANDS) +                                      \
     WS_ALIGNU((size_t)NNC_MAX_CANDS))
#define NNC_STAGE_STD_BYTES WS_STAGE_STD_BYTES
#define WS_ATTN_SHARED_BYTES                                                                      \
    (WS_ALIGNU(sizeof(f32_t) * (NNC_ATTN_MAX_M * 3u * NNC_ATTN_D)) +                              \
     WS_ALIGNU(sizeof(f32_t) * (NNC_ATTN_D * NNC_ATTN_MAX_M)) +                                   \
     WS_ALIGNU(sizeof(f32_t) * (NNC_ATTN_MAX_M * NNC_ATTN_D)) +                                   \
     WS_ALIGNU(sizeof(f32_t) * NNC_ATTN_WT_MAX))
#define WS_CONV_BYTES                                                                             \
    (WS_ALIGNU(sizeof(f32_t) * (NNC_IM2COL_COLS * NNC_IM2COL_CIN_MAX * NNC_IM2COL_K_MAX *         \
                                NNC_IM2COL_K_MAX)) +                                              \
     WS_ALIGNU(sizeof(f32_t) * (NNC_CONV_COUT_MAX * NNC_IM2COL_COLS)))
#define WS_VFE_BYTES                                                                              \
    (WS_ALIGNU(sizeof(f32_t) * (NNC_VFE_IN * NNC_VFE_OUT)) +                                      \
     WS_ALIGNU(sizeof(f32_t) * (NNC_MAX_PTS_PILLAR * NNC_VFE_IN)) +                               \
     WS_ALIGNU(sizeof(f32_t) * (NNC_MAX_PTS_PILLAR * NNC_VFE_OUT)))
#define WS_ATTN_CORE_BYTES                                                                        \
    (WS_ALIGNU(sizeof(f32_t) * NNC_ATTN_MAX_M) +                                                  \
     WS_ALIGNU(sizeof(f32_t) * (NNC_ATTN_MAX_M * NNC_ATTN_D)))

// standalone harness 的固定 tile 计划与容量 (与生产包同一数学, 覆盖测试里的最大 K/通道分块)
#define WS_STD_POSITIONS 64u
#define WS_STD_CHANNELS  8u
#define WS_STD_REDUCTION 64u
#define WS_STD_TILE_BYTES                                                                         \
    ((size_t)WS_ALIGNU((WS_STD_POSITIONS * WS_STD_REDUCTION + WS_STD_CHANNELS * WS_STD_REDUCTION) *\
                       2u) +                                                                      \
     (size_t)(WS_STD_POSITIONS * WS_STD_CHANNELS * 4u))

static u8_t wsHas(const Nnc_Ctx_t* ctx, Nnc_OpId_t op)
{
    u32_t i;
    for (i = 0u; i < ctx->opNum && i < NNC_MAX_OPS; i++)
    {
        if (ctx->ops[i].op == op)
        {
            return TRUE;
        }
    }
    return FALSE;
}

// 稀疏 gather/scatter 借用 im2col/convOut 作权重重排与 A/Y 分块 (整图串行)
static u8_t wsHasSparse(const Nnc_Ctx_t* ctx)
{
    u32_t i;
    for (i = 0u; i < ctx->opNum && i < NNC_MAX_OPS; i++)
    {
        if ((ctx->ops[i].op >= NNC_OP_SPARSE_BUILD) &&
            (ctx->ops[i].op <= NNC_OP_SPARSE_FROM_DENSE))
        {
            return TRUE;
        }
    }
    return FALSE;
}

// FP32 卷积才需要 im2col/convOut; 量化卷积走 tile
static u8_t wsHasFpConv(const Nnc_Ctx_t* ctx)
{
    u32_t i;
    for (i = 0u; i < ctx->opNum && i < NNC_MAX_OPS; i++)
    {
        const Nnc_OpEntry_t* e = &ctx->ops[i];
        if (((e->op == NNC_OP_CONV2D) || (e->op == NNC_OP_CONVTRANSPOSE2D)) &&
            (e->in[0] < NNC_NUM_BUF) && (ctx->buf[e->in[0]].dtype == NNC_DTYPE_F32))
        {
            return TRUE;
        }
    }
    return FALSE;
}

size_t nnc_workspace_shared_bytes(const Nnc_Ctx_t* ctx)
{
    if (ctx == NULL)
    {
        return 0u;
    }
    return WS_ATTN_SHARED_BYTES;
}

// 阶段 scratch 三组互不同时存活: 取所需组的最大者, 后接量化 tile
static size_t wsCoreGroups(const Nnc_Ctx_t* ctx)
{
    size_t bytes = 0u;

    if (ctx->opNum == 0u)
    {
        // harness 尚未填算子表: 取全量, 后续任意算子不再重绑
        bytes = WS_CONV_BYTES;
        if (WS_VFE_BYTES > bytes)
        {
            bytes = WS_VFE_BYTES;
        }
        if (WS_ATTN_CORE_BYTES > bytes)
        {
            bytes = WS_ATTN_CORE_BYTES;
        }
        return bytes;
    }
    if (wsHasFpConv(ctx) || wsHasSparse(ctx))
    {
        bytes = WS_CONV_BYTES;
    }
    if (wsHas(ctx, NNC_OP_VFE) && WS_VFE_BYTES > bytes)
    {
        bytes = WS_VFE_BYTES;
    }
    if (wsHas(ctx, NNC_OP_ATTENTION) && WS_ATTN_CORE_BYTES > bytes)
    {
        bytes = WS_ATTN_CORE_BYTES;
    }
    return bytes;
}

size_t nnc_workspace_core_bytes(const Nnc_Ctx_t* ctx)
{
    if (ctx == NULL)
    {
        return 0u;
    }
    return WS_ALIGNU(wsCoreGroups(ctx)) + ctx->ws.capacity;
}

u8_t nnc_workspace_bind_shared(Nnc_Ctx_t* ctx, void* base)
{
    u8_t* p = (u8_t*)base;

    if ((ctx == NULL) || (base == NULL) || (((uintptr_t)base & (WS_ALIGN - 1u)) != 0u))
    {
        return FALSE;
    }
    ctx->ws.attnQkv = (f32_t*)(void*)p;
    p += WS_ALIGNU(sizeof(f32_t) * (NNC_ATTN_MAX_M * 3u * NNC_ATTN_D));
    ctx->ws.attnKt = (f32_t*)(void*)p;
    p += WS_ALIGNU(sizeof(f32_t) * (NNC_ATTN_D * NNC_ATTN_MAX_M));
    ctx->ws.attnVp = (f32_t*)(void*)p;
    p += WS_ALIGNU(sizeof(f32_t) * (NNC_ATTN_MAX_M * NNC_ATTN_D));
    ctx->ws.attnWt = (f32_t*)(void*)p;
    return TRUE;
}

u8_t nnc_workspace_bind_core(Nnc_Ctx_t* ctx, Nnc_Workspace_t* ws, void* base)
{
    u8_t* p = (u8_t*)base;
    size_t group;

    if ((ctx == NULL) || (ws == NULL) || (base == NULL) ||
        (((uintptr_t)base & (WS_ALIGN - 1u)) != 0u))
    {
        return FALSE;
    }
    // 共享 attention 区: 各核别名同一块; 单核时 ws 即 ctx->ws, 已由 bind_shared 设置
    if (ws != &ctx->ws)
    {
        ws->attnQkv = ctx->ws.attnQkv;
        ws->attnKt = ctx->ws.attnKt;
        ws->attnVp = ctx->ws.attnVp;
        ws->attnWt = ctx->ws.attnWt;
    }
    // 三组阶段 scratch 都从 base 起, 互不同时存活; 组内按固定步长排布
    ws->vfeWt = (f32_t*)(void*)p;
    ws->vfeFeat = ws->vfeWt + (NNC_VFE_IN * NNC_VFE_OUT);
    ws->vfeOut = ws->vfeFeat + (NNC_MAX_PTS_PILLAR * NNC_VFE_IN);
    ws->im2col = (f32_t*)(void*)p;
    ws->convOut = ws->im2col + (NNC_IM2COL_COLS * NNC_IM2COL_CIN_MAX * NNC_IM2COL_K_MAX *
                                NNC_IM2COL_K_MAX);
    ws->attnRow = (f32_t*)(void*)p;
    // 行缓冲与整批 attention 中间区不得别名 (NEON 逐行写 aout 时 row 下一行还要复用)
    ws->attnAux = (f32_t*)(void*)(p + WS_ALIGNU(sizeof(f32_t) * NNC_ATTN_MAX_M));
    group = wsCoreGroups(ctx);
    ws->positions = ctx->ws.positions;
    ws->channels = ctx->ws.channels;
    ws->reduction = ctx->ws.reduction;
    ws->capacity = ctx->ws.capacity;
    ws->tile = (ctx->ws.capacity != 0u) ? (void*)(p + WS_ALIGNU(group)) : NULL;
    ws->highWater = WS_ALIGNU(group) + ctx->ws.capacity;
    return TRUE;
}

// standalone 测试 harness: 全量常量布局 (任意算子可用), 独立对象, 生产目标不引用
void nnc_init_std(Nnc_Ctx_t* ctx)
{
    static NNC_ALIGNED u8_t arena[WS_ATTN_SHARED_BYTES + WS_CONV_BYTES + WS_STD_TILE_BYTES];
    static NNC_ALIGNED u8_t stage[NNC_STAGE_STD_BYTES];
    size_t coreBytes = WS_CONV_BYTES + WS_STD_TILE_BYTES;

    if (WS_VFE_BYTES + WS_STD_TILE_BYTES > coreBytes)
    {
        coreBytes = WS_VFE_BYTES + WS_STD_TILE_BYTES;
    }
    if (WS_ATTN_CORE_BYTES + WS_STD_TILE_BYTES > coreBytes)
    {
        coreBytes = WS_ATTN_CORE_BYTES + WS_STD_TILE_BYTES;
    }
    (void)coreBytes;
    nnc_init(ctx);
    ctx->ws.positions = WS_STD_POSITIONS;
    ctx->ws.channels = WS_STD_CHANNELS;
    ctx->ws.reduction = WS_STD_REDUCTION;
    ctx->ws.capacity = WS_STD_TILE_BYTES;
    (void)nnc_workspace_bind_shared(ctx, arena);
    (void)nnc_workspace_bind_core(ctx, &ctx->ws, arena + WS_ATTN_SHARED_BYTES);
    // standalone 按编译期上限 (旧 3096 柱 / 200x80 格) 绑定阶段共享区, 行为与改造前一致
    ctx->maxPillars = NNC_MAX_PILLARS;
    (void)nnc_stage_bind(ctx, stage);
}
