#include "nnc_net_plan.h"

// 稠密整网算子表: 4 前端 + 24 conv 类 (表驱动) + 2 concat + 1 decode = 31 个 op

/*____________________ data _________________________*/
// conv 类层的走向, 顺序即算子表顺序与 conv[] 参数槽; 参数块占 conv[0..23]
static const struct
{
    const char* name;
    u16_t in;
    u16_t out;
} netConv[24] = {
    {"blk0_l0", NET_BUF_SCATTER, NET_BUF_B0A}, {"blk0_l1", NET_BUF_B0A, NET_BUF_B0B},
    {"blk0_l2", NET_BUF_B0B, NET_BUF_B0C},     {"blk0_l3", NET_BUF_B0C, NET_BUF_B0B},
    {"blk1_l0", NET_BUF_B0B, NET_BUF_B1A},     {"blk1_l1", NET_BUF_B1A, NET_BUF_B1B},
    {"blk1_l2", NET_BUF_B1B, NET_BUF_B1A},     {"blk1_l3", NET_BUF_B1A, NET_BUF_B1B},
    {"blk1_l4", NET_BUF_B1B, NET_BUF_B1A},     {"blk1_l5", NET_BUF_B1A, NET_BUF_B1B},
    {"blk2_l0", NET_BUF_B1B, NET_BUF_B2A},     {"blk2_l1", NET_BUF_B2A, NET_BUF_B2B},
    {"blk2_l2", NET_BUF_B2B, NET_BUF_B2A},     {"blk2_l3", NET_BUF_B2A, NET_BUF_B2B},
    {"blk2_l4", NET_BUF_B2B, NET_BUF_B2A},     {"blk2_l5", NET_BUF_B2A, NET_BUF_B2B},
    {"deblock0", NET_BUF_B0B, NET_BUF_DB0},    {"deblock1", NET_BUF_B1B, NET_BUF_DB1},
    {"deblock2", NET_BUF_B2B, NET_BUF_DB2},
    {"head_shared", NET_BUF_CAT, NET_BUF_DB1}, {"head_trunk", NET_BUF_DB1, NET_BUF_HSH},
    {"head_hm", NET_BUF_HSH, NET_BUF_B0C},     {"head_reg", NET_BUF_HSH, NET_BUF_B1A},
    {"head_vel", NET_BUF_HSH, NET_BUF_B1B},
};

// 对拍节点: 名字 / 对应 conv 类层序号 (跑完该层即就绪) / 特征形状由 buf 推导
#define NET_NODE_CONV_END (100u)   // logits: 第 2 个 concat 之后
static const struct
{
    const char* name;
    u16_t convIdx;
    u16_t buf;
} netNode[NET_NODE_MAX] = {
    {"vfe_out", 200u, NET_BUF_FEAT},   {"attn_out", 201u, NET_BUF_FEAT},
    {"scatter", 202u, NET_BUF_SCATTER},
    {"blk0", 3u, NET_BUF_B0B},         {"blk1", 9u, NET_BUF_B1B},
    {"blk2", 15u, NET_BUF_B2B},
    {"deblock0", 16u, NET_BUF_DB0},    {"deblock1", 17u, NET_BUF_DB1},
    {"deblock2", 18u, NET_BUF_DB2},
    {"concat", NET_NODE_CONV_END - 1u, NET_BUF_CAT},
    {"head_shared", 19u, NET_BUF_DB1}, {"head_trunk", 20u, NET_BUF_HSH},
    {"hm", 21u, NET_BUF_B0C},          {"reg", 22u, NET_BUF_B1A},
    {"vel", 23u, NET_BUF_B1B},
    {"logits", NET_NODE_CONV_END, NET_BUF_LOGITS},
};

/*____________________ function _____________________*/
static u8_t net_set_op(Nnc_Ctx_t* ctx, u32_t op, Nnc_OpId_t kind, u16_t i0, u16_t i1, u16_t i2,
                       u16_t out, u16_t param)
{
    if (op >= NNC_MAX_OPS)
    {
        return FALSE;
    }
    ctx->ops[op].op = kind;
    ctx->ops[op].in[0] = i0;
    ctx->ops[op].in[1] = i1;
    ctx->ops[op].in[2] = i2;
    ctx->ops[op].out = out;
    ctx->ops[op].param = param;
    return TRUE;
}

/*____________________ function _____________________*/
// 第 convIdx 个 conv 类层: 解析几何与权重段, 填 conv[convIdx] 并追加一个 op
static u8_t net_push_layer(Nnc_Ctx_t* ctx, const Nnc_Meta_t* wm, const f32_t* wdata, size_t wn,
                           u32_t convIdx, u32_t* op)
{
    Nnc_ConvParam_t* p = &ctx->param.conv[convIdx];
    const u16_t none = NNC_BUF_NONE;
    long f[7];
    u8_t deconv;
    char seg[40];
    size_t offW;
    size_t cntW;
    size_t offB;
    size_t cntB;
    size_t kk;

    if (net_layer_row(wm, netConv[convIdx].name, f, &deconv) == FALSE)
    {
        return FALSE;
    }
    snprintf(seg, sizeof(seg), "%s_w", netConv[convIdx].name);
    if (net_seg(wm, seg, wn, &offW, &cntW) == FALSE)
    {
        return FALSE;
    }
    snprintf(seg, sizeof(seg), "%s_b", netConv[convIdx].name);
    if (net_seg(wm, seg, wn, &offB, &cntB) == FALSE)
    {
        return FALSE;
    }
    kk = (size_t)f[0] * (size_t)f[0];
    // conv2d 权重 (cout,cin,k,k); convtranspose2d 为 PyTorch 原生 (cin,cout,k,k); bias 为 cout
    if ((cntB != (size_t)f[6]) ||
        (cntW != ((deconv != 0u) ? ((size_t)f[5] * (size_t)f[6] * kk)
                                 : ((size_t)f[6] * (size_t)f[5] * kk))))
    {
        return FALSE;
    }
    p->cin = (u32_t)f[5];
    p->cout = (u32_t)f[6];
    p->k = (u32_t)f[0];
    p->s = (u32_t)f[1];
    p->prepad = (u32_t)f[2];
    p->pad = (u32_t)f[3];
    p->relu = (u8_t)f[4];
    p->w = &wdata[offW];
    p->b = &wdata[offB];
    return net_set_op(ctx, (*op)++, (deconv != 0u) ? NNC_OP_CONVTRANSPOSE2D : NNC_OP_CONV2D,
                      netConv[convIdx].in, none, none, netConv[convIdx].out, (u16_t)convIdx);
}

/*____________________ interface ______________________*/
u8_t net_build_ops(Nnc_Ctx_t* ctx, const Nnc_Meta_t* wm, const f32_t* wdata, size_t wn,
                   Nnc_NetPlan_t* plan)
{
    const u16_t none = NNC_BUF_NONE;
    u32_t op = 0u;
    u32_t i;

    memset(plan, 0, sizeof(Nnc_NetPlan_t));
    // conv 类层用满 conv[0..23], 须在容量内
    if (24u > NNC_MAX_CONV_PARAM)
    {
        return FALSE;
    }
    if ((net_set_op(ctx, op++, NNC_OP_PILLARIZE, NET_BUF_PTS, none, none, none, 0u) == FALSE) ||
        (net_set_op(ctx, op++, NNC_OP_VFE, NET_BUF_PTS, none, none, NET_BUF_FEAT, 0u) == FALSE) ||
        (net_set_op(ctx, op++, NNC_OP_ATTENTION, NET_BUF_FEAT, none, none, none, 0u) == FALSE) ||
        (net_set_op(ctx, op++, NNC_OP_SCATTER, NET_BUF_FEAT, none, none, NET_BUF_SCATTER, 0u) == FALSE))
    {
        return FALSE;
    }
    // 第 1 段: blk 16 层 + deblock 3 层
    for (i = 0u; i < 19u; i++)
    {
        if (net_push_layer(ctx, wm, wdata, wn, i, &op) == FALSE)
        {
            return FALSE;
        }
    }
    // concat(deblock0..2) → CAT
    if (net_set_op(ctx, op++, NNC_OP_CONCAT, NET_BUF_DB0, NET_BUF_DB1, NET_BUF_DB2,
                   NET_BUF_CAT, 0u) == FALSE)
    {
        return FALSE;
    }
    // 第 2 段: head 5 层
    for (i = 19u; i < 24u; i++)
    {
        if (net_push_layer(ctx, wm, wdata, wn, i, &op) == FALSE)
        {
            return FALSE;
        }
    }
    // concat(hm, reg, vel) → logits (5,40,100)
    if ((net_set_op(ctx, op++, NNC_OP_CONCAT, NET_BUF_B0C, NET_BUF_B1A, NET_BUF_B1B,
                    NET_BUF_LOGITS, 0u) == FALSE) ||
        (net_set_op(ctx, op++, NNC_OP_DECODE_NMS_ELLIPSE, NET_BUF_LOGITS, none, none, none, 0u) == FALSE))
    {
        return FALSE;
    }
    ctx->opNum = op;

    // 对拍节点表: opAfter = 该节点就绪时已执行的 op 数.
    // 布局: [0..3] 前端, [4..19] blk16, [20..22] deblock3, [23] concat, [24..28] head5,
    //       [29] concat, [30] decode.  conv 节点 = 4 + convIdx + 1, head 段 (convIdx>=19) 再 +1 跨过 concat
    for (i = 0u; i < NET_NODE_MAX; i++)
    {
        Nnc_NetNode_t* n = &plan->node[i];
        u32_t convIdx = (u32_t)netNode[i].convIdx;

        snprintf(n->name, sizeof(n->name), "%s", netNode[i].name);
        n->buf = netNode[i].buf;
        if (convIdx == NET_NODE_CONV_END)
        {
            n->opAfter = op - 1u;              // logits: 第 2 个 concat 之后 (decode 之前)
        }
        else if (convIdx == (NET_NODE_CONV_END - 1u))
        {
            n->opAfter = 4u + 19u + 1u;        // concat(deblock) 之后
        }
        else if (convIdx >= 200u)
        {
            // 前端节点: vfe_out 在 op[1] 之后 (跑完 2 个), attn_out 在 op[2] 之后, scatter 在 op[3] 之后
            n->opAfter = convIdx - 200u + 2u;
        }
        else
        {
            n->opAfter = 4u + convIdx + 1u + ((convIdx >= 19u) ? 1u : 0u);
        }
    }
    plan->nNodes = NET_NODE_MAX;
    return TRUE;
}
