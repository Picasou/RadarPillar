#include "nnc_net_test.h"

// net_run 调度错误用例与健壮性: 每条用例断言"期望的行为" (多数是期望优雅返回 FALSE 并置 Fault)

#define SC_BUF_A   (1u)
#define SC_BUF_B   (2u)
#define SC_CAP     (1024u)

static f32_t* scMemA;
static f32_t* scMemB;
static f32_t scW[16];

// 准备一个最小可运行的 ctx: 一个 1x1 conv2d op (4 -> 4 通道, 4x4 输入)
static void sc_setup_conv(Nnc_Ctx_t* ctx)
{
    u32_t i;

    nnc_init_std(ctx);
    for (i = 1u; i < NNC_NUM_BUF; i++)
    {
        ctx->buf[i].data = (i == SC_BUF_A) ? scMemA : scMemB;
        ctx->buf[i].cap = SC_CAP;
        ctx->buf[i].c = 4u;
        ctx->buf[i].h = 4u;
        ctx->buf[i].w = 4u;
    }
    for (i = 0u; i < 16u; i++)
    {
        scW[i] = 0.25f;
    }
    ctx->param.conv[0].cin = 4u;
    ctx->param.conv[0].cout = 4u;
    ctx->param.conv[0].k = 1u;
    ctx->param.conv[0].s = 1u;
    ctx->param.conv[0].prepad = 0u;
    ctx->param.conv[0].pad = 0u;
    ctx->param.conv[0].relu = 0u;
    ctx->param.conv[0].w = scW;
    ctx->param.conv[0].b = scW;
    ctx->ops[0].op = NNC_OP_CONV2D;
    ctx->ops[0].in[0] = SC_BUF_A;
    ctx->ops[0].in[1] = NNC_BUF_NONE;
    ctx->ops[0].in[2] = NNC_BUF_NONE;
    ctx->ops[0].out = SC_BUF_B;
    ctx->ops[0].param = 0u;
    ctx->opNum = 1u;
    memset(scMemA, 0, sizeof(f32_t) * SC_CAP);
    memset(scMemB, 0, sizeof(f32_t) * SC_CAP);
    for (i = 0u; i < 64u; i++)
    {
        scMemA[i] = 1.f;
    }
}

// 期望: net_run 返回 FALSE 且 state=Fault
static int sc_expect_fault(Nnc_Ctx_t* ctx, const char* what)
{
    u8_t r = nnc_net_run(ctx);

    if ((r == FALSE) && (ctx->state == Nnc_State_Fault))
    {
        return 1;
    }
    printf("  [sched] 期望 Fault 但未发生: %s (ret=%u state=%d)\n", what, (u32_t)r, (int)ctx->state);
    return 0;
}

// 期望: net_run 返回 TRUE 且 state 仍 Ready
static int sc_expect_ok(Nnc_Ctx_t* ctx, const char* what)
{
    u8_t r = nnc_net_run(ctx);

    if ((r != FALSE) && (ctx->state == Nnc_State_Ready))
    {
        return 1;
    }
    printf("  [sched] 期望成功但失败: %s (ret=%u state=%d)\n", what, (u32_t)r, (int)ctx->state);
    return 0;
}

/*____________________ interface ______________________*/
u32_t net_test_schedule(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum)
{
    u32_t nFail = 0u;
    int ok;
    u32_t i;

    if (scMemA == NULL)
    {
        scMemA = (f32_t*)net_alloc64(sizeof(f32_t) * SC_CAP);
        scMemB = (f32_t*)net_alloc64(sizeof(f32_t) * SC_CAP);
        if ((scMemA == NULL) || (scMemB == NULL))
        {
            net_line(sum, "sched", "alloc", 0, "内存不足");
            return 1u;
        }
    }
#define SC_CASE(name_, cond_, fmt_)                                         \
    do                                                                      \
    {                                                                       \
        ok = (cond_) ? 1 : 0;                                               \
        net_line(sum, "sched", name_, ok, fmt_);                            \
        if (ok == 0)                                                        \
        {                                                                   \
            nFail++;                                                        \
        }                                                                   \
    } while (0)

    // ---- 入口与状态机
    SC_CASE("null_ctx", nnc_net_run(NULL) == FALSE, "NULL ctx 返回 FALSE");
    sc_setup_conv(ctx);
    ctx->opNum = 0u;
    SC_CASE("empty_table", sc_expect_ok(ctx, "空表"), "opNum=0 返回 TRUE 保持 Ready");
    sc_setup_conv(ctx);
    ctx->state = Nnc_State_Fault;
    SC_CASE("not_ready", (nnc_net_run(ctx) == FALSE), "非 Ready 状态拒绝执行");
    sc_setup_conv(ctx);
    ctx->opNum = NNC_MAX_OPS + 1u;
    SC_CASE("opNum_overflow", sc_expect_fault(ctx, "opNum 超限"), "opNum > NNC_MAX_OPS 置 Fault");
    sc_setup_conv(ctx);
    nnc_init_std(ctx);
    SC_CASE("reinit_recovers", (ctx->state == Nnc_State_Ready) && (ctx->opNum == 0u),
            "nnc_init 把 Fault/脏 ctx 复位为 Ready");
    {
        // Fault -> init -> 重新绑 buf 建表 -> 可正常运行 (init 会清 buf 的 data 指针, 须重绑)
        sc_setup_conv(ctx);
        ctx->state = Nnc_State_Fault;
        nnc_init_std(ctx);
        sc_setup_conv(ctx);
        SC_CASE("reinit_then_rerun", sc_expect_ok(ctx, "重建表后运行"), "Fault -> init -> 重绑 buf -> 重跑成功");
    }
    // 重复运行同一张表: 两次输出逐位相同
    sc_setup_conv(ctx);
    {
        f32_t first[64];
        u8_t r1 = nnc_net_run(ctx);
        u8_t same;

        memcpy(first, scMemB, sizeof(first));
        memset(scMemB, 0x5A, sizeof(f32_t) * SC_CAP);
        {
            u8_t r2 = nnc_net_run(ctx);

            same = (u8_t)(((r1 != FALSE) && (r2 != FALSE) &&
                           (memcmp(first, scMemB, sizeof(first)) == 0)) ? TRUE : FALSE);
        }
        SC_CASE("rerun_identical", same != FALSE, "同一张表连跑两次输出逐位相同");
    }

    // ---- 算子表错误: 每条都应 Fault, 且不读越界参数块
    sc_setup_conv(ctx);
    ctx->ops[0].op = (Nnc_OpId_t)99;
    SC_CASE("unknown_op", sc_expect_fault(ctx, "未知 op"), "op=99 置 Fault");
    sc_setup_conv(ctx);
    ctx->ops[0].param = NNC_MAX_CONV_PARAM;
    SC_CASE("param_oob_conv", sc_expect_fault(ctx, "conv param 越界"), "param >= NNC_MAX_CONV_PARAM 置 Fault");
    sc_setup_conv(ctx);
    ctx->ops[0].op = NNC_OP_VFE;
    ctx->ops[0].param = NNC_MAX_VFE_PARAM;
    SC_CASE("param_oob_vfe", sc_expect_fault(ctx, "vfe param 越界"), "param >= NNC_MAX_VFE_PARAM 置 Fault");
    sc_setup_conv(ctx);
    ctx->ops[0].op = NNC_OP_ATTENTION;
    ctx->ops[0].param = NNC_MAX_ATTN_PARAM;
    SC_CASE("param_oob_attn", sc_expect_fault(ctx, "attn param 越界"), "param >= NNC_MAX_ATTN_PARAM 置 Fault");
    sc_setup_conv(ctx);
    ctx->ops[0].op = NNC_OP_DECODE_NMS;
    ctx->ops[0].param = NNC_MAX_DEC_PARAM;
    SC_CASE("param_oob_dec", sc_expect_fault(ctx, "dec param 越界"), "param >= NNC_MAX_DEC_PARAM 置 Fault");
    sc_setup_conv(ctx);
    ctx->ops[0].op = NNC_OP_DECODE_NMS_ELLIPSE;
    ctx->ops[0].param = NNC_MAX_ELL_PARAM;
    SC_CASE("param_oob_ell", sc_expect_fault(ctx, "ell param 越界"), "param >= NNC_MAX_ELL_PARAM 置 Fault");
    sc_setup_conv(ctx);
    ctx->ops[0].op = NNC_OP_SPARSE_SUBM;
    ctx->ops[0].param = NNC_MAX_SPARSE_PARAM;
    SC_CASE("param_oob_sparse", sc_expect_fault(ctx, "sparse param 越界"), "param >= NNC_MAX_SPARSE_PARAM 置 Fault");
    sc_setup_conv(ctx);
    ctx->ops[0].in[0] = NNC_NUM_BUF + 3u;   // buf id 非法 (非 NONE 且越界)
    SC_CASE("in_buf_oob", sc_expect_fault(ctx, "输入 buf id 非法"), "in[0] >= NNC_NUM_BUF 置 Fault");
    sc_setup_conv(ctx);
    ctx->ops[0].in[1] = 200u;
    SC_CASE("in1_buf_oob", sc_expect_fault(ctx, "in[1] 非法"), "in[1] >= NNC_NUM_BUF 置 Fault");
    sc_setup_conv(ctx);
    ctx->ops[0].out = 250u;
    SC_CASE("out_buf_oob", sc_expect_fault(ctx, "out buf id 非法"), "out >= NNC_NUM_BUF 置 Fault");
    sc_setup_conv(ctx);
    ctx->ops[0].in[0] = NNC_BUF_NONE;       // conv 缺输入
    SC_CASE("missing_in", sc_expect_fault(ctx, "缺输入 buf"), "conv 的 in[0]=NONE 置 Fault");
    sc_setup_conv(ctx);
    ctx->buf[SC_BUF_A].data = NULL;         // 输入张量 data 为空
    SC_CASE("null_data", sc_expect_fault(ctx, "张量 data=NULL"), "in->data == NULL 置 Fault");
    sc_setup_conv(ctx);
    ctx->buf[SC_BUF_A].c = 7u;              // cin 与张量通道不符
    SC_CASE("cin_mismatch", sc_expect_fault(ctx, "cin 不符"), "in->c != p->cin 置 Fault");
    sc_setup_conv(ctx);
    ctx->buf[SC_BUF_B].cap = 15u;           // 容量不足 (4x4x4=64 > 15)
    SC_CASE("cap_too_small", sc_expect_fault(ctx, "容量不足"), "out->cap 小于推导形状 置 Fault");
    sc_setup_conv(ctx);
    ctx->buf[SC_BUF_B].cap = 0u;            // 旧用法: cap=0 以当前形状为容量 → 形状正确则通过
    SC_CASE("cap_zero_legacy", sc_expect_ok(ctx, "cap=0 旧用法"), "cap=0 时以当前 c*h*w 为容量, 形状正确则通过");

    // ---- Fault 之后不再执行: 第 2 个 op 不得改写其输出 buf
    sc_setup_conv(ctx);
    ctx->ops[0].param = NNC_MAX_CONV_PARAM;         // op0 Fault
    ctx->ops[1].op = NNC_OP_CONV2D;
    ctx->ops[1].in[0] = SC_BUF_A;
    ctx->ops[1].in[1] = NNC_BUF_NONE;
    ctx->ops[1].in[2] = NNC_BUF_NONE;
    ctx->ops[1].out = SC_BUF_B;
    ctx->ops[1].param = 0u;
    ctx->opNum = 2u;
    memset(scMemB, 0x3C, sizeof(f32_t) * SC_CAP);
    {
        u8_t r = nnc_net_run(ctx);
        int all = 1;

        for (i = 0u; i < (SC_CAP * 4u); i++)
        {
            if (((const unsigned char*)scMemB)[i] != 0x3Cu)
            {
                all = 0;
                break;
            }
        }
        SC_CASE("fault_stops_table", (r == FALSE) && (all != 0),
                "op0 Fault 后 op1 不执行, 其输出 buf 未被改写");
    }
    // ---- 重复 init 清掉 Fault
    nnc_init_std(ctx);
    SC_CASE("init_after_fault", ctx->state == Nnc_State_Ready, "Fault 后 nnc_init 恢复 Ready");
    return nFail;
}
