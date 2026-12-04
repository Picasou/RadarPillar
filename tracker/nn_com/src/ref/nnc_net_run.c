#include "nnc.h"
#include <string.h>

// net_run: 上下文初始化与算子表顺序调度

/*____________________ function _____________________*/
void nnc_init(Nnc_Ctx_t* ctx)
{
    if (ctx == NULL)
    {
        return;
    }
    memset(ctx, 0, sizeof(Nnc_Ctx_t));
    ctx->state = Nnc_State_Ready;
}

/*____________________ interface ______________________*/
u8_t nnc_net_run(Nnc_Ctx_t* ctx)
{
    u32_t i;
    u8_t ok = TRUE;

    if (ctx == NULL)
    {
        return FALSE;
    }
    if (ctx->state != Nnc_State_Ready)
    {
        return FALSE;
    }
    if (ctx->opNum > NNC_MAX_OPS)
    {
        ctx->state = Nnc_State_Fault;
        return FALSE;
    }

    for (i = 0u; (i < ctx->opNum) && (ok != FALSE); i++)
    {
        const Nnc_OpEntry_t* e = &ctx->ops[i];
        const Nnc_Tensor_t* in0 = NULL;
        const Nnc_Tensor_t* in1 = NULL;
        Nnc_Tensor_t* out = NULL;

        if ((e->in[0] != NNC_BUF_NONE) && (e->in[0] < NNC_NUM_BUF))
        {
            in0 = &ctx->buf[e->in[0]];
        }
        if ((e->in[1] != NNC_BUF_NONE) && (e->in[1] < NNC_NUM_BUF))
        {
            in1 = &ctx->buf[e->in[1]];
        }
        if (e->out < NNC_NUM_BUF)
        {
            out = &ctx->buf[e->out];
        }
        if (((e->in[0] != NNC_BUF_NONE) && (in0 == NULL)) ||
            ((e->in[1] != NNC_BUF_NONE) && (in1 == NULL)) ||
            ((e->out != NNC_BUF_NONE) && (out == NULL)))
        {
            ok = FALSE;
            break;
        }
        if (((e->op == NNC_OP_CONV2D) || (e->op == NNC_OP_CONVTRANSPOSE2D)) &&
            (e->param >= NNC_MAX_CONV_PARAM))
        {
            ok = FALSE;
            break;
        }
        if ((e->op == NNC_OP_VFE) && (e->param >= NNC_MAX_VFE_PARAM))
        {
            ok = FALSE;
            break;
        }
        if ((e->op == NNC_OP_ATTENTION) && (e->param >= NNC_MAX_ATTN_PARAM))
        {
            ok = FALSE;
            break;
        }
        if ((e->op == NNC_OP_DECODE_NMS) && (e->param >= NNC_MAX_DEC_PARAM))
        {
            ok = FALSE;
            break;
        }

        switch (e->op)
        {
            case NNC_OP_PILLARIZE:
                if ((in0 == NULL) || (in0->w != 6u))
                {
                    ok = FALSE;
                    break;
                }
                ok = nnc_pillarize(ctx, in0->data, in0->h, ctx->pillar, &ctx->pillarNum);
                break;
            case NNC_OP_VFE:
                if ((in0 == NULL) || (out == NULL) ||
                    (out->c != ctx->param.vfe[e->param].cout) || (out->h != ctx->pillarNum))
                {
                    ok = FALSE;
                    break;
                }
                ok = nnc_vfe(ctx, in0->data, ctx->pillar, ctx->pillarNum,
                             &ctx->param.vfe[e->param], out->data);
                break;
            case NNC_OP_ATTENTION:
                if ((in0 == NULL) || (in0->c != ctx->param.attn[e->param].d))
                {
                    ok = FALSE;
                    break;
                }
                ok = nnc_attention(ctx, in0->data, in0->h, &ctx->param.attn[e->param]);
                break;
            case NNC_OP_SCATTER:
                if ((in0 == NULL) || (out == NULL) || (in0->c != out->c))
                {
                    ok = FALSE;
                    break;
                }
                ok = nnc_scatter(ctx, ctx->pillar, ctx->pillarNum, in0->data, out);
                break;
            case NNC_OP_CONV2D:
                ok = nnc_conv2d(ctx, in0, out, &ctx->param.conv[e->param]);
                break;
            case NNC_OP_CONVTRANSPOSE2D:
                ok = nnc_convtranspose2d(ctx, in0, out, &ctx->param.conv[e->param]);
                break;
            case NNC_OP_ADD:
                ok = nnc_add(ctx, in0, in1, out);
                break;
            case NNC_OP_CONCAT:
            {
                const Nnc_Tensor_t* list[3];
                u32_t num = 0u;
                u32_t b;

                for (b = 0u; b < 3u; b++)
                {
                    if (e->in[b] == NNC_BUF_NONE)
                    {
                        break;
                    }
                    if (e->in[b] >= NNC_NUM_BUF)
                    {
                        num = 0u;
                        break;
                    }
                    list[num] = &ctx->buf[e->in[b]];
                    num++;
                }
                ok = nnc_concat(ctx, list, num, out);
                break;
            }
            case NNC_OP_DECODE_NMS:
                ok = nnc_decode_nms(ctx, in0, &ctx->param.dec[e->param], ctx->det, &ctx->detNum);
                break;
            default:
                ok = FALSE;  // 稀疏算子属第 3 步, 本轮不调度
                break;
        }
    }

    if (ok == FALSE)
    {
        ctx->state = Nnc_State_Fault;
    }
    return ok;
}
