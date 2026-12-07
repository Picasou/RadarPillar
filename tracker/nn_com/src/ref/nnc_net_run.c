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

// buf 的有效容量: 调用方声明了 cap 就用 cap; 未声明 (cap==0, 旧用法) 则以当前形状的元素数为准,
// 此时推导出的形状必须与调用方填的形状一致, 与引入 cap 之前的行为相同
static u64_t net_cap(const Nnc_Tensor_t* t)
{
    if (t->cap != 0u)
    {
        return (u64_t)t->cap;
    }
    return (u64_t)t->c * (u64_t)t->h * (u64_t)t->w;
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
    // 稀疏层间状态每次运行都复位: 坐标双缓冲从槽 0 写出, 无前序坐标
    ctx->sparseSel = 0u;
    ctx->sparseHasCoord = 0u;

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
        if ((e->op == NNC_OP_DECODE_NMS_ELLIPSE) && (e->param >= NNC_MAX_ELL_PARAM))
        {
            ok = FALSE;
            break;
        }
        if (((e->op == NNC_OP_SPARSE_BUILD) || (e->op == NNC_OP_SPARSE_SUBM) ||
             (e->op == NNC_OP_SPARSE_STRIDED) || (e->op == NNC_OP_SPARSE_TO_DENSE) ||
             (e->op == NNC_OP_SPARSE_FROM_DENSE)) && (e->param >= NNC_MAX_SPARSE_PARAM))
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
                // out->h 填容量; 柱数运行时才知, 此处收紧为实际 pillarNum 供下游取用
                if ((in0 == NULL) || (out == NULL) || (out->data == NULL) ||
                    (out->c != ctx->param.vfe[e->param].cout) ||
                    ((u64_t)ctx->pillarNum * (u64_t)out->c > net_cap(out)))
                {
                    ok = FALSE;
                    break;
                }
                out->h = ctx->pillarNum;
                out->w = 1u;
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
            case NNC_OP_CONVTRANSPOSE2D:
            {
                // 输出形状由输入与层参数推导后回写 out; 调用方只需按 cap 给足容量
                const Nnc_ConvParam_t* p = &ctx->param.conv[e->param];
                u32_t hout;
                u32_t wout;
                u64_t need;

                if ((in0 == NULL) || (out == NULL) || (out->data == NULL) || (in0->c != p->cin))
                {
                    ok = FALSE;
                    break;
                }
                if (e->op == NNC_OP_CONV2D)
                {
                    hout = nnc_conv_out_size(in0->h, p->k, p->s, p->prepad + p->pad);
                    wout = nnc_conv_out_size(in0->w, p->k, p->s, p->prepad + p->pad);
                }
                else
                {
                    hout = in0->h * p->k;   // 本库 convtranspose 只覆盖 k == s, 块间不重叠
                    wout = in0->w * p->k;
                }
                need = (u64_t)p->cout * (u64_t)hout * (u64_t)wout;
                if ((hout == 0u) || (wout == 0u) || (need > net_cap(out)))
                {
                    ok = FALSE;
                    break;
                }
                out->c = p->cout;
                out->h = hout;
                out->w = wout;
                if (e->op == NNC_OP_CONV2D)
                {
                    ok = nnc_conv2d(ctx, in0, out, p);
                }
                else
                {
                    ok = nnc_convtranspose2d(ctx, in0, out, p);
                }
                break;
            }
            case NNC_OP_ADD:
                ok = nnc_add(ctx, in0, in1, out);
                break;
            case NNC_OP_CONCAT:
            {
                const Nnc_Tensor_t* list[3];
                u32_t num = 0u;
                u32_t b;
                u32_t totalC = 0u;
                u64_t need;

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
                    totalC += list[num]->c;
                    num++;
                }
                if ((out == NULL) || (out->data == NULL) || (num == 0u) ||
                    (list[0]->h == 0u) || (list[0]->w == 0u))
                {
                    ok = FALSE;
                    break;
                }
                need = (u64_t)totalC * (u64_t)list[0]->h * (u64_t)list[0]->w;
                if (need > net_cap(out))
                {
                    ok = FALSE;
                    break;
                }
                out->c = totalC;    // 形状回写; 各输入 h/w 一致性由 nnc_concat 校验
                out->h = list[0]->h;
                out->w = list[0]->w;
                ok = nnc_concat(ctx, list, num, out);
                break;
            }
            case NNC_OP_DECODE_NMS:
                ok = nnc_decode_nms(ctx, in0, &ctx->param.dec[e->param], ctx->det, &ctx->detNum);
                break;
            case NNC_OP_DECODE_NMS_ELLIPSE:
                ok = nnc_decode_nms_ellipse(ctx, in0, &ctx->param.ell[e->param], ctx->det,
                                            &ctx->detNum);
                break;
            case NNC_OP_SPARSE_BUILD:
            {
                Nnc_SparseBuildParam_t bp;
                Nnc_SparseRule_t rule;
                const Nnc_SparseParam_t* sp = &ctx->param.sparse[e->param];

                // 旁路算子: 只产出规则表与规范序坐标, 不参与坐标链传递 (规范序与特征行序无关)
                if ((in0 == NULL) || (in0->w != 2u) || (in0->h > NNC_SPARSE_ROWS_MAX))
                {
                    ok = FALSE;
                    break;
                }
                bp.h = sp->h;
                bp.w = sp->w;
                bp.k = sp->k;
                bp.s = sp->s;
                bp.pad = sp->pad;
                bp.subm = sp->subm;
                rule.outCoords = ctx->sparseCoordBuf[ctx->sparseSel];
                rule.outCap = NNC_SPARSE_ROWS_MAX;
                rule.numPerLoc = ctx->sparseNumPerLoc;
                rule.pair = ctx->sparsePair;
                rule.pairCap = NNC_SPARSE_PAIR_MAX;
                rule.pairOff = ctx->sparsePairOff;
                rule.numOut = 0u;
                ok = nnc_sparse_build(ctx, (const u16_t*)in0->data, in0->h, &bp, &rule);
                break;
            }
            case NNC_OP_SPARSE_SUBM:
            case NNC_OP_SPARSE_STRIDED:
            {
                const Nnc_SparseParam_t* sp = &ctx->param.sparse[e->param];
                u32_t numOut = 0u;
                Nnc_SparseConvParam_t cp;

                // 特征 (num,C) 用 {c=C,h=num,w=1} 表示; 行数以特征张量为准
                // out 的容量按 cap (或旧用法下当前形状的元素数) 折算成可容纳的行数
                if ((in0 == NULL) || (out == NULL) || (out->data == NULL) || (in0->w != 1u) ||
                    (in0->h > NNC_SPARSE_ROWS_MAX) ||
                    ((net_cap(out) / (u64_t)sp->cout) < NNC_SPARSE_ROWS_MAX))
                {
                    ok = FALSE;
                    break;
                }
                out->c = sp->cout;   // 形状 {cout, numOut, 1} 由 net_run 回写, 调用方只给容量
                out->w = 1u;
                if (in1 != NULL)
                {
                    // 显式坐标: 拷入本层输入槽, 后续层自动继承
                    if ((in1->w != 2u) || (in1->h != in0->h) || (in1->data == NULL) ||
                        (in1->h > NNC_SPARSE_ROWS_MAX))
                    {
                        ok = FALSE;
                        break;
                    }
                    memcpy(ctx->sparseCoordBuf[ctx->sparseSel ^ 1u], in1->data,
                           sizeof(u16_t) * 2u * in1->h);
                }
                else if ((ctx->sparseHasCoord == 0u) || (ctx->sparseNum != in0->h))
                {
                    ok = FALSE;   // 无前序坐标可继承, 或行数与前序层不符
                    break;
                }
                cp.cin = sp->cin;
                cp.cout = sp->cout;
                cp.h = sp->h;
                cp.w = sp->w;
                cp.k = sp->k;
                cp.s = sp->s;
                cp.pad = sp->pad;
                cp.relu = sp->relu;
                cp.subm = sp->subm;
                cp.wgt = sp->wgt;
                cp.bias = sp->bias;
                ok = nnc_sparse_conv_ref(ctx, in0->data, ctx->sparseCoordBuf[ctx->sparseSel ^ 1u],
                                         in0->h, &cp, out->data, ctx->sparseCoordBuf[ctx->sparseSel],
                                         NNC_SPARSE_ROWS_MAX, &numOut);
                if (ok != FALSE)
                {
                    // 输出行数回写张量, 下一层以 in->h 取行数; 坐标链翻转
                    out->h = numOut;
                    out->w = 1u;
                    ctx->sparseSel ^= 1u;
                    ctx->sparseHasCoord = 1u;
                    ctx->sparseNum = numOut;
                }
                break;
            }
            case NNC_OP_SPARSE_TO_DENSE:
            case NNC_OP_SPARSE_FROM_DENSE:
            {
                // 稀疏 ↔ 稠密互转: 行数与坐标来源同稀疏卷积 (显式 in[1] 或继承前序层)
                const u16_t* coords;
                u32_t num;

                if ((in0 == NULL) || (out == NULL))
                {
                    ok = FALSE;
                    break;
                }
                // 继承时行数: 稀疏→稠密取特征行数, 稠密→稀疏取前序层行数
                num = (e->op == NNC_OP_SPARSE_TO_DENSE) ? in0->h : ctx->sparseNum;
                if (in1 != NULL)
                {
                    if ((in1->w != 2u) || (in1->data == NULL) || (in1->h > NNC_SPARSE_ROWS_MAX) ||
                        ((e->op == NNC_OP_SPARSE_TO_DENSE) && (in1->h != in0->h)))
                    {
                        ok = FALSE;
                        break;
                    }
                    memcpy(ctx->sparseCoordBuf[ctx->sparseSel ^ 1u], in1->data,
                           sizeof(u16_t) * 2u * in1->h);
                    num = in1->h;
                }
                else if (ctx->sparseHasCoord == 0u)
                {
                    ok = FALSE;   // 无前序坐标可继承
                    break;
                }
                else if ((e->op == NNC_OP_SPARSE_TO_DENSE) && (ctx->sparseNum != in0->h))
                {
                    ok = FALSE;   // 特征行数与前序层不符
                    break;
                }
                coords = ctx->sparseCoordBuf[ctx->sparseSel ^ 1u];
                if (e->op == NNC_OP_SPARSE_TO_DENSE)
                {
                    // 稀疏 → 稠密: out 的 h/w 须由调用方给成目标网格 (无法推导), c 回写;
                    // 之后不再是稀疏张量, 坐标链作废
                    if ((in0->w != 1u) || (in0->h > NNC_SPARSE_ROWS_MAX) || (out->data == NULL) ||
                        (out->h == 0u) || (out->w == 0u))
                    {
                        ok = FALSE;
                        break;
                    }
                    out->c = in0->c;
                    ok = nnc_sparse_to_dense(ctx, in0->data, coords, num, out);
                    if (ok != FALSE)
                    {
                        ctx->sparseHasCoord = 0u;
                    }
                }
                else
                {
                    // 稠密 → 稀疏: 形状 {c=in->c, num, 1} 由 net_run 回写
                    if ((out->data == NULL) ||
                        ((u64_t)num * (u64_t)in0->c > net_cap(out)))
                    {
                        ok = FALSE;
                        break;
                    }
                    ok = nnc_sparse_from_dense(ctx, in0, coords, num, out->data);
                    if (ok != FALSE)
                    {
                        out->c = in0->c;
                        out->h = num;
                        out->w = 1u;
                        ctx->sparseHasCoord = 1u;
                        ctx->sparseNum = num;
                    }
                }
                break;
            }
            default:
                ok = FALSE;  // 未知 op
                break;
        }
    }

    if (ok == FALSE)
    {
        ctx->state = Nnc_State_Fault;
    }
    return ok;
}
