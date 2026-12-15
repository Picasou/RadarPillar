#include "nnc.h"
#include <string.h>
#ifdef NNC_TRACE
#include <stdio.h>
#endif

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
    nnc_geo_default(&ctx->geo);   // 单支旧包兼容: 未显式设几何时落到编译期默认
    // 阶段共享区容量缺省: pack/调用方 bind 前可覆盖 maxPillars (如 pack pillar 行)
    ctx->maxPillars = NNC_MAX_PILLARS_DEFAULT;
}

// buf 的有效容量: 调用方声明了 cap 就用 cap; 未声明 (cap==0, 旧用法) 则以当前形状的元素数为准,
// 此时推导出的形状必须与调用方填的形状一致, 与引入 cap 之前的行为相同
// f32 路径 cap 单位是元素; 量化路径 (dtype != 0) cap 单位是字节
static u64_t net_cap(const Nnc_Tensor_t* t)
{
    if (t->cap != 0u)
    {
        return (u64_t)t->cap;
    }
    return (u64_t)t->c * (u64_t)t->h * (u64_t)t->w;
}

// 量化整数卷积: 输入/输出同为量化档 {u8,s8,u16,s16}, 参数 dtype 须与张量档一致
static u8_t net_qconv(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, Nnc_Tensor_t* out, u32_t param,
                      Nnc_Workspace_t* ws)
{
    const Nnc_QConvParam_t* q = &ctx->param.qconv[param];

    if (!nnc_dtype_is_quant(in->dtype) || (out->dtype != in->dtype) || (ws->tile == NULL) ||
        (ws->capacity == 0u) || (q->dtype != nnc_tensor_qtype(in->dtype)))
    {
        return FALSE;
    }
    return nnc_qconv_run(q, in->data, (u8_t*)out->data, ws->tile, ws->capacity,
                         ws->positions, ws->channels, ws->reduction, 0u, 1u);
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
        if ((e->in[1] != NNC_BUF_NONE) && (e->in[1] != NNC_BUF_PILLAR) &&
            (e->in[1] < NNC_NUM_BUF))
        {
            in1 = &ctx->buf[e->in[1]];
        }
        if (e->out < NNC_NUM_BUF)
        {
            out = &ctx->buf[e->out];
        }
        // in[1] == NNC_BUF_PILLAR: 首层稀疏坐标由本帧 pillar 表生成, 不落张量 buf
        if (((e->in[0] != NNC_BUF_NONE) && (in0 == NULL)) ||
            ((e->in[1] != NNC_BUF_NONE) && (e->in[1] != NNC_BUF_PILLAR) && (in1 == NULL)) ||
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
                // out->h 填容量; 柱数运行时才知, 此处收紧为实际 pillarNum 供下游取用;
                // attention 行容量挡在 NNC_ATTN_MAX_M: 柱数超限时直接 Fault (与旧行为一致)
                if ((in0 == NULL) || (out == NULL) || (out->data == NULL) ||
                    (out->c != ctx->param.vfe[e->param].cout) ||
                    ((u64_t)ctx->pillarNum * (u64_t)out->c > net_cap(out)) ||
                    (ctx->pillarNum > NNC_ATTN_MAX_M))
                {
                    ok = FALSE;
                    break;
                }
                out->h = ctx->pillarNum;
                out->w = 1u;
                ok = nnc_vfe(&ctx->ws, in0->data, ctx->pillar, ctx->pillarNum,
                             &ctx->param.vfe[e->param], &ctx->geo, out->data);
                break;
            case NNC_OP_ATTENTION:
                if ((in0 == NULL) || (in0->c != ctx->param.attn[e->param].d))
                {
                    ok = FALSE;
                    break;
                }
                ok = nnc_attention(&ctx->ws, in0->data, in0->h, &ctx->param.attn[e->param]);
                break;
            case NNC_OP_SCATTER:
                if ((in0 == NULL) || (out == NULL) || (in0->c != out->c))
                {
                    ok = FALSE;
                    break;
                }
                ok = nnc_scatter(ctx, ctx->pillar, ctx->pillarNum, in0->data, out);
                break;
            case NNC_OP_SCATTER_U8:
                // 融合 Scatter+Quantize: f32 特征 → u8 填图, Q 参数在 out 张量上
                if ((in0 == NULL) || (out == NULL) || (in0->dtype != NNC_DTYPE_F32) ||
                    (out->dtype != NNC_DTYPE_U8) || (in0->c != out->c) ||
                    (out->c != NNC_SPATIAL_C) || (out->h != ctx->geo.gridY) ||
                    (out->w != ctx->geo.gridX))
                {
                    ok = FALSE;
                    break;
                }
                ok = nnc_scatter_quant(ctx, ctx->pillar, ctx->pillarNum, in0->data, out);
                break;
            case NNC_OP_CONV2D:
            case NNC_OP_CONVTRANSPOSE2D:
            {
                // 输出形状由输入与层参数推导后回写 out; 调用方只需按 cap 给足容量
                const Nnc_ConvParam_t* p = &ctx->param.conv[e->param];
                u32_t hout;
                u32_t wout;
                u64_t need;
                u8_t quant;

                if ((in0 == NULL) || (out == NULL) || (out->data == NULL))
                {
                    ok = FALSE;
                    break;
                }
                // 输入为量化 tensor 时走整数卷积, 几何取自量化参数; 否则沿用 FP32 路径
                // (e->param 上限已在循环开头对 Conv 类 op 校验)
                quant = (u8_t)(in0->dtype != NNC_DTYPE_F32);
                if (quant != 0u)
                {
                    const Nnc_QConvParam_t* q = &ctx->param.qconv[e->param];

                    if (q->transposed != 0u)
                    {
                        hout = in0->h * q->k;
                        wout = in0->w * q->k;
                    }
                    else
                    {
                        hout = nnc_conv_out_size(in0->h, q->k, q->stride, q->pad);
                        wout = nnc_conv_out_size(in0->w, q->k, q->stride, q->pad);
                    }
                    need = (u64_t)q->cout * (u64_t)hout * (u64_t)wout;
                    if ((hout == 0u) || (wout == 0u) || (need > net_cap(out)) ||
                        (in0->c != q->cin) || (out->c != q->cout))
                    {
                        ok = FALSE;
                        break;
                    }
                    out->h = hout;
                    out->w = wout;
                    ok = net_qconv(ctx, in0, out, e->param, &ctx->ws);
                    break;
                }
                if (in0->c != p->cin)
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
                    ok = nnc_conv2d(&ctx->ws, in0, out, p);
                }
                else
                {
                    ok = nnc_convtranspose2d(&ctx->ws, in0, out, p);
                }
                break;
            }
            case NNC_OP_QUANTIZE:
                if ((in0 == NULL) || (out == NULL))
                {
                    ok = FALSE;
                    break;
                }
                out->c = in0->c;
                out->h = in0->h;
                out->w = in0->w;
                ok = nnc_quantize(ctx, in0, out);
                break;
            case NNC_OP_DEQUANTIZE:
                if ((in0 == NULL) || (out == NULL))
                {
                    ok = FALSE;
                    break;
                }
                out->c = in0->c;
                out->h = in0->h;
                out->w = in0->w;
                ok = nnc_dequantize(ctx, in0, out);
                break;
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
                // 容量口径与 dtype 一致: f32 沿用元素数 (同原路径), u8 按字节
                need = (u64_t)totalC * (u64_t)list[0]->h * (u64_t)list[0]->w;
                if (need > net_cap(out))
                {
                    ok = FALSE;
                    break;
                }
                out->c = totalC;    // 形状回写; 各输入 h/w 一致性由 nnc_concat 校验
                out->h = list[0]->h;
                out->w = list[0]->w;
                // 量化 Concat: 各输入按离线参数对齐到输出 scale
                if (nnc_dtype_is_quant(out->dtype))
                {
                    const Nnc_QConcatParam_t* qc = &ctx->param.qconcat[i];

                    ok = nnc_concat_quant(ctx, list, num, out, qc->mult, qc->shift);
                }
                else
                {
                    ok = nnc_concat(ctx, list, num, out);
                }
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
                if ((in0 == NULL) || (in0->w != 2u) || (in0->h > ctx->sparseRows))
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
                rule.outCap = ctx->sparseRows;
                rule.numPerLoc = ctx->sparseNumPerLoc;
                rule.pair = ctx->sparsePair;
                rule.pairCap = ctx->sparsePairCap;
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
                // 输入为量化档时走整型稀疏核 (f32 路径零改动, 分支互斥)
                u8_t quant = (u8_t)((in0 != NULL) && nnc_dtype_is_quant(in0->dtype));

                // 特征 (num,C) 用 {c=C,h=num,w=1} 表示; 行数以特征张量为准
                // out 的容量按 cap (或旧用法下当前形状的元素数, 均为逻辑元素) 折算成可容纳的行数
                if ((in0 == NULL) || (out == NULL) || (out->data == NULL) || (in0->w != 1u) ||
                    (in0->h > ctx->sparseRows) ||
                    ((net_cap(out) / (u64_t)sp->cout) < (u64_t)ctx->sparseRows))
                {
                    ok = FALSE;
                    break;
                }
                out->c = sp->cout;   // 形状 {cout, numOut, 1} 由 net_run 回写, 调用方只给容量
                out->w = 1u;
                if (e->in[1] == NNC_BUF_PILLAR)
                {
                    // 首层: 行序与坐标取本帧 pillar 表 (首现序, 与 spconv 输入 indices 同序)
                    u32_t m;

                    // 空支 (本帧无点/无柱) 合法: 0 柱与 0 行自洽, 后续稀疏层与 ToDense 均按 0 行
                    // 产出全零稠密图, 与 PyTorch backbone 的 features.numel()==0 早返回一致。
                    // 仅要求柱数与特征行数一致, 且不超运行期行上限。
                    if ((ctx->pillarNum != in0->h) || (ctx->pillarNum > ctx->sparseRows))
                    {
                        ok = FALSE;
                        break;
                    }
                    for (m = 0u; m < ctx->pillarNum; m++)
                    {
                        ctx->sparseCoordBuf[ctx->sparseSel ^ 1u][m * 2u] =
                            (u16_t)ctx->pillar[m].x;
                        ctx->sparseCoordBuf[ctx->sparseSel ^ 1u][m * 2u + 1u] =
                            (u16_t)ctx->pillar[m].y;
                    }
                }
                else if (in1 != NULL)
                {
                    // 显式坐标: 拷入本层输入槽, 后续层自动继承
                    if ((in1->w != 2u) || (in1->h != in0->h) || (in1->data == NULL) ||
                        (in1->h > ctx->sparseRows))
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
                if (quant != 0u)
                {
                    // 整型路径: 参数在 qsparse 同槽位, 输入/输出均为同档量化张量
                    const Nnc_QSparseParam_t* qp = &ctx->param.qsparse[e->param];
                    Nnc_QConvParam_t cq;
                    u32_t qdt = nnc_tensor_qtype(in0->dtype);

                    if (!nnc_dtype_is_quant(out->dtype) || (out->dtype != in0->dtype) ||
                        (qp->wgt == NULL) || (qp->bias == NULL) || (qp->multiplier == NULL) ||
                        (qp->shift == NULL) || (qp->dtype != qdt) ||
                        ((e->op == NNC_OP_SPARSE_SUBM) ? (sp->subm != 1u) : (sp->subm != 0u)))
                    {
                        ok = FALSE;
                        break;
                    }
                    memset(&cq, 0, sizeof(cq));
                    cq.cin = qp->cin;
                    cq.cout = qp->cout;
                    cq.h = qp->h;
                    cq.w = qp->w;
                    cq.k = qp->k;
                    cq.stride = qp->s;
                    cq.pad = qp->pad;
                    cq.relu = qp->relu;
                    cq.signedInput = 0u;
                    cq.dtype = qdt;
                    cq.zeroPoint = in0->zeroPoint;
                    cq.outZeroPoint = out->zeroPoint;
                    cq.weight = qp->wgt;
                    cq.bias = qp->bias;
                    cq.multiplier = qp->multiplier;
                    cq.shift = qp->shift;
                    ok = nnc_qsparse_conv_run(ctx, &cq, in0->data,
                                              ctx->sparseCoordBuf[ctx->sparseSel ^ 1u],
                                              in0->h, out->data,
                                              ctx->sparseCoordBuf[ctx->sparseSel],
                                              ctx->sparseRows, &numOut, (u32_t)sp->subm);
                }
                else
                {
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
                    // 公共入口做架构分派 (aarch64 NEON / 其余 ref), 并校验 op 与参数块一致
                    if (e->op == NNC_OP_SPARSE_SUBM)
                    {
                        ok = nnc_sparse_subm(ctx, in0->data,
                                             ctx->sparseCoordBuf[ctx->sparseSel ^ 1u], in0->h,
                                             &cp, out->data, ctx->sparseCoordBuf[ctx->sparseSel],
                                             ctx->sparseRows, &numOut);
                    }
                    else
                    {
                        ok = nnc_sparse_strided(ctx, in0->data,
                                                ctx->sparseCoordBuf[ctx->sparseSel ^ 1u], in0->h,
                                                &cp, out->data,
                                                ctx->sparseCoordBuf[ctx->sparseSel],
                                                ctx->sparseRows, &numOut);
                    }
                }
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
                const Nnc_SparseParam_t* sp = &ctx->param.sparse[e->param];
                const u16_t* coords;
                u32_t num;
                u8_t quant = (u8_t)((in0 != NULL) && nnc_dtype_is_quant(in0->dtype));

                if ((in0 == NULL) || (out == NULL))
                {
                    ok = FALSE;
                    break;
                }
                // 继承时行数: 稀疏→稠密取特征行数, 稠密→稀疏取前序层行数
                num = (e->op == NNC_OP_SPARSE_TO_DENSE) ? in0->h : ctx->sparseNum;
                if (in1 != NULL)
                {
                    if ((in1->w != 2u) || (in1->data == NULL) || (in1->h > ctx->sparseRows) ||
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
                    // 稀疏 → 稠密: 目标画布优先取本层参数 (pack 的 slayer gridH/gridW 即输出 H/W);
                    // 参数未填 (旧直调用法) 时沿用调用方预置的 out->h/w. 容量按最终画布校验, c 回写.
                    // 坐标链保留: spconv 的 dense() 是纯视图, 稀疏主干可在同一张量上继续
                    // (SparseBaseBEVBackbone 逐 block 取 stage 输出后稀疏块仍串接).
                    // 量化档: net_cap 为逻辑元素容量 (与 f32/u8/16 位同口径)
                    u32_t oh = (sp->h != 0u) ? sp->h : out->h;
                    u32_t ow = (sp->w != 0u) ? sp->w : out->w;
                    u64_t capElems = net_cap(out);

                    if ((in0->w != 1u) || (in0->h > ctx->sparseRows) || (out->data == NULL) ||
                        (oh == 0u) || (ow == 0u) || (quant != 0u && out->dtype != in0->dtype) ||
                        ((u64_t)in0->c * oh * ow > capElems))
                    {
                        ok = FALSE;
                        break;
                    }
                    out->h = oh;
                    out->w = ow;
                    out->c = in0->c;
                    // 量化档: dtype 保持 (u8 稀疏 ↔ u8 稠密), 空格写输出 zp; f32 路径零改动
                    ok = (quant != 0u) ? nnc_sparse_to_dense_quant(ctx, in0->data, coords, num,
                                                                   out)
                                       : nnc_sparse_to_dense(ctx, in0->data, coords, num, out);
                    if ((ok != FALSE) && (quant != 0u))
                    {
                        out->scale = in0->scale;
                    }
                }
                else
                {
                    // 稠密 → 稀疏: 形状 {c=in->c, num, 1} 由 net_run 回写; 量化档同容量口径
                    u64_t capElems = net_cap(out);

                    if ((out->data == NULL) || ((quant != 0u) && (out->dtype != in0->dtype)) ||
                        ((u64_t)num * (u64_t)in0->c > capElems))
                    {
                        ok = FALSE;
                        break;
                    }
                    // 量化档: dtype 保持
                    ok = (quant != 0u) ? nnc_sparse_from_dense_quant(ctx, in0, coords, num,
                                                                     (void*)out->data)
                                       : nnc_sparse_from_dense(ctx, in0, coords, num, out->data);
                    if (ok != FALSE)
                    {
                        out->c = in0->c;
                        out->h = num;
                        out->w = 1u;
                        if (quant != 0u)
                        {
                            out->scale = in0->scale;
                            out->zeroPoint = in0->zeroPoint;
                        }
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
        if ((ok != FALSE) && (ctx->hook != NULL))
        {
            ctx->hook(ctx->hookArg, i);   // 测试侧 dump: 必须在下一 op 覆写 arena 前取走
        }
    }

    if (ok == FALSE)
    {
#ifdef NNC_TRACE
        fprintf(stderr, "net_run fail i=%u\n", i);
#endif
        ctx->state = Nnc_State_Fault;
    }
    return ok;
}
