#include "nnc_net_test.h"

// 单帧整网: buf 分配 / 帧 meta 解析 / 分段跑 net_run 并在节点处对拍

// 分节注释恢复 (与库内文件风格一致)
/*____________________ function _____________________*/
// 解析 frame_<id>.meta 的 node 行
u8_t net_frame_meta(const Nnc_Meta_t* fm, Nnc_FrameMeta_t* out)
{
    u32_t i;
    u32_t n = 0u;

    memset(out, 0, sizeof(Nnc_FrameMeta_t));
    for (i = 0u; i < fm->n; i++)
    {
        if (strcmp(fm->key[i], "node") != 0)
        {
            continue;
        }
        if (n >= NET_NODE_MAX)
        {
            return FALSE;   // 节点数超出容量
        }
        // line: "<name> <off> <c> <h> <w>" → val = [0(name), off, c, h, w]
        if ((fm->nVal[i] != 5u) || (fm->line[i][0] == '\0'))
        {
            return FALSE;
        }
        {
            char* sp = strchr(fm->line[i], ' ');

            if (sp == NULL)
            {
                return FALSE;
            }
            *sp = '\0';
            // off/c/h/w 须非负: 负数转 size_t/u32 会回绕, 让下游按 off+size 做的长度校验失效
            if ((fm->val[i][1] < 0.0) || (fm->val[i][2] < 0.0) || (fm->val[i][3] < 0.0) ||
                (fm->val[i][4] < 0.0))
            {
                return FALSE;
            }
            snprintf(out->node[n].name, sizeof(out->node[n].name), "%.31s", fm->line[i]);
            out->node[n].off = (size_t)fm->val[i][1];
            out->node[n].c = (u32_t)fm->val[i][2];
            out->node[n].h = (u32_t)fm->val[i][3];
            out->node[n].w = (u32_t)fm->val[i][4];
            if (strcmp(out->node[n].name, "logits") == 0)
            {
                out->logitsOff = (u32_t)out->node[n].off;
                out->logitsH = out->node[n].h;
                out->logitsW = out->node[n].w;
            }
        }
        n++;
    }
    out->nNodes = n;
    {
        s32_t r = net_meta_find(fm, "n_dets", 0u);

        if (r < 0)
        {
            return FALSE;
        }
        out->nDets = (u32_t)fm->val[r][0];
    }
    return (n > 0u) ? TRUE : FALSE;
}

/*____________________ interface ______________________*/
// 整网各 buf 的容量 (元素数), 下标即 buf id; buf 0 是点云 (外部数据, 不分配)
static const u32_t netBufCap[NNC_NUM_BUF] = {
    0u, NET_CAP_FEAT, NET_CAP_SCATTER, NET_CAP_B0, NET_CAP_B0, NET_CAP_B0,
    NET_CAP_B1, NET_CAP_B1, NET_CAP_B2, NET_CAP_B2, NET_CAP_DB0, NET_CAP_DB1,
    NET_CAP_DB2, NET_CAP_CAT, NET_CAP_LOGITS, NET_CAP_HSH,
};
static f32_t* netBufMem[NNC_NUM_BUF];   // 只分配一次, nnc_init 后重绑
#define NET_GUARD_WORDS 16             // 每个 buf 尾部 16 个 f32 的越界写守卫
#define NET_GUARD_VAL   1.2345e30f

void net_bufs_free(void)
{
    u32_t i;

    for (i = 1u; i < NNC_NUM_BUF; i++)
    {
        free(netBufMem[i]);
        netBufMem[i] = NULL;
    }
}

// 校验所有 buf 的尾部守卫: 任一被改写说明库发生了越界写, 返回被破坏的 buf 数
u32_t net_check_guards(void)
{
    u32_t i;
    u32_t bad = 0u;

    for (i = 1u; i < NNC_NUM_BUF; i++)
    {
        if (netBufMem[i] == NULL)
        {
            continue;
        }
        {
            const f32_t* g = &netBufMem[i][netBufCap[i]];
            u32_t k;

            for (k = 0u; k < NET_GUARD_WORDS; k++)
            {
                if (g[k] != NET_GUARD_VAL)
                {
                    bad++;
                    break;
                }
            }
        }
    }
    return bad;
}

// 给 ctx 的各 buf 绑定数据内存与容量 (nnc_init 之后调用; 首次调用时分配)
u8_t net_alloc_bufs(Nnc_Ctx_t* ctx)
{
    u32_t i;

    for (i = 1u; i < NNC_NUM_BUF; i++)
    {
        if (netBufMem[i] == NULL)
        {
            // 多分配 NET_GUARD_WORDS 个 f32 并填守卫, 用来发现越界写
            netBufMem[i] = (f32_t*)net_alloc64(sizeof(f32_t) * (netBufCap[i] + NET_GUARD_WORDS));
            if (netBufMem[i] == NULL)
            {
                return FALSE;
            }
            {
                u32_t k;

                for (k = 0u; k < NET_GUARD_WORDS; k++)
                {
                    netBufMem[i][netBufCap[i] + k] = NET_GUARD_VAL;
                }
            }
        }
        ctx->buf[i].data = netBufMem[i];
        ctx->buf[i].cap = netBufCap[i];
        ctx->buf[i].c = 0u;
        ctx->buf[i].h = 0u;
        ctx->buf[i].w = 0u;
    }
    // VFE 输出 (32,M): 调用方填容量形状, net_run 运行时收紧为实际柱数
    ctx->buf[NET_BUF_FEAT].c = NNC_VFE_OUT;
    ctx->buf[NET_BUF_FEAT].h = NNC_MAX_PILLARS;
    ctx->buf[NET_BUF_FEAT].w = 1u;
    // scatter 输出网格形状固定 (net_run 不推导)
    ctx->buf[NET_BUF_SCATTER].c = NNC_SPATIAL_C;
    ctx->buf[NET_BUF_SCATTER].h = NNC_SPATIAL_H;
    ctx->buf[NET_BUF_SCATTER].w = NNC_SPATIAL_W;
    return TRUE;
}

/*____________________ function _____________________*/
// 单帧: 分段跑 (每段一次 nnc_net_run, 从保存的算子表副本取段), 在每个节点处对拍
u8_t net_run_segments(Nnc_Ctx_t* ctx, const Nnc_OpEntry_t* ops0, const Nnc_NetPlan_t* plan,
                             const Nnc_FrameMeta_t* fm, const f32_t* ref, Nnc_FrameResult_t* res,
                             double atol, double rtol)
{
    u32_t segStart = 0u;
    u32_t k = 0u;
    u8_t ok = TRUE;

    // 节点超容差不中止 (一次看全各层误差); 只有 net_run 本身 Fault 才提前返回
    while (k < plan->nNodes)
    {
        u32_t opAfter = plan->node[k].opAfter;
        u32_t segLen = opAfter - segStart;

        if (segLen == 0u)
        {
            // 多个节点同一段末端
        }
        else
        {
            memmove(&ctx->ops[0], &ops0[segStart], sizeof(Nnc_OpEntry_t) * segLen);
            ctx->opNum = segLen;
            if (nnc_net_run(ctx) == FALSE)
            {
                res->ok = FALSE;
                return FALSE;
            }
            segStart = opAfter;
        }
        // 该末端就绪的所有节点
        while ((k < plan->nNodes) && (plan->node[k].opAfter == opAfter))
        {
            const Nnc_NetNode_t* pn = &plan->node[k];
            u32_t j;
            u8_t found = FALSE;

            for (j = 0u; j < fm->nNodes; j++)
            {
                if (strcmp(fm->node[j].name, pn->name) == 0)
                {
                    const Nnc_Tensor_t* b = &ctx->buf[pn->buf];
                    size_t n = (size_t)fm->node[j].c * fm->node[j].h * fm->node[j].w;
                    // head 段 (shared/trunk/hm/reg/vel/logits) 是 24 层端到端累积的末端, 用整网容差;
                    // backbone 中间节点 (vfe…concat) 沿用逐层 golden 的 atol/rtol
                    int isHead = (strcmp(pn->name, "hm") == 0) || (strcmp(pn->name, "reg") == 0) ||
                                 (strcmp(pn->name, "vel") == 0) || (strcmp(pn->name, "logits") == 0) ||
                                 (strcmp(pn->name, "head_shared") == 0) ||
                                 (strcmp(pn->name, "head_trunk") == 0);
                    double a = (isHead != 0) ? NET_HEAD_ATOL : atol;
                    u8_t cok;

                    found = TRUE;
                    // 形状须与参考一致 (buf 形状由 net_run 逐层回写)
                    if ((b->c != fm->node[j].c) || (b->h != fm->node[j].h) || (b->w != fm->node[j].w))
                    {
                        res->nodeBad[k] = n + 1u;
                        res->nodeMaxAbs[k] = -1.0;   // 形状不符
                        ok = FALSE;
                        break;
                    }
                    cok = net_cmp_f32(b->data, &ref[fm->node[j].off], n, a, rtol,
                                      &res->nodeMaxAbs[k], &res->nodeMeanAbs[k], &res->nodeBad[k]);
                    if (cok == FALSE)
                    {
                        ok = FALSE;   // 超容差不中止: 继续跑完后续节点, 一次看全各层误差
                    }
                    break;
                }
            }
            if (found == FALSE)
            {
                res->nodeBad[k] = 1u;
                res->nodeMaxAbs[k] = -2.0;   // 参考缺该节点
                ok = FALSE;
            }
            k++;
        }
    }
    res->ok = ok;
    return ok;
}
