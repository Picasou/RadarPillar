#include "nnc_net_test.h"

// 稠密整网多帧对拍: 权重包 → 算子表 → 每帧分段跑 net_run, 逐节点 + logits + ellipse 检测框

#define DENSE_ATOL 1e-05
#define DENSE_RTOL 1e-04

/*____________________ struct _________________________*/
typedef struct
{
    Nnc_File_t pts;     // (N,6) f32
    Nnc_File_t ref;     // 节点参考拼接
    Nnc_File_t det;     // u32 n + f32[n][5]
    Nnc_Meta_t meta;
    Nnc_FrameMeta_t fm;
} Nnc_FrameFiles_t;

/*____________________ function _____________________*/
// 一帧的 4 个用例文件是否齐全; 齐全返回 FALSE, 否则把首个缺失路径写进 missing
static u8_t net_frame_files_missing(const char* root, const char* frame, char* missing, size_t cap)
{
    static const char* suffix[4] = {".meta", ".pts.bin", ".ref.bin", ".det.bin"};
    u32_t j;

    for (j = 0u; j < 4u; j++)
    {
        char path[512];

        snprintf(path, sizeof(path), "%s/net/frame_%s%s", root, frame, suffix[j]);
        if (net_files_missing(1, path) != FALSE)
        {
            snprintf(missing, cap, "%s", path);
            return TRUE;
        }
    }
    return FALSE;
}

static void net_unload_frame(Nnc_FrameFiles_t* ff)
{
    net_free_file(&ff->pts);
    net_free_file(&ff->ref);
    net_free_file(&ff->det);
}

// 读一帧的 4 个文件; 任一缺失或内容不够声明大小返回 FALSE (失败时各字段为 NULL/已释放, 调用方再 unload 也安全)
static u8_t net_load_frame(const char* root, const char* frame, Nnc_FrameFiles_t* ff)
{
    char path[512];

    memset(ff, 0, sizeof(Nnc_FrameFiles_t));
    snprintf(path, sizeof(path), "%s/net/frame_%s.meta", root, frame);
    if ((net_meta_load(path, &ff->meta) == FALSE) || (net_frame_meta(&ff->meta, &ff->fm) == FALSE))
    {
        return FALSE;
    }
    snprintf(path, sizeof(path), "%s/net/frame_%s.pts.bin", root, frame);
    if (net_read_file(path, &ff->pts) == FALSE)
    {
        return FALSE;
    }
    snprintf(path, sizeof(path), "%s/net/frame_%s.ref.bin", root, frame);
    if (net_read_file(path, &ff->ref) == FALSE)
    {
        net_free_file(&ff->pts);
        return FALSE;
    }
    snprintf(path, sizeof(path), "%s/net/frame_%s.det.bin", root, frame);
    if (net_read_file(path, &ff->det) == FALSE)
    {
        net_free_file(&ff->pts);
        net_free_file(&ff->ref);
        return FALSE;
    }
    // 内容校验: ref 须覆盖节点表里最远一个节点的末尾, 否则 net_run_segments 按 off+size 比较会读越界
    // (0 字节或截断的 golden); pts 须是单点 24 字节的整数倍; det 至少含 4 字节的框数
    {
        size_t need = 0u;
        u32_t j;

        for (j = 0u; j < ff->fm.nNodes; j++)
        {
            const Nnc_RefNode_t* nd = &ff->fm.node[j];
            size_t end = nd->off + (((size_t)nd->c * nd->h) * nd->w);

            if (end > need)
            {
                need = end;
            }
        }
        if ((need == 0u) || (ff->ref.bytes < (need * 4u)) || ((ff->pts.bytes % 24u) != 0u) ||
            (ff->det.bytes < 4u))
        {
            net_unload_frame(ff);
            return FALSE;
        }
    }
    return TRUE;
}

// 把点云文件内容绑到 buf 0
static void net_bind_pts(Nnc_Ctx_t* ctx, const Nnc_FrameFiles_t* ff)
{
    ctx->buf[NET_BUF_PTS].data = (f32_t*)ff->pts.data;
    ctx->buf[NET_BUF_PTS].c = 1u;
    ctx->buf[NET_BUF_PTS].h = (u32_t)(ff->pts.bytes / 24u);
    ctx->buf[NET_BUF_PTS].w = 6u;
    ctx->buf[NET_BUF_PTS].cap = (u32_t)(ff->pts.bytes / 4u);
}

// 检测框对拍: 数量相等 + 同序逐项 (x,y,vx,vy,score) 在容差内; 回填最大误差
static u8_t net_cmp_dets(const Nnc_Ctx_t* ctx, const unsigned char* detBin, size_t detBytes,
                         Nnc_FrameResult_t* res)
{
    u32_t n = 0u;
    u32_t i;
    double mx = 0.0;

    res->gotDets = ctx->detNum;
    if (detBytes < 4u)
    {
        return FALSE;
    }
    memcpy(&n, detBin, 4u);
    res->refDets = n;
    if ((n != ctx->detNum) || (detBytes < (4u + ((size_t)n * 20u))))
    {
        return FALSE;
    }
    for (i = 0u; i < n; i++)
    {
        const f32_t* r = (const f32_t*)(const void*)(detBin + 4u + (i * 20u));
        const f32_t g[5] = {ctx->det[i].x, ctx->det[i].y, ctx->det[i].vx, ctx->det[i].vy,
                            ctx->det[i].score};
        u32_t j;

        for (j = 0u; j < 5u; j++)
        {
            double d;

            // 双方都是 NaN 或同号 Inf 视为相等 (与 ellipse 用例比较口径一致)
            if ((isnan((double)g[j]) && isnan((double)r[j])) ||
                (isinf((double)g[j]) && (((double)g[j]) == ((double)r[j]))))
            {
                continue;
            }
            d = fabs((double)g[j] - (double)r[j]);
            if (d > mx)
            {
                mx = d;
            }
            if (!(d <= DENSE_ATOL + (DENSE_RTOL * fabs((double)r[j]))))
            {
                return FALSE;
            }
        }
    }
    res->detMaxAbs = mx;
    return TRUE;
}

// 一帧 (分段模式): 逐节点对拍到 logits, 再跑 decode 比检测框
static u8_t net_one_frame(Nnc_Ctx_t* ctx, const Nnc_Meta_t* wm, const f32_t* wdata, size_t wn,
                          const char* frame, Nnc_NetPlan_t* plan, Nnc_FrameResult_t* res,
                          Nnc_FrameFiles_t* ff)
{
    Nnc_OpEntry_t ops0[NNC_MAX_OPS];
    u32_t decodeOp;
    u32_t i;
    u8_t ok;

    memset(res, 0, sizeof(Nnc_FrameResult_t));
    if (net_load_frame("golden", frame, ff) == FALSE)
    {
        res->nodeMaxAbs[0] = -3.0;   // 帧文件缺失
        return FALSE;
    }
    nnc_init_std(ctx);
    if ((net_alloc_bufs(ctx) == FALSE) || (net_load_params(ctx, wm, wdata, wn) == FALSE) ||
        (net_build_ops(ctx, wm, wdata, wn, plan) == FALSE))
    {
        net_unload_frame(ff);
        return FALSE;   // buf 绑定 / 参数 / 算子表构建失败
    }
    memcpy(ops0, ctx->ops, sizeof(Nnc_OpEntry_t) * ctx->opNum);
    net_bind_pts(ctx, ff);
    ok = net_run_segments(ctx, ops0, plan, &ff->fm, (const f32_t*)ff->ref.data, res,
                          DENSE_ATOL, DENSE_RTOL);
    res->pillarNum = ctx->pillarNum;
    for (i = 0u; i < plan->nNodes; i++)
    {
        if (strcmp(plan->node[i].name, "logits") == 0)
        {
            res->logitsMaxAbs = res->nodeMaxAbs[i];
            res->logitsMeanAbs = res->nodeMeanAbs[i];
        }
    }
    decodeOp = plan->node[plan->nNodes - 1u].opAfter;   // logits 之后的 decode op
    if (ok != FALSE)
    {
        memmove(&ctx->ops[0], &ops0[decodeOp], sizeof(Nnc_OpEntry_t));
        ctx->opNum = 1u;
        if ((nnc_net_run(ctx) == FALSE) ||
            (net_cmp_dets(ctx, ff->det.data, ff->det.bytes, res) == FALSE))
        {
            ok = FALSE;
        }
    }
    res->ok = ok;
    return ok;
}

// 逐节点误差只写报告文件 (终端只打汇总行)
static void net_print_nodes(Nnc_NetSum_t* sum, const Nnc_NetPlan_t* plan,
                            const Nnc_FrameResult_t* res)
{
    u32_t k;

    for (k = 0u; k < plan->nNodes; k++)
    {
        fprintf(sum->rep, "    node %-12s max %-11.3e mean %-11.3e bad %lu\n",
                plan->node[k].name, res->nodeMaxAbs[k], res->nodeMeanAbs[k],
                (unsigned long)res->nodeBad[k]);
    }
}

// 整网一次跑完的裸调用 (不做对拍): 给容量边界用例, 返回 nnc_net_run 的结果, 帧文件留在 ff
static u8_t net_whole_run_raw(Nnc_Ctx_t* ctx, const Nnc_Meta_t* wm, const f32_t* wdata, size_t wn,
                              const char* frame, Nnc_FrameFiles_t* ff)
{
    Nnc_NetPlan_t plan;

    if (net_load_frame("golden", frame, ff) == FALSE)
    {
        return FALSE;
    }
    nnc_init_std(ctx);
    if ((net_alloc_bufs(ctx) == FALSE) || (net_load_params(ctx, wm, wdata, wn) == FALSE) ||
        (net_build_ops(ctx, wm, wdata, wn, &plan) == FALSE))
    {
        net_unload_frame(ff);
        return FALSE;
    }
    net_bind_pts(ctx, ff);
    return nnc_net_run(ctx);
}

// 整网一次跑完 (31 个 op 一次 nnc_net_run): logits 与分段模式逐位比, 检测框直接与参考比
static u8_t net_whole_once(Nnc_Ctx_t* ctx, const Nnc_Meta_t* wm, const f32_t* wdata, size_t wn,
                           const char* frame, const f32_t* segLogits, size_t nLogits,
                           double* diffMax, u32_t* detNum)
{
    Nnc_FrameFiles_t ff;
    Nnc_NetPlan_t plan;
    Nnc_FrameResult_t tmp;
    double ma = 0.0;
    size_t nb = 0u;
    u8_t ok = FALSE;

    if (net_load_frame("golden", frame, &ff) == FALSE)
    {
        return FALSE;
    }
    nnc_init_std(ctx);
    if ((net_alloc_bufs(ctx) == TRUE) && (net_load_params(ctx, wm, wdata, wn) == TRUE) &&
        (net_build_ops(ctx, wm, wdata, wn, &plan) == TRUE))
    {
        net_bind_pts(ctx, &ff);
        if (nnc_net_run(ctx) == TRUE)
        {
            *detNum = ctx->detNum;
            net_cmp_f32(ctx->buf[NET_BUF_LOGITS].data, segLogits, nLogits, DENSE_ATOL, DENSE_RTOL,
                        diffMax, &ma, &nb);
            ok = (nb == 0u) ? TRUE : FALSE;
            if ((ok == TRUE) && (net_cmp_dets(ctx, ff.det.data, ff.det.bytes, &tmp) == FALSE))
            {
                ok = FALSE;
            }
        }
    }
    net_unload_frame(&ff);
    return ok;
}

// 多帧: 读 cases_net.txt 逐帧对拍; 返回 FAIL 帧数
static u32_t net_all_frames(Nnc_Ctx_t* ctx, const Nnc_Meta_t* wm, const f32_t* wdata, size_t wn,
                            Nnc_NetSum_t* sum, u32_t maxFrames)
{
    FILE* fp = fopen("verify/cases_net.txt", "r");
    char line[256];
    Nnc_NetPlan_t plan;
    Nnc_FrameFiles_t ff;
    u32_t nRun = 0u;
    u32_t nFail = 0u;

    if (fp == NULL)
    {
        net_line(sum, "net", "cases_net.txt", 0, "帧清单缺失");
        return 1u;
    }
    fprintf(sum->rep, "# net 逐节点: 节点名 max_abs mean_abs bad(超容差元素数)\n");
    while (fgets(line, sizeof(line), fp) != NULL)
    {
        char frame[64];
        char split[32];
        char missing[512];
        long nPts = 0;
        long nPil = 0;
        Nnc_FrameResult_t res;
        f32_t segLogits[NET_CAP_LOGITS];
        double diffMax = 0.0;
        u32_t wholeDet = 0u;
        u32_t refDets;
        u8_t wholeOk;
        u8_t ok;

        if (sscanf(line, "frame %63s %31s %ld %ld", frame, split, &nPts, &nPil) != 4)
        {
            continue;
        }
        if ((maxFrames != 0u) && (nRun >= maxFrames))
        {
            break;
        }
        nRun++;
        // 读取前先查存在性: 帧文件缺失记 SKIP 并继续后续帧 (新工作树未硬链接 golden 时不再误判 FAIL)
        if (net_frame_files_missing("golden", frame, missing, sizeof(missing)) != FALSE)
        {
            net_skip(sum, "net", frame, "golden 缺失: %s", missing);
            continue;
        }
        // 柱数超过 attention 的行上限 (NNC_ATTN_MAX_M): 库应优雅拒绝 (Fault, 不越界写),
        // 这是容量边界用例, 不做数值对拍
        if ((unsigned long)nPil > (unsigned long)NNC_ATTN_MAX_M)
        {
            u8_t ran;
            u8_t fault;
            u32_t bad;
            int okCap;

            ran = net_whole_run_raw(ctx, wm, wdata, wn, frame, &ff);
            fault = (u8_t)((ctx->state == Nnc_State_Fault) ? TRUE : FALSE);
            bad = net_check_guards();
            net_unload_frame(&ff);
            okCap = ((ran == FALSE) && (fault != FALSE) && (bad == 0u)) ? 1 : 0;
            net_line(sum, "net-cap", frame, okCap,
                     "pillars=%ld > NNC_ATTN_MAX_M=%u: net_run=%u fault=%u guard_bad=%u", nPil,
                     (u32_t)NNC_ATTN_MAX_M, (u32_t)ran, (u32_t)fault, bad);
            if (okCap == 0)
            {
                nFail++;
            }
            continue;
        }
        ok = net_one_frame(ctx, wm, wdata, wn, frame, &plan, &res, &ff);
        if (ok != FALSE)
        {
            memcpy(segLogits, ctx->buf[NET_BUF_LOGITS].data, sizeof(f32_t) * NET_CAP_LOGITS);
        }
        refDets = res.refDets;
        net_unload_frame(&ff);
        if ((ok != FALSE) && (net_check_guards() != 0u))
        {
            ok = FALSE;   // 分段模式发生越界写
        }
        if (ok != FALSE)
        {
            wholeOk = net_whole_once(ctx, wm, wdata, wn, frame, segLogits, NET_CAP_LOGITS,
                                     &diffMax, &wholeDet);
            if ((wholeOk == FALSE) || (net_check_guards() != 0u))
            {
                ok = FALSE;
                res.logitsMaxAbs = diffMax;
            }
        }
        if (ok != FALSE)
        {
            sum->cases++;   // net 节逐帧自定格式输出, 不走 net_line, 须自行累加用例数使汇总自洽
            sum->pass++;
            fprintf(sum->rep, "net %-26s PASS pillar=%u/%ld det=%u/%u logits_max %.3e logits_mean %.3e det_max %.3e whole_diff %.3e\n",
                    frame, res.pillarNum, nPil, res.gotDets, refDets, res.logitsMaxAbs,
                    res.logitsMeanAbs, res.detMaxAbs, diffMax);
            printf("net %-26s PASS pillar=%u/%ld det=%u/%u logits_max %.3e det_max %.3e whole_diff %.3e\n",
                   frame, res.pillarNum, nPil, res.gotDets, refDets, res.logitsMaxAbs,
                   res.detMaxAbs, diffMax);
            net_print_nodes(sum, &plan, &res);
        }
        else
        {
            nFail++;
            sum->cases++;
            sum->fail++;
            fprintf(sum->rep, "net %-26s FAIL pillar=%u/%ld det=%u/%u logits_max %.3e whole_diff %.3e\n",
                    frame, res.pillarNum, nPil, res.gotDets, refDets, res.logitsMaxAbs, diffMax);
            printf("net %-26s FAIL pillar=%u/%ld det=%u/%u logits_max %.3e whole_diff %.3e\n",
                   frame, res.pillarNum, nPil, res.gotDets, refDets, res.logitsMaxAbs, diffMax);
            net_print_nodes(sum, &plan, &res);
        }
    }
    fclose(fp);
    return nFail;
}

// 稠密整网: 读权重包, 逐帧对拍 (分段 + 整网一次跑完); 返回 FAIL 数
u32_t net_test_dense(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum, u32_t maxFrames)
{
    Nnc_File_t wf;
    Nnc_Meta_t wm;
    u32_t nFail;
    char missing[512];

    // 读取前先查存在性: 权重包缺失记 SKIP 并直接返回 (逐帧用例不再逐个报 SKIP)
    if (net_files_missing(2, "golden/net/weights.bin", "golden/net/weights.meta") != FALSE)
    {
        snprintf(missing, sizeof(missing), "%s", "golden/net/weights.{bin,meta}");
        net_skip(sum, "net", "weights", "golden 缺失: %s", missing);
        net_skip(sum, "net", "frames", "权重包缺失, 整网各帧未执行 (见 verify/cases_net.txt)");
        return 0u;
    }
    if ((net_read_file("golden/net/weights.bin", &wf) == FALSE) ||
        (net_meta_load("golden/net/weights.meta", &wm) == FALSE) || ((wf.bytes % 4u) != 0u))
    {
        net_line(sum, "net", "weights", 0, "权重包读取失败 (文件在但内容不符)");
        return 1u;
    }
    nFail = net_all_frames(ctx, &wm, (const f32_t*)wf.data, wf.bytes / 4u, sum, maxFrames);
    net_free_file(&wf);
    return nFail;
}
