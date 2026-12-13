#include "trk_tracker.h"
#include <stdlib.h>

// 对外 API: Trk_Init / Trk_Step / Trk_GetTiming / Trk_Deinit / Trk_Version
// 单核流水线: 特征 → 前处理+推理 (nn_com) → 跟踪 (filter/match/update/manage) → 输出
// 行为对齐 tracker/python/tracker.py::track_step, 顺序与参数一致, 不建线程

/*____________________ data _________________________*/
static Trk_Cfg_t gCfg;
static Trk_Param_t gPrm;
static Trk_S_t gTrks[TRK_MAX_TRKS];
static u32_t gNTrk;
static Trk_ObjS_t gObjs[TRK_MAX_OBJS];
static Nnc_Det_t gDets[NNC_MAX_DETS];
static Trk_Timing_t gTiming;
static u8_t gInited;
static u8_t* gRoi;          // ROI 掩码 (与模型输入同容量, Init 时分配)
static Nnc_Tensor_t gIn;    // 模型输入区直通视图 (Trk_Init 时取, 每帧按实际点数设 h)

// 输入容量与包一致: 模型包 input tensor cap (h) 的点数上限; 一帧超过即截断
#define TRK_MAX_PTS (1024u)

// 参数填充: Trk_Cfg_t 提供的项从 cfg 读; 滤波/管理细节与 tracker/python/cfg/cfg.yaml 对齐
static void apiFillParam(const Trk_Cfg_t* cfg)
{
    u32_t i;

    memset(&gPrm, 0, sizeof(gPrm));
    // FILTER.para_kf: dim=4, q_acc=5.0, R=diag(0.5,0.5,2.0,2.0)
    gPrm.kfDim = 4u;
    gPrm.kfQacc = 5.0;
    gPrm.kfR[0][0] = 0.5;
    gPrm.kfR[1][1] = 0.5;
    gPrm.kfR[2][2] = 2.0;
    gPrm.kfR[3][3] = 2.0;
    // MATCH: gap_type=1 欧氏, gap_dim=2, thresh 来自 cfg
    gPrm.matchThresh = (f64_t)cfg->matchThresh;
    // MANAGER
    gPrm.birthHeat = 3;
    gPrm.deathHeat = 3;
    gPrm.probOutput = 80;
    gPrm.mergeDist = 1.0;
    gPrm.mergeLenM = 5.0;
    gPrm.mergeWidM = 2.0;
    gPrm.mergeHeadingTolDeg = 45.0;
    gPrm.mergeSpeedTolMps = 2.0;
    gPrm.birthMinRange = 2.0;
    gPrm.birthPosStd = 0.5;
    gPrm.birthVelStd = 5.0;
    // adapter: smooth=1, markov=1, type_markov(p_stay=0.95, accuracy=0.7, 5 类)
    gPrm.smooth = 1u;
    gPrm.markovEnable = 1u;
    gPrm.pStay = 0.95;
    gPrm.accuracy = 0.7;
    gPrm.nTypes = 5u;
    // VELOCITY: enable=1, window_s=1.0, alpha=0.5, beta=0.5
    gPrm.velEnable = 1u;
    gPrm.velWindowS = 1.0;
    gPrm.velAlpha = 0.5;
    gPrm.velBeta = 0.5;
    // 运行时
    gPrm.cycleS = 0.1;
    for (i = 0u; i < 6u; i++)
    {
        gPrm.pcr[i] = cfg->pointCloudRange[i];
    }
}

/*____________________ function _____________________*/
// 检测 → 浮点目标 (detector._to_objs: score 筛选, 航向取速度方向)
static u32_t apiDetsToObjs(const Nnc_Det_t* dets, u32_t n, Trk_ObjS_t* objs)
{
    u32_t k;
    u32_t nObj = 0u;

    for (k = 0u; k < n; k++)
    {
        Trk_ObjS_t* o;

        if (!((f64_t)dets[k].score >= (f64_t)gCfg.scoreThres))
        {
            continue;
        }
        if (nObj >= TRK_MAX_OBJS)
        {
            break;
        }
        o = &objs[nObj];
        memset(o, 0, sizeof(Trk_ObjS_t));
        o->x = (f64_t)dets[k].x;
        o->y = (f64_t)dets[k].y;
        o->vx = (f64_t)dets[k].vx;
        o->vy = (f64_t)dets[k].vy;
        // classless 无朝向头: 航向取速度方向; z/尺寸恒 0; type=1
        o->heading = atan2(o->vy, o->vx) * (180.0 / TRK_PI);
        o->type = 1;
        o->score = (f64_t)dets[k].score;
        o->ispassable = 0u;
        nObj++;
    }
    return nObj;
}

// 跟踪一帧: predict → match → update → manage (track_step 的 mode=2 路径)
static void apiTrackerStep(const Trk_ObjS_t* objs, u32_t nObj, const Trk_Vdd_t* vdd)
{
    Trk_Match_t m;
    u32_t i;

    // 3. 预测 (先剪枝类型后验, 再 ego 补偿 + 滤波外推)
    Trk_UpdatePrune(gTrks, gNTrk);
    for (i = 0u; i < gNTrk; i++)
    {
        Trk_FilterPredict(&gTrks[i], vdd, &gPrm);
    }
    // 4. 关联
    Trk_MatchSetObjs(objs, nObj);
    Trk_MatchRun(gTrks, gNTrk, &gPrm, &m);
    // 5. 更新 (对观测的拷贝操作: updater 会覆写 obj.vx/vy 作速度量测)
    {
        static Trk_ObjS_t objsWork[TRK_MAX_OBJS];

        memcpy(objsWork, objs, sizeof(Trk_ObjS_t) * nObj);
        Trk_UpdateRun(&m, gTrks, objsWork, &gPrm);
    }
    // 6. 管理
    Trk_ManageCreate(m.unmatchObj, m.nUnmatchObj, gTrks, &gNTrk, &gPrm);
    Trk_ManageDelete(gTrks, &gNTrk, &gPrm);
    Trk_ManageMerge(gTrks, &gNTrk, &gPrm);
    Trk_ManageOutput(gTrks, gNTrk, &gPrm);
}

/*____________________ interface ______________________*/
u8_t Trk_Init(const Trk_Cfg_t* cfg)
{
    Trk_Deinit();
    if (cfg == NULL)
    {
        return FALSE;
    }
    gCfg = *cfg;
    // 平台边界: coreNum 1..4; coreMask=0 自动取低 coreNum 位
    if ((gCfg.coreNum < 1u) || (gCfg.coreNum > TRK_CORE_MAX))
    {
        Trk_Log(TRK_LOG_ERR, "init: coreNum=%u 超出 1..%u", (u32_t)gCfg.coreNum, TRK_CORE_MAX);
        return FALSE;
    }
    if (gCfg.coreMask == 0u)
    {
        gCfg.coreMask = (u16_t)((1u << gCfg.coreNum) - 1u);
    }
    // 模型后端: 只实现 native
    if (gCfg.modelBackend != TRK_MODEL_NATIVE)
    {
        Trk_Log(TRK_LOG_ERR, "init: modelBackend=%u 不支持, 只允许 native", (u32_t)gCfg.modelBackend);
        return FALSE;
    }
    if (gCfg.filterType != TRK_FILTER_KF)
    {
        Trk_Log(TRK_LOG_ERR, "init: filterType=%u 不支持, 本阶段只实现 KF(2)", (u32_t)gCfg.filterType);
        return FALSE;
    }
    gTrkLogEnable = gCfg.logEnable;
    apiFillParam(&gCfg);
    // 多支 (model.branches) 顺序加载; 否则单支 model.dir
    if (gCfg.branchNum > 0u)
    {
        if (Trk_ModelOpenBranches((const char* const*)gCfg.branchDir, gCfg.branchNum, &gCfg) == FALSE)
        {
            Trk_Deinit();
            return FALSE;
        }
    }
    else if (Trk_ModelOpen(gCfg.modelDir, &gCfg) == FALSE)
    {
        Trk_Deinit();
        return FALSE;
    }
    // 点云零拷贝: 特征层直写输入区 (分支同几何, 写首支输入区); 多支推理时各支 mdlExec 内部复制
    if (Trk_ModelInputBuf(&gIn) == FALSE)
    {
        Trk_Deinit();
        return FALSE;
    }
    if (gRoi == NULL)
    {
        gRoi = (u8_t*)malloc(TRK_MAX_PTS);
        if (gRoi == NULL)
        {
            Trk_Deinit();
            return FALSE;
        }
    }
    // 通用图入口可测试子图; tracker 公共 API 只接点云完整检测模型 (全部支须以 pillarize 起始)
    if ((Trk_ModelContext() == NULL) ||
        (Trk_ModelContext()->ops[0].op != NNC_OP_PILLARIZE))
    {
        Trk_Deinit();
        return FALSE;
    }
    if (gCfg.branchNum > 0u)
    {
        u32_t bi;
        for (bi = 0u; bi < Trk_ModelBranchCount(); bi++)
        {
            const Nnc_Ctx_t* bc = Trk_ModelBranchContext(bi);
            if ((bc == NULL) || (bc->ops[0].op != NNC_OP_PILLARIZE))
            {
                Trk_Deinit();
                return FALSE;
            }
        }
    }
    memset(gTrks, 0, sizeof(gTrks));
    gNTrk = 0u;
    memset(&gTiming, 0, sizeof(gTiming));
    Trk_UpdateInit(&gPrm);
    gInited = 1u;
    Trk_Log(TRK_LOG_INFO, "init: 流水线就绪 coreNum=%u coreMask=0x%x, maxTrks=%u, scoreThres=%g, matchThresh=%g",
            (u32_t)gCfg.coreNum, (u32_t)gCfg.coreMask, (u32_t)gCfg.maxTrks, (double)gCfg.scoreThres,
            (double)gCfg.matchThresh);
    return TRUE;
}

Trk_Status_t Trk_Step(const Trk_In_t* in, Trk_Out_t* out)
{
    u64_t t0;
    u64_t t1;
    u32_t nObj = 0u;
    u32_t nDet = 0u;
    u32_t nRoi = 0u;
    u32_t n;
    Trk_Obj_t* objBuf;
    Trk_t* trkBuf;

    if (out == NULL)
    {
        return TRK_ERROR;
    }
    // objs/trks 缓冲区由调用方提供, 清零计数时须保留
    objBuf = out->objs;
    trkBuf = out->trks;
    memset(out, 0, sizeof(Trk_Out_t));
    out->objs = objBuf;
    out->trks = trkBuf;
    if (gInited == 0u)
    {
        return TRK_ERROR;
    }
    if ((in == NULL) || ((in->detNum > 0u) && (in->dets == NULL)))
    {
        return TRK_ERROR;
    }
    t0 = Trk_TimeNs();
    out->frameCnt = in->frameCnt;
    gTiming.preprocessMs = 0.f;
    gTiming.inferenceMs = 0.f;
    if ((in->dets != NULL) && (in->detNum > 0u))
    {
        // ---- preprocess: 特征编码 (直写模型输入区, 零拷贝) ----
        n = (u32_t)in->detNum;
        if (n > TRK_MAX_PTS)
        {
            n = TRK_MAX_PTS;
        }
        nRoi = Trk_FeatureBuild(in, gPrm.pcr, gIn.data, gRoi, TRK_MAX_PTS);
        t1 = Trk_TimeNs();
        gTiming.preprocessMs = (f32_t)((f64_t)(t1 - t0) / TRK_NS_PER_MS);
        // ---- inference: ROI 内无点则跳过 (对齐 detector.run 的 in_roi 判定) ----
        if (nRoi > 0u)
        {
            gIn.c = 1u;
            gIn.h = n;
            gIn.w = TRK_PTS_FEAT;
            // 多支: 各支按自己几何串行推理并解码, 合并成一个检测集; 单支保持原路径
            nDet = (gCfg.branchNum > 1u)
                       ? Trk_ModelRunBranches(gIn.data, n, gDets, NNC_MAX_DETS)
                       : Trk_ModelRun(gIn.data, n, gDets, NNC_MAX_DETS);
            if (nDet == TRK_MODEL_FAILED)
            {
                Trk_Log(TRK_LOG_ERR, "step: 模型 Fault, 本帧不更新航迹");
                return TRK_ERROR;
            }
            nObj = apiDetsToObjs(gDets, nDet, gObjs);
        }
        gTiming.inferenceMs = (f32_t)((f64_t)(Trk_TimeNs() - t1) / TRK_NS_PER_MS);
    }
    // 空帧 (无点云): 无检测, 跟踪仍走 coast (对齐 detector.run 返回 [])
    // ---- tracker ----
    t1 = Trk_TimeNs();
    apiTrackerStep(gObjs, nObj, &in->vdd);
    gTiming.trackerMs = (f32_t)((f64_t)(Trk_TimeNs() - t1) / TRK_NS_PER_MS);
    gTiming.loadMs = 0.f;   // 回放加载由调用方驱动, 不计在此
    gTiming.totalMs = (f32_t)((f64_t)(Trk_TimeNs() - t0) / TRK_NS_PER_MS);
    // ---- 输出: 检测目标 + 上桌航迹 (live = obstacle_prob != 0) ----
    out->objNum = (u16_t)nObj;
    if ((out->objs != NULL) && (nObj > 0u))
    {
        u32_t k;

        for (k = 0u; k < nObj; k++)
        {
            out->objs[k].id = k;
            out->objs[k].x = (f32_t)gObjs[k].x;
            out->objs[k].y = (f32_t)gObjs[k].y;
            out->objs[k].z = (f32_t)gObjs[k].z;
            out->objs[k].vx = (f32_t)gObjs[k].vx;
            out->objs[k].vy = (f32_t)gObjs[k].vy;
            out->objs[k].headingRad = (f32_t)(gObjs[k].heading * TRK_PI / 180.0);
            out->objs[k].lengthM = (f32_t)gObjs[k].length;
            out->objs[k].widthM = (f32_t)gObjs[k].width;
            out->objs[k].heightM = (f32_t)gObjs[k].height;
            out->objs[k].score = (f32_t)gObjs[k].score;
            out->objs[k].type = (u8_t)gObjs[k].type;
        }
    }
    {
        u32_t nLive = 0u;
        u32_t i;

        for (i = 0u; i < gNTrk; i++)
        {
            if (gTrks[i].obstacleProb == 0u)
            {
                continue;
            }
            if (out->trks == NULL)
            {
                nLive++;
                continue;
            }
            if (nLive < TRK_MAX_TRKS)
            {
                Trk_OutFromState(&gTrks[i], &out->trks[nLive]);
            }
            nLive++;
        }
        out->trkNum = (u16_t)nLive;   // nLive <= TRK_MAX_TRKS = 500
    }
    return TRK_OK;
}

void Trk_GetTiming(Trk_Timing_t* out)
{
    if (out != NULL)
    {
        *out = gTiming;
    }
}

void Trk_Deinit(void)
{
    Trk_ModelClose();
    free(gRoi);
    gRoi = NULL;
    memset(&gIn, 0, sizeof(gIn));
    memset(gTrks, 0, sizeof(gTrks));
    gNTrk = 0u;
    gInited = 0u;
    Trk_UpdateReset();
}

const char* Trk_Version(void)
{
    return "tracker-c v0.2 (coreNum 1..4)";
}
