#include "trk_tracker.h"

// 航迹更新: matched 滤波修正 + 属性维护, unmatched 标 coast
// 对齐 tracker/python/modules/updater.py (KF dim=4: meas_dim=4, 速度二次滤波不启用)

/*____________________ data _________________________*/
// 类型后验: 按 trk.id 查找 (Python type_states 字典)
#define UPD_TYPE_SLOTS (TRK_MAX_TRKS + 8u)
#define UPD_MAX_TYPES  (8u)

typedef struct
{
    u32_t id;
    u8_t used;
    f64_t pi[UPD_MAX_TYPES];
} Upd_TypeState_t;

static Upd_TypeState_t gTypeStates[UPD_TYPE_SLOTS];
static f64_t gTypeP[UPD_MAX_TYPES][UPD_MAX_TYPES];   // 行转移矩阵
static u32_t gNTypes;

/*____________________ function _____________________*/
// 类型后验表: 取 id 对应槽 (没有则新建); 表满返回 NULL
static Upd_TypeState_t* updTypeSlot(u32_t id)
{
    u32_t i;
    Upd_TypeState_t* freeSlot = NULL;

    for (i = 0u; i < UPD_TYPE_SLOTS; i++)
    {
        if ((gTypeStates[i].used != 0u) && (gTypeStates[i].id == id))
        {
            return &gTypeStates[i];
        }
        if ((freeSlot == NULL) && (gTypeStates[i].used == 0u))
        {
            freeSlot = &gTypeStates[i];
        }
    }
    if (freeSlot != NULL)
    {
        freeSlot->id = id;
        freeSlot->used = 1u;
        for (i = 0u; i < UPD_MAX_TYPES; i++)
        {
            freeSlot->pi[i] = -1.0;   // 未初始化标记: 首次更新时置均匀先验
        }
    }
    return freeSlot;
}

// 历史滑窗头尾差分 → 速度量测; 不足 2 点返回 FALSE (VelEstimator.measure)
static u8_t updVelMeasure(Trk_S_t* t, const Trk_Param_t* prm, f64_t* out)
{
    const Trk_Hist_t* h = &t->hist;
    u32_t last = h->tailIdx - 1u;
    u32_t win;
    u32_t j0;
    f64_t span;

    if (h->tailIdx < 2u)
    {
        return FALSE;   // 仅出生点
    }
    // j0 = min(max(last - max(1, round(window_s/cycle_s)), 0), last - 1)
    win = (u32_t)nearbyint(prm->velWindowS / prm->cycleS);   // Python round: half-to-even
    if (win < 1u)
    {
        win = 1u;
    }
    j0 = (last > win) ? (last - win) : 0u;
    if (j0 > (last - 1u))
    {
        j0 = last - 1u;
    }
    t->hist.headIdx = j0;   // 写回窗头指针 (Python 原地改 trk.history)
    span = (f64_t)(last - j0) * prm->cycleS;
    out[0] = (h->x[last] - h->x[j0]) / span;
    out[1] = (h->y[last] - h->y[j0]) / span;
    return TRUE;
}

// 类型更新: belief 贝叶斯更新, argmax 输出 (_udt_type)
static void updType(Trk_S_t* t, const Trk_ObjS_t* obj, const Trk_Param_t* prm)
{
    s32_t z;
    Upd_TypeState_t* st;
    f64_t pi[UPD_MAX_TYPES];
    f64_t total = 0.0;
    u32_t i;
    u32_t j;
    u32_t best = 0u;

    if (prm->markovEnable == 0u)
    {
        t->type = obj->type;
        t->typeConfi = 100;
        return;
    }
    z = obj->type - 1;   // 检测器 1-based → 0-based
    if ((z < 0) || ((u32_t)z >= gNTypes))
    {
        return;   // 未知类别, 跳过
    }
    st = updTypeSlot(t->id);
    if (st == NULL)
    {
        return;
    }
    if (st->pi[0] < 0.0)   // 首次: 均匀先验
    {
        for (i = 0u; i < gNTypes; i++)
        {
            st->pi[i] = 1.0 / (f64_t)gNTypes;
        }
    }
    // pi = pi @ type_P (时间转移)
    for (j = 0u; j < gNTypes; j++)
    {
        f64_t acc = 0.0;

        for (i = 0u; i < gNTypes; i++)
        {
            acc += st->pi[i] * gTypeP[i][j];
        }
        pi[j] = acc;
    }
    // 量测似然: ll[z] = accuracy, 其余 (1-accuracy)/(n-1)
    for (i = 0u; i < gNTypes; i++)
    {
        f64_t ll = (i == (u32_t)z) ? prm->accuracy : ((1.0 - prm->accuracy) / (f64_t)(gNTypes - 1u));

        pi[i] *= ll;
        total += pi[i];
    }
    if (total > 0.0)
    {
        for (i = 0u; i < gNTypes; i++)
        {
            pi[i] /= total;
        }
    }
    else
    {
        for (i = 0u; i < gNTypes; i++)
        {
            pi[i] = 1.0 / (f64_t)gNTypes;
        }
    }
    for (i = 0u; i < gNTypes; i++)
    {
        st->pi[i] = pi[i];
        if (pi[i] > pi[best])
        {
            best = i;
        }
    }
    t->type = (s32_t)best + 1;   // 回 1-based
    t->typeConfi = (s32_t)nearbyint(100.0 * pi[best]);
}

// 尺寸更新: 平滑系数随 lifetime 衰减 (_udt_size)
static void updSize(Trk_S_t* t, const Trk_ObjS_t* obj, const Trk_Param_t* prm)
{
    f64_t alpha;

    if (prm->smooth == 0u)
    {
        t->length = obj->length;
        t->width = obj->width;
        return;
    }
    alpha = 1.0 / (1.0 + (t->lifetimeS / TRK_SMOOTH_TAU));
    t->length += alpha * (obj->length - t->length);
    t->width += alpha * (obj->width - t->width);
}

// 航向更新: sin/cos 向量 α-β, atan2 回写 deg (_udt_heading)
static void updHeading(Trk_S_t* t, const Trk_ObjS_t* obj, f64_t dt, const Trk_Param_t* prm)
{
    f64_t th;
    f64_t ps;
    f64_t pc;
    f64_t ms;
    f64_t mc;
    f64_t r;
    f64_t vs;
    f64_t vc;
    f64_t w;

    if (prm->smooth == 0u)
    {
        t->headingDeg = obj->heading;
        t->yawRateDegs = 0.0;
        return;
    }
    th = (t->headingDeg * TRK_PI / 180.0) + ((t->yawRateDegs * TRK_PI / 180.0) * dt);   // predict: ω 外推
    ps = sin(th);
    pc = cos(th);
    ms = sin(obj->heading * TRK_PI / 180.0);
    mc = cos(obj->heading * TRK_PI / 180.0);
    // 角残差 (rad): 叉/点对融合 = θm-θ̂ 全域
    r = atan2((ms * pc) - (mc * ps), (mc * pc) + (ms * ps));
    vs = ps + (TRK_HEADING_ALPHA * (ms - ps));   // α 向量修正
    vc = pc + (TRK_HEADING_ALPHA * (mc - pc));
    w = t->yawRateDegs + ((TRK_HEADING_BETA / dt) * (180.0 / TRK_PI)) * r;   // β: rad 残差 → deg/s
    if (w > TRK_HEADING_W_CLAMP_DPS)
    {
        w = TRK_HEADING_W_CLAMP_DPS;
    }
    if (w < -TRK_HEADING_W_CLAMP_DPS)
    {
        w = -TRK_HEADING_W_CLAMP_DPS;
    }
    t->yawRateDegs = w;
    t->headingDeg = fmod(atan2(vs, vc) * (180.0 / TRK_PI), 360.0);
    if (t->headingDeg < 0.0)
    {
        t->headingDeg += 360.0;   // Python % 结果非负
    }
}

// 基础信息回填: doppler/score/lifetime 刷新 + 清 coast 计数; 返回重置前 coast 帧数 (_udt_basic)
static u32_t updBasic(Trk_S_t* t, const Trk_ObjS_t* obj, const Trk_Param_t* prm)
{
    u32_t gap = (u32_t)t->measurementStatus;

    t->doppler = obj->doppler;
    t->detScore = obj->score;
    t->measurementStatus = 0;
    t->lifetimeS += prm->cycleS;
    return gap;
}

/*____________________ interface ______________________*/
void Trk_UpdateInit(const Trk_Param_t* prm)
{
    u32_t i;
    u32_t j;

    memset(gTypeStates, 0, sizeof(gTypeStates));
    gNTypes = prm->nTypes;
    if (gNTypes > UPD_MAX_TYPES)
    {
        gNTypes = UPD_MAX_TYPES;
    }
    // 自环 p_stay, 其余均分 (1-p_stay)/(n-1), 行归一 (Python type_P)
    for (i = 0u; i < gNTypes; i++)
    {
        f64_t sum = 0.0;

        for (j = 0u; j < gNTypes; j++)
        {
            gTypeP[i][j] = (i == j) ? prm->pStay : ((1.0 - prm->pStay) / (f64_t)(gNTypes - 1u));
            sum += gTypeP[i][j];
        }
        for (j = 0u; j < gNTypes; j++)
        {
            gTypeP[i][j] /= sum;
        }
    }
}

// 速度量测融合: 历史差分与模型速度各占 0.5, 覆写 obj.vx/vy (历史不足时沿用模型速度)
// 返回是否有历史差分可用的速度量测 (v_meas)
static u8_t updVelocity(Trk_S_t* t, Trk_ObjS_t* obj, const Trk_Param_t* prm, f64_t* vMeas)
{
    u8_t has = FALSE;

    vMeas[0] = 0.0;
    vMeas[1] = 0.0;
    if (prm->velEnable != 0u)
    {
        has = updVelMeasure(t, prm, vMeas);
    }
    if (has != FALSE)
    {
        vMeas[0] = (0.5 * vMeas[0]) + (0.5 * obj->vx);
        vMeas[1] = (0.5 * vMeas[1]) + (0.5 * obj->vy);
        obj->vx = vMeas[0];
        obj->vy = vMeas[1];
    }
    return has;
}

// 更新主流程: matched → 滤波修正 + 属性回填; unmatched → coast (_udt_maintain / _udt_coasting)
void Trk_UpdateRun(const Trk_Match_t* m, Trk_S_t* trks, Trk_ObjS_t* objs, const Trk_Param_t* prm)
{
    u32_t k;

    for (k = 0u; k < m->nMatched; k++)
    {
        Trk_S_t* t = &trks[m->trkIdx[k]];
        Trk_ObjS_t* obj = &objs[m->objIdx[k]];
        f64_t vMeas[2];
        f64_t dtGap;

        dtGap = (f64_t)(updBasic(t, obj, prm) + 1u) * prm->cycleS;   // 有效量测间隔
        (void)updVelocity(t, obj, prm, vMeas);   // v_meas: 覆写 obj.vx/vy 供滤波取用
        Trk_FilterUpdate(t, obj, prm);
        // _udt_vsmooth 仅 meas_dim==2 (α-β 滤波) 时执行速度二次滤波; 本阶段 KF dim=4 不走该分支
        updType(t, obj, prm);
        updSize(t, obj, prm);
        updHeading(t, obj, dtGap, prm);
        Trk_HistPush(&t->hist, t->x, t->y, t->vx, t->vy, t->headingDeg);
    }
    for (k = 0u; k < m->nUnmatchTrk; k++)
    {
        Trk_S_t* t = &trks[m->unmatchTrk[k]];

        t->measurementStatus += 1;
        Trk_HistPush(&t->hist, t->x, t->y, t->vx, t->vy, t->headingDeg);   // 预测状态入史
    }
}

// 类型后验剪枝: 删已消亡 id, 防 ID 复用继承 (_prune_type_states)
void Trk_UpdatePrune(const Trk_S_t* trks, u32_t nTrk)
{
    u32_t i;
    u32_t k;
    u8_t alive = FALSE;

    for (i = 0u; i < UPD_TYPE_SLOTS; i++)
    {
        if (gTypeStates[i].used == 0u)
        {
            continue;
        }
        alive = FALSE;
        for (k = 0u; k < nTrk; k++)
        {
            if (trks[k].id == gTypeStates[i].id)
            {
                alive = TRUE;
            }
        }
        if (alive == FALSE)
        {
            gTypeStates[i].used = 0u;
        }
    }
}

void Trk_UpdateReset(void)
{
    memset(gTypeStates, 0, sizeof(gTypeStates));
}
