#include "trk_tracker.h"

// 航迹管理: 创建 / 删除 / 合并 / 输出 (存在概率记分 + 上桌锁存)
// 对齐 tracker/python/modules/manager.py (merge_method 默认 mahalanobis)

/*____________________ function _____________________*/
// 近轨抑制: 观测与轨中心距 < 两者外接半径较小者 → 返回抑制轨下标, 无则 -1
static s32_t manNearExisting(const Trk_ObjS_t* obj, const Trk_S_t* trks, u32_t nTrk)
{
    f64_t rObj = 0.5 * hypot(obj->length, obj->width);
    u32_t i;

    for (i = 0u; i < nTrk; i++)
    {
        f64_t rTrk = 0.5 * hypot(trks[i].length, trks[i].width);
        f64_t lim = (rObj < rTrk) ? rObj : rTrk;

        if (hypot(obj->x - trks[i].x, obj->y - trks[i].y) < lim)
        {
            return (s32_t)i;
        }
    }
    return -1;
}

// 创建单航迹: 分配最小空闲 ID; ID 池满返回 FALSE (_man_create_utils)
static u8_t manCreateOne(const Trk_ObjS_t* obj, const Trk_S_t* trks, u32_t nTrk,
                         const Trk_Param_t* prm, Trk_S_t* out)
{
    u8_t used[TRK_MAX_TRKS + 1u];
    u32_t tid = 0u;
    u32_t i;

    memset(used, 0, sizeof(used));
    for (i = 0u; i < nTrk; i++)
    {
        if (trks[i].id <= TRK_MAX_TRKS)
        {
            used[trks[i].id] = 1u;
        }
    }
    for (i = 1u; i <= TRK_MAX_TRKS; i++)   // Python: range(1, 501)
    {
        if (used[i] == 0u)
        {
            tid = i;
            break;
        }
    }
    if (tid == 0u)
    {
        return FALSE;
    }
    memset(out, 0, sizeof(Trk_S_t));
    out->x = obj->x;
    out->y = obj->y;
    out->z = obj->z;
    out->vx = obj->vx;
    out->vy = obj->vy;
    out->doppler = obj->doppler;
    out->ax = 0.0;
    out->ay = 0.0;
    out->headingDeg = obj->heading;
    out->yawRateDegs = 0.0;
    out->id = tid;
    out->width = obj->width;
    out->height = obj->height;
    out->length = obj->length;
    out->lifetimeS = prm->cycleS;
    out->xStd = prm->birthPosStd;
    out->yStd = prm->birthPosStd;
    out->zStd = 0.0;
    out->vxStd = prm->birthVelStd;
    out->vyStd = prm->birthVelStd;
    out->type = obj->type;
    out->typeConfi = 0;
    out->obstacleProb = 0u;
    out->existenceProb = TRK_PROB_INIT;
    out->motionStatus = 0;
    out->measurementStatus = 0;
    out->passableStatus = obj->ispassable;
    out->relVel = 0u;
    out->relAcc = 0u;
    out->cov[0][0] = prm->birthPosStd * prm->birthPosStd;
    out->cov[1][1] = prm->birthPosStd * prm->birthPosStd;
    out->cov[2][2] = prm->birthVelStd * prm->birthVelStd;
    out->cov[3][3] = prm->birthVelStd * prm->birthVelStd;
    out->detScore = obj->score;
    Trk_HistReset(&out->hist);
    Trk_HistPush(&out->hist, obj->x, obj->y, 0.0, 0.0, obj->heading);   // 出生状态入史 (帧 0)
    return TRUE;
}

// 成对马氏距离: 存活者航向系下 merge_len:merge_wid 椭圆 (对齐 _merge_maha_dist)
static f64_t manMahaDist(const Trk_S_t* s, const Trk_S_t* o, const Trk_Param_t* prm)
{
    f64_t speed = hypot(s->vx, s->vy);
    f64_t psi = (speed >= TRK_MERGE_MIN_SPEED) ? atan2(s->vy, s->vx) : (s->headingDeg * TRK_PI / 180.0);
    f64_t c = cos(psi);
    f64_t sn = sin(psi);
    f64_t sl2 = (prm->mergeLenM * 0.5) * (prm->mergeLenM * 0.5);
    f64_t sw2 = (prm->mergeWidM * 0.5) * (prm->mergeWidM * 0.5);
    f64_t sxx = (sl2 * c * c) + (sw2 * sn * sn);
    f64_t syy = (sl2 * sn * sn) + (sw2 * c * c);
    f64_t sxy = (sl2 - sw2) * c * sn;
    f64_t dx = s->x - o->x;
    f64_t dy = s->y - o->y;
    f64_t det = (sxx * syy) - (sxy * sxy);

    // solve([[sxx,sxy],[sxy,syy]], d) 的 2x2 解, 再 d·d_hat
    if (det == 0.0)
    {
        return INFINITY;
    }
    return sqrt((dx * ((syy * dx) - (sxy * dy)) / det) + (dy * ((-sxy * dx) + (sxx * dy)) / det));
}

// 双航向放宽资格: 返回 (eligible, angDiff, spdDiff) —— _merge_dual_eligible
static u8_t manDualEligible(const Trk_S_t* s, const Trk_S_t* o, const Trk_Param_t* prm,
                            f64_t* angDiff, f64_t* spdDiff)
{
    f64_t spS = hypot(s->vx, s->vy);
    f64_t spO = hypot(o->vx, o->vy);
    f64_t ang;

    if (!isfinite(s->vx) || !isfinite(s->vy) || !isfinite(o->vx) || !isfinite(o->vy))
    {
        return FALSE;
    }
    if ((spS < TRK_MERGE_MIN_SPEED) || (spO < TRK_MERGE_MIN_SPEED))
    {
        return FALSE;
    }
    ang = fabs(Trk_Wrap180((atan2(s->vy, s->vx) - atan2(o->vy, o->vx)) * (180.0 / TRK_PI)));
    *angDiff = ang;
    *spdDiff = fabs(spS - spO);
    return (u8_t)(((ang <= prm->mergeHeadingTolDeg) && (*spdDiff <= prm->mergeSpeedTolMps)) ? TRUE : FALSE);
}

// 成对判距: 返回生效距离 —— _merge_pair_dist (mahalanobis: 双航向放宽时取 min)
static f64_t manPairDist(const Trk_S_t* survivor, const Trk_S_t* other, const Trk_Param_t* prm)
{
    f64_t dOld;
    f64_t angDiff = 0.0;
    f64_t spdDiff = 0.0;
    f64_t dYoung;

    dOld = manMahaDist(survivor, other, prm);
    if (manDualEligible(survivor, other, prm, &angDiff, &spdDiff) == FALSE)
    {
        return dOld;
    }
    dYoung = manMahaDist(other, survivor, prm);   // 椭圆改按 young 航向取向
    return (dYoung < dOld) ? dYoung : dOld;
}

/*____________________ interface ______________________*/
// 航迹创建: 未关联观测 → 新航迹 (近距抑制 + 近轨抑制), 原地追加 trks (_man_create_trks)
void Trk_ManageCreate(const u32_t* unmatchObj, u32_t nUnmatchObj, Trk_S_t* trks, u32_t* nTrk,
                      const Trk_Param_t* prm)
{
    const Trk_ObjS_t* objs;
    u32_t nObjs = 0u;
    u32_t k;

    objs = Trk_MatchGetObjs(&nObjs);
    for (k = 0u; k < nUnmatchObj; k++)
    {
        const Trk_ObjS_t* obj = &objs[unmatchObj[k]];
        Trk_S_t t;

        if ((prm->birthMinRange > 0.0) && (hypot(obj->x, obj->y) < prm->birthMinRange))
        {
            continue;   // 近距抑制: 近场杂波/自车回波不建轨
        }
        if (manNearExisting(obj, trks, *nTrk) >= 0)
        {
            continue;   // 近轨抑制: 观测压在已有轨身位内, 不建分叉轨
        }
        if (*nTrk >= TRK_MAX_TRKS)
        {
            continue;   // 航迹容量满
        }
        if (manCreateOne(obj, trks, *nTrk, prm, &t) != FALSE)
        {
            trks[*nTrk] = t;
            (*nTrk)++;
        }
    }
}

// 航迹删除: 中心出界 / 断粮满 death_heat 帧 (_man_delete_trks)
void Trk_ManageDelete(Trk_S_t* trks, u32_t* nTrk, const Trk_Param_t* prm)
{
    u32_t kept = 0u;
    u32_t i;

    for (i = 0u; i < *nTrk; i++)
    {
        Trk_S_t* t = &trks[i];
        u8_t del = FALSE;

        // 出界优先: 中心不在 [x_lo,x_hi] x [y_lo,y_hi] (闭区间) 即删
        if (!((t->x >= (f64_t)prm->pcr[0]) && (t->x <= (f64_t)prm->pcr[3]) &&
              (t->y >= (f64_t)prm->pcr[1]) && (t->y <= (f64_t)prm->pcr[4])))
        {
            del = TRUE;
        }
        else if (t->measurementStatus >= prm->deathHeat)
        {
            del = TRUE;
        }
        if (del == FALSE)
        {
            if (kept != i)
            {
                trks[kept] = trks[i];   // 就地压缩, 保持原相对顺序 (同 Python trks[:] = kept)
            }
            kept++;
        }
    }
    *nTrk = kept;
}

// 航迹合并: 判距 < merge_dist 的重复航迹对只留寿命长者 (平龄 id 小者留) (_man_merge_trks)
void Trk_ManageMerge(Trk_S_t* trks, u32_t* nTrk, const Trk_Param_t* prm)
{
    u8_t dead[TRK_MAX_TRKS];
    u8_t recovered[TRK_MAX_TRKS];
    u32_t i;
    u32_t j;
    u32_t kept;

    if ((prm->mergeDist <= 0.0) || (*nTrk < 2u))
    {
        return;
    }
    memset(dead, 0, (size_t)*nTrk);
    memset(recovered, 0, (size_t)*nTrk);
    for (i = 0u; i < *nTrk; i++)
    {
        if (dead[i] != 0u)
        {
            continue;
        }
        for (j = i + 1u; j < *nTrk; j++)
        {
            u32_t sIdx;
            u32_t yIdx;
            f64_t dist;

            if (dead[i] != 0u)
            {
                break;   // a 已并入更老轨, 退出配对候选
            }
            if (dead[j] != 0u)
            {
                continue;
            }
            // 存活者 = 寿命长者 (平龄 id 小者留): (lifetime, -id) 字典序
            {
                const Trk_S_t* a = &trks[i];
                const Trk_S_t* b = &trks[j];
                u8_t aWins;

                if (a->lifetimeS != b->lifetimeS)
                {
                    aWins = (u8_t)((a->lifetimeS > b->lifetimeS) ? TRUE : FALSE);
                }
                else
                {
                    aWins = (u8_t)((-(f64_t)a->id >= -(f64_t)b->id) ? TRUE : FALSE);
                }
                sIdx = (aWins != FALSE) ? i : j;
                yIdx = (aWins != FALSE) ? j : i;
            }
            dist = manPairDist(&trks[sIdx], &trks[yIdx], prm);
            if (dist < prm->mergeDist)
            {
                dead[yIdx] = 1u;
                recovered[sIdx] = 1u;
            }
        }
    }
    kept = 0u;
    for (i = 0u; i < *nTrk; i++)
    {
        if (recovered[i] != 0u)
        {
            trks[i].measurementStatus = 0;   // coasting 恢复可观测: 断粮清零, output 记分走量测加分
        }
        if (dead[i] == 0u)
        {
            if (kept != i)
            {
                trks[kept] = trks[i];
            }
            kept++;
        }
    }
    *nTrk = kept;
}

// 航迹输出: 记存在概率分 + 三条件满足锁存输出标志 (_man_output_trks)
void Trk_ManageOutput(Trk_S_t* trks, u32_t nTrk, const Trk_Param_t* prm)
{
    u32_t i;

    for (i = 0u; i < nTrk; i++)
    {
        Trk_S_t* t = &trks[i];
        s32_t p;

        // 输出航向恒取速度方向 (零速度 atan2(0,0)=0), 对齐 _man_output_trks
        t->headingDeg = atan2(t->vy, t->vx) * (180.0 / TRK_PI);
        p = t->existenceProb + ((t->measurementStatus == 0) ? TRK_PROB_GAIN : -TRK_PROB_LOSS);
        if (p > 100)
        {
            p = 100;
        }
        if (p < 0)
        {
            p = 0;
        }
        t->existenceProb = p;
        if ((t->obstacleProb == 0u) && (t->measurementStatus == 0) &&
            (t->lifetimeS >= ((f64_t)prm->birthHeat * prm->cycleS) - 1e-6) &&
            (t->existenceProb >= prm->probOutput))
        {
            t->obstacleProb = 1u;
        }
    }
}
