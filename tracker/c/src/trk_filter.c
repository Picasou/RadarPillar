#include "trk_tracker.h"

// 滤波: KF (dim=4, Joseph form) 预测与量测更新; 预测前先做 ego 运动补偿
// 对齐 tracker/python/modules/filter.py 的 KalmanFilter 与 c_trk_compensate

/*____________________ function _____________________*/
// 4x4 矩阵求逆: 部分主元高斯消元 (与 LAPACK getrf 同类), 奇异返回 FALSE
static u8_t fltInv4(const f64_t a[4][4], f64_t out[4][4])
{
    f64_t m[4][8];
    u32_t i;
    u32_t j;
    u32_t k;

    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 4u; j++)
        {
            m[i][j] = a[i][j];
            m[i][j + 4u] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (k = 0u; k < 4u; k++)
    {
        u32_t piv = k;
        f64_t best = fabs(m[k][k]);
        f64_t pivVal;

        for (i = k + 1u; i < 4u; i++)
        {
            if (fabs(m[i][k]) > best)
            {
                best = fabs(m[i][k]);
                piv = i;
            }
        }
        if (!(best > 0.0))
        {
            return FALSE;
        }
        if (piv != k)
        {
            for (j = 0u; j < 8u; j++)
            {
                f64_t t = m[k][j];

                m[k][j] = m[piv][j];
                m[piv][j] = t;
            }
        }
        pivVal = m[k][k];
        for (j = 0u; j < 8u; j++)
        {
            m[k][j] /= pivVal;
        }
        for (i = 0u; i < 4u; i++)
        {
            if (i != k)
            {
                f64_t f = m[i][k];

                for (j = 0u; j < 8u; j++)
                {
                    m[i][j] -= f * m[k][j];
                }
            }
        }
    }
    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 4u; j++)
        {
            out[i][j] = m[i][j + 4u];
        }
    }
    return TRUE;
}

// 航迹状态 + 整条 history 推到当前 ego 系 (c_trk_compensate)
static void fltCompensate(Trk_S_t* t, const Trk_Vdd_t* vdd, f64_t cycleS)
{
    f64_t wt;
    s32_t headingDelta;
    f64_t o[4];
    u32_t j;

    if ((vdd == NULL) || (cycleS <= 0.0))
    {
        return;
    }
    wt = (f64_t)vdd->yawRateRadps * cycleS;
    headingDelta = 0;
    if (TRK_IS_TURNING((f64_t)vdd->yawRateRadps))
    {
        // Python: int(round(np.degrees(wt)))  —— 银行家舍入, 用 llround 前须对齐 (half-to-even)
        f64_t deg = wt * 180.0 / TRK_PI;

        headingDelta = (s32_t)nearbyint(deg);   // 默认舍入模式即 round-half-to-even
    }
    // state 段
    Trk_StateCompensate(t->x, t->y, t->vx, t->vy, vdd, cycleS, o);
    t->x = o[0];
    t->y = o[1];
    t->vx = o[2];
    t->vy = o[3];
    Trk_StateCompensate(0.0, 0.0, t->ax, t->ay, vdd, cycleS, o);
    t->ax = o[2];
    t->ay = o[3];
    if (headingDelta != 0)
    {
        t->headingDeg = fmod(t->headingDeg + (f64_t)headingDelta, 360.0);
        if (t->headingDeg < 0.0)
        {
            t->headingDeg += 360.0;
        }
    }
    // history 段
    t->hist.wt += wt;
    t->hist.dx += (f64_t)vdd->speedMps * cycleS;
    t->hist.dist += fabs((f64_t)vdd->speedMps * cycleS);
    for (j = 0u; j < t->hist.tailIdx; j++)
    {
        Trk_StateCompensate(t->hist.x[j], t->hist.y[j], t->hist.vx[j], t->hist.vy[j], vdd, cycleS, o);
        t->hist.x[j] = o[0];
        t->hist.y[j] = o[1];
        t->hist.vx[j] = o[2];
        t->hist.vy[j] = o[3];
        if (headingDelta != 0)
        {
            t->hist.heading[j] = fmod(t->hist.heading[j] + (f64_t)headingDelta, 360.0);
            if (t->hist.heading[j] < 0.0)
            {
                t->hist.heading[j] += 360.0;
            }
        }
    }
}

// 由协方差对角线同步 std 字段 (_write_state)
static void fltSyncStd(Trk_S_t* t)
{
    t->xStd = sqrt(t->cov[0][0]);
    t->yStd = sqrt(t->cov[1][1]);
    t->vxStd = sqrt(t->cov[2][2]);
    t->vyStd = sqrt(t->cov[3][3]);
}

/*____________________ interface ______________________*/
// 预测: ego 补偿 + CV 外推 + 协方差传播 (KF)
void Trk_FilterPredict(Trk_S_t* t, const Trk_Vdd_t* vdd, const Trk_Param_t* prm)
{
    f64_t dt = prm->cycleS;
    f64_t G[4];
    f64_t Q[4][4];
    f64_t FP[4][4];
    f64_t P[4][4];
    u32_t i;
    u32_t j;

    fltCompensate(t, vdd, dt);
    G[0] = dt * dt / 2.0;
    G[1] = G[0];
    G[2] = dt;
    G[3] = dt;
    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 4u; j++)
        {
            Q[i][j] = G[i] * G[j] * (prm->kfQacc * prm->kfQacc);
        }
    }
    // x_new = F @ x
    t->x += t->vx * dt;
    t->y += t->vy * dt;
    // P_new = F @ P @ F.T: 先 F@P (行 0/1 各加 dt*行 2/3), 再右乘 F.T (列 0/1 各加 dt*列 2/3)
    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 4u; j++)
        {
            FP[i][j] = t->cov[i][j] + (((i == 0u) || (i == 1u)) ? (dt * t->cov[i + 2u][j]) : 0.0);
        }
    }
    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 4u; j++)
        {
            P[i][j] = FP[i][j] + (((j == 0u) || (j == 1u)) ? (dt * FP[i][j + 2u]) : 0.0);
        }
    }
    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 4u; j++)
        {
            // 对称化 (P + P.T) / 2
            t->cov[i][j] = (P[i][j] + Q[i][j] + P[j][i] + Q[j][i]) / 2.0;
        }
    }
    fltSyncStd(t);
}

// 量测更新 (dim=4: z=[x,y,vx,vy], H=I, R=prm->kfR), Joseph form
void Trk_FilterUpdate(Trk_S_t* t, const Trk_ObjS_t* obj, const Trk_Param_t* prm)
{
    f64_t z[4];
    f64_t r[4];
    f64_t S[4][4];
    f64_t Sinv[4][4];
    f64_t K[4][4];
    f64_t IKH[4][4];
    f64_t T[4][4];
    f64_t P[4][4];
    u32_t i;
    u32_t j;
    u32_t k;

    if (prm->kfDim != 4u)
    {
        return;   // 本阶段只实现 dim=4 (cfg 实际配置)
    }
    for (i = 0u; i < 4u; i++)
    {
        z[i] = (i == 0u) ? obj->x : (i == 1u) ? obj->y : (i == 2u) ? obj->vx : obj->vy;
    }
    // r = z - x (H = I)
    for (i = 0u; i < 4u; i++)
    {
        r[i] = z[i] - ((i == 0u) ? t->x : (i == 1u) ? t->y : (i == 2u) ? t->vx : t->vy);
    }
    // S = P + R (H = I)
    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 4u; j++)
        {
            S[i][j] = t->cov[i][j] + prm->kfR[i][j];
        }
    }
    if (fltInv4(S, Sinv) == FALSE)
    {
        return;
    }
    // K = P @ Sinv
    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 4u; j++)
        {
            f64_t acc = 0.0;

            for (k = 0u; k < 4u; k++)
            {
                acc += t->cov[i][k] * Sinv[k][j];
            }
            K[i][j] = acc;
        }
    }
    // x += K @ r
    {
        f64_t dx[4];

        for (i = 0u; i < 4u; i++)
        {
            f64_t acc = 0.0;

            for (k = 0u; k < 4u; k++)
            {
                acc += K[i][k] * r[k];
            }
            dx[i] = acc;
        }
        t->x += dx[0];
        t->y += dx[1];
        t->vx += dx[2];
        t->vy += dx[3];
    }
    // IKH = I - K
    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 4u; j++)
        {
            IKH[i][j] = ((i == j) ? 1.0 : 0.0) - K[i][j];
        }
    }
    // P = IKH @ P @ IKH.T + K @ R @ K.T
    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 4u; j++)
        {
            f64_t acc = 0.0;

            for (k = 0u; k < 4u; k++)
            {
                acc += IKH[i][k] * t->cov[k][j];
            }
            T[i][j] = acc;
        }
    }
    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 4u; j++)
        {
            f64_t acc = 0.0;

            for (k = 0u; k < 4u; k++)
            {
                acc += T[i][k] * IKH[j][k];   // @ IKH.T
            }
            for (k = 0u; k < 4u; k++)
            {
                acc += K[i][k] * prm->kfR[k][k] * K[j][k];   // R 对角: K @ R @ K.T
            }
            P[i][j] = acc;
        }
    }
    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 4u; j++)
        {
            t->cov[i][j] = (P[i][j] + P[j][i]) / 2.0;
        }
    }
    fltSyncStd(t);
}
