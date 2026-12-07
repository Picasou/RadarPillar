#include "trk_tracker.h"

// 数据关联: 代价建表 (欧氏) → 唯一边直接配对 → 冲突子图 KM 最大权匹配
// 对齐 tracker/python/modules/matcher.py (gap_type=1, gap_dim=2), KM 为其一比一翻译

/*____________________ data _________________________*/
// KM 工作区: 子图至多 max(Ni,Nj) <= max(TRK_MAX_TRKS, TRK_MAX_OBJS) = 500
#define KM_NMAX (500u)
#define KM_WS_MAX ((KM_NMAX) * (KM_NMAX))

static f64_t gW[TRK_MAX_TRKS][TRK_MAX_OBJS];   // 代价表 (nTrk, nObj)
static Trk_ObjS_t gObjs[TRK_MAX_OBJS];
static u32_t gNObjs;

// dfs 递归共享的 KM 状态 (对应 Python 闭包外的 Li/Lj/gm/Vi/Vj/slack/Ws)
static f64_t gWs[KM_WS_MAX];    // (Ni, Nji) 行优先
static f64_t gLi[KM_NMAX];
static f64_t gLj[KM_NMAX];
static f64_t gSlack[KM_NMAX];
static s32_t gGm[KM_NMAX];
static u8_t gVi[KM_NMAX];
static u8_t gVj[KM_NMAX];
static u32_t gNji;

/*____________________ function _____________________*/
// 相等子图内找增广路, 回溯翻 gm (Python dfs)
static u8_t kmDfs(u32_t i)
{
    u32_t j;

    gVi[i] = 1u;
    for (j = 0u; j < gNji; j++)
    {
        f64_t d;

        if (gVj[j] != 0u)
        {
            continue;
        }
        d = gLi[i] + gLj[j] - gWs[(i * gNji) + j];
        if (d <= TRK_MATCH_EPS)
        {
            gVj[j] = 1u;
            if ((gGm[j] == TRK_MATCH_UNMATCHED) || (kmDfs((u32_t)gGm[j]) != FALSE))
            {
                gGm[j] = (s32_t)i;
                return TRUE;
            }
        }
        else if (d < gSlack[j])
        {
            gSlack[j] = d;
        }
    }
    return FALSE;
}

// 建代价表: W = thresh - gap (gap >= thresh 不可连, 填 0); gap_type=1 欧氏, weight=[1,1,1]
static void mBuildCost(const Trk_S_t* trks, u32_t nTrk, const Trk_Param_t* prm)
{
    u32_t i;
    u32_t j;

    for (i = 0u; i < nTrk; i++)
    {
        for (j = 0u; j < gNObjs; j++)
        {
            f64_t dx = trks[i].x - gObjs[j].x;
            f64_t dy = trks[i].y - gObjs[j].y;
            f64_t gap = (dx * dx) + (dy * dy);

            gW[i][j] = (gap < prm->matchThresh) ? (prm->matchThresh - gap) : 0.0;
        }
    }
}

// 可连边唯一 → 直接配对; 冲突 (>1) 留 KM. match[j] = 航迹下标 或 TRK_MATCH_UNMATCHED
static void mBuildGraph(u32_t nTrk, u32_t nObj, s32_t* match)
{
    u32_t ti[TRK_MAX_TRKS];
    u32_t tj[TRK_MAX_OBJS];
    u32_t i;
    u32_t j;

    for (j = 0u; j < nObj; j++)
    {
        match[j] = TRK_MATCH_UNMATCHED;
    }
    if ((nTrk == 0u) || (nObj == 0u))
    {
        return;
    }
    for (i = 0u; i < nTrk; i++)
    {
        u32_t c = 0u;

        for (j = 0u; j < nObj; j++)
        {
            if (gW[i][j] > TRK_MATCH_EPS)
            {
                c++;
            }
        }
        ti[i] = c;
    }
    for (j = 0u; j < nObj; j++)
    {
        u32_t c = 0u;

        for (i = 0u; i < nTrk; i++)
        {
            if (gW[i][j] > TRK_MATCH_EPS)
            {
                c++;
            }
        }
        tj[j] = c;
    }
    for (i = 0u; i < nTrk; i++)
    {
        for (j = 0u; j < nObj; j++)
        {
            if ((gW[i][j] > TRK_MATCH_EPS) && (ti[i] == 1u) && (tj[j] == 1u))
            {
                match[j] = (s32_t)i;
            }
        }
    }
}

/*____________________ interface ______________________*/
void Trk_MatchSetObjs(const Trk_ObjS_t* objs, u32_t n)
{
    if (n > TRK_MAX_OBJS)
    {
        n = TRK_MAX_OBJS;
    }
    memcpy(gObjs, objs, sizeof(Trk_ObjS_t) * n);
    gNObjs = n;
}

const Trk_ObjS_t* Trk_MatchGetObjs(u32_t* n)
{
    if (n != NULL)
    {
        *n = gNObjs;
    }
    return gObjs;
}

// 冲突子图 KM (Python _km_solve): Cj = 待解列; Ci = 未被预填占用且有待解可连边的行
static void mKmSolve(u32_t nTrk, u32_t nObj, s32_t* match)
{
    u32_t cj[TRK_MAX_OBJS];
    u32_t ci[TRK_MAX_TRKS];
    u32_t ncj = 0u;
    u32_t nci = 0u;
    u32_t nji;
    u32_t i;
    u32_t j;

    if (nObj == 0u)
    {
        return;
    }
    for (j = 0u; j < nObj; j++)
    {
        if (match[j] == TRK_MATCH_UNMATCHED)
        {
            cj[ncj++] = j;
        }
    }
    for (i = 0u; i < nTrk; i++)
    {
        u8_t pre = FALSE;
        u8_t has = FALSE;

        for (j = 0u; j < nObj; j++)
        {
            if (match[j] == (s32_t)i)
            {
                pre = TRUE;
            }
        }
        if (pre == FALSE)
        {
            for (j = 0u; j < ncj; j++)
            {
                if (gW[i][cj[j]] > TRK_MATCH_EPS)
                {
                    has = TRUE;
                }
            }
        }
        if ((pre == FALSE) && (has != FALSE))
        {
            ci[nci++] = i;
        }
    }
    if (nci == 0u)
    {
        return;
    }
    nji = (nci > ncj) ? nci : ncj;
    if (nji > KM_NMAX)
    {
        return;
    }
    gNji = nji;
    // Ws (Ni, Nji): 列不足 Nji 的位置为 0
    for (i = 0u; i < nci; i++)
    {
        for (j = 0u; j < nji; j++)
        {
            gWs[(i * nji) + j] = (j < ncj) ? gW[ci[i]][cj[j]] : 0.0;
        }
    }
    // 行顶标 = 行最大权, 列顶标 = 0
    for (j = 0u; j < nji; j++)
    {
        gLj[j] = 0.0;
        gGm[j] = TRK_MATCH_UNMATCHED;
    }
    for (i = 0u; i < nji; i++)
    {
        gLi[i] = 0.0;
    }
    for (i = 0u; i < nci; i++)
    {
        f64_t mx = gWs[(i * nji) + 0u];

        for (j = 1u; j < nji; j++)
        {
            if (gWs[(i * nji) + j] > mx)
            {
                mx = gWs[(i * nji) + j];
            }
        }
        gLi[i] = mx;
    }
    for (i = 0u; i < nci; i++)
    {
        while (1)
        {
            f64_t inc;
            u8_t hasInc = FALSE;

            memset(gVi, 0, (size_t)nji);
            memset(gVj, 0, (size_t)nji);
            for (j = 0u; j < nji; j++)
            {
                gSlack[j] = INFINITY;
            }
            if (kmDfs(i) != FALSE)
            {
                break;
            }
            // inc = min(slack[~Vj])
            inc = INFINITY;
            for (j = 0u; j < nji; j++)
            {
                if ((gVj[j] == 0u) && (gSlack[j] < inc))
                {
                    inc = gSlack[j];
                    hasInc = TRUE;
                }
            }
            if (hasInc == FALSE)
            {
                break;   // 无可更新列 (全 Inf): 防死循环
            }
            for (j = 0u; j < nji; j++)
            {
                if (gVi[j] != 0u)
                {
                    gLi[j] -= inc;
                }
                if (gVj[j] != 0u)
                {
                    gLj[j] += inc;
                }
            }
        }
    }
    for (j = 0u; j < ncj; j++)
    {
        s32_t ii = gGm[j];

        if ((ii != TRK_MATCH_UNMATCHED) && ((u32_t)ii < nci) && (gWs[((u32_t)ii * nji) + j] > TRK_MATCH_EPS))
        {
            match[cj[j]] = (s32_t)ci[ii];
        }
    }
}

// 关联主流程: 建表 → 唯一边直接配对 → 冲突子图 KM → 结果分类
void Trk_MatchRun(const Trk_S_t* trks, u32_t nTrk, const Trk_Param_t* prm, Trk_Match_t* res)
{
    s32_t match[TRK_MAX_OBJS];
    u8_t mt[TRK_MAX_TRKS];
    u8_t mo[TRK_MAX_OBJS];
    u32_t j;

    memset(res, 0, sizeof(Trk_Match_t));
    if (nTrk > TRK_MAX_TRKS)
    {
        nTrk = TRK_MAX_TRKS;
    }
    mBuildCost(trks, nTrk, prm);
    mBuildGraph(nTrk, gNObjs, match);
    mKmSolve(nTrk, gNObjs, match);
    memset(mt, 0, (size_t)nTrk);
    memset(mo, 0, (size_t)gNObjs);
    for (j = 0u; j < gNObjs; j++)
    {
        s32_t i = match[j];

        if ((i >= 0) && ((u32_t)i < nTrk))
        {
            res->trkIdx[res->nMatched] = (u32_t)i;   // 按观测下标升序, 同 Python 遍历 match 的顺序
            res->objIdx[res->nMatched] = j;
            res->nMatched++;
            mt[i] = 1u;
            mo[j] = 1u;
        }
    }
    for (j = 0u; j < nTrk; j++)
    {
        if (mt[j] == 0u)
        {
            res->unmatchTrk[res->nUnmatchTrk++] = j;
        }
    }
    for (j = 0u; j < gNObjs; j++)
    {
        if (mo[j] == 0u)
        {
            res->unmatchObj[res->nUnmatchObj++] = j;
        }
    }
}
