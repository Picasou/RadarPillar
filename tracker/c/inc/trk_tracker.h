#ifndef TRK_TRACKER_H
#define TRK_TRACKER_H

// tracker 内部数据结构: 航迹全精度状态 / 关联结果 / 管理参数
// 行为对齐 tracker/python/modules/{filter,updater,matcher,manager}.py

#include "trk_internal.h"

#ifdef __cplusplus
{
#endif

/*____________________ struct _________________________*/
// 浮点目标 (检测输出, 与 Python Obj 对应)
typedef struct
{
    f64_t x;
    f64_t y;
    f64_t z;
    f64_t vx;
    f64_t vy;
    f64_t doppler;      // 径向速度 (本链路检测无此项, 恒 0)
    f64_t length;
    f64_t width;
    f64_t height;
    f64_t heading;      // deg
    s32_t type;
    f64_t score;
    u8_t ispassable;
} Trk_ObjS_t;

// 航迹历史 (对齐 TrkHistory): 逐帧写滤波后状态, 索引=帧
typedef struct
{
    f64_t wt;           // 累计 ego 旋转 (rad)
    f64_t dx;           // 累计 ego 位移
    f64_t dist;         // 累计 ego 路程
    u32_t headIdx;      // 差分窗头指针
    u32_t tailIdx;      // 写入游标, [0, tailIdx) 为已写
    f64_t x[TRK_HIST_LEN];
    f64_t y[TRK_HIST_LEN];
    f64_t vx[TRK_HIST_LEN];
    f64_t vy[TRK_HIST_LEN];
    f64_t heading[TRK_HIST_LEN];
} Trk_Hist_t;

// 单航迹 (对齐 Python Trk, 全 f64)
typedef struct
{
    // 运动学
    f64_t x, y, z;
    f64_t vx, vy;
    f64_t doppler;
    f64_t ax, ay;
    f64_t headingDeg;
    f64_t yawRateDegs;
    // ID / 尺寸 / 生命
    u32_t id;
    f64_t width, height, length;
    f64_t lifetimeS;
    // 标准差
    f64_t xStd, yStd, zStd;
    f64_t vxStd, vyStd;
    f64_t axStd, ayStd;
    f64_t xyPosCov, xyVelCov, xyAccCov;
    f64_t widthStd, heightStd, lengthStd;
    f64_t headingStdDeg;
    f64_t yawRateStdDegs;
    // 分类 / 概率 / 状态
    s32_t type;
    s32_t typeConfi;
    u8_t obstacleProb;      // 输出锁存 [0|1]
    s32_t existenceProb;
    s32_t motionStatus;
    s32_t measurementStatus; // 连续未量测帧数
    u8_t passableStatus;
    u8_t relVel;
    u8_t relAcc;
    // 协方差 + 历史
    f64_t cov[4][4];
    Trk_Hist_t hist;
    // 工作字段
    u8_t velInit;
    f64_t detScore;
} Trk_S_t;

// 关联结果 (对齐 Matches)
typedef struct
{
    u32_t nMatched;
    u32_t trkIdx[TRK_MAX_TRKS];     // matched 对的航迹下标
    u32_t objIdx[TRK_MAX_TRKS];     // matched 对的观测下标
    u32_t nUnmatchTrk;
    u32_t unmatchTrk[TRK_MAX_TRKS];
    u32_t nUnmatchObj;
    u32_t unmatchObj[TRK_MAX_OBJS];
} Trk_Match_t;

// tracker 参数 (对齐 cfg.yaml 的 FILTER/MATCH/MANAGER/VELOCITY 段)
typedef struct
{
    // FILTER.para.para_kf (dim=4, q_acc=5, R=diag(0.5,0.5,2,2))
    u32_t kfDim;
    f64_t kfQacc;
    f64_t kfR[4][4];
    // MATCH (gap_type=1 欧氏, gap_dim=2, weight=[1,1,1], thresh=2.0)
    f64_t matchThresh;
    // MANAGER
    s32_t birthHeat;
    s32_t deathHeat;
    s32_t probOutput;
    f64_t mergeDist;
    f64_t mergeLenM;
    f64_t mergeWidM;
    f64_t mergeHeadingTolDeg;
    f64_t mergeSpeedTolMps;
    f64_t birthMinRange;
    f64_t birthPosStd;
    f64_t birthVelStd;
    // adapter (MANAGER.adapter): smooth=1 尺寸/航向走 α-β 平滑; markov=1 类型后验更新
    u8_t smooth;
    u8_t markovEnable;
    f64_t pStay;
    f64_t accuracy;
    u32_t nTypes;
    // VELOCITY (enable=1, window_s=1.0, alpha=0.5, beta=0.5)
    u8_t velEnable;
    f64_t velWindowS;
    f64_t velAlpha;
    f64_t velBeta;
    // 运行时
    f64_t cycleS;
    f32_t pcr[6];
} Trk_Param_t;

#ifdef __cplusplus
}
#endif

/*____________________ interface ____________________*/
// history (trk_hist.c)
// 历史追加: 滤波后状态写入队尾, 满则整体左移一格 (headIdx 随移) —— TrkHistory.push
void Trk_HistPush(Trk_Hist_t* h, f64_t x, f64_t y, f64_t vx, f64_t vy, f64_t heading);
void Trk_HistReset(Trk_Hist_t* h);

// filter (trk_filter.c): KF dim=4
void Trk_FilterPredict(Trk_S_t* t, const Trk_Vdd_t* vdd, const Trk_Param_t* prm);
void Trk_FilterUpdate(Trk_S_t* t, const Trk_ObjS_t* obj, const Trk_Param_t* prm);

// match (trk_match.c)
void Trk_MatchSetObjs(const Trk_ObjS_t* objs, u32_t n);
const Trk_ObjS_t* Trk_MatchGetObjs(u32_t* n);
void Trk_MatchRun(const Trk_S_t* trks, u32_t nTrk, const Trk_Param_t* prm, Trk_Match_t* res);

// update (trk_update.c)
void Trk_UpdateInit(const Trk_Param_t* prm);
void Trk_UpdateRun(const Trk_Match_t* m, Trk_S_t* trks, Trk_ObjS_t* objs, const Trk_Param_t* prm);
void Trk_UpdatePrune(const Trk_S_t* trks, u32_t nTrk);
void Trk_UpdateReset(void);

// manage (trk_manage.c): 四阶段按 create → delete → merge → output 顺序调用
void Trk_ManageCreate(const u32_t* unmatchObj, u32_t nUnmatchObj, Trk_S_t* trks, u32_t* nTrk,
                      const Trk_Param_t* prm);
void Trk_ManageDelete(Trk_S_t* trks, u32_t* nTrk, const Trk_Param_t* prm);
void Trk_ManageMerge(Trk_S_t* trks, u32_t* nTrk, const Trk_Param_t* prm);
void Trk_ManageOutput(Trk_S_t* trks, u32_t nTrk, const Trk_Param_t* prm);

// output (trk_output.c): 航迹状态 → 64B 记录 (_trk_to_raw 量化口径)
void Trk_OutFromState(const Trk_S_t* t, Trk_t* r);

#endif
