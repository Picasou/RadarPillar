#ifndef TRK_INTERNAL_H
#define TRK_INTERNAL_H

// tracker C 内部接口: 模块间只经此头交互, 对外只暴露 trk_api.h

#include <stdio.h>
#include <string.h>
#include <math.h>

#include "trk_api.h"
#include "trk_model_pack.h"
#include "trk_platform.h"
#include "trk_postprocess.h"
#include "trk_sched.h"
#include "nnc.h"       // native 后端依赖 nn_com 类型 (Nnc_Ctx_t / Nnc_Det_t)

#ifdef __cplusplus
extern "C"
{
#endif

/*____________________ macros _________________________*/
#define TRK_PTS_FEAT       (6u)      // 前端点云列数 [x,y,z,dop_x_gnd,dop_y_gnd,rcs]
#define TRK_MSR_FEAT       (18u)     // build_msr_features 列数
#define TRK_HIST_LEN       (64u)     // 航迹历史长度 (schemas.HISTORY_LEN)
#define TRK_EPS_TURN       (1e-4)    // c_state_compensate 的转弯判定阈值
#define TRK_IS_TURNING(w)  ((w) >= TRK_EPS_TURN || (w) <= -TRK_EPS_TURN)
#define TRK_PI             (3.14159265358979323846)

// 管理常量 (manager.py)
#define TRK_PROB_INIT       (55)
#define TRK_PROB_GAIN       (10)
#define TRK_PROB_LOSS       (15)
#define TRK_MERGE_MIN_SPEED (0.5)
// updater.py
#define TRK_SMOOTH_TAU          (5.0)
#define TRK_HEADING_ALPHA       (0.3)
#define TRK_HEADING_BETA        (0.05)
#define TRK_HEADING_W_CLAMP_DPS (90.0)
#define TRK_ACC_CLAMP_MPS2      (10.0)
// matcher.py
#define TRK_MATCH_EPS         (1e-6)
#define TRK_MATCH_UNMATCHED   (-1)
#define TRK_MAHA_SCALE        (1.5)
#define TRK_DEFAULT_LEN_M     (5.0)
#define TRK_DEFAULT_WID_M     (2.0)
#define TRK_MIN_SIZE_M        (0.1)
#define TRK_MIN_SPEED_MPS     (0.5)

/*____________________ log / util (trk_util.c) ____________________*/
// 日志开关由 gTrkLogEnable 控制; ERROR 级恒输出
typedef enum { TRK_LOG_ERR = 0, TRK_LOG_INFO, TRK_LOG_DBG } Trk_LogLevel_t;
extern u8_t gTrkLogEnable;
void Trk_Log(Trk_LogLevel_t lvl, const char* fmt, ...);
// 角度归一: 任意角度 (deg) → (-180, 180]
f64_t Trk_Wrap180(f64_t h);
// ego 运动补偿: (x,y,vx,vy) 从上一周期 ego 系推到当前 ego 系, 写入 out[4]; vdd=NULL 或 cycleS<=0 透传
void Trk_StateCompensate(f64_t x, f64_t y, f64_t vx, f64_t vy, const Trk_Vdd_t* vdd,
                         f64_t cycleS, f64_t* out);
// 单调时钟 (ns)
u64_t Trk_TimeNs(void);
#define TRK_NS_PER_MS (1000000.0)

/*____________________ replay (trk_replay.c) ____________________*/
// 打开序列目录 (<inputPath>/radar.default/), vds 回填; 失败返回 FALSE
u8_t Trk_ReplayOpen(const char* inputPath, const Trk_Cfg_t* cfg, Trk_Vds_t* vdsOut);
// 取下一帧 (delay=1 配 vdd); 序列结束返回 FALSE
u8_t Trk_ReplayNext(Trk_In_t* in);
void Trk_ReplayClose(void);

/*____________________ feature (trk_feature.c) ____________________*/
// 整帧编码 → pts6 (num x 6: x,y,z,dop_x_gnd,dop_y_gnd,rcs) 与 roiMask (num);
// 超过 maxPts 的点截断不编码 (与 api 层截断口径一致); 返回 ROI 内点数
u32_t Trk_FeatureBuild(const Trk_In_t* in, const f32_t* pcr, f32_t* pts6, u8_t* roiMask, u32_t maxPts);

/*____________________ model (trk_model.c, native 后端) ____________________*/
#define TRK_MODEL_FAILED (0xFFFFFFFFu)
#define TRK_MAX_BRANCH   (3u)     // 部署三分支 (near/middle/far); 单支配置亦兼容

// 加载单支模型包目录并构建 nn_com 上下文 (实例 0); 失败返回 FALSE
u8_t Trk_ModelOpen(const char* dir, const Trk_Cfg_t* cfg);
// 加载多支模型包 (dirs[0..count), 按序列顺序串行执行); 失败时整体释放
u8_t Trk_ModelOpenBranches(const char* const dirs[], u32_t count, const Trk_Cfg_t* cfg);
// 已打开分支数
u32_t Trk_ModelBranchCount(void);
// 输入区直通: 唯一图输入张量视图 (data/cap 为包内 pts 区), 未加载返回 FALSE
u8_t Trk_ModelInputBuf(Nnc_Tensor_t* out);
u8_t Trk_ModelBranchInputBuf(u32_t idx, Nnc_Tensor_t* out);
// 内存复用开关: 多支时三支共享 ctx/激活区/工作区/同权权重 (默认开); 须在 Open 前调用。
// 关闭后与三支各持的旧行为逐字节一致, 供对拍基线; 环境变量 TRK_MODEL_REUSE=0 等效
void Trk_ModelSetReuse(u8_t on);
u8_t Trk_ModelReuseEnabled(void);
// 内部通用图执行与只读上下文, 用于与独立 host runner 对拍 (单支接口只操作实例 0)
u8_t Trk_ModelExecute(const Nnc_Tensor_t* inputs, u32_t count);
u8_t Trk_ModelBranchExecute(u32_t idx, const Nnc_Tensor_t* inputs, u32_t count);
const Nnc_Ctx_t* Trk_ModelContext(void);
const Nnc_Ctx_t* Trk_ModelBranchContext(u32_t idx);
// 测试侧逐 op 观察钩子: 生产不设置; 回调内须立即拷走数据 (作用于实例 0)
void Trk_ModelSetHook(void (*hook)(void* arg, u32_t opIndex), void* arg);
// 单帧推理: 返回检测数; TRK_MODEL_FAILED 表示 Fault, 不与零检测混淆
u32_t Trk_ModelRun(const f32_t* pts6, u32_t n, Nnc_Det_t* dets, u32_t cap);
u32_t Trk_ModelBranchRun(u32_t idx, const f32_t* pts6, u32_t n, Nnc_Det_t* dets, u32_t cap);
// 多分支串行推理 + 全局 velocity-ellipse 合并; 返回合并后检测数
u32_t Trk_ModelRunBranches(const f32_t* pts6, u32_t n, Nnc_Det_t* dets, u32_t cap);
void Trk_ModelClose(void);

#ifdef __cplusplus
}
#endif

#endif
