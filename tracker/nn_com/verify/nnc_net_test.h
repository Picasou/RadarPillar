#ifndef NNC_NET_TEST_H_
#define NNC_NET_TEST_H_

// 整网对拍程序的共享声明 (仅 verify/ 内部)

#include "nnc_net_plan.h"

/*____________________ struct _________________________*/
typedef struct
{
    char name[32];
    u32_t c;
    u32_t h;
    u32_t w;
    size_t off;
} Nnc_RefNode_t;

typedef struct
{
    u32_t nNodes;
    Nnc_RefNode_t node[NET_NODE_MAX];
    u32_t logitsOff;
    u32_t logitsH;
    u32_t logitsW;
    u32_t nDets;
} Nnc_FrameMeta_t;

// 一帧的对拍结果
typedef struct
{
    u8_t ok;
    double nodeMaxAbs[NET_NODE_MAX];
    double nodeMeanAbs[NET_NODE_MAX];
    size_t nodeBad[NET_NODE_MAX];
    double logitsMaxAbs;
    double logitsMeanAbs;
    u32_t refDets;
    u32_t gotDets;
    double detMaxAbs;      // 同序位置配对后 x/y/vx/vy/score 的最大误差
    u32_t pillarNum;
    u32_t refPillars;
} Nnc_FrameResult_t;

// 测试汇总 (各子测试累加, 任一 FAIL 或 SKIP 则总失败: SKIP = golden 缺失, 不得当作通过)
typedef struct
{
    FILE* rep;
    u32_t cases;
    u32_t pass;
    u32_t fail;
    u32_t skip;
} Nnc_NetSum_t;

/*____________________ interface ______________________*/
// nnc_net_case.c
u8_t net_frame_meta(const Nnc_Meta_t* fm, Nnc_FrameMeta_t* out);
u8_t net_alloc_bufs(Nnc_Ctx_t* ctx);
void net_bufs_free(void);
u32_t net_check_guards(void);
u8_t net_run_segments(Nnc_Ctx_t* ctx, const Nnc_OpEntry_t* ops0, const Nnc_NetPlan_t* plan,
                      const Nnc_FrameMeta_t* fm, const f32_t* ref, Nnc_FrameResult_t* res,
                      double atol, double rtol);

// nnc_net_params.c
u8_t net_get_f(const Nnc_Meta_t* wm, const char* key, u32_t idx, f32_t* dst);
u8_t net_get_u(const Nnc_Meta_t* wm, const char* key, u32_t idx, u32_t* dst);

// nnc_net_ellipse.c: ellipse 解码用例对拍, 返回 FAIL 数
u32_t net_test_ellipse(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum);

// nnc_net_dense.c: 稠密整网多帧对拍, 返回 FAIL 数; maxFrames=0 表示全部
u32_t net_test_dense(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum, u32_t maxFrames);

// nnc_net_sparse.c: 稀疏链走表 + 与直调对拍
u32_t net_test_sparse_chain(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum);

// nnc_net_sched.c: net_run 调度错误用例 (状态机 / 算子表错误 / 容量)
u32_t net_test_schedule(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum);

// nnc_net_robust.c: pillarize 健壮性
u32_t net_test_robust(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum);

// nnc_net_robust2.c: 其余算子直调健壮性
u32_t net_test_robust_ops(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum);

void net_sp_free(void);
void rb_free(void);
void r2_free(void);

// nnc_net_audit.c: 资源审计 (sizeof / 各区占比 / 栈高水位 / 无 malloc 确认)
u32_t net_test_audit(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum);

// nnc_net_test.c
void net_line(Nnc_NetSum_t* sum, const char* sect, const char* name, int ok, const char* fmt, ...);
void net_skip(Nnc_NetSum_t* sum, const char* sect, const char* name, const char* fmt, ...);

#endif
