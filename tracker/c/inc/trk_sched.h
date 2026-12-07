#ifndef TRK_SCHED_H
#define TRK_SCHED_H

// 多核调度: 按 nn_com 算子表顺序执行, 数据可分的算子按行/柱并行
// coreNum > 1 时由 Trk_ModelRun 调用; coreNum == 1 保持 nnc_net_run 原路径

#include "nnc.h"

#ifdef __cplusplus
extern "C"
{
#endif

/*____________________ interface ______________________*/
// 整网推理: ctx 为已绑定 buf / ops / param 的上下文; 返回 TRUE/FALSE
u8_t Trk_SchedRun(Nnc_Ctx_t* ctx, u32_t coreNum, u32_t coreMask);
// 释放调度层线程私有工作区
void Trk_SchedDeinit(void);

#ifdef __cplusplus
}
#endif

#endif
