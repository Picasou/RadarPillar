#ifndef TRK_PLATFORM_H
#define TRK_PLATFORM_H

// 平台层: pthread 线程池 + 屏障 + 绑核 (coreNum 1..4, coreMask 选核)

#include "trk_types.h"

#ifdef __cplusplus
extern "C"
{
#endif

/*____________________ macros _________________________*/
#define TRK_CORE_MAX (4u)

/*____________________ interface ______________________*/
// 线程池初始化: worker 数 = coreNum-1, 线程 i 绑 coreMask 内第 i 个核; coreNum=1 不建线程
u8_t Trk_PlatInit(u32_t coreNum, u32_t coreMask);
// 停线程并回收; 可重复调用
void Trk_PlatDeinit(void);
u32_t Trk_PlatCoreNum(void);
u32_t Trk_PlatCoreMask(void);
// 并行循环: [0,n) 均分给 coreNum 个线程, fn(arg, tid, begin, end) 必须可处理空区间
void Trk_PlatRun(void (*fn)(void* arg, u32_t tid, u32_t begin, u32_t end), void* arg, u32_t n);

#ifdef __cplusplus
}
#endif

#endif
