#define _GNU_SOURCE   // sched_setaffinity / CPU_SET
#include "trk_internal.h"
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

// 平台层: 常驻线程池 + pthread_barrier
// 每轮 Trk_PlatRun: 主线程写作业并广播, 所有线程各跑一个 [begin,end) 段
// 主线程在 barrier 等齐, 天然同步, 上层无需额外锁

/*____________________ struct _________________________*/
typedef struct
{
    pthread_t th;
    u32_t tid;      // 1..coreNum-1 (0 是主线程)
    u32_t seen;     // 已处理到的作业代号
} PlatWorker_t;

/*____________________ data _________________________*/
static pthread_mutex_t gPlatMtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gPlatCv = PTHREAD_COND_INITIALIZER;
static pthread_barrier_t gPlatBar;
static PlatWorker_t gPlatWorker[TRK_CORE_MAX];
static void (*gPlatFn)(void* arg, u32_t tid, u32_t begin, u32_t end);
static void* gPlatArg;
static u32_t gPlatWork;
static u32_t gPlatGen;
static u32_t gPlatStop;
static u32_t gPlatNum;
static u32_t gPlatMask;

/*____________________ function _____________________*/
static void platPin(u32_t tid);

// 线程 i 的执行段: 均分 [0,n)
static void platRange(u32_t tid, u32_t n, u32_t* b, u32_t* e)
{
    u64_t lo = (u64_t)n * (u64_t)tid / (u64_t)gPlatNum;
    u64_t hi = (u64_t)n * (u64_t)(tid + 1u) / (u64_t)gPlatNum;

    *b = (u32_t)lo;
    *e = (u32_t)hi;
}

// worker 主循环: 等作业 → 执行 → barrier
static void* platThread(void* arg)
{
    PlatWorker_t* w = (PlatWorker_t*)arg;
    void (*fn)(void*, u32_t, u32_t, u32_t);
    void* job;
    u32_t n;
    u32_t b;
    u32_t e;

    platPin(w->tid);   // 绑核必须在本线程内调用
    pthread_mutex_lock(&gPlatMtx);
    for (;;)
    {
        while ((w->seen == gPlatGen) && (gPlatStop == 0u))
        {
            pthread_cond_wait(&gPlatCv, &gPlatMtx);
        }
        if (gPlatStop != 0u)
        {
            break;
        }
        w->seen = gPlatGen;
        fn = gPlatFn;
        job = gPlatArg;
        n = gPlatWork;
        pthread_mutex_unlock(&gPlatMtx);

        platRange(w->tid, n, &b, &e);
        if (b < e)
        {
            fn(job, w->tid, b, e);
        }
        pthread_barrier_wait(&gPlatBar);
        pthread_mutex_lock(&gPlatMtx);
    }
    pthread_mutex_unlock(&gPlatMtx);
    return NULL;
}

// 绑核: cpu = coreMask 内第 tid 个置位
static void platPin(u32_t tid)
{
    u32_t cpu = 0u;
    u32_t seen = 0u;
    u32_t i;
    cpu_set_t set;

    for (i = 0u; (i < 32u) && (seen <= tid); i++)
    {
        if ((gPlatMask & (1u << i)) != 0u)
        {
            if (seen == tid)
            {
                cpu = i;
                break;
            }
            seen++;
        }
    }
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0)
    {
        Trk_Log(TRK_LOG_DBG, "platform: 绑核 cpu%u 失败 (tid=%u), 继续不绑", cpu, tid);
    }
}

/*____________________ interface ______________________*/
u8_t Trk_PlatInit(u32_t coreNum, u32_t coreMask)
{
    u32_t bits = 0u;
    u32_t i;
    pthread_barrierattr_t attr;
    int rc;

    Trk_PlatDeinit();
    if ((coreNum == 0u) || (coreNum > TRK_CORE_MAX))
    {
        Trk_Log(TRK_LOG_ERR, "platform: coreNum=%u 超出 1..%u", coreNum, TRK_CORE_MAX);
        return FALSE;
    }
    if (coreMask == 0u)
    {
        coreMask = (1u << coreNum) - 1u;
    }
    for (i = 0u; i < 32u; i++)
    {
        if ((coreMask & (1u << i)) != 0u)
        {
            bits++;
        }
    }
    if (bits < coreNum)
    {
        Trk_Log(TRK_LOG_ERR, "platform: coreMask=0x%x 只有 %u 个核, 不足 coreNum=%u", coreMask, bits, coreNum);
        return FALSE;
    }
    gPlatNum = coreNum;
    gPlatMask = coreMask;
    if (coreNum == 1u)
    {
        return TRUE;
    }
    // 主线程也绑定到核 0, 与 worker 错开
    platPin(0u);
    rc = pthread_barrierattr_init(&attr);
    if (rc != 0)
    {
        return FALSE;
    }
    rc = pthread_barrier_init(&gPlatBar, &attr, coreNum);
    pthread_barrierattr_destroy(&attr);
    if (rc != 0)
    {
        Trk_Log(TRK_LOG_ERR, "platform: barrier 初始化失败 rc=%d", rc);
        return FALSE;
    }
    gPlatStop = 0u;
    gPlatGen = 0u;
    for (i = 1u; i < coreNum; i++)
    {
        gPlatWorker[i].tid = i;
        gPlatWorker[i].seen = 0u;
        rc = pthread_create(&gPlatWorker[i].th, NULL, platThread, &gPlatWorker[i]);
        if (rc != 0)
        {
            Trk_Log(TRK_LOG_ERR, "platform: 线程 %u 创建失败 rc=%d", i, rc);
            if (i > 1u)
            {
                gPlatNum = i;   // 只回收已建成的 1..i-1
                Trk_PlatDeinit();
            }
            else
            {
                pthread_barrier_destroy(&gPlatBar);
                gPlatNum = 0u;
                gPlatMask = 0u;
                gPlatStop = 0u;
                gPlatGen = 0u;
            }
            return FALSE;
        }
    }
    Trk_Log(TRK_LOG_INFO, "platform: %u 线程就绪, coreMask=0x%x", coreNum, coreMask);
    return TRUE;
}

void Trk_PlatDeinit(void)
{
    u32_t i;

    if (gPlatNum <= 1u)
    {
        gPlatNum = 0u;
        gPlatMask = 0u;
        return;
    }
    pthread_mutex_lock(&gPlatMtx);
    gPlatStop = 1u;
    pthread_cond_broadcast(&gPlatCv);
    pthread_mutex_unlock(&gPlatMtx);
    for (i = 1u; i < gPlatNum; i++)
    {
        pthread_join(gPlatWorker[i].th, NULL);
    }
    pthread_barrier_destroy(&gPlatBar);
    gPlatNum = 0u;
    gPlatMask = 0u;
    gPlatStop = 0u;
    gPlatGen = 0u;
    gPlatFn = NULL;
    gPlatArg = NULL;
    gPlatWork = 0u;
}

u32_t Trk_PlatCoreNum(void)
{
    return gPlatNum;
}

u32_t Trk_PlatCoreMask(void)
{
    return gPlatMask;
}

void Trk_PlatRun(void (*fn)(void* arg, u32_t tid, u32_t begin, u32_t end), void* arg, u32_t n)
{
    u32_t b;
    u32_t e;

    if ((fn == NULL) || (gPlatNum == 0u))
    {
        return;
    }
    if (gPlatNum == 1u)
    {
        platRange(0u, n, &b, &e);
        if (b < e)
        {
            fn(arg, 0u, b, e);
        }
        return;
    }
    pthread_mutex_lock(&gPlatMtx);
    gPlatFn = fn;
    gPlatArg = arg;
    gPlatWork = n;
    gPlatGen++;
    pthread_cond_broadcast(&gPlatCv);
    pthread_mutex_unlock(&gPlatMtx);

    platRange(0u, n, &b, &e);
    if (b < e)
    {
        fn(arg, 0u, b, e);
    }
    pthread_barrier_wait(&gPlatBar);
}
