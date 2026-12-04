#include "nnc_com.h"
#include <time.h>

// time: 单调时钟纳秒, x86 与 Linux aarch64 同用 clock_gettime

/*____________________ interface ______________________*/
u64_t nnc_time_ns(void)
{
    struct timespec ts;

    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
    {
        return 0u;
    }
    return ((u64_t)ts.tv_sec * 1000000000ull) + (u64_t)ts.tv_nsec;
}
