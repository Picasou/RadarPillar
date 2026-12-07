#include "trk_internal.h"
#include <stdarg.h>
#include <time.h>

// 公共工具: 日志 / 角度归一 / ego 运动补偿 (对齐 tracker/python/utils/common.py)

/*____________________ data _________________________*/
u8_t gTrkLogEnable = 0u;   // 由 Trk_Init 按 cfg.logEnable 置位

/*____________________ interface ______________________*/
void Trk_Log(Trk_LogLevel_t lvl, const char* fmt, ...)
{
    va_list ap;

    if ((lvl != TRK_LOG_ERR) && (gTrkLogEnable == 0u))
    {
        return;
    }
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}

// 角度归一: 任意角度 (deg) → (-180, 180]; 逐位对齐 Python `-((180.0 - h) % 360.0 - 180.0)`
// (Python 的 % 结果恒非负, 故 fmod 后对负数补一周, 运算顺序与 Python 保持一致)
f64_t Trk_Wrap180(f64_t h)
{
    f64_t m = fmod(180.0 - h, 360.0);

    if (m < 0.0)
    {
        m += 360.0;
    }
    return -(m - 180.0);
}

// obj 状态从上一周期 ego 系推到当前 ego 系 (4 维): 对齐 c_state_compensate
void Trk_StateCompensate(f64_t x, f64_t y, f64_t vx, f64_t vy, const Trk_Vdd_t* vdd,
                         f64_t cycleS, f64_t* out)
{
    f64_t dx;
    f64_t wt;

    if ((vdd == NULL) || (cycleS <= 0.0))
    {
        out[0] = x;
        out[1] = y;
        out[2] = vx;
        out[3] = vy;
        return;
    }
    dx = (f64_t)vdd->speedMps * cycleS;
    wt = (f64_t)vdd->yawRateRadps * cycleS;
    if (!TRK_IS_TURNING((f64_t)vdd->yawRateRadps))
    {
        out[0] = x - dx;
        out[1] = y;
        out[2] = vx;
        out[3] = vy;
        return;
    }
    out[0] = (x - dx) * cos(wt) + y * sin(wt);
    out[1] = -(x - dx) * sin(wt) + y * cos(wt);
    out[2] = vx * cos(wt) + vy * sin(wt);
    out[3] = -vx * sin(wt) + vy * cos(wt);
}

// 当前时间 (ns); 仅 x86 调试用, 板端可换时钟源
u64_t Trk_TimeNs(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (u64_t)ts.tv_sec * 1000000000ull + (u64_t)ts.tv_nsec;
}
