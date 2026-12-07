#include "trk_tracker.h"

// 航迹历史: 逐帧写滤波后状态, 索引=帧; 对齐 tracker/python/schemas.py 的 TrkHistory

/*____________________ interface ______________________*/
void Trk_HistPush(Trk_Hist_t* h, f64_t x, f64_t y, f64_t vx, f64_t vy, f64_t heading)
{
    u32_t i;

    if (h->tailIdx >= TRK_HIST_LEN)
    {
        // 满则整体左移一格, 写入游标退到末位, 窗头指针随移
        for (i = 0u; i < (TRK_HIST_LEN - 1u); i++)
        {
            h->x[i] = h->x[i + 1u];
            h->y[i] = h->y[i + 1u];
            h->vx[i] = h->vx[i + 1u];
            h->vy[i] = h->vy[i + 1u];
            h->heading[i] = h->heading[i + 1u];
        }
        h->tailIdx = TRK_HIST_LEN - 1u;
        h->headIdx = (h->headIdx > 0u) ? (h->headIdx - 1u) : 0u;
    }
    i = h->tailIdx;
    h->x[i] = x;
    h->y[i] = y;
    h->vx[i] = vx;
    h->vy[i] = vy;
    h->heading[i] = heading;
    h->tailIdx = i + 1u;
}

void Trk_HistReset(Trk_Hist_t* h)
{
    memset(h, 0, sizeof(Trk_Hist_t));
}
