#include "trk_tracker.h"

// 输出: 航迹全精度状态 → Trk_t (64B) 定点落盘 0200/0201
// 量化口径对齐 tracker/python/modules/output.py::_trk_to_raw

/*____________________ function _____________________*/
// Python int(round(x)): 银行家舍入 (half-to-even), 默认 FP 舍入模式下 nearbyint 与之一致
static s64_t outRound(f64_t v)
{
    return (s64_t)nearbyint(v);
}

// ctypes 整数赋值越界静默回绕: 按 N 位二补码截断 (c_int16 赋 40000 → -25536)
static s32_t outWrap(s64_t v, u32_t bits)
{
    u64_t mask = (bits >= 64u) ? ~0ull : ((1ull << bits) - 1ull);
    u64_t u = ((u64_t)v) & mask;
    u64_t sign = 1ull << (bits - 1u);

    return (s32_t)((u & sign) ? ((s64_t)u - (s64_t)(sign << 1u)) : (s64_t)u);
}

// std ×1e4: max(0, min(65535, round(v*10000)))
static u16_t outStd(f64_t v)
{
    s64_t q = outRound(v * 10000.0);

    if (q < 0)
    {
        q = 0;
    }
    if (q > 65535)
    {
        q = 65535;
    }
    return (u16_t)q;
}

// cov ×1e4: round(v*10000) & 0xFFFF
static u16_t outCov(f64_t v)
{
    return (u16_t)(outRound(v * 10000.0) & 0xFFFF);
}

/*____________________ interface ______________________*/
// 单航迹 → Trk_t; 整条记录先清零 (pad 恒 0), 再按 Python 量化口径填充
void Trk_OutFromState(const Trk_S_t* t, Trk_t* r)
{
    memset(r, 0, sizeof(Trk_t));
    r->id = (u16_t)t->id;
    r->x = (s16_t)outWrap(outRound(t->x * 100.0), 16u);
    r->y = (s16_t)outWrap(outRound(t->y * 100.0), 16u);
    r->z = (s16_t)outWrap(outRound(t->z * 100.0), 16u);
    r->vx = (s16_t)outWrap(outRound(t->vx * 100.0), 16u);
    r->vy = (s16_t)outWrap(outRound(t->vy * 100.0), 16u);
    r->ax = (s16_t)outWrap(outRound(t->ax * 100.0), 16u);
    r->ay = (s16_t)outWrap(outRound(t->ay * 100.0), 16u);
    r->heading = (s16_t)outWrap(outRound(Trk_Wrap180(t->headingDeg) * 100.0), 16u);
    r->width = (u16_t)outWrap(outRound(t->width * 100.0), 16u);
    r->length = (u16_t)outWrap(outRound(t->length * 100.0), 16u);
    r->height = (u16_t)outWrap(outRound(t->height * 100.0), 16u);
    // type: classless 模型 class_names 非数字 → label2src 空映射, 原样落盘
    r->type = (u8_t)outWrap((s64_t)t->type, 8u);
    r->typeConfi = (u8_t)outWrap((s64_t)t->typeConfi, 8u);
    r->lifetime = (u16_t)outWrap(outRound(t->lifetimeS * 100.0), 16u);
    r->motionStatus = (u8_t)outWrap((s64_t)t->motionStatus, 8u);
    r->measurementStatus = (u8_t)outWrap((s64_t)t->measurementStatus, 8u);
    r->existenceProb = (u8_t)outWrap((s64_t)t->existenceProb, 8u);
    r->obstacleProb = (u8_t)outWrap((s64_t)t->obstacleProb, 8u);
    r->passableStatus = (u8_t)outWrap((s64_t)t->passableStatus, 8u);
    // 本链路经 ego 运动补偿, 输出为绝对量 (0=absolute)
    r->relVel = 0u;
    r->relAcc = 0u;
    r->vxStd = outStd(t->vxStd);
    r->vyStd = outStd(t->vyStd);
    r->xyVelCov = outCov(t->xyVelCov);
    r->axStd = outStd(t->axStd);
    r->ayStd = outStd(t->ayStd);
    r->xyAccCov = outCov(t->xyAccCov);
    r->xStd = outStd(t->xStd);
    r->yStd = outStd(t->yStd);
    r->zStd = outStd(t->zStd);
    r->xyPosCov = outCov(t->xyPosCov);
    r->headingStd = (u8_t)outWrap(outRound(t->headingStdDeg), 8u);
    r->yawRate = (s16_t)outWrap(outRound(t->yawRateDegs * 100.0), 16u);
    r->yawRateStd = (u8_t)outWrap(outRound(t->yawRateStdDegs), 8u);
    r->lengthStd = (u8_t)outWrap(outRound(t->lengthStd), 8u);
    r->widthStd = (u8_t)outWrap(outRound(t->widthStd), 8u);
    r->heightStd = (u8_t)outWrap(outRound(t->heightStd), 8u);
}
