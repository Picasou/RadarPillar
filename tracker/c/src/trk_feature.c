#include "trk_internal.h"

// 特征编码: Trk_Det_t → 前端 6 列点云 (x,y,z,dop_x_gnd,dop_y_gnd,rcs)
// 对齐 pcdet build_msr_features + PointFeatureEncoder(used_feature_list) + mask_points_by_range:
//   极坐标 → 直角 (float64 运算后转 f32), 径向速度投影, 地面系 ego 补偿

/*____________________ interface ______________________*/
// 单点 → 6 列特征; 返回该点是否落在 ROI 内 (闭区间 x/y, 同 mask_points_by_range)
static u8_t featOne(const Trk_Det_t* d, f64_t ego, f64_t yr, const f32_t* pcr, f32_t* out)
{
    f64_t r = (f64_t)((f32_t)((f64_t)d->range_cm / 100.0));        // range_m 先落 f32 再参与运算
    f64_t theta = (f64_t)((f32_t)((f64_t)d->azimuth_cdeg / 100.0 * TRK_PI / 180.0));
    f64_t phi = (f64_t)((f32_t)((f64_t)d->elevation_cdeg / 100.0 * TRK_PI / 180.0));
    f64_t doppler = (f64_t)((f32_t)((f64_t)d->doppler_cms / 100.0));
    f64_t cosPhi = cos(phi);
    f64_t cosT = cos(theta);
    f64_t sinT = sin(theta);
    f64_t x = r * cosPhi * cosT;
    f64_t y = r * cosPhi * sinT;
    f64_t dopX = doppler * cosT;
    f64_t dopY = doppler * sinT;

    out[0] = (f32_t)x;
    out[1] = (f32_t)y;
    // z 用 rg*sin(elv) 重算 (build_msr_features 口径), 不含 vds.zPosM: loader 的 z_m 字段在特征编码时被丢弃
    out[2] = (f32_t)(r * sin(phi));
    out[3] = (f32_t)(dopX - ego);
    out[4] = (f32_t)(dopY + ego * tan(yr));
    out[5] = (f32_t)d->rcs;
    return (u8_t)((out[0] >= pcr[0]) && (out[0] <= pcr[3]) &&
                  (out[1] >= pcr[1]) && (out[1] <= pcr[4]));
}

// 整帧编码: 写 pts6 (num x 6) 与 roiMask (num, 超过 maxPts 的点截断); 返回 ROI 内点数
u32_t Trk_FeatureBuild(const Trk_In_t* in, const f32_t* pcr, f32_t* pts6, u8_t* roiMask, u32_t maxPts)
{
    f64_t ego = (f64_t)in->vdd.speedMps;
    f64_t yr = (ego > 0.5) ? (f64_t)in->vdd.yawRateRadps : 0.0;   // detector.run: ego<=0.5 时 yaw 置 0
    u32_t n = (u32_t)in->detNum;
    u32_t i;
    u32_t nRoi = 0u;

    if (n > maxPts)
    {
        n = maxPts;
    }
    for (i = 0u; i < n; i++)
    {
        u8_t inRoi = featOne(&in->dets[i], ego, yr, pcr, &pts6[i * TRK_PTS_FEAT]);

        roiMask[i] = inRoi;
        if (inRoi != 0u)
        {
            nRoi++;
        }
    }
    return nRoi;
}
