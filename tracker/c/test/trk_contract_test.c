#include <stdio.h>
#include <string.h>

#include "trk_api.h"
#include "trk_cfg.h"
#include "trk_model_pack.h"

// ABI 契约测试: struct 尺寸/偏移与源 0100/0101/0201 布局逐字节一致
// 判定依据: tracker/python/utils/rw_struct.py 的 Raw_DetHead / Raw_Det / Raw_Trk

static u32_t gFail;

static void check(int cond, const char* what)
{
    if (!cond)
    {
        gFail++;
        printf("  FAIL %s\n", what);
    }
}

int main(void)
{
    Trk_t t;
    unsigned char raw[64];
    u32_t i;

    printf("[contract] sizeof Trk_DetHead_t=%u Trk_Det_t=%u Trk_t=%u\n",
           (u32_t)sizeof(Trk_DetHead_t), (u32_t)sizeof(Trk_Det_t), (u32_t)sizeof(Trk_t));
    check(sizeof(Trk_DetHead_t) == 8u, "Trk_DetHead_t 8B");
    check(sizeof(Trk_Det_t) == 24u, "Trk_Det_t 24B");
    check(sizeof(Trk_t) == 64u, "Trk_t 64B");

    check(offsetof(Trk_DetHead_t, version) == 0u, "DetHead version@0");
    check(offsetof(Trk_DetHead_t, frameCnt) == 2u, "DetHead frameCnt@2");
    check(offsetof(Trk_DetHead_t, detNum) == 4u, "DetHead detNum@4");
    check(offsetof(Trk_DetHead_t, reserved) == 6u, "DetHead reserved@6");

    check(offsetof(Trk_Det_t, id) == 0u, "Det id@0");
    check(offsetof(Trk_Det_t, flags) == 2u, "Det flags@2");
    check(offsetof(Trk_Det_t, range_cm) == 4u, "Det range@4");
    check(offsetof(Trk_Det_t, doppler_cms) == 8u, "Det doppler@8");
    check(offsetof(Trk_Det_t, azimuth_cdeg) == 10u, "Det azimuth@10");
    check(offsetof(Trk_Det_t, elevation_cdeg) == 12u, "Det elevation@12");
    check(offsetof(Trk_Det_t, rcs) == 14u, "Det rcs@14");
    check(offsetof(Trk_Det_t, snr) == 16u, "Det snr@16");
    check(offsetof(Trk_Det_t, dopplerAntiAmbConfi) == 18u, "Det antiAmb@18");
    check(offsetof(Trk_Det_t, existConfi) == 19u, "Det existConfi@19");
    check(offsetof(Trk_Det_t, frame) == 20u, "Det frame@20");
    check(offsetof(Trk_Det_t, beam) == 22u, "Det beam@22");
    check(offsetof(Trk_Det_t, extraCnt) == 23u, "Det extraCnt@23");

    check(offsetof(Trk_t, id) == 0u, "id@0");
    check(offsetof(Trk_t, x) == 2u, "x@2");
    check(offsetof(Trk_t, y) == 4u, "y@4");
    check(offsetof(Trk_t, z) == 6u, "z@6");
    check(offsetof(Trk_t, vx) == 8u, "vx@8");
    check(offsetof(Trk_t, vy) == 10u, "vy@10");
    check(offsetof(Trk_t, ax) == 12u, "ax@12");
    check(offsetof(Trk_t, ay) == 14u, "ay@14");
    check(offsetof(Trk_t, heading) == 16u, "heading@16");
    check(offsetof(Trk_t, width) == 18u, "width@18");
    check(offsetof(Trk_t, length) == 20u, "length@20");
    check(offsetof(Trk_t, height) == 22u, "height@22");
    check(offsetof(Trk_t, type) == 24u, "type@24");
    check(offsetof(Trk_t, typeConfi) == 25u, "typeConfi@25");
    check(offsetof(Trk_t, lifetime) == 26u, "lifetime@26");
    check(offsetof(Trk_t, motionStatus) == 28u, "motionStatus@28");
    check(offsetof(Trk_t, measurementStatus) == 29u, "measurementStatus@29");
    check(offsetof(Trk_t, existenceProb) == 30u, "existenceProb@30");
    check(offsetof(Trk_t, obstacleProb) == 31u, "obstacleProb@31");
    check(offsetof(Trk_t, passableStatus) == 32u, "passableStatus@32");
    check(offsetof(Trk_t, relVel) == 33u, "relVel@33");
    check(offsetof(Trk_t, relAcc) == 34u, "relAcc@34");
    check(offsetof(Trk_t, reserved0) == 35u, "reserved0@35");
    check(offsetof(Trk_t, vxStd) == 36u, "vxStd@36");
    check(offsetof(Trk_t, vyStd) == 38u, "vyStd@38");
    check(offsetof(Trk_t, xyVelCov) == 40u, "xyVelCov@40");
    check(offsetof(Trk_t, axStd) == 42u, "axStd@42");
    check(offsetof(Trk_t, ayStd) == 44u, "ayStd@44");
    check(offsetof(Trk_t, xyAccCov) == 46u, "xyAccCov@46");
    check(offsetof(Trk_t, xStd) == 48u, "xStd@48");
    check(offsetof(Trk_t, yStd) == 50u, "yStd@50");
    check(offsetof(Trk_t, zStd) == 52u, "zStd@52");
    check(offsetof(Trk_t, xyPosCov) == 54u, "xyPosCov@54");
    check(offsetof(Trk_t, headingStd) == 56u, "headingStd@56");
    check(offsetof(Trk_t, reserved1) == 57u, "reserved1@57");
    check(offsetof(Trk_t, yawRate) == 58u, "yawRate@58");
    check(offsetof(Trk_t, yawRateStd) == 60u, "yawRateStd@60");
    check(offsetof(Trk_t, lengthStd) == 61u, "lengthStd@61");
    check(offsetof(Trk_t, widthStd) == 62u, "widthStd@62");
    check(offsetof(Trk_t, heightStd) == 63u, "heightStd@63");

    // 写入再按字节读回: 小端 + 符号位 + 无隐藏 pad
    memset(&t, 0, sizeof(t));
    t.id = 0x1234;
    t.x = -12345;
    t.vx = 234;
    t.heading = -17999;
    t.obstacleProb = 1u;
    memcpy(raw, &t, sizeof(t));
    check(raw[0] == 0x34 && raw[1] == 0x12, "id little-endian");
    check(raw[2] == (unsigned char)0xC7 && raw[3] == 0xCF, "x negative two's complement");
    check(raw[31] == 1u, "obstacleProb byte");
    for (i = 0; i < 64u; i++)
    {
        if ((i != 0) && (i != 1) && (i != 2) && (i != 3) && (i != 8) && (i != 16) && (i != 17) &&
            (i != 31))
        {
            check(raw[i] == 0u, "untouched byte is zero");
        }
    }

    // 输出结构容量上限满足 cfg 常量
    check(TRK_MAX_TRKS == 500u, "TRK_MAX_TRKS 500");
    check(TRK_MAX_DETS == 8192u, "TRK_MAX_DETS 8192");

    printf("[contract] %s (fail=%u)\n", (gFail == 0u) ? "PASS" : "FAIL", gFail);
    return (gFail == 0u) ? 0 : 1;
}
