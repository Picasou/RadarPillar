#ifndef TRK_API_H
#define TRK_API_H

#include "trk_cfg.h"

#ifdef __cplusplus
extern "C"
{
#endif

/*____________________ enumeration ____________________*/
typedef enum
{
    TRK_OK = 0,        /* 本帧处理成功, out 有效 */
    TRK_NO_FRAME = 1,  /* 当前帧无有效输入 (如点云为空), out 清零 */
    TRK_END = 2,       /* 序列回放结束 */
    TRK_ERROR = 3      /* 运行错误 (初始化/模型/容量), 调用方应停机排查 */
} Trk_Status_t;

/*____________________ 输入契约 ____________________*/
// 点云帧头 (源 0100 布局, 8B)
typedef struct
{
    u16_t version;
    u16_t frameCnt;
    u16_t detNum;
    u16_t reserved;
} Trk_DetHead_t;

// 单点检测 (源 0101 布局, 24B 紧凑无 pad)
#pragma pack(push, 1)
typedef struct
{
    u16_t id;
    u16_t flags;
    s32_t range_cm;
    s16_t doppler_cms;
    s16_t azimuth_cdeg;
    s16_t elevation_cdeg;
    s16_t rcs;
    s16_t snr;
    s8_t dopplerAntiAmbConfi;
    u8_t existConfi;
    s16_t frame;
    u8_t beam;
    u8_t extraCnt;
} Trk_Det_t;
#pragma pack(pop)

// 静态参数 (传感器安装)
typedef struct
{
    f32_t wheelbaseM;
    f32_t xPosM;
    f32_t yPosM;
    f32_t zPosM;
    f32_t rotationRad;
    f32_t cycleS;
    s32_t orientation;
} Trk_Vds_t;

// 动态参数 (自车运动)
typedef struct
{
    f32_t speedMps;
    f32_t yawRateRadps;
    u8_t speedValid;
    u8_t yawValid;
    u8_t gear;
    u8_t reserved;
} Trk_Vdd_t;

// 单帧输入
typedef struct
{
    u16_t frameCnt;
    u16_t detNum;
    const Trk_Det_t* dets;
    Trk_Vds_t vds;
    Trk_Vdd_t vdd;
} Trk_In_t;

/*____________________ 输出契约 ____________________*/
// 浮点目标 (评估/可视化用)
typedef struct
{
    u32_t id;
    f32_t x;
    f32_t y;
    f32_t z;
    f32_t vx;
    f32_t vy;
    f32_t headingRad;
    f32_t lengthM;
    f32_t widthM;
    f32_t heightM;
    f32_t score;
    u8_t type;
} Trk_Obj_t;

// 航迹记录 (源 0201 布局, 64B); 字段偏移与 Raw_Trk 逐字节一致
#pragma pack(push, 1)
typedef struct
{
    u16_t id;              /* 0 */
    s16_t x;               /* 2  cm */
    s16_t y;               /* 4  cm */
    s16_t z;               /* 6  cm */
    s16_t vx;              /* 8  cm/s */
    s16_t vy;              /* 10 cm/s */
    s16_t ax;              /* 12 cm/s^2 */
    s16_t ay;              /* 14 cm/s^2 */
    s16_t heading;         /* 16 0.01 deg, wrap180 */
    u16_t width;           /* 18 cm */
    u16_t length;          /* 20 cm */
    u16_t height;          /* 22 cm */
    u8_t type;             /* 24 */
    u8_t typeConfi;        /* 25 [0-100] */
    u16_t lifetime;        /* 26 0.01 s */
    u8_t motionStatus;     /* 28 */
    u8_t measurementStatus; /* 29 连续未量测帧数 */
    u8_t existenceProb;    /* 30 [0-100] */
    u8_t obstacleProb;     /* 31 输出锁存 [0|1] */
    u8_t passableStatus;   /* 32 */
    u8_t relVel;           /* 33 */
    u8_t relAcc;           /* 34 */
    u8_t reserved0;        /* 35 对齐 pad, 恒 0 */
    u16_t vxStd;           /* 36 x1e4 m/s */
    u16_t vyStd;           /* 38 */
    u16_t xyVelCov;        /* 40 x1e4 */
    u16_t axStd;           /* 42 x1e4 m/s^2 */
    u16_t ayStd;           /* 44 */
    u16_t xyAccCov;        /* 46 x1e4 */
    u16_t xStd;            /* 48 x1e4 m */
    u16_t yStd;            /* 50 */
    u16_t zStd;            /* 52 */
    u16_t xyPosCov;        /* 54 x1e4 */
    u8_t headingStd;       /* 56 deg */
    u8_t reserved1;        /* 57 对齐 pad, 恒 0 */
    s16_t yawRate;         /* 58 0.01 deg/s */
    u8_t yawRateStd;       /* 60 deg/s */
    u8_t lengthStd;        /* 61 m */
    u8_t widthStd;         /* 62 m */
    u8_t heightStd;        /* 63 m */
} Trk_t;
#pragma pack(pop)

/*____________________ ABI 锁定 ____________________*/
// 契约: 与源 0201 Raw_Trk 逐字节一致 (Python tracker/python/utils/rw_struct.py::Raw_Trk)
// C99 无 static_assert, 用负长度数组在编译期锁定
#define TRK_STATIC_ASSERT(cond, name) typedef char TrkAssert_##name[(cond) ? 1 : -1]

TRK_STATIC_ASSERT(sizeof(Trk_DetHead_t) == 8u, DetHead_8);
TRK_STATIC_ASSERT(sizeof(Trk_Det_t) == 24u, Det_24);
TRK_STATIC_ASSERT(sizeof(Trk_t) == 64u, Trk_64);

// 关键字段偏移: 任一漂移即编译失败
TRK_STATIC_ASSERT(offsetof(Trk_t, id) == 0u, Trk_id);
TRK_STATIC_ASSERT(offsetof(Trk_t, x) == 2u, Trk_x);
TRK_STATIC_ASSERT(offsetof(Trk_t, y) == 4u, Trk_y);
TRK_STATIC_ASSERT(offsetof(Trk_t, z) == 6u, Trk_z);
TRK_STATIC_ASSERT(offsetof(Trk_t, vx) == 8u, Trk_vx);
TRK_STATIC_ASSERT(offsetof(Trk_t, vy) == 10u, Trk_vy);
TRK_STATIC_ASSERT(offsetof(Trk_t, ax) == 12u, Trk_ax);
TRK_STATIC_ASSERT(offsetof(Trk_t, ay) == 14u, Trk_ay);
TRK_STATIC_ASSERT(offsetof(Trk_t, heading) == 16u, Trk_heading);
TRK_STATIC_ASSERT(offsetof(Trk_t, width) == 18u, Trk_width);
TRK_STATIC_ASSERT(offsetof(Trk_t, length) == 20u, Trk_length);
TRK_STATIC_ASSERT(offsetof(Trk_t, height) == 22u, Trk_height);
TRK_STATIC_ASSERT(offsetof(Trk_t, type) == 24u, Trk_type);
TRK_STATIC_ASSERT(offsetof(Trk_t, typeConfi) == 25u, Trk_typeConfi);
TRK_STATIC_ASSERT(offsetof(Trk_t, lifetime) == 26u, Trk_lifetime);
TRK_STATIC_ASSERT(offsetof(Trk_t, motionStatus) == 28u, Trk_motionStatus);
TRK_STATIC_ASSERT(offsetof(Trk_t, relAcc) == 34u, Trk_relAcc);
TRK_STATIC_ASSERT(offsetof(Trk_t, reserved0) == 35u, Trk_reserved0);
TRK_STATIC_ASSERT(offsetof(Trk_t, vxStd) == 36u, Trk_vxStd);
TRK_STATIC_ASSERT(offsetof(Trk_t, xyVelCov) == 40u, Trk_xyVelCov);
TRK_STATIC_ASSERT(offsetof(Trk_t, axStd) == 42u, Trk_axStd);
TRK_STATIC_ASSERT(offsetof(Trk_t, xyAccCov) == 46u, Trk_xyAccCov);
TRK_STATIC_ASSERT(offsetof(Trk_t, xStd) == 48u, Trk_xStd);
TRK_STATIC_ASSERT(offsetof(Trk_t, xyPosCov) == 54u, Trk_xyPosCov);
TRK_STATIC_ASSERT(offsetof(Trk_t, headingStd) == 56u, Trk_headingStd);
TRK_STATIC_ASSERT(offsetof(Trk_t, reserved1) == 57u, Trk_reserved1);
TRK_STATIC_ASSERT(offsetof(Trk_t, yawRate) == 58u, Trk_yawRate);
TRK_STATIC_ASSERT(offsetof(Trk_t, yawRateStd) == 60u, Trk_yawRateStd);
TRK_STATIC_ASSERT(offsetof(Trk_t, lengthStd) == 61u, Trk_lengthStd);
TRK_STATIC_ASSERT(offsetof(Trk_t, heightStd) == 63u, Trk_heightStd);

#undef TRK_STATIC_ASSERT

// 单帧输出
typedef struct
{
    u16_t frameCnt;
    u16_t objNum;
    u16_t trkNum;
    Trk_Obj_t* objs;       /* 检测目标, 容量 TRK_MAX_OBJS, 由调用方提供 */
    Trk_t* trks;           /* 输出航迹, 容量 TRK_MAX_TRKS, 由调用方提供 */
} Trk_Out_t;

// 分段计时 (ms)
typedef struct
{
    f32_t loadMs;
    f32_t preprocessMs;
    f32_t inferenceMs;
    f32_t trackerMs;
    f32_t totalMs;
} Trk_Timing_t;

/*____________________ interface ______________________*/
// 初始化: 读 cfg + 模型包, 构建流水线; 返回 TRUE/FALSE。coreNum 须在 1..4 (1 单核, >1 多核)。
u8_t Trk_Init(const Trk_Cfg_t* cfg);
// 单帧: in -> out; 返回本帧状态
Trk_Status_t Trk_Step(const Trk_In_t* in, Trk_Out_t* out);
// 取最近一帧的分段计时
void Trk_GetTiming(Trk_Timing_t* out);
// 释放模型包与流水线资源
void Trk_Deinit(void);
// 版本串
const char* Trk_Version(void);

#ifdef __cplusplus
}
#endif

#endif
