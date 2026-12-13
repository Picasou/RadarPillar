#ifndef TRK_CFG_H
#define TRK_CFG_H
#include "trk_types.h"

#define TRK_PATH_MAX 256u
#define TRK_MAX_TRKS 500u
#define TRK_MAX_OBJS 500u
#define TRK_MAX_DETS 8192u

typedef enum { TRK_SOURCE_REPLAY=0, TRK_SOURCE_ONLINE=1 } Trk_Source_t;
typedef enum { TRK_MODEL_NATIVE=0, TRK_MODEL_ONNX=1, TRK_MODEL_VART=2, TRK_MODEL_TRT=3 } Trk_ModelBackend_t;
typedef enum { TRK_FILTER_ABF=1, TRK_FILTER_KF=2, TRK_FILTER_EKF=3, TRK_FILTER_IMM=4 } Trk_FilterType_t;

#define TRK_CFG_MAX_BRANCH 3u

typedef struct {
    u8_t source;
    char inputPath[TRK_PATH_MAX];        /* 序列目录，内部读 <inputPath>/radar.default/ */
    u8_t modelBackend;                   /* 只支持 NATIVE */
    char modelDir[TRK_PATH_MAX];         /* 单支包目录 (branches 为空时使用) */
    char modelPath[TRK_PATH_MAX];        /* 预留 */
    u8_t branchNum;                      /* 0 = 单支 (modelDir); >0 = 多支, 见 branchDir 顺序执行 */
    char branchDir[TRK_CFG_MAX_BRANCH][TRK_PATH_MAX];
    f32_t scoreThres;
    f32_t nmsThres;
    f32_t matchThresh;
    u8_t filterType;
    u16_t maxTrks;
    f32_t pointCloudRange[6];
    u16_t coreNum;                       /* 1..4: 1 单核原路径, >1 多核调度 */
    u16_t coreMask;                      /* 允许的核位图, 0 = 自动取低 coreNum 位 */
    u8_t outputEnable;
    char outputSuffix[8];                /* 默认 "00002" */
    u8_t logEnable;
} Trk_Cfg_t;

void Trk_CfgDefault(Trk_Cfg_t* cfg);
u8_t Trk_CfgLoad(const char* path, Trk_Cfg_t* cfg);
#endif
