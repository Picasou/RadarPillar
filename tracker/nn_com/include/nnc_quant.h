#ifndef NNC_QUANT_H_
#define NNC_QUANT_H_

#include <stddef.h>
#include <stdint.h>
#include "nnc_types.h"

#define NNC_QUANT_MATH_VERSION 1u

int nnc_rne_pow2(int64_t value, uint32_t shift, int64_t* out);
int nnc_requantize_s32(int32_t acc, int32_t multiplier, uint32_t shift,
                       int32_t zeroPoint, uint8_t relu, uint8_t* out);
int nnc_quantize_f32(float value, float scale, int32_t zeroPoint, uint8_t* out);
int nnc_dequantize_u8(uint8_t value, float scale, int32_t zeroPoint, float* out);

typedef struct
{
    uint32_t cin, cout, h, w, k, stride, pad, transposed, signedInput;
    int32_t zeroPoint, outZeroPoint;
    uint32_t relu;
    const int8_t* weight;
    const int32_t* bias;
    const int32_t* multiplier;
    const uint32_t* shift;
} Nnc_QConvParam_t;

// 小型工作区: 只含本核 tile 与阶段 scratch 视图, 由 binder 绑定, 库内不分配
// 阶段 scratch (im2col/convOut 与 vfe*、attnRow/attnAux) 互不同时存活, 可复用同一区间
typedef struct
{
    void* tile;                 // 量化卷积 tile (本核私有)
    size_t capacity;
    uint32_t positions, channels, reduction;
    size_t highWater;
    float* attnQkv;             // 共享 attention 区 (多核时各核别名同一块)
    float* attnKt;
    float* attnVp;
    float* attnWt;
    float* attnRow;             // 行流式 softmax 临时 (本核)
    float* attnAux;             // NEON 整批 attention 的 m×D 中间 (本核)
    float* vfeWt;               // VFE 阶段 (本核)
    float* vfeFeat;
    float* vfeOut;
    float* im2col;              // Conv 阶段 (本核)
    float* convOut;
} Nnc_Workspace_t;

size_t nnc_qworkspace_bytes(uint32_t positions, uint32_t channels, uint32_t reduction);
int nnc_qconv_run(const Nnc_QConvParam_t* p, const void* input, uint8_t* output,
                  void* workspace, size_t capacity, uint32_t positions,
                  uint32_t channels, uint32_t reduction, uint32_t core, uint32_t cores);
void nnc_gemm_quant_ref(const int16_t* a, const int16_t* b, int32_t* output,
                        uint32_t m, uint32_t n, uint32_t k);
void nnc_gemm_quant_neon(const int16_t* a, const int16_t* b, int32_t* output,
                         uint32_t m, uint32_t n, uint32_t k);

#endif
