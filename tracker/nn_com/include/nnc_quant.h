#ifndef NNC_QUANT_H_
#define NNC_QUANT_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "nnc_types.h"

// 整型稀疏核需要 Ctx (格图工作区) 与稀疏形状上限; 仅前向声明, 不引入 nnc_com.h 循环依赖
typedef struct Nnc_Ctx_s Nnc_Ctx_t;

#define NNC_QUANT_MATH_VERSION 1u

// 量化激活元素档: 8/16 位 × 无符号/有符号; requant/quantize/dequant 与存储按档选值域与饱和界
typedef enum
{
    NNC_QDTYPE_U8 = 0,
    NNC_QDTYPE_S8 = 1,
    NNC_QDTYPE_U16 = 2,
    NNC_QDTYPE_S16 = 3
} Nnc_QDType_t;

// 档位属性: 合法/元素字节数/有符号/值域 (核与 pack 绑定共用)
static inline int nnc_qdtype_valid(uint32_t dtype)
{
    return (dtype <= (uint32_t)NNC_QDTYPE_S16) ? 1 : 0;
}

static inline uint32_t nnc_qdtype_bytes(uint32_t dtype)
{
    return (dtype >= (uint32_t)NNC_QDTYPE_U16) ? 2u : 1u;
}

static inline int nnc_qdtype_signed(uint32_t dtype)
{
    return ((dtype == (uint32_t)NNC_QDTYPE_S8) || (dtype == (uint32_t)NNC_QDTYPE_S16)) ? 1 : 0;
}

static inline int32_t nnc_qdtype_min(uint32_t dtype)
{
    if (dtype == (uint32_t)NNC_QDTYPE_S8)
    {
        return (int32_t)S8_MIN;
    }
    if (dtype == (uint32_t)NNC_QDTYPE_S16)
    {
        return (int32_t)S16_MIN;
    }
    if (dtype == (uint32_t)NNC_QDTYPE_U16)
    {
        return (int32_t)U16_MIN;
    }
    return (int32_t)U8_MIN;
}

static inline int32_t nnc_qdtype_max(uint32_t dtype)
{
    if (dtype == (uint32_t)NNC_QDTYPE_S8)
    {
        return (int32_t)S8_MAX;
    }
    if (dtype == (uint32_t)NNC_QDTYPE_S16)
    {
        return (int32_t)S16_MAX;
    }
    if (dtype == (uint32_t)NNC_QDTYPE_U16)
    {
        return (int32_t)U16_MAX;
    }
    return (int32_t)U8_MAX;
}

// 量化元素读取/写入 (按档 1/2 字节, 符号扩展/截断由调用方取值范围保证)
static inline int32_t nnc_qload(const void* in, uint32_t dtype)
{
    switch (dtype)
    {
        case NNC_QDTYPE_U8:
            return (int32_t)((const uint8_t*)in)[0];
        case NNC_QDTYPE_S8:
            return (int32_t)((const int8_t*)in)[0];
        case NNC_QDTYPE_U16:
        {
            uint16_t u;
            memcpy(&u, in, sizeof(u));
            return (int32_t)u;
        }
        default:
        {
            int16_t s;
            memcpy(&s, in, sizeof(s));
            return (int32_t)s;
        }
    }
}

static inline void nnc_qstore(void* out, uint32_t dtype, int32_t value)
{
    switch (dtype)
    {
        case NNC_QDTYPE_U8:
            ((uint8_t*)out)[0] = (uint8_t)value;
            break;
        case NNC_QDTYPE_S8:
            ((int8_t*)out)[0] = (int8_t)value;
            break;
        case NNC_QDTYPE_U16:
        {
            uint16_t u = (uint16_t)value;
            memcpy(out, &u, sizeof(u));
            break;
        }
        default:
        {
            int16_t s = (int16_t)value;
            memcpy(out, &s, sizeof(s));
            break;
        }
    }
}

int nnc_rne_pow2(int64_t value, uint32_t shift, int64_t* out);
int nnc_requantize_s32(int32_t acc, int32_t multiplier, uint32_t shift,
                       int32_t zeroPoint, uint8_t relu, uint8_t* out);
// 通用 requant: RNE + zeroPoint + ReLU (zp 下界) + 按 dtype 饱和, 按档写 1/2 字节
int nnc_requantize_q(int32_t acc, int32_t multiplier, uint32_t shift,
                     int32_t zeroPoint, uint8_t relu, uint32_t dtype, void* out);
int nnc_quantize_f32(float value, float scale, int32_t zeroPoint, uint8_t* out);
int nnc_dequantize_u8(uint8_t value, float scale, int32_t zeroPoint, float* out);
// 通用量化/反量化: u8 档与旧函数逐位一致, 其余档按 dtype 值域饱和读写
int nnc_quantize_q(float value, float scale, int32_t zeroPoint, uint32_t dtype, void* out);
int nnc_dequantize_q(const void* in, float scale, int32_t zeroPoint, uint32_t dtype, float* out);

typedef struct
{
    uint32_t cin, cout, h, w, k, stride, pad, transposed, signedInput;
    int32_t zeroPoint, outZeroPoint;
    uint32_t relu;
    const int8_t* weight;
    const int32_t* bias;
    const int32_t* multiplier;
    const uint32_t* shift;
    // 激活量化档 Nnc_QDType_t (追加字段, 保持旧 u8 调用方前缀布局): 缺省 0=u8 走原 u8 通路
    // (signedInput=1 即旧 s8 输入 / u8 输出语义); 1=s8, 2=u16, 3=s16 走宽档标量通路
    uint32_t dtype;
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
// 整型稀疏卷积 (SubM/strided 共用): 量化输入 (去 zp) × s8 逐输出通道权重 → s32 累加
// → bias → 定点 requant (RNE, 按 dtype 饱和) → 量化输出; 坐标/活跃集与 f32 版逐位一致
int nnc_qsparse_conv_run(Nnc_Ctx_t* ctx, const Nnc_QConvParam_t* p, const void* in,
                         const uint16_t* coords, uint32_t num, void* out, uint16_t* outCoords,
                         uint32_t outCap, uint32_t* numOut, uint32_t subm);
void nnc_gemm_quant_ref(const int16_t* a, const int16_t* b, int32_t* output,
                        uint32_t m, uint32_t n, uint32_t k);
void nnc_gemm_quant_neon(const int16_t* a, const int16_t* b, int32_t* output,
                         uint32_t m, uint32_t n, uint32_t k);

#endif
