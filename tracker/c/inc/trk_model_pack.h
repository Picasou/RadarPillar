#ifndef TRK_MODEL_PACK_H
#define TRK_MODEL_PACK_H

#include "trk_types.h"

#ifdef __cplusplus
extern "C"
{
#endif

/*____________________ macros _________________________*/
#define TRK_PACK_VERSION      (1u)
#define TRK_PACK_ALIGN        (64u)
#define TRK_PACK_MAX_OPS      (64u)
#define TRK_PACK_MAX_LAYERS   (32u)
#define TRK_PACK_MAX_SEGS     (96u)
#define TRK_PACK_BUF_NONE     (255u)    // 算子表里"无此 buf"
#define TRK_PACK_KEY_MAX      (40u)
#define TRK_PACK_SCALAR_MAX   (48u)     // meta_flat.txt 里待读的标量键数上限

/*____________________ enumeration ____________________*/
// 算子标识: 与 nn_com Nnc_OpId_t 数值一致 (0..14)
typedef enum
{
    TRK_OP_PILLARIZE = 0,
    TRK_OP_VFE,
    TRK_OP_ATTENTION,
    TRK_OP_SCATTER,
    TRK_OP_CONV2D,
    TRK_OP_CONVTRANSPOSE2D,
    TRK_OP_CONCAT,
    TRK_OP_ADD,
    TRK_OP_DECODE_NMS,
    TRK_OP_SPARSE_BUILD,
    TRK_OP_SPARSE_SUBM,
    TRK_OP_SPARSE_STRIDED,
    TRK_OP_SPARSE_TO_DENSE,
    TRK_OP_SPARSE_FROM_DENSE,
    TRK_OP_DECODE_NMS_ELLIPSE
} Trk_OpId_t;

/*____________________ struct _________________________*/
// 算子表项: op <序号> <op> <in0> <in1> <in2> <out> <param>
typedef struct
{
    u8_t op;
    u8_t in[3];
    u8_t out;
    u8_t param;
} Trk_OpEntry_t;

// conv 类层: layer <名> <op> <k> <s> <prepad> <pad> <relu> <cin> <cout> <bufIn> <bufOut> <wSeg> <bSeg>
typedef struct
{
    char name[TRK_PACK_KEY_MAX];
    u8_t op;
    u32_t k;
    u32_t s;
    u32_t prepad;
    u32_t pad;
    u8_t relu;
    u32_t cin;
    u32_t cout;
    u8_t bufIn;
    u8_t bufOut;
    u8_t wSeg;
    u8_t bSeg;
} Trk_LayerDesc_t;

// 权重段: seg <段号> <off> <cnt>  (weights.bin 内 f32 元素偏移/长度)
typedef struct
{
    u32_t off;
    u32_t cnt;
} Trk_SegDesc_t;

// meta_flat.txt 的一个数值标量 (键 + 至多 6 个值)
typedef struct
{
    char key[TRK_PACK_KEY_MAX];
    u8_t n;
    f64_t v[6];
} Trk_Scalar_t;

// 模型包 (trk_model.cfg + meta_flat.txt 的解析结果 + weights.bin)
typedef struct
{
    u32_t version;
    u32_t nOps;
    Trk_OpEntry_t ops[TRK_PACK_MAX_OPS];
    u32_t nLayers;
    Trk_LayerDesc_t layers[TRK_PACK_MAX_LAYERS];
    u32_t nSegs;
    Trk_SegDesc_t segs[TRK_PACK_MAX_SEGS];
    u32_t nScalars;
    Trk_Scalar_t scalars[TRK_PACK_SCALAR_MAX];
    f32_t* weights;         // 64B 对齐, pack 持有
    u32_t weightNum;        // f32 元素数
    u32_t weightsBytes;
    char weightsSha[65];    // meta 记录的 sha256 (十六进制串)
} Trk_ModelPack_t;

/*____________________ interface ______________________*/
// 加载模型包目录: 三个文件齐全且自洽返回 TRUE; 失败时 *pack 已被清空
u8_t Trk_ModelPackLoad(const char* dir, Trk_ModelPack_t* pack);
void Trk_ModelPackRelease(Trk_ModelPack_t* pack);
// 取标量: key 的第 idx 个值; 找不到返回 FALSE
u8_t Trk_ModelPackGet(const Trk_ModelPack_t* pack, const char* key, u32_t idx, f64_t* out);
// 版本串
const char* Trk_ModelPackVersion(void);

#ifdef __cplusplus
}
#endif

#endif
