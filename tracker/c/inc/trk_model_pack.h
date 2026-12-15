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
#define TRK_PACK_MAX_LAYERS   (64u)
#define TRK_PACK_MAX_BUFS     (64u)
#define TRK_PACK_MAX_FRONT    (4u)
#define TRK_PACK_MAX_SHAPES   (64u)
#define TRK_PACK_MAX_SEGS     (192u)
#define TRK_PACK_MAX_SCRATCH  (1u)      // 共享 attention 工作区 scratch 条目数
#define TRK_PACK_MAX_ALIAS    (4u)      // 显式物理别名声明数 (仅允许 Quantize 输入/输出成对)
#define TRK_PACK_MAX_ALIAS_CONCAT (2u)  // concat 就地复用声明数 (输出覆盖连续输入区间)
#define TRK_PACK_BUF_NONE     (255u)    // 算子表里"无此 buf"
// 稀疏首层坐标来源: 由本帧 pillar 表生成 (行序=柱首现序), 不落张量 buf
#define TRK_PACK_BUF_PILLAR   (254u)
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
    TRK_OP_DECODE_NMS_ELLIPSE,
    TRK_OP_QUANTIZE,
    TRK_OP_DEQUANTIZE,
    TRK_OP_SCATTER_U8      // Scatter+Quantize 融合 (仅 VFE 输出这一条边)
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
    u32_t bytes, dtype;
} Trk_SegDesc_t;

// meta_flat.txt 的一个数值标量 (键 + 至多 6 个值)
typedef struct
{
    char key[TRK_PACK_KEY_MAX];
    u8_t n;
    f64_t v[6];
} Trk_Scalar_t;

typedef struct
{
    char name[TRK_PACK_KEY_MAX];
    u32_t op, k, s, pad, relu, subm, cin, cout, gridH, gridW;
    u32_t bufIn, bufCoord, bufOut, wSeg, bSeg;
    // v1 扩展包量化稀疏层 (slayer_q 行): 0=无量化; qtype 取 Nnc_QDType_t (0u8/1s8/2u16/3s16)
    u32_t hasQ, qtype, multSeg, shiftSeg, scalesSeg;
} Trk_SparseDesc_t;

typedef struct
{
    u32_t c, h, w, cap;
    u8_t present, u16;
    u32_t dtype, bytes, offset, first, last, scaleBits, zeroPoint;
    // v1 扩展包 qtensor 行: dtype==1 时 qtype 取 Nnc_QDType_t (0u8/1s8/2u16/3s16);
    // zeroPoint 以无符号存负值补码, 使用时转 s32
    u32_t qtype;
} Trk_TensorDesc_t;

typedef struct
{
    u32_t present, axis, multiplier, shift, scales;
} Trk_QuantLayer_t;

// 量化 Concat 的比例对齐参数: qconcat <op序号> <mult> <shift> (每个输入一组, 至多 3 组)
typedef struct
{
    u32_t present, n;
    s32_t mult[3];
    u32_t shift[3];
} Trk_QuantConcat_t;

// arena 内 scratch 条目: scratch <id> <bytes> <first> <last> <offset>
typedef struct
{
    u32_t present, bytes, first, last, offset;
} Trk_ScratchDesc_t;

// 显式物理别名: alias <dst> <src>, dst 复用 src 的存储 (仅 Quantize 输入/输出)
typedef struct
{
    u8_t present, dst, src;
} Trk_AliasDesc_t;

// concat 就地复用: alias_concat <dst> <n> <src0..2>, 输出覆盖按通道顺序排列的连续输入区间
typedef struct
{
    u8_t present, dst, n, src[3];
} Trk_AliasConcatDesc_t;

typedef struct
{
    u32_t buf, c, h, w;
    u8_t present;
} Trk_ShapeDesc_t;

typedef struct
{
    u32_t cin, cout, epsBits, seg[12];
    u8_t present;
} Trk_FrontDesc_t;

typedef struct
{
    u32_t gridX, gridY, maxPts;
    u32_t maxPillars;   // 柱数上限 (pillar 行第 14 字段, 缺省 NNC_MAX_PILLARS_DEFAULT)
    f32_t voxel[3], pcr[6];
    u8_t present;
} Trk_PillarDesc_t;

// 运行时柱几何 (geometry 行): gridW = x 向格数, gridH = y 向格数, 与 nn_com Nnc_Geo_t 同义
// 解析优先级: geometry 行 > pillar 行 > 编译期默认 (200x80); 三者都须通过容量与 meta 校验
typedef struct
{
    u32_t gridW, gridH, maxPts;
    u32_t maxPillars;   // 柱数上限 (geometry 行第 14 字段, 缺省 NNC_MAX_PILLARS_DEFAULT)
    f32_t voxel[3], pcr[6];
    u8_t present;
} Trk_GeoDesc_t;

typedef struct
{
    u32_t seg, cnt;
    u8_t present;
} Trk_CinitDesc_t;

// 模型包 (trk_model.cfg + meta_flat.txt 的解析结果 + weights.bin)
typedef struct
{
    u32_t version;
    u32_t arenaBytes;
    Trk_QuantLayer_t quant[TRK_PACK_MAX_LAYERS];
    Trk_QuantConcat_t qconcat[TRK_PACK_MAX_OPS];
    u32_t nOps;
    Trk_OpEntry_t ops[TRK_PACK_MAX_OPS];
    u32_t nLayers;
    Trk_LayerDesc_t layers[TRK_PACK_MAX_LAYERS];
    u32_t nSegs;
    Trk_SegDesc_t segs[TRK_PACK_MAX_SEGS];
    u32_t nSparse;
    Trk_SparseDesc_t sparse[32];
    Trk_TensorDesc_t tensors[TRK_PACK_MAX_BUFS];
    Trk_ShapeDesc_t shapes[TRK_PACK_MAX_SHAPES];
    Trk_FrontDesc_t vfe[TRK_PACK_MAX_FRONT], attn[TRK_PACK_MAX_FRONT];
    Trk_PillarDesc_t pillar;
    Trk_GeoDesc_t geometry;   // geometry 行 (可选); 解析后 p->geo 为最终几何
    Trk_GeoDesc_t geo;
    Trk_CinitDesc_t cinits[TRK_PACK_MAX_BUFS];
    Trk_ScratchDesc_t scratch[TRK_PACK_MAX_SCRATCH];
    Trk_AliasDesc_t alias[TRK_PACK_MAX_ALIAS];
    Trk_AliasConcatDesc_t aliasConcat[TRK_PACK_MAX_ALIAS_CONCAT];
    u32_t nScratch, nAlias, nAliasConcat;
    u8_t input[TRK_PACK_MAX_BUFS], output[TRK_PACK_MAX_BUFS];
    u32_t nTensors, nInputs, nOutputs;
    u8_t extended;
    u32_t nScalars;
    Trk_Scalar_t scalars[TRK_PACK_SCALAR_MAX];
    f32_t* weights;         // 64B 对齐, pack 持有
    u32_t weightNum;        // f32 元素数
    u32_t weightsBytes;
    char weightsSha[65];    // meta 记录的 sha256 (十六进制串)
} Trk_ModelPack_t;

/*____________________ interface ______________________*/
// pack 首次须零初始化; 可重复加载/释放; 三文件自洽返回 TRUE, 失败时清空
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
