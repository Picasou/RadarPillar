#ifndef NNC_COM_H_
#define NNC_COM_H_

#include "nnc_types.h"
#include "nnc_cfg.h"
#include "nnc_quant.h"

#ifdef __cplusplus
extern "C"
{
#endif

/*____________________ enumeration ____________________*/
typedef enum
{
    Nnc_State_Init = 0,
    Nnc_State_Ready,
    Nnc_State_Fault
} Nnc_State_t;

typedef enum
{
    NNC_OP_PILLARIZE = 0,
    NNC_OP_VFE,
    NNC_OP_ATTENTION,
    NNC_OP_SCATTER,
    NNC_OP_CONV2D,
    NNC_OP_CONVTRANSPOSE2D,
    NNC_OP_CONCAT,
    NNC_OP_ADD,
    NNC_OP_DECODE_NMS,
    NNC_OP_SPARSE_BUILD,
    NNC_OP_SPARSE_SUBM,
    NNC_OP_SPARSE_STRIDED,
    NNC_OP_SPARSE_TO_DENSE,
    NNC_OP_SPARSE_FROM_DENSE,
    NNC_OP_DECODE_NMS_ELLIPSE,
    NNC_OP_QUANTIZE,       // f32 → u8: 仿射量化, RNE, 饱和
    NNC_OP_DEQUANTIZE,     // u8 → f32: (q-zp)*scale
    NNC_OP_SCATTER_U8      // Scatter 与 Quantize 融合: 填图时直接量化写 u8, 空格写 zp
} Nnc_OpId_t;

/*____________________ struct _________________________*/
// 量化 tensor 的存储类型: 0=f32; 量化档 {u8,s8,u16,s16} 由同一枚举表达宽度与符号性
typedef enum
{
    NNC_DTYPE_F32 = 0,
    NNC_DTYPE_U8 = 1,
    NNC_DTYPE_S8 = 2,
    NNC_DTYPE_U16 = 3,
    NNC_DTYPE_S16 = 4
} Nnc_Dtype_t;

// 张量 dtype ↔ Nnc_QDType_t 映射与量化判定
static inline int nnc_dtype_is_quant(uint32_t dtype)
{
    return (dtype != (uint32_t)NNC_DTYPE_F32) &&
                   ((dtype == (uint32_t)NNC_DTYPE_U8) || (dtype == (uint32_t)NNC_DTYPE_S8) ||
                    (dtype == (uint32_t)NNC_DTYPE_U16) || (dtype == (uint32_t)NNC_DTYPE_S16))
               ? 1
               : 0;
}

static inline uint32_t nnc_tensor_qtype(uint32_t dtype)
{
    if (dtype == (uint32_t)NNC_DTYPE_S8)
    {
        return (uint32_t)NNC_QDTYPE_S8;
    }
    if (dtype == (uint32_t)NNC_DTYPE_U16)
    {
        return (uint32_t)NNC_QDTYPE_U16;
    }
    if (dtype == (uint32_t)NNC_DTYPE_S16)
    {
        return (uint32_t)NNC_QDTYPE_S16;
    }
    return (uint32_t)NNC_QDTYPE_U8;
}

static inline uint32_t nnc_qtype_tensor(uint32_t qdtype)
{
    if (qdtype == (uint32_t)NNC_QDTYPE_S8)
    {
        return (uint32_t)NNC_DTYPE_S8;
    }
    if (qdtype == (uint32_t)NNC_QDTYPE_U16)
    {
        return (uint32_t)NNC_DTYPE_U16;
    }
    if (qdtype == (uint32_t)NNC_QDTYPE_S16)
    {
        return (uint32_t)NNC_DTYPE_S16;
    }
    return (uint32_t)NNC_DTYPE_U8;
}

typedef struct
{
    f32_t* data;
    u32_t c;
    u32_t h;
    u32_t w;
    u32_t cap;      // data 的元素容量; net_run 回写形状前据此校验, 直调算子时不读
    u32_t dtype;    // Nnc_Dtype_t; 量化路径用, 0 表示沿用 f32 元素语义
    f32_t scale;    // 仅 dtype != 0 时有效: real = scale * (q - zeroPoint)
    s32_t zeroPoint;   // 量化零点 (按 dtype 值域, s8/s16 可为负)
} Nnc_Tensor_t;

typedef struct
{
    u32_t cin;
    u32_t cout;
    u32_t k;
    u32_t s;
    u32_t prepad;
    u32_t pad;
    u8_t relu;
    const f32_t* w;   // conv (cout,cin,k,k) / convtranspose (cin,cout,k,k)
    const f32_t* b;   // cout
} Nnc_ConvParam_t;

typedef struct
{
    u32_t h;          // 输入网格高
    u32_t w;          // 输入网格宽
    u32_t k;          // 核大小, 只支持 3
    u32_t s;          // 1 (SubM) 或 2
    u32_t pad;        // 稀疏路线固定 1
    u8_t subm;        // 1: SubM, 活跃集不变
} Nnc_SparseBuildParam_t;

typedef struct
{
    u32_t cin;
    u32_t cout;
    u32_t h;
    u32_t w;
    u32_t k;
    u32_t s;
    u32_t pad;
    u8_t relu;
    u8_t subm;
    const f32_t* wgt;    // (cout,cin,k,k), BN 已折叠
    const f32_t* bias;   // cout
} Nnc_SparseConvParam_t;

// 稀疏调度的参数块: 一块同时描述规则表与卷积, net_run 按 op 取用对应字段
typedef struct
{
    u32_t cin;
    u32_t cout;
    u32_t h;          // 输入画布高 (grid)
    u32_t w;          // 输入画布宽
    u32_t k;          // 只支持 3
    u32_t s;          // 1 (SubM) 或 2
    u32_t pad;        // 稀疏路线固定 1
    u8_t relu;
    u8_t subm;        // 1: SubM; 0: stride 2
    const f32_t* wgt;     // (cout,cin,k,k), BN 已折叠; build 不用
    const f32_t* bias;    // cout; build 不用
} Nnc_SparseParam_t;

// 整型稀疏层参数 (dtype 选 u8/s8/u16/s16 档): 与 Nnc_SparseParam_t 同槽位编号, 输入 dtype
// 为量化档时 net_run 取用本块; dtype 为激活档 Nnc_QDType_t, 权重恒 s8
typedef struct
{
    u32_t cin;
    u32_t cout;
    u32_t h;
    u32_t w;
    u32_t k;
    u32_t s;
    u32_t pad;
    u8_t relu;
    u8_t subm;
    u32_t dtype;          // Nnc_QDType_t: 0=u8, 1=s8, 2=u16, 3=s16
    s32_t zeroPoint;      // 输入 zp (来自输入张量)
    s32_t outZeroPoint;   // 输出 zp (来自输出张量)
    const int8_t* wgt;    // (cout,cin,k,k) s8
    const int32_t* bias;  // cout s32
    const int32_t* multiplier;   // cout 定点乘子
    const uint32_t* shift;       // cout 定点移位
} Nnc_QSparseParam_t;

typedef struct
{
    u16_t* outCoords;   // (outCap,2) u16 x/y, 按 (y*W+x) 升序
    u32_t outCap;
    u32_t* numPerLoc;   // 9
    u32_t* pair;        // (pairCap,2) kv 主序
    u32_t pairCap;
    u32_t* pairOff;     // 10
    u32_t numOut;
} Nnc_SparseRule_t;

typedef struct
{
    u32_t cin;
    u32_t cout;
    const f32_t* w;   // (cout,cin) PyTorch 原生布局
    const f32_t* b;   // cout
} Nnc_VfeParam_t;

// 柱几何: pillarize 的 PCR/体素/网格与 VFE 的柱中心偏移, 逐上下文在运行时给定
// gridX = x 向格数 (scatter 的 W), gridY = y 向格数 (scatter 的 H)
typedef struct
{
    u32_t gridX;
    u32_t gridY;
    u32_t maxPts;
    f32_t voxel[3];
    f32_t pcr[6];
    f32_t centerOff[3];   // voxel/2 + pcr_min
    u8_t present;
} Nnc_Geo_t;

typedef struct
{
    u32_t d;
    u32_t f;
    f32_t lnEps;
    const f32_t* wqkv;   // (3d,d)
    const f32_t* bqkv;   // 3d
    const f32_t* wout;   // (d,d)
    const f32_t* bout;   // d
    const f32_t* ln1W;   // d
    const f32_t* ln1B;   // d
    const f32_t* wff1;   // (f,d)
    const f32_t* bff1;   // f
    const f32_t* wff2;   // (d,f)
    const f32_t* bff2;   // d
    const f32_t* ln2W;   // d
    const f32_t* ln2B;   // d
} Nnc_AttnParam_t;

typedef struct
{
    u32_t hm;
    u32_t h;
    u32_t w;
    f32_t scoreThres;
    f32_t xStep;
    f32_t yStep;
    f32_t xMin;
    f32_t yMin;
    f32_t limMinX;
    f32_t limMinY;
    f32_t limMaxX;
    f32_t limMaxY;
    f32_t nmsThres;
    f32_t nmsWx;
    f32_t nmsWy;
    u32_t postMax;
} Nnc_DecodeParam_t;

// velocity_ellipse NMS: 前段与 circle 相同, 抑制判据换成沿胜者速度方向的椭圆
typedef struct
{
    Nnc_DecodeParam_t base;   // hm/h/w/scoreThres/步长/范围
    f32_t ellThres;           // 归一化马氏距离平方门限 ( thresh )
    f32_t ellLen;             // 椭圆长轴全长, 半轴 = ellLen/2
    f32_t ellWid;             // 椭圆短轴全长, 半轴 = ellWid/2
    f32_t minSpeed;           // 低于此速度回退圆形
    f32_t fallbackR;          // 回退圆半径
} Nnc_EllipseParam_t;

typedef struct
{
    s32_t y;
    s32_t x;
    u16_t n;
    u16_t idx[NNC_MAX_PTS_PILLAR];
} Nnc_Pillar_t;

typedef struct
{
    f32_t x;
    f32_t y;
    f32_t vx;
    f32_t vy;
    f32_t score;
} Nnc_Det_t;

typedef struct
{
    f32_t x;
    f32_t y;
    f32_t vx;
    f32_t vy;
    f32_t score;
    u32_t cell;
} Nnc_Cand_t;

typedef struct
{
    Nnc_OpId_t op;
    u16_t in[3];   // 输入缓冲 id, 未用填 NNC_BUF_NONE
    u16_t out;     // 输出缓冲 id
    u16_t param;   // 参数块 id, 指向 Nnc_Ctx_t.param 内同类型表
} Nnc_OpEntry_t;

// 量化 Concat 的离线比例对齐参数, 每个输入一份
typedef struct
{
    s32_t mult[3];
    u32_t shift[3];
} Nnc_QConcatParam_t;

typedef struct
{
    Nnc_ConvParam_t conv[NNC_MAX_CONV_PARAM];
    Nnc_VfeParam_t vfe[NNC_MAX_VFE_PARAM];
    Nnc_AttnParam_t attn[NNC_MAX_ATTN_PARAM];
    Nnc_DecodeParam_t dec[NNC_MAX_DEC_PARAM];
    Nnc_EllipseParam_t ell[NNC_MAX_ELL_PARAM];
    Nnc_SparseParam_t sparse[NNC_MAX_SPARSE_PARAM];
    Nnc_QSparseParam_t qsparse[NNC_MAX_SPARSE_PARAM];   // 整型稀疏层, 与 sparse 同槽位编号
    Nnc_QConvParam_t qconv[NNC_MAX_CONV_PARAM];   // UINT8 整数卷积, 与 conv 同槽位编号
    Nnc_QConcatParam_t qconcat[NNC_MAX_OPS];      // 量化 Concat, 以 op 序号为槽位
} Nnc_Params_t;

typedef struct Nnc_Ctx_s
{
    Nnc_State_t state;
    u32_t opNum;
    Nnc_Geo_t geo;     // 本上下文的柱几何 (nnc_init 落编译期默认, pack 可覆盖)
    Nnc_OpEntry_t ops[NNC_MAX_OPS];
    Nnc_Params_t param;
    Nnc_Tensor_t buf[NNC_NUM_BUF];
    /* 阶段共享区 (统一内存池租户): 指针由 nnc_stage_bind 按运行期容量绑定,
     * 逐帧重新生成、帧间无依赖; 容量字段为绑定时的行/格上限 */
    Nnc_Pillar_t* pillar;              // [maxPillars]
    u32_t pillarNum;
    u32_t maxPillars;                  // 运行期柱上限 (pack pillar 行 maxPillars, 缺省 512)
    u32_t stageCells;                  // 阶段区格数上限 (多支取 max gridX*gridY; bind 时定, geo 变不改)
    s32_t* cellToPillar;               // [stageCells] 格 → 柱号+0/-1 (pillarize 写, decode 前弃)
    u16_t* sparseMapIn;                // [stageCells] 格 → 输入行号+1 (稀疏层间复用)
    u16_t* sparseMapOut;               // [stageCells] 格 → 输出行号+1
    Nnc_Tensor_t sparseCoord[2];       // [sel] = 当前层输入坐标, [sel^1] = 输出坐标 (视图)
    u16_t* sparseCoordBuf[2];          // [2][sparseRows*2] 坐标双缓冲 (strided 边算边读)
    u32_t sparseNumPerLoc[9] NNC_ALIGNED;
    u32_t* sparsePair;                 // [sparsePairCap*2] kv 主序
    u32_t sparsePairCap;               // 运行期 pair 容量 = 9*sparseRows
    u32_t sparsePairOff[10] NNC_ALIGNED;
    u32_t sparseRows;                  // 运行期稀疏行容量 (= maxPillars)
    u8_t sparseSel;          // 0/1: 当前层坐标输出缓冲选择, 每个稀疏层后翻转
    u8_t sparseHasCoord;     // 1: sparseCoordBuf[sel^1] 内有可继承的前序层坐标
    u32_t sparseNum;         // 可继承的前序层行数, 继承时须与特征行数一致
    Nnc_Det_t det[NNC_MAX_DETS];
    u32_t detNum;
    Nnc_Cand_t* cand;                  // [NNC_MAX_CANDS] decode 候选
    u8_t* suppressed;                  // [NNC_MAX_CANDS] NMS 抑制标记
    // 工作区视图: 共享 attention 区 + 本核阶段 scratch/tile; 多核各线程绑定各自视图
    Nnc_Workspace_t ws;
    // 测试侧逐 op 观察钩子: 生产不设置 (NULL 时零开销), 中间张量只写测试文件不常驻
    void (*hook)(void* arg, u32_t opIndex);
    void* hookArg;
} Nnc_Ctx_t;

/*____________________ interface ______________________*/
void nnc_init(Nnc_Ctx_t* ctx);
u8_t nnc_net_run(Nnc_Ctx_t* ctx);

// 阶段共享区规划与绑定: 返回所需字节数 (按 ctx->maxPillars 与 geo 网格), bind 落指针视图.
// 与工作区 (attention/conv tile) 互不重叠, 由调用方统一排布进一块内存.
size_t nnc_stage_bytes(const Nnc_Ctx_t* ctx);
u8_t nnc_stage_bind(Nnc_Ctx_t* ctx, void* base);

// 几何: 填编译期默认 (单支 200x80) / 按 pillar+pcr 参数填并校验容量 / 拷贝
void nnc_geo_default(Nnc_Geo_t* geo);
u8_t nnc_geo_set(Nnc_Geo_t* geo, u32_t gridX, u32_t gridY, u32_t maxPts,
                 const f32_t voxel[3], const f32_t pcr[6]);
u8_t nnc_geo_valid(const Nnc_Geo_t* geo);

// 工作区规划与绑定: 共享 attention 区一份, 每核只增阶段 scratch union + 量化 tile
// 尺寸按当前算子表与创建时 dtype 计算; bind 前须先设置 ctx->ws 的 tile 计划字段
size_t nnc_workspace_shared_bytes(const Nnc_Ctx_t* ctx);
size_t nnc_workspace_core_bytes(const Nnc_Ctx_t* ctx);
u8_t nnc_workspace_bind_shared(Nnc_Ctx_t* ctx, void* base);
u8_t nnc_workspace_bind_core(Nnc_Ctx_t* ctx, Nnc_Workspace_t* ws, void* base);
// 单核测试 harness 的全量工作区: 独立对象, 生产目标不引用
void nnc_init_std(Nnc_Ctx_t* ctx);

/*____________________ internal ______________________*/
// nnc_gemm_ref.c
void nnc_gemm_ref(const f32_t* a, const f32_t* b, f32_t* y, u32_t m, u32_t n, u32_t k);

// nnc_gemm.c, 架构分派
void nnc_gemm(const f32_t* a, const f32_t* b, f32_t* y, u32_t m, u32_t n, u32_t k);

// nnc_gemm_neon.c, bn 为 B 的行跨度 (convt 走原图列, 行距 != 参与列数)
void nnc_gemm_neon(const f32_t* a, const f32_t* b, f32_t* y, u32_t m, u32_t n, u32_t k);
void nnc_gemm_neon_s(const f32_t* a, const f32_t* b, f32_t* y, u32_t m, u32_t n, u32_t k,
                     u32_t bn);
void nnc_gemm_4x8(const f32_t* a, const f32_t* b, f32_t* y, u32_t k, u32_t yn, u32_t bn);
void nnc_gemm_4x4(const f32_t* a, const f32_t* b, f32_t* y, u32_t k, u32_t yn, u32_t bn,
                  u32_t cols);
void nnc_gemm_scalar(const f32_t* a, const f32_t* b, f32_t* y, u32_t rows, u32_t cols,
                     u32_t k, u32_t yn, u32_t bn);

// src/ref 的标量实现, NEON 架构下供对拍与回退直接调用; ws 为调用方绑定的工作区视图
u8_t nnc_vfe_ref(Nnc_Workspace_t* ws, const f32_t* pts, const Nnc_Pillar_t* pillars, u32_t num,
                 const Nnc_VfeParam_t* p, const Nnc_Geo_t* geo, f32_t* out);
u8_t nnc_attention_ref(Nnc_Workspace_t* ws, f32_t* feat, u32_t m, const Nnc_AttnParam_t* p);
u8_t nnc_conv2d_ref(Nnc_Workspace_t* ws, const Nnc_Tensor_t* in, Nnc_Tensor_t* out,
                    const Nnc_ConvParam_t* p);
u8_t nnc_convtranspose2d_ref(Nnc_Workspace_t* ws, const Nnc_Tensor_t* in, Nnc_Tensor_t* out,
                             const Nnc_ConvParam_t* p);

// src/neon 实现
u8_t nnc_vfe_neon(Nnc_Workspace_t* ws, const f32_t* pts, const Nnc_Pillar_t* pillars, u32_t num,
                  const Nnc_VfeParam_t* p, const Nnc_Geo_t* geo, f32_t* out);
u8_t nnc_attention_neon(Nnc_Workspace_t* ws, f32_t* feat, u32_t m, const Nnc_AttnParam_t* p);
u8_t nnc_conv2d_neon(Nnc_Workspace_t* ws, const Nnc_Tensor_t* in, Nnc_Tensor_t* out,
                     const Nnc_ConvParam_t* p);
u8_t nnc_convtranspose2d_neon(Nnc_Workspace_t* ws, const Nnc_Tensor_t* in, Nnc_Tensor_t* out,
                              const Nnc_ConvParam_t* p);

// nnc_attention.c
void nnc_linear_row(const f32_t* x, f32_t* y, const f32_t* w, const f32_t* b, u32_t in, u32_t out);
void nnc_layer_norm(const f32_t* x, f32_t* out, u32_t d, f32_t eps, const f32_t* w, const f32_t* b);
f32_t nnc_gelu(f32_t x);

// nnc_conv2d.c
u32_t nnc_conv_out_size(u32_t in, u32_t k, u32_t s, u32_t pad);

// nnc_decode_nms.c
u8_t nnc_cand_before(const Nnc_Cand_t* a, const Nnc_Cand_t* b);

// nnc_decode_nms_ellipse.c
u8_t nnc_cand_before_ell(const Nnc_Cand_t* a, const Nnc_Cand_t* b);

// nnc_sparse_build.c, 格映射与 kernel offset 定位
u8_t nnc_sparse_map_fill(const u16_t* coords, u32_t num, u32_t h, u32_t w, u16_t* map);
u32_t nnc_sparse_map_rank(u16_t* map, u32_t cells);
u8_t nnc_sparse_target(u32_t x, u32_t y, u32_t ky, u32_t kx, u32_t s, u32_t pad,
                       u32_t hout, u32_t wout, u32_t* outX, u32_t* outY);

// nnc_sparse_subm.c, subm 与 strided 共用的 gather-GEMM-scatter
u8_t nnc_sparse_conv_ref(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                         const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                         u32_t outCap, u32_t* numOut);
u8_t nnc_sparse_subm_ref(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                         const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                         u32_t outCap, u32_t* numOut);
u8_t nnc_sparse_strided_ref(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                            const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                            u32_t outCap, u32_t* numOut);
u8_t nnc_sparse_out_coords(Nnc_Ctx_t* ctx, const Nnc_SparseConvParam_t* p, u32_t hout,
                           u32_t wout, u16_t* outCoords, u32_t outCap, u32_t* numOut);
// 输出格并集的形状无关版本: 参数直给 (h/w/k/s/pad), 不借 Nnc_SparseConvParam_t,
// 供整型稀疏核 (nnc_sparse_quant.c) 复用同一坐标算法 (与 f32 版逐位一致)
u8_t nnc_sparse_out_coords_shape(Nnc_Ctx_t* ctx, u32_t h, u32_t w, u32_t k, u32_t s,
                                 u32_t pad, u32_t hout, u32_t wout, u16_t* outCoords,
                                 u32_t outCap, u32_t* numOut);

// nnc_sparse_to_dense.c / nnc_sparse_from_dense.c, 标量基线
u8_t nnc_sparse_to_dense_ref(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                             Nnc_Tensor_t* out);
u8_t nnc_sparse_from_dense_ref(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, const u16_t* coords,
                               u32_t num, f32_t* out);

// nnc_sparse_quant.c / nnc_quant_ops.c, 整型稀疏算子 (u8/u16 档, qtype 选位宽)
u8_t nnc_sparse_to_dense_quant(Nnc_Ctx_t* ctx, const void* in, const u16_t* coords, u32_t num,
                               Nnc_Tensor_t* out);
u8_t nnc_sparse_from_dense_quant(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, const u16_t* coords,
                                 u32_t num, void* out);

// src/neon 稀疏实现
u8_t nnc_sparse_conv_neon(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                          const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                          u32_t outCap, u32_t* numOut);
u8_t nnc_sparse_subm_neon(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                          const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                          u32_t outCap, u32_t* numOut);
u8_t nnc_sparse_strided_neon(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                             const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                             u32_t outCap, u32_t* numOut);
u8_t nnc_sparse_to_dense_neon(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                              Nnc_Tensor_t* out);
u8_t nnc_sparse_from_dense_neon(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, const u16_t* coords,
                                u32_t num, f32_t* out);

// nnc_time.c
u64_t nnc_time_ns(void);

#ifdef __cplusplus
}
#endif

#endif
