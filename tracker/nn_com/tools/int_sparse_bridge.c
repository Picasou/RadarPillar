#include "nnc_com.h"
#include "nnc_quant.h"
#include <string.h>

// 测试桥接: 为 tools/test_int_sparse.py 暴露整型稀疏/宽档内核的纯 C 入口,
// 用栈/静态上下文避免 Python 侧镜像 Nnc_Ctx_t 布局; 仅测试侧编译, 不进 libnnc.a.

static Nnc_Ctx_t g_bridgeCtx;
static u16_t g_mapIn[NNC_MAX_CELLS];
static u16_t g_mapOut[NNC_MAX_CELLS];

static void bridgeCtxInit(void)
{
    memset(&g_bridgeCtx, 0, sizeof(g_bridgeCtx));
    g_bridgeCtx.sparseMapIn = g_mapIn;
    g_bridgeCtx.sparseMapOut = g_mapOut;
    g_bridgeCtx.sparseRows = (u32_t)NNC_SPARSE_ROWS_MAX;
}

int nq_requantize(int32_t acc, int32_t mult, uint32_t shift, int32_t zp, uint32_t relu,
                  uint32_t dtype, void* out)
{
    return nnc_requantize_q(acc, mult, shift, zp, (uint8_t)relu, dtype, out);
}

int nq_quantize_batch(const float* x, uint32_t n, float scale, int32_t zp, uint32_t dtype,
                      void* out)
{
    uint32_t i;
    uint32_t elem = nnc_qdtype_bytes(dtype);

    if ((x == NULL) || (out == NULL) || !nnc_qdtype_valid(dtype))
    {
        return 0;
    }
    for (i = 0u; i < n; i++)
    {
        if (!nnc_quantize_q(x[i], scale, zp, dtype, (uint8_t*)out + (size_t)i * elem))
        {
            return 0;
        }
    }
    return 1;
}

int nq_dequantize_batch(const void* x, uint32_t n, float scale, int32_t zp, uint32_t dtype,
                        float* out)
{
    uint32_t i;
    uint32_t elem = nnc_qdtype_bytes(dtype);

    if ((x == NULL) || (out == NULL) || !nnc_qdtype_valid(dtype))
    {
        return 0;
    }
    for (i = 0u; i < n; i++)
    {
        if (!nnc_dequantize_q((const uint8_t*)x + (size_t)i * elem, scale, zp, dtype, &out[i]))
        {
            return 0;
        }
    }
    return 1;
}

int nq_dense_conv(const void* in, const int8_t* wgt, const int32_t* bias, const int32_t* mult,
                  const uint32_t* shift, uint32_t cin, uint32_t cout, uint32_t h, uint32_t w,
                  uint32_t k, uint32_t stride, uint32_t pad, uint32_t transposed, uint32_t relu,
                  int32_t zp, int32_t out_zp, uint32_t dtype, void* out)
{
    Nnc_QConvParam_t p;
    static uint8_t tile[65536];
    size_t ws = nnc_qworkspace_bytes(16u, 8u, 32u);

    if ((ws == 0u) || (ws > sizeof(tile)))
    {
        return 0;
    }
    memset(&p, 0, sizeof(p));
    p.cin = cin;
    p.cout = cout;
    p.h = h;
    p.w = w;
    p.k = k;
    p.stride = stride;
    p.pad = pad;
    p.transposed = transposed;
    p.relu = relu;
    p.zeroPoint = zp;
    p.outZeroPoint = out_zp;
    p.dtype = dtype;
    p.weight = wgt;
    p.bias = bias;
    p.multiplier = mult;
    p.shift = shift;
    return nnc_qconv_run(&p, in, (uint8_t*)out, tile + 64u, ws, 16u, 8u, 32u, 0u, 1u);
}

int nq_sparse_conv(const void* in, const int8_t* wgt, const int32_t* bias, const int32_t* mult,
                   const uint32_t* shift, const uint16_t* coords, uint32_t num, uint32_t cin,
                   uint32_t cout, uint32_t grid_h, uint32_t grid_w, uint32_t k, uint32_t stride,
                   uint32_t pad, uint32_t relu, uint32_t subm, int32_t zp, int32_t out_zp,
                   uint32_t dtype, void* out, uint16_t* out_coords, uint32_t out_cap,
                   uint32_t* num_out)
{
    Nnc_QConvParam_t p;

    memset(&p, 0, sizeof(p));
    p.cin = cin;
    p.cout = cout;
    p.h = grid_h;
    p.w = grid_w;
    p.k = k;
    p.stride = stride;
    p.pad = pad;
    p.relu = relu;
    p.zeroPoint = zp;
    p.outZeroPoint = out_zp;
    p.dtype = dtype;
    p.weight = wgt;
    p.bias = bias;
    p.multiplier = mult;
    p.shift = shift;
    bridgeCtxInit();
    return nnc_qsparse_conv_run(&g_bridgeCtx, &p, in, coords, num, out, out_coords, out_cap,
                                num_out, subm);
}

int nq_sparse_to_dense(const void* in, const uint16_t* coords, uint32_t num, uint32_t c,
                       uint32_t h, uint32_t w, uint32_t dtype, float scale, int32_t zp, void* out)
{
    Nnc_Tensor_t t;

    if ((dtype > 3u) || (zp < nnc_qdtype_min(dtype)) || (zp > nnc_qdtype_max(dtype)))
    {
        return 0;
    }
    memset(&t, 0, sizeof(t));
    t.data = (f32_t*)out;
    t.c = c;
    t.h = h;
    t.w = w;
    t.cap = c * h * w;
    t.dtype = nnc_qtype_tensor(dtype);
    t.scale = scale;
    t.zeroPoint = zp;
    bridgeCtxInit();
    return nnc_sparse_to_dense_quant(&g_bridgeCtx, in, coords, num, &t);
}

int nq_sparse_from_dense(const void* in, const uint16_t* coords, uint32_t num, uint32_t c,
                         uint32_t h, uint32_t w, uint32_t dtype, float scale, int32_t zp,
                         void* out)
{
    Nnc_Tensor_t t;

    if ((dtype > 3u) || (zp < nnc_qdtype_min(dtype)) || (zp > nnc_qdtype_max(dtype)))
    {
        return 0;
    }
    memset(&t, 0, sizeof(t));
    t.data = (f32_t*)in;
    t.c = c;
    t.h = h;
    t.w = w;
    t.cap = c * h * w;
    t.dtype = nnc_qtype_tensor(dtype);
    t.scale = scale;
    t.zeroPoint = zp;
    bridgeCtxInit();
    return nnc_sparse_from_dense_quant(&g_bridgeCtx, &t, coords, num, out);
}

int nq_sparse_build(const uint16_t* coords, uint32_t num, uint32_t h, uint32_t w, uint32_t k,
                    uint32_t s, uint32_t pad, uint32_t subm, uint16_t* out_coords,
                    uint32_t out_cap, uint32_t* num_out, uint32_t* num_per_loc, uint32_t* pair,
                    uint32_t pair_cap, uint32_t* pair_off)
{
    Nnc_SparseBuildParam_t bp;
    Nnc_SparseRule_t rule;

    memset(&bp, 0, sizeof(bp));
    bp.h = h;
    bp.w = w;
    bp.k = k;
    bp.s = s;
    bp.pad = pad;
    bp.subm = (u8_t)subm;
    memset(&rule, 0, sizeof(rule));
    rule.outCoords = out_coords;
    rule.outCap = out_cap;
    rule.numPerLoc = num_per_loc;
    rule.pair = pair;
    rule.pairCap = pair_cap;
    rule.pairOff = pair_off;
    bridgeCtxInit();
    if (nnc_sparse_build(&g_bridgeCtx, coords, num, &bp, &rule) == FALSE)
    {
        return 0;
    }
    *num_out = rule.numOut;
    return 1;
}
