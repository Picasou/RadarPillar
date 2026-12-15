#include "nnc_quant.h"
#include "nnc_com.h"
#include <limits.h>
#include <string.h>

// 整型稀疏卷积: SubM 3×3 (stride 1) 与 strided (stride 2) 共用的量化执行核心.
// 坐标/活跃集语义与 f32 版 nnc_sparse_conv_ref 逐位一致: 复用同一 nnc_sparse_map_fill /
// nnc_sparse_out_coords_shape 与 nnc_sparse_target 约定 (输出格 (ox,oy) 在第 kv=(ky,kx)
// 个核位接收输入 ix = ox*s + kx - pad, iy = oy*s + ky - pad, 仅活跃输入格贡献),
// kv 升序累加, bias 只加一次, 末尾可选 ReLU (量化域截断到 outZeroPoint).
// 数值通路: 量化输入 (去 zp) × s8 逐输出通道权重 → s32 累加 → bias →
// 定点 requant (RNE, 按 dtype 饱和) → 量化输出; 权重布局 (cout,cin,k,k) 与稠密量化卷积一致.

int nnc_qsparse_conv_run(Nnc_Ctx_t* ctx, const Nnc_QConvParam_t* p, const void* in,
                         const uint16_t* coords, uint32_t num, void* out, uint16_t* outCoords,
                         uint32_t outCap, uint32_t* numOut, uint32_t subm)
{
    uint32_t cin, cout, h, w, k, s, pad, hout, wout, nout = 0u;
    uint32_t kv, co, ci, j;
    uint32_t dtype;
    uint32_t elem;
    uint8_t relu;
    int32_t inMin, inMax;

    if ((ctx == NULL) || (p == NULL) || (in == NULL) || (out == NULL) || (outCoords == NULL) ||
        (numOut == NULL))
    {
        return 0;
    }
    dtype = p->dtype;
    if (!nnc_qdtype_valid(dtype))
    {
        return 0;
    }
    if ((p->weight == NULL) || (p->bias == NULL) || (p->multiplier == NULL) || (p->shift == NULL))
    {
        return 0;
    }
    if ((coords == NULL) && (num != 0u))
    {
        return 0;
    }
    cin = p->cin;
    cout = p->cout;
    h = p->h;
    w = p->w;
    k = p->k;
    s = p->stride;
    pad = p->pad;
    relu = (uint8_t)p->relu;
    elem = nnc_qdtype_bytes(dtype);
    if ((cin == 0u) || (cout == 0u) || (cout > NNC_CONV_COUT_MAX))
    {
        return 0;
    }
    if ((k != 3u) || ((s != 1u) && (s != 2u)))
    {
        return 0;
    }
    if ((subm != 0u) && (s != 1u))
    {
        return 0;
    }
    if ((subm == 0u) && (s != 2u))
    {
        return 0;   // 非 subm 即 strided (与 f32 分派一致)
    }
    if ((h == 0u) || (w == 0u) || (((uint64_t)h * w) > NNC_SPARSE_CELL_MAX))
    {
        return 0;
    }
    if (num > NNC_SPARSE_CELL_MAX)
    {
        return 0;
    }
    if (num == 0u)
    {
        *numOut = 0u;
        return 1;
    }
    // 输入/输出档位合法性: zp 按 dtype 值域 (s8/s16 可为负)
    inMin = nnc_qdtype_min(dtype);
    inMax = nnc_qdtype_max(dtype);
    if ((p->zeroPoint < inMin) || (p->zeroPoint > inMax) ||
        (p->outZeroPoint < inMin) || (p->outZeroPoint > inMax))
    {
        return 0;
    }
    // 定点参数合法性; 累加用 int64 (u16 全值域大 K 时保守 s32 界会过严),
    // requant 前逐输出检查落在 int32 契约内, 与 kv 升序累加结果逐位等价
    for (co = 0u; co < cout; co++)
    {
        if ((p->multiplier[co] < 1) || (p->shift[co] > 62u))
        {
            return 0;
        }
    }

    // 活跃集: 输入格图 (与 f32 版共用, 重复坐标/越界在此拒绝)
    if (nnc_sparse_map_fill(coords, num, h, w, ctx->sparseMapIn) == FALSE)
    {
        return 0;
    }
    if (subm != 0u)
    {
        hout = h;
        wout = w;
        nout = num;
        if (nout > outCap)
        {
            return 0;
        }
        memcpy(outCoords, coords, sizeof(uint16_t) * 2u * num);
    }
    else
    {
        if (((uint64_t)h + 2u * pad) < k)
        {
            return 0;
        }
        hout = (h + 2u * pad - k) / s + 1u;
        wout = (w + 2u * pad - k) / s + 1u;
        if ((((uint64_t)hout * wout) > NNC_SPARSE_CELL_MAX) || (hout == 0u) || (wout == 0u))
        {
            return 0;
        }
        // 输出格并集 + 规范序坐标: 与 f32 版同一函数 (逐位一致)
        if (nnc_sparse_out_coords_shape(ctx, h, w, k, s, pad, hout, wout, outCoords, outCap,
                                        &nout) == FALSE)
        {
            return 0;
        }
    }
    *numOut = nout;
    if (nout == 0u)
    {
        return 0;
    }

    // 逐输出行 Gather→乘加→requant: 输出格反查活跃输入格 (mapIn), kv 升序累加,
    // 非活跃/越界输入格不贡献 (与 f32 只按活跃输入 scatter-add 一致)
    for (j = 0u; j < nout; j++)
    {
        uint32_t ox = (uint32_t)outCoords[j * 2u];
        uint32_t oy = (uint32_t)outCoords[j * 2u + 1u];
        int64_t accRow[NNC_CONV_COUT_MAX];

        memset(accRow, 0, sizeof(accRow));
        for (kv = 0u; kv < (k * k); kv++)
        {
            uint32_t ky = kv / k;
            uint32_t kx = kv % k;
            int64_t iy = (int64_t)oy * (int64_t)s + (int64_t)ky - (int64_t)pad;
            int64_t ix = (int64_t)ox * (int64_t)s + (int64_t)kx - (int64_t)pad;
            uint16_t tv;

            if ((iy < 0) || (ix < 0) || (iy >= (int64_t)h) || (ix >= (int64_t)w))
            {
                continue;
            }
            tv = ctx->sparseMapIn[(uint32_t)iy * w + (uint32_t)ix];
            if (tv == NNC_SPARSE_EMPTY)
            {
                continue;
            }
            {
                uint32_t inRow = (uint32_t)tv - 1u;

                for (co = 0u; co < cout; co++)
                {
                    const int8_t* wbase = p->weight + ((size_t)co * cin) * (k * k) + kv;
                    int64_t acc = accRow[co];

                    for (ci = 0u; ci < cin; ci++)
                    {
                        int32_t q = nnc_qload((const u8_t*)in +
                                                  ((size_t)inRow * cin + ci) * elem,
                                              dtype);

                        acc += (int64_t)(q - p->zeroPoint) *
                               (int64_t)wbase[(size_t)ci * (k * k)];
                    }
                    accRow[co] = acc;
                }
            }
        }
        // bias + requant + 饱和写输出 (ReLU 以 outZeroPoint 截断); int64 累加后检查 s32 契约
        for (co = 0u; co < cout; co++)
        {
            int64_t wide = accRow[co] + p->bias[co];

            if ((wide < (int64_t)INT32_MIN) || (wide > (int64_t)INT32_MAX))
            {
                return 0;   // 超出 s32 定点契约: 明确拒绝, 不静默截断
            }
            if (!nnc_requantize_q((int32_t)wide, p->multiplier[co], p->shift[co],
                                  p->outZeroPoint, relu, dtype,
                                  (u8_t*)out + ((size_t)j * cout + co) * elem))
            {
                return 0;
            }
        }
    }
    return 1;
}
