#include "nnc_quant.h"
#include "nnc_ops.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// 整数卷积/反卷积边界测试: 宽 int64 参考独立累加, 覆盖 tail/pad/stride/zp、
// ConvT axis1、K 分块、bias 只加一次、tile 变化、每核 canary 与 workspace 不足拒绝。
// 另含融合 Scatter+Quantize 与 concat 就地复用的逐字节等价测试。

static int gTotal, gFailed;

#define CHECK(x)                                                                                  \
    do                                                                                            \
    {                                                                                             \
        ++gTotal;                                                                                 \
        if (!(x))                                                                                 \
        {                                                                                         \
            ++gFailed;                                                                            \
            printf("FAIL line %d: %s\n", __LINE__, #x);                                           \
        }                                                                                         \
    } while (0)

static uint32_t gSeed = 548u;

static uint32_t qkRnd(void)
{
    gSeed = gSeed * 1664525u + 1013904223u;
    return gSeed;
}

static int qkRefRne(int64_t value, uint32_t shift, int64_t* out)
{
    uint64_t mag, q, rem, half, div;

    if (shift > 62u)
    {
        return 0;
    }
    mag = value < 0 ? (uint64_t)(-(value + 1)) + 1u : (uint64_t)value;
    div = (uint64_t)1 << shift;
    q = mag / div;
    rem = mag % div;
    half = div >> 1;
    if ((rem > half) || ((rem == half) && (q & 1u)))
    {
        q++;
    }
    *out = value < 0 ? -(int64_t)q : (int64_t)q;
    return 1;
}

static uint8_t qkRefOut(int64_t acc, int32_t mult, uint32_t shift, int32_t zp, uint8_t relu)
{
    int64_t rounded;
    int32_t lower;

    if (!qkRefRne(acc * (int64_t)mult, shift, &rounded))
    {
        return 0xFFu;
    }
    rounded += zp;
    lower = relu ? zp : 0;
    if (rounded < lower)
    {
        rounded = lower;
    }
    if (rounded > 255)
    {
        rounded = 255;
    }
    return (uint8_t)rounded;
}

typedef struct
{
    uint32_t cin, cout, h, w, k, s, pad, transposed, relu, zp, outZp;
    int8_t* wgt;
    int32_t* bias;
    int32_t* mult;
    uint32_t* shift;
    uint8_t* x;
} QkCase_t;

// 宽 int64 参考: 逐输出位置完整 K 累加 (含 padding 的 q=zp), 最后加一次 bias
static void qkRefConv(const QkCase_t* c, uint8_t* out)
{
    uint32_t oh, ow, o, y, x0, kk;

    if (c->transposed)
    {
        oh = c->h * c->k;
        ow = c->w * c->k;
    }
    else
    {
        oh = (c->h + 2u * c->pad - c->k) / c->s + 1u;
        ow = (c->w + 2u * c->pad - c->k) / c->s + 1u;
    }
    for (o = 0u; o < c->cout; o++)
    {
        for (y = 0u; y < oh; y++)
        {
            for (x0 = 0u; x0 < ow; x0++)
            {
                int64_t acc = c->bias[o];
                uint32_t pos = o * oh * ow + y * ow + x0;

                if (c->transposed)
                {
                    uint32_t iy = y / c->k, ix = x0 / c->k;
                    uint32_t ky = y % c->k, kx = x0 % c->k;

                    for (kk = 0u; kk < c->cin; kk++)
                    {
                        int64_t q = (int64_t)c->x[kk * c->h * c->w + iy * c->w + ix];
                        int64_t wv = c->wgt[((kk * c->cout + o) * c->k + ky) * c->k + kx];

                        acc += (q - (int64_t)c->zp) * wv;
                    }
                }
                else
                {
                    for (kk = 0u; kk < c->cin * c->k * c->k; kk++)
                    {
                        uint32_t ci = kk / (c->k * c->k);
                        uint32_t ky = (kk / c->k) % c->k;
                        uint32_t kx = kk % c->k;
                        int64_t iy = (int64_t)(y * c->s + ky) - (int64_t)c->pad;
                        int64_t ix = (int64_t)(x0 * c->s + kx) - (int64_t)c->pad;
                        int64_t q = (int64_t)c->zp;
                        int64_t wv = c->wgt[(o * c->cin + ci) * c->k * c->k + kk % (c->k * c->k)];

                        if ((iy >= 0) && (iy < (int64_t)c->h) && (ix >= 0) && (ix < (int64_t)c->w))
                        {
                            q = c->x[ci * c->h * c->w + (uint32_t)iy * c->w + (uint32_t)ix];
                        }
                        acc += (q - (int64_t)c->zp) * wv;
                    }
                }
                if ((acc < INT32_MIN) || (acc > INT32_MAX))
                {
                    out[pos] = 0xFFu;   // 测试规模不会触发; 触发即失败
                    continue;
                }
                out[pos] = qkRefOut(acc, c->mult[o], c->shift[o], (int32_t)c->outZp, (uint8_t)c->relu);
            }
        }
    }
}

static int qkRunCase(QkCase_t* c)
{
    uint32_t oh, ow, i, core, o;
    size_t size;
    uint8_t *ref, *actual;
    Nnc_QConvParam_t p;
    int ok = 1;

    oh = c->transposed ? c->h * c->k : (c->h + 2u * c->pad - c->k) / c->s + 1u;
    ow = c->transposed ? c->w * c->k : (c->w + 2u * c->pad - c->k) / c->s + 1u;
    ref = (uint8_t*)malloc((size_t)c->cout * oh * ow);
    actual = (uint8_t*)malloc((size_t)c->cout * oh * ow);
    if (!ref || !actual)
    {
        free(ref);
        free(actual);
        return 0;
    }
    qkRefConv(c, ref);
    memset(actual, 0, (size_t)c->cout * oh * ow);
    memset(&p, 0, sizeof(p));
    p.cin = c->cin;
    p.cout = c->cout;
    p.h = c->h;
    p.w = c->w;
    p.k = c->k;
    p.stride = c->s;
    p.pad = c->pad;
    p.transposed = c->transposed;
    p.signedInput = 0u;
    p.zeroPoint = c->zp;
    p.outZeroPoint = c->outZp;
    p.relu = c->relu;
    p.weight = c->wgt;
    p.bias = c->bias;
    p.multiplier = c->mult;
    p.shift = c->shift;

    // 三种 tile 计划 × 1..4 核: 每个逻辑核只写自己的输出块, 合并后须与参考逐字节相同
    {
        static const uint32_t tiles[3][3] = {{1u, 1u, 1u}, {7u, 3u, 5u}, {16u, 8u, 32u}};
        uint32_t t;

        for (t = 0u; t < 3u; t++)
        {
            size = nnc_qworkspace_bytes(tiles[t][0], tiles[t][1], tiles[t][2]);
            CHECK(size > 0u);
            memset(actual, 0, (size_t)c->cout * oh * ow);
            for (core = 0u; core < 4u; core++)
            {
                uint32_t cores = core + 1u;

                for (i = 0u; i < cores; i++)
                {
                    uint8_t* block = (uint8_t*)malloc(size + 128u);
                    uint8_t* tile;
                    int rc;

                    if (!block)
                    {
                        ok = 0;
                        break;
                    }
                    memset(block, 0xA5, size + 128u);
                    tile = block + 64u;
                    rc = nnc_qconv_run(&p, c->x, actual, tile, size, tiles[t][0], tiles[t][1],
                                       tiles[t][2], i, cores);
                    CHECK(rc == 1);
                    CHECK((block[0] == 0xA5u) && (block[63] == 0xA5u));
                    CHECK((block[size + 64u] == 0xA5u) && (block[size + 127u] == 0xA5u));
                    free(block);
                }
            }
            if (memcmp(actual, ref, (size_t)c->cout * oh * ow) != 0)
            {
                ok = 0;
                for (o = 0u; o < c->cout * oh * ow; o++)
                {
                    if (actual[o] != ref[o])
                    {
                        printf("  case mismatch o=%u c=%u ref=%u\n", o, actual[o], ref[o]);
                        break;
                    }
                }
            }
            // workspace 少 1 字节必须明确拒绝
            {
                uint8_t* block = (uint8_t*)malloc(size + 64u);

                CHECK(block != NULL);
                if (block != NULL)
                {
                    CHECK(nnc_qconv_run(&p, c->x, actual, block + 8u, size - 1u, tiles[t][0],
                                        tiles[t][1], tiles[t][2], 0u, 1u) == 0);
                    free(block);
                }
            }
        }
    }
    free(ref);
    free(actual);
    return ok;
}

static void qkInit(QkCase_t* c, uint32_t cin, uint32_t cout, uint32_t h, uint32_t w, uint32_t k,
                   uint32_t s, uint32_t pad, uint32_t transposed, uint32_t zp, uint32_t outZp,
                   uint32_t relu)
{
    uint32_t i, nw;

    memset(c, 0, sizeof(*c));
    c->cin = cin;
    c->cout = cout;
    c->h = h;
    c->w = w;
    c->k = k;
    c->s = s;
    c->pad = pad;
    c->transposed = transposed;
    c->zp = zp;
    c->outZp = outZp;
    c->relu = relu;
    nw = transposed ? cin * cout * k * k : cout * cin * k * k;
    c->x = (uint8_t*)malloc((size_t)cin * h * w);
    c->wgt = (int8_t*)malloc(nw);
    c->bias = (int32_t*)malloc(sizeof(int32_t) * cout);
    c->mult = (int32_t*)malloc(sizeof(int32_t) * cout);
    c->shift = (uint32_t*)malloc(sizeof(uint32_t) * cout);
    CHECK(c->x && c->wgt && c->bias && c->mult && c->shift);
    for (i = 0u; i < cin * h * w; i++)
    {
        c->x[i] = (uint8_t)(qkRnd() & 0xFFu);
    }
    for (i = 0u; i < nw; i++)
    {
        c->wgt[i] = (int8_t)((int32_t)(qkRnd() % 255u) - 127);
    }
    for (i = 0u; i < cout; i++)
    {
        c->bias[i] = (int32_t)(qkRnd() % 2001u) - 1000;
        c->mult[i] = 1234567;
        c->shift[i] = 25u;
    }
}

static void qkFree(QkCase_t* c)
{
    free(c->x);
    free(c->wgt);
    free(c->bias);
    free(c->mult);
    free(c->shift);
}

// 融合 Scatter+Quantize: 与"先散 f32 再逐元素 Q"逐字节一致; 空格写 zp, 非有限拒绝
static void qkScatterQuantCase(void)
{
    enum { C = 4u, H = 3u, W = 5u, N = C * H * W };
    static const f32_t feat[2 * C] = {0.f, -0.f, 0.375f, -0.375f, 100.f, -100.f, 0.125f, 2.f};
    Nnc_Pillar_t pillars[2];
    Nnc_Tensor_t f32t, u8t;
    f32_t ref[N];
    uint8_t want[N], got[N];

    memset(pillars, 0, sizeof(pillars));
    pillars[0].y = 1;
    pillars[0].x = 2;
    pillars[1].y = 2;
    pillars[1].x = 4;
    memset(&f32t, 0, sizeof(f32t));
    f32t.data = ref;
    f32t.c = C;
    f32t.h = H;
    f32t.w = W;
    memset(&u8t, 0, sizeof(u8t));
    u8t.data = (f32_t*)(void*)got;
    u8t.c = C;
    u8t.h = H;
    u8t.w = W;
    u8t.dtype = NNC_DTYPE_U8;
    u8t.scale = 0.25f;
    u8t.zeroPoint = 128u;

    CHECK(nnc_scatter(NULL, pillars, 2u, feat, &f32t) == 1);
    {
        uint32_t i;

        for (i = 0u; i < N; i++)
        {
            CHECK(nnc_quantize_f32(ref[i], 0.25f, 128, &want[i]) == 1);
        }
    }
    memset(got, 0xA5, sizeof(got));
    CHECK(nnc_scatter_quant(NULL, pillars, 2u, feat, &u8t) == 1);
    CHECK(memcmp(got, want, sizeof(want)) == 0);
    // 空格必须是 zp, 不是 0 (柱在 (1,2)/(2,4), 检查 (0,0) 与 (2,3))
    CHECK(got[0] == 128u && got[(C - 1u) * 15u + 2u * 5u + 3u] == 128u);
    // 空柱集: 全部 zp
    memset(got, 0, sizeof(got));
    CHECK(nnc_scatter_quant(NULL, pillars, 0u, feat, &u8t) == 1);
    {
        uint32_t i;

        for (i = 0u; i < N; i++)
        {
            CHECK(got[i] == 128u);
        }
    }
    // 非有限值: 整层拒绝 (与独立 Quantize 同口径)
    {
        f32_t bad[2 * C];

        memcpy(bad, feat, sizeof(bad));
        bad[0] = (f32_t)(0.0 / 0.0);
        CHECK(nnc_scatter_quant(NULL, pillars, 2u, bad, &u8t) == 0);
    }
    // 柱坐标越界: 拒绝
    {
        Nnc_Pillar_t p[1];

        memset(p, 0, sizeof(p));
        p[0].y = 3;
        p[0].x = 0;
        CHECK(nnc_scatter_quant(NULL, p, 1u, feat, &u8t) == 0);
    }
    // 输出 dtype 非 u8: 拒绝
    {
        Nnc_Tensor_t bad = u8t;

        bad.dtype = NNC_DTYPE_F32;
        CHECK(nnc_scatter_quant(NULL, pillars, 2u, feat, &bad) == 0);
    }
}

// concat 就地复用: 输出覆盖连续输入区间时与独立输出逐字节一致 (含同参数跳过与 requant)
static void qkConcatInPlaceCase(void)
{
    enum { CA = 2u, HH = 3u, WW = 4u, PLANE = HH * WW, TOTAL = 3u * CA * PLANE };
    uint8_t block[TOTAL], want[TOTAL];
    Nnc_Tensor_t t[3];
    const Nnc_Tensor_t* in[3] = {&t[0], &t[1], &t[2]};
    Nnc_Tensor_t out;
    s32_t mult[3] = {1, 1, 1};
    uint32_t shift[3] = {0u, 1u, 2u};
    uint32_t k, i;

    for (i = 0u; i < TOTAL; i++)
    {
        block[i] = (uint8_t)(qkRnd() & 0xFFu);
    }
    memset(t, 0, sizeof(t));
    for (k = 0u; k < 3u; k++)
    {
        t[k].data = (f32_t*)(void*)&block[k * CA * PLANE];
        t[k].c = CA;
        t[k].h = HH;
        t[k].w = WW;
        t[k].dtype = NNC_DTYPE_U8;
        t[k].zeroPoint = (k == 0u) ? 7u : ((k == 1u) ? 3u : 9u);
        t[k].scale = (k == 0u) ? 1.f : ((k == 1u) ? .5f : .25f);
    }
    memset(&out, 0, sizeof(out));
    out.data = (f32_t*)(void*)want;
    out.c = 3u * CA;
    out.h = HH;
    out.w = WW;
    out.dtype = NNC_DTYPE_U8;
    out.scale = 1.f;
    out.zeroPoint = 7u;
    CHECK(nnc_concat_quant(NULL, in, 3u, &out, mult, shift) == 1);
    out.data = (f32_t*)(void*)block;
    CHECK(nnc_concat_quant(NULL, in, 3u, &out, mult, shift) == 1);
    CHECK(memcmp(block, want, sizeof(want)) == 0);
    // 输入 0 与输出同 Q: 该块必须逐字节不变
    CHECK(memcmp(block, want, CA * PLANE) == 0);
    // 参数非法: mult 0 拒绝
    {
        s32_t badm[3] = {1, 0, 1};

        out.data = (f32_t*)(void*)block;
        CHECK(nnc_concat_quant(NULL, in, 3u, &out, badm, shift) == 0);
    }
}

// ---------------------------- 量化 dtype 泛化 + 整型稀疏 ----------------------------
// 独立宽 int64 参考 (与 C 核不共享代码): 覆盖 u8/s8/u16/s16 的 requant / quant / dequant.
// 说明: 量化档由 Nnc_QDType_t 表达 {u8=0,s8=1,u16=2,s16=3}; 值域与元素宽度由测试侧
// 独立表给出, 不复用 C 头内联辅助函数.

static int64_t qsRefRne(int64_t value, uint32_t shift)
{
    uint64_t mag, q, rem, half;

    if (shift == 0u)
    {
        return value;
    }
    mag = value < 0 ? (uint64_t)(-(value + 1)) + 1u : (uint64_t)value;
    q = mag >> shift;
    rem = mag & ((((uint64_t)1) << shift) - 1u);
    half = ((uint64_t)1) << (shift - 1u);
    if ((rem > half) || ((rem == half) && (q & 1u)))
    {
        q++;
    }
    return value < 0 ? -(int64_t)q : (int64_t)q;
}

static int32_t qsRefMin(uint32_t dt)
{
    if (dt == NNC_QDTYPE_S8)
    {
        return -128;
    }
    if (dt == NNC_QDTYPE_S16)
    {
        return -32768;
    }
    return 0;
}

static int32_t qsRefMax(uint32_t dt)
{
    if (dt == NNC_QDTYPE_S8)
    {
        return 127;
    }
    if (dt == NNC_QDTYPE_U16)
    {
        return 65535;
    }
    if (dt == NNC_QDTYPE_S16)
    {
        return 32767;
    }
    return 255;
}

static uint32_t qsRefElem(uint32_t dt)
{
    return (dt == NNC_QDTYPE_U16 || dt == NNC_QDTYPE_S16) ? 2u : 1u;
}

static int32_t qsLoad(const uint8_t* p, uint32_t dt)
{
    if (dt == NNC_QDTYPE_S8)
    {
        return (int32_t)((const int8_t*)p)[0];
    }
    if (dt == NNC_QDTYPE_U16)
    {
        uint16_t u;

        memcpy(&u, p, 2u);
        return (int32_t)u;
    }
    if (dt == NNC_QDTYPE_S16)
    {
        int16_t s;

        memcpy(&s, p, 2u);
        return (int32_t)s;
    }
    return (int32_t)p[0];
}

static void qsStore(uint8_t* p, uint32_t dt, int32_t v)
{
    if (dt == NNC_QDTYPE_S8)
    {
        ((int8_t*)p)[0] = (int8_t)v;
    }
    else if (dt == NNC_QDTYPE_U16)
    {
        uint16_t u = (uint16_t)v;

        memcpy(p, &u, 2u);
    }
    else if (dt == NNC_QDTYPE_S16)
    {
        int16_t s = (int16_t)v;

        memcpy(p, &s, 2u);
    }
    else
    {
        p[0] = (uint8_t)v;
    }
}

static int32_t qsClampDtype(int32_t v, uint32_t dt)
{
    if (v < qsRefMin(dt))
    {
        return qsRefMin(dt);
    }
    if (v > qsRefMax(dt))
    {
        return qsRefMax(dt);
    }
    return v;
}

// 高质量位随机 (避开 LCG 低 2 位短周期; 原坐标生成器在 4x4 画布上因此重复)
static uint32_t qsRnd(void)
{
    return qkRnd() >> 8;
}

static int qsRefRequant(int64_t acc, int32_t mult, uint32_t shift, int32_t zp, uint32_t relu,
                        uint32_t dt, int64_t* out)
{
    int64_t rounded, lo, hi;

    if ((dt > (uint32_t)NNC_QDTYPE_S16) || (mult < 1) || (shift > 62u) || (zp < qsRefMin(dt)) ||
        (zp > qsRefMax(dt)))
    {
        return 0;
    }
    rounded = qsRefRne(acc * (int64_t)mult, shift) + zp;
    lo = relu ? (int64_t)zp : (int64_t)qsRefMin(dt);
    hi = (int64_t)qsRefMax(dt);
    if (rounded < lo)
    {
        rounded = lo;
    }
    if (rounded > hi)
    {
        rounded = hi;
    }
    *out = rounded;
    return 1;
}

// 独立量化参考 (与 C 的 double floor+ties-even 数学一致, 按各档值域饱和)
static int qsRefQuantize(float value, float scale, int32_t zp, uint32_t dt, int32_t* out)
{
    double scaled, base, frac;
    int64_t r;

    if (!isfinite(value) || !isfinite(scale) || (scale <= 0.f) || (zp < qsRefMin(dt)) ||
        (zp > qsRefMax(dt)))
    {
        return 0;
    }
    if (dt == NNC_QDTYPE_U8)
    {
        /* 与 nnc_quantize_f32 同口径: float 除法后按 floor/ties-even */
        float fs = value / scale;

        if (fs <= -256.f)
        {
            *out = 0;
            return 1;
        }
        if (fs >= 256.f)
        {
            *out = 255;
            return 1;
        }
        base = floor((double)fs);
        frac = (double)fs - base;
        r = (int64_t)base;
        if (frac > .5 || (frac == .5 && (r % 2)))
        {
            r++;
        }
        r += zp;
        *out = (int32_t)(r < 0 ? 0 : (r > 255 ? 255 : r));
        return 1;
    }
    scaled = (double)(value / scale);
    if (scaled <= (double)(qsRefMin(dt) - zp) - 1.0)
    {
        *out = qsRefMin(dt);
        return 1;
    }
    if (scaled >= (double)(qsRefMax(dt) - zp) + 1.0)
    {
        *out = qsRefMax(dt);
        return 1;
    }
    base = floor(scaled);
    frac = scaled - base;
    r = (int64_t)base;
    if (frac > .5 || (frac == .5 && (r % 2)))
    {
        r++;
    }
    r += zp;
    if (r < qsRefMin(dt))
    {
        r = qsRefMin(dt);
    }
    if (r > qsRefMax(dt))
    {
        r = qsRefMax(dt);
    }
    *out = (int32_t)r;
    return 1;
}

static void qkDtypeMathCase(void)
{
    static const uint32_t dts[4] = {NNC_QDTYPE_U8, NNC_QDTYPE_S8, NNC_QDTYPE_U16, NNC_QDTYPE_S16};
    static const int32_t accs[10] = {INT32_MIN, INT32_MAX, -7, -5, -3, -1, 0, 1, 3, 5};
    static const int32_t mults[3] = {1, 2147483647, 1234567};
    static const uint32_t shifts[4] = {0u, 1u, 23u, 62u};
    uint32_t di, ai, mi, si, zi;

    for (di = 0u; di < 4u; di++)
    {
        uint32_t dt = dts[di];
        int32_t lo = qsRefMin(dt), hi = qsRefMax(dt);
        int32_t zps[3];
        uint32_t nz = 0u;

        zps[nz++] = lo;
        if ((lo < 0) || (hi > 0))
        {
            zps[nz++] = 0;
        }
        zps[nz++] = hi;
        CHECK(nnc_qdtype_valid(dt));
        CHECK(nnc_qdtype_bytes(dt) == qsRefElem(dt));
        CHECK(nnc_qdtype_min(dt) == lo);
        CHECK(nnc_qdtype_max(dt) == hi);

        // requant 全组合对拍 (需缩到较小组合避免用例爆炸: 4 dtype x 3 zp x 2 relu x 4 参数)
        for (zi = 0u; zi < nz; zi++)
        {
            int32_t zp = zps[zi];

            for (ai = 0u; ai < 10u; ai += 2u)
            {
                for (mi = 0u; mi < 3u; mi++)
                {
                    for (si = 0u; si < 4u; si++)
                    {
                        int64_t want;
                        int64_t wantAcc = (mi == 0u && si == 0u) ? (int64_t)accs[ai]
                                                                 : (int64_t)accs[ai + 1u];
                        uint8_t buf[2] = {0xCCu, 0xCCu};
                        uint32_t relu;

                        for (relu = 0u; relu < 2u; relu++)
                        {
                            uint8_t refb[2] = {0xCCu, 0xCCu};

                            CHECK(qsRefRequant(wantAcc, mults[mi], shifts[si], zp, relu, dt,
                                               &want) == 1);
                            qsStore(refb, dt, (int32_t)want);
                            CHECK(nnc_requantize_q((int32_t)wantAcc, mults[mi], shifts[si], zp,
                                                   (uint8_t)relu, dt, buf) == 1);
                            CHECK(memcmp(buf, refb, 2u) == 0);
                            if (dt == NNC_QDTYPE_U8)
                            {
                                uint8_t q8 = 0xCCu;

                                CHECK(nnc_requantize_s32((int32_t)wantAcc, mults[mi], shifts[si],
                                                         zp, (uint8_t)relu, &q8) == 1);
                                CHECK(q8 == buf[0]);
                            }
                        }
                    }
                }
            }
        }
        // 拒绝路径: 非法 dtype / multiplier / shift / zp
        {
            uint8_t buf[2];

            CHECK(nnc_requantize_q(0, 1, 0, 0, 0u, 7u, buf) == 0);
            CHECK(nnc_requantize_q(0, 0, 0, 0, 0u, dt, buf) == 0);
            CHECK(nnc_requantize_q(0, 1, 63u, 0, 0u, dt, buf) == 0);
            CHECK(nnc_requantize_q(0, 1, 0, hi + 1, 0u, dt, buf) == 0);
            CHECK(nnc_requantize_q(0, 1, 0, lo - 1, 0u, dt, buf) == 0);
            CHECK(nnc_requantize_q(0, 1, 0, 0, 0u, dt, NULL) == 0);
        }
        // quantize / dequantize: 每档边界值与 RNE 中点
        {
            static const float vals[10] = {-1000.f, -2.5f, -1.5f, -.5f, 0.f,
                                           .5f,     1.5f,  2.5f,  1000.f, 1e30f};
            uint32_t vi;

            for (zi = 0u; zi < nz; zi++)
            {
                int32_t zp = zps[zi];

                for (vi = 0u; vi < 10u; vi++)
                {
                    float scale = (dt == NNC_QDTYPE_U16 || dt == NNC_QDTYPE_S16) ? 64.f : 1.f;
                    int32_t want = 0;
                    int32_t got;
                    uint8_t buf[2] = {0xCCu, 0xCCu};
                    float dq = 0.f;

                    CHECK(qsRefQuantize(vals[vi], scale, zp, dt, &want) == 1);
                    CHECK(nnc_quantize_q(vals[vi], scale, zp, dt, buf) == 1);
                    got = qsLoad(buf, dt);
                    CHECK(got == want);
                    CHECK(got >= lo && got <= hi);
                    CHECK(nnc_dequantize_q(buf, scale, zp, dt, &dq) == 1);
                    CHECK(dq == (float)(got - zp) * scale);
                    if (dt == NNC_QDTYPE_U8)
                    {
                        uint8_t q8 = 0xCCu;
                        float d8 = 0.f;

                        CHECK(nnc_quantize_f32(vals[vi], scale, zp, &q8) == 1);
                        CHECK(q8 == buf[0]);
                        CHECK(nnc_dequantize_u8(q8, scale, zp, &d8) == 1);
                        CHECK(d8 == dq);
                    }
                }
            }
            {
                uint8_t qbuf[2] = {0u, 0u};
                float dq = 0.f;

                CHECK(nnc_quantize_q(NAN, 1.f, 0, dt, NULL) == 0);
                CHECK(nnc_quantize_q(1.f, 0.f, 0, dt, NULL) == 0);
                CHECK(nnc_quantize_q(1.f, 1.f, 0, dt, NULL) == 0);
                CHECK(nnc_quantize_q(0.f, 1.f, 0, 17u, qbuf) == 0);
                CHECK(nnc_dequantize_q(qbuf, 1.f, 0, 17u, &dq) == 0);
            }
        }
    }
}

// ---------------------------- 宽档稠密整数卷积 (s8/u16/s16) ----------------------------
static int32_t qkWideLoad(const uint8_t* p, size_t idx, uint32_t dt)
{
    if (dt == NNC_QDTYPE_S8)
    {
        return (int32_t)((const int8_t*)p)[idx];
    }
    if (dt == NNC_QDTYPE_U16)
    {
        uint16_t u;

        memcpy(&u, p + idx * 2u, 2u);
        return (int32_t)u;
    }
    if (dt == NNC_QDTYPE_S16)
    {
        int16_t s;

        memcpy(&s, p + idx * 2u, 2u);
        return (int32_t)s;
    }
    return (int32_t)p[idx];
}

static void qkWideConvCase(void)
{
    static const uint32_t dts[3] = {NNC_QDTYPE_S8, NNC_QDTYPE_U16, NNC_QDTYPE_S16};
    static const struct
    {
        uint32_t k, s, pad, tr, relu, zp, outZp;
    } cfgs[6] = {
        {3u, 1u, 1u, 0u, 0u, 0u, 0u},
        {3u, 1u, 1u, 0u, 1u, 0u, 0u},
        {3u, 2u, 1u, 0u, 1u, 0u, 0u},
        {2u, 2u, 0u, 1u, 0u, 0u, 0u},
        {3u, 1u, 1u, 0u, 0u, 1u, 1u},   // 1 = mid-range zp
        {3u, 2u, 1u, 0u, 1u, 1u, 1u},
    };
    uint32_t di, ci;

    for (di = 0u; di < 3u; di++)
    {
        uint32_t dt = dts[di];
        uint32_t elem = qsRefElem(dt);
        int32_t lo = qsRefMin(dt), hi = qsRefMax(dt);
        int32_t mid = (lo + hi) / 2;

        for (ci = 0u; ci < 6u; ci++)
        {
            uint32_t cin = 3u, cout = 5u, h = 4u, w = 5u;
            uint32_t k = cfgs[ci].k, s = cfgs[ci].s, pad = cfgs[ci].pad, tr = cfgs[ci].tr;
            int32_t zp = cfgs[ci].zp ? mid : (lo / 2 + hi / 2);
            int32_t outZp = cfgs[ci].outZp ? mid : (lo + hi) / 4;
            uint32_t oh = tr ? h * k : (h + 2u * pad - k) / s + 1u;
            uint32_t ow = tr ? w * k : (w + 2u * pad - k) / s + 1u;
            uint32_t nout = cout * oh * ow;
            uint32_t nw = cout * cin * k * k;
            uint8_t* x = (uint8_t*)malloc((size_t)cin * h * w * elem);
            int8_t* wgt = (int8_t*)malloc(nw);
            int32_t* bias = (int32_t*)malloc(sizeof(int32_t) * cout);
            int32_t* mult = (int32_t*)malloc(sizeof(int32_t) * cout);
            uint32_t* shift = (uint32_t*)malloc(sizeof(uint32_t) * cout);
            uint8_t* ref = (uint8_t*)malloc((size_t)nout * elem);
            uint8_t* got = (uint8_t*)malloc((size_t)nout * elem);
            size_t wsize = nnc_qworkspace_bytes(16u, 8u, 32u);
            uint8_t* tile = (uint8_t*)malloc(wsize + 64u);
            Nnc_QConvParam_t p;
            uint32_t i, oc, oy, ox;

            CHECK((x != NULL) && (wgt != NULL) && (bias != NULL) && (mult != NULL) &&
                  (shift != NULL) && (ref != NULL) && (got != NULL) && (tile != NULL) &&
                  (wsize > 0u));
            if (!x || !wgt || !bias || !mult || !shift || !ref || !got || !tile)
            {
                free(x); free(wgt); free(bias); free(mult); free(shift); free(ref); free(got); free(tile);
                continue;
            }
            // 输入取各档全值域随机, 偏置/权重随机; 保守界: 27*(hi-lo)*128 < INT32_MAX
            for (i = 0u; i < cin * h * w; i++)
            {
                int32_t v = (int32_t)(qsRnd() % (uint32_t)(hi - lo + 1)) + lo;

                qsStore(x + (size_t)i * elem, dt, v);
            }
            for (i = 0u; i < nw; i++)
            {
                wgt[i] = (int8_t)((int32_t)(qkRnd() % 255u) - 127);
            }
            for (oc = 0u; oc < cout; oc++)
            {
                bias[oc] = (int32_t)(qkRnd() % 2001u) - 1000;
                mult[oc] = 1234567;
                shift[oc] = 25u;
            }
            // 独立 int64 参考
            for (oc = 0u; oc < cout; oc++)
            {
                for (oy = 0u; oy < oh; oy++)
                {
                    for (ox = 0u; ox < ow; ox++)
                    {
                        int64_t acc = bias[oc];
                        uint32_t outPos = (oc * oh + oy) * ow + ox;

                        if (tr)
                        {
                            uint32_t iy = oy / k, ix = ox / k;
                            uint32_t ky = oy % k, kx = ox % k;

                            for (i = 0u; i < cin; i++)
                            {
                                int32_t q = qkWideLoad(x, ((size_t)i * h + iy) * w + ix, dt);
                                int32_t wv = wgt[((size_t)i * cout + oc) * k * k + ky * k + kx];

                                acc += (int64_t)(q - zp) * (int64_t)wv;
                            }
                        }
                        else
                        {
                            for (i = 0u; i < cin * k * k; i++)
                            {
                                uint32_t cc = i / (k * k), ky = (i / k) % k, kx = i % k;
                                int64_t iy = (int64_t)(oy * s + ky) - (int64_t)pad;
                                int64_t ix = (int64_t)(ox * s + kx) - (int64_t)pad;
                                int32_t q = zp;
                                int32_t wv = wgt[(oc * cin + cc) * k * k + ky * k + kx];

                                if ((iy >= 0) && (iy < (int64_t)h) && (ix >= 0) &&
                                    (ix < (int64_t)w))
                                {
                                    q = qkWideLoad(x, ((size_t)cc * h + (size_t)iy) * w +
                                                          (size_t)ix,
                                                   dt);
                                }
                                acc += (int64_t)(q - zp) * (int64_t)wv;
                            }
                        }
                        {
                            int64_t rq = 0;

                            CHECK(acc >= (int64_t)INT32_MIN && acc <= (int64_t)INT32_MAX);
                            CHECK(qsRefRequant(acc, mult[oc], shift[oc], outZp, cfgs[ci].relu, dt,
                                               &rq) == 1);
                            qsStore(ref + (size_t)outPos * elem, dt, (int32_t)rq);
                        }
                    }
                }
            }
            memset(&p, 0, sizeof(p));
            p.cin = cin;
            p.cout = cout;
            p.h = h;
            p.w = w;
            p.k = k;
            p.stride = s;
            p.pad = pad;
            p.transposed = tr;
            p.signedInput = 0u;
            p.dtype = dt;
            p.zeroPoint = zp;
            p.outZeroPoint = outZp;
            p.relu = cfgs[ci].relu;
            p.weight = wgt;
            p.bias = bias;
            p.multiplier = mult;
            p.shift = shift;
            memset(got, 0xCC, (size_t)nout * elem);
            CHECK(nnc_qconv_run(&p, x, got, tile + 64u, wsize, 16u, 8u, 32u, 0u, 1u) == 1);
            CHECK(memcmp(ref, got, (size_t)nout * elem) == 0);
            // 拒绝: 非法 dtype / outZp 越界 / u16 带 signedInput / 非法 multiplier
            {
                Nnc_QConvParam_t bad = p;

                bad.dtype = 7u;
                CHECK(nnc_qconv_run(&bad, x, got, tile + 64u, wsize, 16u, 8u, 32u, 0u, 1u) == 0);
                bad = p;
                bad.outZeroPoint = hi + 1;
                CHECK(nnc_qconv_run(&bad, x, got, tile + 64u, wsize, 16u, 8u, 32u, 0u, 1u) == 0);
                if (dt == NNC_QDTYPE_U16)
                {
                    bad = p;
                    bad.signedInput = 1u;
                    CHECK(nnc_qconv_run(&bad, x, got, tile + 64u, wsize, 16u, 8u, 32u, 0u, 1u) == 0);
                }
            }
            free(x);
            free(wgt);
            free(bias);
            free(mult);
            free(shift);
            free(ref);
            free(got);
            free(tile);
        }
    }
}

// ---------------------------- 整型稀疏 5 算子 ----------------------------

typedef struct
{
    uint32_t cin, cout, h, w, s, subm, relu, dtype, num;
    int32_t zp, outZp;
    uint16_t coords[16 * 2];
    uint8_t* x;       // num*cin*elem 原始量化值
    int8_t* wgt;      // (cout,cin,9)
    int32_t* bias;
    int32_t* mult;
    uint32_t* shift;
} QsCase_t;

// 坐标 -> 活跃行号 (输入序内查找); 未找到返回 UINT32_MAX
static uint32_t qsFindRow(const QsCase_t* c, uint32_t x, uint32_t y)
{
    uint32_t r;

    for (r = 0u; r < c->num; r++)
    {
        if (((uint32_t)c->coords[r * 2u] == x) && ((uint32_t)c->coords[r * 2u + 1u] == y))
        {
            return r;
        }
    }
    return UINT32_MAX;
}

// 独立输出格并集 (strided): 输出格 (ox,oy) 可达 <=> 3x3 窗内存在活跃输入格;
// 按行主序 (y*w+x 升序) 收集 → 规范序 outCoords, 与内核并集算法互为独立写法
static uint32_t qsRefOutCoords(const QsCase_t* c, uint32_t hout, uint32_t wout, uint16_t* oc,
                               uint32_t cap)
{
    uint32_t oy, ox, n = 0u;
    uint32_t pad = 1u, k = 3u;

    for (oy = 0u; oy < hout; oy++)
    {
        for (ox = 0u; ox < wout; ox++)
        {
            uint32_t ky, kx, hit = 0u;

            for (ky = 0u; (ky < k) && (hit == 0u); ky++)
            {
                int64_t iy = (int64_t)oy * (int64_t)c->s + (int64_t)ky - (int64_t)pad;

                if ((iy < 0) || (iy >= (int64_t)c->h))
                {
                    continue;
                }
                for (kx = 0u; kx < k; kx++)
                {
                    int64_t ix = (int64_t)ox * (int64_t)c->s + (int64_t)kx - (int64_t)pad;
                    uint32_t r;

                    if ((ix < 0) || (ix >= (int64_t)c->w))
                    {
                        continue;
                    }
                    for (r = 0u; r < c->num; r++)
                    {
                        if (((uint32_t)c->coords[r * 2u] == (uint32_t)ix) &&
                            ((uint32_t)c->coords[r * 2u + 1u] == (uint32_t)iy))
                        {
                            hit = 1u;
                            break;
                        }
                    }
                    if (hit != 0u)
                    {
                        break;
                    }
                }
            }
            if (hit != 0u)
            {
                if (n >= cap)
                {
                    return UINT32_MAX;
                }
                oc[n * 2u] = (uint16_t)ox;
                oc[n * 2u + 1u] = (uint16_t)oy;
                n++;
            }
        }
    }
    return n;
}

// 宽 int64 参考: 填 ref 输出 (按 dtype 1/2 字节) 与 refCoords, 返回 numOut
static uint32_t qsRef(const QsCase_t* c, uint32_t* numOut, uint16_t* refCoords,
                      uint32_t coordCap, void* ref)
{
    uint32_t pad = 1u, k = 3u, hout, wout, nout, j, co;
    uint32_t elem = qsRefElem(c->dtype);
    uint8_t* outb = (uint8_t*)ref;

    if (c->subm != 0u)
    {
        hout = c->h;
        wout = c->w;
        nout = c->num;
        if (c->num != 0u)
        {
            memcpy(refCoords, c->coords, sizeof(uint16_t) * 2u * c->num);
        }
    }
    else
    {
        hout = (c->h + 2u * pad - k) / c->s + 1u;
        wout = (c->w + 2u * pad - k) / c->s + 1u;
        nout = qsRefOutCoords(c, hout, wout, refCoords, coordCap);
        if (nout == UINT32_MAX)
        {
            return UINT32_MAX;
        }
    }
    for (j = 0u; j < nout; j++)
    {
        uint32_t ox = refCoords[j * 2u];
        uint32_t oy = refCoords[j * 2u + 1u];
        int64_t accRow[128];
        uint32_t kv;

        for (co = 0u; co < c->cout; co++)
        {
            accRow[co] = 0;
        }
        for (kv = 0u; kv < (k * k); kv++)
        {
            uint32_t ky = kv / k, kx = kv % k;
            int64_t iy = (int64_t)oy * (int64_t)c->s + (int64_t)ky - (int64_t)pad;
            int64_t ix = (int64_t)ox * (int64_t)c->s + (int64_t)kx - (int64_t)pad;
            uint32_t inRow;

            if ((iy < 0) || (ix < 0) || (iy >= (int64_t)c->h) || (ix >= (int64_t)c->w))
            {
                continue;
            }
            inRow = qsFindRow(c, (uint32_t)ix, (uint32_t)iy);
            if (inRow == UINT32_MAX)
            {
                continue;
            }
            for (co = 0u; co < c->cout; co++)
            {
                for (uint32_t ci = 0u; ci < c->cin; ci++)
                {
                    int64_t q = qsLoad(c->x + ((size_t)inRow * c->cin + ci) * elem, c->dtype);
                    int64_t wv = c->wgt[((size_t)co * c->cin + ci) * (k * k) + kv];

                    accRow[co] += (q - (int64_t)c->zp) * wv;
                }
            }
        }
        for (co = 0u; co < c->cout; co++)
        {
            int64_t rq = 0;

            CHECK(accRow[co] + c->bias[co] >= (int64_t)INT32_MIN &&
                  accRow[co] + c->bias[co] <= (int64_t)INT32_MAX);
            CHECK(qsRefRequant(accRow[co] + c->bias[co], c->mult[co], c->shift[co], c->outZp,
                               c->relu, c->dtype, &rq) == 1);
            qsStore(outb + ((size_t)j * c->cout + co) * elem, c->dtype, (int32_t)rq);
        }
    }
    *numOut = nout;
    return nout;
}

static void qsFree(QsCase_t* c)
{
    free(c->x);
    free(c->wgt);
    free(c->bias);
    free(c->mult);
    free(c->shift);
    memset(c, 0, sizeof(*c));
}

static void qsCaseRun(QsCase_t* c)
{
    static Nnc_Ctx_t ctx;
    uint32_t pad = 1u, k = 3u;
    uint32_t numOut = 0u, refNumOut = 0u;
    uint16_t gotCoords[512];
    uint16_t refCoords[512];
    uint8_t gotBuf[512 * 64 * 2];
    uint8_t refBuf[512 * 64 * 2];
    uint32_t elem = qsRefElem(c->dtype);
    Nnc_QConvParam_t p;
    int rc;

    memset(&p, 0, sizeof(p));
    p.cin = c->cin;
    p.cout = c->cout;
    p.h = c->h;
    p.w = c->w;
    p.k = k;
    p.stride = c->s;
    p.pad = pad;
    p.signedInput = 0u;
    p.dtype = c->dtype;
    p.zeroPoint = (int32_t)c->zp;
    p.outZeroPoint = (int32_t)c->outZp;
    p.relu = c->relu;
    p.weight = c->wgt;
    p.bias = c->bias;
    p.multiplier = c->mult;
    p.shift = c->shift;

    nnc_init_std(&ctx);
    memset(refBuf, 0xCC, sizeof(refBuf));
    memset(gotBuf, 0xCC, sizeof(gotBuf));
    CHECK(qsRef(c, &refNumOut, refCoords, 512u, refBuf) != UINT32_MAX);
    rc = nnc_qsparse_conv_run(&ctx, &p, c->x, c->coords, c->num, gotBuf, gotCoords, 512u,
                              &numOut, c->subm);
    CHECK(rc == 1);
    CHECK(numOut == refNumOut);
    if ((rc == 1) && (numOut == refNumOut) && (numOut != 0u))
    {
        CHECK(memcmp(gotCoords, refCoords, sizeof(uint16_t) * 2u * numOut) == 0);
        CHECK(memcmp(gotBuf, refBuf, (size_t)numOut * c->cout * elem) == 0);
    }

    // 坐标/活跃集与 f32 版逐位对齐: 同一 coords/几何下 outCoords 与 numOut 必须一致
    {
        static Nnc_Ctx_t fctx;
        Nnc_SparseConvParam_t fp;
        f32_t* fin = (f32_t*)calloc((size_t)(c->num ? c->num : 1u) * c->cin, sizeof(f32_t));
        f32_t* fw = (f32_t*)calloc((size_t)c->cout * c->cin * 9u, sizeof(f32_t));
        f32_t* fb = (f32_t*)calloc(c->cout ? c->cout : 1u, sizeof(f32_t));
        f32_t* fout = (f32_t*)calloc((size_t)512u * (c->cout ? c->cout : 1u), sizeof(f32_t));
        uint16_t fcoords[512];
        uint32_t fnum = 0u, fi;
        u8_t frc = FALSE;

        CHECK((fin != NULL) && (fw != NULL) && (fb != NULL) && (fout != NULL));
        if (fin && fw && fb && fout)
        {
            for (fi = 0u; fi < (size_t)(c->num ? c->num : 1u) * c->cin; fi++)
            {
                fin[fi] = (f32_t)((int32_t)(qkRnd() % 2001u) - 1000) * 0.01f;
            }
            for (fi = 0u; fi < (size_t)c->cout * c->cin * 9u; fi++)
            {
                fw[fi] = (f32_t)((int32_t)(qkRnd() % 2001u) - 1000) * 0.001f;
            }
            for (fi = 0u; fi < c->cout; fi++)
            {
                fb[fi] = (f32_t)((int32_t)(qkRnd() % 201u) - 100) * 0.01f;
            }
            memset(&fp, 0, sizeof(fp));
            fp.cin = c->cin;
            fp.cout = c->cout;
            fp.h = c->h;
            fp.w = c->w;
            fp.k = k;
            fp.s = c->s;
            fp.pad = pad;
            fp.relu = 0u;
            fp.subm = (u8_t)c->subm;
            fp.wgt = fw;
            fp.bias = fb;
            memset(fcoords, 0, sizeof(fcoords));
            nnc_init_std(&fctx);
            frc = nnc_sparse_conv_ref(&fctx, fin, c->coords, c->num, &fp, fout, fcoords, 512u,
                                      &fnum);
            CHECK(frc == TRUE);
            CHECK(fnum == numOut);
            if ((frc == TRUE) && (fnum == numOut) && (fnum != 0u))
            {
                CHECK(memcmp(fcoords, gotCoords, sizeof(uint16_t) * 2u * fnum) == 0);
            }
        }
        free(fin);
        free(fw);
        free(fb);
        free(fout);
    }
}

// 按档位生成 num 个互异坐标 (边界格优先纳入, 乱序给入)
static void qsMakeCoords(QsCase_t* c, uint32_t num, uint32_t wantBoundary)
{
    uint32_t used[64];
    uint32_t i, tries = 0u;

    memset(used, 0, sizeof(used));
    for (i = 0u; i < num; i++)
    {
        uint32_t x, y, cell;

        if ((wantBoundary != 0u) && (i < 4u) && (c->h >= 2u) && (c->w >= 2u))
        {
            static const uint32_t bx[4] = {0u, 1u, 0u, 1u};
            static const uint32_t by[4] = {0u, 0u, 1u, 1u};

            x = bx[i] ? (c->w - 1u) : 0u;
            y = by[i] ? (c->h - 1u) : 0u;
        }
        else
        {
            do
            {
                x = qsRnd() % c->w;
                y = qsRnd() % c->h;
                cell = y * c->w + x;
                tries++;
            } while ((used[cell] != 0u) && (tries < 4000u));
            if (used[cell] != 0u)
            {
                // 画布格用尽或随机耗尽: 线性找空位 (测试规模远小于 64)
                uint32_t cc = 0u, found = 0u;

                for (y = 0u; (y < c->h) && (found == 0u); y++)
                {
                    for (x = 0u; x < c->w; x++, cc++)
                    {
                        if (used[cc] == 0u)
                        {
                            cell = cc;
                            found = 1u;
                            break;
                        }
                    }
                }
                if (found == 0u)
                {
                    break;
                }
            }
        }
        cell = y * c->w + x;
        used[cell] = 1u;
        c->coords[i * 2u] = (uint16_t)x;
        c->coords[i * 2u + 1u] = (uint16_t)y;
    }
}

static void qkSparseQuantCase(void)
{
    static const struct
    {
        uint32_t cin, cout, h, w, s, subm, relu, dtype, zp, outZp, num, wide;
    } cases[] = {
        {4u, 6u, 6u, 7u, 1u, 1u, 1u, NNC_QDTYPE_U8, 0u, 128u, 12u, 0u},
        {4u, 6u, 6u, 7u, 1u, 1u, 0u, NNC_QDTYPE_U8, 137u, 51u, 12u, 0u},
        {4u, 6u, 6u, 7u, 2u, 0u, 1u, NNC_QDTYPE_U8, 0u, 129u, 12u, 0u},
        {4u, 6u, 6u, 7u, 2u, 0u, 0u, NNC_QDTYPE_U8, 200u, 100u, 12u, 0u},
        {4u, 6u, 6u, 7u, 1u, 1u, 1u, NNC_QDTYPE_S8, 0u, -10u, 10u, 0u},
        {4u, 6u, 6u, 7u, 2u, 0u, 0u, NNC_QDTYPE_S8, -50u, 20u, 10u, 0u},
        {4u, 6u, 6u, 7u, 1u, 1u, 1u, NNC_QDTYPE_U16, 32768u, 40000u, 10u, 1u},
        {4u, 6u, 6u, 7u, 2u, 0u, 0u, NNC_QDTYPE_U16, 1000u, 60000u, 10u, 0u},
        {4u, 6u, 6u, 7u, 1u, 1u, 1u, NNC_QDTYPE_S16, 0u, -300u, 10u, 1u},
        {4u, 6u, 6u, 7u, 2u, 0u, 0u, NNC_QDTYPE_S16, -1000u, 500u, 10u, 0u},
        {1u, 1u, 4u, 4u, 1u, 1u, 0u, NNC_QDTYPE_U8, 0u, 0u, 4u, 0u},
        {4u, 6u, 6u, 7u, 2u, 0u, 1u, NNC_QDTYPE_U8, 128u, 128u, 0u, 0u},   // 空集
    };
    uint32_t t;

    for (t = 0u; t < sizeof(cases) / sizeof(cases[0]); t++)
    {
        QsCase_t c;
        uint32_t i, elem = qsRefElem(cases[t].dtype);
        int32_t lo = qsRefMin(cases[t].dtype), hi = qsRefMax(cases[t].dtype);

        memset(&c, 0, sizeof(c));
        c.cin = cases[t].cin;
        c.cout = cases[t].cout;
        c.h = cases[t].h;
        c.w = cases[t].w;
        c.s = cases[t].s;
        c.subm = cases[t].subm;
        c.relu = cases[t].relu;
        c.dtype = cases[t].dtype;
        c.zp = cases[t].zp;
        c.outZp = cases[t].outZp;
        c.num = cases[t].num;
        c.x = (uint8_t*)calloc((size_t)(c.num ? c.num : 1u) * c.cin * elem, 1u);
        c.wgt = (int8_t*)malloc((size_t)c.cout * c.cin * 9u);
        c.bias = (int32_t*)malloc(sizeof(int32_t) * c.cout);
        c.mult = (int32_t*)malloc(sizeof(int32_t) * c.cout);
        c.shift = (uint32_t*)malloc(sizeof(uint32_t) * c.cout);
        CHECK((c.x != NULL) && (c.wgt != NULL) && (c.bias != NULL) && (c.mult != NULL) &&
              (c.shift != NULL));
        if (!c.x || !c.wgt || !c.bias || !c.mult || !c.shift)
        {
            qsFree(&c);
            continue;
        }
        for (i = 0u; i < (size_t)(c.num ? c.num : 1u) * c.cin * elem; i++)
        {
            c.x[i] = 0u;
        }
        for (i = 0u; i < (size_t)c.num * c.cin; i++)
        {
            int32_t v;

            if (cases[t].wide != 0u)
            {
                v = (int32_t)(qsRnd() % (uint32_t)(hi - lo + 1)) + lo;
            }
            else
            {
                int32_t win = (cases[t].dtype == NNC_QDTYPE_U8 || cases[t].dtype == NNC_QDTYPE_S8)
                                  ? 40
                                  : 1500;

                v = qsClampDtype((int32_t)c.zp + (int32_t)(qsRnd() % (uint32_t)(2 * win + 1)) -
                                     win,
                                 c.dtype);
            }
            qsStore(c.x + ((size_t)i * elem), c.dtype, v);
        }
        for (i = 0u; i < (size_t)c.cout * c.cin * 9u; i++)
        {
            c.wgt[i] = (int8_t)((int32_t)(qkRnd() % 255u) - 127);
        }
        for (i = 0u; i < c.cout; i++)
        {
            c.bias[i] = (int32_t)(qkRnd() % 2001u) - 1000;
            c.mult[i] = 1234567;
            c.shift[i] = 25u;
        }
        qsMakeCoords(&c, cases[t].num, 1u);
        qsCaseRun(&c);
        qsFree(&c);
    }

    // 拒绝路径: 重复坐标 / 越界坐标 / 非法 dtype / 非法 zp / coords NULL / 容量不足 / subm 失配
    {
        QsCase_t c;
        static Nnc_Ctx_t ctx;
        Nnc_QConvParam_t p;
        uint16_t coords[2 * 3];
        uint8_t out[3 * 4 * 2];
        uint16_t oc[16];
        uint32_t numOut = 0u;
        uint32_t i;

        memset(&c, 0, sizeof(c));
        c.cin = 2u;
        c.cout = 2u;
        c.h = 4u;
        c.w = 4u;
        c.s = 1u;
        c.subm = 1u;
        c.dtype = NNC_QDTYPE_U8;
        c.num = 3u;
        c.x = (uint8_t*)malloc(6u);
        c.wgt = (int8_t*)malloc((size_t)c.cout * c.cin * 9u);
        c.bias = (int32_t*)malloc(sizeof(int32_t) * c.cout);
        c.mult = (int32_t*)malloc(sizeof(int32_t) * c.cout);
        c.shift = (uint32_t*)malloc(sizeof(uint32_t) * c.cout);
        CHECK((c.x != NULL) && (c.wgt != NULL) && (c.bias != NULL) && (c.mult != NULL) &&
              (c.shift != NULL));
        if (c.x && c.wgt && c.bias && c.mult && c.shift)
        {
            coords[0] = 0u; coords[1] = 0u;
            coords[2] = 1u; coords[3] = 1u;
            coords[4] = 3u; coords[5] = 3u;
            memset(c.x, 128, 6u);
            memset(c.wgt, 1, (size_t)c.cout * c.cin * 9u);
            for (i = 0u; i < c.cout; i++)
            {
                c.bias[i] = 0;
                c.mult[i] = 1;
                c.shift[i] = 0u;
            }
            memset(&p, 0, sizeof(p));
            p.cin = c.cin;
            p.cout = c.cout;
            p.h = c.h;
            p.w = c.w;
            p.k = 3u;
            p.stride = 1u;
            p.pad = 1u;
            p.dtype = c.dtype;
            p.weight = c.wgt;
            p.bias = c.bias;
            p.multiplier = c.mult;
            p.shift = c.shift;
            nnc_init_std(&ctx);
            CHECK(nnc_qsparse_conv_run(&ctx, &p, c.x, coords, 3u, out, oc, 16u, &numOut, 1u) == 1);
            CHECK(numOut == 3u);
            // 容量不足 (outCap < num)
            CHECK(nnc_qsparse_conv_run(&ctx, &p, c.x, coords, 3u, out, oc, 2u, &numOut, 1u) == 0);
            // 重复坐标拒绝
            coords[4] = 0u; coords[5] = 0u;
            CHECK(nnc_qsparse_conv_run(&ctx, &p, c.x, coords, 3u, out, oc, 16u, &numOut, 1u) == 0);
            // 越界坐标拒绝
            coords[4] = 4u; coords[5] = 0u;
            CHECK(nnc_qsparse_conv_run(&ctx, &p, c.x, coords, 3u, out, oc, 16u, &numOut, 1u) == 0);
            coords[4] = 3u; coords[5] = 3u;
            // 非法 dtype 拒绝
            {
                Nnc_QConvParam_t bad = p;

                bad.dtype = 7u;
                CHECK(nnc_qsparse_conv_run(&ctx, &bad, c.x, coords, 3u, out, oc, 16u, &numOut,
                                           1u) == 0);
            }
            // 非法 zp 拒绝
            {
                Nnc_QConvParam_t bad = p;

                bad.zeroPoint = 300;
                CHECK(nnc_qsparse_conv_run(&ctx, &bad, c.x, coords, 3u, out, oc, 16u, &numOut,
                                           1u) == 0);
                bad = p;
                bad.outZeroPoint = -1;
                CHECK(nnc_qsparse_conv_run(&ctx, &bad, c.x, coords, 3u, out, oc, 16u, &numOut,
                                           1u) == 0);
            }
            // coords=NULL 且 num>0 拒绝
            CHECK(nnc_qsparse_conv_run(&ctx, &p, c.x, NULL, 3u, out, oc, 16u, &numOut, 1u) == 0);
            // subm 与 stride 失配拒绝
            {
                Nnc_QConvParam_t bad = p;

                bad.stride = 2u;
                CHECK(nnc_qsparse_conv_run(&ctx, &bad, c.x, coords, 3u, out, oc, 16u, &numOut,
                                           1u) == 0);
            }
            // 空集: 返回 TRUE 且 numOut=0 (subm 与 strided 各一次)
            CHECK(nnc_qsparse_conv_run(&ctx, &p, c.x, coords, 0u, out, oc, 16u, &numOut, 1u) == 1);
            CHECK(numOut == 0u);
            {
                Nnc_QConvParam_t st = p;

                st.stride = 2u;
                CHECK(nnc_qsparse_conv_run(&ctx, &st, c.x, coords, 0u, out, oc, 16u, &numOut,
                                           0u) == 1);
                CHECK(numOut == 0u);
            }
            // 溢出保守界拒绝: bias 近上界
            {
                Nnc_QConvParam_t bad = p;

                c.bias[0] = INT32_MAX;
                CHECK(nnc_qsparse_conv_run(&ctx, &bad, c.x, coords, 3u, out, oc, 16u, &numOut,
                                           1u) == 0);
                c.bias[0] = 0;
            }
        }
        free(c.x);
        free(c.wgt);
        free(c.bias);
        free(c.mult);
        free(c.shift);
    }
}

// ---------------------------- SPARSE_BUILD (整型坐标/规则表) ----------------------------
static void qkSparseBuildCase(void)
{
    uint32_t sub, t;
    static const struct
    {
        uint32_t h, w, s, subm, num;
    } cfgs[3] = {
        {6u, 7u, 1u, 1u, 10u},
        {6u, 8u, 2u, 0u, 12u},
        {5u, 5u, 1u, 1u, 0u},
    };

    // u16 坐标容量确认: 最大格数/行数/单轴均远小于 65535
    CHECK(NNC_MAX_CELLS <= 65535u);
    CHECK(NNC_SPARSE_ROWS_MAX <= 65535u);
    CHECK(NNC_MAX_GRID_X <= 65535u);
    CHECK(NNC_MAX_GRID_Y <= 65535u);

    for (t = 0u; t < 3u; t++)
    {
        uint32_t h = cfgs[t].h, w = cfgs[t].w, s = cfgs[t].s, subm = cfgs[t].subm;
        uint32_t num = cfgs[t].num, k = 3u, pad = 1u;
        uint32_t cells = h * w;
        uint32_t inMap[64];
        uint32_t outMap[64];
        uint16_t coords[16 * 2];
        uint16_t buildCoords[64];
        uint16_t refCoords[64];
        uint32_t numPerLoc[9];
        uint32_t pair[9 * 64 * 2];
        uint32_t pairOff[10];
        uint32_t refNumPerLoc[9];
        uint32_t refPair[9 * 64 * 2];
        uint32_t refPairOff[10];
        uint32_t refNumOut = 0u, nout = 0u, i, kv, cell;
        Nnc_SparseBuildParam_t bp;
        Nnc_SparseRule_t rule;
        static Nnc_Ctx_t ctx;

        memset(inMap, 0xFF, sizeof(inMap));
        memset(outMap, 0xFF, sizeof(outMap));
        if (t == 2u)
        {
            memset(coords, 0, sizeof(coords));
        }
        else
        {
            QsCase_t c;

            memset(&c, 0, sizeof(c));
            c.h = h;
            c.w = w;
            c.num = num;
            qsMakeCoords(&c, num, 1u);
            memcpy(coords, c.coords, sizeof(uint16_t) * 2u * num);
        }
        // 独立输入映射与输出并集/规则参考
        for (i = 0u; i < num; i++)
        {
            uint32_t x = coords[i * 2u], y = coords[i * 2u + 1u], cc = y * w + x;

            CHECK(cc < cells);
            CHECK(inMap[cc] == 0xFFFFFFFFu);
            inMap[cc] = i;
        }
        if (num == 0u)
        {
            refNumOut = 0u;
        }
        else if (subm != 0u)
        {
            uint32_t n = 0u;

            for (cell = 0u; cell < cells; cell++)
            {
                if (inMap[cell] != 0xFFFFFFFFu)
                {
                    refCoords[n * 2u] = (uint16_t)(cell % w);
                    refCoords[n * 2u + 1u] = (uint16_t)(cell / w);
                    n++;
                }
            }
            CHECK(n == num);
            refNumOut = num;
        }
        else
        {
            QsCase_t c;
            uint16_t tmp[64];

            memset(&c, 0, sizeof(c));
            c.h = h;
            c.w = w;
            c.s = s;
            c.num = num;
            memcpy(c.coords, coords, sizeof(uint16_t) * 2u * num);
            refNumOut = qsRefOutCoords(&c, (h + 2u * pad - k) / s + 1u, (w + 2u * pad - k) / s + 1u,
                                       refCoords, 64u);
            CHECK(refNumOut != UINT32_MAX);
            for (i = 0u; i < refNumOut; i++)
            {
                outMap[refCoords[i * 2u + 1u] * ((w + 2u * pad - k) / s + 1u) +
                       refCoords[i * 2u]] = i;
            }
            (void)tmp;
        }
        // 期望规则表: build 先把输入格映射 rank 化为规范序 (格升序); 规则对 = (rank(输入格), rank(目标格))
        {
            uint32_t pc = 0u;
            uint32_t rankIn[64];

            memset(rankIn, 0xFF, sizeof(rankIn));
            {
                uint32_t rk = 0u;

                for (cell = 0u; cell < cells; cell++)
                {
                    if (inMap[cell] != 0xFFFFFFFFu)
                    {
                        rankIn[cell] = rk++;
                    }
                }
            }

            for (kv = 0u; kv < 9u; kv++)
            {
                uint32_t ky = kv / k, kx = kv % k, cnt = 0u;
                uint32_t hout = (subm != 0u) ? h : (h + 2u * pad - k) / s + 1u;
                uint32_t wout = (subm != 0u) ? w : (w + 2u * pad - k) / s + 1u;

                for (cell = 0u; cell < cells; cell++)
                {
                    int64_t ny, nx;
                    uint32_t tgt;

                    if (inMap[cell] == 0xFFFFFFFFu)
                    {
                        continue;
                    }
                    ny = (int64_t)(cell / w) + (int64_t)pad - (int64_t)ky;
                    nx = (int64_t)(cell % w) + (int64_t)pad - (int64_t)kx;
                    if ((ny < 0) || (nx < 0))
                    {
                        continue;
                    }
                    if ((s != 1u) && ((((uint32_t)ny % s) != 0u) || (((uint32_t)nx % s) != 0u)))
                    {
                        continue;
                    }
                    if ((((uint32_t)ny / s) >= hout) || (((uint32_t)nx / s) >= wout))
                    {
                        continue;
                    }
                    tgt = ((uint32_t)ny / s) * wout + ((uint32_t)nx / s);
                    if (subm != 0u)
                    {
                        if (inMap[tgt] == 0xFFFFFFFFu)
                        {
                            continue;
                        }
                        refPair[pc * 2u] = rankIn[cell];
                        refPair[pc * 2u + 1u] = rankIn[tgt];
                    }
                    else
                    {
                        if (outMap[tgt] == 0xFFFFFFFFu)
                        {
                            continue;
                        }
                        refPair[pc * 2u] = rankIn[cell];
                        refPair[pc * 2u + 1u] = outMap[tgt];
                    }
                    pc++;
                    cnt++;
                }
                refNumPerLoc[kv] = cnt;
                refPairOff[kv + 1u] = pc;
            }
            refPairOff[0] = 0u;
        }
        memset(&bp, 0, sizeof(bp));
        bp.h = h;
        bp.w = w;
        bp.k = k;
        bp.s = s;
        bp.pad = pad;
        bp.subm = (u8_t)subm;
        memset(&rule, 0, sizeof(rule));
        rule.outCoords = buildCoords;
        rule.outCap = 64u;
        rule.numPerLoc = numPerLoc;
        rule.pair = pair;
        rule.pairCap = 9u * 64u;
        rule.pairOff = pairOff;
        nnc_init_std(&ctx);
        CHECK(nnc_sparse_build(&ctx, (num != 0u) ? coords : NULL, num, &bp, &rule) == TRUE);
        CHECK(rule.numOut == refNumOut);
        if ((rule.numOut == refNumOut) && (refNumOut != 0u))
        {
            CHECK(memcmp(buildCoords, refCoords, sizeof(uint16_t) * 2u * refNumOut) == 0);
        }
        for (kv = 0u; kv < 9u; kv++)
        {
            CHECK(numPerLoc[kv] == refNumPerLoc[kv]);
        }
        CHECK(pairOff[0] == 0u);
        for (kv = 0u; kv < 9u; kv++)
        {
            CHECK(pairOff[kv + 1u] == refPairOff[kv + 1u]);
        }
        if ((num != 0u) && (refPairOff[9] != 0u))
        {
            CHECK(memcmp(pair, refPair, sizeof(uint32_t) * 2u * refPairOff[9]) == 0);
        }
        // strided: build 输出格并集与整型稀疏核 outCoords/numOut 逐位一致
        if ((subm == 0u) && (num != 0u))
        {
            Nnc_QConvParam_t p;
            int8_t wgt[1];
            int32_t bias[1] = {0};
            int32_t mult[1] = {1};
            uint32_t shift[1] = {0u};
            uint8_t inbuf[16 * 2] = {0};
            uint8_t outbuf[64 * 2];
            uint16_t qcoords[64];
            uint32_t qnum = 0u;

            memset(wgt, 1, sizeof(wgt));
            memset(&p, 0, sizeof(p));
            p.cin = 1u;
            p.cout = 1u;
            p.h = h;
            p.w = w;
            p.k = k;
            p.stride = s;
            p.pad = pad;
            p.dtype = NNC_QDTYPE_U8;
            p.weight = wgt;
            p.bias = bias;
            p.multiplier = mult;
            p.shift = shift;
            nnc_init_std(&ctx);
            CHECK(nnc_qsparse_conv_run(&ctx, &p, inbuf, coords, num, outbuf, qcoords, 64u,
                                       &qnum, 0u) == 1);
            CHECK(qnum == rule.numOut);
            if (qnum == rule.numOut)
            {
                CHECK(memcmp(qcoords, buildCoords, sizeof(uint16_t) * 2u * qnum) == 0);
            }
        }
        // 拒绝: 重复坐标 / 越界坐标 / coords NULL
        if (num >= 2u)
        {
            coords[2] = coords[0];
            coords[3] = coords[1];
            nnc_init_std(&ctx);
            CHECK(nnc_sparse_build(&ctx, coords, num, &bp, &rule) == FALSE);
            coords[2] = (uint16_t)w;
            coords[3] = 0u;
            nnc_init_std(&ctx);
            CHECK(nnc_sparse_build(&ctx, coords, num, &bp, &rule) == FALSE);
            CHECK(nnc_sparse_build(&ctx, NULL, num, &bp, &rule) == FALSE);
        }
        (void)nout;
        (void)sub;
    }
}

// ---------------------------- SPARSE_TO_DENSE / FROM_DENSE (量化档) ----------------------------
static void qkSparseDenseConvertCase(void)
{
    static const uint32_t dts[4] = {NNC_QDTYPE_U8, NNC_QDTYPE_S8, NNC_QDTYPE_U16, NNC_QDTYPE_S16};
    uint32_t di;

    for (di = 0u; di < 4u; di++)
    {
        uint32_t dt = dts[di];
        uint32_t elem = qsRefElem(dt);
        int32_t lo = qsRefMin(dt), hi = qsRefMax(dt);
        uint32_t C = 3u, H = 5u, W = 6u, num = 9u, num2 = 5u;
        uint32_t plane = H * W;
        uint32_t i, c;
        QsCase_t cs;
        uint16_t coords2[5 * 2];
        int32_t zp = (lo + hi) / 4;
        uint8_t* sparseIn = (uint8_t*)malloc((size_t)num * C * elem);
        uint8_t* denseRef = (uint8_t*)malloc((size_t)C * plane * elem);
        uint8_t* denseGot = (uint8_t*)malloc((size_t)C * plane * elem);
        uint8_t* sparseGot = (uint8_t*)malloc((size_t)num2 * C * elem);
        uint8_t* sparseRef = (uint8_t*)malloc((size_t)num2 * C * elem);
        Nnc_Tensor_t tDense, tSparse;
        static Nnc_Ctx_t ctx;

        CHECK((sparseIn != NULL) && (denseRef != NULL) && (denseGot != NULL) &&
              (sparseGot != NULL) && (sparseRef != NULL));
        if (!sparseIn || !denseRef || !denseGot || !sparseGot || !sparseRef)
        {
            free(sparseIn); free(denseRef); free(denseGot); free(sparseGot); free(sparseRef);
            continue;
        }
        memset(&cs, 0, sizeof(cs));
        cs.h = H;
        cs.w = W;
        cs.num = num;
        qsMakeCoords(&cs, num, 1u);
        for (i = 0u; i < (size_t)num * C; i++)
        {
            int32_t v = (int32_t)(qsRnd() % (uint32_t)(hi - lo + 1)) + lo;

            qsStore(sparseIn + (size_t)i * elem, dt, v);
        }
        // 独立参考: 稠密全画布填 zp, 再按坐标写行; 空格保持 zp
        for (i = 0u; i < (size_t)C * plane; i++)
        {
            qsStore(denseRef + (size_t)i * elem, dt, zp);
        }
        for (i = 0u; i < num; i++)
        {
            uint32_t x = cs.coords[i * 2u], y = cs.coords[i * 2u + 1u];

            for (c = 0u; c < C; c++)
            {
                memcpy(denseRef + ((size_t)c * plane + (size_t)y * W + x) * elem,
                       sparseIn + ((size_t)i * C + c) * elem, elem);
            }
        }
        memset(&tDense, 0, sizeof(tDense));
        tDense.data = (f32_t*)denseGot;
        tDense.c = C;
        tDense.h = H;
        tDense.w = W;
        tDense.cap = C * plane;
        tDense.dtype = nnc_qtype_tensor(dt);
        tDense.scale = 0.25f;
        tDense.zeroPoint = zp;
        memset(denseGot, 0xCC, (size_t)C * plane * elem);
        nnc_init_std(&ctx);
        CHECK(nnc_sparse_to_dense_quant(&ctx, sparseIn, cs.coords, num, &tDense) == TRUE);
        CHECK(memcmp(denseGot, denseRef, (size_t)C * plane * elem) == 0);
        // 空格反量化必为 0: 取一个非活跃格抽验
        {
            uint32_t cell = 0u, found = 0u;

            for (cell = 0u; (cell < plane) && (found == 0u); cell++)
            {
                uint32_t x = cell % W, y = cell / W, r;

                for (r = 0u; r < num; r++)
                {
                    if ((cs.coords[r * 2u] == x) && (cs.coords[r * 2u + 1u] == y))
                    {
                        break;
                    }
                }
                if (r == num)
                {
                    float dq = 1.f;
                    uint32_t cc;

                    CHECK(nnc_dequantize_q(denseGot + (size_t)cell * elem, 0.25f, zp, dt, &dq) ==
                          1);
                    CHECK(dq == 0.f);
                    for (cc = 1u; cc < C; cc++)
                    {
                        float dq2 = 1.f;

                        CHECK(nnc_dequantize_q(denseGot + ((size_t)cc * plane + cell) * elem,
                                               0.25f, zp, dt, &dq2) == 1);
                        CHECK(dq2 == 0.f);
                    }
                    found = 1u;
                }
            }
            CHECK(found == 1u);
        }
        // dense → sparse: 按新坐标表收行, 与参考一致; 与 to_dense 坐标往返一致
        {
            QsCase_t cs2;
            uint32_t n2 = 0u;

            memset(&cs2, 0, sizeof(cs2));
            cs2.h = H;
            cs2.w = W;
            cs2.num = num2;
            qsMakeCoords(&cs2, num2, 0u);
            for (i = 0u; i < num2 && n2 < num2; i++)
            {
                // 只取已有活跃坐标, 使 from_dense(to_dense(sparse)) 语义可核对
                uint32_t pick = i % num;

                coords2[i * 2u] = cs.coords[pick * 2u];
                coords2[i * 2u + 1u] = cs.coords[pick * 2u + 1u];
                n2++;
            }
            memset(&tSparse, 0, sizeof(tSparse));
            tSparse.data = (f32_t*)denseGot;
            tSparse.c = C;
            tSparse.h = H;
            tSparse.w = W;
            tSparse.cap = C * plane;
            tSparse.dtype = nnc_qtype_tensor(dt);
            tSparse.scale = 0.25f;
            tSparse.zeroPoint = zp;
            for (i = 0u; i < num2; i++)
            {
                uint32_t x = coords2[i * 2u], y = coords2[i * 2u + 1u];

                for (c = 0u; c < C; c++)
                {
                    memcpy(sparseRef + ((size_t)i * C + c) * elem,
                           denseRef + ((size_t)c * plane + (size_t)y * W + x) * elem, elem);
                }
            }
            memset(sparseGot, 0xCC, (size_t)num2 * C * elem);
            nnc_init_std(&ctx);
            CHECK(nnc_sparse_from_dense_quant(&ctx, &tSparse, coords2, num2, sparseGot) == TRUE);
            CHECK(memcmp(sparseGot, sparseRef, (size_t)num2 * C * elem) == 0);
        }
        // 拒绝路径: f32 张量 / 非法 zp / 越界坐标 / 零维 / 空指针
        {
            Nnc_Tensor_t bad = tDense;
            uint16_t oob[2] = {(uint16_t)W, 0u};

            bad.dtype = NNC_DTYPE_F32;
            nnc_init_std(&ctx);
            CHECK(nnc_sparse_to_dense_quant(&ctx, sparseIn, cs.coords, num, &bad) == FALSE);
            bad = tDense;
            bad.zeroPoint = hi + 1;
            CHECK(nnc_sparse_to_dense_quant(&ctx, sparseIn, cs.coords, num, &bad) == FALSE);
            bad = tDense;
            bad.dtype = NNC_DTYPE_F32;
            CHECK(nnc_sparse_from_dense_quant(&ctx, &bad, cs.coords, num, sparseGot) == FALSE);
            CHECK(nnc_sparse_to_dense_quant(&ctx, sparseIn, oob, 1u, &tDense) == FALSE);
            CHECK(nnc_sparse_from_dense_quant(&ctx, &tDense, oob, 1u, sparseGot) == FALSE);
            CHECK(nnc_sparse_to_dense_quant(&ctx, NULL, cs.coords, num, &tDense) == FALSE);
        }
        free(sparseIn);
        free(denseRef);
        free(denseGot);
        free(sparseGot);
        free(sparseRef);
    }
}

int main(void)
{
    static const struct
    {
        uint32_t cin, cout, h, w, k, s, pad, tr, zp, outZp, relu;
    } cases[] = {
        {3u, 7u, 4u, 5u, 3u, 1u, 1u, 0u, 0u, 129u, 0u},
        {3u, 7u, 4u, 5u, 3u, 1u, 1u, 0u, 128u, 51u, 1u},
        {3u, 7u, 4u, 5u, 3u, 1u, 1u, 0u, 255u, 128u, 0u},
        {17u, 5u, 3u, 4u, 1u, 1u, 0u, 0u, 128u, 128u, 1u},
        {3u, 7u, 5u, 7u, 3u, 2u, 1u, 0u, 0u, 129u, 1u},
        {1u, 1u, 3u, 3u, 3u, 1u, 0u, 0u, 128u, 128u, 0u},
        {3u, 7u, 4u, 5u, 2u, 2u, 0u, 1u, 0u, 129u, 0u},
        {3u, 7u, 4u, 5u, 2u, 2u, 0u, 1u, 255u, 51u, 1u},
        {2u, 3u, 3u, 3u, 4u, 4u, 0u, 1u, 128u, 128u, 1u},
    };
    uint32_t i;

    for (i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++)
    {
        QkCase_t c;

        qkInit(&c, cases[i].cin, cases[i].cout, cases[i].h, cases[i].w, cases[i].k, cases[i].s,
               cases[i].pad, cases[i].tr, cases[i].zp, cases[i].outZp, cases[i].relu);
        CHECK(qkRunCase(&c) == 1);
        qkFree(&c);
    }
    // INT32 保守界超限: bias 近上界, K=9, |q-zp| 最大 128 → 宽整数界必须拒绝
    {
        QkCase_t c;

        qkInit(&c, 1u, 1u, 3u, 3u, 3u, 1u, 0u, 0u, 128u, 128u, 0u);
        c.bias[0] = INT32_MAX;
        CHECK(nnc_qconv_run((const Nnc_QConvParam_t*)NULL, c.x, c.x, NULL, 0u, 1u, 1u, 1u, 0u,
                            1u) == 0);
        {
            Nnc_QConvParam_t p;
            uint8_t tile[4096];

            memset(&p, 0, sizeof(p));
            p.cin = c.cin;
            p.cout = c.cout;
            p.h = c.h;
            p.w = c.w;
            p.k = c.k;
            p.stride = c.s;
            p.pad = c.pad;
            p.transposed = c.transposed;
            p.zeroPoint = (int32_t)c.zp;
            p.outZeroPoint = (int32_t)c.outZp;
            p.relu = c.relu;
            p.weight = c.wgt;
            p.bias = c.bias;
            p.multiplier = c.mult;
            p.shift = c.shift;
            CHECK(nnc_qconv_run(&p, c.x, c.x, tile, sizeof(tile), 1u, 1u, 9u, 0u, 1u) == 0);
        }
        qkFree(&c);
    }
    qkScatterQuantCase();
    qkConcatInPlaceCase();
    qkDtypeMathCase();
    qkWideConvCase();
    qkSparseBuildCase();
    qkSparseDenseConvertCase();
    qkSparseQuantCase();
    printf("quant_kernel total=%d failed=%d\n", gTotal, gFailed);
    return gFailed ? 1 : 0;
}
