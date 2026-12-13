#include "nnc_quant.h"
#include "nnc_ops.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    p.zeroPoint = (int32_t)c->zp;
    p.outZeroPoint = (int32_t)c->outZp;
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
    printf("quant_kernel total=%d failed=%d\n", gTotal, gFailed);
    return gFailed ? 1 : 0;
}
