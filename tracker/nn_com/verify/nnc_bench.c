#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "nnc.h"

// nnc_bench: x86 相对性能基准, x86 数据对 A53 无可迁移性, 只作相对参考

/*____________________ data _________________________*/
static Nnc_Ctx_t gCtx;

/*____________________ function _____________________*/
static f32_t* bench_alloc(size_t n)
{
    void* p = NULL;

    if (n == 0u)
    {
        return NULL;
    }
    if (posix_memalign(&p, 64u, sizeof(f32_t) * n) != 0)
    {
        return NULL;
    }
    memset(p, 0, sizeof(f32_t) * n);
    return (f32_t*)p;
}

static void bench_fill(f32_t* p, size_t n, f32_t v)
{
    size_t i;

    for (i = 0u; i < n; i++)
    {
        p[i] = v;
    }
}

static void bench_line(const char* name, double macs, double bytes, double ns)
{
    double sec = ns * 1e-9;
    double gflops = (sec > 0.0) ? ((2.0 * macs) / sec / 1e9) : 0.0;
    double ai = (bytes > 0.0) ? (macs / bytes) : 0.0;

    printf("%-22s MAC %-12.4g 字节 %-12.4g 强度 %-8.2f 时间 %-10.4f ms  GFLOPS %-8.3f\n",
           name, macs, bytes, ai, sec * 1e3, gflops);
}

/*____________________ interface ______________________*/
int main(int argc, char** argv)
{
    const u32_t reps = 3u;
    u64_t t0;
    u64_t t1;
    u32_t r;

    (void)argc;
    (void)argv;
    nnc_init_std(&gCtx);
    printf("# nn_com bench: x86 相对参考, 对 A53 无可迁移性\n");

    // gemm
    {
        u32_t mm = 64u;
        u32_t nn = 200u;
        u32_t kk = 576u;
        f32_t* a = bench_alloc((size_t)mm * kk);
        f32_t* b = bench_alloc((size_t)kk * nn);
        f32_t* y = bench_alloc((size_t)mm * nn);

        if ((a != NULL) && (b != NULL) && (y != NULL))
        {
            bench_fill(a, (size_t)mm * kk, 0.01f);
            bench_fill(b, (size_t)kk * nn, 0.02f);
            t0 = nnc_time_ns();
            for (r = 0u; r < reps; r++)
            {
                nnc_gemm(a, b, y, mm, nn, kk);
            }
            t1 = nnc_time_ns();
            bench_line("gemm 64x200x576", (double)mm * nn * kk,
                       (double)((size_t)mm * kk + (size_t)kk * nn + (size_t)mm * nn) * 4.0,
                       (double)(t1 - t0) / (double)reps);
        }
        free(a);
        free(b);
        free(y);
    }

    // conv2d 3x3 s2 32->64
    {
        Nnc_Tensor_t in;
        Nnc_Tensor_t out;
        Nnc_ConvParam_t p;
        u32_t cin = 32u;
        u32_t cout = 64u;
        u32_t h = 80u;
        u32_t w = 200u;
        u32_t ho = 40u;
        u32_t wo = 100u;
        f32_t* a = bench_alloc((size_t)cin * h * w);
        f32_t* wt = bench_alloc((size_t)cout * cin * 9u);
        f32_t* bs = bench_alloc(cout);
        f32_t* y = bench_alloc((size_t)cout * ho * wo);

        if ((a != NULL) && (wt != NULL) && (bs != NULL) && (y != NULL))
        {
            bench_fill(a, (size_t)cin * h * w, 0.01f);
            bench_fill(wt, (size_t)cout * cin * 9u, 0.001f);
            in.data = a;
            in.c = cin;
            in.h = h;
            in.w = w;
            out.data = y;
            out.c = cout;
            out.h = ho;
            out.w = wo;
            p.cin = cin;
            p.cout = cout;
            p.k = 3u;
            p.s = 2u;
            p.prepad = 1u;
            p.pad = 0u;
            p.relu = 1u;
            p.w = wt;
            p.b = bs;
            t0 = nnc_time_ns();
            for (r = 0u; r < reps; r++)
            {
                nnc_conv2d(&gCtx.ws, &in, &out, &p);
            }
            t1 = nnc_time_ns();
            bench_line("conv2d 32x80x200 k3s2", (double)cout * ho * wo * 9.0 * cin,
                       (double)((size_t)cout * cin * 9u + (size_t)cin * h * w + (size_t)cout * ho * wo) * 4.0,
                       (double)(t1 - t0) / (double)reps);
        }
        free(a);
        free(wt);
        free(bs);
        free(y);
    }

    // conv2d 3x3 s1 192->64
    {
        Nnc_Tensor_t in;
        Nnc_Tensor_t out;
        Nnc_ConvParam_t p;
        u32_t cin = 192u;
        u32_t cout = 64u;
        u32_t h = 80u;
        u32_t w = 200u;
        f32_t* a = bench_alloc((size_t)cin * h * w);
        f32_t* wt = bench_alloc((size_t)cout * cin * 9u);
        f32_t* bs = bench_alloc(cout);
        f32_t* y = bench_alloc((size_t)cout * h * w);

        if ((a != NULL) && (wt != NULL) && (bs != NULL) && (y != NULL))
        {
            bench_fill(a, (size_t)cin * h * w, 0.01f);
            bench_fill(wt, (size_t)cout * cin * 9u, 0.001f);
            in.data = a;
            in.c = cin;
            in.h = h;
            in.w = w;
            out.data = y;
            out.c = cout;
            out.h = h;
            out.w = w;
            p.cin = cin;
            p.cout = cout;
            p.k = 3u;
            p.s = 1u;
            p.prepad = 0u;
            p.pad = 1u;
            p.relu = 1u;
            p.w = wt;
            p.b = bs;
            t0 = nnc_time_ns();
            for (r = 0u; r < reps; r++)
            {
                nnc_conv2d(&gCtx.ws, &in, &out, &p);
            }
            t1 = nnc_time_ns();
            bench_line("conv2d 192x80x200 k3s1", (double)cout * h * w * 9.0 * cin,
                       (double)((size_t)cout * cin * 9u + (size_t)cin * h * w + (size_t)cout * h * w) * 4.0,
                       (double)(t1 - t0) / (double)reps);
        }
        free(a);
        free(wt);
        free(bs);
        free(y);
    }

    // convtranspose2d 2x2 64->64
    {
        Nnc_Tensor_t in;
        Nnc_Tensor_t out;
        Nnc_ConvParam_t p;
        u32_t cin = 64u;
        u32_t cout = 64u;
        u32_t h = 40u;
        u32_t w = 100u;
        f32_t* a = bench_alloc((size_t)cin * h * w);
        f32_t* wt = bench_alloc((size_t)cin * cout * 4u);
        f32_t* bs = bench_alloc(cout);
        f32_t* y = bench_alloc((size_t)cout * h * 2u * w * 2u);

        if ((a != NULL) && (wt != NULL) && (bs != NULL) && (y != NULL))
        {
            bench_fill(a, (size_t)cin * h * w, 0.01f);
            bench_fill(wt, (size_t)cin * cout * 4u, 0.001f);
            in.data = a;
            in.c = cin;
            in.h = h;
            in.w = w;
            out.data = y;
            out.c = cout;
            out.h = h * 2u;
            out.w = w * 2u;
            p.cin = cin;
            p.cout = cout;
            p.k = 2u;
            p.s = 2u;
            p.prepad = 0u;
            p.pad = 0u;
            p.relu = 1u;
            p.w = wt;
            p.b = bs;
            t0 = nnc_time_ns();
            for (r = 0u; r < reps; r++)
            {
                nnc_convtranspose2d(&gCtx.ws, &in, &out, &p);
            }
            t1 = nnc_time_ns();
            bench_line("convT 64x40x100 k2s2", (double)cin * cout * 4u * h * w,
                       (double)((size_t)cin * cout * 4u + (size_t)cin * h * w + (size_t)cout * h * 2u * w * 2u) * 4.0,
                       (double)(t1 - t0) / (double)reps);
        }
        free(a);
        free(wt);
        free(bs);
        free(y);
    }

    // attention M=512 D=32 F=32
    {
        u32_t d = NNC_ATTN_D;
        u32_t f = NNC_ATTN_F;
        u32_t mm = 512u;
        f32_t* feat = bench_alloc((size_t)mm * d);
        f32_t* wqkv = bench_alloc(3u * d * d);
        f32_t* bqkv = bench_alloc(3u * d);
        f32_t* wout = bench_alloc(d * d);
        f32_t* bout = bench_alloc(d);
        f32_t* ln1 = bench_alloc(2u * d);
        f32_t* w1 = bench_alloc((size_t)f * d);
        f32_t* b1 = bench_alloc(f);
        f32_t* w2 = bench_alloc((size_t)d * f);
        f32_t* b2 = bench_alloc(d);
        f32_t* ln2 = bench_alloc(2u * d);
        Nnc_AttnParam_t p;
        u32_t i;

        if ((feat != NULL) && (wqkv != NULL) && (bqkv != NULL) && (wout != NULL) && (bout != NULL) &&
            (ln1 != NULL) && (w1 != NULL) && (b1 != NULL) && (w2 != NULL) && (b2 != NULL) && (ln2 != NULL))
        {
            bench_fill(feat, (size_t)mm * d, 0.01f);
            bench_fill(wqkv, 3u * d * d, 0.01f);
            bench_fill(w1, (size_t)f * d, 0.01f);
            bench_fill(w2, (size_t)d * f, 0.01f);
            for (i = 0u; i < (2u * d); i++)
            {
                ln1[i] = 1.f;
                ln2[i] = 1.f;
            }
            p.d = d;
            p.f = f;
            p.lnEps = NNC_ATTN_LN_EPS;
            p.wqkv = wqkv;
            p.bqkv = bqkv;
            p.wout = wout;
            p.bout = bout;
            p.ln1W = ln1;
            p.ln1B = ln1 + d;
            p.wff1 = w1;
            p.bff1 = b1;
            p.wff2 = w2;
            p.bff2 = b2;
            p.ln2W = ln2;
            p.ln2B = ln2 + d;
            t0 = nnc_time_ns();
            for (r = 0u; r < reps; r++)
            {
                nnc_attention(&gCtx.ws, feat, mm, &p);
            }
            t1 = nnc_time_ns();
            bench_line("attention M512 D32", (double)mm * ((2.0 * mm * d) + (4.0 * d * d) + (2.0 * d * f)),
                       (double)((size_t)mm * d * 4u) * 4.0,
                       (double)(t1 - t0) / (double)reps);
        }
        free(feat);
        free(wqkv);
        free(bqkv);
        free(wout);
        free(bout);
        free(ln1);
        free(w1);
        free(b1);
        free(w2);
        free(b2);
        free(ln2);
    }

    return 0;
}
