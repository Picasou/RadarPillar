#include "nnc_quant.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>

#define CHECK(x) do { ++total; if (!(x)) { ++failed; printf("FAIL line %d: %s\n", __LINE__, #x); } } while (0)
int main(void)
{
    int total = 0, failed = 0;
    int64_t v;
    uint8_t q;
    float dq;
    int i;
    const int vals[] = {-5, -3, -1, 1, 3, 5};
    const int exp[] = {-2, -2, 0, 0, 2, 2};
    for (i = 0; i < 6; ++i) {
        CHECK(nnc_rne_pow2(vals[i], 1, &v) && v == exp[i]);
        CHECK(nnc_requantize_s32(vals[i], 1, 1, 128, 0, &q) && q == exp[i] + 128);
    }
    CHECK(nnc_rne_pow2(INT64_MIN, 62, &v) && v == -2);
    CHECK(!nnc_rne_pow2(1, 63, &v));
    CHECK(nnc_quantize_f32(-2.5f, 1.f, 128, &q) && q == 126);
    CHECK(nnc_quantize_f32(0.f, 1.f, 255, &q) && q == 255);
    CHECK(nnc_quantize_f32(1000.f, 1.f, 128, &q) && q == 255);
    CHECK(nnc_quantize_f32(-1000.f, 1.f, 128, &q) && q == 0);
    CHECK(!nnc_quantize_f32(NAN, 1.f, 128, &q));
    CHECK(!nnc_quantize_f32(0.f, 0.f, 128, &q));
    CHECK(!nnc_quantize_f32(0.f, 1.f, 256, &q));
    CHECK(nnc_dequantize_u8(0, .25f, 128, &dq) && dq == -32.f);
    CHECK(nnc_requantize_s32(INT32_MIN, INT32_MAX, 62, 128, 0, &q) && q == 127);
    CHECK(nnc_requantize_s32(-100, 1, 0, 128, 1, &q) && q == 128);
    CHECK(!nnc_requantize_s32(0, 0, 0, 128, 0, &q));
    printf("quant_math total=%d failed=%d\n", total, failed);
    return failed ? 1 : 0;
}
