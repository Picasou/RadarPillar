#include "nnc_quant.h"
#include <limits.h>
#include <string.h>

size_t nnc_qworkspace_bytes(uint32_t positions, uint32_t channels, uint32_t reduction)
{
    uint64_t bytes;
    if (!positions || !channels || !reduction || positions > 256u || channels > 64u || reduction > 256u) return 0;
    bytes = ((uint64_t)positions*reduction + (uint64_t)channels*reduction)*sizeof(int16_t);
    bytes = (bytes+3u)&~(uint64_t)3u;
    bytes += (uint64_t)positions*channels*sizeof(int32_t);
    return bytes <= SIZE_MAX ? (size_t)bytes : 0;
}

// 宽档标量通路 (s8/u16/s16): 与 u8 通路同一定点数学 (去 zp 乘加 + RNE + 饱和);
// 输入读取按 dtype 宽度/符号, 累加与乘加用 int64 占位, 入口保守界保证最终落在 int32 (同 u8 契约)
static int64_t qconv_wide_load(const void* input, size_t off, uint32_t dtype)
{
    if (dtype == NNC_QDTYPE_S16)
    {
        return (int64_t)((const int16_t*)input)[off];
    }
    if (dtype == NNC_QDTYPE_U16)
    {
        return (int64_t)((const uint16_t*)input)[off];
    }
    if (dtype == NNC_QDTYPE_S8)
    {
        return (int64_t)((const int8_t*)input)[off];
    }
    return (int64_t)((const uint8_t*)input)[off];
}

static int qconv_run_wide(const Nnc_QConvParam_t* p, uint32_t oh, uint32_t ow, uint32_t fullK,
                          const void* input, void* output)
{
    uint32_t dtype = p->dtype;
    uint32_t elem = nnc_qdtype_bytes(dtype);
    uint32_t total, tap, tapNum, oc, pos, kk, plane, iters;
    int32_t inMin = nnc_qdtype_min(dtype);
    int32_t inMax = nnc_qdtype_max(dtype);
    int32_t maxX;
    uint64_t need = (uint64_t)oh * ow;

    if (need > UINT32_MAX)
    {
        return 0;
    }
    total = (uint32_t)need;
    plane = p->h * p->w;
    iters = p->transposed ? plane : total;
    // 有效输入范围由 dtype 决定; signedInput 仅可在有符号档置位
    if ((p->signedInput != 0u) && !nnc_qdtype_signed(dtype))
    {
        return 0;
    }
    maxX = ((inMax - p->zeroPoint) > (p->zeroPoint - inMin)) ? (inMax - p->zeroPoint)
                                                            : (p->zeroPoint - inMin);
    for (oc = 0u; oc < p->cout; oc++)
    {
        uint64_t absBias = p->bias[oc] < 0 ? (uint64_t)(-(int64_t)p->bias[oc]) : (uint64_t)p->bias[oc];

        if (absBias + (uint64_t)fullK * (uint64_t)maxX * 128ull > (uint64_t)INT32_MAX ||
            p->multiplier[oc] < 1 || p->shift[oc] > 62u)
        {
            return 0;
        }
    }
    tapNum = p->transposed ? (p->k * p->k) : 1u;
    for (tap = 0u; tap < tapNum; tap++)
    {
        for (oc = 0u; oc < p->cout; oc++)
        {
            for (pos = 0u; pos < iters; pos++)
            {
                int64_t acc = p->bias[oc];
                uint32_t outPos = pos;

                if (p->transposed)
                {
                    // 同旧 u8 通路: pos 为输入平面 (h*w) 位置, tap 选核偏移, 映射到输出平面
                    uint32_t iw = p->w;
                    uint32_t iy = pos / iw;
                    uint32_t ix = pos % iw;

                    for (kk = 0u; kk < fullK; kk++)
                    {
                        size_t off = (size_t)kk * p->h * p->w + pos;
                        int32_t q = (int32_t)qconv_wide_load(input, off, dtype);
                        int32_t wv = p->weight[((size_t)kk * p->cout + oc) * p->k * p->k + tap];

                        acc += (int64_t)(q - p->zeroPoint) * wv;
                    }
                    outPos = (iy * p->k + tap / p->k) * ow + (ix * p->k + tap % p->k);
                }
                else
                {
                    uint32_t oy = pos / ow;
                    uint32_t ox = pos % ow;

                    for (kk = 0u; kk < fullK; kk++)
                    {
                        uint32_t ci = kk / (p->k * p->k);
                        uint32_t ky = (kk / p->k) % p->k;
                        uint32_t kx = kk % p->k;
                        int64_t iy = (int64_t)oy * p->stride + (int64_t)ky - (int64_t)p->pad;
                        int64_t ix = (int64_t)ox * p->stride + (int64_t)kx - (int64_t)p->pad;

                        if ((iy >= 0) && (iy < (int64_t)p->h) && (ix >= 0) && (ix < (int64_t)p->w))
                        {
                            size_t off = ((size_t)ci * p->h + (size_t)iy) * p->w + (size_t)ix;
                            int32_t q = (int32_t)qconv_wide_load(input, off, dtype);
                            int32_t wv = p->weight[(size_t)oc * fullK + kk];

                            acc += (int64_t)(q - p->zeroPoint) * wv;
                        }
                    }
                }
                if ((acc < (int64_t)INT32_MIN) || (acc > (int64_t)INT32_MAX) ||
                    !nnc_requantize_q((int32_t)acc, p->multiplier[oc], p->shift[oc],
                                      p->outZeroPoint, (uint8_t)p->relu, dtype,
                                      (void*)((uint8_t*)output +
                                              ((size_t)oc * total + outPos) * elem)))
                {
                    return 0;
                }
            }
        }
    }
    return 1;
}

int nnc_qconv_run(const Nnc_QConvParam_t* p, const void* input, uint8_t* output,
                  void* workspace, size_t capacity, uint32_t positions,
                  uint32_t channels, uint32_t reduction, uint32_t core, uint32_t cores)
{
    uint32_t oh, ow, total, fullK, block, oc0, k0, oc, pos, rk;
    uint64_t need, tasks;
    size_t required = nnc_qworkspace_bytes(positions,channels,reduction);
    int16_t *a, *b;
    int32_t* acc;
    int32_t minQ, maxQ;
    uint32_t dtype;
    if (!p || !input || !output || !workspace || !required || capacity < required ||
        ((uintptr_t)workspace & 3u) || !cores || cores > 4u || core >= cores ||
        !p->weight || !p->bias || !p->multiplier || !p->shift || !p->cin || !p->cout ||
        !p->h || !p->w || !p->k || p->k > 4u || !p->stride || p->stride > 4u ||
        p->pad > 3u || p->cin > 192u || p->cout > 128u || p->signedInput > 1u ||
        !nnc_qdtype_valid(p->dtype) || p->transposed > 1u) return 0;
    dtype = p->dtype;
    if (dtype == NNC_QDTYPE_U8) {
        minQ = p->signedInput ? -128 : 0;
        maxQ = p->signedInput ? 127 : 255;
        if (p->outZeroPoint < 0 || p->outZeroPoint > 255) return 0;
    } else {
        minQ = nnc_qdtype_min(dtype);
        maxQ = nnc_qdtype_max(dtype);
        if (p->outZeroPoint < minQ || p->outZeroPoint > maxQ) return 0;
    }
    if (p->zeroPoint < minQ || p->zeroPoint > maxQ) return 0;
    if (p->transposed) {
        if (p->stride != p->k || p->pad) return 0;
        oh = p->h*p->k; ow=p->w*p->k; fullK=p->cin;
    } else {
        if ((uint64_t)p->h+2u*p->pad < p->k || (uint64_t)p->w+2u*p->pad < p->k) return 0;
        oh=(p->h+2u*p->pad-p->k)/p->stride+1u;
        ow=(p->w+2u*p->pad-p->k)/p->stride+1u;
        fullK=p->cin*p->k*p->k;
    }
    need=(uint64_t)oh*ow;
    if (need > UINT32_MAX || need*p->cout > SIZE_MAX) return 0;
    total=(uint32_t)need;
    if (dtype != NNC_QDTYPE_U8) return qconv_run_wide(p, oh, ow, fullK, input, output);
    for (oc=0;oc<p->cout;++oc) {
        uint64_t absBias=p->bias[oc]<0 ? (uint64_t)(-(int64_t)p->bias[oc]) : (uint64_t)p->bias[oc];
        uint32_t maxX=(uint32_t)((maxQ-p->zeroPoint) > (p->zeroPoint-minQ) ? maxQ-p->zeroPoint : p->zeroPoint-minQ);
        if (absBias+(uint64_t)fullK*maxX*128u > INT32_MAX || p->multiplier[oc]<1 || p->shift[oc]>62u) return 0;
    }
    a=(int16_t*)workspace;
    b=a+channels*reduction;
    acc=(int32_t*)(((uintptr_t)(b+positions*reduction)+3u)&~(uintptr_t)3u);
    tasks=((uint64_t)total+positions-1u)/positions;
    if (p->transposed) tasks=((uint64_t)p->h*p->w+positions-1u)/positions;
    for (block=core;block<tasks;block+=cores) {
        uint32_t start=block*positions;
        uint32_t planeTotal=p->transposed ? p->h*p->w : total;
        uint32_t np=planeTotal-start < positions ? planeTotal-start : positions;
        uint32_t tap, tapNum=p->transposed ? p->k*p->k : 1u;
        for (tap=0;tap<tapNum;++tap) {
            for (oc0=0;oc0<p->cout;oc0+=channels) {
                uint32_t nc=p->cout-oc0 < channels ? p->cout-oc0 : channels;
                memset(acc,0,(size_t)np*nc*sizeof(*acc));
                for (k0=0;k0<fullK;k0+=reduction) {
                    uint32_t nk=fullK-k0 < reduction ? fullK-k0 : reduction;
                    for (rk=0;rk<nk;++rk) {
                        uint32_t kk=k0+rk;
                        for (pos=0;pos<np;++pos) {
                            uint32_t idx=start+pos;
                            int32_t q=p->zeroPoint;
                            if (p->transposed) {
                                size_t offset=(size_t)kk*p->h*p->w+idx;
                                q=p->signedInput ? ((const int8_t*)input)[offset] : ((const uint8_t*)input)[offset];
                            } else {
                                uint32_t ci=kk/(p->k*p->k), ky=(kk/p->k)%p->k, kx=kk%p->k;
                                int64_t iy=(int64_t)(idx/ow)*p->stride+ky-p->pad;
                                int64_t ix=(int64_t)(idx%ow)*p->stride+kx-p->pad;
                                if (iy>=0 && iy<p->h && ix>=0 && ix<p->w) {
                                    size_t offset=((size_t)ci*p->h+(size_t)iy)*p->w+(size_t)ix;
                                    q=p->signedInput ? ((const int8_t*)input)[offset] : ((const uint8_t*)input)[offset];
                                }
                            }
                            b[rk*np+pos]=(int16_t)(q-p->zeroPoint);
                        }
                        for (oc=0;oc<nc;++oc) {
                            size_t off=p->transposed ? ((size_t)kk*p->cout+oc0+oc)*p->k*p->k+tap : (size_t)(oc0+oc)*fullK+kk;
                            a[oc*nk+rk]=p->weight[off];
                        }
                    }
#if defined(__aarch64__)
                    nnc_gemm_quant_neon(a,b,acc,nc,np,nk);
#else
                    nnc_gemm_quant_ref(a,b,acc,nc,np,nk);
#endif
                }
                for (oc=0;oc<nc;++oc) for (pos=0;pos<np;++pos) {
                    uint32_t idx=start+pos;
                    size_t outPos=idx;
                    int64_t wide=(int64_t)acc[oc*np+pos]+p->bias[oc0+oc];
                    if (p->transposed) outPos=(size_t)((idx/p->w)*p->k+tap/p->k)*ow+(idx%p->w)*p->k+tap%p->k;
                    if (wide<INT32_MIN || wide>INT32_MAX || !nnc_requantize_s32((int32_t)wide,p->multiplier[oc0+oc],p->shift[oc0+oc],p->outZeroPoint,(uint8_t)p->relu,output+(size_t)(oc0+oc)*total+outPos)) return 0;
                }
            }
        }
    }
    return 1;
}
