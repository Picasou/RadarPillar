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
    if (!p || !input || !output || !workspace || !required || capacity < required ||
        ((uintptr_t)workspace & 3u) || !cores || cores > 4u || core >= cores ||
        !p->weight || !p->bias || !p->multiplier || !p->shift || !p->cin || !p->cout ||
        !p->h || !p->w || !p->k || p->k > 4u || !p->stride || p->stride > 4u ||
        p->pad > 3u || p->cin > 192u || p->cout > 128u || p->signedInput > 1u ||
        p->outZeroPoint < 0 || p->outZeroPoint > 255 || p->transposed > 1u) return 0;
    minQ = p->signedInput ? -128 : 0;
    maxQ = p->signedInput ? 127 : 255;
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
