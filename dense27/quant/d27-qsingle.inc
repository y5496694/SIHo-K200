#pragma once
// Single-row F32 Q4 activation quantization. As in common_quant_gemv,
// three synchronous CL stages produce a main row, a residual row and
// 1024 trailing zero bytes. Each worker processes integral K32 groups.
#ifndef D27_TEST
#include "common-q4/source/adapt-gemm/previous/previous/frozen/frozen/frozen/previous/cl-common.h"
#include "xpu/kernel/math.h"
#define SINGLE_TID (cluster_id()*core_num()+core_id())
#define SINGLE_GRID (cluster_num()==4 && core_num()==16)
#else
using std::min;using std::max;
#define SINGLE_TID worker
#define SINGLE_GRID true
#endif
#define SINGLE_LM __local__ __attribute__((aligned(64)))
#define SINGLE_INLINE static __device__ inline __attribute__((always_inline))

struct SingleSlice{int offset,count;};
SINGLE_INLINE bool single_ok(int k){
    return SINGLE_GRID && (k==5120 || k==6144 || k==8704 || k==10240);
}
SINGLE_INLINE SingleSlice single_slice(int tid,int k){
    const int first=tid*(k/32)/64,last=(tid+1)*(k/32)/64;
    return {first*32,(last-first)*32};
}
SINGLE_INLINE unsigned single_peak(const float *x,int n){
    int a=0,b=0,c=0,d=0;
    for(int j=0;j<n;j+=4){
        a=max(a,int(bits(x[j  ])&0x7fffffffu));
        b=max(b,int(bits(x[j+1])&0x7fffffffu));
        c=max(c,int(bits(x[j+2])&0x7fffffffu));
        d=max(d,int(bits(x[j+3])&0x7fffffffu));
    }
    return unsigned(max(max(a,b),max(c,d)));
}
SINGLE_INLINE float single_maximum(const unsigned *peaks){
    int a=0,b=0,c=0,d=0;
    for(int i=0;i<64;i+=4){
        a=max(a,int(peaks[i]));b=max(b,int(peaks[i+1]));
        c=max(c,int(peaks[i+2]));d=max(d,int(peaks[i+3]));
    }
    const unsigned value=unsigned(max(max(a,b),max(c,d)));
    return value?from_bits(value):1.f;
}
SINGLE_INLINE int single_round(float v){
    const float bias=from_bits((bits(v)&0x80000000u)|0x3f000000u);
    return max(-127,min(127,int(v+bias)));
}
template<bool store>
SINGLE_INLINE void single_pack(unsigned *words,float *scaled,int n){
    // K32 -> 32 signed codes and 32 zero bytes in each 64-byte record.
    for(int base=0;base<n;base+=32){
        unsigned *dst=words+base/2;
        for(int j=0;j<32;j+=4){
            float *p=scaled+base+j;
            const int a=single_round(p[0]),b=single_round(p[1]);
            const int c=single_round(p[2]),d=single_round(p[3]);
            dst[j/4]=(unsigned(a)&255u)|((unsigned(b)&255u)<<8)
                          |((unsigned(c)&255u)<<16)|(unsigned(d)<<24);
            dst[8+j/4]=0;
            if(store){p[0]=float(a);p[1]=float(b);p[2]=float(c);p[3]=float(d);}
        }
    }
}

#if defined(D27_TEST) || defined(D27_SINGLE_PEAK)
extern "C" __global__ void d27_single_peak(unsigned *peaks,const float *input,int k,int dtype){
    if(dtype || !single_ok(k))return;
    const int tid=SINGLE_TID;
    const auto s=single_slice(tid,k);
    SINGLE_LM float values[160];
    SINGLE_LM unsigned word[16];
    GM2LM(input+s.offset,values,s.count*4);
    word[0]=single_peak(values,s.count);
    LM2GM(word,peaks+tid,4);
}
#endif
#if defined(D27_TEST) || defined(D27_SINGLE_MAIN)
extern "C" __global__ void d27_single_main(int8_t *quant,float *residual,unsigned *res_peaks,
                                           const float *input,const unsigned *peaks,int k,int dtype){
    if(dtype || !single_ok(k))return;
    const int tid=SINGLE_TID;
    const auto s=single_slice(tid,k);
    SINGLE_LM float values[160],scaled[160];
    SINGLE_LM unsigned maxima[64],words[80];
    GM2LM(peaks,maxima,256);
    const float mx=single_maximum(maxima),inv=127.f/mx,step=mx/127.f;
    GM2LM(input+s.offset,values,s.count*4);
    for(int j=0;j<s.count;j+=8)_x256_svmul_ls(inv,values+j,scaled+j);
    single_pack<true>(words,scaled,s.count);
    for(int j=0;j<s.count;j+=8){
        _x256_svmul_ls(step,scaled+j,scaled+j);
        _x256_vvsub_ls(values+j,scaled+j,values+j);
    }
    maxima[0]=single_peak(values,s.count);
    LM2GM(maxima,res_peaks+tid,4);
    LM2GM(values,residual+s.offset,s.count*4);
    LM2GM(words,quant+2*s.offset,s.count*2);
}
#endif
#if defined(D27_TEST) || defined(D27_SINGLE_RESIDUAL)
extern "C" __global__ void d27_single_residual(int8_t *quant,float *params,const float *residual,
                                               const unsigned *peaks0,const unsigned *peaks1,int k){
    if(!single_ok(k))return;
    const int tid=SINGLE_TID;
    const auto s=single_slice(tid,k);
    SINGLE_LM float values[160],scaled[160],scales[16];
    SINGLE_LM unsigned maxima[64],words[80];
    if(tid<16){
        for(int i=0;i<16;++i)words[i]=0;
        LM2GM(words,quant+4*k+tid*64,64);
    }
    GM2LM(peaks1,maxima,256);
    const float mx1=single_maximum(maxima),inv=127.f/mx1;
    if(!tid){
        GM2LM(peaks0,maxima,256);
        const float mx0=single_maximum(maxima);
        scales[0]=mx0/127.f;scales[1]=mx1/127.f;
        scales[2]=mx0;scales[3]=mx1;
        for(int i=4;i<16;++i)scales[i]=0;
        LM2GM(scales,params,64);
    }
    GM2LM(residual+s.offset,values,s.count*4);
    for(int j=0;j<s.count;j+=8)_x256_svmul_ls(inv,values+j,scaled+j);
    single_pack<false>(words,scaled,s.count);
    LM2GM(words,quant+2*k+2*s.offset,s.count*2);
}
#endif
#undef SINGLE_INLINE
#undef SINGLE_LM
#undef SINGLE_GRID
#undef SINGLE_TID
