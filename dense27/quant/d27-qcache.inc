#pragma once
// One CL worker per row, identical input, output and scale layouts to
// d27_quant. Retain 2048 values from the end of the peak pass in LM.
// Every DMA is synchronous and at most 4096 bytes.
#ifndef D27_TEST
#include "common-q4/source/adapt-gemm/previous/previous/frozen/frozen/frozen/previous/cl-common.h"
#include "xpu/kernel/math.h"
#define CACHE_TID (cluster_id()*core_num()+core_id())
#define CACHE_GRID (cluster_num()==4 && core_num()==16)
#else
using std::min;using std::max;
#define CACHE_TID worker
#define CACHE_GRID true
#endif
#include "d27-code.inc"
#define CACHE_LM __local__ __attribute__((aligned(64)))

// The bounded path is selected only after checking that the largest
// scaled magnitude is safely below 127.5. Rounding then cannot saturate.
static __device__ inline __attribute__((always_inline)) unsigned d27_bounded_code(float v){
    const float bias=from_bits((bits(v)&0x80000000u)|0x3f000000u);
    return unsigned(int(v+bias))&255u;
}
extern "C" __global__ void d27_qcache(int8_t *q,float *scale,const float *x,int m,int k,int dtype){
    if(!CACHE_GRID || (m!=64 && m!=128) || dtype || (k!=5120 && k!=6144 && k!=8704))return;
    CACHE_LM float values[2048],params[16];
    CACHE_LM unsigned words[512];
    const int prefix=k-2048;
    for(int row=CACHE_TID;row<m;row+=64){
        const int off=row*k;
        int a=0,b=0,c=0,d=0;
        for(int base=0;base<k;){
            const int slot=base<=prefix?0:1024;
            const int count=base<prefix?min(prefix-base,1024):1024;
            GM2LM(x+off+base,values+slot,4*count);
            for(int j=slot;j<slot+count;j+=8){
                a=max(a,int(bits(values[j  ])&0x7fffffffu));
                b=max(b,int(bits(values[j+1])&0x7fffffffu));
                c=max(c,int(bits(values[j+2])&0x7fffffffu));
                d=max(d,int(bits(values[j+3])&0x7fffffffu));
                a=max(a,int(bits(values[j+4])&0x7fffffffu));
                b=max(b,int(bits(values[j+5])&0x7fffffffu));
                c=max(c,int(bits(values[j+6])&0x7fffffffu));
                d=max(d,int(bits(values[j+7])&0x7fffffffu));
            }
            base+=count;
        }
        const unsigned peak=unsigned(max(max(a,b),max(c,d)));
        const float mx=peak?from_bits(peak):1.f,inv=127.f/mx,step=mx/127.f;
        // Probe both signs with exactly the same vector multiply as below.
        // Nonfinite, tiny and out-of-range rows keep the original clamp.
        for(int i=0;i<8;++i)params[i]=(i&1)?-mx:mx;
        _x256_svmul_ls(inv,params,params+8);
        const bool bounded=bits(mx)>=0x00800000u && bits(mx)<0x7f800000u &&
            bits(inv)>=0x00800000u && bits(inv)<0x7f800000u &&
            (bits(params[8])&0x7fffffffu)<=bits(127.25f) &&
            (bits(params[9])&0x7fffffffu)<=bits(127.25f);
        for(int pos=0;pos<k;){
            const int base=pos?pos-2048:prefix;
            const int count=pos?min(k-pos,1024):2048;
            if(pos)GM2LM(x+off+base,values,4*count);
            for(int j=0;j<count;j+=64)
                for(int i=0;i<64;i+=8)_x256_svmul_ls(inv,values+j+i,values+j+i);
            if(bounded){
                for(int j=0;j<count;j+=4)
                    words[j/4]=d27_bounded_code(values[j]) | (d27_bounded_code(values[j+1])<<8)
                            | (d27_bounded_code(values[j+2])<<16) | (d27_bounded_code(values[j+3])<<24);
            }else{
                for(int j=0;j<count;j+=4)
                    words[j/4]=d27_code(values[j]) | (d27_code(values[j+1])<<8)
                            | (d27_code(values[j+2])<<16) | (d27_code(values[j+3])<<24);
            }
            LM2GM(words,q+off+base,count);
            pos+=count;
        }
        for(int j=0;j<16;++j)params[j]=step;
        LM2GM(params,scale+16*row,64);
    }
}
#undef CACHE_LM
#undef CACHE_GRID
#undef CACHE_TID
