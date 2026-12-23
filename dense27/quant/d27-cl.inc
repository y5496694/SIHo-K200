#pragma once
// Only the six exact M128/M64 shapes in the production Q4 model are eligible.
// No padding and no physical row beyond the specified input.
#ifndef D27_TEST
#include "common-q4/source/adapt-gemm/previous/previous/frozen/frozen/frozen/previous/cl-common.h"
#include "xpu/kernel/math.h"
#define D27_TID (cluster_id()*core_num()+core_id())
#define D27_GRID (cluster_num()==4 && core_num()==16)
#else
using std::min;using std::max;
#define D27_TID worker
#define D27_GRID true
#endif
#define NL __local__ __attribute__((aligned(64)))
static inline __device__ bool d27_width(int n) {
    return n==2560 || n==4096 || n==4352 || n==5120 || n==7168 || n==8704;
}

#if defined(D27_TEST) || defined(D27_QUANT)
#include "d27-code.inc"
extern "C" __global__ void d27_quant(int8_t *q,float *scale,const float *x,int m,int k,int dtype) {
    if(!D27_GRID || (m!=64 && m!=128) || dtype || (k!=5120 && k!=6144 && k!=8704))return;
    NL float values[512],scaled[512],params[16];
    NL unsigned words[128];
    for(int r=D27_TID;r<m;r+=64) {
        const int off=r*k;
        int m0=0,m1=0,m2=0,m3=0;
        for(int base=0;base<k;base+=512) {
            GM2LM(x+off+base,values,2048);
            for(int j=0;j!=512;j+=4) {
                m0=max(m0,int(bits(values[j  ])&0x7fffffffu));
                m1=max(m1,int(bits(values[j+1])&0x7fffffffu));
                m2=max(m2,int(bits(values[j+2])&0x7fffffffu));
                m3=max(m3,int(bits(values[j+3])&0x7fffffffu));
            }
        }
        unsigned maximum=unsigned(max(max(m0,m1),max(m2,m3)));
        const float mx=maximum?from_bits(maximum):1.f;
        const float step=mx/127.f,inv=127.f/mx;
        for(int base=0;base<k;base+=512) {
            GM2LM(x+off+base,values,2048);
            for(int j=0;j!=512;j+=32) {
                for(int b=0;b<32;b+=8)_x256_svmul_ls(inv,values+j+b,scaled+j+b);
            }
            for(int j=0;j!=512;j+=4) {
                words[j/4]=d27_code(scaled[j]) | (d27_code(scaled[j+1])<<8)
                    | (d27_code(scaled[j+2])<<16) | (d27_code(scaled[j+3])<<24);
            }
            LM2GM(words,q+off+base,512);
        }
        for(int j=0;j<16;++j)params[j]=step;
        LM2GM(params,scale+16*r,64);
    }
}
#endif

#if defined(D27_TEST) || defined(D27_WIDE)
// Each worker owns one or two rows. One load of each row scale, then
// 1-4 KiB synchronous chunks, retaining the original serial split sum.
extern "C" __global__ void d27_wide(float *out,const float *parts,const float *scale,
                                       int m,int n,int splits,unsigned int *) {
    if(!D27_GRID || !((m==128 && (splits==4 || (splits==2 && n!=5120)) && d27_width(n)) || (m==64 && splits==2 && n==5120)))return;
    NL float sum[1024],tmp[1024],params[16];
    for(int row=D27_TID;row<m;row+=64){
        GM2LM(scale+row*16,params,64);
        for(int base=0;base<n;base+=1024){
            const int off=row*n+base;
            const int width=n-base<1024?n-base:1024;
            GM2LM(parts+off,sum,width*4);
            for(int s=1;s<splits;++s) {
                GM2LM(parts+off+s*m*n,tmp,width*4);
                for(int j=0;j!=width;j+=64)
                    for(int b=0;b!=64;b+=8)_x256_vvadd_ls(sum+j+b,tmp+j+b,sum+j+b);
            }
            for(int j=0;j!=width;j+=64)
                for(int b=0;b!=64;b+=8)_x256_svmul_ls(params[0],sum+j+b,sum+j+b);
            LM2GM(sum,out+off,width*4);
        }
    }
}
#endif

#undef NL
#undef D27_TID
#undef D27_GRID
