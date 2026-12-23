#pragma once
// Small F32 verification matrices. Retain two kernels, the original
// scale formula, and the separate padded and compact storage contracts.
// Each of 64 workers owns a consecutive, 64-value-aligned row segment.
// Row maxima in scratch occupy at most 32 words per row (previously 80+).
#ifndef D27_TEST
#include "common-q4/source/adapt-gemm/previous/previous/frozen/frozen/frozen/previous/cl-common.h"
#include "xpu/kernel/math.h"
#define QROW_TID (cluster_id()*core_num()+core_id())
#define QROW_GRID (cluster_num()==4 && core_num()==16)
#else
using std::min;using std::max;
#define QROW_TID worker
#define QROW_GRID true
#endif
#include "d27-code.inc"
#define QROW_LM __local__ __attribute__((aligned(64)))

struct RowSlice {
    int row,rank,count,offset,extent;
};
static __device__ inline __attribute__((always_inline)) RowSlice qrow_slice(int tid,int rows,int width){
    // Division by rows is shared by the worker and its rank calculation.
    const int rank=tid/rows, row=tid-rank*rows;
    const int n=(63-row)/rows+1;
    const int chunks=width/64;
    const int first=(rank*chunks)/n, limit=((rank+1)*chunks)/n;
    return {row,rank,n,row*width+64*first,64*(limit-first)};
}
// The MTP EH projection (K10240) is local and uses the ordinary
// 32-row padded layout. Its largest slice is 1280 values, handled
// by one 1024-value operation and one final 256-value operation.
static __device__ inline bool qrows_ok(int rows,int width,bool padded=true){
    return QROW_GRID && rows>=2 && rows<=8 &&
           (width==5120 || width==6144 || width==8704 || (padded && width==10240));
}
#if defined(D27_TEST) || defined(D27_PEAK_SHORT)
extern "C" __global__ void d27_peak_short(unsigned *peaks,const float *x,int rows,int width,int dtype){
    if(dtype || !qrows_ok(rows,width))return;
    const auto s=qrow_slice(QROW_TID,rows,width);
    QROW_LM float values[1024];
    QROW_LM unsigned word[16];
    int a=0,b=0,c=0,d=0;
    for(int start=0;start<s.extent;start+=1024) {
        const int count=min(s.extent-start,1024);
        GM2LM(x+s.offset+start,values,count*4);
#ifndef D27_TEST
#pragma clang loop unroll_count(2)
#endif
        for(int j=0;j<count;j+=4){
            a=max(a,int(bits(values[j  ])&0x7fffffffu));
            b=max(b,int(bits(values[j+1])&0x7fffffffu));
            c=max(c,int(bits(values[j+2])&0x7fffffffu));
            d=max(d,int(bits(values[j+3])&0x7fffffffu));
        }
    }
    word[0]=unsigned(max(max(a,b),max(c,d)));
    LM2GM(word,peaks+s.row*32+s.rank,4);
}
#endif
#if defined(D27_TEST) || defined(D27_QUANT_SHORT) || defined(D27_QUANT_COMPACT)
// Use the exact same multiply on both signs of the maximum magnitude.
// Every finite input lies between these bounds. In the bounded branch
// adding the signed 0.5 cannot produce a magnitude as large as 128.
static __device__ inline __attribute__((always_inline)) unsigned qrow_bounded_code(float v){
    const float bias=from_bits((bits(v)&0x80000000u)|0x3f000000u);
    return unsigned(int(v+bias))&255u;
}
template<bool padded>
static __device__ inline __attribute__((always_inline)) void qrow_pack(
        _global_ptr_ int8_t *quant,_global_ptr_ float *params,_global_ptr_ const float *x,
        _global_ptr_ const unsigned *peaks,int rows,int width){
    if(!qrows_ok(rows,width,padded))return;
    const int tid=QROW_TID;
    const auto s=qrow_slice(tid,rows,width);
    QROW_LM float values[1024],row_scale[16];
    QROW_LM unsigned words[256],maxima[32];
    GM2LM(peaks+s.row*32,maxima,128);
    unsigned peak=0;
    for(int j=0;j<s.count;++j)peak=max(peak,maxima[j]);
    const float maximum=peak?from_bits(peak):1.f;
    const float inv=127.f/maximum;
    // row_scale is still dead. Reuse both halves for a single SIMD
    // range check per worker, outside the inner conversion loops.
    for(int i=0;i<8;++i)row_scale[i]=(i&1)?-maximum:maximum;
    _x256_svmul_ls(inv,row_scale,row_scale+8);
    const bool bounded=bits(maximum)>=0x00800000u && bits(maximum)<0x7f800000u &&
        bits(inv)>=0x00800000u && bits(inv)<0x7f800000u &&
        (bits(row_scale[8])&0x7fffffffu)<=bits(127.25f) &&
        (bits(row_scale[9])&0x7fffffffu)<=bits(127.25f);
    for(int start=0;start<s.extent;start+=1024) {
        const int count=min(s.extent-start,1024);
        GM2LM(x+s.offset+start,values,count*4);
        for(int j=0;j<count;j+=64){
            for(int b=0;b<64;b+=8)_x256_svmul_ls(inv,values+j+b,values+j+b);
        }
        if(bounded){
#ifndef D27_TEST
#pragma clang loop unroll_count(2)
#endif
            for(int j=0;j<count;j+=4){
                words[j/4]=qrow_bounded_code(values[j]) | (qrow_bounded_code(values[j+1])<<8)
                          | (qrow_bounded_code(values[j+2])<<16) | (qrow_bounded_code(values[j+3])<<24);
            }
        }else{
            for(int j=0;j<count;j+=4){
                words[j/4]=d27_code(values[j]) | (d27_code(values[j+1])<<8)
                          | (d27_code(values[j+2])<<16) | (d27_code(values[j+3])<<24);
            }
        }
        LM2GM(words,quant+s.offset+start,count);
    }
    if(!s.rank) {
        const float step=maximum/127.f;
        for(int j=0;j<16;++j)row_scale[j]=step;
        LM2GM(row_scale,params+16*s.row,64);
    }
    if(padded){
        const int padding=(32-rows)*width;
        QROW_LM unsigned zeros[256];
        for(int j=0;j<256;++j)zeros[j]=0;
        for(int off=tid*1024;off<padding;off+=64*1024){
            LM2GM(zeros,quant+rows*width+off,min(1024,padding-off));
        }
        if(tid+rows<32){
            for(int j=0;j<16;++j)row_scale[j]=1.f;
            LM2GM(row_scale,params+(rows+tid)*16,64);
        }
    }
}
#endif
#if defined(D27_TEST) || defined(D27_QUANT_SHORT)
extern "C" __global__ void d27_quant_short(int8_t *q,float *s,const float *x,const unsigned *p,int m,int k){
    qrow_pack<true>(q,s,x,p,m,k);
}
#endif
#if defined(D27_TEST) || defined(D27_QUANT_COMPACT)
extern "C" __global__ void d27_quant_compact(int8_t *q,float *s,const float *x,const unsigned *p,int m,int k){
    qrow_pack<false>(q,s,x,p,m,k);
}
#endif
#undef QROW_LM
#undef QROW_GRID
#undef QROW_TID
