#pragma once
// One 32-byte record = FP32 score, global token id, second score, five zero words.
#ifndef D27_TEST
#include "xpu/kernel/cluster_header.h"
#define D27_TID (cluster_id()*16+core_id())
#endif
#define LM __local__ __attribute__((aligned(64)))
union D27TopRecord { float f[8]; int i[8]; };

#if defined(D27_TEST) || defined(OP_top)
extern "C" __global__ void d27_top(float *scores,int *ids,int base) {
    const int tid=D27_TID;
    // Round each boundary down to a 32-byte DMA unit. The 64 workers own
    // alternating spans of 1936 and 1944 logits, exactly 124160 in total.
    const int start=(tid*1940)&~7;
    const int count=(((tid+1)*1940)&~7)-start;
    LM float values[1952];
    LM D27TopRecord result;
    GM2LM(scores+start,values,4096);
    GM2LM(scores+start+1024,values+1024,(count-1024)*4);
    float best=-3.e38f,second=best;
    int index=-1;
    for(int i=0;i<count;++i) {
        if(values[i]>best) {second=best;best=values[i];index=base+start+i;}
        else if(values[i]>second)second=values[i];
    }
    for(int i=0;i<8;++i)result.i[i]=0;
    result.f[0]=best;
    result.i[1]=index;
    result.f[2]=second;
    LM2GM(result.i,ids+tid*8,32);
}
#endif

#if defined(D27_TEST) || defined(OP_top_reduce)
extern "C" __global__ void d27_top_reduce(int *ids,int count) {
    if(D27_TID || count<1 || count>128)return;
    LM D27TopRecord partial[128],result;
    GM2LM(ids,partial,count*32);
    float best=-3.e38f,second=best;
    int index=-1;
    for(int i=0;i<count;++i) {
        float value=partial[i].f[0];
        int id=partial[i].i[1];
        if(value>best || (value==best && id<index)) {
            second=best;
            best=value;index=id;
        }else if(value>second)second=value;
        if(partial[i].f[2]>second)second=partial[i].f[2];
    }
    for(int i=0;i<8;++i)result.i[i]=0;
    result.f[0]=best;
    result.i[1]=index;
    result.f[2]=second;
    LM2GM(result.i,ids,32);
}
#endif
#undef LM
