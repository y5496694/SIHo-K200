#pragma once
#include "attn_gate.inc"
#if defined(D27_TEST) || defined(OP_attnh16)
// Sixteen packed rows, two KV groups per PD. Map three adjacent query
// heads from the same row to each worker. All three stop at the same key,
// so even the final pair can use the ordinary path when both keys fit.
extern "C" __global__ void d27_attnh16(float *out,const float *qg,const float *kv,int pos) {
    const int tid=D27_TID,group=tid/32,row=(tid%32)/2;
    const int base=12*row+6*group+3*(tid%2),last=pos+row;
    __local__ __attribute__((aligned(64))) float q[3][256],sums[3][256],tiles[2][512];
    __local__ __attribute__((aligned(64))) float maxima[3],denom[3];
    for(int j=0;j<3;++j){
        maxima[j]=-3.e38f;
        denom[j]=0.f;
        GM2LM(qg+(base+j)*512,q[j],1024);
    }
    for(int i=0;i<256;++i)sums[0][i]=sums[1][i]=sums[2][i]=0.f;
    // PAIRED_KV_LAYOUT. Time-pairs physically ordered by [t/2,group,t%2,K/V,d].
    // Retain two time steps. Six scores can share a single SIMD polynomial.
    for(int t0=0;t0<=last;t0+=2){
        const int count=t0==last?1:2;
        if(count==2)GM2LM(kv+t0*1024+group*1024,tiles[0],4096);
        else GM2LM(kv+t0*1024+group*1024,tiles[0],2048);
#define D27_SIXTEEN_BATCH
#include "attn_pair_step.inc"
#undef D27_SIXTEEN_BATCH
    }
    for(int j=0;j!=3;++j) {
        const int id=base+j;
        GM2LM(qg+id*512+256,q[j],1024);
        const float scale=1.f/denom[j];
        d27_gate256(sums[j],q[j],scale);
        LM2GM(sums[j],out+id*256,1024);
    }
}
#endif
