#pragma once
#include "attn_gate.inc"
#if defined(D27_TEST) || defined(OP_attnh)
// One PD holds half of the attention heads. Each KV head has 32 workers
// across two clusters. The newest rows get dedicated workers. Pair the
// remaining rows in reverse order so the double jobs have similar lengths.
// Always process one query's whole history in order to preserve FP32 results.
extern "C" __global__ void d27_attnh(float *out,const float *qg,const float *kv,int pos,int rows) {
    const int tid=D27_TID,group=tid/32,lane=2*(tid%16)+(tid/16)%2;
    const int a=6*rows-1-lane;
    if(a<0)return;
    const int b=6*rows-64+lane;
    const int first=(a/6)*12+group*6+a%6;
    const int last=pos+a/6;
    const int second=b>=0?(b/6)*12+group*6+b%6:0;
    const int stop=b>=0?pos+b/6:-1;
    __local__ __attribute__((aligned(64))) float q[2][512],sum[2][256],tiles[2][512];
    float high0=-3.e38f,total0=0.f,high1=-3.e38f,total1=0.f;
    GM2LM(qg+first*512,q[0],2048);
    if(b>=0)GM2LM(qg+second*512,q[1],2048);
    for(int i=0;i<256;++i)sum[0][i]=sum[1][i]=0.f;
    for(int t=0;t<=last;t+=2) {
        const int n=t==last?1:2;
        if(n==2)GM2LM(kv+(t+group)*1024,tiles[0],4096);
        else GM2LM(kv+(t+group)*1024,tiles[0],2048);
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
        for(int k=0;k!=n;++k){
            const float *pair=tiles[k];
            d27_update(q[0],pair,pair+256,sum[0],high0,total0);
            if(t+k<=stop)d27_update(q[1],pair,pair+256,sum[1],high1,total1);
        }
    }
    for(int j=0;j<(b>=0?2:1);++j) {
        const float scale=1.f/(j?total1:total0);
        d27_gate256(sum[j],q[j]+256,scale);
        LM2GM(sum[j],out+(j?second:first)*256,1024);
    }
}
#endif
