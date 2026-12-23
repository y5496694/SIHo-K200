// Independent row pairs. Use the same 20 ordered reductions as d27_rms.
// Output is [row, embedding/previous, channel], ready for the EH projection.
#pragma once
#include "rope_batch.inc"
#define MLM __local__ __attribute__((aligned(64)))
#if defined(D27_TEST) || defined(OP_mtpcat)
extern "C" __global__ void d27_mtpcat(float *out,const float *emb,const float *prev,
                                      const float *ew,const float *hw,int rows) {
    if(rows<1 || rows>128)return;
    const int tid=D27_TID;
    MLM float v[1024],weight[1024];
    for(int job=(tid%16)*4+tid/16;job<2*rows;job+=64){
        const auto *x=((job&1)?prev:emb)+(job/2)*5120;
        const auto *w=(job&1)?hw:ew;
        float sum=0.f;
        for(int i=0;i<5120;i+=1024){
            GM2LM(x+i,v,4096);
            for(int j=0;j<1024;j+=256)sum+=d27_dot(v+j,v+j,256);
        }
        const float scale=1.f/D27_SQRT(sum*(1.f/5120.f)+1.e-6f);
        for(int i=0;i<5120;i+=1024){
            GM2LM(x+i,v,4096);
            GM2LM(w+i,weight,4096);
            for(int j=0;j<1024;j+=8){
                _x256_svmul_ls(scale,v+j,v+j);
                _x256_vvmul_ls(v+j,weight+j,v+j);
            }
            LM2GM(v,out+job*5120+i,4096);
        }
    }
}
#endif
#if defined(D27_TEST) || defined(OP_mtpkv)
// K,V occupy the final 2048 floats of each full or K/V-only row.
// The draft uses a non-sharded [time,head,K/V,256] cache.
extern "C" __global__ void d27_mtpkv(float *kv,const float *local,const float *kw,int pos,int rows,int pitch) {
    if(rows<1 || rows>128 || (pitch!=2048 && pitch!=8192))return;
    const int tid=D27_TID;
    int job=(tid%16)*4+tid/16;
    if(job>=4*rows)return;
    MLM float v[512],w[256];
    GM2LM(kw,w,1024);
    for(;job<4*rows;job+=64){
        const int row=job/4;
        const auto *k=local+(row+1)*pitch-2048+(job%4)*256;
        GM2LM(k,v,1024);
        GM2LM(k+1024,v+256,1024);
        const float s=1.f/D27_SQRT(d27_dot(v,v,256)*(1.f/256)+1.e-6f);
        for(int i=0;i<256;i+=8){
            _x256_svmul_ls(s,v+i,v+i);
            _x256_vvmul_ls(v+i,w+i,v+i);
        }
        d27_rotate_many(v,256,1,pos+row);
        LM2GM(v,kv+pos*2048+job*512,2048);
    }
}
#endif
#undef MLM
