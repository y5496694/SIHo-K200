#pragma once
// Gated DeltaNet draft journal. Each of 768 independent 8x128 state tiles
// owns three entries of 144 floats each (331776 floats per recurrent layer).
// Entry = K[128], correction[8], decay, 7 zeros. All fields are FP32.
#ifndef D27_TEST
#include "ops.inc"
#endif
#define LM __local__ __attribute__((aligned(64)))
#include "delta_fast.inc"

// Reproduce both rounded multiplies and the subsequent add from d27_deltav.
// The original (v - dot(decayed_state, k)) * beta was saved before the add.
static __device__ inline __attribute__((always_inline))
void d27_reapply(float tile[8][128],const float *entry) {
    LM float tmp[32];
    const float decay=entry[136];
    for(int i=0;i<8;++i) {
        float *row=tile[i];
        const float correction=entry[128+i];
        for(int j=0;j!=128;j+=32) {
            for(int a=0;a<32;a+=8) {
                _x256_svmul_ls(decay,row+j+a,row+j+a);
                _x256_svmul_ls(correction,entry+j+a,tmp+a);
            }
            for(int a=0;a<32;a+=8)_x256_vvadd_ls(row+j+a,tmp+a,row+j+a);
        }
    }
}

#if defined(D27_TEST) || defined(OP_defer)
extern "C" __global__ void d27_defer(float *out,float *state,const float *qkv,const float *ba,
                                      int rows,float *journal,int pending) {
    if(rows<2 || rows>4 || pending<0 || pending>3)return;
    LM float tile[8][128],entry[4][144],params[4][96],answer[8];
    GM2LM(ba,params,rows*384);
    for(int job=D27_TID;job<48*16;job+=64) {
        const int h=job/16,off=job*8;
        GM2LM(state+off*128,tile,4096);
        // Each job reads its accepted prefix before overwriting that range.
        if(pending) {
            GM2LM(journal+job*432,entry[1],pending*576);
            for(int i=1;i<=pending;++i)d27_reapply(tile,entry[i]);
        }
        for(int r=0;r<rows;++r) {
            float *k=entry[r];
            d27_advance(tile,k,answer,qkv,r,h,off,params[r][48+h],params[r][h]);
            LM2GM(answer,out+r*6144+off,32);
            if(!r) {
                LM2GM(tile,state+off*128,4096);
            } else {
                k[136]=params[r][48+h];
                for(int i=137;i<144;++i)k[i]=0.f;
            }
        }
        LM2GM(entry[1],journal+job*432,(rows-1)*576);
    }
}
#endif

#if defined(D27_TEST) || defined(OP_commit)
// Before switching to ordinary decode, apply the accepted drafts once.
extern "C" __global__ void d27_commit(float *state,const float *journal,int pending) {
    if(pending<1 || pending>3)return;
    LM float tile[8][128],entry[3][144];
    for(int job=D27_TID;job<48*16;job+=64) {
        GM2LM(state+job*1024,tile,4096);
        GM2LM(journal+job*432,entry,pending*576);
        for(int i=0;i<pending;++i)d27_reapply(tile,entry[i]);
        LM2GM(tile,state+job*1024,4096);
    }
}
#endif
#undef LM
