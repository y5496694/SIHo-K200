#pragma once
// A 16-row state tile spans two aligned 4 KiB transfers. Both halves
// belong to the same head, so they share one Q, K and decay per timestep.
#ifndef D27_TEST
#include "ops.inc"
#endif
#define LM __local__ __attribute__((aligned(64)))
#if defined(D27_TEST) || defined(OP_deltap) || defined(OP_deferp) || defined(OP_deltaw) || \
    defined(OP_deltah) || defined(OP_deferh)
static __device__ inline __attribute__((always_inline))
void d27_project_pair(const float tile[16][128],const float *x,float *values) {
    LM float acc[2][16],tmp[2][16];
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
    for(int i=0;i!=16;i+=2) {
        for(int a=0;a<2;++a) {
            _x256_vvmul_ls(tile[i+a],x,acc[a]);
            _x256_vvmul_ls(tile[i+a]+8,x+8,acc[a]+8);
        }
        for(int j=16;j!=128;j+=16) {
            for(int a=0;a<2;++a) {
                _x256_vvmul_ls(tile[i+a]+j,x+j,tmp[a]);
                _x256_vvmul_ls(tile[i+a]+j+8,x+j+8,tmp[a]+8);
            }
            for(int a=0;a<2;++a) {
                _x256_vvadd_ls(acc[a],tmp[a],acc[a]);
                _x256_vvadd_ls(acc[a]+8,tmp[a]+8,acc[a]+8);
            }
        }
        for(int a=0;a<2;++a) {
            float *z=acc[a];
            _x256_vvadd_ls(z,z+8,z);
            values[i+a]=((z[0]+z[4])+(z[1]+z[5]))+((z[2]+z[6])+(z[3]+z[7]));
        }
    }
}
template<bool SaveKey,int Heads=16,class QKV>
static __device__ inline __attribute__((always_inline))
void d27_advance_pair(float tile[16][128],float *entry,float *answer,QKV qkv,int h,int off,
                      float decay,float beta,QKV value_tile=nullptr) {
    LM float v[16],tmp[32];
    const int base=(h%Heads)*128;
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
    for(int i=0;i!=16;++i) {
        for(int j=0;j!=128;j+=8)_x256_svmul_ls(decay,tile[i]+j,tile[i]+j);
    }
    GM2LM(qkv+base+Heads*128,entry,512);
    d27_project_pair(tile,entry,answer);
    // Eight-head shards can take V from a different projection than Q/K.
    GM2LM(Heads==8?value_tile:qkv+2*Heads*128+off,v,64);
    for(int i=0;i<16;++i)entry[128+i]=(v[i]-answer[i])*beta;
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
    for(int i=0;i!=16;++i) {
        float *row=tile[i];
        const float correction=entry[128+i];
        for(int j=0;j!=128;j+=32) {
            for(int a=0;a<32;a+=8)_x256_svmul_ls(correction,entry+j+a,tmp+a);
            for(int a=0;a<32;a+=8)_x256_vvadd_ls(row+j+a,tmp+a,row+j+a);
        }
    }
    LM float scratch[128];
    float *q=SaveKey?scratch:entry;
    GM2LM(qkv+base,q,512);
    d27_project_pair(tile,q,answer);
    _x256_svmul_ls(.08838834764831844f,answer,answer);
    _x256_svmul_ls(.08838834764831844f,answer+8,answer+8);
}
#endif

#if defined(D27_TEST) || defined(OP_deltap)
extern "C" __global__ void d27_deltap(float *out,float *state,const float *qkv,const float *ba,int rows) {
    LM float tile[16][128],entry[144],params[8][96],answer[16];
    for(int start=0;start<rows;start+=8) {
        const int count=rows-start<8?rows-start:8;
        GM2LM(ba+start*96,params,count*384);
        for(int job=D27_TID;job<48*8;job+=64) {
            const int h=job/8,off=job*16;
            GM2LM(state+off*128,tile,4096);
            GM2LM(state+off*128+1024,tile[8],4096);
            for(int r=0;r<count;++r) {
                d27_advance_pair<false>(tile,entry,answer,qkv+(start+r)*16384,h,off,params[r][48+h],params[r][h]);
                LM2GM(answer,out+(start+r)*6144+off,64);
            }
            LM2GM(tile,state+off*128,4096);
            LM2GM(tile[8],state+off*128+1024,4096);
        }
    }
}
#endif

// Store an entry as one complete 128-element K plus 16 corrections and
// a decay padded to a 64-byte boundary, repeated for up to three drafts.
#if defined(D27_TEST) || defined(OP_deferp) || defined(OP_commitp) || \
    defined(OP_deferh) || defined(OP_commith)
static __device__ inline __attribute__((always_inline))
void d27_reapply_pair(float tile[16][128],const float *entry) {
    LM float tmp[32];
    const float decay=entry[144];
    for(int i=0;i<16;++i) {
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
#endif

#if defined(D27_TEST) || defined(OP_deferp)
extern "C" __global__ void d27_deferp(float *out,float *state,const float *qkv,const float *ba,
                                       int rows,float *journal,int pending) {
    if(rows<2 || rows>4 || pending<0 || pending>3)return;
    LM float tile[16][128],entry[3][160],params[4][96],answer[16];
    GM2LM(ba,params,rows*384);
    for(int job=D27_TID;job<48*8;job+=64) {
        const int h=job/8,off=job*16;
        GM2LM(state+off*128,tile,4096);
        GM2LM(state+off*128+1024,tile[8],4096);
        if(pending) {
            GM2LM(journal+job*480,entry,pending*640);
            for(int i=0;i<pending;++i)d27_reapply_pair(tile,entry[i]);
        }
        for(int r=0;r<rows;++r) {
            float *record=entry[r?r-1:0];
            d27_advance_pair<true>(tile,record,answer,qkv+r*16384,h,off,params[r][48+h],params[r][h]);
            LM2GM(answer,out+r*6144+off,64);
            if(!r) {
                LM2GM(tile,state+off*128,4096);
                LM2GM(tile[8],state+off*128+1024,4096);
            } else {
                record[144]=params[r][48+h];
                for(int i=145;i<160;++i)record[i]=0.f;
            }
        }
        LM2GM(entry,journal+job*480,(rows-1)*640);
    }
}
#endif

#if defined(D27_TEST) || defined(OP_commitp)
extern "C" __global__ void d27_commitp(float *state,const float *journal,int pending) {
    if(pending<1 || pending>3)return;
    LM float tile[16][128],entry[3][160];
    for(int job=D27_TID;job<48*8;job+=64) {
        GM2LM(state+job*2048,tile,4096);
        GM2LM(state+job*2048+1024,tile[8],4096);
        GM2LM(journal+job*480,entry,pending*640);
        for(int i=0;i<pending;++i)d27_reapply_pair(tile,entry[i]);
        LM2GM(tile,state+job*2048,4096);
        LM2GM(tile[8],state+job*2048+1024,4096);
    }
}
#endif
#undef LM
