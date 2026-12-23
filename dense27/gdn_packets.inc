#pragma once
#ifndef D27_TEST
#define OP_deferh
#include "delta_tuned.inc"
#undef OP_deferh
#define TGM _global_ptr_
#else
#include "delta_tuned.inc"
#define TGM
#endif
#define TLM __local__ __attribute__((aligned(64)))

// Apply either half of the recurrent update and immediately consume the
// rounded result. Each group of 16 columns enters the old accumulator in
// order. The two stages never share unfinished accumulations.
template<int R,bool Add>
static __device__ inline __attribute__((always_inline))
void ft_reduce(float tile[16][128],const float *k,float *answer,float *dv,float decay) {
    TLM float acc[R][16],partial[R][16],inc[R][16];
    const float *x=k+(Add?128:0);
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
    for(int i=0;i!=16;i+=R) {
#ifndef D27_TEST
#pragma clang loop unroll(full)
#endif
        for(int j=0;j!=128;j+=16) {
            if(Add) {
                for(int a=0;a<R;++a){
                    _x256_svmul_ls(dv[i+a],k+j,inc[a]);
                    _x256_svmul_ls(dv[i+a],k+j+8,inc[a]+8);
                }
                for(int a=0;a<R;++a) {
                    float *s=tile[i+a]+j;
                    _x256_vvadd_ls(s,inc[a],s);
                    _x256_vvadd_ls(s+8,inc[a]+8,s+8);
                }
            }else {
                for(int a=0;a<R;++a) {
                    float *s=tile[i+a]+j;
                    _x256_svmul_ls(decay,s,s);
                    _x256_svmul_ls(decay,s+8,s+8);
                }
            }
            for(int a=0;a<R;++a) {
                float *s=tile[i+a]+j;
                float *p=j?partial[a]:acc[a];
                _x256_vvmul_ls(s,x+j,p);
                _x256_vvmul_ls(s+8,x+j+8,p+8);
            }
            if(j)for(int a=0;a<R;++a) {
                _x256_vvadd_ls(acc[a],partial[a],acc[a]);
                _x256_vvadd_ls(acc[a]+8,partial[a]+8,acc[a]+8);
            }
        }
        for(int a=0;a<R;++a)_x256_vvadd_ls(acc[a],acc[a]+8,acc[a]);
        for(int a=0;a<R;++a) {
            const float *s=acc[a];
            answer[i+a]=((s[0]+s[4])+(s[1]+s[5]))+((s[2]+s[6])+(s[3]+s[7]));
        }
    }
}

template<int R,bool Verify>
static __device__ inline __attribute__((always_inline))
void ft_step(float tile[16][128],float *p,float *answer,TGM const float *values,int group) {
    TLM float v[16],correction[16];
    const float beta=p[256+2*group],decay=p[257+2*group];
    ft_reduce<R,false>(tile,p,answer,correction,decay);
    GM2LM(values,v,64);
    for(int i=0;i<16;i+=8)_x256_vvsub_ls(v+i,answer+i,correction+i);
    for(int i=0;i<16;i+=8)_x256_svmul_ls(beta,correction+i,correction+i);
    ft_reduce<R,true>(tile,p,answer,correction,decay);
    _x256_svmul_ls(.08838834764831844f,answer,answer);
    _x256_svmul_ls(.08838834764831844f,answer+8,answer+8);
    if(Verify){
        for(int i=0;i<16;++i)p[128+i]=correction[i];
        p[144]=decay;
        for(int i=145;i<160;++i)p[i]=0.f;
    }
}

// R is the number of output rows interleaved per 16-column chunk.
// R=2 uses four independent SIMD chains. R=1 reduces register pressure.
template<int R,bool Verify>
static __device__ inline __attribute__((always_inline))
void ft_run(TGM float *out,TGM float *state,TGM const float *left,TGM const float *right,
            TGM const float *aux,int rows,TGM float *journal,int pending) {
    TLM float tile[16][128],packet[Verify?592:272],answer[16];
    for(int job=D27_TID;job<192;job+=64){
        const int h=(job/8)%8,group=job/64,off=job*16;
        const auto *values=off<2048?left+(2048+off):right+(off-2048);
        const int pitch=off<2048?4096:4352;
        GM2LM(state+job*2048,tile,4096);
        GM2LM(state+job*2048+1024,tile[8],4096);
        if(Verify && pending) {
            GM2LM(journal+job*480,packet,pending*640);
            for(int i=0;i<pending;++i)d27_reapply_pair(tile,packet+i*160);
        }
        for(int r=0;r<rows;++r) {
            float *p=packet+(Verify && r?(r-1)*160:0);
            GM2LM(aux+(r*8+h)*272,p,1088);
            ft_step<R,Verify>(tile,p,answer,values+r*pitch,group);
            LM2GM(answer,out+r*3072+off,64);
            if(Verify && !r) {
                LM2GM(tile,state+job*2048,4096);
                LM2GM(tile[8],state+job*2048+1024,4096);
            }
        }
        if(Verify) {
            LM2GM(packet,journal+job*480,(rows-1)*640);
        }else {
            LM2GM(tile,state+job*2048,4096);
            LM2GM(tile[8],state+job*2048+1024,4096);
        }
    }
}
#define FT_KERNEL(name,R) \
extern "C" __global__ void d27_##name(float *out,float *state,const float *left,const float *right, \
                                       const float *aux,int rows) { \
    if(rows<1 || rows>128)return; \
    ft_run<R,false>(out,state,left,right,aux,rows,nullptr,0); \
}
#define FT_JOURNAL(name,R) \
extern "C" __global__ void d27_##name(float *out,float *state,const float *left,const float *right, \
                                       const float *aux,int rows,float *journal,int pending) { \
    if(rows<2 || rows>4 || pending<0 || pending>3)return; \
    ft_run<R,true>(out,state,left,right,aux,rows,journal,pending); \
}
#if defined(D27_TEST) || defined(OP_ndelta)
FT_KERNEL(ndelta,2)
#endif
#if defined(D27_TEST) || defined(OP_ndefer)
FT_JOURNAL(ndefer,2)
#endif
#undef FT_KERNEL
#undef FT_JOURNAL
#undef TGM
#undef TLM
