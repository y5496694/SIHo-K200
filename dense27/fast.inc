// Ordered FP32 activation polynomial. Evaluate two vectors at a time.
// The exponent and final reciprocal retain the scalar implementation's
// saturation, range reduction and rounding order.
#pragma once
#ifndef D27_TEST
#include "ops.inc"
#define D27_GM _global_ptr_
#else
#define D27_GM
#endif
#define LM __local__ __attribute__((aligned(64)))
#if defined(OP_filter) || defined(OP_mixgate) || defined(OP_filterh) || defined(OP_mixgateh) || defined(D27_TEST)
static __device__ inline __attribute__((always_inline))
void d27_silu(float *v,int count){
    LM float t[16],weight[16],poly[16];
    for(int off=0;off<count;off+=16){
        for(int i=0;i<16;i++){
            float x=-v[off+i];
            const bool flush=x< -85.f;
            if(flush)x=0;
            if(x>85.f)x=85.f;
            int n=int(x*1.44269504089f+(x<0.f?-.5f:.5f));
            t[i]=(x-n*0.693145751953125f)-n*0.00000142860676533f;
            union {float f;unsigned u;} bits;
            bits.u=flush?0u:unsigned(n+127)<<23;
            weight[i]=bits.f;
        }
        for(int i=0;i<16;i+=8)_x256_svmul_ls(.0001984126984f,t+i,poly+i);
#define D27_HORNER(c) for(int i=0;i<16;i+=8){_x256_svadd_ls(c,poly+i,poly+i);_x256_vvmul_ls(t+i,poly+i,poly+i);}
        D27_HORNER(.00138888889f)
        D27_HORNER(.00833333333f)
        D27_HORNER(.04166666667f)
        D27_HORNER(.16666666667f)
        D27_HORNER(.5f)
        D27_HORNER(1.f)
#undef D27_HORNER
        for(int i=0;i<16;i+=8){
            _x256_svadd_ls(1.f,poly+i,poly+i);
            _x256_vvmul_ls(weight+i,poly+i,poly+i);
            _x256_svadd_ls(1.f,poly+i,poly+i);
        }
        for(int i=0;i<16;++i)v[off+i]*=1.f/poly[i];
    }
}
#endif

#if defined(D27_TEST) || defined(OP_filter)
// Each worker owns 160 channels. Workers 0..31 own one full normalized
// 128-channel head and 32 extra V channels, the rest own contiguous V rows.
static __device__ inline __attribute__((always_inline))
void d27_read_channels(D27_GM const float *src,float *v,int id) {
    if(id<32) {
        GM2LM(src+id*128,v,512);
        GM2LM(src+4096+id*32,v+128,128);
    }else GM2LM(src+id*160,v,640);
}
static __device__ inline __attribute__((always_inline))
void d27_write_channels(D27_GM float *dst,float *v,int id) {
    if(id<32){
        LM2GM(v,dst+id*128,512);
        LM2GM(v+128,dst+4096+id*32,128);
    }else LM2GM(v,dst+id*160,640);
}
extern "C" __global__ void d27_filter(float *qkvz,float *state,const float *w,int rows,
                                       float *s0,float *s1,float *s2) {
    const int id=D27_TID;
    LM float h[4][160],t[4][160],result[160],tmp[160];
    GM2LM(w+id*640,t,2560);
    for(int i=0;i<3;i++)d27_read_channels(state+i*10240,h[i],id);
    for(int r=0;r<rows;++r){
        float *v=h[(r+3)&3];
        d27_read_channels(qkvz+r*16384,v,id);
        for(int i=0;i<160;i+=8)_x256_vvmul_ls(t[0]+i,h[r&3]+i,result+i);
        for(int j=1;j<4;++j){
            for(int i=0;i<160;i+=8)_x256_vvmul_ls(t[j]+i,h[(r+j)&3]+i,tmp+i);
            for(int i=0;i<160;i+=8)_x256_vvadd_ls(result+i,tmp+i,result+i);
        }
        d27_silu(result,160);
        if(id<32){
            float s=1.f/D27_SQRT(d27_dot(result,result,128)+1.e-6f);
            for(int i=0;i<128;i+=8)_x256_svmul_ls(s,result+i,result+i);
        }
        d27_write_channels(qkvz+r*16384,result,id);
        if(s0 || r+1==rows) {
            D27_GM float *dest=r+1==rows?state:(r==0?s0:r==1?s1:s2);
            for(int i=0;i<3;++i)d27_write_channels(dest+i*10240,h[(r+i+1)&3],id);
        }
    }
}
#endif

#if defined(D27_TEST) || defined(OP_mixgate)
extern "C" __global__ void d27_mixgate(float *out,const float *w,const float *qkvz,int rows) {
    LM float v[128],weight[128],z[128];
    GM2LM(w,weight,512);
    for(int job=D27_TID;job<rows*48;job+=64) {
        int off=job*128;
        GM2LM(out+off,v,512);
        GM2LM(qkvz+(job/48)*16384+10240+(job%48)*128,z,512);
        float scale=1.f/D27_SQRT(d27_dot(v,v,128)*(1.f/128)+1.e-6f);
        d27_silu(z,128);
        for(int j=0;j<128;j+=8){
            _x256_svmul_ls(scale,v+j,v+j);
            _x256_vvmul_ls(v+j,weight+j,v+j);
            _x256_vvmul_ls(v+j,z+j,v+j);
        }
        LM2GM(v,out+off,512);
    }
}
#endif
#undef LM
#undef D27_GM
