// Exact F32 in-place gate = SiLU(gate)*up for 8704-wide TP.
// Gate and up are disjoint. Match the vendor arithmetic and every
// exceptional branch. A tile with nonfinite input takes the scalar path.
#ifndef D27_TEST
#include "common-q4/source/adapt-gemm/previous/previous/frozen/frozen/frozen/previous/cl-common.h"
#include "xpu/kernel/math.h"
#define GLU_TID (cluster_id()*core_num()+core_id())
#define GLU_GRID (cluster_num()==4 && core_num()==16)
#else
#define GLU_TID worker
#define GLU_GRID true
#endif
static __device__ __attribute__((noinline)) float glu_scalar(float g,float u){
    const unsigned ga=bits(g)&0x7fffffff,ua=bits(u)&0x7fffffff;
    if((ga<0x7f800000) & (ua<0x7f800000))return (g/(1.f+expf(-g)))*u;
    const unsigned sign=(bits(g)^bits(u))&0x80000000;
    if(ga>0x7f800000 || ua>0x7f800000 || bits(g)==0xff800000)return from_bits(0x7fc00000);
    if(ga==0x7f800000)return from_bits(ua==0?0x7fc00000:sign|0x7f800000);
    const float a=g/(1.f+expf(-g));
    return from_bits((bits(a)&0x7fffffff)==0?0x7fc00000:sign|0x7f800000);
}
#ifdef D27_SHORT_GLU
#define GLU_NAME d27_silu_short
#else
#define GLU_NAME d27_silu
#endif
extern "C" __global__ void GLU_NAME(float *y,const float *gate,const float *up,
                                   int width,int rows,int gs,int us,int ys,int type,int tile){
#ifdef D27_SHORT_GLU
    if(!GLU_GRID || width!=8704 || rows<2 || rows>8 ||
       gs!=34816 || us!=34816 || ys!=34816 || type || tile!=256 || y!=gate)return;
    // 8704 / 64 = 136 values per worker and row. Eight rows need two
    // equal DMA passes to respect the 4096-byte transfer limit.
    const int size=136*(rows==8?4:rows);
    constexpr int capacity=136*7,step=8;
#else
    if(!GLU_GRID || width!=8704 || (rows!=64 && rows!=128) ||
       gs!=34816 || us!=34816 || ys!=34816 || type || tile!=256 || y!=gate)return;
    constexpr int size=512,capacity=size,step=64;
#endif
    __local__ __attribute__((aligned(64))) float g[capacity],u[capacity];
    for(int pos=GLU_TID*size;pos<rows*width;pos+=64*size){
        GM2LM(gate+pos,g,size*4);
        GM2LM(up+pos,u,size*4);
        int g0=0,g1=0,u0=0,u1=0;
        for(int i=0;i<size;i+=2){
            g0=max(g0,int(bits(g[i])&0x7fffffff));
            g1=max(g1,int(bits(g[i+1])&0x7fffffff));
            u0=max(u0,int(bits(u[i])&0x7fffffff));
            u1=max(u1,int(bits(u[i+1])&0x7fffffff));
        }
        if(max(max(g0,g1),max(u0,u1))<0x7f800000){
            __local__ __attribute__((aligned(64))) float denom[capacity];
            for(int i=0;i<size;i+=8){
#ifndef D27_TEST
#pragma clang loop unroll(full)
#endif
                for(int j=0;j<8;++j)denom[i+j]=expf(-g[i+j]);
            }
            for(int i=0;i<size;i+=step)
                for(int j=0;j<step;j+=8)_x256_svadd_ls(1.f,denom+i+j,denom+i+j);
            for(int i=0;i<size;i+=8){
#ifndef D27_TEST
#pragma clang loop unroll(full)
#endif
                for(int j=0;j<8;++j)g[i+j]=g[i+j]/denom[i+j];
            }
            for(int i=0;i<size;i+=step)
                for(int j=0;j<step;j+=8)_x256_vvmul_ls(g+i+j,u+i+j,g+i+j);
        }else{
            for(int i=0;i<size;++i)g[i]=glu_scalar(g[i],u[i]);
        }
        LM2GM(g,y+pos,size*4);
    }
}
#undef GLU_NAME
#undef GLU_GRID
#undef GLU_TID
