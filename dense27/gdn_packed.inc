#pragma once
// Build each OP independently. Use only the production activation polynomial.
// 16 heads of normalized Q and K, 24 V heads, and 24 extra lanes for BA / Z.
#ifndef D27_TEST
#define OP_mixgateh
#include "fast.inc"
#undef OP_mixgateh
#define NGGM _global_ptr_
#else
#define NGGM
#endif
#define FLM __local__ __attribute__((aligned(64)))

// The normal path takes one branch for both saturation checks. The signed
// half for rounding uses an FP32 sign mask. Both +/-0 still truncate to n=0.
static __device__ inline __attribute__((always_inline))
void ft_silu(float *v,int count){
    FLM float t[16],scale[16],p[16],raw[16],shift[16],low[16];
    for(int off=0;off<count;off+=16) {
        unsigned saturated=0;
#ifndef D27_TEST
#pragma clang loop unroll_count(4)
#endif
        for(int i=0;i<16;++i) {
            union Bits {float f;unsigned u;};
            Bits x,half;
            x.f=-v[off+i];
            if((x.u&0x7fffffffu)>0x42aa0000u){
                if(x.f<0.f){saturated|=1u<<i;x.f=0.f;}
                else x.f=85.f;
            }
            half.u=0x3f000000u|(x.u&0x80000000u);
            raw[i]=x.f;
            low[i]=half.f;
        }
        for(int i=0;i<16;i+=8)_x256_svmul_ls(1.44269504089f,raw+i,p+i);
        for(int i=0;i<16;i+=8)_x256_vvadd_ls(p+i,low+i,p+i);
#ifndef D27_TEST
#pragma clang loop unroll_count(16)
#endif
        for(int i=0;i<16;++i){
            union Bits {float f;unsigned u;};
            Bits weight;
            const int n=int(p[i]);
            shift[i]=float(n);
            weight.u=unsigned(n+127)<<23;
            scale[i]=weight.f;
        }
        if(saturated){
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
            for(int i=0;i<16;++i)if(saturated&(1u<<i))scale[i]=0.f;
        }
        // Round each product before each subtraction exactly as in the scalar code.
        for(int i=0;i<16;i+=8)_x256_svmul_ls(0.693145751953125f,shift+i,p+i);
        for(int i=0;i<16;i+=8)_x256_svmul_ls(0.00000142860676533f,shift+i,low+i);
        for(int i=0;i<16;i+=8)_x256_vvsub_ls(raw+i,p+i,t+i);
        for(int i=0;i<16;i+=8)_x256_vvsub_ls(t+i,low+i,t+i);
        for(int i=0;i<16;i+=8)_x256_svmul_ls(.0001984126984f,t+i,p+i);
#define FT_HORNER(c) for(int i=0;i<16;i+=8){_x256_svadd_ls(c,p+i,p+i);_x256_vvmul_ls(t+i,p+i,p+i);}
        FT_HORNER(.00138888889f)
        FT_HORNER(.00833333333f)
        FT_HORNER(.04166666667f)
        FT_HORNER(.16666666667f)
        FT_HORNER(.5f)
        FT_HORNER(1.f)
#undef FT_HORNER
        for(int i=0;i<16;i+=8){
            _x256_svadd_ls(1.f,p+i,p+i);
            _x256_vvmul_ls(scale+i,p+i,p+i);
            _x256_svadd_ls(1.f,p+i,p+i);
        }
#ifndef D27_TEST
#pragma clang loop unroll_count(16)
#endif
        for(int i=0;i<16;++i)low[i]=1.f/p[i];
        for(int i=0;i<16;i+=8)_x256_vvmul_ls(v+off+i,low+i,v+off+i);
    }
}
#undef FLM
#define NGLM __local__ __attribute__((aligned(64)))

#if defined(D27_TEST) || defined(OP_npack)
static __device__ inline __attribute__((always_inline))
void ng_filter(NGGM float *left, NGGM float *right, NGGM float *lag, NGGM const float *w,
               int rows, NGGM float *s0, NGGM float *s1, NGGM float *s2,
               NGGM float *aux, NGGM const float *bias, NGGM const float *rate, int pd) {
    const int tid=D27_TID;
    const int h=(tid%16)*4+tid/16;
    const int lane=h-40;
    if (h>=40) {
        // Each of eight records carries K[128], Q[128], then the normalized
        // parameters of the three matching V heads. No byte is written
        // by two workers. Values on the opposite PD are never consumed.
        NGLM float ba[96],bi[48],sw[48],tail[16];
        GM2LM(bias,bi,192);
        GM2LM(rate,sw,192);
        for(int i=6;i<16;++i)tail[i]=0.f;
        const int id=lane%8;
        for(int r=lane/8;r<rows;r+=3) {
            GM2LM(right+r*4352+4096,ba,384);
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
            for(int g=0;g<3;++g) {
                const int j=16*g+8*pd+id;
                tail[2*g]=d27_sigmoid(ba[j]);
                tail[2*g+1]=d27_exp(d27_softplus(ba[48+j]+bi[j])*sw[j]);
            }
            LM2GM(tail,aux+(r*8+id)*272+256,64);
        }
    }
    const int off=h*128;
    NGGM float *channel=h<32?left+off:right+(off-4096);
    const int stride=h<32?4096:4352;
    NGLM float hist[4][128],taps[4][128],v[128],tmp[128];
    if(h<40) {
        GM2LM(w+h*512,taps,2048);
        for(int j=0;j<3;++j)GM2LM(lag+j*5120+off,hist[j],512);
    }
    for(int r=0;r<rows;++r) {
        // h=40..63 covers right[1024..4095], exactly one Z head per lane.
        if(h>=40) {
            GM2LM(channel+r*stride,v,512);
        }else {
            GM2LM(channel+r*stride,hist[(r+3)&3],512);
            for(int i=0;i<128;i+=8)_x256_vvmul_ls(taps[0]+i,hist[r&3]+i,v+i);
            for(int j=1;j<4;++j){
                for(int i=0;i<128;i+=8)_x256_vvmul_ls(taps[j]+i,hist[(r+j)&3]+i,tmp+i);
                for(int i=0;i<128;i+=8)_x256_vvadd_ls(v+i,tmp+i,v+i);
            }
        }
        ft_silu(v,128);
        if(h<16){
            const float scale=1.f/D27_SQRT(d27_dot(v,v,128)+1.e-6f);
            for(int i=0;i<128;i+=8)_x256_svmul_ls(scale,v+i,v+i);
        }
        if(h<16) {
            LM2GM(v,aux+(r*8+h%8)*272+(h<8?128:0),512);
        }else {
            LM2GM(v,channel+r*stride,512);
        }
        // A repeated window pointer and a null middle pointer identify
        // the long journal. Store three rows once, then append one row.
        if(h<40 && s0 && !s1 && s2) {
            for(int j=r?2:0;j<3;++j)LM2GM(hist[(r+j+1)&3],s0+(r+j)*5120+off,512);
        }else if(h<40 && (s0 || r+1==rows)) {
            NGGM float *dst=r+1==rows?lag:(r==0?s0:r==1?s1:s2);
            for(int j=0;j<3;++j)LM2GM(hist[(r+j+1)&3],dst+j*5120+off,512);
        }
    }
}

extern "C" __global__ void d27_npack(float *left,float *right,float *lag,const float *w,int rows,
        float *s0,float *s1,float *s2,float *aux,const float *bias,const float *rate,int pd) {
    if(rows<1 || rows>128 || pd<0 || pd>1 || (s0 && rows>4 && (s1 || !s2 || rows>8)))return;
    ng_filter(left,right,lag,w,rows,s0,s1,s2,aux,bias,rate,pd);
}
#endif

#if defined(D27_TEST) || defined(OP_nfinish)
// Z already contains the FP32 SiLU. Preserve all three multiplies in order.
extern "C" __global__ void d27_nfinish(float *out,const float *w,const float *right,int rows) {
    const int tid=D27_TID;
    if(rows<1 || rows>128 || tid>=rows*24)return;
    NGLM float v[128],weight[128],z[128];
    GM2LM(w,weight,512);
    // The 24 heads of a row are consecutive in both buffers. Complete
    // head groups fit one aligned DMA, retaining the norm and three FP32
    // multiplies of each independent head in the same order as below.
    if(rows==64 || rows==128){
        constexpr int heads=8;
        NGLM float values[heads][128],gates[heads][128];
        for(int job=tid*heads;job<rows*24;job+=64*heads){
            GM2LM(out+job*128,values,heads*512);
            GM2LM(right+(job/24)*4352+1024+(job%24)*128,gates,heads*512);
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
            for(int h=0;h<heads;++h){
                auto *value=values[h];
                const float scale=1.f/D27_SQRT(d27_dot(value,value,128)*(1.f/128)+1.e-6f);
                for(int j=0;j<128;j+=32){
                    for(int i=j;i<j+32;i+=8)_x256_svmul_ls(scale,value+i,value+i);
                    for(int i=j;i<j+32;i+=8)_x256_vvmul_ls(value+i,weight+i,value+i);
                    for(int i=j;i<j+32;i+=8)_x256_vvmul_ls(value+i,gates[h]+i,value+i);
                }
            }
            LM2GM(values,out+job*128,heads*512);
        }
        return;
    }
    for(int job=tid;job<rows*24;job+=64){
        const int off=job*128;
        GM2LM(out+off,v,512);
        GM2LM(right+(job/24)*4352+1024+(job%24)*128,z,512);
        const float scale=1.f/D27_SQRT(d27_dot(v,v,128)*(1.f/128)+1.e-6f);
        for(int j=0;j<128;j+=32) {
            for(int i=j;i<j+32;i+=8)_x256_svmul_ls(scale,v+i,v+i);
            for(int i=j;i<j+32;i+=8)_x256_vvmul_ls(v+i,weight+i,v+i);
            for(int i=j;i<j+32;i+=8)_x256_vvmul_ls(v+i,z+i,v+i);
        }
        LM2GM(v,out+off,512);
    }
}
#endif
#undef NGLM
#undef NGGM
