// Split a 5120-wide reduction into twenty independent, ordered FP32 tiles.
// A separate launch is the device-wide barrier. No cross-cluster atomics.
#pragma once
#ifndef D27_TEST
#include "ops.inc"
#endif
#define LM __local__ __attribute__((aligned(64)))
#if defined(D27_TEST) || defined(OP_norms)
extern "C" __global__ void d27_norms(float *sums,float *x,const float *branch,int rows,int add){
    LM float v[256],b[256],entry[8];
    for(int id=D27_TID;id<rows*20;id+=64){
        GM2LM(x+id*256,v,1024);
        if(add) {
            GM2LM(branch+id*256,b,1024);
            for(int i=0;i<256;i+=8)_x256_vvadd_ls(v+i,b+i,v+i);
            LM2GM(v,x+id*256,1024);
        }
        for(int i=1;i<8;++i)entry[i]=0.f;
        entry[0]=d27_dot(v,v,256);
        LM2GM(entry,sums+id*8,32);
    }
}
#endif
#if defined(D27_TEST) || defined(OP_norm_apply)
extern "C" __global__ void d27_norm_apply(float *dst,const float *x,const float *w,const float *sums,int rows){
    LM float v[640],weight[640],s[160];
    int width=rows>4?640:rows>2?320:rows>1?160:80;
    int parts=5120/width;
    for(int job=D27_TID;job<rows*parts;job+=64){
        int r=job/parts,off=(job%parts)*width;
        GM2LM(sums+r*160,s,640);
        GM2LM(x+job*width,v,width*4);
        GM2LM(w+off,weight,width*4);
        float sum=0.f;
        for(int j=0;j<20;++j)sum+=s[j*8];
        float scale=1.f/D27_SQRT(sum*(1.f/5120.f)+1.e-6f);
        for(int i=0;i<width;i+=8){
            _x256_svmul_ls(scale,v+i,v+i);
            _x256_vvmul_ls(v+i,weight+i,v+i);
        }
        LM2GM(v,dst+job*width,width*4);
    }
}
#endif
#if defined(D27_TEST) || defined(OP_resnorm)
// Form the residual and partial RMS sums in one pass. Each worker owns
// whole 256-wide pieces so no partial needs a cross-worker reduction.
// With halves=1, the projection shards are consecutive 2560-wide halves
// per row. Otherwise sum matching 5120-wide FFN rows before adding x.
extern "C" __global__ void d27_resnorm(float *sums,float *x,const float *left,
                                       const float *right,int rows,int halves){
    if(rows<1 || (rows>8 && rows!=64 && rows!=128))return;
    LM float v[256],a[256],b[256],entry[8];
    for(int id=D27_TID;id<rows*20;id+=64){
        const int pos=id*256;
        if(halves){
            const int off=(id/20*10+id%10)*256;
            GM2LM((id%20<10?left:right)+off,a,1024);
        }else{
            GM2LM(left+pos,a,1024);
            GM2LM(right+pos,b,1024);
            for(int i=0;i<256;i+=8)_x256_vvadd_ls(a+i,b+i,a+i);
        }
        GM2LM(x+pos,v,1024);
        for(int i=0;i<256;i+=8)_x256_vvadd_ls(v+i,a+i,v+i);
        LM2GM(v,x+pos,1024);
        for(int i=1;i<8;++i)entry[i]=0.f;
        entry[0]=d27_dot(v,v,256);
        LM2GM(entry,sums+id*8,32);
    }
}
#endif
#undef LM
