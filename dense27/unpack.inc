// Q/auxiliary projection, compact the two output shards without host I/O.
// First = Q[:n/2], second = Q[n/2:] followed by K,V or beta/alpha.
#ifndef D27_TEST
#include "xpu/kernel/cluster_header.h"
#define D27_TID (cluster_id()*16+core_id())
#endif
#if defined(D27_TEST) || defined(OP_unpack)
extern "C" __global__ void d27_unpack(float *q,float *k,float *v,
                         const float *first,const float *second,int n,int rows) {
    const int tid=D27_TID;
    const int width=n/2, stride=n==16384?8704:8192;
    const int segment=width/64;
    __local__ __attribute__((aligned(64))) float a[128];
    for(int row=0;row<rows;++row){
        int offset=tid*segment;
        GM2LM(first+row*width+offset,a,segment*4);
        LM2GM(a,q+row*n+offset,segment*4);
        GM2LM(second+row*stride+offset,a,segment*4);
        LM2GM(a,q+row*n+width+offset,segment*4);
    }
    if(n==16384){
        for(int row=tid;row<rows;row+=64){
            GM2LM(second+row*stride+width,a,384);
            LM2GM(a,k+row*96,384);
        }
    }else{
        for(int i=tid;i<rows*16;i+=64){
            int r=i/16,off=(i%16)*128;
            GM2LM(second+r*stride+width+off,a,512);
            LM2GM(a,(off<1024?k:v)+r*1024+(off%1024),512);
        }
    }
}
#endif

// Projection concatenates 2 x 2560. FFN reduces two 5120-wide partials
// before adding to the residual. A 256-value tile never crosses the seam.
#if defined(D27_TEST) || defined(OP_merge)
extern "C" __global__ void d27_merge(float *out,const float *left,const float *right,int rows,int residual){
    __local__ __attribute__((aligned(64))) float a[256],b[256],x[256];
    for(int tile=D27_TID;tile<rows*20;tile+=64){
        const int pos=tile*256;
        if(residual){
            GM2LM(left+pos,a,1024);
            GM2LM(right+pos,b,1024);
            GM2LM(out+pos,x,1024);
            for(int i=0;i<256;i+=8)_x256_vvadd_ls(a+i,b+i,a+i);
            for(int i=0;i<256;i+=8)_x256_vvadd_ls(x+i,a+i,a+i);
        }else{
            const int off=(tile/20*10+tile%10)*256;
            GM2LM((tile%20<10?left:right)+off,a,1024);
        }
        LM2GM(a,out+pos,1024);
    }
}
#endif
