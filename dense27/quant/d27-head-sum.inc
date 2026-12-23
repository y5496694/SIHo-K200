// Reduce the two L3 regions in the original, strictly increasing K32 order.
// Both SD entry points store [272][160][32] FP32 partials per projection.
#include "common-q4/source/adapt-gemm/previous/previous/frozen/frozen/frozen/previous/cl-common.h"

extern "C" __global__ void d27_head_sum(float *out,const float *partial,const unsigned short *,
        int k,int n,int batch,int first,int rows,int mode,float *out1,const float *partial1) {
    if(cluster_num()!=4 || core_num()!=16 || batch!=1 || first || rows!=8704 ||
       mode!=1 || k!=5120 || n!=8704)return;
    constexpr int width=32,tiles=8704/width,span=160*width;
    __local__ __attribute__((aligned(64))) float v[1024],sum[width];
    for(int item=cluster_id()*core_num()+core_id();item<2*tiles;item+=64){
        const int tile=item>=tiles?item-tiles:item;
        const auto *src=(item>=tiles?partial1:partial)+tile*span;
        auto *dst=(item>=tiles?out1:out)+tile*width;
        for(int j=0;j<width;++j)sum[j]=0.f;
        for(int start=0;start<span;start+=1024){
            GM2LM(src+start,v,4096);
            for(int off=0;off<1024;off+=128)
                for(int b=0;b<128;b+=width)
                    for(int j=0;j<width;j+=8)_x256_vvadd_ls(sum+j,v+off+b+j,sum+j);
        }
        LM2GM(sum,dst,4*width);
    }
}
