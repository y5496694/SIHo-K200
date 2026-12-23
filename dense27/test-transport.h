// Offline-only translation of CL source. This target links no XPU libraries.
#include <cmath>
static int worker;
#define D27_TID worker
#define D27_SQRT(x) std::sqrt(x)
#define __global__
#define __local__
#define __device__
#define GM2LM(src,dst,bytes) copy_checked(src,dst,bytes,true)
#define LM2GM(src,dst,bytes) copy_checked(src,dst,bytes,false)
static void copy_checked(const void *src,void *dst,int bytes,bool read) {
    require(bytes>0 && bytes<=4096 && bytes%32==0 && uintptr_t(read ? dst : src)%64==0 &&
        uintptr_t(read ? src : dst)%32==0,"unaligned CL transfer");
#ifdef D27_DMA_TRACE
    D27_DMA_TRACE(read ? src : dst,bytes,read,worker);
#endif
    std::memcpy(dst,src,bytes);
}
static inline void _x256_svmul_ls(float a,const float *b,float *o) {
    for(int i=0;i<8;i++)o[i]=a*b[i];
}
static inline void _x256_vvmul_ls(const float *a,const float *b,float *o) {
    for(int i=0;i<8;i++)o[i]=a[i]*b[i];
}
static inline void _x256_vvadd_ls(const float *a,const float *b,float *o) {
    for(int i=0;i<8;i++)o[i]=a[i]+b[i];
}
static inline void _x256_svadd_ls(float a,const float *b,float *o) {
    for(int i=0;i<8;i++)o[i]=a+b[i];
}
static float kunlun_from_half(unsigned short h) {
    _Float16 v;
    std::memcpy(&v,&h,2);
    return v;
}
#include "ops.inc"
#include "prefill.inc"
#include "fast.inc"
#include "norm.inc"
#ifndef D27_CL_ONLY
static size_t dense_size(int k,int n,bool q6) {
    return size_t(n)*k/(q6?256:32)*(q6?210:18);
}
static bool dense_pack(int,void *dest,const void *src,int k,int n,bool q6) {
    std::memcpy(dest,src,dense_size(k,n,q6));
    return true;
}
static bool dense_mat(int,float *y,const void *w,const float *x,int k,int n,bool q6) {
    auto fn=ggml_get_type_traits(q6?GGML_TYPE_Q6_K:GGML_TYPE_Q4_0)->to_float;
    size_t stride=dense_size(k,1,q6);
    #pragma omp parallel for schedule(static)
    for(int j=0;j<n;++j) {
        alignas(64) float tmp[17408];
        fn(static_cast<const unsigned char*>(w)+j*stride,tmp,k);
        float sum=0;
        #pragma omp simd reduction(+:sum)
        for(int i=0;i<k;++i)sum+=x[i]*tmp[i];
        y[j]=sum;
    }
    return true;
}
static void dense_cleanup(){}
#endif
