// The two batch interfaces share validation and FP32 scaling with SGEMV.
// Pointer arrays live in CUDA staging storage along with their payloads.
#define K200_GEMV(Name,Input,Output,InType,OutType) \
cublasStatus_t cublas##Name##gemvBatched(cublasHandle_t h, cublasOperation_t op, \
        int m, int n, const float *alpha, const Input *const A[], int lda, \
        const Input *const x[], int incx, const float *beta, Output *const y[], \
        int incy, int count) { \
    return gemv(h,op,m,n,alpha,lda,incx,beta,incy,count,InType,OutType, \
                {A,x,const_cast<Output **>(y),0,0,0,true}); \
} \
cublasStatus_t cublas##Name##gemvStridedBatched(cublasHandle_t h, cublasOperation_t op, \
        int m, int n, const float *alpha, const Input *A, int lda, long long sa, \
        const Input *x, int incx, long long sx, const float *beta, \
        Output *y, int incy, long long sy, int count) { \
    return gemv(h,op,m,n,alpha,lda,incx,beta,incy,count,InType,OutType,{A,x,y,sa,sx,sy}); \
}
K200_GEMV(S,float,float,CUDA_R_32F,CUDA_R_32F)
K200_GEMV(HSH,__half,__half,CUDA_R_16F,CUDA_R_16F)
K200_GEMV(HSS,__half,float,CUDA_R_16F,CUDA_R_32F)
K200_GEMV(TST,__nv_bfloat16,__nv_bfloat16,CUDA_R_16BF,CUDA_R_16BF)
K200_GEMV(TSS,__nv_bfloat16,float,CUDA_R_16BF,CUDA_R_32F)
#undef K200_GEMV
