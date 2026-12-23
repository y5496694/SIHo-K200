/* Compile with a C11 compiler, with no C++ declarations or vendor headers. */
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <k200_cuda.h>

_Static_assert(sizeof(half)==2 && sizeof(nv_bfloat16)==2, "storage");
_Static_assert(sizeof(__nv_fp8_e4m3)==1 && sizeof(__nv_fp8_e5m2)==1, "FP8 storage");
__nv_fp8_e4m3 encode_fp8(float value) {
    __nv_fp8_e4m3 out={__nv_cvt_float_to_fp8(value,__NV_SATFINITE,__NV_E4M3)};
    return out;
}

cublasStatus_t weight_only_projection(cublasHandle_t h, const half *a, const __nv_fp8_e4m3 *b, float *c) {
    const float alpha=0.25f,beta=0.f;
    return cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,64,96,128,&alpha,a,CUDA_R_16F,128,
                        b,CUDA_R_8F_E4M3,128,&beta,c,CUDA_R_32F,64,CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT);
}
cublasStatus_t projection(cublasHandle_t h, half *a, half *b, float *c) {
    const float alpha=1, beta=0;
    return cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,64,64,128,
                        &alpha,a,CUDA_R_16F,128,b,CUDA_R_16F,128,
                        &beta,c,CUDA_R_32F,64,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t multi_projection(cublasHandle_t h, const __half *a, const __half *x, float *y) {
    const float alpha=1, beta=0;
    return cublasHSSgemvStridedBatched(h,CUBLAS_OP_N,64,128,&alpha,a,64,0,
                                      x,1,128,&beta,y,1,64,4);
}

cublasStatus_t projection_fp16(cublasHandle_t h, const __half *a, const __half *b, __half *c) {
    const __half alpha=__float2half(1.f),beta=__float2half(0.f);
    return cublasHgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,64,32,128,&alpha,a,128,b,128,&beta,c,64);
}

/* A, B and C are staged arrays of six addresses each. */
cublasStatus_t grouped_projections(cublasHandle_t h, const void *const A[],
                                   const void *const B[], void *const C[]) {
    const cublasOperation_t ta[]={CUBLAS_OP_T,CUBLAS_OP_N},tb[]={CUBLAS_OP_N,CUBLAS_OP_T};
    const int m[]={64,128}, n[]={64,32}, k[]={128,64}, sizes[]={4,2};
    const int lda[]={128,128}, ldb[]={128,32}, ldc[]={64,128};
    const float alpha[]={1.f,1.f}, beta[]={0.f,0.f};
    return cublasGemmGroupedBatchedEx(h,ta,tb,m,n,k,alpha,A,CUDA_R_16BF,lda,
             B,CUDA_R_16BF,ldb,beta,C,CUDA_R_16BF,ldc,2,sizes,CUBLAS_COMPUTE_32F);
}

/* Four independent heads, all with the same B. The next column in C
   starts after the four contiguous 64-element head outputs. */
cublasStatus_t shared_projection(cublasHandle_t h, const __half *a, const __half *b, float *c) {
    const float alpha=1.f,beta=0.f;
    return cublasGemmStridedBatchedEx(h,CUBLAS_OP_T,CUBLAS_OP_N,64,96,128,
           &alpha,a,CUDA_R_16F,128,64*128,b,CUDA_R_16F,128,0,&beta,c,CUDA_R_32F,4*64,64,4,
           CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t select_algorithm(cublasLtHandle_t h, cublasLtMatmulDesc_t op,
        cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b, cublasLtMatrixLayout_t c,
        cublasLtMatrixLayout_t d, cublasLtMatmulPreference_t pref,
        cublasLtMatmulHeuristicResult_t *result, cudaStream_t stream) {
    int count=0;
    cublasStatus_t status=cublasLtMatmulAlgoGetHeuristicForStream(
        h,op,a,b,c,d,pref,1,result,&count,stream);
    if (status!=CUBLAS_STATUS_SUCCESS) return status;
    if (count!=1) return CUBLAS_STATUS_NOT_SUPPORTED;
    return cublasLtMatmulAlgoCheckForStream(h,op,a,b,c,d,&result->algo,result,stream);
}
