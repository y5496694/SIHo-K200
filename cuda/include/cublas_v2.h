#ifndef K200_CUBLAS_V2_H
#define K200_CUBLAS_V2_H
#include "cuda_runtime_api.h"

/* GEMM and GEMV only need pointers. Leave the half and nv_bfloat16 aliases to
   applications that explicitly include cuda_fp16.h and cuda_bf16.h. */
typedef struct __half __half;
typedef struct __nv_bfloat16 __nv_bfloat16;

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cublasContext *cublasHandle_t;
typedef enum {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED = 3,
    CUBLAS_STATUS_INVALID_VALUE = 7,
    CUBLAS_STATUS_ARCH_MISMATCH = 8,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR = 14,
    CUBLAS_STATUS_NOT_SUPPORTED = 15
} cublasStatus_t;
typedef enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2 } cublasOperation_t;

typedef enum { CUBLAS_POINTER_MODE_HOST = 0, CUBLAS_POINTER_MODE_DEVICE = 1 } cublasPointerMode_t;
typedef enum {
    CUBLAS_COMPUTE_16F = 64, CUBLAS_COMPUTE_16F_PEDANTIC = 65,
    CUBLAS_COMPUTE_32F = 68, CUBLAS_COMPUTE_32F_PEDANTIC = 69,
    CUBLAS_COMPUTE_64F = 70, CUBLAS_COMPUTE_32I = 72,
    CUBLAS_COMPUTE_32F_FAST_16F = 74, CUBLAS_COMPUTE_32F_FAST_16BF = 75,
    CUBLAS_COMPUTE_32F_FAST_TF32 = 77
} cublasComputeType_t;
typedef enum {
    CUBLAS_GEMM_DEFAULT = -1, CUBLAS_GEMM_ALGO0 = 0, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
} cublasGemmAlgo_t;

const char *cublasGetStatusString(cublasStatus_t status);
const char *cublasGetStatusName(cublasStatus_t status);
cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t stream);
cublasStatus_t cublasGetStream_v2(cublasHandle_t handle, cudaStream_t *stream);
cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t handle, cublasPointerMode_t mode);
cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t handle, cublasPointerMode_t *mode);
cublasStatus_t cublasSetMatrix(int rows, int cols, int elemSize, const void *A, int lda, void *B, int ldb);
cublasStatus_t cublasGetMatrix(int rows, int cols, int elemSize, const void *A, int lda, void *B, int ldb);
cublasStatus_t cublasSetMatrixAsync(int rows, int cols, int elemSize,
                                   const void *A, int lda, void *B, int ldb, cudaStream_t stream);
cublasStatus_t cublasGetMatrixAsync(int rows, int cols, int elemSize,
                                   const void *A, int lda, void *B, int ldb, cudaStream_t stream);
cublasStatus_t cublasSetVector(int n, int elemSize, const void *x, int incx, void *y, int incy);
cublasStatus_t cublasGetVector(int n, int elemSize, const void *x, int incx, void *y, int incy);
cublasStatus_t cublasSetVectorAsync(int n, int elemSize,
                                   const void *x, int incx, void *y, int incy, cudaStream_t stream);
cublasStatus_t cublasGetVectorAsync(int n, int elemSize,
                                   const void *x, int incx, void *y, int incy, cudaStream_t stream);

cublasStatus_t cublasCreate_v2(cublasHandle_t *handle);
cublasStatus_t cublasDestroy_v2(cublasHandle_t handle);
cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t transa,
                              cublasOperation_t transb, int m, int n, int k,
                              const float *alpha, const float *A, int lda,
                              const float *B, int ldb, const float *beta,
                              float *C, int ldc);
cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa,
        cublasOperation_t transb, int m, int n, int k, const float *alpha,
        const float *A, int lda, long long strideA, const float *B, int ldb, long long strideB,
        const float *beta, float *C, int ldc, long long strideC, int batchCount);
cublasStatus_t cublasSgemmBatched(cublasHandle_t handle, cublasOperation_t transa,
        cublasOperation_t transb, int m, int n, int k, const float *alpha,
        const float *const Aarray[], int lda, const float *const Barray[], int ldb,
        const float *beta, float *const Carray[], int ldc, int batchCount);
cublasStatus_t cublasHgemm(cublasHandle_t handle, cublasOperation_t transa,
        cublasOperation_t transb, int m, int n, int k, const __half *alpha,
        const __half *A, int lda, const __half *B, int ldb, const __half *beta, __half *C, int ldc);
cublasStatus_t cublasHgemmBatched(cublasHandle_t handle, cublasOperation_t transa,
        cublasOperation_t transb, int m, int n, int k, const __half *alpha,
        const __half *const Aarray[], int lda, const __half *const Barray[], int ldb,
        const __half *beta, __half *const Carray[], int ldc, int batchCount);
cublasStatus_t cublasHgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa,
        cublasOperation_t transb, int m, int n, int k, const __half *alpha,
        const __half *A, int lda, long long strideA, const __half *B, int ldb, long long strideB,
        const __half *beta, __half *C, int ldc, long long strideC, int batchCount);
/* One host descriptor and one host scalar pair per group. The device
   pointer arrays contain sum(group_size) addresses, in group order. */
cublasStatus_t cublasSgemmGroupedBatched(cublasHandle_t handle,
        const cublasOperation_t transa[], const cublasOperation_t transb[],
        const int m[], const int n[], const int k[], const float alpha[],
        const float *const A[], const int lda[], const float *const B[], const int ldb[],
        const float beta[], float *const C[], const int ldc[], int group_count, const int group_size[]);
cublasStatus_t cublasGemmGroupedBatchedEx(cublasHandle_t handle,
        const cublasOperation_t transa[], const cublasOperation_t transb[],
        const int m[], const int n[], const int k[], const void *alpha,
        const void *const A[], cudaDataType_t at, const int lda[],
        const void *const B[], cudaDataType_t bt, const int ldb[], const void *beta,
        void *const C[], cudaDataType_t ct, const int ldc[], int group_count,
        const int group_size[], cublasComputeType_t compute);
cublasStatus_t cublasSgemv_v2(cublasHandle_t handle, cublasOperation_t op,
        int m, int n, const float *alpha, const float *A, int lda, const float *x,
        int incx, const float *beta, float *y, int incy);
cublasStatus_t cublasSgemvBatched(cublasHandle_t handle, cublasOperation_t op,
        int m, int n, const float *alpha, const float *const A[], int lda,
        const float *const x[], int incx, const float *beta, float *const y[],
        int incy, int batchCount);
cublasStatus_t cublasSgemvStridedBatched(cublasHandle_t handle, cublasOperation_t op,
        int m, int n, const float *alpha, const float *A, int lda, long long strideA,
        const float *x, int incx, long long stridex, const float *beta,
        float *y, int incy, long long stridey, int batchCount);
cublasStatus_t cublasHSHgemvBatched(cublasHandle_t handle, cublasOperation_t op,
        int m, int n, const float *alpha, const __half *const A[], int lda,
        const __half *const x[], int incx, const float *beta, __half *const y[],
        int incy, int batchCount);
cublasStatus_t cublasHSHgemvStridedBatched(cublasHandle_t handle, cublasOperation_t op,
        int m, int n, const float *alpha, const __half *A, int lda, long long strideA,
        const __half *x, int incx, long long stridex, const float *beta,
        __half *y, int incy, long long stridey, int batchCount);
cublasStatus_t cublasHSSgemvBatched(cublasHandle_t handle, cublasOperation_t op,
        int m, int n, const float *alpha, const __half *const A[], int lda,
        const __half *const x[], int incx, const float *beta, float *const y[],
        int incy, int batchCount);
cublasStatus_t cublasHSSgemvStridedBatched(cublasHandle_t handle, cublasOperation_t op,
        int m, int n, const float *alpha, const __half *A, int lda, long long strideA,
        const __half *x, int incx, long long stridex, const float *beta,
        float *y, int incy, long long stridey, int batchCount);
cublasStatus_t cublasTSTgemvBatched(cublasHandle_t handle, cublasOperation_t op,
        int m, int n, const float *alpha, const __nv_bfloat16 *const A[], int lda,
        const __nv_bfloat16 *const x[], int incx, const float *beta, __nv_bfloat16 *const y[],
        int incy, int batchCount);
cublasStatus_t cublasTSTgemvStridedBatched(cublasHandle_t handle, cublasOperation_t op,
        int m, int n, const float *alpha, const __nv_bfloat16 *A, int lda, long long strideA,
        const __nv_bfloat16 *x, int incx, long long stridex, const float *beta,
        __nv_bfloat16 *y, int incy, long long stridey, int batchCount);
cublasStatus_t cublasTSSgemvBatched(cublasHandle_t handle, cublasOperation_t op,
        int m, int n, const float *alpha, const __nv_bfloat16 *const A[], int lda,
        const __nv_bfloat16 *const x[], int incx, const float *beta, float *const y[],
        int incy, int batchCount);
cublasStatus_t cublasTSSgemvStridedBatched(cublasHandle_t handle, cublasOperation_t op,
        int m, int n, const float *alpha, const __nv_bfloat16 *A, int lda, long long strideA,
        const __nv_bfloat16 *x, int incx, long long stridex, const float *beta,
        float *y, int incy, long long stridey, int batchCount);
cublasStatus_t cublasSgemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const float *alpha,
        const void *A, cudaDataType_t at, int lda, const void *B, cudaDataType_t bt, int ldb,
        const float *beta, void *C, cudaDataType_t ct, int ldc);
cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const void *alpha,
        const void *A, cudaDataType_t at, int lda, const void *B, cudaDataType_t bt, int ldb,
        const void *beta, void *C, cudaDataType_t ct, int ldc,
        cublasComputeType_t compute, cublasGemmAlgo_t algo);
cublasStatus_t cublasGemmBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const void *alpha,
        const void *const A[], cudaDataType_t at, int lda, const void *const B[], cudaDataType_t bt, int ldb,
        const void *beta, void *const C[], cudaDataType_t ct, int ldc, int count,
        cublasComputeType_t compute, cublasGemmAlgo_t algo);
cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const void *alpha,
        const void *A, cudaDataType_t at, int lda, long long sa,
        const void *B, cudaDataType_t bt, int ldb, long long sb,
        const void *beta, void *C, cudaDataType_t ct, int ldc, long long sc, int count,
        cublasComputeType_t compute, cublasGemmAlgo_t algo);

#define cublasSetStream cublasSetStream_v2
#define cublasGetStream cublasGetStream_v2
#define cublasSetPointerMode cublasSetPointerMode_v2
#define cublasGetPointerMode cublasGetPointerMode_v2
#define cublasCreate cublasCreate_v2
#define cublasDestroy cublasDestroy_v2
#define cublasSgemm cublasSgemm_v2
#define cublasSgemv cublasSgemv_v2

#ifdef __cplusplus
}
// Older C++ code uses cudaDataType for the compute argument.
inline cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const void *alpha,
        const void *A, cudaDataType_t at, int lda, const void *B, cudaDataType_t bt, int ldb,
        const void *beta, void *C, cudaDataType_t ct, int ldc,
        cudaDataType_t compute, cublasGemmAlgo_t algo) {
    if (compute != CUDA_R_32F) return CUBLAS_STATUS_NOT_SUPPORTED;
    return cublasGemmEx(h,ta,tb,m,n,k,alpha,A,at,lda,B,bt,ldb,beta,C,ct,ldc,
          CUBLAS_COMPUTE_32F,algo);
}
inline cublasStatus_t cublasGemmBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const void *alpha,
        const void *const A[], cudaDataType_t at, int lda, const void *const B[], cudaDataType_t bt, int ldb,
        const void *beta, void *const C[], cudaDataType_t ct, int ldc, int count,
        cudaDataType_t compute, cublasGemmAlgo_t algo) {
    if (compute != CUDA_R_32F) return CUBLAS_STATUS_NOT_SUPPORTED;
    return cublasGemmBatchedEx(h,ta,tb,m,n,k,alpha,A,at,lda,B,bt,ldb,beta,C,ct,ldc,count,
          CUBLAS_COMPUTE_32F,algo);
}
inline cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const void *alpha,
        const void *A, cudaDataType_t at, int lda, long long sa,
        const void *B, cudaDataType_t bt, int ldb, long long sb,
        const void *beta, void *C, cudaDataType_t ct, int ldc, long long sc, int count,
        cudaDataType_t compute, cublasGemmAlgo_t algo) {
    if (compute != CUDA_R_32F) return CUBLAS_STATUS_NOT_SUPPORTED;
    return cublasGemmStridedBatchedEx(h,ta,tb,m,n,k,alpha,A,at,lda,sa,B,bt,ldb,sb,beta,C,ct,ldc,sc,count,
          CUBLAS_COMPUTE_32F,algo);
}
#endif
#endif
