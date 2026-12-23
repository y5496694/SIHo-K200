/* Existing C and C++ clients can keep their own storage type aliases. */
typedef unsigned short half;
typedef unsigned short nv_bfloat16;
#include <cublas_v2.h>
#include <cublasLt.h>
#include <k200_cuda.h>

/* Both mixed-precision APIs must accept pointers to incomplete types. */
cublasStatus_t project_opaque(cublasHandle_t h, const __half *a, const __half *x,
                             const __nv_bfloat16 *b, const __nv_bfloat16 *z, float *y) {
    const float one=1.f, zero=0.f;
    cublasStatus_t rc=cublasHSSgemvStridedBatched(h,CUBLAS_OP_N,4,4,&one,a,4,0,
                                                 x,1,4,&zero,y,1,4,2);
    if (rc!=CUBLAS_STATUS_SUCCESS) return rc;
    return cublasTSSgemvStridedBatched(h,CUBLAS_OP_N,4,4,&one,b,4,0,z,1,4,&one,y,1,4,2);
}
