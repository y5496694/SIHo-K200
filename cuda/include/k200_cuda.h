#ifndef K200_CUDA_EXTRAS_H
#define K200_CUDA_EXTRAS_H
#include <stdint.h>
#include "cublas_v2.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Optional extensions. Configure the per-handle budget before the first GEMM. */
typedef struct {
    uint64_t mm_calls, bmm_calls, uploaded, downloaded, hits, resident;
} k200CudaStats;
cublasStatus_t k200CudaSetWeightCache(cublasHandle_t handle, int mib_per_pd);
cublasStatus_t k200CudaGetStats(cublasHandle_t handle, k200CudaStats *stats);

#ifdef __cplusplus
}
#endif
#endif
