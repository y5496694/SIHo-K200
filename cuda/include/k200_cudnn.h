#ifndef K200_CUDNN_EXTRAS_H
#define K200_CUDNN_EXTRAS_H
#include <stdint.h>
#include "cudnn.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Counts successful synchronous requests only. All sizes are bytes. */
typedef struct {
    uint64_t calls, convolutions, kernels, uploaded, downloaded;
    uint64_t filter_hits, cached_filter_bytes, reserved_bytes;
} k200CudnnStats;
cudnnStatus_t k200CudnnSetDevice(cudnnHandle_t handle, int pd);
cudnnStatus_t k200CudnnSetWeightCache(cudnnHandle_t handle, int mib);
cudnnStatus_t k200CudnnGetStats(cudnnHandle_t handle, k200CudnnStats *stats);
const char *k200CudnnLastError(void);
#ifdef __cplusplus
}
#endif
#endif
