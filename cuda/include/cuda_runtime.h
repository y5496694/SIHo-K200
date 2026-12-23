#ifndef K200_CUDA_RUNTIME_H
#define K200_CUDA_RUNTIME_H
#include "cuda_runtime_api.h"
#ifdef __cplusplus
namespace k200_staging {
template<class T, class F> inline cudaError_t typed_alloc(T **ptr, F fn) {
    if (!ptr) return fn(nullptr);
    void *tmp = nullptr;
    const cudaError_t rc = fn(&tmp);
    *ptr = static_cast<T *>(tmp);
    return rc;
}
}
template<class T> inline cudaError_t cudaMalloc(T **ptr, size_t bytes) {
    return k200_staging::typed_alloc(ptr, [=](void **p) { return cudaMalloc(p, bytes); });
}
template<class T> inline cudaError_t cudaMallocAsync(T **ptr, size_t bytes, cudaStream_t stream) {
    return k200_staging::typed_alloc(ptr, [=](void **p) { return cudaMallocAsync(p, bytes, stream); });
}
template<class T> inline cudaError_t cudaMallocPitch(T **ptr, size_t *pitch, size_t width, size_t height) {
    return k200_staging::typed_alloc(ptr, [=](void **p) { return cudaMallocPitch(p, pitch, width, height); });
}
template<class T> inline cudaError_t cudaMallocHost(T **ptr, size_t bytes) {
    return k200_staging::typed_alloc(ptr, [=](void **p) { return cudaMallocHost(p, bytes); });
}
template<class T> inline cudaError_t cudaHostAlloc(T **ptr, size_t bytes, unsigned flags) {
    return k200_staging::typed_alloc(ptr, [=](void **p) { return cudaHostAlloc(p, bytes, flags); });
}
#endif
#endif
