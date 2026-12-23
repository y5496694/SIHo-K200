#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <k200_cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <type_traits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr,"%s:%d: %s failed\n",__FILE__,__LINE__,#expr); \
    std::exit(1); } } while (0)
#define CUDA(expr) CHECK((expr)==cudaSuccess)
#define BLAS(expr) CHECK((expr)==CUBLAS_STATUS_SUCCESS)

constexpr auto N=CUBLAS_OP_N, T=CUBLAS_OP_T, X=CUBLAS_OP_C;
constexpr auto F=CUDA_R_32F, H=CUDA_R_16F, BF=CUDA_R_16BF;
constexpr auto ACC=CUBLAS_COMPUTE_32F;
constexpr auto ALGO=CUBLAS_GEMM_DEFAULT;

template<class T> struct Device {
    T *p=nullptr;
    size_t count;
    explicit Device(size_t n):count(n) { CUDA(cudaMalloc(&p,n*sizeof(T))); }
    explicit Device(const std::vector<T> &v):Device(v.size()) {
        CUDA(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    Device(const Device&)=delete;
    ~Device() { CUDA(cudaFree(p)); }
    std::vector<T> read() const {
        std::vector<T> out(count);
        CUDA(cudaMemcpy(out.data(),p,out.size()*sizeof(T),cudaMemcpyDeviceToHost));
        return out;
    }
};
template<typename T> constexpr cudaDataType_t dtype() {
    if constexpr (std::is_same<T,half>::value) return H;
    if constexpr (std::is_same<T,nv_bfloat16>::value) return BF;
    if constexpr (std::is_same<T,int8_t>::value) return CUDA_R_8I;
    if constexpr (std::is_same<T,__nv_fp8_e4m3>::value) return CUDA_R_8F_E4M3;
    if constexpr (std::is_same<T,__nv_fp8_e5m2>::value) return CUDA_R_8F_E5M2;
    return F;
}
