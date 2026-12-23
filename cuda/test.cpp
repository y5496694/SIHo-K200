// Compile unchanged as host C++ with the opt-in CUDA headers.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
    std::exit(1); } } while (0)

struct Device {
    float *p;
    explicit Device(const std::vector<float>& v) {
        CHECK(cudaMalloc(&p, sizeof(float)*v.size()) == cudaSuccess);
        CHECK(cudaMemcpy(p, v.data(), sizeof(float)*v.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    }
    ~Device() { CHECK(cudaFree(p) == cudaSuccess); }
};

void gemm(cublasHandle_t handle, cublasOperation_t ta, cublasOperation_t tb,
          int m, int n, int k, int pad) {
    const bool transpose_a = ta != CUBLAS_OP_N, transpose_b = tb != CUBLAS_OP_N;
    const int lda = (transpose_a ? k : m) + pad;
    const int ldb = (transpose_b ? n : k) + pad;
    const int ldc = m + pad;
    const float alpha = pad ? -0.75f : 1.0f;
    const float beta = pad ? 0.5f : 0.0f;
    std::vector<float> a(lda * (transpose_a ? m : k), 71.0f);
    std::vector<float> b(ldb * (transpose_b ? k : n), -31.0f);
    std::vector<float> c(ldc * n + 1, 99.0f);
    auto A = [&](int i, int l) -> float & {return a[transpose_a ? i*lda+l : l*lda+i];};
    auto B = [&](int l, int j) -> float & {return b[transpose_b ? l*ldb+j : j*ldb+l];};
    for (int l = 0; l < k; ++l) {
        for (int i = 0; i < m; ++i)
            A(i,l) = (i * 5 + l * 3) % 11 < 3 ? ((i+l)%2 ? 1.0f : -1.0f) : 0.0f;
        for (int j = 0; j < n; ++j)
            B(l,j) = (l * 7 + j * 2) % 13 < 4 ? ((j+l)%3 ? 1.0f : -1.0f) : 0.0f;
    }
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            c[j*ldc+i+1] = beta ? float((i+3*j)%9-4) : std::numeric_limits<float>::quiet_NaN();
    auto expected = c;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            float sum = 0;
            for (int l = 0; l < k; ++l) sum += A(i,l) * B(l,j);
            float &out = expected[j*ldc+i+1];
            out = alpha * sum + (beta ? beta * out : 0.0f);
        }

    Device da(a), db(b), dc(c);
    CHECK(cublasSgemm(handle, ta, tb, m, n, k, &alpha, da.p, lda, db.p, ldb,
                      &beta, dc.p+1, ldc) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(cudaMemcpy(c.data(), dc.p, sizeof(float)*c.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    double err = 0, ref = 0;
    for (size_t j = 0; j < c.size(); ++j) {
        CHECK(std::isfinite(c[j]));
        if (!j || (j-1) % ldc >= size_t(m)) CHECK(c[j] == expected[j]);
        else {
            const double delta = c[j] - expected[j];
            err += delta*delta;
            ref += double(expected[j])*expected[j];
        }
    }
    const double rel = std::sqrt(err/std::max(ref, 1e-30));
    std::printf("op=%d,%d m=%d n=%d k=%d pad=%d relative_L2=%.9g\n", ta, tb, m, n, k, pad, rel);
    CHECK(rel <= 2e-4);
}

void validate(cublasHandle_t h) {
    const auto N = CUBLAS_OP_N;
    const float zero = 0.0f, one = 1.0f, two = 2.0f;
    Device d({1, 2, 3, 4, 5, 6, 7, 8});
    float v[8] = {};
    CHECK(cudaFree(nullptr) == cudaSuccess);
    CHECK(cudaFree(d.p+1) == cudaErrorInvalidDevicePointer);
    CHECK(cudaMemset(d.p+7, 0, 8) == cudaErrorInvalidValue);
    CHECK(cudaMemcpy(d.p, v, 36, cudaMemcpyHostToDevice) != cudaSuccess);
    CHECK(cudaMemcpy(v, d.p+1, 32, cudaMemcpyDeviceToHost) != cudaSuccess);
    CHECK(cudaMemcpy(v, d.p, 4, cudaMemcpyHostToDevice) == cudaErrorInvalidMemcpyDirection);
    CHECK(cudaMemcpy(d.p, d.p+1, 8, cudaMemcpyDeviceToDevice) == cudaErrorInvalidValue);
    CHECK(cudaMemset(d.p+4, 0, 16) == cudaSuccess);
    CHECK(cudaMemcpy(d.p+4, d.p, 16, cudaMemcpyDeviceToDevice) == cudaSuccess);
    CHECK(cublasSgemm(h, N,N, 2,2,2, &one,d.p,1,d.p,2,&zero,d.p+4,2) == CUBLAS_STATUS_INVALID_VALUE);
    CHECK(cublasSgemm(h, N,N, 2,2,2, &one,d.p,2,d.p,2,&zero,d.p+5,2) == CUBLAS_STATUS_INVALID_VALUE);
    CHECK(cublasSgemm(h, N,N, 2,2,2, &one,v,2,d.p,2,&zero,d.p+4,2) == CUBLAS_STATUS_INVALID_VALUE);
    CHECK(cublasSgemm(h, N,N, 2,2,2, &one,d.p,2,d.p,2,&zero,d.p,2) == CUBLAS_STATUS_INVALID_VALUE);
    CHECK(cublasSgemm(h, N,N, 2,2,2, d.p,d.p,2,d.p,2,&zero,d.p+4,2) == CUBLAS_STATUS_INVALID_VALUE);
    CHECK(cublasSgemm(h, N,N, 2,2,0, nullptr,nullptr,2,nullptr,1,&two,d.p,2) == CUBLAS_STATUS_SUCCESS);
    CHECK(cublasSgemm(h, N,N, 2,2,2, &zero,nullptr,2,nullptr,2,&zero,d.p+4,2) == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(v,d.p,sizeof(v),cudaMemcpyDefault) == cudaSuccess);
    for (int i = 0; i < 8; ++i) CHECK(v[i] == (i < 4 ? 2*(i+1) : 0));
}

struct DevicePointers {
    float **p;
    DevicePointers(float *a, float *b) {
        float *host[] = {a,b};
        CHECK(cudaMalloc(&p, sizeof(host)) == cudaSuccess);
        CHECK(cudaMemcpy(p,host,sizeof(host),cudaMemcpyHostToDevice) == cudaSuccess);
    }
    ~DevicePointers() { CHECK(cudaFree(p) == cudaSuccess); }
};

void batch_and_gemv(cublasHandle_t h) {
    constexpr int m=64, n=64, k=128;
    constexpr auto T=CUBLAS_OP_T, N=CUBLAS_OP_N;
    const float one=1.0f, zero=0.0f;
    std::vector<float> a(2*m*k), b(2*n*k), c(2*m*n, 19);
    for (int i=0; i<m; ++i) {
        a[i*k+i] = 1.0f;
        a[(m+i)*k+i+1] = -1.0f;
    }
    for (int j=0; j<2*n; ++j)
        for (int l=0; l<k; ++l)
            b[j*k+l] = float((j*2+l)%3 - 1);
    Device da(a), db(b), dc(c);
    auto readback = [&] {
        CHECK(cudaMemcpy(c.data(),dc.p,c.size()*4,cudaMemcpyDeviceToHost) == cudaSuccess);
    };
    // Reject overlapping outputs and overflowing offsets before touching any C.
    CHECK(cublasSgemmStridedBatched(h,T,N,m,n,k,&one,da.p,k,0,db.p,k,n*k,&zero,
          dc.p,m,m*n-1,2) == CUBLAS_STATUS_INVALID_VALUE);
    CHECK(cublasSgemmStridedBatched(h,T,N,m,n,k,&one,da.p,k,0,db.p,k,
          std::numeric_limits<long long>::max(),&zero,dc.p,m,m*n,2) == CUBLAS_STATUS_INVALID_VALUE);
    readback();
    for (float value : c) CHECK(value == 19);
    // Shared A in compact strided batches is executed as one GEMM.
    CHECK(cublasSgemmStridedBatched(h,T,N,m,n,k,&one,da.p,k,0,db.p,k,n*k,&zero,
          dc.p,m,m*n,2) == CUBLAS_STATUS_SUCCESS);
    readback();
    for (int j=0; j<2*n; ++j)
        for (int i=0; i<m; ++i)
            CHECK(std::abs(c[j*m+i] - b[j*k+i]) < 2e-4f);
    // Different A per job. Reverse B by using device-resident pointer arrays.
    DevicePointers pa(da.p,da.p+m*k), pb(db.p+n*k,db.p), pc(dc.p,dc.p+m*n);
    DevicePointers overlap_c(dc.p,dc.p);
    CHECK(cublasSgemmBatched(h,T,N,m,n,k,&one,pa.p,k,pb.p,k,&zero,overlap_c.p,m,2)
          == CUBLAS_STATUS_INVALID_VALUE);
    CHECK(cublasSgemmBatched(h,T,N,m,n,k,&one,pa.p,k,pb.p,k,&zero,pc.p,m,2)
          == CUBLAS_STATUS_SUCCESS);
    readback();
    for (int j=0; j<n; ++j)
        for (int i=0; i<m; ++i) {
            CHECK(std::abs(c[j*m+i] - b[(j+n)*k+i]) < 2e-4f);
            CHECK(std::abs(c[(j+n)*m+i] + b[j*k+i+1]) < 2e-4f);
        }
    std::vector<float> x(2*k, 17), y(3*m, -4);
    for (int l=0; l<k; ++l) x[2*l] = float(l%3 - 1);
    Device dx(x), dy(y);
    CHECK(cublasSgemv(h,T,k,m,&one,da.p,k,dx.p,3,&zero,dy.p,3)
          == CUBLAS_STATUS_INVALID_VALUE);
    CHECK(cublasSgemv(h,T,k,m,&one,da.p,k,dx.p,-2,&one,dy.p,3)
          == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaMemcpy(y.data(),dy.p,y.size()*4,cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i=0; i<m; ++i) {
        CHECK(std::abs(y[3*i] - (x[2*(k-1-i)] - 4)) < 2e-4f);
        CHECK(y[3*i+1] == -4 && y[3*i+2] == -4);
    }
    std::puts("shared strided batch, pointer batch and signed-stride GEMV passed");
}

int main() {
    cublasHandle_t handle;
    CHECK(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    validate(handle);
    batch_and_gemv(handle);
    gemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, 64, 128, 128, 0);
    gemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 64, 128, 128, 3);
    gemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, 64, 128, 128, 5);
    gemm(handle, CUBLAS_OP_C, CUBLAS_OP_T, 64, 128, 128, 1);
#ifdef CPU_TEST_ONLY
    for (auto ta : {CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_C})
        for (auto tb : {CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_C})
            gemm(handle, ta, tb, 35, 19, 71, 2);
    std::puts("CPU mock checks passed");
#else
    std::puts("K200 CUDA source subset checks passed");
#endif
    CHECK(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    return 0;
}
