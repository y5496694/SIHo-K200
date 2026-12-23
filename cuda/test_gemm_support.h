#pragma once
#include "test_support.h"

namespace {
struct Handle {
    cublasHandle_t h{};
    explicit Handle(int cache_mib=0) {
        BLAS(cublasCreate(&h));
        BLAS(k200CudaSetWeightCache(h,cache_mib));
    }
    Handle(const Handle &)=delete;
    ~Handle() { BLAS(cublasDestroy(h)); }
    k200CudaStats stats() const {
        k200CudaStats s{};
        BLAS(k200CudaGetStats(h,&s));
        return s;
    }
};

template<class D> std::vector<D> values(size_t count,unsigned state) {
    std::vector<D> vec(count);
    for (auto &x:vec) {
        state=state*1664525u+1013904223u;
        x=D(float(int(state>>24)-128)/128.f);
    }
    return vec;
}

template<class D> struct Reference {
    std::vector<double> output;
    std::vector<unsigned char> used;
    explicit Reference(const std::vector<D> &c):output(c.size()),used(c.size()) {
        for (size_t i=0; i<c.size(); ++i) output[i]=float(c[i]);
    }
    template<class Left,class Right> void add(cublasOperation_t ta,cublasOperation_t tb,int m,int n,int k,
             float alpha,const Left *a,int lda,const Right *b,int ldb,float beta,
             std::vector<D> &c,int offset,int ldc) {
        for (int j=0; j<n; ++j) for (int i=0; i<m; ++i) {
            double sum=0;
            for (int l=0; l<k; ++l)
                sum+=double(float(a[ta==N ? l*lda+i : i*lda+l]))*
                           float(b[tb==N ? j*ldb+l : l*ldb+j]);
            const int at=offset+j*ldc+i;
            CHECK(!used[at]);
            used[at]=1;
            output[at]=alpha*sum+beta*output[at];
            if (!beta) c[at]=D(std::numeric_limits<float>::quiet_NaN());
        }
    }
    double check(const Device<D> &c,int stride) const {
        const auto actual=c.read();
        double worst=0.;
        for (int off=0; off<int(actual.size()); off+=stride) {
            double energy=0,delta=0;
            for (int i=off; i<off+stride; ++i) {
                const double x=float(actual[i]), y=output[i];
                CHECK(std::isfinite(x));
                if (!used[i]) { CHECK(x==y); continue; }
                energy+=y*y;
                delta+=(x-y)*(x-y);
            }
            CHECK(energy>0);
            worst=std::max(worst,std::sqrt(delta/energy));
        }
        constexpr double tolerance=dtype<D>()==F ? .0003 : dtype<D>()==H ? .0011 : .008;
        CHECK(worst<tolerance);
        return worst;
    }
};
} // namespace
