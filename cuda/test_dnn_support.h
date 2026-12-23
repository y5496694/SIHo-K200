#pragma once
// Direct CPU references are confined to this executable.
#include "test_support.h"
#include <cudnn.h>
#include <k200_cudnn.h>
#include <chrono>
#include <climits>
#include <random>
#ifdef CPU_TEST_ONLY
#include "dnn_executor.h"
#endif

#define DNN(call) do { auto rc_=(call); if(rc_!=CUDNN_STATUS_SUCCESS){ \
    std::fprintf(stderr,"%s:%d: %s failed: %s %s\n",__FILE__,__LINE__,#call, \
                 cudnnGetErrorString(rc_),k200CudnnLastError());std::exit(1); } } while(0)
#define BAD(call) CHECK((call)==CUDNN_STATUS_BAD_PARAM)
#define NO(call) CHECK((call)==CUDNN_STATUS_NOT_SUPPORTED)

namespace {
constexpr auto fp32=CUDNN_DATA_FLOAT;
constexpr auto nchw=CUDNN_TENSOR_NCHW;
constexpr auto corr=CUDNN_CROSS_CORRELATION;
constexpr auto alg=CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
constexpr auto ignore_nan=CUDNN_NOT_PROPAGATE_NAN;
constexpr float one=1.f,zero=0.f,alpha=.75f,beta=-.5f;
bool diagnose=false;
int mismatches=0;

template<class T,auto create,auto destroy> struct Resource {
    T value{};
    Resource(){DNN(create(&value));}
    Resource(const Resource&)=delete;
    ~Resource(){DNN(destroy(value));}
    operator T()const{return value;}
};
using Session=Resource<cudnnHandle_t,cudnnCreate,cudnnDestroy>;
using Tensor=Resource<cudnnTensorDescriptor_t,cudnnCreateTensorDescriptor,cudnnDestroyTensorDescriptor>;
using Filter=Resource<cudnnFilterDescriptor_t,cudnnCreateFilterDescriptor,cudnnDestroyFilterDescriptor>;
using Conv=Resource<cudnnConvolutionDescriptor_t,cudnnCreateConvolutionDescriptor,cudnnDestroyConvolutionDescriptor>;
using Act=Resource<cudnnActivationDescriptor_t,cudnnCreateActivationDescriptor,cudnnDestroyActivationDescriptor>;
using Pool=Resource<cudnnPoolingDescriptor_t,cudnnCreatePoolingDescriptor,cudnnDestroyPoolingDescriptor>;

template<class T> constexpr cudnnDataType_t storage() {
    if constexpr(std::is_same_v<T,float>)return fp32;
    if constexpr(std::is_same_v<T,half>)return CUDNN_DATA_HALF;
    return CUDNN_DATA_BFLOAT16;
}
template<class T=float> std::vector<T> random_values(size_t count,int seed) {
    std::minstd_rand rng(seed);
    std::vector<T> data(count);
    for(auto &v:data) v=T((int(rng()%2049)-1024)/2048.f);
    return data;
}
template<class T> double compare(const std::vector<T> &actual,const std::vector<float> &expected,
                                double tol=.0015,const char *label=nullptr) {
    CHECK(actual.size()==expected.size());
    double error=0,base=0,peak=0;
    size_t worst=0;
    for(size_t i=0;i<actual.size();++i) {
        const double a=float(actual[i]),b=expected[i];
        CHECK(std::isfinite(a) && std::isfinite(b));
        base+=b*b; error+=(a-b)*(a-b);
        if (std::abs(a-b)>peak) { peak=std::abs(a-b); worst=i; }
    }
    double rel=std::sqrt(error/std::max(base,1.e-30));
    if ((diagnose && label) || rel>tol)
        std::printf("%s relative_L2=%.9g tol=%.9g peak=%.9g i=%zu got=%.9g ref=%.9g\n",
            label?label:"comparison",rel,tol,peak,worst,double(float(actual[worst])),double(expected[worst]));
    if(rel>tol) { ++mismatches; CHECK(diagnose); }
    return rel;
}
k200CudnnStats stats(cudnnHandle_t h) {
    k200CudnnStats v{};
    DNN(k200CudnnGetStats(h,&v));
    return v;
}
struct Case {
    const char *name;
    int n,c,h,w,f,kh,kw,ph,pw,sh,sw,dh,dw,groups;
    int oh()const{return (h+2*ph-1-(kh-1)*dh)/sh+1;}
    int ow()const{return (w+2*pw-1-(kw-1)*dw)/sw+1;}
    int inputs()const{return n*c*h*w;}
    int weights()const{return f*(c/groups)*kh*kw;}
    int outputs()const{return n*f*oh()*ow();}
};
} // namespace
