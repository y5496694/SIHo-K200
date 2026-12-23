// Share the staging registry, stream lifetime and submission lock with CUDA.
#include "k200_cudnn.h"
#include "dnn_executor.h"
#include <cstdio>
#include <exception>

namespace {
namespace dn {
using namespace k200dnn;
static thread_local char detail[384]{};
void error(const char *text) {
    std::snprintf(detail,sizeof(detail),"%s",text?text:"unknown failure");
}
void check(bool ok) { if (!ok) throw CUDNN_STATUS_BAD_PARAM; }
void support(bool ok) { if (!ok) throw CUDNN_STATUS_NOT_SUPPORTED; }
template<class F> cudnnStatus_t invoke(F fn) noexcept {
    detail[0]='\0';
    try {
        std::lock_guard<std::mutex> lock(gate);
        fn();
        return CUDNN_STATUS_SUCCESS;
    } catch (cudnnStatus_t status) { return status; }
    catch (const std::bad_alloc &) { return CUDNN_STATUS_ALLOC_FAILED; }
    catch (const std::exception &e) { error(e.what()); return CUDNN_STATUS_INTERNAL_ERROR; }
    catch (...) { return CUDNN_STATUS_INTERNAL_ERROR; }
}

struct Tensor {
    Shape shape;
    cudnnDataType_t type=CUDNN_DATA_FLOAT;
    cudnnTensorFormat_t layout=CUDNN_TENSOR_NCHW;
    cudaDataType_t storage() const {
        if(type==CUDNN_DATA_FLOAT) return CUDA_R_32F;
        return type==CUDNN_DATA_HALF ? CUDA_R_16F : CUDA_R_16BF;
    }
    size_t bytes() const { return unit(storage())*shape.count(); }
    bool reordered() const {
        return layout==CUDNN_TENSOR_NHWC && shape.c!=1 && shape.h*shape.w!=1;
    }
    // A contiguous strip of NHWC channels corresponds to the same pixel
    // on adjacent NCHW planes. Block by channel to avoid per-element division.
    static constexpr size_t block=32;
    template<class Fn> void strips(Fn visit) const {
        const size_t plane=size_t(shape.h)*shape.w,channels=shape.c;
        for(size_t base=0;base<size_t(shape.count());base+=plane*channels)
            for(size_t c=0;c<channels;c+=block) {
                const size_t len=std::min(block,channels-c);
                for(size_t pixel=0;pixel<plane;++pixel)
                    visit(base+c*plane+pixel,base+pixel*channels+c,plane,len);
            }
    }
};
struct Conv {
    Window window;
    cudnnMathType_t math=CUDNN_DEFAULT_MATH;
};
struct Pool {
    Window window;
    cudnnPoolingMode_t mode=CUDNN_POOLING_MAX;
    cudnnNanPropagation_t nan=CUDNN_NOT_PROPAGATE_NAN;
};
struct Act {
    cudnnActivationMode_t mode=CUDNN_ACTIVATION_IDENTITY;
    cudnnNanPropagation_t nan=CUDNN_NOT_PROPAGATE_NAN;
    double coef=0;
    bool ready=false;
    double swish_beta=1.;
};
template<class Kind> struct TensorOp {
    Kind op{};
    cudnnNanPropagation_t nan=CUDNN_NOT_PROPAGATE_NAN;
    bool ready=false;
};
struct Handle {
    int pd=0,mib=0;
    cudaStream_t stream=nullptr;
    std::unique_ptr<Executor> device;
    bool failed=false;
    Tensor filter;
    int filter_groups=0; // zero for the ordinary forward layout
    std::vector<unsigned char> snapshot;
    k200CudnnStats stats{};
};

template<class Token,class T> struct Registry {
    std::map<Token,T> entries;
    void create(Token *out) {
        check(out);
        *out=nullptr;
        auto key=reinterpret_cast<Token>(next_token++);
        entries.try_emplace(key);
        *out=key;
    }
    void destroy(Token token) {
        if (!entries.erase(token)) throw CUDNN_STATUS_BAD_PARAM;
    }
    T &operator()(Token token) {
        auto it=entries.find(token);
        check(it!=entries.end());
        return it->second;
    }
};
Registry<cudnnHandle_t,Handle> sessions;
Registry<cudnnTensorDescriptor_t,Tensor> tensors;
Registry<cudnnFilterDescriptor_t,Tensor> filters;
Registry<cudnnConvolutionDescriptor_t,Conv> convolutions;
Registry<cudnnActivationDescriptor_t,Act> activations;
Registry<cudnnPoolingDescriptor_t,Pool> pools;
Registry<cudnnOpTensorDescriptor_t,TensorOp<cudnnOpTensorOp_t>> tensor_ops;
Registry<cudnnReduceTensorDescriptor_t,TensorOp<cudnnReduceTensorOp_t>> reductions;

Handle &session(cudnnHandle_t h,bool stream_check=true) {
    auto it=sessions.entries.find(h);
    if(it==sessions.entries.end()) throw CUDNN_STATUS_NOT_INITIALIZED;
    auto &s=it->second;
    if(stream_check) check(valid_stream(s.stream));
    return s;
}
Tensor tensor(cudnnTensorDescriptor_t t) {
    const auto &v=tensors(t);
    check(v.shape.n);
    return v;
}
Tensor filter(cudnnFilterDescriptor_t t) {
    const auto &v=filters(t);
    check(v.shape.n);
    return v;
}
Act activation(cudnnActivationDescriptor_t t) {
    const auto &v=activations(t);
    check(v.ready);
    return v;
}
void shape_ok(Shape d) {
    size_t n=1;
    for (int dim:{d.n,d.c,d.h,d.w}) {
        check(dim>0);
        support(n<=max_elements/size_t(dim));
        n*=dim;
    }
}
void shape_out(Shape s,int *n,int *c,int *h,int *w) {
    check(n && c && h && w);
    *n=s.n; *c=s.c; *h=s.h; *w=s.w;
}
Shape strides(Tensor t) {
    const Shape s=t.shape;
    if(t.layout==CUDNN_TENSOR_NHWC)return {s.c*s.h*s.w,1,s.w*s.c,s.c};
    return {s.c*s.h*s.w,s.h*s.w,s.w,1};
}
Tensor dense(cudnnTensorFormat_t fmt,cudnnDataType_t type,Shape d,const int *stride=nullptr) {
    support(fmt==CUDNN_TENSOR_NCHW || fmt==CUDNN_TENSOR_NHWC);
    support(type==CUDNN_DATA_FLOAT || type==CUDNN_DATA_HALF || type==CUDNN_DATA_BFLOAT16);
    shape_ok(d);
    Tensor t{d,type,fmt};
    if(stride) {
        const Shape supplied{stride[0],stride[1],stride[2],stride[3]};
        if(!(strides(t)==supplied)) {
            t.layout=CUDNN_TENSOR_NHWC;
            support(strides(t)==supplied);
        }
    }
    return t;
}
Tensor bn_params(Tensor x,cudnnBatchNormMode_t mode) {
    support(mode==CUDNN_BATCHNORM_PER_ACTIVATION || mode==CUDNN_BATCHNORM_SPATIAL);
    x.type=CUDNN_DATA_FLOAT;
    x.shape.n=1;
    if(mode==CUDNN_BATCHNORM_SPATIAL) x.shape.h=x.shape.w=1;
    return x;
}
void check_nan(cudnnNanPropagation_t v) {
    check(v==CUDNN_PROPAGATE_NAN || v==CUDNN_NOT_PROPAGATE_NAN);
}
void set_conv(Conv &conv,int ph,int pw,int sh,int sw,int dh,int dw,
              cudnnConvolutionMode_t mode,cudnnDataType_t compute) {
    support(mode==CUDNN_CROSS_CORRELATION && compute==CUDNN_DATA_FLOAT);
    check(ph>=0 && pw>=0 && sh>0 && sw>0 && dh>0 && dw>0);
    support(ph<65536 && pw<65536 && sh<64 && sw<64 && dh<64 && dw<64);
    conv.window={0,0,ph,pw,sh,sw,dh,dw,conv.window.groups};
}
int spatial(int input,int kernel,int pad,int stride,int dilation) {
    const int64_t effective=int64_t(kernel-1)*dilation+1;
    const int64_t padded=input+int64_t(2)*pad;
    check(effective<=padded && pad<effective);
    return int((padded-effective)/stride+1);
}
Shape output(Shape x,int channels,Window w) {
    check(w.sh>0 && w.sw>0);
    Shape y{x.n,channels,spatial(x.h,w.kh,w.ph,w.sh,w.dh),spatial(x.w,w.kw,w.pw,w.sw,w.dw)};
    shape_ok(y);
    return y;
}
struct ConvSpec {
    Tensor x,w;
    Window window;
    Shape result;
};
ConvSpec geometry(cudnnTensorDescriptor_t x,cudnnFilterDescriptor_t w,cudnnConvolutionDescriptor_t c) {
    Tensor src=tensor(x),weight=filter(w);
    Window p=convolutions(c).window;
    check(src.type==weight.type && src.shape.c%p.groups==0 && weight.shape.n%p.groups==0 &&
          weight.shape.c==src.shape.c/p.groups);
    p.kh=weight.shape.h; p.kw=weight.shape.w;
    return {src,weight,p,output(src.shape,weight.shape.n,p)};
}
ConvSpec spec(cudnnTensorDescriptor_t x,cudnnFilterDescriptor_t w,cudnnConvolutionDescriptor_t c,
              cudnnTensorDescriptor_t y) {
    const auto conv=geometry(x,w,c);
    const auto dst=tensor(y);
    check(dst.shape==conv.result);
    support(dst.type==conv.x.type || dst.type==CUDNN_DATA_FLOAT);
    return conv;
}
constexpr auto algorithm=CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
void alg_ok(cudnnConvolutionFwdAlgo_t a) { support(a==algorithm); }
} // namespace dn
} // namespace

#define DNN_CALL(...) return dn::invoke([&]{ using namespace dn; __VA_ARGS__; })
extern "C" {
const char *k200CudnnLastError() {return dn::detail;}
const char *cudnnGetErrorString(cudnnStatus_t rc) {
    switch(rc) {
    case CUDNN_STATUS_SUCCESS:return "CUDNN_STATUS_SUCCESS";
    case CUDNN_STATUS_NOT_INITIALIZED:return "CUDNN_STATUS_NOT_INITIALIZED";
    case CUDNN_STATUS_ALLOC_FAILED:return "CUDNN_STATUS_ALLOC_FAILED";
    case CUDNN_STATUS_BAD_PARAM:return "CUDNN_STATUS_BAD_PARAM";
    case CUDNN_STATUS_INTERNAL_ERROR:return "CUDNN_STATUS_INTERNAL_ERROR";
    case CUDNN_STATUS_INVALID_VALUE:return "CUDNN_STATUS_INVALID_VALUE";
    case CUDNN_STATUS_ARCH_MISMATCH:return "CUDNN_STATUS_ARCH_MISMATCH";
    case CUDNN_STATUS_MAPPING_ERROR:return "CUDNN_STATUS_MAPPING_ERROR";
    case CUDNN_STATUS_EXECUTION_FAILED:return "CUDNN_STATUS_EXECUTION_FAILED";
    case CUDNN_STATUS_NOT_SUPPORTED:return "CUDNN_STATUS_NOT_SUPPORTED";
    default:return "CUDNN_STATUS_UNKNOWN";
    }
}
cudnnStatus_t cudnnCreate(cudnnHandle_t *out) {
    DNN_CALL(check(out); *out=nullptr; int mib=cache_budget(); check(mib>=0);
             sessions.create(out); session(*out).mib=mib);
}
cudnnStatus_t cudnnDestroy(cudnnHandle_t h) {
    DNN_CALL(session(h,false); sessions.destroy(h));
}
cudnnStatus_t cudnnSetStream(cudnnHandle_t h,cudaStream_t stream) {
    DNN_CALL(auto &s=session(h,false); check(valid_stream(stream)); s.stream=stream);
}
cudnnStatus_t cudnnGetStream(cudnnHandle_t h,cudaStream_t *out) {
    DNN_CALL(check(out); *out=session(h).stream);
}
cudnnStatus_t k200CudnnSetWeightCache(cudnnHandle_t h,int mib) {
    DNN_CALL(auto &s=session(h); check(!s.device && mib>=0 && mib<=512); s.mib=mib);
}
cudnnStatus_t k200CudnnSetDevice(cudnnHandle_t h,int pd) {
    DNN_CALL(auto &s=session(h); check(!s.device && (pd==0 || pd==1)); s.pd=pd);
}
cudnnStatus_t k200CudnnGetStats(cudnnHandle_t h,k200CudnnStats *out) {
    DNN_CALL(check(out); *out=session(h,false).stats);
}

#define DNN_DESCRIPTOR(Name,registry) \
cudnnStatus_t cudnnCreate##Name##Descriptor(cudnn##Name##Descriptor_t *desc) { \
    DNN_CALL(registry.create(desc)); \
} \
cudnnStatus_t cudnnDestroy##Name##Descriptor(cudnn##Name##Descriptor_t desc) { \
    DNN_CALL(registry.destroy(desc)); \
}
DNN_DESCRIPTOR(Tensor,tensors)
DNN_DESCRIPTOR(Filter,filters)
DNN_DESCRIPTOR(Activation,activations)
DNN_DESCRIPTOR(Convolution,convolutions)
DNN_DESCRIPTOR(Pooling,pools)
DNN_DESCRIPTOR(OpTensor,tensor_ops)
DNN_DESCRIPTOR(ReduceTensor,reductions)
#undef DNN_DESCRIPTOR

cudnnStatus_t cudnnSetTensor4dDescriptor(cudnnTensorDescriptor_t t,cudnnTensorFormat_t fmt,
                                        cudnnDataType_t type,int n,int c,int h,int w) {
    DNN_CALL(tensors(t)=dense(fmt,type,{n,c,h,w}));
}
cudnnStatus_t cudnnSetTensor4dDescriptorEx(cudnnTensorDescriptor_t t,cudnnDataType_t type,
        int n,int c,int h,int w,int ns,int cs,int hs,int ws) {
    DNN_CALL(const int stride[]={ns,cs,hs,ws}; tensors(t)=dense(CUDNN_TENSOR_NCHW,type,{n,c,h,w},stride));
}
cudnnStatus_t cudnnSetTensorNdDescriptor(cudnnTensorDescriptor_t t,cudnnDataType_t type,
        int rank,const int *a,const int *stride) {
    DNN_CALL(support(rank==4); check(a && stride);
             tensors(t)=dense(CUDNN_TENSOR_NCHW,type,{a[0],a[1],a[2],a[3]},stride));
}
cudnnStatus_t cudnnGetTensor4dDescriptor(cudnnTensorDescriptor_t t,cudnnDataType_t *type,
        int *n,int *c,int *h,int *w,int *ns,int *cs,int *hs,int *ws) {
    DNN_CALL(auto v=tensor(t); check(type && ns && cs && hs && ws);
             shape_out(v.shape,n,c,h,w); shape_out(strides(v),ns,cs,hs,ws); *type=v.type);
}
cudnnStatus_t cudnnGetTensorNdDescriptor(cudnnTensorDescriptor_t t,int cap,cudnnDataType_t *type,
                                        int *rank,int *a,int *s) {
    DNN_CALL(auto v=tensor(t); check(cap>=4 && rank && type && a && s);
             shape_out(v.shape,a,a+1,a+2,a+3); shape_out(strides(v),s,s+1,s+2,s+3);
             *type=v.type; *rank=4);
}
cudnnStatus_t cudnnGetTensorSizeInBytes(cudnnTensorDescriptor_t t,size_t *bytes) {
    DNN_CALL(check(bytes); *bytes=tensor(t).bytes());
}
cudnnStatus_t cudnnSetFilter4dDescriptor(cudnnFilterDescriptor_t t,cudnnDataType_t type,
        cudnnTensorFormat_t fmt,int k,int c,int h,int w) {
    DNN_CALL(filters(t)=dense(fmt,type,{k,c,h,w}));
}
cudnnStatus_t cudnnSetFilterNdDescriptor(cudnnFilterDescriptor_t t,cudnnDataType_t type,
        cudnnTensorFormat_t fmt,int rank,const int *a) {
    DNN_CALL(support(rank==4); check(a); filters(t)=dense(fmt,type,{a[0],a[1],a[2],a[3]}));
}
cudnnStatus_t cudnnGetFilter4dDescriptor(cudnnFilterDescriptor_t t,cudnnDataType_t *type,
        cudnnTensorFormat_t *fmt,int *k,int *c,int *h,int *w) {
    DNN_CALL(auto v=filter(t); check(fmt && type); shape_out(v.shape,k,c,h,w);
             *type=v.type; *fmt=v.layout);
}
cudnnStatus_t cudnnGetFilterNdDescriptor(cudnnFilterDescriptor_t t,int cap,cudnnDataType_t *type,
        cudnnTensorFormat_t *fmt,int *rank,int *a) {
    DNN_CALL(auto v=filter(t); check(cap>=4 && fmt && type && rank && a);
             shape_out(v.shape,a,a+1,a+2,a+3); *type=v.type; *fmt=v.layout; *rank=4);
}
cudnnStatus_t cudnnGetFilterSizeInBytes(cudnnFilterDescriptor_t t,size_t *bytes) {
    DNN_CALL(check(bytes); *bytes=filter(t).bytes());
}

#include "dnn_descriptors.inc"
} // extern "C"

#include "dnn_forward.inc"
#include "dnn_backward.inc"
#include "dnn_tensor_ops.inc"
#undef DNN_CALL
