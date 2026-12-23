// Independent logical-coordinate references. Only test executables contain
// this host arithmetic. Production always submits to the selected K200 PD.
#include "test_support.h"
#include <k200_cudnn.h>
#include <cstdint>
#ifdef CPU_TEST_ONLY
#include "dnn_executor.h"
#endif

#define DNN(call) do { auto rc_=(call); if(rc_!=CUDNN_STATUS_SUCCESS){ \
    std::fprintf(stderr,"%s:%d: %s failed: %s %s\n",__FILE__,__LINE__,#call, \
                 cudnnGetErrorString(rc_),k200CudnnLastError());std::exit(1); } } while(0)
#define BAD(call) CHECK((call)==CUDNN_STATUS_BAD_PARAM)
#define NO(call) CHECK((call)==CUDNN_STATUS_NOT_SUPPORTED)
namespace {
constexpr auto f32=CUDNN_DATA_FLOAT;
constexpr auto nchw=CUDNN_TENSOR_NCHW,nhwc=CUDNN_TENSOR_NHWC;
constexpr auto propagate=CUDNN_PROPAGATE_NAN,ignore_nan=CUDNN_NOT_PROPAGATE_NAN;
constexpr auto no_index=CUDNN_REDUCE_TENSOR_NO_INDICES;
constexpr auto u32=CUDNN_32BIT_INDICES;
constexpr float one=1.f,zero=0.f;
constexpr float poison=std::numeric_limits<float>::quiet_NaN();
constexpr cudnnReduceTensorOp_t methods[]={CUDNN_REDUCE_TENSOR_ADD,CUDNN_REDUCE_TENSOR_AVG,
    CUDNN_REDUCE_TENSOR_MIN,CUDNN_REDUCE_TENSOR_MAX,CUDNN_REDUCE_TENSOR_AMAX,
    CUDNN_REDUCE_TENSOR_NORM1,CUDNN_REDUCE_TENSOR_NORM2};
double worst=0;
uint64_t comparisons=0;

template<class T,auto create,auto destroy> struct Resource {
    T value{};
    Resource() { DNN(create(&value)); }
    Resource(const Resource&)=delete;
    ~Resource() { DNN(destroy(value)); }
    operator T()const { return value; }
};
using Session=Resource<cudnnHandle_t,cudnnCreate,cudnnDestroy>;
using Tensor=Resource<cudnnTensorDescriptor_t,cudnnCreateTensorDescriptor,cudnnDestroyTensorDescriptor>;
using Op=Resource<cudnnOpTensorDescriptor_t,cudnnCreateOpTensorDescriptor,cudnnDestroyOpTensorDescriptor>;
using Reduce=Resource<cudnnReduceTensorDescriptor_t,cudnnCreateReduceTensorDescriptor,cudnnDestroyReduceTensorDescriptor>;
template<class T> constexpr cudnnDataType_t storage() {
    if constexpr(std::is_same_v<T,float>) return f32;
    if constexpr(std::is_same_v<T,half>) return CUDNN_DATA_HALF;
    return CUDNN_DATA_BFLOAT16;
}
k200CudnnStats stats(cudnnHandle_t h) {
    k200CudnnStats v{};
    DNN(k200CudnnGetStats(h,&v));
    return v;
}
void transfers(cudnnHandle_t h,k200CudnnStats before,int in,int out,int launches) {
    const auto after=stats(h);
    CHECK(after.calls-before.calls==1 && after.kernels-before.kernels==uint64_t(launches));
    CHECK(after.uploaded-before.uploaded==4ull*in && after.downloaded-before.downloaded==4ull*out);
    CHECK(!after.convolutions && !after.filter_hits && !after.cached_filter_bytes);
}
struct Shape {
    int n,c,h,w;
    int count() const { return n*c*h*w; }
    Shape masked(int mask) const {
        return {mask&8?1:n,mask&4?1:c,mask&2?1:h,mask&1?1:w};
    }
    template<class T> void set(cudnnTensorDescriptor_t desc,cudnnTensorFormat_t layout) const {
        DNN(cudnnSetTensor4dDescriptor(desc,layout,storage<T>(),n,c,h,w));
    }
    // Map an input's logical NCHW index to its destination or broadcast
    // coordinate, including a change of physical layout.
    int project(Shape x,int index,cudnnTensorFormat_t layout) const {
        const int i=(index/(x.c*x.h*x.w))%n,j=(index/(x.h*x.w))%x.c%c,
                  k=(index/x.w)%x.h%h,l=index%x.w%w;
        if(layout==nhwc)return ((i*h+k)*w+l)*c+j;
        return ((i*c+j)*h+k)*w+l;
    }
};
template<class T> std::vector<T> values(int count,int seed) {
    std::vector<T> v(count);
    for(int i=0;i<count;++i) v[i]=T(float(((i+seed)*73%211)-107)/64.f);
    return v;
}
template<class T> void compare(const std::vector<T> &got,const std::vector<double> &ref) {
    CHECK(got.size()==ref.size());
    constexpr double tolerance=std::is_same_v<T,float> ? 3e-5 :
        std::is_same_v<T,half> ? .0011 : .008;
    for(size_t i=0;i<got.size();++i) {
        const double y=float(got[i]),e=std::abs(y-ref[i])/(1.+std::abs(ref[i]));
        if(!(e<=tolerance)) {
            std::fprintf(stderr,"element %zu storage=%d got=%.9g expected=%.9g normalized=%.9g\n",
                         i,int(storage<T>()),y,ref[i],e);
            std::exit(1);
        }
        worst=std::max(worst,e);
        ++comparisons;
    }
}
template<class S,class D> void binary(cudnnHandle_t h,cudnnOpTensorOp_t op,Shape x,int mask,
                                      cudnnTensorFormat_t layout,bool scales) {
    const Shape b=x.masked(mask);
    Tensor ad,bd,cd;
    Op desc;
    const auto target=layout==nchw ? nhwc : nchw;
    x.set<S>(ad,layout); b.set<S>(bd,target); x.set<D>(cd,target);
    DNN(cudnnSetOpTensorDescriptor(desc,op,f32,ignore_nan));
    auto a=values<S>(x.count(),1),rhs=values<S>(b.count(),23);
    auto prev=scales ? values<D>(x.count(),51) : std::vector<D>(x.count(),D(poison));
    const float u=scales?.5f:1.f,v=scales?-.75f:1.f,z=scales?.25f:0.f;
    Device<S> da(a),db(rhs);
    Device<D> dc(prev);
    const auto before=stats(h);
    DNN(cudnnOpTensor(h,desc,&u,ad,da.p,&v,bd,db.p,&z,cd,dc.p));
    transfers(h,before,x.count()*(1+int(scales))+b.count(),x.count(),scales?5:1);
    std::vector<double> ref(x.count());
    for(int i=0;i<x.count();++i) {
        const int ci=x.project(x,i,target);
        const double va=u*float(a[x.project(x,i,layout)]),vb=v*float(rhs[b.project(x,i,target)]);
        ref[ci]=(op==CUDNN_OP_TENSOR_MUL ? va*vb : va+vb)+(z?z*float(prev[ci]):0.);
    }
    compare(dc.read(),ref);
}

template<class S,class D> void reduce(cudnnHandle_t h,cudnnReduceTensorOp_t op,Shape x,int mask,
                                      cudnnTensorFormat_t layout,bool scales) {
    const Shape dst=x.masked(mask);
    const auto target=layout==nchw ? nhwc : nchw;
    Tensor ad,cd;
    Reduce desc;
    x.set<S>(ad,layout); dst.set<D>(cd,target);
    DNN(cudnnSetReduceTensorDescriptor(desc,op,f32,propagate,no_index,u32));
    size_t size=9,index=9;
    DNN(cudnnGetReductionIndicesSize(h,desc,ad,cd,&index));
    DNN(cudnnGetReductionWorkspaceSize(h,desc,ad,cd,&size));
    CHECK(!size && !index);
    const auto a=values<S>(x.count(),37);
    const auto prev=scales ? values<D>(dst.count(),41) : std::vector<D>(dst.count(),D(poison));
    const float u=scales?.75f:1.f,z=scales?-.25f:0.f;
    Device<S> da(a);
    Device<D> dc(prev);
    const auto before=stats(h);
    DNN(cudnnReduceTensor(h,desc,nullptr,index,nullptr,size,&u,ad,da.p,&z,cd,dc.p));
    // Count maximal nontrivial runs independently of the planner.
    int launches=0;
    bool reducing=false;
    for(int dim:{x.n,x.c,x.h,x.w}) {
        if(dim>1) {
            const bool next=mask&8;
            launches+=next && !reducing;
            reducing=next;
        }
        mask<<=1;
    }
    if(op==CUDNN_REDUCE_TENSOR_NORM2) launches+=x.count()==dst.count()?1:2;
    if(op==CUDNN_REDUCE_TENSOR_NORM1 || op==CUDNN_REDUCE_TENSOR_AMAX) ++launches;
    if(scales) launches+=3;
    transfers(h,before,x.count()+int(scales)*dst.count(),dst.count(),std::max(1,launches));

    std::vector<double> ref(dst.count());
    std::vector<int> count(dst.count());
    for(int i=0;i<x.count();++i) {
        const int j=dst.project(x,i,target);
        const double v=float(a[x.project(x,i,layout)]);
        switch(op) {
        case CUDNN_REDUCE_TENSOR_MIN: ref[j]=count[j]?std::min(ref[j],v):v; break;
        case CUDNN_REDUCE_TENSOR_MAX: ref[j]=count[j]?std::max(ref[j],v):v; break;
        case CUDNN_REDUCE_TENSOR_AMAX: ref[j]=std::max(ref[j],std::abs(v)); break;
        case CUDNN_REDUCE_TENSOR_NORM1: ref[j]+=std::abs(v); break;
        case CUDNN_REDUCE_TENSOR_NORM2: ref[j]+=v*v; break;
        default: ref[j]+=v; break;
        }
        ++count[j];
    }
    for(size_t j=0;j<ref.size();++j) {
        CHECK(count[j]==x.count()/dst.count());
        if(op==CUDNN_REDUCE_TENSOR_AVG) ref[j]/=count[j];
        if(op==CUDNN_REDUCE_TENSOR_NORM2) ref[j]=std::sqrt(ref[j]);
        ref[j]=u*ref[j]+(z?z*float(prev[j]):0.);
    }
    compare(dc.read(),ref);
}

void aliases(cudnnHandle_t h) {
    const Shape x{2,5,3,4};
    Tensor d;
    x.set<float>(d,nhwc);
    Op op;
    DNN(cudnnSetOpTensorDescriptor(op,CUDNN_OP_TENSOR_MUL,f32,propagate));
    const auto a=values<float>(x.count(),9),b=values<float>(x.count(),11);
    for(int mode=0;mode<5;++mode) {
        // C=A, C=B, A=B=C, A=B with distinct C, and A=B=C unit factors.
        Device<float> da(a),db(b),dc(b);
        const float *rhs=mode>=2?da.p:db.p;
        float *out=mode==1?db.p:mode==3?dc.p:da.p;
        const float u=mode==4?1.f:.625f,v=mode==4?1.f:-.5f,z=mode==4?1.f:.25f;
        const auto before=stats(h);
        DNN(cudnnOpTensor(h,op,&u,d,da.p,&v,d,rhs,&z,d,out));
        transfers(h,before,x.count()*(mode==2 || mode==4?1:2),x.count(),mode==4?2:5);
        std::vector<double> ref(x.count());
        for(int i=0;i<x.count();++i)
            ref[i]=u*a[i]*v*(mode>=2?a[i]:b[i])+z*(out==da.p?a[i]:b[i]);
        compare(out==da.p?da.read():out==db.p?db.read():dc.read(),ref);
    }
}

void descriptors() {
    Op op;
    Reduce r;
    cudnnDataType_t compute{};
    cudnnOpTensorOp_t elem{};
    cudnnReduceTensorOp_t method{};
    cudnnNanPropagation_t nan{};
    cudnnReduceTensorIndices_t indices{};
    cudnnIndicesType_t it{};
    BAD(cudnnCreateReduceTensorDescriptor(nullptr));
    BAD(cudnnCreateOpTensorDescriptor(nullptr));
    BAD(cudnnGetOpTensorDescriptor(op,&elem,&compute,&nan));
    BAD(cudnnGetReduceTensorDescriptor(r,&method,&compute,&nan,&indices,&it));
    DNN(cudnnSetOpTensorDescriptor(op,CUDNN_OP_TENSOR_MUL,f32,propagate));
    NO(cudnnSetOpTensorDescriptor(op,CUDNN_OP_TENSOR_ADD,CUDNN_DATA_DOUBLE,ignore_nan));
    for(auto kind:{CUDNN_OP_TENSOR_MIN,CUDNN_OP_TENSOR_MAX,CUDNN_OP_TENSOR_SQRT,CUDNN_OP_TENSOR_NOT})
        NO(cudnnSetOpTensorDescriptor(op,kind,f32,ignore_nan));
    BAD(cudnnGetOpTensorDescriptor(op,&elem,nullptr,&nan));
    DNN(cudnnGetOpTensorDescriptor(op,&elem,&compute,&nan));
    CHECK(compute==f32 && nan==propagate && elem==CUDNN_OP_TENSOR_MUL);
    DNN(cudnnSetReduceTensorDescriptor(r,CUDNN_REDUCE_TENSOR_NORM2,f32,ignore_nan,no_index,u32));
    for(auto kind:{CUDNN_REDUCE_TENSOR_MUL,CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS})
        NO(cudnnSetReduceTensorDescriptor(r,kind,f32,propagate,no_index,u32));
    NO(cudnnSetReduceTensorDescriptor(r,CUDNN_REDUCE_TENSOR_ADD,CUDNN_DATA_HALF,propagate,no_index,u32));
    NO(cudnnSetReduceTensorDescriptor(r,CUDNN_REDUCE_TENSOR_MAX,f32,propagate,
                                       CUDNN_REDUCE_TENSOR_FLATTENED_INDICES,u32));
    NO(cudnnSetReduceTensorDescriptor(r,CUDNN_REDUCE_TENSOR_MIN,f32,propagate,no_index,CUDNN_64BIT_INDICES));
    BAD(cudnnGetReduceTensorDescriptor(r,&method,&compute,&nan,&indices,nullptr));
    DNN(cudnnGetReduceTensorDescriptor(r,&method,&compute,&nan,&indices,&it));
    CHECK(compute==f32 && nan==ignore_nan && method==CUDNN_REDUCE_TENSOR_NORM2 &&
          indices==no_index && it==u32);
    cudnnReduceTensorDescriptor_t dead{};
    cudnnOpTensorDescriptor_t stale{};
    DNN(cudnnCreateReduceTensorDescriptor(&dead)); DNN(cudnnDestroyReduceTensorDescriptor(dead));
    DNN(cudnnCreateOpTensorDescriptor(&stale)); DNN(cudnnDestroyOpTensorDescriptor(stale));
    BAD(cudnnDestroyReduceTensorDescriptor(dead));
    BAD(cudnnDestroyOpTensorDescriptor(stale));
    BAD(cudnnSetOpTensorDescriptor(stale,CUDNN_OP_TENSOR_ADD,f32,ignore_nan));
    BAD(cudnnSetReduceTensorDescriptor(dead,CUDNN_REDUCE_TENSOR_ADD,f32,ignore_nan,no_index,u32));
}
void failures(int pd) {
    Session h;
    DNN(k200CudnnSetDevice(h,pd));
    Op op;
    Reduce r;
    Tensor x,y,bad,fp16,bf16,other;
    const Shape shape{2,8,2,4},dst{2,8,1,1};
    shape.set<float>(x,nchw); dst.set<float>(y,nchw);
    Shape{2,7,1,1}.set<float>(bad,nchw);
    shape.set<half>(fp16,nchw);
    shape.set<nv_bfloat16>(bf16,nchw);
    shape.set<float>(other,nhwc);
    const auto a=values<float>(shape.count()+1,19),b=values<float>(shape.count(),93);
    Device<float> da(a),db(b),work(64),small(dst.count()-1);
    size_t bytes=9;
    BAD(cudnnGetReductionIndicesSize(h,r,x,y,&bytes));
    BAD(cudnnOpTensor(h,op,&one,x,da.p,&one,y,db.p,&zero,x,da.p));
    DNN(cudnnSetOpTensorDescriptor(op,CUDNN_OP_TENSOR_ADD,f32,ignore_nan));
    DNN(cudnnSetReduceTensorDescriptor(r,CUDNN_REDUCE_TENSOR_NORM1,f32,ignore_nan,no_index,u32));
    BAD(cudnnGetReductionIndicesSize(h,r,x,y,nullptr));
    BAD(cudnnGetReductionWorkspaceSize(h,r,x,bad,&bytes));
    BAD(cudnnGetReductionIndicesSize(h,r,y,x,&bytes));
    NO(cudnnGetReductionWorkspaceSize(h,r,fp16,bf16,&bytes));
    CHECK(bytes==9);
    BAD(cudnnOpTensor(h,op,&one,x,da.p,&one,bad,db.p,&zero,x,da.p));
    BAD(cudnnOpTensor(h,op,&one,y,da.p,&one,y,db.p,&zero,x,da.p));
    BAD(cudnnOpTensor(h,op,&one,x,da.p,&one,y,db.p,&zero,x,da.p+1));
    BAD(cudnnOpTensor(h,op,&one,x,da.p,&one,y,db.p,&zero,other,da.p));
    BAD(cudnnOpTensor(h,op,&one,x,da.p,&one,y,db.p,&zero,x,db.p));
    BAD(cudnnOpTensor(h,op,&one,x,da.p,&one,y,small.p,&zero,x,db.p));
    BAD(cudnnOpTensor(h,op,&one,x,da.p,&one,y,db.p,&poison,x,da.p));
    BAD(cudnnOpTensor(h,op,&one,x,da.p,db.p,y,db.p,&zero,x,da.p));
    NO(cudnnOpTensor(h,op,&one,x,da.p,&one,fp16,db.p,&zero,x,da.p));
    NO(cudnnOpTensor(h,op,&one,bf16,da.p,&one,bf16,db.p,&zero,fp16,da.p));
    auto call=[&](void *indices,size_t indices_size,void *workspace,size_t workspace_size,
                  const void *src,void *out,const void *alpha=&one) {
        return cudnnReduceTensor(h,r,indices,indices_size,workspace,workspace_size,
                                 alpha,x,src,&zero,y,out);
    };
    BAD(call(work.p,4,nullptr,0,da.p,db.p));
    BAD(call(nullptr,1,nullptr,0,da.p,db.p));
    BAD(call(nullptr,0,nullptr,4,da.p,db.p));
    BAD(call(nullptr,0,da.p,4,da.p,db.p));
    BAD(call(nullptr,0,db.p,4,da.p,db.p));
    BAD(call(nullptr,0,work.p,257,da.p,db.p));
    BAD(call(nullptr,0,work.p+1,4,da.p,db.p));
    BAD(call(nullptr,0,work.p,256,da.p,da.p+1));
    BAD(call(nullptr,0,work.p,256,da.p,small.p));
    BAD(call(nullptr,0,work.p,256,da.p,db.p,nullptr));
    BAD(call(nullptr,0,nullptr,0,a.data(),db.p));
    CUDA(cudaMemcpy(da.p,&poison,sizeof(float),cudaMemcpyHostToDevice));
    BAD(call(nullptr,0,nullptr,0,da.p,db.p));
    BAD(cudnnOpTensor(h,op,&one,x,da.p,&one,y,db.p,&zero,x,db.p));
    CUDA(cudaMemcpy(da.p,a.data(),sizeof(float),cudaMemcpyHostToDevice));
    CHECK(db.read()==b && da.read()==a && stats(h).calls==0);
#ifdef CPU_TEST_ONLY
    k200dnn::inactive=true;
    CHECK(call(nullptr,0,nullptr,0,da.p,db.p)==CUDNN_STATUS_NOT_INITIALIZED);
    k200dnn::inactive=false;
    k200dnn::fail_submit=true;
    CHECK(call(nullptr,0,work.p,256,da.p,db.p)==CUDNN_STATUS_EXECUTION_FAILED);
    k200dnn::fail_submit=false;
    CHECK(cudnnOpTensor(h,op,&one,x,da.p,&one,x,db.p,&one,x,db.p)==CUDNN_STATUS_EXECUTION_FAILED);
    CHECK(db.read()==b && da.read()==a && stats(h).calls==0);
#endif
}

template<class S,class D> void sweep(cudnnHandle_t h,Shape shape,cudnnTensorFormat_t layout) {
    for(int mask=0;mask<16;++mask) {
        for(auto op:{CUDNN_OP_TENSOR_ADD,CUDNN_OP_TENSOR_MUL})
            binary<S,D>(h,op,shape,mask,layout,bool(mask&1)!=(op==CUDNN_OP_TENSOR_MUL));
        for(auto method:methods)
            reduce<S,D>(h,method,shape,mask,layout,((mask+int(method))&1)!=0);
    }
}
} // namespace

int main(int argc,char **argv) {
    int pd=0;
    if(argc==3 && !std::strcmp(argv[1],"--pd") &&
       (!std::strcmp(argv[2],"0") || !std::strcmp(argv[2],"1"))) pd=argv[2][0]-'0';
    else if(argc!=1) { std::fprintf(stderr,"usage: test_cuda_ops [--pd 0|1]\n"); return 2; }
#ifdef CPU_TEST_ONLY
    std::puts("CPU simulation only. No device library linked.");
#else
    if(!std::getenv("K200_GUARDED") || std::strcmp(std::getenv("K200_GUARDED"),"1")) {
        std::fprintf(stderr,"launch with ./run -- cuda/build/test_cuda_ops\n"); return 2;
    }
#endif
    descriptors();
    failures(pd);
    Session h;
    DNN(k200CudnnSetDevice(h,pd));
    const Shape x{2,8,3,5};
    aliases(h);
    sweep<float,float>(h,x,nchw);
    sweep<half,float>(h,x,nhwc);
    sweep<nv_bfloat16,float>(h,x,nchw);
    sweep<float,half>(h,x,nhwc);
    sweep<float,nv_bfloat16>(h,x,nchw);
    sweep<half,half>(h,x,nchw);
    sweep<nv_bfloat16,nv_bfloat16>(h,x,nhwc);
    sweep<float,float>(h,{3,1,7,1},nhwc);
    const auto totals=stats(h);
    CHECK(totals.calls==5+8*16*9);
    std::printf("OpTensor + ReduceTensor PD%d passed calls=%llu kernels=%llu values=%llu "
                "max_abs_error_over_1_plus_abs_ref=%.9g uploaded=%llu downloaded=%llu\n",pd,
                (unsigned long long)totals.calls,(unsigned long long)totals.kernels,
                (unsigned long long)comparisons,worst,(unsigned long long)totals.uploaded,
                (unsigned long long)totals.downloaded);
}
