// Independent coordinate references for the cuDNN decoder extension.
#include "test_dnn_support.h"

namespace {
constexpr auto bwd=CUDNN_CONVOLUTION_BWD_DATA_ALGO_0;
constexpr auto nhwc=CUDNN_TENSOR_NHWC;

struct Summary {
    uint64_t values=0,calls=0,kernels=0,hits=0,weight_saved=0,inplace_saved=0;
    int transposed=0,logs=0,elu=0,swish=0,pools=0;
    double worst[3]{},worst_point=0.;
    template<class T> void verify(const std::vector<T> &actual,const std::vector<float> &expected,
                                  const char *name,bool convolution=false) {
        constexpr int index=std::is_same_v<T,float> ? 0 : std::is_same_v<T,half> ? 1 : 2;
        const double tol=index==0 ? (convolution?.0015:3.e-5) : index==1 ? .002 : .006;
        double error=compare(actual,expected,tol,name);
        worst[index]=std::max(worst[index],error);
        if (!convolution) {
            for (size_t i=0;i<actual.size();++i) {
                const double e=std::abs(double(float(actual[i]))-expected[i])/(1.+std::abs(expected[i]));
                const double limit=index==0?3.e-5:index==1?.0011:.008;
                if(e>=limit)
                    std::fprintf(stderr,"%s storage=%d i=%zu got=%.9g ref=%.9g scaled_error=%.9g limit=%.9g\n",
                        name,int(storage<T>()),i,double(float(actual[i])),double(expected[i]),e,limit);
                CHECK(e<limit);
                if (!index) worst_point=std::max(worst_point,e);
            }
        }
        values+=expected.size();
    }
    void add(cudnnHandle_t h) {
        const auto r=stats(h);
        calls+=r.calls; kernels+=r.kernels; hits+=r.filter_hits;
        weight_saved+=r.filter_hits*r.cached_filter_bytes;
    }
    void print(int pd) const {
        std::printf("{\"device\":%d,\"transposed\":%d,\"log_softmax\":%d,\"elu\":%d,"
            "\"swish\":%d,\"pooling\":%d,\"calls\":%llu,\"kernels\":%llu,"
            "\"verified_values\":%llu,\"filter_hits\":%llu,\"saved_upload_bytes\":%llu,"
            "\"inplace_saved_bytes\":%llu,\"fp32_relative_l2\":%.9g,\"fp16_relative_l2\":%.9g,\"bf16_relative_l2\":%.9g,"
            "\"fp32_nonconv_scaled_error\":%.9g}\n",
            pd,transposed,logs,elu,swish,pools,(unsigned long long)calls,(unsigned long long)kernels,
            (unsigned long long)values,(unsigned long long)hits,(unsigned long long)weight_saved,
            (unsigned long long)inplace_saved,worst[0],worst[1],worst[2],worst_point);
    }
};

int idx(cudnnTensorFormat_t layout,int n,int c,int i,int channels,int plane) {
    return layout==nchw ? (n*channels+c)*plane+i : (n*plane+i)*channels+c;
}

// Scatter each input coordinate to every contributing output position.
// Never reverse or transpose the filter in this reference.
template<class T> std::vector<float> scatter(Case p,const std::vector<T> &dy,const std::vector<T> &w,
        cudnnTensorFormat_t yl,cudnnTensorFormat_t wl,cudnnTensorFormat_t xl) {
    const int ci=p.c/p.groups,fo=p.f/p.groups,oh=p.oh(),ow=p.ow();
    std::vector<double> out(p.inputs());
    for (int n=0;n<p.n;++n) for(int f=0;f<p.f;++f)
        for (int j=0;j<oh;++j) for(int k=0;k<ow;++k) {
            const double a=float(dy[idx(yl,n,f,j*ow+k,p.f,oh*ow)]);
            for(int r=0;r<p.kh;++r) for(int s=0;s<p.kw;++s) {
                const int h=j*p.sh-p.ph+r*p.dh, z=k*p.sw-p.pw+s*p.dw;
                if(h<0 || h>=p.h || z<0 || z>=p.w)continue;
                for(int q=0;q<ci;++q) {
                    const int c=(f/fo)*ci+q;
                    const int wi=idx(wl,f,q,r*p.kw+s,ci,p.kh*p.kw);
                    out[idx(xl,n,c,h*p.w+z,p.c,p.h*p.w)]+=a*float(w[wi]);
                }
            }
        }
    return {out.begin(),out.end()};
}

template<class T,class D=T> void transposed(Summary &summary,int pd,Case p,int mask) {
    const auto yl=mask&1?nhwc:nchw,wl=mask&2?nhwc:nchw,xl=mask&4?nhwc:nchw;
    Session h;
    Conv cv;
    Tensor ydesc,xdesc;
    Filter wd;
    DNN(k200CudnnSetDevice(h,pd));
    DNN(k200CudnnSetWeightCache(h,4));
    DNN(cudnnSetTensor4dDescriptor(ydesc,yl,storage<T>(),p.n,p.f,p.oh(),p.ow()));
    DNN(cudnnSetTensor4dDescriptor(xdesc,xl,storage<D>(),p.n,p.c,p.h,p.w));
    DNN(cudnnSetFilter4dDescriptor(wd,storage<T>(),wl,p.f,p.c/p.groups,p.kh,p.kw));
    DNN(cudnnSetConvolutionGroupCount(cv,p.groups));
    DNN(cudnnSetConvolution2dDescriptor(cv,p.ph,p.pw,p.sh,p.sw,p.dh,p.dw,corr,fp32));
    int count=0;
    DNN(cudnnGetConvolutionBackwardDataAlgorithmMaxCount(h,&count));
    CHECK(count==1);
    cudnnConvolutionBwdDataAlgo_t algo;
    DNN(cudnnGetConvolutionBackwardDataAlgorithm(h,wd,ydesc,cv,xdesc,
             CUDNN_CONVOLUTION_BWD_DATA_NO_WORKSPACE,0,&algo));
    CHECK(algo==bwd);
    cudnnConvolutionBwdDataAlgoPerf_t perf{};
    DNN(cudnnGetConvolutionBackwardDataAlgorithm_v7(h,wd,ydesc,cv,xdesc,3,&count,&perf));
    CHECK(count==1 && perf.algo==bwd && perf.memory==0 && perf.status==CUDNN_STATUS_SUCCESS &&
          perf.mathType==CUDNN_DEFAULT_MATH);
    size_t bytes=1;
    DNN(cudnnGetConvolutionBackwardDataWorkspaceSize(h,wd,ydesc,cv,xdesc,algo,&bytes));
    CHECK(!bytes);
    auto weights=random_values<T>(p.weights(),9567);
    const auto input=random_values<T>(p.outputs(),5401);
    auto expected=scatter(p,input,weights,yl,wl,xl);
    Device<T> w(weights),dy(input);
    Device<D> dx(random_values<D>(p.inputs(),9558));
    Device<float> work(64);
    const uint64_t ib=p.outputs()*4ull,ob=p.inputs()*4ull,wb=p.weights()*4ull;
    auto run=[&](float a,float b,void *workspace=nullptr,size_t n=0) {
        DNN(cudnnConvolutionBackwardData(h,&a,wd,w.p,ydesc,dy.p,cv,algo,workspace,n,&b,xdesc,dx.p));
        ++summary.transposed;
    };
    run(one,zero);
    auto old=dx.read();
    summary.verify(old,expected,p.name,true);
    auto r=stats(h);
    CHECK(r.convolutions==1 && !r.filter_hits && r.uploaded==ib+wb &&
          r.downloaded==ob && r.cached_filter_bytes==wb);
    run(alpha,beta,work.p,256);
    auto blended=expected;
    for(int i=0;i<p.inputs();++i)blended[i]=alpha*expected[i]+beta*float(old[i]);
    summary.verify(dx.read(),blended,p.name,true);
    auto warm=stats(h);
    CHECK(warm.filter_hits==1 && warm.uploaded-r.uploaded==ib+ob &&
          warm.downloaded-r.downloaded==ob && warm.kernels==2*r.kernels+3);
    for(auto &v:weights)v=T(-float(v));
    CUDA(cudaMemcpy(w.p,weights.data(),weights.size()*sizeof(T),cudaMemcpyHostToDevice));
    run(one,zero);
    for(auto &v:expected)v=-v;
    summary.verify(dx.read(),expected,p.name,true);
    r=stats(h);
    CHECK(r.filter_hits==1 && r.uploaded-warm.uploaded==ib+wb &&
          r.downloaded-warm.downloaded==ob && r.convolutions==3);
    // A cached transpose cannot serve as an ordinary convolution filter.
    if constexpr(std::is_same_v<D,float> && std::is_same_v<T,float>) {
        if (!std::strcmp(p.name,"dense")) {
            Device<T> out(p.outputs());
            DNN(cudnnConvolutionForward(h,&one,xdesc,dx.p,wd,w.p,cv,alg,nullptr,0,&zero,ydesc,out.p));
            auto f=stats(h);
            CHECK(f.filter_hits==1 && f.uploaded-r.uploaded==wb+ob);
            run(one,zero);
            summary.verify(dx.read(),expected,p.name,true);
            CHECK(stats(h).filter_hits==1 && stats(h).uploaded-f.uploaded==wb+ib);
        }
    }
    summary.add(h);
}

template<class T> void nonlinear(Summary &summary,int pd) {
    constexpr int n=32,c=16,rows=2,cols=2,plane=rows*cols,count=n*c*plane;
    Session h;
    Act act;
    Tensor t,other;
    DNN(k200CudnnSetDevice(h,pd));
    DNN(cudnnSetTensor4dDescriptor(t,nhwc,storage<T>(),n,c,rows,cols));
    DNN(cudnnSetTensor4dDescriptor(other,nchw,storage<T>(),n,c,rows,cols));
    auto values=random_values<T>(count,4201);
    for (auto &v:values)v=T(float(v)*16.f);
    values[0]=T(-250.f); values[1]=T(240.f);
    values[18]=T(0.f); values[34]=T(.00001f); values[50]=T(-.00001f);
    auto prev=random_values<T>(count,7801);
    std::vector<float> expected(count);
    Device<T> src(values),dst(prev);
    for(auto mode:{CUDNN_SOFTMAX_MODE_CHANNEL,CUDNN_SOFTMAX_MODE_INSTANCE}){
        CUDA(cudaMemcpy(dst.p,prev.data(),sizeof(T)*count,cudaMemcpyHostToDevice));
        const int groups=mode==CUDNN_SOFTMAX_MODE_CHANNEL?n*plane:n;
        const int span=count/groups;
        for (int group=0;group<groups;++group) {
            double high=-1.e100,total=0;
            for(int i=0;i<span;++i)high=std::max(high,double(float(values[group*span+i])));
            for(int i=0;i<span;++i)total+=std::exp(double(float(values[group*span+i]))-high);
            for(int i=0;i<span;++i){
                int j=group*span+i;
                int k=idx(nchw,j/(c*plane),j%c,(j/c)%plane,c,plane);
                expected[k]=float(alpha*(double(float(values[j]))-high-std::log(total))+beta*float(prev[k]));
            }
        }
        auto before=stats(h);
        DNN(cudnnSoftmaxForward(h,CUDNN_SOFTMAX_LOG,mode,&alpha,t,src.p,&beta,other,dst.p));
        auto after=stats(h);
        CHECK(after.kernels-before.kernels==9 && after.uploaded-before.uploaded==count*8 &&
              after.downloaded-before.downloaded==count*4);
        summary.verify(dst.read(),expected,
                mode==CUDNN_SOFTMAX_MODE_CHANNEL?"log_softmax_channel":"log_softmax_instance");
        ++summary.logs;
    }
    for (auto mode:{CUDNN_ACTIVATION_ELU,CUDNN_ACTIVATION_SWISH}) {
        DNN(cudnnSetActivationDescriptor(act,mode,ignore_nan,.75));
        double v=0;
        if (mode==CUDNN_ACTIVATION_SWISH){
            DNN(cudnnGetActivationDescriptorSwishBeta(act,&v));
            CHECK(v==1);
            DNN(cudnnSetActivationDescriptorSwishBeta(act,1.5));
            BAD(cudnnSetActivationDescriptorSwishBeta(act,-1.));
            DNN(cudnnGetActivationDescriptorSwishBeta(act,&v));
            CHECK(v==1.5);
            ++summary.swish;
        } else ++summary.elu;
        for(int i=0;i<count;++i){
            double x=float(values[i]);
            double z=mode==CUDNN_ACTIVATION_SWISH ? x/(1+std::exp(-v*x)) : x<0?.75*std::expm1(x):x;
            expected[i]=float(alpha*z+beta*x);
        }
        CUDA(cudaMemcpy(dst.p,src.p,sizeof(T)*count,cudaMemcpyDeviceToDevice));
        auto before=stats(h);
        DNN(cudnnActivationForward(h,act,&alpha,t,dst.p,&beta,t,dst.p));
        auto after=stats(h);
        const auto transferred=after.uploaded-before.uploaded;
        CHECK(transferred==count*4 && after.downloaded-before.downloaded==count*4);
        summary.inplace_saved+=count*8-transferred;
        summary.verify(dst.read(),expected,mode==CUDNN_ACTIVATION_ELU?"elu":"swish");
    }
    summary.add(h);
}

void pooling_nd(Summary &summary,int pd) {
    Session h;
    Pool pool;
    Tensor src,dst;
    DNN(k200CudnnSetDevice(h,pd));
    DNN(cudnnSetTensor4dDescriptor(src,nchw,fp32,2,16,16,24));
    DNN(cudnnSetTensor4dDescriptor(dst,nchw,fp32,2,16,8,12));
    const int win[]={3,3},pad[]={1,1},stride[]={2,2};
    int dims[4]{},rank=0,k[2]{},p[2]{},s[2]{};
    cudnnPoolingMode_t mode;
    cudnnNanPropagation_t nan;
    constexpr auto which=CUDNN_POOLING_MAX_DETERMINISTIC;
    DNN(cudnnSetPoolingNdDescriptor(pool,which,ignore_nan,2,win,pad,stride));
    NO(cudnnSetPoolingNdDescriptor(pool,which,ignore_nan,3,win,pad,stride));
    BAD(cudnnSetPoolingNdDescriptor(pool,which,ignore_nan,2,nullptr,pad,stride));
    BAD(cudnnGetPoolingNdDescriptor(pool,1,&mode,&nan,&rank,k,p,s));
    DNN(cudnnGetPoolingNdDescriptor(pool,2,&mode,&nan,&rank,k,p,s));
    CHECK(mode==which && rank==2 && nan==ignore_nan);
    for(int i=0;i<2;++i) CHECK(k[i]==win[i] && p[i]==pad[i] && s[i]==stride[i]);
    NO(cudnnGetPoolingNdForwardOutputDim(pool,src,3,dims));
    DNN(cudnnGetPoolingNdForwardOutputDim(pool,src,4,dims));
    CHECK(dims[0]==2 && dims[1]==16 && dims[2]==8 && dims[3]==12);
    const auto input=random_values<>(2*16*16*24,3018);
    std::vector<float> ref(2*16*8*12,-1.e20f);
    for(int m=0;m<32;++m) for(int i=0;i<8;++i)for(int j=0;j<12;++j) {
        auto &v=ref[(m*8+i)*12+j];
        for(int u=std::max(0,i*2-1);u<=i*2+1;++u)
            for(int z=std::max(0,j*2-1);z<=j*2+1;++z)
                v=std::max(v,input[(m*16+u)*24+z]);
    }
    Device<float> x(input),y(ref.size());
    DNN(cudnnPoolingForward(h,pool,&one,src,x.p,&zero,dst,y.p));
    summary.verify(y.read(),ref,"pool");
    CHECK(stats(h).kernels==1);
    summary.add(h); ++summary.pools;
}

void rejections() {
    Session h;
    Tensor dy,dx;
    Filter w;
    Conv cv;
    Act act;
    double v;
    BAD(cudnnGetActivationDescriptorSwishBeta(act,&v));
    DNN(cudnnSetActivationDescriptor(act,CUDNN_ACTIVATION_ELU,ignore_nan,1));
    BAD(cudnnSetActivationDescriptorSwishBeta(act,1));
    BAD(cudnnSetActivationDescriptor(act,CUDNN_ACTIVATION_ELU,ignore_nan,NAN));
    NO(cudnnSetActivationDescriptor(act,CUDNN_ACTIVATION_ELU,ignore_nan,-1));
    DNN(cudnnSetTensor4dDescriptor(dy,nchw,fp32,1,16,8,8));
    DNN(cudnnSetTensor4dDescriptor(dx,nchw,fp32,1,32,16,16));
    DNN(cudnnSetFilter4dDescriptor(w,fp32,nchw,16,32,4,4));
    DNN(cudnnSetConvolution2dDescriptor(cv,1,1,2,2,1,1,corr,fp32));
    int count=3;
    cudnnConvolutionBwdDataAlgoPerf_t perf;
    BAD(cudnnGetConvolutionBackwardDataAlgorithm_v7(h,w,dy,cv,dx,0,&count,&perf));
    BAD(cudnnGetConvolutionBackwardDataAlgorithm_v7(h,w,dy,cv,dx,1,&count,nullptr));
    BAD(cudnnGetConvolutionBackwardDataAlgorithmMaxCount(h,nullptr));
    size_t bytes=1;
    NO(cudnnGetConvolutionBackwardDataWorkspaceSize(h,w,dy,cv,dx,
          CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT,&bytes));
    auto original=random_values<>(8192,4227),weights=random_values<>(8192,4008);
    Device<float> out(original),input(random_values<>(1024,7512)),filter(weights),work(64);
    auto run=[&](const float *a,const void *fw,const void *source,void *output,
            void *workspace=nullptr,size_t n=0){
        return cudnnConvolutionBackwardData(h,a,w,fw,dy,source,cv,bwd,workspace,n,&zero,dx,output);
    };
    BAD(run(nullptr,filter.p,input.p,out.p));
    BAD(run(input.p,filter.p,input.p,out.p));
    BAD(run(&one,filter.p+1,input.p,out.p));
    BAD(run(&one,filter.p,input.p+1,out.p));
    BAD(run(&one,filter.p,input.p,out.p+1));
    BAD(run(&one,filter.p,out.p,out.p));
    BAD(run(&one,out.p,input.p,out.p));
    BAD(run(&one,filter.p,input.p,out.p,work.p+1,16));
    BAD(run(&one,filter.p,input.p,out.p,input.p,256));
    BAD(run(&one,filter.p,input.p,out.p,work.p,257));
    NO(cudnnConvolutionBackwardData(h,&one,w,filter.p,dy,input.p,cv,
               CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT,nullptr,0,&zero,dx,out.p));
    float inf=std::numeric_limits<float>::infinity();
    CUDA(cudaMemcpy(filter.p+8191,&inf,4,cudaMemcpyHostToDevice));
    BAD(run(&one,filter.p,input.p,out.p));
    DNN(cudnnSetTensor4dDescriptor(dx,nchw,fp32,1,32,18,16));
    BAD(cudnnGetConvolutionBackwardDataAlgorithm_v7(h,w,dy,cv,dx,1,&count,&perf));
    CHECK(count==0);
    DNN(cudnnSetConvolutionGroupCount(cv,3));
    BAD(cudnnGetConvolutionBackwardDataWorkspaceSize(h,w,dy,cv,dx,bwd,&bytes));
    // Each descriptor fits the public limit separately. Inserting zeros
    // between the input rows would exceed the 512 MiB workspace cap.
    DNN(cudnnSetConvolutionGroupCount(cv,1));
    DNN(cudnnSetTensor4dDescriptor(dy,nchw,fp32,1,1024,256,512));
    DNN(cudnnSetTensor4dDescriptor(dx,nchw,fp32,1,1,512,512));
    DNN(cudnnSetFilter4dDescriptor(w,fp32,nchw,1024,1,1,1));
    DNN(cudnnSetConvolution2dDescriptor(cv,0,0,2,1,1,1,corr,fp32));
    NO(cudnnGetConvolutionBackwardDataWorkspaceSize(h,w,dy,cv,dx,bwd,&bytes));
    CHECK(stats(h).calls==0 && out.read()==original);
}

// Keep the total of 2,048 activations and the 32-element log used by
// the reference device test. Exercise both sides of the small-batch path
// without running any of the CPU-only tiny or odd-length SDK shapes.
void check_log_alias(Summary &summary,cudnnHandle_t h,int n,int c,int rows,int cols,
                     bool across,float extreme) {
    Tensor x;
    DNN(cudnnSetTensor4dDescriptor(x,nchw,fp32,n,c,rows,cols));
    const int plane=rows*cols,count=n*c*plane;
    auto input=random_values<>(count,826);
    input[0]=extreme;
    if(count>1) input[1]=-extreme;
    const auto mode=across?CUDNN_SOFTMAX_MODE_CHANNEL:CUDNN_SOFTMAX_MODE_INSTANCE;
    const int span=across?c:c*plane,step=across?plane:1;
    auto expected=input;
    for(int batch=0;batch<n;++batch)for(int j=0;j<step;++j) {
        const int start=batch*c*plane+j;
        double peak=-1.e100,sum=0;
        for(int i=0;i<span;++i)peak=std::max(peak,double(input[start+i*step]));
        for(int i=0;i<span;++i)sum+=std::exp(input[start+i*step]-peak);
        for(int i=0;i<span;++i) {
            int k=start+i*step;
            expected[k]=float(alpha*(input[k]-peak-std::log(sum))+beta*input[k]);
        }
    }
    Device<float> buf(input);
    auto before=stats(h);
    DNN(cudnnSoftmaxForward(h,CUDNN_SOFTMAX_LOG,mode,&alpha,x,buf.p,&beta,x,buf.p));
    auto after=stats(h);
    CHECK(after.uploaded-before.uploaded==4ull*count && after.downloaded-before.downloaded==4ull*count);
    const auto submissions=span==1?4u:(n*step<32?10u:9u);
    CHECK(after.kernels-before.kernels==submissions);
    auto v=buf.read();
    summary.verify(v,expected,across?"log_alias_channel":"log_alias_instance");
    ++summary.logs;
    summary.inplace_saved+=4ull*count;
#ifdef CPU_TEST_ONLY
    for(int i=0;i<count;++i) CHECK(std::abs(v[i]-expected[i])<1.e-6*(1.+std::abs(expected[i])));
#endif
}

void boundaries(int pd) {
    Session h;
    DNN(k200CudnnSetDevice(h,pd));
    Summary summary;
    check_log_alias(summary,h,32,16,2,2,false,240.f);
    check_log_alias(summary,h,2,16,8,8,false,240.f);
    check_log_alias(summary,h,1,16,8,16,false,240.f);
    summary.add(h);
    CHECK(summary.calls==3 && summary.kernels==29 && summary.values==6144);
    summary.print(pd);
}

#ifdef CPU_TEST_ONLY
// Keep the cache active while changing only the group interpretation of
// exactly the same raw filter, then reject a nonfinite in-place mutation.
void cache_formats() {
    Session h;
    Conv cv;
    Tensor dy,dx;
    Filter wd;
    DNN(k200CudnnSetWeightCache(h,2));
    DNN(cudnnSetTensor4dDescriptor(dy,nchw,fp32,1,8,6,6));
    DNN(cudnnSetFilter4dDescriptor(wd,fp32,nchw,8,4,3,3));
    DNN(cudnnSetConvolution2dDescriptor(cv,1,1,1,1,1,1,corr,fp32));
    const auto x=random_values<>(8*36,251), raw=random_values<>(8*4*9,849);
    Device<float> input(x),filter(raw);
    for(const int groups:{1,2,4,1}) {
        Case p={"groups",1,4*groups,6,6,8,3,3,1,1,1,1,1,1,groups};
        DNN(cudnnSetTensor4dDescriptor(dx,nchw,fp32,1,p.c,p.h,p.w));
        DNN(cudnnSetConvolutionGroupCount(cv,groups));
        Device<float> output(p.inputs());
        const auto expect=scatter(p,x,raw,nchw,nchw,nchw);
        auto run=[&](){
            return cudnnConvolutionBackwardData(h,&one,wd,filter.p,dy,input.p,
                cv,bwd,nullptr,0,&zero,dx,output.p);
        };
        const auto before=stats(h);
        DNN(run());
        CHECK(stats(h).filter_hits==before.filter_hits);
        const auto valid=output.read();
        compare(valid,expect,1.e-6);
        const float nan=NAN;
        CUDA(cudaMemcpy(filter.p,&nan,4,cudaMemcpyHostToDevice));
        BAD(run());
        CHECK(valid==output.read() && stats(h).calls==before.calls+1);
        CUDA(cudaMemcpy(filter.p,raw.data(),4,cudaMemcpyHostToDevice));
        DNN(run());
        CHECK(stats(h).filter_hits==before.filter_hits+1 && valid==output.read());
    }
}

void fused_activation() {
    Session h;
    Act act;
    Conv cv;
    Tensor x,b;
    Filter wd;
    constexpr int c=4,n=2,length=n*c*5*7;
    DNN(cudnnSetTensor4dDescriptor(x,nchw,fp32,n,c,5,7));
    DNN(cudnnSetTensor4dDescriptor(b,nchw,fp32,1,c,1,1));
    DNN(cudnnSetFilter4dDescriptor(wd,fp32,nchw,c,c,1,1));
    DNN(cudnnSetConvolution2dDescriptor(cv,0,0,1,1,1,1,corr,fp32));
    std::vector<float> eye(c*c);
    for (int i=0;i<c;++i)eye[i*c+i]=1;
    const auto input=random_values<>(length,9102),offset=random_values<>(c,543),
               residual=random_values<>(length,4391);
    Device<float> src(input),weight(eye),bias(offset);
    for(auto mode:{CUDNN_ACTIVATION_ELU,CUDNN_ACTIVATION_SWISH}){
        for(double coefficient:{0.,.5,1.,3.}){
            Device<float> out(residual);
            std::vector<float> expected(length);
            DNN(cudnnSetActivationDescriptor(act,mode,ignore_nan,coefficient));
            if(mode==CUDNN_ACTIVATION_SWISH){
                double v=0;
                DNN(cudnnGetActivationDescriptorSwishBeta(act,&v));
                CHECK(v==1.);
                DNN(cudnnSetActivationDescriptorSwishBeta(act,coefficient));
            }
            DNN(cudnnConvolutionBiasActivationForward(h,&alpha,x,src.p,wd,weight.p,
                cv,alg,nullptr,0,&beta,x,out.p,b,bias.p,act,x,out.p));
            for(int i=0;i<length;++i){
                double u=alpha*input[i]+beta*residual[i]+offset[(i/35)%c];
                expected[i]=float(mode==CUDNN_ACTIVATION_ELU ?
                    (u<0 ? coefficient*std::expm1(u) : u) : u/(1.+std::exp(-coefficient*u)));
            }
            compare(out.read(),expected,1.e-6);
        }
    }
}

void log_alias() {
    Session h;
    Summary summary;
    for (int n:{1,2,31,32,33}) for (int channels:{1,5}) for (int width:{1,9})
        for(bool across:{true,false}) check_log_alias(summary,h,n,channels,1,width,across,8000.f);
}

void randomized() {
    Summary extra;
    std::minstd_rand rng(5274);
    auto draw=[&](int bound){return int(rng()%bound);};
    for(int trial=0;trial<160;++trial){
        const int g=draw(4)+1;
        Case p={"random",draw(2)+1,g*(draw(4)+1),0,0,g*(draw(4)+1),
                draw(4)+1,draw(4)+1,0,0,draw(4)+1,draw(4)+1,draw(3)+1,draw(3)+1,g};
        const int span_h=(p.kh-1)*p.dh,span_w=(p.kw-1)*p.dw;
        p.ph=draw(span_h+1); p.pw=draw(span_w+1);
        p.h=(draw(4)+2)*p.sh+span_h+1-2*p.ph+draw(p.sh);
        p.w=(draw(4)+2)*p.sw+span_w+1-2*p.pw+draw(p.sw);
        if(p.h<=0 || p.w<=0) { --trial;continue; }
        if(trial%3==0)transposed<float>(extra,0,p,trial%8);
        else if(trial%3==1)transposed<nv_bfloat16>(extra,0,p,trial%8);
        else transposed<half,float>(extra,0,p,trial%8);
    }
    transposed<float>(extra,0,{"single",1,2,1,1,3,1,1,0,0,63,63,1,1,1},7);
    std::printf("CPU only: %d transpose requests, %llu verified values\n",
        extra.transposed,(unsigned long long)extra.values);
}
#endif
} // namespace

int main(int argc,char **argv) {
    const bool boundary=argc==2 && !std::strcmp(argv[1],"--boundary");
    if(argc!=1 && !boundary) {
        std::fprintf(stderr,"usage: %s [--boundary]\n",argv[0]);
        return 2;
    }
#ifndef CPU_TEST_ONLY
    if (!std::getenv("K200_GUARDED") || std::strcmp(std::getenv("K200_GUARDED"),"1")) {
        std::fprintf(stderr,"launch with ./run -- cuda/build/test_cuda_decoder\n");
        return 2;
    }
#endif
    if(boundary) {
        for(int pd:{0,1}) boundaries(pd);
        return 0;
    }
#ifdef CPU_TEST_ONLY
    randomized();
    cache_formats();
    fused_activation();
    log_alias();
#endif
    rejections();
    for (int pd:{0,1}) {
        Summary summary;
        // Match the resident PyTorch decoder, mixed vision block, and the
        // convolution and pooling shapes used by the forward cuDNN tests.
        transposed<float>(summary,pd,{"image",1,32,16,16,16,4,4,1,1,2,2,1,1,1},0);
        transposed<half,float>(summary,pd,{"mixed",1,32,8,8,64,4,4,1,1,2,2,1,1,1},3);
        transposed<nv_bfloat16>(summary,pd,{"tail",1,16,16,16,16,3,3,1,1,2,2,1,1,1},7);
        transposed<float>(summary,pd,{"dense",2,16,16,24,16,3,3,1,1,1,1,1,1,1},0);
        transposed<half>(summary,pd,{"group",1,16,16,24,16,3,3,1,1,1,1,1,1,4},6);
        transposed<float>(summary,pd,{"depth",1,16,16,24,16,3,3,1,1,1,1,1,1,16},4);
        nonlinear<float>(summary,pd);
        nonlinear<half>(summary,pd);
        nonlinear<nv_bfloat16>(summary,pd);
        pooling_nd(summary,pd);
        summary.print(pd);
    }
    return 0;
}
