#include "test_dnn_support.h"

namespace {
constexpr Case cases[]={
    {"dense",2,16,16,24,16,3,3,1,1,1,1,1,1,1},
    {"group",1,16,16,24,16,3,3,1,1,1,1,1,1,4},
    {"depth",1,16,16,24,16,3,3,1,1,1,1,1,1,16},
    {"dilated",1,16,16,24,16,3,3,1,1,1,1,2,2,1},
    {"asymmetric",1,16,16,24,16,1,3,0,1,1,2,1,1,1},
    {"pointwise",1,16,16,24,32,1,1,0,0,1,1,1,1,1}
};
struct Network {
    Session handle;
    Tensor x,y,b;
    Filter w;
    Conv conv;
    Act relu;
    Network(int pd,Case s,cudnnDataType_t type=fp32,cudnnDataType_t out=fp32) {
        DNN(k200CudnnSetDevice(handle,pd));
        DNN(k200CudnnSetWeightCache(handle,8));
        DNN(cudnnSetTensor4dDescriptor(x,nchw,type,s.n,s.c,s.h,s.w));
        DNN(cudnnSetFilter4dDescriptor(w,type,nchw,s.f,s.c/s.groups,s.kh,s.kw));
        DNN(cudnnSetConvolutionGroupCount(conv,s.groups));
        DNN(cudnnSetConvolution2dDescriptor(conv,s.ph,s.pw,s.sh,s.sw,s.dh,s.dw,corr,fp32));
        int n,c,h,width;
        DNN(cudnnGetConvolution2dForwardOutputDim(conv,x,w,&n,&c,&h,&width));
        CHECK(n==s.n && c==s.f && h==s.oh() && width==s.ow());
        DNN(cudnnSetTensor4dDescriptor(y,nchw,out,n,c,h,width));
        DNN(cudnnSetTensor4dDescriptor(b,nchw,fp32,1,c,1,1));
        DNN(cudnnSetActivationDescriptor(relu,CUDNN_ACTIVATION_RELU,ignore_nan,0));
        size_t workspace=1;
        DNN(cudnnGetConvolutionForwardWorkspaceSize(handle,x,w,conv,y,alg,&workspace));
        CHECK(workspace==0);
    }
};

// Iterate over input pixels and scatter into valid output positions.
// The CPU mock implements a different gather traversal.
template<class T> std::vector<float> reference(Case p,const std::vector<T> &x,const std::vector<T> &w) {
    std::vector<double> acc(p.outputs());
    const int step=p.c/p.groups,block=p.f/p.groups,oh=p.oh(),ow=p.ow();
    for(int i=0;i<p.inputs();++i) {
        const int n=i/(p.c*p.h*p.w),c=i/(p.h*p.w)%p.c,y=i/p.w%p.h,xcol=i%p.w;
        const int base=(c/step)*block;
        for(int kh=0;kh<p.kh;++kh)for(int kw=0;kw<p.kw;++kw) {
            int u=y+p.ph-kh*p.dh,v=xcol+p.pw-kw*p.dw;
            if(u<0 || v<0 || u%p.sh || v%p.sw || u/p.sh>=oh || v/p.sw>=ow)continue;
            for(int f=base;f<base+block;++f) {
                int wi=((f*step+c%step)*p.kh+kh)*p.kw+kw;
                acc[((n*p.f+f)*oh+u/p.sh)*ow+v/p.sw]+=double(float(x[i]))*float(w[wi]);
            }
        }
    }
    return {acc.begin(),acc.end()};
}

template<class T,class Y=float> void convolution(int pd,Case p) {
    Network net(pd,p,storage<T>(),storage<Y>());
    auto a=random_values<T>(p.inputs(),501),w=random_values<T>(p.weights(),502);
    auto z=random_values<Y>(p.outputs(),503);
    auto bias=random_values<>(p.f,504);
    auto raw=reference(p,a,w),expected=raw;
    Device<T> dx(a),dw(w);
    Device<float> db(bias);
    Device<Y> dy(z);
    const double tol=std::is_same_v<Y,float>?.0015:std::is_same_v<Y,half>?.002:.006;
    const uint64_t src=4ull*p.inputs(),weights=4ull*p.weights(),dst=4ull*p.outputs();
    auto h=net.handle.value;
    DNN(cudnnConvolutionForward(h,&alpha,net.x,dx.p,net.w,dw.p,net.conv,alg,
                                nullptr,0,&beta,net.y,dy.p));
    for(int i=0;i<p.outputs();++i)expected[i]=alpha*raw[i]+beta*float(z[i]);
    double worst=compare(dy.read(),expected,tol);
    auto first=stats(h);
    CHECK(first.uploaded==src+weights+dst && first.downloaded==dst &&
          first.filter_hits==0 && first.cached_filter_bytes==weights);
    BAD(k200CudnnSetDevice(h,pd));
    BAD(k200CudnnSetWeightCache(h,4));

    // Residual Z is the previous output, read before it is overwritten.
    auto previous=dy.read();
    DNN(cudnnConvolutionBiasActivationForward(h,&alpha,net.x,dx.p,net.w,dw.p,net.conv,alg,nullptr,0,
                                              &beta,net.y,dy.p,net.b,db.p,net.relu,net.y,dy.p));
    for(int i=0;i<p.outputs();++i)expected[i]=std::max(0.f,
        alpha*raw[i]+beta*float(previous[i])+bias[i/(p.oh()*p.ow())%p.f]);
    worst=std::max(worst,compare(dy.read(),expected,tol));
    auto second=stats(h);
    CHECK(second.filter_hits==1 && second.uploaded-first.uploaded==src+dst+4ull*p.f &&
          second.downloaded-first.downloaded==dst && second.kernels-first.kernels==6);

    // Change filter contents without changing the CUDA allocation.
    for(auto &f:w) f=T(-float(f));
    CUDA(cudaMemcpy(dw.p,w.data(),w.size()*sizeof(T),cudaMemcpyHostToDevice));
    DNN(cudnnConvolutionBiasActivationForward(h,&one,net.x,dx.p,net.w,dw.p,net.conv,alg,nullptr,0,
                                              &zero,nullptr,nullptr,net.b,db.p,net.relu,net.y,dy.p));
    for(int i=0;i<p.outputs();++i)expected[i]=std::max(0.f,-raw[i]+bias[i/(p.oh()*p.ow())%p.f]);
    worst=std::max(worst,compare(dy.read(),expected,tol));
    auto third=stats(h);
    CHECK(third.convolutions==3 && third.filter_hits==1 && third.uploaded-second.uploaded==
          src+weights+4ull*p.f && third.downloaded-second.downloaded==dst);
    if (std::is_same_v<T,float> && p.groups==1 && p.n==2) {
        DNN(cudnnSetActivationDescriptor(net.relu,CUDNN_ACTIVATION_SWISH,ignore_nan,0));
        auto residual=dy.read();
        DNN(cudnnConvolutionBiasActivationForward(h,&alpha,net.x,dx.p,net.w,dw.p,net.conv,alg,nullptr,0,
                                                  &beta,net.y,dy.p,net.b,db.p,net.relu,net.y,dy.p));
        for(int i=0;i<p.outputs();++i) {
            double u=-alpha*raw[i]+beta*float(residual[i])+bias[i/(p.oh()*p.ow())%p.f];
            expected[i]=float(u/(1+std::exp(-u)));
        }
        worst=std::max(worst,compare(dy.read(),expected,tol,"conv_residual_swish"));
        CHECK(stats(h).kernels-third.kernels==7);
    }
    auto final_stats=stats(h);
    std::printf("conv %s PD%d input=%d output=%d NCHW=%d,%d,%d,%d groups=%d max_relative_L2=%.9g "
                "weight_hits=%llu reserved_bytes=%llu\n",p.name,pd,int(storage<T>()),int(storage<Y>()),
                p.n,p.c,p.h,p.w,p.groups,worst,(unsigned long long)final_stats.filter_hits,
                (unsigned long long)final_stats.reserved_bytes);
}

void descriptors() {
    Network net(0,cases[0]);
    auto h=net.handle.value;
    int n,c,rows,cols,ns,cs,hs,ws;
    cudnnDataType_t type;
    cudnnTensorFormat_t fmt;
    DNN(cudnnGetTensor4dDescriptor(net.x,&type,&n,&c,&rows,&cols,&ns,&cs,&hs,&ws));
    CHECK(type==fp32 && n==2 && c==16 && rows==16 && cols==24 && ns==6144 && cs==384 && hs==24 && ws==1);
    int dims[4]{},strides[4]{},rank=0;
    DNN(cudnnGetTensorNdDescriptor(net.x,4,&type,&rank,dims,strides));
    CHECK(rank==4 && strides[1]==cs);
    DNN(cudnnSetTensorNdDescriptor(net.x,type,4,dims,strides));
    NO(cudnnSetTensorNdDescriptor(net.x,type,3,dims,strides));
    BAD(cudnnGetTensorNdDescriptor(net.x,3,&type,&rank,dims,strides));
    DNN(cudnnSetTensor4dDescriptorEx(net.x,type,n,c,rows,cols,ns,cs,hs,ws));
    NO(cudnnSetTensor4dDescriptorEx(net.x,type,n,c,rows,cols,ns+1,cs,hs,ws));
    NO(cudnnSetTensor4dDescriptor(net.x,CUDNN_TENSOR_NCHW_VECT_C,fp32,1,2,3,4));
    NO(cudnnSetTensor4dDescriptor(net.x,nchw,fp32,1,1,INT_MAX,INT_MAX));
    NO(cudnnSetTensor4dDescriptor(net.x,nchw,CUDNN_DATA_DOUBLE,1,1,2,2));
    BAD(cudnnSetTensor4dDescriptor(net.x,nchw,fp32,1,-1,2,2));
    size_t bytes=0;
    DNN(cudnnGetTensorSizeInBytes(net.x,&bytes)); CHECK(bytes==49152);
    DNN(cudnnGetFilter4dDescriptor(net.w,&type,&fmt,&n,&c,&rows,&cols));
    CHECK(type==fp32 && fmt==nchw && n==16 && c==16 && rows==3 && cols==3);
    DNN(cudnnGetFilterNdDescriptor(net.w,4,&type,&fmt,&rank,dims));
    CHECK(rank==4 && dims[1]==16);
    DNN(cudnnSetFilterNdDescriptor(net.w,type,fmt,4,dims));
    DNN(cudnnGetFilterSizeInBytes(net.w,&bytes)); CHECK(bytes==9216);
    NO(cudnnSetFilter4dDescriptor(net.w,CUDNN_DATA_INT8,nchw,1,1,3,3));
    NO(cudnnSetConvolution2dDescriptor(net.conv,0,0,1,1,1,1,CUDNN_CONVOLUTION,fp32));
    BAD(cudnnSetConvolution2dDescriptor(net.conv,1,1,0,1,1,1,corr,fp32));
    int pad[2]{},stride[2]{},dil[2]{},groups=0;
    cudnnConvolutionMode_t mode;
    DNN(cudnnGetConvolutionNdDescriptor(net.conv,2,&rank,pad,stride,dil,&mode,&type));
    CHECK(rank==2 && pad[0]==1 && stride[0]==1 && dil[1]==1 && mode==corr && type==fp32);
    DNN(cudnnSetConvolutionNdDescriptor(net.conv,rank,pad,stride,dil,mode,type));
    DNN(cudnnGetConvolutionNdForwardOutputDim(net.conv,net.x,net.w,4,dims));
    CHECK(dims[0]==2 && dims[1]==16 && dims[2]==16 && dims[3]==24);
    BAD(cudnnSetConvolutionGroupCount(net.conv,0));
    DNN(cudnnSetConvolutionGroupCount(net.conv,3));
    BAD(cudnnGetConvolutionNdForwardOutputDim(net.conv,net.x,net.w,4,dims));
    DNN(cudnnSetConvolutionGroupCount(net.conv,1));
    DNN(cudnnGetConvolutionGroupCount(net.conv,&groups)); CHECK(groups==1);
    NO(cudnnSetConvolutionMathType(net.conv,CUDNN_FMA_MATH));
    DNN(cudnnSetConvolutionMathType(net.conv,CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION));
    cudnnMathType_t math;
    DNN(cudnnGetConvolutionMathType(net.conv,&math));
    CHECK(math==CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION);
    int count=0;
    cudnnConvolutionFwdAlgo_t choice;
    DNN(cudnnGetConvolutionForwardAlgorithmMaxCount(h,&count)); CHECK(count==1);
    DNN(cudnnGetConvolutionForwardAlgorithm(h,net.x,net.w,net.conv,net.y,
                                           CUDNN_CONVOLUTION_FWD_NO_WORKSPACE,0,&choice));
    CHECK(choice==alg);
    cudnnConvolutionFwdAlgoPerf_t perf{};
    DNN(cudnnGetConvolutionForwardAlgorithm_v7(h,net.x,net.w,net.conv,net.y,1,&count,&perf));
    CHECK(count==1 && perf.algo==alg && perf.memory==0 && perf.mathType==math &&
          perf.status==CUDNN_STATUS_SUCCESS);
    BAD(cudnnGetConvolutionForwardAlgorithm_v7(h,net.x,net.w,net.conv,net.y,0,&count,&perf));
    NO(cudnnGetConvolutionForwardWorkspaceSize(h,net.x,net.w,net.conv,net.y,
                                             CUDNN_CONVOLUTION_FWD_ALGO_FFT,&bytes));
    cudnnActivationMode_t activation;
    cudnnNanPropagation_t nan;
    double coef=0;
    NO(cudnnSetActivationDescriptor(net.relu,CUDNN_ACTIVATION_ELU,ignore_nan,-1));
    BAD(cudnnSetActivationDescriptor(net.relu,CUDNN_ACTIVATION_CLIPPED_RELU,ignore_nan,-1));
    DNN(cudnnGetActivationDescriptor(net.relu,&activation,&nan,&coef));
    CHECK(activation==CUDNN_ACTIVATION_RELU && nan==ignore_nan && coef==0);
    cudaStream_t stream=nullptr,found=nullptr;
    CUDA(cudaStreamCreate(&stream));
    DNN(cudnnSetStream(h,stream)); DNN(cudnnGetStream(h,&found)); CHECK(found==stream);
    CUDA(cudaStreamDestroy(stream));
    BAD(cudnnGetStream(h,&found)); BAD(cudnnSetStream(h,stream));
    DNN(cudnnSetStream(h,nullptr));
    BAD(k200CudnnSetDevice(h,2)); BAD(k200CudnnSetWeightCache(h,513));
    cudnnTensorDescriptor_t stale;
    DNN(cudnnCreateTensorDescriptor(&stale));
    BAD(cudnnGetTensorSizeInBytes(stale,&bytes)); DNN(cudnnDestroyTensorDescriptor(stale));
    BAD(cudnnDestroyTensorDescriptor(stale)); BAD(cudnnGetTensorSizeInBytes(stale,&bytes));
    cudnnHandle_t other;
    DNN(cudnnCreate(&other)); DNN(cudnnDestroy(other));
    CHECK(cudnnDestroy(other)==CUDNN_STATUS_NOT_INITIALIZED);
    CHECK(stats(h).calls==0);
    std::puts("descriptor sizes, round trips, bounds, algorithm and stream lifetime passed");
}

void rejections() {
    const auto &p=cases[0];
    Network net(0,p);
    auto h=net.handle.value;
    auto init=random_values<>(p.outputs(),905);
    Device<float> dx(random_values<>(p.inputs(),911)),dy(init),dw(random_values<>(p.weights(),904));
    Device<float> small(p.outputs()-1),bias(16);
    auto conv=[&](const float *a,const void *x,const void *w,void *y,void *work=nullptr,size_t bytes=0){
        return cudnnConvolutionForward(h,a,net.x,x,net.w,w,net.conv,alg,work,bytes,&zero,net.y,y);
    };
    float nan=std::numeric_limits<float>::quiet_NaN();
    BAD(conv(nullptr,dx.p,dw.p,dy.p));
    BAD(conv(&nan,dx.p,dw.p,dy.p));
    BAD(conv(dx.p,dx.p,dw.p,dy.p));
    BAD(conv(&one,init.data(),dw.p,dy.p));
    BAD(conv(&one,dx.p+1,dw.p,dy.p));
    BAD(conv(&one,dx.p,dw.p+1,dy.p));
    BAD(conv(&one,dx.p,dw.p,small.p));
    BAD(conv(&one,dx.p,dw.p,dy.p,nullptr,3));
    BAD(conv(&one,dx.p,dw.p,dy.p,bias.p,65));
    BAD(conv(&one,dx.p,dw.p,dy.p,dy.p,16));
    BAD(conv(&one,dx.p,dw.p,dx.p));
    BAD(conv(&one,dx.p,dy.p,dy.p));
    BAD(conv(&one,dx.p,dw.p,static_cast<char *>(static_cast<void *>(dy.p))+1));
    NO(cudnnConvolutionForward(h,&one,net.x,dx.p,net.w,dw.p,net.conv,CUDNN_CONVOLUTION_FWD_ALGO_DIRECT,
                                nullptr,0,&zero,net.y,dy.p));
    BAD(cudnnConvolutionBiasActivationForward(h,&one,net.x,dx.p,net.w,dw.p,net.conv,alg,nullptr,0,
                                              &one,net.y,nullptr,net.b,bias.p,net.relu,net.y,dy.p));
    BAD(cudnnConvolutionBiasActivationForward(h,&one,net.x,dx.p,net.w,dw.p,net.conv,alg,nullptr,0,
                                              &zero,nullptr,nullptr,net.y,dx.p,net.relu,net.y,dy.p));
    BAD(cudnnSoftmaxForward(h,CUDNN_SOFTMAX_LOG,CUDNN_SOFTMAX_MODE_INSTANCE,&one,net.x,
                            dx.p+1,&zero,net.y,dy.p));
    Device<float> overlap(p.inputs()+1);
    BAD(cudnnActivationForward(h,net.relu,&one,net.x,overlap.p,&zero,net.y,overlap.p+1));
    CUDA(cudaMemcpy(dx.p,&nan,4,cudaMemcpyHostToDevice));
    BAD(conv(&one,dx.p,dw.p,dy.p));
    CHECK(stats(h).calls==0 && dy.read()==init);
#ifdef CPU_TEST_ONLY
    CUDA(cudaMemcpy(dx.p,&one,4,cudaMemcpyHostToDevice));
    k200dnn::inactive=true;
    CHECK(conv(&one,dx.p,dw.p,dy.p)==CUDNN_STATUS_NOT_INITIALIZED);
    k200dnn::inactive=false;
    k200dnn::fail_submit=true;
    CHECK(conv(&one,dx.p,dw.p,dy.p)==CUDNN_STATUS_EXECUTION_FAILED);
    CHECK(std::strstr(k200CudnnLastError(),"simulated"));
    k200dnn::fail_submit=false;
    CHECK(conv(&one,dx.p,dw.p,dy.p)==CUDNN_STATUS_EXECUTION_FAILED);
    CHECK(stats(h).calls==0 && dy.read()==init);
#endif
    std::puts("wrong pointers, overlapping ranges, nonfinite data and unsupported calls rejected");
}

void pointwise(int pd) {
    Session h;
    Tensor t,bias,t16;
    Act ad;
    DNN(k200CudnnSetDevice(h,pd));
    constexpr int batch=2,ch=16,rows=8,cols=9,plane=rows*cols,len=batch*ch*plane;
    DNN(cudnnSetTensor4dDescriptor(t,nchw,fp32,batch,ch,rows,cols));
    DNN(cudnnSetTensor4dDescriptor(bias,nchw,fp32,1,ch,1,1));
    DNN(cudnnSetTensor4dDescriptor(t16,nchw,CUDNN_DATA_HALF,batch,ch,rows,cols));
    const auto x=random_values<>(len,708),b=random_values<>(ch,711);
    std::vector<float> expected(len);
    Device<float> a(x),v(b),y(len);
    Device<half> tmp(len);
    double worst=0;
    for (auto fn:{CUDNN_ACTIVATION_RELU,CUDNN_ACTIVATION_SIGMOID,CUDNN_ACTIVATION_TANH,
                  CUDNN_ACTIVATION_CLIPPED_RELU,CUDNN_ACTIVATION_IDENTITY,CUDNN_ACTIVATION_SWISH}) {
        const char *labels[]={"sigmoid","relu","tanh","clipped_relu","elu","identity","swish"};
        const char *label=labels[int(fn)];
        DNN(cudnnSetActivationDescriptor(ad,fn,CUDNN_PROPAGATE_NAN,.25));
        std::vector<float> direct(len);
        for(int i=0;i<len;++i) {
            double z=x[i];
            if(fn==CUDNN_ACTIVATION_RELU) z=std::max(0.,z);
            if(fn==CUDNN_ACTIVATION_SIGMOID) z=1/(1+std::exp(-z));
            if(fn==CUDNN_ACTIVATION_TANH) z=std::tanh(z);
            if(fn==CUDNN_ACTIVATION_CLIPPED_RELU) z=std::clamp(z,0.,.25);
            if(fn==CUDNN_ACTIVATION_SWISH) z=z/(1+std::exp(-z));
            expected[i]=float(alpha*z+beta*x[i]);
            direct[i]=float(z);
        }
        if(diagnose) {
            std::printf("direct ");
            DNN(cudnnActivationForward(h,ad,&one,t,a.p,&zero,t,y.p));
            compare(y.read(),direct,.0005,label);
            std::printf("scaled in-place ");
        }
        CUDA(cudaMemcpy(y.p,a.p,len*4,cudaMemcpyDeviceToDevice));
        DNN(cudnnActivationForward(h,ad,&alpha,t,y.p,&beta,t,y.p));
        worst=std::max(worst,compare(y.read(),expected,.0005,label));
    }
    DNN(cudnnSetTensor(h,t,y.p,&alpha));
    DNN(cudnnScaleTensor(h,t,y.p,&beta));
    for (float f:y.read()) CHECK(f==alpha*beta);
    DNN(cudnnAddTensor(h,&alpha,bias,v.p,&beta,t,y.p));
    for (int i=0;i<len;++i)expected[i]=alpha*b[(i/plane)%ch]+beta*(alpha*beta);
    worst=std::max(worst,compare(y.read(),expected));
    // With beta=0 an uninitialized destination must never reach the device.
    CUDA(cudaMemset(y.p,0xff,len*4));
    DNN(cudnnAddTensor(h,&one,bias,v.p,&zero,t,y.p));
    for (int i=0;i<len;++i)expected[i]=b[(i/plane)%ch];
    worst=std::max(worst,compare(y.read(),expected));
    DNN(cudnnTransformTensor(h,&one,t,a.p,&zero,t16,tmp.p));
    DNN(cudnnTransformTensor(h,&one,t16,tmp.p,&zero,t,y.p));
    worst=std::max(worst,compare(y.read(),x));
    for(auto mode:{CUDNN_SOFTMAX_MODE_INSTANCE,CUDNN_SOFTMAX_MODE_CHANNEL}) {
        const bool channel=mode==CUDNN_SOFTMAX_MODE_CHANNEL;
        const int step=channel?plane:1, width=channel?ch:ch*plane;
        DNN(cudnnSoftmaxForward(h,CUDNN_SOFTMAX_ACCURATE,mode,&one,t,a.p,&zero,t,y.p));
        for(int n=0;n<batch;++n)for(int j=0;j<step;++j) {
            const int start=n*ch*plane+j;
            double sum=0;
            for(int k=0;k<width;++k)sum+=std::exp(double(x[start+k*step]));
            for(int k=0;k<width;++k)expected[start+k*step]=float(std::exp(double(x[start+k*step]))/sum);
        }
        worst=std::max(worst,compare(y.read(),expected,.0005,channel?"softmax_channel":"softmax_instance"));
    }
    std::printf("activation, scaling, broadcast, FP16 transform and softmax PD%d max_relative_L2=%.9g\n",
                pd,worst);
}

void pooling(int pd) {
    Session handle;
    Tensor src,dst;
    Pool pool;
    DNN(k200CudnnSetDevice(handle,pd));
    constexpr int n=2,c=16,h=16,w=24,kh=3,kw=3,sh=2,sw=2,pad=1;
    DNN(cudnnSetTensor4dDescriptor(src,nchw,fp32,n,c,h,w));
    auto x=random_values<>(n*c*h*w,901);
    Device<float> a(x);
    double worst=0;
    for (auto mode:{CUDNN_POOLING_MAX,CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING,
                     CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING}) {
        DNN(cudnnSetPooling2dDescriptor(pool,mode,ignore_nan,kh,kw,pad,pad,sh,sw));
        int batch,channels,oh,ow,ky,kx,py,px,sy,sx;
        cudnnPoolingMode_t kind;
        cudnnNanPropagation_t nan;
        DNN(cudnnGetPooling2dDescriptor(pool,&kind,&nan,&ky,&kx,&py,&px,&sy,&sx));
        CHECK(kind==mode && nan==ignore_nan && ky==kh && kx==kw && py==pad && px==pad &&
              sy==sh && sx==sw);
        DNN(cudnnGetPooling2dForwardOutputDim(pool,src,&batch,&channels,&oh,&ow));
        CHECK(batch==n && channels==c && oh==8 && ow==12);
        DNN(cudnnSetTensor4dDescriptor(dst,nchw,fp32,n,c,oh,ow));
        auto expected=random_values<>(n*c*oh*ow,902);
        Device<float> y(expected);
        DNN(cudnnPoolingForward(handle,pool,&alpha,src,a.p,&beta,dst,y.p));
        for(int i=0;i<n*c*oh*ow;++i) {
            int plane=i/(oh*ow),top=(i/ow%oh)*sh-pad,left=(i%ow)*sw-pad;
            int y0=std::max(top,0),y1=std::min(top+kh,h);
            int x0=std::max(left,0),x1=std::min(left+kw,w);
            float hi=-1.f; double sum=0;
            for(int r=y0;r<y1;++r)for(int j=x0;j<x1;++j) {
                const float u=x[(plane*h+r)*w+j];
                sum+=u; hi=std::max(hi,u);
            }
            const int area=mode==CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING?kh*kw:(y1-y0)*(x1-x0);
            const float value=mode==CUDNN_POOLING_MAX ? hi : float(sum/area);
            expected[i]=alpha*value+beta*expected[i];
        }
        const char *name=mode==CUDNN_POOLING_MAX ? "pool_max" :
            mode==CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING ? "avg_include" : "avg_exclude";
        worst=std::max(worst,compare(y.read(),expected,.0015,name));
    }
    std::printf("max and average pool PD%d max_relative_L2=%.9g\n",pd,worst);
}

// Reorder a canonical NCHW vector using channel-interleaved writes.
template<class T> std::vector<T> nhwc(const std::vector<T> &in,int n,int c,int h,int w) {
    std::vector<T> out;
    out.reserve(in.size());
    for(int i=0;i<n;++i)for(int j=0;j<h*w;++j)for(int k=0;k<c;++k)
        out.push_back(in[(i*c+k)*h*w+j]);
    CHECK(out.size()==in.size());
    return out;
}
#ifdef CPU_TEST_ONLY
// Cover small/odd shapes, the channel tile boundaries, and independent layouts
// for X, W and Y. Keep the extended shape sweep off the hardware path.
template<class T> void sweep(int pd) {
    std::minstd_rand rng(975);
    auto sample=[&](int limit){return int(rng()%limit);};
    double worst=0;
    for (int i=0;i<64;++i) {
        const int groups=sample(4)+1;
        const int block[]={1,2,3,4,31,32,33,65};
        const int step=block[i/8];
        const int kh=1+sample(3),kw=1+sample(3),dh=1+sample(2),dw=1+sample(2);
        const Case p{"layout",1+sample(3),step*groups,(kh-1)*dh+1+sample(4),
                     (kw-1)*dw+1+sample(4),groups*(1+sample(6)),kh,kw,sample(kh),sample(kw),
                     1+sample(3),1+sample(3),dh,dw,groups};
        Network net(pd,p,storage<T>());
        auto a=random_values<T>(p.inputs(),256+i),w=random_values<T>(p.weights(),457+i);
        auto y=reference(p,a,w);
        constexpr auto layout=CUDNN_TENSOR_NHWC;
        if (i&1) {
            DNN(cudnnSetTensor4dDescriptor(net.x,layout,storage<T>(),p.n,p.c,p.h,p.w));
            a=nhwc(a,p.n,p.c,p.h,p.w);
        }
        if (i&2) {
            DNN(cudnnSetFilter4dDescriptor(net.w,storage<T>(),layout,p.f,step,p.kh,p.kw));
            w=nhwc(w,p.f,step,p.kh,p.kw);
        }
        if (i&4) {
            DNN(cudnnSetTensor4dDescriptor(net.y,layout,fp32,p.n,p.f,p.oh(),p.ow()));
            y=nhwc(y,p.n,p.f,p.oh(),p.ow());
        }
        Device<T> dx(a),dwgt(w);
        Device<float> dy(p.outputs());
        DNN(cudnnConvolutionForward(net.handle,&one,net.x,dx.p,net.w,dwgt.p,net.conv,alg,
                                    nullptr,0,&zero,net.y,dy.p));
        worst=std::max(worst,compare(dy.read(),y,1.e-5));
        DNN(cudnnTransformTensor(net.handle,&one,net.x,dx.p,&zero,net.x,dx.p));
        auto round_trip=dx.read();
        CHECK(!std::memcmp(round_trip.data(),a.data(),a.size()*sizeof(T)));
    }
    std::printf("mock shape sweep input=%d cases=64 max_relative_L2=%.9g\n",int(storage<T>()),worst);
}
#endif

void layouts(int pd) {
    const auto p=cases[1];
    const int k=p.c/p.groups;
    constexpr auto layout=CUDNN_TENSOR_NHWC;
    Network net(pd,p);
    auto h=net.handle.value;
    DNN(cudnnSetTensor4dDescriptor(net.x,layout,fp32,p.n,p.c,p.h,p.w));
    DNN(cudnnSetFilter4dDescriptor(net.w,fp32,layout,p.f,k,p.kh,p.kw));
    DNN(cudnnSetTensor4dDescriptorEx(net.y,fp32,p.n,p.f,p.oh(),p.ow(),
                                     p.f*p.oh()*p.ow(),1,p.f*p.ow(),p.f));
    int rank=0,dims[4],strides[4];
    cudnnDataType_t type;
    cudnnTensorFormat_t fmt;
    DNN(cudnnGetFilterNdDescriptor(net.w,4,&type,&fmt,&rank,dims));
    CHECK(fmt==layout && rank==4 && dims[1]==k);
    DNN(cudnnGetTensorNdDescriptor(net.y,4,&type,&rank,dims,strides));
    CHECK(strides[0]==p.f*p.oh()*p.ow() && strides[1]==1 && strides[2]==p.f*p.ow() &&
          strides[3]==p.f);
    DNN(cudnnSetTensorNdDescriptor(net.y,type,rank,dims,strides));
    auto x=random_values<>(p.inputs(),215),w=random_values<>(p.weights(),216);
    auto xrow=nhwc(x,p.n,p.c,p.h,p.w),wrow=nhwc(w,p.f,k,p.kh,p.kw);
    Device<float> dx(xrow),dw(wrow),dy(p.outputs());
    auto run=[&](const std::vector<float> &weights) {
        DNN(cudnnConvolutionForward(h,&one,net.x,dx.p,net.w,dw.p,net.conv,alg,nullptr,0,&zero,net.y,dy.p));
        auto ref=reference(p,x,weights);
        return compare(dy.read(),nhwc(ref,p.n,p.f,p.oh(),p.ow()));
    };
    double worst=run(w);
    // Byte-identical weights with another physical layout must be reloaded.
    DNN(cudnnSetFilter4dDescriptor(net.w,fp32,nchw,p.f,k,p.kh,p.kw));
    worst=std::max(worst,run(wrow));
    CHECK(stats(h).filter_hits==0);
    worst=std::max(worst,run(wrow));
    CHECK(stats(h).filter_hits==1);
    Tensor half_desc;
    DNN(cudnnSetTensor4dDescriptor(half_desc,layout,CUDNN_DATA_HALF,p.n,p.c,p.h,p.w));
    Device<half> tmp(p.inputs());
    DNN(cudnnTransformTensor(h,&one,net.x,dx.p,&zero,half_desc,tmp.p));
    DNN(cudnnSetTensor4dDescriptor(net.x,nchw,fp32,p.n,p.c,p.h,p.w));
    DNN(cudnnTransformTensor(h,&one,half_desc,tmp.p,&zero,net.x,dx.p));
    worst=std::max(worst,compare(dx.read(),x));
    std::printf("NHWC group convolution, mixed precision layout and cache key PD%d max_relative_L2=%.9g\n",
                pd,worst);
}

void batch_norm(int pd) {
    Session h;
    Tensor input,params;
    DNN(k200CudnnSetDevice(h,pd));
    constexpr int n=2,c=16,rows=8,cols=9,plane=rows*cols,len=n*c*plane;
    constexpr double epsilon=.03125;
    DNN(cudnnSetTensor4dDescriptor(input,nchw,fp32,n,c,rows,cols));
    NO(cudnnDeriveBNTensorDescriptor(params,input,CUDNN_BATCHNORM_SPATIAL_PERSISTENT));
    const auto x=random_values<>(len,261);
    double worst=0;
    for (auto mode:{CUDNN_BATCHNORM_SPATIAL,CUDNN_BATCHNORM_PER_ACTIVATION}) {
        DNN(cudnnDeriveBNTensorDescriptor(params,input,mode));
        const int features=mode==CUDNN_BATCHNORM_SPATIAL?c:c*plane;
        size_t bytes=0;
        DNN(cudnnGetTensorSizeInBytes(params,&bytes)); CHECK(bytes==features*4ull);
        auto gain=random_values<>(features,263),bias=random_values<>(features,264),
             mean=random_values<>(features,265),variance=random_values<>(features,266);
        for(float &v:variance) v=.25f+std::abs(v);
        variance[0]=0.f; // exercise the epsilon term and inverse standard deviation
        Device<float> dx(x),scale(gain),offset(bias),mu(mean),var(variance);
        auto run=[&](double eps) {
            return cudnnBatchNormalizationForwardInference(h,mode,&alpha,&beta,input,dx.p,input,dx.p,
                params,scale.p,offset.p,mu.p,var.p,eps);
        };
        BAD(run(0));
        BAD(run(std::numeric_limits<double>::quiet_NaN()));
        CUDA(cudaMemcpy(var.p,&beta,4,cudaMemcpyHostToDevice));
        BAD(run(epsilon));
        CHECK(dx.read()==x);
        CUDA(cudaMemcpy(var.p,variance.data(),4,cudaMemcpyHostToDevice));
        auto before=stats(h);
        DNN(run(epsilon));
        auto after=stats(h);
        CHECK(after.kernels-before.kernels==9 && after.downloaded-before.downloaded==len*4 &&
              after.uploaded-before.uploaded==4*len+4*bytes);
        std::vector<float> expected(len);
        for(int i=0;i<len;++i) {
            int j=mode==CUDNN_BATCHNORM_SPATIAL?(i/plane)%c:i%(c*plane);
            double centered=double(x[i])-mean[j];
            double y=centered*gain[j]/std::sqrt(variance[j]+epsilon)+bias[j];
            expected[i]=float(alpha*y+beta*x[i]);
        }
        worst=std::max(worst,compare(dx.read(),expected,.0005,
            mode==CUDNN_BATCHNORM_SPATIAL?"bn_spatial":"bn_per_activation"));
    }
    std::printf("Batch normalization inference spatial and per activation PD%d max_relative_L2=%.9g\n",
                pd,worst);
}

void benchmark(int pd) {
    const auto &p=cases[0];
    Network net(pd,p);
    auto h=net.handle.value;
    auto a=random_values<>(p.inputs(),122),w=random_values<>(p.weights(),123),
         b=random_values<>(p.f,124);
    Device<float> dx(a),dw(w),db(b),dy(p.outputs());
    std::vector<double> times[2];
    k200CudnnStats per[2]{};
    auto run=[&](int mode,const std::vector<float> &expected,bool timed) {
        auto prior=stats(h);
        auto start=std::chrono::steady_clock::now();
        if (mode) {
            DNN(cudnnConvolutionBiasActivationForward(h,&one,net.x,dx.p,net.w,dw.p,net.conv,alg,
                nullptr,0,&zero,nullptr,nullptr,net.b,db.p,net.relu,net.y,dy.p));
        } else {
            DNN(cudnnConvolutionForward(h,&one,net.x,dx.p,net.w,dw.p,net.conv,alg,nullptr,0,
                                        &zero,net.y,dy.p));
            DNN(cudnnAddTensor(h,&one,net.b,db.p,&one,net.y,dy.p));
            DNN(cudnnActivationForward(h,net.relu,&one,net.y,dy.p,&zero,net.y,dy.p));
        }
        double elapsed=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        auto now=stats(h);
        compare(dy.read(),expected);
        if (!timed) return;
        times[mode].push_back(elapsed);
        auto &s=per[mode];
        s.kernels=now.kernels-prior.kernels;
        s.uploaded=now.uploaded-prior.uploaded;
        s.downloaded=now.downloaded-prior.downloaded;
        CHECK(s.kernels==3 && now.filter_hits-prior.filter_hits==1 &&
              s.uploaded==4ull*(p.inputs()+p.f+(mode?0:2*p.outputs())) &&
              s.downloaded==4ull*p.outputs()*(mode?1:3));
    };
    for(int i=-1;i<11;++i) {
        a=random_values<>(p.inputs(),314+i);
        CUDA(cudaMemcpy(dx.p,a.data(),a.size()*4,cudaMemcpyHostToDevice));
        auto expected=reference(p,a,w);
        for(int j=0;j<p.outputs();++j) expected[j]=std::max(0.f,expected[j]+b[j/(p.oh()*p.ow())%p.f]);
        run(i&1,expected,i>=0);
        run(1-(i&1),expected,i>=0);
    }
    for(int mode:{0,1}) {
        auto &v=times[mode];
        std::sort(v.begin(),v.end());
        std::printf("benchmark PD%d %s median_us=%.3f samples=%zu upload=%llu download=%llu kernels=%llu\n",
                    pd,mode?"combined":"separate",v[v.size()/2],v.size(),
                    (unsigned long long)per[mode].uploaded,(unsigned long long)per[mode].downloaded,
                    (unsigned long long)per[mode].kernels);
    }
}
} // namespace

int main(int argc,char **argv) {
    int pd=0;
    bool bench=false;
    for(int i=1;i<argc;++i) {
        if(!std::strcmp(argv[i],"--bench")) bench=true;
        else if(!std::strcmp(argv[i],"--diagnose")) diagnose=true;
        else if(!std::strcmp(argv[i],"--pd") && i+1<argc &&
                (!std::strcmp(argv[i+1],"0") || !std::strcmp(argv[i+1],"1"))) pd=argv[++i][0]-'0';
        else {std::fprintf(stderr,"usage: test_cuda_dnn [--pd 0|1] [--bench] [--diagnose]\n"); return 2;}
    }
    std::setvbuf(stdout,nullptr,_IOLBF,0);
#ifdef CPU_TEST_ONLY
    std::puts("CPU simulation only. Its timings do not measure K200 performance.");
#else
    if(!std::getenv("K200_GUARDED") || std::strcmp(std::getenv("K200_GUARDED"),"1")) {
        std::fprintf(stderr,"launch with ./run -- cuda/build/test_cuda_dnn\n"); return 2;
    }
#endif
    descriptors();
    rejections();
#ifdef CPU_TEST_ONLY
    sweep<float>(pd);
    sweep<half>(pd);
    sweep<nv_bfloat16>(pd);
#endif
    for(const auto &p:cases)convolution<float>(pd,p);
    convolution<half>(pd,cases[1]);
    convolution<nv_bfloat16>(pd,cases[4]);
    convolution<half,half>(pd,cases[2]);
    convolution<nv_bfloat16,nv_bfloat16>(pd,cases[0]);
    layouts(pd);
    pointwise(pd);
    batch_norm(pd);
    pooling(pd);
    if(bench)benchmark(pd);
    if(mismatches) {
        std::fprintf(stderr,"DNN relative L2 failures: %d\n",mismatches);
        return 1;
    }
    std::puts("DNN inference checks passed");
}
