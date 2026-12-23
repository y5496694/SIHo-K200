// Included in the C linkage block in dnn.inc. Rejected updates preserve the
// last usable descriptor, including its group and compute settings.
cudnnStatus_t cudnnSetConvolution2dDescriptor(cudnnConvolutionDescriptor_t t,int ph,int pw,
        int sh,int sw,int dh,int dw,cudnnConvolutionMode_t mode,cudnnDataType_t compute) {
    DNN_CALL(set_conv(convolutions(t),ph,pw,sh,sw,dh,dw,mode,compute));
}
cudnnStatus_t cudnnGetConvolution2dDescriptor(cudnnConvolutionDescriptor_t t,int *ph,int *pw,
        int *sh,int *sw,int *dh,int *dw,cudnnConvolutionMode_t *mode,cudnnDataType_t *type) {
    DNN_CALL(auto p=convolutions(t).window;
        check(p.sh && ph && pw && sh && sw && dh && dw && mode && type);
        *ph=p.ph; *pw=p.pw; *sh=p.sh; *sw=p.sw; *dh=p.dh; *dw=p.dw;
        *mode=CUDNN_CROSS_CORRELATION; *type=CUDNN_DATA_FLOAT);
}
cudnnStatus_t cudnnSetConvolutionNdDescriptor(cudnnConvolutionDescriptor_t t,int rank,
        const int *p,const int *s,const int *d,cudnnConvolutionMode_t mode,cudnnDataType_t type) {
    DNN_CALL(support(rank==2); check(p && s && d);
        set_conv(convolutions(t),p[0],p[1],s[0],s[1],d[0],d[1],mode,type));
}
cudnnStatus_t cudnnGetConvolutionNdDescriptor(cudnnConvolutionDescriptor_t t,int cap,
        int *rank,int *pad,int *stride,int *dil,cudnnConvolutionMode_t *mode,cudnnDataType_t *type) {
    if (cap<2 || !rank || !pad || !stride || !dil) return CUDNN_STATUS_BAD_PARAM;
    auto rc=cudnnGetConvolution2dDescriptor(t,pad,pad+1,stride,stride+1,dil,dil+1,mode,type);
    if(rc==CUDNN_STATUS_SUCCESS) *rank=2;
    return rc;
}
cudnnStatus_t cudnnSetConvolutionGroupCount(cudnnConvolutionDescriptor_t t,int groups) {
    DNN_CALL(check(groups>0); convolutions(t).window.groups=groups);
}
cudnnStatus_t cudnnGetConvolutionGroupCount(cudnnConvolutionDescriptor_t t,int *out) {
    DNN_CALL(check(out); *out=convolutions(t).window.groups);
}
cudnnStatus_t cudnnSetConvolutionMathType(cudnnConvolutionDescriptor_t t,cudnnMathType_t math) {
    DNN_CALL(support(math==CUDNN_DEFAULT_MATH || math==CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION);
             convolutions(t).math=math);
}
cudnnStatus_t cudnnGetConvolutionMathType(cudnnConvolutionDescriptor_t t,cudnnMathType_t *out) {
    DNN_CALL(check(out); *out=convolutions(t).math);
}
cudnnStatus_t cudnnGetConvolution2dForwardOutputDim(cudnnConvolutionDescriptor_t conv,
        cudnnTensorDescriptor_t x,cudnnFilterDescriptor_t w,int *n,int *c,int *h,int *width) {
    DNN_CALL(shape_out(geometry(x,w,conv).result,n,c,h,width));
}
cudnnStatus_t cudnnGetConvolutionNdForwardOutputDim(cudnnConvolutionDescriptor_t conv,
        cudnnTensorDescriptor_t x,cudnnFilterDescriptor_t w,int rank,int *a) {
    DNN_CALL(support(rank==4); check(a); shape_out(geometry(x,w,conv).result,a,a+1,a+2,a+3));
}
cudnnStatus_t cudnnGetConvolutionForwardAlgorithmMaxCount(cudnnHandle_t h,int *out) {
    DNN_CALL(session(h); check(out); *out=1);
}
cudnnStatus_t cudnnGetConvolutionForwardAlgorithm(cudnnHandle_t h,cudnnTensorDescriptor_t x,
        cudnnFilterDescriptor_t w,cudnnConvolutionDescriptor_t conv,cudnnTensorDescriptor_t y,
        cudnnConvolutionFwdPreference_t pref,size_t,cudnnConvolutionFwdAlgo_t *out) {
    DNN_CALL(session(h); spec(x,w,conv,y); check(out);
        support(pref==CUDNN_CONVOLUTION_FWD_NO_WORKSPACE || pref==CUDNN_CONVOLUTION_FWD_PREFER_FASTEST ||
                pref==CUDNN_CONVOLUTION_FWD_SPECIFY_WORKSPACE_LIMIT);
        *out=algorithm);
}
cudnnStatus_t cudnnGetConvolutionForwardAlgorithm_v7(cudnnHandle_t h,cudnnTensorDescriptor_t x,
        cudnnFilterDescriptor_t w,cudnnConvolutionDescriptor_t conv,cudnnTensorDescriptor_t y,
        int requested,int *returned,cudnnConvolutionFwdAlgoPerf_t *results) {
    DNN_CALL(session(h); check(requested>0 && returned && results); *returned=0; spec(x,w,conv,y);
        results[0]={algorithm,CUDNN_STATUS_SUCCESS,0.f,0,CUDNN_NON_DETERMINISTIC,convolutions(conv).math};
        *returned=1);
}
cudnnStatus_t cudnnGetConvolutionForwardWorkspaceSize(cudnnHandle_t h,cudnnTensorDescriptor_t x,
        cudnnFilterDescriptor_t w,cudnnConvolutionDescriptor_t conv,cudnnTensorDescriptor_t y,
        cudnnConvolutionFwdAlgo_t algo,size_t *out) {
    DNN_CALL(session(h); check(out); alg_ok(algo); spec(x,w,conv,y); *out=0);
}

cudnnStatus_t cudnnSetActivationDescriptor(cudnnActivationDescriptor_t t,cudnnActivationMode_t mode,
                                         cudnnNanPropagation_t nan,double coef) {
    DNN_CALL(check_nan(nan); check(std::isfinite(coef));
        support(mode==CUDNN_ACTIVATION_RELU || mode==CUDNN_ACTIVATION_IDENTITY ||
                mode==CUDNN_ACTIVATION_SIGMOID || mode==CUDNN_ACTIVATION_TANH ||
                mode==CUDNN_ACTIVATION_SWISH || mode==CUDNN_ACTIVATION_ELU ||
                mode==CUDNN_ACTIVATION_CLIPPED_RELU);
        if(mode==CUDNN_ACTIVATION_ELU)
            support(coef>=0 && coef<=std::numeric_limits<float>::max() && (coef==0 || float(coef)>0));
        if(mode==CUDNN_ACTIVATION_CLIPPED_RELU)
            check(coef>0 && coef<=std::numeric_limits<float>::max() && float(coef)>0);
        activations(t)={mode,nan,coef,true});
}
cudnnStatus_t cudnnGetActivationDescriptor(cudnnActivationDescriptor_t t,cudnnActivationMode_t *mode,
                                          cudnnNanPropagation_t *nan,double *coef) {
    DNN_CALL(auto v=activation(t); check(mode && nan && coef); *mode=v.mode; *nan=v.nan; *coef=v.coef);
}

cudnnStatus_t cudnnSetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t t,double beta) {
    DNN_CALL(check(activation(t).mode==CUDNN_ACTIVATION_SWISH);
        check(std::isfinite(beta) && beta>=0. && beta<=std::numeric_limits<float>::max() &&
              (beta==0. || float(beta)>0.f));
        activations(t).swish_beta=beta);
}
cudnnStatus_t cudnnGetActivationDescriptorSwishBeta(cudnnActivationDescriptor_t t,double *beta) {
    DNN_CALL(auto v=activation(t); check(beta && v.mode==CUDNN_ACTIVATION_SWISH); *beta=v.swish_beta);
}

cudnnStatus_t cudnnSetPooling2dDescriptor(cudnnPoolingDescriptor_t t,cudnnPoolingMode_t mode,
        cudnnNanPropagation_t nan,int kh,int kw,int ph,int pw,int sh,int sw) {
    DNN_CALL(check_nan(nan);
        support(mode==CUDNN_POOLING_MAX || mode==CUDNN_POOLING_MAX_DETERMINISTIC ||
                mode==CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING ||
                mode==CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING);
        check(kh>0 && kw>0 && sh>0 && sw>0 && ph>=0 && ph<=kh/2 && pw>=0 && pw<=kw/2);
        support(kh<65536 && kw<65536 && sh<65536 && sw<65536 && kh<=INT_MAX/kw);
        pools(t)={{kh,kw,ph,pw,sh,sw},mode,nan});
}
cudnnStatus_t cudnnGetPooling2dDescriptor(cudnnPoolingDescriptor_t t,cudnnPoolingMode_t *mode,
        cudnnNanPropagation_t *nan,int *kh,int *kw,int *ph,int *pw,int *sh,int *sw) {
    DNN_CALL(auto v=pools(t); auto p=v.window;
        check(p.sh && mode && nan && kh && kw && ph && pw && sh && sw);
        *mode=v.mode; *nan=v.nan; *kh=p.kh; *kw=p.kw; *ph=p.ph; *pw=p.pw; *sh=p.sh; *sw=p.sw);
}
cudnnStatus_t cudnnGetPooling2dForwardOutputDim(cudnnPoolingDescriptor_t p,cudnnTensorDescriptor_t x,
        int *n,int *c,int *h,int *w) {
    DNN_CALL(const auto d=tensor(x).shape; shape_out(output(d,d.c,pools(p).window),n,c,h,w));
}

cudnnStatus_t cudnnSetPoolingNdDescriptor(cudnnPoolingDescriptor_t t,cudnnPoolingMode_t mode,
        cudnnNanPropagation_t nan,int rank,const int *win,const int *pad,const int *stride) {
    if (rank!=2) return CUDNN_STATUS_NOT_SUPPORTED;
    if (!win || !pad || !stride) return CUDNN_STATUS_BAD_PARAM;
    return cudnnSetPooling2dDescriptor(t,mode,nan,win[0],win[1],pad[0],pad[1],stride[0],stride[1]);
}
cudnnStatus_t cudnnGetPoolingNdDescriptor(cudnnPoolingDescriptor_t t,int capacity,
        cudnnPoolingMode_t *mode,cudnnNanPropagation_t *nan,int *rank,int *win,int *pad,int *stride) {
    if (capacity<2 || !rank || !win || !pad || !stride) return CUDNN_STATUS_BAD_PARAM;
    auto rc=cudnnGetPooling2dDescriptor(t,mode,nan,win,win+1,pad,pad+1,stride,stride+1);
    if (rc==CUDNN_STATUS_SUCCESS) *rank=2;
    return rc;
}
cudnnStatus_t cudnnGetPoolingNdForwardOutputDim(cudnnPoolingDescriptor_t t,
        cudnnTensorDescriptor_t x,int rank,int *dims) {
    if (rank!=4) return CUDNN_STATUS_NOT_SUPPORTED;
    if (!dims) return CUDNN_STATUS_BAD_PARAM;
    return cudnnGetPooling2dForwardOutputDim(t,x,dims,dims+1,dims+2,dims+3);
}
