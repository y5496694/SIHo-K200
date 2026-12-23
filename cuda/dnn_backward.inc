// Inference-only transposed convolution. The same geometry check is used
// for algorithm selection, workspace queries and actual dispatch.
namespace {
namespace dn {
constexpr auto transpose_algorithm=CUDNN_CONVOLUTION_BWD_DATA_ALGO_0;
struct Spacing {
    int axis=0;
    Shape spaced{},aligned{};
};
struct TransposeSpec {
    Tensor dy,w,dx;
    Window conv;
    Spacing height,width;
};

Spacing spacing(Shape input,int axis,int step,int keep,int &pad) {
    // Inserting (step-1) zeros after every row/column also inserts them
    // after the last one. Retain exactly the trailing output padding.
    Shape spaced=input,aligned=input;
    const int dim=axis==2 ? input.h : input.w;
    check(keep>0 && keep<=int64_t(dim)*step && keep>int64_t(dim-1)*step);
    if (keep==dim) return {axis,input,input};
    support(size_t(input.count())<=max_elements/size_t(step));
    (axis==2 ? spaced.h : spaced.w)=dim*step;
    const int trim=dim*step-keep;
    // A leading strip plus a smaller symmetric pad has the same effect
    // as trimming the last zeros. This follows the resident image decoder
    // and reuses the zero buffer for both concatenations.
    if (pad>=trim) {
        pad-=trim;
        keep=dim*step+trim;
    }
    (axis==2 ? aligned.h : aligned.w)=keep;
    shape_ok(aligned);
    return {axis,spaced,aligned};
}

TransposeSpec transpose_spec(cudnnFilterDescriptor_t wd,cudnnTensorDescriptor_t yd,
        cudnnConvolutionDescriptor_t cd,cudnnTensorDescriptor_t xd) {
    auto dy=tensor(yd),w=filter(wd),dx=tensor(xd);
    auto p=convolutions(cd).window;
    check(w.type==dy.type && dx.shape.c%p.groups==0 && dy.shape.c%p.groups==0 &&
          w.shape.n==dy.shape.c && w.shape.c==dx.shape.c/p.groups);
    support(dx.type==dy.type || dx.type==CUDNN_DATA_FLOAT);
    p.kh=w.shape.h; p.kw=w.shape.w;
    check(output(dx.shape,w.shape.n,p)==dy.shape);
    // The forward output check guarantees these spans fit the padded dx.
    const int span_h=(p.kh-1)*p.dh, span_w=(p.kw-1)*p.dw;
    const int keep_h=dx.shape.h+2*p.ph-span_h, keep_w=dx.shape.w+2*p.pw-span_w;
    p.ph=span_h-p.ph;
    p.pw=span_w-p.pw;
    const auto height=spacing(dy.shape,2,p.sh,keep_h,p.ph);
    const auto width=spacing(height.aligned,3,p.sw,keep_w,p.pw);
    p.sh=p.sw=1;
    support(p.ph<65536 && p.pw<65536);
    check(output(width.aligned,dx.shape.c,p)==dx.shape);
    return {dy,w,dx,p,height,width};
}

void apply_spacing(Plan &p,Spacing v) {
    const auto src=p.shapes[p.current];
    if (src==v.spaced) return;
    const auto zeros=p.shapes[Scaled];
    check(v.spaced.count()-src.count()<=zeros.count());
    p.apply(Op::insert_zeros,v.spaced,Scaled,{},1.f,v.axis);
    if (v.spaced.count()<v.aligned.count()) {
        check(v.aligned.count()-v.spaced.count()<=zeros.count());
        p.apply(Op::pad_front,v.aligned,Scaled,{},1.f,v.axis);
    } else if (v.spaced.count()>v.aligned.count()) {
        p.apply(Op::trim_tail,v.aligned,Weight,{},1.f,v.axis);
    }
}
} // namespace dn
} // namespace

extern "C" {
cudnnStatus_t cudnnGetConvolutionBackwardDataAlgorithmMaxCount(cudnnHandle_t h,int *out) {
    DNN_CALL(session(h); check(out); *out=1);
}
cudnnStatus_t cudnnGetConvolutionBackwardDataAlgorithm(cudnnHandle_t h,cudnnFilterDescriptor_t wd,
        cudnnTensorDescriptor_t yd,cudnnConvolutionDescriptor_t cd,cudnnTensorDescriptor_t xd,
        cudnnConvolutionBwdDataPreference_t pref,size_t,cudnnConvolutionBwdDataAlgo_t *out) {
    DNN_CALL(session(h); check(out); transpose_spec(wd,yd,cd,xd);
        support(pref==CUDNN_CONVOLUTION_BWD_DATA_NO_WORKSPACE ||
                pref==CUDNN_CONVOLUTION_BWD_DATA_PREFER_FASTEST ||
                pref==CUDNN_CONVOLUTION_BWD_DATA_SPECIFY_WORKSPACE_LIMIT);
        *out=transpose_algorithm);
}
cudnnStatus_t cudnnGetConvolutionBackwardDataAlgorithm_v7(cudnnHandle_t h,cudnnFilterDescriptor_t wd,
        cudnnTensorDescriptor_t yd,cudnnConvolutionDescriptor_t cd,cudnnTensorDescriptor_t xd,
        int requested,int *returned,cudnnConvolutionBwdDataAlgoPerf_t *results) {
    DNN_CALL(session(h); check(requested>0 && returned && results); *returned=0;
        transpose_spec(wd,yd,cd,xd);
        results[0]={transpose_algorithm,CUDNN_STATUS_SUCCESS,0.f,0,CUDNN_NON_DETERMINISTIC,
                    convolutions(cd).math};
        *returned=1);
}
cudnnStatus_t cudnnGetConvolutionBackwardDataWorkspaceSize(cudnnHandle_t h,cudnnFilterDescriptor_t wd,
        cudnnTensorDescriptor_t yd,cudnnConvolutionDescriptor_t cd,cudnnTensorDescriptor_t xd,
        cudnnConvolutionBwdDataAlgo_t algo,size_t *out) {
    DNN_CALL(session(h); check(out); support(algo==transpose_algorithm);
        transpose_spec(wd,yd,cd,xd); *out=0);
}
cudnnStatus_t cudnnConvolutionBackwardData(cudnnHandle_t h,const void *alpha,
        cudnnFilterDescriptor_t wd,const void *w,cudnnTensorDescriptor_t yd,const void *dy,
        cudnnConvolutionDescriptor_t cd,cudnnConvolutionBwdDataAlgo_t algo,void *workspace,
        size_t bytes,const void *beta,cudnnTensorDescriptor_t xd,void *dx) {
    DNN_CALL(auto &s=session(h); support(algo==transpose_algorithm);
        const auto v=transpose_spec(wd,yd,cd,xd);
        Plan p(v.dx,dx);
        p.bind(SourceSlot,v.dy,dy);
        p.bind(Weight,v.w,w);
        p.filter_groups=v.conv.groups;
        p.shapes[Weight]={v.dx.shape.c,v.dy.shape.c/v.conv.groups,v.conv.kh,v.conv.kw};
        // Both axis inserts and both optional leading borders can read
        // the same immutable zero buffer. The residual needs it only later.
        const int gap=std::max(v.height.spaced.count()-v.dy.shape.count(),
                               v.width.spaced.count()-v.height.aligned.count());
        if(gap) p.record(Op::fill,SourceSlot,Weight,Scaled,{1,1,1,gap},{},0.f);
        apply_spacing(p,v.height);
        apply_spacing(p,v.width);
        p.apply(Op::conv,v.dx.shape,Weight,v.conv);
        p.combine(alpha,beta);
        p.workspace(workspace,bytes);
        p.execute(s));
}
} // extern "C"
