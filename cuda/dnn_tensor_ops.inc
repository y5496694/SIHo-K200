// Source-level OpTensor and ReduceTensor. The same validation and device
// executor serve both the size queries and their corresponding execution.
namespace {
namespace dn {
void tensor_pair(Tensor x,Tensor y) {
    support(x.type==y.type || x.type==CUDNN_DATA_FLOAT || y.type==CUDNN_DATA_FLOAT);
}
struct Reduction {
    cudnnReduceTensorOp_t op;
    Tensor src,dst;
};
Reduction reduction(cudnnReduceTensorDescriptor_t desc,cudnnTensorDescriptor_t ad,
                    cudnnTensorDescriptor_t cd) {
    const auto &v=reductions(desc);
    check(v.ready);
    const Tensor src=tensor(ad),dst=tensor(cd);
    check(broadcasts(dst.shape,src.shape));
    tensor_pair(src,dst);
    return {v.op,src,dst};
}
void reduce_axes(Plan &p,Reduction r) {
    Shape shape=r.src.shape;
    const auto dst=r.dst.shape;
    Op op=Op::reduce_sum;
    switch(r.op) {
    case CUDNN_REDUCE_TENSOR_ADD: break;
    case CUDNN_REDUCE_TENSOR_AVG: op=Op::reduce_mean; break;
    case CUDNN_REDUCE_TENSOR_MIN: op=Op::reduce_min; break;
    case CUDNN_REDUCE_TENSOR_MAX: op=Op::reduce_max; break;
    case CUDNN_REDUCE_TENSOR_AMAX: p.apply(Op::absolute,shape); op=Op::reduce_max; break;
    case CUDNN_REDUCE_TENSOR_NORM1: p.apply(Op::absolute,shape); break;
    case CUDNN_REDUCE_TENSOR_NORM2:
        if (shape==dst) { p.apply(Op::absolute,shape); return; }
        p.apply(Op::square,shape);
        break;
    default: throw CUDNN_STATUS_NOT_SUPPORTED;
    }
    // The executor sees dense NCHW regardless of host layout. Collapse each
    // run of reduced axes to the middle dimension of [outer, span, inner].
    // A four-dimensional tensor takes at most two reduction submissions.
    int *dims[]={&shape.n,&shape.c,&shape.h,&shape.w};
    const int target[]={dst.n,dst.c,dst.h,dst.w};
    int inner=1;
    for (int i=3;i>=0;) {
        if (target[i]!=1) { inner*=target[i--]; continue; }
        int span=1;
        do {
            span*=*dims[i];
            *dims[i--]=1;
        } while(i>=0 && target[i]==1);
        if (span>1) p.apply(op,shape,Weight,{},1.f,inner);
    }
    if (r.op==CUDNN_REDUCE_TENSOR_NORM2) p.apply(Op::sqrt,dst);
}
} // namespace dn
} // namespace

extern "C" {
cudnnStatus_t cudnnSetOpTensorDescriptor(cudnnOpTensorDescriptor_t desc,cudnnOpTensorOp_t op,
        cudnnDataType_t compute,cudnnNanPropagation_t nan) {
    DNN_CALL(auto &v=tensor_ops(desc); check_nan(nan);
        support(compute==CUDNN_DATA_FLOAT && (op==CUDNN_OP_TENSOR_ADD || op==CUDNN_OP_TENSOR_MUL));
        v={op,nan,true});
}
cudnnStatus_t cudnnGetOpTensorDescriptor(cudnnOpTensorDescriptor_t desc,cudnnOpTensorOp_t *op,
        cudnnDataType_t *compute,cudnnNanPropagation_t *nan) {
    DNN_CALL(auto v=tensor_ops(desc); check(v.ready && op && compute && nan);
        *op=v.op; *compute=CUDNN_DATA_FLOAT; *nan=v.nan);
}
cudnnStatus_t cudnnOpTensor(cudnnHandle_t h,cudnnOpTensorDescriptor_t desc,
        const void *alpha1,cudnnTensorDescriptor_t ad,const void *a,
        const void *alpha2,cudnnTensorDescriptor_t bd,const void *b,
        const void *beta,cudnnTensorDescriptor_t cd,void *c) {
    DNN_CALL(auto &s=session(h); const auto v=tensor_ops(desc); check(v.ready);
        const auto lhs=tensor(ad),rhs=tensor(bd),dst=tensor(cd);
        check(lhs.shape==dst.shape && broadcasts(rhs.shape,dst.shape));
        support(lhs.type==rhs.type); tensor_pair(lhs,dst);
        const float u=scalar(alpha1),w=scalar(alpha2),z=scalar(beta);
        Plan p(dst,c);
        p.bind(SourceSlot,lhs,a,true);
        const bool shared=a==b && lhs.shape==rhs.shape && lhs.layout==rhs.layout;
        Slot second=shared ? SourceSlot : Bias;
        if (!shared) p.bind(Bias,rhs,b,true);
        if (u!=1.f) p.apply(Op::scale,lhs.shape,Weight,{},u);
        if (w!=1.f) {
            p.record(Op::scale,second,Weight,Scaled,rhs.shape,{},w);
            second=Scaled;
        }
        p.apply(v.op==CUDNN_OP_TENSOR_ADD ? Op::add : Op::mul,dst.shape,second);
        // Both operands are consumed before the residual reuses Scaled.
        p.combine(1.f,z,dst,c,a==c ? SourceSlot : b==c ? Bias : Previous);
        p.execute(s));
}
cudnnStatus_t cudnnSetReduceTensorDescriptor(cudnnReduceTensorDescriptor_t desc,
        cudnnReduceTensorOp_t op,cudnnDataType_t compute,cudnnNanPropagation_t nan,
        cudnnReduceTensorIndices_t indices,cudnnIndicesType_t index_type) {
    DNN_CALL(auto &v=reductions(desc); check_nan(nan);
        support(compute==CUDNN_DATA_FLOAT && indices==CUDNN_REDUCE_TENSOR_NO_INDICES &&
                index_type==CUDNN_32BIT_INDICES);
        support(op==CUDNN_REDUCE_TENSOR_ADD || op==CUDNN_REDUCE_TENSOR_AVG ||
                op==CUDNN_REDUCE_TENSOR_MIN || op==CUDNN_REDUCE_TENSOR_MAX ||
                op==CUDNN_REDUCE_TENSOR_AMAX || op==CUDNN_REDUCE_TENSOR_NORM1 ||
                op==CUDNN_REDUCE_TENSOR_NORM2);
        v={op,nan,true});
}
cudnnStatus_t cudnnGetReduceTensorDescriptor(cudnnReduceTensorDescriptor_t desc,
        cudnnReduceTensorOp_t *op,cudnnDataType_t *compute,cudnnNanPropagation_t *nan,
        cudnnReduceTensorIndices_t *indices,cudnnIndicesType_t *index_type) {
    DNN_CALL(const auto v=reductions(desc);
        check(v.ready && op && compute && nan && indices && index_type);
        *op=v.op; *compute=CUDNN_DATA_FLOAT; *nan=v.nan;
        *indices=CUDNN_REDUCE_TENSOR_NO_INDICES; *index_type=CUDNN_32BIT_INDICES);
}
cudnnStatus_t cudnnGetReductionIndicesSize(cudnnHandle_t h,cudnnReduceTensorDescriptor_t desc,
        cudnnTensorDescriptor_t ad,cudnnTensorDescriptor_t cd,size_t *bytes) {
    DNN_CALL(session(h); check(bytes); reduction(desc,ad,cd); *bytes=0);
}
cudnnStatus_t cudnnGetReductionWorkspaceSize(cudnnHandle_t h,cudnnReduceTensorDescriptor_t desc,
        cudnnTensorDescriptor_t ad,cudnnTensorDescriptor_t cd,size_t *bytes) {
    DNN_CALL(session(h); check(bytes); reduction(desc,ad,cd); *bytes=0);
}
cudnnStatus_t cudnnReduceTensor(cudnnHandle_t h,cudnnReduceTensorDescriptor_t desc,
        void *indices,size_t index_bytes,void *workspace,size_t bytes,
        const void *alpha,cudnnTensorDescriptor_t ad,const void *a,
        const void *beta,cudnnTensorDescriptor_t cd,void *c) {
    DNN_CALL(auto &s=session(h); const auto r=reduction(desc,ad,cd);
        check(!indices && !index_bytes);
        Plan p(r.dst,c); p.bind(SourceSlot,r.src,a);
        if (bytes) check(valid_buffer(workspace,256,bytes) &&
                         !overlap(workspace,bytes,a,r.src.bytes()) &&
                         !overlap(workspace,bytes,c,r.dst.bytes()));
        reduce_axes(p,r);
        p.combine(alpha,beta);
        p.execute(s));
}
} // extern "C"
