namespace {
namespace dn {
float scalar(const void *p) {
    check(valid_buffer(p,4,4,Region::host));
    const float v=load_at<float>(p,0);
    check(std::isfinite(v));
    return v;
}
size_t fpbytes(Shape s) { return size_t(s.count())*4; }
void buffer(Tensor t,const void *p) { check(valid_buffer(p,unit(t.storage()),t.bytes())); }
bool broadcasts(Shape s,Shape y) {
    return (s.n==1 || s.n==y.n) && (s.c==1 || s.c==y.c) &&
           (s.h==1 || s.h==y.h) && (s.w==1 || s.w==y.w);
}

struct Input {
    Tensor tensor;
    const void *src=nullptr;
    std::vector<float> scratch;
    const float *data=nullptr;
    void prepare(int transpose_groups) {
        const size_t count=tensor.shape.count();
        if (transpose_groups) {
            // Static filter packing only. Within each group, exchange input
            // and output channels and reverse the two spatial dimensions.
            // The original layout and group count identify the cache entry.
            const Shape s=tensor.shape;
            const int plane=s.h*s.w,block=s.n/transpose_groups;
            const auto type=tensor.storage();
            scratch.resize(count);
            for (int o=0;o<s.n;++o) for (int i=0;i<s.c;++i) {
                const int base=((o/block*s.c+i)*block+o%block)*plane;
                for (int k=0;k<plane;++k) {
                    const int src_index=tensor.layout==CUDNN_TENSOR_NCHW ?
                        (o*s.c+i)*plane+k : (o*plane+k)*s.c+i;
                    scratch[base+plane-1-k]=read_value(src,src_index,type);
                }
            }
            data=scratch.data();
        } else if (tensor.reordered()) {
            scratch.resize(count);
            const auto type=tensor.storage();
            const auto *raw=static_cast<const unsigned char *>(src);
            tensor.strips([&](size_t to,size_t from,size_t plane,size_t len) {
                float tmp[Tensor::block];
                widen(raw+from*unit(type),tmp,len,type);
                for(size_t i=0;i<len;++i) scratch[to+i*plane]=tmp[i];
            });
            data=scratch.data();
        } else if (tensor.type==CUDNN_DATA_FLOAT) data=static_cast<const float *>(src);
        else {
            scratch.resize(count);
            widen(static_cast<const unsigned char *>(src),scratch.data(),count,tensor.storage());
            data=scratch.data();
        }
        for (size_t i=0;i<count;++i) check(std::isfinite(data[i]));
    }
};

// Immutable sources, two alternating result buffers and one scaled residual.
// The filter slot is never used for scratch.
struct Plan {
    Tensor dst;
    void *result;
    Input inputs[WorkA]{};
    Sizes sizes{};
    Shape shapes[Slots]{};
    std::array<Kernel,12> kernels{};
    int filter_groups=0;
    size_t count=0;
    Slot current=SourceSlot;

    Plan(Tensor y,void *out):dst(y),result(out) { buffer(dst,result); }
    void bind(Slot slot,Tensor t,const void *p,bool allow_alias=false) {
        buffer(t,p);
        if (overlap(p,t.bytes(),result,dst.bytes()))
            check(allow_alias && p==result && t.shape==dst.shape && t.type==dst.type &&
                  t.layout==dst.layout);
        inputs[slot].tensor=t;
        inputs[slot].src=p;
        shapes[slot]=t.shape;
        sizes[slot]=fpbytes(t.shape);
    }
    void record(Op op,Slot a,Slot b,Slot out,Shape shape,Window p={},float factor=1.f,int width=0) {
        check(count<kernels.size() && a!=out && b!=out);
        kernels[count++]={op,a,b,out,shapes[a],shapes[b],shape,p,factor,width};
        sizes[out]=std::max(sizes[out],fpbytes(shape));
        shapes[out]=shape;
    }
    void apply(Op op,Shape target,Slot b=Weight,Window p={},float factor=1.f,int width=0) {
        const auto next=current==WorkA ? WorkB : WorkA;
        record(op,current,b,next,target,p,factor,width);
        current=next;
    }
    void activate(Act act) {
        const auto s=shapes[current];
        switch(act.mode) {
        case CUDNN_ACTIVATION_IDENTITY:break;
        case CUDNN_ACTIVATION_RELU:apply(Op::relu,s);break;
        case CUDNN_ACTIVATION_CLIPPED_RELU:apply(Op::clip,s,Weight,{},float(act.coef));break;
        case CUDNN_ACTIVATION_SIGMOID:apply(Op::sigmoid,s);break;
        case CUDNN_ACTIVATION_TANH:apply(Op::tanh,s);break;
        case CUDNN_ACTIVATION_ELU:
            if(act.coef==0.) { apply(Op::relu,s); break; }
            // Form exp only on the non-positive half to prevent overflow.
            record(Op::relu,current,Weight,Scaled,s);
            apply(Op::sub,s,Scaled);
            apply(Op::exponential,s);
            apply(Op::elu_affine,s,Weight,{},float(act.coef));
            apply(Op::add,s,Scaled);
            break;
        case CUDNN_ACTIVATION_SWISH:
            // Keep the original X until the product is complete. A fused
            // residual has already been consumed before this activation.
            if (act.swish_beta!=1.) {
                const auto temp=current==WorkA ? WorkB : WorkA;
                record(Op::scale,current,Weight,temp,s,{},float(act.swish_beta));
                record(Op::sigmoid,temp,Weight,Scaled,s);
            } else record(Op::sigmoid,current,Weight,Scaled,s);
            apply(Op::mul,s,Scaled);
            break;
        default:throw CUDNN_STATUS_NOT_SUPPORTED;
        }
    }
    void log_softmax(Shape d,bool channels) {
        const Shape stats{d.n,1,channels?d.h:1,channels?d.w:1};
        if (stats==d) { apply(Op::fill,d,Weight,{},0.f); return; }
        const int inner=stats.h*stats.w;
        // x - max(x) - log(sum(exp(x - max(x)))) keeps even the logits
        // whose probabilities would have rounded to zero. Each reduction
        // uses one contiguous logical axis of [N,span,inner].
        record(Op::reduce_max,SourceSlot,Weight,WorkB,stats,{},1.f,inner);
        record(Op::sub,SourceSlot,WorkB,Scaled,d);
        record(Op::exponential,Scaled,Weight,WorkA,d);
        record(Op::reduce_sum,WorkA,Weight,WorkB,stats,{},1.f,inner);
        // The verified KL1 LogSumExp path runs log on at least 32 values.
        // For smaller batches repeat the complete statistics vector in HBM.
        // Only the first copy is consumed, so this costs a single broadcast
        // and at most 62 floats, independent of the logits tensor size.
        const int n=stats.count();
        if (n<32) {
            const Shape wide{1,1,(32+n-1)/n,n};
            shapes[WorkB]={1,1,1,n};
            record(Op::expand,WorkB,Weight,WorkA,wide);
            record(Op::logarithm,WorkA,Weight,WorkB,wide);
            shapes[WorkB]=stats;
            record(Op::sub,Scaled,WorkB,WorkA,d);
            current=WorkA;
        } else {
            record(Op::logarithm,WorkB,Weight,WorkA,stats);
            record(Op::sub,Scaled,WorkA,WorkB,d);
            current=WorkB;
        }
    }
    void workspace(void *p,size_t bytes) const {
        if (!bytes) return;
        check(valid_buffer(p,256,bytes) && !overlap(p,bytes,result,dst.bytes()));
        for (const auto &in:inputs)
            if (in.src) check(!overlap(p,bytes,in.src,in.tensor.bytes()));
    }
    // Y = alpha * current + beta * prior. Do not read prior at beta=0.
    void combine(float alpha,float beta,Tensor prior,const void *p,Slot saved=Previous) {
        if (alpha!=1.f) apply(Op::scale,shapes[current],Weight,{},alpha);
        if (beta!=0.f) {
            check(prior.shape==dst.shape && prior.type==dst.type);
            if (saved==Previous) bind(Previous,prior,p,true);
            else {
                // OpTensor can reuse a staged input for an exact in-place residual.
                check(saved==SourceSlot || saved==Bias);
                const auto &in=inputs[saved];
                check(in.src==p && in.tensor.shape==prior.shape && in.tensor.type==prior.type &&
                      in.tensor.layout==prior.layout);
            }
            if (beta!=1.f) record(Op::scale,saved,Weight,Scaled,dst.shape,{},beta);
            apply(Op::add,dst.shape,beta==1.f ? saved : Scaled);
        } else if (!(shapes[current]==dst.shape)) apply(Op::expand,dst.shape);
        if (!count) apply(Op::scale,dst.shape);
    }
    void combine(const void *alpha,const void *beta) {
        // An in-place activation, softmax or normalization has already
        // staged the original input. It stays immutable until the output
        // is downloaded. bind() rejects partial overlaps or layout changes.
        const bool reuse=current!=SourceSlot && inputs[SourceSlot].src==result;
        combine(scalar(alpha),scalar(beta),dst,result,reuse ? SourceSlot : Previous);
    }
    void execute(Handle &s) {
        check(count && shapes[current]==dst.shape);
        if (s.failed) {
            error("discard the failed cuDNN handle");
            throw CUDNN_STATUS_EXECUTION_FAILED;
        }
        if (!guarded()) throw CUDNN_STATUS_NOT_INITIALIZED;
#ifdef CPU_TEST_ONLY
        if (inactive) throw CUDNN_STATUS_NOT_INITIALIZED;
#endif
        auto &weight=inputs[Weight];
        const bool conv=weight.src!=nullptr;
        const bool cache=conv && sizes[Weight]<=(size_t(s.mib)<<20);
        const bool hit=cache && s.filter_groups==filter_groups && s.filter.type==weight.tensor.type &&
            s.filter.layout==weight.tensor.layout && s.filter.shape==weight.tensor.shape &&
            s.snapshot.size()==weight.tensor.bytes() &&
            !std::memcmp(s.snapshot.data(),weight.src,s.snapshot.size());
        for (unsigned i=0;i<WorkA;++i)
            if (inputs[i].src && !(i==Weight && hit)) inputs[i].prepare(i==Weight ? filter_groups : 0);
        if (inputs[Variance].src)
            for(int i=0;i<shapes[Variance].count();++i) check(inputs[Variance].data[i]>=0.f);
        std::vector<unsigned char> snapshot;
        if (cache && !hit) {
            snapshot.resize(weight.tensor.bytes());
            std::memcpy(snapshot.data(),weight.src,snapshot.size());
        }
        // Complete host preparation before any side effects. Never expose a
        // partially downloaded output even when a device operation fails.
        std::vector<float> host(dst.shape.count());
        auto stats=s.stats;
        try {
            if (!s.device) s.device=open_device(s.pd);
            stats.reserved_bytes=s.device->reserve(sizes);
            for (unsigned i=0;i<WorkA;++i) if (inputs[i].data) {
                s.device->upload(Slot(i),inputs[i].data,sizes[i]);
                stats.uploaded+=sizes[i];
            }
            for (size_t i=0;i<count;++i) s.device->submit(kernels[i]);
            s.device->download(host.data(),current,fpbytes(dst.shape));
        } catch (const std::exception &e) {
            s.failed=true; error(e.what()); throw CUDNN_STATUS_EXECUTION_FAILED;
        } catch (...) {
            s.failed=true; error("inference execution failed"); throw CUDNN_STATUS_EXECUTION_FAILED;
        }
        if (conv && !hit) {
            s.snapshot.swap(snapshot);
            s.filter=cache ? weight.tensor : Tensor{};
            s.filter_groups=cache ? filter_groups : 0;
            stats.cached_filter_bytes=cache ? sizes[Weight] : 0;
        }
        if (dst.reordered()) {
            const auto type=dst.storage();
            dst.strips([&](size_t from,size_t to,size_t plane,size_t len) {
                for(size_t i=0;i<len;++i) write_value(result,to+i,type,host[from+i*plane]);
            });
        } else if (dst.type==CUDNN_DATA_FLOAT) std::memcpy(result,host.data(),dst.bytes());
        else for(size_t i=0;i<host.size();++i) write_value(result,i,dst.storage(),host[i]);
        ++stats.calls;
        stats.convolutions+=conv;
        stats.kernels+=count;
        stats.downloaded+=fpbytes(dst.shape);
        stats.filter_hits+=hit;
        s.stats=stats;
    }
};

struct Extra {
    cudnnTensorDescriptor_t zdesc;
    const void *z;
    cudnnTensorDescriptor_t biasdesc;
    const void *bias;
    cudnnActivationDescriptor_t act;
};
void conv_forward(cudnnHandle_t h,const void *a,cudnnTensorDescriptor_t xd,const void *x,
        cudnnFilterDescriptor_t wd,const void *w,cudnnConvolutionDescriptor_t cd,
        cudnnConvolutionFwdAlgo_t algo,void *workspace,size_t bytes,const void *b,
        cudnnTensorDescriptor_t yd,void *y,const Extra *extra=nullptr) {
    auto &s=session(h);
    alg_ok(algo);
    auto v=spec(xd,wd,cd,yd);
    const auto dst=tensor(yd);
    const float alpha=scalar(a),beta=scalar(b);
    Plan plan(dst,y);
    plan.bind(SourceSlot,v.x,x);
    plan.bind(Weight,v.w,w);
    plan.apply(Op::conv,v.result,Weight,v.window);
    const bool residual=extra && beta!=0.f;
    plan.combine(alpha,beta,residual ? tensor(extra->zdesc) : dst,residual ? extra->z : y);
    if (extra) {
        auto bias=tensor(extra->biasdesc);
        check(bias.shape==Shape{1,v.result.c,1,1});
        support(bias.type==dst.type || bias.type==CUDNN_DATA_FLOAT);
        plan.bind(Bias,bias,extra->bias);
        plan.apply(Op::add,v.result,Bias);
        plan.activate(activation(extra->act));
    }
    // The selected local algorithm requires no caller workspace. Validate
    // the extent and aliasing of any nonempty optional staging allocation.
    plan.workspace(workspace,bytes);
    plan.execute(s);
}
} // namespace dn
} // namespace

extern "C" {
cudnnStatus_t cudnnConvolutionForward(cudnnHandle_t h,const void *a,cudnnTensorDescriptor_t xd,
        const void *x,cudnnFilterDescriptor_t wd,const void *w,cudnnConvolutionDescriptor_t cd,
        cudnnConvolutionFwdAlgo_t algo,void *workspace,size_t bytes,const void *b,
        cudnnTensorDescriptor_t yd,void *y) {
    DNN_CALL(conv_forward(h,a,xd,x,wd,w,cd,algo,workspace,bytes,b,yd,y));
}
cudnnStatus_t cudnnConvolutionBiasActivationForward(cudnnHandle_t h,const void *a,
        cudnnTensorDescriptor_t xd,const void *x,cudnnFilterDescriptor_t wd,const void *w,
        cudnnConvolutionDescriptor_t cd,cudnnConvolutionFwdAlgo_t algo,void *workspace,
        size_t bytes,const void *b,cudnnTensorDescriptor_t zd,const void *z,
        cudnnTensorDescriptor_t bd,const void *bias,cudnnActivationDescriptor_t act,
        cudnnTensorDescriptor_t yd,void *y) {
    DNN_CALL(Extra extras{zd,z,bd,bias,act};
        conv_forward(h,a,xd,x,wd,w,cd,algo,workspace,bytes,b,yd,y,&extras));
}
cudnnStatus_t cudnnActivationForward(cudnnHandle_t h,cudnnActivationDescriptor_t ad,
        const void *a,cudnnTensorDescriptor_t xd,const void *x,
        const void *b,cudnnTensorDescriptor_t yd,void *y) {
    DNN_CALL(auto &s=session(h); auto src=tensor(xd),dst=tensor(yd);
        check(src.shape==dst.shape && src.type==dst.type);
        Plan p(dst,y); p.bind(SourceSlot,src,x,true); p.activate(activation(ad));
        p.combine(a,b); p.execute(s));
}
cudnnStatus_t cudnnAddTensor(cudnnHandle_t h,const void *a,cudnnTensorDescriptor_t xd,
        const void *x,const void *b,cudnnTensorDescriptor_t yd,void *y) {
    DNN_CALL(auto &s=session(h); auto src=tensor(xd),dst=tensor(yd);
        check(broadcasts(src.shape,dst.shape));
        support(src.type==dst.type || src.type==CUDNN_DATA_FLOAT);
        Plan p(dst,y); p.bind(SourceSlot,src,x,true); p.combine(a,b); p.execute(s));
}
cudnnStatus_t cudnnTransformTensor(cudnnHandle_t h,const void *a,cudnnTensorDescriptor_t xd,
        const void *x,const void *b,cudnnTensorDescriptor_t yd,void *y) {
    DNN_CALL(auto &s=session(h); auto src=tensor(xd),dst=tensor(yd); check(src.shape==dst.shape);
        Plan p(dst,y); p.bind(SourceSlot,src,x,true); p.combine(a,b); p.execute(s));
}
cudnnStatus_t cudnnScaleTensor(cudnnHandle_t h,cudnnTensorDescriptor_t td,void *x,const void *a) {
    DNN_CALL(auto &s=session(h); auto src=tensor(td);
        Plan p(src,x); p.bind(SourceSlot,src,x,true); p.combine(scalar(a),0.f,src,x); p.execute(s));
}
cudnnStatus_t cudnnSetTensor(cudnnHandle_t h,cudnnTensorDescriptor_t td,void *x,const void *a) {
    DNN_CALL(auto &s=session(h); auto t=tensor(td); support(t.type==CUDNN_DATA_FLOAT);
        Plan p(t,x); p.apply(Op::fill,t.shape,Weight,{},scalar(a)); p.execute(s));
}
cudnnStatus_t cudnnSoftmaxForward(cudnnHandle_t h,cudnnSoftmaxAlgorithm_t algo,cudnnSoftmaxMode_t mode,
        const void *a,cudnnTensorDescriptor_t xd,const void *x,
        const void *b,cudnnTensorDescriptor_t yd,void *y) {
    DNN_CALL(auto &s=session(h); auto src=tensor(xd),dst=tensor(yd);
        check(src.shape==dst.shape && src.type==dst.type);
        support(algo==CUDNN_SOFTMAX_ACCURATE || algo==CUDNN_SOFTMAX_FAST || algo==CUDNN_SOFTMAX_LOG);
        support(mode==CUDNN_SOFTMAX_MODE_CHANNEL || mode==CUDNN_SOFTMAX_MODE_INSTANCE);
        Plan p(dst,y); p.bind(SourceSlot,src,x,true);
        const auto d=src.shape;
        const bool channels=mode==CUDNN_SOFTMAX_MODE_CHANNEL;
        if (algo==CUDNN_SOFTMAX_LOG) p.log_softmax(d,channels);
        else {
            const bool transpose=channels && d.h*d.w!=1;
            if (transpose) p.apply(Op::swap_last,{d.n,d.h*d.w,d.c,1});
            p.apply(Op::softmax,p.shapes[p.current],Weight,{},1.f,channels?d.c:d.c*d.h*d.w);
            if (transpose) p.apply(Op::swap_last,d);
        }
        p.combine(a,b); p.execute(s));
}
cudnnStatus_t cudnnPoolingForward(cudnnHandle_t h,cudnnPoolingDescriptor_t pd,
        const void *a,cudnnTensorDescriptor_t xd,const void *x,
        const void *b,cudnnTensorDescriptor_t yd,void *y) {
    DNN_CALL(auto &s=session(h); auto src=tensor(xd),dst=tensor(yd); auto pool=pools(pd);
        check(output(src.shape,src.shape.c,pool.window)==dst.shape && src.type==dst.type);
        auto op=(pool.mode==CUDNN_POOLING_MAX || pool.mode==CUDNN_POOLING_MAX_DETERMINISTIC) ? Op::pool_max :
            pool.mode==CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING ? Op::pool_avg_pad : Op::pool_avg;
        Plan p(dst,y); p.bind(SourceSlot,src,x); p.apply(op,dst.shape,Weight,pool.window);
        p.combine(a,b); p.execute(s));
}
cudnnStatus_t cudnnDeriveBNTensorDescriptor(cudnnTensorDescriptor_t params,
        cudnnTensorDescriptor_t input,cudnnBatchNormMode_t mode) {
    DNN_CALL(check(params!=input); tensors(params)=bn_params(tensor(input),mode));
}
cudnnStatus_t cudnnBatchNormalizationForwardInference(cudnnHandle_t h,cudnnBatchNormMode_t mode,
        const void *a,const void *b,cudnnTensorDescriptor_t xd,const void *x,
        cudnnTensorDescriptor_t yd,void *y,cudnnTensorDescriptor_t params,
        const void *gain,const void *bias,const void *mean,const void *var,double eps) {
    DNN_CALL(auto &s=session(h); auto src=tensor(xd),dst=tensor(yd),aux=tensor(params);
        check(src.shape==dst.shape && src.type==dst.type);
        check(eps>=CUDNN_BN_MIN_EPSILON && eps<=std::numeric_limits<float>::max());
        check(aux.shape==bn_params(src,mode).shape && aux.type==CUDNN_DATA_FLOAT);
        Plan p(dst,y);
        p.bind(SourceSlot,src,x,true); p.bind(Mean,aux,mean); p.bind(Variance,aux,var);
        p.bind(Gain,aux,gain); p.bind(Bias,aux,bias);
        // Fold the inverse standard deviation into the gain before
        // broadcasting. Scaled is free for the residual after the product.
        p.record(Op::offset,Variance,Weight,WorkA,aux.shape,{},float(eps));
        p.record(Op::rsqrt,WorkA,Weight,WorkB,aux.shape);
        p.record(Op::mul,WorkB,Gain,Scaled,aux.shape);
        p.apply(Op::sub,dst.shape,Mean);
        p.apply(Op::mul,dst.shape,Scaled);
        p.apply(Op::add,dst.shape,Bias);
        p.combine(a,b); p.execute(s));
}
}
