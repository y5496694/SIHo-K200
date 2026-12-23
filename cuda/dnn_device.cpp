// Only operations used by native/resident.cpp, native/resident_ops.inc or
// vulkan/accelerator.cpp. Submit all stages on a single ordered PD queue.
#include "dnn_executor.h"
#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace k200dnn {
namespace {
namespace xd=baidu::xpu::api;
void check(int result,const char *name) {
    if (result) throw std::runtime_error(std::string(name)+" returned "+std::to_string(result));
}
#define CALL(...) check((__VA_ARGS__), #__VA_ARGS__)
std::vector<int> dims(Shape s) { return {s.n,s.c,s.h,s.w}; }

struct Device final:Executor {
    int pd=-1;
    xd::Context *ctx=nullptr;
    void *data[Slots]{};
    Sizes capacity{};

    void open(int index) {
        int available=0;
        CALL(xpu_device_count(&available));
        if (index<0 || index>=available) throw std::runtime_error("PD unavailable");
        uint64_t model=0;
        CALL(xpu_device_get_attr(&model,XPUATTR_MODEL,index));
        if (model!=K200) throw std::runtime_error("expected K200");
        CALL(xpu_set_device(index));
        pd=index;
        ctx=xd::create_context();
        if (!ctx) throw std::runtime_error("XDNN context creation failed");
        ctx->set_ncluster(4);
        ctx->set_nsdnn(4);
    }
    ~Device() override {
        if (pd<0 || xpu_set_device(pd)) return;
        xpu_wait();
        for (auto p:data) if(p) xpu_free(p);
        if (ctx) xd::destroy_context(ctx);
    }
    size_t reserve(const Sizes &bytes) override {
        CALL(xpu_set_device(pd));
        size_t total=0;
        for (unsigned i=0;i<Slots;++i) {
            if (bytes[i]>capacity[i]) {
                if (data[i]) CALL(xpu_free(data[i]));
                data[i]=nullptr;
                capacity[i]=(bytes[i]+255)&~size_t(255);
                CALL(xpu_malloc(&data[i],capacity[i],XPU_MEM_HBM));
                if (!data[i]) throw std::runtime_error("empty HBM allocation");
            }
            total+=capacity[i];
        }
        return total;
    }
    void upload(Slot slot,const float *src,size_t bytes) override {
        CALL(xpu_memcpy(data[slot],src,bytes,XPU_HOST_TO_DEVICE));
    }
    void submit(const Kernel &k) override {
        const auto *x=static_cast<const float *>(data[k.a]);
        const auto *w=static_cast<const float *>(data[k.b]);
        auto *y=static_cast<float *>(data[k.dst]);
        const int len=k.out.count();
        const auto &s=k.x;
        const auto &p=k.window;
        switch(k.op) {
        case Op::conv:
            CALL(xd::conv2d<float,float,float,int16_t>(ctx,x,w,y,s.n,s.c,s.h,s.w,k.out.c,
                {p.kh,p.kw},{p.sh,p.sw},{p.ph,p.pw},{p.dh,p.dw},p.groups,nullptr,nullptr,nullptr,true));
            break;
        case Op::add:
            if (k.x==k.rhs) CALL(xd::add<float>(ctx,x,w,y,len));
            else if (k.x==k.out) CALL(xd::broadcast_add<float>(ctx,x,w,y,dims(k.x),dims(k.rhs)));
            else CALL(xd::broadcast_add<float>(ctx,w,x,y,dims(k.rhs),dims(k.x)));
            break;
        case Op::sub:
            if (k.x==k.rhs) CALL(xd::sub<float>(ctx,x,w,y,len));
            else CALL(xd::broadcast_sub<float>(ctx,x,w,y,dims(k.x),dims(k.rhs)));
            break;
        case Op::mul:
            if (k.x==k.rhs) CALL(xd::mul<float>(ctx,x,w,y,len));
            else CALL(xd::broadcast_mul<float>(ctx,x,w,y,dims(k.x),dims(k.rhs)));
            break;
        case Op::offset: CALL(xd::scale<float>(ctx,x,y,len,true,1.f,k.coefficient)); break;
        case Op::rsqrt: CALL(xd::rsqrt<float>(ctx,x,y,len)); break;
        case Op::absolute: CALL(xd::abs<float>(ctx,x,y,len)); break;
        case Op::square: CALL(xd::square<float>(ctx,x,y,len)); break;
        case Op::sqrt: CALL(xd::sqrt<float>(ctx,x,y,len)); break;
        case Op::reduce_sum: case Op::reduce_mean: case Op::reduce_max: case Op::reduce_min: {
            const int inner=k.width, span=s.count()/len;
            if (inner<1 || len%inner || span<=1 || s.count()%len)
                throw std::runtime_error("invalid reduction geometry");
            std::vector<int> shape{len/inner,span};
            if (inner>1) shape.push_back(inner);
            if (k.op==Op::reduce_sum) CALL(xd::reduce_sum<float>(ctx,x,y,shape,{1}));
            else if (k.op==Op::reduce_mean) CALL(xd::reduce_mean<float>(ctx,x,y,shape,{1}));
            else if (k.op==Op::reduce_max) CALL(xd::reduce_max<float>(ctx,x,y,shape,{1}));
            else CALL(xd::reduce_min<float>(ctx,x,y,shape,{1}));
            break;
        }
        case Op::expand: CALL(xd::broadcast<float>(ctx,x,y,dims(k.x),dims(k.out))); break;
        case Op::fill: CALL(xd::constant<float>(ctx,y,len,k.coefficient)); break;
        case Op::scale: CALL(xd::scale<float>(ctx,x,y,len,true,k.coefficient,0.f)); break;
        case Op::relu: CALL(xd::relu<float>(ctx,x,y,len)); break;
        case Op::clip: CALL(xd::clip<float>(ctx,x,y,len,0.f,k.coefficient)); break;
        case Op::tanh: CALL(xd::tanh<float>(ctx,x,y,len)); break;
        case Op::sigmoid: CALL(xd::sigmoid<float>(ctx,x,y,len)); break;
        case Op::pool_max:
            CALL(xd::max_pool2d<float>(ctx,x,y,nullptr,s.n,s.c,s.h,s.w,
                 {p.kh,p.kw},{p.sh,p.sw},{p.ph,p.pw},true));
            break;
        case Op::pool_avg: case Op::pool_avg_pad:
            CALL(xd::avg_pool2d<float>(ctx,x,y,s.n,s.c,s.h,s.w,
                 {p.kh,p.kw},{p.sh,p.sw},{p.ph,p.pw},k.op==Op::pool_avg_pad,true));
            break;
        case Op::swap_last:
            CALL(xd::transpose<float>(ctx,x,y,{s.n,s.c,s.h*s.w},{0,2,1}));
            break;
        case Op::elu_affine:
            CALL(xd::scale<float>(ctx,x,y,len,true,k.coefficient,-k.coefficient));
            break;
        case Op::exponential: CALL(xd::exp<float>(ctx,x,y,len)); break;
        case Op::logarithm: CALL(xd::log<float>(ctx,x,y,len)); break;
        case Op::insert_zeros: {
            // [outer,1,tail] ++ [outer,stride-1,tail] keeps one input row
            // (or column) followed by its zero rows, entirely on the PD.
            const int tail=k.width==2 ? s.w : 1;
            const int outer=s.count()/tail, stride=len/s.count();
            const std::vector<const float *> inputs{x,w};
            const std::vector<std::vector<int>> shapes{{outer,1,tail},{outer,stride-1,tail}};
            CALL(xd::concat<float>(ctx,inputs,y,shapes,1));
            break;
        }
        case Op::pad_front: {
            const int outer=k.width==2 ? s.n*s.c : s.n*s.c*s.h;
            const int tail=k.width==2 ? s.w : 1;
            const int span=k.width==2 ? s.h : s.w;
            const int lead=(k.width==2 ? k.out.h : k.out.w)-span;
            const std::vector<const float *> inputs{w,x};
            const std::vector<std::vector<int>> shapes{{outer,lead,tail},{outer,span,tail}};
            CALL(xd::concat<float>(ctx,inputs,y,shapes,1));
            break;
        }
        case Op::trim_tail: {
            const int outer=k.width==2 ? s.n*s.c : s.n*s.c*s.h;
            const int tail=k.width==2 ? s.w : 1;
            const int span=k.width==2 ? s.h : s.w;
            const int keep=k.width==2 ? k.out.h : k.out.w;
            CALL(xd::slice<float>(ctx,x,y,{outer,span,tail},{0,0,0},{outer,keep,tail}));
            break;
        }
        case Op::softmax:
            CALL(xd::softmax<float>(ctx,x,y,{len/k.width,k.width},1));
            break;
        }
    }
    void download(float *dst,Slot slot,size_t bytes) override {
        CALL(xpu_wait());
        CALL(xpu_memcpy(dst,data[slot],bytes,XPU_DEVICE_TO_HOST));
    }
};
#undef CALL
}
std::unique_ptr<Executor> open_device(int pd) {
    auto d=std::make_unique<Device>();
    d->open(pd);
    return d;
}
}
