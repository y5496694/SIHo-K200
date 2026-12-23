#pragma once
#include <array>
#include <cstddef>
#include <memory>

// The CPU test double and the production device are separate link targets.
namespace k200dnn {
struct Shape {
    int n=0,c=0,h=0,w=0;
    int count() const { return n*c*h*w; } // validated to at most 2^27
    bool operator==(Shape other) const {
        return n==other.n && c==other.c && h==other.h && w==other.w;
    }
};
struct Window {
    int kh=0,kw=0,ph=0,pw=0,sh=0,sw=0,dh=1,dw=1,groups=1;
};
enum Slot : unsigned { Weight, SourceSlot, Previous, Bias, Mean, Variance, Gain, WorkA, WorkB, Scaled, Slots };
using Sizes = std::array<size_t,Slots>;
enum class Op {
    conv, scale, add, expand, fill, relu, clip, tanh, sigmoid, offset, sub, mul, rsqrt,
    pool_max, pool_avg, pool_avg_pad, swap_last, softmax, exponential, logarithm, elu_affine,
    insert_zeros, trim_tail, pad_front,
    absolute, square, sqrt, reduce_sum, reduce_mean, reduce_min, reduce_max
};
struct Kernel {
    Op op;
    Slot a,b,dst;
    Shape x,rhs,out;
    Window window;
    float coefficient;
    int width; // Softmax width, reduction inner stride or spatial axis (2/3).
};
struct Executor {
    virtual ~Executor()=default;
    virtual size_t reserve(const Sizes &bytes)=0;
    virtual void upload(Slot slot,const float *data,size_t bytes)=0;
    virtual void submit(const Kernel &k)=0;
    virtual void download(float *dst,Slot slot,size_t bytes)=0;
};
__attribute__((visibility("hidden"))) std::unique_ptr<Executor> open_device(int pd);
#ifdef CPU_TEST_ONLY
extern bool fail_submit,inactive;
#endif
}
