#ifndef CPU_TEST_ONLY
#error DNN simulation must never be linked into the production library
#endif
#include "dnn_executor.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace k200dnn {
bool fail_submit=false,inactive=false;
namespace {
void require(bool b) { if(!b) throw std::runtime_error("invalid DNN command"); }
int at(Shape d,int n,int c,int h,int w) { return ((n*d.c+c)*d.h+h)*d.w+w; }
int broadcast(Shape d,int n,int c,int h,int w) {
    return at(d,n%d.n,c%d.c,h%d.h,w%d.w);
}
struct Mock final:Executor {
    std::vector<float> buffers[Slots];
    float *ptr(Slot slot,size_t bytes) {
        require(buffers[slot].size()*4>=bytes && bytes%4==0);
        return buffers[slot].data();
    }
    size_t reserve(const Sizes &bytes) override {
        size_t total=0;
        for (unsigned i=0;i<Slots;++i) {
            require(bytes[i]<=(size_t(512)<<20));
            const size_t words=((bytes[i]+255)/256)*64;
            if (buffers[i].size()<words) buffers[i].resize(words);
            total+=buffers[i].size()*4;
        }
        return total;
    }
    void upload(Slot slot,const float *src,size_t bytes) override {
        std::memcpy(ptr(slot,bytes),src,bytes);
    }
    void download(float *dst,Slot slot,size_t bytes) override {
        std::memcpy(dst,ptr(slot,bytes),bytes);
    }
    void submit(const Kernel &k) override {
        if(fail_submit) throw std::runtime_error("simulated DNN failure");
        const auto s=k.x,d=k.out;
        const auto p=k.window;
        const auto *x=ptr(k.a,s.count()*4ull),*b=ptr(k.b,k.rhs.count()*4ull);
        auto *y=ptr(k.dst,d.count()*4ull);
        require(y && y!=x && y!=b);
        const int len=d.count();
        if(k.op==Op::logarithm) require(len>=32);
        if(k.op==Op::fill) { std::fill_n(y,len,k.coefficient); return; }
        if(k.op==Op::reduce_sum || k.op==Op::reduce_mean ||
           k.op==Op::reduce_min || k.op==Op::reduce_max) {
            const int inner=k.width,span=s.count()/len;
            require(inner>=1 && len%inner==0 && span>1 && s.count()%len==0);
            for(int i=0;i<len;++i) {
                const int start=(i/inner)*span*inner+i%inner;
                float accum=x[start];
                for(int j=1;j<span;++j) {
                    const float v=x[start+j*inner];
                    if(k.op==Op::reduce_min) accum=std::min(v,accum);
                    else if(k.op==Op::reduce_max) accum=std::max(v,accum);
                    else accum+=v;
                }
                y[i]=k.op==Op::reduce_mean ? accum/span : accum;
            }
            return;
        }
        if(k.op==Op::insert_zeros || k.op==Op::trim_tail || k.op==Op::pad_front) {
            require((k.width==2 || k.width==3) && d.n==s.n && d.c==s.c &&
                    (k.width==2 ? d.w==s.w : d.h==s.h));
            const int in=k.width==2 ? s.h : s.w, out=k.width==2 ? d.h : d.w;
            const int tail=k.width==2 ? s.w : 1;
            const int outer=s.count()/(in*tail);
            if(k.op==Op::insert_zeros){
                require(out>in && out%in==0 && k.rhs.count()>=len-s.count());
                const int gap=out/in-1;
                for(int j=0;j<outer*in;++j){
                    float *dst=y+j*(gap+1)*tail;
                    std::copy_n(x+j*tail,tail,dst);
                    std::copy_n(b+j*gap*tail,gap*tail,dst+tail);
                }
            }else if(k.op==Op::pad_front){
                const int front=out-in;
                require(front>0 && outer*front*tail<=k.rhs.count());
                for(int j=0;j<outer;++j) {
                    std::copy_n(b+j*front*tail,front*tail,y+j*out*tail);
                    std::copy_n(x+j*in*tail,in*tail,y+(j*out+front)*tail);
                }
            }else{
                require(out<in);
                for(int j=0;j<outer;++j) std::copy_n(x+j*in*tail,out*tail,y+j*out*tail);
            }
            return;
        }
        if(k.op==Op::softmax) {
            require(k.width>0 && len%k.width==0);
            for(int base=0;base<len;base+=k.width) {
                const float m=*std::max_element(x+base,x+base+k.width);
                float denom=0;
                for(int j=0;j<k.width;++j) denom+=y[base+j]=std::exp(x[base+j]-m);
                for(int j=0;j<k.width;++j) y[base+j]/=denom;
            }
            return;
        }
        if(k.op==Op::swap_last) {
            const int tail=s.h*s.w;
            for(int n=0;n<s.n;++n)for(int c=0;c<s.c;++c)for(int t=0;t<tail;++t)
                y[(n*tail+t)*s.c+c]=x[(n*s.c+c)*tail+t];
            return;
        }
        for(int n=0;n<d.n;++n)for(int c=0;c<d.c;++c)
            for(int h=0;h<d.h;++h)for(int w=0;w<d.w;++w) {
                const int i=at(d,n,c,h,w);
                switch(k.op) {
                case Op::conv: {
                    const int inputs=s.c/p.groups,group=c/(d.c/p.groups);
                    float sum=0.f;
                    for(int ic=0;ic<inputs;++ic)
                        for(int kh=0;kh<p.kh;++kh)for(int kw=0;kw<p.kw;++kw) {
                            const int ih=h*p.sh-p.ph+kh*p.dh,iw=w*p.sw-p.pw+kw*p.dw;
                            if(ih<0 || iw<0 || ih>=s.h || iw>=s.w) continue;
                            sum+=x[at(s,n,group*inputs+ic,ih,iw)]*b[at(k.rhs,c,ic,kh,kw)];
                        }
                    y[i]=sum;
                    break;
                }
                case Op::pool_max: case Op::pool_avg: case Op::pool_avg_pad: {
                    const bool mx=k.op==Op::pool_max;
                    float v=mx ? -std::numeric_limits<float>::infinity() : 0.f;
                    int count=0;
                    for(int a=0;a<p.kh;++a)for(int q=0;q<p.kw;++q) {
                        int ih=h*p.sh-p.ph+a,iw=w*p.sw-p.pw+q;
                        if(ih<0 || iw<0 || ih>=s.h || iw>=s.w) continue;
                        const float f=x[at(s,n,c,ih,iw)];
                        v=mx?std::max(v,f):v+f;
                        ++count;
                    }
                    require(count>0);
                    y[i]=mx?v:v/(k.op==Op::pool_avg_pad?p.kh*p.kw:count);
                    break;
                }
                case Op::expand:y[i]=x[broadcast(s,n,c,h,w)];break;
                case Op::add:y[i]=x[broadcast(s,n,c,h,w)]+b[broadcast(k.rhs,n,c,h,w)];break;
                case Op::sub:y[i]=x[i]-b[broadcast(k.rhs,n,c,h,w)];break;
                case Op::mul:y[i]=x[i]*b[broadcast(k.rhs,n,c,h,w)];break;
                case Op::offset:y[i]=x[i]+k.coefficient;break;
                case Op::rsqrt:y[i]=1.f/std::sqrt(x[i]);break;
                case Op::absolute:y[i]=std::abs(x[i]);break;
                case Op::square:y[i]=x[i]*x[i];break;
                case Op::sqrt:y[i]=std::sqrt(x[i]);break;
                case Op::elu_affine:y[i]=x[i]*k.coefficient-k.coefficient;break;
                case Op::exponential:y[i]=std::exp(x[i]);break;
                case Op::logarithm:y[i]=std::log(x[i]);break;
                case Op::scale:y[i]=x[i]*k.coefficient;break;
                case Op::relu:y[i]=std::max(x[i],0.f);break;
                case Op::clip:y[i]=std::clamp(x[i],0.f,k.coefficient);break;
                case Op::sigmoid:y[i]=1.f/(1.f+std::exp(-x[i]));break;
                case Op::tanh:y[i]=std::tanh(x[i]);break;
                default:throw std::runtime_error("unknown simulated op");
                }
            }
    }
};
}
std::unique_ptr<Executor> open_device(int pd) {
    require(pd==0 || pd==1);
    return std::make_unique<Mock>();
}
}
