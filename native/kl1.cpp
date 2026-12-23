// KL1 backend for XRE 4.33 + 20220919 XDNN. The current PD is process-global.
#include "kl1.h"
#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace xd = baidu::xpu::api;
std::mutex runtime;
thread_local std::string last;
void require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}
void check(int code, const char *what) {
    if (code) throw std::runtime_error(std::string(what)+" returned "+std::to_string(code));
}
#define CALL(expr) check((expr), #expr)
template<class F> int attempt(F fn) {
    std::lock_guard<std::mutex> lock(runtime);
    try { last.clear(); fn(); return 0; }
    catch (const std::exception &e) { last = e.what(); return -1; }
}
size_t elements(std::initializer_list<int> dims) {
    size_t n=1;
    for (int dim: dims) {
        require(dim>0 && n <= (1u<<27)/dim, "invalid tensor or tensor over 512 MiB");
        n*=dim;
    }
    return n;
}
struct Buffer {
    void *p=nullptr;
    size_t size=0;
    Buffer()=default;
    Buffer(const Buffer&)=delete;
    void reserve(size_t bytes) {
        if (bytes<=size) return;
        clear();
        CALL(xpu_malloc(&p,bytes,XPU_MEM_HBM));
        size=bytes;
    }
    void clear() {
        if (p) xpu_free(p);
        p=nullptr; size=0;
    }
    ~Buffer() { clear(); }
    float *data() { return static_cast<float*>(p); }
    void load(const void *h,size_t bytes, Transfer &t) {
        reserve(bytes);
        CALL(xpu_memcpy(p,h,bytes,XPU_HOST_TO_DEVICE));
        t.uploaded+=bytes;
    }
};
struct Weight {
    uint64_t key=0;
    Buffer val, scale;
    size_t bytes() const { return val.size+scale.size; }
};
struct PD {
    int id;
    xd::Context *ctx;
    Buffer input,output;
    Weight scratch;
    std::list<Weight> lru;
    size_t resident=0;
    bool pending=false;
    explicit PD(int index):id(index) {
        select();
        ctx=xd::create_context();
        require(ctx,"XDNN context creation failed");
        ctx->set_ncluster(4);
        ctx->set_nsdnn(4);
    }
    void select() { CALL(xpu_set_device(id)); }
    ~PD() {
        xpu_set_device(id);
        if (pending) xpu_wait();
        xd::destroy_context(ctx);
    }
};
struct Engine {
    size_t budget;
    bool pack, failed=false;
    std::vector<std::unique_ptr<PD>> devices;
    std::vector<int16_t> packed;
    float scale[64]={};
    Engine(int count,int mib,int use_pack):pack(use_pack!=0) {
        require(mib>=0 && mib<=5100, "per-PD cache limit must be 0..5100 MiB");
        budget=size_t(mib)<<20;
        int available=0;
        CALL(xpu_device_count(&available));
        if (!count) count=std::min(4,available);
        require(count>0 && count<=4 && count<=available,"requested PDs unavailable");
        for (int i=0; i<count; ++i) devices.emplace_back(new PD(i));
    }
    void quantize(const float *w,size_t len) {
        packed.resize(len);
        float mx=0.f;
        for (size_t j=0;j<len;++j) {
            require(std::isfinite(w[j]),"nonfinite weight");
            mx=std::max(mx,std::abs(w[j]));
        }
        std::fill_n(scale,64,mx ? std::max(mx,1e-32f) : 1.f);
        const float mul=32767.f/scale[0];
        for (size_t j=0;j<len;++j)
            packed[j]=static_cast<int16_t>(std::nearbyint(w[j]*mul));
    }
    Weight &weight(PD &d,const float *w,size_t len,uint64_t key,Transfer &t,bool &ready) {
        size_t bytes=pack ? len*2+sizeof(scale) : len*4;
        Weight *entry=&d.scratch;
        if (key && bytes<=budget) {
            auto it=std::find_if(d.lru.begin(),d.lru.end(),[&](const Weight& a){return a.key==key;});
            if (it!=d.lru.end()) {
                require(it->bytes()==bytes,"weight cache key collision");
                d.lru.splice(d.lru.begin(),d.lru,it);
                ++t.hits;
                return d.lru.front();
            }
            while (d.resident+bytes>budget) {
                d.resident-=d.lru.back().bytes();
                d.lru.pop_back();
            }
            d.lru.emplace_front();
            entry=&d.lru.front(); entry->key=key; d.resident+=bytes;
        }
        if (pack) {
            if (!ready) { quantize(w,len); ready=true; }
            entry->val.load(packed.data(),len*2,t);
            entry->scale.load(scale,sizeof(scale),t);
        } else entry->val.load(w,len*4,t);
        return *entry;
    }
    template<typename T> void enqueue(PD &d,Weight &wt,int rows,int n,int k,const ConvShape *s) {
        auto w=static_cast<const T*>(wt.val.p);
        auto mx=wt.scale.data();
        float *x=d.input.data(), *y=d.output.data();
        d.pending=true;
        if (!s) {
            CALL((xd::fc<float,T,float,int16_t>(d.ctx,x,w,y,rows,n,k,false,true,nullptr,mx,nullptr)));
        } else {
            CALL((xd::conv2d<float,T,float,int16_t>(d.ctx,x,w,y,rows,s->channels,s->height,s->width,
                   s->filters,{s->kh,s->kw},{s->sh,s->sw},{s->ph,s->pw},{1,1},1,nullptr,mx,nullptr,true)));
        }
    }
    // Launch all participating PDs before waiting. Split GEMM rows or NCHW batches.
    void run(int m,int n,int k,const float *x,const float *w,float *y,uint64_t key,
             Transfer *t,const ConvShape *s=nullptr, int bm=0) {
        require(!failed && x && w && y && t, "null buffer or failed KL1 session");
        *t={};
        size_t nx=elements({m,k}), ny=elements({m,n});
        size_t nw=bm ? elements({k/bm,n/bm}) :
            s ? elements({s->filters,s->channels,s->kh,s->kw}) : elements({n,k});
        if (bm) elements({m,k/bm,n/bm});
        int pd_count=std::min(m,int(devices.size()));
        bool ready=false;
        auto offset=[&](int i){return int(int64_t(m)*i/pd_count);};
        try {
            for (int i=0; i<pd_count; ++i) {
                PD &d=*devices[i];
                d.select();
                int start=offset(i), rows=offset(i+1)-start;
                d.input.load(x+size_t(start)*k,nx/m*rows*4,*t);
                d.output.reserve(ny/m*rows*4);
                if (bm) {
                    d.scratch.val.load(w+size_t(start)*nw,rows*nw*4,*t);
                    d.pending=true;
                    CALL((xd::fc_batched<float,float,float,int16_t>(d.ctx,rows,false,false,
                         bm,n/bm,k/bm,1.f,d.input.data(),k,d.scratch.val.data(),int(nw),
                         0.f,d.output.data(),n,nullptr,nullptr)));
                    continue;
                }
                Weight &wt=weight(d,w,nw,key,*t,ready);
                if (pack) enqueue<int16_t>(d,wt,rows,n,k,s);
                else enqueue<float>(d,wt,rows,n,k,s);
            }
            for (int i=0; i<pd_count; ++i) {
                PD &d=*devices[i];
                d.select();
                CALL(xpu_wait()); d.pending=false;
                size_t bytes=(offset(i+1)-offset(i))*(ny/m)*4;
                CALL(xpu_memcpy(y+size_t(offset(i))*n,d.output.p,bytes,XPU_DEVICE_TO_HOST));
                t->downloaded+=bytes;
                ++t->pds;
            }
            for (auto &d: devices) t->resident+=d->resident;
        } catch (...) {
            failed=true;
            throw;
        }
    }
};
}
extern "C" const char *k200_error() { return last.c_str(); }
extern "C" void *kl1_open(int count,int mib,int pack) {
    Engine *engine=nullptr;
    attempt([&]{engine=new Engine(count,mib,pack);});
    return engine;
}
extern "C" void kl1_close(void *engine) {
    std::lock_guard<std::mutex> lock(runtime);
    delete static_cast<Engine*>(engine);
}
extern "C" int kl1_mm(void *e,int m,int n,int k,const float *x,const float *w,float *y,uint64_t key,Transfer *t) {
    return attempt([&]{
        require(e,"invalid engine");
        static_cast<Engine*>(e)->run(m,n,k,x,w,y,key,t);
    });
}
extern "C" int kl1_bmm(void *e,int batch,int m,int n,int k,const float *x,const float *b,float *y,Transfer *t) {
    return attempt([&]{
        require(e,"invalid engine");
        int ins=elements({m,k}), outs=elements({m,n});
        static_cast<Engine*>(e)->run(batch,outs,ins,x,b,y,0,t,nullptr,m);
    });
}
extern "C" int kl1_conv(void *e,const ConvShape *s,const float *x,const float *w,float *y,uint64_t key,Transfer *t) {
    return attempt([&]{
        require(e && s,"invalid engine or shape");
        for (int v:{s->height,s->width,s->kh,s->kw,s->sh,s->sw})
            require(v>0 && v<=32768,"invalid convolution dimension");
        require(s->ph>=0 && s->ph<s->kh && s->pw>=0 && s->pw<s->kw,"invalid padding");
        require(s->height+2*s->ph >= s->kh && s->width+2*s->pw >= s->kw,"invalid input size");
        int h=(s->height+2*s->ph-s->kh)/s->sh+1, wout=(s->width+2*s->pw-s->kw)/s->sw+1;
        int n=elements({s->filters,h,wout}), k=elements({s->channels,s->height,s->width});
        static_cast<Engine*>(e)->run(s->batch,n,k,x,w,y,key,t,s);
    });
}
extern "C" int k200_sgemm(int m,int n,int k,const float *x,const float *w,float *y) {
    return attempt([&]{
        Transfer t;
        Engine engine(0,0,0);
        engine.run(m,n,k,x,w,y,0,&t);
    });
}
