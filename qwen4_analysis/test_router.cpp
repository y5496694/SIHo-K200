// Host-only test. The launch queue consumes arguments on wait, with one
// pending command per PD. No XRE or physical K200 APIs are linked.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <immintrin.h>
#include <map>
#include <memory>
#include "ggml.h"
#include "router-shape.h"

namespace {
int selected=0;
int fail_reserve=-1;
bool queued=false;
struct OrderedCl {
    void drain(const char *name) {
        assert(queued && std::strcmp(name,"dual-router")==0);
        queued=false;
    }
};
std::map<uintptr_t,std::pair<int,size_t>> regions;
void check_range(int pd,const void *p,size_t n) {
    assert(n && n%16==0 && uintptr_t(p)%16==0);
    auto it=regions.upper_bound(uintptr_t(p));
    assert(it!=regions.begin());
    --it;
    size_t off=uintptr_t(p)-it->first;
    assert(it->second.first==pd && off<it->second.second && n<=it->second.second-off);
}
void select(int pd) { assert(pd==0 || pd==1); selected=pd; }
namespace resident {
struct Allocation {
    int pd=-1; void *ptr=nullptr; size_t bytes=0;
    Allocation()=default;
    Allocation(const Allocation &)=delete;
    void release() {
        if(ptr) { assert(regions.erase(uintptr_t(ptr))==1); std::free(ptr); ptr=nullptr; }
    }
    ~Allocation() { release(); }
    bool reserve(int id,size_t n) {
        assert(!queued);
        if(fail_reserve>=0 && --fail_reserve<0) return false;
        if(ptr && pd==id && bytes>=n) return true;
        release();
        select(id);
        pd=id; bytes=n;
        ptr=std::aligned_alloc(32,n);
        assert(ptr && n%32==0);
        std::memset(ptr,0xa5,n);
        regions.emplace(uintptr_t(ptr),std::make_pair(pd,n));
        return true;
    }
};
}

namespace sim {
int lane;
int cluster_num(){return 4;}
int core_num(){return 16;}
int cluster_id(){return lane/16;}
int core_id(){return lane%16;}
void _x256_vvmul_ls(const float *a,const float *b,float *c){
    _mm256_store_ps(c,_mm256_mul_ps(_mm256_load_ps(a),_mm256_load_ps(b)));
}
void _x256_svmul_ls(float a,const float *b,float *c){
    _mm256_store_ps(c,_mm256_mul_ps(_mm256_set1_ps(a),_mm256_load_ps(b)));
}
void _x256_vvadd_ls(const float *a,const float *b,float *c){
    _mm256_store_ps(c,_mm256_add_ps(_mm256_load_ps(a),_mm256_load_ps(b)));
}
void _x256_vvsub_ls(const float *a,const float *b,float *c){
    _mm256_store_ps(c,_mm256_sub_ps(_mm256_load_ps(a),_mm256_load_ps(b)));
}
#define ROUTER_HOST 1
#define __device__
#define __global__ static
#define __local__
#define GM2LM(a,b,n) do { check_range(selected,(a),(n)); assert(uintptr_t(b)%32==0); std::memcpy((b),(a),(n)); } while(0)
#define LM2GM(a,b,n) do { check_range(selected,(b),(n)); assert(uintptr_t(a)%32==0); std::memcpy((b),(a),(n)); } while(0)
#include "kunlun-router.xpu"
#undef GM2LM
#undef LM2GM
#undef __local__
#undef __global__
#undef __device__
#undef ROUTER_HOST
}

namespace ko_native_receipt {
int sent[2]{}, done[2]{};
void submitted(int pd,int cl,int sdnn) {
    assert(selected==pd && cl==1 && !sdnn);
    ++sent[pd];
}
void completed(int pd,int cl,int sdnn) {
    assert(selected==pd && cl==1 && !sdnn && sent[pd]>done[pd]);
    ++done[pd];
}
}
struct Launch {
    unsigned char data[36]{};
    bool pending=false, copying=false;
    template<class T> T get(size_t offset) {
        T v; std::memcpy(&v,data+offset,sizeof(v)); return v;
    }
    void execute() {
        assert(pending && !copying);
        for(sim::lane=0;sim::lane<64;++sim::lane) {
            assert(get<int>(24)==2048 && get<int>(28)==256);
            sim::kunlun_router(get<float*>(0),get<float*>(8),get<float*>(16),
                               get<int>(24),get<int>(28),get<int>(32));
        }
        pending=false;
    }
} device[2];
namespace q8_matrix {
struct Arguments {
    size_t bytes=0;
    template<class T> void add(T value) {
        auto &d=device[selected];
        assert(!d.pending && !d.copying && bytes%alignof(T)==0 && bytes+sizeof(T)<=36);
        std::memcpy(d.data+bytes,&value,sizeof(T)); bytes+=sizeof(T);
    }
};
}
int fail_launch=-1;
int fail_copy=-1, transfers=0;
void *flip=nullptr;
int xpu_launch_config(int c,int n) { assert(c==4 && n==16); return 0; }
int xpu_launch_async(int fn) {
    auto &d=device[selected];
    assert(fn==selected+1 && !d.pending && !d.copying);
    if(selected==fail_launch) return 1;
    d.pending=true;
    return 0;
}
bool dma(int dst,void *out,int src,const void *in,size_t n) {
    assert(!queued && n%32==0 && uintptr_t(out)%32==0 && uintptr_t(in)%32==0);
    assert(n<=2*1024*1024 && !device[0].pending && !device[1].pending &&
           !device[0].copying && !device[1].copying);
    check_range(src,in,n);
    if(dst!=-1) check_range(dst,out,n);
    else assert(uintptr_t(out)%32==0);
    device[selected].copying=true;
    ++transfers;
    if(fail_copy>=0 && --fail_copy<0) return false;
    std::memcpy(out,in,n);
    if(out==flip) *static_cast<unsigned char *>(out)^=1;
    return true;
}
int xpu_memcpy_peer(int dst,void *out,int src,void *in,size_t n) {
    assert(dst==selected && src==1-dst);
    return dma(dst,out,src,in,n) ? 0 : 1;
}
namespace kunlun {
enum CopyKind { device_to_host,device_to_device };
int copy(void *out,const void *in,size_t n,CopyKind k) {
    return dma(k==device_to_device ? selected : -1,out,selected,in,n) ? 0 : 1;
}
int wait() {
    auto &d=device[selected];
    if(d.pending) d.execute();
    d.copying=false;
    return 0;
}
}
struct ClProgram {
    int device=-1,fn=0;
    void load(int id,const unsigned char *,size_t n,const char *entry,OrderedCl *batch=nullptr) {
        assert(!batch && !queued);
        assert(!fn || device==id);
        assert(n && std::strstr(entry,"kunlun_router"));
        select(id);
        device=id; fn=id+1;
    }
    void submit_wait(const char *name,OrderedCl *batch=nullptr) {
        assert(!batch);
        assert(!std::strcmp(name,"router_f32") && selected==device);
        assert(!xpu_launch_async(fn));
        ko_native_receipt::submitted(device,1,0);
        assert(!kunlun::wait());
        ko_native_receipt::completed(device,1,0);
    }
};
#include "router-program.inc"
#include "dual-router.inc"

struct Test {
    const int pd;
    ggml_tensor w{},x{},y{};
    resident::Allocation weights,inputs,output;
    DualRouter dual;
    RouterProgram baseline;
    uint32_t seed=991;
    explicit Test(int pd):pd(pd) {
        matrix(w,weights,2048,256);
        random(w);
        y.op=GGML_OP_MUL_MAT;
        y.src[0]=&w; y.src[1]=&x;
    }
    void matrix(ggml_tensor &v,resident::Allocation &mem,int width,int cols) {
        v.type=GGML_TYPE_F32;
        v.ne[0]=width; v.ne[1]=cols; v.ne[2]=v.ne[3]=1;
        v.nb[0]=4; v.nb[1]=width*4; v.nb[2]=v.nb[3]=v.nb[1]*cols;
        const size_t n=ggml_nbytes(&v);
        assert(mem.reserve(pd,n+64));
        std::memset(mem.ptr,0x7d,n+64);
        v.data=DualRouter::at(mem.ptr,32);
    }
    void random(ggml_tensor &v) {
        for(size_t i=0;i<ggml_nbytes(&v)/4;++i) {
            seed=seed*1664525u+1013904223u;
            static_cast<float*>(v.data)[i]=float(int(seed>>16)-32768)*(1.f/1048576);
        }
    }
    void setup(int m) {
        matrix(x,inputs,2048,m); random(x);
        matrix(y,output,256,m);
    }
    bool run() {
        select(pd);
        OrderedCl batch;
        queued=true;
        transfers=0;
        const bool ok=dual.run(pd,&y,baseline,batch);
        assert(!queued && selected==pd);
        for(int i=0;i<2;++i) {
            assert(!device[i].pending && !device[i].copying);
            assert(ko_native_receipt::sent[i]==ko_native_receipt::done[i]);
        }
        const auto *p=static_cast<unsigned char*>(output.ptr);
        for(size_t i=0;i<32;++i)
            assert(p[i]==0x7d && p[32+ggml_nbytes(&y)+i]==0x7d);
        return ok;
    }
    void check(int m) {
        setup(m);
        const auto bytes=dual.peer_bytes;
        const auto home=ko_native_receipt::sent[pd], peer=ko_native_receipt::sent[1-pd];
        assert(dual.eligible(&y) && run() && transfers==5);
        assert(dual.peer_bytes==bytes+DualRouter::weights+(m/2)*(DualRouter::x_bytes+DualRouter::y_bytes));
        assert(ko_native_receipt::sent[pd]==home+2 && ko_native_receipt::sent[1-pd]==peer+1);
        assert(device[pd].get<int>(32)==(m+1)/2 && device[1-pd].get<int>(32)==m/2);
        std::printf("PASS router source pd=%d m=%d full_output_bytes=%zu\n",pd,m,ggml_nbytes(&y));
    }
    void check_small() {
        setup(1); assert(!dual.requested(&y));
        for(int m:{2,3}) {
            setup(m);
            assert(!dual.requested(&y) && router_f32::shape(&y));
            // A split leaving a one-token side silently switches reductions.
            // Hold the first input column fixed to demonstrate the difference.
            baseline.run(pd,&y);
            uint32_t full[256];
            std::memcpy(full,y.data,sizeof(full));
            x.ne[1]=y.ne[1]=1;
            assert(router_f32::shape(&y));
            baseline.run(pd,&y);
            int different=0;
            for(int j=0;j<256;++j)
                different+=std::memcmp(&full[j],static_cast<float*>(y.data)+j,4)!=0;
            assert(different>0);
            std::printf("PASS excluded m=%d pd=%d single_token_changed_rows=%d\n",m,pd,different);
        }
    }
    void guard_tests() {
        setup(513); assert(!dual.requested(&y));
        setup(4);
        auto *out=y.data;
        y.data=x.data; assert(!dual.eligible(&y));
        y.data=DualRouter::at(w.data,32); assert(!dual.eligible(&y));
        y.data=DualRouter::at(out,4); assert(!dual.eligible(&y));
        y.data=out; y.view_src=&x; assert(!dual.requested(&y)); y.view_src=nullptr;
        x.nb[1]+=32; assert(!dual.eligible(&y)); x.nb[1]-=32;
        w.type=GGML_TYPE_Q4_K; assert(!dual.requested(&y)); w.type=GGML_TYPE_F32;
        w.ne[1]=1; y.ne[0]=1; assert(!dual.requested(&y));
        w.ne[1]=256; y.ne[0]=256;
        assert(dual.eligible(&y));
    }
};
}

int main(int argc,char **argv) {
    bool large=argc==2 && !std::strcmp(argv[1],"--large");
    unsetenv("K200_DUAL_ROUTER"); unsetenv("K200_DUAL_ROUTER_ORACLE");
    for(int pd:{0,1}) {
        Test t(pd);
        t.setup(4); assert(!t.dual.requested(&t.y));
        setenv("K200_DUAL_ROUTER_ORACLE","1",1);
        t.check_small();
        t.guard_tests();
        for(int m:{4,5,37}) t.check(m);
        if(large && pd==0) for(int m:{128,511,512}) t.check(m);
        const auto before=t.dual.verified;
        assert(t.dual.calls==before);
        t.setup(4);
        for(int i=0;i<4;++i) { fail_reserve=i; assert(!t.run()); }
        for(int i=0;i<5;++i) { fail_copy=i; assert(!t.run()); }
        flip=DualRouter::at(t.y.data,2*DualRouter::y_bytes);
        assert(!t.run()); flip=nullptr;
        assert(t.dual.calls==before && t.dual.verified==before);
        std::memset(t.w.data,0,ggml_nbytes(&t.w));
        assert(t.run()); // same weight address, different model content
        for(int i=0;i<4*256;++i) assert(static_cast<float*>(t.y.data)[i]==0.f);
        unsetenv("K200_DUAL_ROUTER_ORACLE"); setenv("K200_DUAL_ROUTER","1",1);
        for(int id:{pd,1-pd}) { fail_launch=id; assert(!t.run()); }
        fail_launch=-1;
        t.random(t.w);
        assert(t.run() && transfers==3 && t.dual.verified==before+1 && t.dual.calls==before+2);
        assert(!std::memcmp(t.w.data,t.dual.peer_w.ptr,ggml_nbytes(&t.w)));
        unsetenv("K200_DUAL_ROUTER");
    }
    assert(regions.empty());
    std::puts("PASS router split, source equality, reduction guard, model mutation, transfer failures and cleanup");
}
