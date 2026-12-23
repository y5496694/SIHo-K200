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
#include "ko_q6_routed_vector-image.h"

namespace {
int selected=0;
std::map<uintptr_t,std::pair<int,size_t>> regions;
void check_range(int pd,const void *p,size_t n) {
    assert(n && ((n==4 && uintptr_t(p)%4==0) || (n%32==0 && uintptr_t(p)%32==0)));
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
void _x256_svmul_ls(float a,const float *b,float *c){
    _mm256_store_ps(c,_mm256_mul_ps(_mm256_set1_ps(a),_mm256_load_ps(b)));
}
void _x256_vvadd_ls(const float *a,const float *b,float *c){
    _mm256_store_ps(c,_mm256_add_ps(_mm256_load_ps(a),_mm256_load_ps(b)));
}
#define _global_ptr_
#define __device__
#define __global__ static
#define __local__
#define GM2LM(a,b,n) do { check_range(selected,(a),(n)); assert(uintptr_t(b)%32==0); std::memcpy((b),(a),(n)); } while(0)
#define LM2GM(a,b,n) do { check_range(selected,(b),(n)); assert((n)==4 || uintptr_t(a)%32==0); std::memcpy((b),(a),(n)); } while(0)
#include "ko_q6_routed_vector.xpu"
#undef GM2LM
#undef LM2GM
#undef __local__
#undef __global__
#undef __device__
#undef _global_ptr_
}
int drop_lane=-1;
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
    unsigned char data[56]{};
    bool pending=false, copying=false;
    template<class T> T get(size_t offset) {
        T v; std::memcpy(&v,data+offset,sizeof(v)); return v;
    }
    void execute() {
        assert(pending && !copying);
        for(sim::lane=0;sim::lane<64;++sim::lane) {
            assert(get<int>(48)==512 && get<int>(52)==4096);
            sim::ko_q6_routed_vector(get<float*>(0),get<unsigned char*>(8),get<float*>(16),
                get<int*>(24),get<int*>(32),get<int>(40),get<int>(44),get<int>(48),get<int>(52));
        }
        if(selected==drop_lane) get<int*>(32)[63]=0;
        pending=false;
    }
} device[2];
namespace q8_matrix {
struct Arguments {
    size_t bytes=0;
    template<class T> void add(T value) {
        auto &d=device[selected];
        assert(!d.pending && !d.copying && bytes%alignof(T)==0 && bytes+sizeof(T)<=56);
        std::memcpy(d.data+bytes,&value,sizeof(T)); bytes+=sizeof(T);
    }
};
}
int fail_launch=-1;
bool fail_copy=false;
void *flip=nullptr;
int xpu_launch_config(int c,int n) { assert(c==4 && n==16); return 0; }
int xpu_launch_async(int fn) {
    auto &d=device[selected];
    assert(fn==selected+1 && !d.pending && !d.copying);
    if(selected==fail_launch && device[1-selected].pending) return 1;
    d.pending=true;
    return 0;
}
bool dma(int dst,void *out,int src,const void *in,size_t n) {
    assert(n<=2*1024*1024 && !device[0].pending && !device[1].pending &&
           !device[0].copying && !device[1].copying);
    assert(n%32==0 && uintptr_t(in)%32==0 && uintptr_t(out)%32==0);
    if(src!=-1) check_range(src,in,n);
    if(dst!=-1) check_range(dst,out,n);
    else assert(uintptr_t(out)%32==0);
    device[selected].copying=true;
    if(fail_copy) return false;
    std::memcpy(out,in,n);
    if(out==flip) *static_cast<unsigned char *>(out)^=1;
    return true;
}
int xpu_memcpy_peer(int dst,void *out,int src,void *in,size_t n) {
    assert(dst==selected && src==1-dst);
    return dma(dst,out,src,in,n) ? 0 : 1;
}
namespace kunlun {
enum CopyKind { device_to_host,host_to_device };
int copy(void *out,const void *in,size_t n,CopyKind k) {
    return dma(k==host_to_device ? selected : -1,out,k==device_to_host ? selected : -1,in,n) ? 0 : 1;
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
    void load(int id,const unsigned char *,size_t n,const char *entry) {
        assert(!fn || device==id);
        assert(n && std::strstr(entry,"ko_q6_routed_vector"));
        select(id);
        device=id; fn=id+1;
    }
};
bool storage(const ggml_tensor *t) {
    for(int i=0;i<3;++i) if(t->data==t->src[i]->data) return false;
    return true;
}
#include "dual-q6-route.inc"

struct Test {
    int pd;
    resident::Allocation weight,input,route,output,receipt;
    ggml_tensor w{},x{},ids{},y{};
    ClProgram single;
    DualQ6Route dual;
    uint32_t seed=991;
    unsigned next() { seed=seed*1664525u+1013904223u; return seed>>8; }

    explicit Test(int id):pd(id) {
        w.type=GGML_TYPE_Q6_K;
        w.ne[0]=512; w.ne[1]=2048; w.ne[2]=256; w.ne[3]=1;
        w.nb[0]=210; w.nb[1]=420; w.nb[2]=2048*420; w.nb[3]=256*w.nb[2];
        assert(ggml_nbytes(&w)==256*DualQ6Route::expert_bytes);
        weight.reserve(pd,ggml_nbytes(&w));
        w.data=weight.ptr;
        unsigned char *b=static_cast<unsigned char*>(w.data);
        for(size_t off=0;off<weight.bytes;off+=210) {
            for(int i=0;i<208;++i) b[off+i]=next()&255;
            b[off+208]=next()&255; b[off+209]=0x1c+(next()&3);
        }
        receipt.reserve(pd,256);
        single.load(pd,ko_q6_routed_vector_image,sizeof(ko_q6_routed_vector_image),ko_q6_routed_vector_entry);
    }
    void dense(ggml_tensor &t,resident::Allocation &mem,int width,int m) {
        t.type=GGML_TYPE_F32; t.ne[0]=width; t.ne[1]=8; t.ne[2]=m; t.ne[3]=1;
        t.nb[0]=4; t.nb[1]=width*4; t.nb[2]=8*t.nb[1]; t.nb[3]=m*t.nb[2];
        mem.reserve(pd,ggml_nbytes(&t));
        t.data=mem.ptr;
    }
    int *row(int i) { return reinterpret_cast<int*>(DualQ6Route::at(ids.data,i*ids.nb[1])); }
    void prepare(int m,int stride) {
        dense(x,input,512,m); dense(y,output,2048,m);
        y.op=GGML_OP_MUL_MAT_ID;
        y.src[0]=&w; y.src[1]=&x; y.src[2]=&ids;
        for(size_t i=0;i<ggml_nbytes(&x)/4;++i)
            static_cast<float*>(x.data)[i]=float(int(next()>>8)-32768)/65536.0f;
        ids.type=GGML_TYPE_I32; ids.ne[0]=8; ids.ne[1]=m; ids.ne[2]=ids.ne[3]=1;
        ids.nb[0]=4; ids.nb[1]=stride; ids.nb[2]=ids.nb[3]=stride*m;
        route.reserve(pd,ggml_nbytes(&ids)); ids.data=route.ptr;
        for(int t=0;t<m;++t) for(int j=0;j<8;++j)
            row(t)[j]=(m==1 ? 255-j : (127+t*8+j)%256);
    }
    bool run() {
        select(pd);
        alignas(32) int saved[512][8];
        for(int r=0;r<ids.ne[1];++r) std::memcpy(saved[r],row(r),32);
        bool ok=dual.run(pd,&y,single,receipt);
        assert(selected==pd);
        for(int r=0;r<ids.ne[1];++r) assert(!std::memcmp(saved[r],row(r),32));
        for(int i=0;i<2;++i) {
            assert(!device[i].pending && !device[i].copying);
            assert(ko_native_receipt::sent[i]==ko_native_receipt::done[i]);
        }
        return ok;
    }
};
}

int main(int argc,char **argv) {
    bool large=argc==2 && !std::strcmp(argv[1],"--large");
    unsetenv("K200_DUAL_Q6_ORACLE");
    unsetenv("K200_DUAL_Q6");
    assert(!DualQ6Route::enabled(1));
    setenv("K200_DUAL_Q6","decode",1);
    assert(DualQ6Route::enabled(1) && !DualQ6Route::enabled(4));
    setenv("K200_DUAL_Q6","prefill",1);
    assert(!DualQ6Route::enabled(1) && DualQ6Route::enabled(4));
    unsetenv("K200_DUAL_Q6");
    setenv("K200_DUAL_Q6_ORACLE","1",1);
    assert(!DualQ6Route::enabled(2) && !DualQ6Route::enabled(3) && !DualQ6Route::enabled(513));
    for(int pd:{0,1}) {
        Test t(pd);
        t.prepare(1,4096); assert(t.run());
        assert(t.dual.weight_bytes==4*DualQ6Route::expert_bytes);
        t.row(0)[4]=0; t.row(0)[5]=255; t.row(0)[6]=0; t.row(0)[7]=-1;
        assert(t.run() && t.dual.weight_bytes==6*DualQ6Route::expert_bytes);
        std::fill_n(t.row(0),8,-1);
        assert(t.run() && t.dual.weight_bytes==6*DualQ6Route::expert_bytes);
        for(int i=0;i<8*2048;++i) assert(static_cast<float*>(t.y.data)[i]==0.f);
        t.prepare(4,4096); t.row(2)[7]=-1; assert(t.run());
        t.prepare(5,64); t.row(3)[3]=t.row(4)[4]; assert(t.run());
        t.prepare(37,32); assert(t.run());
        if(large && pd==0) { t.prepare(512,4096); assert(t.run()); }
        assert(t.dual.decode==3 && t.dual.prompt==3u+unsigned(large && pd==0));
        assert(t.dual.verified==t.dual.prompt+t.dual.decode);
        if(pd==0) {
            auto before=t.dual.verified;
            t.prepare(1,32);
            t.row(0)[7]=256; assert(!t.run());
            t.row(0)[7]=255; t.row(0)[0]=-2; assert(!t.run());
            t.row(0)[0]=0;
            flip=DualQ6Route::at(t.y.data,DualQ6Route::result/2);
            assert(!t.run()); flip=nullptr;
            fail_launch=pd; assert(!t.run()); fail_launch=-1;
            fail_copy=true; assert(!t.run()); fail_copy=false;
            drop_lane=1; assert(!t.run()); drop_lane=-1;
            assert(t.dual.verified==before);
            unsetenv("K200_DUAL_Q6_ORACLE");
            setenv("K200_DUAL_Q6","1",1);
            assert(t.run() && t.dual.decode==4 && t.dual.verified==before);
            unsetenv("K200_DUAL_Q6");
            setenv("K200_DUAL_Q6_ORACLE","1",1);
        }
    }
    assert(regions.empty());
    std::puts("PASS dual Q6 source, route bounds, masking, slot/token splits, oracle and error paths");
}
