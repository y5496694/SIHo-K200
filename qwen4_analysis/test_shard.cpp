// CPU mock exercises the production row split and mutation fence. It substitutes
// a row/column fingerprint for the device arithmetic, tested separately on KL1.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#define GGML_ASSERT assert
enum { GGML_OP_NONE, GGML_OP_MUL_MAT, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_F32,
       GGML_BACKEND_BUFFER_USAGE_WEIGHTS };
using ggml_backend_buffer_t=int*;
static int ggml_backend_buffer_get_usage(int *b) { return *b; }
#include "shard-mutation.inc"
struct ggml_tensor {
    int type=0,op=0;
    long ne[2]{};
    size_t nb[2]{};
    ggml_tensor *src[2]{}, *view_src=nullptr;
    void *data=nullptr,*extra=nullptr;
    ggml_backend_buffer_t buffer=nullptr;
    bool contiguous=true;
};
static size_t ggml_nbytes(const ggml_tensor *x) { return x->ne[1]*x->nb[1]; }
static long ggml_nrows(const ggml_tensor *x) { return x->ne[1]; }
static bool ggml_is_contiguous(const ggml_tensor *x) { return x->contiguous; }
static size_t ggml_type_size(int type) { return type==GGML_TYPE_Q4_K?144:210; }
static int current=-1, submitted[2]{},done[2]{};
static bool fail_copy=false;
static int fail_alloc=-1;
static void select(int pd) { assert(pd==0 || pd==1);current=pd; }
static int fail_launch=-1;
namespace resident {
struct Allocation {
    int pd=-1;
    size_t bytes=0;
    void *ptr=nullptr;
    Allocation()=default;
    Allocation(const Allocation&)=delete;
    ~Allocation(){ std::free(ptr); }
    bool reserve(int id,size_t n) {
        assert(pd<0 || pd==id);
        if(fail_alloc>=0 && --fail_alloc<0)return false;
        if(n<=bytes)return true;
        assert(n%32==0);
        pd=id;bytes=n;
        std::free(ptr);ptr=std::aligned_alloc(32,n);assert(ptr);
        std::memset(ptr,0x77,n);
        return true;
    }
};
}
namespace kunlun {
enum {device_to_device};
static int copy(void *d,const void *s,size_t n,int kind) {
    assert(kind==device_to_device && !(n%32));
    std::memcpy(d,s,n);
    return 0;
}
static int wait() { return 0; }
}
static int xpu_memcpy_peer(int dst,void *d,int src,const void *s,size_t n) {
    assert(current==dst && dst==1-src && !(n%32) && n<=(2<<20));
    if(fail_copy){fail_copy=false;return -1;}
    std::memcpy(d,s,n);
    return 0;
}
struct OrderedCl { int drains=0;void drain(const char*){++drains;} };
struct ClProgram { int device=-1,fn=0;void load(int id,int,size_t,int){device=id;fn=1;} };
static constexpr int ko_q4_row_lookup_image=1,ko_q4_row_lookup_entry=2,
                     ko_k_vector_dma_image=3,ko_k_vector_dma_entry=4;
namespace ko_native_receipt {
static void submitted(int pd,int n,int) { assert(current==pd);::submitted[pd]+=n; }
static void completed(int pd,int n,int) { assert(current==pd);done[pd]+=n; }
}
static std::array<uintptr_t,7> args{};
namespace q8_matrix {
struct Arguments {
    int bytes=0,i=0;
    template<class T>void add(T value){args.at(i++)=uintptr_t(value);bytes+=sizeof(T);}
};
}
static int xpu_launch_config(int a,int b){assert(a==4 && b==16);return 0;}
static int xpu_launch_async(int fn) {
    assert(fn && ::submitted[current]==done[current]);
    if(fail_launch==current){fail_launch=-1;return -1;}
    auto *out=reinterpret_cast<float *>(args[0]);
    auto *weight=reinterpret_cast<const uint32_t *>(args[1]);
    auto *input=reinterpret_cast<const float *>(args[2]);
    auto k=args[3],n=args[4],m=args[5],stride=args[6];
    for(size_t j=0;j<m;++j)
        for(size_t r=0;r<n;++r)out[j*n+r]=input[j*k]+weight[r*(k/256)*stride/4];
    return 0;
}
#include "shard.inc"

static void exercise(int home,int type,int m) {
    constexpr int k=2048,n=4096;
    int flag=GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    size_t stride=k/256*ggml_type_size(type);
    ggml_tensor w{},x{},y{};
    w.type=type; w.ne[0]=k;w.ne[1]=n;w.nb[1]=stride;w.buffer=&flag;
    x.type=GGML_TYPE_F32;x.ne[0]=k;x.ne[1]=m;x.nb[1]=4*k;
    y.type=GGML_TYPE_F32;y.ne[0]=n;y.ne[1]=m;y.nb[1]=4*n;
    y.op=GGML_OP_MUL_MAT;y.src[0]=&w;y.src[1]=&x;
    resident::Allocation weights,input,output;
    weights.reserve(home,n*stride);input.reserve(home,m*k*4);output.reserve(home,m*n*4+64);
    w.data=weights.ptr;x.data=input.ptr;y.data=static_cast<char *>(output.ptr)+32;
    OrderedCl batch;
    ClProgram kernel{home,1};
    DualRows split;
    assert(split.eligible(&y));
    auto *save=y.data;y.data=x.data;assert(!split.eligible(&y));y.data=save;
    x.contiguous=false;assert(!split.eligible(&y));x.contiguous=true;
    y.type=0;assert(!split.eligible(&y));y.type=GGML_TYPE_F32;
    auto run=[&](){return split.run(home,&y,&batch,kernel,type==GGML_TYPE_Q4_K && m<=3);};
    fail_alloc=1;assert(!run() && split.mirrored.empty());
    fail_copy=true;
    assert(!run() && current==home);
    assert(split.reused==0 && split.retained==0 && split.mirrored.empty());
    for(int step=0;step<6;++step) {
        if(step==2) {
            flag=0;
            dual_change(w.buffer);
            flag=GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        }
        if(step==4){flag=0;dual_change(w.buffer);}
        for(int r=0;r<n;++r)
            static_cast<uint32_t*>(w.data)[r*stride/4]=r+100*(step<4?step/2:step);
        for(int j=0;j<m;++j)static_cast<float*>(x.data)[j*k]=j*8192+step;
        assert(run());
        for(int j=0;j<m;++j)for(int r=0;r<n;++r)
            assert(static_cast<float*>(y.data)[j*n+r]==float(j*8192+step+r+100*(step<4?step/2:step)));
        for(int i=0;i<32;++i)
            assert(static_cast<char*>(output.ptr)[i]==0x77 && static_cast<char*>(y.data)[m*n*4+i]==0x77);
    }
    assert(split.reused==2 && !split.retained && split.weight_bytes==4*n*stride/2);
    fail_launch=1-home;
    assert(!run() && current==home);
    fail_launch=home;
    assert(!run() && current==home && submitted[1-home]==done[1-home]);
    assert(batch.drains==10 && split.calls==6);
}
int main() {
    for(int pd:{0,1})for(int kind:{GGML_TYPE_Q4_K,GGML_TYPE_Q6_K})
        for(int m:{1,2,3,10,37,128})exercise(pd,kind,m);
    for(int pd:{0,1})assert(submitted[pd]==done[pd] && done[pd]==156);
    std::puts("PASS 24 two-PD row partitions, 144 joins, mutation and retry");
}
