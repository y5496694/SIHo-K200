// g++ -O2 -std=c++17 -ffp-contract=off test_prefill.cpp -o build/test_prefill && build/test_prefill
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
static void require(bool ok,const char *msg) {if(!ok)throw std::runtime_error(msg);}
static void trace(const void *,int,bool,int);
#define D27_TEST
#define D27_CL_ONLY
#define D27_DMA_TRACE trace
#include "test-transport.h"

struct alignas(64) Block {
    float qkv[16*16384],ba[16*96],out[16*6144],conv[3*10240],state[6144*128];
    float x[16*5120],norm[16*5120];
};
static Block single,batch;
struct alignas(64) Snapshot {float conv[3*10240],state[6144*128];};
static Snapshot snap[3],resume;
alignas(64) static float w[40960],bias[48],a[48];
static int dma[768][2];
static bool verifying;
static int captures[3][240+768];
static void capture(int which,int tile) {
    require(which==0 || captures[which-1][tile]==1,"snapshot order");
    ++captures[which][tile];
}
static void trace(const void *ptr,int bytes,bool read,int) {
    if(verifying)for(int i=0;i<3;++i) {
        uintptr_t off=uintptr_t(ptr)-uintptr_t(snap[i].conv);
        if(off<sizeof(snap[i].conv)) {
            require(!read && bytes==512 && off%512==0,"wrong convolution snapshot transfer");
            capture(i,off/512);
        }
        off=uintptr_t(ptr)-uintptr_t(snap[i].state);
        if(off<sizeof(snap[i].state)) {
            require(!read && bytes==4096 && off%4096==0,"wrong delta snapshot transfer");
            capture(i,240+off/4096);
        }
    }
    uintptr_t off=uintptr_t(ptr)-uintptr_t(batch.state);
    if(off>=sizeof(batch.state))return;
    require(bytes==4096 && off%4096==0,"wrong delta state transfer size");
    ++dma[off/4096][read];
}
template<size_t N> static void init(float (&v)[N]) {
    static uint32_t seed=23+N;
    for(float &f:v){seed=seed*1664525u+1013904223u;f=(int(seed>>16)-32768)/32768.f;}
}
#define EACH for(worker=0;worker<64;++worker)
#define CHECK(field) require(!std::memcmp(single.field,batch.field,sizeof(single.field)),#field " mismatch")

// Continue directly from a saved prefix or the fully accepted batch and
// compare the next token against an ordinary single-row continuation.
template<class Buffers> static void check_resume(Buffers &saved) {
    alignas(64) static float q0[16384],q1[16384],ab[96],y0[6144],y1[6144];
    std::memcpy(resume.state,single.state,sizeof(resume.state));
    std::memcpy(resume.conv,single.conv,sizeof(resume.conv));
    require(!std::memcmp(saved.state,resume.state,sizeof(saved.state)),"delta snapshot mismatch");
    require(!std::memcmp(saved.conv,resume.conv,sizeof(saved.conv)),"conv snapshot mismatch");
    init(q0);init(ab);
    std::memcpy(q1,q0,sizeof(q1));
    EACH d27_decay(ab,bias,a);
    EACH d27_conv(q0,resume.conv,w);
    EACH d27_conv(q1,saved.conv,w);
    EACH d27_delta(y0,resume.state,q0,ab);
    EACH d27_delta(y1,saved.state,q1,ab);
    require(!std::memcmp(y0,y1,sizeof(y0)) && !std::memcmp(q0,q1,sizeof(q0)),"resumed output");
    require(!std::memcmp(saved.state,resume.state,sizeof(saved.state)),"resumed delta state");
    require(!std::memcmp(saved.conv,resume.conv,sizeof(saved.conv)),"resumed convolution state");
}
static void verify_block(int n,bool null_unused) {
    init(single.qkv);init(single.ba);
    batch=single;
    std::memset(captures,0,sizeof(captures));
    std::memset(dma,0,sizeof(dma));
    verifying=true;
    EACH d27_decayb(batch.ba,bias,a,n);
    const bool use1=n>=3 || !null_unused,use2=n>=4 || !null_unused;
    EACH d27_convv(batch.qkv,batch.conv,w,n,snap[0].conv,
                   use1?snap[1].conv:nullptr,use2?snap[2].conv:nullptr);
    EACH d27_deltav(batch.out,batch.state,batch.qkv,batch.ba,n,snap[0].state,
                    use1?snap[1].state:nullptr,use2?snap[2].state:nullptr);
    verifying=false;
    for(int i=0;i<3;++i)for(int transfers:captures[i])
        require(transfers==(i<n-1?1:0),"snapshot transfer count");
    for(auto &tile:dma)require(tile[0]==1 && tile[1]==1,"verifier delta state read/write count");
    for(int r=0;r<n;++r) {
        EACH d27_decay(single.ba+r*96,bias,a);
        EACH d27_conv(single.qkv+r*16384,single.conv,w);
        EACH d27_delta(single.out+r*6144,single.state,single.qkv+r*16384,single.ba+r*96);
        if(r<n-1)check_resume(snap[r]);
    }
    CHECK(qkv);CHECK(ba);CHECK(conv);CHECK(state);CHECK(out);
    check_resume(batch);
}
int main(){
    init(w);init(bias);init(a);
    for(float &f:a)f=-std::abs(f);
    init(single.state);init(single.conv);init(single.out);init(single.norm);
    for(int n=2;n<=16;++n) {
        init(single.qkv);init(single.ba);init(single.x);
        std::memset(dma,0,sizeof(dma));
        batch=single;
        for(int r=0;r<n;++r) {
            EACH d27_rms(single.norm+r*5120,single.x+r*5120,w);
            EACH d27_add(single.x+r*5120,single.norm+r*5120);
            EACH d27_conv(single.qkv+r*16384,single.conv,w);
            EACH d27_decay(single.ba+r*96,bias,a);
            EACH d27_delta(single.out+r*6144,single.state,single.qkv+r*16384,single.ba+r*96);
        }
        EACH d27_rmsb(batch.norm,batch.x,w,n);
        EACH d27_addb(batch.x,batch.norm,n);
        EACH d27_convb(batch.qkv,batch.conv,w,n);
        EACH d27_decayb(batch.ba,bias,a,n);
        EACH d27_deltab(batch.out,batch.state,batch.qkv,batch.ba,n);
        CHECK(norm);CHECK(x);CHECK(conv);CHECK(qkv);CHECK(ba);CHECK(state);CHECK(out);
        for(auto &tile:dma)require(tile[0]==1 && tile[1]==1,"state tile read/write count");
        for(int r=0;r<n;++r)EACH d27_gate(single.out+r*6144,w,single.qkv+r*16384);
        EACH d27_gateb(batch.out,w,batch.qkv,n);
        CHECK(out);
    }
    std::puts("Prefill 2..16 rows: six kernels match bitwise, one read/write per 4 KiB delta state tile");
    verify_block(2,false);
    verify_block(2,true);
    verify_block(3,false);
    verify_block(3,true);
    verify_block(4,false);
    std::puts("Verifier 2..4 rows: ordered snapshots and all accepted lengths match bitwise, including continuations");
}
