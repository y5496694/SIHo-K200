// CPU replay only. No model, device, or SDK dependencies.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
static void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
static void trace(const void *,int,bool,int);
#define D27_TEST
#define D27_CL_ONLY
#define D27_DMA_TRACE trace
#include "test-transport.h"
#include "defer.inc"

constexpr int jobs=768;
using State=float[jobs*1024];
alignas(64) static State anchor,reference,saved[3];
alignas(64) static float journal[jobs*432],qkv[4*16384],ba[4*96],out[4*6144],expected[4*6144];
static_assert(sizeof(journal)==1327104);
struct Trace {int load,store,replay,save;};
static Trace access_log[jobs];
static int rows,pending;
static bool trace_on;
static void trace(const void *ptr,int bytes,bool read,int tid) {
    if(!trace_on)return;
    uintptr_t offset=uintptr_t(ptr)-uintptr_t(anchor);
    if(offset<sizeof(anchor)) {
        const int job=offset/4096;
        require(offset%4096==0 && bytes==4096 && job%64==tid,"state DMA ownership");
        auto &t=access_log[job];
        if(read)++t.load;
        else {
            require(t.load==1 && t.replay==(pending!=0),"state written before replay");
            ++t.store;
        }
        return;
    }
    offset=uintptr_t(ptr)-uintptr_t(journal);
    if(offset<sizeof(journal)) {
        const int job=offset/1728;
        require(offset%1728==0 && job%64==tid,"journal DMA ownership");
        auto &t=access_log[job];
        if(read) {
            require(bytes==pending*576 && !t.save,"incorrect replay prefix");
            ++t.replay;
        } else {
            require(bytes==(rows-1)*576 && t.replay==(pending!=0),"journal overwritten early");
            ++t.save;
        }
        return;
    }
    auto matches=[&](const float *p,int width){
        const size_t limit=rows*width*sizeof(float);
        return size_t(bytes)<=limit && uintptr_t(ptr)-uintptr_t(p)<=limit-bytes;
    };
    require(rows && (read?(matches(qkv,16384)||matches(ba,96)):matches(out,6144)),"unexpected DMA");
}
static void check_dma() {
    trace_on=false;
    for(const auto &t:access_log) {
        int active=(rows || pending);
        require(t.load==active && t.store==active,"state transfer count");
        require(t.replay==(pending!=0) && t.save==(rows!=0),"journal transfer count");
    }
    std::memset(access_log,0,sizeof(access_log));
}
static float random_float() {
    static uint32_t seed=51;
    seed=seed*1664525u+1013904223u;
    return float(int(seed>>16)-32768)/32768.f;
}
static void inputs() {
    for(float &v:qkv)v=random_float()*.125f;
    for(int i=0;i<4*96;++i) {
        ba[i]=.5f+.5f*random_float();
        if(i%96>=48)ba[i]=.5f+.5f*ba[i];
    }
    ba[48]=0.f;ba[96+49]=1.f;
    std::fill_n(out,4*6144,-901.f);
    std::fill_n(expected,4*6144,-901.f);
}
#define EACH for(worker=0;worker<64;++worker)
static void verify(int n,int accepted) {
    require(accepted>=0 && accepted<n,"invalid draft count");
    rows=n;
    inputs();
    EACH d27_deltav(expected,reference,qkv,ba,n,saved[0],saved[1],saved[2]);
    trace_on=true;
    for(worker=63;worker>=0;--worker)d27_defer(out,anchor,qkv,ba,n,journal,pending);
    check_dma();
    require(!std::memcmp(out,expected,sizeof(out)),"verification outputs");
    require(!std::memcmp(anchor,saved[0],sizeof(anchor)),"first row state");
    for(int job=0;job<jobs;++job)for(int r=1;r<n;++r) {
        const float *record=journal+job*432+(r-1)*144;
        int h=job/16;
        require(!std::memcmp(record,qkv+r*16384+2048+(h%16)*128,512),"journal K");
        require(record[136]==ba[r*96+48+h],"journal decay");
        for(int i=137;i<144;++i)require(record[i]==0.f,"journal padding");
    }
    // Select the committed reference prefix. The deferred path keeps only
    // its first row and must reconstruct all further rows on the next call.
    if(accepted<n-1)std::memcpy(reference,saved[accepted],sizeof(reference));
    pending=accepted;
}
static void finish() {
    rows=0;
    trace_on=true;
    EACH d27_commit(anchor,journal,pending);
    check_dma();
    require(!std::memcmp(anchor,reference,sizeof(anchor)),"committed state");
    pending=0;
    inputs();
    EACH d27_delta(expected,reference,qkv,ba);
    EACH d27_delta(out,anchor,qkv,ba);
    require(!std::memcmp(out,expected,sizeof(out)),"ordinary decode output");
    require(!std::memcmp(anchor,reference,sizeof(anchor)),"ordinary decode state");
}
int main() {
    for(float &v:anchor)v=random_float();
    std::memcpy(reference,anchor,sizeof(anchor));
    // Cover each old prefix length followed by every new block size and
    // every possible decision on its drafts, including rejecting all.
    for(int prior=0;prior<=3;++prior)for(int n=2;n<=4;++n)for(int a=0;a<n;++a) {
        verify(4,prior);
        verify(n,a);
        finish();
    }
    // Reuse the same journal through a chain of mixed decisions.
    for(int i=0;i<12;++i) {
        int n=2+i%3;
        verify(n,(i/3)%n);
    }
    finish();
    std::puts("Deferred GDN: all 36 acceptance transitions and chained replay match FP32 bit for bit");
}
