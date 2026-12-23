// CPU-only replay. Build with -std=c++17 -O2 -ffp-contract=off.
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
#include "delta_tuned.inc"

namespace {
constexpr int jobs=48*8;
constexpr int maxrows=16;
alignas(64) float state[jobs*2048],refstate[jobs*2048];
alignas(64) float out[maxrows*6144],refout[maxrows*6144];
alignas(64) float qkv[maxrows*16384],params[maxrows*96];
alignas(64) float journal[jobs*480],refjournal[jobs*2*432];
static_assert(sizeof(journal)==737280);
static_assert(sizeof(refjournal)-sizeof(journal)==589824);
struct Access {
    int load[2],save[2],replay,record,key,query,value,write;
};
Access counts[jobs];
int rows,pending,passes;
bool tracing,drafting;
}

static void trace(const void *ptr,int bytes,bool read,int tid) {
    if(!tracing)return;
    auto offset=[&](const float *base) {return uintptr_t(ptr)-uintptr_t(base);};
    uintptr_t off=offset(state);
    if(off<sizeof(state)) {
        int job=off/8192,part=off/4096%2;
        require(off%4096==0 && bytes==4096 && job%64==tid,"state tile");
        Access &a=counts[job];
        if(read)++a.load[part];
        else {
            require(a.load[part]==a.save[part]+1 && a.replay==(pending>0),"write before load/replay");
            ++a.save[part];
        }
        return;
    }
    off=offset(journal);
    if(off<sizeof(journal)) {
        int job=off/1920;
        require(off%1920==0 && job%64==tid && drafting,"journal tile");
        Access &a=counts[job];
        if(read) {
            require(bytes==pending*640 && !a.record,"invalid journal load");
            ++a.replay;
        }else {
            require(bytes==(rows-1)*640 && a.replay==(pending>0),"invalid journal save");
            ++a.record;
        }
        return;
    }
    off=offset(out);
    if(!read) {
        int job=off%(6144*4)/64;
        require(off<size_t(rows)*6144*4 && bytes==64 && off%64==0 && job%64==tid,"output tile");
        ++counts[job].write;
        return;
    }
    off=offset(params);
    if(off<sizeof(params)) {
        require(off+bytes<=size_t(rows)*96*4 && off%384==0 && bytes%384==0,"parameter tile");
        return;
    }
    off=offset(qkv);
    require(off<size_t(rows)*16384*4,"qkv bound");
    int f=off%(16384*4)/4;
    if(f<4096) {
        require(bytes==512 && f%128==0,"Q/K DMA width");
        // Sum per worker. One query head is shared by three value heads.
        if(f<2048)++counts[tid].query;
        else ++counts[tid].key;
    }else {
        int job=(f-4096)/16;
        require(f%16==0 && bytes==64 && job<jobs && job%64==tid,"V tile");
        ++counts[job].value;
    }
}

static float sample(){
    static uint32_t s=71;
    s=1664525*s+1013904223;
    return float(int(s>>16)-32768)*(1.f/32768.f);
}
static void setup(int n,int accepted,bool mtp) {
    tracing=false;
    rows=n;pending=accepted;drafting=mtp;passes=mtp?1:(n+7)/8;
    std::memset(counts,0,sizeof(counts));
    std::fill_n(out,maxrows*6144,-901.f);
    std::fill_n(refout,maxrows*6144,-901.f);
    for(int i=0;i<n*16384;++i)qkv[i]=sample()*.125f;
    for(int i=0;i<n*96;++i)params[i]=(i%96<48?.5f:.75f)+sample()*(i%96<48?.5f:.25f);
    if(n){
        params[48]=0.f;
        params[49]=1.f;
        params[2]=0.f;
        params[3]=1.f;
    }
}
static void compare(){
    tracing=false;
    for(int i=0;i<jobs;++i) {
        auto &a=counts[i];
        for(int j=0;j<2;++j)require(a.load[j]==passes && a.save[j]==passes,"state DMA count");
        require(a.replay==(pending>0) && a.record==(drafting && rows>0),"journal DMA count");
        require(a.value==rows && a.write==rows,"V and output count");
        if(i<64)require(a.key==rows*(jobs/64) && a.query==a.key,"Q/K count");
    }
    require(!std::memcmp(out,refout,sizeof(out)),"different output");
    require(!std::memcmp(state,refstate,sizeof(state)),"different recurrent state");
    if(drafting)for(int j=0;j<jobs;++j)for(int r=0;r<rows-1;++r){
        const float *record=journal+j*480+r*160;
        for(int i=0;i<2;++i){
            const float *expected=refjournal+(2*j+i)*432+r*144;
            require(!std::memcmp(record,expected,512),"different K");
            require(!std::memcmp(record+128+i*8,expected+128,32),"different correction");
            require(record[144]==expected[136],"different decay");
        }
        for(int i=145;i<160;++i)require(record[i]==0,"journal padding");
    }
}
static void verify(int n,int prior){
    setup(n,prior,true);
    for(worker=0;worker<64;++worker)d27_defer(refout,refstate,qkv,params,n,refjournal,prior);
    tracing=true;
    for(worker=63;worker>=0;--worker)d27_deferp(out,state,qkv,params,n,journal,prior);
    compare();
}
int main() {
    for(float &v:state)v=sample();
    std::memcpy(refstate,state,sizeof(state));
    for(int n=1;n<=maxrows;++n) {
        setup(n,0,false);
        for(worker=0;worker<64;++worker)d27_deltab(refout,refstate,qkv,params,n);
        tracing=true;
        for(worker=63;worker>=0;--worker)d27_deltap(out,state,qkv,params,n);
        compare();
    }
    for(int prior=0;prior<=3;++prior)for(int n=2;n<=4;++n)for(int keep=0;keep<n;++keep){
        verify(4,0);
        verify(n,prior);
        if(keep) {
            setup(0,keep,true);
            for(worker=0;worker<64;++worker)d27_commit(refstate,refjournal,keep);
            tracing=true;
            for(worker=63;worker>=0;--worker)d27_commitp(state,journal,keep);
            compare();
        }
    }
    std::puts("Paired GDN tiles: all 16 prefill sizes and 36 draft transitions match bit for bit");
}
