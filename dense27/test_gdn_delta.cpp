// Offline CL replay. Compile with -O2 -std=c++17 -ffp-contract=off.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
static void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
static void trace(const void *,int,bool,int);
#define D27_TEST
#define D27_CL_ONLY
#define D27_DMA_TRACE trace
#include "test-transport.h"
#include "gdn_delta.inc"

namespace {
constexpr int capacity=128,jobs=24*8;
struct alignas(64) Split {
    float state[24*128*128],journal[jobs*480],left[capacity*4096],right[capacity*4352],out[capacity*3072];
};
Split halves[2];
static_assert(sizeof(halves[0].journal)==368640);
alignas(64) float state[48*128*128],journal[2*jobs*480],qkv[capacity*16384];
alignas(64) float out[capacity*6144],ba[capacity*96];
int rows,pending,active=-1;
bool verifying;
struct Access {
    int loads[2],saves[2],replay,record,value,output;
};
Access counts[jobs];
int queries[64],keys[64];

float sample(){
    static uint32_t s=913;
    s=s*1664525+1013904223;
    return float(int(s>>16)-32768)/32768.f;
}
int local_head(int h){return h/16*8+h%8;}
int device(int h){return h/8%2;}
void initialize(){
    for(auto &v:state)v=sample();
    for(auto &v:journal)v=sample();
    for(int h=0;h<48;++h){
        auto &part=halves[device(h)];
        const int j=local_head(h);
        std::copy_n(state+h*16384,16384,part.state+j*16384);
        std::copy_n(journal+h*3840,3840,part.journal+j*3840);
    }
    for(auto &v:qkv)v=sample()*.125f;
    for(int r=0;r<capacity;++r)for(int h=0;h<48;++h) {
        ba[r*96+h]=.5f+sample()*.5f;
        ba[r*96+48+h]=.75f+sample()*.25f;
    }
    for(int r=0;r<capacity;++r){
        ba[96*r+r%48]=float(r&1);
        ba[96*r+48+(47-r%48)]=float(!(r&1));
    }
}
void pack(){
    for(int pd=0;pd<2;++pd) {
        for(int r=0;r<capacity;++r){
            const auto *src=qkv+r*16384;
            auto *left=halves[pd].left+r*4096;
            auto *right=halves[pd].right+r*4352;
            for(int i=0;i<4;++i){
                std::copy_n(src+i*2048+pd*1024,1024,left+i*1024);
                std::copy_n(src+8192+i*2048+pd*1024,1024,right+i*1024);
            }
            // The final 256 columns include raw BA, not the separate normalized BA.
            std::fill_n(right+4096,256,std::numeric_limits<float>::quiet_NaN());
        }
    }
}
}

static void trace(const void *ptr,int bytes,bool read,int tid) {
    if(active<0)return;
    require(active<=1,"invalid dispatch touched memory");
    const auto &side=halves[active];
    auto offset=[&](const float *base){return uintptr_t(ptr)-uintptr_t(base);};
    auto off=offset(side.state);
    if(off<sizeof(side.state)) {
        int job=off/8192,part=off/4096%2;
        require(bytes==4096 && !(off%4096) && job%64==tid,"state tile");
        auto &a=counts[job];
        if(read)++a.loads[part];
        else {
            require(a.loads[part]==1 && a.replay==(pending>0),"state saved before read/replay");
            ++a.saves[part];
        }
        return;
    }
    off=offset(side.journal);
    if(off<sizeof(side.journal)) {
        int job=off/1920;
        require(!(off%1920) && job%64==tid,"journal tile");
        auto &a=counts[job];
        if(read) {
            require(bytes==pending*640 && !a.record,"pending journal length");
            ++a.replay;
        }else {
            require(verifying && bytes==(rows-1)*640 && a.replay==(pending>0),"journal write");
            ++a.record;
        }
        return;
    }
    if(!read) {
        off=offset(side.out);
        int job=off/64%jobs;
        require(bytes==64 && !(off%64) && off<size_t(rows)*3072*4 && job%64==tid,"output tile");
        ++counts[job].output;
        return;
    }
    off=offset(ba);
    if(off<sizeof(ba)) {
        require(!(off%384) && !(bytes%384) && off+bytes<=size_t(rows)*384,"beta/decay DMA");
        return;
    }
    off=offset(side.left);
    if(off>=sizeof(side.left)) {
        off=offset(side.right);
        const int f=off/4%4352;
        const int job=128+f/16;
        require(off<size_t(rows)*4352*4 && bytes==64 && f%16==0 && f<1024 &&
                job%64==tid,"outside V2");
        ++counts[job].value;
        return;
    }
    require(off<size_t(rows)*4096*4,"outside left QKV");
    const int f=off/4%4096;
    if(f<2048) {
        require(bytes==512 && !(f%128) && f%1024/128==tid/8,"local Q/K tile");
        ++(f<1024?queries:keys)[tid];
    }else {
        const int job=(f-2048)/16;
        require(bytes==64 && !(f%16) && job<128 && job%64==tid,"local V0/V1 tile");
        ++counts[job].value;
    }
}

namespace {
void compare(){
    for(int h=0;h<48;++h){
        const auto &part=halves[device(h)];
        int j=local_head(h);
        require(!std::memcmp(state+h*16384,part.state+j*16384,16384*4),"state differs");
        require(!std::memcmp(journal+h*3840,part.journal+j*3840,3840*4),"journal differs");
        for(int r=0;r<rows;++r)
            require(!std::memcmp(out+r*6144+h*128,part.out+r*3072+j*128,512),"output differs");
    }
}
void run(int n,int prior=0,bool verify=false){
    rows=n;
    pending=prior;
    verifying=verify;
    for(worker=0;worker<64;++worker){
        if(!rows)d27_commitp(state,journal,pending);
        else if(verify)d27_deferp(out,state,qkv,ba,rows,journal,pending);
        else for(int b=0;b<rows;b+=8)
            d27_deltab(out+b*6144,state,qkv+b*16384,ba+b*96,std::min(8,rows-b));
    }
    for(int pd=0;pd<2;++pd) {
        auto &s=halves[pd];
        std::memset(counts,0,sizeof(counts));
        std::fill_n(queries,64,0);
        std::fill_n(keys,64,0);
        active=pd;
        for(worker=63;worker>=0;--worker){
            if(!rows)d27_commith(s.state,s.journal,pending);
            else if(verify)d27_deferh(s.out,s.state,s.left,s.right,ba,rows,s.journal,pending,pd);
            else d27_deltah(s.out,s.state,s.left,s.right,ba,rows,pd);
        }
        active=-1;
        for(auto &a:counts){
            for(int half=0;half<2;++half)
                require(a.loads[half]==1 && a.saves[half]==1,"state count");
            require(a.replay==(pending>0) && a.record==verifying,"journal count");
            require(a.output==rows && a.value==rows,"V or output count");
        }
        for(int i=0;i<64;++i)
            require(queries[i]==rows*3 && keys[i]==rows*3,"Q/K count");
    }
    compare();
}
void invalid(){
    active=2;
    auto &s=halves[0];
    for(worker=0;worker<64;++worker) {
        auto delta=[&](int n,int pd){d27_deltah(s.out,s.state,s.left,s.right,ba,n,pd);};
        auto defer=[&](int n,int p,int pd){
            d27_deferh(s.out,s.state,s.left,s.right,ba,n,s.journal,p,pd);
        };
        delta(0,0);delta(129,1);delta(1,-1);delta(1,2);
        defer(1,0,0);defer(5,0,0);defer(4,4,0);defer(4,-1,1);
        defer(2,0,-1);defer(3,0,2);
        d27_commith(s.state,s.journal,0);d27_commith(s.state,s.journal,4);
    }
    active=-1;
}
}
int main(int argc,char **argv){
    const bool all=argc==2 && !std::strcmp(argv[1],"--all");
    require(argc==1 || all,"usage: test_gdn_delta [--all]");
    invalid();
    int sizes=0,transitions=0;
    for(int trial=0;trial<2;++trial){
        initialize();
        if(!trial) {
            std::fill_n(state,48*128*128,0.f);
            for(auto &s:halves)std::fill_n(s.state,24*128*128,0.f);
        }
        pack();
        for(int n=1;n<=capacity;++n){
            if(!all && n>16 && n!=31 && n!=32 && n!=63 && n!=64 && n!=65 && n!=127 && n!=128)continue;
            run(n);
            ++sizes;
        }
        for(int prior=0;prior<=3;++prior)for(int n=2;n<=4;++n)for(int keep=0;keep<n;++keep){
            run(4,0,true);
            run(n,prior,true);
            if(keep)run(0,keep);
            ++transitions;
        }
    }
    std::printf("Split GDN outputs, state and journals match bitwise for %d prefill cases and %d MTP transitions\n",
                sizes,transitions);
}
