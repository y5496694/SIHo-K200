// Offline comparison of 16-row split attention with two 8-row passes.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

static void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
static void trace(const void *addr,int bytes,bool read,int tid);
#define D27_TEST
#define D27_CL_ONLY
#define D27_DMA_TRACE trace
#include "test-transport.h"
#include "attn_sixteen.inc"

namespace {
constexpr int heads=16*12,context=4096;
alignas(64) float query[heads*512],kv[context*1024],ref[heads*256],result[heads*256+32];
struct Lane {
    int inputs,reads,limit,work;
};
struct Audit {
    Lane workers[64];
    int owner[heads],gates[heads],writes[heads];
};
Audit audit;
int pos;
bool tracing;
}

static void trace(const void *addr,int bytes,bool read,int tid) {
    if(!tracing)return;
    auto &lane=audit.workers[tid];
    if(read) {
        auto offset=uintptr_t(addr)-uintptr_t(query);
        if(offset<sizeof(query)) {
            require(bytes==1024 && offset%1024==0,"query/gate read width");
            int id=int(offset/2048);
            if(offset%2048){
                require(lane.reads==lane.limit && audit.owner[id]==tid+1 && ++audit.gates[id]==1,"gate coverage");
                return;
            }
            require(!lane.reads && lane.inputs<3,"misplaced query read");
            require(!audit.owner[id] && (id%12)/6==tid/32,"query overlap or wrong KV group");
            audit.owner[id]=tid+1;
            const int base=12*((tid%32)/2)+6*(tid/32)+3*(tid%2);
            require(id==base+lane.inputs,"query group is not contiguous within one row");
            ++lane.inputs;
            int length=pos+id/12+1;
            lane.limit=std::max(lane.limit,length);
            lane.work+=length;
        }else{
            require(lane.inputs==3 && lane.reads<lane.limit,"read beyond causal window");
            int n=std::min(2,lane.limit-lane.reads);
            require(bytes==2048*n && !(lane.reads&1),"wrong time-pair width");
            require(addr==kv+(lane.reads+tid/32)*1024,"wrong KV stride or time order");
            lane.reads+=n;
        }
    }else{
        auto offset=uintptr_t(addr)-uintptr_t(result+16);
        require(bytes==1024 && offset%1024==0 && offset<sizeof(ref),"wrong output slot");
        int id=int(offset/1024);
        require(audit.owner[id]==tid+1 && audit.gates[id]==1 && ++audit.writes[id]==1,"output overlap or owner mismatch");
    }
}

static void check(int start) {
    pos=start;
    for(int r:{0,8})for(worker=0;worker<64;++worker)
        d27_attnh(ref+r*3072,query+r*6144,kv,pos+r,8);
    std::fill_n(result,heads*256+32,99.f);
    audit={};
    tracing=true;
    for(int i=0;i<64;++i) {
        worker=(i*31+pos)%64;
        d27_attnh16(result+16,query,kv,pos);
    }
    tracing=false;
    for(const auto &lane:audit.workers) {
        require(lane.inputs==3 && lane.reads==lane.limit,"incomplete lane");
        require(lane.work==3*lane.limit,"three heads must share one causal boundary");
    }
    for(int count:audit.writes)require(count==1,"missing output");
    for(int i=0;i<16;++i)require(result[i]==99.f && result[16+heads*256+i]==99.f,"padding overwritten");
    require(!std::memcmp(result+16,ref,sizeof(ref)),"16-row attention changed FP32 output");
}

int main() {
    uint32_t seed=497;
    auto sample=[&](){seed=seed*1664525u+1013904223u;return (int(seed>>16)-32768)/16384.f;};
    int cases=0;
    for(int pd=0;pd<2;++pd) {
        for(float &x:kv)x=sample();
        for(float &x:query)x=sample();
        // Exercise ties, softmax underflow, and ordinary scores together.
        for(int h=0;h<heads;h+=6) {
            std::fill_n(query+h*512,256,0.f);
            for(int i=0;i<256;++i)query[(h+1)*512+i]*=256.f;
        }
        for(int start:{0,1,15,16,239,256,513,2047,context-16}) {
            check(start);
            ++cases;
        }
    }
    std::printf("16-row attention: %d bitwise matches against two 8-row passes, exact causal DMA coverage\n",cases);
}
