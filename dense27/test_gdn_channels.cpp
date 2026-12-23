// CPU replay of the two channel partitions against the full filter and gate.
// No accelerator or SDK. Compile with -std=c++17 -O2 -ffp-contract=off.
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
#include "filters.h"
#include "gdn_filters.h"
#include "gdn_channels.inc"

namespace {
constexpr int batch=16;
struct alignas(64) Full {
    float q[batch*16384],out[batch*6144],state[30720],saved[3][30720],taps[40960];
} full;
struct alignas(64) Half {
    float left[batch*4096+16],right[batch*4352+16];
    float out[batch*3072],state[15360],saved[3][15360],taps[20480];
} side[2];
alignas(64) float raw[40960],weights[128],joined[batch*6144+32],aux[batch*96];
struct Audit {
    int taps[40],lag_in[120],lag_out[120],save[3][120];
    int filter_in[batch*40],filter_out[batch*40];
    int gate_in[batch*24],gate_out[batch*24],z[batch*24];
    int left[batch*12],right[batch*12],output[batch*24];
} audit;
enum Phase { idle, filtering, gating, joining };
Phase phase;
int pd,rows,snapshots;

int slot(const void *addr,const float *base,int count,int width) {
    const auto off=uintptr_t(addr)-uintptr_t(base),size=width*sizeof(float);
    if(off>=count*size)return -1;
    require(off%size==0,"misaligned head");
    return int(off/size);
}
void coverage(const int *items,int count){
    for(int i=0;i<count;++i)require(items[i]==1,"missing or duplicate transfer");
}
void split(float *dst,const float *src,int device,int groups) {
    for(int g=0;g<groups;++g)
        std::copy_n(src+2048*g+1024*device,1024,dst+1024*g);
}
void compare(const float *part,const float *whole,int groups) {
    for(int g=0;g<groups;++g)
        require(!std::memcmp(part+1024*g,whole+2048*g+1024*pd,4096),"split FP32 mismatch");
}
uint32_t seed=555;
template<size_t N> void init(float (&data)[N],float scale) {
    for(float &x:data) {
        seed=seed*1664525u+1013904223u;
        x=(int(seed>>16)-32768)*(scale/32768.f);
    }
}
}

static void trace(const void *addr,int bytes,bool read,int) {
    if(phase==idle)return;
    if(phase==joining) {
        require(bytes==1024,"join width");
        if(read) {
            if(int i=slot(addr,side[0].out,rows*12,256);i>=0){++audit.left[i];return;}
            int i=slot(addr,side[1].out,rows*12,256);
            require(i>=0,"join input boundary");
            ++audit.right[i];
        } else {
            int i=slot(addr,joined+16,rows*24,256);
            require(i>=0,"join output boundary");
            ++audit.output[i];
        }
        return;
    }
    auto &part=side[pd];
    if(phase==filtering && read && bytes==2048) {
        int i=slot(addr,part.taps,40,512);
        require(i>=0,"taps boundary");
        ++audit.taps[i];
        return;
    }
    require(bytes==512,"expected 128 channels");
    if(int i=slot(addr,part.left,rows*32,128);i>=0) {
        require(phase==filtering,"gate touched first projection");
        const int h=(i/32)*40+i%32;
        if(read)++audit.filter_in[h];
        else ++audit.filter_out[h];
        return;
    }
    if(int i=slot(addr,part.right,rows*34,128);i>=0) {
        int r=i/34,h=i%34;
        if(phase==filtering) {
            require(h<8,"filter touched gate, auxiliary channels or padding");
            if(read)++audit.filter_in[r*40+32+h];
            else ++audit.filter_out[r*40+32+h];
        }else{
            require(read && h>=8 && h<32,"gate read crossed channel boundary");
            ++audit.z[r*24+h-8];
        }
        return;
    }
    if(phase==gating) {
        if(read && addr==weights)return;
        int i=slot(addr,part.out,rows*24,128);
        require(i>=0,"gate output boundary");
        if(read)++audit.gate_in[i];
        else ++audit.gate_out[i];
        return;
    }
    if(int i=slot(addr,part.state,120,128);i>=0){
        if(read)++audit.lag_in[i];
        else ++audit.lag_out[i];
        return;
    }
    if(!read)for(int s=0;s<snapshots;++s){
        if(int i=slot(addr,part.saved[s],120,128);i>=0){++audit.save[s][i];return;}
    }
    throw std::runtime_error("unexpected DMA transfer");
}

static void run_case(int n,float scale,bool verify) {
    rows=n;
    snapshots=verify?rows-1:0;
    init(full.q,scale);
    init(aux,3.f);
    init(full.out,.5f);
    init(full.state,1.f);
    init(raw,1.3f);
    init(weights,2.f);
    d27_pack_filters(full.taps,raw);
    for(pd=0;pd<2;++pd) {
        auto &part=side[pd];
        d27_pack_filter_half(part.taps,raw,pd);
        std::fill_n(part.left,batch*4096+16,77.f);
        std::fill_n(part.right,batch*4352+16,88.f);
        for(int r=0;r<rows;++r) {
            split(part.left+r*4096,full.q+r*16384,pd,4);
            split(part.right+r*4352,full.q+r*16384+8192,pd,4);
            std::copy_n(aux+r*96,96,part.right+r*4352+4096);
            split(part.out+r*3072,full.out+r*6144,pd,3);
        }
        split(part.state,full.state,pd,15);
    }
    for(worker=0;worker<64;++worker)d27_filter(full.q,full.state,full.taps,rows,
        snapshots>=1?full.saved[0]:nullptr,snapshots>=2?full.saved[1]:nullptr,
        snapshots>=3?full.saved[2]:nullptr);
    for(worker=0;worker<64;++worker)d27_mixgate(full.out,weights,full.q,rows);
    for(pd=0;pd<2;++pd) {
        auto &part=side[pd];
        audit={};
        phase=filtering;
        for(worker=63;worker>=0;--worker)d27_filterh(part.left,part.right,part.state,part.taps,rows,
            snapshots>=1?part.saved[0]:nullptr,snapshots>=2?part.saved[1]:nullptr,
            snapshots>=3?part.saved[2]:nullptr);
        phase=gating;
        for(worker=63;worker>=0;--worker)d27_mixgateh(part.out,weights,part.right,rows);
        phase=idle;
        coverage(audit.taps,40);
        coverage(audit.lag_in,120);coverage(audit.lag_out,120);
        coverage(audit.filter_in,rows*40);coverage(audit.filter_out,rows*40);
        coverage(audit.z,rows*24);
        coverage(audit.gate_in,rows*24);coverage(audit.gate_out,rows*24);
        compare(part.state,full.state,15);
        for(int s=0;s<snapshots;++s) {
            coverage(audit.save[s],120);
            compare(part.saved[s],full.saved[s],15);
        }
        for(int r=0;r<rows;++r) {
            compare(part.left+r*4096,full.q+r*16384,4);
            compare(part.right+r*4352,full.q+r*16384+8192,4);
            compare(part.out+r*3072,full.out+r*6144,3);
            require(!std::memcmp(part.right+r*4352+4096,aux+r*96,96*sizeof(float)),"auxiliary output overwritten");
            for(int j=4192;j<4352;++j)require(part.right[r*4352+j]==88.f,"padding overwritten");
        }
        for(int i=0;i<16;++i)require(part.left[rows*4096+i]==77.f &&
            part.right[rows*4352+i]==88.f,"projection overrun");
    }
    std::fill_n(joined,batch*6144+32,99.f);
    phase=joining;
    for(worker=63;worker>=0;--worker)d27_gdnjoin(joined+16,side[0].out,side[1].out,rows);
    phase=idle;
    coverage(audit.left,rows*12);coverage(audit.right,rows*12);coverage(audit.output,rows*24);
    require(!std::memcmp(joined+16,full.out,rows*6144*sizeof(float)),"joined output mismatch");
    for(int i=0;i<16;++i)require(joined[i]==99.f && joined[16+rows*6144+i]==99.f,"join overrun");
}

int main() {
    int cases=0;
    for(float scale:{2.f,101.f})for(int n=1;n<=batch;++n) {
        run_case(n,scale,false);
        ++cases;
        if(n>=2 && n<=4){run_case(n,scale,true);++cases;}
    }
    std::printf("Split GDN filter, gate and join: %d bitwise matches with snapshot and DMA checks\n",cases);
}
