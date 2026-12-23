// Offline only. Run in dense27 with
// g++ -O2 -std=c++17 -ffp-contract=off test_attnb.cpp -o build/test_attnb && build/test_attnb
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

static void require(bool ok,const char *msg) { if(!ok)throw std::runtime_error(msg); }
static void trace(const void *addr,int bytes,bool read,int worker);
#define D27_TEST
#define D27_CL_ONLY
#define D27_DMA_TRACE trace
#include "test-transport.h"

// Keep the former [K0..K3,V0..V3] layout for the independent baseline.
alignas(64) static float qg[16*12288],kv[4096*2048],paired[4096*2048],out[16*6144],reference[16*6144];
alignas(64) static float rope_q[12288],weight[256];
static int rows,pos,writes[16*24],reads[16*24],loads[64],expected[64][2],work[64];
static bool rope,batching;
static int stores;

static void trace(const void *addr,int bytes,bool read,int worker) {
    if(rope) {
        if(!read && worker>=24) {
            require(bytes==2048 && addr==paired+pos*2048+(worker-24)*512,"misplaced K/V write");
            ++stores;
        }
        return;
    }
    if(read) {
        require(bytes==2048,"expected paired DMA");
        uintptr_t off=uintptr_t(addr)-uintptr_t(qg);
        if(off<rows*12288*sizeof(float)) {
            require(off%2048==0 && ++reads[off/2048]==1,"invalid query and gate read");
            return;
        }
        off=uintptr_t(addr)-uintptr_t(paired);
        require(off%2048==0 && off<(pos+rows)*2048*sizeof(float),"read over cache boundary");
        int group=batching?worker/16:worker/6;
        require(int((off/2048)%4)==group,"wrong K/V group");
        ++loads[worker];
    } else {
        require(bytes==1024,"wrong output size");
        require(uintptr_t(addr)-uintptr_t(out)<rows*6144*sizeof(float),"output overrun");
        int i=static_cast<const float*>(addr)-out;
        require(i%256==0 && ++writes[i/256]==1,"overlapping output heads");
        int r=i/6144;
        work[worker]+=pos+1+r;
        expected[worker][r/8]=std::max(expected[worker][r/8],pos+1+r);
    }
}

// With identical input vectors and norm weights the first four query heads
// equal the corresponding RoPE keys. Values must pass through unchanged.
static void check_rope(int start) {
    pos=start;rope=true;stores=0;
    float *old=kv+pos*2048;
    for(int g=0;g<4;++g)std::copy_n(old+g*256,256,rope_q+g*512);
    for(worker=0;worker<64;++worker)d27_rope(rope_q,paired,old,old+1024,weight,weight,pos);
    require(stores==4,"missing K/V write");
    for(int g=0;g<4;++g) {
        const float *pair=paired+pos*2048+g*512;
        require(!std::memcmp(pair,rope_q+g*512,1024),"RoPE key mismatch");
        require(!std::memcmp(pair+256,old+1024+g*256,1024),"RoPE value mismatch");
        std::copy_n(rope_q+g*512,256,old+256*g);
    }
    rope=false;
}

// Former single-row kernel, including both exponentials and both multiplies.
static void baseline() {
    for(int id=0;id<rows*24;++id) {
        const float *q=qg+id*512;
        float *sum=reference+id*256;
        std::fill_n(sum,256,0.f);
        float high=-3.e38f,total=0.f;
        for(int t=0;t<=pos+id/24;++t) {
            const float *k=kv+t*2048+(id%24)/6*256;
            float score=d27_dot(q,k,256)*.0625f;
            float maxi=score>high?score:high;
            float a=d27_exp(high-maxi),b=d27_exp(score-maxi);
            total=total*a+b;
            high=maxi;
            for(int i=0;i<256;++i)sum[i]=a*sum[i]+b*k[1024+i];
        }
        float scale=1.f/total;
        for(int i=0;i<256;++i)sum[i]=sum[i]*scale*d27_sigmoid(q[256+i]);
    }
}
static void compare(bool batch) {
    batching=batch;
    std::fill_n(writes,rows*24,0);
    std::fill_n(reads,rows*24,0);
    std::memset(expected,0,sizeof(expected));
    std::fill_n(loads,64,0);
    std::fill_n(work,64,0);
    for(worker=0;worker<64;++worker) {
        if(batch)d27_attnb(out,qg,paired,pos,rows);
        else for(int j=0;j<rows;++j)d27_attn(out+j*6144,qg+j*12288,paired,pos+j);
    }
    for(int i=0;i<rows*24;++i)require(reads[i]==1 && writes[i]==1,"missing query or output head");
    require(std::memcmp(reference,out,rows*6144*sizeof(float))==0,"FP32 mismatch");
    for(int i=0;i<64;++i) {
        int demand=batch?expected[i][0]+expected[i][1]:work[i];
        require(loads[i]==demand,"missing or duplicated K/V read");
        if(batch && rows==8)require(work[i]==3*pos+13 || work[i]==3*pos+14,"unbalanced causal lengths");
    }
}
int main() {
    uint32_t state=17;
    auto next=[&](){state=state*1664525u+1013904223u;return (int(state>>16)-32768)/16384.f;};
    for(float &v:kv)v=next();
    for(float &v:weight)v=next();
    for(int t=0;t<4096;++t)for(int g=0;g<4;++g) {
        float *pair=paired+t*2048+g*512;
        std::copy_n(kv+t*2048+g*256,256,pair);
        std::copy_n(kv+t*2048+1024+g*256,256,pair+256);
    }
    for(int t:{0,31,2047,4095})check_rope(t);
    for(float &v:qg)v=next();
    for(int r=0;r<16;++r) {
        std::fill_n(qg+r*12288,256,0.f);  // tied logits
        for(int i=0;i<256;++i)qg[r*12288+512+i]*=256.f; // exp underflow
    }
    int cases=0;
    for(int start:{0,31,4096})for(int n=1;n<=16;++n) {
        if(start==4096 && n>4 && n!=8)continue;
        pos=start==4096?4096-n:start;rows=n;
        baseline();
        compare(false);
        compare(true);
        ++cases;
    }
    std::printf("%d cases passed: single and batched FP32 outputs match bit for bit\n",cases);
}
