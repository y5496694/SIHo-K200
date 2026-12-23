// CPU replay of the draft cache kernels against the single-row RMS and RoPE paths.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

static void require(bool ok,const char *why){if(!ok)throw std::runtime_error(why);}
static void trace(const void *p,int bytes,bool read,int tid);
#define D27_TEST
#define D27_CL_ONLY
#define D27_DMA_TRACE trace
#include "test-transport.h"
#include "mtp_cache.inc"

namespace {
constexpr int max_rows=128,context=4096;
alignas(64) float emb[max_rows*5120],prev[max_rows*5120],ew[5120],hw[5120];
alignas(64) float joined[max_rows*10240+32],ref_join[max_rows*10240];
alignas(64) float packed[max_rows*8192],kw[256],cache[context*2048+32],ref_cache[context*2048];
float *const out=joined+16,*const kv=cache+16;
enum Phase {idle,concat,append,invalid};
Phase phase;
int rows,pos,pitch;
struct Audit {
    int reads[2][max_rows*5],weights[2][5],joined[max_rows*10];
    int key_weights[64],kv_inputs[max_rows*8],kv_outputs[max_rows*4];
};
Audit audit;

int slot(const void *p,const float *base,int n,int width) {
    auto delta=uintptr_t(p)-uintptr_t(base),stride=width*sizeof(float);
    if(delta>=n*stride)return -1;
    require(delta%stride==0,"unaligned transfer");
    return int(delta/stride);
}
}

static void trace(const void *p,int bytes,bool read,int tid){
    if(phase==idle)return;
    require(phase!=invalid,"transfer on invalid batch");
    if(phase==concat){
        require(bytes==4096,"RMS chunk size");
        if(read){
            for(int j=0;j<2;++j){
                int i=slot(p,j?prev:emb,rows*5,1024);
                if(i>=0){++audit.reads[j][i];return;}
                i=slot(p,j?hw:ew,5,1024);
                if(i>=0){++audit.weights[j][i];return;}
            }
            throw std::runtime_error("RMS input overrun");
        }
        int i=slot(p,out,rows*10,1024);
        require(i>=0 && ++audit.joined[i]==1,"RMS output overrun or overlap");
    }else if(read){
        require(bytes==1024,"draft K/V input size");
        if(p==kw){++audit.key_weights[tid];return;}
        const int step=pitch/256;
        int i=slot(p,packed,rows*step,256);
        require(i>=0 && i%step>=step-8,"invalid draft K/V source");
        ++audit.kv_inputs[(i/step)*8+i%step-(step-8)];
    }else{
        int i=slot(p,kv+pos*2048,rows*4,512);
        require(bytes==2048 && i>=0 && ++audit.kv_outputs[i]==1,"draft cache overrun or overlap");
    }
}

static void check_concat(int n){
    rows=n;
    worker=0;
    for(int r=0;r<n;++r){
        d27_rms(ref_join+r*10240,emb+r*5120,ew);
        d27_rms(ref_join+r*10240+5120,prev+r*5120,hw);
    }
    std::fill_n(joined,n*10240+32,81.f);
    audit={};
    phase=concat;
    for(worker=63;worker>=0;--worker)d27_mtpcat(out,emb,prev,ew,hw,n);
    phase=idle;
    for(int j=0;j<2;++j){
        for(int i=0;i<n*5;++i)require(audit.reads[j][i]==2,"RMS input coverage");
        for(int i=0;i<5;++i)require(audit.weights[j][i]==n,"RMS weight coverage");
    }
    for(int i=0;i<n*10;++i)require(audit.joined[i]==1,"missing joined chunk");
    for(int i=0;i<16;++i)require(joined[i]==81.f && out[n*10240+i]==81.f,"RMS guard");
    require(!std::memcmp(out,ref_join,n*10240*4),"RMS order or output differs");
}
static void check_cache(int start,int n){
    pos=start;rows=n;
    for(int r=0;r<n;++r){
        const auto *key=packed+(r+1)*pitch-2048;
        // Workers 24..27 in d27_rope only read K, V and the K norm.
        for(worker=24;worker<28;++worker)
            d27_rope(nullptr,ref_cache,key,key+1024,nullptr,kw,pos+r);
    }
    auto *dest=kv+pos*2048;
    std::fill_n(dest-16,n*2048+32,91.f);
    audit={};
    phase=append;
    for(worker=63;worker>=0;--worker)d27_mtpkv(kv,packed,kw,pos,n,pitch);
    phase=idle;
    for(int i=0;i<64;++i)require(audit.key_weights[i]==int((i%16)*4+i/16<4*n),"K norm coverage");
    for(int i=0;i<n*8;++i)require(audit.kv_inputs[i]==1,"K or V input coverage");
    for(int i=0;i<n*4;++i)require(audit.kv_outputs[i]==1,"missing draft K/V pair");
    for(int i=0;i<16;++i)require(dest[i-16]==91.f && dest[n*2048+i]==91.f,"cache guard");
    require(!std::memcmp(dest,ref_cache+pos*2048,n*2048*4),"draft KV differs from single-row RoPE");
}

int main(){
    uint32_t seed=8191;
    auto fill=[&](auto &a){for(auto &v:a){seed=seed*1664525u+1013904223u;v=(int(seed>>16)-32768)/21504.f;}};
    fill(emb);fill(prev);fill(ew);fill(hw);fill(packed);fill(kw);
    std::fill_n(prev,5120,0.f);
    std::fill_n(packed+6144,256,0.f);
    int widths=0,cases=0;
    for(int n:{1,2,3,4,5,6,7,8,15,16,17,31,32,33,63,64,65,127,128}){
        check_concat(n);++widths;
        for(int start:{0,1,127,128,129,context-n-1,context-n}){
            for(int width:{2048,8192}){pitch=width;check_cache(start,n);++cases;}
        }
    }
    phase=invalid;
    for(int n:{-1,0,129})for(worker=0;worker<64;++worker){
        d27_mtpcat(out,emb,prev,ew,hw,n);
        d27_mtpkv(kv,packed,kw,0,n,2048);
        d27_mtpkv(kv,packed,kw,0,1,6144);
    }
    std::printf("Draft cache RMS and RoPE passed %d widths and %d cache windows, exact FP32 and DMA coverage\n",widths,cases);
}
