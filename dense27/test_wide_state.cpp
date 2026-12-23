// CPU-only replay. Compare a full prefill call with consecutive 8-row calls.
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
#include "filters.h"
#include "wide_state.inc"

namespace {
constexpr int maxrows=128;
constexpr int qstride=16384,ostride=6144,bstride=96;
struct alignas(64) Block {
    float q[maxrows*qstride],ba[maxrows*bstride],out[maxrows*ostride];
    float lag[30720],state[48*128*128];
};
Block ref,test;
alignas(64) float taps[40960],packed[40960],gate[128],bias[48],decay[48];
alignas(64) float ungated[maxrows*ostride];
int state_loads,state_saves;
size_t transferred;
struct Span {
    const float *p;
    int n;
    bool writable;
};
Span allowed[9];
bool tracing;
}

static void trace(const void *ptr,int bytes,bool read,int tid) {
    if(!tracing)return;
    transferred+=bytes;
    for(const auto &s:allowed) {
        const auto off=uintptr_t(ptr)-uintptr_t(s.p);
        const size_t size=size_t(s.n)*sizeof(float);
        if(off>=size)continue;
        require((read || s.writable) && size_t(bytes)<=size-off,"DMA outside requested span");
        if(s.p==test.state) {
            require(bytes==4096 && off%4096==0 && int(off/8192%64)==tid,"state tile owner");
            if(read)++state_loads;
            else ++state_saves;
        }
        return;
    }
    require(false,"DMA outside prefill buffers");
}

static void prepare(int rows) {
    static uint32_t seed=151;
    auto init=[](auto &a,float scale){
        for(float &v:a) {
            seed=seed*1664525u+1013904223u;
            v=float(int(seed>>16)-32768)*(scale/32768.f);
        }
    };
    init(ref.q,.625f);init(ref.ba,2.f);init(ref.state,.125f);init(ref.lag,.375f);
    init(bias,.5f);init(decay,.25f);init(taps,1.f);init(gate,2.f);
    for(float &d:decay)d-=.25f;
    for(int t=0;t<rows;++t) {
        ref.ba[t*bstride+t%48]=t%2?100.f:-100.f;
        ref.q[t*qstride+10240+t]=t%2?90.f:-90.f;
    }
    d27_pack_filters(packed,taps);
    std::fill_n(ref.out,maxrows*ostride,-777.f);
    test=ref;
}
enum class Mode { chunk, direct, resident };
static size_t run(Block &b,int rows,Mode mode) {
    const int width=mode==Mode::chunk?8:rows;
    const bool baseline=mode==Mode::chunk;
    state_loads=state_saves=0;
    transferred=0;
    tracing=true;
    for(int start=0;start<rows;start+=width) {
        int n=std::min(rows-start,width);
        float *q=b.q+start*qstride,*p=b.ba+start*bstride,*output=b.out+start*ostride;
        allowed[0]={q,n*qstride,true};
        allowed[1]={p,n*bstride,true};
        allowed[2]={output,n*ostride,true};
        allowed[3]={b.state,48*128*128,true};
        allowed[4]={b.lag,30720,true};
        allowed[5]={packed,40960,false};
        allowed[6]={gate,128,false};
        allowed[7]={bias,48,false};
        allowed[8]={decay,48,false};
        // Different worker ordering catches unintended inter-worker dependencies.
        auto each=[&](auto action){
            for(int j=0;j<64;++j) {
                worker=baseline?j:63-j;
                action();
            }
        };
        each([&]{d27_filter(q,b.lag,packed,n,nullptr,nullptr,nullptr);});
        each([&]{
            if(n==1)d27_decay(p,bias,decay);
            else d27_decayb(p,bias,decay,n);
        });
        each([&]{
            if(mode==Mode::resident)d27_deltaw(output,b.state,q,p,n);
            else d27_deltap(output,b.state,q,p,n);
        });
        if(baseline)std::copy_n(output,n*ostride,ungated+start*ostride);
        else require(!std::memcmp(output,ungated+start*ostride,n*ostride*4),"ungated output");
        each([&]{d27_mixgate(output,gate,q,n);});
    }
    tracing=false;
    if(!baseline){
        int transfers=48*16*(mode==Mode::resident?1:(rows+7)/8);
        require(state_loads==transfers && state_saves==transfers,"state DMA count");
        require(!std::memcmp(b.q,ref.q,sizeof(b.q)),"filter output");
        require(!std::memcmp(b.ba,ref.ba,sizeof(b.ba)),"beta and decay");
        require(!std::memcmp(b.lag,ref.lag,sizeof(b.lag)),"filter history");
        require(!std::memcmp(b.state,ref.state,sizeof(b.state)),"recurrent state");
        require(!std::memcmp(b.out,ref.out,sizeof(b.out)),"gated output");
        for(int j=0;j<rows*ostride;++j)require(std::isfinite(b.out[j]) && b.out[j]!=-777.f,"unwritten output");
    }
    return transferred;
}

int main() {
    static Block initial;
    for(int n:{9,17,63,64,65,127,128}) {
        prepare(n);
        initial=test;
        size_t chunk=run(ref,n,Mode::chunk);
        size_t direct=run(test,n,Mode::direct);
        test=initial;
        size_t resident=run(test,n,Mode::resident);
        if(n>=64)require(resident<direct && direct<chunk,"unexpected DMA volume");
        if(n==64 || n==128)
            std::printf("GDN rows=%d chunk_bytes=%zu direct_bytes=%zu resident_bytes=%zu\n",
                        n,chunk,direct,resident);
    }
    std::puts("Wide GDN: 7 lengths match 8-row prefill bit for bit including lag and state");
}
