// Offline differential test for 1 through 128 rows of the split GDN.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
#define D27_TEST
#define D27_CL_ONLY
#include "test-transport.h"
static inline void _x256_vvsub_ls(const float *a,const float *b,float *o){
    for(int i=0;i<8;++i)o[i]=a[i]-b[i];
}
#include "gdn_delta.inc"
#include "gdn_params.inc"
#include "gdn_packets.inc"
#include "gdn_packed.inc"
#include "gdn_channels.inc"

namespace {
constexpr int maxrows=128;
struct alignas(64) Data {
    float low[4096*maxrows],aux[2176*maxrows],high[4352*maxrows];
    float lag[15360],state[24*128*128],out[3072*maxrows];
};
static_assert(offsetof(Data,aux)==4096*maxrows*sizeof(float));
alignas(64) Data ref,trial;
alignas(64) float conv[20480],bias[48],rate[48],w[128],decay[96*maxrows];
alignas(64) float halves[2][3072*maxrows],joined[6144*maxrows];
std::mt19937 g(478239);
std::array<int,64> order;
template<size_t N> void fill(float (&a)[N],float amplitude,float offset=0.f){
    std::uniform_real_distribution<float> u(-amplitude,amplitude);
    for(float &v:a)v=u(g)+offset;
}
void same(const float* a,const float* b,size_t n,const char *label){
    for(size_t i=0;i<n;++i)if(!std::isfinite(a[i]) || std::memcmp(a+i,b+i,sizeof(float))){
        std::fprintf(stderr,"mismatch %s %zu %g %g\n",label,i,a[i],b[i]);
        throw std::runtime_error(label);
    }
}
template<class F> void launch(F fn){
    std::shuffle(order.begin(),order.end(),g);
    for(auto lane:order){worker=lane;fn();}
}

void replay(int n,int pd){
    fill(ref.low,2.f); fill(ref.high,1.25f); fill(ref.lag,2.f);
    fill(ref.state,0.2f); fill(ref.out,0.2f); fill(ref.aux,0.2f);
    fill(conv,.5f);fill(bias,.025f);fill(rate,.025f,-.2f);fill(w,.25f,.75f);
    const float values[]={-86.f,-85.00001f,-85.f,-84.999f,-.5f,-0.f,0.f,.5f,84.999f,85.f,85.00001f,86.f};
    for(int i=0;i<n;i++)std::copy(std::begin(values),std::end(values),ref.high+4352*i+1024);
    trial=ref;
    launch([&](){d27_filterh(ref.low,ref.high,ref.lag,conv,n,nullptr,nullptr,nullptr);});
    launch([&](){d27_decayh(decay,ref.high,bias,rate,n);});
    launch([&](){d27_deltah(ref.out,ref.state,ref.low,ref.high,decay,n,pd);});
    launch([&](){d27_mixgateh(ref.out,w,ref.high,n);});
    launch([&](){d27_npack(trial.low,trial.high,trial.lag,conv,n,nullptr,nullptr,nullptr,trial.aux,bias,rate,pd);});
    launch([&](){d27_ndelta(trial.out,trial.state,trial.low,trial.high,trial.aux,n);});
    launch([&](){d27_nfinish(trial.out,w,trial.high,n);});
    same(ref.out,trial.out,3072*maxrows,"result and tail");
    same(ref.lag,trial.lag,15360,"lag");
    same(ref.state,trial.state,24*128*128,"state");
    for(int r=0;r<n;++r){
        same(ref.low+4096*r+2048,trial.low+4096*r+2048,2048,"first values");
        same(ref.high+4352*r,trial.high+4352*r,1024,"last values");
        same(ref.high+4352*r+4096,trial.high+4352*r+4096,256,"parameters and padding");
        for(int h=0;h<8;++h){
            const auto *a=trial.aux+(r*8+h)*272;
            same(ref.low+4096*r+1024+h*128,a,128,"K");
            same(ref.low+4096*r+h*128,a+128,128,"Q");
            for(int v=0;v<3;++v){
                const int head=16*v+pd*8+h;
                same(decay+96*r+head,a+256+2*v,1,"beta");
                same(decay+96*r+head+48,a+257+2*v,1,"decay");
            }
        }
    }
    same(ref.low+4096*n,trial.low+4096*n,(maxrows-n)*4096,"low tail");
    same(ref.high+4352*n,trial.high+4352*n,(maxrows-n)*4352,"high tail");
    same(ref.aux+2176*n,trial.aux+2176*n,(maxrows-n)*2176,"aux tail");
    std::copy_n(trial.out,3072*n,halves[pd]);
}
}
int main(){
    for(int i=0;i<64;++i)order[i]=i;
    for(int n:{1,2,3,4,5,6,7,8,64,128}){
        replay(n,0);replay(n,1);
        std::fill(std::begin(joined),std::end(joined),-1000.f);
        launch([&](){d27_gdnjoin(joined,halves[0],halves[1],n);});
        for(int i=0;i<n*6;++i)same(joined+1024*i,halves[i%2]+1024*(i/2),1024,"join");
        for(int i=6144*n;i<6144*maxrows;++i)require(joined[i]==-1000.f,"join tail");
        std::printf("rows=%d both PDs exact output, state, lag, packet, join and tail\n",n);
        std::fflush(stdout);
    }
}
