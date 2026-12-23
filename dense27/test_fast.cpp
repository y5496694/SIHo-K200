// Compare the production 160-channel filter and vector gate against the
// independently implemented 128-channel, single-row CPU replay.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <random>
static void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
#define D27_TEST
#define D27_CL_ONLY
#include "test-transport.h"
#include "filters.h"
#define EACH for(worker=0;worker<64;worker++)
struct alignas(64) Block {float q[16*16384],state[30720],out[16*6144];};
static Block ref,actual;
alignas(64) static float w[40960],packed[40960],snaps[3][30720],gate[128];
int main(){
    std::mt19937 gen(1924);
    auto init=[&](auto &a,float scale){for(float &x:a)x=std::uniform_real_distribution<float>(-scale,scale)(gen);};
    alignas(64) static float x[16*5120],before[16*5120],branch[16*5120],sums[16*160],norm[16*5120],expected[16*5120];
    init(w,1.1f);
    for(int n=1;n<=16;++n)for(int add=0;add<=1;++add){
        init(x,2.f);init(branch,.9f);memcpy(before,x,sizeof(x));
        for(int r=0;r<n;r++){
            if(add)EACH d27_add(before+r*5120,branch+r*5120);
            EACH d27_rms(expected+r*5120,before+r*5120,w);
        }
        EACH d27_norms(sums,x,branch,n,add);
        EACH d27_norm_apply(norm,x,w,sums,n);
        require(!memcmp(before,x,sizeof(x))&&!memcmp(expected,norm,sizeof(norm)),"residual norm mismatch");
    }
    puts("Parallel RMSNorm, with and without residual, matches 32 CPU cases");
    for(int n=1;n<=16;n++)for(int snap=0;snap<=int(n>1&&n<=4);snap++){
        init(ref.q,n%2?2.f:103.f);init(ref.state,.7f);init(ref.out,.25f);
        init(w,1.3f);init(gate,2.f);actual=ref;d27_pack_filters(packed,w);
        EACH d27_filter(actual.q,actual.state,packed,n,snap?snaps[0]:nullptr,
            snap&&n>=3?snaps[1]:nullptr,snap&&n==4?snaps[2]:nullptr);
        EACH d27_mixgate(actual.out,gate,actual.q,n);
        for(int r=0;r<n;r++){
            EACH d27_conv(ref.q+16384*r,ref.state,w);
            EACH d27_gate(ref.out+6144*r,gate,ref.q+16384*r);
            if(snap && r+1<n)require(!memcmp(snaps[r],ref.state,sizeof(ref.state)),"lag snapshot mismatch");
        }
        require(!memcmp(ref.q,actual.q,sizeof(ref.q)),"convolution mismatch");
        require(!memcmp(ref.state,actual.state,sizeof(ref.state)),"lag mismatch");
        require(!memcmp(ref.out,actual.out,sizeof(ref.out)),"gate mismatch");
    }
    puts("Vector filter and SiLU gate match all 19 CPU cases including verifier snapshots");
}
