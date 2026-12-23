#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
static void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
#define D27_TEST
#define D27_CL_ONLY
#include "test-transport.h"
#include "gdn_params.inc"

alignas(64) static float input[128*4352],ref[128*96],out[128*96+16],bias[48],scale[48];
int main(){
    std::mt19937 gen(137);
    std::uniform_real_distribution<float> sample(-9,9);
    for(auto &v:input)v=sample(gen);
    for(auto &v:bias)v=sample(gen);
    for(auto &v:scale)v=-std::abs(sample(gen));
    for(int rows:{1,2,3,4,5,6,7,8,64,128}){
        std::fill(out,out+128*96+16,-123.f);
        for(int r=0;r<rows;++r)std::memcpy(ref+r*96,input+r*4352+4096,384);
        for(worker=0;worker<64;++worker){
            if(rows==1)d27_decay(ref,bias,scale);
            else d27_decayb(ref,bias,scale,rows);
            d27_decayh(out,input,bias,scale,rows);
        }
        require(!std::memcmp(ref,out,rows*384),"beta/alpha");
        for(int i=rows*96;i<rows*96+16;++i)require(out[i]==-123,"tail");
    }
    puts("GDN beta and alpha extraction: 10 bitwise comparisons passed");
}
