#include <emmintrin.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
struct Q6KInfo { int k,n; size_t scale_offset,payload_bytes; };
static void require(bool ok) { if(!ok) throw std::runtime_error("Q6 check failed"); }
#include "fast-q6.inc"
/* insert original q6_pack here */

static void check(int k, int n, int tile=-1) {
    size_t count = size_t(k)*n;
    Q6KInfo a{k,n,count,count*5/4};
    std::vector<unsigned char> data(count/256*210);
    if(tile>=0){
        printf("gguf_tile=%d ",tile);
        require(std::fread(data.data(),1,data.size(),stdin)==data.size());
    } else {
        std::mt19937 mt(343);
        for (size_t i=0;i<data.size();i+=4) {
            uint32_t v=mt();
            std::memcpy(data.data()+i,&v,4);
        }
        // Iterate every finite binary16 scale, including signed zero and subnormals.
        for(size_t j=0; j<count/256; ++j) {
            unsigned h=j%63488;
            if(h>=31744) h+=1024;
            data[j*210+208]=h&255;
            data[j*210+209]=h>>8;
        }
    }
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    auto expected=reference_q6_pack(data.data(),data.size(),a);
    auto pivot=Clock::now();
    auto got=q6_pack(data.data(),data.size(),a);
    auto end=Clock::now();
    require(expected==got);
    printf("K=%d N=%d exact=%zu scalar_ms=%.3f sse2_ms=%.3f\n", k,n,got.size(),
        std::chrono::duration<double,std::milli>(pivot-start).count(),
        std::chrono::duration<double,std::milli>(end-pivot).count());
    if(tile>=0)return;
    data[209]=124;
    bool rejected=false;
    try { q6_pack(data.data(),data.size(),a); } catch (const std::runtime_error &) { rejected=true; }
    require(rejected);
}

int main(int argc, char **) {
    if(argc>1){
        for(int part=0;part<8;++part)check(5120,31040,part);
        return 0;
    }
    for(int k=256;k<=4096;k+=256) check(k,32);
    check(5120,96);
    check(5120,3200);
    check(5120,31040);
}
