#include <tmmintrin.h>
#include <cstring>
#include "q4-common-pack.h"
#include <cstdio>
#include <random>
using namespace common_q4;
#ifdef D27_KERNEL_DIR
#include "check-views.inc"
#endif
int main(){
#ifdef D27_KERNEL_DIR
    check_views();
#endif
    std::mt19937 rng(1337);
    for(auto shape:std::vector<std::pair<int,int>>{{5120,96},{5120,8704},{8704,5120},{6144,5120},{5120,31040},{5120,6144},{5120,16384},{5120,1024},{32,32},{256,8},{512,256},{768,512},{5120,2048},{10240,5120}}){
        int k=shape.first,n=shape.second;
        std::vector<unsigned char> input(size_t(k/32)*n*18);
        for(auto &v:input)v=rng();
        Pack pack(input.data(),input.size(),k,n,Layout::Micro32Bank,ScaleOrder::KMajor,true);
#ifdef D27_KERNEL_DIR
        if(k==5120 && n==8704){
            Pack panel(input.data(),input.size(),k,n,Layout::Micro32Bank,ScaleOrder::KMajor,false,true);
            auto off=pack.info.scale_offset;
            if(std::memcmp(panel.bytes.data(),pack.bytes.data(),off))return 1;
            for(int c=0;c<n;++c)for(int b=0;b<160;++b){
                auto idx=((c/128)*160+b)*128+c%128;
                if(std::memcmp(panel.bytes.data()+off+2*idx,input.data()+size_t(c*160+b)*18,2))return 2;
            }
        }
#endif
        printf("K=%d N=%d roundtrip OK pack_ms=%.3f\n",k,n,pack.pack_ms);
    }
}
