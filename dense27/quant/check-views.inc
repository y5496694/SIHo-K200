// CPU-only comparison of split-source Q4 uploads with independently
// gathered GGUF rows. Include the very last row of each physical shard.
#include "d27-rows.h"
static void view_check(bool ok) {
    if(!ok)throw std::runtime_error("Dense27 Q4 view check");
}
static void check_views() {
    using Byte=unsigned char;
    using namespace common_q4;
    std::mt19937 rng(8391);
    auto data=[&](size_t n){
        std::vector<Byte> a(n);
        for(auto &v:a)v=Byte(rng());
        return a;
    };
    size_t compared=0;
    auto compare=[&](int k,int n,const std::vector<Byte> &joined,std::initializer_list<DenseSlice> parts){
        DenseGroups groups;
        view_check(groups.assemble(k,n,parts));
        std::vector<Byte> gathered(joined.size());
        groups.gather(gathered.data(),k,n);
        view_check(gathered==joined);
        D27View view{groups.base,n/32,groups.stride};
        view_check(view.valid(k,n));
        auto bad=view;
        --bad.count;view_check(!bad.valid(k,n));
        bad=view;bad.stride++;view_check(!bad.valid(k,n));
        if(!__builtin_cpu_supports("avx2"))return;
        constexpr auto layout=Layout::Micro32Bank;
        constexpr auto order=ScaleOrder::KMajor;
        Pack baseline(joined.data(),joined.size(),k,n,layout,order,false);
        Pack sliced(groups.base[0],joined.size(),k,n,layout,order,false,false,&view);
        view_check(!(uintptr_t(sliced.bytes.data())&63) && sliced.bytes.size()==joined.size() &&
                   !std::memcmp(sliced.bytes.data(),baseline.bytes.data(),joined.size()));
        compared+=joined.size();
        groups.base[n/32-1]=nullptr;
        bool rejected=false;
        try {Pack invalid(groups.base[0],joined.size(),k,n,layout,order,false,false,&view);}
        catch(const std::runtime_error &) {rejected=true;}
        view_check(rejected);
    };
    DenseGroups bad;
    view_check(!bad.assemble(5120,7168,{{nullptr,7168}}) && !bad.assemble(5120,4096,{}) &&
               !bad.assemble(8704,5120,{{nullptr,-1}}) && !bad.assemble(8704,4352,{{nullptr,4352}}));
    constexpr int L=4896,M=2880;
    {
        const auto raw=data(size_t(5120)*L*2);
        for(int pd=0;pd<2;++pd){
            std::vector<Byte> joined(size_t(5120)*L);
            for(int r=0;r<5120;++r)std::memcpy(joined.data()+r*L,raw.data()+(2*r+pd)*L,L);
            compare(8704,5120,joined,{{raw.data()+pd*L,5120}});
        }
    }
    {
        const auto q=data(size_t(16384)*M),ba=data(96*M);
        for(int pd=0;pd<2;++pd){
            const auto block=[&](int i){return DenseSlice{q.data()+M*1024*(2*i+pd),1024};};
            for(int half=0;half<2;++half){
                std::vector<Byte> joined(size_t(half?4352:4096)*M);
                for(int i=0;i<4;++i)
                    std::memcpy(joined.data()+M*1024*i,q.data()+M*1024*(8*half+2*i+pd),M*1024);
                if(half){
                    std::memcpy(joined.data()+M*4096,ba.data(),M*96);
                    compare(5120,4352,joined,{block(4),block(5),block(6),block(7),{ba.data(),96},{nullptr,160}});
                }else compare(5120,4096,joined,{block(0),block(1),block(2),block(3)});
            }
        }
    }
    {
        const auto q=data(size_t(12288)*M),k=data(1024*M),v=data(1024*M);
        for(int pd=0;pd<2;++pd){
            std::vector<Byte> joined(size_t(7168)*M);
            std::memcpy(joined.data(),q.data()+pd*6144*M,6144*M);
            std::memcpy(joined.data()+6144*M,k.data()+pd*512*M,512*M);
            std::memcpy(joined.data()+6656*M,v.data()+pd*512*M,512*M);
            compare(5120,7168,joined,
                    {{q.data()+pd*6144*M,6144},{k.data()+pd*512*M,512},{v.data()+pd*512*M,512}});
        }
    }
    std::printf("Dense27 Q4 shards verified on host, packed_bytes=%zu\n",compared);
}
