// Differential test for dense27 BF16 history. No target graph is needed.
#include "runtime.h"
#ifdef D27_TEST
#include "kv_bf16.inc"
#endif
#include <random>
namespace {
constexpr int pad=64,limit=14336;
using Words=std::vector<unsigned>;
unsigned reference(unsigned bits){
    unsigned h=bits>>16,u=bits&65535;
    if((h&32767)>32640 || ((h&32767)==32640 && u))return h|64;
    return h+unsigned(u>32768 || (u==32768 && (h&1)));
}
void test(PD &d){
    auto *work=d.f(limit*1024+2*pad);
    auto *store=static_cast<unsigned*>(d.alloc(4*(limit*512+2*pad)));
    std::mt19937 rng(888+d.id);
    for(auto shape:std::vector<std::array<int,3>>{
            {32,0,1},{32,1,1},{32,3,2},{35,0,8},{65,1,64},{128,0,128},
            {129,1,128},{143,136,7},{513,508,5},{4095,4094,1},
            {4096,4088,8},{4111,4091,3},{7168,7040,128},
            {8191,8190,1},{8192,8064,128},{8192,8189,3},
            {8192,8191,1},{9216,9088,128},{12288,12285,3},{12289,12288,1},
            {14335,14332,3},{14336,14208,128},{14336,14335,1},{32,-1,2},{32,29,4},{160,0,129}}){
        int cap=shape[0],pos=shape[1],rows=shape[2],stride=(cap+1)/2;
        Words live(2048*stride+2*pad),packed(1024*stride+2*pad);
        for(auto &v:live)v=rng();
        for(auto &v:packed)v=rng();
        // Include ties at both even and odd mantissas, nonfinite and subnormal values.
        const unsigned edges[]={0u,0x80000000u,0x7f800000u,0xff800000u,0x7f800001u,0x7fffffffu,
            0xffc01234u,0x00008000u,0x00018000u,0x3f808000u,0x3f818000u,0x3f808001u};
        if(pos>=0 && pos<cap)
            std::copy(std::begin(edges),std::end(edges),live.begin()+pad+((pos/2)*4+pos%2)*512);
        d.copy(work,live.data(),live.size()*4);
        d.copy(store,packed.data(),packed.size()*4);
        const bool valid=pos>=0 && rows<=128 && pos+rows<=cap;
        if(valid)for(int time=0;time<pos+rows;++time)for(int group=0;group<2;++group){
            int rec=4*(time/2)+2*group+time%2;
            auto *chunk=live.data()+pad+rec*512;
            auto *to=packed.data()+pad+rec*256;
            for(int i=0;i<512;++i){
                const unsigned saved=to[i/2]>>(16*(i&1));
                const unsigned v=time<pos?saved&65535:reference(chunk[i]);
                if(time>=pos){
                    if(!(i&1))to[i/2]=v;
                    else to[i/2]|=v<<16;
                }
                chunk[i]=v<<16;
            }
        }
        auto run=[&](){
            LAUNCH(d,kvbf,work+pad,store+pad,pos,rows,cap);
#ifndef D27_TEST
            d.finish();
#endif
        };
        run();
        Words output(live.size()),data(packed.size());
        d.copy(output.data(),work,live.size()*4,false);
        d.copy(data.data(),store,packed.size()*4,false);
        require(output==live && data==packed,"BF16 conversion, inactive row or canary mismatch");
#ifndef D27_TEST
        std::vector<double> sample;
        for(int i=0;i<7;++i){
            auto start=std::chrono::steady_clock::now();
            run();
            sample.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());
        }
        std::sort(sample.begin(),sample.end());
        std::printf("{\"device\":%d,\"capacity\":%d,\"pos\":%d,\"rows\":%d,\"active\":%d,\"diffs\":0,\"median_us\":%.2f}\n",
                    d.id,cap,pos,rows,valid?(pos+rows)*1024:0,sample[3]);
        std::fflush(stdout);
#endif
    }
}
}
int main()try{
#ifndef D27_TEST
    const auto *guard=std::getenv("K200_GUARDED");
    require(guard && !std::strcmp(guard,"1"),"use guarded launcher");
    k200_prepare_two_pds(sdk_fill);
#endif
    for(int pd:{0,1}){
        PD d(pd);
        test(d);
    }
#ifdef D27_TEST
    std::puts("BF16 history passed 52 cases on two chips");
#endif
    return 0;
}catch(const std::exception &e){
    std::fprintf(stderr,"KV check failed %s\n",e.what());
    return 1;
}
