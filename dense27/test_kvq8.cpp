// Test the device payload format, error bound, and all unowned bytes.
// Runs with CPU CL transport or the guarded hardware launcher.
#include "runtime.h"
#ifdef D27_TEST
#include "kv_q8.inc"
#endif
#include <cmath>
#include <random>

namespace {
using Clock=std::chrono::steady_clock;
constexpr int pad=64,limit=16384;
using Words=std::vector<unsigned>;
unsigned bits(float x){unsigned u;std::memcpy(&u,&x,4);return u;}
float value(unsigned u){float x;std::memcpy(&x,&u,4);return x;}

void test(PD &d){
    auto *work=d.f(limit*1024+2*pad);
    auto *store=static_cast<unsigned*>(d.alloc(4*(limit*288+2*pad)));
    std::mt19937 rng(1101+d.id);
    std::uniform_real_distribution<float> random(-4.25f,4.25f);
    for(auto shape:std::vector<std::array<int,3>>{
            {32,0,1},{33,0,1},{32,1,1},{32,3,2},{35,0,8},{65,1,64},{128,0,128},
            {129,1,128},{143,136,7},{513,508,5},{4095,4094,1},
            {4096,4088,8},{4111,4091,3},{7168,7040,128},
            {8191,8190,1},{8192,8064,128},{8192,8189,3},
            {8192,8191,1},{12288,12160,128},{12289,12288,1},
            {14336,14330,6},{16383,16379,4},{16384,16383,1},{16384,16256,128},
            {32,-1,2},{32,29,4},{160,0,129},{160,0,0}}){
        const int cap=shape[0],pos=shape[1],rows=shape[2],pairs=(cap+1)/2;
        const bool valid=pos>=0 && rows>0 && rows<=128 && pos+rows<=cap;
        Words live(2048*pairs+2*pad,0x7fc00002),packed(576*pairs+2*pad,0x17c0ffee);
        for(int t=0;t<pos+rows && valid;++t)for(int group=0;group<2;++group){
            const int record=4*(t/2)+group*2+t%2;
            if(t<pos){
                auto *p=packed.data()+pad+record*144;
                for(int i=0;i<16;++i)p[i]=bits(float(1+(t+i+group)%57)/512);
                for(int i=0;i<128;++i)p[16+i]=0x03070b0du*(1+i+record);
            }else{
                auto *p=live.data()+pad+record*512;
                for(int i=0;i<512;++i)p[i]=bits(random(rng));
                if(t==pos && !group){
                    std::fill_n(p,32,0);
                    std::fill_n(p+32,32,bits(-1.f));
                    // Mix an outlier with ordinary lanes in the 33-token case.
                    if(cap!=33)std::fill_n(p+64,32,0);
                    p[64]=bits(127.f);
                    p[65]=bits(.5f);p[66]=bits(-.5f);
                    p[96]=bits(1.e-38f);
                }
            }
        }
        d.copy(work,live.data(),live.size()*4);
        d.copy(store,packed.data(),packed.size()*4);
        auto run=[&](){
            LAUNCH(d,kvq8,work+pad,store+pad,pos,rows,cap);
#ifndef D27_TEST
            d.finish();
#endif
        };
        run();
        Words output(live.size()),data(packed.size());
        d.copy(output.data(),work,output.size()*4,false);
        d.copy(data.data(),store,data.size()*4,false);
        double err=0.,sum=0.;
        for(int t=0;t<pos+rows && valid;++t)for(int group=0;group<2;++group){
            const int record=4*(t/2)+group*2+t%2;
            const auto *src=data.data()+pad+record*144;
            auto *x=live.data()+pad+record*512;
            if(t>=pos)std::copy_n(src,144,packed.data()+pad+record*144);
            for(int b=0;b<16;++b){
                const float step=value(src[b]);
                if(t>=pos){
                    float peak=0;
                    for(int j=0;j<32;++j)peak=std::max(peak,std::fabs(value(x[b*32+j])));
                    require(std::fabs(step*127-peak)<=peak*1.e-6f,"Q8 scale");
                }
                for(int i=b*32;i<b*32+32;++i){
                    const int q=int((src[16+i/4]>>(8*(i%4)))&255)-128;
                    const float restored=q*step;
                    if(t>=pos){
                        const float before=value(x[i]),delta=before-restored;
                        require(q>=-127 && std::fabs(delta)<=step*.501f+1.e-30f,"Q8 error bound");
                        err+=delta*delta;sum+=before*before;
                    }
                    x[i]=bits(restored);
                }
            }
        }
        require(live==output && packed==data,"Q8 readback, inactive row, history or guard mismatch");
        const double rel=sum?std::sqrt(err/sum):0.;
        // For an isolated spike, the half-step bound above is the
        // per-lane guarantee. Keep a separate L2 bound on that workload.
        require(rel<(cap==33?.02:.01),"Q8 relative error");
#ifndef D27_TEST
        std::vector<double> sample;
        for(int i=0;i<7;++i){
            const auto start=Clock::now();
            run();
            sample.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
        }
        std::sort(sample.begin(),sample.end());
        std::printf("{\"device\":%d,\"capacity\":%d,\"pos\":%d,\"rows\":%d,\"active\":%d,\"payload_diffs\":0,\"relative_l2\":%.8g,\"median_us\":%.2f}\n",
                    d.id,cap,pos,rows,valid?(pos+rows)*1024:0,rel,sample[3]);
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
    std::puts("Block Q8 history passed 56 cases on two chips");
#endif
    return 0;
}catch(const std::exception &e){
    std::fprintf(stderr,"KV check failed %s\n",e.what());
    return 1;
}
