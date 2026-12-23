// Guarded single-row CL preparation test, no matrix products.
// Check both signed code planes, padding, 1024-byte tail and all parameters.
#define main original_wide_main
#include "check-wide.cpp"
#undef main

namespace {
void baseline(bool on){
    check_ok(!setenv("D27_QSINGLE",on?"0":"1",1),"D27_QSINGLE setting");
}
double median_us(std::vector<double> &samples){
    std::sort(samples.begin(),samples.end());
    return (samples[samples.size()/2]+samples[(samples.size()-1)/2])*.5;
}
void test_single(int pd,int repeats){
    kl::select(pd);
    kl::Buffer x(pd,10240*4);
    kl::CommonQ4Workspace ws;
    kl::CommonQ4ActivationLease lease;
    uint64_t gen=0;
    auto copy=[](void *dst,const void *src,size_t bytes,bool upload){
        kl::check(xpu_memcpy(dst,src,bytes,upload?XPU_HOST_TO_DEVICE:XPU_DEVICE_TO_HOST));
        kl::check(kl::wait());
    };
    std::mt19937 rng(225+pd);
    for(int k:{10240,5120,8704,6144}){
        auto before=ws.activation_statistics().quant_kernel_launches;
        int calls=0;
        auto run=[&](){
            ++gen;
            check_ok(kl::common_q4_prepare_submit(ws,pd,x.data(),k,1,gen,lease),"quant submission failed");
            kl::common_q4_prepare_complete(ws);
            ++calls;
        };
        auto readback=[&](){
            check_ok(lease.matches(pd,k,1,kl::InputType::f32,gen) && lease.chunks()==1,"lease");
            auto c=lease.chunk(0);
            check_ok(c.kp==k && c.rows==1 && c.padded_rows==1 && c.first==0 && c.components==2,
                     "activation shape");
            const int bytes=4*k+1024;
            check_ok(c.values_bytes==size_t(bytes) && c.scales_bytes==64,"activation layout");
            Bytes raw(bytes+64);
            copy(raw.data(),c.values,bytes,false);
            copy(raw.data()+bytes,c.scales,64,false);
            for(int i=32;i<4*k;i+=64)for(int j=0;j<32;++j)check_ok(!raw[i+j],"code padding");
            for(int i=4*k;i<bytes;++i)check_ok(!raw[i],"moving zero tail");
            for(int i=bytes+16;i<bytes+64;++i)check_ok(!raw[i],"scale padding");
            return raw;
        };
        Vec input(k),poison(k,-37.f),seen(k);
        size_t bytes=0;
        for(int pattern=0;pattern<12;++pattern){
            for(int j=0;j<k;++j){
                float v=0;
                if(pattern==0)v=(j&1)?-0.f:0.f;
                if(pattern==1)v=j==k-1?-127.f:float(j%254)-126.5f;
                if(pattern==2)v=j==k/2?-1.f:float(int(rng()%200)-100)/101.f;
                if(pattern==3)v=float(j%255)-127.f;
                if(pattern==4)v=(j%16==0?-1.f:1.f)*1e-12f;
                if(pattern==5)v=std::ldexp(float(int(rng()%255)-127),j%128-80);
                if(pattern==6)v=j==0?127.f:std::nextafter(float(j%254)-126.5f,j%3?0.f:1000.f);
                if(pattern>6)v=std::uniform_real_distribution<float>(-64.f,64.f)(rng);
                input[j]=v;
            }
            baseline(true);
            copy(x.data(),input.data(),k*4,true);
            run();const Bytes ref=readback();
            copy(x.data(),poison.data(),k*4,true);
            run();check_ok(readback()!=ref,"unchanged control");
            baseline(false);
            copy(x.data(),input.data(),k*4,true);
            run();check_ok(readback()==ref,"quantized byte mismatch");
            copy(seen.data(),x.data(),k*4,false);
            check_ok(!std::memcmp(seen.data(),input.data(),k*4),"source changed");
            bytes+=ref.size();
        }
        std::vector<double> times[2];
        for(int i=0;i<repeats;++i)for(int j=0;j<2;++j){
            int mode=(i+j)&1;baseline(mode==0);
            const auto start=std::chrono::steady_clock::now();
            run();
            const auto elapsed=std::chrono::steady_clock::now()-start;
            times[mode].push_back(std::chrono::duration<double,std::micro>(elapsed).count());
        }
        check_ok(ws.activation_statistics().quant_kernel_launches-before==uint64_t(3*calls),"launch count");
        check_ok(ws.statistics().calls==0 && ws.mac_statistics().baseline_sd_calls==0 &&
                 ws.mac_statistics().stream_sd_calls==0,"unexpected matrix product");
        printf("qsingle pd=%d m=1 k=%d repeats=%d ref_us=%.4f single_us=%.4f bytes=%zu diffs=0 sd_calls=0\n",
               pd,k,repeats,median_us(times[0]),median_us(times[1]),bytes);
        fflush(stdout);
    }
}
}
int main(int argc,char **argv)try{
    const auto *guard=std::getenv("K200_GUARDED");
    check_ok(guard && !std::strcmp(guard,"1"),"use ./run --");
    check_ok(argc<=2,"check-qsingle [repeats]");
    int repeats=argc==1?64:std::stoi(argv[1]);
    check_ok(repeats>0 && repeats<=128,"iterations");
    check_ok(!setenv("D27_REFERENCE","0",1),"D27_REFERENCE setting");
    setup();
    k200_prepare_two_pds(sdk_fill);
    for(int pd:{0,1})test_single(pd,repeats);
    std::puts("PASS Q4 single-row activations cases=8");
    return 0;
}catch(const std::exception &e){
    std::fprintf(stderr,"check-qsingle: %s\n",e.what());return 1;
}
