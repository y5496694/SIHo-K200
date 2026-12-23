// Guarded device comparison against the incumbent d27-quant CL path.
// No GEMM, lane, owner or other SD kernels are dispatched by this test.
#define main original_wide_main
#include "check-wide.cpp"
#undef main

namespace {
void baseline(bool on){
    check_ok(!setenv("D27_QCACHE",on?"0":"1",1),"D27_QCACHE setting");
}
double median_us(std::vector<double> &samples){
    std::sort(samples.begin(),samples.end());
    return (samples[samples.size()/2]+samples[(samples.size()-1)/2])*.5;
}
void test_cache(int pd,int repeats){
    kl::select(pd);
    kl::Buffer x(pd,128*8704*4);
    kl::CommonQ4Workspace ws;
    kl::CommonQ4ActivationLease lease;
    uint64_t gen=0;
    auto copy=[](void *dst,const void *src,size_t bytes,bool upload){
        kl::check(xpu_memcpy(dst,src,bytes,upload?XPU_HOST_TO_DEVICE:XPU_DEVICE_TO_HOST));
        kl::check(kl::wait());
    };
    std::mt19937 rng(226);
    for(int m:{64,128})for(int k:{5120,6144,8704}){
        auto before=ws.activation_statistics().quant_kernel_launches;
        int calls=0;
        auto run=[&](){
            ++gen;
            check_ok(kl::common_q4_prepare_submit(ws,pd,x.data(),k,m,gen,lease),"quant submission failed");
            kl::common_q4_prepare_complete(ws);
            ++calls;
        };
        auto readback=[&](){
            check_ok(lease.matches(pd,k,m,kl::InputType::f32,gen) && lease.chunks()==1,"lease");
            auto c=lease.chunk(0);
            check_ok(c.kp==k && c.rows==m && c.padded_rows==m && c.first==0 && c.components==1,
                     "activation shape");
            check_ok(c.values_bytes==size_t(m*k) && c.scales_bytes==size_t(m*64),"activation layout");
            Bytes raw(m*(k+64));
            copy(raw.data(),c.values,m*k,false);
            copy(raw.data()+m*k,c.scales,m*64,false);
            return raw;
        };
        Vec input(m*k),poison(m*k,-37.f);
        size_t bytes=0;
        for(int pattern=0;pattern<6;++pattern){
            for(int i=0;i<m*k;++i){
                const int j=i%k,r=i/k;
                if(pattern==0)input[i]=(i&1)?-0.f:0.f;
                if(pattern==1)input[i]=(j==k-1)?-127.f:float(i%254)-126.5f;
                if(pattern==2)input[i]=(j==k-2048)?127.f:std::nextafter(float(i%254)-126.5f,0.f);
                if(pattern==3)input[i]=j==(r*512)%k?-float(1+r):float(int(rng()%200)-100)/101.f;
                if(pattern==4)input[i]=std::ldexp(float(int(rng()%255)-127),r-80);
                if(pattern==5)input[i]=std::uniform_real_distribution<float>(-64.f,64.f)(rng);
            }
            baseline(true);
            copy(x.data(),input.data(),input.size()*4,true);
            run();const Bytes ref=readback();
            copy(x.data(),poison.data(),poison.size()*4,true);
            run();check_ok(readback()!=ref,"unchanged control");
            baseline(false);
            copy(x.data(),input.data(),input.size()*4,true);
            run();check_ok(readback()==ref,"quantized byte mismatch");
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
        check_ok(ws.activation_statistics().quant_kernel_launches-before==uint64_t(calls),"launch count");
        printf("qcache pd=%d m=%d k=%d repeats=%d ref_us=%.4f cache_us=%.4f bytes=%zu diffs=0\n",
               pd,m,k,repeats,median_us(times[0]),median_us(times[1]),bytes);
        fflush(stdout);
    }
}
}
int main(int argc,char **argv)try{
    const auto *guard=std::getenv("K200_GUARDED");
    check_ok(guard && !std::strcmp(guard,"1"),"use ./run --");
    check_ok(argc<=2,"check-qcache [repeats]");
    int repeats=argc==1?32:std::stoi(argv[1]);
    check_ok(repeats>0 && repeats<=128,"iterations");
    check_ok(!setenv("D27_REFERENCE","0",1),"D27_REFERENCE setting");
    setup();
    k200_prepare_two_pds(sdk_fill);
    for(int pd:{0,1})test_cache(pd,repeats);
    std::puts("PASS Q4 wide activations cases=12");
    return 0;
}catch(const std::exception &e){
    std::fprintf(stderr,"check-qcache: %s\n",e.what());return 1;
}
