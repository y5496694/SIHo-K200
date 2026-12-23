// Guarded device comparison of 2..8-row activation quantization. The
// baseline and the new path share one workspace and the same FP32 inputs.
#define main original_wide_main
#include "check-wide.cpp"
#undef main

namespace {
void baseline(bool on) {
    check_ok(!setenv("D27_REFERENCE",on?"1":"0",1),"D27_REFERENCE setting");
}
double median_us(std::vector<double> &samples){
    std::sort(samples.begin(),samples.end());
    return (samples[samples.size()/2]+samples[(samples.size()-1)/2])*.5;
}
void test_rows(int pd,int repeats){
    kl::select(pd);
    kl::Buffer x(pd,8*10240*4);
    kl::CommonQ4Workspace ws;
    kl::CommonQ4ActivationLease lease;
    uint64_t gen=0;
    auto copy=[](void *dst,const void *src,size_t bytes,bool upload) {
        kl::check(xpu_memcpy(dst,src,bytes,upload?XPU_HOST_TO_DEVICE:XPU_DEVICE_TO_HOST));
        kl::check(kl::wait());
    };
    std::mt19937 rng(224);
    for(int m=2;m<=8;++m)for(int k:{5120,6144,8704,10240})for(bool compact:{true,false}){
        if(compact && k>=8704)continue;
        auto before=ws.activation_statistics().quant_kernel_launches;
        int calls=0;
        auto run=[&](){
            ++gen;
            const bool ok=compact ?
                kl::common_q4_prepare_compact_submit(ws,pd,x.data(),k,m,gen,lease) :
                kl::common_q4_prepare_submit(ws,pd,x.data(),k,m,gen,lease);
            check_ok(ok,"quant submission failed");
            kl::common_q4_prepare_complete(ws);
            ++calls;
        };
        const int rows=compact?m:32;
        auto readback=[&]() {
            check_ok(lease.matches(pd,k,m,kl::InputType::f32,gen) && lease.chunks()==1,"lease");
            auto c=lease.chunk(0);
            check_ok(c.kp==k && c.rows==m && c.padded_rows==m && c.first==0 && c.components==1,
                     "activation shape");
            check_ok(c.values_bytes>=size_t(rows*k) && c.scales_bytes>=size_t(rows*64) &&
                     (static_cast<const char*>(c.values)+m*k==c.scales)==compact,"packed layout");
            Bytes raw(rows*(k+64));
            copy(raw.data(),c.values,rows*k,false);
            copy(raw.data()+rows*k,c.scales,rows*64,false);
            return raw;
        };
        Vec input(m*k),poison(m*k,-37.f);
        size_t bytes=0;
        for(int pattern=0;pattern<3;++pattern){
            for(int i=0;i<m*k;++i){
                if(pattern==0)input[i]=(i&1)?-0.f:0.f;
                if(pattern==1)input[i]=(i%k==k-1)?127.f:float(i%254)-126.5f;
                if(pattern==2)input[i]=std::uniform_real_distribution<float>(-64.f,64.f)(rng);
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
        check_ok(ws.activation_statistics().quant_kernel_launches-before==uint64_t(2*calls),"launch count");
        printf("quant pd=%d compact=%d m=%d k=%d repeats=%d ref_us=%.4f rows_us=%.4f bytes=%zu diffs=0\n",
               pd,int(compact),m,k,repeats,median_us(times[0]),median_us(times[1]),bytes);
        fflush(stdout);
    }
}
}
int main(int argc,char **argv)try{
    const auto *guard=std::getenv("K200_GUARDED");
    check_ok(guard && !std::strcmp(guard,"1"),"use ./run --");
    check_ok(argc<=2,"check-qrows [repeats]");
    int repeats=argc==1?32:std::stoi(argv[1]);
    check_ok(repeats>0 && repeats<=128,"iterations");
    check_ok(!setenv("K200_D27_COMPACT","1",1),"test settings");
    setup();
    k200_prepare_two_pds(sdk_fill);
    for(int pd:{0,1})test_rows(pd,repeats);
    std::puts("PASS Q4 activation rows cases=84");
    return 0;
}catch(const std::exception &e){
    std::fprintf(stderr,"check-qrows: %s\n",e.what());return 1;
}
