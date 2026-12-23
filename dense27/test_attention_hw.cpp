// Guarded device test. Use a single ordinary model plus two additional
// attention layers so each chip serves once as the residual owner.
#include "model.h"
#include <random>
#include <cmath>
#include <limits>
using Clock=std::chrono::steady_clock;
int main(int argc,char **argv)try{
    require(argc==2 && getenv("K200_GUARDED") && !std::strcmp(getenv("K200_GUARDED"),"1"),"use ./run");
    setenv("K200_D27_COMPACT","1",1);
    k200_prepare_two_pds(sdk_fill);
    constexpr int context=4096;
    Model model(argv[1],context,32,true,false,8,true,0,true,false);
    GGUF f(argv[1]);
    std::mt19937 rng(37);
    std::vector<float> x(5120*8),kv(context*2048),half(context*1024);
    for(auto *a:{&x,&kv})for(float &v:*a)v=std::uniform_real_distribution<float>(-.75f,.75f)(rng);
    for(int j=0;j<2;++j){
        const int i=j*32+3;
        auto &d=model.pd[j];
        auto &w=model.tmp[j];
        auto &layer=model.layers[i];
        Layer extra{};
        model.load_attention_halves(f,extra,"blk."+std::to_string(i)+".");
        d.copy(w.norm,x.data(),x.size()*4);
        d.copy(layer.kv,kv.data(),kv.size()*4);
        for(int b=0;b<2;++b){
            for(int t=0;t<context;++t)for(int g=0;g<2;++g)
                std::memcpy(half.data()+((t/2)*4+g*2+(t&1))*512,kv.data()+2048*t+1024*b+512*g,2048);
            model.pd[b].copy(extra.half[b].kv,half.data(),half.size()*4);
        }
        for(int n=1;n<=8;++n)for(int pos:{0,512,context-n}){
            std::vector<float> ref(n*6144),ans(ref.size());
            auto trial=[&](bool split,std::vector<float> &output){
                auto run=[&](){
                    if(split)model.attention_halves(d,extra,pos,n);
                    else model.local_attention(d,w,layer,i,pos,n,false);
                    d.finish();
                };
                std::fill(output.begin(),output.end(),std::numeric_limits<float>::quiet_NaN());
                d.copy(w.out,output.data(),output.size()*4);
                run();
                d.copy(output.data(),w.out,output.size()*4,false);
                auto begin=Clock::now();
                for(int r=0;r<5;++r)run();
                auto us=std::chrono::duration<double,std::micro>(Clock::now()-begin).count()/5;
                return us;
            };
            double before=trial(false,ref),after=trial(true,ans);
            size_t diffs=0;
            for(size_t k=0;k<ref.size();++k)if(!std::isfinite(ref[k])||std::memcmp(&ref[k],&ans[k],4))++diffs;
            printf("owner=%d rows=%d pos=%d local_us=%.3f split_us=%.3f diffs=%zu\n",j,n,pos,before,after,diffs);
            fflush(stdout);
            require(!diffs,"split attention mismatch");
        }
    }
    return 0;
}catch(const std::exception &e){
    fprintf(stderr,"%s\n",e.what());return 1;
}
