// Standalone benchmark. Reuse the original GGUF reader and bitwise
// comparator without building either benchmark into the inference program.
#include "mat.cpp"
#define main original_vocab_benchmark
#include "check-vocab.cpp"
#undef main

namespace {
constexpr int variants=4;
constexpr const char *labels[variants]={"stream13","pair13","stream15","pair15"};

struct PairedBenchmark : Benchmark {
    void *paired[30]{};
    template<size_t N>
    void pack(const unsigned char *raw,void *(&head)[N*2],const int (&sizes)[N]){
        for(int pd=0;pd<2;++pd){
            int start=0;
            for(size_t i=0;i<N;++i){
                const int n=sizes[i];
                ensure(n>0 && n<=kShard-start,"bad tile range");
                auto *p=allocate(pd,dense_size(kWidth,n,false));
                ensure(dense_pack(pd,p,raw+size_t(pd*kShard+start)*kPitch,kWidth,n,false),"head packing");
                head[pd*N+i]=p;
                start+=n;
            }
            ensure(start==kShard,"invalid shard size");
        }
    }
    void load(const unsigned char *raw){
        pack(raw,streamed,d27_vocab::widths);
        pack(raw,paired,d27_vocab::pair_widths);
        for(int pd=0;pd<2;++pd)
            scores[pd]=static_cast<float *>(allocate(pd,(kShard+2*kPad)*sizeof(float)))+kPad;
        x=static_cast<float *>(allocate(1,kWidth*sizeof(float)));
        kl::select(0);
        states[0]->hidden=std::make_unique<kl::Buffer>(0,kWidth*8*sizeof(float));
    }
    void run(int mode){
        kl::select(1);
        bool ok=mode==0 ? dense_vocab_stream(scores[1],scores[0],x,streamed) :
                mode==1 ? d27_vocab::project(scores[1],scores[0],x,streamed,d27_vocab::widths,true) :
                d27_vocab::project(scores[1],scores[0],x,paired,d27_vocab::pair_widths,mode==3);
        ensure(ok,"head projection failed");
    }
    Floats evaluate(int mode){
        Floats guard(kShard+2*kPad,std::numeric_limits<float>::quiet_NaN()),out(kVocab);
        const size_t bytes=guard.size()*sizeof(float);
        for(int pd=0;pd<2;++pd){
            kl::select(pd);
            kl::check(xpu_memcpy(scores[pd]-kPad,guard.data(),bytes,XPU_HOST_TO_DEVICE));
            kl::check(kl::wait());
        }
        run(mode);
        for(int pd=0;pd<2;++pd){
            kl::select(pd);
            kl::check(xpu_memcpy(guard.data(),scores[pd]-kPad,bytes,XPU_DEVICE_TO_HOST));
            kl::check(kl::wait());
            for(int i=0;i<kPad;++i)
                ensure(std::isnan(guard[i]) && std::isnan(guard[kPad+kShard+i]),"score write outside shard");
            std::copy_n(guard.data()+kPad,kShard,out.data()+pd*kShard);
        }
        for(float value:out)ensure(std::isfinite(value),"unwritten or nonfinite score");
        return out;
    }
};
}

int main(int argc,char **argv)try{
    ensure(argc==2||argc==3,"usage: voc-bench Q4_0.gguf [iterations]");
    const int repeats=argc==3?std::stoi(argv[2]):50;
    ensure(repeats>0 && repeats<=1000,"iterations must be 1..1000");
    const char *guard=std::getenv("K200_GUARDED");
    ensure(guard && !std::strcmp(guard,"1"),"launch via ./run --");
    std::mt19937 rng(222);
    std::normal_distribution<float> random;
    PairedBenchmark test;
    auto weights=read_head(argv[1]);
    k200_prepare_two_pds(sdk_fill);
    setenv("K200_D27_TP","1",1);
    test.load(weights.data());
    std::vector<unsigned char>().swap(weights);
    constexpr int cases=8;
    Difference diff[variants];
    for(int sample=0;sample<cases;++sample){
        Floats x(kWidth);
        if(sample==0)x[0]=1.f;
        else if(sample==1)x.back()=-1.f;
        else {
            for(auto &f:x)f=random(rng);
            if(sample==2)x[kWidth/2]=500.f;
        }
        test.upload(x);
        auto ref=test.evaluate(0);
        for(int variant=1;variant<variants;++variant)diff[variant].compare(ref,test.evaluate(variant));
    }
    std::vector<double> times[variants];
    using Clock=std::chrono::steady_clock;
    for(int round=0;round<repeats;++round){
        for(int j=0;j<variants;++j){
            const int v=(round+j)%variants;
            auto t=Clock::now();
            test.run(v);
            times[v].push_back(std::chrono::duration<double,std::micro>(Clock::now()-t).count());
        }
    }
    for(int pd=0;pd<2;++pd){
        auto stats=kl::common_q4_pair_statistics(states[pd]->q);
        std::printf("PD%d pairs=%zu declined=%zu l3_partial_bytes=%zu\n",
                    pd,stats.calls,stats.declined,stats.l3_partial_bytes);
        ensure(stats.calls==size_t(7*(repeats+cases)) && !stats.declined,"missing pair submissions");
    }
    double baseline=0;
    bool different=false;
    for(int v=0;v<variants;++v){
        auto &samples=times[v];
        std::sort(samples.begin(),samples.end());
        const double median=(samples[(repeats-1)/2]+samples[repeats/2])*.5;
        if(!v)baseline=median;
        std::printf("%s median_us=%.3f speedup=%.4fx iterations=%d logits=%d bit_mismatches=%d "
                    "max_abs=%.9g argmax_mismatches=%d\n",labels[v],median,baseline/median,repeats,
                    cases*kVocab,diff[v].changed,diff[v].max_abs,diff[v].top_changes);
        different|=diff[v].changed!=0;
    }
    std::fflush(stdout);
    return different?2:0;
}catch(const std::exception &e){
    std::fprintf(stderr,"check-vocab-tuned: %s\n",e.what());
    return 1;
}
