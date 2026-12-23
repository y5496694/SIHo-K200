// Standalone only. build-vocab-test includes this after a private copy of
// mat.cpp so it can create the input scratch otherwise allocated by FFN.
#include "startup.h"
#include "gguf.h"
#include "ggml.h"
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

extern int sdk_fill(int *, int, int) asm("_Z21memset_4_byte_clusterPiii");

namespace {
constexpr int kVocab=248320,kShard=kVocab/2,kWidth=5120,kPitch=kWidth*18/32,kPad=64;
constexpr int alt[13]={10240,10240,10240,10240,10240,10240,10240,10240,10240,10240,10240,10240,1280};
using Floats=std::vector<float>;
void ensure(bool ok,const char *why){
    if(!ok)throw std::runtime_error(why);
}
std::vector<unsigned char> read_head(const char *path){
    std::unique_ptr<gguf_context,decltype(&gguf_free)> f(gguf_init_from_file(path,{true,nullptr}),gguf_free);
    ensure(bool(f),"cannot read GGUF");
    auto id=gguf_find_tensor(f.get(),"output.weight");
    ensure(id>=0 && gguf_get_tensor_type(f.get(),id)==GGML_TYPE_Q4_0,"expected Q4_0 output.weight");
    const auto *dims=gguf_get_tensor_ne(f.get(),id);
    ensure(dims[0]==kWidth && dims[1]==kVocab && dims[2]==1 && dims[3]==1 &&
           gguf_get_tensor_size(f.get(),id)==size_t(kPitch)*kVocab,"unexpected head shape");
    std::ifstream input(path,std::ios::binary);
    input.seekg(gguf_get_data_offset(f.get())+gguf_get_tensor_offset(f.get(),id));
    std::vector<unsigned char> head(size_t(kPitch)*kVocab);
    ensure(bool(input.read(reinterpret_cast<char *>(head.data()),head.size())),"short read");
    return head;
}
struct Benchmark {
    std::vector<std::unique_ptr<kl::Buffer>> buffers;
    float *x=nullptr,*scores[2]{};
    void *standard[8]{},*streamed[26]{},*alternative[26]{};
    ~Benchmark(){dense_cleanup();}
    void *allocate(int pd,size_t n){
        ensure(n>0,"empty allocation");
        auto buffer=std::make_unique<kl::Buffer>(pd,n);
        void *p=buffer->data();
        ensure(p && uintptr_t(p)%256==0,"allocation alignment");
        buffers.push_back(std::move(buffer));
        return p;
    }
    void load(const unsigned char *raw){
        auto pack=[&](int pd,int start,int count){
            auto *p=allocate(pd,dense_size(kWidth,count,false));
            ensure(dense_pack(pd,p,raw+size_t(pd*kShard+start)*kPitch,kWidth,count,false),"head packing");
            return p;
        };
        for(int pd=0;pd<2;++pd){
            for(int t=0;t<4;++t)standard[pd*4+t]=pack(pd,31040*t,31040);
            int offset=0,other=0;
            for(int t=0;t<13;++t){
                int idx=pd*13+t;
                const int n=d27_vocab::widths[t];
                streamed[idx]=pack(pd,offset,n);
                alternative[idx]=(offset==other && n==alt[t])?streamed[idx]:pack(pd,other,alt[t]);
                offset+=n;other+=alt[t];
            }
            ensure(offset==kShard && other==kShard,"invalid tile plan");
            scores[pd]=static_cast<float *>(allocate(pd,(kShard+2*kPad)*sizeof(float)))+kPad;
        }
        x=static_cast<float *>(allocate(1,kWidth*sizeof(float)));
        kl::select(0);
        states[0]->hidden=std::make_unique<kl::Buffer>(0,kWidth*8*sizeof(float));
    }
    void upload(const Floats &values){
        kl::select(1);
        kl::check(xpu_memcpy(x,values.data(),kWidth*sizeof(float),XPU_HOST_TO_DEVICE));
        kl::check(kl::wait());
    }
    void run(int which){
        kl::select(1);
        bool ok=which==0 ? dense_vocab(scores[1],scores[0],x,standard) :
                which==1 ? dense_vocab_stream(scores[1],scores[0],x,streamed) :
                           d27_vocab::project(scores[1],scores[0],x,alternative,alt);
        ensure(ok,"head projection failed");
    }
    Floats evaluate(int which){
        // A missing write or a kernel rejecting a shape must not accidentally
        // pass by leaving the previous result in the destination.
        Floats guard(kShard+2*kPad,std::numeric_limits<float>::quiet_NaN()),out(kVocab);
        const size_t bytes=guard.size()*sizeof(float);
        for(int pd=0;pd<2;++pd){
            kl::select(pd);
            kl::check(xpu_memcpy(scores[pd]-kPad,guard.data(),bytes,XPU_HOST_TO_DEVICE));
            kl::check(kl::wait());
        }
        run(which);
        for(int pd=0;pd<2;++pd){
            kl::select(pd);
            kl::check(xpu_memcpy(guard.data(),scores[pd]-kPad,bytes,XPU_DEVICE_TO_HOST));
            kl::check(kl::wait());
            for(int j=0;j<kPad;++j)ensure(std::isnan(guard[j]) &&
                std::isnan(guard[kPad+kShard+j]),"score write outside shard");
            std::copy_n(guard.data()+kPad,kShard,out.data()+pd*kShard);
        }
        for(float value:out)ensure(std::isfinite(value),"unwritten or nonfinite score");
        return out;
    }
};
struct Difference {
    int changed=0,top_changes=0;
    float max_abs=0;
    void compare(const Floats &a,const Floats &b){
        for(int i=0;i<kVocab;++i){
            changed+=std::memcmp(&a[i],&b[i],sizeof(float))!=0;
            max_abs=std::max(max_abs,std::abs(a[i]-b[i]));
        }
        top_changes+=(std::max_element(a.begin(),a.end())-a.begin())!=
                     (std::max_element(b.begin(),b.end())-b.begin());
    }
};
}

int main(int argc,char **argv)try{
    ensure(argc==2||argc==3,"usage: check-vocab Q4_0.gguf [iterations]");
    const int repeats=argc==3?std::stoi(argv[2]):30;
    ensure(repeats>0 && repeats<=1000,"iterations must be 1..1000");
    const char *guard=std::getenv("K200_GUARDED");
    ensure(guard && !std::strcmp(guard,"1"),"launch via ./run --");
    std::mt19937 rng(222);
    std::normal_distribution<float> random;
    Benchmark test;
    auto weights=read_head(argv[1]);
    k200_prepare_two_pds(sdk_fill);
    setenv("K200_D27_TP","1",1);
    test.load(weights.data());
    std::vector<unsigned char>().swap(weights);
    constexpr int cases=5;
    Difference diff[3];
    for(int sample=0;sample<cases;++sample){
        Floats x(kWidth);
        for(int i=0;i<kWidth;++i)x[i]=sample==0?(i==0?1.f:0.f):random(rng);
        test.upload(x);
        auto ref=test.evaluate(0);
        for(int variant=1;variant<=2;++variant)diff[variant].compare(ref,test.evaluate(variant));
    }
    // Exclude weight packing, input upload and readback from timings. Rotate
    // the run order so a given shape is not always measured first.
    std::vector<double> times[3];
    using Clock=std::chrono::steady_clock;
    for(int round=0;round<repeats;++round){
        for(int j=0;j<3;++j){
            const int v=(round+j)%3;
            auto t=Clock::now();
            test.run(v);
            times[v].push_back(std::chrono::duration<double,std::micro>(Clock::now()-t).count());
        }
    }
    const char *label[]={"baseline4","stream13","tail1280"};
    double baseline=0;
    for(int v=0;v<3;++v){
        auto &samples=times[v];
        std::sort(samples.begin(),samples.end());
        const double median=(samples[(repeats-1)/2]+samples[repeats/2])*.5;
        if(!v)baseline=median;
        std::printf("%s median_us=%.3f speedup=%.4fx iterations=%d logits=%d bit_mismatches=%d "
                    "max_abs=%.9g argmax_mismatches=%d\n",label[v],median,baseline/median,repeats,
                    cases*kVocab,diff[v].changed,diff[v].max_abs,diff[v].top_changes);
    }
    std::fflush(stdout);
    return diff[1].changed || diff[2].changed ? 2 : 0;
}catch(const std::exception &e){
    std::fprintf(stderr,"check-vocab: %s\n",e.what());
    return 1;
}
