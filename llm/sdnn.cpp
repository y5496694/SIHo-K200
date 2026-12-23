// Qwen4 KO-Gate Q6_K vocabulary projection for one KL1 board.
// Keep the station's tested SDNN partition geometry. Each physical PD owns
// two independent 62,080-row banks and receives the activation only once.
#include "pack.h"
#include "ko_q6_head_sdnn_wide-image.h"
#include "gguf.h"
#include "llama.h"
#include <xpu/runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>

extern "C" {
int k200_q6_head_attach(int (*)(const float *,float *,int));
void k200_cpu_single_set(bool);
void k200_short_m_set(bool);
void k200_hc_vectors_set(int);
void k200_routed_pair_set(bool);
void k200_q8_k_avx2_set(bool);
void k200_q4_k_route_pair_set(bool);
void k200_q4_k_dense_pair_set(bool);
void k200_delta_short_set(bool);
void k200_delta_row_avx2_set(bool);
void k200_qsa_avx2_set(bool);
void k200_parallel_topk_set(bool);
}

namespace {
using namespace q6_head;
constexpr int chips=2, banks=2, cols=3;
constexpr int padding=64, pitch=part_rows+2*padding;
constexpr int activation_bytes=groups*32+blocks*sizeof(float);
constexpr float sentinel=-917304.0f;
constexpr int samples[]={0,31,32,127,128,part_rows/2,part_rows-2,part_rows-1};
static_assert(chips*banks*part_rows==n && part_rows==62080 && k==2048);
static_assert(pitch*sizeof(float)%256==0 && activation_bytes==4128 && sizeof(void*)==8);

void require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
void check(int code,const char *what) {
    if (code) throw std::runtime_error(std::string(what)+" XRE "+std::to_string(code));
}

struct Chip {
    int id=-1;
    void *codes[banks]{}, *scales[banks]{}, *input=nullptr;
    float *output=nullptr;
    XPUFunc program=nullptr;
    std::vector<void *> allocations;
    std::vector<float> readback;
    std::array<std::array<std::array<block_q6_K,blocks>,std::size(samples)>,banks> reference;

    Chip()=default;
    Chip(const Chip &)=delete;
    ~Chip() {
        if (id<0) return;
        if (xpu_set_device(id) || xpu_wait()) {
            std::fprintf(stderr,"SDNN PD%d failed to drain\n",id);
            return;
        }
        for (auto i=allocations.rbegin(); i!=allocations.rend(); ++i)
            if (xpu_free(*i)) std::fprintf(stderr,"SDNN PD%d release error\n",id);
    }

    void *reserve(size_t bytes,const void *data=nullptr) {
        void *p=nullptr;
        check(xpu_malloc(&p,bytes,XPU_MEM_MAIN),"allocate");
        require(p,"missing XRE allocation");
        allocations.push_back(p);
        require(reinterpret_cast<uintptr_t>(p)%256==0,"unaligned HBM");
        if (data) {
            check(xpu_memcpy(p,data,bytes,XPU_HOST_TO_DEVICE),"upload");
            check(xpu_wait(),"upload wait");
        }
        return p;
    }

    void prepare(int index,std::ifstream &file) {
        id=index;
        check(xpu_set_device(id),"select PD");
        uint64_t model=0;
        check(xpu_device_get_attr(&model,XPUATTR_MODEL,id),"model");
        require(model==K200,"expected KL1 K200");
        for (int bank=0; bank<banks; ++bank) {
            std::vector<block_q6_K> raw(size_t(part_rows)*blocks);
            const auto bytes=part_rows*raw_row_bytes;
            require(bool(file.read(reinterpret_cast<char*>(raw.data()),bytes)),"short output.weight");
            auto packed=pack(raw.data(),bytes,part_rows);
            codes[bank]=reserve(packed.weights.size(),packed.weights.data());
            scales[bank]=reserve(packed.scales.size()*sizeof(float),packed.scales.data());
            for (size_t i=0;i<std::size(samples);++i)
                std::copy_n(raw.data()+samples[i]*blocks,blocks,reference[bank][i].begin());
        }
        input=reserve(activation_bytes*cols);
        readback.resize(banks*cols*pitch,sentinel);
        for (int i=0;i<banks*cols;++i)
            std::fill_n(readback.data()+i*pitch+padding,part_rows,std::numeric_limits<float>::quiet_NaN());
        output=static_cast<float *>(reserve(readback.size()*sizeof(float),readback.data()));
        auto image=reserve(sizeof(ko_q6_head_sdnn_wide_image),ko_q6_head_sdnn_wide_image);
        check(xpu_create_sd_func(&program,reinterpret_cast<uintptr_t>(image),
              sizeof(ko_q6_head_sdnn_wide_image),0,0,0,ko_q6_head_sdnn_wide_entry,true),"SDNN kernel");
        require(program,"empty SDNN handle");
    }

    void launch(const unsigned char *packet,int columns) {
        check(xpu_set_device(id),"select PD");
        check(xpu_memcpy(input,packet,columns*activation_bytes,XPU_HOST_TO_DEVICE),"input");
        check(xpu_wait(),"input wait");
        for (int col=0;col<columns;++col) {
            auto x=static_cast<unsigned char *>(input)+col*activation_bytes;
            for (int bank=0;bank<banks;++bank) {
                auto y=output+(col*banks+bank)*pitch+padding;
                size_t offset=0;
                auto arg=[&](auto v) {
                    check(xpu_launch_argument_set(&v,sizeof(v),offset),"kernel parameter");
                    offset+=sizeof(v);
                };
                arg(y); arg(codes[bank]); arg(x); arg(k); arg(part_rows);
                arg(scales[bank]); arg(x+groups*32);
                require(offset==48,"SDNN launch ABI");
                check(xpu_launch_config(4,8,nullptr),"configure");
                check(xpu_launch_async(program),"launch");
            }
        }
    }

    void receive(float *dest,int columns,const std::array<block_q8_K,blocks> *q8,bool first) {
        check(xpu_set_device(id),"select PD");
        check(xpu_wait(),"SDNN wait");
        check(xpu_memcpy(readback.data(),output,columns*banks*pitch*sizeof(float),XPU_DEVICE_TO_HOST),"logits");
        check(xpu_wait(),"logits wait");
        float maximum=0;
        for (int col=0;col<columns;++col) for (int bank=0;bank<banks;++bank) {
            auto row=readback.data()+(col*banks+bank)*pitch+padding;
            for (int i=0;i<padding;++i)
                require(row[i-padding]==sentinel && row[part_rows+i]==sentinel,"SDNN boundary overwritten");
            require(std::all_of(row,row+part_rows,[](float f){return std::isfinite(f);}),"invalid logits");
            if (first) {
                const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot;
                require(dot,"missing CPU Q6_K reference");
                for (size_t i=0;i<std::size(samples);++i) {
                    float expected=0;
                    dot(k,&expected,0,reference[bank][i].data(),0,q8[col].data(),0,1);
                    const float error=std::abs(expected-row[samples[i]]);
                    require(error < 0.001f*(1+std::abs(expected)),"Q6_K logit failed CPU comparison");
                    maximum=std::max(maximum,error);
                }
            }
            std::copy_n(row,part_rows,dest+col*n+(id*banks+bank)*part_rows);
        }
        if (first) std::fprintf(stderr,
            "KUNLUN Q6 SDNN dispatch PD%d: rows=%d columns=%d cpu_samples=%zu max_abs=%.8g\n",
            id,banks*part_rows,columns,std::size(samples)*banks*columns,maximum);
    }
};

struct Head {
    Chip pd[chips];
    int seen=0;
    size_t projected=0;

    explicit Head(const char *path) {
        int total=0;
        check(xpu_device_count(&total),"device count");
        require(total==chips,"single-board mode needs two physical PDs");
        ggml_context *ctx=nullptr;
        std::unique_ptr<gguf_context,decltype(&gguf_free)> metadata(
            gguf_init_from_file(path,{true,&ctx}),gguf_free);
        std::unique_ptr<ggml_context,decltype(&ggml_free)> tensors(ctx,ggml_free);
        require(metadata && tensors,"GGUF metadata");
        auto tensor=ggml_get_tensor(ctx,"output.weight");
        auto idx=gguf_find_tensor(metadata.get(),"output.weight");
        require(idx>=0 && tensor && tensor->type==GGML_TYPE_Q6_K && ggml_is_matrix(tensor) &&
            ggml_is_contiguous(tensor) && tensor->ne[0]==k && tensor->ne[1]==n &&
            tensor->nb[1]==raw_row_bytes && gguf_get_tensor_size(metadata.get(),idx)==n*raw_row_bytes,
            "GGUF does not have the expected Q6_K head");
        std::ifstream file(path,std::ios::binary);
        require(bool(file.seekg(gguf_get_data_offset(metadata.get())+gguf_get_tensor_offset(metadata.get(),idx))),
                "seek output.weight");
        for (int i=0;i<chips;++i) pd[i].prepare(i,file);
    }
    ~Head() {
        std::fprintf(stderr,"KUNLUN SDNN full vocabulary columns=%zu rows=%d\n",projected,n);
    }

    void run(const float *input,float *output,int columns) {
        require(input && output && columns>0 && columns<=cols,"invalid Q6_K batch");
        alignas(64) unsigned char packet[cols*activation_bytes];
        std::array<block_q8_K,blocks> q8[cols];
        for (int col=0;col<columns;++col) {
            auto a=quantize(input+col*k,k,q8[col]);
            auto dst=packet+col*activation_bytes;
            std::memcpy(dst,a.values.data(),a.values.size());
            std::memcpy(dst+groups*32,a.scales.data(),blocks*sizeof(float));
        }
        for (auto &chip:pd) chip.launch(packet,columns);
        for (auto &chip:pd) chip.receive(output,columns,q8,!(seen & (1<<columns)));
        projected+=columns;
        seen|=1<<columns;
    }
};

std::unique_ptr<Head> head;
std::mutex lock;
llama_context *owner=nullptr;

int project(const float *input,float *output,int columns) {
    std::lock_guard<std::mutex> guard(lock);
    try {
        require(bool(head),"head unavailable");
        head->run(input,output,columns);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"Q6_K projection failed: %s\n",e.what());
        std::_Exit(3);
    }
}
} // namespace

extern "C" llama_context *llama_init_from_model(llama_model *model,llama_context_params params) {
    static auto init=reinterpret_cast<decltype(&llama_init_from_model)>(dlsym(RTLD_NEXT,"llama_init_from_model"));
    if (!init) return nullptr;
    auto ctx=init(model,params);
    if (!ctx || params.ctx_type!=LLAMA_CONTEXT_TYPE_DEFAULT || head) return ctx;
    try {
        auto path=std::getenv("K200_SDNN_MODEL");
        auto guarded=std::getenv("K200_GUARDED");
        require(path && guarded && std::strcmp(guarded,"1")==0 &&
                llama_model_n_layer(model)==40 && llama_model_n_layer_nextn(model)==1,"KL1 model or guard mismatch");
        head=std::make_unique<Head>(path);
        k200_cpu_single_set(true);
        k200_short_m_set(true);
        k200_hc_vectors_set(3);
        k200_routed_pair_set(true);
        k200_q8_k_avx2_set(true);
        k200_q4_k_route_pair_set(true);
        k200_q4_k_dense_pair_set(true);
        k200_delta_short_set(true);
        k200_delta_row_avx2_set(true);
        k200_qsa_avx2_set(true);
        k200_parallel_topk_set(true);
        require(k200_q6_head_attach(project)==0,"Q6_K projection hook already occupied");
        owner=ctx;
        return ctx;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"SDNN setup failed: %s\n",e.what());
        std::_Exit(3);
    }
}

extern "C" void llama_free(llama_context *ctx) {
    static auto release=reinterpret_cast<decltype(&llama_free)>(dlsym(RTLD_NEXT,"llama_free"));
    if (ctx && ctx==owner) {
        llama_synchronize(ctx);
        k200_q6_head_attach(nullptr);
        std::lock_guard<std::mutex> guard(lock);
        head.reset();
        owner=nullptr;
    }
    if (!release) std::_Exit(3);
    release(ctx);
}
