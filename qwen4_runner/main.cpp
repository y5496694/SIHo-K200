#include "ggml-backend.h"
#include "llama.h"
#include "device-sampler.h"
#include "native-receipt.h"
#include "startup.h"
#include <xpu/runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern int sdk_fill(int *, int, int) asm("_Z21memset_4_byte_clusterPiii");
using Clock = std::chrono::steady_clock;
using CPUCalls = uint64_t (*)();
constexpr int batch_size=128, vocab_size=248320;
static void require(bool value, const char *what) {
    if (!value) throw std::runtime_error(what);
}
// Byte tokens can split code points or include newlines. The front end decodes
// frames incrementally and compares the full byte stream to the final file.
static void emit_piece(const char *piece,int len) {
    constexpr char digits[]="0123456789abcdef";
    std::string hex;
    hex.reserve(2*len);
    for(int i=0;i<len;++i) {
        const auto byte=static_cast<unsigned char>(piece[i]);
        hex.push_back(digits[byte>>4]);
        hex.push_back(digits[byte&15]);
    }
    require(std::fprintf(stderr,"\nK200_TOKEN_BYTES %s\n",hex.c_str())>0 &&
            !std::fflush(stderr),"failed to stream token");
}
static KoNativeReceiptV1 snapshot(KoReadNativeReceiptV1 read, CPUCalls calls) {
    KoNativeReceiptV1 r{sizeof(KoNativeReceiptV1),1,{}};
    require(!calls() && read(&r),"CPU model graph attempted or missing device receipt");
    for (int i=0; i<4; ++i) {
        const auto &p=r.pd[i];
        require(p.cl_submitted==p.cl_completed && p.sdnn_submitted==p.sdnn_completed, "unfinished KL1 work");
        if (i>=2) require(!(p.cl_completed || p.sdnn_completed || p.nonempty_graphs_completed),
                          "work assigned to nonexistent PD");
    }
    return r;
}
static void verify(const KoNativeReceiptV1 &before,const KoNativeReceiptV1 &after) {
    for(int i=0;i<2;++i) {
        const auto &a=before.pd[i], &b=after.pd[i];
        require(b.cl_completed>a.cl_completed && b.sdnn_completed>a.sdnn_completed &&
                b.nonempty_graphs_completed>a.nonempty_graphs_completed &&
                b.completion_waits>a.completion_waits, "both physical devices must complete model work");
    }
}
static llama_token step(llama_context *ctx, const llama_token *tokens, int pos, int count, bool output) {
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx), llama_batch_ext_free);
    require(batch && count>0 && count<=batch_size,"invalid microbatch");
    for(int i=0;i<count;++i) {
        const auto idx=llama_batch_ext_add_token(batch.get(),0,tokens[i]);
        llama_pos position=pos+i;
        require(idx==i && llama_batch_ext_set_pos(batch.get(),idx,&position) &&
                llama_batch_ext_set_output_logits(batch.get(),idx,output && i==count-1), "batch assembly");
    }
    require(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch.get()),"strict model graph failed");
    if (!output) { llama_synchronize(ctx); return -1; }
    const llama_token token=llama_get_sampled_token_ith(ctx,count-1);
    require(token>=0 && token<vocab_size,"KL1 greedy token missing");
    return token;
}
int main(int argc, char **argv) try {
    require(argc==8, "use qwen4_runner/qwen.py");
    const int limit=std::stoi(argv[4]), context=std::stoi(argv[5]);
    require(context>=128 && context<=4096 && !(context%128) && limit>=1 && limit<context,"invalid context or token budget");
    require(!std::getenv("K200_EXECUTION_PROFILE") && ggml_backend_reg_count()==0,"clean strict registry required");
#ifdef PRIVATE_REPLAY
    require(dlsym(RTLD_DEFAULT,"startup_mock_stage"),"offline XRE adapter required");
#else
    const char *guard=std::getenv("K200_GUARDED");
    require(guard && !std::strcmp(guard,"1") && !dlsym(RTLD_DEFAULT,"startup_mock_stage"),
            "guarded vendor runtime required");
#endif
    auto start=Clock::now();
    k200_prepare_two_pds(sdk_fill);
    auto *gpu=ggml_backend_load(argv[2]);
    auto *cpu=ggml_backend_load(argv[3]);
    require(gpu && cpu && ggml_backend_reg_count()==2 && !std::strcmp(ggml_backend_reg_name(gpu),"KUNLUN") &&
            !std::strcmp(ggml_backend_reg_name(cpu),"CPU") && ggml_backend_reg_dev_count(gpu)==2 &&
            ggml_backend_reg_get_proc_address(gpu,"k200_strict_supports_v1"),"strict 2PD backend required");
    auto calls=reinterpret_cast<CPUCalls>(ggml_backend_reg_get_proc_address(cpu,"k200_cpu_graph_calls_v1"));
    auto read=reinterpret_cast<KoReadNativeReceiptV1>(ggml_backend_reg_get_proc_address(gpu,"k200_native_receipt_v1"));
    require(calls && read,"strict CPU graph guard required");
    snapshot(read,calls);
    ggml_backend_dev_t devices[3]{};
    std::vector<float> split(llama_max_devices(),0.0f);
    require(split.size()>=2,"invalid llama split capacity");
    for(int i=0;i<2;++i) {
        devices[i]=ggml_backend_reg_dev_get(gpu,i);
        require(devices[i] && ggml_backend_dev_type(devices[i])==GGML_BACKEND_DEVICE_TYPE_GPU &&
                ggml_backend_dev_name(devices[i])=="KUNLUN"+std::to_string(i),"PD order mismatch");
        split[i]=1.0f;
    }
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=INT32_MAX;
    mp.devices=devices;
    mp.tensor_split=split.data();
    mp.split_mode=LLAMA_SPLIT_MODE_LAYER;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_OFF; // The strict file-rows type owns the PLE mapping.
    mp.load_mtp=false;
    // The old loader's automatic KUNLUN row selection assumes four PDs.
    // Ask the strict plugin for both input placements explicitly instead.
    using InputType=ggml_backend_buffer_type_t (*)(ggml_backend_dev_t,const ggml_tensor*);
    auto pick=reinterpret_cast<InputType>(ggml_backend_reg_get_proc_address(gpu,"k200_input_rows_type_v1"));
    require(pick,"missing strict embedding hook");
    std::unique_ptr<ggml_context,decltype(&ggml_free)> metadata(ggml_init({1<<20,nullptr,true}),ggml_free);
    require(bool(metadata),"metadata allocation");
    auto table=[&](ggml_type type,int width,int rows,const char *name) {
        auto *t=ggml_new_tensor_2d(metadata.get(),type,width,rows);
        ggml_set_name(t,name);
        auto *bt=pick(devices[0],t);
        require(bt && ggml_backend_buft_get_device(bt)==devices[0],"unsupported KUNLUN table");
        return bt;
    };
    llama_model_tensor_buft_override inputs[]={
        {"^per_layer_token_embd\\.weight$",table(GGML_TYPE_Q5_0,128,160003584,"per_layer_token_embd.weight")},
        {"^token_embd\\.weight$",table(GGML_TYPE_Q4_K,2048,vocab_size,"token_embd.weight")},
        {nullptr,nullptr}};
    mp.tensor_buft_overrides=inputs;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    char arch[32]{};
    require(model && llama_model_meta_val_str(model.get(),"general.architecture",arch,sizeof(arch))==8 &&
            !std::strcmp(arch,"qwen4exp") && llama_model_n_layer(model.get())==40 &&
            llama_model_n_layer_nextn(model.get())==1 && llama_model_n_embd_out(model.get())==8192,
            "Qwen4 Heretic layout required");
    const auto *vocab=llama_model_get_vocab(model.get());
    require(llama_vocab_n_tokens(vocab)==vocab_size,"Qwen4 vocabulary mismatch");
    const bool interactive=std::getenv("K200_INTERACTIVE")!=nullptr;
    const bool stream=std::getenv("K200_STREAM_TOKENS")!=nullptr;
    const auto loaded=Clock::now();
    const auto idle=snapshot(read,calls);
    auto answer_question=[&](const std::string &prompt,Clock::duration startup) {
        const auto request_start=Clock::now();
        std::vector<llama_token> ids(context);
        const int count=llama_tokenize(vocab,prompt.data(),prompt.size(),ids.data(),context,true,true);
        require(count>0 && count+limit<context,"prompt and generation exceed context");
        auto cp=llama_context_default_params();
        cp.n_ctx=context;
        cp.n_batch=cp.n_ubatch=batch_size;
        cp.n_threads=cp.n_threads_batch=4;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.n_rs_seq=0;
        cp.offload_kqv=cp.op_offload=true;
        std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(ko_mtp::strict_sampler_chain(),llama_sampler_free);
        require(bool(sampler),"KL1 sampler failed");
        llama_sampler_seq_config config{0,sampler.get()};
        cp.samplers=&config; cp.n_samplers=1;
        cp.n_outputs_max_per_seq=cp.n_outputs_max=1;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
        require(ctx && llama_n_ctx(ctx.get())==uint32_t(context),"context reservation failed");
        auto baseline=snapshot(read,calls);
        const auto ready=Clock::now();
        llama_token next=-1;
        int pos=0;
        while(pos<count) {
            const auto len=std::min(batch_size,count-pos);
            next=step(ctx.get(),ids.data()+pos,pos,len,pos+len==count);
            pos+=len;
        }
        const auto first=Clock::now();
        auto previous=snapshot(read,calls);
        verify(baseline,previous);
        std::vector<llama_token> generated;
        std::string text;
        auto last=first;
        while(!llama_vocab_is_eog(vocab,next)) {
            char piece[4096];
            int len=llama_token_to_piece(vocab,next,piece,sizeof(piece),0,false);
            require(len>=0 && len<=int(sizeof(piece)), "invalid token bytes");
            text.append(piece,len);
            generated.push_back(next);
            if(stream) emit_piece(piece,len);
            if(int(generated.size())==limit) break;
            next=step(ctx.get(),&next,pos++,1,true);
            if(!llama_vocab_is_eog(vocab,next)) last=Clock::now();
            auto now=snapshot(read,calls);
            verify(previous,now);
            previous=now;
        }
        const bool eog=llama_vocab_is_eog(vocab,next);
        ctx.reset(); sampler.reset();
        if(!interactive) model.reset();
        auto final=snapshot(read,calls);
        std::ofstream answer(argv[6],std::ios::binary), report(argv[7]);
        answer<<text;
        auto seconds=[](auto dt) {return std::chrono::duration<double>(dt).count();};
        report<<"{\"cpu_graph_calls\":"<<calls()<<",\"prompt_tokens\":"<<count
              <<",\"setup_s\":"<<seconds(interactive ? startup+(ready-request_start) : ready-start)
              <<",\"prefill_s\":"<<seconds(first-ready)
              <<",\"post_first_s\":"<<seconds(last-first)
              <<",\"eog\":"<<(eog?"true":"false")
              <<",\"token_ids\":[";
        for(size_t i=0;i<generated.size();++i) report<<(i?",":"")<<generated[i];
        report<<"],\"pds\":[";
        for(int i=0;i<2;++i) {
            const auto &a=baseline.pd[i], &b=final.pd[i];
            report<<(i?",":"")<<"{\"device\":"<<i<<",\"cl\":"<<b.cl_completed-a.cl_completed
                  <<",\"sdnn\":"<<b.sdnn_completed-a.sdnn_completed<<",\"graphs\":"
                  <<b.nonempty_graphs_completed-a.nonempty_graphs_completed;
            const auto held=interactive ? idle.pd[i].tracked_allocator_bytes : 0;
            require(b.tracked_allocator_bytes>=held,"model allocation count dropped");
            if(interactive) report<<",\"model_held_bytes\":"<<held;
            report<<",\"released_bytes_still_tracked\":"<<b.tracked_allocator_bytes-held<<'}';
        }
        report<<"]}\n";
        require(answer.flush() && report.flush(),"output write failed");
    };
    if(!interactive) {
        std::string prompt{std::istreambuf_iterator<char>(std::cin),std::istreambuf_iterator<char>()};
        answer_question(prompt,{});
    } else {
        auto startup=loaded-start;
        // Fresh sampler, context, recurrent state and KV cache for every prompt.
        // A length prefix allows literal newlines in the rendered template.
        std::fprintf(stderr,"\nK200_INTERACTIVE_READY\n");
        std::fflush(stderr);
        std::string line;
        while(std::getline(std::cin,line)) {
            size_t used=0;
            const auto bytes=std::stoull(line,&used);
            require(used==line.size() && bytes && bytes<=(1u<<24),"invalid prompt frame");
            std::string prompt(bytes,'\0');
            require(bool(std::cin.read(prompt.data(),bytes)),"truncated prompt");
            answer_question(prompt,startup);
            startup={};
            std::fprintf(stderr,"\nK200_INTERACTIVE_DONE\n");
            std::fflush(stderr);
        }
        require(std::cin.eof(),"failed to receive prompt");
        model.reset();
        snapshot(read,calls);
    }
    return 0;
} catch(const std::exception &e) {
    std::cerr<<"strict runner: "<<e.what()<<'\n';
    return 1;
}
