#include <cerrno>
#include "lookup.h"
#include "model.h"
#include <csignal>
#include <sstream>
#if defined(__GLIBC__) && !defined(D27_TEST)
#include <malloc.h>
#endif
static volatile std::sig_atomic_t stopping=0;
static void stop_server(int){stopping=1;}
using Clock=std::chrono::steady_clock;
static double seconds(Clock::duration elapsed){return std::chrono::duration<double>(elapsed).count();}
static void emit(const char *piece,int n) {
    static const char digits[]="0123456789abcdef";
    std::string hex;
    for(int i=0;i<n;++i) {
        unsigned c=static_cast<unsigned char>(piece[i]);
        hex+=digits[c>>4];hex+=digits[c&15];
    }
    std::fprintf(stderr,"\nK200_TOKEN_BYTES %s\n",hex.c_str());
    std::fflush(stderr);
}
static void done() {
    std::fprintf(stderr,"\nK200_INTERACTIVE_DONE\n");
    std::fflush(stderr);
}
int main(int argc,char **argv) try {
    require(argc>=10 && argc<=12,"launch via dense27/qwen.py");
    int budget=std::stoi(argv[2]),context=std::stoi(argv[3]),split=std::stoi(argv[4]);
    bool tp=std::stoi(argv[7]),pair=std::stoi(argv[8]),stream=std::stoi(argv[9]);
    int batch=argc>=11?std::stoi(argv[10]):(tp?8:1);
    bool tp_query=argc==12 && std::stoi(argv[11]);
    const char *mode=std::getenv("K200_DENSE_CHAT");
    bool chat=mode && !std::strcmp(mode,"1");
    const bool server=std::getenv("K200_DENSE_SERVER")!=nullptr;
    const char *reuse=std::getenv("K200_D27_REUSE_CHAT");
    const bool reuse_chat=server && reuse && !std::strcmp(reuse,"1");
    const char *prefix=std::getenv("K200_DENSE_PREFIX");
    const bool cache_prefix=prefix && !std::strcmp(prefix,"1");
    const char *document_bytes=std::getenv("K200_D27_HEADER_BYTES");
    const char *ngram=std::getenv("K200_D27_LOOKUP");
    const bool lookup=ngram && !std::strcmp(ngram,"1");
    PromptLookup matches;
    const int document=document_bytes?std::stoi(document_bytes):0;
    const char *system_opt=std::getenv("K200_D27_SYSTEM_PREFIX");
    const bool cache_system=server && cache_prefix && (!system_opt || std::strcmp(system_opt,"0"));
    require(document>=0 && (!document || (cache_prefix && !server)),"invalid document prefix");
    require(!cache_prefix || (tp_query && !chat),"prefix reuse requires independent sharded requests");
    const char *heads=std::getenv("K200_D27_ATTENTION");
    const bool tp_attention=tp_query && heads && !std::strcmp(heads,"1");
    const char *gdn=std::getenv("K200_D27_GDN");
    const bool tp_gdn=tp_query && gdn && !std::strcmp(gdn,"1");
    const char *segments=std::getenv("K200_D27_SEGMENTS");
    const bool parallel_kv=tp_attention && segments && !std::strcmp(segments,"1");
    const bool tp_output=tp_query && !std::getenv("K200_DENSE_LOCAL_OUTPUT");
    const char *wide=std::getenv("K200_D27_PREFILL");
    const int prefill=wide?std::stoi(wide):batch;
    const char *short_sum=std::getenv("D27_SHORT_SUM");
    const bool fast_prefill=short_sum && !std::strcmp(short_sum,"1");
    const char *owners=std::getenv("KUNLUN_Q4_GEMM_OWNERS");
    const bool matrix_owners=prefill==128 && owners && !std::strcmp(owners,"1");
    require(!fast_prefill || matrix_owners,"fast prefill needs M128 matrix owners");
    require(prefill==batch || ((prefill==64 || prefill==128) && batch==8 &&
            tp_attention && tp_output && prefill<=context),"invalid wide prefill");
    const char *compact=std::getenv("K200_D27_COMPACT");
    const bool tp_compact=tp_query && compact && !std::strcmp(compact,"1");
    require(!server || !chat,"server requests must be independent");
    const char *mtp=std::getenv("K200_DENSE_MTP"),*draft=std::getenv("K200_DENSE_DRAFT");
    int depth=0;
    if(mtp || draft) {
        require(mtp && mtp[0]=='/' && draft && draft[0]>='1' && draft[0]<=(tp_gdn?'7':'3') && !draft[1],
                "expected an absolute MTP path and draft depth 1 to 7 (4+ requires split GDN)");
        require(tp_query && batch>=std::max(3,int(draft[0]-'0')+1),"MTP batch too small");
        require(std::ifstream(mtp).good(),"could not open MTP weights");
        depth=draft[0]-'0';
    }
    require(batch>=1 && batch<=16 && !(tp && pair),"invalid prompt batch or FFN mode");
    require(!tp_query || (tp && split==32 && batch<=8),"invalid query sharding");
    const auto *format=std::getenv("K200_D27_KV_BF16");
    const bool kv_bf16=format && !std::strcmp(format,"1");
    const auto *quant=std::getenv("K200_D27_KV_Q8");
    const bool kv_q8=quant && !std::strcmp(quant,"1");
    require(!(kv_bf16 && kv_q8),"select one KV format");
    const int kv_format=kv_q8?2:int(kv_bf16);
    require(!kv_format || (tp_attention && tp_gdn && parallel_kv && tp_compact),
            "compact KV requires split attention, GDN, parallel KV and compact workspace");
    const int cap=depth?(cache_prefix?(depth<=3 && prefill>64?7168:8192):9216):(cache_prefix?12288:14336);
    const int q8_cap=depth && cache_prefix?(depth<=3 && prefill>64?11264:12288):16384;
    const int limit=kv_q8?q8_cap:(kv_bf16?cap:(tp_query?4096:2048));
    require(budget>0 && budget<context && context>=32 && context<=limit && split>0 && split<64,
            "invalid token budget, context or split");
    const auto start=Clock::now();
    // The tokenizer is the only llama service used. No llama_context or
    // ggml computation graph is created, including in CPU-only tests.
    auto params=llama_model_default_params();
    params.vocab_only=true;
    params.n_gpu_layers=0;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> tokenizer(
        llama_model_load_from_file(argv[1],params),llama_model_free);
    require(bool(tokenizer),"could not load vocabulary");
    auto *vocab=llama_model_get_vocab(tokenizer.get());
    require(vocab && llama_vocab_n_tokens(vocab)==248320,"unsupported vocabulary");
    char arch[32]{};
    require(llama_model_meta_val_str(tokenizer.get(),"general.architecture",arch,sizeof(arch))>0 &&
            !std::strcmp(arch,"qwen35"),"expected qwen35 architecture");
#ifndef D27_TEST
    const char *guard=std::getenv("K200_GUARDED");
    require(guard && !std::strcmp(guard,"1"),"guard required");
    require(batch==1 || tp,"batched prompt requires split FFN");
#ifdef __GLIBC__
    // Reuse host packing memory for the model upload.
    // Keep that space reusable across layers, regardless of vocabulary tiling.
    if(tp_query){
        mallopt(M_MMAP_THRESHOLD,64<<20);
        mallopt(M_TRIM_THRESHOLD,128<<20);
    }
#endif
    k200_prepare_two_pds(sdk_fill);
#else
    require(!depth,"MTP requires hardware");
    require(!chat,"chat requires hardware");
    require(!tp && !pair && !tp_query,"CPU test does not emulate paired or TP transport");
#endif
    Model model(argv[1],context,split,tp,pair,prefill,tp_query,depth,tp_output,tp_attention,parallel_kv,tp_gdn,kv_format);
#ifndef D27_TEST
    if(depth)model.enable_mtp(mtp,depth);
#ifdef __GLIBC__
    if(tp_query)malloc_trim(0);
#endif
#endif
    if(server)std::signal(SIGTERM,stop_server);
    const int max_budget=budget;
    double setup=seconds(Clock::now()-start);
    std::fprintf(stderr,"\nK200_INTERACTIVE_READY\n");
    std::fflush(stderr);
    std::string line;
    int position=0,turn=0;
#ifndef D27_TEST
    // A saved independent prefix can outlive several live chat continuations.
    bool fixed_checkpoint=false;
#endif
    std::vector<llama_token> previous_ids;
    llama_token pending=-1;
    while(!stopping && std::getline(std::cin,line)) {
        if(chat && line=="/reset") {
            // Invalidate the prefix immediately. Clear the recurrent buffers
            // just before the next accepted question, inside its receipt.
            position=turn=0;
            pending=-1;
            continue;
        }
        size_t bytes=0;
        std::istringstream header(line);
        std::string extra_field;
        require(bool(header>>bytes) && (!server || bool(header>>budget)) &&
                !(header>>extra_field) && budget>0 && budget<=max_budget,"invalid request header");
        require(bytes && bytes<=1<<24,"prompt length");
        std::string prompt(bytes,'\0');
        require(bool(std::cin.read(prompt.data(),bytes)),"truncated prompt");
        const int retained=chat?position:0;
        const bool reset=retained==0;
        if(!reset)prompt.insert(0,"<|im_end|>\n");
        std::vector<llama_token> input(context);
        // A sampled EOG was never stepped. The canonical ChatML boundary
        // above handles it. A length-limited final token still needs one step
        // before that boundary, using its ID even for incomplete UTF-8 pieces.
        const int carry=(!reset && pending>=0)?1:0;
        if(carry)input[0]=pending;
        int n=llama_tokenize(vocab,prompt.data(),prompt.size(),input.data()+carry,
                             context-carry,reset,true);
        require(n!=0,"empty tokenized prompt");
        if(n<0 || retained+carry+n+budget>context) {
            require(chat || server || cache_prefix,"prompt and response exceed context");
            std::ofstream stats(argv[6]);
            stats<<"{\"error\":\"context_overflow\",\"retained_tokens\":"<<retained
                 <<",\"requested_tokens\":"<<(carry+(n<0?-int64_t(n):n))<<"}\n";
            require(bool(stats.flush()),"result write error");
            done();
            continue;
        }
        const int count=carry+n;
        const auto beginning=Clock::now();
        if(lookup)matches.begin(input.data(),count,retained);
        int cached=0,checkpoint=0,document_tokens=0,tail_min=32;
        size_t file_bytes=0;
        double file_seconds=0;
        bool continuation=false,fixed_document=false;
#ifndef D27_TEST
        // Validate even a final token that was sampled but never embedded.
        // Only the stepped prefix belongs to the live recurrent and KV state.
        // A rejected request above leaves both the key and state intact.
        if(reuse_chat && position>0 && size_t(position)<=previous_ids.size() &&
           previous_ids.size()<size_t(count) &&
           std::equal(previous_ids.begin(),previous_ids.end(),input.begin())){
            continuation=true;
            cached=position;
        }
        const char *from_file=turn?nullptr:std::getenv("K200_D27_FILE_IN");
        const char *to_file=turn?nullptr:std::getenv("K200_D27_FILE_OUT");
        if(cache_prefix && !continuation){
            cached=model.prefix_length(input.data(),count,prefill,fixed_checkpoint);
            if(cached)fixed_document=fixed_checkpoint;
            // A valid existing file may have been created by a longer
            // question. Only new checkpoints require 128 prompt tokens.
            if(!cached && (count>=128 || from_file)) {
                int header_bytes=document;
                if(cache_system && prompt.rfind("<|im_start|>system\n",0)==0) {
                    // The HTTP adapter rejects user-provided ChatML delimiters.
                    // Use the role boundary only to choose a checkpoint. A hit
                    // always compares the complete saved token key above.
                    constexpr char marker[]="<|im_end|>\n";
                    const size_t end=prompt.find(marker);
                    if(end!=std::string::npos && end+sizeof(marker)-1<prompt.size())
                        header_bytes=int(end+sizeof(marker)-1);
                }
                if(header_bytes){
                    // Token merges can cross the document/question boundary.
                    // Compare IDs before saving, and always leave a suffix.
                    require(size_t(header_bytes)<prompt.size(),"short document request");
                    // A leading newline in a question can merge with the
                    // header's final newline. Leave that delimiter in the
                    // fresh suffix for every disk checkpoint, even when it
                    // would be a full token on its own. The prompt is intact.
                    if((from_file || to_file) && document && prompt[header_bytes-1]=='\n')
                        --header_bytes;
                    std::vector<llama_token> key(context);
                    int end=llama_tokenize(vocab,prompt.data(),header_bytes,key.data(),context,true,true);
                    while(document_tokens<end && document_tokens<count-1 &&
                          key[document_tokens]==input[document_tokens])++document_tokens;
                    if(document_tokens>=96){
                        checkpoint=document_tokens/batch*batch;
                        fixed_document=true;
                    }else if(!document)document_tokens=0;
                }
                if(!document && !fixed_document){
                    // Avoid throwing away an entire matrix block solely to
                    // reserve 1..8 extra suffix tokens. A later hit still
                    // requires every token in the saved prefix to match.
                    const int tail=count%prefill;
                    if(prefill>batch && tail>=24 && tail<32)tail_min=24;
                    checkpoint=(count-tail_min)/batch*batch;
                    if(checkpoint<count/prefill*prefill)checkpoint=checkpoint/prefill*prefill;
                }
            }
            fixed_checkpoint=fixed_document;
            if(from_file){
                require(fixed_document && checkpoint,"no matching document prefix");
                const auto start=Clock::now();
                file_bytes=model.document_file(std::stoi(from_file),true,input.data(),checkpoint);
                file_seconds=seconds(Clock::now()-start);
                cached=checkpoint;
                checkpoint=document_tokens=0;
            }
        }
        if(continuation) {
            // The next model.step commits any pending speculative updates.
            model.resume();
        }else if(cached) {
            model.resume();
            model.restore_prefix();
        }else
#endif
        if(reset)model.reset();
        else model.resume();
        position=retained+cached;
        llama_token next=-1;
        int blocks=0,batched_tokens=0,wide_blocks=0;
        // Tile the stable part of --document and the variable question
        // independently. The same document ends on the same narrow/64/128
        // row sequence on a cold read and on every checkpoint restoration.
        const bool allow_half=prefill==128 && (fixed_document || !cache_prefix);
        bool half_block=false;
        for(int i=cached;i<count;) {
            if(stopping)return 0;
            const int left=(fixed_document && i<checkpoint?checkpoint:count)-i;
            const int rows=left>=prefill?prefill:(allow_half && left>=64?64:std::min(batch,left));
            half_block|=allow_half && rows==64;
            wide_blocks+=rows>batch;
            next=model.step(input.data()+i,position,rows,i+rows==count);
            position+=rows;
            ++blocks;
            if(rows>1)batched_tokens+=rows;
            i+=rows;
#ifndef D27_TEST
            if(i==checkpoint){
                model.save_prefix(input.data(),checkpoint);
                if(fixed_document && to_file){
                    const auto start=Clock::now();
                    file_bytes=model.document_file(std::stoi(to_file),false,input.data(),checkpoint);
                    file_seconds=seconds(Clock::now()-start);
                }
            }
#endif
            if(blocks==1 || i%8==0 || i==count)
                std::fprintf(stderr,"K200_PREFILL tokens=%d/%d elapsed=%.3fs\n",i,count,seconds(Clock::now()-beginning));
        }
        auto first=Clock::now(),last=first;
        std::vector<int> tokens;
        std::string text;
        auto append=[&](llama_token id) {
            char piece[4096];
            int n=llama_token_to_piece(vocab,id,piece,sizeof(piece),0,false);
            require(n>=0 && n<=int(sizeof(piece)),"invalid piece");
            text.append(piece,n);tokens.push_back(id);
            if(lookup)matches.ids.push_back(id);
            if(stream)emit(piece,n);
        };
        while(!llama_vocab_is_eog(vocab,next)) {
            if(stopping)return 0;
            append(next);
            const int remaining=budget-int(tokens.size());
            if(!remaining)break;
#ifndef D27_TEST
            if(depth && remaining>=2) {
                const int requested=std::min(depth,remaining-1);
                std::vector<int> extra=model.speculate(next,position,requested,vocab,lookup?&matches:nullptr);
                require(!extra.empty() && int(extra.size())<=requested+1,"invalid MTP result length");
                // Each committed row yields a prediction. The last prediction
                // is the next input to decode and may be the end token.
                position+=int(extra.size());
                next=extra.back();
                if(extra.size()>1 || !llama_vocab_is_eog(vocab,next))last=Clock::now();
                for(size_t j=0;j+1<extra.size();++j) {
                    require(!llama_vocab_is_eog(vocab,extra[j]),"premature EOG in MTP result");
                    append(extra[j]);
                }
                continue;
            }
#endif
            next=model.step(&next,position,1,true);
            ++position;
            if(!llama_vocab_is_eog(vocab,next))last=Clock::now();
        }
        const bool eog=llama_vocab_is_eog(vocab,next);
        if(reuse_chat){
            previous_ids.assign(input.begin(),input.begin()+count);
            previous_ids.insert(previous_ids.end(),tokens.begin(),tokens.end());
            require(previous_ids.size()==size_t(position+!eog),"live chat token accounting");
        }
        pending=chat && !eog?next:-1;
        ++turn;
        std::ofstream answer(argv[5],std::ios::binary),stats(argv[6]);
        answer<<text;
        stats<<"{\"prompt_tokens\":"<<count<<",\"setup_s\":"<<setup
             <<",\"chat\":"<<(chat?"true":"false")<<",\"turn\":"<<turn
             <<",\"state_reset\":"<<(reset?"true":"false")
             <<",\"retained_tokens\":"<<retained<<",\"session_tokens\":"<<position
             <<",\"batched_attention\":true,\"batched_state\":true"
             <<",\"paired_state\":true,\"attention_16\":true"
             <<",\"parallel_norm\":true,\"rope_batch\":true"
             <<",\"cached_tokens\":"<<cached<<",\"saved_prefix_tokens\":"<<checkpoint
             <<",\"continued_chat\":"<<(continuation?"true":"false")
             <<",\"prefix_tail_min\":"<<tail_min
             <<",\"document_prefix_tokens\":"<<document_tokens
             <<",\"fixed_document\":"<<(fixed_document?"true":"false");
        if(file_bytes)
            stats<<",\"document_cache\":\"" <<(cached?"read":"write")<<"\",\"document_bytes\":"
                 <<file_bytes<<",\"document_io_s\":"<<file_seconds;
        stats
             <<",\"combined_qkv\":"<<(tp_query?"true":"false")
             <<",\"batch\":"<<batch<<",\"prefill_blocks\":"<<blocks
             <<",\"half_block\":"<<(half_block?"true":"false")
             <<",\"kv_bf16\":"<<(kv_bf16?"true":"false")
             <<",\"kv_q8\":"<<(kv_q8?"true":"false")
             <<",\"shared_kv\":"<<(kv_format && prefill>=64?"true":"false")
             <<",\"matrix_owners\":"<<(matrix_owners?"true":"false")
             <<",\"prefill_batch\":"<<prefill<<",\"wide_blocks\":"<<wide_blocks
             <<",\"tp_query\":"<<(tp_query?"true":"false")
             <<",\"tp_vocab\":"<<(tp_query?"true":"false")
             <<",\"vocab_tiles_per_pd\":"<<(tp_query?15:0)
             <<",\"vocab_mode\":"<<model.vocab_mode
             <<",\"tp_attention\":"<<(tp_attention?"true":"false")
             <<",\"fast_prefill\":"<<(fast_prefill?"true":"false")
             <<",\"packed_gdn\":"<<(tp_gdn?"true":"false")
             <<",\"gdn_pair\":"<<(tp_gdn?"true":"false")
             <<",\"tp_gdn\":"<<(tp_gdn?"true":"false")
             <<",\"parallel_kv\":"<<(parallel_kv?"true":"false")
             <<",\"tp_output\":"<<(tp_output?"true":"false")
             <<",\"tp_compact\":"<<(tp_compact?"true":"false")
             <<",\"shard_argmax\":"<<(tp_query?"true":"false")
             <<",\"batched_tokens\":"<<batched_tokens
             <<",\"prefill_s\":"<<seconds(first-beginning)<<",\"post_first_s\":"<<seconds(last-first)
             <<",\"eog\":"<<(eog?"true":"false");
#ifndef D27_TEST
        if(lookup)stats<<",\"lookup_calls\":"<<matches.calls<<",\"lookup_proposed\":"<<matches.offered
                       <<",\"lookup_accepted\":"<<matches.hits
                       <<",\"lookup_direct_calls\":"<<matches.direct_calls
                       <<",\"lookup_direct_proposed\":"<<matches.direct_offered
                       <<",\"lookup_direct_accepted\":"<<matches.direct_hits;
        if(model.ffn_add)stats<<",\"ffn_add_calls\":"<<model.ffn_add_calls;
        if(model.resnorm)stats<<",\"resnorm\":true";
        if(model.draft_kv_bf16)stats<<",\"draft_kv_bf16\":true";
        if(depth)stats<<",\"mtp_depth\":"<<depth
                      <<",\"journal_commits\":"<<model.commits
                      <<",\"pending_updates\":"<<model.pending_updates
                      <<",\"draft_proposed\":"<<model.proposed<<",\"draft_accepted\":"<<model.accepted
                      <<",\"verify_rows\":"<<model.verify_rows<<",\"verify_calls\":"<<model.verify_calls
                      <<",\"score_pairs\":"<<model.score_pairs<<",\"wasted_scores\":"<<model.wasted_scores
                      <<",\"draft_steps\":"<<model.draft_steps
                      <<",\"adaptive_mtp\":"<<(model.adaptive?"true":"false")
                      <<",\"mtp_cache\":"<<(model.mtp_cache?"true":"false")
                      <<",\"mtp_kv_only\":"<<(model.draft_kv?"true":"false")
                      <<",\"cache_rows\":"<<model.cache_rows
                      <<",\"cache_batches\":"<<model.cache_batches
                      <<",\"cache_grouped\":"<<model.cache_grouped;
#endif
        stats<<",\"output_type\":\""<<(model.q6?"Q6_K":"Q4_0")<<"\",\"token_ids\":[";
        for(size_t i=0;i<tokens.size();++i)stats<<(i?",":"")<<tokens[i];
        stats<<"],\"pds\":[";
        for(int i=0;i<2;i++) {
            auto &d=model.pd[i];
            require(d.counts.cl && d.counts.q4 && d.counts.ffn,"missing graph operations");
            stats<<(i?",":"")<<"{\"device\":"<<i<<",\"cl\":"<<d.counts.cl
                 <<",\"q4\":"<<d.counts.q4<<",\"q6\":"<<d.counts.q6<<",\"ffn\":"<<d.counts.ffn
                 <<",\"projection_batches\":"<<d.counts.projection_batches
                 <<",\"ffn_batches\":"<<d.counts.ffn_batches
                 <<",\"segments\":"<<d.counts.segments
                 <<",\"tracked_bytes\":"<<d.bytes<<"}";
        }
        stats<<"]}\n";
        require(answer.flush() && stats.flush(),"result write error");
        setup=0;
        done();
    }
    require(stopping || std::cin.eof(),"stdin error");
    return 0;
} catch(const std::exception &e) {
    std::fprintf(stderr,"K200_DENSE_FAILURE %s\n",e.what());
    return 1;
}
