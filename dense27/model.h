#pragma once
#include "runtime.h"
#include "lookup.h"
#include "filters.h"
#include "gdn_filters.h"
#ifdef D27_TEST
#include "rope_batch.inc"
#include "delta_tuned.inc"
#endif

struct GGUF {
    std::unique_ptr<gguf_context,decltype(&gguf_free)> index{nullptr,gguf_free};
    size_t size=0;
    unsigned char *data=nullptr;
    std::set<std::string> used;
    explicit GGUF(const char *path,int tensors=755) {
        index.reset(gguf_init_from_file(path,{true,nullptr}));
        require(index && gguf_get_n_tensors(index.get())==tensors,"expected 755 tensors");
        int fd=open(path,O_RDONLY);
        struct stat st{};
        require(fd>=0 && fstat(fd,&st)==0 && st.st_size>0,"model open");
        size=size_t(st.st_size);
        data=static_cast<unsigned char*>(mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0));
        close(fd);
        require(data!=MAP_FAILED,"model map");
    }
    ~GGUF() { if(data)munmap(data,size); }
    int64_t lookup(const std::string &name) {
        int64_t id=gguf_find_tensor(index.get(),name.c_str());
        require(id>=0,"missing "+name);
        return id;
    }
    const unsigned char *raw(const std::string &name,int k,int n,ggml_type type) {
        int64_t id=lookup(name);
        const int64_t *dims=gguf_get_tensor_ne(index.get(),id);
        require(dims[0]==k && dims[1]==n && dims[2]==1 && dims[3]==1 &&
                gguf_get_tensor_type(index.get(),id)==type,"wrong tensor "+name);
        size_t base=gguf_get_data_offset(index.get()),offset=gguf_get_tensor_offset(index.get(),id);
        size_t bytes=gguf_get_tensor_size(index.get(),id);
        require(base<=size && offset<=size-base && bytes<=size-base-offset &&
            bytes==ggml_row_size(type,k)*n,"bad offset "+name);
        used.insert(name);
        return data+base+offset;
    }
    const float *weight(PD &pd,const std::string &name,int k,int n=1) {
        const void *p=raw(name,k,n,GGML_TYPE_F32);
        float *dst=pd.f(k*n);
        pd.copy(dst,p,size_t(k)*n*4);
        return dst;
    }
    void *matrix(PD &pd,const std::string &name,int k,int n) {
        const void *src=raw(name,k,n,GGML_TYPE_Q4_0);
        auto *dst=pd.alloc(dense_size(k,n,false));
        require(dense_pack(pd.id,dst,src,k,n,false),"pack "+name);
        return dst;
    }
};
struct Workspace {
    float *x,*norm,*branch,*q,*k,*v,*out,*gate,*up,*scores;
    int *pick;
    float *expanded=nullptr;
    // Split GDN needs 4096 + 8*272 Q lanes, split attention needs 6144.
    // 12288 also accommodates the draft Q and its 10240-wide input.
    // Wide TP FFN owns 8704 values per chip. A single-row draft QKV
    // can use 14336 in one call, hence narrow workspaces keep full size.
    Workspace(PD &d,int rows,bool sharded,bool two_scores=false,int shared_context=0)
        : x(d.f(5120*rows)),out(d.f(6144*rows)),up(d.f((shared_context?8704:17408)*rows)),
          scores(d.id==1?d.f(sharded && !two_scores?124160:248320):nullptr),
          pick(d.id||sharded?static_cast<int*>(d.alloc(d.id&&sharded?4096:2048)):nullptr) {
        if(shared_context){
            // Once QKV projection finishes, attention needs only x, the
            // first 6144 query lanes, up for rotation and out for the join.
            // Expansion may borrow the remaining lanes and other dead
            // scratch until both attention streams retire.
            const int spare=27136*rows;
            q=d.f(6144*rows+std::max(spare,2048*((shared_context+1)/2)));
            expanded=q+6144*rows;
            norm=q+12288*rows;
            branch=norm+5120*rows;
            k=branch+5120*rows;
            v=k+1024*rows;
            gate=v+1024*rows;
            require(gate+8704*rows==expanded+spare,"attention workspace layout");
        }else{
            norm=d.f(5120*rows);branch=d.f(5120*rows);
            q=d.f(16384*rows);k=d.f(1024*rows);v=d.f(1024*rows);
            gate=d.f(17408*rows);
        }
    }
};
struct Layer {
    struct Recurrent {
        float *lag,*state,*conv,*saved[3],*journal,*scratch,*window;
        const float *gated;
    } gdn[2]{};
    struct Half {const float *qn,*kn;float *kv;unsigned *compact;} half[2]{};
    const float *norm,*post,*qn,*kn,*conv,*bias,*decay,*gated;
    const float *bias_half[2]{},*decay_half[2]{};
    void *aux_half[2]{};
    void *query[2]{},*key,*value,*projection[2]{},*beta,*gate[2]{},*up,*down;
    float *kv,*lag,*state,*saved_lag[3]{},*journal;
};
struct Model {
    PD pd[2]{{0},{1}};
    int vocab_mode=0;
    Workspace tmp[2];
    // Slot 67 reuses the full-attention path (i % 4 == 3) for the MTP block.
    static constexpr int draft_slot=67;
    Layer layers[draft_slot+1]{};
    int draft_depth=0;
    int pending_updates=0,commits=0;
    bool verifying=false,mtp_cache=false;
    size_t proposed=0,accepted=0,verify_rows=0,verify_calls=0,draft_steps=0;
    size_t cache_rows=0,cache_batches=0,cache_grouped=0;
    size_t score_pairs=0,wasted_scores=0;
    float *history=nullptr,*concat=nullptr,*draft_h=nullptr;
    const float *hnorm=nullptr,*enorm=nullptr,*shared_norm=nullptr;
    void *eh=nullptr,*draft_kv=nullptr;
    const unsigned char *embedding,*remote_embedding=nullptr;
    unsigned char *embedding_row=nullptr;
    float *remote_scores=nullptr;
    const float *out_norm;
    void *heads[30]{};
    int split,context,batch,embedding_split;
    bool q6,tp,pair,tp_query,tp_output,tp_attention;
    bool tp_gdn,ffn_add=false,resnorm=false;
    size_t ffn_add_calls=0;
    float *partial_kv[2]{};
    float *expanded_kv[2]{};
    bool compact_kv=false,q8_kv=false,draft_kv_bf16=false;
    float *journal_spare[2]{};
    int window_extra=0;
    size_t model_bytes[2]{};
    Model(const char *path,int context,int split,bool tp,bool pair,int batch,bool tp_query,int depth,bool tp_output,bool split_heads,bool parallel_kv=false,bool split_gdn=false,int kv_format=0):
#ifndef D27_TEST
            vocab_mode(tp_query?d27_vocab::mode(depth>0):0),
#endif
            tmp{{pd[0],batch,tp_query,false,kv_format && batch>=64?context:0},
                {pd[1],batch,tp_query,vocab_mode==2,kv_format && batch>=64?context:0}},
            split(split),context(context),batch(batch),
            embedding_split(tp_query?(depth && context>2048?(split_gdn?141568:140032):124160):248320),
            tp(tp),pair(pair),tp_query(tp_query),tp_output(tp_output),tp_attention(split_heads),tp_gdn(split_gdn) {
        require(!tp_gdn || tp_query,"GDN requires TP query");
#ifndef D27_TEST
        const auto *fuse=std::getenv("K200_D27_FFN_ADD");
        ffn_add=tp_query && fuse && !std::strcmp(fuse,"1");
        const auto *norm=std::getenv("K200_D27_RESNORM");
        resnorm=ffn_add && tp_output && norm && !std::strcmp(norm,"1");
        if(ffn_add)std::fprintf(stderr,"K200_D27_FFN_ADD rows=1..8\n");
#endif
        require(!tp_attention||tp_query,"split attention without TP");
        if(kv_format){
            require(tp_attention && tp_gdn && context>=32 && context<=(kv_format==2?16384:14336),"invalid compressed context");
            compact_kv=true;
            q8_kv=kv_format==2;
            // The native request guard excludes prefix checkpoints above
            // 12288 with MTP. Only the new long Q8 profile changes layout.
            draft_kv_bf16=q8_kv && depth && context>14336;
            require(!draft_kv_bf16 || parallel_kv,"long MTP requires parallel KV");
            if(depth>3)window_extra=depth;
            // Additional draft KV at 8k uses 32 MiB on the second PD.
            if(depth && context>4096)embedding_split+=((context-4096)*64/45/32)*32;
            // Split the 4096 bytes saved per packed token equally. Move
            // whole aligned groups of 32 embedding rows (2880 B each).
            if(draft_kv_bf16)embedding_split-=((context-128)*32/45/32)*32;
            for(auto &side:pd){
                auto *arena=tmp[side.id].expanded;
                expanded_kv[side.id]=arena?arena:side.f(2048*((context+1)/2));
            }
        }
        if(parallel_kv){
            require(tp_attention,"parallel KV requires split attention");
            for(auto &d:pd)partial_kv[d.id]=d.f(192*272);
        }
        GGUF f(path);
        q6=gguf_get_tensor_type(f.index.get(),f.lookup("output.weight"))==GGML_TYPE_Q6_K;
        require(!tp_query || (tp && !q6 && split==32 && (batch<=8 ||
                (tp_attention && tp_output && (batch==64 || batch==128)))),"unsupported split query configuration");
        auto output_type=q6?GGML_TYPE_Q6_K:GGML_TYPE_Q4_0;
        auto *src=f.raw("output.weight",5120,248320,output_type);
        size_t offset=0;
        for(int i=0;i<(tp_query?30:8);++i) {
            int chip=tp_query?i/15:1;
            int width=31040;
#ifndef D27_TEST
            if(tp_query)width=(vocab_mode?d27_vocab::packed_widths:d27_vocab::pair_widths)[i%15];
#endif
            heads[i]=pd[chip].alloc(dense_size(5120,width,q6));
            const auto *data=src+ggml_row_size(output_type,5120)*offset;
#ifndef D27_TEST
            if(vocab_mode)require(d27_vocab::pack(chip,heads[i],data,width),"packed vocabulary");
            else
#endif
                require(dense_pack(chip,heads[i],data,5120,width,q6),"head pack");
            offset+=width;
        }
        require(offset==248320,"vocabulary coverage");
        out_norm=f.weight(pd[1],"output_norm.weight",5120);
        // Shard input and output vocabulary together to keep the two HBM
        // budgets balanced. Only one 2880-byte remote row per token is needed.
        const auto *table=f.raw("token_embd.weight",5120,248320,GGML_TYPE_Q4_0);
        const size_t emb_bytes=2880ull*embedding_split;
        auto *emb=static_cast<unsigned char*>(pd[0].alloc(emb_bytes));
        pd[0].copy(emb,table,emb_bytes);
        embedding=emb;
        if(tp_query){
            const size_t other_bytes=2880ull*(248320-embedding_split);
            auto *other=static_cast<unsigned char*>(pd[1].alloc(other_bytes));
            pd[1].copy(other,table+emb_bytes,other_bytes);
            remote_embedding=other;
            embedding_row=static_cast<unsigned char*>(pd[0].alloc(2880*batch));
            remote_scores=pd[0].f(vocab_mode==2?248320:124160);
        }
        for(int i=0;i<64;i++) {
            load_layer(f,i,"blk."+std::to_string(i)+".");
            if(i%8==7)std::fprintf(stderr,"K200_LOADED layers=%d pd0_mib=%.1f pd1_mib=%.1f\n",i+1,
                    pd[0].bytes/1048576.,pd[1].bytes/1048576.);
        }
        require(f.used.size()==755,"not all weights loaded");
        for(auto &d:pd)model_bytes[d.id]=d.bytes;
        // f is destroyed here, before any invocation of the model graph.
    }
#ifndef D27_TEST
#include "attention_split.inc"
#include "wide_model.inc"
#include "gdn_split.inc"
#endif
    void load_layer(GGUF &f,int i,const std::string &p) {
        PD &d=pd[i>=split];
        Layer &l=layers[i];
        l.norm=f.weight(d,p+"attn_norm.weight",5120);
        l.post=f.weight(d,p+"post_attention_norm.weight",5120);
        const int n=i%4==3?12288:16384;
#ifndef D27_TEST
        if(tp_gdn && i%4!=3)load_gdn_halves(f,l,p);
        else if(tp_attention && i%4==3 && i!=draft_slot) load_attention_halves(f,l,p);
        else
#endif
            load_projection(f,l,d,p,n,i==draft_slot);
        const auto out_name=p+(i%4==3?"attn_output.weight":"ssm_out.weight");
        if(tp_output && i!=draft_slot) {
            auto *out=f.raw(out_name,6144,5120,GGML_TYPE_Q4_0);
            const size_t half=ggml_row_size(GGML_TYPE_Q4_0,6144)*2560;
            for(int j=0;j<2;++j) {
                l.projection[j]=pd[j].alloc(dense_size(6144,2560,false));
                require(dense_pack(j,l.projection[j],out+half*j,6144,2560,false),"output shard pack");
            }
        }else l.projection[0]=f.matrix(d,out_name,6144,5120);
        if(!tp) {
            l.gate[0]=f.matrix(d,p+"ffn_gate.weight",5120,17408);
            l.up=f.matrix(d,p+"ffn_up.weight",5120,17408);
            l.down=f.matrix(d,p+"ffn_down.weight",17408,5120);
        } else {
#ifndef D27_TEST
            const auto *g=f.raw(p+"ffn_gate.weight",5120,17408,GGML_TYPE_Q4_0);
            const auto *u=f.raw(p+"ffn_up.weight",5120,17408,GGML_TYPE_Q4_0);
            const auto *w=f.raw(p+"ffn_down.weight",17408,5120,GGML_TYPE_Q4_0);
            for(int j=0;j<2;++j) {
                l.gate[j]=pd[j].alloc(dense_size(5120,8704,false));
                auto *up=pd[j].alloc(dense_size(5120,8704,false));
                auto *down=pd[j].alloc(dense_size(8704,5120,false));
                require(dense_ffn_pack(j,l.gate[j],up,down,g,u,w),"tp pack");
            }
#else
            throw std::runtime_error("TP requires real quant transport");
#endif
        }
    }
    void load_projection(GGUF &f,Layer &l,PD &d,const std::string &p,int n,bool draft) {
        std::string qname=p+(n==12288?"attn_q.weight":"attn_qkv_gate.weight");
        if(tp_query) {
            // The owner keeps Q's second half followed by K,V or beta,alpha.
            // The other PD computes Q's first half. Padding uses zero-scale
            // Q4 blocks and is never consumed by the recurrent graph.
            const auto *raw=f.raw(qname,5120,n,GGML_TYPE_Q4_0);
            const size_t stride=ggml_row_size(GGML_TYPE_Q4_0,5120);
            const int half=n/2,owner=d.id,other=1-owner;
            const int extended=n==16384?8704:8192;
            std::vector<unsigned char> joined(stride*extended);
            std::memcpy(joined.data(),raw+stride*half,stride*half);
            if(n==16384){
                std::memcpy(joined.data()+stride*half,
                    f.raw(p+"ssm_beta_alpha.weight",5120,96,GGML_TYPE_Q4_0),stride*96);
            }else{
                std::memcpy(joined.data()+stride*half,
                    f.raw(p+"attn_k.weight",5120,1024,GGML_TYPE_Q4_0),stride*1024);
                std::memcpy(joined.data()+stride*(half+1024),
                    f.raw(p+"attn_v.weight",5120,1024,GGML_TYPE_Q4_0),stride*1024);
            }
            l.query[other]=pd[other].alloc(dense_size(5120,half,false));
            l.query[owner]=pd[owner].alloc(dense_size(5120,extended,false));
            require(dense_pack(other,l.query[other],raw,5120,half,false),"query prefix pack");
            require(dense_pack(owner,l.query[owner],joined.data(),5120,extended,false),"query+aux pack");
            // Only refreshes need this additional 5.625 MiB. Proposals still
            // use the full Q/K/V block including both query halves.
            if(draft && mtp_cache) {
                const char *only=std::getenv("K200_D27_KV_ONLY");
                if(only && !std::strcmp(only,"1")){
                    require(owner==1 && n==12288,"invalid draft cache owner");
                    draft_kv=d.alloc(dense_size(5120,2048,false));
                    require(dense_pack(1,draft_kv,joined.data()+stride*half,5120,2048,false),"draft K/V pack");
                }
            }
        } else {
            l.query[0]=f.matrix(d,qname,5120,n);
        }
        if(n==12288) {
            if(!tp_query)l.key=f.matrix(d,p+"attn_k.weight",5120,1024);
            if(!tp_query)l.value=f.matrix(d,p+"attn_v.weight",5120,1024);
            l.qn=f.weight(d,p+"attn_q_norm.weight",256);
            l.kn=f.weight(d,p+"attn_k_norm.weight",256);
            l.kv=d.f(draft && draft_kv_bf16?(context+128)*1024:2048*context);
        } else if(!tp_gdn){
            if(!tp_query)l.beta=f.matrix(d,p+"ssm_beta_alpha.weight",5120,96);
            auto *conv=d.f(40960);
            std::vector<float> taps(40960);
            d27_pack_filters(taps.data(),reinterpret_cast<const float*>(
                f.raw(p+"ssm_conv1d.weight",4,10240,GGML_TYPE_F32)));
            d.copy(conv,taps.data(),taps.size()*sizeof(float));
            l.conv=conv;
            l.bias=f.weight(d,p+"ssm_dt.bias",48);
            l.decay=f.weight(d,p+"ssm_a",48);
            l.gated=f.weight(d,p+"ssm_norm.weight",128);
            l.lag=d.f(30720);
            l.state=d.f(48*128*128);
        }
    }
    ~Model(){dense_cleanup();}
    void resume() {
        commits=0;
        ffn_add_calls=0;
        proposed=accepted=verify_rows=verify_calls=draft_steps=0;
        cache_rows=cache_batches=cache_grouped=0;
        score_pairs=wasted_scores=0;
        for(auto &d:pd)d.counts={};
    }
    void reset(){
        resume();
        pending_updates=0;
        if(draft_depth){LAUNCH(pd[1],zero,history,5120);}
        for(int i=0;i<64;i++)if(i%4!=3) {
            if(tp_gdn){
                for(auto &side:pd) {
                    auto &sh=layers[i].gdn[side.id];
                    LAUNCH(side,zero,sh.lag,3*5120);
                    LAUNCH(side,zero,sh.state,24*128*128);
                }
                continue;
            }
            auto &d=pd[i>=split];
            LAUNCH(d,zero,layers[i].lag,30720);
            LAUNCH(d,zero,layers[i].state,48*128*128);
        }
    }
    void layer(int i,int pos,int rows,bool kv_only=false) {
        PD &d=pd[i>=split];auto &a=tmp[d.id];auto &l=layers[i];
        // FFN can leave ordered partial sums in the next layer's query
        // workspace only within the same target pass and on the same PD.
        if(!resnorm || rows<=8 || i==0 || i==split || i==draft_slot){
            LAUNCH(d,norms,a.gate,a.x,a.branch,rows,0);
        }
        LAUNCH(d,norm_apply,a.norm,a.x,l.norm,a.gate,rows);
#ifndef D27_TEST
        if(tp_gdn && i%4!=3){
            recurrent_halves(d,l,rows);
        }else if(tp_attention && i%4==3 && i!=draft_slot){
            attention_halves(d,l,pos,rows);
        }else
#endif
            local_attention(d,a,l,i,pos,rows,kv_only);
        if(kv_only)return;
#ifndef D27_TEST
        if(tp_output && i!=draft_slot) {
            if(rows>8)wide_projection(d,a,l,rows);
            else {
                require(dense_projection(d.id,a.branch,a.out,l.projection[0],l.projection[1],rows,resnorm && rows>1),
                        "output projection");
                if(resnorm && rows>1)LAUNCH(d,resnorm,a.gate,a.x,a.branch,a.branch+rows*2560,rows,1);
            }
            // As for the fused queries, count logical projections on their owner.
            d.counts.q4+=rows;
            if(rows>1)++d.counts.projection_batches;
        }else
#endif
        d.project(a.branch,l.projection[0],a.out,6144,5120,rows);
        if(!resnorm || rows==1 || i==draft_slot)LAUNCH(d,norms,a.gate,a.x,a.branch,rows,1);
        const auto *sums=resnorm && rows>=64 ? a.branch : a.gate;
        LAUNCH(d,norm_apply,a.norm,a.x,l.post,sums,rows);
#ifndef D27_TEST
        if(tp) {
            const bool fused=ffn_add && rows<=8;
            const bool next=resnorm && i+1<64 && i+1!=split;
            if(fused){
                DenseFFNParts parts{};
                require(dense_ffn_parts(d.id,parts,a.norm,l.gate[0],l.gate[1],rows),"TP FFN parts");
                // Read both scratch buffers on this stream before any reuse.
                LAUNCH(d,ffnadd,a.x,parts.local,parts.incoming,rows);
                ++ffn_add_calls;
            }else if(rows>=64)wide_ffn(d,a,l,rows,next);
            else {
                const bool ok=rows==1 ? dense_ffn(d.id,a.branch,a.norm,l.gate[0],l.gate[1])
                    : dense_ffn_many(d.id,a.branch,a.norm,l.gate[0],l.gate[1],rows);
                require(ok,"TP FFN failed");
            }
            for(auto &side:pd) {
                side.counts.q4+=3*rows;
                side.counts.ffn+=rows;
                if(rows>1)++side.counts.ffn_batches;
            }
            if(fused || rows>=64)return; // Residual already applied.
        } else
#endif
        {
#ifndef D27_TEST
            if(pair) {
                require(rows==1 && dense_pair(d.id,a.gate,a.up,l.gate[0],l.up,a.norm,5120,17408),"ffn gate/up");
                d.counts.q4+=2;
            } else
#endif
            {
                d.project(a.gate,l.gate[0],a.norm,5120,17408,rows);
                d.project(a.up,l.up,a.norm,5120,17408,rows);
            }
            for(int j=0;j<rows;++j)LAUNCH(d,glu,a.gate+j*17408,a.up+j*17408);
            d.project(a.branch,l.down,a.gate,17408,5120,rows);
            d.counts.ffn+=rows;
        }
        if(rows==1){LAUNCH(d,add,a.x,a.branch);}
        else {LAUNCH(d,addb,a.x,a.branch,rows);}
    }
    void local_attention(PD &d,Workspace &a,Layer &l,int i,int pos,int rows,bool kv_only){
        const int n=i%4==3?12288:16384;
        float *q=a.q,*k=a.k,*v=a.v;
#ifndef D27_TEST
        if(tp_query) {
            // FFN staging is private to the transport. Reuse the otherwise
            // idle single-chip gate/up workspaces as the two query shards.
            d.finish();
            float *suffix=rows==1?a.gate+n/2:a.up;
            if(rows>=64)wide_gdn_query(d,a,l,rows);
            else require(dense_query(d.id,a.gate,a.norm,l.query[0],l.query[1],n,rows,suffix),"query+aux");
            if(rows==1){
                q=a.gate;
                k=q+n;
                if(i%4==3)v=k+1024;
            }else{
                LAUNCH(d,unpack,a.q,a.k,a.v,a.gate,a.up,n,rows);
            }
            // Logical projections including the appended K,V or beta/alpha.
            const int projections=i%4==3?3:2;
            d.counts.q4+=rows*projections;
            if(rows>1)d.counts.projection_batches+=projections;
        } else
#endif
        {
            d.project(q,l.query[0],a.norm,5120,n,rows);
            if(i%4==3){
                d.project(k,l.key,a.norm,5120,1024,rows);
                d.project(v,l.value,a.norm,5120,1024,rows);
            }else d.project(k,l.beta,a.norm,5120,96,rows);
        }
        if(i%4==3) {
#ifndef D27_TEST
            if(i==draft_slot && draft_kv_bf16){
                require(rows<=8 && (kv_only || rows==1),"invalid draft rotary row count");
                LAUNCH(d,draftbf,l.kv,kv_only?nullptr:q,k,v,l.qn,l.kn,pos,rows,0,context);
            }else
#endif
            if(rows>=2 && rows<=8) {
                LAUNCH(d,ropeb,q,l.kv,k,v,l.qn,l.kn,pos,rows);
            }else for(int j=0;j<rows;++j)
                LAUNCH(d,rope,q+j*12288,l.kv,k+j*1024,v+j*1024,l.qn,l.kn,pos+j);
            if(kv_only)return;
#ifndef D27_TEST
            if(i==draft_slot && rows==1 && use_segments(pos,rows))
                segmented(d,a.out,q,l.kv,pos,rows,4);
            else
#endif
            if(rows==1){LAUNCH(d,attn,a.out,q,l.kv,pos);}
            else {LAUNCH(d,attnb,a.out,q,l.kv,pos,rows);}
        } else {
            LAUNCH(d,filter,q,l.lag,l.conv,rows,verifying?l.saved_lag[0]:nullptr,
                   verifying?l.saved_lag[1]:nullptr,verifying?l.saved_lag[2]:nullptr);
            if(rows==1){
                LAUNCH(d,decay,k,l.bias,l.decay);
            }else{
                LAUNCH(d,decayb,k,l.bias,l.decay,rows);
            }
            // Each pair of 8-row state tiles shares the Q/K loads.
#ifndef D27_TEST
            if(verifying){
                LAUNCH(d,deferp,a.out,l.state,q,k,rows,l.journal,pending_updates);
            }else if(rows>=64){
                LAUNCH(d,deltaw,a.out,l.state,q,k,rows);
            }else
#endif
                LAUNCH(d,deltap,a.out,l.state,q,k,rows);
            LAUNCH(d,mixgate,a.out,l.gated,q,rows);
        }
    }
    void embed(const llama_token *tokens,int pos,int rows) {
        require(rows>=1 && rows<=batch && pos>=0 && pos<=context-rows,"token position out of range");
        for(int j=0;j<rows;++j) {
            require(tokens[j]>=0 && tokens[j]<248320,"token out of range");
            int id=tokens[j];
            auto *table=embedding;
#ifndef D27_TEST
            if(tp_query && id>=embedding_split){
                pd[0].select();
                auto *scratch=embedding_row+2880*j;
                XPU(xpu_memcpy_peer(0,scratch,1,remote_embedding+(id-embedding_split)*2880,2880));
                XPU(xpu_wait());
                table=scratch;
                id=0;
            }
#endif
            LAUNCH(pd[0],token,tmp[0].x+5120*j,table,id);
        }
    }
    void body(const llama_token *tokens,int pos,int rows,bool save_embeddings=false) {
        embed(tokens,pos,rows);
#ifndef D27_TEST
        if(save_embeddings)save_mtp_embeddings(rows);
#else
        (void)save_embeddings;
#endif
        for(int i=0;i<64;i++) {
            if(i==split) {
#ifdef D27_TEST
                std::memcpy(tmp[1].x,tmp[0].x,20480*rows);
#else
                pd[0].finish();
                pd[1].select();
                XPU(xpu_memcpy_peer(1,tmp[1].x,0,tmp[0].x,20480*rows));
                XPU(xpu_wait());
#endif
            }
            layer(i,pos,rows);
        }
    }
    bool adaptive=false;
    float margin=0;
    int read_pick(){
        alignas(64) int result[8];
        pd[1].copy(result,tmp[1].pick,sizeof(result),false);
        require(result[1]>=0 && result[1]<248320,"invalid greedy selection");
        if(tp_query && draft_depth){
            // All split vocabulary paths return the same 32-byte top-two
            // record. Fixed-depth prompt lookup also needs the draft gap.
            float first,second;
            std::memcpy(&first,result,4);
            std::memcpy(&second,result+2,4);
            margin=first-second;
        }
        return result[1];
    }
#ifndef D27_TEST
    void project_scores(const float *normalized,int rows){
        require(tp_query && (rows==1 || (rows==2 && vocab_mode==2)),"split vocabulary rows");
        pd[1].finish();
        auto *scores=tmp[1].scores;
        require(vocab_mode?d27_vocab::scores(scores,remote_scores,normalized,heads,rows):
                           dense_vocab_paired(scores,remote_scores,normalized,heads),"split vocabulary");
        for(auto &side:pd)side.counts.q4+=15*rows;
        if(rows==2)++score_pairs;
    }
    int pick_scores(int row){
        auto &d=pd[1];auto &a=tmp[1];
        const int offset=row*124160;
        LAUNCH(pd[0],top,remote_scores+offset,tmp[0].pick,0);
        LAUNCH(d,top,a.scores+offset,a.pick,124160);
        pd[0].finish();d.finish();d.select();
        XPU(xpu_memcpy_peer(1,a.pick+64*8,0,tmp[0].pick,64*32));
        XPU(xpu_wait());
        LAUNCH(d,top_reduce,a.pick,128);
        return read_pick();
    }
#endif
    int pick_token(const float *normalized) {
#ifndef D27_TEST
        if(tp_query){
            project_scores(normalized,1);
            return pick_scores(0);
        }
#endif
        auto &d=pd[1];auto &a=tmp[1];
        for(int i=0;i<8;i++)d.mat(a.scores+31040*i,heads[i],normalized,5120,31040,q6);
        LAUNCH(d,pick,a.pick,a.scores,0);
        LAUNCH(d,pick,a.pick,a.scores,1);
        return read_pick();
    }

#ifndef D27_TEST
#include "mtp.inc"
#include "prefix.inc"
#include "snapshot.inc"
#endif
    int step(const llama_token *tokens,int pos,int rows,bool predict) {
#ifndef D27_TEST
        // An accepted tail can cross the answer boundary in chat mode.
        // A subsequent non-speculative block must see all accepted updates.
        if(pending_updates){
            for(int i=0;i<64;i++)if(i%4!=3){
                auto &l=layers[i];
                if(tp_gdn){
                    for(auto &d:pd){
                        auto &sh=l.gdn[d.id];
                        if(sh.window){LAUNCH(d,replayh,sh.state,sh.journal,pending_updates);}
                        else {LAUNCH(d,commith,sh.state,sh.journal,pending_updates);}
                    }
                }else{LAUNCH(pd[i>=split],commitp,l.state,l.journal,pending_updates);}
            }
            pending_updates=0;
            ++commits;
        }
#endif
        body(tokens,pos,rows,mtp_cache);
#ifndef D27_TEST
        if(draft_depth){
            normalize_target(rows);
            if(mtp_cache)fill_mtp_cache(pos,rows);
            else for(int j=0;j<rows;j+=8)
                draft(tokens+j,pos+j,std::min(rows-j,8),history+5120*j,true);
            remember(rows);
            return predict?pick_token(history):-1;
        }
#endif
        if(!predict)return -1;
        PD &d=pd[1];auto &a=tmp[1];
        LAUNCH(d,rms,a.norm,a.x+(rows-1)*5120,out_norm);
        return pick_token(a.norm);
    }
};
