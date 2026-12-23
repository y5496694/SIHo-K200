// Optional single-card speculative decoding. Never copy logits, recurrent
// memory or hidden vectors to the host. Share target token and vocabulary
// tables for draft generation, and validate each candidate with the 64 layers.
    void enable_mtp(const char *path,int depth) {
        require(tp_query && !q6 && batch>=std::max(3,depth+1) && depth>=1 && depth<=(tp_gdn?7:3),"bad MTP configuration");
        GGUF f(path,18);
        const std::string prefix="blk.64.";
        const std::string next=prefix+"nextn.";
        const char *cache=std::getenv("K200_D27_MTP_CACHE");
        mtp_cache=cache && !std::strcmp(cache,"1");
        load_layer(f,draft_slot,prefix);
        eh=f.matrix(pd[1],next+"eh_proj.weight",10240,5120);
        hnorm=f.weight(pd[1],next+"hnorm.weight",5120);
        enorm=f.weight(pd[1],next+"enorm.weight",5120);
        shared_norm=f.weight(pd[1],next+"shared_head_norm.weight",5120);
        require(f.used.size()==15,"unexpected MTP block");
        history=pd[1].f(5120*(batch+1));
        concat=pd[1].f(10240*batch);
        draft_h=pd[1].f(5120);
        // Attention overwrites the invalid suffix. Keep short convolution
        // snapshots, but journal only the inputs to the FP32 rank-one update
        // for each speculative row instead of saving the entire matrix.
        for(int i=0;i<64;++i)if(i%4!=3){
            if(tp_gdn){
                for(auto &side:pd){
                    auto &sh=layers[i].gdn[side.id];
                    if(depth>3){
                        // The long filter already supports a lag inside the window.
                        // Before the first verification it occupies the first 3 rows.
                        require(!compact_kv || window_extra==depth,"MTP window depth changed");
                        sh.window=compact_kv?sh.lag:side.f((depth+3)*5120);
                        sh.journal=side.f(7168*depth);
                        // Compact KV sessions have one free journal per chip.
                        // Each verification retires its own previous journal.
                        auto &spare=compact_kv?journal_spare[side.id]:sh.scratch;
                        if(!spare)spare=side.f(7168*depth);
                        continue;
                    }
                    sh.journal=side.f(24*8*3*160);
                    for(int r=0;r<depth;++r)sh.saved[r]=side.f(3*5120);
                }
                continue;
            }
            auto &d=pd[i>=split];
            layers[i].journal=d.f(48*8*3*160);
            for(int r=0;r<depth;++r)layers[i].saved_lag[r]=d.f(30720);
        }
        const char *mode=std::getenv("K200_D27_ADAPTIVE");
        adaptive=mode && !std::strcmp(mode,"1");
        require(!adaptive || depth==5 || depth==7,"invalid adaptive journal");
        draft_depth=depth;
        std::fprintf(stderr,"K200_MTP depth=%d pd0_mib=%.1f pd1_mib=%.1f\n",
                     depth,pd[0].bytes/1048576.,pd[1].bytes/1048576.);
    }
    // The embedding table is split across PDs. Save the exact vectors that
    // have already been assembled on PD0. concat is idle in the target pass.
    void save_mtp_embeddings(int rows){
        auto &d=pd[1];
        pd[0].finish();d.finish();d.select();
        XPU(xpu_memcpy_peer(1,concat,0,tmp[0].x,20480*rows));
        XPU(xpu_wait());
    }
    void fill_mtp_cache(int pos,int rows){
        require(tp_query && draft_depth && !verifying && rows>=1 && rows<=batch &&
                rows<=128 && pos>=0 && pos<=context-rows,"MTP cache range");
        auto &d=pd[1];auto &a=tmp[1];
        // history[0] is the preceding token's state. history[1..rows] has
        // just been written by normalize_target on this same default stream.
        LAUNCH(d,mtpcat,a.q,concat,history,enorm,hnorm,rows);
        d.finish();
        // Keep both SD calls at their original row counts. Wide SD changes
        // quantization, the K tile and the order of summing partial results.
        for(int j=0;j<rows;j+=8){
            const int n=std::min(rows-j,8);
            d.project(a.x+j*5120,eh,a.q+j*10240,10240,5120,n);
        }
        refresh_kv(pos,rows);
    }
    void refresh_kv(int pos,int rows){
        auto &d=pd[1];auto &a=tmp[1];auto &l=layers[draft_slot];
        LAUNCH(d,norms,a.gate,a.x,a.branch,rows,0);
        LAUNCH(d,norm_apply,a.norm,a.x,l.norm,a.gate,rows);
        d.finish();
        for(int j=0;j<rows;j+=8){
            const int n=std::min(rows-j,8);
            if(draft_kv){
                // One physical projection contains two logical matrices.
                d.project(a.up+j*2048,draft_kv,a.norm+j*5120,5120,2048,n);
                d.counts.q4+=n;
                if(n>1)++d.counts.projection_batches;
            }else{
                require(dense_query(1,a.gate,a.norm+j*5120,l.query[0],l.query[1],12288,n,
                                    a.up+j*8192),"MTP cache projection");
                d.counts.q4+=3*n;
                if(n>1)d.counts.projection_batches+=3;
            }
            if(n>1){
                ++cache_batches;
                cache_grouped+=n;
            }
        }
        if(draft_kv_bf16){
            LAUNCH(d,draftbf,l.kv,static_cast<float*>(nullptr),a.up,static_cast<const float*>(nullptr),
                   l.qn,l.kn,pos,rows,draft_kv?2048:8192,context);
        }else{LAUNCH(d,mtpkv,l.kv,a.up,l.kn,pos,rows,draft_kv?2048:8192);}
        draft_steps+=rows;
        cache_rows+=rows;
    }
    void normalize_target(int rows) {
        auto &d=pd[1];auto &a=tmp[1];
        if(rows==1){LAUNCH(d,rms,history+5120,a.x,out_norm);}
        else for(int j=0;j<rows;j+=64){
            LAUNCH(d,rmsb,history+5120*(j+1),a.x+5120*j,out_norm,std::min(64,rows-j));
        }
    }
    void remember(int rows) {
        pd[1].finish();
        pd[1].select();
        XPU(xpu_memcpy(history,history+rows*5120,20480,XPU_DEVICE_TO_DEVICE));
        XPU(xpu_wait());
    }
    int draft(const llama_token *tokens,int pos,int rows,const float *prev,bool cache_only){
        require(cache_only||rows==1,"expected one draft token");
        auto &d=pd[1];auto &a=tmp[1];
        embed(tokens,pos,rows);
        // Target normalization may still be reading a.x on PD1 while PD0
        // prepares token vectors. Do not overwrite a.x with the peer copy
        // until both the source write and destination read have retired.
        pd[0].finish();d.finish();d.select();
        XPU(xpu_memcpy_peer(1,a.x,0,tmp[0].x,20480*rows));
        XPU(xpu_wait());
        if(mtp_cache){
            LAUNCH(d,mtpcat,concat,a.x,prev,enorm,hnorm,rows);
        }else for(int j=0;j<rows;++j){
            LAUNCH(d,rms,concat+j*10240,a.x+j*5120,enorm);
            LAUNCH(d,rms,concat+j*10240+5120,prev+j*5120,hnorm);
        }
        d.project(a.x,eh,concat,10240,5120,rows);
        if(cache_only && draft_kv){
            refresh_kv(pos,rows);
            return -1;
        }
        layer(draft_slot,pos,rows,cache_only);
        draft_steps+=rows;
        if(cache_only){
            cache_rows+=rows;
            if(rows>1){++cache_batches;cache_grouped+=rows;}
            return -1;
        }
        LAUNCH(d,rms,draft_h,a.x,shared_norm);
        return pick_token(draft_h);
    }
    std::vector<int> speculate(int anchor,int pos,int depth,const llama_vocab *vocab,PromptLookup *lookup=nullptr) {
        require(0<depth && depth<=draft_depth && pos+depth<context,"invalid draft depth");
        llama_token group[8]={anchor};
        float trust=1.f,gaps[7]{};
        int n=1,copied=0;
        bool direct=false;
        if(lookup && draft_kv){
            copied=lookup->continuation(group+1,depth);
            for(int j=1;j<=copied;++j){
                if(llama_vocab_is_eog(vocab,group[j])){copied=0;break;}
            }
            if(copied){
                // Only the K/V cache for the anchor is needed. Preserve the
                // one-row EH projection and the preceding target history.
                draft(group,pos,1,history,true);
                direct=true;
                n+=copied;
                std::fill_n(gaps,copied,1.f);
            }
        }
        for(int i=0;!direct && i<depth;++i) {
            group[n]=draft(group+i,pos+i,1,i?draft_h:history,false);
            gaps[i]=margin;
            ++n;
            if(lookup && !i && depth>1 && margin>=1.f && !llama_vocab_is_eog(vocab,group[1])){
                const int found=lookup->extend(group[1],group+2,depth-1);
                while(copied<found && !llama_vocab_is_eog(vocab,group[2+copied])){
                    gaps[1+copied]=1.f;
                    ++copied;
                }
                if(copied){
                    n+=copied;
                    break;
                }
            }
            if(adaptive){
                // Calibrated on draft logit gaps. This only controls the
                // next proposal. The target validates every sampled ID.
                const float p=margin<.4f?.22f:margin<1.f?.30f:margin<2.f?.50f:
                              margin<3.f?.70f:margin<4.f?.77f:margin<6.f?.90f:.98f;
                trust*=p;
                // Long chains are only useful with a matching history. Keep
                // learned proposals identical to the normal adaptive policy.
                if(i>=4 || trust<.50f)break;
            }
            if(llama_vocab_is_eog(vocab,group[n-1]))break;
        }
        proposed+=n-1;
        verifying=true;
        body(group,pos,n);
        verifying=false;
        verify_rows+=n;++verify_calls;
        normalize_target(n);
        std::vector<int> verified;
        // A high draft gap predicts reuse of the next score row. Only
        // read its decision if this row matches and is not an end token.
        bool second=false;
        for(int j=0;j<n;++j){
            const bool both=!second && vocab_mode==2 && j+1<n && gaps[j]>=1.f;
            if(!second)project_scores(history+(j+1)*5120,both?2:1);
            const int id=pick_scores(second?1:0);
            verified.push_back(id);
            if(llama_vocab_is_eog(vocab,id)||j+1==n||id!=group[j+1]){
                if(both)++wasted_scores;
                break;
            }
            second=both;
        }
        const int kept=int(verified.size());
        pending_updates=kept-1;
        accepted+=kept-1;
        if(copied)lookup->record(copied,direct?kept-1:std::max(0,kept-2),direct);
        if(draft_depth>3){
            for(int i=0;i<64;++i)if(i%4!=3)
                for(auto &sh:layers[i].gdn)sh.lag=sh.window+(kept-1)*5120;
        }else if(kept<n) {
            // The correction has not been embedded yet. Swap to the state
            // after the anchor and the accepted prefix, not the correction.
            for(int i=0;i<64;++i)if(i%4!=3){
                auto &l=layers[i];
                if(tp_gdn){
                    for(auto &sh:l.gdn)std::swap(sh.lag,sh.saved[kept-1]);
                }else std::swap(l.lag,l.saved_lag[kept-1]);
            }
        }
        // The anchor already used target h[pos-1]. For later accepted
        // positions replace speculative KV using verified target states.
        if(kept>1)draft(group+1,pos+1,kept-1,history+5120,true);
        remember(kept);
        return verified;
    }
