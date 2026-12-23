// One checkpoint for independent requests. Only its token key lives on the
// host. Target and draft KV rows below the checkpoint are never overwritten
// by suffix writes. A miss invalidates that key before a new prefill begins.
    std::vector<llama_token> prefix_ids;
    float *prefix_buffer[2]{};

    int prefix_length(const llama_token *ids,int count,int width,bool fixed_document) {
        const int length=int(prefix_ids.size());
        // A previously short suffix can become part of a wide GEMM in
        // a longer request. A fixed document is always tiled independently
        // of its question, so extending the question cannot change its tiles.
        bool same_blocks=fixed_document || length%width==0 || count/width*width<=length;
        if(ids && length>0 && count>length && same_blocks && std::equal(prefix_ids.begin(),prefix_ids.end(),ids))
            return length;
        prefix_ids.clear();
        return 0;
    }

    size_t prefix_words(int id) const {
        const int begin=id&&!tp_gdn?split:0,end=id||tp_gdn?64:split;
        const int recurrent=(end-end/4)-(begin-begin/4);
        return recurrent*(tp_gdn?24*128*128+15360:48*128*128+30720)+
               ((id==1 && draft_depth>0)?5120:0);
    }

    void copy_prefix(bool restore) {
        const size_t state_size=(tp_gdn?24:48)*128*128,lag_size=tp_gdn?15360:30720;
        for(auto &d:pd) {
            const int begin=d.id&&!tp_gdn?split:0,end=d.id||tp_gdn?64:split;
            const bool with_history=d.id==1 && draft_depth>0;
            const size_t words=prefix_words(d.id);
            if(!words)continue;
            d.finish();
            d.select();
            // PD owns and releases this allocation like the live state.
            float *&buffer=prefix_buffer[d.id];
            if(!buffer && !restore)buffer=d.f(words);
            require(buffer,"missing prefix checkpoint");
            float *cursor=buffer;
            auto transfer=[&](float *live,size_t size) {
                XPU(xpu_memcpy(restore?live:cursor,restore?cursor:live,
                               size*sizeof(float),XPU_DEVICE_TO_DEVICE));
                cursor+=size;
            };
            for(int i=begin;i<end;++i)if(i%4!=3) {
                auto &sh=layers[i].gdn[d.id];
                transfer(tp_gdn?sh.state:layers[i].state,state_size);
                // Speculation can swap lag with a saved buffer. Always access
                // the live pointer at the time of the copy.
                transfer(tp_gdn?sh.lag:layers[i].lag,lag_size);
            }
            if(with_history)transfer(history,5120);
            XPU(xpu_wait());
        }
    }

    void save_prefix(const llama_token *ids,int length) {
        require(ids && length>0 && length<context && !verifying && !pending_updates,
                "expected a committed prefix with room for a suffix");
        prefix_ids.clear();
        copy_prefix(false);
        prefix_ids.assign(ids,ids+length);
    }

    void restore_prefix() {
        require(!prefix_ids.empty() && !verifying,"no valid prefix checkpoint");
        copy_prefix(true);
        // Unapplied journal entries belong to the discarded suffix.
        pending_updates=0;
    }
