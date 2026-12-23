// Each chip keeps 12 query heads plus its 2 KV heads. 6144 + 512 + 512
// rows give equal 7168-row projections with the same reduction shape as
// 6144 and 8192. No cache row needs to cross the chip boundary.
    void load_attention_halves(GGUF &f,Layer &l,const std::string &p){
        constexpr size_t pitch=5120/32*18;
        auto raw=[&](const char *name,int n){
            return f.raw(p+name,5120,n,GGML_TYPE_Q4_0);
        };
        auto *q=raw("attn_q.weight",12288);
        auto *k=raw("attn_k.weight",1024);
        auto *v=raw("attn_v.weight",1024);
        for(int j=0;j<2;++j){
            auto &side=pd[j];
            l.query[j]=side.alloc(dense_size(5120,7168,false));
            require(dense_pack_slices(j,l.query[j],5120,7168,
                    {{q+pitch*6144*j,6144},{k+pitch*512*j,512},{v+pitch*512*j,512}}),
                    "split attention pack");
            l.half[j].qn=f.weight(side,p+"attn_q_norm.weight",256);
            l.half[j].kn=f.weight(side,p+"attn_k_norm.weight",256);
            // Time-pairs of 2048 floats need a final padded pair for odd capacities.
            if(compact_kv){
                l.half[j].kv=expanded_kv[j];
                l.half[j].compact=static_cast<unsigned*>(side.alloc((q8_kv?2304:4096)*((context+1)/2)));
            }else l.half[j].kv=side.f(2048*((context+1)/2));
        }
    }

    bool use_segments(int pos,int rows) const {
        return partial_kv[0] && pos>=128 && rows<=8;
    }

    void segmented(PD &d,float *dst,float *q,float *kv,int pos,int rows,int groups){
        auto *parts=partial_kv[d.id];
        if(groups==4 && draft_kv_bf16){
            require(rows==1 && pos>=128 && pos<context,"invalid compact draft query");
            LAUNCH(d,segmentsbf,parts,q,kv,pos,context);
        }else{LAUNCH(d,segments,parts,q,kv,pos,rows,groups);}
        LAUNCH(d,collect,dst,parts,q,rows,groups);
        ++d.counts.segments;
    }

    void attention_halves(PD &owner,Layer &l,int pos,int rows){
        const int home=owner.id,other=1-home;
        Workspace &a=tmp[home];
        owner.finish();
        if(rows>8) {
            require(dense_wide_pair(home,a.norm,tmp[other].q,5120,7168,7168,
                                    l.query[0],l.query[1],tmp[0].up,tmp[1].up,rows),"wide QKV");
        }else require(dense_attention_query(home,tmp[0].up,tmp[1].up,a.norm,l.query[0],l.query[1],rows),
                     "split attention query");
        owner.counts.q4+=rows*3;
        if(rows>1)owner.counts.projection_batches+=3;
        // Wide prefill rotates two slices before one chronological attention
        // pass. The three queries per lane retain their own causal stops.
        const int step=rows>8?16:8;
        // Rotate all new slices before expanding the compact cache once.
        // The two PDs have disjoint buffers and ordered default streams.
        if(compact_kv){
            for(int j=0;j<2;++j){
                auto &side=pd[j];auto &w=tmp[j];auto &sh=l.half[j];
                for(int base=0;base<rows;base+=8){
                    LAUNCH(side,ropeh,w.q+6144*base,sh.kv,w.up+7168*base,sh.qn,sh.kn,pos+base,std::min(rows-base,8));
                }
                if(q8_kv){LAUNCH(side,kvq8,sh.kv,sh.compact,pos,rows,context);}
                else{LAUNCH(side,kvbf,sh.kv,sh.compact,pos,rows,context);}
            }
        }
        // The rotation launches have consumed all QKV values in up on
        // the same stream. Keep output off gate until expansion is dead.
        const bool share=tmp[home].expanded!=nullptr;
        for(int base=0;base<rows;base+=step)for(int j=0;j<2;++j){
            auto &side=pd[j];
            auto &w=tmp[j];
            auto &sh=l.half[j];
            const int n=std::min(rows-base,8);
            if(!compact_kv)LAUNCH(side,ropeh,w.q+6144*base,sh.kv,w.up+7168*base,sh.qn,sh.kn,pos+base,n);
            float *dst=rows==1 && j==home?a.out+home*3072:(share?w.up:w.gate);
            if(step==16){
                if(!compact_kv)LAUNCH(side,ropeh,w.q+6144*(base+8),sh.kv,w.up+7168*(base+8),sh.qn,sh.kn,pos+base+8,8);
                LAUNCH(side,attnh16,dst+3072*base,w.q+6144*base,sh.kv,pos+base);
            }else if(use_segments(pos+base,n))
                segmented(side,dst+3072*base,w.q+6144*base,sh.kv,pos+base,n,2);
            else {LAUNCH(side,attnh,dst+3072*base,w.q+6144*base,sh.kv,pos+base,n);}
        }
        // The two CL streams have no dependencies until the join. Fence
        // both before recycling the staging buffers or reading the peer.
        pd[other].finish();
        owner.finish();
        owner.select();
        auto *incoming=rows==1?a.out+other*3072:(share?a.gate:a.up);
        auto *peer=share?tmp[other].up:tmp[other].gate;
        XPU(xpu_memcpy_peer(home,incoming,other,peer,rows*3072*4));
        XPU(xpu_wait());
        if(rows>1){
            auto *local=share?a.up:a.gate;
            LAUNCH(owner,joinh,a.out,home?incoming:local,home?local:incoming,rows);
        }
    }
