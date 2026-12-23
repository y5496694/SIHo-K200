// Keep each recurrent head on one chip from convolution through gating.
// Both chips compute 96 beta/alpha columns in formerly padded space. The
// 4096- and 4352-column projections preserve the original K64/K128 sums.
    void load_gdn_halves(GGUF &f,Layer &l,const std::string &p){
        constexpr size_t pitch=5120/32*18;
        auto *q=f.raw(p+"attn_qkv_gate.weight",5120,16384,GGML_TYPE_Q4_0);
        auto *ba=f.raw(p+"ssm_beta_alpha.weight",5120,96,GGML_TYPE_Q4_0);
        auto *conv=reinterpret_cast<const float*>(f.raw(p+"ssm_conv1d.weight",4,10240,GGML_TYPE_F32));

        for(auto &d:pd){
            const int j=d.id;
            l.bias_half[j]=f.weight(d,p+"ssm_dt.bias",48);
            l.decay_half[j]=f.weight(d,p+"ssm_a",48);
            auto &sh=l.gdn[j];
            // Q, K, three V groups and three Z groups. Import the selected
            // 1024-row sections directly into each matrix's final layout.
            auto block=[&](int i){return DenseSlice{q+pitch*1024*(2*i+j),1024};};
            l.query[j]=d.alloc(dense_size(5120,4096,false));
            l.aux_half[j]=d.alloc(dense_size(5120,4352,false));
            require(dense_pack_slices(j,l.query[j],5120,4096,
                    {block(0),block(1),block(2),block(3)}),"GDN low pack");
            require(dense_pack_slices(j,l.aux_half[j],5120,4352,
                    {block(4),block(5),block(6),block(7),{ba,96},{nullptr,160}}),"GDN high pack");
            std::vector<float> taps(4*5120);
            d27_pack_filter_half(taps.data(),conv,j);
            sh.conv=d.f(taps.size());
            d.copy(sh.conv,taps.data(),taps.size()*4);
            sh.gated=f.weight(d,p+"ssm_norm.weight",128);
            sh.lag=d.f((3+window_extra)*5120);
            sh.state=d.f(24*128*128);
        }
    }

    void recurrent_halves(PD &owner,Layer &l,int rows) {
        const int home=owner.id,other=1-home;
        auto &a=tmp[home];
        owner.finish();
        require(dense_gdn_pair(home,a.norm,tmp[other].norm,l.query[0],l.aux_half[0],l.query[1],l.aux_half[1],
                              tmp[0].q,tmp[0].up,tmp[1].q,tmp[1].up,rows),"GDN pair");
        owner.counts.q4+=rows*2;
        if(rows>1)owner.counts.projection_batches+=2;
        for(int j:{home,other}){
            auto &w=tmp[j];
            auto &sh=l.gdn[j];
            auto *first=sh.window?sh.window:sh.saved[0],*third=sh.window?sh.window:sh.saved[2];
            LAUNCH(pd[j],npack,w.q,w.up,sh.lag,sh.conv,rows,verifying?first:nullptr,
                   verifying?sh.saved[1]:nullptr,verifying?third:nullptr,
                   w.q+4096*rows,l.bias_half[j],l.decay_half[j],j);
        }
        for(int j:{home,other}){
            auto &side=pd[j];
            auto &sh=l.gdn[j];
            auto &w=tmp[j];
            if(verifying && sh.window){
                // The prior journal becomes free only for subsequent work
                // on this same stream. Both PDs retire before the layer exits.
                auto &spare=compact_kv?journal_spare[j]:sh.scratch;
                LAUNCH(side,verifyh,w.gate,sh.state,w.q,w.up,w.q+4096*rows,rows,sh.journal,spare,pending_updates,j);
                std::swap(sh.journal,spare);
            }else if(verifying){
                LAUNCH(side,ndefer,w.gate,sh.state,w.q,w.up,w.q+4096*rows,rows,sh.journal,pending_updates);
            }else{
                LAUNCH(side,ndelta,w.gate,sh.state,w.q,w.up,w.q+4096*rows,rows);
            }
            LAUNCH(side,nfinish,w.gate,sh.gated,w.up,rows);
        }
        pd[other].finish();
        owner.finish();
        wide_receive(owner,a.up,tmp[other].gate,rows*3072);
        LAUNCH(owner,gdnjoin,a.out,home?a.up:a.gate,home?a.gate:a.up,rows);
    }
