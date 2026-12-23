// Both PDs retain their usual GGUF shards. Wide matrix batches only run
// during prefill, never on speculative or single-token decode steps.
    void wide_receive(PD &d,float *dst,const float *src,size_t count){
        d.select();
        XPU(xpu_memcpy_peer(d.id,dst,1-d.id,src,count*sizeof(float)));
        XPU(xpu_wait());
    }
    void wide_gdn_query(PD &d,Workspace &a,Layer &l,int rows){
        const int home=d.id;
        auto &peer=tmp[1-home];
        require(dense_wide_pair(home,a.norm,peer.q,5120,home?8192:8704,home?8704:8192,
                                l.query[0],l.query[1],tmp[0].up,tmp[1].up,rows),"wide GDN projections");
        wide_receive(d,a.gate,peer.up,rows*8192);
    }
    void wide_projection(PD &d,Workspace &a,Layer &l,int rows){
        const int home=d.id;
        auto &peer=tmp[1-home];
        d.finish();
        require(dense_wide_pair(home,a.out,peer.q,6144,2560,2560,l.projection[0],l.projection[1],
                                tmp[0].up,tmp[1].up,rows),"wide output projection");
        wide_receive(d,a.gate,peer.up,rows*2560);
        if(resnorm){
            // a.gate holds one input here, so put the sums in a.branch.
            LAUNCH(d,resnorm,a.branch,a.x,home?a.gate:a.up,home?a.up:a.gate,rows,1);
        }else LAUNCH(d,merge,a.branch,home?a.gate:a.up,home?a.up:a.gate,rows,0);
    }
    void wide_ffn(PD &d,Workspace &a,Layer &l,int rows,bool next){
        const int home=d.id;
        auto &peer=tmp[1-home];
        d.finish();
        require(dense_wide_ffn(home,a.norm,peer.q,l.gate[0],l.gate[1],tmp[0].gate,tmp[1].gate,
                               tmp[0].up,tmp[1].up,tmp[0].branch,tmp[1].branch,rows),"wide FFN");
        // Activation leases have retired, allowing the sum to reuse norm.
        wide_receive(d,a.norm,peer.branch,rows*5120);
        if(next){LAUNCH(d,resnorm,a.gate,a.x,a.branch,a.norm,rows,0);}
        else LAUNCH(d,merge,a.x,a.branch,a.norm,rows,1);
    }
