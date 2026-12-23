    // Gate and up have 34 tiles per weight. Use 17 tiles on every cluster
    // over both weights, with the same NT256/KT128 path as the stream.
    if (!pair && rows>=2 && rows<=8 && g.k==5120 && g.n==8704 &&
        enabled("KUNLUN_DENSE_TILE_STREAM") && enabled("KUNLUN_DENSE_TILE_TUNING") &&
        !d27_reference() && state.id==id && gate.impl_->ready && up.impl_->ready &&
        !gate.impl_->panel && !up.impl_->panel && !gate.impl_->panel_only && !up.impl_->panel_only &&
        prepared && prepared->chunks()==1 && prepared->matches(id,5120,rows,InputType::f32,generation)) {
        const auto c=prepared->chunk(0);
        const auto overlap=[](const void *a,size_t na,const void *b,size_t nb){
            const auto x=uintptr_t(a),y=uintptr_t(b);
            return x<=y ? y-x<na : x-y<nb;
        };
        const auto safe=[&](const void *p){
            return !overlap(p,bytes,input,size_t(rows)*5120*4) &&
                   !overlap(p,bytes,output,size_t(rows)*5120*4) &&
                   !overlap(p,bytes,gate.data(),g.payload_bytes) &&
                   !overlap(p,bytes,up.data(),u.payload_bytes) &&
                   !overlap(p,bytes,down.data(),d.payload_bytes) &&
                   !overlap(p,bytes,c.values,c.values_bytes) &&
                   !overlap(p,bytes,c.scales,c.scales_bytes);
        };
        if (c.rows!=rows || c.first || c.padded_rows!=rows || c.kp!=5120 || c.components!=1 ||
            !c.values || !c.scales || !safe(gate_output) || !safe(up_output) ||
            overlap(gate_output,bytes,up_output,bytes))return drain();
        select(id);
        const auto *gs=static_cast<const char*>(gate.data())+g.scale_offset;
        const auto *us=static_cast<const char*>(up.data())+u.scale_offset;
        native_launch(common_program(state,70,"d27-ffn",true),
            {native_arg(gate_output),native_arg(c.values),native_arg(gate.data()),native_arg(gs),
             native_arg(c.scales),native_arg(up_output),native_arg(up.data()),native_arg(us),native_arg(rows)},8);
        state.stats.paths[1]+=2;
        state.stats.calls+=2;
        state.stats.chunks+=2;
        state.activation->stats.prepared_matmuls+=2;
        state.activation->stats.prepared_chunks+=2;
        matmuls[id]+=2;
        pair=true;
    }
