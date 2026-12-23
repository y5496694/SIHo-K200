    if(head){
        const auto valid=[](const CommonQ4ActivationChunk &c){
            return c.kp==5120 && c.rows==1 && c.padded_rows==1 && !c.first && c.components==2 &&
                   c.values && c.scales && c.values_bytes>=4*5120+1024 && c.scales_bytes>=64 &&
                   !((uintptr_t(c.values)|uintptr_t(c.scales))&63);
        };
        if(!valid(l.chunks[0]))return reject(CommonQ4PairStatus::Lease);
        if(second_row){
            if(&weight0!=&weight1 || second_row->chunks()!=1 ||
               !second_row->matches(id,5120,1,InputType::f32,generation) || !valid(second_row->chunk(0)))
                return reject(CommonQ4PairStatus::Lease);
            const auto &other=*second_row->impl_;
            if(!other.storage || other.storage==l.storage || !other.storage->quant || !other.storage->scale)
                return reject(CommonQ4PairStatus::Lease);
            Range extra[]={{(uintptr_t)other.input,other.input_bytes},
                {(uintptr_t)other.storage->quant->data(),other.storage->quant->size()},
                {(uintptr_t)other.storage->scale->data(),other.storage->scale->size()}};
            for(auto z:extra){
                if(!z.p || z.bytes>UINTPTR_MAX-z.p)return reject(CommonQ4PairStatus::Alias);
                for(auto o:outputs)if(overlap(o,z))return reject(CommonQ4PairStatus::Alias);
                for(auto in:inputs)if(overlap(in,z))return reject(CommonQ4PairStatus::Alias);
            }
        }
    }
