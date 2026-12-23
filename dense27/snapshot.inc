// One opt-in export of the exact cursor used by restore_prefix(). Only the
// live KV rows precede the cursor. A multiple of eight always ends on a KV pair.
    size_t document_file(int fd,bool load,const llama_token *ids,int length) {
        static_assert(sizeof(llama_token)==4 && sizeof(float)==4);
        require(fd>2 && ids && length>=96 && length<context && length%8==0 &&
                tp_attention && tp_gdn && !pending_updates && !verifying,
                "invalid document checkpoint");
        struct stat st{};
        const auto pos=lseek(fd,0,SEEK_CUR);
        const size_t kv_bytes=size_t(length)*(q8_kv?1152:(compact_kv?2048:4096));
        const size_t draft_bytes=draft_depth?size_t(length)*8192:0;
        const size_t bytes=length*4+kv_bytes*32+draft_bytes+
                           (prefix_words(0)+prefix_words(1))*4;
        require(pos>0 && !fstat(fd,&st) && S_ISREG(st.st_mode) &&
                st.st_size==pos+off_t(load?bytes:0),"wrong document checkpoint size");
        auto exact=[&](void *src,size_t n) {
            auto p=static_cast<char*>(src);
            while(n){
                ssize_t z=load?::read(fd,p,n) : ::write(fd,p,n);
                if(z<0 && errno==EINTR)continue;
                require(z>0,"document checkpoint I/O failed");
                n-=z;p+=z;
            }
        };
        std::vector<llama_token> key(ids,ids+length);
        exact(key.data(),length*4);
        require(std::equal(key.begin(),key.end(),ids),"document token mismatch");
        std::vector<unsigned> host(1<<20);
        for(auto &d:pd){
            auto transfer=[&](void *device,size_t n) {
                require(device,"absent document buffer");
                auto p=static_cast<char*>(device);
                while(n){
                    const size_t piece=std::min(n,host.size()*sizeof(unsigned));
                    if(!load)d.copy(host.data(),p,piece,false);
                    exact(host.data(),piece);
                    if(load)d.copy(p,host.data(),piece);
                    p+=piece;n-=piece;
                }
            };
            auto &buffer=prefix_buffer[d.id];
            if(!buffer && load)buffer=d.f(prefix_words(d.id));
            transfer(buffer,prefix_words(d.id)*4);
            for(int i=3;i<64;i+=4) {
                auto &sh=layers[i].half[d.id];
                transfer(compact_kv?static_cast<void*>(sh.compact):sh.kv,kv_bytes);
            }
            if(d.id && draft_bytes)transfer(layers[draft_slot].kv,draft_bytes);
        }
        require(lseek(fd,0,SEEK_CUR)==pos+off_t(bytes),"incomplete document checkpoint");
        if(load)prefix_ids.swap(key);
        return bytes;
    }
