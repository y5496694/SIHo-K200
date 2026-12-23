// Split independent output rows of one contiguous Q4_K/Q6_K projection.
// The original 8-row CL tiles and FP32 arithmetic remain unchanged.
// Both devices are idle at the graph boundary under the runtime mutex.
struct DualRows {
    resident::Allocation peer_w,peer_x,peer_y,local_y;
    // A new model can reuse old device addresses. Never reuse a cached
    // slice after a transfer, copy, clear or release of a weight buffer.
    struct Weight { resident::Allocation copy; bool ready=false; };
    using Source=std::pair<uintptr_t,std::pair<uintptr_t,size_t>>;
    std::map<Source,Weight> mirrored;
    size_t retained=0,reused=0;
    uint64_t revision=0;
    ClProgram vector,lookup;
    size_t calls=0,weight_bytes=0,other_bytes=0;
    int owner=-1;
    ~DualRows() {
        if(calls)std::fprintf(stderr,"K200_DUAL_ROWS pd=%d calls=%zu weights=%zu other=%zu retained=%zu reused=%zu\n",
                              owner,calls,weight_bytes,other_bytes,retained,reused);
    }

    static bool enabled() {
        const char *v=std::getenv("K200_DUAL_ROWS");
        return v && std::strcmp(v,"1")==0;
    }

    static bool eligible(const ggml_tensor *t){
        if(!t || t->op!=GGML_OP_MUL_MAT || !t->src[0] || !t->src[1])return false;
        const auto *w=t->src[0],*x=t->src[1];
        const long k=w->ne[0],n=w->ne[1],m=ggml_nrows(x);
        const int b=w->type==GGML_TYPE_Q4_K ? 144 : w->type==GGML_TYPE_Q6_K ? 210 : 0;
        if(!b || !w->data || !x->data || !t->data || x->type!=GGML_TYPE_F32 ||
           t->type!=GGML_TYPE_F32 || w->view_src || t->view_src || w->extra)return false;
        const auto dst=uintptr_t(t->data);
        auto overlap=[&](const ggml_tensor *src){
            const auto p=uintptr_t(src->data);
            return dst>=p ? dst-p<ggml_nbytes(src) : p-dst<ggml_nbytes(t);
        };
        return !overlap(w) && !overlap(x) && k>=256 && k<=8192 && !(k%256) && n>=1024 && n<=248320 && !(n%16) &&
               m>=1 && m<=128 && x->ne[0]==k && t->ne[0]==n && ggml_nrows(t)==m &&
               ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(t) &&
               w->nb[1]==size_t(k/256)*b && ggml_nbytes(w)==size_t(n)*w->nb[1] &&
               ggml_nbytes(x)==size_t(m*k)*4 && ggml_nbytes(t)==size_t(m*n)*4 &&
               ggml_nbytes(w)<=420ull*1024*1024 && ggml_nbytes(w)%128==0 &&
               ggml_nbytes(t)<=16ull*1024*1024 && ggml_nbytes(w)>=512*1024 &&
               !((uintptr_t(w->data)|uintptr_t(x->data)|uintptr_t(t->data))&31);
    }

    static bool transfer(int dst,void *out,int src,const void *in,size_t bytes){
        select(dst);
        constexpr size_t cap=2*1024*1024;
        for(size_t i=0;i<bytes;i+=cap) {
            const int rc=xpu_memcpy_peer(dst,static_cast<char*>(out)+i,src,
                  static_cast<const char*>(in)+i,std::min(cap,bytes-i));
            if(kunlun::wait() || rc)return false;
        }
        return true;
    }
    bool run(int home,ggml_tensor *t,OrderedCl *batch,ClProgram &local,bool lut) {
        GGML_ASSERT(eligible(t) && (home==0 || home==1) && (owner==-1 || owner==home));
        if(batch)batch->drain("dual-projection");
        owner=home;
        // On allocation and transport errors the dispatcher needs its own PD.
        struct Restore {int home; ~Restore(){select(home);}} restore{home};
        const int other=1-home;
        auto *w=t->src[0],*x=t->src[1];
        const int k=w->ne[0],half=w->ne[1]/2,m=ggml_nrows(x);
        const size_t wb=ggml_nbytes(w)/2,xb=ggml_nbytes(x),yb=ggml_nbytes(t)/2;
        const int stride=ggml_type_size(w->type);
        GGML_ASSERT(!lut || (stride==144 && m<=3));
        if(revision!=dual_revision) {
            mirrored.clear();
            retained=0;
            revision=dual_revision;
        }
        const auto *second=static_cast<const char*>(w->data)+wb;
        const Source key{uintptr_t(w->buffer),{uintptr_t(second),wb}};
        const bool fixed=dual_read_only(w->buffer) && w->op==GGML_OP_NONE;
        auto found=mirrored.find(key);
        const bool hit=fixed && found!=mirrored.end() && found->second.ready;
        const bool keep=fixed && (hit || retained+wb<=512ull*1024*1024);
        auto discard=[&]() {
            if(keep && !hit)mirrored.erase(key);
            return false;
        };
        auto &right=keep?mirrored[key].copy:peer_w;
        if(!right.reserve(other,wb) || !peer_x.reserve(other,xb) || !peer_y.reserve(other,yb) ||
           (m>1 && !local_y.reserve(home,yb)))return discard();
        ClProgram &remote=lut?lookup:vector;
        if(lut)remote.load(other,ko_q4_row_lookup_image,sizeof(ko_q4_row_lookup_image),ko_q4_row_lookup_entry);
        else remote.load(other,ko_k_vector_dma_image,sizeof(ko_k_vector_dma_image),ko_k_vector_dma_entry);
        if(hit) {
            ++reused;
        } else {
            if(!transfer(other,right.ptr,home,second,wb))return discard();
            if(keep) {
                // A failed allocation or copy must not create a cache hit.
                dual_sources.emplace(w->buffer,true);
                mirrored.at(key).ready=true;
                retained+=wb;
            }
            weight_bytes+=wb;
        }
        if(!transfer(other,peer_x.ptr,home,x->data,xb))return false;
        auto submit=[&](int pd,ClProgram &p,void *y,const void *weights,const void *input){
            select(pd);
            q8_matrix::Arguments a;
            a.add(y);a.add(weights);a.add(input);a.add(k);a.add(half);a.add(m);a.add(stride);
            GGML_ASSERT(a.bytes==40 && p.fn && p.device==pd);
            if(xpu_launch_config(4,16) || xpu_launch_async(p.fn))return false;
            ko_native_receipt::submitted(pd,1,0);
            return true;
        };
        auto finish=[](int pd){
            select(pd);
            if(kunlun::wait())return false;
            ko_native_receipt::completed(pd,1,0);
            return true;
        };
        if(!submit(other,remote,peer_y.ptr,right.ptr,peer_x.ptr))return false;
        const bool started=submit(home,local,m==1?t->data:local_y.ptr,w->data,x->data);
        // Drain all submitted work even on an error on the other device.
        const bool remote_ok=finish(other);
        const bool local_ok=started && finish(home);
        if(!remote_ok || !local_ok)return false;
        for(int r=0;r<m;++r){
            float *out=static_cast<float*>(t->data)+r*half*2;
            if(m>1) {
                const int rc=kunlun::copy(out,static_cast<float*>(local_y.ptr)+r*half,half*4,kunlun::device_to_device);
                if(kunlun::wait() || rc)return false;
            }
            if(!transfer(home,out+half,other,static_cast<float*>(peer_y.ptr)+r*half,half*4))return false;
        }
        ++calls;
        other_bytes+=xb+yb;
        return true;
    }
};
