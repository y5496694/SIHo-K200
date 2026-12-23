// Q6_K expert down projection, eight routes of width 512 -> 2048.
// The vector image defines -1 as a zero-filled slot. Only private route
// copies may be masked/remapped. No weights or IDs persist between calls.
struct DualQ6Route {
    static constexpr size_t expert_bytes=2048*2*210;
    static constexpr size_t activation=8*512*4, result=8*2048*4;
    static constexpr size_t cap=2*1024*1024;
    struct alignas(32) Route { int id[8]; };
    struct alignas(32) Counts { int n[64]; };
    struct alignas(64) Page { uint32_t words[cap/4]; };
    static_assert(sizeof(Route)==32 && sizeof(Counts)==256 && expert_bytes%32==0,"Q6 route ABI");

    ClProgram remote;
    resident::Allocation peer_w,peer_x,peer_y,peer_ids,peer_done,local_ids,ref_y;
    std::unique_ptr<Page> actual,expected;
    Route routes[512], mapped[256];
    int owner=-1;
    size_t prompt=0,decode=0,verified=0,weight_bytes=0,other_bytes=0;
    long long prompt_us=0,decode_us=0;
    ~DualQ6Route() {
        if(prompt || decode) std::fprintf(stderr,
            "K200_DUAL_Q6 pd=%d prompt=%zu decode=%zu verified=%zu weight_bytes=%zu other_bytes=%zu prompt_us=%lld decode_us=%lld\n",
            owner,prompt,decode,verified,weight_bytes,other_bytes,prompt_us,decode_us);
    }
    static bool oracle() {
        const char *v=std::getenv("K200_DUAL_Q6_ORACLE");
        return v && !std::strcmp(v,"1");
    }
    static bool enabled(int m) {
        // Preserve the existing short verification/reuse path.
        if(m!=1 && (m<4 || m>512)) return false;
        const char *v=std::getenv("K200_DUAL_Q6");
        if(!v || !std::strcmp(v,"0")) return oracle();
        return !std::strcmp(v,"1") || !std::strcmp(v,m==1 ? "decode" : "prefill");
    }
    static char *at(void *p,size_t offset) { return static_cast<char*>(p)+offset; }
    static bool aligned(const void *p) { return p && !(uintptr_t(p)%32); }
    static bool reserve(resident::Allocation &a,int pd,size_t n) {
        return n && !(n%32) && a.reserve(pd,n) && a.pd==pd && a.bytes>=n && aligned(a.ptr);
    }
    // Host is -1, used solely for route metadata, completion counters
    // and optional full-output verification.
    static bool transfer(int dst,void *out,int src,void *in,size_t n) {
        if(!n || n%32 || !aligned(out) || !aligned(in) || dst==src) return false;
        select(dst==-1 ? src : dst);
        for(size_t i=0;i<n;i+=cap) {
            const size_t bytes=std::min(n-i,cap);
            const int rc=dst==-1 ? kunlun::copy(at(out,i),at(in,i),bytes,kunlun::device_to_host)
                : src==-1 ? kunlun::copy(at(out,i),at(in,i),bytes,kunlun::host_to_device)
                : xpu_memcpy_peer(dst,at(out,i),src,at(in,i),bytes);
            const int wait=kunlun::wait();
            if(rc || wait) {
                std::fprintf(stderr,"K200_DUAL_Q6_COPY_ERROR dst=%d src=%d bytes=%zu rc=%d wait=%d\n",
                             dst,src,bytes,rc,wait);
                return false;
            }
        }
        return true;
    }
    static bool submit(int pd,ClProgram &p,void *y,void *w,void *x,void *ids,void *counts,int m,int stride) {
        if(!p.fn || p.device!=pd || m<1 || m>512 || stride<8 || stride>1024 || stride%8) return false;
        select(pd);
        q8_matrix::Arguments a;
        a.add(y); a.add(w); a.add(x); a.add(ids); a.add(counts);
        a.add(m); a.add(stride); a.add(512); a.add(4096);
        GGML_ASSERT(a.bytes==56);
        if(xpu_launch_config(4,16) || xpu_launch_async(p.fn)) return false;
        ko_native_receipt::submitted(pd,1,0);
        return true;
    }
    static bool finish(int pd) {
        select(pd);
        if(kunlun::wait()) return false;
        ko_native_receipt::completed(pd,1,0);
        return true;
    }
    static bool receipt_ok(int pd,void *ptr,int m) {
        Counts c{};
        if(!transfer(-1,&c,pd,ptr,sizeof(c))) return false;
        for(int i=0;i<64;++i) if(c.n[i]!=m*256) {
            std::fprintf(stderr,"K200_DUAL_Q6_RECEIPT_FAILED pd=%d lane=%d got=%d expected=%d\n",
                         pd,i,c.n[i],m*256);
            return false;
        }
        return true;
    }
    bool compare(void *out,size_t n) {
        if(!actual) actual.reset(new(std::nothrow) Page);
        if(!expected) expected.reset(new(std::nothrow) Page);
        if(!actual || !expected) return false;
        for(size_t off=0;off<n;off+=cap) {
            const size_t bytes=std::min(n-off,cap);
            if(!transfer(-1,actual->words,owner,at(out,off),bytes) ||
               !transfer(-1,expected->words,owner,at(ref_y.ptr,off),bytes)) return false;
            if(!std::memcmp(actual->words,expected->words,bytes)) continue;
            for(size_t j=0;j<bytes/4;++j) if(actual->words[j]!=expected->words[j]) {
                std::fprintf(stderr,"K200_DUAL_Q6_MISMATCH pd=%d word=%zu got=%08x expected=%08x\n",
                    owner,off/4+j,actual->words[j],expected->words[j]);
                break;
            }
            return false;
        }
        return true;
    }
    bool stage(ggml_tensor *w,ggml_tensor *x,ggml_tensor *ids,int m,int first,int right) {
        const int other=1-owner;
        const size_t stride=ids->nb[1];
        if(stride==sizeof(Route)) {
            if(!transfer(-1,routes,owner,ids->data,m*sizeof(Route))) return false;
        } else {
            for(int r=0;r<m;++r)
                if(!transfer(-1,&routes[r],owner,at(ids->data,r*stride),sizeof(Route))) return false;
        }
        // Validate before masking, including IDs in the owner-only half.
        for(int r=0;r<m;++r) for(int id:routes[r].id)
            if(id < -1 || id>=256) return false;
        for(int r=0;r<right;++r) mapped[r]=routes[first+r];
        if(m==1) {
            for(int j=0;j<4;++j) { mapped[0].id[j]=-1; routes[0].id[j+4]=-1; }
            if(!reserve(local_ids,owner,sizeof(Route)) ||
               !transfer(owner,local_ids.ptr,-1,routes,sizeof(Route))) return false;
        }
        bool used[256]{};
        for(int r=0;r<right;++r) for(int id:mapped[r].id) if(id>=0) used[id]=true;
        int index[256], unique=0;
        for(int e=0;e<256;++e) if(used[e]) index[e]=unique++;
        for(int r=0;r<right;++r) for(int &id:mapped[r].id) if(id>=0) id=index[id];
        // Empty expert sets are legal. Use a valid aligned pointer, and
        // the kernel will skip every weights read for the all--1 slots.
        const size_t wb=expert_bytes*unique;
        if(!reserve(peer_w,other,std::max<size_t>(wb,32)) ||
           !reserve(peer_x,other,right*activation) || !reserve(peer_y,other,right*result) ||
           !reserve(peer_ids,other,right*sizeof(Route)) || !reserve(peer_done,other,sizeof(Counts))) return false;
        for(int begin=0;begin<256;) {
            if(!used[begin]) { ++begin; continue; }
            int end=begin+1;
            while(end<256 && used[end]) ++end;
            if(!transfer(other,at(peer_w.ptr,index[begin]*expert_bytes),owner,
                         at(w->data,begin*expert_bytes),(end-begin)*expert_bytes)) return false;
            begin=end;
        }
        weight_bytes+=wb;
        return transfer(other,peer_x.ptr,owner,at(x->data,first*activation),right*activation) &&
               transfer(other,peer_ids.ptr,-1,mapped,right*sizeof(Route));
    }

    bool execute(ggml_tensor *t,ClProgram &local,void *done,int m,bool verify) {
        const int other=1-owner;
        auto *w=t->src[0],*x=t->src[1],*ids=t->src[2];
        const int left=(m+1)/2, first=m==1 ? 0 : left, right=m-first;
        const int stride=int(ids->nb[1]/4);
        if(!stage(w,x,ids,m,first,right)) return false;
        Counts zero{};
        if(verify) {
            if(!reserve(ref_y,owner,m*result) || !transfer(owner,done,-1,&zero,sizeof(zero)) ||
               !submit(owner,local,ref_y.ptr,w->data,x->data,ids->data,done,m,stride) ||
               !finish(owner) || !receipt_ok(owner,done,m)) return false;
        }
        remote.load(other,ko_q6_routed_vector_image,sizeof(ko_q6_routed_vector_image),ko_q6_routed_vector_entry);
        if(!transfer(owner,done,-1,&zero,sizeof(zero)) ||
           !transfer(other,peer_done.ptr,-1,&zero,sizeof(zero))) return false;
        if(!submit(other,remote,peer_y.ptr,peer_w.ptr,peer_x.ptr,peer_ids.ptr,peer_done.ptr,right,8)) return false;
        const bool started=submit(owner,local,t->data,w->data,x->data,m==1 ? local_ids.ptr : ids->data,
                                  done,left,m==1 ? 8 : stride);
        const bool peer_ok=finish(other);
        const bool local_ok=started && finish(owner);
        if(!peer_ok || !local_ok || !receipt_ok(other,peer_done.ptr,right) || !receipt_ok(owner,done,left)) return false;
        const size_t off=m==1 ? result/2 : 0, bytes=right*result-off;
        if(!transfer(owner,at(t->data,first*result+off),other,at(peer_y.ptr,off),bytes)) return false;
        other_bytes+=right*activation+bytes;
        if(verify) {
            if(!compare(t->data,m*result)) return false;
            ++verified;
            if(!(m==1 ? decode : prompt)) std::fprintf(stderr,
                "K200_DUAL_Q6_VERIFIED pd=%d tokens=%d bytes=%zu\n",owner,m,m*result);
        }
        return true;
    }

    // ko_dot::shape/storage and graph PD/range preflight run before dispatch.
    // This path is limited to the vector kernel with eight activation slots.
    bool run(int pd,ggml_tensor *t,ClProgram &local,resident::Allocation &done) {
        if((pd!=0 && pd!=1) || (owner!=-1 && owner!=pd) || !t || !storage(t) ||
           t->op!=GGML_OP_MUL_MAT_ID || !aligned(t->data)) return false;
        owner=pd;
        auto *w=t->src[0],*x=t->src[1],*ids=t->src[2];
        const int m=int(ids->ne[1]);
        if(!enabled(m) || w->type!=GGML_TYPE_Q6_K || w->ne[0]!=512 || w->ne[1]!=2048 || w->ne[2]!=256 ||
           w->nb[2]!=expert_bytes || ggml_nbytes(w)!=256*expert_bytes ||
           x->ne[1]!=8 || ggml_nbytes(x)!=m*activation || ggml_nbytes(t)!=m*result ||
           !aligned(w->data) || !aligned(x->data) || !aligned(ids->data) || ids->nb[1]%32 ||
           ids->nb[1]<32 || ids->nb[1]>4096 || ggml_nbytes(ids)!=(m-1)*ids->nb[1]+sizeof(Route) ||
           !aligned(done.ptr) || done.pd!=pd || done.bytes<sizeof(Counts)) return false;
        const bool verify=oracle();
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        const bool ok=execute(t,local,done.ptr,m,verify);
        select(pd);
        if(!ok) {
            std::fprintf(stderr,"K200_DUAL_Q6_FAILED pd=%d tokens=%d oracle=%d\n",pd,m,int(verify));
            return false;
        }
        const auto us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
        if(m==1) { ++decode; decode_us+=us; }
        else { ++prompt; prompt_us+=us; }
        return true;
    }
};
