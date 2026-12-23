// F32 expert routing on KL1. The original image changes the accumulation
// order at tokens==1. Keep all 256 rows together and at least two tokens
// on each PD, so the source and both slices use the same SGEMM reduction.
struct DualRouter {
    static constexpr int width=2048, rows=256;
    static constexpr size_t x_bytes=width*4, y_bytes=rows*4, weights=rows*x_bytes;
    static constexpr size_t max_transfer=2*1024*1024;
    static_assert(weights==max_transfer && 256*x_bytes<=max_transfer && 512*y_bytes<=max_transfer,
                  "router peer transfer bounds");

    ClProgram remote;
    resident::Allocation peer_w,peer_x,peer_y,reference;
    struct alignas(64) Page { uint32_t words[512*rows]; };
    std::unique_ptr<Page> expected,actual;
    int owner=-1;
    size_t calls=0,tokens=0,verified=0,peer_bytes=0;
    long long elapsed_us=0;
    ~DualRouter() {
        if(calls) std::fprintf(stderr,
            "K200_DUAL_ROUTER pd=%d calls=%zu tokens=%zu verified=%zu peer_bytes=%zu elapsed_us=%lld\n",
            owner,calls,tokens,verified,peer_bytes,elapsed_us);
    }
    static bool flag(const char *name) {
        const char *v=std::getenv(name);
        return v && !std::strcmp(v,"1");
    }
    static bool requested(const ggml_tensor *y) {
        return y && y->op==GGML_OP_MUL_MAT && y->ne[0]==rows && y->ne[1]>=4 && y->ne[1]<=512 &&
               (flag("K200_DUAL_ROUTER") || flag("K200_DUAL_ROUTER_ORACLE")) && router_f32::shape(y);
    }
    static bool aligned(const void *p) { return p && !(uintptr_t(p)%32); }
    static char *at(void *p,size_t off) { return static_cast<char *>(p)+off; }
    static bool eligible(const ggml_tensor *y) {
        if(!requested(y) || !router_f32::storage_ok(y)) return false;
        const auto *w=y->src[0],*x=y->src[1];
        const size_t m=y->ne[1];
        return aligned(w->data) && aligned(x->data) && aligned(y->data) &&
               ggml_nbytes(w)==weights && ggml_nbytes(x)==m*x_bytes && ggml_nbytes(y)==m*y_bytes &&
               w->nb[1]==x_bytes && x->nb[1]==x_bytes && y->nb[1]==y_bytes;
    }
    static bool reserve(resident::Allocation &a,int pd,size_t n) {
        return n && n<=max_transfer && n%32==0 && a.reserve(pd,n) &&
               a.pd==pd && a.bytes>=n && aligned(a.ptr);
    }
    static bool transfer(int dst,void *out,int src,void *in,size_t n) {
        if(src<0 || src>1 || (dst!=-1 && dst!=1-src) || !n || n>max_transfer ||
           n%32 || !aligned(out) || !aligned(in)) return false;
        select(dst==-1 ? src : dst);
        const int rc=dst==-1 ? kunlun::copy(out,in,n,kunlun::device_to_host)
                             : xpu_memcpy_peer(dst,out,src,in,n);
        const int wait=kunlun::wait();
        if(rc || wait) {
            std::fprintf(stderr,"K200_DUAL_ROUTER_COPY_ERROR dst=%d src=%d bytes=%zu rc=%d wait=%d\n",
                         dst,src,n,rc,wait);
            return false;
        }
        return true;
    }
    static bool submit(int pd,ClProgram &p,void *out,void *w,void *x,int m) {
        if(m<2 || m>256 || !p.fn || p.device!=pd || !aligned(out) || !aligned(w) || !aligned(x))
            return false;
        select(pd);
        q8_matrix::Arguments a;
        a.add(out); a.add(w); a.add(x); a.add(width); a.add(rows); a.add(m);
        GGML_ASSERT(a.bytes==36);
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
    bool compare(ggml_tensor *y) {
        const size_t n=ggml_nbytes(y);
        if(!transfer(-1,actual->words,owner,y->data,n) ||
           !transfer(-1,expected->words,owner,reference.ptr,n)) return false;
        if(!std::memcmp(actual->words,expected->words,n)) return true;
        for(size_t i=0;i<n/4;++i) if(actual->words[i]!=expected->words[i]) {
            std::fprintf(stderr,
                "K200_DUAL_ROUTER_MISMATCH pd=%d token=%zu row=%zu got=%08x expected=%08x\n",
                owner,i/rows,i%rows,actual->words[i],expected->words[i]);
            break;
        }
        return false;
    }
    bool execute(ggml_tensor *y,RouterProgram &local,bool oracle) {
        const int m=int(y->ne[1]), left=(m+1)/2, right=m-left, other=1-owner;
        auto *w=y->src[0],*x=y->src[1];
        if(!reserve(peer_w,other,weights) || !reserve(peer_x,other,right*x_bytes) ||
           !reserve(peer_y,other,right*y_bytes)) return false;
        if(oracle) {
            if(!actual) actual.reset(new(std::nothrow) Page);
            if(!expected) expected.reset(new(std::nothrow) Page);
            if(!actual || !expected || !reserve(reference,owner,m*y_bytes)) return false;
            ggml_tensor full=*y;
            full.data=reference.ptr;
            local.run(owner,&full);
        }
        local.load(owner,router_image,sizeof(router_image),router_entry);
        remote.load(other,router_image,sizeof(router_image),router_entry);
        // Reuse scratch allocations only. Reload all weights on each call
        // so a mutation or a new model at the same address is always visible.
        if(!transfer(other,peer_w.ptr,owner,w->data,weights) ||
           !transfer(other,peer_x.ptr,owner,at(x->data,left*x_bytes),right*x_bytes)) return false;
        if(!submit(other,remote,peer_y.ptr,peer_w.ptr,peer_x.ptr,right)) return false;
        const bool started=submit(owner,local,y->data,w->data,x->data,left);
        const bool peer_ok=finish(other);
        const bool home_ok=started && finish(owner);
        if(!peer_ok || !home_ok) return false;
        if(!transfer(owner,at(y->data,left*y_bytes),other,peer_y.ptr,right*y_bytes)) return false;
        if(oracle) {
            if(!compare(y)) return false;
            if(!verified) std::fprintf(stderr,"K200_DUAL_ROUTER_VERIFIED pd=%d tokens=%d bytes=%zu\n",
                                      owner,m,m*y_bytes);
            ++verified;
        }
        peer_bytes+=weights+right*(x_bytes+y_bytes);
        return true;
    }
    bool run(int pd,ggml_tensor *y,RouterProgram &local,OrderedCl &batch) {
        if((pd!=0 && pd!=1) || (owner!=-1 && owner!=pd) || !eligible(y)) return false;
        owner=pd;
        batch.drain("dual-router");
        const bool oracle=flag("K200_DUAL_ROUTER_ORACLE");
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        const bool ok=execute(y,local,oracle);
        select(pd);
        if(!ok) {
            std::fprintf(stderr,"K200_DUAL_ROUTER_FAILED pd=%d tokens=%lld oracle=%d\n",
                         pd,(long long)y->ne[1],int(oracle));
            return false;
        }
        elapsed_us+=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
        ++calls;
        tokens+=size_t(y->ne[1]);
        return true;
    }
};
