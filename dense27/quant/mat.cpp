#include "mat.h"
#include <kunlun/k200.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

namespace {
namespace kl=kunlun;
namespace xd=baidu::xpu::api;
struct Matrix {
    int k,n;
    bool q6;
    std::vector<std::unique_ptr<kl::CommonQ4Weight>> q;
    std::vector<std::unique_ptr<kl::Q6KWeight>> h;
};
struct PD {
    struct Block {const void *up,*down;};
    std::unordered_map<const void*,Block> blocks;
    std::unique_ptr<kl::Buffer> hidden, activation, partial, incoming;
    kl::Kernel glu;
    std::unique_ptr<kl::Buffer> up_rows;
    size_t ffn=0,batches=0;
    std::unique_ptr<kl::Buffer> linear,swish;
    bool unchained=false;
    std::unordered_map<const void*,Matrix> m;
    kl::CommonQ4Workspace q,vocab_second;
    kl::Q6KWorkspace h;
    xd::Context *ctx=nullptr;
    float *tmp=nullptr;
    size_t q4=0,q6=0,pairs=0,bytes=0;
    ~PD() {
        if(ctx) xd::destroy_context(ctx);
        if(tmp) xpu_free(tmp);
    }
};
PD* states[2]{};
bool compact_enabled(){
    static const bool enabled=[](){
        const char *option=std::getenv("K200_D27_COMPACT");
        return option && std::strcmp(option,"1")==0;
    }();
    return enabled;
}
void setup(){
    static const bool done=[](){
        setenv("KUNLUN_KERNEL_DIR", KL_KERNEL_DIR,1);
        setenv("KUNLUN_DENSE_ONCHIP","1",1);
        setenv("KUNLUN_DENSE_STREAM","1",1);
        setenv("GGML_KUNLUN_DENSE_TP_DEVICES","0,1",1);
        setenv("GGML_KUNLUN_DENSE_TP_ATTENTION","1",1);
        setenv("GGML_KUNLUN_DENSE_TP_OUTPUT_PROJECTIONS","1",1);
        setenv("KUNLUN_DENSE_SMALL_COUNTERS","1",1);
        setenv("KUNLUN_DENSE_SHORT_QUANT","1",1);
        if(compact_enabled())setenv("KUNLUN_DENSE_COMPACT_DIRECT","1",1);
        for(auto key : {"KUNLUN_DENSE_SMALL_BATCH","KUNLUN_DENSE_BATCH_EIGHT",
                         "KUNLUN_DENSE_TILE_TUNING","KUNLUN_DENSE_TILE_STREAM",
                         "KUNLUN_DENSE_TILE_BALANCED","KUNLUN_DENSE_CHAIN","KUNLUN_DENSE_BATCH_CHAIN"})
            setenv(key,"1",1);
        unsetenv("KUNLUN_DENSE_FFN_PANEL");
        unsetenv("KUNLUN_DENSE_JOINT_PANEL");
        unsetenv("KUNLUN_Q6_K_LEGACY");
        return true;
    }();
    (void)done;
}
bool valid(int pd){return pd==0 || pd==1;}
bool aligned(const void *p){return p && !(uintptr_t(p)&255);}
int width(int k){return k==17408?8704:k;}
int rows(int n){return n==248320?31040:n;}
Matrix *find(int pd,const void* w,int k,int n,bool q6){
    if(!valid(pd)||!states[pd])return nullptr;
    auto &m=states[pd]->m;
    auto it=m.find(w);
    if(it==m.end() || it->second.k!=k || it->second.n!=n || it->second.q6!=q6)return nullptr;
    return &it->second;
}
// One device quantizes the active rows on its default stream. The peer uses
// the same values and scales through a lease over its existing Q4 workspace.
// peer_input identifies the non-overlapping input region for the lease only.
bool compact_transfer(int pd,const float *x,const void *peer_input,int k,int rows,
                      kl::CommonQ4ActivationLease (&leases)[2]){
    const int other=1-pd;
    auto &q=states[pd]->q;
    if(!kl::common_q4_prepare_compact_submit(q,pd,x,k,rows,1,leases[pd]))return false;
    kl::common_q4_prepare_complete(q);
    const kl::CommonQ4CompactTarget target{other,&states[other]->q,&leases[other],peer_input};
    // The FFN down projection reuses the quantization buffers, so complete
    // this peer copy before enqueueing either FFN shard.
    return kl::common_q4_broadcast_compact(leases[pd],&target,1);
}
}
size_t dense_size(int k,int n,bool q6) {
    setup();
    if(k<=0||n<=0||k%32||n%32||n>248320||k>17408)return 0;
    if(q6) return kl::q6_k_size(k,rows(n))*(n/rows(n));
    if(width(k)!=k && n!=5120)return 0;
    return kl::common_q4_size(width(k),rows(n))*(k/width(k))*(n/rows(n));
}
// Older and candidate libraries do not expose the head layout.
extern "C" bool d27_head_upload(kl::CommonQ4Weight &,const void *,size_t) __attribute__((weak));

extern "C" bool d27_ffn_available() __attribute__((weak));
extern "C" bool d27_ffn_upload(kl::CommonQ4Weight &,const void *,size_t) __attribute__((weak));

extern "C" bool d27_rows_upload(kl::CommonQ4Weight &,const unsigned char *const *,int,int)
    __attribute__((weak));

static bool pack_matrix(int pd,void *weights,const void *src_host,int k,int n,bool q6,bool packed_head,bool packed_ffn=false,
                        const DenseGroups *groups=nullptr){
    if(groups && (q6 || packed_head || packed_ffn || n>7168 || width(k)!=k || rows(n)!=n ||
                  !d27_rows_upload || src_host!=groups->base[0]))return false;
    if(packed_ffn && (!d27_ffn_upload || packed_head || q6 || k!=5120 || n!=8704))return false;
    if(packed_head && (!d27_head_upload || q6 || k!=5120 || n!=8704))return false;
    size_t bytes=dense_size(k,n,q6);
    const char *guard=getenv("K200_GUARDED");
    if(!guard || strcmp(guard,"1") || !bytes || !valid(pd) || !aligned(weights) || !src_host)return false;
    kl::select(pd);
    if(!states[pd])states[pd]=new PD;
    auto &s=*states[pd];
    if(s.m.count(weights))return false;
    Matrix w{k,n,q6,{},{}};
    auto dst=static_cast<unsigned char*>(weights);
    auto src=static_cast<const unsigned char*>(src_host);
    int block=rows(n);
    if(q6){
        size_t part=kl::q6_k_size(k,block);
        for(int i=0;i<n;i+=block){
            auto a=std::make_unique<kl::Q6KWeight>(pd,k,block,dst,part);
            const size_t len=size_t(k/256)*210*block;
            a->upload(src,len);
            w.h.push_back(std::move(a));
            dst+=part;src+=len;
        }
    }else{
        int col=width(k);
        const size_t part=kl::common_q4_size(col,block);
        const size_t pitch=col/32*18;
        std::vector<unsigned char> host;
        if(col!=k)host.resize(pitch*block);
        for(int i=0;i<n;i+=block)for(int j=0;j<k;j+=col){
            auto a=std::make_unique<kl::CommonQ4Weight>(pd,col,block,dst,part);
            a->skip_panel_before_upload();
            auto data=src+size_t(i)*(k/32)*18;
            if(col!=k){
                for(int r=0;r<block;++r)memcpy(host.data()+r*pitch,data+(size_t(r)*k+j)/32*18,pitch);
                data=host.data();
            }
            if(groups){
                if(!d27_rows_upload(*a,groups->base,n/32,groups->stride))return false;
            }else if(packed_ffn){
                if(!d27_ffn_upload(*a,data,pitch*block))return false;
            }else if(packed_head){
                if(!d27_head_upload(*a,data,pitch*block))return false;
            }else a->upload(data,pitch*block);
            w.q.push_back(std::move(a));
            dst+=part;
        }
        if(col!=k && !s.tmp){
            s.ctx=xd::create_context();
            if(!s.ctx||xpu_malloc(reinterpret_cast<void**>(&s.tmp),2*n*sizeof(float),XPU_MEM_HBM))return false;
        }
    }
    s.bytes+=bytes;
    s.m.emplace(weights,std::move(w));
    return true;
}

bool dense_pack(int pd,void *weights,const void *src_host,int k,int n,bool q6){
    return pack_matrix(pd,weights,src_host,k,n,q6,false);
}

bool dense_pack_slices(int pd,void *weights,int k,int n,std::initializer_list<DenseSlice> parts){
    DenseGroups groups;
    if(!groups.assemble(k,n,parts))return false;
    if(d27_rows_upload && __builtin_cpu_supports("avx2"))
        return pack_matrix(pd,weights,groups.base[0],k,n,false,false,false,&groups);
    // Older runtimes and non-AVX2 hosts still consume a contiguous GGUF matrix.
    std::vector<unsigned char> all(size_t(k/32)*n*18);
    groups.gather(all.data(),k,n);
    return dense_pack(pd,weights,all.data(),k,n,false);
}

bool dense_mat(int pd,float *y,const void *weights,const float *x,int k,int n,bool q6){
    auto w=find(pd,weights,k,n,q6);
    if(!w||!x||!y||x==y)return false;
    auto &s=*states[pd];
    kl::select(pd);
    if(q6){
        int i=0;
        for(auto &a:w->h){
            kl::q6_k_matmul_submit(s.h,pd,y+i,*a,x);
            i+=rows(n);
        }
        kl::check(kl::wait());
        ++s.q6;
    }else{
        if(k!=width(k)){
            kl::common_q4_matmul(s.q,pd,s.tmp,*w->q[0],x,1);
            kl::common_q4_matmul(s.q,pd,s.tmp+n,*w->q[1],x+width(k),1);
            if(xd::add<float>(s.ctx,s.tmp,s.tmp+n,y,n))return false;
            kl::check(kl::wait());
        }else{
            int i=0;
            for(auto &a:w->q){
                kl::common_q4_matmul(s.q,pd,y+i,*a,x,1);
                i+=rows(n);
            }
        }
        ++s.q4;
    }
    return true;
}

bool dense_pair(int pd,float *a,float *b,const void *wa,const void *wb,const float *x,int k,int n) {
    auto u=find(pd,wa,k,n,false),v=find(pd,wb,k,n,false);
    if(!u||!v||!a||!b||!x||a==b||a==x||b==x||u->q.size()!=1||v->q.size()!=1)return false;
    auto &s=*states[pd];
    kl::select(pd);
    kl::CommonQ4ActivationLease lease;
    const auto g=s.pairs+1;
    if(kl::common_q4_prepare(s.q,pd,x,k,1,kl::InputType::f32,g,lease)){
        // The fused pair kernel accepts 4352/8704-wide dense shards only.
        // Full-width gate and up share one quantized input and run in order
        // so the same GEMV partial buffer can serve both projections.
        const bool ok=k==5120&&n==17408
            ? kl::common_q4_matmul_shared(s.q,pd,a,*u->q[0],lease,g) &&
              kl::common_q4_matmul_shared(s.q,pd,b,*v->q[0],lease,g)
            : kl::common_q4_matmul_pair(s.q,pd,a,b,*u->q[0],*v->q[0],lease,g);
        if(ok){
            ++s.pairs;
            s.q4+=2;
            return true;
        }
    }
    return dense_mat(pd,a,wa,x,k,n,false) && dense_mat(pd,b,wb,x,k,n,false);
}
void dense_cleanup(){
    for(int i=0;i<2;i++)if(states[i]){
        auto &s=*states[i];
        kl::select(i);kl::check(kl::wait());
        fprintf(stderr,"DENSE27 pd=%d matrices=%zu bytes=%zu q4=%zu q6=%zu pairs=%zu\n",
                i,s.m.size(),s.bytes,s.q4,s.q6,s.pairs);
        fprintf(stderr,"DENSE27 pd=%d ffn_tp=%zu batches=%zu\n",i,s.ffn,s.batches);
        delete states[i];states[i]=nullptr;
    }
}

bool dense_ffn_pack(int pd,void *gate,void *up,void *down,const void *src_gate,const void *src_up,const void *src_down){
    if(!valid(pd)||!src_gate||!src_up||!src_down)return false;
    if(!states[pd]||!states[pd]->hidden)setenv("K200_D27_TP","1",1);
    constexpr size_t pitch=8704/32*18, bytes=5120*pitch;
    auto g=static_cast<const unsigned char*>(src_gate)+pd*bytes;
    auto u=static_cast<const unsigned char*>(src_up)+pd*bytes;
    auto d=static_cast<const unsigned char*>(src_down)+pd*pitch;
    static const bool panel=[](){
        const auto *v=std::getenv("K200_D27_FFN_PANEL");
        if(!v || std::strcmp(v,"1"))return false;
        const bool ok=d27_ffn_upload && d27_ffn_available && d27_ffn_available();
        std::fprintf(stderr,"DENSE27 FFN panel=%d\n",int(ok));
        return ok;
    }();
    if(!pack_matrix(pd,gate,g,5120,8704,false,false,panel) ||
       !pack_matrix(pd,up,u,5120,8704,false,false,panel))return false;
    if(!dense_pack_slices(pd,down,8704,5120,{{d,5120}}))return false;
    auto &s=*states[pd];
    s.blocks.emplace(gate,PD::Block{up,down});
    if(!s.hidden){
        kl::select(pd);
        s.hidden=std::make_unique<kl::Buffer>(pd,5120*4*8);
        s.incoming=std::make_unique<kl::Buffer>(pd,5120*4*8);
        s.activation=std::make_unique<kl::Buffer>(pd,8704*4*8);
        s.partial=std::make_unique<kl::Buffer>(pd,5120*4*8);
        s.up_rows=std::make_unique<kl::Buffer>(pd,8704*4*8);
        if(!s.ctx)s.ctx=xd::create_context();
    }
    return s.ctx!=nullptr;
}
static bool sum_shards(PD &s,int id,float *y,int count){
    const auto *local=static_cast<const float*>(s.partial->data());
    const auto *incoming=static_cast<const float*>(s.incoming->data());
    if(kl::dense_reduce(s.glu,id,y,local,incoming,count,1))return true;
    if(xd::add<float>(s.ctx,local,incoming,y,count))return false;
    kl::check(kl::wait());
    return true;
}
static bool ffn_one(int pd,const float *x,const void *gate0,const void *gate1){
    if(!valid(pd)||!x||!states[0]||!states[1]||!gate0||!gate1)return false;
    const void *keys[]={gate0,gate1};
    const int other=1-pd;
    auto &home=*states[pd],&peer=*states[other];
    auto drain=[](){
        for(int i=0;i<2;++i){
            kl::common_q4_complete(states[i]->q);
            kl::select(i);
            kl::check(kl::wait());
        }
        return false;
    };
    kl::CommonQ4Weight *w[2][3];
    for(int i=0;i<2;++i){
        auto &s=*states[i];const auto it=s.blocks.find(keys[i]);
        if(it==s.blocks.end()){fprintf(stderr,"DENSE27 missing block %d\n",i);return false;}
        w[i][0]=s.m.at(keys[i]).q[0].get();
        w[i][1]=s.m.at(it->second.up).q[0].get();
        w[i][2]=s.m.at(it->second.down).q[0].get();
    }
    kl::select(pd);kl::check(kl::wait());
    kl::select(other);
    kl::check(xpu_memcpy_peer(other,peer.hidden->data(),pd,x,5120*4));
    kl::check(kl::wait());
    for(int i=0;i<2;++i){
        auto &s=*states[i];
        auto *input=i==pd?x:static_cast<const float*>(s.hidden->data());
        auto *a=static_cast<float*>(s.activation->data()),*out=static_cast<float*>(s.partial->data());
        if(s.unchained||!kl::common_q4_dense_ffn_submit(s.q,i,input,a,out,*w[i][0],*w[i][1],*w[i][2])){
            kl::common_q4_complete(s.q);
            kl::select(i);kl::check(kl::wait());
            // Never issue a legacy GEMV on a private FFN layout.
            if(w[i][0]->info().scale_order!=1 || w[i][1]->info().scale_order!=1)return drain();
            if(!s.unchained){
                auto status=kl::common_q4_pair_last_status(s.q);
                fprintf(stderr,"DENSE27 split SDNN chain pd=%d status=%d\n",i,int(status));
                if(status==kl::CommonQ4PairStatus::PostFailed)return drain();
                s.unchained=true;
                s.linear=std::make_unique<kl::Buffer>(i,8704*4);
                s.swish=std::make_unique<kl::Buffer>(i,8704*4);
            }
            auto *u=static_cast<float*>(s.linear->data());
            auto *g=static_cast<float*>(s.swish->data());
            kl::common_q4_matmul(s.q,i,g,*w[i][0],input,1);
            kl::common_q4_matmul(s.q,i,u,*w[i][1],input,1);
            if(xd::swish<float>(s.ctx,g,a,8704)||xd::mul<float>(s.ctx,a,u,g,8704))return drain();
            kl::check(kl::wait());
            kl::common_q4_matmul(s.q,i,out,*w[i][2],g,1);
        }
        s.ffn++;s.q4+=3;
    }
    if(!home.unchained)kl::common_q4_complete(home.q);
    if(!peer.unchained)kl::common_q4_complete(peer.q);
    kl::select(pd);
    kl::check(xpu_memcpy_peer(pd,home.incoming->data(),other,peer.partial->data(),5120*4));
    kl::check(kl::wait());
    return true;
}

bool dense_ffn(int pd,float *y,const float *x,const void *gate0,const void *gate1){
    return y && ffn_one(pd,x,gate0,gate1) && sum_shards(*states[pd],pd,y,5120);
}

bool dense_many(int pd,float *y,const void *weights,const float *x,int k,int n,int rows){
    Matrix *w=find(pd,weights,k,n,false);
    if(!w||w->q.size()!=1||!y||!x||y==x||rows<2||rows>16)return false;
    auto &s=*states[pd];
    kl::select(pd);
    kl::common_q4_matmul(s.q,pd,y,*w->q[0],x,rows);
    s.q4+=rows;
    return true;
}

static bool ffn_batch(int pd,const float *x,const void *gate0,const void *gate1,int rows){
    if(!valid(pd)||rows<2||rows>8||!x||!states[0]||!states[1])return false;
    const int other=1-pd;
    auto &home=*states[pd],&peer=*states[other];
    const void *keys[]={gate0,gate1};
    kl::CommonQ4Weight *w[2][3];
    for(int i=0;i<2;++i){
        auto &s=*states[i];const auto it=s.blocks.find(keys[i]);
        if(it==s.blocks.end())return false;
        w[i][0]=s.m.at(keys[i]).q[0].get();
        w[i][1]=s.m.at(it->second.up).q[0].get();
        w[i][2]=s.m.at(it->second.down).q[0].get();
    }
    const int count=rows*5120;
    const bool compact=compact_enabled();
    kl::CommonQ4ActivationLease leases[2];
    if(compact){
        if(!compact_transfer(pd,x,peer.hidden->data(),5120,rows,leases))return false;
    }else{
        kl::select(pd);kl::check(kl::wait());
        kl::select(other);
        kl::check(xpu_memcpy_peer(other,peer.hidden->data(),pd,x,count*4));
        kl::check(kl::wait());
    }
    for(int i=0;i<2;++i){
        auto &s=*states[i];
        const auto *input=i==pd?x:static_cast<const float*>(s.hidden->data());
        auto *g=static_cast<float*>(s.activation->data());
        auto *u=static_cast<float*>(s.up_rows->data());
        auto *out=static_cast<float*>(s.partial->data());
        if(!kl::common_q4_dense_batch_submit(s.q,s.glu,i,rows,input,g,u,out,*w[i][0],*w[i][1],*w[i][2],
                                             compact?&leases[i]:nullptr,1)){
            for(auto *side:states)kl::common_q4_complete(side->q);
            fprintf(stderr,"DENSE27 batch rejected pd=%d rows=%d\n",i,rows);
            return false;
        }
        ++s.batches;s.ffn+=rows;s.q4+=rows*3;
    }
    kl::common_q4_complete(home.q);
    kl::common_q4_complete(peer.q);
    kl::select(pd);
    kl::check(xpu_memcpy_peer(pd,home.incoming->data(),other,peer.partial->data(),count*4));
    kl::check(kl::wait());
    return true;
}

// Eight is the maximum number of rows supported by the chain. Reuse both
// shards' staging buffers for a second chunk instead of padding to 32 rows.
bool dense_ffn_many(int pd,float *y,const float *x,const void *gate0,const void *gate1,int rows){
    if(!valid(pd)||rows<2||rows>16||!x||!y||y==x||!states[0]||!states[1])return false;
    if(rows>8){
        const int first=(rows+1)/2;
        return dense_ffn_many(pd,y,x,gate0,gate1,first) &&
               dense_ffn_many(pd,y+5120*first,x+5120*first,gate0,gate1,rows-first);
    }
    return ffn_batch(pd,x,gate0,gate1,rows) && sum_shards(*states[pd],pd,y,rows*5120);
}

bool dense_ffn_parts(int pd,DenseFFNParts &parts,const float *x,
                     const void *gate0,const void *gate1,int rows){
    parts={};
    if(!valid(pd)||!states[pd]||rows<1||rows>8||!aligned(x)||!gate0||!gate1)return false;
    auto &s=*states[pd];
    const size_t bytes=size_t(rows)*5120*sizeof(float);
    if(!s.partial||!s.incoming||s.partial->size()<bytes||s.incoming->size()<bytes)return false;
    const bool ok=rows==1 ? ffn_one(pd,x,gate0,gate1) : ffn_batch(pd,x,gate0,gate1,rows);
    if(!ok)return false;
    parts={static_cast<const float *>(s.partial->data()),static_cast<const float *>(s.incoming->data())};
    return true;
}

// Query and FFN never overlap. Reuse the FFN hidden, gate and up buffers.
// For one row, the local projection goes straight to the final output.
static bool query_impl(int pd,float *y,const float *x,const void *w0,const void *w1,
                       int n,int rows,float *suffix,float *peer_output){
    if(!valid(pd)||!x||!y||x==y||rows<1||rows>8)return false;
    if(peer_output ? n!=14336&&n!=16384 : n!=16384&&n!=12288)return false;
    if(peer_output && suffix)return false;
    const int width=n/2,other=1-pd;
    const int extended=(suffix || (peer_output && n==16384))?(n==16384?8704:8192):width;
    Matrix *m[]={find(0,w0,5120,pd==0?extended:width,false),
                 find(1,w1,5120,pd==1?extended:width,false)};
    if(!m[0]||!m[1]||!states[0]->hidden||!states[1]->hidden)return false;
    auto &home=*states[pd],&peer=*states[other];
    kl::CommonQ4ActivationLease leases[2];
    auto drain=[](){
        for(auto *s:states)kl::common_q4_complete(s->q);
        return false;
    };
    if(rows>1&&compact_enabled()){
        if(!compact_transfer(pd,x,peer.hidden->data(),5120,rows,leases))return drain();
    }else{
        kl::select(other);
        kl::check(xpu_memcpy_peer(other,peer.hidden->data(),pd,x,5120*rows*4));
        kl::check(kl::wait());
        for(int i:{pd,other}){
            auto *input=i==pd?x:static_cast<const float*>(peer.hidden->data());
            if(!kl::common_q4_prepare_submit(states[i]->q,i,input,5120,rows,1,leases[i]))return drain();
        }
    }
    for(int i:{pd,other}){
        auto &s=*states[i];
        kl::common_q4_complete(s.q);
        auto *target=(rows==1&&i==pd)?y+i*width:static_cast<float*>(s.activation->data());
        if(suffix && i==pd)target=suffix;
        if(peer_output)target=i==pd?y:peer_output;
        if(!kl::common_q4_submit_shared(s.q,i,target,*m[i]->q[0],leases[i],1))return drain();
        s.q4+=rows;
    }
    // Submit both reductions before waiting for either one. The shorter
    // shard can usually finish its GEMV before the owner's wider projection.
    kl::common_q4_finish_submit(peer.q);
    kl::common_q4_finish_submit(home.q);
    kl::common_q4_complete(home.q);
    kl::common_q4_complete(peer.q);
    kl::select(pd);
    if(peer_output)return true;
    float *incoming=suffix?y:(rows==1?y+other*width:static_cast<float*>(home.up_rows->data()));
    kl::check(xpu_memcpy_peer(pd,incoming,other,peer.activation->data(),width*rows*4));
    kl::check(kl::wait());
    const auto *local=static_cast<const float*>(home.activation->data());
    return suffix||rows==1||kl::dense_join(home.glu,pd,y,pd?incoming:local,pd?local:incoming,width,rows,2);
}

bool dense_query(int pd,float *y,const float *x,const void *w0,const void *w1,int n,int rows,float *suffix){
    return query_impl(pd,y,x,w0,w1,n,rows,suffix,nullptr);
}

bool dense_gdn_query(int pd,float *y0,float *y1,const float *x,const void *w0,const void *w1,int rows){
    if(!y0||!y1||!aligned(y0)||!aligned(y1))return false;
    return query_impl(pd,pd?y1:y0,x,w0,w1,16384,rows,nullptr,pd?y0:y1);
}

bool dense_attention_query(int pd,float *y0,float *y1,const float *x,const void *w0,const void *w1,int rows){
    if(!y0||!y1||!aligned(y0)||!aligned(y1))return false;
    return query_impl(pd,pd?y1:y0,x,w0,w1,14336,rows,nullptr,pd?y0:y1);
}

bool dense_projection(int pd,float *y,const float *x,const void *w0,const void *w1,int rows,bool halves){
    constexpr int k=6144, width=2560;
    if(!valid(pd)||!x||!y||x==y||rows<1||rows>8||((uintptr_t(x)|uintptr_t(y))%64))return false;
    Matrix *m[]={find(0,w0,k,width,false),find(1,w1,k,width,false)};
    if(!m[0]||!m[1])return false;
    const int other=1-pd;
    auto &home=*states[pd],&peer=*states[other];
    // Reuse FFN scratch. A standalone projection test may have no FFN packed.
    // The peer input is wider than the 5120-column hidden buffer.
    for(int i:{pd,other}){
        auto &s=*states[i];
        if(!s.up_rows)s.up_rows=std::make_unique<kl::Buffer>(i,k*8*sizeof(float));
        if(!s.partial)s.partial=std::make_unique<kl::Buffer>(i,width*8*sizeof(float));
    }
    kl::CommonQ4ActivationLease leases[2];
    auto drain=[](){
        for(auto *s:states)kl::common_q4_complete(s->q);
        return false;
    };
    if(rows>1&&compact_enabled()){
        if(!compact_transfer(pd,x,peer.up_rows->data(),k,rows,leases))return drain();
    }else{
        // Fence the attention/GDN producer, then overlap the two reads of x.
        kl::select(pd);
        kl::check(kl::wait());
        if(!kl::common_q4_prepare_submit(home.q,pd,x,k,rows,1,leases[pd]))return drain();
        kl::select(other);
        kl::check(xpu_memcpy_peer(other,peer.up_rows->data(),pd,x,k*rows*sizeof(float)));
        kl::check(kl::wait());
        if(!kl::common_q4_prepare_submit(peer.q,other,peer.up_rows->data(),k,rows,1,leases[other]))return drain();
    }
    for(int i:{pd,other}){
        auto &s=*states[i];
        kl::common_q4_prepare_complete(s.q);
        auto *dst=(halves||rows==1)&&i==pd ? y+i*width*rows : static_cast<float*>(s.partial->data());
        if(!kl::common_q4_submit_shared(s.q,i,dst,*m[i]->q[0],leases[i],1))return drain();
        s.q4+=rows;
    }
    for(int i:{pd,other})kl::common_q4_finish_submit(states[i]->q);
    for(int i:{pd,other})kl::common_q4_complete(states[i]->q);
    kl::select(pd);
    auto *incoming=halves||rows==1 ? y+other*width*rows : static_cast<float*>(home.up_rows->data());
    kl::check(xpu_memcpy_peer(pd,incoming,other,peer.partial->data(),width*rows*sizeof(float)));
    kl::check(kl::wait());
    const auto *local=static_cast<const float*>(home.partial->data());
    return halves||rows==1||kl::dense_join(home.glu,pd,y,pd?incoming:local,pd?local:incoming,width,rows,2);
}

bool dense_vocab(float *y,float *remote,const float *x,void *const *head){
    if(!y||!x||!remote||!head||!states[0]||!states[1]||!states[0]->hidden)return false;
    constexpr int tile=31040;
    auto &peer=*states[0];
    Matrix *m[8];
    for(int t=0;t<8;++t){
        m[t]=find(t/4,head[t],5120,tile,false);
        if(!m[t])return false;
    }
    kl::select(0);
    kl::check(xpu_memcpy_peer(0,peer.hidden->data(),1,x,5120*4));
    kl::check(kl::wait());
    kl::CommonQ4ActivationLease leases[2];
    auto finish=[](){for(auto *s:states)kl::common_q4_complete(s->q);};
    for(int i=0;i<2;++i){
        const void *input=i?static_cast<const void*>(x):peer.hidden->data();
        if(!kl::common_q4_prepare_submit(states[i]->q,i,input,5120,1,1,leases[i])){
            finish();return false;
        }
    }
    finish();
    for(int t=0;t<4;++t){
        for(int i=0;i<2;++i){
            auto &s=*states[i];
            float *ptr=(i?y:remote)+t*tile;
            if(!kl::common_q4_submit_shared(s.q,i,ptr,*m[i*4+t]->q[0],leases[i],1)){
                finish();return false;
            }
            s.q4++;
        }
        for(auto *s:states)kl::common_q4_finish_submit(s->q);
        for(auto *s:states)kl::common_q4_crop_submit(s->q);
        finish();
    }
    return true;
}
#include "vocab.inc"
#include "wide.inc"
#include "gdn_pair.inc"
