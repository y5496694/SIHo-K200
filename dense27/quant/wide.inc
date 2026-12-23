#pragma once
// Include at the end of mat.cpp. Use one workspace and one activation lease
// per PD. All submissions run on the same host thread under the runtime lock.
#include "wide.h"

namespace {
namespace d27_wide {
using Weight=kl::CommonQ4Weight;
struct Region { const void *base; size_t bytes; };
bool disjoint(std::initializer_list<Region> list){
    for(auto a=list.begin();a!=list.end();++a){
        const auto p=uintptr_t(a->base);
        if(!p || p%64 || a->bytes>UINTPTR_MAX-p)return false;
        for(auto b=list.begin();b!=a;++b){
            const auto q=uintptr_t(b->base);
            if(p<q+b->bytes && q<p+a->bytes)return false;
        }
    }
    return true;
}
Weight *weight(int pd,const void *handle,int k,int n){
    auto *m=find(pd,handle,k,n,false);
    return m && m->q.size()==1 ? m->q[0].get() : nullptr;
}
void fence(int pd){
    kl::select(pd);
    kl::check(kl::wait());
}
struct Transaction {
    std::lock_guard<std::recursive_mutex> lock{kl::runtime_mutex()};
    kl::CommonQ4ActivationLease leases[2];
    const int owner,rows;
    bool pending=false;
    Transaction(int pd,int count):owner(pd),rows(count){}
    ~Transaction(){
        // A rejected second submission can leave the first PD busy. Retain
        // both leases until the SDK has retired every queued read and write.
        if(pending)for(int pd=0;pd<2;++pd){
            kl::common_q4_complete(states[pd]->q);
            fence(pd);
        }
        kl::select(owner);
    }
    bool broadcast(const float *x,float *peer_input,int k){
        const int other=1-owner;
        fence(owner);
        fence(other);
        pending=true;
        const auto *mode=std::getenv("K200_D27_WIDE_COMPACT");
        if(mode && !std::strcmp(mode,"1")){
            // Wide GEMM keeps the standard serial quantizer, with one byte
            // per value and sixteen copies of the FP32 scale per row.
            auto &q=states[owner]->q;
            if(!kl::common_q4_prepare_submit(q,owner,x,k,rows,1,leases[owner]))return false;
            kl::common_q4_prepare_complete(q);
            const auto c=leases[owner].chunk(0);
            if(c.first!=0 || c.rows!=rows || c.padded_rows!=rows || c.kp!=k ||
               c.components!=1 || c.values_bytes!=size_t(rows)*k ||
               c.scales_bytes!=size_t(rows)*64 || !c.values || !c.scales)return false;
            // peer_input only identifies a disjoint local input extent.
            // Import into the other PD's own quantization workspace.
            const kl::CommonQ4CompactTarget target{other,&states[other]->q,&leases[other],peer_input};
            return kl::common_q4_broadcast_compact(leases[owner],&target,1);
        }
        kl::check(xpu_memcpy_peer(other,peer_input,owner,x,size_t(rows)*k*sizeof(float)));
        kl::check(kl::wait());
        for(int pd : {owner,other}){
            const auto *src=pd==owner?x:peer_input;
            if(!kl::common_q4_prepare_submit(states[pd]->q,pd,src,k,rows,1,leases[pd]))return false;
        }
        return true;
    }
    bool project(Weight *const (&w)[2],float *const (&out)[2],int generation=1){
        pending=true;
        for(int pd : {owner,1-owner}){
            auto &s=*states[pd];
            kl::common_q4_prepare_complete(s.q);
            if(!kl::common_q4_submit_shared(s.q,pd,out[pd],*w[pd],leases[pd],generation))return false;
            s.q4+=rows;
        }
        // M128 (and M64 with K=8704) also needs a device-side slice sum.
        for(int pd : {owner,1-owner})kl::common_q4_finish_submit(states[pd]->q);
        for(int pd : {owner,1-owner})kl::common_q4_complete(states[pd]->q);
        pending=false;
        return true;
    }
    bool activate(float *const (&gate)[2],float *const (&up)[2]){
        constexpr int stride=8704*sizeof(float);
        const size_t bytes=size_t(rows)*stride;
        const kl::SwiGLULayout layout{8704,rows,stride,stride,stride,kl::InputType::f32};
        pending=true;
        for(int pd : {owner,1-owner}){
            if(!kl::swiglu_submit(states[pd]->glu,pd,gate[pd],bytes,gate[pd],bytes,
                                  up[pd],bytes,layout))return false;
        }
        for(int pd : {owner,1-owner}){
            fence(pd);
            if(!kl::common_q4_prepare_submit(states[pd]->q,pd,gate[pd],8704,rows,2,leases[pd]))return false;
        }
        return true;
    }
};
} // namespace d27_wide
} // namespace

bool dense_wide_pair(int owner,const float *x,float *peer_input,int k,int n0,int n1,
                     const void *w0,const void *w1,float *y0,float *y1,int rows){
    using namespace d27_wide;
    if(!valid(owner) || (rows!=64 && rows!=128) || !states[0] || !states[1])return false;
    const bool query=k==5120 && ((n0==7168 && n1==7168) || (n0==8192 && n1==8704) ||
                                 (n0==8704 && n1==8192));
    if(!query && !(k==6144 && n0==2560 && n1==2560))return false;
    Transaction op(owner,rows);
    Weight *w[]={weight(0,w0,k,n0),weight(1,w1,k,n1)};
    float *y[]={y0,y1};
    const size_t bytes=size_t(rows)*sizeof(float);
    for(int pd=0;pd<2;++pd){
        if(!w[pd] || !disjoint({{pd==owner?x:peer_input,k*bytes},{y[pd],(pd?n1:n0)*bytes},
                                {w[pd]->data(),w[pd]->info().payload_bytes}}))return false;
    }
    return op.broadcast(x,peer_input,k) && op.project(w,y);
}

bool dense_wide_ffn(int owner,const float *x,float *peer_input,const void *g0,const void *g1,
                    float *gate0,float *gate1,float *up0,float *up1,float *out0,float *out1,int rows){
    using namespace d27_wide;
    if(!valid(owner) || (rows!=64 && rows!=128) || !states[0] || !states[1])return false;
    Transaction op(owner,rows);
    const void *keys[]={g0,g1};
    Weight *g[2],*u[2],*d[2];
    float *gate[]={gate0,gate1},*up[]={up0,up1},*out[]={out0,out1};
    const size_t bytes=size_t(rows)*sizeof(float);
    for(int pd=0;pd<2;++pd){
        auto &blocks=states[pd]->blocks;
        const auto it=blocks.find(keys[pd]);
        if(it==blocks.end())return false;
        g[pd]=weight(pd,keys[pd],5120,8704);
        u[pd]=weight(pd,it->second.up,5120,8704);
        d[pd]=weight(pd,it->second.down,8704,5120);
        if(!g[pd] || !u[pd] || !d[pd] ||
           !disjoint({{pd==owner?x:peer_input,5120*bytes},{gate[pd],8704*bytes},
                      {up[pd],8704*bytes},{out[pd],5120*bytes},
                      {g[pd]->data(),g[pd]->info().payload_bytes},
                      {u[pd]->data(),u[pd]->info().payload_bytes},
                      {d[pd]->data(),d[pd]->info().payload_bytes}}))return false;
    }
    // Reuse the same quantized X for gate and up on each PD. Re-encode
    // only after the in-place SwiGLU has completed on that PD.
    if(!op.broadcast(x,peer_input,5120) || !op.project(g,gate) || !op.project(u,up) ||
       !op.activate(gate,up) || !op.project(d,out,2))return false;
    for(auto *s:states){++s->batches;s->ffn+=rows;}
    return true;
}
