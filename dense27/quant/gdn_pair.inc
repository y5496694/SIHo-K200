#pragma once
// Include after wide.inc in mat.cpp. Each chip holds Q,K,V0,V1 in a
// 4096-column projection and V2,Z0,Z1,Z2,beta,alpha in a 4352-column
// projection. This preserves the small-batch KT64 and KT128 reductions
// used by the original 8192 and 8704 columns respectively.
#include "gdn_pair.h"

// An older or candidate library can still use the standard two rounds.
extern "C" bool d27_submit_gdn_short(kl::CommonQ4Workspace &,int,float *,float *,
        const kl::CommonQ4Weight &,const kl::CommonQ4Weight &,
        const kl::CommonQ4ActivationLease &) __attribute__((weak));

bool dense_gdn_pair(int owner,const float *x,float *peer_input,
                    const void *left0,const void *right0,const void *left1,const void *right1,
                    float *a0,float *b0,float *a1,float *b1,int rows) {
    using namespace d27_wide;
    if(!valid(owner) || !states[0] || !states[1] || rows<1 ||
       (rows>8 && rows!=64 && rows!=128))return false;
    constexpr int k=5120;
    Transaction op(owner,rows);
    Weight *left[]={weight(0,left0,k,4096),weight(1,left1,k,4096)};
    Weight *right[]={weight(0,right0,k,4352),weight(1,right1,k,4352)};
    float *a[]={a0,a1},*b[]={b0,b1};
    const size_t bytes=size_t(rows)*sizeof(float);
    for(int pd=0;pd<2;++pd) {
        if(!left[pd] || !right[pd] ||
           !disjoint({{pd==owner?x:peer_input,k*bytes},{a[pd],4096*bytes},{b[pd],4352*bytes},
                      {left[pd]->data(),left[pd]->info().payload_bytes},
                      {right[pd]->data(),right[pd]->info().payload_bytes}}))return false;
    }
    if(rows>=64) {
        if(!op.broadcast(x,peer_input,k))return false;
    }else {
        const int other=1-owner;
        fence(owner);
        fence(other);
        op.pending=true;
        if(rows>1 && compact_enabled()) {
            if(!compact_transfer(owner,x,peer_input,k,rows,op.leases))return false;
        }else {
            // M=1 needs both GEMV components. Preserve the normal row
            // quantizer on each PD and retain the lease through both calls.
            kl::check(xpu_memcpy_peer(other,peer_input,owner,x,k*bytes));
            kl::check(kl::wait());
            for(int pd:{owner,other}) {
                const float *src=pd==owner?x:peer_input;
                if(!kl::common_q4_prepare_submit(states[pd]->q,pd,src,k,rows,1,
                                                  op.leases[pd]))return false;
            }
        }
    }
    const auto *chain=std::getenv("K200_D27_GDN_CHAIN");
    const auto *reference=std::getenv("D27_REFERENCE");
    if(rows>=2 && rows<=8 && (!reference || std::strcmp(reference,"1")) &&
       d27_submit_gdn_short && chain && !std::strcmp(chain,"1") &&
       !((uintptr_t(a0)|uintptr_t(a1)|uintptr_t(b0)|uintptr_t(b1))&255)){
        op.pending=true;
        for(int j:{owner,1-owner}){
            auto &side=*states[j];
            kl::common_q4_prepare_complete(side.q);
            if(!d27_submit_gdn_short(side.q,j,a[j],b[j],*left[j],*right[j],op.leases[j]))return false;
            side.q4+=2*rows;
        }
        for(int j:{owner,1-owner})kl::common_q4_finish_submit(states[j]->q);
        for(int j:{owner,1-owner})kl::common_q4_complete(states[j]->q);
        op.pending=false;
        return true;
    }
    // The fused GEMV pair only accepts equal widths. Use two parallel
    // rounds with an intervening drain before reusing reduction scratch.
    return op.project(left,a) && op.project(right,b);
}
