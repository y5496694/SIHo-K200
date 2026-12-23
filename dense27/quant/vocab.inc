#pragma once
// Include from mat.cpp. The additional entry points are present only in
// builds with private KL1 images. Never feed a packed head to a legacy path.
extern "C" int d27_head_available() __attribute__((weak));
extern "C" bool d27_head_rows(kl::CommonQ4Workspace &,int,float *,float *,
        const kl::CommonQ4Weight &,const kl::CommonQ4ActivationLease &,
        const kl::CommonQ4ActivationLease &) __attribute__((weak));

namespace d27_vocab {
constexpr int shard=124160;
static_assert(10*10240+2*8704+4352==shard,"incorrect stream shard");
static_assert(12*8704+10240+5120+4352==shard,"incorrect paired shard");
static_assert(14*8704+2304==shard,"incorrect packed shard");

int mode(bool mtp){
    if(!d27_head_available || !d27_head_upload)return 0;
    const char *setting=std::getenv("K200_D27_VOCAB");
    if(setting && std::strcmp(setting,"1") && std::strcmp(setting,"2"))return 0;
    const bool two=mtp && d27_head_rows && (!setting || !std::strcmp(setting,"2"));
    return std::min(d27_head_available(),two?2:1);
}

bool pack(int pd,void *weights,const void *src,int width){
    return (width==8704 || width==2304) &&
           pack_matrix(pd,weights,src,5120,width,false,width==8704);
}

template<size_t Tiles>
static bool project(float *y,float *remote,const float *x,void *const *head,
                    const int (&sizes)[Tiles],bool pair=false,int rows=1){
    if(!y || !remote || !x || !head || !states[0] || !states[1] || !states[0]->hidden ||
       (rows!=1 && (rows!=2 || !d27_head_rows)) ||
       states[0]->hidden->size()<size_t(rows)*5120*sizeof(float) ||
       ((uintptr_t(y)|uintptr_t(remote)|uintptr_t(x))&63))return false;
    kl::CommonQ4Weight *weights[2][Tiles];
    int total=0;
    for(size_t t=0;t<Tiles;++t){
        if(sizes[t]<=0 || sizes[t]>11008 || sizes[t]%256)return false;
        total+=sizes[t];
        for(int pd=0;pd<2;++pd){
            auto *w=find(pd,head[pd*Tiles+t],5120,sizes[t],false);
            if(!w || w->q.size()!=1)return false;
            weights[pd][t]=w->q[0].get();
        }
    }
    if(total!=shard)return false;

    // Independent, two-component M=1 activations preserve the original
    // rounding. The two workspaces on each chip share the same L3 region.
    std::lock_guard<std::recursive_mutex> lock(kl::runtime_mutex());
    kl::CommonQ4Workspace *ws[2][2]={{&states[0]->q,&states[1]->q},
                                    {&states[0]->vocab_second,&states[1]->vocab_second}};
    kl::CommonQ4ActivationLease leases[2][2];
    auto drain=[&](){
        for(int r=0;r<rows;++r)for(auto *w:ws[r])kl::common_q4_complete(*w);
        kl::select(1);
        return false;
    };
    auto *peer=static_cast<float *>(states[0]->hidden->data());
    for(int pd:{1,0}){
        kl::select(pd);
        if(rows==2)kl::check(kl::wait());
        if(!pd){
            kl::check(xpu_memcpy_peer(0,peer,1,x,rows*5120*sizeof(float)));
            kl::check(kl::wait());
        }
        const auto *input=pd?x:peer;
        for(int r=0;r<rows;++r)
            if(!kl::common_q4_prepare_submit(*ws[r][pd],pd,input+r*5120,5120,1,1,leases[r][pd]))
                return drain();
    }
    for(int r=0;r<rows;++r)for(auto *w:ws[r])kl::common_q4_prepare_complete(*w);

    int offset=0;
    for(size_t t=0;t<Tiles;){
        // One row uses adjacent weight pairs. Two rows reuse each 8704
        // weight once, finishing the short tail separately for each row.
        const int width=sizes[t];
        const bool two_rows=rows==2 && width==8704;
        const bool adjacent=rows==1 && pair && (width==8704 || width==4352) &&
                            t+1<Tiles && sizes[t+1]==width;
        for(int r=0;r<(two_rows?1:rows);++r){
            for(int pd=0;pd<2;++pd){
                auto *dst=(pd?y:remote)+r*shard+offset;
                auto &work=*ws[r][pd];
                auto &activation=leases[r][pd];
                auto &weight=*weights[pd][t];
                bool ok;
                if(two_rows)
                    ok=d27_head_rows(work,pd,dst,dst+shard,weight,activation,leases[1][pd]);
                else if(adjacent)
                    ok=kl::common_q4_submit_pair_shared(work,pd,dst,dst+width,weight,
                                                        *weights[pd][t+1],activation,1);
                else
                    ok=kl::common_q4_submit_shared(work,pd,dst,weight,activation,1);
                if(!ok)return drain();
                states[pd]->q4+=two_rows || adjacent ? 2 : 1;
            }
            // Retire the SD producer and both CL consumers before reuse.
            for(auto *w:ws[r])kl::common_q4_finish_submit(*w);
            for(auto *w:ws[r])kl::common_q4_complete(*w);
        }
        offset+=width*(adjacent?2:1);
        t+=adjacent?2:1;
    }
    return true;
}

bool scores(float *y,float *remote,const float *x,void *const *head,int rows){
    return project(y,remote,x,head,packed_widths,true,rows);
}
} // namespace d27_vocab

bool dense_vocab_stream(float *y,float *remote,const float *x,void *const *head){
    return d27_vocab::project(y,remote,x,head,d27_vocab::widths);
}

bool dense_vocab_paired(float *y,float *remote,const float *x,void *const *head){
    return d27_vocab::project(y,remote,x,head,d27_vocab::pair_widths,true);
}
