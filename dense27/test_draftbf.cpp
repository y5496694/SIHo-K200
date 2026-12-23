// Replay the legacy FP32 kernels, independently round their output on the
// host, and compare both the compact bytes and all attention partials.
// No accelerator calls in the offline target. The native target needs ./run.
#ifdef D27_TEST
static void audit(const void *,int,bool,int);
#define D27_DMA_TRACE audit
#endif
#include "runtime.h"
#ifdef D27_TEST
#include "mtp_cache.inc"
#include "draft_bf16.inc"
#endif
#include <cmath>
#include <random>

namespace {
using Words=std::vector<unsigned>;
constexpr int limit=16384,pad=64,parts=192*272;
constexpr int offset(int t){return t<=128?2048*t:2048*128+(t-128)*1024;}
unsigned rounded(unsigned v){
    if((v&0x7fffffffu)>0x7f800000u)return (v>>16)|64u;
    const unsigned lo=v&65535,hi=v>>16;
    return hi+(lo>32768 || (lo==32768 && (hi&1)));
}
#ifdef D27_TEST
bool invalid=false;
float *base;
int pos,rows,hits[512],cursor[64];
#endif
}

#ifdef D27_TEST
static void audit(const void *addr,int bytes,bool read,int tid){
    require(!invalid,"DMA for rejected shape");
    if(!base)return;
    const auto delta=uintptr_t(addr)-uintptr_t(base);
    if(delta>=4*offset(limit))return;
    const int off=delta/4,t=off<offset(128)?off/2048:128+(off-offset(128))/1024;
    const int width=t<128?512:256,group=(off-offset(t))/width;
    require(off==offset(t)+width*group && bytes==width*4,"draft row DMA shape");
    if(read){
        require(!rows && t==cursor[tid]++ && group==tid/16 &&
                t<((tid%16)/2+1)*(pos+1)/8,"draft segment range");
    }else{
        require(t>=pos && t<pos+rows && ++hits[(t-pos)*4+group]==1,"draft overwrite");
    }
}
#endif

static void test(PD &d){
    float *old=d.f(2048*limit),*cache=d.f(offset(limit)+2*pad)+pad;
    float *src=d.f(8192*128),*weights=d.f(512),*q=d.f(8*12288),*ref_q=d.f(8*12288);
    float *partials=d.f(parts),*out=d.f(6144);
    std::mt19937 gen(2716384);
    std::uniform_real_distribution<float> random(-1.25f,1.25f);
    std::vector<float> data(8192*128),queries(12288*8);
    for(auto &v:data)v=random(gen);
    for(auto &v:queries)v=random(gen);
    // Positive and negative ties with each possible low retained bit.
    const unsigned ties[]={0x3f808000,0x3f818000,0xbf808000,0xbf818000,0,0x80000000};
    std::memcpy(data.data()+1024,ties,sizeof ties);
    std::memcpy(data.data()+7168,ties,sizeof ties);
    d.copy(src,data.data(),data.size()*4);
    d.copy(weights,data.data(),512*4);
    auto read=[&](float *p,int n){
        Words result(n);
        d.copy(result.data(),p,n*4,false);
        return result;
    };
    Words seed(128*2048,0x7fc0deed);
    for(int i=-pad;i<offset(limit)+pad;i+=int(seed.size()))
        d.copy(cache+i,seed.data(),4*std::min(int(seed.size()),offset(limit)+pad-i));
    int writes=0,checks=0;
    auto write=[&](int t,int n,int pitch,bool proposal,int capacity=limit){
        const int lo=offset(t),hi=offset(t+n);
        Words expected=read(cache+lo-pad,hi-lo+2*pad);
        if(pitch){
            LAUNCH(d,mtpkv,old,src,weights,t,n,pitch);
        }else{
            d.copy(ref_q,queries.data(),n*12288*4);
            d.copy(q,queries.data(),n*12288*4);
            if(n==1){LAUNCH(d,rope,ref_q,old,src,src+1024,weights+256,weights,t);}
            else{LAUNCH(d,ropeb,ref_q,old,src,src+1024*n,weights+256,weights,t,n);}
        }
#ifdef D27_TEST
        base=cache;pos=t;rows=n;
        std::fill_n(hits,4*n,0);
#endif
        LAUNCH(d,draftbf,cache,proposal?q:nullptr,src,pitch?nullptr:src+1024*n,weights+256,weights,t,n,pitch,capacity);
#ifdef D27_TEST
        base=nullptr;
        require(std::count(hits,hits+4*n,1)==4*n,"draft write coverage");
#endif
        if(proposal)require(read(q,12288)==read(ref_q,12288),"query RoPE or gate changed");
        Words full=read(old+t*2048,n*2048);
        for(int j=0;j<n;++j){
            auto *p=expected.data()+pad+offset(t+j)-lo,*x=full.data()+j*2048;
            if(t+j<128)std::copy_n(x,2048,p);
            else for(int i=0;i<2048;i+=2){
                const unsigned a=rounded(x[i]),b=rounded(x[i+1]);
                p[i/2]=a|(b<<16);
                x[i]=a<<16;x[i+1]=b<<16;
            }
        }
        require(expected==read(cache+lo-pad,hi-lo+2*pad),"draft record or boundary guard differs");
        d.copy(old+t*2048,full.data(),n*2048*4);
        ++writes;
    };
    // Fill an entire cache, including a two-row write across 127/128,
    // then simulate corrected histories of all possible verification widths.
    int i=0;
    while(i<limit){
        int n=i==0?127:i==127?2:std::min(128,limit-i);
        write(i,n,writes%2?8192:2048,false);
        i+=n;
    }
    for(int n=1;n<=8;++n){
        write(127,n,0,false);
        write(limit-n,n,0,false);
        write(14337-n,n,2048,false,14337);
        write(16383-n,n,8192,false,16383);
    }
    for(int t:{0,127,128,129,145,255,1024,14336,16382,16383}){
        const int capacity=std::max(14337,t+1);
        write(t,1,0,true,capacity);
        auto attend=[&](bool compact){
            if(t<128){LAUNCH(d,attn,out,q,compact?cache:old,t);}
            else{
                if(compact){LAUNCH(d,segmentsbf,partials,q,cache,t,capacity);}
                else{LAUNCH(d,segments,partials,q,old,t,1,4);}
                LAUNCH(d,collect,out,partials,q,1,4);
            }
#ifndef D27_TEST
            d.finish();
#endif
        };
        attend(false);
        Words ref=read(out,6144),partial;
        if(t>=128)partial=read(partials,parts);
        d.copy(out,seed.data(),6144*4);
        d.copy(partials,seed.data(),parts*4);
#ifdef D27_TEST
        if(t>=128){
            base=cache;pos=t;rows=0;
            for(int id=0;id<64;++id)cursor[id]=(id%16/2)*(t+1)/8;
        }
#endif
        attend(true);
#ifdef D27_TEST
        base=nullptr;
        if(t>=128)for(int id=0;id<64;++id)
            require(cursor[id]==(id%16/2+1)*(t+1)/8,"draft read coverage");
#endif
        if(t>=128)require(partial==read(partials,parts),"draft partial differs");
        require(ref==read(out,6144),"draft attention differs");
        for(auto u:ref)require((u&0x7f800000u)!=0x7f800000u,"nonfinite attention");
        ++checks;
#ifndef D27_TEST
        if(t==limit-1){
            double times[2][5];
            for(int j=0;j<5;++j)for(int mode:{j%2,1-j%2}){
                const auto start=std::chrono::steady_clock::now();
                attend(mode);
                times[mode][j]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            }
            for(auto &sample:times)std::sort(sample,sample+5);
            std::printf("t=%d expanded_us=%.2f draftbf_us=%.2f\n",t,times[0][2],times[1][2]);
        }
#endif
    }
#ifdef D27_TEST
    invalid=true;
    for(auto shape:std::vector<std::array<int,4>>{{0,0,2048,limit},{-1,2,2048,limit},
             {0,129,2048,limit},{limit-1,2,8192,limit},{0,8,4096,limit},{0,9,0,limit},
             {0,1,2048,14336},{0,1,2048,limit+1}}){
        LAUNCH(d,draftbf,cache,nullptr,src,src+1024,weights,weights,shape[0],shape[1],shape[2],shape[3]);
    }
    LAUNCH(d,draftbf,cache,q,src,src+1024,weights,weights,0,2,0,limit);
    LAUNCH(d,draftbf,cache,q,src,nullptr,weights,weights,0,1,2048,limit);
    LAUNCH(d,segmentsbf,partials,q,cache,127,limit);
    LAUNCH(d,segmentsbf,partials,q,cache,limit,limit);
    LAUNCH(d,segmentsbf,partials,q,cache,128,14336);
    invalid=false;
#endif
    std::printf("PD%d writes=%d queries=%d capacity=%d draft_bytes=%d payload_and_attention_diffs=0\n",
                d.id,writes,checks,limit,offset(limit)*4);
}

int main()try{
#ifndef D27_TEST
    const auto *guard=std::getenv("K200_GUARDED");
    require(guard && !std::strcmp(guard,"1"),"use guarded launcher");
    k200_prepare_two_pds(sdk_fill);
#endif
    PD d(1);
    test(d);
    return 0;
}catch(const std::exception &e){std::fprintf(stderr,"%s\n",e.what());return 1;}
