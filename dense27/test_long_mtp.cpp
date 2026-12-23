// Check every 1..8-row rollback on both chips, including deferred updates
// carried across verification calls. Use the same replay offline and on KL1.
#include <cmath>
#include "runtime.h"
#ifdef D27_TEST
static inline void _x256_vvsub_ls(const float *x,const float *y,float *z){
    for(int i=0;i<8;++i)z[i]=x[i]-y[i];
}
#include "gdn_delta.inc"
#include "gdn_params.inc"
#include "gdn_packed.inc"
#include "gdn_long.inc"
#include "gdn_channels.inc"
#endif
#include <random>

#ifdef D27_TEST
#include "model.h"

static void check_compact_workspaces(){
    for(int batch:{64,128})for(int chip:{0,1}){
        PD a(chip),b(chip);
        Workspace old(a,batch,true,true),small(b,batch,true,true,true);
        require(a.bytes-b.bytes==size_t(batch)*(4096+2*8704)*4,"compact workspace size");
        // Also exercise the last live lane of each allocation under ASan.
        auto touch=[](float *p,int n){
            volatile float *out=p;
            out[n-1]=1.f;
        };
        touch(small.q,12288*batch);
        touch(small.gate,8704*batch);
        touch(small.up,8704*batch);
    }
}

static void check_compact_journals(int chip,int depth){
    PD d(chip);
    constexpr int layers=48,step=7168,state_size=24*128*128,channels=5120;
    std::mt19937 rng(44+chip+depth);
    std::uniform_real_distribution<float> coeff(-.02f,.02f);
    auto fill=[&](float *p,int n){for(int i=0;i<n;++i)p[i]=coeff(rng);};
    auto equal=[](const float *a,const float *b,int words,const char *label){
        require(!std::memcmp(a,b,words*sizeof(float)),label);
    };
    float *spare=d.f(step*depth);
    std::array<float*,layers> journal{},past{},next{};
    for(auto &p:journal)p=d.f(step*depth);
    require(d.bytes==size_t(layers+1)*step*depth*4,"one spare per PD");
    for(auto &p:past)p=d.f(step*depth);
    for(auto &p:next)p=d.f(step*depth);

    auto *x=d.f(4096*8),*y=d.f(4352*8),*aux=d.f(2176*8);
    auto *state=d.f(state_size),*copy=d.f(state_size),*out=d.f(3072*8),*expected=d.f(3072*8);
    auto *conv=d.f(channels*4),*bias=d.f(48),*rate=d.f(48);
    fill(conv,channels*4);fill(bias,48);fill(rate,48);fill(state,state_size);
    auto *window=d.f((depth+3)*channels),*live=window;
    auto *history=d.f((depth+4)*channels);
    fill(live,channels*3);

    int pending=0;
    for(int round=0;round<22;++round){
        int rows=round%3==1?depth+1:2+rng()%depth;
        int keep=round%3==1?depth:round%3==2?0:rng()%rows;
        // Model::reset or restore_prefix writes to the current lag pointer,
        // which can point at the last legal 3-row slice of this same window.
        if(round==8 || round==17){
            if(round==8)std::fill_n(live,channels*3,0.f);
            else fill(live,channels*3);
            pending=0;
        }
        fill(x,4096*rows);fill(y,4352*rows);
        std::copy_n(live,channels*3,history);
        for(int r=0;r<rows;++r){
            auto *record=history+(r+3)*channels;
            std::copy_n(x+4096*r,4096,record);
            std::copy_n(y+4352*r,1024,record+4096);
        }
        LAUNCH(d,npack,x,y,live,conv,rows,window,nullptr,window,aux,bias,rate,chip);
        equal(window,history+channels,(rows+2)*channels,"in-place convolution window");
        live=window+keep*channels;
        equal(live,history+(keep+1)*channels,3*channels,"in-place lag rollback");

        // Compare a rotating spare against two fixed journal buffers per
        // layer. Use real CL updates on two layers in each round. Distinct
        // tags on the remaining layers expose cross-layer aliasing.
        for(int j=0;j<layers;++j){
            require(journal[j]!=spare,"journal overlaps current output");
            equal(journal[j],past[j],step*pending,"stale journal on replay");
            if(j==round || j==layers-1-round){
                std::copy_n(state,state_size,copy);
                LAUNCH(d,verifyh,out,state,x,y,aux,rows,journal[j],spare,pending,chip);
                LAUNCH(d,verifyh,expected,copy,x,y,aux,rows,past[j],next[j],pending,chip);
                equal(out,expected,3072*rows,"journal output");
                equal(state,copy,state_size,"journal state");
            }else{
                auto tag=float(j+round*layers)/16384.f;
                std::fill_n(spare,step*(rows-1),tag);
                std::fill_n(next[j],step*(rows-1),tag);
            }
            std::swap(journal[j],spare);
            std::swap(past[j],next[j]);
            equal(journal[j],past[j],step*(rows-1),"journal rotation");
        }
        std::set<float*> active(journal.begin(),journal.end());
        require(active.size()==layers && !active.count(spare),"journal ownership");
        pending=keep;
    }
}
#endif

static void run(PD &d){
    constexpr int lag=3*5120,words=24*128*128;
    auto buffer=[&](int len){return d.f(len);};
    std::mt19937 gen(2393+d.id);
    std::uniform_real_distribution<float> value(-.2f,.2f);
    auto fill=[&](float *ptr,int n,float bias=0){
        std::vector<float> src(n);
        for(auto &v:src)v=bias+value(gen);
        d.copy(ptr,src.data(),n*4);
    };
    auto clone=[&](float *dst,const float *src,int n) {
        std::vector<float> temp(n);
        d.copy(temp.data(),src,n*4,false);
        d.copy(dst,temp.data(),n*4);
    };
    auto equal=[&](const float *x,const float *y,int len,const char *what){
        std::vector<float> a(len),b(len);
        d.copy(a.data(),x,len*4,false);
        d.copy(b.data(),y,len*4,false);
        require(!std::memcmp(a.data(),b.data(),len*4),what);
        for(auto f:a)require(std::isfinite(f),"nonfinite state");
    };
    auto *past=buffer(7168*7),*next=buffer(7168*7),*window=buffer(5120*10);
    auto *left=buffer(4096*8),*right=buffer(4352*8),*l=buffer(4096*8),*r=buffer(4352*8);
    auto *conv=buffer(5120*4),*ba=buffer(96*8),*out=buffer(3072*8),*expected=buffer(3072*8);
    auto *aux=buffer(2176*8),*bias=buffer(48),*rate=buffer(48),*weight=buffer(128);
    fill(bias,48);fill(rate,48,-.3f);fill(weight,128,.7f);
    auto *state=buffer(words),*snapshot=buffer(words),*baseline=buffer(words);
    auto *history=buffer(lag),*selected=window;
    fill(conv,5120*4);fill(history,lag);clone(selected,history,lag);
    fill(state,words);clone(baseline,state,words);
    int pending=0,cases=0;
    for(int rows=8;rows>=2;--rows)for(int kept=1;kept<=rows;++kept){
        fill(left,4096*rows);fill(right,4352*rows);fill(ba,96*rows,.65f);
        clone(l,left,4096*rows);clone(r,right,4352*rows);
        LAUNCH(d,npack,left,right,selected,conv,rows,window,nullptr,window,aux,bias,rate,d.id);
        LAUNCH(d,verifyh,out,state,left,right,aux,rows,past,next,pending,d.id);
        LAUNCH(d,nfinish,out,weight,right,rows);
        selected=window+(kept-1)*5120;
        pending=kept-1;
        std::swap(past,next);
        clone(snapshot,state,words);
        if(pending){LAUNCH(d,replayh,snapshot,past,pending);}
        LAUNCH(d,decayh,ba,r,bias,rate,kept);
        LAUNCH(d,filterh,l,r,history,conv,kept,nullptr,nullptr,nullptr);
        LAUNCH(d,deltah,expected,baseline,l,r,ba,kept,d.id);
        LAUNCH(d,mixgateh,expected,weight,r,kept);
        equal(selected,history,lag,"convolution rollback");
        for(int i=0;i<kept;++i){
            equal(left+4096*i+2048,l+4096*i+2048,2048,"V01");
            equal(right+4352*i,r+4352*i,1024,"V2");
        }
        equal(out,expected,3072*kept,"output mismatch");
        equal(snapshot,baseline,words,"journal replay");
        ++cases;
    }
    std::printf("pd=%d cases=%d state=exact lag=exact channels=exact output=exact\n",d.id,cases);
}
int main(){
#ifndef D27_TEST
    require(std::getenv("K200_GUARDED") && !std::strcmp(std::getenv("K200_GUARDED"),"1"),"guard required");
    k200_prepare_two_pds(sdk_fill);
#endif
    PD pd[2]{{0},{1}};
    for(auto &d:pd)run(d);
#ifdef D27_TEST
    check_compact_workspaces();
    for(int chip:{0,1})for(int depth=4;depth<=7;++depth)check_compact_journals(chip,depth);
    std::puts("Compact MTP: 8448 rotations, 352 differential GDN updates, 176 in-place lag windows");
#endif
}
