// Guarded A/B replay on one real model. Duplicate only the GDN tensors for
// layers 0 and 32. Time the whole query-to-mixgate path including transport.
#include "model.h"
#include <cmath>
#include <array>
#include <random>
#include <limits>
namespace {
using Vec=std::vector<float>;
using Clock=std::chrono::steady_clock;
constexpr int lag_size=3*10240,state_size=48*128*128;
Vec read(PD &d,const float *src,int count){
    Vec v(count);
    d.copy(v.data(),src,count*4,false);
    return v;
}
// The same mapping works for three lags (15 groups of 1024 per PD),
// recurrent states (three groups of eight heads), and projected QKVZ.
void interleave(Vec &full,Vec &half,int pd,int block,bool join){
    require(full.size()==2*half.size() && half.size()%block==0,"GDN mapping");
    for(size_t off=0;off<half.size();off+=block){
        auto *a=full.data()+off*2+pd*block,*b=half.data()+off;
        std::memcpy(join?a:b,join?b:a,block*4);
    }
}
struct Diff {
    size_t count=0;
    double max_abs=0,error=0,base=0;
    void add(const float *a,const float *b,size_t n){
        for(size_t i=0;i<n;++i){
            require(std::isfinite(a[i]) && std::isfinite(b[i]),"nonfinite comparison");
            count+=std::memcmp(a+i,b+i,4)!=0;
            const double v=a[i],e=v-b[i];
            max_abs=std::max(max_abs,std::abs(e));
            base+=v*v;error+=e*e;
        }
    }
    void show(const char *name)const{
        printf(" %s_diff=%zu %s_abs=%.8g %s_relL2=%.8g",name,count,name,max_abs,
               name,std::sqrt(error/std::max(1.e-30,base)));
    }
};
struct Result {
    Vec output,lag,state,ba;
    void show(const Result &v)const{
        auto field=[](const char *name,const Vec &a,const Vec &b){
            require(a.size()==b.size(),"comparison dimensions");
            Diff d;d.add(a.data(),b.data(),a.size());d.show(name);
            require(!d.count,"split recurrent mismatch");
        };
        field("out",output,v.output);field("lag",lag,v.lag);
        field("state",state,v.state);field("ba",ba,v.ba);
        puts("");fflush(stdout);
    }
};
struct Check {
    Model &m;
    int home,index;
    PD &owner;
    Workspace &w;
    Layer &base,split{};
    Check(Model &model,int j,GGUF &f):m(model),home(j),index(j*32),
        owner(m.pd[j]),w(m.tmp[j]),base(m.layers[index]){
        m.load_gdn_halves(f,split,"blk."+std::to_string(index)+".");
        base.journal=owner.f(48*8*480);
        for(auto &p:base.saved_lag)p=owner.f(lag_size);
        for(auto &pd:m.pd){
            auto &s=split.gdn[pd.id];
            s.journal=pd.f(24*8*480);
            for(auto &p:s.saved)p=pd.f(lag_size/2);
        }
    }
    void reset(Vec &lag,Vec &state){
        owner.copy(base.lag,lag.data(),lag_size*4);
        owner.copy(base.state,state.data(),state_size*4);
        Vec a(lag_size/2),b(state_size/2);
        for(auto &pd:m.pd){
            auto &s=split.gdn[pd.id];
            interleave(lag,a,pd.id,1024,false);
            interleave(state,b,pd.id,8*128*128,false);
            pd.copy(s.lag,a.data(),a.size()*4);
            pd.copy(s.state,b.data(),b.size()*4);
        }
    }
    void run(bool halves,int n){
        if(halves)m.recurrent_halves(owner,split,n);
        else m.local_attention(owner,w,base,index,0,n,false);
        owner.finish();
    }
    void invalidate_output(int n){
        Vec missing(n*6144,std::numeric_limits<float>::quiet_NaN());
        owner.copy(w.out,missing.data(),missing.size()*4);
        for(auto &pd:m.pd)pd.copy(m.tmp[pd.id].q+n*4096,missing.data(),n*8*272*4);
    }
    Result capture(bool halves,int n){
        Result r;
        r.output=read(owner,w.out,n*6144);
        if(!halves){
            r.ba=read(owner,n==1?w.gate+16384:w.k,n*96);
            r.lag=read(owner,base.lag,lag_size);
            r.state=read(owner,base.state,state_size);
        }else{
            r.ba.resize(n*96);
            r.lag.resize(lag_size);
            r.state.resize(state_size);
            for(auto &pd:m.pd){
                // npack stores the beta/decay pair of three value heads
                // after K and Q in each packet. The old w.k is stale.
                Vec packets=read(pd,m.tmp[pd.id].q+4096*n,n*8*272);
                for(int row=0;row<n;++row)for(int key=0;key<8;++key)
                    for(int g=0;g<3;++g){
                        int h=16*g+8*pd.id+key,off=(row*8+key)*272+256+2*g;
                        r.ba[96*row+h]=packets[off];
                        r.ba[96*row+48+h]=packets[off+1];
                    }
                auto &s=split.gdn[pd.id];
                Vec a=read(pd,s.lag,lag_size/2),b=read(pd,s.state,state_size/2);
                interleave(r.lag,a,pd.id,1024,true);
                interleave(r.state,b,pd.id,8*128*128,true);
            }
        }
        return r;
    }
    // Compare raw matrix outputs before either filter runs. Group the
    // differences by whether a column changed physical GEMM width.
    void raw(int n){
        auto project=[&](Layer &l){
            auto *y0=m.tmp[0].up,*y1=m.tmp[1].up;
            bool ok=n<=8?dense_gdn_query(home,y0,y1,w.norm,l.query[0],l.query[1],n):
                dense_wide_pair(home,w.norm,m.tmp[1-home].q,5120,home?8192:8704,
                                home?8704:8192,l.query[0],l.query[1],y0,y1,n);
            require(ok,"raw projection");
            return std::array<Vec,2>{read(m.pd[0],y0,n*(home?8192:8704)),
                                     read(m.pd[1],y1,n*(home?8704:8192))};
        };
        auto a=project(base);
        auto &p=m.tmp[0],&q=m.tmp[1];
        require(dense_gdn_pair(home,w.norm,m.tmp[1-home].norm,split.query[0],split.aux_half[0],
                               split.query[1],split.aux_half[1],p.q,p.up,q.q,q.up,n),"GDN pair");
        Vec first[2],last[2];
        for(auto &pd:m.pd){
            first[pd.id]=read(pd,m.tmp[pd.id].q,n*4096);
            last[pd.id]=read(pd,m.tmp[pd.id].up,n*4352);
        }
        Diff same,moved,ba;
        for(int r=0;r<n;++r){
            for(int i=0;i<16;++i){
                int left=i/8==0?1-home:home,right=i%2;
                auto *p=a[left].data()+r*(left==home?8704:8192)+i%8*1024;
                auto *q=i<8?first[right].data()+r*4096+(i/2)*1024
                           :last[right].data()+r*4352+(i/2-4)*1024;
                (left==right?same:moved).add(p,q,1024);
            }
            int off=r*8704+8192;
            for(int j=0;j<2;++j)ba.add(a[home].data()+off,last[j].data()+r*4352+4096,96);
        }
        printf("phase=raw owner=%d rows=%d",home,n);
        same.show("same");moved.show("moved");ba.show("ba");puts("");fflush(stdout);
    }
    double timed(bool halves,int n){
        run(halves,n);
        const int reps=n>8?3:7;
        auto start=Clock::now();
        for(int r=0;r<reps;++r)run(halves,n);
        return std::chrono::duration<double,std::micro>(Clock::now()-start).count()/reps;
    }
    // Apply the normal MTP lag rollback followed by a commit at the next
    // non-speculative boundary. The anchor already lives in the state.
    Result rollback(bool halves,int n,int keep){
        m.verifying=true;
        invalidate_output(n);
        run(halves,n);
        m.verifying=false;
        if(!halves){
            if(keep<n)std::swap(base.lag,base.saved_lag[keep-1]);
            if(keep>1)LAUNCH(owner,commitp,base.state,base.journal,keep-1);
            owner.finish();
        }else for(auto &pd:m.pd){
            auto &s=split.gdn[pd.id];
            if(keep<n)std::swap(s.lag,s.saved[keep-1]);
            if(keep>1)LAUNCH(pd,commith,s.state,s.journal,keep-1);
            pd.finish();
        }
        return capture(halves,n);
    }
};
}
int main(int argc,char **argv)try{
    require(argc==2 && getenv("K200_GUARDED") && !std::strcmp(getenv("K200_GUARDED"),"1"),
            "use ./run -- dense27/build/test-gdn Q4_0.gguf");
    setenv("K200_D27_COMPACT","1",1);
    setenv("K200_D27_WIDE_COMPACT","1",1);
    setenv("KUNLUN_Q4_GEMM_OWNERS","1",0);
    k200_prepare_two_pds(sdk_fill);
    Model model(argv[1],256,32,true,false,128,true,0,true,true);
    GGUF f(argv[1]);
    std::mt19937 rng(37);
    for(int j=0;j<2;++j){
        Check test(model,j,f);
        Vec x(5120*128),lag(lag_size),state(state_size),zeros_lag(lag_size),zeros_state(state_size);
        for(auto *v:{&x,&lag,&state})for(float &z:*v)
            z=std::uniform_real_distribution<float>(-.75f,.75f)(rng);
        test.owner.copy(test.w.norm,x.data(),x.size()*4);
        for(int n:{1,2,3,4,5,6,7,8,64,128}){
            test.raw(n);
            test.reset(lag,state);
            const double before=test.timed(false,n),after=test.timed(true,n);
            for(int random=0;random<2;++random){
                test.reset(random?lag:zeros_lag,random?state:zeros_state);
                test.invalidate_output(n);
                test.run(false,n);
                auto ref=test.capture(false,n);
                test.invalidate_output(n);
                test.run(true,n);
                auto got=test.capture(true,n);
                printf("phase=full owner=%d rows=%d random=%d local_us=%.3f split_us=%.3f speedup=%.4f",
                       j,n,random,before,after,before/after);
                ref.show(got);
            }
        }
        for(int n=2;n<=4;++n)for(int keep=1;keep<=n;++keep){
            test.reset(lag,state);
            auto ref=test.rollback(false,n,keep);
            auto got=test.rollback(true,n,keep);
            printf("phase=mtp owner=%d rows=%d keep=%d",j,n,keep);
            ref.show(got);
        }
    }
    return 0;
}catch(const std::exception &e){
    fprintf(stderr,"test_gdn_hw: %s\n",e.what());return 1;
}
