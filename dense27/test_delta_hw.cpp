// Compare the original and paired KL1 kernels on each PD. From the root:
// dense27/build-delta-test
// taskset -c 3 ./run -- dense27/build/gdn-bench
#include "runtime.h"
#include <cmath>
#include <random>

namespace {
using Clock=std::chrono::steady_clock;
using Floats=std::vector<float>;
constexpr int trials=31,jobs=48*8,words=jobs*2048;
constexpr int guard_words=64;
constexpr float canary=-901.f;

// Keep allocation and host transfers outside every timed interval.
struct Buffer {
    PD &d;
    int n;
    float *buf,*ptr;
    Buffer(PD &d,int n):d(d),n(n),buf(d.f(n+2*guard_words)),ptr(buf+guard_words) {}
    void init(const Floats &values={}) {
        require(values.size()<=size_t(n),"initial buffer");
        Floats host(n+2*guard_words,canary);
        std::copy(values.begin(),values.end(),host.begin()+guard_words);
        d.copy(buf,host.data(),host.size()*sizeof(float));
    }
    Floats read(int count) const {
        require(count>=0 && count<=n,"read count");
        Floats host(n+2*guard_words);
        d.copy(host.data(),buf,host.size()*sizeof(float),false);
        const auto untouched=[](float x){return x==canary;};
        auto start=host.begin()+guard_words;
        require(std::all_of(host.begin(),start,untouched) &&
                std::all_of(start+count,host.end(),untouched),"DMA guard or output suffix");
        return Floats(start,start+count);
    }
};
struct State {
    Buffer recurrent,out,journal;
    State(PD &d,bool paired):recurrent(d,words),out(d,16*6144),
        journal(d,jobs*(paired?480:2*432)) {}
};
enum class Step { prefill, verify, commit };

static void compare(const State &a,const State &b,int rows,bool journal) {
    auto exact=[](const Floats &x,const Floats &y,const char *what){
        require(x.size()==y.size() && (x.empty() || !std::memcmp(x.data(),y.data(),x.size()*sizeof(float))),what);
        for(float v:x)require(std::isfinite(v) && v!=canary,"nonfinite or unwritten value");
    };
    exact(a.recurrent.read(words),b.recurrent.read(words),"state drift");
    exact(a.out.read(rows*6144),b.out.read(rows*6144),"output drift");
    if(!journal)return;
    auto old=a.journal.read(jobs*2*432),paired=b.journal.read(jobs*480);
    for(int job=0;job<jobs;++job)for(int r=0;r<3;++r) {
        const float *entry=paired.data()+job*480+r*160;
        for(int side=0;side<2;++side) {
            const float *ref=old.data()+(job*2+side)*432+r*144;
            require(!std::memcmp(ref,entry,512) &&
                    !std::memcmp(ref+128,entry+128+side*8,32) &&
                    !std::memcmp(ref+136,entry+144,4),"journal drift");
        }
        for(int j=145;j<160;++j)require(entry[j]==0.f,"journal padding");
    }
}
static void bench(PD &d) {
    std::mt19937 gen(71);
    Floats initial(words),qkv(16384*16),ba(96*16);
    for(float &x:initial)x=std::uniform_real_distribution<float>(-.5f,.5f)(gen);
    for(float &x:qkv)x=std::uniform_real_distribution<float>(-.125f,.125f)(gen);
    for(size_t i=0;i<ba.size();++i)
        ba[i]=std::uniform_real_distribution<float>(i%96<48?.1f:.75f,.98f)(gen);
    Buffer q(d,qkv.size()),params(d,ba.size());
    q.init(qkv);params.init(ba);
    State old(d,false),paired(d,true);
    auto test=[&](Step op,int rows,int pending) {
        auto run=[&](Step kind,int n,int prior,bool use_pair){
            State &s=use_pair?paired:old;
            auto *state=s.recurrent.ptr,*out=s.out.ptr,*journal=s.journal.ptr;
            if(kind==Step::prefill) {
                if(use_pair){LAUNCH(d,deltap,out,state,q.ptr,params.ptr,n);}
                else if(n==1){LAUNCH(d,delta,out,state,q.ptr,params.ptr);}
                else {LAUNCH(d,deltab,out,state,q.ptr,params.ptr,n);}
            }else if(kind==Step::verify) {
                if(use_pair){LAUNCH(d,deferp,out,state,q.ptr,params.ptr,n,journal,prior);}
                else {LAUNCH(d,defer,out,state,q.ptr,params.ptr,n,journal,prior);}
            }else{
                if(use_pair){LAUNCH(d,commitp,state,journal,prior);}
                else {LAUNCH(d,commit,state,journal,prior);}
            }
            d.finish();
        };
        for(State *s:{&old,&paired}){
            s->recurrent.init(initial);s->out.init();s->journal.init();
        }
        if(op!=Step::prefill) {
            for(bool use:{false,true})run(Step::verify,4,0,use);
            compare(old,paired,4,true);
            old.out.init();paired.out.init();
        }
        auto check=[&](){
            compare(old,paired,op==Step::commit?0:rows,op!=Step::prefill);
        };
        for(bool use:{false,true})run(op,rows,pending,use);
        check();
        double elapsed[2][trials]{};
        // Alternate the order to avoid always favouring the second kernel.
        for(int i=0;i<trials;++i)for(int j=0;j<2;++j){
            int use=(i+j)%2;
            auto start=Clock::now();
            run(op,rows,pending,use);
            elapsed[use][i]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        }
        check();
        for(auto &times:elapsed)std::sort(std::begin(times),std::end(times));
        const char *label=op==Step::prefill?"prefill":op==Step::verify?"verify":"commit";
        const double a=elapsed[0][trials/2],b=elapsed[1][trials/2];
        std::printf("pd=%d step=%s rows=%d pending=%d trials=%d old_us=%.3f paired_us=%.3f speedup=%.4f diff=0\n",
                    d.id,label,rows,pending,trials,a,b,a/b);
        std::fflush(stdout);
    };
    for(int n:{8,4,3,2,1,5,6,7,16})test(Step::prefill,n,0);
    for(int n=2;n<=4;++n)for(int keep=0;keep<n;++keep)test(Step::verify,n,keep);
    for(int keep=1;keep<=3;++keep)test(Step::commit,0,keep);
}
} // namespace

int main() try {
    const char *guard=std::getenv("K200_GUARDED");
    require(guard && !std::strcmp(guard,"1"),"run via ./run -- dense27/build/gdn-bench");
    k200_prepare_two_pds(sdk_fill);
    for(int i=0;i<2;++i) {PD d(i);bench(d);}
    return 0;
} catch(const std::exception &err) {
    std::fprintf(stderr,"GDN comparison failed: %s\n",err.what());
    return 1;
}
