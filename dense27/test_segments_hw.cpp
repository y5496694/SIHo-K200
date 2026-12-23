// Compare the two attention implementations on the same chip, inputs, and KV layout.
#include "runtime.h"
#include <random>
#include <cmath>
#include <limits>

using Clock=std::chrono::steady_clock;
int main()try{
    require(getenv("K200_GUARDED") && !std::strcmp(getenv("K200_GUARDED"),"1"),"use ./run");
    k200_prepare_two_pds(sdk_fill);
    PD d(0);
    std::vector<float> q(16*6144),kv(4096*2048);
    std::mt19937 gen(97);
    for(auto *v:{&q,&kv})for(float &x:*v)x=std::uniform_real_distribution<float>(-1.75,1.75)(gen);
    auto *qd=d.f(q.size()),*kvd=d.f(kv.size()),*out=d.f(3072*16),*parts=d.f(192*272);
    d.copy(qd,q.data(),q.size()*4);d.copy(kvd,kv.data(),kv.size()*4);
    for(int groups:{2,4})for(int rows=1;rows<=(groups==4?1:16);rows+=rows==8?8:1)
    for(int pos:{64,256,1024,4096-rows}) {
        std::vector<float> ref(rows*groups*1536),ans(ref.size());
        auto run=[&](bool parallel) {
            auto start=Clock::now();
            if(rows==16) {
                if(parallel){LAUNCH(d,attnh16,out,qd,kvd,pos);}
                else{
                    LAUNCH(d,attnh,out,qd,kvd,pos,8);
                    LAUNCH(d,attnh,out+8*3072,qd+8*6144,kvd,pos+8,8);
                }
            }else if(parallel) {
                LAUNCH(d,segments,parts,qd,kvd,pos,rows,groups);
                LAUNCH(d,collect,out,parts,qd,rows,groups);
            }else if(groups==4){LAUNCH(d,attn,out,qd,kvd,pos);}
            else{LAUNCH(d,attnh,out,qd,kvd,pos,rows);}
            d.finish();
            return std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        };
        std::vector<float> empty(192*272,std::numeric_limits<float>::quiet_NaN());
        d.copy(out,empty.data(),ref.size()*4);
        run(false);d.copy(ref.data(),out,ref.size()*4,false);
        d.copy(out,empty.data(),ans.size()*4);
        d.copy(parts,empty.data(),empty.size()*4);
        run(true);d.copy(ans.data(),out,ans.size()*4,false);
        double peak=0,norm=0,err=0;
        for(size_t i=0;i<ref.size();++i){
            require(std::isfinite(ans[i]) && std::isfinite(ref[i]),"missing attention write");
            double delta=double(ans[i])-ref[i];
            peak=std::max(peak,std::abs(delta));
            norm+=ref[i]*ref[i];err+=delta*delta;
        }
        double rel=std::sqrt(err/norm);
        require(peak<1e-4 && rel<1e-4,"split KV drift");
        if(rows==16)require(!std::memcmp(ref.data(),ans.data(),ref.size()*4),"attnh16 differs");
        double times[2][9];
        for(int j=0;j<9;++j)for(int i=0;i<2;++i) {
            int mode=i^(j%2);
            times[mode][j]=run(mode);
        }
        for(auto &t:times)std::sort(t,t+9);
        printf("groups=%d rows=%d pos=%d n=%zu max=%.9g rel=%.9g serial_us=%.2f parallel_us=%.2f\n",
            groups,rows,pos,ref.size(),peak,rel,times[0][4],times[1][4]);
        fflush(stdout);
    }
    return 0;
}catch(const std::exception &e){std::fprintf(stderr,"%s\n",e.what());return 1;}
