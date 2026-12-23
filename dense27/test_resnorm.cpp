// Compare tile sums and residuals from both projection layouts on both PDs.
#include "runtime.h"
#include <cmath>
#include <random>
#ifdef D27_TEST
#include "unpack.inc"
#endif

namespace {
constexpr int pad=64;
using Vec=std::vector<float>;
void test(PD &d,int rows,int halves,int trials){
    const int n=5120*rows,m=160*rows,k=halves?n/2:n;
    std::mt19937 rng(3581+d.id+31*rows+halves*91);
    std::normal_distribution<float> normal;
    const float mark=0x1.451p+96f;
    auto init=[&](Vec &v,bool random){
        auto *ptr=d.f(v.size());
        if(random)for(size_t j=pad;j<v.size()-pad;++j)v[j]=normal(rng);
        d.copy(ptr,v.data(),v.size()*4);
        return ptr+pad;
    };
    Vec a(n+2*pad,mark),b(m+2*pad,mark),l(k+2*pad,mark),r(k+2*pad,mark);
    auto *left=init(l,true),*right=init(r,true),*x=init(a,true),*s=init(b,false);
    auto *joined=d.f(n);
    auto read=[&](float *p,const Vec &ref,int width){
        Vec got(ref.size());
        d.copy(got.data(),p-pad,got.size()*4,false);
        for(size_t j=0;j<got.size();++j){
            require(std::isfinite(got[j]),"nonfinite value");
            if(j<pad || j>=size_t(pad+width))require(got[j]==ref[j],"out-of-bounds store");
            else require(got[j]!=mark,"partial write");
        }
        return got;
    };
    auto step=[&](int mode){
        if(mode)LAUNCH(d,resnorm,s,x,left,right,rows,halves);
        else if(halves){
            LAUNCH(d,merge,joined,left,right,rows,0);
            LAUNCH(d,norms,s,x,joined,rows,1);
        }else{
            if(rows<=8)LAUNCH(d,ffnadd,x,left,right,rows);
            else LAUNCH(d,merge,x,left,right,rows,1);
            LAUNCH(d,norms,s,x,joined,rows,0);
        }
#ifndef D27_TEST
        d.finish();
#endif
    };
    auto same=[](const Vec &x,const Vec &y){return !std::memcmp(x.data(),y.data(),x.size()*4);};
    for(int pattern=0;pattern<4;++pattern){
        if(pattern){
            for(int j=0;j<k;++j){
                auto &u=l[j+pad],&v=r[j+pad];
                if(pattern==1)v=-u;
                else if(pattern==2){u=-0.f;v=0.f;}
                else {u=0x1.53p+19f*normal(rng);v=normal(rng);}
            }
            d.copy(left-pad,l.data(),l.size()*4);
            d.copy(right-pad,r.data(),r.size()*4);
        }
        d.copy(x-pad,a.data(),a.size()*4);
        step(0);
        const auto target=read(x,a,n),partial=read(s,b,m);
        d.copy(x-pad,a.data(),a.size()*4);
        d.copy(s-pad,b.data(),b.size()*4);
        step(1);
        require(same(target,read(x,a,n)) && same(partial,read(s,b,m)),"FP32 mismatch");
        require(same(l,read(left,l,k)) && same(r,read(right,r,k)),"changed projection");
    }
    if(!trials)return;
    using Clock=std::chrono::steady_clock;
    std::vector<double> times[2];
    for(int i=0;i<trials;++i)for(int j=0;j<2;++j){
        int mode=(i+j+d.id)%2;
        auto start=Clock::now();
        step(mode);
        times[mode].push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
    }
    for(auto &v:times)std::sort(v.begin(),v.end());
    std::printf("{\"device\":%d,\"rows\":%d,\"halves\":%d,\"values\":%d,\"diffs\":0,\"base_us\":%.2f,\"new_us\":%.2f}\n",
                d.id,rows,halves,4*(n+m),times[0][trials/2],times[1][trials/2]);
    std::fflush(stdout);
}
}
int main()try{
#ifdef D27_TEST
    const int trials=0;
#else
    const int trials=81;
    const auto *guard=std::getenv("K200_GUARDED");
    require(guard && !std::strcmp(guard,"1"),"use guarded launcher");
    k200_prepare_two_pds(sdk_fill);
#endif
    for(int pd:{0,1}){
        PD d(pd);
        for(int rows:{1,2,3,4,5,6,7,8,64,128})for(int halves:{0,1})
            test(d,rows,halves,trials);
    }
#ifdef D27_TEST
    std::puts("Residual and RMS tiles passed 160 cases on 2 owners and 10 widths");
#endif
    return 0;
}catch(const std::exception &e){
    std::fprintf(stderr,"residual check failed %s\n",e.what());
    return 1;
}
