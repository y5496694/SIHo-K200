// Validate every K200 matrix path against direct CPU dequantization on
// a handful of the actual layer-zero GGUF tensors. Never runs in inference.
#include "mat.h"
#include <xpu/runtime.h>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <vector>
#include <cassert>
#include <random>
#include <cstring>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
using U=unsigned char;
using Vec=std::vector<float>;
static float half(const U *p) {
    _Float16 v; memcpy(&v,p,2);return v;
}
static Vec reference(const U *w,const Vec& x,int k,int n,bool q6=false) {
    Vec y(n);
    for(int r=0;r<n;r++) {
        float sum=0;
        for(int j=0;j<k;) {
            if(!q6){
                const float d=half(w);
                for(int i=0;i<16;i++)sum+=d*((int(w[2+i]&15)-8)*x[j+i]+(int(w[2+i]>>4)-8)*x[j+i+16]);
                w+=18; j+=32;
            }else{
                float d=half(w+208);
                for(int t=0;t<256;++t){
                    int a=t/128,b=t%128/32,c=t%32;
                    int lo=(w[64*a+32*(b%2)+c]>>((b/2)*4))&15;
                    int hi=(w[128+32*a+c]>>(2*b))&3;
                    sum+=d*int8_t(w[192+t/16])*(lo+hi*16-32)*x[j+t];
                }
                w+=210; j+=256;
            }
        }
        y[r]=sum;
    }
    return y;
}
template <typename F>
static void verify(const char* name,F fn,const float *d,const Vec &ref){
    assert(fn());
    Vec out(ref.size());
    assert(xpu_memcpy(out.data(),d,out.size()*4,XPU_DEVICE_TO_HOST)==0);
    double e=0,r=0;
    for(size_t i=0;i<out.size();i++){
        e+=std::pow(out[i]-ref[i],2);
        r+=std::pow(ref[i],2);
    }
    auto start=std::chrono::steady_clock::now();
    for(int i=0;i<20;i++)assert(fn());
    double t=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    printf("%s relL2 %.7g avg %.3f us\n",name,std::sqrt(e/r),t*50000);fflush(stdout);
    assert(std::sqrt(e/r)<0.04);
}
int main(int argc,char**argv){
    assert(argc==2&&getenv("K200_GUARDED"));
    int fd=open(argv[1],O_RDONLY);assert(fd>=0);
    struct stat st;assert(!fstat(fd,&st)&&st.st_size==15476864256);
    auto raw=(const U*)mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    assert(raw!=MAP_FAILED);
    const U *gate=raw+1866456320,*up=raw+1916591360,*down=raw+1816321280;
    constexpr int k=5120,n=17408;
    Vec x(n);
    std::mt19937 rng(222);
    for(float& f:x)f=std::normal_distribution<float>()(rng);
    std::vector<std::pair<int,void*>> bufs;
    auto alloc=[&](int pd,size_t size){
        void *p=nullptr;assert(!xpu_set_device(pd)&&size>0&&!xpu_malloc(&p,size,XPU_MEM_HBM));
        bufs.emplace_back(pd,p);return p;
    };
    auto *a=(float*)alloc(0,4*n),*y=(float*)alloc(0,4*31040),*z=(float*)alloc(0,4*31040);
    assert(!xpu_memcpy(a,x.data(),n*4,XPU_HOST_TO_DEVICE));
    auto run=[&](const char*name,const U*w,int c,int rows,bool q6=false){
        auto *p=alloc(0,dense_size(c,rows,q6));
        assert(dense_pack(0,p,w,c,rows,q6));
        auto ref=reference(w,x,c,rows,q6);
        verify(name,[&]{return dense_mat(0,y,p,a,c,rows,q6);},y,ref);
        return p;
    };
    auto *beta=run("beta",raw+1966747072,k,96);
    auto *proj=run("projection",raw+1769135360,k,16384);
    run("out",raw+1967188096,6144,k);
    auto *g=run("gate",gate,k,n);
    auto *u=run("up",up,k,n);
    run("down",down,n,k);
    run("head6",raw+10988800,k,31040,true);
    run("head4",raw+1053953280,k,31040);
    auto r=reference(gate,x,k,n),s=reference(up,x,k,n);
    verify("pair",[&]{return dense_pair(0,y,z,g,u,a,k,n);},y,r);
    verify("pair-up",[&]{return dense_pair(0,y,z,g,u,a,k,n);},z,s);
    for(int i=0;i<n;i++)r[i]=r[i]/(1+std::exp(-r[i]))*s[i];
    auto ref=reference(down,r,n,k);
    void *p[2];
    for(int i=0;i<2;i++) {
        auto sz=dense_size(k,n/2,false);
        p[i]=alloc(i,sz);
        assert(dense_ffn_pack(i,p[i],alloc(i,sz),alloc(i,sz),gate,up,down));
    }
    verify("ffn2",[&]{return dense_ffn(0,y,a,p[0],p[1]);},y,ref);
    auto *bx=(float*)alloc(0,k*16*4),*by=(float*)alloc(0,16384*16*4);
    auto b0=reference(raw+1966747072,x,k,96),p0=reference(raw+1769135360,x,k,16384);
    Vec xx(x.begin(),x.begin()+k);
    for(auto &v:xx)v*=-0.5f;
    auto b1=reference(raw+1966747072,xx,k,96),p1=reference(raw+1769135360,xx,k,16384);
    r=reference(gate,xx,k,n);s=reference(up,xx,k,n);
    for(int i=0;i<n;i++)r[i]=r[i]/(1+std::exp(-r[i]))*s[i];
    auto ref1=reference(down,r,n,k);
    void *qw[2];
    for(int i=0;i<2;i++){
        qw[i]=alloc(i,dense_size(k,8192,false));
        assert(dense_pack(i,qw[i],raw+1769135360+size_t(i)*k*8192/32*18,k,8192,false));
    }
    auto *cx=(float*)alloc(1,k*8*4),*cy=(float*)alloc(1,16384*8*4);
    const U *out_weights=raw+1967188096;
    void *ow[2];
    float *ox[2];
    for(int i=0;i<2;++i){
        ow[i]=alloc(i,dense_size(6144,2560,false));
        assert(dense_pack(i,ow[i],out_weights+size_t(i)*6144*2560/32*18,6144,2560,false));
        ox[i]=(float*)alloc(i,6144*8*4);
    }
    Vec xalt(x.begin(),x.begin()+6144);
    for(float &v:xalt)v=std::normal_distribution<float>()(rng);
    const auto out0=reference(out_weights,x,6144,k),out1=reference(out_weights,xalt,6144,k);
    for(int m:{1,2,3,4,5,6,7,8,16}){
        assert(!xpu_set_device(0));
        Vec in,br,pr,fr;
        for(int j=0;j<m;j++){
            auto &inrow=j%2?xx:x;
            in.insert(in.end(),inrow.begin(),inrow.begin()+k);
            auto &b=j%2?b1:b0;auto &t=j%2?p1:p0;auto &o=j%2?ref1:ref;
            br.insert(br.end(),b.begin(),b.end());
            pr.insert(pr.end(),t.begin(),t.end());
            fr.insert(fr.end(),o.begin(),o.end());
        }
        assert(!xpu_memcpy(bx,in.data(),in.size()*4,XPU_HOST_TO_DEVICE));
        printf("rows=%d\n",m);fflush(stdout);
        if(m<=8){
            Vec input,expected;
            for(int j=0;j<m;j++){
                auto &inrow=j%2?xalt:x;
                auto &outrow=j%2?out1:out0;
                input.insert(input.end(),inrow.begin(),inrow.begin()+6144);
                expected.insert(expected.end(),outrow.begin(),outrow.end());
            }
            // Check both ownership directions, including row joins and the
            // direct single-row path. Every row uses both output shards.
            for(int i=0;i<2;++i) {
                assert(!xpu_set_device(i));
                assert(!xpu_memcpy(ox[i],input.data(),input.size()*4,XPU_HOST_TO_DEVICE));
                float *dst=i?cy:by;
                verify(i?"output1":"output0",[&]{return dense_projection(i,dst,ox[i],ow[0],ow[1],m);},dst,expected);
            }
            assert(!xpu_set_device(0));
            verify("query0",[&]{return dense_query(0,by,bx,qw[0],qw[1],16384,m);},by,pr);
            assert(!xpu_set_device(1));
            assert(!xpu_memcpy(cx,in.data(),in.size()*4,XPU_HOST_TO_DEVICE));
            verify("query1",[&]{return dense_query(1,cy,cx,qw[0],qw[1],16384,m);},cy,pr);
            assert(!xpu_set_device(0));
        }
        if(m==1)continue;
        verify("beta-batch",[&]{return dense_many(0,by,beta,bx,k,96,m);},by,br);
        verify("proj-batch",[&]{return dense_many(0,by,proj,bx,k,16384,m);},by,pr);
        verify("ffn-batch",[&]{return dense_ffn_many(0,by,bx,p[0],p[1],m);},by,fr);
    }
    dense_cleanup();
    for(auto &v:bufs){assert(!xpu_set_device(v.first)&&!xpu_free(v.second));}
}
