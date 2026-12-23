// Preserve both FP32 rounding steps and enforce DMA boundaries on each worker.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
static void require(bool ok,const char *msg){ if(!ok)throw std::runtime_error(msg); }
static int rows_active=0;
static const float *region[4]{};
static int visits[4][64]{};
static void trace(const void *p,int bytes,bool read,int tid){
    if(!region[0])return;
    const int width=80*rows_active;
    require(width>0 && tid>=0 && tid<64 && bytes==width*4,"unexpected DMA length");
    for(int j=read?0:3;j<(read?3:4);++j)if(p==region[j]+tid*width){
        require(++visits[j][tid]==1,"duplicate DMA");
        return;
    }
    throw std::runtime_error("bad DMA offset or direction");
}
#define D27_TEST
#define D27_CL_ONLY
#define D27_DMA_TRACE trace
#include "test-transport.h"

constexpr int pad=64,capacity=8*5120;
struct alignas(64) Buffer {
    float mem[2*pad+capacity];
    float *data(){return mem+pad;}
};
static Buffer X,L,R,initial,local_copy,remote_copy,ref,sum;
static std::mt19937 rng(5489);
static void compare(int rows,int owner,int kind){
    const int count=5120*rows;
    auto *x=X.data(),*l=owner?R.data():L.data(),*r=owner?L.data():R.data();
    for(auto *a:{&X,&L,&R,&sum})for(auto &f:a->mem)f=-0x1.3p+123f;
    constexpr float d=std::numeric_limits<float>::denorm_min();
    const float edge[][3]={
        {1.f,0x1p25f,-0x1p25f},{-0x1p25f,0x1p25f,1.f},
        {0.f,-0.f,0.f},{-0.f,-0.f,-0.f},{0.f,-0.f,-0.f},{-0.f,0.f,-0.f},
        {d,-d,d},{-d,d,-d},{0.f,d,d},{-d,-d,-d},
        {1.f,1.f,0x1p-24f},{1.f,1.f,-0x1p-24f},{-1.f,1.f,0x1p-23f}
    };
    auto random=[](){return std::uniform_real_distribution<float>(-30.f,30.f)(rng);};
    for(int i=0;i<count;++i){
        if(kind==0){x[i]=random();l[i]=random();r[i]=random();}
        else if(kind==1){
            const auto &v=edge[i%(sizeof(edge)/sizeof(edge[0]))];
            x[i]=v[0];l[i]=v[1];r[i]=v[2];
        }else if(kind==2){
            x[i]=random();l[i]=std::ldexp(random(),int(rng()%90)-36);r[i]=-l[i];
        }else{
            x[i]=float(i%97);l[i]=float(i%83);r[i]=float(i%71);
        }
    }
    ref=initial=X;local_copy=L;remote_copy=R;
    for(int i=0;i<count;++i)sum.data()[i]=l[i]+r[i];
    for(worker=0;worker<64;++worker){
        if(rows==1)d27_add(ref.data(),sum.data());
        else d27_addb(ref.data(),sum.data(),rows);
    }
    rows_active=rows;
    region[0]=l;region[1]=r;region[2]=x;region[3]=x;
    std::memset(visits,0,sizeof(visits));
    std::array<int,64> tids{};
    for(int i=0;i<64;++i)tids[i]=i;
    std::shuffle(tids.begin(),tids.end(),rng);
    for(int tid:tids){worker=tid;d27_ffnadd(x,l,r,rows);}
    region[0]=nullptr;
    for(const auto &v:visits)for(int t:v)require(t==1,"missing DMA");
    require(!std::memcmp(&X,&ref,sizeof(X)),"residual or output guard mismatch");
    require(!std::memcmp(&local_copy,&L,sizeof(L)) && !std::memcmp(&remote_copy,&R,sizeof(R)),
            "input overwritten");
    if(kind==1)require(x[0]==1.f && x[1]==0.f,"incorrect FP32 addition order");
}
int main()try{
    int calls=0,compared=0;
    for(int rows=1;rows<=8;++rows)for(int owner:{0,1})for(int kind=0;kind<4;++kind){
        compare(rows,owner,kind);
        ++calls;compared+=5120*rows;
    }
    for(int bad:{-1,0,9,16,64,128}){
        for(worker=0;worker<64;++worker)d27_ffnadd(nullptr,nullptr,nullptr,bad);
    }
    std::printf("FFN add offline cases=%d outputs=%d byte_diffs=0 invalid_rows=6 dma_checks=%d\n",
                calls,compared,calls*64*4);
    return 0;
}catch(const std::exception &e){
    std::fprintf(stderr,"offline mismatch %s\n",e.what());return 1;
}
