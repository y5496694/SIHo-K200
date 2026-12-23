// Hardware-free bit and transfer checks for 64/128-row CL activation quantization.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
namespace {
int worker;
bool force_saturation;
void ensure(bool ok){if(!ok)throw std::runtime_error("Wide quantizer invariant");}
struct Region {
    unsigned char *base=nullptr;
    int size=0,stride=0;
    std::vector<int> visits;
    void set(void *p,int len,int unit) {
        base=static_cast<unsigned char *>(p);size=len;stride=unit;
        visits.assign(len/unit,0);
    }
    bool record(const void *p,int len,bool output){
        const uintptr_t off=uintptr_t(p)-uintptr_t(base);
        if(off>=uintptr_t(size))return false;
        ensure(len>0 && len<=4096 && !(off%stride) && !(len%stride) && off+len<=uintptr_t(size));
        for(int i=off/stride;i<int((off+len)/stride);++i){
            if(output)ensure(!visits[i]);
            ++visits[i];
        }
        return true;
    }
    void expect(int count) const { for(int n:visits)ensure(n==count); }
};
Region in,q,scale;
void GM2LM(const void *from,void *to,int bytes){
    ensure(!(uintptr_t(to)&63) && in.record(from,bytes,false));
    std::memcpy(to,from,bytes);
}
void LM2GM(const void *from,void *to,int bytes){
    ensure(!(uintptr_t(from)&63) && (q.record(to,bytes,true) || scale.record(to,bytes,true)));
    std::memcpy(to,from,bytes);
}
float from_bits(unsigned b){float f;std::memcpy(&f,&b,4);return f;}
unsigned bits(float f){unsigned b;std::memcpy(&b,&f,4);return b;}
void _x256_svmul_ls(float v,const float *x,float *y){
    ensure(!((uintptr_t(x)|uintptr_t(y))&31));
    if(force_saturation)v*=1.5f; // Exercise the original clamp on every nonzero row.
    for(int j=0;j<8;++j)y[j]=v*x[j];
}
void _x256_vvadd_ls(const float*,const float*,float*){ensure(false);}
#define D27_TEST
#define _global_ptr_
#define __device__
#define __global__
#define __local__
#include "quant/d27-cl.inc"
#include "quant/d27-qcache.inc"

alignas(64) float x[128*8704],scales[128*16],ref_scales[128*16];
alignas(64) int8_t vals[128*8704],ref_vals[128*8704];
long long checked=0,spared=0;
void run(int m,int k,int pattern,std::mt19937 &rng){
    force_saturation=(pattern==7);
    for(int i=0;i<m*k;++i){
        const int r=i/k,j=i%k;
        float v=0;
        if(pattern==0)v=(j%2)?0.f:-0.f;
        if(pattern==1)v=j==k-1?-127.f:float(i%254)-126.5f;
        if(pattern==2)v=j==(r*512)%k?-float(1+r):float(int(rng()%200)-100)/101.f;
        if(pattern==3 || pattern==7)v=std::uniform_real_distribution<float>(-64.f,64.f)(rng);
        if(pattern==4)v=(j%16==0?-1.f:1.f)*float(r+1)*1e-12f;
        if(pattern==5)v=std::ldexp(float(int(rng()%255)-127),r-80);
        if(pattern==6){
            const float tie=float(i%254)-126.5f;
            v=j==k-2048?127.f:std::nextafter(tie,j%3?0.f:1000.f);
        }
        x[i]=v;
    }
    std::array<int,64> order;
    for(int i=0;i<64;++i)order[i]=i;
    in.set(x,m*k*4,2048);q.set(ref_vals,m*k,512);scale.set(ref_scales,m*64,64);
    for(int t:order){worker=t;d27_quant(ref_vals,ref_scales,x,m,k,0);}
    in.expect(2);q.expect(1);scale.expect(1);
    in.set(x,m*k*4,2048);q.set(vals,m*k,512);scale.set(scales,m*64,64);
    std::shuffle(order.begin(),order.end(),rng);
    for(int t:order){worker=t;d27_qcache(vals,scales,x,m,k,0);}
    q.expect(1);scale.expect(1);
    for(int i=0;i<m*k/512;++i)ensure(in.visits[i]==(512*i%k<k-2048?2:1));
    ensure(!std::memcmp(scales,ref_scales,m*64));
    ensure(!std::memcmp(vals,ref_vals,m*k));
    for(int r=0;r<m;++r){
        float mx=0.f;
        for(int j=0;j<k;++j)mx=std::max(mx,std::abs(x[r*k+j]));
        if(mx==0)mx=1.f;
        for(int j=0;j<16;++j)ensure(scales[16*r+j]==mx/127.f);
        float inv=127.f/mx;
        if(force_saturation)inv*=1.5f;
        for(int j=0;j<k;++j){
            const float v=x[r*k+j]*inv;
            ensure(vals[r*k+j]==std::clamp(int(v+(v>=0?.5f:-.5f)),-127,127));
        }
    }
    checked+=m*(k+64);spared+=m*2048*4;
}
}
int main(){
    std::mt19937 rng(2128);
    int count=0;
    for(int m:{64,128})for(int k:{5120,6144,8704})for(int p=0;p<8;++p){
        run(m,k,p,rng);++count;
    }
    in=q=scale=Region{};
    for(int m:{0,1,2,8,32,63,65,127,129})d27_qcache(vals,scales,x,m,5120,0);
    for(int k:{0,64,256,4096,5121,6143,8703,8705})d27_qcache(vals,scales,x,128,k,0);
    d27_qcache(vals,scales,x,64,5120,1);
    printf("Wide Q4 activations cases=%d bytes=%lld differences=0 fewer_input_bytes=%lld\n",count,checked,spared);
}
