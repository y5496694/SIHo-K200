// Offline M1 CL emulation. Verify DMA ownership and full A8 + residual
// against a scalar reconstruction, including moving tails on K changes.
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
void ensure(bool ok){if(!ok)throw std::runtime_error("Single-row quantizer invariant");}
struct Region {
    unsigned char *base=nullptr;
    int size=0,stride=0;
    std::vector<int> writes,reads;
    void set(void *p,int len,int unit) {
        base=static_cast<unsigned char *>(p);size=len;stride=unit;
        writes.assign(len/unit,0);reads.assign(len/unit,0);
    }
    bool record(const void *p,int len,bool output){
        const uintptr_t off=uintptr_t(p)-uintptr_t(base);
        if(off>=uintptr_t(size))return false;
        ensure(len>0 && len<=640 && !(off%stride) && !(len%stride) && off+len<=uintptr_t(size));
        for(int i=off/stride;i<int((off+len)/stride);++i){
            if(output)ensure(!writes[i] && !reads[i]);
            ++(output?writes:reads)[i];
        }
        return true;
    }
    void expect(int w,int r) const {
        for(int n:writes)ensure(n==w);
        for(int n:reads)ensure(n==r);
    }
};
Region input,resid,main_peaks,res_peaks,quant,params;
void GM2LM(const void *from,void *to,int bytes){
    ensure(!(uintptr_t(to)&63) && !(uintptr_t(from)&63));
    ensure(input.record(from,bytes,false) || resid.record(from,bytes,false) ||
           main_peaks.record(from,bytes,false) || res_peaks.record(from,bytes,false));
    std::memcpy(to,from,bytes);
}
void LM2GM(const void *from,void *to,int bytes){
    ensure(!(uintptr_t(from)&63));
    ensure(resid.record(to,bytes,true) || main_peaks.record(to,bytes,true) ||
           res_peaks.record(to,bytes,true) || quant.record(to,bytes,true) || params.record(to,bytes,true));
    std::memcpy(to,from,bytes);
}
float from_bits(unsigned b){float f;std::memcpy(&f,&b,4);return f;}
unsigned bits(float f){unsigned b;std::memcpy(&b,&f,4);return b;}
void _x256_svmul_ls(float v,const float *x,float *y){
    ensure(!((uintptr_t(x)|uintptr_t(y))&31));
    for(int j=0;j<8;++j)y[j]=v*x[j];
}
void _x256_vvsub_ls(const float *x,const float *y,float *z){
    ensure(!((uintptr_t(x)|uintptr_t(y)|uintptr_t(z))&31));
    for(int j=0;j<8;++j)z[j]=x[j]-y[j];
}
#define D27_TEST
#define _global_ptr_
#define __device__
#define __global__
#define __local__
#include "quant/d27-qsingle.inc"

alignas(64) float x[10240],res[10240],scales[16];
alignas(64) int8_t vals[4*10240+1024];
alignas(64) unsigned peaks0[64],peaks1[64];
long long checked=0;
float peak(const float *p,int n){
    float maximum=0;
    for(int i=0;i<n;++i)maximum=std::max(maximum,std::abs(p[i]));
    return maximum;
}
void run(int k,int pattern,std::mt19937 &rng){
    for(int j=0;j<k;++j){
        float v=0.f;
        if(pattern==0)v=(j%2)?0.f:-0.f;
        if(pattern==1)v=j==k-1?-127.f:float(j%254)-126.5f;
        if(pattern==2)v=j==k/2?-1.f:float(int(rng()%200)-100)/101.f;
        if(pattern==3)v=float(j%255)-127.f;
        if(pattern==4)v=(j%16==0?-1.f:1.f)*1e-12f;
        if(pattern==5)v=std::ldexp(float(int(rng()%255)-127),j%128-80);
        if(pattern==6)v=j==0?127.f:std::nextafter(float(j%254)-126.5f,j%3?0.f:1000.f);
        if(pattern>6)v=std::uniform_real_distribution<float>(-64.f,64.f)(rng);
        x[j]=v;
    }
    const int bytes=4*k+1024;
    // A missing write cannot pass by reusing a matching old zero tail.
    std::memset(vals,0x80,sizeof(vals));
    std::memset(scales,0xff,sizeof(scales));
    input.set(x,k*4,128);resid.set(res,k*4,128);
    quant.set(vals,bytes,64);params.set(scales,64,64);
    main_peaks.set(peaks0,256,4);res_peaks.set(peaks1,256,4);
    std::array<int,64> order;
    for(int i=0;i<64;++i)order[i]=i;
    std::shuffle(order.begin(),order.end(),rng);
    for(int t:order){
        auto s=single_slice(t,k);
        ensure(s.offset%32==0 && s.count%32==0 && s.count>=64 && s.count<=160 && s.offset+s.count<=k);
        worker=t;d27_single_peak(peaks0,x,k,0);
        ensure(peaks0[t]==bits(peak(x+s.offset,s.count)));
    }
    input.expect(0,1);main_peaks.expect(1,0);
    std::shuffle(order.begin(),order.end(),rng);
    for(int t:order){
        worker=t;d27_single_main(vals,res,peaks1,x,peaks0,k,0);
        auto s=single_slice(t,k);ensure(peaks1[t]==bits(peak(res+s.offset,s.count)));
    }
    input.expect(0,2);resid.expect(1,0);res_peaks.expect(1,0);main_peaks.expect(1,64);
    std::shuffle(order.begin(),order.end(),rng);
    for(int t:order){worker=t;d27_single_residual(vals,scales,res,peaks0,peaks1,k);}
    input.expect(0,2);resid.expect(1,1);main_peaks.expect(1,65);res_peaks.expect(1,64);
    quant.expect(1,0);params.expect(1,0);
    float expected[16]={};
    std::vector<int8_t> codes(bytes,0);
    std::vector<float> remainder(k);
    for(int r=0;r<2;++r){
        const float *src=r?remainder.data():x;
        float mx=peak(src,k);
        if(!mx)mx=1.f;
        const float step=mx/127.f,inv=127.f/mx;
        expected[r]=step;expected[r+2]=mx;
        for(int j=0;j<k;++j){
            const float v=src[j]*inv;
            const int code=std::clamp(int(v+(v>=0?.5f:-.5f)),-127,127);
            codes[2*k*r+j/32*64+j%32]=int8_t(code);
            if(!r)remainder[j]=src[j]-float(code)*step;
        }
    }
    ensure(!std::memcmp(remainder.data(),res,k*4));
    ensure(!std::memcmp(expected,scales,sizeof(scales)));
    ensure(!std::memcmp(codes.data(),vals,bytes));
    checked+=bytes+64;
}
}
int main(){
    std::mt19937 rng(271);
    int count=0;
    for(int p=0;p<40;++p)for(int k:{10240,5120,8704,6144}){
        run(k,p,rng);++count;
    }
    input=resid=main_peaks=res_peaks=quant=params=Region{};
    for(int k:{0,32,2048,4096,4352,5119,5632,8192,8705,10239,11008,12288,16384}){
        d27_single_peak(peaks0,x,k,0);
        d27_single_main(vals,res,peaks1,x,peaks0,k,0);
        d27_single_residual(vals,scales,res,peaks0,peaks1,k);
    }
    d27_single_peak(peaks0,x,5120,1);
    d27_single_main(vals,res,peaks1,x,peaks0,5120,1);
    printf("Single Q4 activations cases=%d bytes=%lld differences=0 residuals=exact\n",count,checked);
}
