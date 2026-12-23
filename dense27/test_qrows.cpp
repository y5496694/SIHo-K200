// Hardware-free check of the short-batch CL activation quantizers.
// Build with g++ -std=c++17 -O2 -ffp-contract=off test_qrows.cpp.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

// Shared CPU and guarded-device fixtures. All inputs are finite and have
// finite inverse scales. Explicitly straddle every signed half-integer.
#include <cmath>
#include <limits>
static float qrow_input(int pattern,int r,int c,int width,std::mt19937 &rng){
    const int i=r*width+c;
    switch(pattern){
    case 0: return (i&1)?0.f:-0.f;
    case 1: return c==width-1?127.f:float(i%254)-126.5f;
    case 2: return c==r*64?-float(1+r):float(int(rng()%200)-100)/101.f;
    case 3: return std::uniform_real_distribution<float>(-64.f,64.f)(rng);
    case 4: return (c%16==0?-1.f:1.f)*float(r+1)*1e-12f;
    case 5:
    case 6:
        return c==width-1?-127.f:std::nextafter(float(i%254)-126.5f,pattern==5?128.f:-128.f);
    case 7: {
        const int exponent=((r%4)*76)-114;
        return std::ldexp(c==width-1?-127.f:(float(i%254)-126.5f),exponent);
    }
    case 8: return c==0?std::numeric_limits<float>::max():
                    std::ldexp(float(int(rng()%255)-127),120);
    case 9: return c==width/2?0x1p-119f:std::ldexp(float(int(rng()%255)-127),-126);
    }
    throw std::logic_error("unknown qrows pattern");
}

namespace {
bool force_fallback=false;
int forced_steps=0;
int worker;
void ensure(bool ok){if(!ok)throw std::runtime_error("Q4 activation quantizer check failed");}
struct Region {
    unsigned char *base=nullptr;
    int size=0,alignment=0;
    std::vector<int> visits;
    void set(void *p,int bytes,int stride) {
        base=static_cast<unsigned char *>(p);size=bytes;alignment=stride;
        visits.assign(bytes/stride,0);
    }
    bool record(const void *p,int len,bool writing){
        const uintptr_t off=uintptr_t(p)-uintptr_t(base);
        if(off>=uintptr_t(size))return false;
        ensure(len>0 && len<=4096 && !(off%alignment) && !(len%alignment) && off+len<=uintptr_t(size));
        for(int i=off/alignment;i<int((off+len)/alignment);++i){
            if(writing)ensure(!visits[i]);
            ++visits[i];
        }
        return true;
    }
    void expect(int count) const { for(int n:visits)ensure(n==count); }
};
Region in,peak,q,scale;
void GM2LM(const void *from,void *to,int len) {
    ensure(!(uintptr_t(to)&63));
    ensure(in.record(from,len,false) || peak.record(from,len,false));
    std::memcpy(to,from,len);
}
void LM2GM(const void *from,void *to,int len) {
    ensure(!(uintptr_t(from)&63));
    ensure(q.record(to,len,true) || scale.record(to,len,true) || peak.record(to,len,true));
    std::memcpy(to,from,len);
}
float from_bits(unsigned b){float f;std::memcpy(&f,&b,4);return f;}
unsigned bits(float f){unsigned b;std::memcpy(&b,&f,4);return b;}
void _x256_svmul_ls(float v,const float *x,float *y) {
    ensure(!((uintptr_t(x)|uintptr_t(y))&31));
    for(int i=0;i<8;++i)y[i]=v*x[i];
    // For one pass force the SIMD range probe above 127.25 in the
    // CPU mock only. The real scaled values stay unchanged.
    if(force_fallback && y==x+8){ y[0]=127.5f;++forced_steps; }
}

#define D27_TEST
#define _global_ptr_
#define __device__
#define __global__
#define __local__
#include "quant/d27-qrows.inc"

alignas(64) float x[8*10240],s[32*16];
alignas(64) int8_t vals[32*10240];
alignas(64) unsigned peaks[8*32];
long long checked=0;
void run(int m,int k,bool compact,int pattern,std::mt19937 &rng){
    const int rows=compact?m:32;
    for(int i=0;i<m*k;++i){
        const int r=i/k, j=i%k;
        x[i]=qrow_input(pattern,r,j,k,rng);
    }
    std::memset(peaks,0xff,sizeof(peaks));
    std::memset(vals,0x80,sizeof(vals));
    std::memset(s,0xff,sizeof(s));
    in.set(x,m*k*4,256);peak.set(peaks,m*32*4,4);q.set(vals,rows*k,64);scale.set(s,rows*64,64);
    std::array<int,64> order;
    for(int t=0;t<64;++t)order[t]=t;
    std::shuffle(order.begin(),order.end(),rng);
    for(int t:order){
        worker=t;
        const auto slice=qrow_slice(t,m,k);
        ensure(slice.extent>=64 && slice.extent<=1280 && slice.offset%64==0 && slice.extent%64==0 &&
               slice.offset+slice.extent<=(slice.row+1)*k && slice.rank>=0 && slice.rank<slice.count &&
               slice.count>=8 && slice.count<=32);
        d27_peak_short(peaks,x,m,k,0);
    }
    in.expect(1);
    for(int r=0;r<m;++r)for(int i=0;i<32;++i)
        ensure(peak.visits[r*32+i]==int(i<(63-r)/m+1));
    std::shuffle(order.begin(),order.end(),rng);
    for(int t:order){
        worker=t;
        (compact?d27_quant_compact:d27_quant_short)(vals,s,x,peaks,m,k);
    }
    in.expect(2);q.expect(1);scale.expect(1);
    for(int r=0;r<rows;++r){
        unsigned mx=0;
        if(r<m)for(int i=0;i<k;++i)mx=std::max(mx,bits(x[r*k+i])&0x7fffffffu);
        const float f=mx?from_bits(mx):1.f;
        for(int i=0;i<16;++i)ensure(s[r*16+i]==(r<m?f/127.f:1.f));
        for(int i=0;i<k;++i){
            const float v=r<m?x[r*k+i]*(127.f/f):0.f;
            const int want=std::clamp(int(v+(v>=0?.5f:-.5f)),-127,127);
            ensure(vals[r*k+i]==want);
        }
    }
    checked+=rows*k;
}
}

int main() {
    std::mt19937 rng(7229);
    int cases=0;
    for(int m=2;m<=8;++m)for(int k:{5120,6144,8704,10240})for(bool compact:{false,true}){
        if(compact && k>=8704)continue;
        for(int pattern=0;pattern<10;++pattern){run(m,k,compact,pattern,rng);++cases;}
    }
    force_fallback=true;
    for(int m=2;m<=8;++m)for(int k:{5120,6144,8704,10240})for(bool compact:{false,true}){
        if(compact && k>=8704)continue;
        run(m,k,compact,3,rng);++cases;
    }
    ensure(forced_steps==42*64);
    // Unsupported layouts and FP16 must not read or write.
    in=q=peak=scale=Region{};
    d27_peak_short(peaks,x,2,5120,1);
    d27_quant_compact(vals,s,x,peaks,8,10240);
    for(int m:{0,1,9,128}) {
        d27_peak_short(peaks,x,m,5120,0);
        d27_quant_short(vals,s,x,peaks,m,5120);
        d27_quant_compact(vals,s,x,peaks,m,5120);
    }
    for(int k:{0,128,4352,6143,8192}){
        d27_peak_short(peaks,x,3,k,0);
        d27_quant_short(vals,s,x,peaks,3,k);
        d27_quant_compact(vals,s,x,peaks,3,k);
    }
    std::printf("Q4 short activations passed %d cases bytes=%lld\n",cases,checked);
}
