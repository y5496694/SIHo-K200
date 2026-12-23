#pragma once
#ifndef D27_TEST
#include "ops.inc"
#endif
// One rotated key and value (512 FP32 lanes) become 16 positive FP32
// scales followed by 512 biased signed bytes. A complete time pair is
// four 576-byte records, preserving 64-byte alignment for every transfer.
#if defined(D27_TEST) || defined(OP_kvq8)
#define Q8_LOCAL __local__ __attribute__((aligned(64)))
#define Q8_INLINE static __device__ inline __attribute__((always_inline))
Q8_INLINE unsigned d27_q8_code(float x){
    int v=int(x+(x<0?-.5f:.5f));
    return unsigned(v>127?255:v< -127?1:v+128);
}
Q8_INLINE void d27_q8_record(unsigned *dst,float *x){
    for(int b=0;b!=16;++b){
        auto *part=x+b*32;
        unsigned peak=0;
#ifndef D27_TEST
#pragma clang loop unroll_count(8)
#endif
        for(int i=0;i<32;++i){
            union {float f;unsigned u;} v;
            v.f=part[i];
            unsigned a=v.u&0x7fffffffu;
            if(a>peak)peak=a;
        }
        union {float f;unsigned u;} hi,scale;
        hi.u=peak;
        // A tiny, nonfinite or all-zero block maps to zero. Avoid
        // converting an out-of-range floating point value to an integer.
        const bool valid=peak>=0x10000000u && peak<=0x70000000u;
        scale.f=valid?hi.f/127.f:0.f;
        dst[b]=scale.u;
        auto *q=dst+16+8*b;
        if(!valid){
            for(int i=0;i!=8;++i)q[i]=0x80808080u;
            continue;
        }
        const float inv=127.f/hi.f;
        for(int i=0;i<32;i+=8)_x256_svmul_ls(inv,part+i,part+i);
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
        for(int i=0;i<8;++i){
            const auto *v=part+4*i;
            q[i]=d27_q8_code(v[0])|(d27_q8_code(v[1])<<8)|
                 (d27_q8_code(v[2])<<16)|(d27_q8_code(v[3])<<24);
        }
    }
}
Q8_INLINE void d27_q8_expand(float *dst,const unsigned *src){
    for(int b=0;b!=16;++b){
        const auto *q=src+16+8*b;
        auto *part=dst+32*b;
        union {float f;unsigned u;} scale;
        scale.u=src[b];
#ifndef D27_TEST
#pragma clang loop unroll(full)
#endif
        for(int i=0;i!=8;++i){
            const unsigned packed=q[i];
            for(int j=0;j!=4;++j)
                part[4*i+j]=float(int((packed>>(8*j))&255u)-128);
        }
        for(int i=0;i<32;i+=8)_x256_svmul_ls(scale.f,part+i,part+i);
    }
}
extern "C" __global__ void d27_kvq8(float *working,unsigned *storage,int pos,int rows,int capacity){
    if(capacity<32 || capacity>16384 || rows<1 || rows>128 || pos<0 || pos>capacity-rows)return;
    Q8_LOCAL unsigned words[576];
    Q8_LOCAL float values[2048];
    const int tid=D27_TID;
    for(int pair=tid;pair<(pos>>1);pair+=64){
        GM2LM(storage+576*pair,words,2304);
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
        for(int j=0;j<4;++j)d27_q8_expand(values+512*j,words+144*j);
        LM2GM(values,working+pair*2048,4096);
        LM2GM(values+1024,working+pair*2048+1024,4096);
    }
    // The possible unpaired previous time step is read only. The output
    // of every fresh projection is rounded before its first attention.
    for(int id=2*(pos&~1)+tid;id<2*(pos+rows);id+=64){
        const int token=id>>1;
        const int record=(id&~3)+2*(id&1)+(token&1);
        if(token>=pos){
            GM2LM(working+record*512,values,2048);
            d27_q8_record(words,values);
            LM2GM(words,storage+record*144,576);
        }else{
            GM2LM(storage+record*144,words,576);
        }
        d27_q8_expand(values,words);
        LM2GM(values,working+record*512,2048);
    }
}
#undef Q8_LOCAL
#undef Q8_INLINE
#endif
