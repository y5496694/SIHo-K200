#pragma once
#ifndef D27_TEST
#include "ops.inc"
#endif
#define LM __local__ __attribute__((aligned(64)))

static __device__ inline __attribute__((always_inline))
void d27_rotate_many(float *data,int pitch,int count,int position) {
    float theta=float(position);
    for(int i=0;i<32;++i){
        int quad=int(theta*.63661977236758f+.5f);
        float r=((theta-quad*1.5703125f)-quad*.00048375129699707031f)-quad*7.549789415861596e-8f;
        float b=r*r;
        float sn=r+r*b*(-.16666666666667f+b*(.00833333333333f+b*(-.0001984126984f+b*.0000027557319224f)));
        float cs=1.f+b*(-.5f+b*(.04166666667f+b*(-.001388888889f+b*(.0000248015873f-b*.0000002755731922f))));
        float sine=(quad&1)?cs:sn,cosine=(quad&1)?-sn:cs;
        if(quad&2){sine=-sine;cosine=-cosine;}
        for(int j=0;j<count;++j){
            float *v=data+j*pitch;
            float x=v[i],y=v[i+32];
            v[i]=x*cosine-y*sine;v[i+32]=x*sine+y*cosine;
        }
        theta*=.6042963902381329f;
    }
}

#if defined(D27_TEST) || defined(OP_ropeb)
extern "C" __global__ void d27_ropeb(float *query,float *kv,const float *key,const float *val,
                                    const float *qw,const float *kw,int pos,int rows) {
    if(rows<2 || rows>8)return;
    // Each worker owns a single position and up to four of its heads. Reuse
    // the 32 rotation angles across those heads without a table in HBM.
    const int tid=D27_TID,row=tid%rows,first=tid/rows;
    const int stride=1+(63-row)/rows;
    LM float data[5*256],w[256];
    if(first>=28){
        // Two rows have 56 Q/K heads. The other eight workers store V.
        const int group=first-28;
        GM2LM(val+row*1024+group*256,data,1024);
        LM2GM(data,kv+(pos+row)*2048+group*512+256,1024);
        return;
    }
    if(first<24)GM2LM(qw,w,1024);
    int count=0;
    for(int h=first;h<28;h+=stride){
        float *v=data+count*256;
        if(h<24){
            GM2LM(query+row*12288+h*512,v,1024);
        }else{
            // With stride >= 8 a key is always the final head.
            GM2LM(key+row*1024+(h-24)*256,v,1024);
            GM2LM(kw,w,1024);
        }
        float s=1.f/D27_SQRT(d27_dot(v,v,256)*(1.f/256)+1.e-6f);
        for(int i=0;i<256;i+=8){
            _x256_svmul_ls(s,v+i,v+i);
            _x256_vvmul_ls(v+i,w+i,v+i);
        }
        ++count;
    }
    d27_rotate_many(data,256,count,pos+row);
    for(int j=0;j<count;++j){
        int h=first+j*stride;
        float *v=data+j*256;
        if(h<24){
            LM2GM(v,query+row*12288+h*512,1024);
        }else{
            int group=h-24;
            if(rows==2){
                LM2GM(v,kv+(pos+row)*2048+group*512,1024);
            }else{
                GM2LM(val+row*1024+group*256,v+256,1024);
                LM2GM(v,kv+(pos+row)*2048+group*512,2048);
            }
        }
    }
}
#endif
#undef LM

// Split attention. Q and gate are interleaved, K and V follow at 6144 and
// 6656. Both K/V heads stay on their own PD for the full context.
#if defined(D27_TEST) || defined(OP_ropeh)
extern "C" __global__ void d27_ropeh(float *qg,float *kv,const float *src,
                                    const float *qw,const float *kw,int pos,int rows) {
    if(rows<1 || rows>8)return;
    const int tid=D27_TID,row=tid%rows,first=tid/rows;
    if(first>=14)return;
    const int stride=1+(63-row)/rows;
    const auto *input=src+row*7168;
    __local__ __attribute__((aligned(64))) float data[2*512],w[256];
    int count=0;
    for(int h=first;h<14;h+=stride){
        float *v=data+count*512;
        if(h<12) {
            GM2LM(input+h*512,v,2048);
            if(!count)GM2LM(qw,w,1024);
        }else {
            GM2LM(input+6144+(h-12)*256,v,1024);
            GM2LM(input+6656+(h-12)*256,v+256,1024);
            GM2LM(kw,w,1024);
        }
        float s=1.f/D27_SQRT(d27_dot(v,v,256)*(1.f/256)+1.e-6f);
        for(int i=0;i<256;i+=8){
            _x256_svmul_ls(s,v+i,v+i);
            _x256_vvmul_ls(v+i,w+i,v+i);
        }
        ++count;
    }
    d27_rotate_many(data,512,count,pos+row);
    for(int j=0;j<count;++j){
        const int h=first+j*stride;
        // Split KV cache: [time / 2, group, time % 2, K/V, channel].
        const int t=pos+row;
        auto *out=h<12?qg+row*6144+h*512:kv+((t/2)*4+(h-12)*2+(t&1))*512;
        LM2GM(data+j*512,out,2048);
    }
}
#endif

#if defined(D27_TEST) || defined(OP_joinh)
extern "C" __global__ void d27_joinh(float *out,const float *left,const float *right,int rows){
    // For complete prompt blocks every PD shard is an integer number
    // of aligned pieces. No transfer crosses a shard or a row.
    if(rows==64 || rows==128){
        __local__ __attribute__((aligned(64))) float block[768];
        for(int i=D27_TID;i<rows*8;i+=64){
            const auto *from=(i%8>=4?right:left)+(i/8)*3072+(i%4)*768;
            GM2LM(from,block,3072);
            LM2GM(block,out+i*768,3072);
        }
        return;
    }
    __local__ __attribute__((aligned(64))) float data[192];
    for(int i=D27_TID;i<rows*32;i+=64){
        const auto *src=(i%32>=16?right:left)+(i/32)*3072+(i%16)*192;
        GM2LM(src,data,768);
        LM2GM(data,out+i*192,768);
    }
}
#endif
