#pragma once
#include "rope_batch.inc"
#include "bf16_bits.inc"
// One local MTP layer only. Leave [0,128) in the original FP32 format for
// d27_attn. From 128 onward store one RNE BF16 K,V pair per head, without
// a second pass or an expanded history in HBM. The first 128 rows occupy
// the same space as 256 packed rows, hence the +128 in the packed offset.
//
// pitch=0 uses separate K and V. Only a proposal needs rotated Q (one row).
// Refresh uses either those separate arrays or the trailing K,V of a
// 2048/8192-float row. The verified suffix overwrites exactly its own rows.
#if defined(D27_TEST) || defined(OP_draftbf)
extern "C" __global__ void d27_draftbf(float *kv,float *query,const float *key,const float *val,
                                       const float *qw,const float *kw,int pos,int rows,int pitch,int capacity){
    if(capacity<=14336 || capacity>16384 || rows<1 || rows>128 || pos<0 || pos>capacity-rows ||
       (pitch!=0 && pitch!=2048 && pitch!=8192) || (!pitch && rows>8) ||
       (query && (rows!=1 || pitch)))return;
    const int tid=D27_TID,queries=query?24:0;
    int job=(tid%16)*4+tid/16;
    if(job>=queries+4*rows)return;
    __local__ __attribute__((aligned(64))) float v[512],w[256];
    __local__ __attribute__((aligned(64))) unsigned packed[256];
    const bool q=job<queries;
    GM2LM(q?qw:kw,w,1024);
    for(;job<queries+4*rows;job+=64){
        const int row=q?0:(job-queries)/4,group=job%4,t=pos+row;
        if(q){
            GM2LM(query+job*512,v,1024);
        }else{
            const auto *k=key+(pitch?(row+1)*pitch-2048:row*1024)+group*256;
            GM2LM(k,v,1024);
            GM2LM(pitch?k+1024:val+row*1024+group*256,v+256,1024);
        }
        const float s=1.f/D27_SQRT(d27_dot(v,v,256)*(1.f/256)+1.e-6f);
        for(int i=0;i<256;i+=8){
            _x256_svmul_ls(s,v+i,v+i);
            _x256_vvmul_ls(v+i,w+i,v+i);
        }
        d27_rotate_many(v,256,1,t);
        if(q){
            LM2GM(v,query+job*512,1024);
        }else if(t<128){
            LM2GM(v,kv+t*2048+group*512,2048);
        }else{
#ifndef D27_TEST
#pragma clang loop unroll_count(4)
#endif
            for(int i=0;i<256;++i){
                union {float f;unsigned u;} a,b;
                a.f=v[i*2];b.f=v[i*2+1];
                packed[i]=d27_bfloat_bits(a.u)|(d27_bfloat_bits(b.u)<<16);
            }
            LM2GM(packed,kv+(t+128)*1024+group*256,1024);
        }
    }
}
#endif

// Specialization of d27_segments for a single draft query and four groups.
// Use the same eight chronological segments, partial records and collector.
#if defined(D27_TEST) || defined(OP_segmentsbf)
extern "C" __global__ void d27_segmentsbf(float *parts,const float *qg,const float *kv,
                                         int pos,int capacity){
    if(capacity<=14336 || capacity>16384 || pos<128 || pos>=capacity)return;
    const int tid=D27_TID,group=tid/16,seg=(tid%16)/2,head=group*6+(tid%2)*3;
    const int start=seg*(pos+1)/8,stop=(seg+1)*(pos+1)/8;
    __local__ __attribute__((aligned(64))) float q[3][256],sums[3][272],tiles[2][512];
    __local__ __attribute__((aligned(64))) float maxima[3],denom[3];
    __local__ __attribute__((aligned(64))) unsigned packed[256];
    for(int j=0;j<3;++j){
        GM2LM(qg+(head+j)*512,q[j],1024);
        for(int i=0;i<272;++i)sums[j][i]=0.f;
        maxima[j]=-3.e38f;
        denom[j]=0.f;
    }
    for(int t0=start;t0<stop;t0+=2){
        // A pair may straddle 127/128. Expand each record into its own
        // tile before the FP32 dot product, respecting the segment stop.
        const int count=t0+1==stop?1:2;
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
        for(int j=0;j<count;++j){
            const int t=t0+j;
            if(t<128){
                GM2LM(kv+t*2048+group*512,tiles[j],2048);
            }else{
                GM2LM(kv+(t+128)*1024+group*256,packed,1024);
#ifndef D27_TEST
#pragma clang loop unroll_count(64)
#endif
                for(int i=0;i<256;++i){
                    union {unsigned u;float f;} a,b;
                    a.u=packed[i]<<16;
                    b.u=packed[i]&0xffff0000u;
                    tiles[j][2*i]=a.f;
                    tiles[j][2*i+1]=b.f;
                }
            }
        }
#include "attn_pair_step.inc"
    }
    for(int j=0;j<3;++j){
        sums[j][256]=maxima[j];
        sums[j][257]=denom[j];
        LM2GM(sums[j],parts+((head+j)*8+seg)*272,1088);
    }
}
#endif
