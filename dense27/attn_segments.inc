#pragma once
#include "attn_gate.inc"
// Each contiguous record contains a 256-way numerator vector, the maximum
// score and the denominator of an online softmax. Pad to 272 floats so
// every global and local transfer starts on a 64-byte boundary.
#if defined(D27_TEST) || defined(OP_segments) || defined(OP_collect)
static __device__ inline int d27_segment_count(int rows,int groups) {
    if(rows<1 || rows>8 || (groups!=2 && !(groups==4 && rows==1)))return 0;
    return (groups==2?32:16)/(2*rows);
}
#endif

#if defined(D27_TEST) || defined(OP_segments)
extern "C" __global__ void d27_segments(float *parts,const float *qg,const float *kv,
                                       int pos,int rows,int groups) {
    const int segments=d27_segment_count(rows,groups);
    if(!segments)return;
    const int lanes=groups==2?32:16,tid=D27_TID,group=tid/lanes,lane=tid%lanes;
    const int seg=lane/(2*rows),job=lane%(2*rows);
    if(seg>=segments)return;
    // Three contiguous heads of one row share each K/V read. This also
    // gives all three queries the same causal boundary.
    const int row=job/2,head=(row*groups+group)*6+(job%2)*3;
    const int start=seg*(pos+rows)/segments,end=(seg+1)*(pos+rows)/segments;
    const int stop=end<pos+row+1?end:pos+row+1;
    __local__ __attribute__((aligned(64))) float q[3][256],sums[3][272],tiles[2][512];
    __local__ __attribute__((aligned(64))) float maxima[3],denom[3];
    for(int j=0;j!=3;++j) {
        GM2LM(qg+(head+j)*512,q[j],1024);
        for(int i=0;i!=272;++i)sums[j][i]=0.f;
        maxima[j]=-3.e38f;
        denom[j]=0.f;
    }
    int cursor=start;
    while(cursor<stop){
        const int t0=cursor;
        // Four-group draft KV retains its original layout. For split KV never
        // read the neighbor across the segment start or the query cutoff.
        const int count=(t0+1==stop || (groups==2 && (t0&1)))?1:2;
        cursor+=count;
        if(groups==2){
            if(count==2)GM2LM(kv+(t0+group)*1024,tiles[0],4096);
            else GM2LM(kv+((t0/2)*4+2*group+(t0&1))*512,tiles[0],2048);
        }else{
            GM2LM(kv+(t0*4+group)*512,tiles[0],2048);
            if(count==2)GM2LM(kv+((t0+1)*4+group)*512,tiles[1],2048);
        }
#include "attn_pair_step.inc"
    }
    for(int j=0;j!=3;++j){
        sums[j][256]=maxima[j];
        sums[j][257]=denom[j];
        LM2GM(sums[j],parts+((head+j)*segments+seg)*272,1088);
    }
}
#endif

#if defined(D27_TEST) || defined(OP_collect)
extern "C" __global__ void d27_collect(float *out,const float *parts,const float *qg,
                                      int rows,int groups) {
    const int count=d27_segment_count(rows,groups);
    if(!count)return;
    __local__ __attribute__((aligned(64))) float sum[272],block[3][272],gate[256];
    // Keep full, aligned partial-record reads. When fewer than 32 heads
    // are active, workers split the channel axis and write disjoint slices.
    const int heads=rows*groups*6,tid=D27_TID;
    const int shift=heads==12?2:(heads==24?1:0);
    const int width=256>>shift,start=(tid&((1<<shift)-1))*width;
    for(int h=tid>>shift;h<heads;h+=(64>>shift)) {
        const auto *base=parts+h*count*272;
        GM2LM(base,sum,1088);
        float high=sum[256],total=sum[257];
        // The 1088-byte records are contiguous within one head.
        // Read at most three, never including a record from another head.
        for(int seg=1;seg<count;seg+=3){
            const int n=count-seg>=3?3:count-seg;
            if(n==3)GM2LM(base+seg*272,block[0],3264);
            else if(n==2)GM2LM(base+seg*272,block[0],2176);
            else GM2LM(base+seg*272,block[0],1088);
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
            for(int j=0;j!=n;++j){
                float *part=block[j];
                const bool raised=part[256]>high;
                const float factor=d27_exp_negative(raised?high-part[256]:part[256]-high);
                if(raised){
                    high=part[256];
                    total=total*factor+part[257];
                }else total+=part[257]*factor;
                float *lower=raised?sum:part;
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
                for(int i=start;i!=start+width;i+=32){
                    for(int k=0;k!=32;k+=8)_x256_svmul_ls(factor,lower+i+k,lower+i+k);
                    for(int k=0;k!=32;k+=8)_x256_vvadd_ls(sum+i+k,part+i+k,sum+i+k);
                }
            }
        }
        const auto *g=qg+h*512+256+start;
        if(width==64)GM2LM(g,gate,256);
        else if(width==128)GM2LM(g,gate,512);
        else GM2LM(g,gate,1024);
        const float scale=1.f/total;
        d27_gate256(sum+start,gate,scale,width);
        auto *dst=out+h*256+start;
        if(width==64)LM2GM(sum+start,dst,256);
        else if(width==128)LM2GM(sum+start,dst,512);
        else LM2GM(sum,dst,1024);
    }
}
#endif
