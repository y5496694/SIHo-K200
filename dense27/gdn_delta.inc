#pragma once
// Each PD holds eight query/key heads and the matching eight value heads
// in each of three groups. Q, K, V0, V1 occupy the left 4096 columns.
// V2 occupies the first 1024 right columns. Beta/decay use global heads.
#include "delta_tuned.inc"
#define LM __local__ __attribute__((aligned(64)))

#if defined(D27_TEST) || defined(OP_deltah) || defined(OP_deferh)
static __device__ inline int d27_ba_head(int local,int pd) {
    return (local/8)*16+pd*8+local%8;
}
#endif

#if defined(D27_TEST) || defined(OP_deltah)
extern "C" __global__ void d27_deltah(float *out,float *state,const float *left,const float *right,
                                      const float *ba,int rows,int pd) {
    if(rows<1 || rows>128 || pd<0 || pd>1)return;
    LM float tile[16][128],entry[144],params[8][96],answer[16];
    for(int job=D27_TID;job<24*8;job+=64) {
        const int h=job/8,off=job*16,global=d27_ba_head(h,pd);
        const auto *values=off<2048?left+(2048+off):right+(off-2048);
        const int pitch=off<2048?4096:4352;
        GM2LM(state+off*128,tile,4096);
        GM2LM(state+off*128+1024,tile[8],4096);
        for(int start=0;start<rows;start+=8) {
            const int count=rows-start<8?rows-start:8;
            GM2LM(ba+start*96,params,count*384);
            for(int r=0;r<count;++r) {
                d27_advance_pair<false,8>(tile,entry,answer,left+(start+r)*4096,h,off,
                                          params[r][48+global],params[r][global],values+(start+r)*pitch);
                LM2GM(answer,out+(start+r)*3072+off,64);
            }
        }
        LM2GM(tile,state+off*128,4096);
        LM2GM(tile[8],state+off*128+1024,4096);
    }
}
#endif

#if defined(D27_TEST) || defined(OP_deferh)
extern "C" __global__ void d27_deferh(float *out,float *state,const float *left,const float *right,
                                      const float *ba,int rows,float *journal,int pending,int pd) {
    if(rows<2 || rows>4 || pending<0 || pending>3 || pd<0 || pd>1)return;
    LM float tile[16][128],entry[3][160],params[4][96],answer[16];
    GM2LM(ba,params,rows*384);
    for(int job=D27_TID;job<24*8;job+=64) {
        const int h=job/8,off=job*16,global=d27_ba_head(h,pd);
        const auto *values=off<2048?left+(2048+off):right+(off-2048);
        const int pitch=off<2048?4096:4352;
        GM2LM(state+off*128,tile,4096);
        GM2LM(state+off*128+1024,tile[8],4096);
        if(pending) {
            GM2LM(journal+job*480,entry,pending*640);
            for(int r=0;r<pending;++r)d27_reapply_pair(tile,entry[r]);
        }
        for(int r=0;r<rows;++r) {
            float *record=entry[r?r-1:0];
            d27_advance_pair<true,8>(tile,record,answer,left+r*4096,h,off,
                                     params[r][48+global],params[r][global],values+r*pitch);
            LM2GM(answer,out+r*3072+off,64);
            if(!r) {
                LM2GM(tile,state+off*128,4096);
                LM2GM(tile[8],state+off*128+1024,4096);
            } else {
                record[144]=params[r][48+global];
                for(int i=145;i<160;++i)record[i]=0.f;
            }
        }
        LM2GM(entry,journal+job*480,(rows-1)*640);
    }
}
#endif

#if defined(D27_TEST) || defined(OP_commith)
extern "C" __global__ void d27_commith(float *state,const float *journal,int pending) {
    if(pending<1 || pending>3)return;
    LM float tile[16][128],entry[3][160];
    for(int job=D27_TID;job<24*8;job+=64) {
        GM2LM(state+job*2048,tile,4096);
        GM2LM(state+job*2048+1024,tile[8],4096);
        GM2LM(journal+job*480,entry,pending*640);
        for(int r=0;r<pending;++r)d27_reapply_pair(tile,entry[r]);
        LM2GM(tile,state+job*2048,4096);
        LM2GM(tile[8],state+job*2048+1024,4096);
    }
}
#endif
#undef LM
