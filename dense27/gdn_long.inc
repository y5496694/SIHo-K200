#pragma once
// An input key is shared by 24 tiles across three value heads. Keep one
// copy per key and correction vectors per tile. A separate destination
// prevents a worker from replacing keys still in use by another worker.
#include "gdn_packets.inc"
#define LM __local__ __attribute__((aligned(64)))

#if defined(D27_TEST) || defined(OP_verifyh) || defined(OP_replayh)
template<class Source>
static __device__ inline __attribute__((always_inline))
void d27_replay_rows(float tile[16][128],float *entry,Source source,int pending,int job) {
    const int key=(job/8%8)*128;
    for(int r=0;r<pending;++r) {
        const auto *slot=source+7168*r;
        GM2LM(slot+key,entry,512);
        GM2LM(slot+1024+32*job,entry+128,128);
        d27_reapply_pair(tile,entry);
    }
}
#endif

#if defined(D27_TEST) || defined(OP_verifyh)
extern "C" __global__ void d27_verifyh(float *out,float *state,const float *left,const float *right,
                       const float *ba,int rows,const float *past,float *next,int pending,int pd) {
    if(rows<2 || rows>8 || pending<0 || pending>7 || pd<0 || pd>1)return;
    LM float tile[16][128],entry[272],answer[16],keys[4][160];
    // The first four pending keys fit in LM. All three value groups
    // read these same immutable keys. Their corrections are independent.
    const int head=D27_TID>>3;
    const int cached=pending<4?pending:4;
    for(int i=0;i<cached;++i)GM2LM(past+7168*i+head*128,keys[i],512);
    for(int job=D27_TID;job<192;job+=64) {
        const int h=job/8,off=job*16;
        const auto *values=off<2048?left+(2048+off):right+(off-2048);
        const int pitch=off<2048?4096:4352;
        GM2LM(state+off*128,tile,4096);
        GM2LM(state+off*128+1024,tile[8],4096);
        for(int i=0;i<pending;++i){
            const auto *slot=past+i*7168;
            float *item=i<4?keys[i]:entry;
            if(i>=4)GM2LM(slot+head*128,item,512);
            GM2LM(slot+1024+job*32,item+128,128);
            d27_reapply_pair(tile,item);
        }
        for(int r=0;r<rows;++r) {
            GM2LM(ba+(r*8+h%8)*272,entry,1088);
            ft_step<2,true>(tile,entry,answer,values+r*pitch,job/64);
            LM2GM(answer,out+r*3072+off,64);
            if(!r){
                LM2GM(tile,state+off*128,4096);
                LM2GM(tile[8],state+off*128+1024,4096);
            }else{
                auto *slot=next+(r-1)*7168;
                if(job<64 && !(job%8))LM2GM(entry,slot+h*128,512);
                LM2GM(entry+128,slot+1024+32*job,128);
            }
        }
    }
}
#endif

#if defined(D27_TEST) || defined(OP_replayh)
// The three tiles assigned to one worker share the same key at each accepted step.
extern "C" __global__ void d27_replayh(float *state,const float *past,int pending) {
    if(pending<1 || pending>7)return;
    LM float tile[16][128],entry[7][160];
    const int tid=D27_TID,head=tid>>3;
    for(int i=0;i<pending;++i)GM2LM(past+i*7168+head*128,entry[i],512);
    for(int job=tid;job<192;job+=64){
        GM2LM(state+job*2048,tile,4096);
        GM2LM(state+job*2048+1024,tile[8],4096);
        for(int i=0;i<pending;++i) {
            GM2LM(past+i*7168+1024+32*job,entry[i]+128,128);
            d27_reapply_pair(tile,entry[i]);
        }
        LM2GM(tile,state+job*2048,4096);
        LM2GM(tile[8],state+job*2048+1024,4096);
    }
}
#endif
#undef LM
