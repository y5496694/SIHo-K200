#pragma once
// Full-block prefill only. For each 16-row state tile, stream all prompt
// positions through local memory and write back only the final state.
#include "delta_tuned.inc"
#define LM __local__ __attribute__((aligned(64)))
#if defined(OP_deltaw) || defined(D27_TEST)
extern "C" __global__ void d27_deltaw(float *out,float *state,const float *qkv,const float *ba,int rows) {
    LM float tile[16][128],entry[144],params[8][96],answer[16];
    for(int job=D27_TID;job<48*8;job+=64) {
        const int h=job/8,off=job*16;
        GM2LM(state+off*128,tile,4096);
        GM2LM(state+off*128+1024,tile[8],4096);
        for(int start=0;start<rows;start+=8) {
            const int count=rows-start<8?rows-start:8;
            GM2LM(ba+start*96,params,count*384);
            for(int r=0;r<count;++r) {
                d27_advance_pair<false>(tile,entry,answer,qkv+(start+r)*16384,h,off,params[r][48+h],params[r][h]);
                LM2GM(answer,out+(start+r)*6144+off,64);
            }
        }
        LM2GM(tile,state+off*128,4096);
        LM2GM(tile[8],state+off*128+1024,4096);
    }
}
#endif
#undef LM
