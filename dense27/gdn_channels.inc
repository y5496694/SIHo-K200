#pragma once
#include "fast.inc"
#define LM __local__ __attribute__((aligned(64)))
#ifdef D27_TEST
#define D27_GM
#else
#define D27_GM _global_ptr_
#endif

#if defined(D27_TEST) || defined(OP_filterh)
// Balance each cluster across 4 normalized heads and 6 value heads.
// Each worker owns an entire 128-channel head, including its three lags.
extern "C" __global__ void d27_filterh(float *left,float *right,float *state,const float *w,int rows,
                                       float *s0,float *s1,float *s2) {
    const int tid=D27_TID,head=(tid%16)*4+tid/16;
    if(head>=40)return;
    const int off=head*128;
    // Q, K, V0 and V1 occupy the first projection. V2 occupies only
    // the first 1024 channels of the second, ahead of Z and beta/alpha.
    D27_GM float *channel=head<32?left+off:right+(off-4096);
    const int stride=head<32?4096:4352;
    LM float h[4][128],t[4][128],result[128],tmp[128];
    GM2LM(w+head*512,t,2048);
    for(int i=0;i<3;++i)GM2LM(state+i*5120+off,h[i],512);
    for(int r=0;r<rows;++r) {
        GM2LM(channel+r*stride,h[(r+3)&3],512);
        for(int i=0;i<128;i+=8)_x256_vvmul_ls(t[0]+i,h[r&3]+i,result+i);
        for(int j=1;j<4;++j) {
            for(int i=0;i<128;i+=8)_x256_vvmul_ls(t[j]+i,h[(r+j)&3]+i,tmp+i);
            for(int i=0;i<128;i+=8)_x256_vvadd_ls(result+i,tmp+i,result+i);
        }
        d27_silu(result,128);
        if(head<16) {
            const float scale=1.f/D27_SQRT(d27_dot(result,result,128)+1.e-6f);
            for(int i=0;i<128;i+=8)_x256_svmul_ls(scale,result+i,result+i);
        }
        LM2GM(result,channel+r*stride,512);
        if(s0 || r+1==rows) {
            D27_GM float *dst=r+1==rows?state:(r==0?s0:r==1?s1:s2);
            for(int j=0;j<3;++j)LM2GM(h[(r+j+1)&3],dst+j*5120+off,512);
        }
    }
}
#endif

#if defined(D27_TEST) || defined(OP_mixgateh)
extern "C" __global__ void d27_mixgateh(float *out,const float *w,const float *right,int rows) {
    const int tid=D27_TID;
    if(tid>=rows*24)return;
    LM float v[128],weight[128],z[128];
    GM2LM(w,weight,512);
    for(int job=tid;job<rows*24;job+=64) {
        const int off=job*128;
        GM2LM(out+off,v,512);
        GM2LM(right+(job/24)*4352+1024+(job%24)*128,z,512);
        const float scale=1.f/D27_SQRT(d27_dot(v,v,128)*(1.f/128)+1.e-6f);
        d27_silu(z,128);
        for(int j=0;j<128;j+=8) {
            _x256_svmul_ls(scale,v+j,v+j);
            _x256_vvmul_ls(v+j,weight+j,v+j);
            _x256_vvmul_ls(v+j,z+j,v+j);
        }
        LM2GM(v,out+off,512);
    }
}
#endif

#if defined(D27_TEST) || defined(OP_gdnjoin)
// Interleave eight heads from each PD for each of the three V groups.
extern "C" __global__ void d27_gdnjoin(float *out,const float *left,const float *right,int rows) {
    // For complete prompt blocks every PD shard is an integer number
    // of aligned pieces. No transfer crosses a shard or a row.
    if(rows==64 || rows==128){
        __local__ __attribute__((aligned(64))) float block[1024];
        for(int i=D27_TID;i<rows*6;i+=64){
            const auto *from=(i%2>=1?right:left)+(i/2)*1024+(i%1)*1024;
            GM2LM(from,block,4096);
            LM2GM(block,out+i*1024,4096);
        }
        return;
    }
    LM float data[256];
    for(int i=D27_TID;i<rows*24;i+=64) {
        const auto *src=(i&4?right:left)+(i/8)*1024+(i%4)*256;
        GM2LM(src,data,1024);
        LM2GM(data,out+i*256,1024);
    }
}
#endif
#undef D27_GM
#undef LM
