#pragma once
// Transpose once on upload. Store the four causal taps together for each
// worker in the order consumed by the vector convolution.
static inline void d27_pack_filters(float *dst,const float *src){
    for(int id=0;id<64;id++)for(int c=0;c<160;c++){
        int channel=id<32?(c<128?id*128+c:4096+id*32+c-128):id*160+c;
        for(int t=0;t<4;t++)dst[id*640+t*160+c]=src[channel*4+t];
    }
}
