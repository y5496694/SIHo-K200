#pragma once
// GGUF stores four interleaved taps per channel. Each PD takes eight
// consecutive heads from each 16-head block of Q, K, V0, V1 and V2.
static inline void d27_pack_filter_half(float *dst,const float *src,int pd) {
    for(int h=0;h<40;++h) {
        const int full=16*(h/8)+8*pd+h%8;
        for(int c=0;c<128;++c)for(int t=0;t<4;++t)
            dst[(h*4+t)*128+c]=src[(full*128+c)*4+t];
    }
}
