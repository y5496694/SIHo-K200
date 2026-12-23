#pragma once
#ifndef D27_TEST
#include "ops.inc"
#endif
// The 4352-column query shard carries the complete beta/alpha projection.
// Normalize its trailing 96 columns directly, without unpacking the QKVZ.
#if defined(D27_TEST) || defined(OP_decayh)
#define LM __local__ __attribute__((aligned(64)))
extern "C" __global__ void d27_decayh(float *ba,const float *src,const float *bias,const float *a,int rows) {
    LM float beta[8],alpha[8],bi[8],sw[8];
    for(int job=D27_TID;job<rows*6;job+=64) {
        const int base=(job%6)*8,off=(job/6)*96+base;
        const int input=(job/6)*4352+4096+base;
        GM2LM(src+input,beta,32);GM2LM(src+input+48,alpha,32);
        GM2LM(bias+base,bi,32);GM2LM(a+base,sw,32);
        for(int i=0;i<8;++i) {
            beta[i]=d27_sigmoid(beta[i]);
            alpha[i]=d27_exp(d27_softplus(alpha[i]+bi[i])*sw[i]);
        }
        LM2GM(beta,ba+off,32);LM2GM(alpha,ba+off+48,32);
    }
}
#undef LM
#endif
