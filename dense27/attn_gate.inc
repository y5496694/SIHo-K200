#pragma once
#if defined(D27_TEST) || defined(OP_collect) || defined(OP_attnh) || defined(OP_attnh16)
// Compute sum * inv_total * sigmoid(gate) in the original FP32 order.
// Evaluate the same polynomial as d27_exp on eight gate channels together.
static __device__ inline __attribute__((always_inline))
void d27_gate256(float *sum,const float *gate,float inv_total,int width=256){
    __local__ __attribute__((aligned(64))) float rem[8],power[8],poly[8],value[8];
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
    for(int i=0;i!=width;i+=8){
#ifndef D27_TEST
#if defined(OP_collect)
#pragma clang loop unroll_count(8)
#else
#pragma clang loop unroll(disable)
#endif
#endif
        for(int j=0;j!=8;++j){
            float x=-gate[i+j];
#ifdef OP_collect
            // Common finite gate inputs are already in [-85,85].
            union {float f;unsigned u;} magnitude;
            magnitude.f=x;
            bool zero=false;
            if((magnitude.u&0x7fffffffu)>0x42aa0000u){
                zero=x<-85.f;
                if(zero)x=0.f;
                if(x>85.f)x=85.f;
            }
#else
            const bool zero=x<-85.f;
            if(zero)x=0.f;
            if(x>85.f)x=85.f;
#endif
            const int n=int(x*1.44269504089f+(x<0.f?-.5f:.5f));
            rem[j]=(x-n*0.693145751953125f)-n*0.00000142860676533f;
            union{float f;unsigned u;} bits;
            bits.u=zero?0u:unsigned(n+127)<<23;
            power[j]=bits.f;
        }
        _x256_svmul_ls(.0001984126984f,rem,poly);
        _x256_svmul_ls(inv_total,sum+i,value);
#define GATE_TERM(c) _x256_svadd_ls(c,poly,poly);_x256_vvmul_ls(rem,poly,poly)
        GATE_TERM(.00138888889f);
        GATE_TERM(.00833333333f);
        GATE_TERM(.04166666667f);
        GATE_TERM(.16666666667f);
        GATE_TERM(.5f);
        GATE_TERM(1.f);
#undef GATE_TERM
        _x256_svadd_ls(1.f,poly,poly);
        _x256_vvmul_ls(poly,power,poly);
        _x256_svadd_ls(1.f,poly,poly);
        for(int j=0;j!=8;++j)sum[i+j]=value[j]*(1.f/poly[j]);
    }
}
#endif
