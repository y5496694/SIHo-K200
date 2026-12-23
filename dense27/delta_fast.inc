#pragma once
// Shared FP32 update for batched prefill and speculative verification.
#if defined(D27_TEST) || defined(OP_deltab) || defined(OP_defer)

// Independent rows share X while retaining the two original 8-lane sums
// and d27_dot horizontal reduction order within every output.
static __device__ inline __attribute__((always_inline))
void d27_project_tile(const float tile[8][128],const float *x,float *values) {
    LM float acc[2][16],tmp[2][16];
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
    for(int i=0;i!=8;i+=2) {
        for(int a=0;a<2;++a) {
            _x256_vvmul_ls(tile[i+a],x,acc[a]);
            _x256_vvmul_ls(tile[i+a]+8,x+8,acc[a]+8);
        }
        for(int j=16;j!=128;j+=16) {
            for(int a=0;a<2;++a) {
                _x256_vvmul_ls(tile[i+a]+j,x+j,tmp[a]);
                _x256_vvmul_ls(tile[i+a]+j+8,x+j+8,tmp[a]+8);
            }
            for(int a=0;a<2;++a) {
                _x256_vvadd_ls(acc[a],tmp[a],acc[a]);
                _x256_vvadd_ls(acc[a]+8,tmp[a]+8,acc[a]+8);
            }
        }
        for(int a=0;a<2;++a) {
            float *z=acc[a];
            _x256_vvadd_ls(z,z+8,z);
            values[i+a]=((z[0]+z[4])+(z[1]+z[5]))+((z[2]+z[6])+(z[3]+z[7]));
        }
    }
}

// Finish each phase before fetching the next input. k[128:136] holds
// the exact correction portion of the journal for d27_defer.
template<class QKV>
static __device__ inline __attribute__((always_inline))
void d27_advance(float tile[8][128],float *k,float *answer,QKV qkv,int r,int h,int off,
                 float decay,float beta) {
    LM float q[128],v[8],tmp[32];
    int base=r*16384+(h%16)*128;
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
    for(int i=0;i!=8;++i) {
        for(int j=0;j!=128;j+=8)_x256_svmul_ls(decay,tile[i]+j,tile[i]+j);
    }
    GM2LM(qkv+base+2048,k,512);
    d27_project_tile(tile,k,answer);
    GM2LM(qkv+r*16384+4096+off,v,32);
    for(int i=0;i<8;++i)k[128+i]=(v[i]-answer[i])*beta;
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
    for(int i=0;i!=8;++i) {
        float *row=tile[i];
        float correction=k[128+i];
        for(int j=0;j!=128;j+=32) {
            for(int a=0;a<32;a+=8)_x256_svmul_ls(correction,k+j+a,tmp+a);
            for(int a=0;a<32;a+=8)_x256_vvadd_ls(row+j+a,tmp+a,row+j+a);
        }
    }
    GM2LM(qkv+base,q,512);
    d27_project_tile(tile,q,answer);
    _x256_svmul_ls(.08838834764831844f,answer,answer);
}
#endif
