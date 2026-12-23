// KL1 prefill. Inputs are row-major with 2..16 consecutive tokens.
#ifndef D27_TEST
#include "ops.inc"
#endif
#define LM __local__ __attribute__((aligned(64)))
#include "delta_fast.inc"

#if defined(D27_TEST) || defined(OP_rmsb)
extern "C" __global__ void d27_rmsb(float *out,const float *x,const float *w,int rows) {
    // One worker per reduction, rotate the rows across clusters.
    int tid=D27_TID,r=(tid%16)*4+tid/16;
    if(r>=rows)return;
    int off=r*5120;
    LM float v[256],weight[256];
    float s=0.f;
    for(int i=0;i<5120;i+=256) {
        GM2LM(x+off+i,v,1024);
        s+=d27_dot(v,v,256);
    }
    float scale=1.f/D27_SQRT(s*(1.f/5120.f)+1.e-6f);
    for(int i=0;i<5120;i+=256) {
        GM2LM(x+off+i,v,1024);
        GM2LM(w+i,weight,1024);
        for(int j=0;j<256;j+=8) {
            _x256_svmul_ls(scale,v+j,v+j);
            _x256_vvmul_ls(v+j,weight+j,v+j);
        }
        LM2GM(v,out+off+i,1024);
    }
}
#endif
#if defined(D27_TEST) || defined(OP_addb)
extern "C" __global__ void d27_addb(float *x,const float *branch,int rows) {
    LM float a[640],b[640];
    for(int r=0;r<rows;r+=8) {
        int width=(rows-r>8?8:rows-r)*80;
        int off=r*5120+D27_TID*width;
        GM2LM(x+off,a,width*4);
        GM2LM(branch+off,b,width*4);
        for(int i=0;i<width;i+=8)_x256_vvadd_ls(a+i,b+i,a+i);
        LM2GM(a,x+off,width*4);
    }
}
#endif
#if defined(D27_TEST) || defined(OP_convb)
extern "C" __global__ void d27_convb(float *qkvz,float *state,const float *w,int rows) {
    // Rotate four aligned slots rather than moving history on every step.
    LM float hist[4][128],t[512],result[128];
    for(int job=D27_TID;job<80;job+=64) {
        // Workers with two jobs both own heads without normalization.
        int h=job<16?job+32:(job<48?job-16:job);
        int off=h*128;
        GM2LM(w+off*4,t,2048);
        for(int i=0;i<3;++i)GM2LM(state+i*10240+off,hist[i],512);
        for(int r=0;r<rows;++r) {
            int base=r*16384+off;
            float *h0=hist[r&3],*h1=hist[(r+1)&3],*h2=hist[(r+2)&3],*v=hist[(r+3)&3];
            GM2LM(qkvz+base,v,512);
            for(int j=0;j<128;++j) {
                float a=h0[j]*t[4*j]+h1[j]*t[4*j+1]+h2[j]*t[4*j+2]+v[j]*t[4*j+3];
                result[j]=a*d27_sigmoid(a);
            }
            if(h<32) {
                float s=1.f/D27_SQRT(d27_dot(result,result,128)+1.e-6f);
                for(int j=0;j<128;j+=8)_x256_svmul_ls(s,result+j,result+j);
            }
            LM2GM(result,qkvz+base,512);
        }
        for(int i=0;i<3;++i)LM2GM(hist[(rows+i)&3],state+i*10240+off,512);
    }
}
#endif
#if defined(D27_TEST) || defined(OP_decayb)
extern "C" __global__ void d27_decayb(float *ba,const float *bias,const float *a,int rows) {
    LM float beta[8],alpha[8],bi[8],sw[8];
    for(int job=D27_TID;job<rows*6;job+=64) {
        int base=(job%6)*8,off=(job/6)*96+base;
        GM2LM(ba+off,beta,32);GM2LM(ba+48+off,alpha,32);
        GM2LM(bias+base,bi,32);GM2LM(a+base,sw,32);
        for(int i=0;i<8;i++) {
            beta[i]=d27_sigmoid(beta[i]);
            alpha[i]=d27_exp(d27_softplus(alpha[i]+bi[i])*sw[i]);
        }
        LM2GM(beta,ba+off,32);LM2GM(alpha,ba+48+off,32);
    }
}
#endif
#if defined(D27_TEST) || defined(OP_deltab)
extern "C" __global__ void d27_deltab(float *out,float *state,const float *qkv,const float *ba,int rows) {
    // Keep one 4 KiB state tile in LM throughout the entire prompt block.
    LM float tile[8][128],k[144],params[16][96],answer[8];
    GM2LM(ba,params,(rows>8?8:rows)*384);
    if(rows>8)GM2LM(ba+768,params[8],(rows-8)*384);
    for(int job=D27_TID;job<48*16;job+=64) {
        int h=job/16,off=job*8;
        GM2LM(state+off*128,tile,4096);
        for(int r=0;r<rows;++r) {
            d27_advance(tile,k,answer,qkv,r,h,off,params[r][48+h],params[r][h]);
            LM2GM(answer,out+r*6144+off,32);
        }
        LM2GM(tile,state+off*128,4096);
    }
}
#endif
#if defined(D27_TEST) || defined(OP_gateb)
extern "C" __global__ void d27_gateb(float *out,const float *w,const float *qkvz,int rows) {
    LM float v[128],weight[128],z[128];
    GM2LM(w,weight,512);
    for(int job=D27_TID;job<rows*48;job+=64) {
        int off=job*128;
        GM2LM(out+off,v,512);
        GM2LM(qkvz+(job/48)*16384+10240+(job%48)*128,z,512);
        float scale=1.f/D27_SQRT(d27_dot(v,v,128)*(1.f/128)+1.e-6f);
        for(int i=0;i<128;i++)v[i]=v[i]*scale*weight[i]*(z[i]*d27_sigmoid(z[i]));
        LM2GM(v,out+off,512);
    }
}
#endif
#if defined(D27_TEST) || defined(OP_convv)
// A verifier block contains the committed input and one to three drafts.
// Write each successor state once, in the same plane order as d27_conv.
// Snapshot pointers beyond the number of drafts are unused and may be null.
extern "C" __global__ void d27_convv(float *qkvz,float *state,const float *w,int rows,
                                      float *s0,float *s1,float *s2) {
    if(rows<2 || rows>4)return;
    LM float hist[4][128],t[512],result[128];
    for(int job=D27_TID;job<80;job+=64) {
        int h=job<16?job+32:(job<48?job-16:job);
        int off=h*128;
        GM2LM(w+off*4,t,2048);
        for(int i=0;i<3;++i)GM2LM(state+i*10240+off,hist[i],512);
        for(int r=0;r<rows;++r) {
            int base=r*16384+off;
            float *h0=hist[r],*h1=hist[(r+1)&3],*h2=hist[(r+2)&3],*v=hist[(r+3)&3];
            GM2LM(qkvz+base,v,512);
            for(int j=0;j<128;++j) {
                float a=h0[j]*t[4*j]+h1[j]*t[4*j+1]+h2[j]*t[4*j+2]+v[j]*t[4*j+3];
                result[j]=a*d27_sigmoid(a);
            }
            if(h<32) {
                float s=1.f/D27_SQRT(d27_dot(result,result,128)+1.e-6f);
                for(int j=0;j<128;j+=8)_x256_svmul_ls(s,result+j,result+j);
            }
            LM2GM(result,qkvz+base,512);
            for(int i=0;i<3;++i)
                LM2GM(hist[(r+1+i)&3],(r+1==rows?state:(r==0?s0:r==1?s1:s2))+i*10240+off,512);
        }
    }
}
#endif
#if defined(D27_TEST) || defined(OP_deltav)
extern "C" __global__ void d27_deltav(float *out,float *state,const float *qkv,const float *ba,
                                       int rows,float *s0,float *s1,float *s2) {
    if(rows<2 || rows>4)return;
    LM float tile[8][128],q[128],k[128],v[8],params[4][96],tmp[128],answer[8];
    GM2LM(ba,params,rows*384);
    for(int job=D27_TID;job<48*16;job+=64) {
        int h=job/16,off=job*8;
        GM2LM(state+off*128,tile,4096);
        for(int r=0;r<rows;++r) {
            int base=r*16384+(h%16)*128;
            GM2LM(qkv+base,q,512);
            GM2LM(qkv+base+2048,k,512);
            GM2LM(qkv+r*16384+4096+off,v,32);
            float decay=params[r][48+h],beta=params[r][h];
            for(int i=0;i<8;++i) {
                float *row=tile[i];
                for(int j=0;j<128;j+=8)_x256_svmul_ls(decay,row+j,row+j);
                float correction=(v[i]-d27_dot(row,k,128))*beta;
                for(int j=0;j<128;j+=8) {
                    _x256_svmul_ls(correction,k+j,tmp+j);
                    _x256_vvadd_ls(row+j,tmp+j,row+j);
                }
                answer[i]=d27_dot(row,q,128)*.08838834764831844f;
            }
            LM2GM(answer,out+r*6144+off,32);
            LM2GM(tile,(r+1==rows?state:(r==0?s0:r==1?s1:s2))+off*128,4096);
        }
    }
}
#endif
#undef LM
