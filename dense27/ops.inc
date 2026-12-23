// Qwen3.8-27B KL1 kernels. Compile each OP separately.
// No shared-memory transfers, local DMA starts are 64-byte aligned.
#ifndef D27_TEST
#include "xpu/kernel/cluster_header.h"
#include "xpu/kernel/math.h"
#include "xpu/kernel/simd.h"
#include "fp16-device.h"
#define D27_TID (cluster_id()*16+core_id())
#define D27_SQRT(x) sqrt(x)
#endif
#define LM __local__ __attribute__((aligned(64)))
static __device__ inline float d27_exp(float x) {
    if(x<-85.f) return 0.f;
    if(x>85.f) x=85.f;
    int n=int(x*1.44269504089f+(x<0.f?-.5f:.5f));
    float t=(x-n*0.693145751953125f)-n*0.00000142860676533f;
    float p=1.f+t*(1.f+t*(.5f+t*(.16666666667f+t*(.04166666667f+t*(.00833333333f+
              t*(.00138888889f+t*.0001984126984f))))));
    union {float f; unsigned u;} bits;
    bits.u=unsigned(n+127)<<23;
    return p*bits.f;
}
static __device__ inline float d27_sigmoid(float x){return 1.f/(1.f+d27_exp(-x));}
static __device__ inline float d27_softplus(float x) {
    const float a=x<0?-x:x;
    const float e=d27_exp(-a);
    float t=e/(2+e),z=t*t;
    return (x>0?x:0)+2*t*(1+z*(1.f/3+z*(.2f+z*(1.f/7+z*(1.f/9+z*(1.f/11+z/13))))));
}
static __device__ inline float d27_dot(const float *a,const float *b,int n) {
    LM float acc[16],tmp[16];
    _x256_vvmul_ls(a,b,acc);
    _x256_vvmul_ls(a+8,b+8,acc+8);
    for(int i=16;i<n;i+=16) {
        _x256_vvmul_ls(a+i,b+i,tmp);
        _x256_vvmul_ls(a+i+8,b+i+8,tmp+8);
        _x256_vvadd_ls(acc,tmp,acc);
        _x256_vvadd_ls(acc+8,tmp+8,acc+8);
    }
    _x256_vvadd_ls(acc,acc+8,acc);
    return ((acc[0]+acc[4])+(acc[1]+acc[5]))+((acc[2]+acc[6])+(acc[3]+acc[7]));
}

#if defined(D27_TEST) || defined(OP_token)
extern "C" __global__ void d27_token(float *x,const unsigned char *table,int token) {
    int id=D27_TID;
    if(id>=10)return;
    LM unsigned char row[288];
    LM float data[512];
    GM2LM(table+token*2880+id*288,row,288);
    for(int j=0;j<16;++j) {
        float d=kunlun_from_half(row[18*j]|(int(row[18*j+1])<<8));
        for(int i=0;i<16;++i) {
            int q=row[18*j+2+i];
            data[j*32+i]=d*((q&15)-8);
            data[j*32+i+16]=d*((q>>4)-8);
        }
    }
    LM2GM(data,x+id*512,2048);
}
#endif
#if defined(D27_TEST) || defined(OP_rms)
extern "C" __global__ void d27_rms(float *out,const float *x,const float *w) {
    // One worker computes the scale, no intercluster sync required.
    if(D27_TID!=0)return;
    LM float v[256],weight[256];
    float s=0.f;
    for(int i=0;i<5120;i+=256) {
        GM2LM(x+i,v,1024);
        s+=d27_dot(v,v,256);
    }
    float scale=1.f/D27_SQRT(s*(1.f/5120.f)+1.e-6f);
    for(int i=0;i<5120;i+=256) {
        GM2LM(x+i,v,1024);GM2LM(w+i,weight,1024);
        for(int j=0;j<256;j+=8) {
            _x256_svmul_ls(scale,v+j,v+j);
            _x256_vvmul_ls(v+j,weight+j,v+j);
        }
        LM2GM(v,out+i,1024);
    }
}
#endif
#if defined(D27_TEST) || defined(OP_add)
extern "C" __global__ void d27_add(float *x,const float *branch) {
    int offset=D27_TID*80;
    LM float a[80],b[80];
    GM2LM(x+offset,a,320);
    GM2LM(branch+offset,b,320);
    for(int i=0;i<80;i+=8)_x256_vvadd_ls(a+i,b+i,a+i);
    LM2GM(a,x+offset,320);
}
#endif
#if defined(D27_TEST) || defined(OP_ffnadd)
// The default-stream peer copy has completed. Match kunlun_dense_reduce
// with peers=1, followed by d27_add or d27_addb. Keep both FP32 roundings.
extern "C" __global__ void d27_ffnadd(float *x,const float *local,const float *incoming,int rows) {
    if(rows<1 || rows>8)return;
    LM float a[640],b[640],c[640];
    const int width=80*rows,off=D27_TID*width;
    GM2LM(local+off,b,width*4);
    GM2LM(incoming+off,c,width*4);
    GM2LM(x+off,a,width*4);
    for(int i=0;i<width;i+=80){
#ifndef D27_TEST
#pragma clang loop unroll(full)
#endif
        for(int j=0;j<80;j+=8)_x256_vvadd_ls(b+i+j,c+i+j,b+i+j);
#ifndef D27_TEST
#pragma clang loop unroll(full)
#endif
        for(int j=0;j<80;j+=8)_x256_vvadd_ls(a+i+j,b+i+j,a+i+j);
    }
    LM2GM(a,x+off,width*4);
}
#endif
#if defined(D27_TEST) || defined(OP_glu)
extern "C" __global__ void d27_glu(float *gate,const float *up) {
    const int start=D27_TID*272;
    LM float g[272],u[272];
    GM2LM(gate+start,g,1088);GM2LM(up+start,u,1088);
    for(int i=0;i<272;i++)g[i]=g[i]*d27_sigmoid(g[i])*u[i];
    LM2GM(g,gate+start,1088);
}
#endif
#if defined(D27_TEST) || defined(OP_conv)
extern "C" __global__ void d27_conv(float *qkvz,float *state,const float *w) {
    // One work item owns a complete head. Three causal lag planes are kept.
    LM float h0[128],h1[128],h2[128],v[128],t[512],result[128];
    for(int h=D27_TID;h<80;h+=64) {
        int offset=h*128;
        GM2LM(qkvz+offset,v,512);
        GM2LM(w+offset*4,t,2048);
        GM2LM(state+offset,h0,512);
        GM2LM(state+10240+offset,h1,512);
        GM2LM(state+20480+offset,h2,512);
        for(int j=0;j<128;j++) {
            float a=h0[j]*t[4*j]+h1[j]*t[4*j+1]+h2[j]*t[4*j+2]+v[j]*t[4*j+3];
            result[j]=a*d27_sigmoid(a);
        }
        if(h<32) {
            float s=1.f/D27_SQRT(d27_dot(result,result,128)+1.e-6f);
            for(int j=0;j<128;j+=8)_x256_svmul_ls(s,result+j,result+j);
        }
        LM2GM(result,qkvz+offset,512);
        LM2GM(h1,state+offset,512);
        LM2GM(h2,state+10240+offset,512);
        LM2GM(v,state+20480+offset,512);
    }
}
#endif
#if defined(D27_TEST) || defined(OP_decay)
extern "C" __global__ void d27_decay(float *ba,const float *bias,const float *a) {
    const int base=D27_TID*16;
    if(base>=48)return;
    LM float beta[16],alpha[16],bi[16],sw[16];
    GM2LM(ba+base,beta,64);GM2LM(ba+48+base,alpha,64);
    GM2LM(bias+base,bi,64);GM2LM(a+base,sw,64);
    for(int i=0;i<16;i++) {
        beta[i]=d27_sigmoid(beta[i]);
        alpha[i]=d27_exp(d27_softplus(alpha[i]+bi[i])*sw[i]);
    }
    LM2GM(beta,ba+base,64);LM2GM(alpha,ba+48+base,64);
}
#endif
#if defined(D27_TEST) || defined(OP_delta)
extern "C" __global__ void d27_delta(float *out,float *state,const float *qkv,const float *ba) {
    LM float rows[8][128],q[128],k[128],v[8],params[96],tmp[128],answer[8];
    GM2LM(ba,params,384);
    for(int job=D27_TID;job<48*16;job+=64) {
        const int h=job/16,off=job*8;
        GM2LM(qkv+(h%16)*128,q,512);
        GM2LM(qkv+2048+(h%16)*128,k,512);
        GM2LM(qkv+4096+off,v,32);
        GM2LM(state+off*128,rows,4096);
        float decay=params[48+h],beta=params[h];
        for(int i=0;i<8;++i) {
            float *row=rows[i];
            for(int j=0;j<128;j+=8)_x256_svmul_ls(decay,row+j,row+j);
            float correction=(v[i]-d27_dot(row,k,128))*beta;
            for(int j=0;j<128;j+=8) {
                _x256_svmul_ls(correction,k+j,tmp+j);
                _x256_vvadd_ls(row+j,tmp+j,row+j);
            }
            answer[i]=d27_dot(row,q,128)*.08838834764831844f;
        }
        LM2GM(rows,state+off*128,4096);
        LM2GM(answer,out+off,32);
    }
}
#endif
#if defined(D27_TEST) || defined(OP_gate)
extern "C" __global__ void d27_gate(float *out,const float *w,const float *qkvz) {
    int off=D27_TID*128;
    if(off>=6144)return;
    LM float v[128],weight[128],z[128];
    GM2LM(out+off,v,512);GM2LM(w,weight,512);GM2LM(qkvz+10240+off,z,512);
    float scale=1.f/D27_SQRT(d27_dot(v,v,128)*(1.f/128)+1.e-6f);
    for(int i=0;i<128;i++)v[i]=v[i]*scale*weight[i]*(z[i]*d27_sigmoid(z[i]));
    LM2GM(v,out+off,512);
}
#endif
#if defined(D27_TEST) || defined(OP_rope)
extern "C" __global__ void d27_rope(float *query,float *kv,const float *key,const float *val,
                         const float *qw,const float *kw,int pos) {
    int h=D27_TID;
    if(h>=28)return;
    LM float v[512],w[256];
    if(h<24) {GM2LM(query+512*h,v,1024);GM2LM(qw,w,1024);}
    else {GM2LM(key+(h-24)*256,v,1024);GM2LM(kw,w,1024);}
    float s=1.f/D27_SQRT(d27_dot(v,v,256)*(1.f/256)+1.e-6f);
    for(int i=0;i<256;++i)v[i]=v[i]*s*w[i];
    float theta=float(pos);
    for(int i=0;i<32;++i) {
        int quad=int(theta*.63661977236758f+.5f);
        float r=((theta-quad*1.5703125f)-quad*.00048375129699707031f)-quad*7.549789415861596e-8f;
        float b=r*r;
        float sn=r+r*b*(-.16666666666667f+b*(.00833333333333f+b*(-.0001984126984f+b*.0000027557319224f)));
        float cs=1.f+b*(-.5f+b*(.04166666667f+b*(-.001388888889f+b*(.0000248015873f-b*.0000002755731922f))));
        float sine=(quad&1)?cs:sn,cosine=(quad&1)?-sn:cs;
        if(quad&2){sine=-sine;cosine=-cosine;}
        float x=v[i],y=v[i+32];
        v[i]=x*cosine-y*sine;v[i+32]=x*sine+y*cosine;
        theta*=.6042963902381329f;
    }
    if(h<24) {LM2GM(v,query+512*h,1024);}
    else {
        // One contiguous [K,V] pair per KV head, four pairs per token.
        int group=h-24;
        GM2LM(val+group*256,v+256,1024);
        LM2GM(v,kv+pos*2048+group*512,2048);
    }
}
#endif
#if defined(D27_TEST) || defined(OP_attn) || defined(OP_attnb) || defined(OP_attnh) || defined(OP_segments) || defined(OP_collect) || defined(OP_attnh16)
static __device__ inline float d27_exp_negative(float x) {
    if(x<-85.f) return 0.f;
    int n=int(x*1.44269504089f-.5f);
    float t=(x-n*0.693145751953125f)-n*0.00000142860676533f;
    float p=1.f+t*(1.f+t*(.5f+t*(.16666666667f+t*(.04166666667f+t*(.00833333333f+
              t*(.00138888889f+t*.0001984126984f))))));
    union {float f; unsigned u;} bits;
    bits.u=unsigned(n+127)<<23;
    return p*bits.f;
}
// Online softmax. Exactly one scale is exp(0) = 1 for finite scores.
// Keep the other multiply and the FP32 additions in their original order.
// Leave K and V intact so several independent queries can use the same DMA.
static __device__ inline __attribute__((always_inline))
void d27_update(const float *q,const float *k,const float *v,float *sum,
                float &high,float &total) {
    const float score=d27_dot(q,k,256)*.0625f;
    const bool raised=score>high;
    const float factor=d27_exp_negative(raised?high-score:score-high);
    if(raised) {
        total=total*factor+1.f;
        high=score;
#ifndef D27_TEST
#pragma clang loop unroll_count(8)
#endif
        for(int i=0;i!=256;i+=8) {
            _x256_svmul_ls(factor,sum+i,sum+i);
            _x256_vvadd_ls(sum+i,v+i,sum+i);
        }
    } else {
        total=total+factor;
        // Issue independent products before updating the running sum.
        LM float tmp[32];
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
        for(int i=0;i!=256;i+=32) {
            for(int j=0;j<32;j+=8)_x256_svmul_ls(factor,v+i+j,tmp+j);
            for(int j=0;j<32;j+=8)_x256_vvadd_ls(sum+i+j,tmp+j,sum+i+j);
        }
    }
}
#endif
#if defined(D27_TEST) || defined(OP_attn)
extern "C" __global__ void d27_attn(float *out,const float *qg,const float *kv,int pos) {
    int h=D27_TID;
    if(h>=24)return;
    LM float q[512],pair[512],sum[256];
    GM2LM(qg+h*512,q,2048);
    float high=-3.e38f,total=0.f;
    for(int i=0;i<256;i++)sum[i]=0;
    for(int t=0;t<=pos;t++) {
        int off=t*2048+(h/6)*512;
        GM2LM(kv+off,pair,2048);
        d27_update(q,pair,pair+256,sum,high,total);
    }
    float scale=1.f/total;
    for(int i=0;i<256;i++)sum[i]=sum[i]*scale*d27_sigmoid(q[256+i]);
    LM2GM(sum,out+h*256,1024);
}
#endif
#if defined(D27_TEST) || defined(OP_attnb)
// One cluster per KV head, 16 workers for its six query heads. At eight
// rows each worker owns exactly three queries. The three row permutations
// sum to 10 or 11, so cumulative causal lengths differ by at most one.
extern "C" __global__ void d27_attnb(float *out,const float *qg,const float *kv,int pos,int rows) {
    const int tid=D27_TID,group=tid/16,lane=tid%16;
    LM float q[3][512],sum[3][256],pair[512];
    LM float high[3],total[3];
    LM int index[3],end[3];
    for(int base=0;base<rows;base+=8) {
        const int n=rows-base<8?rows-base:8;
        int count=0,last=-1;
        for(int j=0;j<3;++j) {
            int row,head;
            if(n==8) {
                int r=lane&7;
                row=j==0?r:(j==1?(r^4):7-2*(r&3)-(r>>2));
                head=2*j+(lane>>3);
            } else {
                // Pair newer queries with older queries for partial tiles.
                int job=6*n-1-(16*j+((j&1)?15-lane:lane));
                if(job<0)continue;
                row=job/6;
                head=job%6;
            }
            int id=(base+row)*24+group*6+head;
            index[count]=id;
            int stop=pos+base+row;
            end[count]=stop;
            if(stop>last)last=stop;
            GM2LM(qg+id*512,q[count],2048);
            high[count]=-3.e38f;
            total[count]=0.f;
            for(int i=0;i<256;i++)sum[count][i]=0.f;
            ++count;
        }
        for(int t=0;t<=last;++t) {
            int off=t*2048+group*512;
            GM2LM(kv+off,pair,2048);
            for(int j=0;j<count;++j) {
                if(t<=end[j])d27_update(q[j],pair,pair+256,sum[j],high[j],total[j]);
            }
        }
        for(int j=0;j<count;++j) {
            int id=index[j];
            float scale=1.f/total[j];
            for(int i=0;i<256;i++)sum[j][i]=sum[j][i]*scale*d27_sigmoid(q[j][256+i]);
            LM2GM(sum[j],out+id*256,1024);
        }
    }
}
#endif
#if defined(D27_TEST) || defined(OP_pick)
extern "C" __global__ void d27_pick(int *ids,const float *scores,int final) {
    const int tid=D27_TID;
    LM float v[256];
    union Pair {float f[8]; int i[8];};
    LM Pair pair;
    float best=-3.e38f;
    int index=-1;
    if(!final) {
        for(int off=tid*256;off<248320;off+=64*256) {
            GM2LM(scores+off,v,1024);
            for(int i=0;i<256;i++) {
                if(v[i]>best) {best=v[i];index=off+i;}
            }
        }
    } else {
        if(tid)return;
        for(int j=0;j<64;j++) {
            GM2LM(ids+8*j,pair.i,32);
            if(pair.f[0]>best || (pair.f[0]==best && pair.i[1]<index)) {
                best=pair.f[0];index=pair.i[1];
            }
        }
    }
    for(int i=0;i<8;++i)pair.i[i]=0;
    pair.f[0]=best;pair.i[1]=index;
    LM2GM(pair.i,ids+tid*8,32);
}
#endif
#undef LM
#if defined(D27_TEST) || defined(OP_zero)
extern "C" __global__ void d27_zero(float *v,int size) {
    __local__ __attribute__((aligned(64))) float a[256];
    for(int i=0;i<256;++i)a[i]=0;
    for(int i=D27_TID*256;i<size;i+=64*256)LM2GM(a,v+i,1024);
}
#endif

#include "attn_half.inc"
#include "attn_segments.inc"
#include "attn_sixteen.inc"
