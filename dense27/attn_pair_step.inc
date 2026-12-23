// Textually included in both chronological attention loops. No include guard.
// Inputs: q[3][256], tiles[2][512] (only the first count keys are valid).
// Updates sums[j][0:256], maxima[j] and denom[j] for j=0..2.
// The ordinary two-key path continues the caller's time loop.
        int raised=0;
        __local__ __attribute__((aligned(64))) float factor[8];
        __local__ __attribute__((aligned(64))) float rem[8],scale[8];
        rem[6]=rem[7]=scale[6]=scale[7]=0.f;
        // Reuse each query address for the two keys. For a one-key
        // tail the second pointer stays on the first valid (loaded) key.
        const float *second=tiles[count-1];
        __local__ __attribute__((aligned(64))) float both[2][3][16],prod[2][3][8];
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
        for(int d=0;d!=16;d+=8){
            for(int j=0;j!=3;++j){
                _x256_vvmul_ls(q[j]+d,tiles[0]+d,both[0][j]+d);
                _x256_vvmul_ls(q[j]+d,second+d,both[1][j]+d);
            }
#ifndef D27_TEST
#pragma clang loop unroll_count(5)
#endif
            for(int i=16;i!=256;i+=16){
                for(int j=0;j!=3;++j){
                    _x256_vvmul_ls(q[j]+d+i,tiles[0]+d+i,prod[0][j]);
                    _x256_vvmul_ls(q[j]+d+i,second+d+i,prod[1][j]);
                }
                for(int j=0;j!=3;++j){
                    _x256_vvadd_ls(both[0][j]+d,prod[0][j],both[0][j]+d);
                    _x256_vvadd_ls(both[1][j]+d,prod[1][j],both[1][j]+d);
                }
            }
        }
#ifdef D27_SIXTEEN_BATCH
        __local__ __attribute__((aligned(64))) float scores[2][3];
        __local__ __attribute__((aligned(64))) float sums6[8];
        unsigned exceptional=0;
#ifndef D27_TEST
#pragma clang loop unroll(full)
#endif
        for(int j=0;j!=3;++j)for(int k=0;k!=2;++k){
            float *z=both[k][j];
            _x256_vvadd_ls(z,z+8,z);
        }
#ifndef D27_TEST
#pragma clang loop unroll(full)
#endif
        for(int j=0;j!=3;++j){
            for(int k=0;k!=2;++k){
                float *z=both[k][j];
                sums6[3*k+j]=((z[0]+z[4])+(z[1]+z[5]))+((z[2]+z[6])+(z[3]+z[7]));
            }
        }
        sums6[6]=sums6[7]=0.f;
        _x256_svmul_ls(.0625f,sums6,sums6);
#ifndef D27_TEST
#pragma clang loop unroll(full)
#endif
        for(int j=0;j!=3;++j){
            for(int k=0;k!=2;++k){
                const float score=sums6[3*k+j];
                scores[k][j]=score;
                union{float f;unsigned u;} delta;
                delta.f=score-maxima[j];
                rem[k*3+j]=delta.f;
                // Fast path only for -85 <= delta <= -0. Positive zero
                // falls back, preserving exact comparisons and tie behavior.
                exceptional|=(delta.u^0x80000000u)>0x42aa0000u;
            }
        }
#else
        __local__ __attribute__((aligned(64))) float scores[2][3];
        unsigned exceptional=0;
#ifndef D27_TEST
#pragma clang loop unroll(full)
#endif
        for(int j=0;j!=3;++j){
            for(int k=0;k!=2;++k){
                float *z=both[k][j];
                _x256_vvadd_ls(z,z+8,z);
                const float score=(((z[0]+z[4])+(z[1]+z[5]))+((z[2]+z[6])+(z[3]+z[7])))*.0625f;
                scores[k][j]=score;
                union{float f;unsigned u;} delta;
                delta.f=score-maxima[j];
                rem[k*3+j]=delta.f;
                // Fast path only for -85 <= delta <= -0. Positive zero
                // falls back, preserving exact comparisons and tie behavior.
                exceptional|=(delta.u^0x80000000u)>0x42aa0000u;
            }
        }
#endif  // D27_SIXTEEN_BATCH, scores
        if(exceptional){
#ifndef D27_TEST
#pragma clang loop unroll(full)
#endif
            for(int j=0;j!=3;++j){
                float high=maxima[j];
                for(int k=0;k!=2;++k){
                    const float score=scores[k][j];
                    const int h=k*3+j;
                    const bool up=score>high;
                    union{float f;unsigned u;} delta;
                    delta.f=score-high;
                    delta.u|=0x80000000u;
                    raised|=int(up)<<h;
                    if(up)high=score;
                    rem[h]=delta.f<-85.f?-88.f:delta.f;
                }
                maxima[j]=high;
            }
        }
        // Vectorize range reduction. Mask the large negative values before
        // integer conversion; the polynomial uses the original FP32 order.
        __local__ __attribute__((aligned(64))) float quotient[8],exponent[8];
        _x256_svmul_ls(1.44269504089f,rem,quotient);
        _x256_svadd_ls(-.5f,quotient,quotient);
#ifndef D27_TEST
#pragma clang loop unroll(full)
#endif
        for(int i=0;i!=6;++i){
            const int n=int(quotient[i]);
            exponent[i]=float(n);
            union{float f;unsigned u;} bits;
            bits.u=unsigned(n+127)<<23;
            scale[i]=bits.f;
        }
        exponent[6]=exponent[7]=0.f;
        _x256_svmul_ls(-0.693145751953125f,exponent,factor);
        _x256_svmul_ls(-0.00000142860676533f,exponent,quotient);
        _x256_vvadd_ls(rem,factor,rem);
        _x256_vvadd_ls(rem,quotient,rem);
        _x256_svmul_ls(.0001984126984f,rem,factor);
#define ATT16_TERM(c) _x256_svadd_ls(c,factor,factor);_x256_vvmul_ls(rem,factor,factor)
        ATT16_TERM(.00138888889f);
        ATT16_TERM(.00833333333f);
        ATT16_TERM(.04166666667f);
        ATT16_TERM(.16666666667f);
        ATT16_TERM(.5f);
        ATT16_TERM(1.f);
#undef ATT16_TERM
        _x256_svadd_ls(1.f,factor,factor);
        _x256_vvmul_ls(factor,scale,factor);
        // In ordinary long sequences most tiles never raise any running maximum.
        // Reuse the same sum address for both steps, still accumulating in time order.
        if(!raised && count==2){
            for(int j=0;j!=3;++j)denom[j]=(denom[j]+factor[j])+factor[3+j];
            // Reuse the same six local vectors at both time steps. Consuming
            // them before loading the next value bounds live address registers.
            __local__ __attribute__((aligned(64))) float terms[3][16];
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
            for(int i=0;i!=256;i+=16){
                for(int k=0;k!=2;++k){
                    for(int j=0;j!=3;++j)for(int d=0;d!=16;d+=8)
                        _x256_svmul_ls(factor[3*k+j],tiles[k]+256+i+d,terms[j]+d);
                    for(int j=0;j!=3;++j)for(int d=0;d!=16;d+=8)
                        _x256_vvadd_ls(sums[j]+i+d,terms[j]+d,sums[j]+i+d);
                }
            }
            continue;
        }
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
        for(int k=0;k!=count;++k){
            const float *v=tiles[k]+256;
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
            for(int j=0;j!=3;++j){
                const int h=3*k+j;
                const float f=factor[h];
                float *sum=sums[j];
                __local__ __attribute__((aligned(64))) float z[32];
                if(raised&(1<<h)){
                    denom[j]=denom[j]*f+1.f;
#ifndef D27_TEST
#pragma clang loop unroll_count(4)
#endif
                    for(int i=0;i!=256;i+=8){
                        _x256_svmul_ls(f,sum+i,sum+i);
                        _x256_vvadd_ls(sum+i,v+i,sum+i);
                    }
                }else{
                    denom[j]+=f;
#ifndef D27_TEST
#pragma clang loop unroll(disable)
#endif
                    for(int i=0;i!=256;i+=32) {
                        for(int d=0;d!=32;d+=8)_x256_svmul_ls(f,v+i+d,z+d);
                        for(int d=0;d!=32;d+=8)_x256_vvadd_ls(sum+i+d,z+d,sum+i+d);
                    }
                }
            }
        }
