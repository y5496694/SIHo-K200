// FP8 input conversion and row-wise scaling for inference.
#include "test_gemm_support.h"
#include "test_lt_support.h"

namespace {
using E4=__nv_fp8_e4m3;
using E5=__nv_fp8_e5m2;
constexpr auto host=CUBLASLT_POINTER_MODE_HOST,device=CUBLASLT_POINTER_MODE_DEVICE;
constexpr auto vectors=CUBLASLT_POINTER_MODE_DEVICE_VECTOR;
constexpr auto no_beta=CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO;
constexpr auto host_beta=CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST;
constexpr auto alpha_stride=CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE;
constexpr auto scale_a=CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,scale_b=CUBLASLT_MATMUL_DESC_B_SCALE_POINTER;
constexpr auto scale_c=CUBLASLT_MATMUL_DESC_C_SCALE_POINTER,scale_d=CUBLASLT_MATMUL_DESC_D_SCALE_POINTER;
constexpr auto bad=CUBLAS_STATUS_INVALID_VALUE,no=CUBLAS_STATUS_NOT_SUPPORTED;
#ifdef CPU_TEST_ONLY
constexpr int m=17,n=23,k=37;
extern "C" void mock_blas_pack(const void *,int,int,int,bool,cudaDataType_t,float *);
#else
constexpr int m=64,n=96,k=128;
#endif
constexpr int batch=4;

// Independent decode with exact powers of two.
float decode(unsigned code,bool e4) {
    const int precision=e4 ? 3 : 2,bias=e4 ? 7 : 15;
    const int magnitude=code&127,exp=magnitude>>precision,frac=magnitude%(1<<precision);
    float value;
    if ((!e4 && magnitude>124) || (e4 && magnitude==127)) value=std::numeric_limits<float>::quiet_NaN();
    else if (!e4 && magnitude==124) value=std::numeric_limits<float>::infinity();
    else value=std::ldexp(float(frac+(exp ? 1<<precision : 0)),std::max(exp,1)-bias-precision);
    return code&128 ? -value : value;
}

template<class Kind> void conversion() {
    constexpr bool e4=std::is_same_v<Kind,E4>;
    constexpr unsigned last=e4 ? 126 : 123;
    constexpr auto format=e4 ? __NV_E4M3 : __NV_E5M2;
    for (unsigned code=0;code<256;++code) {
        Kind raw{};
        raw.__x=uint8_t(code);
        const float got=float(raw),gold=decode(code,e4);
        if (std::isnan(gold)) CHECK(std::isnan(got));
        else {
            CHECK(got==gold && std::signbit(got)==std::signbit(gold));
            if (std::isfinite(got)) CHECK(Kind(got).__x==code);
        }
    }
    for (unsigned sign:{0u,128u}) {
        for (unsigned lo=0;lo<last;++lo) {
            const float a=decode(lo+sign,e4),b=decode(lo+1+sign,e4),mid=(a+b)*.5f;
            CHECK(Kind(std::nextafter(mid,a)).__x==lo+sign);
            CHECK(Kind(mid).__x==lo+sign+(lo&1u));
            CHECK(Kind(std::nextafter(mid,b)).__x==lo+1+sign);
        }
        const float inf=sign ? -INFINITY : INFINITY;
        CHECK(Kind(inf).__x==last+sign);
        CHECK(Kind(sign ? -1.e30f : 1.e30f).__x==last+sign);
        CHECK(__nv_cvt_float_to_fp8(inf,__NV_NOSAT,format)==last+1+sign);
        CHECK(std::isnan(float(Kind(sign ? -NAN : NAN))));
    }
    const float edge=e4 ? 464.f : 61440.f;
    CHECK(__nv_cvt_float_to_fp8(std::nextafter(edge,0.f),__NV_NOSAT,format)==last);
    CHECK(__nv_cvt_float_to_fp8(edge,__NV_NOSAT,format)==last+(last&1u));
    CHECK(__nv_cvt_float_to_fp8(std::nextafter(edge,INFINITY),__NV_NOSAT,format)==last+1);
#ifdef CPU_TEST_ONLY
    for (bool trans:{false,true}) {
        const int ld=(trans ? m : k)+3;
        std::vector<Kind> src(ld*(trans ? k : m));
        std::vector<float> dst(m*k);
        for (int i=0;i<m;++i) for (int l=0;l<k;++l)
            src[trans ? l*ld+i : i*ld+l].__x=uint8_t(i*k+l);
        mock_blas_pack(src.data(),m,k,ld,trans,dtype<Kind>(),dst.data());
        for (int i=0;i<m*k;++i) {
            const float gold=decode(uint8_t(i),e4);
            if (std::isnan(gold)) CHECK(std::isnan(dst[i]));
            else CHECK(dst[i]==gold && std::signbit(gold)==std::signbit(dst[i]));
        }
    }
#endif
}

template<class D> bool same_bytes(const Device<D> &dev,const std::vector<D> &input) {
    return dev.count==input.size() && !std::memcmp(dev.read().data(),input.data(),input.size()*sizeof(D));
}

enum class Route { single, compact, pointers, left, right };
template<class A,class B,class Out>
double gemm(Route route,cublasOperation_t ta,cublasOperation_t tb,int pad) {
    const bool single=route==Route::single,left=route==Route::left,right=route==Route::right;
    const int count=single ? 1 : batch,lda=(ta==N ? m : k)+pad,ldb=(tb==N ? k : n)+pad,ldc=m+pad;
    const int sa=lda*(ta==N ? k : m),sb=ldb*(tb==N ? n : k),sc=ldc*n;
    const auto a=values<A>(sa*(left ? 1 : count),19);
    const auto b=values<B>(sb*(right ? 1 : count),92);
    auto c=values<Out>(sc*count,333);
    const float alpha=pad ? .75f : 1.f,beta=pad ? -.5f : 0.f;
    Reference<Out> ref(c);
    Device<A> da(a);
    Device<B> db(b);
    std::vector<const void *> aa,bb;
    for (int q=0;q<count;++q) {
        const int x=left ? 0 : q*sa,y=right ? 0 : (route==Route::pointers ? count-q-1 : q)*sb;
        aa.push_back(da.p+x);
        bb.push_back(db.p+y);
        ref.add(ta,tb,m,n,k,alpha,a.data()+x,lda,b.data()+y,ldb,beta,c,q*sc,ldc);
    }
    Device<Out> dc(c);
    Handle ctx;
    if (single) {
        BLAS(cublasGemmEx(ctx.h,ta,tb,m,n,k,&alpha,da.p,dtype<A>(),lda,
             db.p,dtype<B>(),ldb,&beta,dc.p,dtype<Out>(),ldc,ACC,ALGO));
    } else if (route==Route::pointers) {
        std::vector<void *> cc;
        for (int q=0;q<count;++q) cc.push_back(dc.p+q*sc);
        Device<const void *> ad(aa),bd(bb);
        Device<void *> cd(cc);
        BLAS(cublasGemmBatchedEx(ctx.h,ta,tb,m,n,k,&alpha,ad.p,dtype<A>(),lda,
             bd.p,dtype<B>(),ldb,&beta,cd.p,dtype<Out>(),ldc,count,ACC,ALGO));
    } else {
        BLAS(cublasGemmStridedBatchedEx(ctx.h,ta,tb,m,n,k,&alpha,da.p,dtype<A>(),lda,left ? 0 : sa,
             db.p,dtype<B>(),ldb,right ? 0 : sb,&beta,dc.p,dtype<Out>(),ldc,sc,count,ACC,ALGO));
    }
    const auto stats=ctx.stats();
    CHECK(stats.mm_calls==unsigned(single || left || right));
    CHECK(stats.bmm_calls==unsigned(!single && !left && !right));
    CHECK(stats.downloaded==size_t(count)*m*n*4 && same_bytes(da,a) && same_bytes(db,b));
    return ref.check(dc,sc);
}

template<class A,class B,class Out>
double lt(cublasLtPointerMode_t mode,bool rows,bool shared,bool in_place) {
    constexpr bool fp8a=sizeof(A)==1,fp8b=sizeof(B)==1;
    constexpr float alpha=.75f,beta=-.25f;
    constexpr float as=fp8a ? .5f : 1.f,bs=fp8b ? .25f : 1.f;
    const int step=mode==host_beta ? m+3 : 0;
    Light ctx;
    Matrix a(dtype<A>(),k,m,!rows,2,batch),b(dtype<B>(),k,n,rows,1,shared ? 1 : batch);
    Matrix d(dtype<Out>(),m,n,rows,3,batch);
    Matrix c(F,m,n,!rows,2,batch);
    const auto left=values<A>(a.elements(),101);
    const auto right=values<B>(b.elements(),103);
    auto prior=values<float>(c.elements(),111);
    auto output=values<Out>(d.elements(),127);
    const auto bias=values<float>(m,140);
    auto va=values<float>(m+step*(batch-1),43);
    auto vb=values<float>(m,21);
    for (int i=0;i<m;++i) {
        if (i%3==0) vb[i]=0;
        if (i%5==0) va[i]=0;
    }
    Reference<Out> ref(output);
    for (int q=0;q<batch;++q) for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
        const float u=mode==host || mode==device ? alpha : va[q*step+i];
        const float v=mode==vectors ? vb[i] : mode==no_beta ? 0.f : beta;
        double sum=0;
        for (int l=0;l<k;++l)
            sum+=double(float(left[a(q,l,i)]))*float(right[b(shared ? 0 : q,l,j)]);
        const auto z=d(q,i,j),t=c(q,i,j);
        ref.used[z]=1;
        ref.output[z]=u*as*bs*sum+v*(in_place ? float(output[z]) : prior[t])+bias[i];
        if (!v) { // no read from C even for isolated zero rows
            prior[t]=NAN;
            output[z]=Out(NAN);
        }
    }
    Device<A> da(left);
    Device<B> db(right);
    Device<Out> dd(output);
    Device<float> dc(prior),scalars(std::vector<float>{as,bs,alpha,beta}),u(va),v(vb),bias_d(bias);
    ctx.set(CUBLASLT_MATMUL_DESC_TRANSA,T);
    ctx.set(CUBLASLT_MATMUL_DESC_POINTER_MODE,mode);
    ctx.set(alpha_stride,int64_t(step));
    if (fp8a) ctx.set(scale_a,scalars.p);
    if (fp8b) ctx.set(scale_b,scalars.p+1);
    ctx.set(CUBLASLT_MATMUL_DESC_EPILOGUE,CUBLASLT_EPILOGUE_BIAS);
    ctx.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER,bias_d.p);
    ctx.set(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,F);
    const auto *pa=mode==host ? &alpha : mode==device ? scalars.p+2 : u.p;
    const auto *pb=mode==no_beta ? nullptr : mode==device ? scalars.p+3 : mode==vectors ? v.p : &beta;
    const void *pc=mode==no_beta ? nullptr : in_place ? static_cast<void *>(dd.p) : dc.p;
    const auto layout=in_place ? d.desc : c.desc;
    cublasLtMatmulHeuristicResult_t candidate{};
    int found=0;
    BLAS(cublasLtMatmulAlgoGetHeuristic(ctx.h,ctx.op,a.desc,b.desc,layout,d.desc,ctx.pref,
                                        1,&candidate,&found));
    CHECK(found==1);
    BLAS(cublasLtMatmul(ctx.h,ctx.op,pa,da.p,a.desc,db.p,b.desc,pb,pc,layout,dd.p,d.desc,
                        &candidate.algo,nullptr,0,nullptr));
    CHECK(same_bytes(da,left) && same_bytes(db,right) && same_bytes(dc,prior));
    CHECK(same_bytes(u,va) && same_bytes(v,vb));
    return ref.check(dd,int(d.stride));
}

template<class Out,bool in_place> double quantized(bool row) {
    // Compare against unrounded FP32 output to expose the FP8 storage error.
    using Prior=std::conditional_t<in_place,Out,half>;
    using Bias=std::conditional_t<in_place,float,half>;
    Light ctx;
    Matrix a(dtype<E4>(),k,m,false,1,batch),b(dtype<E5>(),k,n,true,2,1);
    Matrix d(dtype<Out>(),m,n,row,3,batch),c(H,m,n,!row,1,batch);
    const auto left=values<E4>(a.elements(),34);
    const auto right=values<E5>(b.elements(),92);
    const auto output=values<Out>(d.elements(),72);
    const auto prior=values<Prior>(c.elements(),100);
    const auto bias=values<Bias>(m,121);
    Device<E4> da(left);
    Device<E5> db(right);
    Device<Prior> dc(prior);
    Device<Out> dd(output);
    Device<Bias> bias_d(bias);
    const float alpha=1.25f,beta=-.75f;
    Device<float> scales(std::vector<float>{.5f,.25f,.5f,2.f});
    ctx.set(CUBLASLT_MATMUL_DESC_TRANSA,T);
    ctx.set(CUBLASLT_MATMUL_DESC_EPILOGUE,CUBLASLT_EPILOGUE_GELU_BIAS);
    ctx.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER,bias_d.p);
    ctx.set(scale_a,scales.p);
    ctx.set(scale_b,scales.p+1);
    if (in_place) ctx.set(scale_c,scales.p+2);
    ctx.set(scale_d,scales.p+3);
    const auto *pc=in_place ? static_cast<const void *>(dd.p) : dc.p;
    auto run=[&] {
        return cublasLtMatmul(ctx.h,ctx.op,&alpha,da.p,a.desc,db.p,b.desc,&beta,pc,
                              in_place ? d.desc : c.desc,dd.p,d.desc,nullptr,nullptr,0,nullptr);
    };
    ctx.set(scale_d,dd.p);
    CHECK(run()==bad);
    CHECK(same_bytes(dd,output));
    ctx.set(scale_d,scales.p+3);
    BLAS(run());
    const auto result=dd.read();
    double energy=0,delta=0;
    size_t different=0;
    for (int q=0;q<batch;++q) for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
        double sum=0;
        for (int l=0;l<k;++l)
            sum+=double(float(left[a(q,l,i)]))*float(right[b(0,l,j)]);
        const size_t z=d(q,i,j);
        const double residual=in_place ? .5*float(output[z]) : float(prior[c(q,i,j)]);
        const double x=alpha*.5*.25*sum+beta*residual+float(bias[i]);
        const double gold=2.*.5*x*(1.+std::tanh(std::sqrt(2./std::acos(-1.))*(x+.044715*x*x*x)));
        const double error=float(result[z])-gold;
        different+=result[z].__x!=Out(float(gold)).__x;
        energy+=gold*gold;
        delta+=error*error;
    }
    for (size_t z=0;z<output.size();++z)
        if (z%d.ld>=size_t(row ? n : m)) CHECK(result[z].__x==output[z].__x);
    const double relative=std::sqrt(delta/energy);
    CHECK(relative<(std::is_same_v<Out,E4> ? .04 : .08));
    CHECK(different*100<batch*m*n);
    return relative;
}

void validation() {
    constexpr auto E=CUDA_R_8F_E4M3;
    const float one=1,zero=0;
    Device<E4> da(std::vector<E4>(32,E4(.5f)));
    Device<half> db(std::vector<half>(64,half(1.f)));
    Device<float> out(std::vector<float>(32,83)),u(std::vector<float>(8,.25f)),
                  v(std::vector<float>(4,1.f)),scale(std::vector<float>{1});
    Handle blas;
    auto gemm_call=[&](cudaDataType_t bt,cudaDataType_t ct,const void *b) {
        return cublasGemmEx(blas.h,N,N,4,4,8,&one,da.p,E,4,b,bt,8,&zero,out.p,ct,4,ACC,ALGO);
    };
    CHECK(gemm_call(CUDA_R_8I,F,db.p)==no);
    CHECK(gemm_call(H,E,db.p)==no);
    CHECK(gemm_call(H,F,db.p+33)==bad);
    CHECK(gemm_call(H,F,reinterpret_cast<char *>(db.p)+1)==bad);
    CHECK(!blas.stats().mm_calls && !blas.stats().bmm_calls);
    Light ctx;
    Matrix a(E,4,8,false,0,1),b(H,8,4,false,0,2),d(F,4,4,false,0,2);
    ctx.set(CUBLASLT_MATMUL_DESC_POINTER_MODE,vectors);
    auto call=[&](const float *alpha,const float *beta) {
        return cublasLtMatmul(ctx.h,ctx.op,alpha,da.p,a.desc,db.p,b.desc,beta,out.p,d.desc,
                              out.p,d.desc,nullptr,nullptr,0,nullptr);
    };
    CHECK(call(&one,v.p)==bad && call(u.p,&one)==bad);
    CHECK(call(u.p+5,v.p)==bad && call(u.p,v.p+1)==bad);
    CHECK(call(out.p,v.p)==bad && call(u.p,out.p)==bad);
    CHECK(call(u.p,nullptr)==bad);
    ctx.set(scale_a,&one);
    CHECK(call(u.p,v.p)==bad);
    ctx.set(scale_a,out.p);
    CHECK(call(u.p,v.p)==bad);
    ctx.set(scale_a,scale.p);
    ctx.set(scale_b,scale.p);
    CHECK(call(u.p,v.p)==no); // per-tensor scale requires an FP8 operand
    ctx.set(scale_b,static_cast<float *>(nullptr));
    ctx.set(scale_c,scale.p);
    CHECK(call(u.p,v.p)==no);
    ctx.set(scale_c,static_cast<float *>(nullptr));
    ctx.set(scale_d,scale.p);
    CHECK(call(u.p,v.p)==no);
    ctx.set(scale_d,static_cast<float *>(nullptr));
    float *saved=nullptr;
    BLAS(cublasLtMatmulDescGetAttribute(ctx.op,scale_a,&saved,sizeof(saved),nullptr));
    CHECK(saved==scale.p);
    const int64_t neg=-1;
    CHECK(cublasLtMatmulDescSetAttribute(ctx.op,alpha_stride,&neg,sizeof(neg))==bad);
    ctx.set(alpha_stride,int64_t(4));
    CHECK(call(u.p,v.p)==bad);
    ctx.set(CUBLASLT_MATMUL_DESC_POINTER_MODE,no_beta);
    CHECK(call(u.p,nullptr)==bad);
    ctx.set(CUBLASLT_MATMUL_DESC_POINTER_MODE,host_beta);
    CHECK(call(u.p,v.p)==bad);
    CHECK(call(u.p+1,&one)==bad);
    ctx.set(alpha_stride,INT64_MAX);
    CHECK(call(u.p,&one)==bad);
    int64_t stride=0;
    BLAS(cublasLtMatmulDescGetAttribute(ctx.op,alpha_stride,&stride,sizeof(stride),nullptr));
    CHECK(stride==INT64_MAX);
    for (auto x:out.read()) CHECK(x==83.f);
    std::puts("Scaled GEMM type, stride, pointer domain, bounds and alias checks passed");
}

#ifdef CPU_TEST_ONLY
void cache() {
    // The same byte sequence has different values in E4M3 and E5M2.
    Handle ctx(1);
    Device<uint8_t> a(std::vector<uint8_t>(16,0x38));
    Device<half> b(std::vector<half>(16,half(1.f)));
    Device<float> d(16);
    auto run=[&](cudaDataType_t type,float value) {
        const float one=1,zero=0;
        BLAS(cublasGemmEx(ctx.h,N,N,4,4,4,&one,a.p,type,4,b.p,H,4,&zero,d.p,F,4,ACC,ALGO));
        for (auto x:d.read()) CHECK(x==value);
    };
    run(CUDA_R_8F_E4M3,4);
    run(CUDA_R_8F_E5M2,2);
    run(CUDA_R_8F_E5M2,2);
    CHECK(ctx.stats().mm_calls==3 && ctx.stats().hits==1);
}
#endif

void products() {
    int cases=0;
    double worst_f=0,worst_h=0,worst_bf=0;
    auto test=[&](Route path,cublasOperation_t ta,cublasOperation_t tb,int pad) {
        worst_f=std::max(worst_f,gemm<E4,E5,float>(path,ta,tb,pad));
        worst_h=std::max(worst_h,gemm<half,E4,half>(path,ta,tb,pad));
        worst_bf=std::max(worst_bf,gemm<E5,nv_bfloat16,nv_bfloat16>(path,tb,ta,pad));
        cases+=3;
    };
    test(Route::single,T,N,1);
    test(Route::compact,N,N,0);
    test(Route::pointers,X,T,2);
    test(Route::left,N,N,0);
    test(Route::right,N,T,3);
#ifdef CPU_TEST_ONLY
    for (auto path:{Route::single,Route::compact,Route::pointers,Route::left,Route::right})
        for (auto ta:{N,T,X}) for (auto tb:{N,T,X}) for (int pad:{0,3}) {
            test(path,ta,tb,pad);
            worst_f=std::max(worst_f,gemm<float,E4,float>(path,ta,tb,pad));
            worst_f=std::max(worst_f,gemm<E5,float,float>(path,ta,tb,pad));
            cases+=2;
        }
#endif
    std::printf("FP8 mixed GEMM shape=%dx%dx%d cases=%d max_relative_L2 "
                "FP32=%.9g FP16=%.9g BF16=%.9g\n",m,n,k,cases,worst_f,worst_h,worst_bf);
}

void scaled() {
    int cases=0;
    double worst_f=0,worst_h=0,worst_bf=0;
    auto test=[&](cublasLtPointerMode_t mode,bool row,bool shared,bool same) {
        worst_f=std::max(worst_f,lt<E4,E5,float>(mode,row,shared,same));
        worst_h=std::max(worst_h,lt<half,E4,half>(mode,!row,shared,!same));
        worst_bf=std::max(worst_bf,lt<E5,nv_bfloat16,nv_bfloat16>(mode,row,!shared,same));
        cases+=3;
    };
    test(host,false,false,false);
    test(device,true,true,true);
    test(vectors,true,false,true);
    test(no_beta,false,true,false);
    test(host_beta,false,false,true);
#ifdef CPU_TEST_ONLY
    for (auto mode:{host,device,vectors,no_beta,host_beta}) for (int mask=0;mask<8;++mask) {
        test(mode,mask&1,mask&2,mask&4);
        worst_f=std::max(worst_f,lt<half,half,float>(mode,mask&1,mask&2,mask&4));
        worst_f=std::max(worst_f,lt<float,float,float>(mode,mask&1,mask&2,mask&4));
        cases+=2;
    }
#endif
    std::printf("Lt per-tensor FP8 scales, row coefficients and bias cases=%d max_relative_L2 "
                "FP32=%.9g FP16=%.9g BF16=%.9g\n",cases,worst_f,worst_h,worst_bf);
}
} // namespace

int main() {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    conversion<E4>();
    conversion<E5>();
    std::puts("FP8 E4M3 and E5M2 decode, rounding, overflow and special values passed");
    validation();
#ifdef CPU_TEST_ONLY
    cache();
#endif
    products();
    scaled();
    const double e4=std::max(quantized<E4,true>(false),quantized<E4,false>(true));
    const double e5=std::max(quantized<E5,true>(true),quantized<E5,false>(false));
    std::printf("Lt FP8 output after GELU cases=4 max_relative_L2_unrounded E4M3=%.9g E5M2=%.9g\n",e4,e5);
    std::puts("Scaled FP8 GEMM and Lt checks passed");
}
