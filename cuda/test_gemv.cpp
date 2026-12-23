// Independent checks for the five pairs of GEMV batch APIs.
#include "test_support.h"
#include <array>
#include <chrono>
#include <climits>
#include <random>
namespace {
constexpr float one=1.f,zero=0.f;
struct Context {
    cublasHandle_t h{};
    explicit Context(int mib=0) { BLAS(cublasCreate(&h)); BLAS(k200CudaSetWeightCache(h,mib)); }
    Context(const Context&)=delete;
    ~Context() { BLAS(cublasDestroy(h)); }
    k200CudaStats stats() const {
        k200CudaStats s{};
        BLAS(k200CudaGetStats(h,&s));
        return s;
    }
};
template<class S> std::vector<S> values(size_t count,int seed) {
    std::minstd_rand rng(seed);
    std::vector<S> v(count);
    for(auto &f:v) f=S(float(int(rng()%255)-127)/128.f);
    return v;
}
struct Test {
    cublasOperation_t op;
    int incx,incy;
    bool pointers,shared,padded,device_scalars;
    int output_stride=0; // default to a full vector plus any padding
};
constexpr Test cases[]={
    {N, 1, 1,false,false,false,false}, // direct compact BMM
    {N, 1, 1,false,true, false,true }, // shared GEMM
    {N,-1,-1,false,false,false,true }, // negative increments with dense storage
    {N,-1,-1,false,true, false,false},
    {T,-2, 3,false,false,true, true },
    {X, 2,-3,false,true, true, false},
    {N,-3, 1,true, false,true, false},
    {T, 1,-2,true, true, true, true },
    {X, 1, 1,true, false,false,true },
    {N, 1, 1,true, true, false,false},
    // Overlapping storage spans, disjoint output elements.
    {N, 1, 4,false,true, true, true, 1},
    {T,-2,-5,false,false,true, false,1},
    {X, 2, 7,true, true, true, false,2},
    {N,-3,-4,true, false,false,true, 1}
};
template<class D> double relative(const std::vector<D> &actual,const std::vector<double> &ref,
                                 const std::vector<unsigned char> &used) {
    CHECK(actual.size()==ref.size() && used.size()==ref.size());
    double delta=0.,energy=0.;
    for(size_t i=0;i<ref.size();++i) {
        const double got=float(actual[i]);
        CHECK(std::isfinite(got));
        if(!used[i]) { CHECK(got==ref[i]); continue; }
        delta+=(got-ref[i])*(got-ref[i]);
        energy+=ref[i]*ref[i];
    }
    return std::sqrt(delta/std::max(1.e-30,energy));
}
template<class S,class D,auto pointer_api,auto strided_api>
void test_type(const char *name,int m,int n) {
    Context c;
    cudaStream_t stream{};
    CUDA(cudaStreamCreate(&stream));
    BLAS(cublasSetStream(c.h,stream));
    constexpr int count=4;
    constexpr double tolerance=std::is_same_v<D,float>?3.e-4:std::is_same_v<D,half>?.0011:.008;
    double worst=0.;
    for(const auto &v:cases) {
        const int rows=v.op==N?m:n,inner=v.op==N?n:m;
        const int pad=v.padded?3:0,lda=m+pad,sa=lda*n+pad,
                  sx=1+(inner-1)*std::abs(v.incx)+pad,span=1+(rows-1)*std::abs(v.incy),
                  sy=v.output_stride?v.output_stride:span+pad;
        const float alpha=v.padded?.75f:1.f,beta=v.padded?-.25f:0.f;
        const auto a=values<S>(sa*(v.shared?1:count),31),x=values<S>(sx*count,17);
        auto y=values<D>(sy*(count-1)+span+pad+5,23);
        Device<S> da(a),dx(x);
        std::vector<const S*> ap,xp;
        std::vector<int> starts;
        std::vector<double> ref(y.size());
        std::vector<unsigned char> used(y.size());
        for(size_t i=0;i<ref.size();++i) ref[i]=float(y[i]);
        for(int q=0;q<count;++q) {
            const int ba=sa*(v.shared ? 0 : v.pointers ? count-q-1 : q);
            const int bx=sx*(v.pointers ? (q+1)%count : q);
            const int by=2+sy*(v.pointers ? count-q-1 : q);
            ap.push_back(da.p+ba);
            xp.push_back(dx.p+bx);
            starts.push_back(by);
            const int first_x=bx+(v.incx<0?(1-inner)*v.incx:0);
            const int first_y=by+(v.incy<0?(1-rows)*v.incy:0);
            std::vector<double> dst(rows);
            for(int col=0;col<n;++col) for(int row=0;row<m;++row) {
                const int i=v.op==N?row:col,j=v.op==N?col:row;
                dst[i]+=double(float(a[ba+col*lda+row]))*float(x[first_x+j*v.incx]);
            }
            for(int i=0;i<rows;++i) {
                const int out=first_y+i*v.incy;
                CHECK(!used[out]);
                used[out]=1;
                ref[out]=alpha*dst[i]+beta*ref[out];
                if(!beta) y[out]=D(std::numeric_limits<float>::quiet_NaN());
            }
        }
        Device<D> dy(y);
        Device<float> factors(std::vector<float>{alpha,beta});
        BLAS(cublasSetPointerMode(c.h,v.device_scalars?CUBLAS_POINTER_MODE_DEVICE:CUBLAS_POINTER_MODE_HOST));
        const float *u=v.device_scalars?factors.p:&alpha,*z=v.device_scalars?factors.p+1:&beta;
        const auto prior=c.stats();
        if(v.pointers) {
            std::vector<D*> yp;
            for(int start:starts) yp.push_back(dy.p+start);
            Device<const S*> daa(ap),dxx(xp);
            Device<D*> dyy(yp);
            BLAS(pointer_api(c.h,v.op,m,n,u,daa.p,lda,dxx.p,v.incx,z,dyy.p,v.incy,count));
        } else {
            BLAS(strided_api(c.h,v.op,m,n,u,da.p,lda,v.shared?0:sa,dx.p,v.incx,sx,
                             z,dy.p+2,v.incy,sy,count));
        }
        const auto now=c.stats();
        CHECK(now.mm_calls-prior.mm_calls==unsigned(v.shared));
        CHECK(now.bmm_calls-prior.bmm_calls==unsigned(!v.shared));
        CHECK(now.downloaded-prior.downloaded==size_t(count)*rows*4 && now.uploaded>prior.uploaded);
        const double error=relative(dy.read(),ref,used);
        if(error>tolerance)
            std::fprintf(stderr,"%s op=%d incx=%d incy=%d pointers=%d shared=%d relative_L2=%.9g\n",
                         name,int(v.op),v.incx,v.incy,int(v.pointers),int(v.shared),error);
        CHECK(error<=tolerance);
        worst=std::max(worst,error);
    }
    const auto s=c.stats();
    std::printf("%s shape=%dx%d batch=%d mm=%llu bmm=%llu max_relative_L2=%.9g\n",name,m,n,count,
                (unsigned long long)s.mm_calls,(unsigned long long)s.bmm_calls,worst);
    BLAS(cublasSetStream(c.h,nullptr));
    CUDA(cudaStreamDestroy(stream));
}
void sweep(int m,int n) {
    test_type<float,float,cublasSgemvBatched,cublasSgemvStridedBatched>("S",m,n);
    test_type<half,half,cublasHSHgemvBatched,cublasHSHgemvStridedBatched>("HSH",m,n);
    test_type<half,float,cublasHSSgemvBatched,cublasHSSgemvStridedBatched>("HSS",m,n);
    test_type<nv_bfloat16,nv_bfloat16,cublasTSTgemvBatched,cublasTSTgemvStridedBatched>("TST",m,n);
    test_type<nv_bfloat16,float,cublasTSSgemvBatched,cublasTSSgemvStridedBatched>("TSS",m,n);
}
void failures() {
    Context c;
    constexpr auto invalid=CUBLAS_STATUS_INVALID_VALUE;
    const auto values_y=values<float>(16,5);
    Device<float> a(32),x(16),y(values_y);
    auto call=[&](long long sa,long long sx,long long sy,int dx,int dy,int count=2) {
        return cublasSgemvStridedBatched(c.h,N,4,4,&one,a.p,4,sa,x.p,dx,sx,&zero,y.p,dy,sy,count);
    };
    CHECK(call(16,4,4,1,1,-1)==invalid);
    CHECK(call(16,4,4,1,0)==invalid);
    CHECK(call(16,4,4,0,1)==invalid);
    CHECK(call(16,4,4,INT_MIN,1)==invalid);
    CHECK(call(16,4,4,1,INT_MIN)==invalid);
    CHECK(call(16,4,4,1,-2)==invalid);
    CHECK(call(-1,4,4,1,1)==invalid);
    CHECK(call(16,-1,4,1,1)==invalid);
    CHECK(call(16,4,-1,1,1)==invalid);
    CHECK(call(16,4,3,1,1)==invalid);
    CHECK(call(16,4,0,1,1)==invalid);
    CHECK(call(16,4,4,1,1,3)==invalid);
    CHECK(call(LLONG_MAX,4,4,1,1)==invalid);
    CHECK(call(16,LLONG_MAX,4,1,1)==invalid);
    CHECK(call(16,4,LLONG_MAX,1,1)==invalid);
    CHECK(cublasSgemvStridedBatched(nullptr,N,4,4,&one,a.p,4,16,x.p,1,4,&zero,y.p,1,4,2)
          ==CUBLAS_STATUS_NOT_INITIALIZED);
    CHECK(cublasSgemvStridedBatched(c.h,N,4,4,&one,a.p,3,16,x.p,1,4,&zero,y.p,1,4,2)==invalid);
    BLAS(cublasSgemvBatched(c.h,N,4,4,nullptr,nullptr,4,nullptr,1,nullptr,nullptr,1,0));
    BLAS(cublasSgemvBatched(c.h,T,0,4,nullptr,nullptr,1,nullptr,1,nullptr,nullptr,1,2));
    std::vector<const float *> aa{a.p,a.p+16},xx{x.p,x.p+4};
    Device<const float *> ap(aa),xp(xx);
    Device<float *> yp(std::vector<float*>{y.p,y.p+4});
    auto arrays=[&](const float *const *av,const float *const *xv,float *const *yv) {
        return cublasSgemvBatched(c.h,N,4,4,&one,av,4,xv,1,&zero,yv,1,2);
    };
    CHECK(arrays(aa.data(),xp.p,yp.p)==invalid);
    CHECK(arrays(ap.p,xx.data(),yp.p)==invalid);
    Device<float *> overlap(std::vector<float*>{y.p,y.p+3});
    Device<float *> too_short(std::vector<float*>{y.p,y.p+13});
    Device<float *> metadata(std::vector<float*>{y.p,reinterpret_cast<float *>(ap.p)});
    Device<const float *> later(std::vector<const float*>{x.p,y.p});
    CHECK(arrays(ap.p,xp.p,overlap.p)==invalid);
    CHECK(arrays(ap.p,xp.p,too_short.p)==invalid);
    CHECK(arrays(ap.p,xp.p,metadata.p)==invalid);
    CHECK(arrays(ap.p,later.p,yp.p)==invalid);
    // X[0] touches only Y[1]. Also reject host pointer tables and an
    // input stored in the holes of both output vectors.
    float *host_y[]={y.p,y.p+1};
    Device<float *> lanes(std::vector<float *>{y.p,y.p+1});
    Device<const float *> cross(std::vector<const float *>{y.p+7,x.p});
    CHECK(cublasSgemvBatched(c.h,N,4,4,&one,ap.p,4,cross.p,1,&zero,lanes.p,2,2)==invalid);
    CHECK(cublasSgemvBatched(c.h,N,4,4,&one,ap.p,4,xp.p,1,&zero,host_y,2,2)==invalid);
    CHECK(cublasSgemvStridedBatched(c.h,N,4,1,&one,a.p,4,4,y.p+2,1,0,&zero,y.p,3,1,2)==invalid);
    BLAS(cublasSetPointerMode(c.h,CUBLAS_POINTER_MODE_DEVICE));
    CHECK(call(16,4,4,1,1)==invalid);
    Device<float> scalar(std::vector<float>{1.f});
    CHECK(cublasSgemvStridedBatched(c.h,N,4,4,scalar.p,a.p,4,16,x.p,1,4,y.p,y.p,1,4,2)==invalid);
    CHECK(c.stats().mm_calls==0 && c.stats().bmm_calls==0 && y.read()==values_y);
    BLAS(cublasSetPointerMode(c.h,CUBLAS_POINTER_MODE_HOST));
    BLAS(cublasSgemvStridedBatched(c.h,N,1,1,&zero,nullptr,1,0,nullptr,1,0,&zero,y.p,INT_MIN,1,2));
    BLAS(cublasSgemvBatched(c.h,N,4,4,&zero,nullptr,4,nullptr,-1,&zero,yp.p,-1,2));
    auto expected=values_y;
    std::fill_n(expected.begin(),8,0.f);
    CHECK(y.read()==expected && c.stats().mm_calls==0 && c.stats().bmm_calls==0);
}
#ifdef CPU_TEST_ONLY
// Compare the span/residue check with an explicit enumeration of all writes.
// Alpha zero isolates validation and makes this independent of the mock GEMM.
void overlap_sweep() {
    Context c;
    constexpr int rows=4,count=3,limit=6;
    const std::vector<float> original(1+(count-1)*2*limit+(rows-1)*limit,1.f);
    Device<float> y(original);
    Device<float *> table(count);
    unsigned accepted=0,rejected=0;
    auto verify=[&](int dy,std::array<int,count> starts,bool pointers) {
        auto expected=original;
        bool valid=true;
        float *out[count];
        for(int i=0;i<count;++i) {
            out[i]=y.p+starts[i];
            for(int j=0;j<rows;++j) {
                const auto pos=starts[i]+j*std::abs(dy);
                if(expected[pos]==0.f) valid=false;
                expected[pos]=0.f;
            }
        }
        CUDA(cudaMemcpy(y.p,original.data(),original.size()*sizeof(float),cudaMemcpyHostToDevice));
        cublasStatus_t rc;
        if(pointers) {
            CUDA(cudaMemcpy(table.p,out,sizeof(out),cudaMemcpyHostToDevice));
            rc=cublasSgemvBatched(c.h,N,rows,1,&zero,nullptr,rows,nullptr,1,&zero,table.p,dy,count);
        } else {
            rc=cublasSgemvStridedBatched(c.h,N,rows,1,&zero,nullptr,rows,0,nullptr,1,0,
                                         &zero,y.p,dy,starts[1],count);
        }
        CHECK(rc==(valid?CUBLAS_STATUS_SUCCESS:CUBLAS_STATUS_INVALID_VALUE));
        CHECK(y.read()==(valid?expected:original));
        if(valid) ++accepted; else ++rejected;
    };
    for(int dy=-limit;dy<=limit;++dy) if(dy) {
        for(int sy=0;sy<=2*limit;++sy) verify(dy,{0,sy,2*sy},false);
        for(int a=0;a<=limit;++a) for(int b=0;b<=limit;++b) for(int d=0;d<=limit;++d)
            verify(dy,{a,b,d},true);
    }
    CHECK(accepted && rejected && c.stats().mm_calls==0 && c.stats().bmm_calls==0);
    std::printf("GEMV output overlap checks accepted=%u rejected=%u\n",accepted,rejected);
}
#endif
void cache() {
    Context c(1);
    constexpr int m=64,n=128,count=4;
    auto a=values<float>(m*n,101),x=values<float>(n*count,118);
    Device<float> da(a),dx(x),dy(m*count);
    auto run=[&]() {
        BLAS(cublasSgemvStridedBatched(c.h,N,m,n,&one,da.p,m,0,dx.p,-1,n,&zero,dy.p,-1,m,count));
        return c.stats();
    };
    const auto cold=run();
    const auto first=dy.read();
    const auto hot=run();
    CHECK(hot.hits>cold.hits && hot.mm_calls==2 && hot.uploaded-cold.uploaded==4ull*n*count);
    CHECK(dy.read()==first);
    const float changed=a[0]+2.f;
    CUDA(cudaMemcpy(da.p,&changed,4,cudaMemcpyHostToDevice));
    const auto updated=run();
    CHECK(updated.hits==hot.hits && updated.mm_calls==3 && updated.uploaded-hot.uploaded>4ull*n*count);
    CHECK(dy.read()!=first);
}
void benchmark(bool shared) {
    Context ctx;
    constexpr int m=256,n=256,count=8;
    const int sa=shared?0:m*n;
    const auto a=values<float>(shared?m*n:m*n*count,113),x=values<float>(n*count,53);
    Device<float> da(a),dx(x),dy(m*count);
    std::vector<unsigned char> used(m*count,1);
    std::vector<double> ref(m*count);
    for(int q=0;q<count;++q)
        for(int i=0;i<m;++i) for(int j=0;j<n;++j)
            ref[q*m+i]+=double(a[q*sa+j*m+i])*x[q*n+j];
    std::vector<double> us[2];
    uint64_t uploaded[2]{};
    for(int round=-1;round<11;++round) for(int i=0;i<2;++i) {
        const int batch=(round+1+i)%2;
        const auto before=ctx.stats();
        const auto start=std::chrono::steady_clock::now();
        if(batch) {
            BLAS(cublasSgemvStridedBatched(ctx.h,N,m,n,&one,da.p,m,sa,dx.p,1,n,&zero,dy.p,1,m,count));
        } else for(int q=0;q<count;++q) {
            BLAS(cublasSgemv(ctx.h,N,m,n,&one,da.p+q*sa,m,dx.p+q*n,1,&zero,dy.p+q*m,1));
        }
        const auto end=std::chrono::steady_clock::now();
        const auto after=ctx.stats();
        CHECK(after.mm_calls+after.bmm_calls-before.mm_calls-before.bmm_calls==(batch?1:count));
        CHECK(after.downloaded-before.downloaded==4ull*count*m);
        CHECK(relative(dy.read(),ref,used)<=3.e-4);
        uploaded[batch]=after.uploaded-before.uploaded;
        if(round>=0) us[batch].push_back(std::chrono::duration<double,std::micro>(end-start).count());
    }
    for(auto &v:us) std::sort(v.begin(),v.end());
    std::printf("GEMV benchmark shared=%d m=%d n=%d count=%d cache_mib=0 samples=11 "
                "loop_us=%.3f batch_us=%.3f ratio=%.4f loop_upload=%llu batch_upload=%llu\n",
                int(shared),m,n,count,us[0][5],us[1][5],us[0][5]/us[1][5],
                (unsigned long long)uploaded[0],(unsigned long long)uploaded[1]);
}
} // namespace
int main(int argc,char **argv) {
    const bool bench=argc==2 && !std::strcmp(argv[1],"--bench");
    if(argc!=1 && !bench) { std::fprintf(stderr,"usage: test_cuda_gemv [--bench]\n"); return 2; }
#ifdef CPU_TEST_ONLY
    std::puts("CPU simulation only. Timings have no relation to K200 throughput.");
#else
    if(!std::getenv("K200_GUARDED") || std::strcmp(std::getenv("K200_GUARDED"),"1")) {
        std::fprintf(stderr,"launch with ./run -- cuda/build/test_cuda_gemv\n"); return 2;
    }
#endif
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    failures();
    sweep(64,128);
#ifdef CPU_TEST_ONLY
    overlap_sweep();
    sweep(7,13);
    sweep(1,9);
    sweep(17,1);
#endif
    cache();
    if(bench) { benchmark(true); benchmark(false); }
    std::puts("GEMV batch checks passed");
}
