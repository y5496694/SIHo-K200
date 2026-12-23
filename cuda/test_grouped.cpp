// Exercise the same C interfaces with the CPU mock or the real KL1 backend.
#include "test_gemm_support.h"
#include <chrono>
#include <climits>

namespace {
// Ten products, four non-empty groups. The first is a shared projection,
// the next populated group has transposed operands with distinct matrices.
template<class D,bool typed=false> void groups(const char *name,bool odd=false) {
    constexpr int count=5,size=10,stride=16384;
    const int sizes[]={4,0,3,1,2};
    const cublasOperation_t ta[]={T,N,T,N,N},tb[]={N,N,T,X,N};
    const int m[]={128,32,64,64,128},n[]={32,32,128,64,64},k[]={64,64,64,128,64};
    const float alpha[]={1.f,1.f,-.25f,.75f,-.5f},beta[]={0.f,0.f,.5f,-.125f,0.f};
    const auto a=values<D>(size*stride,17),b=values<D>(size*stride,41);
    auto c=values<D>(size*stride,73);
    Device<D> da(a),db(b);
    Reference<D> ref(c);
    std::vector<const D*> aa,bb;
    std::vector<int> dest;
    int lda[count],ldb[count],ldc[count],rows[count],cols[count],inner[count];
    size_t words=0;
    int idx=0;
    for (int g=0; g<count; ++g) {
        rows[g]=odd ? 5+g : m[g];
        cols[g]=odd ? 11-g : n[g];
        inner[g]=odd ? 13+g : k[g];
        lda[g]=(ta[g]==N ? rows[g] : inner[g])+1;
        ldb[g]=(tb[g]==N ? inner[g] : cols[g])+2;
        ldc[g]=rows[g]+3;
        for (int q=0; q<sizes[g]; ++q,++idx) {
            const int x=(g==0 ? 0 : idx)*stride+8;
            const int y=(size-1-idx)*stride+8;
            const int z=((idx+2)%size)*stride+8;
            aa.push_back(da.p+x);
            bb.push_back(db.p+y);
            dest.push_back(z);
            ref.add(ta[g],tb[g],rows[g],cols[g],inner[g],alpha[g],a.data()+x,lda[g],
                    b.data()+y,ldb[g],beta[g],c,z,ldc[g]);
            words+=size_t(rows[g])*cols[g];
        }
    }
    CHECK(idx==size);
    Device<D> dc(c);
    std::vector<D*> cc;
    for (int off:dest) cc.push_back(dc.p+off);
    Handle context;
    cudaStream_t stream=nullptr;
    CUDA(cudaStreamCreate(&stream));
    BLAS(cublasSetStream(context.h,stream));
    if constexpr (typed) {
        Device<const D*> ad(aa),bd(bb);
        Device<D*> cd(cc);
        BLAS(cublasSgemmGroupedBatched(context.h,ta,tb,rows,cols,inner,alpha,
            ad.p,lda,bd.p,ldb,beta,cd.p,ldc,count,sizes));
    } else {
        Device<const void*> ad(std::vector<const void*>(aa.begin(),aa.end())),
                            bd(std::vector<const void*>(bb.begin(),bb.end()));
        Device<void*> cd(std::vector<void*>(cc.begin(),cc.end()));
        constexpr auto t=dtype<D>();
        BLAS(cublasGemmGroupedBatchedEx(context.h,ta,tb,rows,cols,inner,alpha,
            ad.p,t,lda,bd.p,t,ldb,beta,cd.p,t,ldc,count,sizes,ACC));
    }
    BLAS(cublasSetStream(context.h,nullptr));
    CUDA(cudaStreamDestroy(stream));
    CHECK(da.read()==a && db.read()==b);
    const auto stats=context.stats();
    CHECK(stats.mm_calls==2 && stats.bmm_calls==2 && stats.downloaded==words*4);
    const auto error=ref.check(dc,stride);
    std::printf("Grouped %s odd=%d groups=%d products=%d mm=2 bmm=2 values=%zu max_relative_L2=%.9g\n",
                name,odd,count,size,words,error);
}

void half_calls(int m,int n,int k) {
    Handle ctx;
    int cases=0;
    double worst=0;
    for (int mode=0; mode<3; ++mode) for (bool dev:{false,true})
    for (bool shared:{false,true}) for (auto ta:{N,T}) for (auto tb:{N,X}) {
        if (!mode && shared) continue;
        const int count=mode ? 4 : 1;
        const int lda=(ta==N ? m : k)+1,ldb=(tb==N ? k : n)+2,ldc=m+3;
        const int sa=lda*(ta==N ? k : m)+3,sb=ldb*(tb==N ? n : k)+1,sc=ldc*n+5;
        const half alpha(-.618f),beta(dev ? .25f : 0.f);
        auto a=values<half>((shared ? 1 : count)*sa,3),b=values<half>(count*sb,9),
             c=values<half>(count*sc,7);
        Device<half> da(a),db(b),scale(std::vector<half>{half(2),alpha,beta});
        const auto *u=dev ? scale.p+1 : &alpha, *v=dev ? scale.p+2 : &beta;
        BLAS(cublasSetPointerMode(ctx.h,dev ? CUBLAS_POINTER_MODE_DEVICE : CUBLAS_POINTER_MODE_HOST));
        Reference<half> ref(c);
        std::vector<const half*> aa,bb;
        std::vector<int> dest;
        for (int j=0; j<count; ++j) {
            const int x=(shared ? 0 : j)*sa,y=(mode==1 ? (j+1)%count : j)*sb;
            const int z=(mode==1 ? count-1-j : j)*sc+1;
            aa.push_back(da.p+x);
            bb.push_back(db.p+y);
            dest.push_back(z);
            ref.add(ta,tb,m,n,k,alpha,a.data()+x,lda,b.data()+y,ldb,beta,c,z,ldc);
        }
        Device<half> dc(c);
        const auto before=ctx.stats();
        if (mode==0) {
            BLAS(cublasHgemm(ctx.h,ta,tb,m,n,k,u,da.p,lda,db.p,ldb,v,dc.p+1,ldc));
        } else if (mode==1) {
            std::vector<half*> cc;
            for (int off:dest) cc.push_back(dc.p+off);
            Device<const half*> ad(aa),bd(bb);
            Device<half*> cd(cc);
            BLAS(cublasHgemmBatched(ctx.h,ta,tb,m,n,k,u,ad.p,lda,bd.p,ldb,v,cd.p,ldc,count));
        } else {
            BLAS(cublasHgemmStridedBatched(ctx.h,ta,tb,m,n,k,u,da.p,lda,shared ? 0 : sa,
                    db.p,ldb,sb,v,dc.p+1,ldc,sc,count));
        }
        const auto after=ctx.stats();
        const bool mm=shared || !mode;
        CHECK(after.mm_calls-before.mm_calls==unsigned(mm));
        CHECK(after.bmm_calls-before.bmm_calls==unsigned(!mm));
        CHECK(after.downloaded-before.downloaded==size_t(count)*m*n*4);
        worst=std::max(worst,ref.check(dc,sc));
        ++cases;
    }
    CHECK(cases==40);
    const auto stats=ctx.stats();
    std::printf("Hgemm m=%d n=%d k=%d cases=%d mm=%llu bmm=%llu max_relative_L2=%.9g\n",
                m,n,k,cases,(unsigned long long)stats.mm_calls,(unsigned long long)stats.bmm_calls,worst);
}

void validation() {
    constexpr auto bad=CUBLAS_STATUS_INVALID_VALUE,no=CUBLAS_STATUS_NOT_SUPPORTED;
    Handle ctx;
    Device<float> a(values<float>(64,3)),b(values<float>(64,5)),
        c(std::vector<float>(64,9.5f));
    const auto unchanged=c.read();
    std::vector<const float*> aa{a.p,a.p+16},bb{b.p,b.p+16};
    Device<const float*> ad(aa),bd(bb);
    Device<float*> cd(2);
    auto destination=[&](float *first,float *last) {
        float *ptrs[]={first,last};
        CUDA(cudaMemcpy(cd.p,ptrs,sizeof(ptrs),cudaMemcpyHostToDevice));
    };
    destination(c.p,c.p+16);
    cublasOperation_t ta[]={N,T},tb[]={T,N};
    int m[]={4,2},n[]={2,2},k[]={4,2},lda[]={4,2},ldb[]={2,2},ldc[]={4,2},sizes[]={1,1};
    float alpha[]={1,-1},beta[]={0,2};
    auto run=[&](int count=2) {
        return cublasSgemmGroupedBatched(ctx.h,ta,tb,m,n,k,alpha,ad.p,lda,bd.p,ldb,
                                         beta,cd.p,ldc,count,sizes);
    };
    CHECK(run(-1)==bad);
    BLAS(run(0));
    CHECK(cublasSgemmGroupedBatched(nullptr,ta,tb,m,n,k,alpha,ad.p,lda,bd.p,ldb,
          beta,cd.p,ldc,2,sizes)==CUBLAS_STATUS_NOT_INITIALIZED);
    CHECK(cublasSgemmGroupedBatched(ctx.h,ta,tb,m,n,k,nullptr,ad.p,lda,bd.p,ldb,
          beta,cd.p,ldc,2,sizes)==bad);
    Device<int> device_m(std::vector<int>{4,2});
    CHECK(cublasSgemmGroupedBatched(ctx.h,ta,tb,device_m.p,n,k,alpha,ad.p,lda,bd.p,ldb,
          beta,cd.p,ldc,2,sizes)==bad);
    CHECK(cublasSgemmGroupedBatched(ctx.h,ta,tb,m,n,k,alpha,aa.data(),lda,bd.p,ldb,
          beta,cd.p,ldc,2,sizes)==bad);
    CHECK(cublasSgemmGroupedBatched(ctx.h,ta,tb,m,n,k,alpha,ad.p,lda,bd.p,ldb,
          beta,cd.p+1,ldc,2,sizes)==bad);
    BLAS(cublasSetPointerMode(ctx.h,CUBLAS_POINTER_MODE_DEVICE));
    CHECK(run()==no);
    BLAS(cublasSetPointerMode(ctx.h,CUBLAS_POINTER_MODE_HOST));
    cudaStream_t stream{};
    CUDA(cudaStreamCreate(&stream));
    BLAS(cublasSetStream(ctx.h,stream));
    CUDA(cudaStreamDestroy(stream));
    CHECK(run()==bad);
    BLAS(cublasSetStream(ctx.h,nullptr));
    sizes[1]=-1; CHECK(run()==bad);
    sizes[1]=INT_MAX; CHECK(run()==bad);
    sizes[1]=1;
    ta[1]=cublasOperation_t(3); CHECK(run()==bad);
    ta[1]=T;
    k[1]=-1; CHECK(run()==bad);
    k[1]=2;
    lda[1]=1; CHECK(run()==bad);
    lda[1]=2;
    ldc[1]=1; CHECK(run()==bad);
    ldc[1]=2;
    destination(c.p,c.p+61); CHECK(run()==bad);  // short final C
    destination(c.p,c.p+7); CHECK(run()==bad);   // partially overlapping C
    destination(c.p+1,c.p); CHECK(run()==bad);   // decreasing addresses
    destination(c.p,a.p+8); CHECK(run()==bad);   // C[1] overlaps A[0]
    destination(c.p,reinterpret_cast<float*>(ad.p));
    CHECK(run()==bad);  // C[1] would overwrite the pointer array
    alpha[0]=0.f;
    destination(b.p+16,c.p); CHECK(run()==bad);  // inactive C[0] overlaps B[1]
    destination(c.p,c.p+16);
    const float *short_input[]={a.p,a.p+63};
    CUDA(cudaMemcpy(ad.p,short_input,sizeof(short_input),cudaMemcpyHostToDevice));
    CHECK(run()==bad);
    CUDA(cudaMemcpy(ad.p,aa.data(),sizeof(short_input),cudaMemcpyHostToDevice));

    // GroupedEx requires compatible types, host FP32 scalars and aligned storage.
    Device<half> x(64),y(64),z(std::vector<half>(64,half(7.f)));
    Device<const void*> ax(std::vector<const void*>{x.p,x.p+17}),
                        by(std::vector<const void*>{y.p,y.p+16});
    Device<void*> cz(std::vector<void*>{z.p,z.p+16});
    auto ex=[&](cudaDataType_t t,cublasComputeType_t compute) {
        return cublasGemmGroupedBatchedEx(ctx.h,ta,tb,m,n,k,alpha,ax.p,H,lda,by.p,H,ldb,
                                          beta,cz.p,t,ldc,2,sizes,compute);
    };
    CHECK(ex(BF,ACC)==no);
    CHECK(ex(F,ACC)==bad); // same input alignment rule with a wide output
    CHECK(ex(H,CUBLAS_COMPUTE_16F)==no);
    CHECK(ex(H,ACC)==bad);  // K=2 requires four-byte aligned data
    const half one(1),zero(0);
    CHECK(cublasHgemmStridedBatched(ctx.h,N,N,2,2,2,&one,x.p,2,-1,y.p,2,4,
                                    &zero,z.p,2,4,2)==bad);
    BLAS(cublasSetPointerMode(ctx.h,CUBLAS_POINTER_MODE_DEVICE));
    Device<half> scales(std::vector<half>{one,zero});
    CHECK(cublasHgemm(ctx.h,N,N,2,2,2,&one,x.p,2,y.p,2,scales.p+1,z.p,2)==bad);
    CHECK(cublasHgemm(ctx.h,N,N,2,2,2,scales.p,x.p,2,y.p,2,scales.p+2,z.p,2)==bad);
    CHECK(cublasHgemm(ctx.h,N,N,2,2,2,scales.p,x.p,2,y.p,2,z.p+3,z.p,2)==bad);
    BLAS(cublasSetPointerMode(ctx.h,CUBLAS_POINTER_MODE_HOST));
    CHECK(c.read()==unchanged);
    for (auto el:z.read()) CHECK(float(el)==7.f);

    // Zero products scale C without dereferencing unused inputs.
    k[0]=0; alpha[0]=1.f; alpha[1]=0.f;
    BLAS(cublasSgemmGroupedBatched(ctx.h,ta,tb,m,n,k,alpha,nullptr,lda,nullptr,ldb,
                                   beta,cd.p,ldc,2,sizes));
    const auto result=c.read();
    for (int i=0; i<64; ++i)
        CHECK(result[i]==(i<8 ? 0.f : (i>=16 && i<20) ? 19.f : 9.5f));
    BLAS(cublasHgemm(ctx.h,N,N,2,2,0,nullptr,nullptr,2,nullptr,1,&zero,z.p,2));
    const auto zeros=z.read();
    for (int i=0; i<64; ++i) CHECK(float(zeros[i])==(i<4 ? 0.f : 7.f));
    CHECK(!ctx.stats().mm_calls && !ctx.stats().bmm_calls);
    std::puts("Grouped GEMM validation and zero-product checks passed");
}

#ifdef CPU_TEST_ONLY
extern "C" void mock_blas_fail_submit(int nth);
void failure_checks() {
    // Zero-row groups consume matrix pointer slots without reading them.
    // Two shared products, two distinct products, then a single product.
    const cublasOperation_t op[]={N,N,N,N};
    const int m[]={2,0,2,2},dims[]={2,2,2,2},sizes[]={2,1,2,1};
    const float alpha[]={1,1,1,1},beta[]={0,0,0,0};
    Device<float> a(std::vector<float>(12,1)),b(std::vector<float>(8,2)),
                  c(std::vector<float>(20,-1));
    Device<const float*> ad(std::vector<const float*>{a.p,a.p,nullptr,a.p+4,a.p+8,a.p});
    Device<const float*> bd(std::vector<const float*>{b.p,b.p,nullptr,b.p,b.p+4,b.p});
    Device<float*> cd(std::vector<float*>{c.p,c.p+4,nullptr,c.p+8,c.p+12,c.p+16});
    Handle ctx;
    auto run=[&] {
        return cublasSgemmGroupedBatched(ctx.h,op,op,m,dims,dims,alpha,ad.p,dims,bd.p,
                                          dims,beta,cd.p,dims,4,sizes);
    };
    mock_blas_fail_submit(1);
    CHECK(run()==CUBLAS_STATUS_EXECUTION_FAILED);
    for (auto value:c.read()) CHECK(value==-1.f);
    CHECK(!ctx.stats().mm_calls && !ctx.stats().bmm_calls);
    mock_blas_fail_submit(2);
    CHECK(run()==CUBLAS_STATUS_EXECUTION_FAILED);
    const auto partial=c.read();
    for (int i=0; i<20; ++i) CHECK(partial[i]==(i<8 ? 4.f : -1.f));
    CHECK(ctx.stats().mm_calls==1 && !ctx.stats().bmm_calls);
    BLAS(run());
    for (auto value:c.read()) CHECK(value==4.f);
    CHECK(ctx.stats().mm_calls==3 && ctx.stats().bmm_calls==1);
    std::puts("Grouped GEMM failure propagation and empty groups passed");
}
#endif

// Time only the API calls. Use distinct C arrays to check both paths after
// the final timed iteration. All descriptors and staging inputs are prepared.
void benchmark(bool shared) {
    constexpr int batch=8,stride=16384,samples=11;
    const int m[]={64,128},n[]={64,32},k[]={128,64},sizes[]={4,4};
    const int lda[]={131,131},ldb[]={130,34},ldc[]={65,129};
    const cublasOperation_t ta[]={T,N},tb[]={N,T};
    const float alpha[]={1.f,-.75f},beta[]={0.f,0.f};
    auto a=values<float>(batch*stride,17),b=values<float>(batch*stride,25),
         c=values<float>(batch*stride,111);
    Device<float> da(a),db(b);
    std::vector<const float*> aa,bb;
    Reference<float> ref(c);
    for (int i=0; i<batch; ++i) {
        const int g=i/4,x=(shared ? g : i)*stride,y=(batch-1-i)*stride;
        aa.push_back(da.p+x);
        bb.push_back(db.p+y);
        ref.add(ta[g],tb[g],m[g],n[g],k[g],alpha[g],a.data()+x,lda[g],
                b.data()+y,ldb[g],beta[g],c,i*stride,ldc[g]);
    }
    Device<float> loop(c),grouped(c);
    std::vector<float*> cc;
    for (int i=0; i<batch; ++i) cc.push_back(grouped.p+i*stride);
    Device<const float*> ad(aa),bd(bb);
    Device<float*> cd(cc);
    using Clock=std::chrono::steady_clock;
    std::vector<double> elapsed[2];
    uint64_t uploaded[2]{};
    Handle ctx;
    for (int j=-1; j<samples; ++j) for (int slot=0; slot<2; ++slot) {
        const int mode=(j+1+slot)%2;
        const auto before=ctx.stats();
        const auto start=Clock::now();
        if (mode) {
            BLAS(cublasSgemmGroupedBatched(ctx.h,ta,tb,m,n,k,alpha,ad.p,lda,bd.p,ldb,
                                           beta,cd.p,ldc,2,sizes));
        } else {
            for (int i=0; i<batch; ++i) {
                const int g=i/4;
                BLAS(cublasSgemm(ctx.h,ta[g],tb[g],m[g],n[g],k[g],alpha+g,aa[i],
                                  lda[g],bb[i],ldb[g],beta+g,loop.p+i*stride,ldc[g]));
            }
        }
        const auto stop=Clock::now();
        const auto after=ctx.stats();
        CHECK(after.mm_calls-before.mm_calls==unsigned(mode ? shared ? 2 : 0 : batch));
        CHECK(after.bmm_calls-before.bmm_calls==unsigned(mode && !shared ? 2 : 0));
        CHECK(after.downloaded-before.downloaded==4ull*batch*4096);
        uploaded[mode]=after.uploaded-before.uploaded;
        if (j>=0) elapsed[mode].push_back(std::chrono::duration<double,std::micro>(stop-start).count());
    }
    for (auto &v:elapsed) std::sort(v.begin(),v.end());
    const double seq=elapsed[0][samples/2],multi=elapsed[1][samples/2];
    const double error=std::max(ref.check(loop,stride),ref.check(grouped,stride));
    std::printf("Grouped benchmark shared=%d products=%d groups=2 samples=%d cache_mib=0 "
                "loop_us=%.3f grouped_us=%.3f ratio=%.4f loop_upload=%llu grouped_upload=%llu "
                "max_relative_L2=%.9g\n",shared,batch,samples,seq,multi,seq/multi,
                (unsigned long long)uploaded[0],(unsigned long long)uploaded[1],error);
}
} // namespace

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    CHECK(argc==1 || (argc==2 && !std::strcmp(argv[1],"--bench")));
    validation();
    groups<float,true>("S");
    groups<float>("Ex32F");
    groups<half>("Ex16F");
    groups<nv_bfloat16>("Ex16BF");
    half_calls(64,32,128);
#ifdef CPU_TEST_ONLY
    failure_checks();
    groups<float,true>("S",true);
    groups<float>("Ex32F",true);
    groups<half>("Ex16F",true);
    groups<nv_bfloat16>("Ex16BF",true);
    half_calls(7,5,13);
    half_calls(1,3,5);
#endif
    if (argc==2) {
        benchmark(true);
        benchmark(false);
    }
    std::puts("Grouped GEMM and Hgemm checks passed");
}
