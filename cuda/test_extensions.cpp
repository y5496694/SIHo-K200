// Same host calls and reference checks in the CPU-only and guarded native tests.
#include "test_support.h"
struct Handle {
    cublasHandle_t h=nullptr;
    Handle() { BLAS(cublasCreate(&h)); }
    Handle(const Handle&)=delete;
    ~Handle() { BLAS(cublasDestroy(h)); }
    k200CudaStats stats() const {
        k200CudaStats out{};
        BLAS(k200CudaGetStats(h,&out));
        return out;
    }
};

void numbers() {
    static_assert(sizeof(half)==2 && sizeof(nv_bfloat16)==2);
    for (unsigned i=0; i<65536; ++i) {
        const auto a=__half2float(__ushort_as_half(i));
        const auto b=__bfloat162float(__ushort_as_bfloat16(i));
        if (std::isnan(a)) CHECK((i&0x7fffu)>0x7c00u);
        else CHECK(__half_as_ushort(__float2half(a))==i);
        if (std::isnan(b)) CHECK((i&0x7fffu)>0x7f80u);
        else CHECK(__bfloat16_as_ushort(__float2bfloat16(b))==i);
    }
    CHECK(__half_as_ushort(__float2half_rn(0x1p-25f))==0);
    CHECK(__half_as_ushort(__float2half_rn(0x1.000002p-25f))==1);
    CHECK(__half_as_ushort(__float2half_rn(0x1.ffcp-15f))==0x400);
    CHECK(__half_as_ushort(__float2half_rn(0x1.002p0f))==0x3c00);
    CHECK(__half_as_ushort(__float2half_rn(0x1.006p0f))==0x3c02);
    CHECK(__half_as_ushort(__float2half_rn(-65520.f))==0xfc00);
    CHECK(__bfloat16_as_ushort(__float2bfloat16_rn(0x1.01p0f))==0x3f80);
    CHECK(__bfloat16_as_ushort(__float2bfloat16_rn(0x1.03p0f))==0x3f82);
    CHECK(std::isnan(__half2float(__float2half(std::nanf("1")))));
    CHECK(std::isnan(__bfloat162float(__float2bfloat16(std::nanf("1")))));
    std::puts("FP16/BF16 all storage encodings and rounding boundaries passed");
}

void runtime_checks() {
    CUDA(cudaGetLastError());
    int n=-1;
    CUDA(cudaGetDeviceCount(&n)); CHECK(n==1);
    CUDA(cudaGetDevice(&n)); CHECK(n==0);
    CUDA(cudaSetDevice(0)); CHECK(cudaSetDevice(1)==cudaErrorInvalidDevice);
    CHECK(cudaPeekAtLastError()==cudaErrorInvalidDevice);
    std::thread thread([] {
        CUDA(cudaPeekAtLastError());
        CHECK(cudaMalloc(nullptr,17)==cudaErrorInvalidValue);
        CHECK(cudaGetLastError()==cudaErrorInvalidValue);
        CUDA(cudaGetLastError());
    });
    thread.join();
    CUDA(cudaDeviceSynchronize());
    CHECK(cudaGetLastError()==cudaErrorInvalidDevice);
    CUDA(cudaPeekAtLastError());
    CHECK(!std::strcmp(cudaGetErrorName(cudaErrorInvalidPitchValue),"cudaErrorInvalidPitchValue"));
    CHECK(!std::strcmp(cublasGetStatusName(CUBLAS_STATUS_NOT_SUPPORTED),"CUBLAS_STATUS_NOT_SUPPORTED"));
    CHECK(*cublasGetStatusString(CUBLAS_STATUS_EXECUTION_FAILED));

    cudaStream_t s=nullptr, other=nullptr;
    CUDA(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    CUDA(cudaStreamCreate(&other));
    unsigned flags=0;
    CUDA(cudaStreamGetFlags(s,&flags)); CHECK(flags==cudaStreamNonBlocking);
    CUDA(cudaStreamGetFlags(nullptr,&flags)); CHECK(flags==0);
    cudaEvent_t start=nullptr,stop=nullptr,untimed=nullptr;
    CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
    CUDA(cudaEventCreateWithFlags(&untimed,cudaEventDisableTiming));
    float ms=-1;
    CHECK(cudaEventElapsedTime(&ms,start,stop)==cudaErrorInvalidResourceHandle);
    CUDA(cudaEventRecord(start,s));
    CUDA(cudaEventRecord(untimed));
    CUDA(cudaStreamWaitEvent(other,start));
    CHECK(cudaStreamWaitEvent(s,start,1)==cudaErrorInvalidValue);

    unsigned char *p=nullptr, *q=nullptr;
    size_t pitch=0;
    constexpr size_t width=29, rows=5;
    CUDA(cudaMallocPitch(&p,&pitch,width,rows)); CHECK(pitch>=width && pitch%256==0);
    CUDA(cudaMallocAsync(&q,pitch*rows,other));
    CUDA(cudaMemsetAsync(p,0x3f,pitch*rows,s));
    CUDA(cudaMemset2DAsync(p+2,pitch,0x0e,width,rows,s));
    CUDA(cudaMemset2D(q,pitch,0x4d,pitch,rows));
    CUDA(cudaMemcpy2DAsync(q+3,pitch,p+2,pitch,width,rows,cudaMemcpyDeviceToDevice,other));
    std::vector<unsigned char> host(pitch*rows,0);
    CUDA(cudaMemcpy2D(host.data(),pitch,q,pitch,pitch,rows,cudaMemcpyDeviceToHost));
    for (size_t i=0; i<host.size(); ++i)
        CHECK(host[i]==(i%pitch>=3 && i%pitch<width+3 ? 0x0e : 0x4d));
    CHECK(cudaMemcpy2D(q,pitch,p,pitch,width,rows+1,cudaMemcpyDefault)==cudaErrorInvalidValue);
    CHECK(cudaMemcpy2D(q,2,p,pitch,width,rows,cudaMemcpyDefault)==cudaErrorInvalidPitchValue);
    CHECK(cudaMemcpy2D(p,pitch,p+1,pitch,width,rows,cudaMemcpyDefault)==cudaErrorInvalidValue);
    CHECK(cudaMemset2D(p,SIZE_MAX,1,2,2)==cudaErrorInvalidPitchValue);
    CHECK(cudaMemset2D(p,pitch,1,2,SIZE_MAX)==cudaErrorInvalidPitchValue);
    CUDA(cudaFreeAsync(q,other));
    CHECK(cudaMallocPitch(&q,&pitch,SIZE_MAX,3)==cudaErrorInvalidValue);
    CHECK(cudaMallocPitch(&q,&pitch,512,SIZE_MAX)==cudaErrorInvalidValue);

    float *pinned=nullptr;
    CHECK(cudaHostAlloc(&pinned,64,cudaHostAllocMapped)==cudaErrorNotSupported);
    auto host_rc=cudaMallocHost(&pinned,64);
    if (host_rc==cudaSuccess) {
        pinned[0]=1.5f;
        CUDA(cudaMemcpyAsync(p,pinned,4,cudaMemcpyHostToDevice,s));
        CHECK(cudaMemcpy(p,pinned,68,cudaMemcpyHostToDevice)==cudaErrorInvalidValue);
        CHECK(cudaFree(pinned)==cudaErrorInvalidDevicePointer);
        CUDA(cudaFreeHost(pinned));
    } else CHECK(host_rc==cudaErrorMemoryAllocation);

    const int a[]={1,2,3,4,5,6,7,8};
    int b[10]={};
    BLAS(cublasSetMatrixAsync(2,3,4,a,3,p,4,s));
    BLAS(cublasGetMatrix(2,3,4,p,4,b,3));
    CHECK(b[0]==1 && b[1]==2 && !b[2] && b[3]==4 && b[4]==5 && !b[5] && b[6]==7 && b[7]==8);
    BLAS(cublasSetVector(3,4,a,2,p,3));
    BLAS(cublasGetVectorAsync(3,4,p,3,b,4,other));
    CHECK(b[0]==1 && b[4]==3 && b[8]==5);
    CHECK(cublasSetMatrix(3,2,4,a,2,p,4)==CUBLAS_STATUS_INVALID_VALUE);
    CHECK(cublasGetVector(2,4,p,-1,b,1)==CUBLAS_STATUS_INVALID_VALUE);
    CUDA(cudaEventRecord(stop,s));
    CUDA(cudaEventSynchronize(stop)); CUDA(cudaEventQuery(start));
    CUDA(cudaEventElapsedTime(&ms,start,stop)); CHECK(ms>=0);
    CHECK(cudaEventElapsedTime(&ms,start,untimed)==cudaErrorInvalidResourceHandle);
    CUDA(cudaStreamSynchronize(s)); CUDA(cudaStreamQuery(other));
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(stop)); CUDA(cudaEventDestroy(untimed));
    CHECK(cudaEventRecord(start,s)==cudaErrorInvalidResourceHandle);
    CHECK(cudaStreamWaitEvent(s,start)==cudaErrorInvalidResourceHandle);
    Handle handle;
    BLAS(cublasSetStream(handle.h,s));
    cudaStream_t saved=nullptr;
    BLAS(cublasGetStream(handle.h,&saved)); CHECK(saved==s);
    CUDA(cudaStreamDestroy(other)); CUDA(cudaStreamDestroy(s));
    CHECK(cudaStreamDestroy(s)==cudaErrorInvalidResourceHandle);
    CHECK(cudaMemcpyAsync(p,a,4,cudaMemcpyHostToDevice,s)==cudaErrorInvalidResourceHandle);
    CHECK(cudaFreeAsync(p,s)==cudaErrorInvalidResourceHandle);
    CHECK(cublasGetStream(handle.h,&saved)==CUBLAS_STATUS_INVALID_VALUE);
    CHECK(cublasSetStream(handle.h,s)==CUBLAS_STATUS_INVALID_VALUE);
    BLAS(cublasSetStream(handle.h,nullptr)); CUDA(cudaFree(p));
    CHECK(cudaGetLastError()==cudaErrorInvalidResourceHandle);
    std::printf("streams, events, TLS errors, pitched copies, vector/matrix transfers passed, mlock=%s\n",
                cudaGetErrorName(host_rc));
}

void reject_bad_submissions() {
    Handle ctx;
    float one=1,zero=0;
    Device<half> a(std::vector<half>(16,1)),b(std::vector<half>(16,2));
    Device<float> c(std::vector<float>(12,23));
    auto simple=[&](const void *pa, void *pc, cudaDataType_t at=H, cudaDataType_t bt=H,
                    cudaDataType_t ct=F, cublasComputeType_t compute=ACC, cublasGemmAlgo_t algo=ALGO) {
        return cublasGemmEx(ctx.h,N,N,2,2,2,&one,pa,at,2,b.p,bt,2,&zero,pc,ct,2,compute,algo);
    };
    constexpr auto bad=CUBLAS_STATUS_INVALID_VALUE, no=CUBLAS_STATUS_NOT_SUPPORTED;
    CHECK(simple(a.p+13,c.p)==bad);
    CHECK(simple(a.p,c.p+9)==bad);
    CHECK(simple(a.p,c.p,H,BF)==no);
    CHECK(simple(a.p,c.p,H,H,BF)==no);
    CHECK(simple(a.p,c.p,H,H,F,CUBLAS_COMPUTE_32F_PEDANTIC)==no);
    CHECK(simple(a.p,c.p,H,H,F,ACC,CUBLAS_GEMM_ALGO0)==no);
    CHECK(simple(a.p,c.p,CUDA_R_64F,CUDA_R_64F,F)==no);
    CHECK(simple(reinterpret_cast<char *>(a.p)+1,c.p)==bad);
    CHECK(simple(a.p,reinterpret_cast<char *>(c.p)+1)==bad);
    CHECK(simple(a.p,a.p,H,H,H)==bad);
    CHECK(simple(&one,c.p)==bad);
    auto strided=[&](long long sa,long long sb,long long sc) {
        return cublasGemmStridedBatchedEx(ctx.h,N,N,2,2,2,&one,a.p,H,2,sa,b.p,H,2,sb,
                                         &zero,c.p,F,2,sc,2,ACC,ALGO);
    };
    CHECK(strided(0,-1,4)==bad);
    CHECK(strided(INT64_MAX,4,4)==bad);
    CHECK(strided(4,4,INT64_MAX)==bad);
    CHECK(strided(4,4,3)==bad);
    Device<const void *> aa(std::vector<const void *>{a.p,c.p}),bb(std::vector<const void *>{b.p,b.p+4});
    Device<void *> cc(std::vector<void *>{c.p,c.p+4});
    auto arrays=[&] {
        return cublasGemmBatchedEx(ctx.h,N,N,2,2,2,&one,aa.p,H,2,bb.p,H,2,&zero,cc.p,F,2,2,ACC,ALGO);
    };
    CHECK(arrays()==bad); // second input overlaps the first output
    const void *last=a.p+4;
    CUDA(cudaMemcpy(aa.p+1,&last,sizeof(last),cudaMemcpyDefault));
    void *metadata=cc.p;
    CUDA(cudaMemcpy(cc.p+1,&metadata,sizeof(metadata),cudaMemcpyDefault));
    CHECK(arrays()==bad); // would overwrite descriptor storage
    for (float v : c.read()) CHECK(v==23);
    CHECK(ctx.stats().mm_calls==0 && ctx.stats().bmm_calls==0);
    BLAS(cublasGemmEx(ctx.h,N,N,2,2,0,nullptr,nullptr,H,2,nullptr,H,1,&zero,a.p,H,2,ACC,ALGO));
    const auto values=a.read();
    for (int i=0;i<16;i++) CHECK(float(values[i])==(i<4 ? 0 : 1));
    CHECK(k200CudaSetWeightCache(ctx.h,513)==bad);
    std::puts("invalid types, extents, aliases, descriptor overlap and overflow rejected before submission");
}

enum class Path { single, strided, arrays, shared };
template<typename In, typename Out>
void exercise(cublasOperation_t ta, cublasOperation_t tb, Path path, int pad=0, bool device_alpha=false) {
    const int m=64,n=64,k=128;
    const bool transa=ta!=N,transb=tb!=N;
    const bool shared=path==Path::shared;
    const int lda=(transa?k:m)+pad,ldb=(transb?n:k)+pad,ldc=m+pad;
    const int sa=lda*(transa?m:k),sb=ldb*(transb?k:n),sc=ldc*n;
    const int count=path==Path::single ? 1 : 4;
    const size_t offset=pad ? 1 : 0;
    const float alpha=pad ? -0.5f : 1.0f,beta=pad ? 0.25f : 0.0f;
    auto a=std::vector<In>(sa*(shared?1:count),21);
    auto b=std::vector<In>(sb*count,34);
    auto c=std::vector<Out>(sc*count+offset,55);
    auto A=[&](int q,int i,int l) -> In& {
        return a[(shared ? 0 : q*sa)+(transa?i*lda+l:l*lda+i)];
    };
    auto B=[&](int q,int l,int j) -> In& {
        return b[q*sb+(transb?l*ldb+j:j*ldb+l)];
    };
    for (int q=0; q<count; ++q) {
        for (int i=0; i<m; ++i)
            for (int l=0; l<k; ++l)
                A(q,i,l)=l==2*i+((i+(shared ? 0 : q))%2) ? (q%2 && !shared ? -1 : 1) : 0;
        for (int j=0; j<n; ++j)
            for (int l=0; l<k; ++l) {
                float v=float((j*3+l+q)%5-2);
                B(q,l,j)=In(dtype<In>()==CUDA_R_8I ? v : 0.5f*v);
            }
        for (int j=0; j<n; ++j)
            for (int i=0; i<m; ++i)
                c[q*sc+offset+j*ldc+i]=beta?float((q+i+j)%7-3):std::numeric_limits<float>::quiet_NaN();
    }
    auto expected=c;
    for (int q=0; q<count; ++q) {
        int bindex=path==Path::arrays ? count-1-q : q;
        for (int j=0; j<n; ++j)
            for (int i=0; i<m; ++i) {
                float sum=0;
                for (int l=0; l<k; ++l) sum+=float(A(q,i,l))*float(B(bindex,l,j));
                const size_t at=q*sc+offset+j*ldc+i;
                expected[at]=alpha*sum+(beta ? beta*float(c[at]) : 0.0f);
            }
    }
    Handle ctx;
    cudaStream_t stream=nullptr;
    CUDA(cudaStreamCreate(&stream)); BLAS(cublasSetStream(ctx.h,stream));
    Device<In> da(a),db(b);
    Device<Out> dc(c);
    Device<float> scalars(std::vector<float>{alpha,beta});
    cublasPointerMode_t mode;
    BLAS(cublasGetPointerMode(ctx.h,&mode)); CHECK(mode==CUBLAS_POINTER_MODE_HOST);
    const float *pa=&alpha,*pb=&beta;
    if (device_alpha) {
        BLAS(cublasSetPointerMode(ctx.h,CUBLAS_POINTER_MODE_DEVICE));
        BLAS(cublasGetPointerMode(ctx.h,&mode)); CHECK(mode==CUBLAS_POINTER_MODE_DEVICE);
        CHECK(cublasGemmEx(ctx.h,ta,tb,m,n,k,pa,da.p,dtype<In>(),lda,db.p,dtype<In>(),ldb,
              pb,dc.p+offset,dtype<Out>(),ldc,ACC,ALGO)==CUBLAS_STATUS_INVALID_VALUE);
        pa=scalars.p; pb=scalars.p+1;
    }
    constexpr auto in=dtype<In>(),out=dtype<Out>();
    switch (path) {
        case Path::single:
            BLAS(cublasGemmEx(ctx.h,ta,tb,m,n,k,pa,da.p,in,lda,db.p,in,ldb,
                          pb,dc.p+offset,out,ldc,CUDA_R_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            break;
        case Path::shared:
        case Path::strided:
            BLAS(cublasGemmStridedBatchedEx(ctx.h,ta,tb,m,n,k,pa,da.p,in,lda,shared?0:sa,
                              db.p,in,ldb,sb,pb,dc.p+offset,out,ldc,sc,count,ACC,ALGO));
            break;
        case Path::arrays: {
            std::vector<const void *> aa,bb;
            std::vector<void *> cc;
            for (int q=0; q<count; ++q) {
                aa.push_back(da.p+q*sa);
                bb.push_back(db.p+(count-1-q)*sb);
                cc.push_back(dc.p+offset+q*sc);
            }
            Device<const void *> dda(aa),ddb(bb);
            Device<void *> ddc(cc);
            BLAS(cublasGemmBatchedEx(ctx.h,ta,tb,m,n,k,pa,dda.p,in,lda,ddb.p,in,ldb,pb,ddc.p,out,
                                     ldc,count,ACC,ALGO));
            break;
        }
    }
    CUDA(cudaStreamSynchronize(stream));
    BLAS(cublasSetStream(ctx.h,nullptr)); CUDA(cudaStreamDestroy(stream));
    c=dc.read();
    double delta=0,gold=0;
    for (size_t i=0; i<c.size(); ++i) {
        const float value=float(c[i]),ref=float(expected[i]);
        CHECK(std::isfinite(value));
        if (i<offset || (i-offset)%ldc>=size_t(m)) CHECK(value==ref);
        else { delta+=double(value-ref)*(value-ref); gold+=double(ref)*ref; }
    }
    const double error=std::sqrt(delta/gold);
    const auto stats=ctx.stats();
    std::printf("GemmEx input=%d output=%d batch=%d op=%d,%d pad=%d ptr=%d mm=%llu bmm=%llu relative_L2=%.8g\n",
        in,out,count,ta,tb,pad,device_alpha,(unsigned long long)stats.mm_calls,
        (unsigned long long)stats.bmm_calls,error);
    // Both packed and scattered batches use one native call.
    const bool batched=path==Path::strided || path==Path::arrays;
    CHECK(stats.mm_calls==unsigned(!batched));
    CHECK(stats.bmm_calls==unsigned(batched));
    CHECK(stats.downloaded==size_t(m)*n*count*4 && stats.uploaded>0);
    CHECK(error<=3e-4);
}

void cache_checks() {
    Handle ctx;
    BLAS(k200CudaSetWeightCache(ctx.h,4));
    constexpr int m=64,n=64,k=128;
    std::vector<half> weights(m*k,0);
    for (int i=0; i<m; ++i) weights[i*k+i]=1;
    Device<half> a(weights),b(std::vector<half>(n*k,1));
    Device<float> c(size_t(m)*n);
    const float alpha=1,beta=0;
    auto compute=[&](float expected) {
        BLAS(cublasSgemmEx(ctx.h,T,N,m,n,k,&alpha,a.p,H,k,b.p,H,k,&beta,c.p,F,m));
        auto y=c.read();
        for (int j=0;j<n;++j)
            for (int i=0;i<m;++i)
                CHECK(std::abs(y[j*m+i]-(i ? 1 : expected))<3e-4f);
        return ctx.stats();
    };
    const auto cold=compute(1),hit=compute(1);
    CHECK(cold.hits==0 && hit.hits>0 && hit.uploaded-cold.uploaded==size_t(n)*k*4);
    CHECK(cold.resident>=size_t(m)*k*4);
    CHECK(k200CudaSetWeightCache(ctx.h,1)==CUBLAS_STATUS_INVALID_VALUE);
    const half value=-1;
    CUDA(cudaMemcpyAsync(a.p,&value,sizeof(value),cudaMemcpyHostToDevice));
    const auto changed=compute(-1),again=compute(-1);
    CHECK(changed.hits==hit.hits && again.hits>changed.hits);
    CHECK(changed.uploaded-hit.uploaded>hit.uploaded-cold.uploaded);
    // Reinterpret the same bytes at the same address under a new layout.
    weights[0]=-1;
    weights[1]=1;
    CUDA(cudaMemcpy(a.p,weights.data(),m*k*2,cudaMemcpyHostToDevice));
    BLAS(cublasSgemmEx(ctx.h,T,N,m,n,k,&alpha,a.p,H,k,b.p,H,k,&beta,c.p,F,m));
    const auto before=ctx.stats();
    BLAS(cublasSgemmEx(ctx.h,N,N,m,n,k,&alpha,a.p,H,m,b.p,H,k,&beta,c.p,F,m));
    const auto after=ctx.stats();
    CHECK(after.hits==before.hits);
    std::printf("weight cache cold=%llu hot=%llu uploaded bytes, hits=%llu, content/layout invalidation passed\n",
                (unsigned long long)cold.uploaded,(unsigned long long)(hit.uploaded-cold.uploaded),
                (unsigned long long)hit.hits);
}

#ifndef CPU_TEST_ONLY
void bench(int budget) {
    constexpr int m=2048,n=8,k=2048,repeats=6;
    Handle ctx;
    BLAS(k200CudaSetWeightCache(ctx.h,budget));
    std::vector<half> weights(m*k,0);
    for (int i=0; i<m; ++i) weights[i*k+i]=1;
    Device<half> a(weights),b(std::vector<half>(n*k,1));
    Device<float> c(size_t(m)*n);
    const float alpha=1,beta=0;
    cudaEvent_t start=nullptr,end=nullptr;
    CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&end));
    auto compute=[&] {
        BLAS(cublasSgemmEx(ctx.h,T,N,m,n,k,&alpha,a.p,H,k,b.p,H,k,&beta,c.p,F,m));
    };
    compute();
    const auto cold=ctx.stats();
    CUDA(cudaEventRecord(start));
    for (int i=0;i<repeats;++i) compute();
    CUDA(cudaEventRecord(end));
    float elapsed=0;
    CUDA(cudaEventElapsedTime(&elapsed,start,end));
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(end));
    const auto final=ctx.stats();
    for (float value : c.read()) CHECK(std::abs(value-1)<3e-4f);
    CHECK(final.mm_calls==repeats+1 && bool(final.hits)==bool(budget));
    std::printf("FP16 weights, FP32 output, m=%d n=%d k=%d cache_mib=%d repeats=%d mean_ms=%.4f uploaded_per_call=%llu hits=%llu\n",
                m,n,k,budget,repeats,elapsed/repeats,
                (unsigned long long)((final.uploaded-cold.uploaded)/repeats),
                (unsigned long long)final.hits);
}
#endif

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    numbers();
    runtime_checks();
    reject_bad_submissions();
    exercise<half,float>(T,N,Path::single);
    exercise<half,half>(N,X,Path::single,3,true);
    exercise<nv_bfloat16,float>(N,N,Path::single,5);
    exercise<nv_bfloat16,nv_bfloat16>(X,T,Path::single,1);
    exercise<int8_t,float>(N,N,Path::single,3);
    exercise<half,float>(T,N,Path::shared);
    exercise<half,half>(T,T,Path::strided,2,true);
    exercise<nv_bfloat16,float>(X,N,Path::arrays,3,true);
    exercise<half,float>(N,N,Path::strided);
    exercise<nv_bfloat16,nv_bfloat16>(N,N,Path::strided);
    exercise<float,float>(N,N,Path::strided);
    cache_checks();
#ifdef CPU_TEST_ONLY
    (void)argc; (void)argv;
    std::puts("extended CUDA host CPU mock checks passed");
#else
    if (argc==2 && !std::strcmp(argv[1],"--bench")) { bench(0); bench(32); }
    std::puts("extended K200 CUDA host checks passed");
#endif
}
