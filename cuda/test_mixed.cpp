// Shared right operands, interleaved attention outputs and mixed residuals.
#include "test_gemm_support.h"
#include "test_lt_support.h"
#include <chrono>
#include <climits>

namespace {
constexpr auto bad=CUBLAS_STATUS_INVALID_VALUE, no=CUBLAS_STATUS_NOT_SUPPORTED;
#ifdef CPU_TEST_ONLY
constexpr int m=17,n=23,k=37;
#else
constexpr int m=64,n=96,k=128;
#endif
constexpr int heads=4;

template<class In> void grouped(const char *name) {
    // One group can use a shared B, the other needs a full BMM.
    constexpr int stride=16384,count=6;
    const cublasOperation_t ta[]={N,X},tb[]={T,N};
    const int rows[]={64,128},cols[]={96,32},inner[]={128,64},sizes[]={4,2};
    const int lda[]={67,65},ldb[]={98,66},ldc[]={66,129};
    const float alpha[]={.75f,-.5f},beta[]={-.125f,0};
    const auto a=values<In>(count*stride,7),b=values<In>(3*stride,27);
    auto c=values<float>(count*stride,70);
    Device<In> da(a),db(b);
    Reference<float> ref(c);
    std::vector<const void *> ap,bp;
    std::vector<int> offsets;
    for (int i=0; i<count; ++i) {
        const int g=i>=sizes[0],x=i*stride,y=g ? (i-3)*stride : 0,z=(count-i-1)*stride+1;
        ap.push_back(da.p+x);
        bp.push_back(db.p+y);
        offsets.push_back(z);
        ref.add(ta[g],tb[g],rows[g],cols[g],inner[g],alpha[g],a.data()+x,lda[g],
                b.data()+y,ldb[g],beta[g],c,z,ldc[g]);
    }
    Device<float> dc(c);
    std::vector<void *> cp;
    for (int z:offsets) cp.push_back(dc.p+z);
    Device<const void *> left(ap),right(bp);
    Device<void *> dest(cp);
    Handle ctx;
    auto submit=[&](cudaDataType_t type) {
        return cublasGemmGroupedBatchedEx(ctx.h,ta,tb,rows,cols,inner,alpha,left.p,dtype<In>(),lda,
                right.p,dtype<In>(),ldb,beta,dest.p,type,ldc,2,sizes,ACC);
    };
    CHECK(submit(dtype<In>()==H ? BF : H)==no);
    // Validate FP32 byte extents on the final group before writing the first.
    auto *short_c=dc.p+dc.count-4096;
    CUDA(cudaMemcpy(dest.p+count-1,&short_c,sizeof(short_c),cudaMemcpyHostToDevice));
    CHECK(submit(F)==bad);
    CHECK(!ctx.stats().mm_calls && !ctx.stats().bmm_calls);
    CHECK(!std::memcmp(dc.read().data(),c.data(),c.size()*sizeof(float)));
    CUDA(cudaMemcpy(dest.p+count-1,&cp.back(),sizeof(void *),cudaMemcpyHostToDevice));
    BLAS(submit(F));
    const auto stats=ctx.stats();
    CHECK(stats.mm_calls==1 && stats.bmm_calls==1);
    CHECK(stats.downloaded==(4*64*96+2*128*32)*4);
    CHECK(da.read()==a && db.read()==b);
    std::printf("GroupedEx %s -> FP32 groups=2 products=6 mm=1 bmm=1 max_relative_L2=%.9g\n",
                name,ref.check(dc,stride));
}

template<class In,class Out>
double interleaved(cublasOperation_t ta,cublasOperation_t tb,bool pointers,bool shared) {
    const int lda=(ta==N ? m : k)+3,ldb=(tb==N ? k : n)+1;
    const int sa=lda*(ta==N ? k : m),sb=ldb*(tb==N ? n : k),sc=m+1;
    const int ldc=heads*sc+2;
    const float alpha=.5f,beta=-.125f;
    const auto a=values<In>(sa*heads,17),b=values<In>(sb*(shared ? 1 : heads),31);
    auto c=values<Out>(ldc*n+6,100);
    Device<In> da(a),db(b);
    Reference<Out> ref(c);
    Handle ctx;
    std::vector<const void *> ap,bp;
    std::vector<int> offsets;
    for (int q=0;q<heads;++q) {
        const int x=q*sa,y=shared ? 0 : q*sb,z=3+sc*(pointers ? (q+2)%heads : q);
        ap.push_back(da.p+x);
        bp.push_back(db.p+y);
        offsets.push_back(z);
        ref.add(ta,tb,m,n,k,alpha,a.data()+x,lda,b.data()+y,ldb,beta,c,z,ldc);
    }
    Device<Out> dc(c);
    if (pointers) {
        std::vector<void *> cp;
        for (int z:offsets) cp.push_back(dc.p+z);
        Device<const void *> left(ap),right(bp);
        Device<void *> dest(cp);
        BLAS(cublasGemmBatchedEx(ctx.h,ta,tb,m,n,k,&alpha,left.p,dtype<In>(),lda,
             right.p,dtype<In>(),ldb,&beta,dest.p,dtype<Out>(),ldc,heads,ACC,ALGO));
    } else {
        BLAS(cublasGemmStridedBatchedEx(ctx.h,ta,tb,m,n,k,&alpha,da.p,dtype<In>(),lda,sa,
             db.p,dtype<In>(),ldb,shared ? 0 : sb,&beta,dc.p+3,dtype<Out>(),ldc,sc,heads,ACC,ALGO));
    }
    const auto stats=ctx.stats();
    CHECK(stats.mm_calls==unsigned(shared) && stats.bmm_calls==unsigned(!shared));
    CHECK(stats.downloaded==heads*m*n*4);
    return ref.check(dc,int(dc.count));
}

template<class In,class Residual,class Out>
double lt_case(cublasOperation_t tc,bool row_c,bool row_d,bool share_b,bool share_c,bool vector) {
    Light lt;
    Matrix a(dtype<In>(),m,k,true,1,share_b ? heads : 1);
    Matrix b(dtype<In>(),n,k,false,3,share_b ? 1 : heads);
    Matrix c(dtype<Residual>(),tc==N ? m : n,tc==N ? n : m,row_c,2,share_c ? 1 : heads,vector);
    const int pitch=(row_d ? n : m)+1;
    Matrix d(dtype<Out>(),m,n,row_d,pitch*(heads-1)+2,heads);
    d.stride=pitch;
    d.set(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,d.stride);
    const auto left=values<In>(a.elements(),44),right=values<In>(b.elements(),55);
    const auto prior=values<Residual>(c.elements(),66);
    const auto bias=values<float>(heads*m,77);
    const auto output=values<Out>(d.ld*(row_d ? m : n),101);
    const float alpha=.75f,beta=-.5f;
    Reference<Out> ref(output);
    for (int q=0;q<heads;++q) for (int j=0;j<n;++j) for (int i=0;i<m;++i) {
        double sum=0;
        for (int l=0;l<k;++l)
            sum+=double(float(left[a(share_b ? q : 0,i,l)]))*float(right[b(share_b ? 0 : q,j,l)]);
        const size_t z=d(q,i,j),u=c(share_c ? 0 : q,tc==N ? i : j,tc==N ? j : i);
        CHECK(!ref.used[z]);
        ref.used[z]=1;
        ref.output[z]=std::max(0.,alpha*sum+beta*float(prior[u])+bias[q*m+i]);
    }
    Device<In> da(left),db(right);
    Device<Residual> dc(prior);
    Device<Out> dd(output);
    Device<float> dv(bias);
    lt.set(CUBLASLT_MATMUL_DESC_TRANSB,X);
    lt.set(CUBLASLT_MATMUL_DESC_TRANSC,tc);
    lt.set(CUBLASLT_MATMUL_DESC_EPILOGUE,CUBLASLT_EPILOGUE_RELU_BIAS);
    lt.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER,dv.p);
    lt.set(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,F);
    lt.set(CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE,int64_t(m));
    cublasOperation_t readback{};
    BLAS(cublasLtMatmulDescGetAttribute(lt.op,CUBLASLT_MATMUL_DESC_TRANSC,&readback,sizeof(readback),nullptr));
    CHECK(readback==tc);
    cudaStream_t stream{};
    CUDA(cudaStreamCreate(&stream));
    cublasLtMatmulHeuristicResult_t candidate{};
    int returned=0;
    BLAS(cublasLtMatmulAlgoGetHeuristicForStream(lt.h,lt.op,a.desc,b.desc,c.desc,d.desc,lt.pref,
                                                 1,&candidate,&returned,stream));
    CHECK(returned==1);
    BLAS(cublasLtMatmulAlgoCheckForStream(lt.h,lt.op,a.desc,b.desc,c.desc,d.desc,
                                           &candidate.algo,&candidate,stream));
    BLAS(cublasLtMatmul(lt.h,lt.op,&alpha,da.p,a.desc,db.p,b.desc,&beta,dc.p,c.desc,dd.p,d.desc,
                        &candidate.algo,nullptr,0,stream));
    CUDA(cudaStreamDestroy(stream));
    CHECK(da.read()==left && db.read()==right && dc.read()==prior);
    return ref.check(dd,int(dd.count));
}

void mixed() {
    int products=0,residuals=0;
    double worst_f=0,worst_h=0,worst_bf=0,worst_lt=0;
    auto test=[&](bool p,bool share,cublasOperation_t ta,cublasOperation_t tb) {
        worst_f=std::max(worst_f,interleaved<half,float>(ta,tb,p,share));
        worst_h=std::max(worst_h,interleaved<half,half>(tb,ta,!p,share));
        worst_bf=std::max(worst_bf,interleaved<nv_bfloat16,nv_bfloat16>(ta,tb,p,share));
        products+=3;
    };
    test(true,true,N,T);
    test(false,true,T,N);
    test(true,false,T,T);
    test(false,false,N,N);
    auto residual=[&](cublasOperation_t tc,bool rc,bool rd,bool sb,bool sc,bool vec) {
        worst_lt=std::max(worst_lt,lt_case<half,half,float>(tc,rc,rd,sb,sc,vec));
        worst_lt=std::max(worst_lt,lt_case<nv_bfloat16,float,nv_bfloat16>(tc,rc,rd,sb,sc,vec));
        residuals+=2;
    };
    residual(N,true,false,true,true,false);
    residual(T,false,true,true,false,false);
    residual(X,true,true,false,true,true);
    residual(T,false,false,false,false,true);
#ifdef CPU_TEST_ONLY
    for (auto ta:{N,T,X}) for (auto tb:{N,T,X})
        for (bool p:{false,true}) for (bool shared:{false,true}) test(p,shared,ta,tb);
    for (auto tc:{N,T,X}) for (int mask=0;mask<32;++mask)
        residual(tc,mask&1,mask&2,mask&4,mask&8,mask&16);
#endif
    std::printf("Interleaved matrix batch=%d shape=%dx%dx%d cases=%d max_relative_L2 "
                "FP32=%.9g FP16=%.9g BF16=%.9g\n",heads,m,n,k,products,worst_f,worst_h,worst_bf);
    std::printf("Lt mixed residual, order, transpose, broadcast, bias+ReLU cases=%d max_relative_L2=%.9g\n",
                residuals,worst_lt);
}

void validation() {
    Light ctx;
    Matrix a(H,4,8,false,0,1),b(H,8,4,false,0,3),c(H,4,4,false,0,3),d(F,4,4,false,0,3);
    cublasLtMatmulHeuristicResult_t candidate{};
    int returned=-1;
    auto query=[&](cudaStream_t stream=nullptr) {
        return cublasLtMatmulAlgoGetHeuristicForStream(ctx.h,ctx.op,a.desc,b.desc,c.desc,d.desc,
                                              ctx.pref,1,&candidate,&returned,stream);
    };
    auto check=[&](const cublasLtMatmulAlgo_t *algo,cudaStream_t stream=nullptr) {
        return cublasLtMatmulAlgoCheckForStream(ctx.h,ctx.op,a.desc,b.desc,c.desc,d.desc,
                                               algo,&candidate,stream);
    };
    BLAS(query());
    CHECK(returned==1);
    const auto saved=candidate.algo;
    cublasLtMatmulAlgo_t unknown{};
    CHECK(check(nullptr)==bad && check(&unknown)==no);
    CHECK(candidate.algo.tag==saved.tag && candidate.state==no);
    candidate.algo=unknown;
    BLAS(cublasLtMatmulAlgoCheck(ctx.h,ctx.op,a.desc,b.desc,c.desc,d.desc,&saved,&candidate));
    CHECK(candidate.algo.tag==unknown.tag && !candidate.workspaceSize && !candidate.state);
    Device<cublasLtMatmulAlgo_t> staged(1);
    CHECK(check(staged.p)==bad);
    cudaStream_t s{};
    CUDA(cudaStreamCreate(&s));
    CUDA(cudaStreamDestroy(s));
    CHECK(query(s)==bad && !returned && check(&saved,s)==bad);
    a.set(CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,2);
    CHECK(check(&saved)==bad);
    a.set(CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,1);
    b.set(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,INT64_MAX);
    CHECK(query()==bad);
    b.set(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,b.stride);
    c.set(CUBLASLT_MATRIX_LAYOUT_TYPE,BF);
    CHECK(query()==no);
    c.set(CUBLASLT_MATRIX_LAYOUT_TYPE,H);
    c.set(CUBLASLT_MATRIX_LAYOUT_COLS,uint64_t(5));
    CHECK(query()==bad);
    c.set(CUBLASLT_MATRIX_LAYOUT_COLS,uint64_t(4));
    c.set(CUBLASLT_MATRIX_LAYOUT_ROWS,uint64_t(3));
    CHECK(query()==bad);
    c.set(CUBLASLT_MATRIX_LAYOUT_ROWS,uint64_t(4));
    const uint64_t huge=UINT64_MAX;
    CHECK(cublasLtMatrixLayoutSetAttribute(c.desc,CUBLASLT_MATRIX_LAYOUT_ROWS,&huge,sizeof(huge))==bad);
    d.set(CUBLASLT_MATRIX_LAYOUT_LD,int64_t(12));
    d.set(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,int64_t(6));
    CHECK(query()==bad); // batches zero and two collide on different columns
    d.set(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,int64_t(4));
    BLAS(query());
    d.set(CUBLASLT_MATRIX_LAYOUT_LD,d.ld);
    d.set(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,d.stride);
    const float zero=0,one=1;
    Device<half> short_c(c.elements()-1);
    Device<float> out(std::vector<float>(d.elements(),67.f));
    auto inactive=[&](void *prior) {
        return cublasLtMatmul(ctx.h,ctx.op,&zero,nullptr,a.desc,nullptr,b.desc,&one,prior,c.desc,
                              out.p,d.desc,nullptr,nullptr,0,nullptr);
    };
    CHECK(inactive(short_c.p)==bad && inactive(out.p)==bad);
    c.set(CUBLASLT_MATRIX_LAYOUT_TYPE,F);
    c.set(CUBLASLT_MATRIX_LAYOUT_ORDER,CUBLASLT_ORDER_ROW);
    CHECK(inactive(out.p)==bad);
    c.set(CUBLASLT_MATRIX_LAYOUT_ORDER,CUBLASLT_ORDER_COL);
    ctx.set(CUBLASLT_MATMUL_DESC_TRANSC,T);
    CHECK(inactive(out.p)==bad);
    ctx.set(CUBLASLT_MATMUL_DESC_TRANSC,N);
    c.set(CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,1);
    CHECK(inactive(out.p)==bad);
    for (auto x:out.read()) CHECK(x==67.f);
    std::puts("Lt shape, type, stream, algorithm, alias and overflow checks passed");
}

#ifdef CPU_TEST_ONLY
extern "C" void mock_blas_fail_submit(int nth);
extern "C" void mock_blas_pack(const void *,int,int,int,bool,cudaDataType_t,float *);

template<class In> void packing() {
    for (bool trans:{true,false}) for (int padding:{0,3}) {
        // Offset by one and stop at the very last input cell. The odd
        // dimensions exercise both tails and all 65536 half/bfloat codes.
        constexpr int rows=259,inner=257;
        const int ld=(trans ? rows : inner)+padding;
        std::vector<In> src(1+ld*((trans ? inner : rows)-1)+(trans ? rows : inner));
        std::vector<float> expected(rows*inner),out(rows*inner+2,-72);
        for (int i=0;i<rows;++i) for (int j=0;j<inner;++j) {
            const int pos=1+(trans ? j*ld+i : i*ld+j);
            const uint32_t index=i*inner+j;
            if constexpr (sizeof(In)==2) src[pos].bits=uint16_t(index);
            else if constexpr (sizeof(In)==1) src[pos]=int8_t(index%256-128);
            else {
                const uint32_t bits=index*2654435761u;
                std::memcpy(&src[pos],&bits,sizeof(bits));
            }
            expected[index]=float(src[pos]);
        }
        mock_blas_pack(src.data()+1,rows,inner,ld,trans,dtype<In>(),out.data()+1);
        CHECK(out.front()==-72 && out.back()==-72);
        CHECK(!std::memcmp(expected.data(),out.data()+1,expected.size()*sizeof(float)));
    }
}

void cache_and_failure() {
    constexpr int sa=m*k,sc=m*n;
    const auto a=values<half>(sa*heads,45);
    auto b=values<half>(k*n,40);
    Device<half> da(a),db(b);
    Device<float> dc(std::vector<float>(sc*heads,56));
    Handle ctx(1);
    const float one=1,zero=0;
    auto run=[&] {
        return cublasGemmStridedBatchedEx(ctx.h,N,N,m,n,k,&one,da.p,H,m,sa,db.p,H,k,0,
                                          &zero,dc.p,F,m,sc,heads,ACC,ALGO);
    };
    mock_blas_fail_submit(1);
    CHECK(run()==CUBLAS_STATUS_EXECUTION_FAILED);
    for (auto x:dc.read()) CHECK(x==56.f);
    CHECK(!ctx.stats().mm_calls && !ctx.stats().bmm_calls);
    BLAS(run());
    const auto first=dc.read();
    const auto cold=ctx.stats();
    BLAS(run());
    CHECK(first==dc.read());
    const auto warm=ctx.stats();
    CHECK(warm.hits==1 && warm.uploaded-cold.uploaded==heads*sa*sizeof(float));
    b[0]=half(2.f);
    CUDA(cudaMemcpy(db.p,b.data(),sizeof(half),cudaMemcpyHostToDevice));
    BLAS(run());
    const auto final=ctx.stats();
    CHECK(final.mm_calls==3 && final.hits==1 && final.uploaded-warm.uploaded==cold.uploaded);
    CHECK(first!=dc.read());
    auto c=std::vector<float>(sc*heads);
    Reference<float> ref(c);
    for (int h=0;h<heads;++h)
        ref.add(N,N,m,n,k,one,a.data()+h*sa,m,b.data(),k,zero,c,h*sc,m);
    ref.check(dc,sc);
    std::puts("Shared right GEMM failure propagation, cache reuse and mutation checks passed");
}

void addresses() {
    // A literal set of occupied output cells is the reference for both
    // constant strides and arbitrary, potentially unsorted pointer lists.
    Handle ctx;
    Device<float> dest(std::vector<float>(512,75));
    Device<float *> array(7);
    unsigned seed=13;
    auto next=[&](int limit) { seed=1664525u*seed+1013904223u; return int((seed>>8)%limit); };
    const float zero=0,one=1;
    int accepted=0,rejected=0;
    for (int ld=1;ld<=15;++ld) for (int rows=1;rows<=ld;++rows)
        for (int step=0;step<48;++step) for (int count=2;count<=7;++count)
            for (bool ptr:{false,true}) {
                const int cols=1+next(8);
                bool occupied[512]{},collision=false;
                float *p[7]{};
                for (int q=0;q<count;++q) {
                    const int start=ptr ? next(160) : step*q;
                    p[q]=dest.p+start;
                    for (int j=0;j<cols;++j) for (int i=0;i<rows;++i) {
                        auto &slot=occupied[start+j*ld+i];
                        if (slot) collision=true;
                        slot=true;
                    }
                }
                cublasStatus_t rc;
                if (ptr) {
                    CUDA(cudaMemcpy(array.p,p,count*sizeof(float *),cudaMemcpyHostToDevice));
                    rc=cublasSgemmBatched(ctx.h,N,N,rows,cols,1,&zero,nullptr,rows,nullptr,1,
                                          &one,array.p,ld,count);
                } else {
                    rc=cublasSgemmStridedBatched(ctx.h,N,N,rows,cols,1,&zero,nullptr,rows,0,
                                                  nullptr,1,0,&one,dest.p,ld,step,count);
                }
                CHECK(rc==(collision ? bad : CUBLAS_STATUS_SUCCESS));
                ++(collision ? rejected : accepted);
            }
    Device<float> right(std::vector<float>(32,2));
    // A[0] collides with C[3], and then A[3] collides with C[0].
    for (auto first:{0,24}) {
        const int out=24-first;
        CHECK(cublasSgemmStridedBatched(ctx.h,N,N,2,2,2,&one,dest.p+first,2,8,
                                        right.p,2,8,&zero,dest.p+out,2,8,4)==bad);
    }
    CHECK(cublasSgemmStridedBatched(ctx.h,N,N,2,2,2,&one,dest.p+32,2,8,
                                    right.p,2,8,&zero,dest.p,2,LLONG_MAX,4)==bad);
    CHECK(!ctx.stats().mm_calls && !ctx.stats().bmm_calls);
    for (auto x:dest.read()) CHECK(x==75);
    std::printf("Interleaved exact output overlap accepted=%d rejected=%d\n",accepted,rejected);
}
#endif

template<class In> void benchmark(const char *name,cublasOperation_t ta) {
    constexpr int batch=8,rows=64,cols=64,inner=128,sa=rows*inner,sb=cols*inner,sc=rows*cols;
    constexpr int samples=11;
    const int lda=ta==N ? rows : inner;
    const float alpha=1,beta=0;
    Handle ctx;
    const auto a=values<In>(sa*batch,123);
    auto b=values<In>(sb*batch,18);
    for (int i=1;i<batch;++i) std::copy_n(b.data(),sb,b.data()+i*sb);
    auto c=std::vector<float>(sc*batch);
    Reference<float> ref(c);
    for (int q=0;q<batch;++q)
        ref.add(ta,N,rows,cols,inner,alpha,a.data()+q*sa,lda,b.data(),inner,beta,c,q*sc,rows);
    Device<In> da(a),db(b);
    Device<float> baseline(c),merged(c);
    std::vector<double> us[2];
    unsigned long long uploaded[2]{};
    for (int trial=-1;trial<samples;++trial) for (int pass=0;pass<2;++pass) {
        const bool shared=(trial+pass+1)%2;
        auto *dest=shared ? merged.p : baseline.p;
        const auto before=ctx.stats();
        auto start=std::chrono::steady_clock::now();
        BLAS(cublasGemmStridedBatchedEx(ctx.h,ta,N,rows,cols,inner,&alpha,da.p,dtype<In>(),lda,sa,
             db.p,dtype<In>(),inner,shared ? 0 : sb,&beta,dest,F,rows,sc,batch,ACC,ALGO));
        const auto end=std::chrono::steady_clock::now();
        const auto after=ctx.stats();
        CHECK(after.mm_calls-before.mm_calls==unsigned(shared));
        CHECK(after.bmm_calls-before.bmm_calls==unsigned(!shared));
        CHECK(after.downloaded-before.downloaded==batch*sc*4);
        uploaded[shared]=after.uploaded-before.uploaded;
        if (trial>=0) us[shared].push_back(std::chrono::duration<double,std::micro>(end-start).count());
    }
    for (auto &v:us) std::sort(v.begin(),v.end());
    const double error=std::max(ref.check(baseline,sc),ref.check(merged,sc));
    CHECK(uploaded[1]<uploaded[0]);
    std::printf("Shared B benchmark %s transA=%d m=%d n=%d k=%d batch=%d samples=%d cache_mib=0 "
                "bmm_us=%.2f merged_us=%.2f speedup=%.3f bmm_upload=%llu merged_upload=%llu "
                "max_relative_L2=%.9g\n",name,int(ta),rows,cols,inner,batch,samples,
                us[0][5],us[1][5],us[0][5]/us[1][5],uploaded[0],uploaded[1],error);
}
} // namespace

int main(int argc,char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    CHECK(argc==1 || (argc==2 && !std::strcmp(argv[1],"--bench")));
    validation();
#ifdef CPU_TEST_ONLY
    packing<half>(); packing<nv_bfloat16>(); packing<float>(); packing<int8_t>();
    std::puts("Packing bitwise checks passed for FP16 BF16 FP32 INT8, padded and odd dimensions");
    addresses();
    cache_and_failure();
#endif
    grouped<half>("FP16");
    grouped<nv_bfloat16>("BF16");
    mixed();
    if (argc==2) {
        benchmark<float>("FP32",N);
        benchmark<nv_bfloat16>("BF16",T);
    }
    std::puts("Mixed GEMM and Lt checks passed");
}
