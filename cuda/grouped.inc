// A grouped GEMM has one host descriptor per group and one flat, staged
// pointer array per operand. Validate the *whole* list before any submit.
namespace {
struct Group {
    Product product;
    float scale, prior;
    int first, count;
    std::vector<Job> jobs;
};

cublasStatus_t grouped(cublasContext *ctx, const cublasOperation_t *ta,
        const cublasOperation_t *tb, const int *m, const int *n, const int *k,
        const void *alpha, const int *lda, const int *ldb, const void *beta,
        const int *ldc, int count, const int *sizes, Source source,
        cudaDataType_t input, cudaDataType_t output) {
    constexpr auto bad=CUBLAS_STATUS_INVALID_VALUE;
    if (!ctx) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (ctx->pointer_mode!=CUBLAS_POINTER_MODE_HOST) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (!valid_stream(ctx->stream) || count<0) return bad;
    static_assert(sizeof(cublasOperation_t)==sizeof(int));
    const void *descriptors[]={ta,tb,m,n,k,alpha,lda,ldb,beta,ldc,sizes};
    for (auto ptr:descriptors)
        if (!valid_buffer(ptr,4,size_t(count)*4,Region::host)) return bad;

    try {
        std::vector<Group> groups;
        int total=0;
        bool any=false;
        for (int i=0; i<count; ++i) {
            // Check raw input before converting a possibly invalid enum.
            const auto a=load_at<unsigned>(ta,i), b=load_at<unsigned>(tb,i);
            if (a>CUBLAS_OP_C || b>CUBLAS_OP_C || sizes[i]<0 || sizes[i]>INT_MAX-total)
                return bad;
            const Product p{cublasOperation_t(a),cublasOperation_t(b),m[i],n[i],k[i],
                            lda[i],ldb[i],ldc[i],input,input,output};
            if (!p.valid()) return bad;
            const int first=total;
            total+=sizes[i];  // zero-row groups also occupy pointer slots
            if (!sizes[i] || !p.m || !p.n) continue;
            const float scale=p.k ? load_at<float>(alpha,i) : 0.0f;
            if (!p.fits(scale!=0.0f)) return bad;
            any|=scale!=0.0f;
            groups.push_back({p,scale,load_at<float>(beta,i),first,sizes[i],{}});
        }
        if (groups.empty()) return CUBLAS_STATUS_SUCCESS;
        if (!source.valid(total,any)) return bad;

        // Disjoint intervals have ordered ends even for unlike group shapes.
        std::map<uintptr_t,uintptr_t> outputs;
        auto intersects=[&](const void *ptr,size_t bytes) {
            const auto start=reinterpret_cast<uintptr_t>(ptr);
            auto it=outputs.lower_bound(start+bytes);
            return it!=outputs.begin() && std::prev(it)->second>start;
        };
        for (auto &group:groups) {
            const Product &p=group.product;
            const bool active=group.scale!=0.0f;
            const auto span=p.c_bytes();
            // Grouped 16-bit GEMM has additional K-dependent alignment rules.
            const size_t alignment=input==CUDA_R_32F ? 4 : p.k%8==0 ? 16 : p.k%2==0 ? 4 : 2;
            for (int j=0; j<group.count; ++j) {
                const Job job=source.get(p,group.first+j,active);
                const auto dest=reinterpret_cast<uintptr_t>(job.c);
                if (!p.bounds(job,active) ||
                    source.metadata_overlap(total,any,job,span) || intersects(job.c,span))
                    return bad;
                if (active && ((output!=CUDA_R_32F && dest%alignment) ||
                               reinterpret_cast<uintptr_t>(job.a)%alignment ||
                               reinterpret_cast<uintptr_t>(job.b)%alignment))
                    return bad;
                outputs.emplace(dest,dest+span);
                group.jobs.push_back(job);
            }
        }
        for (const auto &group:groups) if (group.scale!=0.0f) {
            const auto &p=group.product;
            for (const Job &job:group.jobs)
                if (intersects(job.a,p.a_bytes()) || intersects(job.b,p.b_bytes())) return bad;
        }

        if (auto rc=prepare_engine(*ctx,any); rc!=CUBLAS_STATUS_SUCCESS) return rc;
        for (const auto &group:groups) {
            auto rc=group.product.submit(*ctx,group.jobs,group.scale,group.prior);
            if (rc!=CUBLAS_STATUS_SUCCESS) return rc;
        }
        return CUBLAS_STATUS_SUCCESS;
    } catch (const std::bad_alloc &) {
        return CUBLAS_STATUS_ALLOC_FAILED;
    }
}
} // namespace

extern "C" {
cublasStatus_t cublasSgemmGroupedBatched(cublasHandle_t h,
        const cublasOperation_t ta[], const cublasOperation_t tb[],
        const int m[], const int n[], const int k[], const float alpha[],
        const float *const A[], const int lda[], const float *const B[], const int ldb[],
        const float beta[], float *const C[], const int ldc[], int count, const int sizes[]) {
    std::lock_guard<std::mutex> lock(gate);
    return grouped(lookup(h),ta,tb,m,n,k,alpha,lda,ldb,beta,ldc,count,sizes,
                   {A,B,const_cast<float **>(C),0,0,0,true},CUDA_R_32F,CUDA_R_32F);
}
cublasStatus_t cublasGemmGroupedBatchedEx(cublasHandle_t h,
        const cublasOperation_t ta[], const cublasOperation_t tb[],
        const int m[], const int n[], const int k[], const void *alpha,
        const void *const A[], cudaDataType_t at, const int lda[],
        const void *const B[], cudaDataType_t bt, const int ldb[], const void *beta,
        void *const C[], cudaDataType_t ct, const int ldc[], int count,
        const int sizes[], cublasComputeType_t compute) {
    std::lock_guard<std::mutex> lock(gate);
    if (fp8(at) || fp8(bt) || at==CUDA_R_8I || compute!=CUBLAS_COMPUTE_32F ||
        !types_ok(at,bt,ct,compute,CUBLAS_GEMM_DEFAULT)) return CUBLAS_STATUS_NOT_SUPPORTED;
    return grouped(lookup(h),ta,tb,m,n,k,alpha,lda,ldb,beta,ldc,count,sizes,
                   {A,B,const_cast<void **>(C),0,0,0,true},at,ct);
}
} // extern "C"
