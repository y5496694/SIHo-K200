struct cublasContext {
    void *engine = nullptr;
    cudaStream_t stream = nullptr;
    cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_HOST;
    int cache_mib = 0;
    k200CudaStats stats{};
    struct Snapshot {
        uint64_t key = 0;
        int rows = 0, k = 0, ld = 0;
        bool transposed = false;
        cudaDataType_t type = CUDA_R_32F;
        std::unique_ptr<unsigned char[]> bytes;
        std::unique_ptr<float[]> packed;
    } weight;
    ~cublasContext() {
        if (engine) kl1_close(engine);
    }
    bool open() {
        if (!engine) engine=kl1_open(0, cache_mib, 0);
        return engine != nullptr;
    }
    void account(const Transfer &t, bool batched) {
        if (batched) ++stats.bmm_calls;
        else ++stats.mm_calls;
        stats.uploaded += t.uploaded;
        stats.downloaded += t.downloaded;
        stats.hits += t.hits;
        stats.resident = t.resident;
    }
};

namespace {
std::map<cublasHandle_t,std::unique_ptr<cublasContext>> handles;

// Optional source-compatible way to select the cache before creating a handle.
int cache_budget() {
    int budget=0;
    if (const char *value=std::getenv("K200_CUDA_CACHE_MIB")) {
        while (*value) {
            if (*value<'0' || *value>'9') return -1;
            budget=10*budget+(*value++-'0');
            if (budget>512) return -1;
        }
    }
    return budget;
}

cublasContext *lookup(cublasHandle_t h) {
    const auto it = handles.find(h);
    return it == handles.end() ? nullptr : it->second.get();
}

cublasStatus_t transfer_matrix(int rows, int cols, int bytes, const void *a, int lda,
                               void *b, int ldb, cudaStream_t stream, cudaMemcpyKind kind) {
    if (rows<0 || cols<0 || bytes<=0 || lda<std::max(rows,1) || ldb<std::max(rows,1))
        return CUBLAS_STATUS_INVALID_VALUE;
    std::lock_guard<std::mutex> lock(gate);
    const auto rc = copy2d(b,size_t(bytes)*ldb,a,size_t(bytes)*lda,
                           size_t(bytes)*rows,cols,kind,stream);
    return rc == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
}
} // namespace

extern "C" {
cublasStatus_t cublasCreate_v2(cublasHandle_t *handle) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    *handle = nullptr;
    std::lock_guard<std::mutex> lock(gate);
    const auto token = reinterpret_cast<cublasHandle_t>(next_token++);
    try {
        auto ctx=std::make_unique<cublasContext>();
        ctx->cache_mib=cache_budget();
        if (ctx->cache_mib<0) return CUBLAS_STATUS_INVALID_VALUE;
        handles.emplace(token,std::move(ctx));
        *handle = token;
        return CUBLAS_STATUS_SUCCESS;
    } catch (const std::bad_alloc &) {
        return CUBLAS_STATUS_ALLOC_FAILED;
    }
}
cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) {
    std::lock_guard<std::mutex> lock(gate);
    return handles.erase(handle) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_INITIALIZED;
}
const char *cublasGetStatusName(cublasStatus_t rc) {
#define K200_STATUS(e) case e: return #e
    switch (rc) {
        K200_STATUS(CUBLAS_STATUS_SUCCESS);
        K200_STATUS(CUBLAS_STATUS_NOT_INITIALIZED);
        K200_STATUS(CUBLAS_STATUS_ALLOC_FAILED);
        K200_STATUS(CUBLAS_STATUS_INVALID_VALUE);
        K200_STATUS(CUBLAS_STATUS_ARCH_MISMATCH);
        K200_STATUS(CUBLAS_STATUS_EXECUTION_FAILED);
        K200_STATUS(CUBLAS_STATUS_INTERNAL_ERROR);
        K200_STATUS(CUBLAS_STATUS_NOT_SUPPORTED);
        default: return "CUBLAS_STATUS_UNKNOWN";
    }
#undef K200_STATUS
}
const char *cublasGetStatusString(cublasStatus_t rc) {
    switch (rc) {
        case CUBLAS_STATUS_SUCCESS: return "success";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "invalid handle or inactive K200 guard";
        case CUBLAS_STATUS_ALLOC_FAILED: return "K200 bridge allocation failed";
        case CUBLAS_STATUS_INVALID_VALUE: return "invalid parameter, stream or buffer extent";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "architecture mismatch";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "K200 operation failed";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "internal error";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "unsupported K200 operation or data type";
        default: return "unknown K200 bridge status";
    }
}
cublasStatus_t cublasSetStream_v2(cublasHandle_t h, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gate);
    auto *ctx = lookup(h);
    if (!ctx) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!valid_stream(stream)) return CUBLAS_STATUS_INVALID_VALUE;
    ctx->stream = stream;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetStream_v2(cublasHandle_t h, cudaStream_t *stream) {
    std::lock_guard<std::mutex> lock(gate);
    auto *ctx = lookup(h);
    if (!ctx) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!stream || !valid_stream(ctx->stream)) return CUBLAS_STATUS_INVALID_VALUE;
    *stream = ctx->stream;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t h, cublasPointerMode_t mode) {
    std::lock_guard<std::mutex> lock(gate);
    auto *ctx = lookup(h);
    if (!ctx) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (mode != CUBLAS_POINTER_MODE_DEVICE && mode != CUBLAS_POINTER_MODE_HOST)
        return CUBLAS_STATUS_INVALID_VALUE;
    ctx->pointer_mode = mode;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t h, cublasPointerMode_t *mode) {
    std::lock_guard<std::mutex> lock(gate);
    auto *ctx = lookup(h);
    if (!ctx) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!mode) return CUBLAS_STATUS_INVALID_VALUE;
    *mode = ctx->pointer_mode;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t k200CudaSetWeightCache(cublasHandle_t h, int mib) {
    std::lock_guard<std::mutex> lock(gate);
    auto *ctx = lookup(h);
    if (!ctx) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (mib < 0 || mib > 512 || ctx->engine) return CUBLAS_STATUS_INVALID_VALUE;
    ctx->cache_mib = mib;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t k200CudaGetStats(cublasHandle_t h, k200CudaStats *stats) {
    std::lock_guard<std::mutex> lock(gate);
    auto *ctx = lookup(h);
    if (!ctx) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!stats) return CUBLAS_STATUS_INVALID_VALUE;
    *stats = ctx->stats;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetMatrixAsync(int rows, int cols, int size, const void *a, int lda,
                                   void *b, int ldb, cudaStream_t stream) {
    return transfer_matrix(rows,cols,size,a,lda,b,ldb,stream,cudaMemcpyHostToDevice);
}
cublasStatus_t cublasGetMatrixAsync(int rows, int cols, int size, const void *a, int lda,
                                   void *b, int ldb, cudaStream_t stream) {
    return transfer_matrix(rows,cols,size,a,lda,b,ldb,stream,cudaMemcpyDeviceToHost);
}
cublasStatus_t cublasSetMatrix(int rows, int cols, int size, const void *a, int lda, void *b, int ldb) {
    return cublasSetMatrixAsync(rows,cols,size,a,lda,b,ldb,nullptr);
}
cublasStatus_t cublasGetMatrix(int rows, int cols, int size, const void *a, int lda, void *b, int ldb) {
    return cublasGetMatrixAsync(rows,cols,size,a,lda,b,ldb,nullptr);
}
cublasStatus_t cublasSetVectorAsync(int n, int size, const void *x, int incx,
                                   void *y, int incy, cudaStream_t stream) {
    return cublasSetMatrixAsync(1,n,size,x,incx,y,incy,stream);
}
cublasStatus_t cublasGetVectorAsync(int n, int size, const void *x, int incx,
                                   void *y, int incy, cudaStream_t stream) {
    return cublasGetMatrixAsync(1,n,size,x,incx,y,incy,stream);
}
cublasStatus_t cublasSetVector(int n, int size, const void *x, int incx, void *y, int incy) {
    return cublasSetVectorAsync(n,size,x,incx,y,incy,nullptr);
}
cublasStatus_t cublasGetVector(int n, int size, const void *x, int incx, void *y, int incy) {
    return cublasGetVectorAsync(n,size,x,incx,y,incy,nullptr);
}
} // extern "C"
