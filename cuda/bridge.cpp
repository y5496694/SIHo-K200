// Synchronous CUDA host subset. Contributions from cuBLAS and the DNN API
// share stream lifetime checks, staging memory and a runtime submission lock.
#include "cuda_runtime.h"
#include "cuda_fp16.h"
#include "cuda_bf16.h"
#include "cuda_fp8.h"
#include "k200_cuda.h"
#include "cublasLt.h"
#include "kl1.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <sys/mman.h>
#include <utility>
#include <vector>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

static_assert(sizeof(size_t)==8 && sizeof(int)==4 && sizeof(float)==4 &&
              sizeof(__nv_fp8_e4m3)==1 && sizeof(__nv_fp8_e5m2)==1 &&
              std::numeric_limits<float>::is_iec559 && sizeof(__half)==2 &&
              sizeof(__nv_bfloat16)==2, "requires a 64-bit host and IEEE binary32");

#include "runtime.inc"
#include "context.inc"

namespace {
#include "packing.inc"
#include "output_layout.inc"

#ifdef CPU_TEST_ONLY
extern "C" void mock_blas_pack(const void *src,int rows,int k,int ld,bool transpose,
                               cudaDataType_t type,float *out) {
    pack_into(src,rows,k,ld,transpose,type,out);
}
#endif

bool op_ok(cublasOperation_t op) {
    return op==CUBLAS_OP_N || op==CUBLAS_OP_T || op==CUBLAS_OP_C;
}
bool types_ok(cudaDataType_t a, cudaDataType_t b, cudaDataType_t c,
              cublasComputeType_t compute, cublasGemmAlgo_t algo) {
    if (algo!=CUBLAS_GEMM_DEFAULT && algo!=CUBLAS_GEMM_DEFAULT_TENSOR_OP)
        return false;
    // Older C programs pass CUDA_R_32F as the compute argument.
    if (compute!=CUBLAS_COMPUTE_32F && int(compute)!=int(CUDA_R_32F)) return false;
    if (fp8(a) || fp8(b)) {
        auto wide=[](cudaDataType_t t){return t==CUDA_R_16F || t==CUDA_R_16BF || t==CUDA_R_32F;};
        return (fp8(a) || wide(a)) && (fp8(b) || wide(b)) && wide(c);
    }
    if (a!=b) return false;
    return ((a==CUDA_R_16F || a==CUDA_R_16BF) && (c==a || c==CUDA_R_32F)) ||
           ((a==CUDA_R_32F || a==CUDA_R_8I) && c==CUDA_R_32F);
}

bool valid_buffer(const void *p, size_t width, size_t bytes, Region expected=Region::staged) {
    return reinterpret_cast<uintptr_t>(p)%width==0 && region(p,bytes)==expected;
}
size_t stride_index(int i, int length, int step) {
    return step>0 ? size_t(i)*step : size_t(length-1-i)*(-int64_t(step));
}
size_t vector_size(int length, int step) {
    return 1+size_t(length-1)*std::abs(int64_t(step));
}
size_t matrix_size(int rows, int cols, int ld) {
    return size_t(cols-1)*ld+rows;
}

struct Job {
    const void *a, *b;
    void *c;
};

// If the destination is row-major, the product is transposed to use the
// original GEMM implementation. Logical output rows are then physical columns.
struct Epilogue {
    const void *residual=nullptr, *bias=nullptr;
    const void *alpha_vector=nullptr, *beta_vector=nullptr;
    size_t alpha_stride=0;
    float product_scale=1.f, residual_scale=1.f, output_scale=1.f;
    size_t residual_ld=0, residual_stride=0, bias_stride=0;
    cudaDataType_t residual_type=CUDA_R_32F, bias_type=CUDA_R_32F;
    bool residual_transposed=false, row_major=false, relu=false, gelu=false;

    bool active() const {
        return residual || bias || relu || gelu || alpha_vector || residual_scale!=1.f || output_scale!=1.f;
    }
    float apply(float v, int i, int j, int batch) const {
        if (bias) v+=read_value(bias,batch*bias_stride+(row_major ? j : i),bias_type);
        if (relu) return v<0 ? 0 : v;
        if (gelu) return 0.5f*v*(1.0f+std::tanh(0.7978845608f*v*(1.0f+0.044715f*v*v)));
        return v;
    }
};

// GEMV is GEMM with one output column and optionally strided X and Y.
struct Product {
    cublasOperation_t ta, tb;
    int m, n, k, lda, ldb, ldc;
    cudaDataType_t input_a, input_b, output;
    int incx=1, incy=1;
    Epilogue post{};

    bool valid() const {
        return op_ok(ta) && op_ok(tb) && m>=0 && n>=0 && k>=0 && incx && incy &&
               lda>=std::max(1,ta==CUBLAS_OP_N?m:k) &&
               ldb>=std::max(1,tb==CUBLAS_OP_N?k:n) && ldc>=std::max(1,m);
    }
    bool fits(bool active) const {
        return size_t(m)*n<=max_elements &&
               (!active || (size_t(m)*k<=max_elements && size_t(n)*k<=max_elements));
    }
    // All dimensions are positive signed int32 when an extent is used.
    // Even INT_MAX^2 * sizeof(float) fits on this 64-bit host.
    size_t a_bytes() const {
        return unit(input_a)*(ta==CUBLAS_OP_N ? matrix_size(m,k,lda) : matrix_size(k,m,lda));
    }
    size_t b_bytes() const {
        if (incx!=1) return unit(input_b)*vector_size(k,incx);
        return unit(input_b)*(tb==CUBLAS_OP_N ? matrix_size(k,n,ldb) : matrix_size(n,k,ldb));
    }
    size_t c_bytes() const {
        return unit(output)*(incy==1 ? matrix_size(m,n,ldc) : vector_size(m,incy));
    }
    bool bounds(Job job, bool active) const {
        if (!valid_buffer(job.c,unit(output),c_bytes())) return false;
        if (!active) return true;
        return valid_buffer(job.a,unit(input_a),a_bytes()) &&
               valid_buffer(job.b,unit(input_b),b_bytes()) &&
               !overlap(job.a,a_bytes(),job.c,c_bytes()) &&
               !overlap(job.b,b_bytes(),job.c,c_bytes());
    }
    template<bool raw_rows=false>
    void finish(void *dst, const float *raw, float scale, float prior, int batch) const {
        if (raw && direct(scale,prior)) {
            if constexpr (raw_rows) pack_into(raw,n,m,n,true,CUDA_R_32F,static_cast<float *>(dst));
            else std::memcpy(dst,raw,size_t(m)*n*sizeof(float));
            return;
        }
        for (int j=0; j<n; ++j)
            for (int i=0; i<m; ++i) {
                const size_t offset=incy==1 ? size_t(j)*ldc+i : stride_index(i,m,incy);
                const int row=post.row_major ? j : i;
                const float factor=post.alpha_vector ?
                    scale*load_at<float>(post.alpha_vector,batch*post.alpha_stride+row) : scale;
                const float coefficient=post.beta_vector ? load_at<float>(post.beta_vector,row) : prior;
                float result=raw && factor!=0.f ?
                    factor*raw[raw_rows ? size_t(i)*n+j : size_t(j)*m+i] : 0.0f;
                if (coefficient!=0.0f) {
                    const float beta=coefficient*post.residual_scale;
                    if (post.residual) {
                        const size_t pos=batch*post.residual_stride+
                            (post.residual_transposed ? i*post.residual_ld+j : j*post.residual_ld+i);
                        result+=beta*read_value(post.residual,pos,post.residual_type);
                    } else result+=beta*read_value(dst,offset,output);
                }
                write_value(dst,offset,output,post.output_scale*post.apply(result,i,j,batch));
            }
    }
    bool direct(float scale, float prior) const {
        return !post.active() && incy==1 && ldc==m && output==CUDA_R_32F && prior==0.0f && scale==1.0f;
    }
    cublasStatus_t compute(cublasContext &ctx, Job job, float scale, float prior, int batch=0) const {
        if (scale==0.0f) {
            if (prior!=1.0f || post.active()) finish(job.c,nullptr,0.0f,prior,batch);
            return CUBLAS_STATUS_SUCCESS;
        }
        // Column-major C = A B means row-major C^T = B^T A^T.
        std::unique_ptr<float[]> a,b,tmp;
        const float *x;
        if (incx==1) x=pack(job.b,n,k,ldb,tb!=CUBLAS_OP_N,input_b,b);
        else {
            b.reset(new float[k]);
            for (int i=0; i<k; ++i) b[i]=read_value(job.b,stride_index(i,k,incx),input_b);
            x=b.get();
        }
        uint64_t key=0;
        const auto *w=weight(ctx,job.a,m,k,lda,ta==CUBLAS_OP_N,input_a,a_bytes(),a,key);
        if (!direct(scale,prior)) tmp.reset(new float[size_t(m)*n]);
        Transfer transfer{};
        if (kl1_mm(ctx.engine,n,m,k,x,w,tmp ? tmp.get() : static_cast<float *>(job.c),
                   key,&transfer)!=0) return CUBLAS_STATUS_EXECUTION_FAILED;
        ctx.account(transfer,false);
        if (tmp) finish(job.c,tmp.get(),scale,prior,batch);
        return CUBLAS_STATUS_SUCCESS;
    }

    // Contiguous (N,N) storage already encodes row-major B^T and A^T.
    // Submit the entire batch to the native split-PD path if it fits.
    bool compact_batch(const std::vector<Job> &jobs) const {
        if (ta!=CUBLAS_OP_N || tb!=CUBLAS_OP_N || incx!=1 || incy!=1 ||
            lda!=m || ldb!=k || ldc!=m ||
            jobs.size()>max_elements/std::max({size_t(m)*n,size_t(m)*k,size_t(n)*k}))
            return false;
        auto contiguous=[&](const void *ptr, size_t span, const void *next, size_t i) {
            return reinterpret_cast<uintptr_t>(ptr)+span*i==reinterpret_cast<uintptr_t>(next);
        };
        const Job first=jobs.front();
        for (size_t i=1; i<jobs.size(); ++i) {
            if (!contiguous(first.a,a_bytes(),jobs[i].a,i) ||
                !contiguous(first.b,b_bytes(),jobs[i].b,i) ||
                !contiguous(first.c,c_bytes(),jobs[i].c,i)) return false;
        }
        return region(first.a,a_bytes()*jobs.size())==Region::staged &&
               region(first.b,b_bytes()*jobs.size())==Region::staged &&
               region(first.c,c_bytes()*jobs.size())==Region::staged;
    }
    // Called after checking the aggregate input size. Adjacent addresses
    // must also lie in the same staging allocation to permit one bulk read.
    bool contiguous_input(const std::vector<Job> &jobs,const void *Job::*field,size_t cells) const {
        const auto *first=jobs.front().*field;
        const size_t bytes=cells*unit(field==&Job::a ? input_a : input_b);
        if (region(first,bytes*jobs.size())!=Region::staged) return false;
        for (size_t q=1;q<jobs.size();++q)
            if (reinterpret_cast<uintptr_t>(first)+q*bytes!=reinterpret_cast<uintptr_t>(jobs[q].*field))
                return false;
        return true;
    }
    // B^T is contiguous [batch,N,K]. With shared weights the batch and N
    // dimensions can be collapsed. For BMM, pack A^T as [batch,K,M].
    cublasStatus_t gathered(cublasContext &ctx, const std::vector<Job> &jobs,
                            float scale, float prior, bool shared) const {
        const int count=int(jobs.size());
        const size_t nx=size_t(n)*k, ny=size_t(n)*m;
        std::unique_ptr<float[]> x,y(new float[count*ny]),w;
        const bool bulk=incx==1 && tb==CUBLAS_OP_N && ldb==k && contiguous_input(jobs,&Job::b,nx);
        if (!bulk) x.reset(new float[count*nx]);
        if (!shared) w.reset(new float[size_t(count)*k*m]);
        for (int i=0; i<count; ++i) {
            if (!bulk) {
                float *row=x.get()+i*nx;
                if (incx==1) pack_into(jobs[i].b,n,k,ldb,tb!=CUBLAS_OP_N,input_b,row);
                else for (int j=0; j<k; ++j)
                    row[j]=read_value(jobs[i].b,stride_index(j,k,incx),input_b);
            }
            if (!shared) pack_into(jobs[i].a,k,m,lda,ta!=CUBLAS_OP_N,input_a,w.get()+size_t(i)*k*m);
        }
        const auto *data=bulk ? pack(jobs[0].b,count*n,k,k,false,input_b,x) : x.get();
        Transfer t{};
        if (shared) {
            uint64_t key=0;
            const auto *a=weight(ctx,jobs[0].a,m,k,lda,ta==CUBLAS_OP_N,input_a,a_bytes(),w,key);
            if (kl1_mm(ctx.engine,count*n,m,k,data,a,y.get(),key,&t))
                return CUBLAS_STATUS_EXECUTION_FAILED;
        } else if (kl1_bmm(ctx.engine,count,n,m,k,data,w.get(),y.get(),&t))
            return CUBLAS_STATUS_EXECUTION_FAILED;
        ctx.account(t,!shared);
        for (int i=0; i<count; ++i) finish(jobs[i].c,y.get()+i*ny,scale,prior,i);
        return CUBLAS_STATUS_SUCCESS;
    }
    cublasStatus_t batch(cublasContext &ctx, const std::vector<Job> &jobs,
                         float scale, float prior) const {
        const auto count=int(jobs.size());
        std::unique_ptr<float[]> a,b,tmp;
        const auto *x=pack(jobs[0].b,count*n,k,k,false,input_b,b);
        const auto *w=pack(jobs[0].a,count*k,m,m,false,input_a,a);
        if (!direct(scale,prior)) tmp.reset(new float[size_t(count)*m*n]);
        Transfer transfer{};
        if (kl1_bmm(ctx.engine,count,n,m,k,x,w,tmp ? tmp.get() : static_cast<float *>(jobs[0].c),
                    &transfer)!=0) return CUBLAS_STATUS_EXECUTION_FAILED;
        ctx.account(transfer,true);
        if (tmp) for (int i=0; i<count; ++i)
            finish(jobs[i].c,tmp.get()+size_t(i)*m*n,scale,prior,i);
        return CUBLAS_STATUS_SUCCESS;
    }
    // Shared B can serve as the native weight too. Stack op(A) in rows,
    // pack op(B)^T once and transpose the result during the usual epilogue.
    cublasStatus_t shared_right(cublasContext &ctx, const std::vector<Job> &jobs,
                                float scale, float prior) const {
        const int count=int(jobs.size());
        const size_t nx=size_t(m)*k, ny=size_t(m)*n;
        std::unique_ptr<float[]> x,y(new float[count*ny]),w;
        const float *data;
        if (ta!=CUBLAS_OP_N && lda==k && contiguous_input(jobs,&Job::a,nx))
            data=pack(jobs[0].a,count*m,k,k,false,input_a,x);
        else {
            x.reset(new float[count*nx]);
            for (int i=0; i<count; ++i)
                pack_into(jobs[i].a,m,k,lda,ta==CUBLAS_OP_N,input_a,x.get()+i*nx);
            data=x.get();
        }
        uint64_t key=0;
        const auto *b=weight(ctx,jobs[0].b,n,k,ldb,tb!=CUBLAS_OP_N,input_b,b_bytes(),w,key);
        Transfer t{};
        if (kl1_mm(ctx.engine,count*m,n,k,data,b,y.get(),key,&t))
            return CUBLAS_STATUS_EXECUTION_FAILED;
        ctx.account(t,false);
        for (int i=0; i<count; ++i)
            finish<true>(jobs[i].c,y.get()+i*ny,scale,prior,i);
        return CUBLAS_STATUS_SUCCESS;
    }
    // All jobs, including other groups, must pass overlap and bounds checks
    // before entering here. Preserve the caller's batch index for Lt epilogues.
    cublasStatus_t submit(cublasContext &ctx, const std::vector<Job> &jobs,
                          float scale, float prior) const {
        if (scale!=0.0f && jobs.size()>1) {
            if (compact_batch(jobs)) return batch(ctx,jobs,scale,prior);
            const bool left_fits=jobs.size()<=max_elements/(size_t(n)*std::max(k,m));
            const bool right_fits=jobs.size()<=max_elements/(size_t(m)*std::max(k,n));
            if (left_fits && std::all_of(jobs.begin(),jobs.end(),
                                          [&](Job j){return j.a==jobs[0].a;}))
                return gathered(ctx,jobs,scale,prior,true);
            if (right_fits && n>1 && incx==1 && incy==1 &&
                std::all_of(jobs.begin(),jobs.end(),[&](Job j){return j.b==jobs[0].b;}))
                return shared_right(ctx,jobs,scale,prior);
            if (left_fits && right_fits) return gathered(ctx,jobs,scale,prior,false);
        }
        for (int i=0; i<int(jobs.size()); ++i) {
            const auto rc=compute(ctx,jobs[i],scale,prior,i);
            if (rc!=CUBLAS_STATUS_SUCCESS) return rc;
        }
        return CUBLAS_STATUS_SUCCESS;
    }
};

// A stride is measured in elements of its own storage type. Check each offset
// before constructing an interior pointer, even for extreme user-supplied strides.
template<class T> T *shift(T *base, long long stride, int index, size_t bytes) {
    if (index && size_t(stride)>(SIZE_MAX/bytes-1)/index) return nullptr;
    const size_t offset=size_t(stride)*index*bytes;
    if (region(base,offset+bytes)!=Region::staged) return nullptr;
    return reinterpret_cast<T *>(reinterpret_cast<uintptr_t>(base)+offset);
}

struct Source {
    const void *a, *b;
    void *c;
    long long sa=0, sb=0, sc=0;
    bool arrays=false;

    bool valid(int count, bool active) const {
        if (!arrays) return sa>=0 && sb>=0 && sc>=0;
        auto ok=[&](const void *p) {
            return valid_buffer(p,alignof(void *),size_t(count)*sizeof(void *));
        };
        return ok(c) && (!active || (ok(a) && ok(b)));
    }
    Job get(const Product &p, int i, bool active) const {
        if (arrays) return {active ? load_at<const void *>(a,i) : nullptr,
                            active ? load_at<const void *>(b,i) : nullptr,
                            load_at<void *>(c,i)};
        if (!i) return {a,b,c};
        return {active ? shift(a,sa,i,unit(p.input_a)) : nullptr,
                active ? shift(b,sb,i,unit(p.input_b)) : nullptr,
                shift(c,sc,i,unit(p.output))};
    }
    bool metadata_overlap(int count, bool active, Job job, size_t bytes) const {
        if (!arrays) return false;
        const size_t span=size_t(count)*sizeof(void *);
        return overlap(job.c,bytes,c,span) ||
               (active && (overlap(job.c,bytes,a,span) || overlap(job.c,bytes,b,span)));
    }
};

cublasStatus_t prepare_engine(cublasContext &ctx, bool active) {
    if (!active) return CUBLAS_STATUS_SUCCESS;
    if (!guarded()) return CUBLAS_STATUS_NOT_INITIALIZED;
    return ctx.open() ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

cublasStatus_t dispatch(cublasContext *ctx, Product p, const void *alpha, const void *beta,
                        int count, Source source, cudaDataType_t scalar=CUDA_R_32F) {
    if (!ctx) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!valid_stream(ctx->stream) || !p.valid() || count<0) return CUBLAS_STATUS_INVALID_VALUE;
    if (!count || !p.m || !p.n) return CUBLAS_STATUS_SUCCESS;
    const Region expected=ctx->pointer_mode==CUBLAS_POINTER_MODE_DEVICE ? Region::staged : Region::host;
    const size_t width=unit(scalar);
    if (!valid_buffer(beta,width,width,expected) || (p.k && !valid_buffer(alpha,width,width,expected)))
        return CUBLAS_STATUS_INVALID_VALUE;
    const float factor=p.k ? read_value(alpha,0,scalar) : 0.f;
    const float scale=factor!=0.f ? factor*p.post.product_scale : 0.f;
    const float prior=read_value(beta,0,scalar);
    const bool active=scale!=0.0f;
    if (!source.valid(count,active) || !p.fits(active)) return CUBLAS_STATUS_INVALID_VALUE;
    // A shared projection with compact B and C becomes one larger GEMM.
    if (!p.post.active() && !source.arrays && p.incx==1 && p.incy==1 &&
        count>1 && p.k>0 && source.sa==0 && p.tb==CUBLAS_OP_N &&
        source.sb==int64_t(p.k)*p.n && source.sc==int64_t(p.m)*p.n &&
        p.ldb==p.k && p.ldc==p.m && size_t(p.n)*count<=max_elements/std::max(p.m,p.k)) {
        p.n*=count;
        count=1;
    }
    try {
        auto valid=[&](Job job) {
            if (!p.bounds(job,active) || source.metadata_overlap(count,active,job,p.c_bytes()))
                return false;
            return expected!=Region::staged ||
                (!overlap(job.c,p.c_bytes(),beta,width) && (!p.k || !overlap(job.c,p.c_bytes(),alpha,width)));
        };
        if (count==1) {
            Job job=source.get(p,0,active);
            if (!valid(job)) return CUBLAS_STATUS_INVALID_VALUE;
            const auto rc=prepare_engine(*ctx,active);
            return rc==CUBLAS_STATUS_SUCCESS ? p.compute(*ctx,job,scale,prior) : rc;
        }
        // Check the entire batch before the first native submission.
        std::vector<Job> jobs;
        std::map<uintptr_t,uintptr_t> outputs;
        const size_t span=p.c_bytes(), element=unit(p.output);
        const OutputLayout layout{p.incy==1 ? size_t(p.m) : 1,
            p.incy==1 ? size_t(p.ldc) : size_t(std::abs(int64_t(p.incy))),span/element};
        if (!source.arrays && layout.strided_overlap(count,source.sc))
            return CUBLAS_STATUS_INVALID_VALUE;
        for (int i=0; i<count; ++i) {
            Job job=source.get(p,i,active);
            if (!valid(job)) return CUBLAS_STATUS_INVALID_VALUE;
            const auto base=reinterpret_cast<uintptr_t>(job.c);
            if (source.arrays && !outputs.emplace(base,base+span).second)
                return CUBLAS_STATUS_INVALID_VALUE;
            jobs.push_back(job);
        }
        if (source.arrays && layout.array_overlap(outputs,element))
            return CUBLAS_STATUS_INVALID_VALUE;
        if (active) {
            // Keep checking inputs against the full output spans. The last
            // possible overlapping start also has the largest end address.
            auto intersects=[&](const void *ptr, size_t bytes) {
                const auto addr=reinterpret_cast<uintptr_t>(ptr);
                if (source.arrays) {
                    auto it=outputs.lower_bound(addr+bytes);
                    return it!=outputs.begin() && std::prev(it)->second>addr;
                }
                const auto first=reinterpret_cast<uintptr_t>(source.c);
                if (addr+bytes<=first) return false;
                // Every shift was checked above. Count is at least two
                // and a zero stride would have failed strided_overlap().
                const size_t step=size_t(source.sc)*element;
                const size_t last=std::min(size_t(count-1),(addr+bytes-1-first)/step);
                return first+last*step+span>addr;
            };
            for (auto job : jobs)
                if (intersects(job.a,p.a_bytes()) || intersects(job.b,p.b_bytes()))
                    return CUBLAS_STATUS_INVALID_VALUE;
        }
        if (auto rc=prepare_engine(*ctx,active); rc!=CUBLAS_STATUS_SUCCESS) return rc;
        return p.submit(*ctx,jobs,scale,prior);
    } catch (const std::bad_alloc &) {
        return CUBLAS_STATUS_ALLOC_FAILED;
    }
}

cublasStatus_t gemv(cublasHandle_t h, cublasOperation_t op, int m, int n,
                    const float *alpha, int lda, int incx, const float *beta, int incy,
                    int count, cudaDataType_t input, cudaDataType_t output, Source source) {
    std::lock_guard<std::mutex> lock(gate);
    auto *ctx=lookup(h);
    if (!ctx) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!op_ok(op) || m<0 || n<0 || count<0 || !incx || !incy || lda<std::max(m,1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (!m || !n) return CUBLAS_STATUS_SUCCESS;
    const int rows=op==CUBLAS_OP_N ? m : n, inner=op==CUBLAS_OP_N ? n : m;
    return dispatch(ctx,{op,CUBLAS_OP_N,rows,1,inner,lda,inner,rows,input,input,output,incx,incy},
                    alpha,beta,count,source);
}
} // namespace

#include "grouped.inc"

extern "C" {
cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const void *alpha,
        const void *A, cudaDataType_t at, int lda, const void *B, cudaDataType_t bt, int ldb,
        const void *beta, void *C, cudaDataType_t ct, int ldc,
        cublasComputeType_t compute, cublasGemmAlgo_t algo) {
    std::lock_guard<std::mutex> lock(gate);
    if (!types_ok(at,bt,ct,compute,algo)) return CUBLAS_STATUS_NOT_SUPPORTED;
    return dispatch(lookup(h),{ta,tb,m,n,k,lda,ldb,ldc,at,bt,ct},alpha,beta,1,{A,B,C});
}
cublasStatus_t cublasGemmBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const void *alpha,
        const void *const A[], cudaDataType_t at, int lda, const void *const B[], cudaDataType_t bt, int ldb,
        const void *beta, void *const C[], cudaDataType_t ct, int ldc, int count,
        cublasComputeType_t compute, cublasGemmAlgo_t algo) {
    std::lock_guard<std::mutex> lock(gate);
    if (!types_ok(at,bt,ct,compute,algo)) return CUBLAS_STATUS_NOT_SUPPORTED;
    return dispatch(lookup(h),{ta,tb,m,n,k,lda,ldb,ldc,at,bt,ct},alpha,beta,count,
                    {A,B,const_cast<void **>(C),0,0,0,true});
}
cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const void *alpha, const void *A, cudaDataType_t at, int lda, long long sa,
        const void *B, cudaDataType_t bt, int ldb, long long sb,
        const void *beta, void *C, cudaDataType_t ct, int ldc, long long sc, int count,
        cublasComputeType_t compute, cublasGemmAlgo_t algo) {
    std::lock_guard<std::mutex> lock(gate);
    if (!types_ok(at,bt,ct,compute,algo)) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (sa<0 || sb<0 || sc<0) return CUBLAS_STATUS_INVALID_VALUE;
    return dispatch(lookup(h),{ta,tb,m,n,k,lda,ldb,ldc,at,bt,ct},alpha,beta,count,{A,B,C,sa,sb,sc});
}
cublasStatus_t cublasSgemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const float *alpha,
        const void *A, cudaDataType_t at, int lda, const void *B, cudaDataType_t bt, int ldb,
        const float *beta, void *C, cudaDataType_t ct, int ldc) {
    return cublasGemmEx(h,ta,tb,m,n,k,alpha,A,at,lda,B,bt,ldb,beta,C,ct,ldc,
                        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
}
cublasStatus_t cublasSgemm_v2(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const float *alpha, const float *A, int lda,
        const float *B, int ldb, const float *beta, float *C, int ldc) {
    return cublasSgemmEx(h,ta,tb,m,n,k,alpha,A,CUDA_R_32F,lda,B,CUDA_R_32F,ldb,beta,C,CUDA_R_32F,ldc);
}
cublasStatus_t cublasSgemmBatched(cublasHandle_t h, cublasOperation_t ta,
        cublasOperation_t tb, int m, int n, int k, const float *alpha, const float *const A[],
        int lda, const float *const B[], int ldb, const float *beta, float *const C[],
        int ldc, int count) {
    std::lock_guard<std::mutex> lock(gate);
    return dispatch(lookup(h),{ta,tb,m,n,k,lda,ldb,ldc,CUDA_R_32F,CUDA_R_32F,CUDA_R_32F},alpha,beta,count,
                    {A,B,const_cast<float **>(C),0,0,0,true});
}
cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta,
        cublasOperation_t tb, int m, int n, int k, const float *alpha,
        const float *A, int lda, long long sa, const float *B, int ldb, long long sb,
        const float *beta, float *C, int ldc, long long sc, int count) {
    return cublasGemmStridedBatchedEx(h,ta,tb,m,n,k,alpha,A,CUDA_R_32F,lda,sa,
          B,CUDA_R_32F,ldb,sb,beta,C,CUDA_R_32F,ldc,sc,count,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
}
cublasStatus_t cublasHgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
        int m, int n, int k, const __half *alpha, const __half *A, int lda,
        const __half *B, int ldb, const __half *beta, __half *C, int ldc) {
    return cublasHgemmStridedBatched(h,ta,tb,m,n,k,alpha,A,lda,0,B,ldb,0,beta,C,ldc,0,1);
}
cublasStatus_t cublasHgemmBatched(cublasHandle_t h, cublasOperation_t ta,
        cublasOperation_t tb, int m, int n, int k, const __half *alpha, const __half *const A[],
        int lda, const __half *const B[], int ldb, const __half *beta, __half *const C[],
        int ldc, int count) {
    std::lock_guard<std::mutex> lock(gate);
    return dispatch(lookup(h),{ta,tb,m,n,k,lda,ldb,ldc,CUDA_R_16F,CUDA_R_16F,CUDA_R_16F},alpha,beta,
                    count,{A,B,const_cast<__half **>(C),0,0,0,true},CUDA_R_16F);
}
cublasStatus_t cublasHgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta,
        cublasOperation_t tb, int m, int n, int k, const __half *alpha,
        const __half *A, int lda, long long sa, const __half *B, int ldb, long long sb,
        const __half *beta, __half *C, int ldc, long long sc, int count) {
    std::lock_guard<std::mutex> lock(gate);
    if (sa<0 || sb<0 || sc<0) return CUBLAS_STATUS_INVALID_VALUE;
    return dispatch(lookup(h),{ta,tb,m,n,k,lda,ldb,ldc,CUDA_R_16F,CUDA_R_16F,CUDA_R_16F},alpha,beta,
                    count,{A,B,C,sa,sb,sc},CUDA_R_16F);
}
cublasStatus_t cublasSgemv_v2(cublasHandle_t h, cublasOperation_t op,
        int m, int n, const float *alpha, const float *A, int lda, const float *x,
        int incx, const float *beta, float *y, int incy) {
    return gemv(h,op,m,n,alpha,lda,incx,beta,incy,1,CUDA_R_32F,CUDA_R_32F,{A,x,y});
}
#include "gemv.inc"
} // extern "C"

#include "lt.inc"

#include "dnn.inc"
