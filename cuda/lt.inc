// Descriptor API for the same synchronous KL1 products. The only algorithm
// uses no caller-provided workspace. Vendor-specific layouts are rejected.
namespace {
constexpr auto success=CUBLAS_STATUS_SUCCESS, invalid=CUBLAS_STATUS_INVALID_VALUE;
constexpr auto unsupported=CUBLAS_STATUS_NOT_SUPPORTED;
constexpr uint64_t kl1_algorithm=0x4b4c3101;

template<class Id, class Value> struct Registry {
    std::map<Id,Value> entries;
    template<class... Args>
    cublasStatus_t create(Id *out, Args... args) {
        if (!out) return invalid;
        *out=nullptr;
        const auto id=reinterpret_cast<Id>(next_token++);
        try { entries.try_emplace(id,args...); }
        catch (const std::bad_alloc &) { return CUBLAS_STATUS_ALLOC_FAILED; }
        *out=id;
        return success;
    }
    Value *get(Id id) {
        auto it=entries.find(id);
        return it==entries.end() ? nullptr : &it->second;
    }
    cublasStatus_t destroy(Id id) { return entries.erase(id) ? success : invalid; }
};

struct Layout {
    cudaDataType_t type;
    uint64_t rows,cols;
    int64_t ld,stride=0;
    int32_t count=1;
    cublasLtOrder_t order=CUBLASLT_ORDER_COL;
    Layout(cudaDataType_t t,uint64_t r,uint64_t c,int64_t l):type(t),rows(r),cols(c),ld(l) {}
    bool row() const { return order==CUBLASLT_ORDER_ROW; }
    int physical_rows() const { return int(row() ? cols : rows); }
    int physical_cols() const { return int(row() ? rows : cols); }
    size_t elements() const { return matrix_size(physical_rows(),physical_cols(),int(ld)); }
    bool broadcasts_to(int batches) const { return count==1 || count==batches; }
    int64_t input_stride() const { return count==1 ? 0 : stride; }
};
struct Operation {
    cublasOperation_t ta=CUBLAS_OP_N, tb=CUBLAS_OP_N, tc=CUBLAS_OP_N;
    cublasLtPointerMode_t mode=CUBLASLT_POINTER_MODE_HOST;
    cublasLtEpilogue_t epilogue=CUBLASLT_EPILOGUE_DEFAULT;
    const void *bias=nullptr;
    const void *a_scale=nullptr, *b_scale=nullptr, *c_scale=nullptr, *d_scale=nullptr;
    int64_t alpha_stride=0;
    int32_t bias_type=-1;
    int64_t bias_stride=0;
};
Registry<cublasLtHandle_t,cublasContext> lt_handles;
Registry<cublasLtMatrixLayout_t,Layout> layouts;
Registry<cublasLtMatmulDesc_t,Operation> operations;
Registry<cublasLtMatmulPreference_t,uint64_t> preferences;

template<class T> bool attr_read(const void *buf, size_t bytes, T &value) {
    if (bytes!=sizeof(T) || region(buf,bytes)!=Region::host) return false;
    std::memcpy(&value,buf,bytes);
    return true;
}
template<class T> bool host_object(const T *p) {
    return valid_buffer(p,alignof(T),sizeof(T),Region::host);
}
template<class T> cublasStatus_t attr_write(T value, void *buf, size_t bytes, size_t *written) {
    if (!bytes && !buf && written) { *written=sizeof(T); return success; }
    if (bytes<sizeof(T) || region(buf,sizeof(T))!=Region::host) return invalid;
    std::memcpy(buf,&value,sizeof(T));
    if (written) *written=sizeof(T);
    return success;
}

bool float_type(int t) { return t==CUDA_R_16F || t==CUDA_R_16BF || t==CUDA_R_32F; }

bool batched_bytes(size_t elements, size_t stride, int count, size_t width, size_t &bytes) {
    const size_t limit=SIZE_MAX/width;
    if (elements>limit || (count>1 && stride>(limit-elements)/size_t(count-1))) return false;
    bytes=(elements+stride*(count-1))*width;
    return true;
}

struct LtPlan {
    const Operation *op;
    const Layout *a,*b,*c,*d;
    Product product{};
    size_t destination_bytes=0;
    LtPlan(cublasLtMatmulDesc_t desc,cublasLtMatrixLayout_t left,cublasLtMatrixLayout_t right,
           cublasLtMatrixLayout_t prior,cublasLtMatrixLayout_t output)
        :op(operations.get(desc)),a(layouts.get(left)),b(layouts.get(right)),
         c(layouts.get(prior ? prior : output)),d(layouts.get(output)) {}

    cublasStatus_t prepare() {
        if (!op || !a || !b || !c || !d) return invalid;
        auto valid_type=[&](cudaDataType_t type) {
            if (fp8(type)) {
                if (!fp8(a->type) && !fp8(b->type)) return false;
                type=CUDA_R_32F; // converted only at the residual/output boundary
            }
            return types_ok(a->type,b->type,type,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
        };
        if (!valid_type(c->type) || !valid_type(d->type)) return unsupported;
        if ((op->a_scale && !fp8(a->type)) || (op->b_scale && !fp8(b->type)) ||
            (op->c_scale && !fp8(c->type)) || (op->d_scale && !fp8(d->type))) return unsupported;
        if (op->alpha_stride && op->mode!=CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST)
            return invalid;
        if (op->alpha_stride) {
            size_t ignored;
            if (!batched_bytes(d->rows,op->alpha_stride,d->count,sizeof(float),ignored)) return invalid;
        }
        if (!a->broadcasts_to(d->count) || !b->broadcasts_to(d->count) ||
            !c->broadcasts_to(d->count)) return invalid;
        const bool ta=op->ta!=CUBLAS_OP_N, tb=op->tb!=CUBLAS_OP_N, tc=op->tc!=CUBLAS_OP_N;
        if ((tc ? c->cols : c->rows)!=d->rows || (tc ? c->rows : c->cols)!=d->cols) return invalid;
        const uint64_t k=ta ? a->rows : a->cols;
        if ((ta ? a->cols : a->rows)!=d->rows || (tb ? b->rows : b->cols)!=d->cols ||
            k!=(tb ? b->cols : b->rows)) return invalid;
        if (a->ld<a->physical_rows() || b->ld<b->physical_rows() || d->ld<d->physical_rows() ||
            (c->ld && c->ld<c->physical_rows())) return invalid;
        if (k*d->rows>max_elements || k*d->cols>max_elements || d->rows*d->cols>max_elements)
            return unsupported;
        for (const auto *src:{a,b,c}) {
            size_t ignored;
            if (!batched_bytes(src->elements(),src->stride,src->count,unit(src->type),ignored))
                return invalid;
        }
        const OutputLayout out{size_t(d->physical_rows()),size_t(d->ld),d->elements()};
        if (out.strided_overlap(d->count,d->stride) ||
            !batched_bytes(d->elements(),d->stride,d->count,unit(d->type),destination_bytes))
            return invalid;

        // Row-major memory stores the transpose in a column-major view.
        // For a row-major D compute D^T = op(B)^T op(A)^T with swapped inputs.
        const bool row=d->row();
        const auto left=(ta ^ a->row() ^ row) ? CUBLAS_OP_T : CUBLAS_OP_N;
        const auto right=(tb ^ b->row() ^ row) ? CUBLAS_OP_T : CUBLAS_OP_N;
        product={row ? right : left,row ? left : right,d->physical_rows(),d->physical_cols(),int(k),
                 int(row ? b->ld : a->ld),int(row ? a->ld : b->ld),int(d->ld),
                 row ? b->type : a->type,row ? a->type : b->type,d->type};
        product.post.row_major=row;
        product.post.residual_transposed=tc ^ c->row() ^ row;
        product.post.residual_type=c->type;
        product.post.relu=(op->epilogue & CUBLASLT_EPILOGUE_RELU)!=0;
        product.post.gelu=(op->epilogue & CUBLASLT_EPILOGUE_GELU)!=0;
        return product.valid() ? success : invalid;
    }

    cublasStatus_t execute(cublasContext &ctx, cudaStream_t stream, const void *alpha,
                           const void *A, const void *B, const void *beta, const void *C, void *D) {
        if (!valid_stream(stream) || !valid_buffer(D,unit(d->type),destination_bytes)) return invalid;
        const bool device=op->mode==CUBLASLT_POINTER_MODE_DEVICE;
        auto &post=product.post;
        auto staged=[&](const void *p,size_t bytes) {
            return valid_buffer(p,4,bytes) && !overlap(p,bytes,D,destination_bytes);
        };
        // Scalar FP8 dequantization commutes with the dot product. Keep
        // cached weight bytes independent of a changing input scale.
        for (auto *scale:{op->a_scale,op->b_scale,op->c_scale,op->d_scale})
            if (scale && !staged(scale,sizeof(float))) return invalid;
        auto factor=[](const void *p){return p ? load_at<float>(p,0) : 1.f;};
        post.product_scale=factor(op->a_scale)*factor(op->b_scale);
        post.residual_scale=factor(op->c_scale);
        post.output_scale=factor(op->d_scale);
        // The normal dispatcher still receives scalars. Vector components
        // are applied by logical output row during the existing epilogue.
        const float one=1.f,zero=0.f;
        if (op->mode>=CUBLASLT_POINTER_MODE_DEVICE_VECTOR) {
            size_t bytes;
            if (!batched_bytes(d->rows,op->alpha_stride,d->count,sizeof(float),bytes) ||
                !staged(alpha,bytes)) return invalid;
            post.alpha_vector=alpha;
            post.alpha_stride=op->alpha_stride;
            alpha=&one;
            if (op->mode==CUBLASLT_POINTER_MODE_DEVICE_VECTOR) {
                if (!staged(beta,d->rows*sizeof(float))) return invalid;
                post.beta_vector=beta;
                beta=&one;
            } else if (op->mode==CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO) beta=&zero;
        }
        if (!valid_buffer(beta,4,4,device ? Region::staged : Region::host)) return invalid;
        if (C==D && (op->tc!=CUBLAS_OP_N || c->type!=d->type || c->order!=d->order ||
                     c->count!=d->count || c->ld!=d->ld || c->stride!=d->stride)) return invalid;
        if (C!=D && load_at<float>(beta,0)!=0.0f) {
            size_t bytes;
            if (!batched_bytes(c->elements(),c->stride,c->count,unit(c->type),bytes) ||
                !valid_buffer(C,unit(c->type),bytes) || overlap(C,bytes,D,destination_bytes)) return invalid;
            post.residual=C;
            post.residual_ld=c->ld;
            post.residual_stride=c->input_stride();
        }
        if (op->epilogue & CUBLASLT_EPILOGUE_BIAS) {
            const auto default_type=!fp8(d->type) ? d->type : fp8(c->type) ? CUDA_R_32F : c->type;
            post.bias_type=op->bias_type==-1 ? default_type : cudaDataType_t(op->bias_type);
            const size_t width=unit(post.bias_type);
            size_t bytes;
            if (!batched_bytes(d->rows,op->bias_stride,d->count,width,bytes) ||
                !valid_buffer(op->bias,width,bytes) || overlap(op->bias,bytes,D,destination_bytes))
                return invalid;
            post.bias=op->bias;
            post.bias_stride=op->bias_stride;
        }
        ctx.stream=stream;
        ctx.pointer_mode=device ? CUBLAS_POINTER_MODE_DEVICE : CUBLAS_POINTER_MODE_HOST;
        const bool row=d->row();
        return dispatch(&ctx,product,alpha,beta,d->count,{row ? B : A,row ? A : B,D,
            row ? b->input_stride() : a->input_stride(),
            row ? a->input_stride() : b->input_stride(),d->stride});
    }
};
} // namespace

extern "C" {
cublasStatus_t cublasLtCreate(cublasLtHandle_t *out) {
    std::lock_guard<std::mutex> lock(gate);
    const int mib=cache_budget();
    if (mib<0) return invalid;
    const auto rc=lt_handles.create(out);
    if (rc==success) lt_handles.get(*out)->cache_mib=mib;
    return rc;
}
cublasStatus_t cublasLtDestroy(cublasLtHandle_t h) {
    std::lock_guard<std::mutex> lock(gate);
    return lt_handles.destroy(h);
}
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *out, cudaDataType_t type,
                                         uint64_t rows, uint64_t cols, int64_t ld) {
    std::lock_guard<std::mutex> lock(gate);
    if (!out || !rows || !cols || rows>INT_MAX || cols>INT_MAX || ld<0 || ld>INT_MAX) return invalid;
    if (type!=CUDA_R_8I && !fp8(type) && !float_type(type)) return unsupported;
    // The order may be set after creation. Check LD against it when planning.
    return layouts.create(out,type,rows,cols,ld);
}
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t id) {
    std::lock_guard<std::mutex> lock(gate);
    return layouts.destroy(id);
}
cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t id, cublasLtMatrixLayoutAttribute_t attr,
                                              const void *value, size_t bytes) {
    std::lock_guard<std::mutex> lock(gate);
    auto *p=layouts.get(id);
    if (!p) return invalid;
    int32_t small; int64_t large; uint64_t extent;
    switch (attr) {
        case CUBLASLT_MATRIX_LAYOUT_TYPE:
            if (!attr_read(value,bytes,small)) return invalid;
            if (small!=CUDA_R_8I && small!=CUDA_R_8F_E4M3 && small!=CUDA_R_8F_E5M2 && !float_type(small)) return unsupported;
            p->type=cudaDataType_t(small);
            break;
        case CUBLASLT_MATRIX_LAYOUT_ROWS:
        case CUBLASLT_MATRIX_LAYOUT_COLS:
            if (!attr_read(value,bytes,extent) || !extent || extent>INT_MAX) return invalid;
            (attr==CUBLASLT_MATRIX_LAYOUT_ROWS ? p->rows : p->cols)=extent;
            break;
        case CUBLASLT_MATRIX_LAYOUT_ORDER:
            if (!attr_read(value,bytes,small)) return invalid;
            if (small!=CUBLASLT_ORDER_COL && small!=CUBLASLT_ORDER_ROW) return unsupported;
            p->order=cublasLtOrder_t(small);
            break;
        case CUBLASLT_MATRIX_LAYOUT_LD:
            if (!attr_read(value,bytes,large) || large<0 || large>INT_MAX) return invalid;
            p->ld=large;
            break;
        case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT:
            if (!attr_read(value,bytes,small) || small<1) return invalid;
            p->count=small;
            break;
        case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET:
            if (!attr_read(value,bytes,large) || large<0) return invalid;
            p->stride=large;
            break;
        default: return unsupported;
    }
    return success;
}
cublasStatus_t cublasLtMatrixLayoutGetAttribute(cublasLtMatrixLayout_t id, cublasLtMatrixLayoutAttribute_t attr,
                                              void *value, size_t bytes, size_t *written) {
    std::lock_guard<std::mutex> lock(gate);
    const auto *p=layouts.get(id);
    if (!p) return invalid;
    switch (attr) {
        case CUBLASLT_MATRIX_LAYOUT_TYPE: return attr_write(p->type,value,bytes,written);
        case CUBLASLT_MATRIX_LAYOUT_ORDER: return attr_write(p->order,value,bytes,written);
        case CUBLASLT_MATRIX_LAYOUT_ROWS: return attr_write(p->rows,value,bytes,written);
        case CUBLASLT_MATRIX_LAYOUT_COLS: return attr_write(p->cols,value,bytes,written);
        case CUBLASLT_MATRIX_LAYOUT_LD: return attr_write(p->ld,value,bytes,written);
        case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: return attr_write(p->count,value,bytes,written);
        case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: return attr_write(p->stride,value,bytes,written);
        default: return unsupported;
    }
}
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *out, cublasComputeType_t compute, cudaDataType_t scale) {
    std::lock_guard<std::mutex> lock(gate);
    if (compute!=CUBLAS_COMPUTE_32F || scale!=CUDA_R_32F) return unsupported;
    return operations.create(out);
}
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t id) {
    std::lock_guard<std::mutex> lock(gate);
    return operations.destroy(id);
}
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t id,cublasLtMatmulDescAttributes_t attr,
                                            const void *value, size_t bytes) {
    std::lock_guard<std::mutex> lock(gate);
    auto *p=operations.get(id);
    if (!p) return invalid;
    switch (attr) {
        case CUBLASLT_MATMUL_DESC_BIAS_POINTER: return attr_read(value,bytes,p->bias) ? success : invalid;
        case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: return attr_read(value,bytes,p->a_scale) ? success : invalid;
        case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: return attr_read(value,bytes,p->b_scale) ? success : invalid;
        case CUBLASLT_MATMUL_DESC_C_SCALE_POINTER: return attr_read(value,bytes,p->c_scale) ? success : invalid;
        case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER: return attr_read(value,bytes,p->d_scale) ? success : invalid;
        default: break;
    }
    if (attr==CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE ||
        attr==CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE) {
        int64_t stride;
        if (!attr_read(value,bytes,stride) || stride<0) return invalid;
        (attr==CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE ? p->bias_stride : p->alpha_stride)=stride;
        return success;
    }
    int32_t v;
    if (!attr_read(value,bytes,v)) return invalid;
    switch (attr) {
        case CUBLASLT_MATMUL_DESC_POINTER_MODE:
            if (v<CUBLASLT_POINTER_MODE_HOST || v>CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST)
                return unsupported;
            p->mode=cublasLtPointerMode_t(v);
            break;
        case CUBLASLT_MATMUL_DESC_TRANSA:
        case CUBLASLT_MATMUL_DESC_TRANSB:
        case CUBLASLT_MATMUL_DESC_TRANSC:
            if (v!=CUBLAS_OP_N && v!=CUBLAS_OP_T && v!=CUBLAS_OP_C) return unsupported;
            if (attr==CUBLASLT_MATMUL_DESC_TRANSA) p->ta=cublasOperation_t(v);
            else if (attr==CUBLASLT_MATMUL_DESC_TRANSB) p->tb=cublasOperation_t(v);
            else p->tc=cublasOperation_t(v);
            break;
        case CUBLASLT_MATMUL_DESC_EPILOGUE:
            if (v!=CUBLASLT_EPILOGUE_DEFAULT && v!=CUBLASLT_EPILOGUE_RELU && v!=CUBLASLT_EPILOGUE_BIAS &&
                v!=CUBLASLT_EPILOGUE_RELU_BIAS && v!=CUBLASLT_EPILOGUE_GELU && v!=CUBLASLT_EPILOGUE_GELU_BIAS)
                return unsupported;
            p->epilogue=cublasLtEpilogue_t(v);
            break;
        case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE:
            if (v!=-1 && !float_type(v)) return unsupported;
            p->bias_type=v;
            break;
        default: return unsupported;
    }
    return success;
}
cublasStatus_t cublasLtMatmulDescGetAttribute(cublasLtMatmulDesc_t id, cublasLtMatmulDescAttributes_t attr,
                                            void *value, size_t bytes, size_t *written) {
    std::lock_guard<std::mutex> lock(gate);
    const auto *p=operations.get(id);
    if (!p) return invalid;
    switch (attr) {
        case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: return attr_write(CUBLAS_COMPUTE_32F,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_SCALE_TYPE: return attr_write(CUDA_R_32F,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_POINTER_MODE: return attr_write(p->mode,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_TRANSA: return attr_write(p->ta,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_TRANSB: return attr_write(p->tb,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_TRANSC: return attr_write(p->tc,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_EPILOGUE: return attr_write(p->epilogue,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_BIAS_POINTER: return attr_write(p->bias,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: return attr_write(p->a_scale,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: return attr_write(p->b_scale,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_C_SCALE_POINTER: return attr_write(p->c_scale,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER: return attr_write(p->d_scale,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE: return attr_write(p->alpha_stride,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: return attr_write(p->bias_stride,value,bytes,written);
        case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: return attr_write(p->bias_type,value,bytes,written);
        default: return unsupported;
    }
}
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *out) {
    std::lock_guard<std::mutex> lock(gate);
    return preferences.create(out);
}
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t id) {
    std::lock_guard<std::mutex> lock(gate);
    return preferences.destroy(id);
}
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t id,
        cublasLtMatmulPreferenceAttributes_t attr,const void *value,size_t bytes) {
    std::lock_guard<std::mutex> lock(gate);
    auto *budget=preferences.get(id);
    if (!budget) return invalid;
    if (attr!=CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES) return unsupported;
    return attr_read(value,bytes,*budget) ? success : invalid;
}
cublasStatus_t cublasLtMatmulPreferenceGetAttribute(cublasLtMatmulPreference_t id,
        cublasLtMatmulPreferenceAttributes_t attr,void *value,size_t bytes,size_t *written) {
    std::lock_guard<std::mutex> lock(gate);
    auto *budget=preferences.get(id);
    if (!budget) return invalid;
    if (attr!=CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES) return unsupported;
    return attr_write(*budget,value,bytes,written);
}
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t h,cublasLtMatmulDesc_t desc,
        cublasLtMatrixLayout_t a,cublasLtMatrixLayout_t b,cublasLtMatrixLayout_t c,
        cublasLtMatrixLayout_t d,cublasLtMatmulPreference_t pref,int requested,
        cublasLtMatmulHeuristicResult_t results[],int *returned) {
    return cublasLtMatmulAlgoGetHeuristicForStream(h,desc,a,b,c,d,pref,requested,results,returned,nullptr);
}
cublasStatus_t cublasLtMatmulAlgoGetHeuristicForStream(cublasLtHandle_t h,cublasLtMatmulDesc_t desc,
        cublasLtMatrixLayout_t a,cublasLtMatrixLayout_t b,cublasLtMatrixLayout_t c,
        cublasLtMatrixLayout_t d,cublasLtMatmulPreference_t pref,int requested,
        cublasLtMatmulHeuristicResult_t results[],int *returned,cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gate);
    if (!host_object(returned)) return invalid;
    *returned=0;
    if (!lt_handles.get(h)) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (requested<=0 || !host_object(results) || !preferences.get(pref) || !valid_stream(stream))
        return invalid;
    LtPlan plan(desc,a,b,c,d);
    if (auto rc=plan.prepare(); rc!=success) return rc;
    results[0]={{kl1_algorithm},0,success,0.0f};
    *returned=1;
    return success;
}
cublasStatus_t cublasLtMatmulAlgoCheck(cublasLtHandle_t h,cublasLtMatmulDesc_t desc,
        cublasLtMatrixLayout_t a,cublasLtMatrixLayout_t b,cublasLtMatrixLayout_t c,
        cublasLtMatrixLayout_t d,const cublasLtMatmulAlgo_t *algo,cublasLtMatmulHeuristicResult_t *result) {
    return cublasLtMatmulAlgoCheckForStream(h,desc,a,b,c,d,algo,result,nullptr);
}
cublasStatus_t cublasLtMatmulAlgoCheckForStream(cublasLtHandle_t h,cublasLtMatmulDesc_t desc,
        cublasLtMatrixLayout_t a,cublasLtMatrixLayout_t b,cublasLtMatrixLayout_t c,
        cublasLtMatrixLayout_t d,const cublasLtMatmulAlgo_t *algo,cublasLtMatmulHeuristicResult_t *result,
        cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gate);
    if (!lt_handles.get(h)) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!host_object(algo) || !host_object(result) || !valid_stream(stream)) return invalid;
    // The caller may pass &result->algo. Leave that field untouched.
    LtPlan plan(desc,a,b,c,d);
    result->state=algo->tag==kl1_algorithm ? plan.prepare() : unsupported;
    result->workspaceSize=0;
    result->wavesCount=0.0f;
    return result->state;
}
cublasStatus_t cublasLtMatmul(cublasLtHandle_t h,cublasLtMatmulDesc_t desc,
        const void *alpha,const void *A,cublasLtMatrixLayout_t a,const void *B,cublasLtMatrixLayout_t b,
        const void *beta,const void *C,cublasLtMatrixLayout_t c,void *D,cublasLtMatrixLayout_t d,
        const cublasLtMatmulAlgo_t *algo,void *workspace,size_t bytes,cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gate);
    auto *ctx=lt_handles.get(h);
    if (!ctx) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (algo && !host_object(algo)) return invalid;
    if (algo && algo->tag!=kl1_algorithm) return unsupported;
    if (bytes && !valid_buffer(workspace,256,bytes)) return invalid;
    LtPlan plan(desc,a,b,c,d);
    if (auto rc=plan.prepare(); rc!=success) return rc;
    return plan.execute(*ctx,stream,alpha,A,B,beta,C,D);
}
} // extern "C"
