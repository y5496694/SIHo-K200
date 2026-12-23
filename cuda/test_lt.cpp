// Exercise layouts, denormalized strides, residuals and bias in one host program.
#include "test_lt_support.h"

enum class Residual { same, distinct, broadcast, none };
enum Format { row_a=1, row_b=2, row_cd=4, trans_a=8, trans_b=16 };

template<typename In,typename Out>
double exercise(int format, int pad, int count, Residual residual, cublasLtEpilogue_t epilogue,
               float alpha=0.75f,bool device=false) {
#ifdef CPU_TEST_ONLY
    constexpr int m=17,n=23,k=37;
#else
    constexpr int m=64,n=96,k=128;
#endif
    Light ctx;
    bool ta=format&trans_a,tb=format&trans_b;
    Matrix a(dtype<In>(),ta?k:m,ta?m:k,format&row_a,pad,count);
    Matrix b(dtype<In>(),tb?n:k,tb?k:n,format&row_b,pad,count);
    Matrix d(dtype<Out>(),m,n,format&row_cd,pad,count);
    Matrix c(dtype<Out>(),m,n,format&row_cd,pad+3,count,residual==Residual::broadcast);
    const bool in_place=residual==Residual::same, has_c=residual!=Residual::none;
    const auto cdesc=has_c ? (in_place ? d.desc : c.desc) : nullptr;
    const float beta=has_c ? -0.5f : 0.0f;
    const auto &prior=in_place ? d : c;

    std::vector<In> ah(a.elements(),19),bh(b.elements(),-17);
    std::vector<Out> ch(c.elements(),43),dh(d.elements(),49);
    std::vector<float> bias(size_t(m)*count);
    for (int q=0;q<count;++q) {
        for (int i=0;i<m;++i) {
            bias[q*m+i]=float((2*i+q)%5-2)*0.125f;
            for (int l=0;l<k;++l)
                ah[ta?a(q,l,i):a(q,i,l)]=In(l==(i+q)%k ? (i%2 ? -1.0f : 1.0f) : 0.0f);
        }
        for (int j=0;j<n;++j) {
            for (int l=0;l<k;++l)
                bh[tb?b(q,j,l):b(q,l,j)]=In(float((j+3*l+q)%7-3)*0.5f);
            for (int i=0;i<m;++i)
                (in_place ? dh : ch)[prior(q,i,j)]=Out(float((i+2*j+q)%11-5)*0.25f);
        }
    }
    std::vector<Out> gold=dh;
    for (int q=0;q<count;++q)
        for (int j=0;j<n;++j)
            for (int i=0;i<m;++i) {
                float sum=0;
                for (int l=0;l<k;++l) {
                    const auto left=ah[ta?a(q,l,i):a(q,i,l)];
                    const auto right=bh[tb?b(q,j,l):b(q,l,j)];
                    sum+=float(left)*float(right);
                }
                float v=alpha*sum+beta*float((in_place ? dh : ch)[prior(q,i,j)]);
                if (epilogue & CUBLASLT_EPILOGUE_BIAS) v+=bias[q*m+i];
                if (epilogue & CUBLASLT_EPILOGUE_RELU) v=std::max(0.0f,v);
                if (epilogue & CUBLASLT_EPILOGUE_GELU)
                    v=float(0.5*v*(1.0+std::tanh(std::sqrt(2.0/std::acos(-1.0))*(v+0.044715*v*v*v))));
                gold[d(q,i,j)]=Out(v);
            }

    Device<In> da(ah),db(bh);
    Device<Out> dc(ch),dd(dh);
    Device<float> dv(bias),scalars(std::vector<float>{alpha,beta});
    Device<unsigned char> scratch(4096);
    const void *cp=has_c ? (in_place ? dd.p : dc.p) : nullptr;
    ctx.set(CUBLASLT_MATMUL_DESC_TRANSA,ta ? T : N);
    ctx.set(CUBLASLT_MATMUL_DESC_TRANSB,tb ? T : N);
    ctx.set(CUBLASLT_MATMUL_DESC_EPILOGUE,epilogue);
    if (epilogue & CUBLASLT_EPILOGUE_BIAS) {
        ctx.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER,dv.p);
        ctx.set(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,F);
        ctx.set(CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE,int64_t(m));
    }
    if (device) ctx.set(CUBLASLT_MATMUL_DESC_POINTER_MODE,CUBLASLT_POINTER_MODE_DEVICE);
    uint64_t limit=4096;
    BLAS(cublasLtMatmulPreferenceSetAttribute(ctx.pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                            &limit,sizeof(limit)));
    cublasLtMatmulHeuristicResult_t candidate[2]{};
    int returned=-1;
    BLAS(cublasLtMatmulAlgoGetHeuristic(ctx.h,ctx.op,a.desc,b.desc,cdesc,d.desc,ctx.pref,2,candidate,&returned));
    CHECK(returned==1 && candidate[0].state==CUBLAS_STATUS_SUCCESS && candidate[0].workspaceSize==0);
    cudaStream_t stream=nullptr;
    CUDA(cudaStreamCreate(&stream));
    BLAS(cublasLtMatmul(ctx.h,ctx.op,device ? scalars.p : &alpha,da.p,a.desc,db.p,b.desc,
        device ? scalars.p+1 : &beta,cp,cdesc,dd.p,d.desc,&candidate[0].algo,scratch.p,limit,stream));
    CUDA(cudaStreamSynchronize(stream)); CUDA(cudaStreamDestroy(stream));

    auto unchanged=dc.read();
    CHECK(!std::memcmp(unchanged.data(),ch.data(),ch.size()*sizeof(Out)));
    const auto out=dd.read();
    double err=0,ref=0;
    for (size_t i=0;i<out.size();++i) {
        if (i%d.ld>=size_t(d.row?n:m)) { CHECK(float(out[i])==float(gold[i])); continue; }
        const double delta=float(out[i])-float(gold[i]);
        CHECK(std::isfinite(delta));
        err+=delta*delta; ref+=double(gold[i])*double(gold[i]);
    }
    const double relative=std::sqrt(err/std::max(ref,1e-30));
    std::printf("Lt input=%d output=%d order=%c%c%c transpose=%d,%d batch=%d C=%d epilogue=%d L2=%.8g\n",
                dtype<In>(),dtype<Out>(),a.row?'R':'C',b.row?'R':'C',d.row?'R':'C',
                ta,tb,count,int(residual),int(epilogue),relative);
    CHECK(relative<=(dtype<Out>()==F ? 3e-4 : dtype<Out>()==H ? 1e-3 : 8e-3));
    return relative;
}

void validation() {
    Light ctx;
    Matrix a(F,4,8,false,0,2),b(F,8,6,false,0,2),d(F,4,6,false,0,2);
    constexpr auto bad=CUBLAS_STATUS_INVALID_VALUE, no=CUBLAS_STATUS_NOT_SUPPORTED;
    cublasLtMatmulDesc_t wrong=nullptr;
    CHECK(cublasLtMatmulDescCreate(&wrong,CUBLAS_COMPUTE_16F,H)==no);
    cublasLtMatrixLayout_t oversized=nullptr;
    CHECK(cublasLtMatrixLayoutCreate(&oversized,F,UINT64_MAX,3,1)==bad);
    CHECK(cublasLtMatrixLayoutCreate(&oversized,CUDA_R_64F,3,3,3)==no);
    size_t written=0;
    BLAS(cublasLtMatrixLayoutGetAttribute(a.desc,CUBLASLT_MATRIX_LAYOUT_ROWS,nullptr,0,&written));
    CHECK(written==sizeof(uint64_t));
    uint64_t rows=0;
    BLAS(cublasLtMatrixLayoutGetAttribute(a.desc,CUBLASLT_MATRIX_LAYOUT_ROWS,&rows,sizeof(rows),nullptr));
    CHECK(rows==4);
    CHECK(cublasLtMatrixLayoutGetAttribute(a.desc,CUBLASLT_MATRIX_LAYOUT_ROWS,&rows,2,&written)==bad);
    cublasLtOrder_t order=CUBLASLT_ORDER_COL32;
    CHECK(cublasLtMatrixLayoutSetAttribute(d.desc,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof(order))==no);
    CHECK(cublasLtMatrixLayoutSetAttribute(d.desc,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,1)==bad);
    cublasLtMatmulHeuristicResult_t candidate{};
    int returned=-1;
    auto plan=[&] {
        return cublasLtMatmulAlgoGetHeuristic(ctx.h,ctx.op,a.desc,b.desc,nullptr,d.desc,
                                            ctx.pref,1,&candidate,&returned);
    };
    d.set(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,d.stride-1);
    CHECK(plan()==bad && returned==0);
    d.set(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,INT64_MAX);
    CHECK(plan()==bad);
    d.set(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,d.stride);
    ctx.set(CUBLASLT_MATMUL_DESC_TRANSA,T); CHECK(plan()==bad);
    ctx.set(CUBLASLT_MATMUL_DESC_TRANSA,N); BLAS(plan());
    Device<float> left(a.elements()),right(b.elements()),result(std::vector<float>(d.elements()+1,91));
    const float one=1,beta=-1;
    auto invoke=[&](const void *prior, const cublasLtMatmulAlgo_t *algo=nullptr) {
        return cublasLtMatmul(ctx.h,ctx.op,&one,left.p,a.desc,right.p,b.desc,&beta,
                              prior,d.desc,result.p,d.desc,algo,nullptr,0,nullptr);
    };
    cublasLtMatmulAlgo_t fake{};
    CHECK(invoke(result.p,&fake)==no);
    CHECK(invoke(nullptr)==bad);
    CHECK(invoke(result.p+1)==bad);
    ctx.set(CUBLASLT_MATMUL_DESC_EPILOGUE,CUBLASLT_EPILOGUE_BIAS);
    CHECK(invoke(result.p)==bad); // missing bias
    ctx.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER,result.p);
    CHECK(invoke(result.p)==bad); // alias
    ctx.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER,left.p+a.elements()-3);
    CHECK(invoke(result.p)==bad); // truncated bias
    ctx.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER,left.p);
    ctx.set(CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE,INT64_MAX);
    CHECK(invoke(result.p)==bad);
    float *saved=nullptr;
    BLAS(cublasLtMatmulDescGetAttribute(ctx.op,CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                       &saved,sizeof(saved),&written));
    CHECK(saved==left.p && written==sizeof(void *));
    for (auto val : result.read()) CHECK(val==91);
    cublasLtMatrixLayout_t stale=nullptr;
    BLAS(cublasLtMatrixLayoutCreate(&stale,F,4,4,4));
    BLAS(cublasLtMatrixLayoutDestroy(stale));
    CHECK(cublasLtMatrixLayoutDestroy(stale)==bad);
    std::puts("Lt descriptor, workspace, bias and alias validation passed");
}
int main() {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    validation();
    exercise<half,float>(row_a|row_b|row_cd|trans_b,2,1,Residual::distinct,CUBLASLT_EPILOGUE_BIAS);
    exercise<nv_bfloat16,float>(trans_a,1,1,Residual::same,CUBLASLT_EPILOGUE_GELU_BIAS);
    exercise<float,float>(row_a|row_cd|trans_a,2,3,Residual::broadcast,CUBLASLT_EPILOGUE_RELU_BIAS,0.75f,true);
    exercise<half,half>(row_b|trans_b,0,2,Residual::none,CUBLASLT_EPILOGUE_RELU);
    exercise<nv_bfloat16,nv_bfloat16>(row_a|row_b|row_cd,0,4,Residual::distinct,CUBLASLT_EPILOGUE_BIAS);
    exercise<float,float>(0,0,4,Residual::same,CUBLASLT_EPILOGUE_DEFAULT);
    exercise<float,float>(row_cd,2,2,Residual::broadcast,CUBLASLT_EPILOGUE_GELU,0.0f);
#ifdef CPU_TEST_ONLY
    for (int mask=0; mask<32; ++mask)
        exercise<half,float>(mask,3,3,Residual::distinct,CUBLASLT_EPILOGUE_GELU_BIAS);
    std::puts("all Lt layout/transpose CPU mock combinations passed");
#else
    std::puts("K200 cuBLASLt source subset checks passed");
#endif
}
