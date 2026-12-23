#pragma once
#include "test_support.h"
#include "cublasLt.h"

struct Light {
    cublasLtHandle_t h=nullptr;
    cublasLtMatmulDesc_t op=nullptr;
    cublasLtMatmulPreference_t pref=nullptr;
    Light() {
        BLAS(cublasLtCreate(&h));
        BLAS(cublasLtMatmulDescCreate(&op,ACC,F));
        BLAS(cublasLtMatmulPreferenceCreate(&pref));
    }
    ~Light() {
        BLAS(cublasLtMatmulPreferenceDestroy(pref));
        BLAS(cublasLtMatmulDescDestroy(op));
        BLAS(cublasLtDestroy(h));
    }
    template<class V> void set(cublasLtMatmulDescAttributes_t attr, V v) {
        BLAS(cublasLtMatmulDescSetAttribute(op,attr,&v,sizeof(v)));
    }
};

struct Matrix {
    cublasLtMatrixLayout_t desc=nullptr;
    bool row;
    int64_t ld, stride;
    int batches;
    Matrix(cudaDataType_t type,int m,int n,bool row_major,int pad,int count,bool broadcast=false)
        : row(row_major),ld(broadcast ? 0 : (row ? n : m)+pad),
          stride(ld ? (row ? m : n)*ld : (row ? n : m)),batches(count) {
        BLAS(cublasLtMatrixLayoutCreate(&desc,type,m,n,ld));
        set(CUBLASLT_MATRIX_LAYOUT_ORDER,row ? CUBLASLT_ORDER_ROW : CUBLASLT_ORDER_COL);
        set(CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,count);
        set(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,stride);
    }
    ~Matrix() { BLAS(cublasLtMatrixLayoutDestroy(desc)); }
    template<class V> void set(cublasLtMatrixLayoutAttribute_t attr, V v) {
        BLAS(cublasLtMatrixLayoutSetAttribute(desc,attr,&v,sizeof(v)));
    }
    size_t elements() const { return size_t(stride)*batches; }
    size_t operator()(int batch,int i,int j) const {
        return size_t(batch)*stride+(row ? i*ld+j : j*ld+i);
    }
};
