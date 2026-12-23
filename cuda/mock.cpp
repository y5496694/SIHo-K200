// Linked only by the standalone CPU checks.
#include "kl1.h"
#include <cassert>
#include <cstddef>
#include <cstring>
#include <vector>
#include <memory>

namespace {
int until_failure=0;
struct Mock {
    int budget;
    uint64_t key=0;
    std::vector<float> cached;
};
}
// A one-shot error to prove that the caller does not silently retry a
// rejected native product on another path. Used only by the offline tests.
extern "C" void mock_blas_fail_submit(int nth) {
    assert(nth>0);
    until_failure=nth;
}
extern "C" void *kl1_open(int count, int mib, int pack) {
    assert(count==0 && !pack && mib>=0 && mib<=512);
    auto e=std::make_unique<Mock>();
    e->budget=mib;
    return e.release();
}
extern "C" void kl1_close(void *engine) {
    delete static_cast<Mock *>(engine);
}
extern "C" int kl1_mm(void *engine, int m, int n, int k, const float *x, const float *w,
                       float *y, uint64_t key, Transfer *t) {
    if (until_failure && --until_failure==0) return -1;
    auto &e=*static_cast<Mock *>(engine);
    *t={};
    t->pds=1;
    t->uploaded=size_t(m)*k*4;
    t->downloaded=size_t(m)*n*4;
    if (key && key==e.key) {
        assert(e.cached.size()==size_t(n)*k);
        assert(!std::memcmp(e.cached.data(),w,e.cached.size()*4));
        w=e.cached.data();
        t->hits=1;
    } else {
        t->uploaded+=size_t(n)*k*4;
        if (key) {
            assert((size_t(e.budget)<<20)>=size_t(n)*k*4);
            e.key=key;
            e.cached.assign(w,w+size_t(n)*k);
        }
    }
    t->resident=e.cached.size()*4;
    for (int i=0; i<m; ++i)
        for (int j=0; j<n; ++j) {
            float sum=0;
            for (int l=0; l<k; ++l) sum+=x[size_t(i)*k+l]*w[size_t(j)*k+l];
            y[size_t(i)*n+j]=sum;
        }
    return 0;
}
extern "C" int kl1_bmm(void *engine, int count, int m, int n, int k, const float *x,
                        const float *b, float *y, Transfer *t) {
    if (until_failure && --until_failure==0) return -1;
    *t={};
    t->pds=1;
    t->uploaded=size_t(count)*(m+n)*k*4;
    t->downloaded=size_t(count)*m*n*4;
    t->resident=static_cast<Mock *>(engine)->cached.size()*4;
    for (int q=0; q<count; ++q)
        for (int i=0; i<m; ++i)
            for (int j=0; j<n; ++j) {
                float sum=0;
                for (int l=0; l<k; ++l) sum+=x[(size_t(q)*m+i)*k+l]*b[(size_t(q)*k+l)*n+j];
                y[(size_t(q)*m+i)*n+j]=sum;
            }
    return 0;
}
