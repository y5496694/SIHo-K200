#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// Inputs and outputs are dense host buffers. W is [N,K] for X[M,K] @ W.T.
int k200_sgemm(int m, int n, int k, const float *x, const float *w, float *y);
const char *k200_error(void);

typedef struct {
    int batch, channels, height, width, filters, kh, kw, sh, sw, ph, pw;
} ConvShape;
typedef struct {
    uint64_t pds, hits, uploaded, downloaded, resident;
} Transfer;
void *kl1_open(int devices, int cache_mib, int pack);
void kl1_close(void *handle);
int kl1_mm(void *handle, int m, int n, int k, const float *x, const float *w,
           float *y, uint64_t key, Transfer *t);
// BMM takes the conventional right operand [batch,K,N], with no transpose.
int kl1_bmm(void *handle, int batch, int m, int n, int k, const float *x,
            const float *b, float *y, Transfer *t);
int kl1_conv(void *handle, const ConvShape *shape, const float *x, const float *w,
             float *y, uint64_t key, Transfer *t);
#ifdef __cplusplus
}
#endif
