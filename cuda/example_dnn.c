/* A C11 host program using the public source-compatible APIs. */
#include <cuda_runtime.h>
#include <cudnn.h>
#include <math.h>
#include <stdio.h>

#define TRY(expr) do { int rc_ = (expr); if (rc_ != 0) { \
    fprintf(stderr, "%s returned %d\n", #expr, rc_); goto cleanup; \
} } while (0)

int main(void) {
    enum { C = 16, H = 16, W = 24, F = 32, pixels = H * W };
    float x[C * pixels], filter[F * C] = {0}, bias[F], y[F * pixels];
    const float one = 1.0f, zero = 0.0f;
    void *dx = NULL, *df = NULL, *db = NULL, *dy = NULL;
    cudnnHandle_t handle = NULL;
    cudnnTensorDescriptor_t input = NULL, output = NULL, channels = NULL;
    cudnnFilterDescriptor_t weights = NULL;
    cudnnConvolutionDescriptor_t conv = NULL;
    cudnnActivationDescriptor_t act = NULL;
    int n, c, h, w, result = 1;

    for (int i = 0; i < C * pixels; ++i) x[i] = (i % 127 - 63) / 64.0f;
    for (int f = 0; f < F; ++f) {
        filter[f * C + f % C] = 1.0f;
        bias[f] = (f - 16) / 64.0f;
    }
    TRY(cudnnCreate(&handle));
    TRY(cudnnCreateTensorDescriptor(&input));
    TRY(cudnnCreateTensorDescriptor(&output));
    TRY(cudnnCreateTensorDescriptor(&channels));
    TRY(cudnnCreateFilterDescriptor(&weights));
    TRY(cudnnCreateConvolutionDescriptor(&conv));
    TRY(cudnnCreateActivationDescriptor(&act));
    TRY(cudnnSetTensor4dDescriptor(input, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, C, H, W));
    TRY(cudnnSetFilter4dDescriptor(weights, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, F, C, 1, 1));
    TRY(cudnnSetConvolution2dDescriptor(conv, 0, 0, 1, 1, 1, 1,
                                        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    TRY(cudnnGetConvolution2dForwardOutputDim(conv, input, weights, &n, &c, &h, &w));
    if (n != 1 || c != F || h != H || w != W) goto cleanup;
    TRY(cudnnSetTensor4dDescriptor(output, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, c, h, w));
    TRY(cudnnSetTensor4dDescriptor(channels, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, c, 1, 1));
    TRY(cudnnSetActivationDescriptor(act, CUDNN_ACTIVATION_RELU, CUDNN_NOT_PROPAGATE_NAN, 0));

    TRY(cudaMalloc(&dx, sizeof x));
    TRY(cudaMalloc(&df, sizeof filter));
    TRY(cudaMalloc(&db, sizeof bias));
    TRY(cudaMalloc(&dy, sizeof y));
    TRY(cudaMemcpy(dx, x, sizeof x, cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(df, filter, sizeof filter, cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(db, bias, sizeof bias, cudaMemcpyHostToDevice));
    TRY(cudnnConvolutionBiasActivationForward(handle, &one, input, dx, weights, df,
        conv, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, NULL, 0, &zero, output, dy,
        channels, db, act, output, dy));
    TRY(cudaMemcpy(y, dy, sizeof y, cudaMemcpyDeviceToHost));

    for (int i = 0; i < F * pixels; ++i) {
        float ref = fmaxf(0.0f, x[i % (C * pixels)] + bias[i / pixels]);
        if (!isfinite(y[i]) || fabsf(y[i] - ref) > 0.001f) {
            fprintf(stderr, "y[%d] = %g, expected %g\n", i, y[i], ref);
            goto cleanup;
        }
    }
    puts("C11 convolution, bias and ReLU passed");
    result = 0;
cleanup:
    if (dy) cudaFree(dy);
    if (db) cudaFree(db);
    if (df) cudaFree(df);
    if (dx) cudaFree(dx);
    if (act) cudnnDestroyActivationDescriptor(act);
    if (conv) cudnnDestroyConvolutionDescriptor(conv);
    if (weights) cudnnDestroyFilterDescriptor(weights);
    if (channels) cudnnDestroyTensorDescriptor(channels);
    if (output) cudnnDestroyTensorDescriptor(output);
    if (input) cudnnDestroyTensorDescriptor(input);
    if (handle) cudnnDestroy(handle);
    return result;
}
