#include <cuda_runtime.h>
#include <cudnn.h>
#include <k200_cudnn.h>

/* Compile this call site as C11. */
cudnnStatus_t infer(cudnnHandle_t h, cudnnTensorDescriptor_t xdesc, const void *x,
                    cudnnFilterDescriptor_t fdesc, const void *w,
                    cudnnConvolutionDescriptor_t cv, cudnnTensorDescriptor_t ydesc, void *y) {
    float alpha = 1.0f, beta = 0.0f;
    cudnnConvolutionFwdAlgoPerf_t choice;
    int returned = 0;
    cudnnStatus_t rc = cudnnGetConvolutionForwardAlgorithm_v7(h, xdesc, fdesc, cv, ydesc,
                                                              1, &returned, &choice);
    if (rc != CUDNN_STATUS_SUCCESS) return rc;
    if (returned != 1 || choice.memory) return CUDNN_STATUS_NOT_SUPPORTED;
    return cudnnConvolutionForward(h, &alpha, xdesc, x, fdesc, w, cv, choice.algo,
                                   NULL, 0, &beta, ydesc, y);
}

/* Common SE block operations after descriptor setup. */
cudnnStatus_t channel_gate(cudnnHandle_t h, cudnnReduceTensorDescriptor_t avg,
        cudnnOpTensorDescriptor_t mul, cudnnTensorDescriptor_t xdesc, const void *x,
        cudnnTensorDescriptor_t channels, void *gain, void *out) {
    const float one = 1.0f, zero = 0.0f;
    size_t bytes = 1;
    cudnnStatus_t rc = cudnnGetReductionWorkspaceSize(h, avg, xdesc, channels, &bytes);
    if (rc != CUDNN_STATUS_SUCCESS) return rc;
    if (bytes) return CUDNN_STATUS_NOT_SUPPORTED;
    rc = cudnnReduceTensor(h, avg, NULL, 0, NULL, 0, &one, xdesc, x, &zero, channels, gain);
    if (rc != CUDNN_STATUS_SUCCESS) return rc;
    return cudnnOpTensor(h, mul, &one, xdesc, x, &one, channels, gain, &zero, xdesc, out);
}

/* A strided decoder, with the output extent chosen by the caller. */
cudnnStatus_t decode(cudnnHandle_t h, cudnnTensorDescriptor_t ydesc, const void *dy,
        cudnnFilterDescriptor_t filter, const void *w, cudnnConvolutionDescriptor_t conv,
        cudnnTensorDescriptor_t xdesc, void *dx) {
    const float one=1.0f, zero=0.0f;
    int count=0;
    size_t bytes=1;
    cudnnConvolutionBwdDataAlgoPerf_t result;
    cudnnStatus_t rc=cudnnGetConvolutionBackwardDataAlgorithm_v7(
        h, filter, ydesc, conv, xdesc, 1, &count, &result);
    if (rc!=CUDNN_STATUS_SUCCESS) return rc;
    if (count!=1 || result.status!=CUDNN_STATUS_SUCCESS) return CUDNN_STATUS_NOT_SUPPORTED;
    rc=cudnnGetConvolutionBackwardDataWorkspaceSize(
        h, filter, ydesc, conv, xdesc, result.algo, &bytes);
    if (rc!=CUDNN_STATUS_SUCCESS) return rc;
    if (bytes) return CUDNN_STATUS_NOT_SUPPORTED;
    return cudnnConvolutionBackwardData(h, &one, filter, w, ydesc, dy, conv, result.algo,
                                        NULL, 0, &zero, xdesc, dx);
}
