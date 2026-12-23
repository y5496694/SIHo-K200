#ifndef K200_LIBRARY_TYPES_H
#define K200_LIBRARY_TYPES_H
/* Source API. Values outside the bridge's supported table are rejected. */
typedef enum cudaDataType {
    CUDA_R_32F = 0, CUDA_R_64F = 1, CUDA_R_16F = 2, CUDA_R_8I = 3,
    CUDA_C_32F = 4, CUDA_C_64F = 5, CUDA_R_8U = 8, CUDA_R_32I = 10,
    CUDA_R_32U = 12, CUDA_R_16BF = 14,
    CUDA_R_8F_E4M3 = 28, CUDA_R_8F_E5M2 = 29
} cudaDataType_t;
typedef cudaDataType_t cudaDataType;
#endif
