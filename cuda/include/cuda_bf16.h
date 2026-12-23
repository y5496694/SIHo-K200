#ifndef K200_CUDA_BF16_H
#define K200_CUDA_BF16_H
#include <stdint.h>
#include <string.h>

static inline uint16_t k200_float_to_bfloat_bits(float value) {
    uint32_t x;
    memcpy(&x, &value, 4);
    if ((x & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((x >> 16) | 64u);
    return (uint16_t)((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}
static inline float k200_bfloat_bits_to_float(uint16_t value) {
    uint32_t x = (uint32_t)value << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}
typedef struct __nv_bfloat16 {
    uint16_t bits;
#ifdef __cplusplus
    __nv_bfloat16() = default;
    __nv_bfloat16(float f) : bits(k200_float_to_bfloat_bits(f)) {}
    operator float() const { return k200_bfloat_bits_to_float(bits); }
#endif
} __nv_bfloat16;
typedef __nv_bfloat16 nv_bfloat16;
static inline __nv_bfloat16 __ushort_as_bfloat16(unsigned short v) { __nv_bfloat16 b; b.bits = v; return b; }
static inline unsigned short __bfloat16_as_ushort(__nv_bfloat16 b) { return b.bits; }
static inline __nv_bfloat16 __float2bfloat16_rn(float f) { return __ushort_as_bfloat16(k200_float_to_bfloat_bits(f)); }
static inline __nv_bfloat16 __float2bfloat16(float f) { return __float2bfloat16_rn(f); }
static inline float __bfloat162float(__nv_bfloat16 b) { return k200_bfloat_bits_to_float(b.bits); }
#endif
