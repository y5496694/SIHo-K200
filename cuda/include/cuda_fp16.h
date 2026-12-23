#ifndef K200_CUDA_FP16_H
#define K200_CUDA_FP16_H
/* CPU storage and round-to-nearest-even conversion helpers. */
#include <stdint.h>
#include <string.h>

static inline uint16_t k200_float_to_half_bits(float value) {
    uint32_t x;
    memcpy(&x, &value, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 255u, frac = x & 0x7fffffu;
    if (exp == 255u)
        return (uint16_t)(sign | (frac ? 0x7e00u | (frac >> 13) : 0x7c00u));
    if (exp > 142u) return (uint16_t)(sign | 0x7c00u);
    if (exp < 102u) return (uint16_t)sign;
    /* For a subnormal, align the explicit leading one with bit 10. */
    const uint32_t shift = exp < 113u ? 126u - exp : 13u;
    const uint32_t sig = exp < 113u ? frac | 0x800000u : frac;
    const uint32_t q = sig >> shift, midway = 1u << (shift - 1);
    const uint32_t tail = sig & (2 * midway - 1);
    const uint32_t round_up = tail > midway || (tail == midway && (q & 1u));
    const uint32_t high = exp < 113u ? 0u : (exp - 112u) << 10;
    return (uint16_t)(sign | (high + q + round_up));
}

static inline float k200_half_bits_to_float(uint16_t value) {
    const uint32_t sign = ((uint32_t)value & 0x8000u) << 16;
    uint32_t exp = (value >> 10) & 31u;
    uint32_t frac = value & 1023u;
    if (exp == 31u) {
        exp = 255u;
        if (frac) frac |= 512u;
    } else if (exp) exp += 112u;
    else if (frac) {
        exp = 113u;
        while (!(frac & 1024u)) { frac <<= 1; --exp; }
        frac &= 1023u;
    }
    const uint32_t x = sign | (exp << 23) | (frac << 13);
    float result;
    memcpy(&result, &x, 4);
    return result;
}

typedef struct __half {
    uint16_t bits;
#ifdef __cplusplus
    __half() = default;
    __half(float f) : bits(k200_float_to_half_bits(f)) {}
    operator float() const { return k200_half_bits_to_float(bits); }
#endif
} __half;
typedef __half half;

static inline __half __ushort_as_half(unsigned short v) { __half h; h.bits = v; return h; }
static inline unsigned short __half_as_ushort(__half h) { return h.bits; }
static inline __half __float2half_rn(float f) { return __ushort_as_half(k200_float_to_half_bits(f)); }
static inline __half __float2half(float f) { return __float2half_rn(f); }
static inline float __half2float(__half h) { return k200_half_bits_to_float(h.bits); }
#endif
