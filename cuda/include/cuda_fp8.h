#ifndef K200_CUDA_FP8_H
#define K200_CUDA_FP8_H
/* Host storage and conversion subset. No FP8 device arithmetic. */
#include <stdint.h>
#include <string.h>

typedef uint8_t __nv_fp8_storage_t;
typedef enum __nv_fp8_interpretation_t { __NV_E4M3=0, __NV_E5M2=1 } __nv_fp8_interpretation_t;
typedef enum __nv_saturation_t { __NV_NOSAT=0, __NV_SATFINITE=1 } __nv_saturation_t;

static inline float k200_fp8_bits_to_float(__nv_fp8_storage_t value,
                                           __nv_fp8_interpretation_t interpretation) {
    const int e4=interpretation==__NV_E4M3;
    const unsigned m=e4 ? 3u : 2u;
    const uint32_t fraction=value&((1u<<m)-1u), exponent=(value&127u)>>m;
    const uint32_t sign=((uint32_t)value&128u)<<24;
    if (!exponent) {
        const float v=(float)fraction*(e4 ? 1.f/512.f : 1.f/65536.f);
        return sign ? -v : v;
    }
    uint32_t bits;
    if ((e4 && (value&127u)==127u) || (!e4 && exponent==31u))
        bits=sign|(fraction ? 0x7fc00000u : 0x7f800000u);
    else bits=sign|((exponent+(e4 ? 120u : 112u))<<23)|(fraction<<(23u-m));
    float out;
    memcpy(&out,&bits,sizeof(out));
    return out;
}

static inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(float value, __nv_saturation_t saturate,
                                                       __nv_fp8_interpretation_t interpretation) {
    uint32_t bits;
    memcpy(&bits,&value,sizeof(bits));
    const uint32_t sign=(bits>>24)&128u, exponent=(bits>>23)&255u, fraction=bits&0x7fffffu;
    if (exponent==255u && fraction) return (uint8_t)(sign|127u);
    const int e4=interpretation==__NV_E4M3;
    const unsigned m=e4 ? 3u : 2u, maximum=e4 ? 126u : 123u;
    const int biased=(int)exponent-(e4 ? 120 : 112);
    const unsigned shift=23u-m+(unsigned)(biased<1 ? 1-biased : 0);
    if (shift>24u) return (uint8_t)sign;
    // Round directly from FP32, including ties adjacent to subnormals and
    // the finite limit. A temporary FP16 would introduce double rounding.
    const uint32_t sig=0x800000u|fraction, half_ulp=1u<<(shift-1u);
    const uint32_t low=sig&((1u<<shift)-1u);
    uint32_t rounded=(biased>0 ? ((unsigned)(biased-1)<<m) : 0u)+(sig>>shift);
    if (low>half_ulp || (low==half_ulp && (rounded&1u))) ++rounded;
    if (rounded>maximum) rounded=saturate==__NV_SATFINITE ? maximum : (e4 ? 127u : 124u);
    return (uint8_t)(sign|rounded);
}

typedef struct __nv_fp8_e4m3 {
    __nv_fp8_storage_t __x;
#ifdef __cplusplus
    __nv_fp8_e4m3() = default;
    explicit __nv_fp8_e4m3(float f) : __x(__nv_cvt_float_to_fp8(f,__NV_SATFINITE,__NV_E4M3)) {}
    explicit operator float() const { return k200_fp8_bits_to_float(__x,__NV_E4M3); }
#endif
} __nv_fp8_e4m3;
typedef struct __nv_fp8_e5m2 {
    __nv_fp8_storage_t __x;
#ifdef __cplusplus
    __nv_fp8_e5m2() = default;
    explicit __nv_fp8_e5m2(float f) : __x(__nv_cvt_float_to_fp8(f,__NV_SATFINITE,__NV_E5M2)) {}
    explicit operator float() const { return k200_fp8_bits_to_float(__x,__NV_E5M2); }
#endif
} __nv_fp8_e5m2;
#endif
