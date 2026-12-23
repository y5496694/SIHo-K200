#pragma once
// For finite v, form +/-0.5 with its sign and truncate toward zero.
// Both choices for signed zero give 0. Keep the original clamp.
// Four consecutive bytes share one aligned, little-endian word store.
static __device__ inline __attribute__((always_inline)) unsigned d27_code(float v) {
    float bias=from_bits((bits(v)&0x80000000u)|0x3f000000u);
    return unsigned(max(-127,min(127,int(v+bias))))&255u;
}
