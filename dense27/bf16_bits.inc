#pragma once
static __device__ inline unsigned d27_bfloat_bits(unsigned u){
    // Quiet NaNs even when truncation would otherwise leave an infinity.
    if((u&0x7fffffffu)>0x7f800000u)return (u>>16)|0x40u;
    return (u+0x7fffu+((u>>16)&1u))>>16;
}
