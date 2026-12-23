#pragma once
// Wide prefill only. Use 64 or 128 contiguous FP32 rows. All pointers are
// 64-byte aligned and buffers on the same PD must be disjoint. x belongs
// to owner, peer_input to the other PD. Numbered buffers always use that PD.
// Calls finish both devices and leave owner selected on successful return.
// K200_D27_WIDE_COMPACT=1 uses the local library's validated 64/128-row
// activation broadcast. peer_input remains reserved but is not written.

// x and peer_input each hold rows*k values. y0 and y1 hold rows*n0 and rows*n1.
// No join or output copy. Weights are dense_pack handles for each projection.
bool dense_wide_pair(int owner,const float *x,float *peer_input,int k,int n0,int n1,
                     const void *w0,const void *w1,float *y0,float *y1,int rows);

// g0/g1 are the gate handles from dense_ffn_pack. x, peer_input and each out
// hold rows*5120 values. Each gate and up holds rows*8704. SiLU(gate)*up
// replaces gate. The caller sums the completed partial outputs out0 and out1.
bool dense_wide_ffn(int owner,const float *x,float *peer_input,const void *g0,const void *g1,
                    float *gate0,float *gate1,float *up0,float *up1,float *out0,float *out1,int rows);
