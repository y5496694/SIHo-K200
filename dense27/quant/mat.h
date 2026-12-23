#pragma once
#include <cstddef>
#include "d27-rows.h"
// Persistent storage is caller-owned, HBM-aligned to 256 B on PD pd.
// Weights are packed once from an N-by-K GGUF matrix. X,Y are contiguous FP32.
size_t dense_size(int k,int n,bool q6);
bool dense_pack(int pd,void *weights,const void *src_host,int k,int n,bool q6);
bool dense_mat(int pd,float *y,const void *weights,const float *x,int k,int n,bool q6);
bool dense_pair(int pd,float *a,float *b,const void *wa,const void *wb,const float *x,int k,int n);
void dense_cleanup();
// Each PD stores one half of the 17408-wide hidden dimension.
bool dense_ffn_pack(int pd,void *gate,void *up,void *down,const void *src_gate,const void *src_up,const void *src_down);
bool dense_ffn(int pd,float *y,const float *x,const void *gate0,const void *gate1);
// Prefill only, compact FP32 matrices. Rows in [2,16], no cross-row padding.
bool dense_many(int pd,float *y,const void *weights,const float *x,int k,int n,int rows);
bool dense_ffn_many(int pd,float *y,const float *x,const void *gate0,const void *gate1,int rows);
// Short TP FFN only. Both results are on pd after the peer copy completes.
// Borrowed [rows,5120] FP32 scratch. Consume on the same default stream
// before any further dense_* call. The two buffers are read-only.
struct DenseFFNParts {const float *local,*incoming;};
bool dense_ffn_parts(int pd,DenseFFNParts &parts,const float *x,
                     const void *gate0,const void *gate1,int rows);
// Split [n,5120] query into two halves on PD0 and PD1. Return [rows,n] to pd.
// If suffix is supplied, the first n/2 columns are in y and the rest,
// including the local auxiliary projection, go into suffix.
bool dense_query(int pd,float *y,const float *x,const void *w0,const void *w1,int n,int rows,float *suffix=nullptr);
// Keep Q/G/K/V on the PD that will evaluate that half of the attention.
bool dense_gdn_query(int pd,float *y0,float *y1,const float *x,const void *w0,const void *w1,int rows);
bool dense_attention_query(int pd,float *y0,float *y1,const float *x,const void *w0,const void *w1,int rows);
// Output projection. PD0 and PD1 hold consecutive [2560,6144] Q4_0 shards.
// X [rows,6144] and Y [rows,5120] are on pd, 64-byte aligned, rows in [1,8].
// With halves, Y holds two consecutive [rows,2560] shards for resnorm.
bool dense_projection(int pd,float *y,const float *x,const void *w0,const void *w1,int rows,bool halves=false);
// Use a single activation per PD for four vocabulary tiles each.
// x on PD1. Return the lower 124160 logits in remote (PD0) and upper in y (PD1).
bool dense_vocab(float *y,float *remote,const float *x,void *const *head);
namespace d27_vocab {
// Select once before packing. 0 = original, 1 = packed head, 2 = also
// pair independent MTP rows. An older runtime can only select mode 0.
int mode(bool mtp);
constexpr int packed_widths[15]={8704,8704,8704,8704,8704,8704,8704,8704,
                                  8704,8704,8704,8704,8704,8704,2304};
bool pack(int pd,void *weights,const void *src,int width);
// Normalized input [rows,5120] on PD1. Output [rows,124160] on each
// chip, with row count 1 or 2. The two-row path needs independent leases.
bool scores(float *y,float *remote,const float *x,void *const *head,int rows);
constexpr int pair_widths[15]={8704,8704,8704,8704,8704,8704,8704,8704,
                                8704,8704,8704,8704,10240,5120,4352};


constexpr int widths[13]={10240,10240,10240,10240,10240,10240,10240,10240,10240,10240,8704,8704,4352};
}
bool dense_vocab_stream(float *y,float *remote,const float *x,void *const *head);
bool dense_vocab_paired(float *y,float *remote,const float *x,void *const *head);
