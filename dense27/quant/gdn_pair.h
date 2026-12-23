#pragma once
// Optional GDN projection for rows 1..8, 64 or 128. The numbered buffers
// reside on the corresponding PD. x and peer_input reserve rows*5120
// floats on owner and peer respectively. Each a is [rows,4096] and each
// b is [rows,4352]. Buffers on the same PD must be disjoint and aligned
// to 64 bytes. Both outputs are complete on return, with owner selected.
bool dense_gdn_pair(int owner,const float *x,float *peer_input,
                    const void *left0,const void *right0,const void *left1,const void *right1,
                    float *a0,float *b0,float *a1,float *b1,int rows);
