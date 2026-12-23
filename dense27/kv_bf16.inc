#pragma once
#ifndef D27_TEST
#include "ops.inc"
#endif
// The target's split KV record contains one rotated key and one value.
// Pack two RNE bfloat16 values into a 32-bit word. GDN state
// remains FP32. Only the current layer needs expanded history.
#if defined(D27_TEST) || defined(OP_kvbf)
#include "bf16_bits.inc"
extern "C" __global__ void d27_kvbf(float *working,unsigned *storage,int pos,int rows,int capacity){
    if(capacity<32 || capacity>14336 || rows<1 || rows>128 || pos<0 || pos>capacity-rows)return;
    __local__ __attribute__((aligned(64))) unsigned words[1024],expanded[2048];
    const int tid=D27_TID,paired=pos&~1;
    // The first paired time steps are immutable and consist of whole
    // time-pairs. Expand 4 consecutive 512-value records together.
    for(int id=tid;id<(pos>>1);id+=64){
        GM2LM(storage+id*1024,words,4096);
#ifndef D27_TEST
#pragma clang loop unroll_count(64)
#endif
        for(int i=0;i<1024;++i){
            const unsigned v=words[i];
            expanded[2*i]=v<<16;
            expanded[2*i+1]=v&0xffff0000u;
        }
        LM2GM(expanded,working+id*2048,4096);
        LM2GM(expanded+1024,working+id*2048+1024,4096);
    }
    // Handle a possible unpaired old token alongside new tokens.
    // Read and write only individual active records in this tail.
    for(int id=2*paired+tid;id<2*(pos+rows);id+=64){
        const int token=id>>1;
        const int record=(id&~3)+2*(id&1)+(token&1);
        if(token>=pos){
            GM2LM(working+record*512,expanded,2048);
#ifndef D27_TEST
#pragma clang loop unroll_count(4)
#endif
            for(int i=0;i<256;++i)
                words[i]=d27_bfloat_bits(expanded[i*2])|(d27_bfloat_bits(expanded[i*2+1])<<16);
            LM2GM(words,storage+record*256,1024);
        }else{
            GM2LM(storage+record*256,words,1024);
        }
        // Round fresh keys as well. Every query sees the same cached
        // key/value bits regardless of the width of a later prefill tile.
#ifndef D27_TEST
#pragma clang loop unroll_count(8)
#endif
        for(int i=0;i<256;++i){
            const unsigned v=words[i];
            expanded[2*i]=v<<16;
            expanded[2*i+1]=v&0xffff0000u;
        }
        LM2GM(expanded,working+record*512,2048);
    }
}
#endif
