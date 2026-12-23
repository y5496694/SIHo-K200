// Offline replay of both PDs of split attention. No SDK or device needed.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

static void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
static void trace(const void *addr,int bytes,bool read,int tid);
#define D27_TEST
#define D27_CL_ONLY
#define D27_DMA_TRACE trace
#include "test-transport.h"
#include "attn_half.inc"
#include "rope_batch.inc"

namespace {
constexpr int batch=8,context=4096;
alignas(64) float query[batch*12288],kv[context*2048],ref[batch*6144];
alignas(64) float halfq[batch*6144],halfkv[context*1024],result[2][batch*3072+32];
alignas(64) float joined[batch*6144+32],packed[batch*7168],rotated[batch*12288];
alignas(64) float keys[batch*1024],values[batch*1024],query_w[256],key_w[256];
struct Worker {
    int count,group,reads,limit,writes,work;
};
struct Audit {
    Worker workers[64];
    int owner[batch*12],writes[batch*12];
};
Audit audit;
enum Phase { skip, attention, rotation, join };
Phase phase;
int source_reads[batch*28],pair_writes[batch*14];
int join_reads[2][batch*16],join_writes[batch*32];
int rows,pos;
float *output;

int slot(const void *addr,const float *base,int count,int stride) {
    auto offset=uintptr_t(addr)-uintptr_t(base);
    auto size=stride*sizeof(float);
    if(offset>=count*size)return -1;
    require(offset%size==0,"unaligned head or output tile");
    return int(offset/size);
}
}

static void trace(const void *addr,int bytes,bool read,int tid) {
    if(phase==skip)return;
    if(phase==rotation) {
        if(read) {
            if(addr==query_w || addr==key_w) {
                require(bytes==1024,"weight width");
                return;
            }
            int i=slot(addr,packed,rows*28,256);
            require(i>=0,"read past packed projection");
            if(i%28<24) {
                require(i%2==0 && bytes==2048,"query/gate read");
                ++source_reads[i+1];
            } else require(bytes==1024,"K/V input width");
            ++source_reads[i];
        } else {
            require(bytes==2048,"expected a paired output");
            int i=slot(addr,halfq,rows*12,512);
            if(i<0) {
                i=slot(addr,halfkv,context*2,512);
                require(i>=0,"write outside split K/V");
                int row=(i/4)*2+(i&1)-pos;
                require(row>=0 && row<rows,"write outside active K/V rows");
                i=rows*12+row*2+(i/2)%2;
            }
            ++pair_writes[i];
        }
        return;
    }
    if(phase==join) {
        require(bytes==768,"incorrect join transfer");
        if(read) {
            for(int pd=0;pd<2;++pd) {
                int i=slot(addr,result[pd]+16,rows*16,192);
                if(i>=0){++join_reads[pd][i];return;}
            }
            throw std::runtime_error("read outside active output halves");
        }
        int i=slot(addr,joined+16,rows*32,192);
        require(i>=0,"write beyond joined output");
        ++join_writes[i];
        return;
    }
    auto &w=audit.workers[tid];
    if(read) {
        auto offset=uintptr_t(addr)-uintptr_t(halfq);
        if(offset<sizeof(halfq)) {
            require(bytes==2048 && offset%2048==0 && offset<rows*6144*sizeof(float),"query out of range");
            int head=int(offset/2048);
            require(!audit.owner[head] && w.count<2 && !w.reads,"unexpected query read");
            int group=(head%12)/6;
            if(w.count)require(group==w.group,"worker crossed KV groups");
            w.group=group;
            ++w.count;
            audit.owner[head]=tid+1;
            int length=pos+head/12+1;
            w.limit=std::max(w.limit,length);
            w.work+=length;
        } else {
            require(w.count && w.reads<w.limit,"K/V read beyond causal boundary");
            int n=std::min(w.limit-w.reads,2);
            require(bytes==2048*n && !(w.reads&1),"wrong time-pair width");
            require(addr==halfkv+(w.reads+w.group)*1024,"K/V stride, group or order");
            w.reads+=n;
        }
    } else {
        auto offset=uintptr_t(addr)-uintptr_t(output);
        require(bytes==1024 && offset%1024==0 && offset<rows*3072*sizeof(float),"output boundary");
        int head=int(offset/1024);
        require(audit.owner[head]==tid+1 && ++audit.writes[head]==1,"duplicate or incorrect write");
        ++w.writes;
    }
}

static void test_half(int pd) {
    for(int r=0;r<rows;++r)
        std::copy_n(query+r*12288+pd*6144,6144,halfq+r*6144);
    for(int t=0;t<pos+rows;++t)for(int g=0;g<2;++g)
        std::copy_n(kv+t*2048+pd*1024+g*512,512,halfkv+((t/2)*4+g*2+(t&1))*512);
    output=result[pd]+16;
    std::fill_n(result[pd],batch*3072+32,99.f);
    audit={};
    phase=attention;
    for(worker=0;worker<64;++worker)d27_attnh(output,halfq,halfkv,pos,rows);
    phase=skip;
    int active=0,min_work=100000,max_work=0;
    for(const auto &w:audit.workers) {
        require(w.count==w.writes && w.reads==w.limit,"missing output or redundant K/V reads");
        active+=(w.count>0);
        if(w.count==2){
            min_work=std::min(min_work,w.work);
            max_work=std::max(max_work,w.work);
        }
    }
    require(active==std::min(rows*12,64) && max_work-min_work<=1,"unbalanced work");
    for(int i=0;i<rows*12;++i)require(audit.writes[i]==1,"missing output head");
    for(int r=0;r<rows;++r)require(!std::memcmp(output+r*3072,ref+r*6144+pd*3072,3072*sizeof(float)),
                                  "FP32 result mismatch");
    for(int i=0;i<16;++i)require(result[pd][i]==99.f && output[rows*3072+i]==99.f,"padding overwritten");
}

static void test_join() {
    std::fill_n(joined,batch*6144+32,77.f);
    std::memset(join_reads,0,sizeof(join_reads));
    std::fill_n(join_writes,rows*32,0);
    phase=join;
    for(worker=63;worker>=0;--worker)d27_joinh(joined+16,result[0]+16,result[1]+16,rows);
    phase=skip;
    for(auto &pd:join_reads)for(int i=0;i<rows*16;++i)require(pd[i]==1,"join read coverage");
    for(int i=0;i<rows*32;++i)require(join_writes[i]==1,"join write coverage");
    require(!std::memcmp(joined+16,ref,rows*6144*sizeof(float)),"joined attention mismatch");
    for(int i=0;i<16;++i)
        require(joined[i]==77.f && joined[16+rows*6144+i]==77.f,"join padding overwritten");
}

static void test_rotation() {
    std::copy_n(query,rows*12288,rotated);
    for(int r=0;r<rows;++r)for(worker=0;worker<64;++worker)
        d27_rope(rotated+r*12288,kv,keys+r*1024,values+r*1024,query_w,key_w,pos+r);
    for(int pd=0;pd<2;++pd) {
        for(int r=0;r<rows;++r) {
            float *src=packed+r*7168;
            std::copy_n(query+r*12288+pd*6144,6144,src);
            std::copy_n(keys+r*1024+pd*512,512,src+6144);
            std::copy_n(values+r*1024+pd*512,512,src+6656);
        }
        std::fill_n(source_reads,rows*28,0);
        std::fill_n(pair_writes,rows*14,0);
        phase=rotation;
        for(worker=63;worker>=0;--worker)
            d27_ropeh(halfq,halfkv,packed,query_w,key_w,pos,rows);
        phase=skip;
        for(int i=0;i<rows*28;++i)require(source_reads[i]==1,"packed Q/K/V coverage");
        for(int i=0;i<rows*14;++i)require(pair_writes[i]==1,"rotated head coverage");
        for(int r=0;r<rows;++r) {
            require(!std::memcmp(halfq+r*6144,rotated+r*12288+pd*6144,6144*sizeof(float)),
                    "split query/gate mismatch");
            int t=pos+r;
            for(int g=0;g<2;++g)
                require(!std::memcmp(halfkv+((t/2)*4+g*2+(t&1))*512,kv+t*2048+pd*1024+g*512,512*sizeof(float)),
                        "split K/V mismatch");
        }
    }
}

int main() {
    uint32_t seed=137;
    auto sample=[&](){seed=seed*1664525u+1013904223u;return (int(seed>>16)-32768)/16384.f;};
    for(float &x:query)x=sample();
    for(float &x:kv)x=sample();
    for(float &x:keys)x=sample();
    for(float &x:values)x=sample();
    for(float &x:query_w)x=1.f+sample();
    for(float &x:key_w)x=.5f+sample();
    // Tied logits and softmax underflow on both halves.
    for(int h=0;h<batch*24;h+=12) {
        std::fill_n(query+512*h,256,0.f);
        for(int i=0;i<256;++i)query[(h+1)*512+i]*=256.f;
    }
    int cases=0;
    for(int start:{0,7,511,context})for(rows=1;rows<=batch;++rows) {
        pos=start==context?context-rows:start;
        for(worker=0;worker<64;++worker) {
            if(rows==1)d27_attn(ref,query,kv,pos);
            else d27_attnb(ref,query,kv,pos,rows);
        }
        for(int pd=0;pd<2;++pd){test_half(pd);++cases;}
        test_join();
    }
    // The reference RoPE writes the active KV window. Do this after all
    // attention inputs have been compared against the original random cache.
    for(int start:{0,7,511,context})for(rows=1;rows<=batch;++rows) {
        pos=start==context?context-rows:start;
        test_rotation();
    }
    std::printf("Split attention: %d bitwise matches, rows 1..8, both halves, causal DMA coverage\n",cases);
    std::printf("Split RoPE: %d halves, join: %d batches matching full-width results and DMA bounds\n",cases,cases/2);
}
