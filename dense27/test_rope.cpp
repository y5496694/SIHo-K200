// CPU replay of the KL1 kernels. Compile with -std=c++17 -O2 -ffp-contract=off.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
static void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
static void trace(const void *,int,bool,int);
#define D27_TEST
#define D27_CL_ONLY
#define D27_DMA_TRACE trace
#include "test-transport.h"
#include "rope_batch.inc"

namespace {
constexpr int max_rows=8,context=4096;
alignas(64) float query[max_rows*12288],expected_q[max_rows*12288];
alignas(64) float key[max_rows*1024],val[max_rows*1024],qw[256],kw[256];
alignas(64) float kv[context*2048],expected_kv[context*2048];
struct Record {
    int query_reads[max_rows*24],query_writes[max_rows*24];
    int key_reads[max_rows*4],val_reads[max_rows*4],cache_writes[max_rows*8];
    int workers[64];
};
Record record;
int pos,rows;
bool tracing;

// Return the index of a whole head. Reject accesses into a query's gate.
int slot(const void *addr,const float *base,int count,int stride){
    const auto offset=uintptr_t(addr)-uintptr_t(base);
    const auto bytes=stride*sizeof(float);
    if(offset>=count*bytes)return -1;
    require(offset%bytes==0,"not a head boundary");
    return int(offset/bytes);
}
uint32_t seed=129;
float sample(){
    seed=seed*1664525u+1013904223u;
    return (int(seed>>16)-32768)*(1.f/16384.f);
}
}

static void trace(const void *addr,int bytes,bool read,int tid){
    if(!tracing)return;
    if(!read)++record.workers[tid];
    if(int i=slot(addr,query,rows*24,512);i>=0){
        require(bytes==1024,"query gate touched");
        if(read)++record.query_reads[i];
        else ++record.query_writes[i];
        return;
    }
    if(read){
        require(bytes==1024,"incorrect head read length");
        if(addr==qw || addr==kw)return;
        if(int i=slot(addr,key,rows*4,256);i>=0){++record.key_reads[i];return;}
        if(int i=slot(addr,val,rows*4,256);i>=0){++record.val_reads[i];return;}
        throw std::runtime_error("unexpected global read");
    }
    int index=slot(addr,kv+pos*2048,rows*8,256);
    require(index>=0,"outside active KV window");
    if(rows==2)require(bytes==1024,"split K/V store width");
    else require(bytes==2048 && index%2==0,"paired K/V store width");
    ++record.cache_writes[index];
    if(bytes==2048)++record.cache_writes[index+1];
}

static void check(int start,int n){
    pos=start;
    rows=n;
    record={};
    for(float &x:query)x=sample();
    for(float &x:key)x=sample();
    for(float &x:val)x=sample();
    for(float &x:qw)x=sample()+1.f;
    for(float &x:kw)x=sample()-.125f;
    // Include a zero norm and magnitudes below the RMS epsilon.
    std::fill_n(query+512,256,0.f);
    for(int i=0;i<256;++i) key[i]*=1.e-6f;
    std::memcpy(expected_q,query,sizeof(query));
    std::fill_n(kv+pos*2048,rows*2048,77.f);
    for(int j=0;j<rows;++j){
        for(worker=0;worker<64;++worker){
            d27_rope(expected_q+12288*j,expected_kv,key+j*1024,val+j*1024,qw,kw,pos+j);
        }
    }
    tracing=true;
    // A different worker order exposes dependencies on partially written KV.
    for(int i=0;i<64;++i){
        worker=(i*31+pos)%64;
        d27_ropeb(query,kv,key,val,qw,kw,pos,rows);
    }
    tracing=false;
    require(!std::memcmp(query,expected_q,sizeof(query)),"query or gate mismatch");
    require(!std::memcmp(kv+pos*2048,expected_kv+pos*2048,rows*2048*sizeof(float)),"KV mismatch");
    for(int i=0;i<rows*24;++i)
        require(record.query_reads[i]==1 && record.query_writes[i]==1,"query coverage");
    for(int i=0;i<rows*4;++i)
        require(record.key_reads[i]==1 && record.val_reads[i]==1,"K/V read coverage");
    for(int i=0;i<rows*8;++i)require(record.cache_writes[i]==1,"K/V write coverage");
    for(int writes:record.workers)require(writes>0 && writes<=4,"idle or overloaded worker");
}

int main(){
    int cases=0;
    for(int n=2;n<=max_rows;++n){
        for(int start:{0,1,31,127,511,1024,2047,context-n}){
            check(start,n);
            ++cases;
        }
    }
    std::printf("RoPE batch: %d bitwise matches, rows 2..8, 64 workers, exact DMA coverage\n",cases);
}
