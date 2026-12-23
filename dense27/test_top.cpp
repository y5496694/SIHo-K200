// Offline comparison of the two-PD reduction with the original d27_pick.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
static void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
static void trace(const void *ptr,int bytes,bool read,int tid);
#define D27_TEST
#define D27_CL_ONLY
#define D27_DMA_TRACE trace
#include "test-transport.h"
#include "top.inc"

constexpr int half=124160;
alignas(64) static float scores[2*half];
alignas(64) static int records[128*8],reference[64*8];
static int base,count,cursor,reads,writes;
static bool reducing,checking;
static void trace(const void *ptr,int bytes,bool read,int tid) {
    if(!checking)return;
    if(reducing) {
        require(tid==0 && ptr==records && bytes==(read?count*32:32),"invalid reduction DMA");
    } else if(read) {
        require(ptr==scores+base+cursor && cursor+bytes/4<=half,"score read gap, overlap or overrun");
        cursor+=bytes/4;
    } else {
        require(ptr==records+((base?64:0)+tid)*8 && bytes==32,"wrong worker record");
    }
    (read?reads:writes)++;
}
static void reduce(int n) {
    count=n;reads=writes=0;
    reducing=checking=true;
    for(worker=0;worker<64;++worker)d27_top_reduce(records,count);
    checking=false;
    int valid=n>0 && n<=128;
    require(reads==valid && writes==valid,"reducer count bounds");
}
static void check_record(const int *p,float score,int id,float second) {
    require(!std::memcmp(p,&score,4) && p[1]==id,"score/id mismatch");
    float f;
    std::memcpy(&f,p+2,4);
    require(f==second,"second score mismatch");
    for(int i=3;i<8;++i)require(p[i]==0,"record padding");
}
static float runner_up(int first,int end,int skip) {
    float score=-3.e38f;
    for(int i=first;i<end;++i)if(i!=skip)score=std::max(score,scores[i]);
    return score;
}
static void compare() {
    for(int pass=0;pass<2;++pass)
        for(worker=0;worker<64;++worker)d27_pick(reference,scores,pass);
    for(base=0;base<2*half;base+=half) {
        int *dest=records+(base?64*8:0);
        reads=writes=cursor=0;
        checking=true;reducing=false;
        for(worker=0;worker<64;++worker) {
            int start=cursor;
            d27_top(scores+base,dest,base);
            require(cursor-start==1936 || cursor-start==1944,"unbalanced score partition");
            float best=-3.e38f;
            int id=-1;
            for(int j=base+start;j<base+cursor;++j)if(scores[j]>best) {
                best=scores[j];id=j;
            }
            check_record(dest+8*worker,best,id,runner_up(base+start,base+cursor,id));
        }
        checking=false;
        require(cursor==half && reads==128 && writes==64,"score coverage");
    }
    // Reverse the records so reduction cannot rely on shard/worker order.
    for(int i=0;i<64;++i)
        std::swap_ranges(records+8*i,records+8*(i+1),records+8*(127-i));
    reduce(128);
    float expected;
    std::memcpy(&expected,reference,4);
    check_record(records,expected,reference[1],runner_up(0,2*half,reference[1]));
}
int main() {
    constexpr float nan=std::numeric_limits<float>::quiet_NaN();
    constexpr float inf=std::numeric_limits<float>::infinity();
    std::fill_n(scores,2*half,nan);
    compare();
    for(int i=0;i<2*half;i+=2)scores[i]=i%4?-inf:-3.e38f;
    compare();
    for(int edge:{0,1023,1024,1935,1936,3879,3880,half-1,half,half+1936,2*half-1}) {
        scores[edge]=inf;
        compare();
        scores[edge]=nan;
    }
    std::fill_n(scores,2*half,-99.f);
    scores[half-1]=-0.f;scores[half]=0.f;
    compare();
    scores[9]=scores[16]=scores[1943]=scores[2*half-1]=inf;
    compare();
    std::fill_n(scores,2*half,-17.f);
    compare();
    uint32_t seed=23;
    for(float &x:scores){seed=seed*1664525u+1013904223u;x=float(seed>>8);}
    compare();
    for(int n:{1,2,63,64,65,127,128}) {
        for(int i=0;i<128;++i) {
            float value=i>=n?inf:(i==0 && n>1?nan:7.f);
            std::memcpy(records+8*i,&value,4);
            records[8*i+1]=200-i;
            float second=2.f;
            std::memcpy(records+8*i+2,&second,4);
        }
        reduce(n);
        check_record(records,7.f,201-n,n>2?7.f:2.f);
    }
    for(int n:{-1,0,129})reduce(n);
    std::puts("Sharded top-1 matches d27_pick including ties, NaNs, DMA bounds and record format");
}
