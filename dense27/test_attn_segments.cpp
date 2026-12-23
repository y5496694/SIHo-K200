// Replay KL1 split-KV softmax on the CPU against the unsplit time axis.
// Compile with -std=c++17 -O2 -ffp-contract=off. No device or SDK required.
#include <algorithm>
#include <cmath>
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
#include "attn_segments.inc"

namespace {
constexpr int context=4096,max_heads=96,max_parts=192;
alignas(64) float query[max_heads*512],cache[context*2048],ref[max_heads*256];
alignas(64) float scratch[max_parts*272+32],result[max_heads*256+32];
float *const parts=scratch+16,*const out=result+16;
enum Phase { idle, segment, collect };
Phase phase;
struct Job {
    int first[3],queries,stores,loads,begin,group;
};
struct Transfers {
    Job lanes[64];
    int stores[max_parts],loads[max_parts][4],gates[max_heads][4],outputs[max_heads][4];
};
Transfers logbook;
int rows,pos,groups,heads,segments;
double max_abs,max_rel;
int valid_records;
int slices(){return heads==12?4:heads==24?2:1;}

int slot(const void *addr,const float *base,int n,int stride) {
    auto offset=uintptr_t(addr)-uintptr_t(base),width=stride*sizeof(float);
    if(offset>=n*width)return -1;
    require(offset%width==0,"unaligned block");
    return int(offset/width);
}
}

static void trace(const void *addr,int bytes,bool read,int tid) {
    if(phase==idle)return;
    if(phase==segment) {
        Job &job=logbook.lanes[tid];
        if(read) {
            if(int h=slot(addr,query,heads,512);h>=0) {
                require(bytes==1024 && job.queries<3 && !job.loads,"bad query fetch");
                job.first[job.queries++]=h;
                return;
            }
            int i=slot(addr,cache,context*groups,512);
            require(i>=0 && job.queries==3,"invalid K/V fetch");
            int t=groups==2?(i/4)*2+(i&1):i/4;
            int group=groups==2?(i/2)%2:i%4;
            if(!job.loads){job.begin=t;job.group=group;}
            require(t==job.begin+job.loads && group==job.group,"non-contiguous K/V range");
            int seg=(tid%(64/groups))/(2*rows),row=job.first[0]/(groups*6);
            int stop=std::min((seg+1)*(pos+rows)/segments,pos+row+1);
            int n=groups==2 && !(t&1) && t+1<stop?2:1;
            require(bytes==n*2048 && t+n<=stop,"wrong segment edge width");
            job.loads+=n;
        }else{
            int i=slot(addr,parts,heads*segments,272);
            require(i>=0 && bytes==1088 && ++logbook.stores[i]==1,"duplicate or oversized partial");
            int h=i/segments,s=i%segments,row=h/(groups*6);
            require(job.stores<job.queries && job.first[job.stores++]==h,"wrong head's partial");
            int lo=s*(pos+rows)/segments,hi=std::min((s+1)*(pos+rows)/segments,pos+row+1);
            require(job.loads==std::max(0,hi-lo),"wrong causal segment length");
            if(job.loads)require(job.begin==lo && job.group==(h/6)%groups,"wrong segment or K/V head");
        }
    }else{
        const int lanes=slices(),piece=tid%lanes,width=256/lanes;
        auto owns=[&](int h){return h>=0 && (h*lanes+piece)%64==tid;};
        if(read){
            if(int i=slot(addr,parts,heads*segments,272);i>=0){
                int n=i%segments==0?1:std::min(3,segments-i%segments);
                require(bytes==1088*n && i+n<=heads*segments && owns(i/segments),"wrong partial block");
                for(int k=0;k<n;++k)require(++logbook.loads[i+k][piece]==1,"duplicate partial read");
            }else{
                int h=slot(addr,query+256+piece*width,heads,512);
                require(owns(h) && bytes==4*width && ++logbook.gates[h][piece]==1,"invalid gate read");
            }
        }else{
            int h=slot(addr,out+piece*width,heads,256);
            require(owns(h) && bytes==4*width && ++logbook.outputs[h][piece]==1,"invalid output write");
        }
    }
}

static void check_case(int start,int n,int kv_groups) {
    pos=start;rows=n;groups=kv_groups;
    heads=rows*groups*6;
    segments=64/(2*rows*groups);
    require(heads*segments<=max_parts && heads<=max_heads,"workspace size");
    for(worker=0;worker<64;++worker) {
        if(groups==2)d27_attnh(ref,query,cache,pos,rows);
        else d27_attn(ref,query,cache,pos);
    }
    std::fill_n(scratch,max_parts*272+32,77.f);
    std::fill_n(result,max_heads*256+32,33.f);
    logbook={};
    phase=segment;
    for(worker=63;worker>=0;--worker)d27_segments(parts,query,cache,pos,rows,groups);
    phase=collect;
    for(worker=0;worker<64;++worker)d27_collect(out,parts,query,rows,groups);
    phase=idle;
    for(const Job &job:logbook.lanes) {
        require(job.queries==job.stores && (job.stores==0 || job.stores==3),"partial triplet");
    }
    for(int h=0;h<heads;++h) {
        for(int j=0;j<slices();++j)require(logbook.gates[h][j]==1 && logbook.outputs[h][j]==1,"missing gate or result");
        int stop=pos+h/(groups*6)+1;
        for(int s=0;s<segments;++s) {
            int i=h*segments+s;
            for(int j=0;j<slices();++j)require(logbook.stores[i]==1 && logbook.loads[i][j]==1,"missing partial");
            const float *p=parts+i*272;
            int lo=s*(pos+rows)/segments,hi=std::min(stop,(s+1)*(pos+rows)/segments);
            require(std::isfinite(p[256]) && std::isfinite(p[257]),"non-finite normalizer");
            if(hi<=lo)require(p[257]==0.f,"empty segment has weight");
            else require(p[257]>=1.f && p[257]<=hi-lo+.001f,"invalid denominator");
            if(h%6==0)require(p[257]==std::max(0,hi-lo),"uniform scores must sum to length");
            for(int j=258;j<272;++j)require(p[j]==0.f,"partial padding not cleared");
            ++valid_records;
        }
    }
    for(int j=0;j<16;++j) {
        require(scratch[j]==77.f && parts[heads*segments*272+j]==77.f,"scratch overrun");
        require(result[j]==33.f && out[heads*256+j]==33.f,"output overrun");
    }
    double delta=0,norm=0;
    for(int j=0;j<heads*256;++j) {
        require(std::isfinite(out[j]) && std::isfinite(ref[j]),"non-finite attention");
        double diff=double(out[j])-ref[j];
        max_abs=std::max(max_abs,std::abs(diff));
        delta+=diff*diff;
        norm+=double(ref[j])*ref[j];
    }
    max_rel=std::max(max_rel,std::sqrt(delta/norm));
}

int main() {
    uint32_t seed=129;
    auto sample=[&](){seed=seed*1664525u+1013904223u;return (int(seed>>16)-32768)/16384.f;};
    for(float &x:cache)x=sample();
    for(float &x:query)x=sample();
    // Include tied scores, sharp peaks and factors that underflow to zero.
    for(int h=0;h<max_heads;h+=6) {
        std::fill_n(query+h*512,256,0.f);
        for(int i=0;i<256;++i)query[(h+1)*512+i]*=256.f;
    }
    int cases=0;
    for(int g:{2,4})for(int n=1;n<=(g==2?8:1);++n) {
        // Tiny contexts also exercise empty segments, even though the
        // production path only uses segmented attention for long inputs.
        for(int p:{0,1,255,256,259,1023,context-n}){
            check_case(p,n,g);
            ++cases;
        }
    }
    std::printf("Segmented attention: %d cases, %d partials, max abs %.8g, max relative L2 %.8g\n",
                 cases,valid_records,max_abs,max_rel);
    require(max_abs<1.e-4 && max_rel<2.e-5,"attention numerical drift");
}
