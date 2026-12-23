// Offline emulation of merged output unpacking with aligned transport.
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <cstdio>
static void require(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
#define D27_TEST
#define D27_CL_ONLY
#include "test-transport.h"
#include "unpack.inc"

alignas(64) static float prefix[128*8192],suffix[128*8704];
alignas(64) static float q[128*16384+64],k[128*1024+64],v[128*1024+64];

template<size_t N> static void fill(float (&values)[N],float start){
    for(size_t i=0;i<N;++i)values[i]=start+float(i);
}
template<size_t N> static void untouched(float (&values)[N],int count,float initial) {
    for(size_t i=count;i<N;++i)require(values[i]==initial+i,"write outside compact projection");
}
int main(){
    fill(prefix,100000);fill(suffix,200000);
    for(int n:{12288,16384})for(int rows:{2,3,4,5,6,7,8,64,128}){
        fill(q,300000);fill(k,500000);fill(v,600000);
        for(worker=0;worker<64;++worker)d27_unpack(q,k,v,prefix,suffix,n,rows);
        int half=n/2,wide=n==16384?8704:8192,aux=n==16384?96:1024;
        for(int t=0;t<rows;++t){
            const auto *p=suffix+t*wide;
            require(!std::memcmp(q+t*n,prefix+t*half,half*4),"prefix");
            require(!std::memcmp(q+t*n+half,p,half*4),"suffix");
            require(!std::memcmp(k+t*aux,p+half,aux*4),"key or beta/alpha");
            if(n==12288)require(!std::memcmp(v+t*aux,p+half+aux,aux*4),"value");
        }
        untouched(q,n*rows,300000);
        untouched(k,aux*rows,500000);
        untouched(v,n==12288?aux*rows:0,600000);
    }
    for(int rows:{64,128}){
        fill(q,300000);
        for(worker=0;worker<64;++worker)d27_merge(q,prefix,suffix,rows,0);
        // Compare each source row directly. Keep the expected indexing
        // independent of d27_merge's tile and seam arithmetic.
        for(int r=0;r<rows;++r){
            require(!std::memcmp(q+r*5120,prefix+r*2560,2560*sizeof(float)),"left projection");
            require(!std::memcmp(q+r*5120+2560,suffix+r*2560,2560*sizeof(float)),"right projection");
        }
        untouched(q,rows*5120,300000);
        fill(q,300000);
        for(worker=0;worker<64;++worker)d27_merge(q,prefix,suffix,rows,1);
        for(int i=0;i<rows*5120;++i)
            require(q[i]==float(300000+i)+(prefix[i]+suffix[i]),"residual reduction");
        untouched(q,rows*5120,300000);
    }
    std::puts("18 shard layouts and 4 wide joins passed including padding and output guards");
}
