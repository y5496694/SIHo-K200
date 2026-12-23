// CPU-only test of the actual staging header. No XPU SDK or driver linkage.
#include <array>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sys/mman.h>
#include <vector>
#include "bank-layout.h"
#include "host-banks.inc"

static void check(int rc) { assert(rc == 0); }
namespace resident { struct Allocation : HostArena { bool reserve(int id,size_t n) { return (ptr && pd==id && n<=bytes) || HostArena::reserve(id,n); } }; }
namespace kunlun {
enum Kind { host_to_device,device_to_host };
static int wait() { return 0; }
static int copy(void *dst, const void *src, size_t bytes, Kind) {
    std::memcpy(dst,src,bytes);
    return 0;
}
}
static void select(int id) { assert(id == 0 || id == 1); }
constexpr int GGML_TYPE_I32 = 26;
struct Buffer { void *context; };
struct ggml_tensor {
    int type = GGML_TYPE_I32;
    int ne[4]{8,2,1,1};
    size_t nb[4]{4,1024,589824,0};
    void *data = nullptr;
    Buffer *buffer = nullptr;
    ggml_tensor *src[3]{};
};
struct Weight {
    uint64_t serial=0;
    int experts=256;
    size_t bytes=256*589824, tile=0;
    uintptr_t base=0;
};
struct Storage {
    HostArena memory;
    Weight w;
    Weight *find(const ggml_tensor *) { return &w; }
};
static bool is_weight(const ggml_tensor *t) { return t && t->buffer; }
static bool ready(const ggml_tensor *t) { return is_weight(t->src[0]); }
static size_t ggml_nbytes(const ggml_tensor *t) { return t->nb[1]*(t->ne[1]-1)+32; }
#include "window.inc"

int main(int argc,char **argv) {
    assert(argc==5);
    std::ifstream file(argv[1],std::ios::binary);
    assert(file);
    int32_t ids_raw[264]{};
    for (int i=0;i<8;++i) {
        ids_raw[i]=i;
        ids_raw[i+256]=i<4 ? i+4 : 248+i;
    }
    ggml_tensor ids;
    ids.data=ids_raw;
    Storage host[3];
    Buffer b[3];
    ggml_tensor weight[3], op[3];
    const int widths[]={2048,2048,512};
    constexpr size_t slice = Windows::slice_bytes;
    std::vector<uint8_t> raw(slice), roundtrip(slice);
    for (int i=0;i<3;++i) {
        assert(host[i].memory.reserve(1,256*slice));
        b[i].context=&host[i];
        weight[i].buffer=&b[i];
        op[i].src[0]=&weight[i]; op[i].src[2]=&ids;
        auto &w=host[i].w;
        w.base=uintptr_t(host[i].memory.ptr);
        w.serial=++write_serial;
        w.tile=bank_layout::tile_bytes(widths[i]);
        auto start=std::stoull(argv[i+2]);
        for (int e=0;e<256;++e) {
            if (e>=8 && e<252) continue;
            file.seekg(start+slice*e);
            file.read(reinterpret_cast<char *>(raw.data()),slice);
            assert(file.good());
            for (size_t j=0;j<slice;j+=w.tile) {
                auto *dst=reinterpret_cast<uint8_t *>(w.base+slice*e+j);
                bank_layout::reorder<true>(raw.data()+j,dst,widths[i]);
                bank_layout::reorder<false>(dst,roundtrip.data()+j,widths[i]);
            }
            assert(raw == roundtrip);
        }
    }
    Windows windows;
    assert(windows.stage(1,&op[0],&op[1],&op[2]));
    assert(windows.uploads==36 && windows.hits==0 && windows.ranges==6);
    for (int i=0;i<3;++i) {
        for (int e=0;e<256;++e) {
            if (e>=8 && e<252) continue;
            auto *dst=static_cast<uint8_t*>(windows.selected[i])+slice*e;
            auto *src=reinterpret_cast<uint8_t*>(host[i].w.base+slice*e);
            assert(dst!=src && std::memcmp(dst,src,slice)==0);
        }
    }
    assert(windows.stage(1,&op[0],&op[1],nullptr));
    assert(windows.stage(1,nullptr,nullptr,&op[2]));
    assert(windows.hits==36 && windows.uploads==36);
    host[0].w.serial=++write_serial;
    assert(windows.stage(1,&op[0],nullptr,nullptr));
    assert(windows.uploads==48);
    // Exercise overlapping expert sets from distinct layers and all three
    // simultaneous SDNN arguments. A stale cache invalidates the sentinels.
    weight[0].nb[2]=slice;
    ids.ne[1]=1;
    size_t base_hits=windows.hits;
    for (int step=0; step<40; ++step) {
        int layer=(step/2)%10;
        for (int j=0;j<8;++j) ids_raw[j]=(layer*5+j)%23;
        for (int i=0;i<3;++i) {
            auto &w=host[i].w;
            w.serial=100+layer*3+i;
            for (int j=0;j<8;++j) {
                auto *src=reinterpret_cast<uint8_t*>(w.base+slice*ids_raw[j]);
                src[0]=uint8_t(w.serial);
                src[slice-1]=uint8_t(w.serial+ids_raw[j]);
            }
        }
        assert(windows.stage(1,&op[0],&op[1],&op[2]));
        for (int i=0;i<3;++i) {
            for (int j=0;j<8;++j) {
                auto *dst=static_cast<uint8_t*>(windows.selected[i])+slice*ids_raw[j];
                assert(dst[0]==host[i].w.serial && dst[slice-1]==host[i].w.serial+ids_raw[j]);
            }
        }
    }
    assert(windows.hits>=base_hits+20*24);
    size_t before_bad=windows.uploads;
    ids_raw[0]=256;
    assert(!windows.stage(1,&op[0],nullptr,nullptr));
    ids_raw[0]=-1;
    assert(!windows.stage(1,&op[0],nullptr,nullptr));
    ids_raw[0]=0;
    assert(!windows.stage(0,&op[0],nullptr,nullptr));
    ids.nb[1]=4;
    assert(!windows.stage(1,&op[0],nullptr,nullptr));
    ids.nb[1]=1024;
    weight[0].nb[2]=1;
    assert(!windows.stage(1,&op[0],nullptr,nullptr));
    assert(windows.uploads==before_bad);
    std::cout<<"PASS: 36 real GGUF expert slices, byte reordering, deduplication, cache invalidation and rejection tests\n";
}
