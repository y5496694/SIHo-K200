#pragma once
#include "ggml.h"
#include "llama.h"
#include "gguf.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static void require(bool value,const std::string &what) {
    if(!value)throw std::runtime_error(what);
}
#ifdef D27_TEST
#include "test-transport.h"
#else
#include <unordered_map>
#include "quant/mat.h"
#include "quant/wide.h"
#include "quant/gdn_pair.h"
#include "startup.h"
#include <xpu/runtime.h>
#include "images.h"
extern int sdk_fill(int *, int, int) asm("_Z21memset_4_byte_clusterPiii");
static void checked(int status,const char *name) {
    if(status) {
        std::fprintf(stderr,"K200_DENSE_ERROR %s rc=%d\n",name,status);
        std::fflush(nullptr);
        std::_Exit(3);
    }
}
#define XPU(call) checked((call),#call)
#endif

struct Counts {
    size_t cl=0,q4=0,q6=0,ffn=0;
    size_t projection_batches=0,ffn_batches=0,segments=0;
};
struct PD {
    int id;
    size_t bytes=0;
    std::vector<void*> buffers;
    Counts counts;
    PD(int index) : id(index) {}
    PD(const PD&)=delete;
    void select() const {
#ifndef D27_TEST
        XPU(xpu_set_device(id));
#endif
    }
    void *alloc(size_t n) {
        require(n>0 && n<=(1ull<<30),"HBM block size out of range");
        n=(n+255)&~size_t(255);
        select();
        void *p=nullptr;
#ifdef D27_TEST
        p=std::aligned_alloc(256,n);
#else
        XPU(xpu_malloc(&p,n,XPU_MEM_HBM));
#endif
        require(p && !(uintptr_t(p)%256),"HBM alignment");
        buffers.push_back(p);
        bytes+=n;
        return p;
    }
    float *f(size_t count) {return static_cast<float*>(alloc(count*sizeof(float)));}
    void copy(void *dst,const void *src,size_t n,bool upload=true) {
        select();
#ifdef D27_TEST
        (void)upload;
        std::memcpy(dst,src,n);
#else
        finish();
        XPU(xpu_memcpy(dst,src,n,upload?XPU_HOST_TO_DEVICE:XPU_DEVICE_TO_HOST));
        XPU(xpu_wait());
#endif
    }
    ~PD() {
        if(buffers.empty())return;
#ifndef D27_TEST
        finish();
#endif
        select();
        for(auto it=buffers.rbegin();it!=buffers.rend();++it) {
#ifdef D27_TEST
            std::free(*it);
#else
            XPU(xpu_free(*it));
#endif
        }
    }
#ifndef D27_TEST
    // Queue dependent CL kernels on the same default PD stream. Explicitly
    // fence on cross-PD and host reads. Bound outstanding launches on reset.
    // Handles refer to code in this PD's own buffers. They expire when
    // the buffers are released, even if another PD reuses this chip ID.
    std::unordered_map<const unsigned char *,XPUFunc> programs;
    int queued=0;
    void finish() {
        if(queued){select();XPU(xpu_wait());queued=0;}
    }
    template<typename... Args>
    void launch(const unsigned char *blob,size_t len,const char *entry,Args... args) {
        select();
        auto &fn=programs[blob];
        if(!fn) {
            auto *code=alloc(len);
            copy(code,blob,len);
            XPU(xpu_create_cl_func(&fn,uintptr_t(code),len,0,0,0,entry,true));
            require(fn,"CL creation");
        }
        size_t offset=0;
        auto add=[&](auto value) {
            XPU(xpu_launch_argument_set(&value,sizeof(value),offset));
            offset+=sizeof(value);
        };
        (add(args),...);
        XPU(xpu_launch_config(4,16));
        XPU(xpu_launch_async(fn));
        if(++queued>=16)finish();
        ++counts.cl;
    }
#endif
    void mat(float *out,const void *w,const float *input,int k,int n,bool q6=false) {
        require(dense_mat(id,out,w,input,k,n,q6),"quant projection rejected K="+std::to_string(k)+" N="+std::to_string(n));
        if(q6)++counts.q6;else ++counts.q4;
    }
    void project(float *out,const void *w,const float *input,int k,int n,int rows) {
        if(rows==1) {
            mat(out,w,input,k,n);
            return;
        }
#ifdef D27_TEST
        for(int j=0;j<rows;++j)mat(out+j*n,w,input+j*k,k,n);
#else
        require(dense_many(id,out,w,input,k,n,rows),
            "batched projection rejected K="+std::to_string(k)+" N="+std::to_string(n));
        counts.q4+=rows;
#endif
        ++counts.projection_batches;
    }
};
#ifdef D27_TEST
#define LAUNCH(d,op,...) do {for(worker=0;worker<64;++worker) d27_##op(__VA_ARGS__); ++(d).counts.cl;} while(0)
#else
#define LAUNCH(d,op,...) do {(d).launch(blob_##op,sizeof(blob_##op),"d27_" #op,__VA_ARGS__);} while(0)
#endif
