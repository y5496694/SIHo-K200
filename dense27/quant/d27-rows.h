#pragma once
#include <cstddef>
#include <cstring>
#include <initializer_list>

// The model loader validates GGUF extents before passing slices. Only the
// three fixed projection layouts below may import non-contiguous groups.
struct DenseSlice {const unsigned char *data;int rows;};

struct DenseGroups {
    const unsigned char *base[7168/32]{};
    int stride=0;
    bool assemble(int k,int n,std::initializer_list<DenseSlice> parts) {
        const bool down=k==8704 && n==5120;
        if(!down && !(k==5120 && (n==4096 || n==4352 || n==7168)))return false;
        stride=(k/32)*18*(down?2:1);
        int start=0;
        for(const auto &part:parts){
            if(part.rows<=0 || part.rows%32 || part.rows>n-start)return false;
            if(!part.data && !(n==4352 && start==4192 && part.rows==160))return false;
            // The last GDN shard has 96 real beta/alpha rows and 160
            // unused rows. Every padded group comes from GGUF zero bytes.
            static const unsigned char zeros[32*2880]{};
            for(int i=0;i<part.rows;i+=32)
                base[(start+i)/32]=part.data?part.data+size_t(i)*stride:zeros;
            start+=part.rows;
        }
        return start==n;
    }
    void gather(unsigned char *dst,int k,int n) const {
        const int width=(k/32)*18;
        for(int i=0;i<n;++i)
            std::memcpy(dst+size_t(i)*width,base[i/32]+(i%32)*stride,width);
    }
};
bool dense_pack_slices(int pd,void *weights,int k,int n,std::initializer_list<DenseSlice> parts);
