// Exercise the actual native checkpoint transfer code, using host memory in
// place of HBM, a private anonymous file and the same 80-byte header offset.
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
using llama_token=int;
static void require(bool ok,const char *msg){ if(!ok)throw std::runtime_error(msg); }

struct Side {
    int id;
    size_t transferred=0;
    std::vector<std::unique_ptr<float[]>> buffers;
    explicit Side(int index):id(index){}
    float *f(size_t count){
        buffers.emplace_back(new float[count]);
        return buffers.back().get();
    }
    void copy(void *dst,const void *src,size_t bytes,bool=true){
        require(bytes>0 && bytes<=4u*1024*1024,"chunk extent");
        transferred+=bytes;
        std::memcpy(dst,src,bytes);
    }
    void finish(){}
    void select(){}
};

struct Native {
    static constexpr int draft_slot=67;
    int split=32,context,draft_depth,pending_updates=0;
    bool tp_attention=true,tp_gdn=true,verifying=false,compact_kv,q8_kv;
    Side pd[2]{Side(0),Side(1)};
    struct Layer {
        struct {float *lag,*state;} gdn[2]{};
        struct {float *kv;unsigned *compact;} half[2]{};
        float *lag=nullptr,*state=nullptr,*kv=nullptr;
    } layers[draft_slot+1];
    float *history=nullptr;
    Native(int size,int depth,int fmt):context(size),draft_depth(depth),compact_kv(fmt>0),q8_kv(fmt==2){}
    // No accelerator API is present in this translation unit.
    static constexpr int XPU_DEVICE_TO_DEVICE=1;
    static void xpu_memcpy(void*,const void*,size_t,int) {
        throw std::logic_error("unexpected live checkpoint operation");
    }
    static void xpu_wait(){throw std::logic_error("unexpected device wait");}
#define XPU(op) op
#include "prefix.inc"
#undef XPU
#include "snapshot.inc"

    struct Block{char *address; size_t total,used;};
    std::vector<Block> regions;
    void allocate(int n){
        auto region=[&](Side &d,int index,size_t total,size_t used){
            require(used<=total && total%4==0,"allocation size");
            auto *p=index==0?(prefix_buffer[d.id]=d.f(prefix_words(d.id))):d.f(total/4);
            auto key=static_cast<unsigned char>(1+d.id*64+index);
            std::memset(p,key,used);
            std::memset(reinterpret_cast<char*>(p)+used,0x7e,total-used);
            regions.push_back({reinterpret_cast<char*>(p),total,used});
            return p;
        };
        for(auto &d:pd){
            size_t bytes=prefix_words(d.id)*4;
            region(d,0,bytes,bytes);
            const size_t width=q8_kv?1152:compact_kv?2048:4096;
            for(int i=3;i<64;i+=4){
                auto &l=layers[i].half[d.id];
                auto *data=region(d,i,((context+1)/2)*2*width,n*width);
                if(compact_kv)l.compact=reinterpret_cast<unsigned*>(data);
                else l.kv=data;
            }
            if(d.id && draft_depth)layers[draft_slot].kv=region(d,draft_slot,context*8192ul,n*8192ul);
        }
    }
    size_t moves()const{return pd[0].transferred+pd[1].transferred;}
};

static void restart(int context,int n,int depth,int fmt){
    Native m(context,depth,fmt);
    m.allocate(n);
    std::vector<int> ids(n);
    for(int i=0;i<n;++i)ids[i]=(i+1234)%248320;
    int fd=memfd_create("docfix",MFD_CLOEXEC);
    require(fd>=3,"memfd");
    constexpr off_t header=80;
    require(ftruncate(fd,header)==0,"header");
    auto rewind=[&](){require(lseek(fd,header,SEEK_SET)==header,"seek");};
    rewind();
    const size_t bytes=m.document_file(fd,false,ids.data(),n);
    const size_t expected=2*48*(24*128*128+15360)*4+n*(4+32*(fmt==2?1152:fmt?2048:4096))+
        (depth?5120*4+n*8192:0);
    require(bytes==expected && m.moves()==bytes-n*4,"checkpoint write size");
    std::vector<unsigned char> stamps;
    for(auto b:m.regions){
        stamps.push_back(static_cast<unsigned char>(*b.address));
        std::memset(b.address,0,b.used);
    }
    // Reopening in a fresh worker starts without recurrent checkpoint buffers.
    for(auto &p:m.prefix_buffer)p=nullptr;
    auto reject=[&](int length,const char *why){
        rewind();
        const auto before=m.moves();
        try{m.document_file(fd,true,ids.data(),length);}
        catch(const std::runtime_error &e){
            require(!std::strcmp(e.what(),why) && m.moves()==before,"invalid read side effect");
            return;
        }
        throw std::logic_error("accepted wrong checkpoint");
    };
    reject(n>96?n-8:n+8,"wrong document checkpoint size");
    ++ids.back();reject(n,"document token mismatch");--ids.back();
    rewind();
    require(!m.prefix_buffer[0] && !m.prefix_buffer[1],"allocated before checking key");
    const auto loaded=m.document_file(fd,true,ids.data(),n);
    for(int id=0;id<2;++id){
        // A checkpoint precedes the 16 attention layers on each PD.
        auto &old=m.regions[id*17].address;
        auto *fresh=reinterpret_cast<char*>(m.prefix_buffer[id]);
        require(fresh && fresh!=old,"stale checkpoint allocation");
        old=fresh;
    }
    require(bytes==loaded && m.prefix_ids==ids && m.moves()==2*(bytes-n*4),"restore totals");
    for(size_t i=0;i<m.regions.size();++i){
        const auto b=m.regions[i];
        auto *p=reinterpret_cast<unsigned char*>(b.address);
        require(std::all_of(p,p+b.used,[&](unsigned char v){return v==stamps[i];}),"wrong payload");
        require(std::all_of(p+b.used,p+b.total,[](unsigned char v){return v==0x7e;}),"overwrote tail");
    }
    require(ftruncate(fd,header+bytes-1)==0,"simulate truncated payload");
    reject(n,"wrong document checkpoint size");
    char buf[header];
    require(pread(fd,buf,header,0)==header && std::all_of(buf,buf+header,[](char v){return v==0;}),
            "header overwritten");
    require(close(fd)==0,"close");
    std::printf("context=%d prefix=%d depth=%d format=%d bytes=%zu payload=equal tail=unchanged rejected=3\n",
                context,n,depth,fmt,bytes);
    std::fflush(stdout);
}
int main(){
    restart(512,96,0,2);
    restart(512,120,0,2);
    restart(4096,3976,0,0);
    restart(8192,8024,5,1);
    restart(12288,12096,7,2);
    restart(16384,16352,0,2);
}
