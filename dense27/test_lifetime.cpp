// No XRE library or device is used. Exercise the production LAUNCH macro
// across repeated PD lifetimes. Recycle the same code address deliberately.
#include "runtime.h"
#include <cassert>

namespace {
const unsigned char blob_probe[256]={0x2d,0x1};
alignas(256) unsigned char storage[2][256];
struct Handle { int owner, generation; };
Handle handles[12];
int selected=-1,generated=0,submitted=0,drained=0;
int generations[2]{},pending[2]{};
bool live[2]{};
void probe(PD &d){LAUNCH(d,probe,7);}
void other_site(PD &d){LAUNCH(d,probe,7);}
}

int xpu_set_device(int id){
    assert(id==0 || id==1);
    selected=id;
    return 0;
}
int xpu_malloc(void **dst,uint64_t bytes,XPUMemoryKind kind){
    assert(selected>=0 && !live[selected] && bytes==256 && kind==XPU_MEM_HBM);
    *dst=storage[selected];
    live[selected]=true;
    ++generations[selected];
    return 0;
}
int xpu_free(void *ptr){
    assert(live[selected] && ptr==storage[selected] && !pending[selected]);
    std::memset(ptr,0,256);
    live[selected]=false;
    return 0;
}
int xpu_memcpy(void *dst,const void *src,uint64_t bytes,XPUMemcpyKind kind){
    assert(live[selected] && dst==storage[selected] && bytes==256 && kind==XPU_HOST_TO_DEVICE);
    std::memcpy(dst,src,bytes);
    return 0;
}
int xpu_wait(XPUStream stream){
    assert(!stream);
    drained+=pending[selected];
    pending[selected]=0;
    return 0;
}
int xpu_create_cl_func(XPUFunc *fn,uint64_t addr,uint32_t len,uint32_t,uint32_t,uint64_t,
                       const char *name,bool on_device){
    assert(live[selected] && addr==uintptr_t(storage[selected]) && len==256 &&
           !std::memcmp(storage[selected],blob_probe,256) && !std::strcmp(name,"d27_probe") &&
           on_device && generated<12);
    auto &h=handles[generated++];
    h={selected,generations[selected]};
    *fn=&h;
    return 0;
}
int xpu_launch_argument_set(const void *arg,size_t size,size_t offset){
    assert(size==sizeof(int) && !offset && *static_cast<const int *>(arg)==7);
    return 0;
}
int xpu_launch_config(int clusters,int cores,XPUStream stream){
    assert(clusters==4 && cores==16 && !stream);
    return 0;
}
int xpu_launch_async(XPUFunc fn){
    const auto &h=*static_cast<Handle*>(fn);
    assert(live[selected] && h.owner==selected && h.generation==generations[selected]);
    ++submitted;
    ++pending[selected];
    return 0;
}

int main(){
    for(int round=1;round<=6;++round){
        {
            PD a(0),b(1);
            for(int i=0;i<19;++i){probe(a);probe(b);}
            other_site(b);
            other_site(a);
            assert(generated==2*round && pending[0]==4 && pending[1]==4);
        }
        assert(!live[0] && !live[1] && submitted==drained && submitted==40*round);
    }
    std::puts("PD lifetimes passed, 12 fresh handles and 240 completed launches at reused addresses");
}
