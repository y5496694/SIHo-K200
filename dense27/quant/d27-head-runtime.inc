// Private additions to the SDK runtime. A request is scoped to one upload
// or one submit. The normal Q4* APIs and existing matrix layouts are unchanged.
namespace {
constexpr uint32_t head_layout=uint32_t(common_q4::Layout::Panel512Bank);
constexpr uint32_t head_scales=2; // [N/128][K/32][128], distinct from both SDK scale orders
thread_local const CommonQ4Weight *uploading_head=nullptr;
thread_local const CommonQ4ActivationLease *second_row=nullptr;
template<class T> struct HeadRequest {
    const T *&slot;
    HeadRequest(const T *&p,const T &value):slot(p){require(!slot);slot=&value;}
    ~HeadRequest(){slot=nullptr;}
};

// Transpose [K/512][16 K32 blocks][16 banks][32 bytes] within each N32.
// All 8704 columns are real. The scale groups are contiguous for an aligned
// 4096-byte FP16 read by the two consecutive N64 consumers.
void pack_head(common_q4::Pack &pack){
    const auto &a=pack.info;
    require(a.k==5120 && a.n==8704 && a.k==a.kp && a.n==a.np &&
            a.layout==common_q4::Layout::Micro32Bank && a.scale_order==common_q4::ScaleOrder::KMajor &&
            a.scale_offset==size_t(a.k)*a.n/2 && pack.bytes.size()==a.scale_offset+size_t(a.k)*a.n/16);
    auto *w=pack.bytes.data();
    for(size_t off=0;off<a.scale_offset;off+=8192)
        for(int b=0;b<16;++b)
            for(int bank=b+1;bank<16;++bank){
                auto *first=w+off+b*512+bank*32;
                auto *second=w+off+bank*512+b*32;
                unsigned char tmp[32];
                std::memcpy(tmp,first,32);
                std::memcpy(first,second,32);
                std::memcpy(second,tmp,32);
            }
    auto *scales=w+a.scale_offset;
    std::vector<unsigned char> ordered(pack.bytes.size()-a.scale_offset);
    for(int tile=0;tile<a.n/128;++tile)
        for(int block=0;block<a.k/32;++block)
            std::memcpy(ordered.data()+256*(tile*(a.k/32)+block),scales+2*(block*a.n+tile*128),256);
    std::memcpy(scales,ordered.data(),ordered.size());
}
}

// Check the private images once, before choosing a permanent weight layout.
// Missing images and old builds retain the standard 15-tile vocabulary.
extern "C" int d27_head_available(){
    const auto present=[](const char *name){
        const auto path=std::string(D27_KERNEL_DIR)+"/"+name;
        const auto size=std::ifstream(path+".bin",std::ios::binary|std::ios::ate).tellg();
        std::string entry;
        return size>0 && size<=7936 && bool(std::ifstream(path+".entry")>>entry);
    };
    if(d27_reference() || !present("d27-head-sum") || !present("d27-head-compact"))return 0;
    return present("d27-head-duo")?2:1;
}

extern "C" bool d27_head_upload(CommonQ4Weight &w,const void *raw,size_t bytes){
    const auto a=w.info();
    if(!raw || a.k!=5120 || a.n!=8704 || a.kp!=a.k || a.np!=a.n ||
       bytes!=size_t(a.n)*a.k/32*18 || a.layout!=1 || a.scale_order!=1)return false;
    HeadRequest<CommonQ4Weight> request(uploading_head,w);
    w.upload(raw,bytes);
    return w.info().layout==head_layout && w.info().scale_order==head_scales;
}

// The submit consumes the pointers synchronously. The caller keeps both
// independent activation leases alive until the matching completion.
extern "C" bool d27_head_rows(CommonQ4Workspace &work,int pd,float *out0,float *out1,
        const CommonQ4Weight &weight,const CommonQ4ActivationLease &a,
        const CommonQ4ActivationLease &b){
    if(&a==&b || !b.matches(pd,5120,1,InputType::f32,1) || b.chunks()!=1)return false;
    HeadRequest<CommonQ4ActivationLease> request(second_row,b);
    return common_q4_submit_pair_shared(work,pd,out0,out1,weight,weight,a,1);
}
