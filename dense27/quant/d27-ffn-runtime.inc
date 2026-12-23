// Dense27 TP gate/up only. The same layout serves M=1, 2..8, 64 and 128.
// Tag 16 is separate from the public Q4 ABI and the compact vocabulary.
namespace {
constexpr uint32_t ffn_scales=16,ffn_layout=1;
constexpr size_t ffn_scale_offset=size_t(5120)*8704/2;
constexpr size_t ffn_bytes=ffn_scale_offset+size_t(5120)*8704/16;
thread_local const CommonQ4Weight *uploading_ffn=nullptr;
static bool ffn_panel(const CommonQ4Info &a){
    return a.scale_order==ffn_scales && a.layout==ffn_layout &&
           a.k==5120 && a.n==8704 && a.kp==a.k && a.np==a.n &&
           a.scale_offset==ffn_scale_offset && a.payload_bytes==ffn_bytes &&
           a.abi_version==1 && a.quant_type==2 && a.device>=0 && a.device<=1;
}
static const char *const ffn_names[]={
    "d27-panel1-one","d27-panel1-batch","d27-panel1-half",
    "d27-panel1-combo","d27-panel1-four","d27-panel1-two"
};
}

extern "C" bool d27_ffn_available(){
    if(d27_reference())return false;
    for(const auto *name:ffn_names){
        const auto path=std::string(D27_KERNEL_DIR)+"/"+name;
        const auto size=std::ifstream(path+".bin",std::ios::binary|std::ios::ate).tellg();
        std::string entry,symbol=name;
        std::replace(symbol.begin(),symbol.end(),'-','_');
        if(size<=0 || size>7936 || !(std::ifstream(path+".entry")>>entry) ||
           entry.find(symbol)==std::string::npos)return false;
    }
    return true;
}

extern "C" bool d27_ffn_upload(CommonQ4Weight &w,const void *raw,size_t bytes){
    const auto a=w.info();
    if(!raw || uploading_head || uploading_ffn || d27_reference() ||
       a.abi_version!=1 || a.quant_type!=2 || a.device<0 || a.device>1 ||
       a.k!=5120 || a.n!=8704 || a.kp!=a.k || a.np!=a.n || a.scale_offset!=ffn_scale_offset ||
       bytes!=ffn_bytes || bytes!=a.payload_bytes || a.layout!=1 || a.scale_order!=1)return false;
    HeadRequest<CommonQ4Weight> request(uploading_ffn,w);
    w.upload(raw,bytes);
    return ffn_panel(w.info());
}

// Private upload with non-contiguous 32-row GGUF groups. Keep the view
// on this stack only until the ordinary synchronous upload has retired.
namespace {
thread_local const common_q4::D27View *uploading_view=nullptr;
}
extern "C" bool d27_rows_upload(CommonQ4Weight &w,const unsigned char *const *groups,
                                  int count,int stride){
    const auto a=w.info();
    const common_q4::D27View view{groups,count,stride};
    if(!__builtin_cpu_supports("avx2") || uploading_view || uploading_head || uploading_ffn ||
       a.abi_version!=1 || a.quant_type!=2 || a.device<0 || a.device>1 ||
       a.k!=a.kp || a.n!=a.np || a.layout!=1 || a.scale_order!=1 ||
       !view.valid(a.k,a.n) || a.payload_bytes!=size_t(a.k/32)*18*a.n)return false;
    HeadRequest<common_q4::D27View> request(uploading_view,view);
    w.upload(groups[0],a.payload_bytes);
    return true;
}
