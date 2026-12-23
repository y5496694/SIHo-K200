// A view supplies the first GGUF row of each N32 group. Each group has
// 32 real input rows at the same stride, which can include the other PD's
// columns. No view is needed for the standard contiguous layout.
struct D27View {
    const unsigned char *const *groups;
    int count, stride;
    bool valid(int k,int n) const {
        if(!groups || n%32 || count!=n/32 || stride<k/32*18 ||
            !((k==5120 && (n==4096 || n==4352 || n==7168) && stride==2880) ||
              (k==8704 && n==5120 && stride==9792)))return false;
        for(int i=0;i<count;++i)if(!groups[i])return false;
        return true;
    }
};

// AVX2 upload-only conversion. The low and high lanes are the two GGUF
// rows in one Micro32Bank entry. Stage two scale cache lines locally so
// the distant K-major half scales can be written in complete lines too.
static inline __attribute__((target("avx2"))) void d27_pack_pairs(
        unsigned char *out,const unsigned char *raw,int k,int n,bool panel,const D27View *view=nullptr) {
    const int blocks=k/32,step=panel?128:n,stride=view?view->stride:blocks*18;
    const auto mask=_mm256_set1_epi8(15),factor=_mm256_set1_epi16(0x1001);
    const auto sign=_mm256_set1_epi8(char(0x88));
    auto *scales=out+size_t(k)*n/2;
    const int ahead=stride==9792 ? 32 : 6;
    for(int base=0;base<n;base+=32){
        const unsigned char *group=view?view->groups[base/32]:raw+size_t(base)*stride;
        const int first=panel?(base/128)*160*128+base%128:base;
        for(int j=0;j<blocks;j+=2){
            alignas(64) uint16_t half[2][32];
            for(unsigned bank=0;bank<16;++bank){
                const auto *row=group+bank*stride+j*18;
                if(j+ahead<blocks){
                    _mm_prefetch(row+ahead*18,_MM_HINT_T0);
                    _mm_prefetch(row+ahead*18+16*stride,_MM_HINT_T0);
                }
                for(int b=0;b<2;++b){
                    const auto *lo=row+b*18,*hi=lo+16*stride;
                    auto v=_mm256_loadu2_m128i(reinterpret_cast<const __m128i*>(hi+2),
                                               reinterpret_cast<const __m128i*>(lo+2));
                    auto a=_mm256_maddubs_epi16(_mm256_and_si256(v,mask),factor);
                    auto z=_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v,4),mask),factor);
                    auto packed=_mm256_xor_si256(_mm256_packus_epi16(a,z),sign);
                    auto *dst=out+((size_t(base/32)*blocks+j+b)*512)+bank*32;
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst),packed);
                    std::memcpy(half[b]+bank,lo,2);
                    std::memcpy(half[b]+bank+16,hi,2);
                }
            }
            for(int b=0;b<2;++b){
                auto *s=reinterpret_cast<__m256i*>(scales+2*(first+size_t(j+b)*step));
                const auto *p=reinterpret_cast<const __m256i*>(half[b]);
                _mm256_stream_si256(s,p[0]);
                _mm256_stream_si256(s+1,p[1]);
            }
        }
    }
    // The caller can immediately read or synchronously upload this buffer.
    _mm_sfence();
}
