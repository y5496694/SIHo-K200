// Vectorize 32 GGUF values together, with original half scales and no rounding.
// Process 16+16 rows jointly so both halves of each target cache line are hot.
if (layout == Layout::Micro32Bank && scale==ScaleOrder::KMajor && k%32==0 && n%32==0) {
    const __m128i nibble=_mm_set1_epi8(15);
    const __m128i adjacent=_mm_set1_epi16(0x1001);
    const __m128i sign=_mm_set1_epi8(char(0x88));
    auto convert=[&](const unsigned char *s){
        auto v=_mm_loadu_si128(reinterpret_cast<const __m128i*>(s+2));
        auto a=_mm_maddubs_epi16(_mm_and_si128(v,nibble),adjacent);
        auto b=_mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(v,4),nibble),adjacent);
        return _mm_xor_si128(_mm_packus_epi16(a,b),sign);
    };
    for(int base=0;base<n;base+=32){
        for(int j=0;j<blocks;j+=8){
            for(int bank=0;bank<16;++bank){
                const int c=base+bank;
                for(int b=j;b<std::min(blocks,j+8);++b){
                    auto *from=raw+(size_t(c)*blocks+b)*18;
                    auto *high=from+16*blocks*18;
                    auto *out=bytes.data()+((size_t(base/32)*(info.kp/32)+b)*512)+bank*32;
                    auto *scales=bytes.data()+info.scale_offset+2*(size_t(b)*info.np+c);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out),convert(from));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out+16),convert(high));
                    std::memcpy(scales,from,2);
                    std::memcpy(scales+32,high,2);
                }
            }
        }
    }
} else
