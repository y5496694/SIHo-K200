// Drop-in replacement for q6_pack in q6-k.inc. Requires SSE2 intrinsics.
// Each Micro32 tile contains 32 rows of one K-group, striped by K coordinate.
std::vector<unsigned char> q6_pack(const void *raw, size_t bytes, const Q6KInfo &a) {
    require(raw && a.k>0 && a.k%256==0 && a.n>0 && a.n%32==0);
    const size_t blocks = a.k / 256;
    const size_t values = size_t(a.k) * a.n;
    require(bytes == size_t(a.n)*blocks*210 && a.scale_offset >= values &&
            a.payload_bytes >= a.scale_offset + values/4);
    std::vector<unsigned char> pack(a.payload_bytes, 0);
    const auto *source = static_cast<const unsigned char *>(raw);
    const __m128i low = _mm_set1_epi8(15);
    const __m128i high = _mm_set1_epi8(48);
    const __m128i bias = _mm_set1_epi8(32);
    const auto load = [](const unsigned char *p) {
        return _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
    };
    const auto combine = [=](__m128i lo, __m128i hi) {
        // Masks discard adjacent byte bits introduced by the 16-bit shifts.
        return _mm_sub_epi8(_mm_or_si128(_mm_and_si128(lo,low), _mm_and_si128(hi,high)),bias);
    };
    const auto transpose = [] (const __m128i *rows, unsigned char *dst) {
        __m128i u[16], v[16];
        for (int i=0; i<16; i+=2) {
            u[i] = _mm_unpacklo_epi8(rows[i],rows[i+1]);
            u[i+1] = _mm_unpackhi_epi8(rows[i],rows[i+1]);
        }
        for (int i=0; i<16; i+=4) for (int j=0; j<2; ++j) {
            v[i+2*j] = _mm_unpacklo_epi16(u[i+j],u[i+2+j]);
            v[i+2*j+1] = _mm_unpackhi_epi16(u[i+j],u[i+2+j]);
        }
        for (int i=0; i<16; i+=8) for (int j=0; j<4; ++j) {
            u[i+2*j] = _mm_unpacklo_epi32(v[i+j],v[i+4+j]);
            u[i+2*j+1] = _mm_unpackhi_epi32(v[i+j],v[i+4+j]);
        }
        for (int j=0; j<8; ++j) {
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst+64*j),_mm_unpacklo_epi64(u[j],u[8+j]));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst+64*j+32),_mm_unpackhi_epi64(u[j],u[8+j]));
        }
    };

    for (int base=0; base<a.n; base+=32) for (size_t block=0; block<blocks; ++block) {
        const size_t group = (size_t(base/32)*blocks+block)*16;
        for (int offset=0; offset<32; offset+=16) {
            __m128i codes[16][16];
            for (int r=0; r<16; ++r) {
                const auto *b = source + (size_t(base+offset+r)*blocks + block)*210;
                const unsigned h = b[208] | (b[209]<<8);
                const int exponent = (h>>10)&31;
                require(exponent!=31);
                float d = std::ldexp(float((h&1023)+(exponent?1024:0)), exponent?exponent-25:-24);
                if (h&32768) d = -d;
                for (int g=0; g<16; ++g) {
                    const float scale = d * static_cast<int8_t>(b[192+g]);
                    const size_t index = (group+g)*32+offset+r;
                    std::memcpy(pack.data()+a.scale_offset+4*index,&scale,4);
                }
                for (int half=0; half<2; ++half) for (int side=0; side<2; ++side) {
                    const int g = 8*half+side;
                    const auto q0 = load(b+64*half+16*side);
                    const auto q1 = load(b+64*half+16*side+32);
                    const auto hi = load(b+128+32*half+16*side);
                    codes[g][r]   = combine(q0, _mm_slli_epi16(hi,4));
                    codes[g+2][r] = combine(q1, _mm_slli_epi16(hi,2));
                    codes[g+4][r] = combine(_mm_srli_epi16(q0,4), hi);
                    codes[g+6][r] = combine(_mm_srli_epi16(q1,4), _mm_srli_epi16(hi,2));
                }
            }
            for (int g=0; g<16; ++g)
                transpose(codes[g],pack.data()+(group+g)*512+offset);
        }
    }
    return pack;
}
