// Column-major op(A) and op(B) must become contiguous rows for KL1.
// Widen narrow storage during packing, including transposed inputs.
constexpr size_t max_elements = 1u << 27;
constexpr bool fp8(cudaDataType_t t) { return t==CUDA_R_8F_E4M3 || t==CUDA_R_8F_E5M2; }
constexpr size_t unit(cudaDataType_t t) {
    return t==CUDA_R_32F ? 4 : t==CUDA_R_8I || fp8(t) ? 1 : 2;
}
struct Fp8Tables {
    float values[2][256];
    Fp8Tables() {
        for (int i=0;i<256;++i) {
            values[0][i]=k200_fp8_bits_to_float(uint8_t(i),__NV_E4M3);
            values[1][i]=k200_fp8_bits_to_float(uint8_t(i),__NV_E5M2);
        }
    }
};
const Fp8Tables fp8_tables{};
const float *fp8_table(cudaDataType_t type) {
    return fp8_tables.values[type==CUDA_R_8F_E5M2];
}
template<class T> T load_at(const void *p, size_t i) {
    T value;
    std::memcpy(&value, static_cast<const unsigned char *>(p)+i*sizeof(T), sizeof(T));
    return value;
}
template<class T> void store_at(void *p, size_t i, T value) {
    std::memcpy(static_cast<unsigned char *>(p)+i*sizeof(T), &value, sizeof(T));
}
float read_value(const void *p, size_t i, cudaDataType_t t) {
    switch (t) {
        case CUDA_R_32F:  return load_at<float>(p,i);
        case CUDA_R_16F:  return k200_half_bits_to_float(load_at<uint16_t>(p,i));
        case CUDA_R_16BF: return k200_bfloat_bits_to_float(load_at<uint16_t>(p,i));
        case CUDA_R_8I:   return float(load_at<int8_t>(p,i));
        case CUDA_R_8F_E4M3:
        case CUDA_R_8F_E5M2: return fp8_table(t)[load_at<uint8_t>(p,i)];
        default: std::abort();  // validated type table
    }
}
void write_value(void *p, size_t i, cudaDataType_t t, float f) {
    if (t == CUDA_R_32F) store_at(p,i,f);
    else if (fp8(t)) store_at(p,i,__nv_cvt_float_to_fp8(f,__NV_SATFINITE,
        t==CUDA_R_8F_E4M3 ? __NV_E4M3 : __NV_E5M2));
    else store_at(p,i,t==CUDA_R_16F ? k200_float_to_half_bits(f) : k200_float_to_bfloat_bits(f));
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx,f16c")))
void widen_half(const unsigned char *src, float *out, size_t n) {
    size_t i=0;
    for (; i+8<=n; i+=8) {
        __m128i raw;
        std::memcpy(&raw,src+i*2,sizeof(raw));
        _mm256_storeu_ps(out+i,_mm256_cvtph_ps(raw));
    }
    for (; i<n; ++i) out[i]=read_value(src,i,CUDA_R_16F);
}
__attribute__((target("avx2")))
inline __m256 load_bfloat8(const unsigned char *src) {
    __m128i raw;
    std::memcpy(&raw,src,sizeof(raw));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw),16));
}
__attribute__((target("avx2")))
void widen_bfloat(const unsigned char *src, float *out, size_t n) {
    size_t i=0;
    for (; i+8<=n; i+=8) _mm256_storeu_ps(out+i,load_bfloat8(src+i*2));
    for (; i<n; ++i) out[i]=read_value(src,i,CUDA_R_16BF);
}

template<cudaDataType_t type> __attribute__((target("avx2,f16c")))
inline __m256 load8(const unsigned char *src) {
    if constexpr (type==CUDA_R_16BF) return load_bfloat8(src);
    else if constexpr (type==CUDA_R_32F) {
        __m256 raw;
        std::memcpy(&raw,src,sizeof(raw));
        return raw;
    } else {
        __m128i raw{};
        std::memcpy(&raw,src,8*unit(type));
        if constexpr (type==CUDA_R_16F) return _mm256_cvtph_ps(raw);
        if constexpr (fp8(type))
            return _mm256_i32gather_ps(fp8_table(type),_mm256_cvtepu8_epi32(raw),4);
        return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
    }
}

// Load eight contiguous strips at their original precision. Pair adjacent
// rows, then groups of four, and finally join the two 128-bit halves.
template<cudaDataType_t type> __attribute__((target("avx2,f16c")))
inline void transpose_tile(const unsigned char *src,size_t pitch,float *dst,size_t k) {
    __m256 pair[8],quad[8];
    for (int i=0;i<8;i+=2) {
        const auto a=load8<type>(src+i*pitch),b=load8<type>(src+(i+1)*pitch);
        pair[i]=_mm256_unpacklo_ps(a,b);
        pair[i+1]=_mm256_unpackhi_ps(a,b);
    }
    for (int i=0;i<8;i+=4) {
        quad[i]=_mm256_shuffle_ps(pair[i],pair[i+2],0x44);
        quad[i+1]=_mm256_shuffle_ps(pair[i],pair[i+2],0xee);
        quad[i+2]=_mm256_shuffle_ps(pair[i+1],pair[i+3],0x44);
        quad[i+3]=_mm256_shuffle_ps(pair[i+1],pair[i+3],0xee);
    }
    for (int i=0;i<4;++i) {
        _mm256_storeu_ps(dst+i*k,_mm256_permute2f128_ps(quad[i],quad[i+4],0x20));
        _mm256_storeu_ps(dst+(i+4)*k,_mm256_permute2f128_ps(quad[i],quad[i+4],0x31));
    }
}

template<cudaDataType_t type> __attribute__((target("avx2,f16c")))
void transpose_fast(const unsigned char *src,size_t rows,size_t k,size_t ld,float *dst) {
    const size_t pitch=ld*unit(type),whole=rows/8*8;
    for (size_t start=0;start<whole;start+=32) {
        const size_t stop=std::min(start+32,whole);
        size_t j=0;
        for (;j+8<=k;j+=8) for (size_t r=start;r<stop;r+=8)
            transpose_tile<type>(src+j*pitch+r*unit(type),pitch,dst+r*k+j,k);
        for (;j<k;++j) for (size_t r=start;r<stop;++r)
            dst[r*k+j]=read_value(src,j*ld+r,type);
    }
    for (size_t j=0;j<k;++j) for (size_t r=whole;r<rows;++r)
        dst[r*k+j]=read_value(src,j*ld+r,type);
}
#endif
void widen(const unsigned char *src, float *out, size_t n, cudaDataType_t t) {
    if (t==CUDA_R_32F) { std::memcpy(out,src,n*4); return; }
    if (fp8(t)) {
        const auto *table=fp8_table(t);
        for (size_t i=0;i<n;++i) out[i]=table[src[i]];
        return;
    }
#if defined(__x86_64__) && defined(__GNUC__)
    if (t==CUDA_R_16F && __builtin_cpu_supports("f16c")) {
        widen_half(src,out,n);
        return;
    }
    if (t==CUDA_R_16BF && __builtin_cpu_supports("avx2")) {
        widen_bfloat(src,out,n);
        return;
    }
#endif
    for (size_t i=0; i<n; ++i) out[i]=read_value(src,i,t);
}

void pack_into(const void *src, int rows, int k, int ld, bool transpose,
               cudaDataType_t type, float *out) {
    const auto *bytes=static_cast<const unsigned char *>(src);
    const size_t pitch=size_t(ld)*unit(type);
    if (!transpose && ld==k) {
        widen(bytes,out,size_t(rows)*k,type);
    } else if (!transpose) {
        for (int i=0; i<rows; ++i) widen(bytes+i*pitch,out+size_t(i)*k,k,type);
    } else {
#if defined(__x86_64__) && defined(__GNUC__)
        if (rows>=8 && k>=8 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) {
            switch (type) {
                case CUDA_R_32F: return transpose_fast<CUDA_R_32F>(bytes,rows,k,ld,out);
                case CUDA_R_16F: return transpose_fast<CUDA_R_16F>(bytes,rows,k,ld,out);
                case CUDA_R_16BF: return transpose_fast<CUDA_R_16BF>(bytes,rows,k,ld,out);
                case CUDA_R_8I: return transpose_fast<CUDA_R_8I>(bytes,rows,k,ld,out);
                case CUDA_R_8F_E4M3: return transpose_fast<CUDA_R_8F_E4M3>(bytes,rows,k,ld,out);
                case CUDA_R_8F_E5M2: return transpose_fast<CUDA_R_8F_E5M2>(bytes,rows,k,ld,out);
                default: std::abort();
            }
        }
#endif
        // Convert each contiguous source strip once, then transpose inside L1.
        constexpr size_t tile=32;
        float tmp[tile];
        for (size_t r=0; r<size_t(rows); r+=tile) {
            const size_t count=std::min(tile,size_t(rows)-r);
            for (size_t j=0; j<size_t(k); ++j) {
                widen(bytes+j*pitch+r*unit(type),tmp,count,type);
                for (size_t i=0; i<count; ++i) out[(r+i)*k+j]=tmp[i];
            }
        }
    }
}
const float *pack(const void *src, int rows, int k, int ld, bool transpose,
                  cudaDataType_t type, std::unique_ptr<float[]> &scratch) {
    if (!transpose && ld==k && type==CUDA_R_32F) return static_cast<const float *>(src);
    scratch.reset(new float[size_t(rows)*k]);
    pack_into(src,rows,k,ld,transpose,type,scratch.get());
    return scratch.get();
}

// Optional weight reuse. Snapshot exact input bytes including padding. A raw
// address alone is unsafe after an in-place update or reallocation. A cache key
// is unique within the engine even if a later matrix has the same dimensions.
const float *weight(cublasContext &ctx, const void *src, int m, int k, int ld, bool transpose,
                    cudaDataType_t type, size_t span, std::unique_ptr<float[]> &tmp, uint64_t &key) {
    const size_t budget=size_t(ctx.cache_mib)<<20;
    auto &entry=ctx.weight;
    if (span>budget || size_t(m)*k*4>budget || entry.key==UINT64_MAX)
        return pack(src,m,k,ld,transpose,type,tmp);
    if (!entry.key || entry.rows!=m || entry.k!=k || entry.ld!=ld ||
        entry.transposed!=transpose || entry.type!=type || std::memcmp(entry.bytes.get(),src,span)) {
        cublasContext::Snapshot next;
        next.bytes.reset(new unsigned char[span]);
        std::memcpy(next.bytes.get(),src,span);
        next.rows=m; next.k=k; next.ld=ld; next.transposed=transpose;
        next.type=type; next.key=entry.key+1;
        pack(src,m,k,ld,transpose,type,next.packed);
        entry=std::move(next);
    }
    key=entry.key;
    return entry.packed ? entry.packed.get() : static_cast<const float *>(src);
}
