// A single mutex orders every transfer, event and native submission.
// Opaque stream/event tokens are never dereferenced or reused.
namespace {
using Stamp = std::chrono::steady_clock;
struct Event {
    unsigned flags;
    bool recorded = false;
    Stamp::time_point stamp{};
};
struct Allocation { size_t bytes; bool locked_host; };
std::mutex gate;
std::map<uintptr_t, Allocation> buffers;
std::map<cudaStream_t, unsigned> streams;
std::map<cudaEvent_t, Event> events;
uintptr_t next_token = 256;
thread_local cudaError_t last_error = cudaSuccess;

cudaError_t status(cudaError_t rc) {
    if (rc != cudaSuccess) last_error = rc;
    return rc;
}

bool guarded() {
#ifdef CPU_TEST_ONLY
    return true;
#else
    const char *value = std::getenv("K200_GUARDED");
    return value && !std::strcmp(value, "1");
#endif
}

bool valid_stream(cudaStream_t stream) {
    return !stream || streams.count(stream);
}

enum class Region { host, staged, invalid };

// Check the whole span against one allocation, including any row padding.
// Ordinary host pointers remain subject to the caller's memcpy contract.
Region region(const void *p, size_t bytes) {
    const auto addr = reinterpret_cast<uintptr_t>(p);
    if (!addr || bytes > std::numeric_limits<uintptr_t>::max() - addr) return Region::invalid;
    auto next = buffers.upper_bound(addr);
    if (next != buffers.end() && next->first < addr + bytes) return Region::invalid;
    if (next != buffers.begin()) {
        auto prev = std::prev(next);
        const size_t offset = addr - prev->first;
        const auto &allocation = prev->second;
        if (offset <= allocation.bytes) {
            if (bytes > allocation.bytes - offset) return Region::invalid;
            return allocation.locked_host ? Region::host : Region::staged;
        }
    }
    return Region::host;
}

bool overlap(const void *a, size_t x, const void *b, size_t y) {
    const auto p = reinterpret_cast<uintptr_t>(a), q = reinterpret_cast<uintptr_t>(b);
    return p < q + y && q < p + x;
}

void release(void *p, Allocation a) {
    if (a.locked_host) munmap(p, a.bytes);  // also releases the page locks
    else std::free(p);
}

cudaError_t allocate(void **out, size_t bytes, bool host) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!bytes) return cudaErrorInvalidValue;
    if (bytes > size_t(PTRDIFF_MAX)) return cudaErrorMemoryAllocation;
    void *p = nullptr;
    if (host) {
        // Use a distinct mapping to avoid unlocking another allocation's pages.
        p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return cudaErrorMemoryAllocation;
        if (mlock(p, bytes)) { munmap(p, bytes); return cudaErrorMemoryAllocation; }
    } else if (posix_memalign(&p, 256, bytes)) return cudaErrorMemoryAllocation;
    const Allocation a{bytes, host};
    try { buffers.emplace(reinterpret_cast<uintptr_t>(p), a); }
    catch (const std::bad_alloc &) { release(p,a); return cudaErrorMemoryAllocation; }
    *out = p;
    return cudaSuccess;
}

cudaError_t unallocate(void *p, bool host) {
    if (!p) return cudaSuccess;
    auto it = buffers.find(reinterpret_cast<uintptr_t>(p));
    if (it == buffers.end() || host != it->second.locked_host)
        return host ? cudaErrorInvalidValue : cudaErrorInvalidDevicePointer;
    release(p,it->second);
    buffers.erase(it);
    return cudaSuccess;
}

bool extent(size_t pitch, size_t width, size_t height, size_t &bytes) {
    if (pitch < width || height - 1 > (SIZE_MAX - width) / pitch) return false;
    bytes = (height - 1)*pitch + width;
    return true;
}

cudaError_t copy2d(void *dst, size_t dpitch, const void *src, size_t spitch,
                   size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream) {
    if (!valid_stream(stream)) return cudaErrorInvalidResourceHandle;
    if (!width || !height) return cudaSuccess;
    size_t ds, ss;
    if (!extent(dpitch,width,height,ds) || !extent(spitch,width,height,ss))
        return cudaErrorInvalidPitchValue;
    const Region s=region(src,ss), d=region(dst,ds);
    if (s == Region::invalid || d == Region::invalid) return cudaErrorInvalidValue;
    const auto direction = static_cast<cudaMemcpyKind>(
        (s == Region::staged ? 2 : 0) + (d == Region::staged ? 1 : 0));
    if (kind != cudaMemcpyDefault && direction != kind) return cudaErrorInvalidMemcpyDirection;
    if (overlap(dst,ds,src,ss)) return cudaErrorInvalidValue;
    if (spitch == width && dpitch == width) std::memcpy(dst,src,ds);
    else for (size_t i=0; i<height; ++i)
        std::memcpy(static_cast<unsigned char*>(dst)+i*dpitch,
                    static_cast<const unsigned char*>(src)+i*spitch,width);
    return cudaSuccess;
}

cudaError_t fill2d(void *dst, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream) {
    if (!valid_stream(stream)) return cudaErrorInvalidResourceHandle;
    if (!width || !height) return cudaSuccess;
    size_t ds;
    if (!extent(pitch,width,height,ds)) return cudaErrorInvalidPitchValue;
    if (region(dst,ds) != Region::staged) return cudaErrorInvalidValue;
    if (pitch == width) std::memset(dst,value,ds);
    else for (size_t i=0; i<height; ++i)
        std::memset(static_cast<unsigned char*>(dst)+i*pitch,value,width);
    return cudaSuccess;
}
} // namespace

extern "C" {
cudaError_t cudaGetDeviceCount(int *count) {
    if (!count) return status(cudaErrorInvalidValue);
    *count = guarded() ? 1 : 0;
    return *count ? cudaSuccess : status(cudaErrorNoDevice);
}
cudaError_t cudaGetDevice(int *device) {
    if (!device) return status(cudaErrorInvalidValue);
    if (!guarded()) return status(cudaErrorNoDevice);
    *device = 0;
    return cudaSuccess;
}
cudaError_t cudaSetDevice(int device) {
    if (!guarded()) return status(cudaErrorNoDevice);
    return device ? status(cudaErrorInvalidDevice) : cudaSuccess;
}
cudaError_t cudaDeviceSynchronize() {
    std::lock_guard<std::mutex> lock(gate);
    return cudaSuccess;
}
cudaError_t cudaPeekAtLastError() { return last_error; }
cudaError_t cudaGetLastError() {
    const auto saved = last_error;
    last_error = cudaSuccess;
    return saved;
}
const char *cudaGetErrorName(cudaError_t err) {
#define K200_ERR(e) case e: return #e
    switch (err) {
        K200_ERR(cudaSuccess);
        K200_ERR(cudaErrorInvalidValue);
        K200_ERR(cudaErrorInvalidPitchValue);
        K200_ERR(cudaErrorMemoryAllocation);
        K200_ERR(cudaErrorInvalidDevicePointer);
        K200_ERR(cudaErrorInvalidMemcpyDirection);
        K200_ERR(cudaErrorNoDevice);
        K200_ERR(cudaErrorInvalidDevice);
        K200_ERR(cudaErrorInvalidResourceHandle);
        K200_ERR(cudaErrorNotReady);
        K200_ERR(cudaErrorNotSupported);
        default: return "cudaErrorUnknown";
    }
#undef K200_ERR
}
const char *cudaGetErrorString(cudaError_t err) {
    switch (err) {
        case cudaSuccess: return "success";
        case cudaErrorInvalidValue: return "invalid value or staging-buffer extent";
        case cudaErrorInvalidPitchValue: return "invalid pitch or row extent overflow";
        case cudaErrorMemoryAllocation: return "host staging or page lock allocation failed";
        case cudaErrorInvalidDevicePointer: return "invalid staging allocation";
        case cudaErrorInvalidMemcpyDirection: return "copy direction disagrees with buffer type";
        case cudaErrorNoDevice: return "K200 guard is not active";
        case cudaErrorInvalidDevice: return "invalid logical K200 device";
        case cudaErrorInvalidResourceHandle: return "invalid stream or event";
        case cudaErrorNotReady: return "operation in progress";
        case cudaErrorNotSupported: return "operation unsupported by K200 bridge";
        default: return "unknown K200 bridge error";
    }
}

cudaError_t cudaMalloc(void **ptr, size_t bytes) { return cudaMallocAsync(ptr,bytes,nullptr); }
cudaError_t cudaMallocAsync(void **ptr, size_t bytes, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gate);
    if (!valid_stream(stream)) return status(cudaErrorInvalidResourceHandle);
    return status(allocate(ptr,bytes,false));
}
cudaError_t cudaMallocPitch(void **ptr, size_t *pitch, size_t width, size_t height) {
    std::lock_guard<std::mutex> lock(gate);
    if (!ptr || !pitch) return status(cudaErrorInvalidValue);
    *ptr = nullptr;
    *pitch = 0;
    if (!width || !height || width > SIZE_MAX-255) return status(cudaErrorInvalidValue);
    const size_t row = (width + 255) & ~size_t(255);
    if (height > SIZE_MAX/row) return status(cudaErrorInvalidValue);
    const auto rc=allocate(ptr,row*height,false);
    if (rc == cudaSuccess) *pitch = row;
    return status(rc);
}
cudaError_t cudaFree(void *ptr) { return cudaFreeAsync(ptr,nullptr); }
cudaError_t cudaFreeAsync(void *ptr, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gate);
    if (!valid_stream(stream)) return status(cudaErrorInvalidResourceHandle);
    return status(unallocate(ptr,false));
}
cudaError_t cudaHostAlloc(void **ptr, size_t bytes, unsigned flags) {
    std::lock_guard<std::mutex> lock(gate);
    if (flags & ~(unsigned)cudaHostAllocPortable) return status(cudaErrorNotSupported);
    return status(allocate(ptr,bytes,true));
}
cudaError_t cudaMallocHost(void **ptr, size_t bytes) {
    return cudaHostAlloc(ptr,bytes,cudaHostAllocDefault);
}
cudaError_t cudaFreeHost(void *ptr) {
    std::lock_guard<std::mutex> lock(gate);
    return status(unallocate(ptr,true));
}
cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind) {
    return cudaMemcpyAsync(dst,src,bytes,kind,nullptr);
}
cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    return cudaMemcpy2DAsync(dst,bytes,src,bytes,bytes,1,kind,stream);
}
cudaError_t cudaMemcpy2D(void *dst, size_t dpitch, const void *src, size_t spitch,
                         size_t width, size_t height, cudaMemcpyKind kind) {
    return cudaMemcpy2DAsync(dst,dpitch,src,spitch,width,height,kind,nullptr);
}
cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch,
                              size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gate);
    return status(copy2d(dst,dpitch,src,spitch,width,height,kind,stream));
}
cudaError_t cudaMemset(void *dst, int value, size_t bytes) {
    return cudaMemsetAsync(dst,value,bytes,nullptr);
}
cudaError_t cudaMemsetAsync(void *dst, int value, size_t bytes, cudaStream_t stream) {
    return cudaMemset2DAsync(dst,bytes,value,bytes,1,stream);
}
cudaError_t cudaMemset2D(void *dst, size_t pitch, int value, size_t width, size_t height) {
    return cudaMemset2DAsync(dst,pitch,value,width,height,nullptr);
}
cudaError_t cudaMemset2DAsync(void *dst, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gate);
    return status(fill2d(dst,pitch,value,width,height,stream));
}

cudaError_t cudaStreamCreate(cudaStream_t *stream) { return cudaStreamCreateWithFlags(stream,0); }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *stream, unsigned flags) {
    std::lock_guard<std::mutex> lock(gate);
    if (!stream || (flags & ~unsigned(cudaStreamNonBlocking))) return status(cudaErrorInvalidValue);
    *stream = nullptr;
    const auto token = reinterpret_cast<cudaStream_t>(next_token++);
    try { streams.emplace(token, flags); }
    catch (const std::bad_alloc &) { return status(cudaErrorMemoryAllocation); }
    *stream = token;
    return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gate);
    return streams.erase(stream) ? cudaSuccess : status(cudaErrorInvalidResourceHandle);
}
cudaError_t cudaStreamGetFlags(cudaStream_t stream, unsigned *flags) {
    std::lock_guard<std::mutex> lock(gate);
    if (!flags) return status(cudaErrorInvalidValue);
    if (!valid_stream(stream)) return status(cudaErrorInvalidResourceHandle);
    *flags = stream ? streams.find(stream)->second : 0;
    return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gate);
    return valid_stream(stream) ? cudaSuccess : status(cudaErrorInvalidResourceHandle);
}
cudaError_t cudaStreamQuery(cudaStream_t stream) { return cudaStreamSynchronize(stream); }
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned flags) {
    std::lock_guard<std::mutex> lock(gate);
    if (flags) return status(cudaErrorInvalidValue);
    return valid_stream(stream) && events.count(event) ? cudaSuccess : status(cudaErrorInvalidResourceHandle);
}

cudaError_t cudaEventCreate(cudaEvent_t *event) { return cudaEventCreateWithFlags(event,0); }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, unsigned flags) {
    std::lock_guard<std::mutex> lock(gate);
    if (!event) return status(cudaErrorInvalidValue);
    *event = nullptr;
    if (flags & ~unsigned(cudaEventBlockingSync | cudaEventDisableTiming)) return status(cudaErrorNotSupported);
    const auto token = reinterpret_cast<cudaEvent_t>(next_token++);
    try { events.emplace(token, Event{flags}); }
    catch (const std::bad_alloc &) { return status(cudaErrorMemoryAllocation); }
    *event = token;
    return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t event) {
    std::lock_guard<std::mutex> lock(gate);
    return events.erase(event) ? cudaSuccess : status(cudaErrorInvalidResourceHandle);
}
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(gate);
    auto it = events.find(event);
    if (it == events.end() || !valid_stream(stream)) return status(cudaErrorInvalidResourceHandle);
    it->second.recorded = true;
    it->second.stamp = Stamp::now();
    return cudaSuccess;
}
cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    std::lock_guard<std::mutex> lock(gate);
    return events.count(event) ? cudaSuccess : status(cudaErrorInvalidResourceHandle);
}
cudaError_t cudaEventQuery(cudaEvent_t event) { return cudaEventSynchronize(event); }
cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end) {
    std::lock_guard<std::mutex> lock(gate);
    if (!ms) return status(cudaErrorInvalidValue);
    auto a=events.find(start), b=events.find(end);
    if (a == events.end() || b == events.end() || !a->second.recorded || !b->second.recorded ||
        ((a->second.flags | b->second.flags) & cudaEventDisableTiming))
        return status(cudaErrorInvalidResourceHandle);
    *ms = std::chrono::duration<float,std::milli>(b->second.stamp-a->second.stamp).count();
    return cudaSuccess;
}
} // extern "C"
