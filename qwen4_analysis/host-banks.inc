// Included inside namespace banked. A private, aligned, CPU-accessible GGML arena
// contains the already packed expert slices. It never enters any device argument.
struct HostArena {
    int pd = -1;
    size_t bytes = 0;
    void *ptr = nullptr;
    HostArena() = default;
    HostArena(const HostArena &) = delete;
    ~HostArena() { if (ptr) munmap(ptr, bytes); }
    bool reserve(int id, size_t n) {
        if (ptr || id < 0 || id >= 2 || !n || n > (1ull << 30)) return false;
        void *base = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) return false;
        ptr = base; pd = id; bytes = n;
        return true;
    }
};
// Guarded by the strict runtime mutex. Distinguish reused virtual addresses,
// partial writes, clears and complete model reloads.
static uint64_t write_serial = 0;
