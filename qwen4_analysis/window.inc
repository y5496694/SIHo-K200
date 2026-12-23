// Included inside namespace banked. Each window preserves all original expert
// offsets. No remapping of the model's router output or packed device images.
struct Windows {
    static constexpr size_t slice_bytes = 589824;
    static constexpr int max_extra = 20;
    struct Slot {
        resident::Allocation hbm;
        std::array<uint64_t,256> serial{};
        std::array<size_t,256> age{};
    };
    Slot slots[3 + max_extra];
    int pd = -1, kept = 0, limit = 0;
    size_t uploads = 0, hits = 0, groups = 0, ranges = 0;
    void *selected[3]{};

    Windows() {
        const char *env = std::getenv("K200_BANK_CACHE");
        if (env && *env) {
            char *end = nullptr;
            long value = std::strtol(env, &end, 10);
            if (!*end && value >= 0 && value <= max_extra) limit = int(value);
        }
    }
    ~Windows() {
        if (groups) std::fprintf(stderr,
            "K200_Q4_WINDOWS pd=%d groups=%zu windows_used=%d uploads=%zu hit_slices=%zu h2d_bytes=%zu copies=%zu\n",
            pd, groups, kept, uploads, hits, uploads*slice_bytes, ranges);
    }

    // The previous SDNN/CL chain has completed before reusing the same slot.
    bool stage(int id, const ggml_tensor *a, const ggml_tensor *b, const ggml_tensor *c) {
        if (id < 0 || id >= 2 || (pd >= 0 && pd != id)) return false;
        pd = id;
        const ggml_tensor *first = a ? a : c;
        const ggml_tensor *ids = first->src[2];
        if (!ids || ids->ne[0] != 8 || ids->type != GGML_TYPE_I32 ||
            ids->nb[0] != 4 || ids->nb[1] < 32 || ids->nb[1] > 4096 || ids->nb[1] % 4 ||
            ids->ne[1] <= 0 || ids->ne[1] > 512 || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
        const size_t stride = ids->nb[1] / sizeof(int32_t);
        const size_t n = size_t(ids->ne[1] - 1) * stride + 8;
        if (n * 4 > ggml_nbytes(ids)) return false;
        std::vector<int32_t> routes;
        try { routes.resize(n); } catch (const std::bad_alloc &) { return false; }
        select(id);
        check(kunlun::wait());
        check(kunlun::copy(routes.data(), ids->data, n*4, kunlun::device_to_host));
        check(kunlun::wait());
        std::array<bool,256> needed{};
        int wanted[256], count = 0;
        for (int token = 0; token < ids->ne[1]; ++token) {
            for (size_t j = 0; j < 8; ++j) {
                const int route = routes[size_t(token)*stride + j];
                if (route < 0 || route >= 256) return false;
                if (!needed[route]) wanted[count++] = route;
                needed[route] = true;
            }
        }
        const ggml_tensor *ops[3]{a,b,c};
        std::array<bool,3+max_extra> used{};
        for (int lane = 0; lane < 3; ++lane) {
            selected[lane] = nullptr;
            const auto *op = ops[lane];
            if (!op) continue;
            if (op->src[2] != ids || !is_weight(op->src[0]) || !ready(op)) return false;
            const auto *t = op->src[0];
            auto *storage = static_cast<Storage *>(t->buffer->context);
            auto *w = storage->find(t);
            if (!w || storage->memory.pd != id || !w->serial ||
                w->experts != 256 || w->bytes != 256*slice_bytes ||
                t->nb[2] != slice_bytes || !w->tile || slice_bytes % w->tile) return false;

            // One SDNN argument points to a full bank. Share its unused expert
            // offsets across layers. Only the requested offsets must agree
            // with this weight. Never reuse a concurrent lane's argument.
            int place = -1, best = -1;
            size_t penalty = 0;
            for (int i=0; i<3+limit; ++i) {
                if (used[i]) continue;
                int score=0;
                size_t cost=0;
                for(int j=0;j<count;++j) {
                    const int e=wanted[j];
                    if(slots[i].serial[e]==w->serial) ++score;
                    else cost+=slots[i].age[e];
                }
                if (score>best || (score==best && cost<penalty)) {
                    place=i; best=score; penalty=cost;
                }
            }
            if (place<0) return false;
            used[place]=true;
            auto &slot = slots[place];
            if (!slot.hbm.ptr) ++kept;
            if (!slot.hbm.reserve(id, w->bytes)) return false;
            for(int j=0;j<count;++j) slot.age[wanted[j]]=groups+1;
            selected[lane] = slot.hbm.ptr;
            select(id);
            for (int i = 0; i < 256;) {
                if (!needed[i]) { ++i; continue; }
                if (slot.serial[i] == w->serial) { ++hits; ++i; continue; }
                int end = i + 1;
                while (end < 256 && needed[end] && slot.serial[end] != w->serial) ++end;
                const size_t offset = size_t(i) * slice_bytes, bytes = size_t(end-i) * slice_bytes;
                check(kunlun::copy(static_cast<uint8_t *>(slot.hbm.ptr) + offset,
                    reinterpret_cast<const void *>(w->base + offset), bytes, kunlun::host_to_device));
                check(kunlun::wait());
                std::fill(slot.serial.begin()+i, slot.serial.begin()+end, w->serial);
                ++ranges;
                uploads += end - i;
                i = end;
            }
        }
        ++groups;
        return true;
    }
};
