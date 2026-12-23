#include "kl1_vk.h"
#include "catalog.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <new>
#include <vector>

namespace {
using kl1vk::Reference;
using kl1vk::Shader;
using kl1vk::catalog;
static_assert(sizeof(Kl1VkGroupedGemm) == 48 && offsetof(Kl1VkGroupedGemm, b_group) == 44,
              "Grouped push constant layout must match scores.comp and gemm.comp");

struct Location {
    uint32_t set, binding;
};
bool same(Location a, Location b) {
    return a.set == b.set && a.binding == b.binding;
}

// A debug LiteralString must be valid UTF-8 with one trailing, zero-padded
// word. Embedded NULs cannot hide extra words. Do not interpret any text.
bool valid_string(const uint32_t *words, size_t count) {
    const auto *p = reinterpret_cast<const unsigned char *>(words);
    const auto *end = p + count * sizeof(uint32_t);
    while (p != end) {
        const unsigned char first = *p++;
        if (!first)
            return end-p < 4 && std::all_of(p, end, [](unsigned char c) { return c == 0; });
        if (first < 0x80) continue;
        if (first < 0xc2 || first > 0xf4) return false;
        const int extra = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        if (end-p < extra ||
            (first == 0xe0 && *p < 0xa0) || (first == 0xed && *p >= 0xa0) ||
            (first == 0xf0 && *p < 0x90) || (first == 0xf4 && *p >= 0x90)) return false;
        for (int i = 0; i < extra; ++i) if ((*p++ & 0xc0) != 0x80) return false;
    }
    return false;
}

constexpr uint32_t source = 3, name = 5, member_name = 6, decorate = 71;
constexpr uint32_t binding = 33, descriptor_set = 34;
bool location_word(const uint32_t *w) {
    return w[0] == ((4u << 16) | decorate) && (w[2] == binding || w[2] == descriptor_set);
}

// Positions of IDs in TRUSTED instructions, bit zero denotes the opcode.
// Never infer IDs by numeric range: literals (e.g. constants and strides)
// often have the same value as an ID. Unknown formats fail closed.
int id_mask(const uint32_t *w) {
    const auto n = w[0] >> 16;
    if (!n || n > 16) return -1;
    constexpr int all = 0xfffe;
    switch (w[0] & 0xffffu) {
    case 11: return 2;                               // ExtInstImport
    case 12: return all & ~(1 << 4);               // ExtInst, GLSL.std.450
    case 14: case 17: case 56: case 253: return 0; // MemoryModel, Capability, FunctionEnd, Return
    case 15: // EntryPoint: execution model, function ID, "main\0", interfaces
        return n >= 5 && w[3] == 0x6e69616d && !w[4] ? 0xffe4 : -1;
    case 16: return n == 6 && w[2] == 17 ? 2 : -1; // ExecutionMode LocalSize
    case 19: case 20: case 21: case 22: return 2;  // TypeVoid/Bool/Int/Float
    case 23: case 43: return 6;                    // TypeVector, Constant
    case 32: return 10;                            // TypePointer
    case 54: return 22;                            // Function
    case 59: return n == 4 ? 6 : -1;               // Variable without initializer
    case 61: return n == 4 ? all : -1;             // Load without access flags
    case 62: return n == 3 ? all : -1;             // Store without access flags
    case 71: case 72: return 2;                    // Decorate, MemberDecorate
    case 246: return n == 4 ? 6 : -1;              // LoopMerge
    case 247: return 2;                            // SelectionMerge
    case 250: return n == 4 ? all : -1;            // BranchConditional without weights
    case 251: return n == 3 ? all : -1;            // Switch without cases
    case 28: case 29: case 30: case 33: case 44:  // Aggregates, TypeFunction, ConstantComposite
    case 65: case 124: case 127: case 128: case 129: case 131: // AccessChain and arithmetic
    case 132: case 133: case 134: case 136: case 157: case 168: case 169:
    case 170: case 171: case 172: case 174: case 176: case 180: case 183:
    case 194: case 199: case 224: case 245: case 248: case 249:
        return all;
    default: return -1;
    }
}

struct Descriptor {
    uint32_t target = 0, seen = 0;
    Location location{};
};

struct Module {
    std::vector<const uint32_t *> core, names;
    std::vector<uint32_t> files;
    Descriptor descriptors[4]{};
    uint32_t slots = 0, version = 0, bound = 0;

    bool record(const uint32_t *w) {
        uint32_t i = 0;
        while (i < slots && descriptors[i].target != w[1]) ++i;
        if (i == 4 || !w[1] || w[1] >= bound) return false;
        auto &d = descriptors[i];
        if (i == slots) { d.target = w[1]; ++slots; }
        const uint32_t bit = w[2] == binding ? 1 : 2;
        if (d.seen & bit) return false;
        d.seen |= bit;
        (bit == 1 ? d.location.binding : d.location.set) = w[3];
        return true;
    }

    // Separate only specifically recognized diagnostic instructions and
    // descriptor locations. Keep every executable word in original order.
    bool read(const uint32_t *src, size_t count) {
        version = src[1];
        bound = src[3];
        if (src[0] != 0x07230203 || src[4] || !bound || bound > 0x400000) return false;
        enum Region { header, debug, labels, processed, annotations, body, function };
        Region region = header;
        bool continued = false, before_function = false;
        std::vector<uint32_t> file_refs;
        for (size_t pos = 5; pos < count;) {
            const auto *w = src + pos;
            const uint32_t op = w[0] & 0xffff, n = w[0] >> 16;
            if (!n || n > count-pos) return false;
            pos += n;
            if (op == 8 || op == 317) { // Line / NoLine
                if (region != body && region != function) return false;
                if (region == body) before_function = true;
                if (op == 8) {
                    if (n != 4) return false;
                    file_refs.push_back(w[1]);
                } else if (n != 1) return false;
                continue;
            }
            if (before_function && op != 54) return false;
            before_function = false;
            if (op == 2) { // SourceContinued
                if (!continued || !valid_string(w+1,n-1)) return false;
                continue;
            }
            continued = false;
            if (op == 7 || op == source || op == 4) {
                if (region != debug) return false;
                if (op == 7) { // String
                    if (n < 3 || !w[1] || w[1] >= bound || !valid_string(w+2,n-2)) return false;
                    files.push_back(w[1]);
                } else if (op == source) {
                    if (n < 3 || w[1] != 2 || (w[2] != 450 && w[2] != 460)) return false;
                    if (n >= 4) file_refs.push_back(w[3]);
                    if (n >= 5 && !valid_string(w+4,n-4)) return false;
                    continued = n >= 5;
                } else if (!valid_string(w+1,n-1)) return false; // SourceExtension
            } else if (op == name || op == member_name) {
                const uint32_t first = op == name ? 2 : 3;
                if ((region != debug && region != labels) || n <= first ||
                    !valid_string(w+first,n-first)) return false;
                region = labels;
                names.push_back(w);
            } else if (op == 330) { // ModuleProcessed
                if (version < 0x10100 || region < debug || region > processed ||
                    !valid_string(w+1,n-1)) return false;
                region = processed;
            } else {
                if (op == 16) region = debug;
                else if (op == decorate || op == 72) {
                    if (region < debug || region > annotations) return false;
                    region = annotations;
                    if (location_word(w)) {
                        if (!record(w)) return false;
                        continue;
                    }
                } else if (op == 54) region = function;
                else if (op == 56) region = body;
                else if (region == annotations) region = body;
                core.push_back(w);
            }
        }
        if (before_function) return false;
        std::sort(files.begin(),files.end());
        if (std::adjacent_find(files.begin(),files.end()) != files.end()) return false;
        for (uint32_t file : file_refs)
            if (!std::binary_search(files.begin(),files.end(),file)) return false;
        for (uint32_t i = 0; i < slots; ++i) {
            if (descriptors[i].seen != 3) return false;
            for (uint32_t j = 0; j < i; ++j)
                if (same(descriptors[i].location,descriptors[j].location)) return false;
        }
        return true;
    }
};

// Only the trusted ID space determines the size of working storage.
// The supplied bound can be sparse and never sizes a host allocation.
constexpr size_t reference_bound() {
    size_t result = 0;
    for (const auto &ref : catalog) result = std::max(result, size_t(ref.words[3]));
    return result;
}

bool matches(const Reference &ref, const Module &src, Location *where) {
    if (src.version != ref.words[1] || src.slots != ref.descriptors) return false;
    std::array<uint32_t,reference_bound()> mapping{};
    size_t index = 0;
    for (size_t pos = 5; pos < ref.count;) {
        const auto *w = ref.words + pos;
        const uint32_t op = w[0] & 0xffff, n = w[0] >> 16;
        if (!n || n > ref.count-pos) return false;
        pos += n;
        if (op == source || op == name || op == member_name || location_word(w)) continue;
        if (index == src.core.size()) return false;
        const auto *got = src.core[index++];
        if (w[0] != got[0]) return false;
        const int mask = id_mask(w);
        if (mask < 0) return false;
        for (uint32_t i = 1; i < n; ++i) {
            if (mask & (1 << i)) {
                if (!w[i] || w[i] >= mapping.size() || !got[i] || got[i] >= src.bound) return false;
                auto &id = mapping[w[i]];
                if (id && id != got[i]) return false;
                id = got[i];
            } else if (got[i] != w[i]) return false;
        }
    }
    if (index != src.core.size()) return false;
    for (uint32_t i = 0; i < ref.descriptors; ++i) {
        const auto target = mapping[ref.ids[i]];
        uint32_t slot = 0;
        while (slot < src.slots && src.descriptors[slot].target != target) ++slot;
        if (slot == src.slots) return false;
        where[i] = src.descriptors[slot].location;
    }
    // No two reference IDs may alias, even if every use was changed.
    std::sort(mapping.begin(),mapping.end());
    auto first = std::upper_bound(mapping.begin(),mapping.end(),0u);
    if (std::adjacent_find(first,mapping.end()) != mapping.end()) return false;
    for (uint32_t file : src.files)
        if (std::binary_search(first,mapping.end(),file)) return false;
    for (auto w : src.names) {
        if (!std::binary_search(first,mapping.end(),w[1])) return false;
        if ((w[0] & 0xffff) == member_name) {
            const auto field = [w](const uint32_t *type) {
                return (type[0] & 0xffff) == 30 && type[1] == w[1] && w[2] < (type[0] >> 16)-2;
            };
            if (std::none_of(src.core.begin(),src.core.end(),field)) return false;
        }
    }
    return true;
}

int lower(const Kl1VkShaderStep &s, uint32_t dst, Kl1VkStep &node, uint32_t &b_group) {
    if (!s.spirv || uintptr_t(s.spirv) % alignof(uint32_t) ||
        s.bytes < 20 || s.bytes > 65536 || s.bytes % 4) return KL1_VK_UNSUPPORTED_SHADER;
    Module module;
    try {
        if (!module.read(s.spirv,s.bytes/4)) return KL1_VK_UNSUPPORTED_SHADER;
    } catch (const std::bad_alloc &) {
        return KL1_VK_UNSUPPORTED_SHADER;
    }
    Location where[4]{};
    const Reference *ref = nullptr;
    for (const auto &candidate : catalog) {
        if (matches(candidate,module,where)) {
            ref = &candidate;
            break;
        }
    }
    if (!ref) return KL1_VK_UNSUPPORTED_SHADER;
    if (!s.push_constants || s.binding_count != ref->descriptors) return KL1_VK_INVALID;
    auto &p = node.op;
    b_group = 1;
    if (ref->kind == Shader::linear) {
        uint32_t shape[3];
        if (s.push_bytes != sizeof(shape)) return KL1_VK_INVALID;
        std::memcpy(shape, s.push_constants, sizeof(shape));
        p = {shape[0], shape[1], shape[2], 1, ref->flags, KL1_VK_IDENTITY, 1, 0, 0, 0, 0};
    } else if (ref->kind == Shader::gemm) {
        if (s.push_bytes != sizeof(p)) return KL1_VK_INVALID;
        std::memcpy(&p, s.push_constants, sizeof(p));
        if (p.activation > KL1_VK_GELU || (p.flags & ~15u) != ref->flags)
            return KL1_VK_INVALID;
    } else {
        Kl1VkGroupedGemm grouped;
        if (s.push_bytes != sizeof(grouped)) return KL1_VK_INVALID;
        std::memcpy(&grouped, s.push_constants, sizeof(grouped));
        p = grouped.op;
        b_group = grouped.b_group;
        if (ref->kind == Shader::scores) {
            if (p.flags != KL1_VK_TRANSPOSE_B || p.activation != KL1_VK_SOFTMAX ||
                (p.beta != 0.f && p.beta != 1.f)) return KL1_VK_INVALID;
        } else if (p.activation > KL1_VK_GELU || (p.flags & ~3u)) return KL1_VK_INVALID;
    }
    if (!p.m || !p.n || !p.batch || s.groups_z != p.batch) return KL1_VK_INVALID;
    if (ref->kind == Shader::scores) {
        if (s.groups_x != 1 || s.groups_y != p.m) return KL1_VK_INVALID;
    } else if (s.groups_x != 1 + (p.n-1)/ref->tile || s.groups_y != 1 + (p.m-1)/ref->tile)
        return KL1_VK_INVALID;

    uint32_t values[4]{};
    for (uint32_t slot = 0; slot < ref->descriptors; ++slot) {
        bool found = false;
        for (uint32_t j = 0; j < s.binding_count; ++j) {
            const auto &b = s.bindings[j];
            if (!same(where[slot], {b.descriptor_set, b.binding})) continue;
            if (found) return KL1_VK_INVALID;
            values[slot] = b.value;
            found = true;
        }
        if (!found) return KL1_VK_INVALID;
    }
    if (values[ref->descriptors-1] != dst) return KL1_VK_INVALID;
    if (ref->descriptors == 4 && p.beta == 0 && values[2] != UINT32_MAX)
        return KL1_VK_INVALID;
    node.a = values[0];
    node.b = values[1];
    node.c = p.beta == 0 ? 0 : values[2];
    return KL1_VK_SUCCESS;
}
} // namespace

extern "C" int kl1_vk_plan_create_spirv(uint32_t device, uint32_t inputs, uint32_t count,
                                         const Kl1VkShaderStep *steps, Kl1VkPlan **out) {
    if (!out) return KL1_VK_INVALID;
    *out = nullptr;
    if (device > 1 || !inputs || inputs > 64 || !count || count > 64 || !steps)
        return KL1_VK_INVALID;
    Kl1VkStep nodes[64]{};
    uint32_t b_groups[64]{};
    for (uint32_t i = 0; i < count; ++i) {
        const int status = lower(steps[i], inputs+i, nodes[i], b_groups[i]);
        if (status != KL1_VK_SUCCESS) return status;
    }
    return kl1_vk_plan_create_grouped(device, inputs, count, nodes, b_groups, out);
}
