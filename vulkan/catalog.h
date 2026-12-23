#pragma once
#include <cstddef>
#include <cstdint>

namespace kl1vk {
enum class Shader { linear, gemm, grouped, scores };
struct Reference {
    const uint32_t *words;
    size_t count;
    Shader kind;
    uint32_t tile, flags, descriptors, ids[4];
};
#include "catalog.inc"
}
