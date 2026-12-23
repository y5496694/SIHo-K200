#pragma once
#include <cstdint>
#include <cstddef>
#include <memory>
#include <vector>

// Internal interface. The offline executable and the production shared library
// link different implementations. There is no runtime path from one to the other.
namespace kl1vk {
struct Shape {
    uint32_t batch, rows, cols;
    bool operator==(const Shape &s) const {
        return batch==s.batch && rows==s.rows && cols==s.cols;
    }
    // Only called on a validated nonempty shape of at most 2^27 elements.
    uint32_t count() const { return batch * rows * cols; }
    size_t bytes() const { return size_t(count()) * sizeof(float); }
};

enum class Op { transpose, expand, mm, bmm, scale, add, mul, relu, silu, sigmoid, gelu,
                softmax, fill, less, select };

struct Instruction {
    Op op;
    uint32_t a, b, c;
    bool transpose_b;
    float scale;
};

struct Kernel {
    Op op;
    Shape a, b, result;
    bool transpose_b;
    float scale;
};

struct Executor {
    virtual ~Executor() = default;
    virtual void upload(uint32_t dst, size_t offset, const void *src, size_t bytes) = 0;
    virtual void run(const Kernel &kernel, uint32_t a, uint32_t b, uint32_t c, uint32_t dst) = 0;
    virtual void download(void *dst, uint32_t src, size_t bytes) = 0;
};

bool guarded();
std::unique_ptr<Executor> make_executor(uint32_t device, const std::vector<size_t> &capacities);
}
