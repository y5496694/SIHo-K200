// Host-only simulation of the ordered device commands. This file is linked
// into build/test_mock and build/test_sanitize only, never the shared library.
#ifndef KL1_VK_MOCK_TEST
#error mock.cpp is for the offline Vulkan test executable
#endif
#include "executor.h"
#include "kl1.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid simulated command");
}
void matmul(const float *x, const float *w, float *y, int m, int n, int k, bool transpose) {
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            float total = 0;
            for (int t = 0; t < k; ++t)
                total += x[i*k+t] * w[transpose ? j*k+t : t*n+j];
            y[i*n+j] = total;
        }
}
}

extern "C" int k200_sgemm(int m, int n, int k, const float *x, const float *w, float *y) {
    matmul(x, w, y, m, n, k, true);
    return 0;
}
extern "C" const char *k200_error() { return "mock GEMM error"; }

namespace kl1vk {
bool mock_guard = true, mock_error = false;
bool guarded() { return mock_guard; }

struct Mock final : Executor {
    std::vector<std::vector<float>> data;
    explicit Mock(const std::vector<size_t> &capacities) {
        for (auto bytes : capacities) data.emplace_back(bytes/sizeof(float));
    }
    float *at(uint32_t id, size_t len) {
        auto &v = data.at(id);
        require(len <= v.size());
        return v.data();
    }
    void upload(uint32_t dst, size_t offset, const void *src, size_t bytes) override {
        require(!(offset%4) && !(bytes%4));
        std::memcpy(at(dst, (offset+bytes)/4) + offset/4, src, bytes);
    }
    void download(void *dst, uint32_t src, size_t bytes) override {
        std::memcpy(dst, at(src, bytes/4), bytes);
    }
    void run(const Kernel &v, uint32_t a, uint32_t b, uint32_t c, uint32_t dst) override {
        if (mock_error) throw std::runtime_error("simulated device failure");
        const int batch = v.result.batch, m = v.result.rows, n = v.result.cols;
        const int k = v.a.cols, len = v.result.count();
        const float *x = at(a, v.a.count());
        const float *w = at(b, v.b.count());
        auto y = at(dst, len);
        require(y != x && y != w);
        switch (v.op) {
        case Op::fill:
            std::fill_n(y, len, v.scale);
            break;
        case Op::less:
            for (int i = 0; i < len; ++i) y[i] = float(x[i] < w[i]);
            break;
        case Op::select: {
            const auto z = at(c, len);
            require(y != z);
            for (int i = 0; i < len; ++i) y[i] = x[i] ? w[i] : z[i];
            break;
        }
        case Op::mm:
            require(v.b.batch == 1 && v.a.batch == v.result.batch);
            matmul(x, w, y, batch*m, n, k, v.transpose_b);
            break;
        case Op::bmm:
            require(v.b.batch == v.result.batch && v.a.batch == v.result.batch);
            for (int z = 0; z < batch; ++z)
                matmul(x+z*m*k, w+z*n*k, y+z*m*n, m, n, k, v.transpose_b);
            break;
        case Op::transpose:
            for (int z = 0; z < batch; ++z)
                for (int i = 0; i < m; ++i)
                    for (int j = 0; j < n; ++j)
                        y[(z*m+i)*n+j] = x[(z*n+j)*m+i];
            break;
        case Op::expand:
            for (int z = 0; z < batch; ++z) std::copy_n(x, m*n, y+z*m*n);
            break;
        case Op::scale:
            for (int i = 0; i < len; ++i) y[i] = x[i] * v.scale;
            break;
        case Op::add: case Op::mul:
            for (int i = 0; i < len; ++i) {
                auto z = (i / (m*n)) % v.b.batch;
                auto row = (i/n % m) % v.b.rows;
                auto col = (i%n) % v.b.cols;
                const float rhs = w[(z*v.b.rows+row)*v.b.cols+col];
                y[i] = v.op==Op::mul ? x[i] * rhs : x[i] + rhs;
            }
            break;
        case Op::softmax:
            for (int i = 0; i < len; i += n) {
                float largest = *std::max_element(x+i, x+i+n);
                float sum = 0;
                for (int j = i; j < i+n; ++j) sum += y[j] = std::exp(x[j] - largest);
                for (int j = i; j < i+n; ++j) y[j] /= sum;
            }
            break;
        case Op::relu: case Op::gelu: case Op::sigmoid: case Op::silu:
            for (int i = 0; i < len; ++i) {
                if (v.op == Op::relu) y[i] = std::max(x[i], 0.f);
                if (v.op == Op::gelu) y[i] = .5f*x[i]*(1.f+std::erf(x[i]/std::sqrt(2.f)));
                if (v.op == Op::sigmoid) y[i] = 1.f/(1.f+std::exp(-x[i]));
                if (v.op == Op::silu) y[i] = x[i]/(1.f+std::exp(-x[i]));
            }
            break;
        }
    }
};

std::unique_ptr<Executor> make_executor(uint32_t, const std::vector<size_t> &sizes) {
    return std::make_unique<Mock>(sizes);
}
}
