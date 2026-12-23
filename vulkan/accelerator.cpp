#include "executor.h"
#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace kl1vk {
namespace {
namespace xd = baidu::xpu::api;
void check(int status, const char *name) {
    if (status) throw std::runtime_error(std::string(name)+" returned "+std::to_string(status));
}
#define CALL(...) check((__VA_ARGS__), #__VA_ARGS__)

std::vector<int> dims(Shape s) { return {int(s.batch), int(s.rows), int(s.cols)}; }

struct Accelerator final : Executor {
    int pd = -1;
    xd::Context *ctx = nullptr;
    std::vector<void *> buffers;

    // Initialize after construction so all partially acquired resources are
    // released by the destructor if a later SDK call fails.
    void open(uint32_t device, const std::vector<size_t> &capacities) {
        int count = 0;
        CALL(xpu_device_count(&count));
        if (int(device) >= count) throw std::runtime_error("PD unavailable");
        uint64_t model = 0;
        CALL(xpu_device_get_attr(&model, XPUATTR_MODEL, device));
        if (model != K200) throw std::runtime_error("expected K200");
        CALL(xpu_set_device(device));
        pd = int(device);
        ctx = xd::create_context();
        if (!ctx) throw std::runtime_error("failed to create XDNN context");
        ctx->set_ncluster(4);
        ctx->set_nsdnn(4);
        buffers.resize(capacities.size());
        for (size_t i = 0; i < capacities.size(); ++i)
            CALL(xpu_malloc(&buffers[i], capacities[i], XPU_MEM_HBM));
    }

    ~Accelerator() override {
        if (pd < 0 || xpu_set_device(pd)) return;
        xpu_wait();
        for (auto p : buffers) if (p) xpu_free(p);
        if (ctx) xd::destroy_context(ctx);
    }

    void upload(uint32_t dst, size_t offset, const void *src, size_t bytes) override {
        CALL(xpu_set_device(pd));
        CALL(xpu_memcpy(static_cast<char *>(buffers[dst])+offset, src, bytes, XPU_HOST_TO_DEVICE));
    }

    void run(const Kernel &v, uint32_t a, uint32_t b, uint32_t c, uint32_t dst) override {
        CALL(xpu_set_device(pd));
        auto x = static_cast<const float *>(buffers[a]);
        auto w = static_cast<const float *>(buffers[b]);
        auto y = static_cast<float *>(buffers[dst]);
        const int len = v.result.count(), batch = v.result.batch;
        const int m = v.result.rows, n = v.result.cols, k = v.a.cols;
        switch (v.op) {
        case Op::transpose:
            CALL(xd::transpose<float>(ctx, x, y, dims(v.a), {0, 2, 1}));
            break;
        case Op::expand:
            CALL(xd::broadcast<float>(ctx, x, y, dims(v.a), dims(v.result)));
            break;
        case Op::mm:
            CALL(xd::fc<float,float,float,int16_t>(ctx, x, w, y, batch*m, n, k, false,
                                                   v.transpose_b, nullptr, nullptr, nullptr));
            break;
        case Op::bmm:
            CALL(xd::fc_batched<float,float,float,int16_t>(ctx, batch, false, v.transpose_b,
                m, n, k, 1.f, x, m*k, w, n*k, 0.f, y, m*n, nullptr, nullptr));
            break;
        case Op::scale:
            CALL(xd::scale<float>(ctx, x, y, len, true, v.scale, 0.f));
            break;
        case Op::add:
            if (v.a == v.b) CALL(xd::add<float>(ctx, x, w, y, len));
            else CALL(xd::broadcast_add<float>(ctx, x, w, y, dims(v.a), dims(v.b)));
            break;
        case Op::mul:
            if (v.a == v.b) CALL(xd::mul<float>(ctx, x, w, y, len));
            else CALL(xd::broadcast_mul<float>(ctx, x, w, y, dims(v.a), dims(v.b)));
            break;
        case Op::relu: CALL(xd::relu<float>(ctx, x, y, len)); break;
        case Op::silu: CALL(xd::swish<float>(ctx, x, y, len)); break;
        case Op::sigmoid: CALL(xd::sigmoid<float>(ctx, x, y, len)); break;
        case Op::gelu: CALL(xd::gelu<float>(ctx, x, y, len)); break;
        case Op::softmax: CALL(xd::softmax<float>(ctx, x, y, {batch*m, n}, 1)); break;
        case Op::fill: CALL(xd::constant<float>(ctx, y, len, v.scale)); break;
        case Op::less:
            CALL(xd::less_than<float>(ctx, x, w, static_cast<bool *>(buffers[dst]), len));
            break;
        case Op::select:
            CALL(xd::select<float>(ctx, static_cast<bool *>(buffers[a]), w,
                                   static_cast<const float *>(buffers[c]), y, {len}, {len}));
            break;
        }
    }

    void download(void *dst, uint32_t src, size_t bytes) override {
        CALL(xpu_set_device(pd));
        CALL(xpu_wait());
        CALL(xpu_memcpy(dst, buffers[src], bytes, XPU_DEVICE_TO_HOST));
    }
};
}

bool guarded() {
    const auto *val = std::getenv("K200_GUARDED");
    return val && !std::strcmp(val, "1");
}

std::unique_ptr<Executor> make_executor(uint32_t device, const std::vector<size_t> &capacities) {
    auto ptr = std::make_unique<Accelerator>();
    ptr->open(device, capacities);
    return ptr;
}
}
