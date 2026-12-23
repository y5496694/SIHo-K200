#include "kl1_vk.h"
#include "executor.h"
#include "kl1.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <unistd.h>

namespace {
#include "linear_bytes.inc"
#include "gemm_bytes.inc"
using namespace kl1vk;

static_assert(sizeof(float) == 4 && sizeof(Kl1VkGemm) == 44 &&
              offsetof(Kl1VkGemm, alpha) == 24 && offsetof(Kl1VkGemm, c_batch) == 32,
              "GEMM push constant layout must match gemm.comp");

// The SDK's current device is shared within a process.
std::mutex runtime;
thread_local char diagnostic[512]{};
int device_error(const char *what) {
    std::snprintf(diagnostic, sizeof(diagnostic), "%s", what ? what : "unknown device failure");
    return KL1_VK_DEVICE_ERROR;
}
constexpr size_t max_elements = 1u << 27;
constexpr uint64_t max_reserved = uint64_t(4096) << 20;

bool valid(Shape s) {
    // Check before multiplying: three uint32 dimensions can overflow even uint64_t.
    return s.batch && s.rows && s.cols && s.batch <= max_elements / s.rows / s.cols;
}

bool mapped_range(const VkMappedMemoryRange &r, const void *p, size_t used) {
    return r.sType == VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE && r.memory && p &&
           !(uintptr_t(p) % 4) && !(r.offset % 4) && r.size != VK_WHOLE_SIZE &&
           r.size >= used && r.offset <= UINT64_MAX - r.size && uintptr_t(p) <= UINTPTR_MAX - used;
}

bool overlap(const VkMappedMemoryRange &a, const void *x, size_t sx,
             const VkMappedMemoryRange &b, const void *y, size_t sy) {
    return (a.memory == b.memory && a.offset < b.offset + sy && b.offset < a.offset + sx) ||
           (uintptr_t(x) < uintptr_t(y) + sy && uintptr_t(y) < uintptr_t(x) + sx);
}

struct Invalid {};
void need(bool ok) {
    if (!ok) throw Invalid{};
}

bool workgroups(uint32_t m, uint32_t n, uint32_t batch, uint32_t x, uint32_t y, uint32_t z) {
    return m && n && batch && x == 1 + (n - 1)/8 && y == 1 + (m - 1)/8 && z == batch;
}

bool reuse(const VkMappedMemoryRange &r) {
    return !r.memory && !r.sType && !r.pNext && !r.offset && !r.size;
}

struct Program {
    struct Stage {
        uint32_t first, end;
        uint64_t parents, dependencies;
    };
    struct Prepared {
        uint64_t dependencies = 0;
        uint32_t output = 0; // zero for an ordinary command, otherwise the retained value ID
    };
    uint32_t inputs;
    std::vector<Shape> shapes;
    std::vector<Instruction> code;
    std::vector<Stage> stages;
    std::vector<Prepared> prepared;
    std::vector<uint32_t> slots;
    std::vector<size_t> capacities;
    uint64_t reserved = 0, cached = 0, preprocessing = 0;

    // Resolve graph input/step indices to indices in the lowered program.
    Program(uint32_t count, uint32_t steps, const Kl1VkStep *nodes, const uint32_t *b_groups)
        : inputs(count) {
        need(inputs && inputs <= 64 && steps && steps <= 64 && nodes);
        shapes.resize(inputs);
        std::vector<uint32_t> values(inputs);
        for (uint32_t i = 0; i < inputs; ++i) values[i] = i;
        auto operand = [&](uint32_t id, Shape expected) {
            need(id < values.size() && valid(expected));
            const auto value = values[id];
            if (!shapes[value].batch) shapes[value] = expected;
            need(shapes[value] == expected);
            return value;
        };
        auto emit = [&](Op op, Shape result, uint32_t a, uint32_t b = 0,
                        bool tr = false, float scale = 1.f, uint32_t c = 0) {
            need(valid(result));
            code.push_back({op, a, b, c, tr, scale});
            shapes.push_back(result);
            return uint32_t(shapes.size() - 1);
        };
        for (uint32_t i = 0; i < steps; ++i) {
            const auto &s = nodes[i];
            const auto &p = s.op;
            const auto first = uint32_t(code.size());
            const Shape out{p.batch, p.m, p.n};
            need(valid(out) && !(p.flags & ~31u) && p.activation <= KL1_VK_SOFTMAX &&
                 std::isfinite(p.alpha) && std::isfinite(p.beta));
            const bool gate = p.flags & KL1_VK_GATE_C;
            if (gate) need(p.beta != 0.f && p.activation != KL1_VK_SOFTMAX);
            const uint32_t group = b_groups ? b_groups[i] : 1;
            need(group && p.batch % group == 0);
            if (group != 1) need(!(p.flags & (KL1_VK_SHARE_A | KL1_VK_SHARE_B)));
            const bool ta = p.flags & KL1_VK_TRANSPOSE_A, tb = p.flags & KL1_VK_TRANSPOSE_B;
            const uint32_t ba = (p.flags & KL1_VK_SHARE_A) ? 1 : p.batch;
            const uint32_t bb = (p.flags & KL1_VK_SHARE_B) ? 1 : p.batch / group;
            auto a = operand(s.a, {ba, ta ? p.k : p.m, ta ? p.m : p.k});
            const auto b = operand(s.b, {bb, tb ? p.n : p.k, tb ? p.k : p.n});
            if (ta) a = emit(Op::transpose, {ba, p.m, p.k}, a);

            // Shared weights reduce to one tall matrix multiply. For a shared
            // left operand, expand on device instead of re-uploading each copy.
            const uint32_t batches = std::max(ba, bb);
            if (ba < batches) a = emit(Op::expand, {batches, p.m, p.k}, a);
            auto y = emit(bb == 1 ? Op::mm : Op::bmm, {batches, p.m, p.n}, a, b, tb);
            if (p.alpha != 1.f) y = emit(Op::scale, shapes[y], y, 0, false, p.alpha);
            if (batches < p.batch) y = emit(Op::expand, out, y);

            uint32_t c = 0;
            if (p.beta != 0.f) {
                const Shape cshape{p.c_batch, p.c_rows, p.c_cols};
                need((p.c_batch == 1 || p.c_batch == p.batch) &&
                     (p.c_rows == 1 || p.c_rows == p.m) && (p.c_cols == 1 || p.c_cols == p.n));
                c = operand(s.c, cshape);
                if (p.beta != 1.f) c = emit(Op::scale, cshape, c, 0, false, p.beta);
                if (!gate) y = emit(Op::add, out, y, c);
            } else need(!p.c_batch && !p.c_rows && !p.c_cols);
            if (p.activation == KL1_VK_SOFTMAX && p.beta != 0.f) {
                // One -inf can poison an entire KL1 softmax. Clamp blocked
                // logits before invoking it, then zero their probabilities,
                // including fully masked rows. The mask never leaves HBM.
                const auto lowest = emit(Op::fill, out, 0, 0, false, -std::numeric_limits<float>::max());
                const auto blocked = emit(Op::less, out, y, lowest);
                const auto finite = emit(Op::select, out, blocked, lowest, false, 1, y);
                const auto weights = emit(Op::softmax, out, finite);
                const auto zero = emit(Op::fill, out, 0, 0, false, 0);
                y = emit(Op::select, out, blocked, zero, false, 1, weights);
            } else if (p.activation) {
                constexpr Op acts[] = {Op::relu, Op::silu, Op::sigmoid, Op::gelu, Op::softmax};
                y = emit(acts[p.activation - 1], out, y);
            }
            if (gate) y = emit(Op::mul, out, y, c);
            values.push_back(y);
            // Operand indices were checked above. Keep direct graph edges as
            // well as every external dependency, including residuals/masks.
            Stage stage{first, uint32_t(code.size()), 0, 0};
            auto reads = [&](uint32_t id) {
                if (id < inputs) stage.dependencies |= uint64_t(1) << id;
                else {
                    stage.parents |= uint64_t(1) << (id-inputs);
                    stage.dependencies |= stages[id-inputs].dependencies;
                }
            };
            reads(s.a);
            reads(s.b);
            if (p.beta != 0.f) reads(s.c);
            stages.push_back(stage);
        }
        allocate_slots();
    }

    // Work backwards from the final step. A clean cached result cuts off only
    // that path. Ancestors required by another consumer still execute.
    uint64_t schedule(uint64_t changed) const {
        uint64_t needed = uint64_t(1) << (stages.size()-1);
        for (size_t i = stages.size(); i-- > 0;) {
            const uint64_t bit = uint64_t(1) << i;
            if (!(needed & bit)) continue;
            if ((cached & bit) && !(stages[i].dependencies & changed)) needed &= ~bit;
            else needed |= stages[i].parents;
        }
        return needed;
    }

    // Cache only constant fills and known unary chains rooted at an external
    // input. Never infer that a matrix result, score or user mask is constant.
    std::vector<Prepared> preparations(uint64_t mask) const {
        if (!mask) return {};
        need(stages.size() == 64 || !(mask >> stages.size()));
        std::vector<Prepared> saved(shapes.size());
        auto canonical = [&](uint32_t id) { return saved[id].output ? saved[id].output : id; };
        for (uint32_t stage = 0; stage < stages.size(); ++stage) {
            if (!(mask & (uint64_t(1) << stage))) continue;
            for (uint32_t i = stages[stage].first; i < stages[stage].end; ++i) {
                const auto &cmd = code[i];
                const uint32_t dst = inputs + i;
                uint64_t deps = 0;
                if (cmd.op == Op::transpose || cmd.op == Op::expand || cmd.op == Op::scale) {
                    if (cmd.a < inputs) deps = uint64_t(1) << cmd.a;
                    else if (cmd.op == Op::expand && saved[cmd.a].output &&
                             code[cmd.a-inputs].op == Op::transpose)
                        deps = saved[cmd.a].dependencies;
                    else continue;
                } else if (cmd.op != Op::fill) continue;
                saved[dst] = {deps, dst};
                // Repeated projections can share a single transpose, broadcast
                // or scaled bias. Match the actual source, not just its shape.
                for (uint32_t j = inputs; j < dst; ++j) {
                    if (saved[j].output != j) continue;
                    const auto &earlier = code[j-inputs];
                    if (cmd.op == earlier.op && cmd.scale == earlier.scale &&
                        canonical(cmd.a) == canonical(earlier.a) && shapes[j] == shapes[dst]) {
                        saved[dst].output = j;
                        break;
                    }
                }
            }
        }
        return saved;
    }

    // Inputs have persistent storage. An intermediate's slot becomes available
    // only after the last command reading it on the same ordered device queue.
    void allocate_slots(uint64_t mask = 0, uint64_t prepare = 0) {
        need(mask < (uint64_t(1) << (stages.size()-1)));
        auto saved = preparations(prepare);
        std::vector<bool> pinned(shapes.size());
        for (uint32_t i = inputs; i < saved.size(); ++i)
            if (saved[i].output == i) pinned[i] = true;
        for (uint32_t i = 0; i < stages.size(); ++i)
            if (mask & (uint64_t(1) << i)) pinned[inputs + stages[i].end - 1] = true;
        // Build a fresh layout. A rejected request must not disturb a plan
        // that the caller can still execute without additional storage.
        std::vector<uint32_t> slots;
        std::vector<size_t> capacities;
        uint64_t reserved = 0;
        std::vector<uint32_t> end(shapes.size());
        for (uint32_t i = 0; i < code.size(); ++i) {
            const auto &inst = code[i];
            if (inst.op != Op::fill) end[inst.a] = inputs + i;
            if (inst.op == Op::mm || inst.op == Op::bmm || inst.op == Op::add || inst.op == Op::mul ||
                inst.op == Op::less || inst.op == Op::select)
                end[inst.b] = inputs + i;
            if (inst.op == Op::select) end[inst.c] = inputs + i;
        }
        end.back() = shapes.size();
        std::vector<uint32_t> busy;
        for (uint32_t i = 0; i < shapes.size(); ++i) {
            need(valid(shapes[i]) && end[i] > i); // Unused input or unreachable result.
            if (prepare && saved[i].output && saved[i].output != i) {
                slots.push_back(slots[saved[i].output]);
                continue;
            }
            size_t bytes = (shapes[i].bytes() + 255) & ~size_t(255);
            uint32_t selected = capacities.size();
            // A retained value needs a dedicated slot, even if a scratch
            // buffer from an earlier instruction is currently free. That
            // instruction could overwrite the saved value on a later run.
            for (uint32_t j = inputs; !pinned[i] && j < busy.size(); ++j) {
                if (busy[j] >= i) continue;
                if (selected == capacities.size() ||
                    (capacities[j] >= bytes && (capacities[selected] < bytes ||
                                                capacities[j] < capacities[selected])) ||
                    (capacities[selected] < bytes && capacities[j] > capacities[selected]))
                    selected = j;
            }
            if (selected == capacities.size()) {
                capacities.push_back(bytes);
                busy.push_back(pinned[i] ? uint32_t(shapes.size()) : end[i]);
            } else {
                capacities[selected] = std::max(capacities[selected], bytes);
                busy[selected] = end[i];
            }
            slots.push_back(selected);
        }
        for (auto bytes : capacities) reserved += bytes;
        need(reserved <= max_reserved);
        this->slots.swap(slots);
        this->capacities.swap(capacities);
        this->reserved = reserved;
        cached = mask;
        prepared.swap(saved);
        preprocessing = prepare;
    }
};
}

struct Kl1VkPlan {
    uint32_t pd;
    pid_t owner = getpid();
    Program program;
    std::unique_ptr<Executor> executor;
    bool ready = false, failed = false;

    Kl1VkPlan(uint32_t device, uint32_t inputs, uint32_t steps, const Kl1VkStep *nodes,
              const uint32_t *b_groups)
        : pd(device), program(inputs, steps, nodes, b_groups) {}

    int execute(uint32_t count, const VkMappedMemoryRange *r, void *const *p,
                const Kl1VkRows *rows, Kl1VkStats *stats) {
        const auto &g = program;
        const uint32_t out = g.inputs;
        if (count != out + 1 || !r || !p ||
            !mapped_range(r[out], p[out], g.shapes.back().bytes())) return KL1_VK_INVALID;
        if (failed) return device_error("discard the failed Vulkan plan");
        // Validate the entire request before touching a retained HBM input.
        // The source is tightly packed, the destination keeps its full pitch.
        struct Upload {
            size_t offset, stride, bytes;
            uint32_t copies;
        } transfers[64];
        for (uint32_t i = 0; i < out; ++i) {
            const auto shape = g.shapes[i];
            const auto span = rows ? rows[i] : Kl1VkRows{};
            if (span.first_row > shape.rows || span.row_count > shape.rows - span.first_row)
                return KL1_VK_INVALID;
            if (!span.row_count) {
                if (span.first_row) return KL1_VK_INVALID;
                if (ready && !p[i] && reuse(r[i])) continue;
            }
            auto &t = transfers[i];
            if (span.row_count && span.row_count != shape.rows) {
                if (!ready) return KL1_VK_INVALID;
                const size_t pitch = size_t(shape.cols) * sizeof(float);
                t = {pitch*span.first_row, pitch*shape.rows, pitch*span.row_count, shape.batch};
            } else t = {0, 0, shape.bytes(), 1};
            const size_t used = t.bytes * t.copies;
            if (!mapped_range(r[i], p[i], used) ||
                overlap(r[i], p[i], used, r[out], p[out], g.shapes.back().bytes()))
                return KL1_VK_INVALID;
        }
        if (!guarded()) return KL1_VK_NOT_GUARDED;
        Kl1VkStats report{};
        try {
            if (!executor) executor = make_executor(pd, g.capacities);
            report.reserved_bytes = g.reserved;
            uint64_t changed = 0;
            for (uint32_t i = 0; i < out; ++i) {
                if (!p[i]) {
                    ++report.reused_inputs;
                    continue;
                }
                const auto &t = transfers[i];
                auto src = static_cast<const char *>(p[i]);
                for (uint32_t j = 0; j < t.copies; ++j)
                    executor->upload(i, t.offset + j*t.stride, src + j*t.bytes, t.bytes);
                changed |= uint64_t(1) << i;
                report.uploaded_bytes += t.bytes * t.copies;
                report.uploads += t.copies;
            }
            const uint64_t run = ready && g.cached ? g.schedule(changed) : ~uint64_t(0);
            for (uint32_t step = 0; step < g.stages.size(); ++step) {
                if (!(run & (uint64_t(1) << step))) continue;
                const auto &stage = g.stages[step];
                for (uint32_t i = stage.first; i < stage.end; ++i) {
                    const auto &inst = g.code[i];
                    const uint32_t dst = g.inputs + i;
                    if (g.preprocessing) {
                        // The first run visits all stages. On a changed input
                        // every dependent stage is dirty, including the first
                        // producer of a preparation shared by several stages.
                        const auto &saved = g.prepared[dst];
                        if (saved.output && (saved.output != dst ||
                            (ready && !(changed & saved.dependencies)))) continue;
                    }
                    Kernel k{inst.op, g.shapes[inst.a], g.shapes[inst.b], g.shapes[dst],
                             inst.transpose_b, inst.scale};
                    // Fold consecutive heads into rows for just this matrix
                    // call. The validated contiguous A and Y have the same
                    // element counts before and after the view change. Keep
                    // the logical head count for masks, post-ops and caches.
                    if (k.op == Op::bmm && k.result.batch != k.b.batch) {
                        const auto group = k.result.batch / k.b.batch;
                        k.a.batch = k.result.batch = k.b.batch;
                        k.a.rows *= group;
                        k.result.rows *= group;
                    }
                    executor->run(k, g.slots[inst.a], g.slots[inst.b], g.slots[inst.c], g.slots[dst]);
                    ++report.kernels;
                    if (inst.op == Op::mm || inst.op == Op::bmm) ++report.matrix_calls;
                }
            }
            report.downloaded_bytes = g.shapes.back().bytes();
            executor->download(p[out], g.slots.back(), report.downloaded_bytes);
            ready = true;
            if (stats) *stats = report;
            return KL1_VK_SUCCESS;
        } catch (const std::exception &err) {
            // After a partial upload the previous HBM snapshots may no longer
            // be valid. Never allow this plan to run again.
            failed = true;
            return device_error(err.what());
        } catch (...) {
            failed = true;
            return device_error("Vulkan plan execution failed");
        }
    }
};

extern "C" const char *kl1_vk_last_error() { return diagnostic; }

extern "C" int kl1_vk_plan_create(uint32_t device, uint32_t inputs, uint32_t steps,
                                   const Kl1VkStep *nodes, Kl1VkPlan **out) {
    return kl1_vk_plan_create_grouped(device, inputs, steps, nodes, nullptr, out);
}

extern "C" int kl1_vk_plan_create_grouped(uint32_t device, uint32_t inputs, uint32_t steps,
                                           const Kl1VkStep *nodes, const uint32_t *b_groups,
                                           Kl1VkPlan **out) {
    if (!out) return KL1_VK_INVALID;
    *out = nullptr;
    if (device > 1) return KL1_VK_INVALID;
    try {
        *out = new Kl1VkPlan(device, inputs, steps, nodes, b_groups);
        return KL1_VK_SUCCESS;
    } catch (Invalid &) {
        return KL1_VK_INVALID;
    } catch (const std::exception &err) {
        return device_error(err.what());
    } catch (...) {
        return device_error("Vulkan plan allocation failed");
    }
}

static int configure_cache(Kl1VkPlan *plan, uint64_t mask, bool prepare) {
    if (!plan || plan->owner != getpid()) return KL1_VK_INVALID;
    std::lock_guard<std::mutex> lock(runtime);
    if (plan->executor || plan->failed) return KL1_VK_INVALID;
    try {
        auto &g = plan->program;
        g.allocate_slots(prepare ? g.cached : mask, prepare ? mask : g.preprocessing);
        return KL1_VK_SUCCESS;
    } catch (Invalid &) {
        return KL1_VK_INVALID;
    } catch (const std::exception &err) {
        return device_error(err.what());
    } catch (...) {
        return device_error("Vulkan plan cache configuration failed");
    }
}

extern "C" int kl1_vk_plan_cache_steps(Kl1VkPlan *plan, uint64_t mask) {
    return configure_cache(plan, mask, false);
}

extern "C" int kl1_vk_plan_cache_preprocessing(Kl1VkPlan *plan, uint64_t mask) {
    return configure_cache(plan, mask, true);
}

extern "C" int kl1_vk_plan_run(Kl1VkPlan *plan, uint32_t count, const VkMappedMemoryRange *r,
                                void *const *p, Kl1VkStats *stats) {
    return kl1_vk_plan_run_rows(plan, count, r, p, nullptr, stats);
}

extern "C" int kl1_vk_plan_run_rows(Kl1VkPlan *plan, uint32_t count, const VkMappedMemoryRange *r,
                                     void *const *p, const Kl1VkRows *rows, Kl1VkStats *stats) {
    if (!plan || plan->owner != getpid()) return KL1_VK_INVALID;
    std::lock_guard<std::mutex> lock(runtime);
    return plan->execute(count, r, p, rows, stats);
}

extern "C" void kl1_vk_plan_destroy(Kl1VkPlan *plan) {
    if (!plan || plan->owner != getpid()) return;
    std::lock_guard<std::mutex> lock(runtime);
    delete plan;
}

extern "C" int kl1_vk_gemm(uint32_t device, const Kl1VkGemm *op, const VkMappedMemoryRange r[4],
                            void *const p[4], Kl1VkStats *stats) {
    if (!op || !r || !p) return KL1_VK_INVALID;
    Kl1VkStep step{*op, 0, 1, 2};
    Kl1VkPlan *plan = nullptr;
    const uint32_t inputs = op->beta == 0.f ? 2 : 3;
    int status = kl1_vk_plan_create(device, inputs, 1, &step, &plan);
    if (status != KL1_VK_SUCCESS) return status;
    if (inputs == 2) {
        const VkMappedMemoryRange compact[] = {r[0], r[1], r[3]};
        void *mapped[] = {p[0], p[1], p[3]};
        status = kl1_vk_plan_run(plan, 3, compact, mapped, stats);
    } else status = kl1_vk_plan_run(plan, 4, r, p, stats);
    kl1_vk_plan_destroy(plan);
    return status;
}

extern "C" int kl1_vk_dispatch_gemm(const uint32_t *spirv, size_t bytes,
                                    uint32_t gx, uint32_t gy, uint32_t gz,
                                    const Kl1VkGemm *op, const VkMappedMemoryRange r[4],
                                    void *const p[4], Kl1VkStats *stats) {
    if (!spirv || bytes != kl1_gemm_len || std::memcmp(spirv, kl1_gemm, bytes))
        return KL1_VK_UNSUPPORTED_SHADER;
    if (!op || (op->flags & ~15u) || op->activation > KL1_VK_GELU ||
        !workgroups(op->m, op->n, op->batch, gx, gy, gz))
        return KL1_VK_INVALID;
    return kl1_vk_gemm(0, op, r, p, stats);
}

extern "C" int kl1_vk_dispatch(const uint32_t *spirv, size_t bytes,
                               uint32_t gx, uint32_t gy, uint32_t gz,
                               const uint32_t shape[3], const VkMappedMemoryRange ranges[3],
                               void *const mapped[3]) {
    if (!spirv || bytes != kl1_linear_len || std::memcmp(spirv, kl1_linear, bytes))
        return KL1_VK_UNSUPPORTED_SHADER;
    if (!shape || !ranges || !mapped) return KL1_VK_INVALID;
    const auto m = shape[0], n = shape[1], k = shape[2];
    const Shape dims[] = {{1,m,k}, {1,n,k}, {1,m,n}};
    if (!workgroups(m, n, 1, gx, gy, gz)) return KL1_VK_INVALID;
    for (int i = 0; i < 3; ++i) {
        if (!valid(dims[i]) || !mapped_range(ranges[i], mapped[i], dims[i].bytes()))
            return KL1_VK_INVALID;
    }
    for (int i = 0; i < 2; ++i)
        if (overlap(ranges[i], mapped[i], dims[i].bytes(), ranges[2], mapped[2], dims[2].bytes()))
            return KL1_VK_INVALID;
    if (!guarded()) return KL1_VK_NOT_GUARDED;
    std::lock_guard<std::mutex> lock(runtime);
    return k200_sgemm(m,n,k,static_cast<const float*>(mapped[0]),
                      static_cast<const float*>(mapped[1]),static_cast<float*>(mapped[2]))
                      ? device_error(k200_error()) : KL1_VK_SUCCESS;
}
