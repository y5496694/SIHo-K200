#pragma once
#include <vulkan/vulkan.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum {
    KL1_VK_SUCCESS = 0,
    KL1_VK_UNSUPPORTED_SHADER = 1,
    KL1_VK_INVALID = -1,
    KL1_VK_NOT_GUARDED = -2,
    KL1_VK_DEVICE_ERROR = -3
};

// Thread-local diagnostic for the most recent KL1_VK_DEVICE_ERROR.
const char *kl1_vk_last_error(void);

// Blocking, host-coherent buffer bridge. Synchronize queues before calling.
// Input X[M,K], weight W[N,K], output Y[M,N]. Preserves the original ABI.
int kl1_vk_dispatch(const uint32_t *spirv, size_t bytes,
                    uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                    const uint32_t shape[3], const VkMappedMemoryRange ranges[3],
                    void *const mapped[3]);

enum {
    KL1_VK_TRANSPOSE_A = 1u,
    KL1_VK_TRANSPOSE_B = 2u,
    KL1_VK_SHARE_A = 4u,  // A has a single batch
    KL1_VK_SHARE_B = 8u,  // B has a single batch
    KL1_VK_GATE_C = 16u   // Multiply by beta*C after activation instead of adding before
};
enum {
    KL1_VK_IDENTITY = 0,
    KL1_VK_RELU = 1,
    KL1_VK_SILU = 2,
    KL1_VK_SIGMOID = 3,
    KL1_VK_GELU = 4,
    KL1_VK_SOFTMAX = 5   // Last axis, explicit operator/plan or scores.comp. C may mask with -inf at beta=1.
};

// Dense FP32 row-major arrays. Y = activation(alpha * op(A) @ op(B) + beta * C).
// Logical A [batch,m,k], B [batch,k,n], output Y [batch,m,n].
// Each C dimension is 1 or its corresponding output dimension.
// If beta is zero, set all C dimensions to zero and C is ignored.
// With KL1_VK_GATE_C, beta must be nonzero, softmax is unavailable, and the
// result is activation(alpha * op(A) @ op(B)) * (beta * C). Use kl1_vk_gemm,
// explicit plans or a shader plan imported from the KL1_GATED variant.
typedef struct Kl1VkGemm {
    uint32_t m, n, k, batch, flags, activation;
    float alpha, beta;
    uint32_t c_batch, c_rows, c_cols;
} Kl1VkGemm;

// 48-byte push constants for scores.comp and gemm.comp with KL1_GROUPED.
// A consecutive group of b_group batches of A shares one batch of B.
typedef struct Kl1VkGroupedGemm {
    Kl1VkGemm op;
    uint32_t b_group;
} Kl1VkGroupedGemm;

typedef struct Kl1VkStats {
    uint64_t uploaded_bytes, downloaded_bytes, reserved_bytes;
    uint32_t uploads, reused_inputs, kernels, matrix_calls;
} Kl1VkStats;

// For both single-operation functions bindings are {A,B,C,Y}.
// C is optional when beta is zero. Stats may be NULL.
int kl1_vk_dispatch_gemm(const uint32_t *spirv, size_t bytes,
                         uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                         const Kl1VkGemm *op, const VkMappedMemoryRange ranges[4],
                         void *const mapped[4], Kl1VkStats *stats);
int kl1_vk_gemm(uint32_t device, const Kl1VkGemm *op,
                const VkMappedMemoryRange ranges[4], void *const mapped[4],
                Kl1VkStats *stats);

// A plan runs on one physical PD. Step i writes value input_count+i.
// Steps may read any earlier value of the appropriate shape by index.
// The last step is the only downloaded result. Indices are zero-based.
typedef struct Kl1VkStep {
    Kl1VkGemm op;
    uint32_t a, b, c;
} Kl1VkStep;
typedef struct Kl1VkPlan Kl1VkPlan;

// Validates metadata only. HBM is allocated at the first valid run.
int kl1_vk_plan_create(uint32_t device, uint32_t input_count, uint32_t step_count,
                       const Kl1VkStep *steps, Kl1VkPlan **plan);

// Optional b_groups[step_count] (NULL means all ones). At step i, B has
// batch / b_groups[i] matrices and Y[z] uses B[z / b_groups[i]]. Each
// factor must be a positive divisor of batch. Factors > 1 are incompatible
// with SHARE_A or SHARE_B. A, C and Y keep their ordinary dimensions.
int kl1_vk_plan_create_grouped(uint32_t device, uint32_t input_count, uint32_t step_count,
                               const Kl1VkStep *steps, const uint32_t *b_groups,
                               Kl1VkPlan **plan);

// Explicit import of vetted SPIR-V dispatches. A binding connects one
// (set,binding) in that module to the input or step result with index value.
typedef struct Kl1VkBinding {
    uint32_t descriptor_set, binding, value;
} Kl1VkBinding;
typedef struct Kl1VkShaderStep {
    const uint32_t *spirv;
    size_t bytes;
    uint32_t groups_x, groups_y, groups_z;
    const void *push_constants;
    size_t push_bytes;
    uint32_t binding_count;
    Kl1VkBinding bindings[4];
} Kl1VkShaderStep;

// Modules and metadata need only live for this call. List all three linear
// or four GEMM bindings, in any order. GEMM's unused C requires UINT32_MAX
// when beta is zero. The output value of step i must be input_count+i.
// Returns KL1_VK_UNSUPPORTED_SHADER if any module is outside the catalog.
int kl1_vk_plan_create_spirv(uint32_t device, uint32_t input_count, uint32_t step_count,
                             const Kl1VkShaderStep *steps, Kl1VkPlan **plan);
// Optional, before the first run of an explicit or imported plan. Bit i
// reserves a persistent HBM result for step i. The final step always runs.
// Reuse is automatic only when every transitive input is explicitly reused
// with a NULL mapping and zero range. Zero disables this feature (default).
// Rejected masks or requests exceeding the HBM budget leave the plan intact.
int kl1_vk_plan_cache_steps(Kl1VkPlan *plan, uint64_t step_mask);

// Optional, before the first run. Retain external A transpose/expansion,
// external beta*C scaling and softmax mask constants for the selected steps.
// Identical preparations share storage. A non-NULL upload refreshes every
// preparation using that input. Supports the final step, independently of
// kl1_vk_plan_cache_steps. Zero disables preprocessing retention (default).
int kl1_vk_plan_cache_preprocessing(Kl1VkPlan *plan, uint64_t step_mask);

// Supply input_count + 1 mappings, in input order followed by the output.
// After a successful run, a NULL input pointer with an all-zero range reuses
// its HBM snapshot. Supplying the pointer again always uploads the new value.
int kl1_vk_plan_run(Kl1VkPlan *plan, uint32_t binding_count,
                    const VkMappedMemoryRange *ranges, void *const *mapped,
                    Kl1VkStats *stats);

// One contiguous row interval in every stored batch, before any transpose
// or head grouping. A nonempty update supplies packed [batch,row_count,cols]
// FP32 data. {0,0} keeps the standard full upload / NULL reuse semantics.
typedef struct Kl1VkRows {
    uint32_t first_row, row_count;
} Kl1VkRows;

// rows is NULL or has input_count entries (one fewer than binding_count).
// A partial write requires a previous successful run. The output is always
// complete. Stats.uploads counts actual transfers, one per stored batch
// for a partial input, one per full input. Works for imported plans too.
int kl1_vk_plan_run_rows(Kl1VkPlan *plan, uint32_t binding_count,
                         const VkMappedMemoryRange *ranges, void *const *mapped,
                         const Kl1VkRows *rows, Kl1VkStats *stats);
void kl1_vk_plan_destroy(Kl1VkPlan *plan);

#ifdef __cplusplus
}
#endif
