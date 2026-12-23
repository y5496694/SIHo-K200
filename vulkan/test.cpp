// Compare the same linear shader contract on Mesa Lavapipe and the KL1 bridge.
#include <vulkan/vulkan.h>
#include "kl1_vk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <array>
#include <chrono>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef KL1_VK_MOCK_TEST
#include "catalog.h"
namespace kl1vk { extern bool mock_guard, mock_error; }
#endif

namespace {
constexpr uint32_t m = 64, n = 128, k = 128;
constexpr uint32_t shape[] = {m, n, k};
constexpr uint32_t gx = (n + 7) / 8, gy = (m + 7) / 8;
constexpr VkDeviceSize lengths[] = {m*k*sizeof(float), n*k*sizeof(float), m*n*sizeof(float)};

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
void check(VkResult result, const char *name) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(name) + " VkResult=" + std::to_string(result));
}
#define VK_CALL(api, ...) check(api(__VA_ARGS__), #api)

template<class T> T info(VkStructureType type) {
    T v{};
    v.sType = type;
    return v;
}

std::vector<uint32_t> load(const char *path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = static_cast<std::streamoff>(file.tellg());
    require(size >= 20 && size <= (1 << 20) && size % 4 == 0, "invalid SPIR-V length or path");
    std::vector<uint32_t> words(size / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char *>(words.data()), size);
    require(file.good() && words.front() == 0x07230203u, "invalid SPIR-V header");
    return words;
}

struct Fixture {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    uint32_t family{};
    static constexpr uint32_t max_bindings = 6;
    uint32_t count = 0;
    VkBuffer buffers[max_bindings]{};
    VkMappedMemoryRange ranges[max_bindings]{};
    void *mapped[max_bindings]{};
    VkDescriptorSetLayout descriptor_layout{};
    VkDescriptorPool descriptor_pool{};
    VkDescriptorSet descriptor_set{};
    VkShaderModule shader{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkCommandPool pool{};

    ~Fixture() {
        if (device) {
            vkDeviceWaitIdle(device);
            vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyPipeline(device, pipeline, nullptr);
            vkDestroyPipelineLayout(device, layout, nullptr);
            vkDestroyShaderModule(device, shader, nullptr);
            vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
            for (uint32_t i = 0; i < count; ++i) {
                if (mapped[i]) vkUnmapMemory(device, ranges[i].memory);
                vkDestroyBuffer(device, buffers[i], nullptr);
                vkFreeMemory(device, ranges[i].memory, nullptr);
            }
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    void open() {
        const auto create = info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
        VK_CALL(vkCreateInstance, &create, nullptr, &instance);
        uint32_t count = 0;
        VK_CALL(vkEnumeratePhysicalDevices, instance, &count, nullptr);
        require(count != 0, "no Vulkan ICD found");
        std::vector<VkPhysicalDevice> devices(count);
        VK_CALL(vkEnumeratePhysicalDevices, instance, &count, devices.data());
        for (auto candidate : devices) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(candidate, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU &&
                (std::strstr(p.deviceName, "llvmpipe") || std::strstr(p.deviceName, "lavapipe"))) {
                physical = candidate;
                std::printf("Vulkan reference: %s\n", p.deviceName);
                break;
            }
        }
        require(physical, "Mesa Lavapipe is required for the Vulkan reference");
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
        while (family < count && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        require(family < count, "no compute queue");
        constexpr float priority = 1.0f;
        auto q = info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
        q.queueFamilyIndex = family;
        q.queueCount = 1;
        q.pQueuePriorities = &priority;
        auto d = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
        d.queueCreateInfoCount = 1;
        d.pQueueCreateInfos = &q;
        VK_CALL(vkCreateDevice, physical, &d, nullptr, &device);
        vkGetDeviceQueue(device, family, 0, &queue);
    }

    void allocate(uint32_t num = 3, const VkDeviceSize *sizes = lengths,
                  const uint32_t *numbers = nullptr) {
        require(num <= max_bindings, "binding count");
        count = num;
        VkPhysicalDeviceMemoryProperties mem{};
        vkGetPhysicalDeviceMemoryProperties(physical, &mem);
        constexpr auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkDescriptorSetLayoutBinding bindings[max_bindings]{};
        VkDescriptorBufferInfo descriptor[max_bindings]{};
        for (uint32_t i = 0; i < count; ++i) {
            auto b = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
            b.size = sizes[i];
            b.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            b.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VK_CALL(vkCreateBuffer, device, &b, nullptr, &buffers[i]);
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(device, buffers[i], &req);
            auto alloc = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
            alloc.allocationSize = req.size;
            uint32_t j = 0;
            for (; j < mem.memoryTypeCount; ++j)
                if ((req.memoryTypeBits & (1u << j)) &&
                    (mem.memoryTypes[j].propertyFlags & flags) == flags) break;
            require(j < mem.memoryTypeCount, "coherent host-visible memory unavailable");
            alloc.memoryTypeIndex = j;
            ranges[i].sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            ranges[i].size = sizes[i];
            VK_CALL(vkAllocateMemory, device, &alloc, nullptr, &ranges[i].memory);
            VK_CALL(vkBindBufferMemory, device, buffers[i], ranges[i].memory, 0);
            VK_CALL(vkMapMemory, device, ranges[i].memory, 0, sizes[i], 0, &mapped[i]);
            bindings[i] = {numbers ? numbers[i] : i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                           VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            descriptor[i] = {buffers[i], 0, sizes[i]};
        }
        if (count > 4) return; // Multi-step plans only need the mapped buffers.
        auto dl = info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        dl.bindingCount = count;
        dl.pBindings = bindings;
        VK_CALL(vkCreateDescriptorSetLayout, device, &dl, nullptr, &descriptor_layout);
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count};
        auto dp = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        dp.maxSets = 1;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &size;
        VK_CALL(vkCreateDescriptorPool, device, &dp, nullptr, &descriptor_pool);
        auto ds = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        ds.descriptorPool = descriptor_pool;
        ds.descriptorSetCount = 1;
        ds.pSetLayouts = &descriptor_layout;
        VK_CALL(vkAllocateDescriptorSets, device, &ds, &descriptor_set);
        VkWriteDescriptorSet writes[max_bindings]{};
        for (uint32_t i = 0; i < count; ++i) {
            auto &w = writes[i];
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = descriptor_set;
            w.dstBinding = bindings[i].binding;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &descriptor[i];
        }
        vkUpdateDescriptorSets(device, count, writes, 0, nullptr);
    }

    void reference(const std::vector<uint32_t> &words, const void *params = shape,
                   uint32_t param_bytes = sizeof(shape), uint32_t x = gx, uint32_t y = gy,
                   uint32_t z = 1) {
        auto sc = info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        sc.codeSize = words.size() * sizeof(uint32_t);
        sc.pCode = words.data();
        VK_CALL(vkCreateShaderModule, device, &sc, nullptr, &shader);
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, param_bytes};
        auto pl = info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &descriptor_layout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &push;
        VK_CALL(vkCreatePipelineLayout, device, &pl, nullptr, &layout);
        auto cp = info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp.stage.module = shader;
        cp.stage.pName = "main";
        cp.layout = layout;
        VK_CALL(vkCreateComputePipelines, device, VK_NULL_HANDLE, 1, &cp, nullptr, &pipeline);
        auto pc = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        pc.queueFamilyIndex = family;
        VK_CALL(vkCreateCommandPool, device, &pc, nullptr, &pool);
        auto ca = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        ca.commandPool = pool;
        ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ca.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        VK_CALL(vkAllocateCommandBuffers, device, &ca, &cmd);
        auto begin = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CALL(vkBeginCommandBuffer, cmd, &begin);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &descriptor_set, 0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, param_bytes, params);
        vkCmdDispatch(cmd, x, y, z);
        auto barrier = info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        VK_CALL(vkEndCommandBuffer, cmd);
        auto submit = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        VK_CALL(vkQueueSubmit, queue, 1, &submit, VK_NULL_HANDLE);
        VK_CALL(vkQueueWaitIdle, queue);
    }
};

double relative_error(const float *actual, const float *expected, size_t count=m*n) {
    double err = 0, ref = 0;
    for (size_t i = 0; i < count; ++i) {
        const double delta = double(actual[i]) - expected[i];
        err += delta * delta;
        ref += double(expected[i]) * expected[i];
    }
    require(ref > 0 && std::isfinite(ref) && std::isfinite(err), "nonfinite or missing output");
    return std::sqrt(err / ref);
}

void test(const std::vector<uint32_t> &words) {
    Fixture vk;
    vk.open();
    vk.allocate();
    auto x = static_cast<float *>(vk.mapped[0]);
    auto w = static_cast<float *>(vk.mapped[1]);
    auto y = static_cast<float *>(vk.mapped[2]);
    std::mt19937 rng(200);
    auto sample = [&] { return (int(rng() % 2049) - 1024) / 1024.0f; };
    std::generate_n(x, m*k, sample);
    std::generate_n(w, n*k, sample);
    std::fill_n(y, m*n, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> cpu(m*n);
    for (uint32_t i = 0; i < m; ++i)
        for (uint32_t j = 0; j < n; ++j) {
            double total = 0;
            for (uint32_t t = 0; t < k; ++t) total += double(x[i*k+t]) * w[j*k+t];
            cpu[i*n+j] = float(total);
        }
    vk.reference(words);
    std::vector<float> reference(y, y + m*n);
    const double cpu_err = relative_error(y, cpu.data());
    std::printf("m=%u n=%u k=%u Vulkan/CPU relative_L2=%.9g\n", m, n, k, cpu_err);
    require(cpu_err < 1e-5, "reference Vulkan computation disagrees with CPU");
    std::fill_n(y, m*n, std::numeric_limits<float>::quiet_NaN());

    auto dispatch = [&](const std::vector<uint32_t> &spv) {
        return kl1_vk_dispatch(spv.data(), spv.size() * sizeof(uint32_t), gx, gy, 1,
                               shape, vk.ranges, vk.mapped);
    };
    auto altered = words;
    altered[2] ^= 1; // Keep valid instructions, change SPIR-V generator metadata.
    require(dispatch(altered) == 1, "modified shader not rejected");
    vk.ranges[2].size -= sizeof(float);
    require(dispatch(words) < 0, "truncated output range not rejected");
    vk.ranges[2].size += sizeof(float);
    require(std::all_of(y, y + m*n, [](float f) { return std::isnan(f); }),
            "rejected dispatch wrote to output");
    std::puts("modified shader and truncated range rejected");
    require(dispatch(words) == 0, "KL1 dispatch failed");
    const double err = relative_error(y, reference.data());
    std::printf("KL1/Vulkan relative_L2=%.9g\n", err);
    require(err <= 2e-4, "KL1 result outside tolerance");
}
#include "test_cases.inc"
#include "test_portable.inc"
#include "test_import.inc"
#include "test_cache.inc"
#include "test_gqa.inc"
#include "test_prepared.inc"
#include "test_rows.inc"
} // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 2 || argc == 3, "usage: test_vk --bench | --stress | --import | --portable | --prepared | --rows | --cache | --gqa | path/to/linear.spv [path/to/gemm.spv]");
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef KL1_VK_MOCK_TEST
        std::puts("Vulkan offline test with CPU mock device");
#endif
        if (argc == 2 && !std::strcmp(argv[1],"--bench")) {
            benchmark();
            return 0;
        }
        if (argc == 2 && !std::strcmp(argv[1],"--stress")) {
            stress_attention();
            return 0;
        }
        if (argc == 2 && !std::strcmp(argv[1],"--import")) {
            import_test();
            return 0;
        }
        if (argc == 2 && !std::strcmp(argv[1],"--portable")) {
            import_pair(false,true);
#ifdef KL1_VK_MOCK_TEST
            catalog_validation::mutations();
#endif
            return 0;
        }
        if (argc == 2 && !std::strcmp(argv[1],"--rows")) {
            row_updates::test_plans(true);
            return 0;
        }
        if (argc == 2 && !std::strcmp(argv[1],"--prepared")) {
            prepared_plan::check_plans(true);
            return 0;
        }
        if (argc == 2 && !std::strcmp(argv[1],"--cache")) {
            cached_plan::check_plans(true);
            return 0;
        }
        if (argc == 2 && !std::strcmp(argv[1],"--gqa")) {
            grouped_attention::test_plans(true);
            return 0;
        }
        test(load(argv[1]));
        if (argc == 3) {
            auto code = load(argv[2]);
            reject_invalid(code);
            for (const auto &p : cases) test_gemm(code, p);
            plan_roundtrip(false);
            plan_roundtrip(true);
#ifdef KL1_VK_MOCK_TEST
            mock_sweep();
            stress_attention();
            import_test();
            import_pair(false,true);
            cached_plan::check_plans(false);
            prepared_plan::check_plans(false);
            row_updates::test_plans(false);
            grouped_attention::test_plans(false);
#endif
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        if (*kl1_vk_last_error()) std::fprintf(stderr, "KL1 detail: %s\n", kl1_vk_last_error());
        return 1;
    }
}
