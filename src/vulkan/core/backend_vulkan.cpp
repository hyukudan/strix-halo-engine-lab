#include "runtime.hpp"
#include "strix_vulkan_rms_shader.hpp"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <bit>
#include <cstdio>
#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <limits>
#include <utility>

namespace strix::vulkan {
namespace {

using core::gpu_port::Capabilities;
using core::gpu_port::DeviceObservation;
using core::gpu_port::RmsNormParameters;
using core::gpu_port::refuse;

void require(VkResult status, std::string_view action) {
    if (status != VK_SUCCESS)
        throw std::runtime_error("Vulkan: " + std::string(action) + " (VkResult " +
                                 std::to_string(static_cast<int>(status)) + ")");
}

template<class T>
T vk_struct(VkStructureType kind) {
    T result{};
    result.sType = kind;
    return result;
}

template<class T, class Enumerate>
std::vector<T> enumerate(Enumerate query) {
    for (;;) {
        std::uint32_t count = 0;
        require(query(&count, nullptr), "count enumeration");
        if (!count) return {};
        std::vector<T> items(count);
        const auto status = query(&count, items.data());
        if (status == VK_INCOMPLETE) continue;
        require(status, "read enumeration");
        items.resize(count);
        return items;
    }
}

struct Loader {
#if defined(_WIN32)
    HMODULE handle = nullptr;
    explicit Loader(const std::filesystem::path& path) {
        handle = path.empty() ? LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32) :
                 LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    auto entry() const { return GetProcAddress(handle, "vkGetInstanceProcAddr"); }
    ~Loader() { if (handle) (void)FreeLibrary(handle); }
#else
    void* handle = nullptr;
    explicit Loader(const std::filesystem::path& path)
        : handle(dlopen(path.empty() ? "libvulkan.so.1" : path.c_str(), RTLD_NOW | RTLD_LOCAL)) {}
    auto entry() const { return dlsym(handle, "vkGetInstanceProcAddr"); }
    ~Loader() { if (handle) (void)dlclose(handle); }
#endif
    Loader(const Loader&) = delete;
    Loader& operator=(const Loader&) = delete;
};

VKAPI_ATTR VkBool32 VKAPI_CALL validation_error(VkDebugUtilsMessageSeverityFlagBitsEXT,
                                                VkDebugUtilsMessageTypeFlagsEXT,
                                                const VkDebugUtilsMessengerCallbackDataEXT* data, void* counter) {
    static_cast<std::atomic_uint*>(counter)->fetch_add(1, std::memory_order_relaxed);
    std::fprintf(stderr, "Vulkan validation error: %s\n", data->pMessage);
    return VK_FALSE;
}

struct Instance {
    explicit Instance(const Options& options) : loader(options.loader), errors(options.validation_errors) {}
    Loader loader;
    std::shared_ptr<std::atomic_uint> errors;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    PFN_vkDestroyDebugUtilsMessengerEXT destroy_messenger = nullptr;
    VkInstance handle = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr get = nullptr;
    PFN_vkDestroyInstance vkDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2 = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkCreateDevice vkCreateDevice = nullptr;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;

    template<class Proc>
    void load(Proc& function, const char* name) {
        function = std::bit_cast<Proc>(get(handle, name));
        if (!function) refuse("Vulkan", name + std::string(" unavailable"));
    }
    ~Instance() {
        if (messenger) destroy_messenger(handle, messenger, nullptr);
        if (handle && vkDestroyInstance) vkDestroyInstance(handle, nullptr);
    }
};

#define STRIX_VK_DEVICE_PROCS(X) \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkCreateBuffer) X(vkDestroyBuffer) \
    X(vkGetBufferMemoryRequirements2) X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) \
    X(vkFlushMappedMemoryRanges) X(vkInvalidateMappedMemoryRanges) X(vkCmdCopyBuffer) \
    X(vkMapMemory) X(vkUnmapMemory) X(vkCreateShaderModule) X(vkDestroyShaderModule) \
    X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) X(vkCreatePipelineLayout) \
    X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) X(vkDestroyPipeline) \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) \
    X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkCmdPipelineBarrier) X(vkCmdBindPipeline) \
    X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCmdDispatch) X(vkQueueSubmit) \
    X(vkCreateFence) X(vkDestroyFence) X(vkWaitForFences) X(vkResetFences) X(vkResetCommandPool)

struct Device {
    std::shared_ptr<Instance> instance;
    VkDevice handle = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::uint32_t queue_family = 0;
    VkPhysicalDeviceMemoryProperties memory{};
    VkPhysicalDeviceLimits limits{};
    std::array<std::uint64_t, VK_MAX_MEMORY_HEAPS> held{};
    Statistics stats;
#define STRIX_VK_DECLARE(name) PFN_##name name = nullptr;
    STRIX_VK_DEVICE_PROCS(STRIX_VK_DECLARE)
#undef STRIX_VK_DECLARE

    VkDescriptorSetLayout bindings = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    ~Device() {
        if (pipeline) vkDestroyPipeline(handle, pipeline, nullptr);
        if (layout) vkDestroyPipelineLayout(handle, layout, nullptr);
        if (bindings) vkDestroyDescriptorSetLayout(handle, bindings, nullptr);
        if (handle && vkDestroyDevice) vkDestroyDevice(handle, nullptr);
    }
};

struct PhysicalDevice {
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory{};
    std::optional<std::uint32_t> queue_family;
};

std::optional<bool> cooperative_matrix(const Instance& instance, VkPhysicalDevice device) {
#if defined(VK_KHR_cooperative_matrix)
    const auto extensions = enumerate<VkExtensionProperties>([&](auto* count, VkExtensionProperties* items) {
        return instance.vkEnumerateDeviceExtensionProperties(device, nullptr, count, items);
    });
    for (const auto& extension : extensions) {
        if (std::strcmp(extension.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) != 0) continue;
        auto matrix = vk_struct<VkPhysicalDeviceCooperativeMatrixFeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR);
        auto features = vk_struct<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
        features.pNext = &matrix;
        instance.vkGetPhysicalDeviceFeatures2(device, &features);
        return matrix.cooperativeMatrix == VK_TRUE;
    }
    return false;
#else
    (void)instance;
    (void)device;
    return std::nullopt;
#endif
}

DeviceObservation observe(const Instance& instance, VkPhysicalDevice device, PhysicalDevice& info, const Options& options) {
    instance.vkGetPhysicalDeviceProperties(device, &info.properties);
    DeviceObservation observation{info.properties.deviceName, false, 0, {}};
    if (info.properties.apiVersion < VK_API_VERSION_1_1 ||
        (options.cpu_only && info.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU)) return observation;
    auto subgroup = vk_struct<VkPhysicalDeviceSubgroupProperties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
    auto properties = vk_struct<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
    properties.pNext = &subgroup;
    instance.vkGetPhysicalDeviceProperties2(device, &properties);
    if ((subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0)
        observation.subgroup_width = subgroup.subgroupSize;
    observation.cooperative_matrix = cooperative_matrix(instance, device);

    std::uint32_t count = 0;
    instance.vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    if (!count) return observation;
    std::vector<VkQueueFamilyProperties> families(count);
    instance.vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
    for (std::uint32_t i = 0; i < count; ++i) {
        if (families[i].queueCount && (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            info.queue_family = i;
            break;
        }
    }
    if (!info.queue_family) return observation;
    instance.vkGetPhysicalDeviceMemoryProperties(device, &info.memory);
    bool visible = false, local = false;
    for (std::uint32_t i = 0; i < info.memory.memoryTypeCount; ++i) {
        const auto flags = info.memory.memoryTypes[i].propertyFlags;
        if (flags & (VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT)) continue;
        visible |= (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        local |= (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    }
    observation.compute = visible && (options.memory != MemoryPolicy::staged || local);
    return observation;
}

void make_pipeline(Device& device) {
#if defined(STRIX_VULKAN_HAS_SPIRV)
    std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
    for (std::uint32_t i = 0; i < bindings.size(); ++i)
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    auto set_layout = vk_struct<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    set_layout.bindingCount = static_cast<std::uint32_t>(bindings.size());
    set_layout.pBindings = bindings.data();
    require(device.vkCreateDescriptorSetLayout(device.handle, &set_layout, nullptr, &device.bindings), "create bindings");

    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, static_cast<std::uint32_t>(sizeof(RmsNormParameters))};
    auto layout = vk_struct<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &device.bindings;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &push;
    require(device.vkCreatePipelineLayout(device.handle, &layout, nullptr, &device.layout), "create pipeline layout");

    auto shader_info = vk_struct<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    shader_info.codeSize = sizeof(rms_norm_spirv);
    shader_info.pCode = rms_norm_spirv;
    VkShaderModule shader = VK_NULL_HANDLE;
    require(device.vkCreateShaderModule(device.handle, &shader_info, nullptr, &shader), "create RMSNorm shader");
    auto pipeline_info = vk_struct<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
    pipeline_info.stage = vk_struct<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = shader;
    pipeline_info.stage.pName = "main";
    pipeline_info.layout = device.layout;
    const auto status = device.vkCreateComputePipelines(device.handle, VK_NULL_HANDLE, 1, &pipeline_info,
                                                        nullptr, &device.pipeline);
    device.vkDestroyShaderModule(device.handle, shader, nullptr);
    require(status, "create RMSNorm pipeline");
#else
    static_assert(sizeof(rms_norm_glsl) > 1);
    (void)device;
#endif
}

// Dedicated, zero-offset buffers keep mappings disjoint even on noncoherent
// heaps. Count each allocation against its heap, not against each type alias.
struct Pressure : std::runtime_error { using std::runtime_error::runtime_error; };

struct Allocation {
    std::shared_ptr<Device> device;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize held = 0;
    std::byte* address = nullptr;
    std::uint32_t heap = 0;
    bool coherent = false;

    explicit Allocation(std::shared_ptr<Device> owner) : device(std::move(owner)) {}
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
    ~Allocation() {
        auto& d = *device;
        if (address) {
            d.vkUnmapMemory(d.handle, memory);
            d.stats.mapped_bytes -= held;
        }
        if (buffer) d.vkDestroyBuffer(d.handle, buffer, nullptr);
        if (memory) {
            d.vkFreeMemory(d.handle, memory, nullptr);
            d.held[heap] -= held;
            d.stats.held_bytes -= held;
            ++d.stats.frees;
        }
    }

    void create(std::size_t bytes, detail::Role role) {
        auto& d = *device;
        if (d.stats.allocations - d.stats.frees >= d.limits.maxMemoryAllocationCount)
            throw Pressure("Vulkan: memory allocation count exceeded");
        auto info = vk_struct<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        info.size = bytes;
        info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (role != detail::Role::staging) info.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        require(d.vkCreateBuffer(d.handle, &info, nullptr, &buffer), "create buffer");
        auto query = vk_struct<VkBufferMemoryRequirementsInfo2>(VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2);
        query.buffer = buffer;
        auto dedicated = vk_struct<VkMemoryDedicatedRequirements>(VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS);
        auto requirements = vk_struct<VkMemoryRequirements2>(VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2);
        requirements.pNext = &dedicated;
        d.vkGetBufferMemoryRequirements2(d.handle, &query, &requirements);
        const auto& req = requirements.memoryRequirements;
        std::array<detail::MemoryType, VK_MAX_MEMORY_TYPES> types{};
        for (std::uint32_t i = 0; i < d.memory.memoryTypeCount; ++i) {
            const auto& t = d.memory.memoryTypes[i];
            const auto flags = t.propertyFlags;
            if (flags & (VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT)) continue;
            types[i] = {d.memory.memoryHeaps[t.heapIndex].size - d.held[t.heapIndex],
                        (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
                        (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0,
                        (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0,
                        (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0};
        }
        auto binding = vk_struct<VkMemoryDedicatedAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO);
        binding.buffer = buffer;
        auto allocation = vk_struct<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        if (dedicated.requiresDedicatedAllocation || dedicated.prefersDedicatedAllocation) allocation.pNext = &binding;
        allocation.allocationSize = req.size;
        const auto type = detail::try_memory(types, req.memoryTypeBits, req.size, role, [&](std::uint32_t index) {
            allocation.memoryTypeIndex = index;
            VkDeviceMemory acquired = VK_NULL_HANDLE;
            const auto status = d.vkAllocateMemory(d.handle, &allocation, nullptr, &acquired);
            if (status == VK_ERROR_OUT_OF_DEVICE_MEMORY) return false;
            if (status == VK_ERROR_TOO_MANY_OBJECTS) throw Pressure("Vulkan: allocation count refused");
            require(status, "allocate buffer memory");
            memory = acquired;
            return true;
        });
        if (!type) throw Pressure("Vulkan: no compatible buffer memory type or insufficient heap space");
        heap = d.memory.memoryTypes[*type].heapIndex;
        held = req.size;
        ++d.stats.allocations;
        d.stats.held_bytes += held;
        d.stats.peak_bytes = std::max(d.stats.peak_bytes, d.stats.held_bytes);
        d.held[heap] += held;
        require(d.vkBindBufferMemory(d.handle, buffer, memory, 0), "bind buffer memory");
        if (role != detail::Role::staging) {
            d.stats.storage_types |= 1U << *type;
            d.stats.storage_heaps |= 1U << heap;
        }
        if (role == detail::Role::local || !types[*type].visible) return;
        void* pointer = nullptr;
        const auto status = d.vkMapMemory(d.handle, memory, 0, VK_WHOLE_SIZE, 0, &pointer);
        if (status == VK_ERROR_MEMORY_MAP_FAILED && role == detail::Role::automatic && types[*type].local)
            return;  // leave storage resident and use the explicit staging path
        require(status, "map buffer memory");
        address = static_cast<std::byte*>(pointer);
        coherent = types[*type].coherent;
        d.stats.mapped_bytes += held;
        d.stats.mapped_types |= 1U << *type;
        d.stats.mapped_heaps |= 1U << heap;
        ++d.stats.maps;
    }

    void synchronize(bool upload) const {
        if (coherent) return;
        auto& d = *device;
        auto range = vk_struct<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
        range.memory = memory;
        range.size = VK_WHOLE_SIZE;  // entire mapping, including its non-atom-sized tail
        if (upload) {
            require(d.vkFlushMappedMemoryRanges(d.handle, 1, &range), "flush host writes");
            ++d.stats.flushes;
        } else {
            require(d.vkInvalidateMappedMemoryRanges(d.handle, 1, &range), "invalidate host reads");
            ++d.stats.invalidations;
        }
    }
};

struct Block {
    std::size_t capacity;
    bool host;
    Allocation storage;
    std::optional<Allocation> staging;

    Block(const std::shared_ptr<Device>& device, std::size_t bytes, bool visible, MemoryPolicy policy)
        : capacity(bytes), host(visible), storage(device) {
        const auto role = !host || policy == MemoryPolicy::staged ? detail::Role::local :
                          policy == MemoryPolicy::mapped ? detail::Role::mapped : detail::Role::automatic;
        storage.create(bytes, role);
        if (host && !storage.address) staging.emplace(device).create(bytes, detail::Role::staging);
    }
    const Allocation& transfer() const { return staging ? *staging : storage; }
    std::byte* mapped() const { return transfer().address; }
};

using Binding = detail::Binding<Block>;

struct CommandSlot {
    std::shared_ptr<Device> device;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkDescriptorPool descriptors = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets;
    std::vector<std::shared_ptr<Block>> retained;

    explicit CommandSlot(std::shared_ptr<Device> owner) : device(std::move(owner)) {}
    ~CommandSlot() {
        auto& d = *device;
        if (fence) d.vkDestroyFence(d.handle, fence, nullptr);
        if (pool) d.vkDestroyCommandPool(d.handle, pool, nullptr);
        if (descriptors) d.vkDestroyDescriptorPool(d.handle, descriptors, nullptr);
    }

    void prepare(std::size_t count) {
        auto& d = *device;
        if (!pool) {
            auto info = vk_struct<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
            info.queueFamilyIndex = d.queue_family;
            require(d.vkCreateCommandPool(d.handle, &info, nullptr, &pool), "create command pool");
            ++d.stats.command_pools;
            auto alloc = vk_struct<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
            alloc.commandPool = pool;
            alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            alloc.commandBufferCount = 1;
            require(d.vkAllocateCommandBuffers(d.handle, &alloc, &command), "allocate command buffer");
            auto create = vk_struct<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
            require(d.vkCreateFence(d.handle, &create, nullptr, &fence), "create command fence");
            ++d.stats.fences;
        } else {
            require(d.vkResetCommandPool(d.handle, pool, 0), "reset command pool");
            require(d.vkResetFences(d.handle, 1, &fence), "reset command fence");
        }
        // Every recorded dispatch needs a distinct set. Never rewrite a set
        // still in flight, or one referenced by an earlier step in this batch.
        if (count <= sets.size()) return;
        if (descriptors) {
            d.vkDestroyDescriptorPool(d.handle, descriptors, nullptr);
            descriptors = VK_NULL_HANDLE;
        }
        const auto n = static_cast<std::uint32_t>(count);
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3U * n};
        auto create = vk_struct<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        create.maxSets = n;
        create.poolSizeCount = 1;
        create.pPoolSizes = &size;
        require(d.vkCreateDescriptorPool(d.handle, &create, nullptr, &descriptors), "create descriptor pool");
        ++d.stats.descriptor_pools;
        std::vector<VkDescriptorSetLayout> layouts(n, d.bindings);
        auto alloc = vk_struct<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        alloc.descriptorPool = descriptors;
        alloc.descriptorSetCount = n;
        alloc.pSetLayouts = layouts.data();
        sets.resize(n);
        require(d.vkAllocateDescriptorSets(d.handle, &alloc, sets.data()), "allocate descriptor sets");
        d.stats.sets += n;
    }

    void barrier(VkPipelineStageFlags src, VkAccessFlags writes, VkPipelineStageFlags dst, VkAccessFlags reads) {
        auto memory = vk_struct<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        memory.srcAccessMask = writes;
        memory.dstAccessMask = reads;
        device->vkCmdPipelineBarrier(command, src, dst, 0, 1, &memory, 0, nullptr, 0, nullptr);
    }

    void dispatch(VkDescriptorSet set, const detail::Dispatch& step, std::span<const Binding> bindings) {
        auto& d = *device;
        const std::array indices{step.input, step.scale, step.output};
        std::array<VkDescriptorBufferInfo, 3> views{};
        std::array<VkWriteDescriptorSet, 3> writes{};
        for (std::uint32_t i = 0; i < views.size(); ++i) {
            const auto& b = bindings[indices[i]];
            views[i] = {b.block->storage.buffer, 0, b.bytes};
            writes[i] = vk_struct<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &views[i];
        }
        d.vkUpdateDescriptorSets(d.handle, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
        if (step.dependency)
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        d.vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.layout, 0, 1, &set, 0, nullptr);
        d.vkCmdPushConstants(command, d.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             static_cast<std::uint32_t>(sizeof(step.params)), &step.params);
        d.vkCmdDispatch(command, step.params.rows, 1, 1);
    }

    void submit(std::span<const Binding> bindings, std::span<const detail::Dispatch> steps) {
        auto& d = *device;
        prepare(steps.size());
        retained.reserve(bindings.size());
        auto begin = vk_struct<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        require(d.vkBeginCommandBuffer(command, &begin), "begin RMSNorm commands");
        bool upload = false, download = false, direct = false;
        for (const auto& b : bindings) {
            retained.push_back(b.block);
            if (b.access == Access::output) {
                if (b.block->staging) download = true;
                else direct = true;
            }
            if (!b.dirty) continue;
            b.block->transfer().synchronize(true);
            if (b.block->staging) {
                const VkBufferCopy copy{0, 0, b.bytes};
                d.vkCmdCopyBuffer(command, b.block->staging->buffer, b.block->storage.buffer, 1, &copy);
                d.stats.uploads += b.bytes;
                upload = true;
            }
        }
        if (upload)
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        d.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, d.pipeline);
        for (std::size_t i = 0; i < steps.size(); ++i) dispatch(sets[i], steps[i], bindings);
        if (direct)
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        if (download) {
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            for (const auto& b : bindings) {
                if (b.access != Access::output || !b.block->staging) continue;
                const VkBufferCopy copy{0, 0, b.bytes};
                d.vkCmdCopyBuffer(command, b.block->storage.buffer, b.block->staging->buffer, 1, &copy);
                d.stats.downloads += b.bytes;
            }
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        }
        require(d.vkEndCommandBuffer(command), "end RMSNorm commands");
        auto info = vk_struct<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
        info.commandBufferCount = 1;
        info.pCommandBuffers = &command;
        require(d.vkQueueSubmit(d.queue, 1, &info, fence), "submit RMSNorm commands");
        ++d.stats.submissions;
        d.stats.dispatches += steps.size();
    }

    detail::Completion wait() noexcept {
        ++device->stats.waits;
        const auto status = device->vkWaitForFences(device->handle, 1, &fence, VK_TRUE, UINT64_MAX);
        return {static_cast<int>(status), status == VK_SUCCESS || status == VK_ERROR_DEVICE_LOST};
    }
    void retire() noexcept { retained.clear(); }
};

class ComputeQueue {
    std::shared_ptr<Device> device_;
    MemoryPolicy policy_;
    detail::BufferPool<Block> buffers_;
    detail::FencedSlot<CommandSlot> slot_;

public:
    using Storage = Block;
    ComputeQueue(std::shared_ptr<Device> device, MemoryPolicy policy)
        : device_(std::move(device)), policy_(policy), slot_(std::make_unique<CommandSlot>(device_)) {}

    Statistics& stats() const noexcept { return device_->stats; }
    void drain() noexcept { slot_.drain(); }
    void check() const {
        slot_.check();
        if (!device_->pipeline) refuse("Vulkan", "RMSNorm SPIR-V unavailable; build with a GLSL compiler");
    }
    detail::Limits limits() const {
        return {device_->limits.maxComputeWorkGroupCount[0], device_->limits.maxStorageBufferRange};
    }
    std::shared_ptr<Block> acquire(std::size_t bytes, bool host) {
        slot_.check();
        const auto create = [&](std::size_t size, bool visible) {
            return std::make_shared<Block>(device_, size, visible, policy_);
        };
        try {
            return buffers_.acquire(bytes, host, stats(), create);
        } catch (const Pressure&) {
            // Evict idle leases only. A failed reservation precedes command
            // recording and does not invalidate any previously admitted plan.
            buffers_.trim();
            return buffers_.acquire(bytes, host, stats(), create);
        }
    }

    void execute(std::span<const Binding> bindings, std::span<const detail::Dispatch> steps) {
        slot_.run([&](CommandSlot& slot) { slot.submit(bindings, steps); }, [&] {
            for (const auto& b : bindings)
                if (b.access == Access::output) b.block->transfer().synchronize(false);
        });
    }
};

class Backend final : public Runtime {
    // The session marks its logical handle released. Pool only the underlying
    // storage, so a freed slice cannot become valid again on the next checkout.
    struct Buffer final : MappedBuffer {
        std::shared_ptr<Block> block;
    };
    std::shared_ptr<ComputeQueue> executor_;

public:
    Backend(std::shared_ptr<Device> device, MemoryPolicy policy)
        : executor_(std::make_shared<ComputeQueue>(std::move(device), policy)) { initialize_queue(); }
    std::string_view backend_name() const noexcept override { return "vulkan"; }
    Statistics statistics() const noexcept override { return executor_->stats(); }
    std::unique_ptr<RmsBatch> prepare(std::span<const Tensor> tensors, std::span<const RmsStep> steps) override {
        executor_->check();
        return std::make_unique<detail::Batch<ComputeQueue>>(executor_, tensors, steps);
    }

private:
    void drain(session::detail::QueueState&) noexcept override { executor_->drain(); }

    std::shared_ptr<session::detail::BufferState> allocate_buffer(std::size_t bytes, std::size_t alignment) override {
        auto buffer = std::make_shared<Buffer>();
        buffer->block = executor_->acquire(bytes, true);
        buffer->mapped = buffer->block->mapped();
        if (!buffer->mapped || reinterpret_cast<std::uintptr_t>(buffer->mapped) % alignment != 0)
            refuse("Vulkan", "mapped buffer alignment unavailable");
        return buffer;
    }

    void check_rms_norm(const RmsNormParameters& params, std::size_t bytes) const override {
        executor_->check();
        executor_->limits().check(params, bytes);
    }

    void launch_rms_norm(const RmsNormParameters& params, const BoundBuffer& input,
                         const BoundBuffer& scale, const BoundBuffer& output) override {
        const auto bind = [](const BoundBuffer& b, Access access) -> Binding {
            if (b.offset != 0) throw std::logic_error("Vulkan: unexpected reference buffer offset");
            return {static_cast<const Buffer&>(*b.state).block, b.bytes, access, access == Access::input};
        };
        std::array<Binding, 3> buffers{};
        buffers[0] = bind(input, Access::input);
        buffers[1] = bind(output, Access::output);
        if (params.use_scale) buffers[2] = bind(scale, Access::input);
        const detail::Dispatch step{0, params.use_scale ? 2U : 0U, 1, params, false};
        executor_->stats().host_writes += input.bytes + (params.use_scale ? scale.bytes : 0U);
        executor_->execute(std::span(buffers).first(params.use_scale ? 3U : 2U), std::span(&step, 1));
        executor_->stats().host_reads += output.bytes;
    }
};

} // namespace

std::unique_ptr<Runtime> open_native(const Options& options, Capabilities* caps) {
    auto instance = std::make_shared<Instance>(options);
    if (!instance->loader.handle) refuse("Vulkan", "loader unavailable");
    instance->get = std::bit_cast<PFN_vkGetInstanceProcAddr>(instance->loader.entry());
    if (!instance->get) refuse("Vulkan", "loader has no vkGetInstanceProcAddr");
    PFN_vkEnumerateInstanceVersion version = nullptr;
    instance->load(version, "vkEnumerateInstanceVersion");
    std::uint32_t api_version = 0;
    require(version(&api_version), "query instance version");
    if (api_version < VK_API_VERSION_1_1) refuse("Vulkan", "loader requires Vulkan 1.1 or newer");
    PFN_vkCreateInstance create = nullptr;
    instance->load(create, "vkCreateInstance");
    auto application = vk_struct<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    application.apiVersion = VK_API_VERSION_1_1;
    auto create_info = vk_struct<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    create_info.pApplicationInfo = &application;
    const char* layer = "VK_LAYER_KHRONOS_validation";
    const char* extension = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    auto debug = vk_struct<VkDebugUtilsMessengerCreateInfoEXT>(VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT);
    if (instance->errors) {
        debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        debug.pfnUserCallback = validation_error;
        debug.pUserData = instance->errors.get();
        create_info.pNext = &debug;
        create_info.enabledLayerCount = 1;
        create_info.ppEnabledLayerNames = &layer;
        create_info.enabledExtensionCount = 1;
        create_info.ppEnabledExtensionNames = &extension;
    }
    const auto status = create(&create_info, nullptr, &instance->handle);
    if (status == VK_ERROR_INCOMPATIBLE_DRIVER) refuse("Vulkan", "no compatible driver for Vulkan 1.1");
    require(status, "create instance");
#define STRIX_VK_INSTANCE_LOAD(name) instance->load(instance->name, #name)
    STRIX_VK_INSTANCE_LOAD(vkDestroyInstance);
    if (instance->errors) {
        PFN_vkCreateDebugUtilsMessengerEXT create_messenger = nullptr;
        instance->load(create_messenger, "vkCreateDebugUtilsMessengerEXT");
        instance->load(instance->destroy_messenger, "vkDestroyDebugUtilsMessengerEXT");
        require(create_messenger(instance->handle, &debug, nullptr, &instance->messenger), "enable validation report");
    }
    STRIX_VK_INSTANCE_LOAD(vkEnumeratePhysicalDevices);
    STRIX_VK_INSTANCE_LOAD(vkGetPhysicalDeviceProperties);
    STRIX_VK_INSTANCE_LOAD(vkGetPhysicalDeviceProperties2);
    STRIX_VK_INSTANCE_LOAD(vkGetPhysicalDeviceQueueFamilyProperties);
    STRIX_VK_INSTANCE_LOAD(vkGetPhysicalDeviceFeatures2);
    STRIX_VK_INSTANCE_LOAD(vkEnumerateDeviceExtensionProperties);
    STRIX_VK_INSTANCE_LOAD(vkGetPhysicalDeviceMemoryProperties);
    STRIX_VK_INSTANCE_LOAD(vkCreateDevice);
    STRIX_VK_INSTANCE_LOAD(vkGetDeviceProcAddr);
#undef STRIX_VK_INSTANCE_LOAD

    const auto devices = enumerate<VkPhysicalDevice>([&](auto* count, VkPhysicalDevice* items) {
        return instance->vkEnumeratePhysicalDevices(instance->handle, count, items);
    });
    std::vector<PhysicalDevice> physical(devices.size());
    std::vector<DeviceObservation> observations;
    observations.reserve(devices.size());
    if (options.ordinal && *options.ordinal >= devices.size()) refuse("Vulkan", "invalid device ordinal");
    for (std::size_t i = 0; i < devices.size(); ++i) {
        if (options.ordinal && *options.ordinal != i) observations.emplace_back();
        else observations.push_back(observe(*instance, devices[i], physical[i], options));
    }
    auto selected = core::gpu_port::select_compute_device("Vulkan", observations);
    const auto& info = physical[selected.ordinal];

    auto device = std::make_shared<Device>();
    device->instance = instance;
    device->queue_family = *info.queue_family;
    device->memory = info.memory;
    device->limits = info.properties.limits;
    device->stats.api_version = info.properties.apiVersion;
    device->stats.driver_version = info.properties.driverVersion;
    device->stats.cpu_device = info.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    const float priority = 1.0F;
    auto queue = vk_struct<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    queue.queueFamilyIndex = device->queue_family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    auto logical = vk_struct<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    logical.queueCreateInfoCount = 1;
    logical.pQueueCreateInfos = &queue;
    require(instance->vkCreateDevice(devices[selected.ordinal], &logical, nullptr, &device->handle), "create compute device");
#define STRIX_VK_DEVICE_LOAD(name) \
    device->name = std::bit_cast<PFN_##name>(instance->vkGetDeviceProcAddr(device->handle, #name)); \
    if (!device->name) refuse("Vulkan", #name " unavailable");
    STRIX_VK_DEVICE_PROCS(STRIX_VK_DEVICE_LOAD)
#undef STRIX_VK_DEVICE_LOAD
#undef STRIX_VK_DEVICE_PROCS
    device->vkGetDeviceQueue(device->handle, device->queue_family, 0, &device->queue);
    make_pipeline(*device);
    auto backend = std::make_unique<Backend>(std::move(device), options.memory);
    if (caps) *caps = std::move(selected);
    return backend;
}

} // namespace strix::vulkan
