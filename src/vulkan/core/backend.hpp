#pragma once

#include "core/gpu_port.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

namespace strix::vulkan {

// No native handles escape the backend. A loader override must be an
// absolute path. Validation is opt-in and requires the validation layer.
enum class MemoryPolicy { automatic, mapped, staged };
struct Options {
    MemoryPolicy memory = MemoryPolicy::automatic;
    std::filesystem::path loader;
    std::optional<std::size_t> ordinal;
    bool cpu_only = false;
    std::shared_ptr<std::atomic_uint> validation_errors;
};

struct BuildInfo {
    bool native = false;
    bool spirv = false;
    std::string_view compiler;
    std::string_view shader_sha256;
};
[[nodiscard]] BuildInfo build_info() noexcept;

struct Statistics {
    std::uint32_t driver_version = 0, api_version = 0;
    bool cpu_device = false;
    std::uint32_t storage_types = 0, mapped_types = 0;  // bit sets of the actual memory type indices
    std::uint32_t storage_heaps = 0, mapped_heaps = 0;
    std::uint64_t held_bytes = 0, mapped_bytes = 0, peak_bytes = 0;
    std::uint64_t allocations = 0, frees = 0, maps = 0, pool_hits = 0;
    std::uint64_t command_pools = 0, descriptor_pools = 0, sets = 0, fences = 0;
    std::uint64_t submissions = 0, dispatches = 0, waits = 0;
    std::uint64_t host_writes = 0, host_reads = 0, uploads = 0, downloads = 0;  // bytes
    std::uint64_t flushes = 0, invalidations = 0;
};

// A plan owns its inputs (including any scale), device-only temporaries and
// observable outputs. Each result has exactly one producer. Steps run in order.
enum class Access { input, intermediate, output };
struct Tensor {
    std::size_t elements;
    Access access;
};
struct RmsStep {
    static constexpr std::size_t no_scale = std::numeric_limits<std::size_t>::max();
    std::size_t input, output;
    std::uint32_t width;
    float epsilon;
    std::size_t scale = no_scale;
};

class RmsBatch {
public:
    virtual ~RmsBatch() = default;
    // Input writes invalidate prior results. Unchanged inputs stay resident.
    virtual void write(std::size_t index, std::span<const float> data) = 0;
    virtual void execute() = 0;  // synchronous, one submission for the entire batch
    virtual void read(std::size_t index, std::span<float> data) const = 0;
};

// Use one owner thread for the runtime and its batches, as for the reference
// queue. Batches retain the resources they need, independent of caller spans.
class Runtime : public core::gpu_port::ReferenceBackend {
public:
    [[nodiscard]] virtual std::unique_ptr<RmsBatch> prepare(std::span<const Tensor>,
                                                            std::span<const RmsStep>) = 0;
    [[nodiscard]] virtual Statistics statistics() const noexcept = 0;
};

std::unique_ptr<Runtime> open_runtime(const Options& = {}, core::gpu_port::Capabilities* = nullptr);
std::unique_ptr<core::DenseReference> open_reference(core::gpu_port::Capabilities* = nullptr);

} // namespace strix::vulkan
