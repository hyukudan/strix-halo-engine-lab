#include "backend.hpp"

#include <stdexcept>

#if defined(STRIX_VULKAN_SHADER_INFO)
#include "strix_vulkan_rms_shader.hpp"
#endif

namespace strix::vulkan {

#if defined(STRIX_HAVE_VULKAN)
std::unique_ptr<Runtime> open_native(const Options&, core::gpu_port::Capabilities*);
#endif

BuildInfo build_info() noexcept {
#if defined(STRIX_VULKAN_SHADER_INFO)
#if defined(STRIX_HAVE_VULKAN)
    constexpr bool native = true;
#else
    constexpr bool native = false;
#endif
    return {native, rms_norm_compiled, rms_norm_compiler, rms_norm_sha256};
#else
    return {};
#endif
}

std::unique_ptr<Runtime> open_runtime(const Options& options,
                                      [[maybe_unused]] core::gpu_port::Capabilities* caps) {
    if (!options.loader.empty() && !options.loader.is_absolute())
        throw std::invalid_argument("Vulkan: an explicit loader path must be absolute");
    if (options.memory != MemoryPolicy::automatic && options.memory != MemoryPolicy::mapped &&
        options.memory != MemoryPolicy::staged)
        throw std::invalid_argument("Vulkan: invalid memory policy");
#if defined(STRIX_HAVE_VULKAN)
    return open_native(options, caps);
#else
    core::gpu_port::refuse("Vulkan", "native backend/loader unavailable in this build");
#endif
}

std::unique_ptr<core::DenseReference> open_reference(core::gpu_port::Capabilities* caps) {
    return open_runtime({}, caps);
}

} // namespace strix::vulkan
