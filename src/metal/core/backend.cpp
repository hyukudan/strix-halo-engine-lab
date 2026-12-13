#include "backend.hpp"

namespace strix::metal {

#if defined(STRIX_HAVE_METAL)
std::unique_ptr<core::gpu_port::ReferenceBackend> open_native(const Options&, core::gpu_port::Capabilities*, DeviceInfo*);
#endif

std::unique_ptr<core::DenseReference> open_reference(core::gpu_port::Capabilities* caps) {
    return open_reference(Options{}, caps);
}

std::unique_ptr<core::DenseReference> open_reference([[maybe_unused]] const Options& options,
                                                     [[maybe_unused]] core::gpu_port::Capabilities* caps) {
#if defined(STRIX_HAVE_METAL)
    return open_native(options, caps, nullptr);
#else
    core::gpu_port::refuse("Metal", "native backend unavailable in this build");
#endif
}

std::unique_ptr<session::Backend> open_backend([[maybe_unused]] const Options& options,
                                                [[maybe_unused]] DeviceInfo* info) {
#if defined(STRIX_HAVE_METAL)
    return open_native(options, nullptr, info);
#else
    core::gpu_port::refuse("Metal", "native backend unavailable in this build");
#endif
}

} // namespace strix::metal
