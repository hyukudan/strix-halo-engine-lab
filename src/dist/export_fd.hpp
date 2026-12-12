#pragma once

#include <fcntl.h>
#include <stdexcept>

namespace strix::transport {
// A successful write alone is not evidence that the DMA-BUF is protected
// across exec. The caller adopts the descriptor before attempting export.
template<class Get, class Set>
inline void protect_export_fd(int fd, const Get& get, const Set& set) {
    const auto flags = get(fd);
    if (flags < 0 || set(fd, flags | FD_CLOEXEC) != 0)
        throw std::runtime_error("HIP export FD close-on-exec setup failed");
    const auto actual = get(fd);
    if (actual < 0 || !(actual & FD_CLOEXEC))
        throw std::runtime_error("HIP export FD close-on-exec verification failed");
}
} // namespace strix::transport
