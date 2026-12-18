#pragma once

#include <cstdint>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#endif

namespace strix::weight {
// A single power-of-two boundary satisfying both buffer and file requirements.
inline std::uint64_t direct_alignment([[maybe_unused]] int fd) noexcept {
#if defined(__linux__) && defined(STATX_DIOALIGN) && defined(AT_EMPTY_PATH)
    struct statx info{};
    if (::statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &info) == 0 && (info.stx_mask & STATX_DIOALIGN)) {
        const auto m = info.stx_dio_mem_align;
        const auto o = info.stx_dio_offset_align;
        if (m && o && !(m & (m - 1U)) && !(o & (o - 1U))) return m > o ? m : o;
    }
#endif
    return 4096U;
}
}  // namespace strix::weight
