// Linux direct I/O cannot pin every HIP mapping. Stage at the direct-only
// ring dispatch, before either io_uring or pread sees the HIP destination.
// This adapter is linked only for archives with the matching ring ABI.
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <system_error>
#include <unistd.h>

extern "C" bool __real__ZN2ts9ring_readEmiPvmm(std::uint64_t, int, void*, std::uint64_t, std::uint64_t);

extern "C" bool __wrap__ZN2ts9ring_readEmiPvmm(std::uint64_t drive, int fd, void* dst,
                                              std::uint64_t bytes, std::uint64_t offset) {
    constexpr std::size_t capacity = 4U << 20;
    if (!bytes || ((bytes | offset) & 4095U)) return false;
    static thread_local std::unique_ptr<void, decltype(&std::free)> stage(nullptr, std::free);
    if (!stage) {
        stage.reset(std::aligned_alloc(4096, capacity));
        if (!stage) throw std::bad_alloc();
    }
    auto* out = static_cast<char*>(dst);
    while (bytes) {
        const auto n = std::min<std::uint64_t>(bytes, capacity);
        if (!__real__ZN2ts9ring_readEmiPvmm(drive, fd, stage.get(), n, offset)) {
            ssize_t got;
            do {
                got = ::pread(fd, stage.get(), n, static_cast<off_t>(offset));
            } while (got < 0 && errno == EINTR);
            if (got != static_cast<ssize_t>(n))
                throw std::system_error(got < 0 ? errno : EIO, std::generic_category(), "HIP staged read");
        }
        std::memcpy(out, stage.get(), n);
        out += n;
        offset += n;
        bytes -= n;
    }
    return true;
}
