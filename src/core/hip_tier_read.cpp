#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <system_error>
#include <unistd.h>

extern "C" bool __wrap__ZN2ts9ring_readEmiPvmm(std::uint64_t, int fd, void* dst,
                                              std::uint64_t bytes, std::uint64_t offset) {
    if (!bytes) return false;
    constexpr std::size_t mask = 4095;
    auto* out = static_cast<char*>(dst);
    if (!((reinterpret_cast<std::uintptr_t>(out) | bytes | offset) & mask)) {
        // HIP host-mapped UMA is CPU addressable. Let Linux split the full
        // expert request and keep queue depth across TierStream readers.
        while (bytes) {
            const auto n = std::min<std::uint64_t>(bytes, 1ULL << 30);
            const auto got = ::pread(fd, out, n, static_cast<off_t>(offset));
            if (got < 0 && errno == EINTR) continue;
            if (got != static_cast<ssize_t>(n))
                throw std::system_error(got < 0 ? errno : EIO, std::generic_category(), "HIP direct read");
            out += n;
            offset += n;
            bytes -= n;
        }
        return true;
    }

    // The dispatch only receives in-file spans. Padding the last sector
    // can cross EOF, so require only the requested portion on completion.
    constexpr std::size_t capacity = 4U << 20;
    static thread_local std::unique_ptr<void, decltype(&std::free)> stage(nullptr, std::free);
    if (!stage) {
        stage.reset(std::aligned_alloc(mask + 1, capacity));
        if (!stage) throw std::bad_alloc();
    }
    while (bytes) {
        const auto skip = offset & mask;
        const auto n = std::min<std::uint64_t>(bytes, capacity - skip);
        const auto padded = (skip + n + mask) & ~mask;
        ssize_t got;
        do {
            got = ::pread(fd, stage.get(), padded, static_cast<off_t>(offset - skip));
        } while (got < 0 && errno == EINTR);
        if (got < static_cast<ssize_t>(skip + n))
            throw std::system_error(got < 0 ? errno : EIO, std::generic_category(), "HIP staged read");
        std::memcpy(out, static_cast<char*>(stage.get()) + skip, n);
        out += n;
        offset += n;
        bytes -= n;
    }
    return true;
}
