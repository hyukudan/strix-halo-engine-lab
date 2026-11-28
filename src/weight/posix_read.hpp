#pragma once

#include "strix/env_flags.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>

#include <fcntl.h>
#include <unistd.h>

namespace strix::weight::posix_read {

inline constexpr std::uint64_t kAlign = 4096;
inline constexpr std::uint64_t kBounce = std::uint64_t{64} << 20;

struct OpenPolicy {
    const char* direct_switch;
    bool buffered_fallback;
    bool drop_buffered_cache;
};

inline bool wants_direct(const OpenPolicy& policy) {
    const char* value = envcfg::lookup_unrecorded(policy.direct_switch);
    return value == nullptr || std::atoi(value) != 0;
}

inline void advise(int fd, std::uint64_t off, std::uint64_t n, int what, const char* name) {
    static std::atomic<bool> warned{false};
    const int error = ::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(n), what);
    if (error != 0 && !warned.exchange(true))
        std::fprintf(stderr, "pack: WARNING posix_fadvise(%s) failed: %s\n", name, std::strerror(error));
}

struct OpenFile {
    int fd;
    bool direct;
};

inline OpenFile open(const std::string& path, const OpenPolicy& policy, bool want_direct) {
    if (want_direct) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd >= 0) return {fd, true};
        if (!policy.buffered_fallback)
            throw std::runtime_error("pack: O_DIRECT open failed for " + path + " (" + std::strerror(errno) +
                                     "); refusing buffered reads (" + policy.direct_switch + "=0 allows them with DONTNEED per read)");
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("open " + path);
    if (policy.drop_buffered_cache) advise(fd, 0, 0, POSIX_FADV_RANDOM, "RANDOM");
    return {fd, false};
}

inline void pread_all(int fd, void* dst, std::uint64_t n, std::uint64_t off, const std::string& what) {
    auto* d = static_cast<std::uint8_t*>(dst);
    while (n > 0) {
        const ssize_t r = ::pread(fd, d, static_cast<std::size_t>(n), static_cast<off_t>(off));
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) throw std::runtime_error("pread " + what + ": " + std::strerror(errno));
        if (r == 0) throw std::runtime_error("pread " + what + ": unexpected EOF");
        d += r;
        off += static_cast<std::uint64_t>(r);
        n -= static_cast<std::uint64_t>(r);
    }
}

// The caller supplies a page-aligned, whole-page bounce buffer.
inline void pread_aligned(int fd, void* dst, std::uint64_t n, std::uint64_t pos,
                          std::span<std::uint8_t> bounce) {
    auto* d = static_cast<std::uint8_t*>(dst);
    while (n > 0) {
        const std::uint64_t a0 = pos & ~(kAlign - 1), skip = pos - a0;
        const std::uint64_t want = std::min<std::uint64_t>(n, bounce.size() - skip);
        const std::uint64_t len = (skip + want + kAlign - 1) & ~(kAlign - 1);
        std::uint64_t got = 0;
        while (got < len) {
            const ssize_t r = ::pread(fd, bounce.data() + got, static_cast<std::size_t>(len - got), static_cast<off_t>(a0 + got));
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) throw std::runtime_error(std::string("pread (O_DIRECT): ") + std::strerror(errno));
            if (r == 0) break;
            got += static_cast<std::uint64_t>(r);
            // A short final page can cover the entire requested interval.
            if (got >= skip + want) break;
        }
        if (got < skip + want) throw std::runtime_error("short O_DIRECT read");
        std::memcpy(d, bounce.data() + skip, want);
        d += want;
        pos += want;
        n -= want;
    }
}

inline void read(OpenFile file, void* dst, std::uint64_t n, std::uint64_t pos, std::span<std::uint8_t> bounce,
                 const OpenPolicy& policy, const std::string& what) {
    if (file.direct) {
        pread_aligned(file.fd, dst, n, pos, bounce);
        return;
    }
    pread_all(file.fd, dst, n, pos, what);
    if (policy.drop_buffered_cache) {
        const std::uint64_t start = pos & ~(kAlign - 1);
        const std::uint64_t end = (pos + n + kAlign - 1) & ~(kAlign - 1);
        advise(file.fd, start, end - start, POSIX_FADV_DONTNEED, "DONTNEED");
    }
}

}  // namespace strix::weight::posix_read
