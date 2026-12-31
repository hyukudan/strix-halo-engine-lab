#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_ROUTER_CHUNK_HD __host__ __device__
#else
#define STRIX_ROUTER_CHUNK_HD
#endif

namespace strix::moe {

// Chunk-relative half-open interval [begin, begin + count). An empty
// interval denotes an invalid schedule or an out-of-range index.
struct RouterChunkWindow {
    int begin = 0;
    int count = 0;
};

struct RouterL2Estimate {
    bool valid = false;
    bool fits = false;
    std::uint64_t peak_bytes = 0;
};

// Both grids start at token zero. Only the last window on each grid
// can be short. Inner indices restart at zero for each router window.
struct RouterChunkScheduler {
    int tokens = 0;
    int router_width = 4096;
    int up_proj_width = 2048;

    [[nodiscard]] STRIX_ROUTER_CHUNK_HD constexpr bool valid() const noexcept {
        return tokens > 0 && tokens <= 65536 && router_width > 0 &&
               router_width <= 65536 && up_proj_width > 0 &&
               router_width % up_proj_width == 0;
    }

    [[nodiscard]] STRIX_ROUTER_CHUNK_HD constexpr int router_count() const noexcept {
        return valid() ? 1 + (tokens - 1) / router_width : 0;
    }

    [[nodiscard]] STRIX_ROUTER_CHUNK_HD constexpr RouterChunkWindow router(int i) const noexcept {
        if (i < 0 || i >= router_count()) return {};
        const int start = i * router_width;
        const int left = tokens - start;
        return {start, left < router_width ? left : router_width};
    }

    [[nodiscard]] STRIX_ROUTER_CHUNK_HD constexpr int up_proj_count(int i) const noexcept {
        const int n = router(i).count;
        return n ? 1 + (n - 1) / up_proj_width : 0;
    }

    [[nodiscard]] STRIX_ROUTER_CHUNK_HD constexpr RouterChunkWindow up_proj(int i, int j) const noexcept {
        if (j < 0 || j >= up_proj_count(i)) return {};
        const auto parent = router(i);
        const int offset = j * up_proj_width;
        const int left = parent.count - offset;
        return {parent.begin + offset, left < up_proj_width ? left : up_proj_width};
    }

    // Capacity prediction only. Count distinct simultaneously live bytes
    // for one router and one child, including fanout in the row costs.
    // The first pair is largest even when the entire chunk is a tail.
    [[nodiscard]] STRIX_ROUTER_CHUNK_HD constexpr RouterL2Estimate estimate_l2(
        std::uint64_t cache_bytes, std::uint32_t router_bytes_per_token,
        std::uint32_t up_proj_bytes_per_token, std::uint64_t fixed_bytes = 0) const noexcept {
        if (!valid() || !cache_bytes || (!router_bytes_per_token && !up_proj_bytes_per_token &&
                                         !fixed_bytes)) return {};
        const auto rows = std::uint64_t(router(0).count) * router_bytes_per_token +
                          std::uint64_t(up_proj(0, 0).count) * up_proj_bytes_per_token;
        if (fixed_bytes > UINT64_MAX - rows) return {};
        const auto peak = fixed_bytes + rows;
        return {true, peak <= cache_bytes, peak};
    }
};

}  // namespace strix::moe

#undef STRIX_ROUTER_CHUNK_HD
