#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_RELU2_STATS_HD __host__ __device__
#else
#define STRIX_RELU2_STATS_HD
#endif

namespace strix::moe {

struct Relu2SparsityStats {
    bool ok = false;
    std::size_t elements = 0;
    std::size_t zero_elements = 0;
    std::size_t row_blocks = 0;
    std::size_t zero_row_blocks = 0;
    std::size_t union_blocks = 0;
    std::size_t nonzero_union_blocks = 0;
    std::size_t nonzero_union_columns = 0;
    std::size_t bucket_tokens = 0;

    STRIX_RELU2_STATS_HD constexpr double element_sparsity() const noexcept {
        return elements ? double(zero_elements) / double(elements) : 0.0;
    }
    STRIX_RELU2_STATS_HD constexpr double row_block_sparsity() const noexcept {
        return row_blocks ? double(zero_row_blocks) / double(row_blocks) : 0.0;
    }
    STRIX_RELU2_STATS_HD constexpr double union_sparsity() const noexcept {
        return union_blocks ? double(union_blocks - nonzero_union_blocks) / double(union_blocks) : 0.0;
    }
    STRIX_RELU2_STATS_HD constexpr double union_density() const noexcept {
        return union_blocks ? double(nonzero_union_blocks) / double(union_blocks) : 0.0;
    }
};

// Contiguous post-activation [tokens, k] for one expert. Each consecutive
// bucket shares one W2 read per active K block. Short final blocks and
// buckets count once. Only +/-0 is skippable, including for nonfinite input.
template <class T>
[[nodiscard]] STRIX_RELU2_STATS_HD constexpr Relu2SparsityStats relu2_sparsity_stats(
    const T* data, std::size_t available_elements, std::size_t tokens,
    std::size_t k, std::size_t bucket_tokens = 1) noexcept {
    if (!data || !tokens || !k || !bucket_tokens || bucket_tokens > 16 ||
        tokens > available_elements / k || tokens > (SIZE_MAX / sizeof(T)) / k)
        return {};

    Relu2SparsityStats s{};
    s.ok = true;
    s.bucket_tokens = bucket_tokens;
    s.elements = tokens * k;
    // Both block counts are bounded by elements. Advance by actual tail
    // lengths so even the final loop increment cannot wrap.
    for (std::size_t first = 0; first < tokens;) {
        const auto rows = tokens - first < bucket_tokens ? tokens - first : bucket_tokens;
        for (std::size_t col = 0; col < k;) {
            const auto width = k - col < 32 ? k - col : 32;
            std::uint32_t active = 0;
            for (std::size_t r = 0; r < rows; ++r) {
                const T* block = data + (first + r) * k + col;
                std::size_t zeros = 0;
                for (std::size_t i = 0; i < width; ++i) {
                    if (block[i] == T{0}) ++zeros;
                    else active |= std::uint32_t{1} << i;
                }
                s.zero_elements += zeros;
                ++s.row_blocks;
                s.zero_row_blocks += zeros == width;
            }
            ++s.union_blocks;
            s.nonzero_union_blocks += active != 0;
            for (; active; active &= active - 1U)
                ++s.nonzero_union_columns;
            col += width;
        }
        first += rows;
    }
    return s;
}

struct Relu2W2Bytes {
    bool ok = false;
    std::size_t dense_bytes = 0;
    std::size_t sparse_bytes = 0;
    std::size_t saved_bytes = 0;
};

// Charge a full padded W2 block even for a short K tail. Overhead is
// aggregate sparse-only traffic across all buckets. Savings floor at zero.
// A positive saving predicts traffic reduction only, not a latency win.
[[nodiscard]] STRIX_RELU2_STATS_HD constexpr Relu2W2Bytes estimate_relu2_w2_bytes(
    const Relu2SparsityStats& s, std::size_t bytes_per_block,
    std::size_t overhead_bytes = 0) noexcept {
    if (!s.ok || !s.union_blocks || s.nonzero_union_blocks > s.union_blocks ||
        !bytes_per_block || s.union_blocks > SIZE_MAX / bytes_per_block)
        return {};
    const auto dense = s.union_blocks * bytes_per_block;
    const auto payload = s.nonzero_union_blocks * bytes_per_block;
    if (overhead_bytes > SIZE_MAX - payload)
        return {};
    const auto sparse = payload + overhead_bytes;
    return {true, dense, sparse, dense > sparse ? dense - sparse : 0};
}

}  // namespace strix::moe

#undef STRIX_RELU2_STATS_HD
