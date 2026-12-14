#pragma once
#include "glm_kvshard_layout.hpp"
#include "xport/kvshard_traits.hpp"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strix::glm::kvshard {
// Decode frames use the shared TP Channel; prefill keeps its bulk protocol.
// Decode wire v2: a prepare frame carries only the sender's owned score keys, keys[2 * i + rank] at word i, padded to
// packed_key_words(pools) on both ranks (an odd pool count pads rank 1 with one zero word), so both directions keep one
// length. The receiver scatters the peer words back to their global pools before the unchanged selector: the global
// key array, top-k lists, logits and state are the v1 bits. The header's first word is the wire identity (not the
// snapshot layout_id): a v1 peer, which sends every pool with zero peer entries, fails the header check.
inline constexpr std::uint64_t decode_wire_id = 0x474c4d4b56573032ULL;  // "GLMKVW02"
struct DecodeHeader {
    std::uint64_t layout, epoch, layer, position, phase, pools, words;
};
static_assert(sizeof(DecodeHeader) == 56);
inline constexpr std::size_t query_words = xport::kvshard::PartialDims::local_heads * xport::kvshard::PartialDims::accumulator;
inline constexpr std::size_t header_words = sizeof(DecodeHeader) / sizeof(std::uint32_t);
inline constexpr std::size_t query_u32 = query_words * sizeof(float) / sizeof(std::uint32_t);
inline constexpr std::size_t partial_u32 = xport::kvshard::PartialDims::bytes / sizeof(std::uint32_t);
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GLM_KVW_HD __host__ __device__
#else
#define STRIX_GLM_KVW_HD
#endif
// Owned words per prepare frame: ceil(pools / 2) for either rank.
STRIX_GLM_KVW_HD constexpr std::size_t packed_key_words(std::size_t pools) { return (pools + 1) / 2; }
// Global pool of packed word i of `rank` (>= pools: the padding word).
STRIX_GLM_KVW_HD constexpr std::size_t packed_key_pool(std::size_t word, unsigned rank) { return 2 * word + rank; }
#undef STRIX_GLM_KVW_HD
inline constexpr std::size_t prepare_bytes(std::size_t pools) {
    return sizeof(DecodeHeader) + query_words * sizeof(float) + packed_key_words(pools) * sizeof(std::uint32_t);
}
// Host forms of the device pack / scatter (glm_kvshard.hip frame_kernel, prepare_consume_kernel).
inline std::vector<std::uint32_t> pack_owned_keys(const std::vector<std::uint32_t>& keys, unsigned rank) {
    if (rank > 1) throw std::invalid_argument("kvshard: score rank");
    std::vector<std::uint32_t> words(packed_key_words(keys.size()), 0U);
    for (std::size_t i = 0; i < words.size(); ++i)
        if (const auto pool = packed_key_pool(i, rank); pool < keys.size()) words[i] = keys[pool];
    return words;
}
inline void scatter_peer_keys(const std::vector<std::uint32_t>& words, std::vector<std::uint32_t>& keys, unsigned rank) {
    if (rank > 1 || words.size() != packed_key_words(keys.size())) throw std::invalid_argument("kvshard: packed key shape");
    for (std::size_t i = 0; i < words.size(); ++i)
        if (const auto pool = packed_key_pool(i, 1U - rank); pool < keys.size()) keys[pool] = words[i];
}
// Prefill pool windows (bulk kind 9): window entry j = global pool begin + j. Each rank sends its owned entries only,
// entry j at packed row j / 2 (the owned entries of one rank are every second j), padded to packed_key_words(count)
// rows on both ranks; the receiver reads peer entry j at the same packed row. Kind 6 sent the whole window with zero
// rows for the peer's pools; a kind-6 peer fails the bulk chunk header.
inline constexpr std::uint64_t pool_window_kind = 9;
inline constexpr bool window_owned(std::uint64_t begin, std::size_t entry, unsigned rank) {
    return (begin + entry) % 2 == rank;
}
template <class T>
inline std::vector<T> pack_window_rows(const std::vector<T>& window, std::size_t row_elements, std::uint64_t begin,
                                       unsigned rank) {
    if (rank > 1 || row_elements == 0 || window.size() % row_elements != 0)
        throw std::invalid_argument("kvshard: pool window shape");
    const std::size_t count = window.size() / row_elements;
    std::vector<T> packed(packed_key_words(count) * row_elements, T{});
    for (std::size_t j = 0; j < count; ++j)
        if (window_owned(begin, j, rank))
            std::copy_n(window.begin() + static_cast<std::ptrdiff_t>(j * row_elements), row_elements,
                        packed.begin() + static_cast<std::ptrdiff_t>((j / 2) * row_elements));
    return packed;
}
template <class T>
inline std::vector<T> merge_window_rows(const std::vector<T>& local, const std::vector<T>& peer, std::size_t count,
                                        std::size_t row_elements, std::uint64_t begin, unsigned rank) {
    if (rank > 1 || local.size() != packed_key_words(count) * row_elements || peer.size() != local.size())
        throw std::invalid_argument("kvshard: packed pool window shape");
    std::vector<T> merged(count * row_elements);
    for (std::size_t j = 0; j < count; ++j) {
        const auto& source = window_owned(begin, j, rank) ? local : peer;
        std::copy_n(source.begin() + static_cast<std::ptrdiff_t>((j / 2) * row_elements), row_elements,
                    merged.begin() + static_cast<std::ptrdiff_t>(j * row_elements));
    }
    return merged;
}
inline constexpr std::size_t partial_bytes = sizeof(DecodeHeader) + xport::kvshard::PartialDims::bytes;
inline std::size_t decode_capacity(std::uint64_t tokens) {
    if (tokens / block_tokens > (std::numeric_limits<std::size_t>::max() - prepare_bytes(0)) / sizeof(std::uint32_t))
        throw std::overflow_error("kvshard: frame capacity overflow");
    return std::max(prepare_bytes(static_cast<std::size_t>(tokens / block_tokens)), partial_bytes);
}
inline DecodeHeader decode_header(std::uint64_t epoch, unsigned layer, std::uint64_t position,
                                 bool partial, std::size_t pools) {
    return {decode_wire_id, epoch, layer, position, partial ? 3U : 2U, pools, query_words};
}
// Either rank's replicated-plan refusal requires the same owned-pool plan on both.
inline constexpr bool auto_shard(bool local_replicated_fits, bool peer_replicated_fits) {
    return !local_replicated_fits || !peer_replicated_fits;
}
enum class PrefillLayout { replicated, sharded, refuse };
inline constexpr PrefillLayout prefill_layout(bool local_replicated_fits, bool peer_replicated_fits,
                                              bool local_sharded_fits, bool peer_sharded_fits) {
    if (!auto_shard(local_replicated_fits, peer_replicated_fits)) return PrefillLayout::replicated;
    return local_sharded_fits && peer_sharded_fits ? PrefillLayout::sharded : PrefillLayout::refuse;
}
} // namespace strix::glm::kvshard
