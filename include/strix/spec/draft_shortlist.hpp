#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::spec {

// Lossless top-K frequency-ordered draft head shortlist.
// The draft head evaluates only the K most frequent tokens (e.g. K=32768 out of
// V=262144 for an 8x draft-head read reduction), while target verification stays
// exact over the full vocabulary V.
struct DraftShortlist {
    std::size_t top_k = 0;
    std::size_t vocab_size = 0;
    std::vector<std::uint32_t> shortlist_to_vocab;
    std::vector<std::int32_t> vocab_to_shortlist;

    [[nodiscard]] bool valid() const noexcept {
        return top_k > 0 && vocab_size > 0 && top_k <= vocab_size &&
               vocab_size <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) &&
               shortlist_to_vocab.size() == top_k && vocab_to_shortlist.size() == vocab_size;
    }

    // Safe bounds-checked mapping: shortlist index [0, top_k) -> full vocab id.
    // Returns -1 if out of bounds.
    [[nodiscard]] std::int32_t to_vocab(std::int32_t shortlist_idx) const noexcept {
        if (shortlist_idx < 0 || static_cast<std::size_t>(shortlist_idx) >= shortlist_to_vocab.size()) {
            return -1;
        }
        return static_cast<std::int32_t>(shortlist_to_vocab[static_cast<std::size_t>(shortlist_idx)]);
    }

    // Safe bounds-checked mapping: full vocab id [0, vocab_size) -> shortlist index.
    // Returns -1 if out of bounds or not present in the shortlist.
    [[nodiscard]] std::int32_t to_shortlist(std::int32_t vocab_id) const noexcept {
        if (vocab_id < 0 || static_cast<std::size_t>(vocab_id) >= vocab_to_shortlist.size()) {
            return -1;
        }
        return vocab_to_shortlist[static_cast<std::size_t>(vocab_id)];
    }

    [[nodiscard]] bool contains_vocab(std::int32_t vocab_id) const noexcept {
        return to_shortlist(vocab_id) >= 0;
    }

    [[nodiscard]] double head_read_reduction() const noexcept {
        return top_k > 0 ? static_cast<double>(vocab_size) / static_cast<double>(top_k) : 0.0;
    }
};

// Build a shortlist from a per-token frequency histogram of length vocab_size.
// Tie-breaking is deterministic: descending frequency, then ascending vocab_id.
[[nodiscard]] inline DraftShortlist build_draft_shortlist_from_frequencies(
    std::span<const std::uint64_t> frequencies, std::size_t top_k) {
    const std::size_t vocab_size = frequencies.size();
    if (vocab_size == 0) {
        throw std::invalid_argument("draft_shortlist: frequencies must be non-empty");
    }
    if (vocab_size > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("draft_shortlist: vocab_size exceeds int32_t range");
    }
    if (top_k == 0 || top_k > vocab_size) {
        throw std::invalid_argument("draft_shortlist: top_k must be in [1, vocab_size]");
    }

    std::vector<std::uint32_t> order(vocab_size);
    std::iota(order.begin(), order.end(), 0U);

    const auto by_freq_then_id = [&](std::uint32_t a, std::uint32_t b) {
        const std::uint64_t fa = frequencies[a];
        const std::uint64_t fb = frequencies[b];
        if (fa != fb) {
            return fa > fb;
        }
        return a < b;
    };

    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top_k), order.end(),
                      by_freq_then_id);

    DraftShortlist out;
    out.top_k = top_k;
    out.vocab_size = vocab_size;
    out.shortlist_to_vocab.assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top_k));
    out.vocab_to_shortlist.assign(vocab_size, -1);
    for (std::size_t i = 0; i < top_k; ++i) {
        out.vocab_to_shortlist[out.shortlist_to_vocab[i]] = static_cast<std::int32_t>(i);
    }
    return out;
}

// Build a shortlist from an explicit ranked list of unique full-vocab token IDs.
// Rejects empty lists, out-of-range IDs, and duplicates.
[[nodiscard]] inline DraftShortlist build_draft_shortlist_from_ranked_ids(
    std::span<const std::uint32_t> ranked_vocab_ids, std::size_t vocab_size) {
    if (vocab_size == 0) {
        throw std::invalid_argument("draft_shortlist: vocab_size must be positive");
    }
    if (vocab_size > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("draft_shortlist: vocab_size exceeds int32_t range");
    }
    const std::size_t top_k = ranked_vocab_ids.size();
    if (top_k == 0 || top_k > vocab_size) {
        throw std::invalid_argument("draft_shortlist: ranked_vocab_ids size must be in [1, vocab_size]");
    }

    DraftShortlist out;
    out.top_k = top_k;
    out.vocab_size = vocab_size;
    out.shortlist_to_vocab.assign(ranked_vocab_ids.begin(), ranked_vocab_ids.end());
    out.vocab_to_shortlist.assign(vocab_size, -1);

    for (std::size_t i = 0; i < top_k; ++i) {
        const std::uint32_t vid = out.shortlist_to_vocab[i];
        if (static_cast<std::size_t>(vid) >= vocab_size) {
            throw std::invalid_argument("draft_shortlist: vocab id out of range");
        }
        if (out.vocab_to_shortlist[vid] != -1) {
            throw std::invalid_argument("draft_shortlist: duplicate vocab id");
        }
        out.vocab_to_shortlist[vid] = static_cast<std::int32_t>(i);
    }
    return out;
}

// Materialize a contiguous [top_k, row_bytes] draft head matrix gathered from a
// [vocab_size, row_bytes] full-vocabulary matrix (byte-exact row copy).
inline void gather_draft_head_rows(const DraftShortlist& shortlist,
                                   std::span<const std::uint8_t> src_matrix,
                                   std::size_t row_bytes,
                                   std::span<std::uint8_t> dst_matrix) {
    if (!shortlist.valid()) {
        throw std::invalid_argument("gather_draft_head_rows: invalid shortlist");
    }
    if (row_bytes == 0) {
        throw std::invalid_argument("gather_draft_head_rows: row_bytes must be positive");
    }
    const std::size_t max_size = std::numeric_limits<std::size_t>::max();
    if (shortlist.vocab_size > max_size / row_bytes || shortlist.top_k > max_size / row_bytes) {
        throw std::invalid_argument("gather_draft_head_rows: matrix byte size overflow");
    }
    if (src_matrix.size() != shortlist.vocab_size * row_bytes) {
        throw std::invalid_argument("gather_draft_head_rows: src_matrix size mismatch");
    }
    if (dst_matrix.size() != shortlist.top_k * row_bytes) {
        throw std::invalid_argument("gather_draft_head_rows: dst_matrix size mismatch");
    }

    const std::uint8_t* src = src_matrix.data();
    std::uint8_t* dst = dst_matrix.data();
    for (std::size_t i = 0; i < shortlist.top_k; ++i) {
        const std::size_t vid = shortlist.shortlist_to_vocab[i];
        if (vid >= shortlist.vocab_size) {
            throw std::invalid_argument("gather_draft_head_rows: shortlist vocab id out of range");
        }
        std::memcpy(dst + i * row_bytes, src + vid * row_bytes, row_bytes);
    }
}

[[nodiscard]] inline std::vector<std::uint8_t> gather_draft_head_rows(
    const DraftShortlist& shortlist, std::span<const std::uint8_t> src_matrix, std::size_t row_bytes) {
    if (!shortlist.valid() || row_bytes == 0) {
        throw std::invalid_argument("gather_draft_head_rows: invalid shortlist or row_bytes");
    }
    if (shortlist.top_k > std::numeric_limits<std::size_t>::max() / row_bytes) {
        throw std::invalid_argument("gather_draft_head_rows: output size overflow");
    }
    std::vector<std::uint8_t> dst(shortlist.top_k * row_bytes);
    gather_draft_head_rows(shortlist, src_matrix, row_bytes, dst);
    return dst;
}

} // namespace strix::spec
