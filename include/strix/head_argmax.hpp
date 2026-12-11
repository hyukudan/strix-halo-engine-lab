#pragma once
// Greedy head pick, the one contract every backend body implements (CUDA: src/cuda/core/head_argmax.cuh).
// Pick = first maximum over the FINITE logits of a span (lowest index on ties, +0 == -0) plus the count of non-finite
// logits skipped. Each engine maps a Pick to its own output words (an adapter), never to a different rule.
// merge() is associative and commutative, so the pick does not depend on how the span is cut into chunks: the chunk
// count is launch geometry, never numerics (tests/head_argmax_tests.cpp proves it on planted ties).
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_HEAD_ARGMAX_HD __host__ __device__
#else
#define STRIX_HEAD_ARGMAX_HD
#endif

namespace strix::head_argmax {

inline constexpr std::uint32_t kNone = 0xffffffffU;

struct Pick {
    float value = 0.0F;          // unspecified (0) when index == kNone
    std::uint32_t index = kNone;  // global index (first_index + position); kNone: no finite logit
    std::uint32_t nonfinite = 0;  // non-finite logits skipped
};
static_assert(sizeof(Pick) == 12, "Pick is three 32-bit words");

// Ordered floating-point comparison for callers that own candidate validity.
// NaN compares false, and both zeros compare equal.
STRIX_HEAD_ARGMAX_HD inline bool ordered_better(float v, std::uint32_t i, float bv, std::uint32_t bi) {
    return v > bv || (v == bv && i < bi);
}

// true when candidate (v, i) beats (bv, bi).
STRIX_HEAD_ARGMAX_HD inline bool better(float v, std::uint32_t i, float bv, std::uint32_t bi) {
    if (i == kNone) return false;
    if (bi == kNone) return true;
    return ordered_better(v, i, bv, bi);
}

STRIX_HEAD_ARGMAX_HD inline Pick merge(Pick a, const Pick& b) {
    const std::uint32_t skipped = a.nonfinite + b.nonfinite;
    if (better(b.value, b.index, a.value, a.index)) a = b;
    a.nonfinite = skipped;
    return a;
}

// Host reference over one span.
inline Pick reference(std::span<const float> logits, std::uint32_t first_index = 0) {
    Pick p;
    for (std::size_t j = 0; j < logits.size(); ++j) {
        const float v = logits[j];
        const auto i = static_cast<std::uint32_t>(first_index + j);
        if (!std::isfinite(v)) ++p.nonfinite;
        else if (better(v, i, p.value, p.index)) { p.value = v; p.index = i; }
    }
    return p;
}

// Runner-up trait (top-2): the first pick plus the second in the same total order (value desc, index asc) over the
// finite logits of the span. first is exactly the Pick of the top-1 contract (same comparisons), so a top-2 run emits
// the top-1 id bitwise. merge2() is associative and commutative for picks of disjoint spans (distinct indices).
struct Pick2 {
    Pick first;
    float value2 = 0.0F;           // unspecified (0) when index2 == kNone
    std::uint32_t index2 = kNone;  // runner-up global index; kNone: fewer than two finite logits
};
static_assert(sizeof(Pick2) == 20, "Pick2 is five 32-bit words");
// Only the final reply is compact. A rejected row carries kNone and the
// non-finite count in place of its two ids. Never rank a partial reply.
struct CompactPick2 {
    std::uint32_t first, second;
    float z1, z2;
};
static_assert(sizeof(CompactPick2) == 16);
inline constexpr float kMissingScore = -std::numeric_limits<float>::infinity();
STRIX_HEAD_ARGMAX_HD inline CompactPick2 compact_pick2(const Pick2& p) {
    if (p.first.nonfinite || p.first.index == kNone) return {kNone, p.first.nonfinite, 0.0F, 0.0F};
    // A one-token vocabulary has the same empty second slot as the host scan.
    if (p.index2 == kNone) return {p.first.index, 0U, p.first.value, kMissingScore};
    return {p.first.index, p.index2, p.first.value, p.value2};
}

// HIP supplies its integer key comparison to preserve subnormals even in
// denormal-flushing mode. The selection and merge stay common to both bodies.
struct PickOrder {
    STRIX_HEAD_ARGMAX_HD bool operator()(float v, std::uint32_t i, float bv, std::uint32_t bi) const {
        return better(v, i, bv, bi);
    }
};
// Integer order key of a finite logit, the same map as strix::argmax::key
// (hip_argmax_core.hpp): both zeros share one key, and subnormals keep their
// order whatever the device denormal mode. Host-visible so the host tests
// check the exact comparator the HIP top-2 kernels use.
STRIX_HEAD_ARGMAX_HD constexpr std::uint32_t order_key(std::uint32_t bits) {
    if ((bits & 0x7fffffffU) == 0U) bits = 0U;
    return (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
}
STRIX_HEAD_ARGMAX_HD inline std::uint32_t float_bits(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(std::uint32_t, v);  // needs no HIP header before this one
#elif defined(__CUDA_ARCH__)
    return __float_as_uint(v);
#else
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
#endif
}
// HIP top-2 order: (v, i) beats (bv, bi) when its key is larger, or keys are
// equal and its index is lower. An empty slot (bi == kNone) always loses.
// Callers pass finite candidates only (merge2 / push2 never rank kNone).
struct KeyOrder {
    STRIX_HEAD_ARGMAX_HD bool operator()(float v, std::uint32_t i, float bv, std::uint32_t bi) const {
        if (bi == kNone) return true;
        const std::uint32_t k = order_key(float_bits(v));
        const std::uint32_t bk = order_key(float_bits(bv));
        return k > bk || (k == bk && i < bi);
    }
};
// Fold one finite candidate (v, i) into a top-2 pick.
template <class Order = PickOrder>
STRIX_HEAD_ARGMAX_HD inline void push2(Pick2& p, float v, std::uint32_t i, Order order = {}) {
    if (order(v, i, p.first.value, p.first.index)) {
        p.value2 = p.first.value;
        p.index2 = p.first.index;
        p.first.value = v;
        p.first.index = i;
    } else if (order(v, i, p.value2, p.index2)) {
        p.value2 = v;
        p.index2 = i;
    }
}
template <class Order = PickOrder>
STRIX_HEAD_ARGMAX_HD inline Pick2 merge2(Pick2 a, const Pick2& b, Order order = {}) {
    const std::uint32_t skipped = a.first.nonfinite + b.first.nonfinite;
    if (b.first.index != kNone) push2(a, b.first.value, b.first.index, order);
    if (b.index2 != kNone) push2(a, b.value2, b.index2, order);
    a.first.nonfinite = skipped;
    return a;
}
// Host reference over one span (top-2).
inline Pick2 reference2(std::span<const float> logits, std::uint32_t first_index = 0) {
    Pick2 p;
    for (std::size_t j = 0; j < logits.size(); ++j) {
        const float v = logits[j];
        const auto i = static_cast<std::uint32_t>(first_index + j);
        if (!std::isfinite(v)) ++p.first.nonfinite;
        else push2(p, v, i);
    }
    return p;
}

// `rows` rows of `count` logits, one row every `stride` floats (stride >= count, e.g. the padded pitch of
// strix/logit_rows.hpp that keeps every row 16-byte aligned), all inside a span of `elements` floats.
constexpr bool strided_rows_fit(std::size_t elements, std::size_t rows, std::size_t stride, std::size_t count) {
    return rows != 0U && count != 0U && stride >= count && elements >= count &&
           (elements - count) / stride >= rows - 1U;
}

// Launch geometry: chunks per row (one partial pick each) and the partial workspace they need.
inline constexpr std::uint32_t kMaxChunks = 128;
[[nodiscard]] constexpr std::uint32_t default_chunks(std::uint64_t count) {
    const std::uint64_t c = count / 1024U;
    return c < 1U ? 1U : (c > kMaxChunks ? kMaxChunks : static_cast<std::uint32_t>(c));
}
[[nodiscard]] constexpr std::size_t workspace_bytes(std::uint32_t rows, std::uint32_t chunks = kMaxChunks) {
    return std::size_t{rows} * chunks * sizeof(Pick);
}
[[nodiscard]] constexpr std::size_t workspace2_bytes(std::uint32_t rows, std::uint32_t chunks = kMaxChunks) {
    return std::size_t{rows} * chunks * sizeof(Pick2);
}
// Chunk c of `chunks` covers [lo, hi) of a row of `count` logits (the device body uses the same cut).
STRIX_HEAD_ARGMAX_HD inline void chunk_range(std::uint32_t count, std::uint32_t chunks, std::uint32_t c, std::uint32_t& lo,
                                             std::uint32_t& hi) {
    const std::uint32_t per = (count + chunks - 1U) / chunks;
    const std::uint64_t l = std::uint64_t{c} * per, h = l + per;
    lo = static_cast<std::uint32_t>(l < count ? l : count);
    hi = static_cast<std::uint32_t>(h < count ? h : count);
}

// Split-vocabulary pair (rank 0 owns the lower ids; MiniMax / GLM transfer form): per row each rank sends one PairWord,
// its Pick's value bits and global index, or index kNone when its half saw a non-finite logit (or no finite one). Both
// ranks then compute the same pair_pick: kNone (the row fails on BOTH ranks, after the exchange) when either word is
// kNone, else merge() of the two, so rank 0 wins ties. Host form of the device candidate / pick kernels of
// src/xport/channel_impl.hip (argmax_candidate_kernel, argmax_pick_kernel), which implement the same rule.
struct PairWord {
    std::uint32_t value_bits = 0;
    std::uint32_t index = kNone;
};
static_assert(sizeof(PairWord) == 8, "PairWord is the 8-byte wire word of one row");
inline PairWord pair_word(const Pick& p) {
    PairWord w;
    std::memcpy(&w.value_bits, &p.value, sizeof(float));
    w.index = p.nonfinite != 0U ? kNone : p.index;
    return w;
}
inline std::uint32_t pair_pick(const PairWord& c0, const PairWord& c1) {
    if (c0.index == kNone || c1.index == kNone) return kNone;
    Pick p0, p1;
    std::memcpy(&p0.value, &c0.value_bits, sizeof(float));
    std::memcpy(&p1.value, &c1.value_bits, sizeof(float));
    p0.index = c0.index;
    p1.index = c1.index;
    return merge(p0, p1).index;
}

}  // namespace strix::head_argmax
