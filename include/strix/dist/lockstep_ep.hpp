#pragma once
#include "strix/dist/cooperative_decode.hpp"
#include "strix/pair/int8_g256_wire.hpp"

namespace strix::dist::lockstep {
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_LOCKSTEP_HD __host__ __device__
#else
#define STRIX_LOCKSTEP_HD
#endif

enum class WireMode : unsigned { exact_slots, fast_fp32_reduce, fast_bf16_reduce, int8_g256 };

// The per-row cut is a new numerical identity for the reduced wires.
// EXACT reconstructs the native sum independent of physical slot order.
constexpr const char* wire_identity(WireMode mode, bool row_cuts) noexcept {
    if (mode == WireMode::exact_slots) return "exact_slots@1";
    if (mode == WireMode::fast_fp32_reduce)
        return row_cuts ? "fast_fp32_reduce@2" : "fast_fp32_reduce@1";
    if (mode == WireMode::int8_g256) return row_cuts ? "int8_g256@2" : "int8_g256@1";
    return row_cuts ? "fast_bf16_reduce@2" : "fast_bf16_reduce@1";
}

// A whole expert contributes at most one assignment per row. Rounding
// the midpoint to the nearer boundary costs at most half that many slots.
STRIX_LOCKSTEP_HD constexpr unsigned exact_slot_cap(unsigned rows, unsigned top_k,
                                                    unsigned delta_assign = 0) noexcept {
    return rows * (top_k + 1U) / 2U + delta_assign;
}
STRIX_LOCKSTEP_HD constexpr std::size_t aligned_bytes(std::size_t bytes) noexcept {
    return (bytes + 63U) & ~std::size_t{63};
}
STRIX_LOCKSTEP_HD constexpr std::size_t rounded_slot_bytes(unsigned rows, unsigned width, unsigned top_k) noexcept {
    return aligned_bytes(4U + std::size_t{exact_slot_cap(rows, top_k)} * width * sizeof(std::uint16_t));
}
// The split greedy head owns fixed vocabulary halves: rank 0 the lower
// floor(V/2) ids, rank 1 the rest. Both ranks merge by score, then id.
STRIX_LOCKSTEP_HD constexpr coop::Slice head_slice(unsigned vocabulary, unsigned rank) noexcept {
    const unsigned left = vocabulary / 2U;
    return rank ? coop::Slice{left, vocabulary - left} : coop::Slice{0U, left};
}
STRIX_LOCKSTEP_HD constexpr std::size_t head_bytes(unsigned rows) noexcept {
    return aligned_bytes(rows * sizeof(coop::Candidate));
}
// Per proposal, one 64-bit ticket and K (logit, global token) pairs.
STRIX_LOCKSTEP_HD constexpr std::size_t draft_bytes(unsigned rows, unsigned support) noexcept {
    return aligned_bytes(std::size_t{rows} * (support + 1U) * sizeof(std::uint64_t));
}
STRIX_LOCKSTEP_HD constexpr std::size_t wire_bytes(WireMode mode, unsigned rows, std::size_t hidden,
                                                  unsigned top_k, unsigned delta_assign = 0) noexcept {
    if (mode == WireMode::exact_slots)
        return aligned_bytes(4U + exact_slot_cap(rows, top_k, delta_assign) * hidden * sizeof(float));
    if (mode == WireMode::int8_g256)
        return aligned_bytes(pair::int8_g256_wire::wire_bytes(rows * hidden));
    return aligned_bytes(rows * hidden * (mode == WireMode::fast_fp32_reduce ? 4U : 2U));
}

// For the expert straddling the midpoint, choose the smaller peak load.
// A tie goes to the lower boundary on both ranks.
STRIX_LOCKSTEP_HD constexpr bool left_of_cut(unsigned base, unsigned count, unsigned total,
                                             unsigned delta_assign) noexcept {
    return 2U * base + count + delta_assign < total;
}
// Alternative EXACT cut. Each tile reads a bank once, whether it serves
// one row or several. Among whole-expert prefixes fitting both images,
// minimize peak tiles, then peak assignments. Prefer the larger prefix
// on a tie. A single block-wide max picks both offsets on both ranks.
// At most 256 assignments and 16 rows. The capacity bound makes the
// absolute assignment difference at most 16.
struct TileCut {
    STRIX_LOCKSTEP_HD static constexpr unsigned offer(unsigned end, unsigned tiles, unsigned total,
                                                       unsigned touched, unsigned capacity) noexcept {
        if (end > capacity || total - end > capacity) return 0U;
        const auto score = tiles < touched - tiles ? tiles : touched - tiles;
        const auto delta = end * 2U < total ? total - end * 2U : end * 2U - total;
        return (score << 23U) | ((31U - delta) << 18U) | (tiles << 9U) | end;
    }
    STRIX_LOCKSTEP_HD static constexpr unsigned left(unsigned value) noexcept { return value & 511U; }
    STRIX_LOCKSTEP_HD static constexpr unsigned cut(unsigned value) noexcept { return (value >> 9U) & 511U; }
};
STRIX_LOCKSTEP_HD constexpr unsigned owner_slot(unsigned flat, unsigned left) noexcept {
    return flat < left ? flat : 65536U + flat - left;
}
template<class T>
STRIX_LOCKSTEP_HD constexpr const T* rank_part(unsigned owner, unsigned rank, const T* local, const T* peer) noexcept {
    return owner == rank ? local : peer;
}
STRIX_LOCKSTEP_HD constexpr std::uint32_t fnv1a_32(const unsigned char* data, std::size_t bytes) noexcept {
    std::uint32_t hash = 2166136261U;
    for (std::size_t i = 0; i < bytes; ++i) hash = (hash ^ data[i]) * 16777619U;
    return hash;
}
STRIX_LOCKSTEP_HD constexpr std::uint64_t ticket(std::uint64_t step, std::uint32_t hash) noexcept {
    return (step << 32U) | hash;
}
STRIX_LOCKSTEP_HD constexpr coop::Candidate winner(coop::Candidate a, coop::Candidate b) noexcept {
    return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}
// Merged greedy-row status: zero is a valid selection; any nonzero bit fails the row. The bits name the cause so a
// failure can tell a rank's non-finite logits from a ticket (step or hidden-digest) drift between the ranks.
inline constexpr unsigned kMergeRank0NonFinite = 1U, kMergeRank1NonFinite = 2U, kMergeTicketDrift = 4U;
STRIX_LOCKSTEP_HD constexpr unsigned merge_status(coop::Candidate a, coop::Candidate b,
                                                  std::uint32_t non_finite) noexcept {
    return (a.id == non_finite ? kMergeRank0NonFinite : 0U) | (b.id == non_finite ? kMergeRank1NonFinite : 0U) |
           (a.ticket != b.ticket ? kMergeTicketDrift : 0U);
}
#undef STRIX_LOCKSTEP_HD
} // namespace strix::dist::lockstep
