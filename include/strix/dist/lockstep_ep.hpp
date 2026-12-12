#pragma once
#include "strix/dist/cooperative_decode.hpp"

namespace strix::dist::lockstep {
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_LOCKSTEP_HD __host__ __device__
#else
#define STRIX_LOCKSTEP_HD
#endif

enum class WireMode : unsigned { exact_slots, fast_fp32_reduce, fast_bf16_reduce };

// A whole expert contributes at most one assignment per row. Rounding
// the midpoint to the nearer boundary costs at most half that many slots.
STRIX_LOCKSTEP_HD constexpr unsigned exact_slot_cap(unsigned rows, unsigned top_k,
                                                    unsigned delta_assign = 0) noexcept {
    return rows * (top_k + 1U) / 2U + delta_assign;
}
STRIX_LOCKSTEP_HD constexpr std::size_t aligned_bytes(std::size_t bytes) noexcept {
    return (bytes + 63U) & ~std::size_t{63};
}
STRIX_LOCKSTEP_HD constexpr std::size_t head_bytes(unsigned rows) noexcept {
    return aligned_bytes(rows * sizeof(coop::Candidate));
}
STRIX_LOCKSTEP_HD constexpr std::size_t wire_bytes(WireMode mode, unsigned rows, std::size_t hidden,
                                                  unsigned top_k, unsigned delta_assign = 0) noexcept {
    if (mode == WireMode::exact_slots)
        return aligned_bytes(4U + exact_slot_cap(rows, top_k, delta_assign) * hidden * sizeof(float));
    return aligned_bytes(rows * hidden * (mode == WireMode::fast_fp32_reduce ? 4U : 2U));
}

// For the expert straddling the midpoint, choose the smaller peak load.
// A tie goes to the lower boundary on both ranks.
STRIX_LOCKSTEP_HD constexpr bool left_of_cut(unsigned base, unsigned count, unsigned total,
                                             unsigned delta_assign) noexcept {
    return 2U * base + count + delta_assign < total;
}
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
#undef STRIX_LOCKSTEP_HD
} // namespace strix::dist::lockstep
