#pragma once
// Launch plan of one recorded GPU-direct exchange (replay binding, src/dist/gpu_direct_replay.inc): how many
// workgroups each direction uses and whether the scatter and the gather run as one launch.
//
// The incumbent records two launches per exchange: the scatter (message -> TX slots, checksum, header, `produced`)
// and the gather (bounded acquire of the peer's sequence, RX slots -> message, header check). When nothing runs
// between them (no `independent` work) and the message and destination do not overlap, the fused form records one
// launch in which every workgroup stores its TX share and then loads its RX share. The words, checksums, headers and
// failure codes are those of the two-launch form; only the launch count changes (one dependent graph node fewer per
// exchange). A workgroup waiting for the peer needs every TX share stored first, so the fused form is admitted only
// for grids that are co-resident on the device: at most `fused_limit` workgroups (the host passes the compute-unit
// count; 0 keeps the two-launch form). SDK-free so host tests can check the rule.
#include <cstddef>
#include <cstdint>

namespace strix::dist {

inline constexpr unsigned gpu_direct_copy_threads = 256U;   // threads per workgroup of the exchange kernels
inline constexpr unsigned gpu_direct_copy_max_blocks = 256U; // workgroups per part, upper bound

// Word i of a message contributes (w ^ golden(i)) * (2i + 1) to the in-band checksum: order independent (any grid
// and any workgroup order sum to the same value), sensitive to shifts.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr unsigned long long gpu_direct_mix(unsigned w, unsigned long long i) {
    return static_cast<unsigned long long>(w ^ static_cast<unsigned>(i * 0x9E3779B1ULL)) * (2ULL * i + 1ULL);
}

struct GpuDirectPairPlan {
    unsigned blocks = 0;    // workgroups per part (grid x); the grid is blocks x parts for both directions
    unsigned launches = 0;  // 2 = scatter + gather, 1 = fused
    [[nodiscard]] constexpr bool fused() const noexcept { return launches == 1U; }
    [[nodiscard]] constexpr unsigned workgroups(unsigned parts) const noexcept { return blocks * parts; }
};

// `largest`: bytes of the largest part (16-byte vector parts on the replay path). `overlap`: the source and the
// destination share bytes (the fused gather could then overwrite words another workgroup has not scattered yet).
[[nodiscard]] constexpr GpuDirectPairPlan gpu_direct_pair_plan(std::size_t largest, unsigned parts, bool independent,
                                                               bool overlap, unsigned fused_limit) noexcept {
    constexpr std::size_t per_block = 16U * gpu_direct_copy_threads;
    std::size_t want = (largest + per_block - 1U) / per_block;
    want = want < 1U ? 1U : want > gpu_direct_copy_max_blocks ? gpu_direct_copy_max_blocks : want;
    const auto blocks = static_cast<unsigned>(want);
    const bool fused = !independent && !overlap && parts != 0U && fused_limit != 0U &&
                       static_cast<std::uint64_t>(blocks) * parts <= fused_limit;
    return {blocks, fused ? 1U : 2U};
}

// Whether [a, a + bytes) and [b, b + bytes) share a byte.
[[nodiscard]] inline bool gpu_direct_ranges_overlap(const void* a, const void* b, std::size_t bytes) noexcept {
    const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
    return bytes != 0U && x < y + bytes && y < x + bytes;
}

}  // namespace strix::dist
