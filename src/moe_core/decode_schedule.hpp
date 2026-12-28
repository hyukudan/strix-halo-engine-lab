#pragma once
#include <cstddef>
#include <cstdint>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include "strix/env_flags.hpp"
#endif

namespace strix::moe_core {
// Cross-slot unions bind at least two decode windows. The backend supplies
// the capacity of its row table.
[[nodiscard]] constexpr bool decode_cohort_union_rows(std::size_t rows, std::size_t capacity) {
    return rows >= 4U && rows <= capacity;
}

// The routed-expert body a decode cohort union of the float-down profile binds. The WMMA
// window form when the backend admits it for these rows; otherwise the expert-grouped CSR
// body that each chunk owner runs today, whose row tables hold at most csr_capacity rows
// (one read of every touched expert per round instead of one per chunk). none: the union
// is refused and every chunk owner runs its own rows.
enum class DecodeCohortUnionBody : unsigned char { none, wmma_window, csr };
[[nodiscard]] constexpr DecodeCohortUnionBody decode_cohort_float_union_body(
    std::size_t rows, std::size_t csr_capacity, bool wmma_window, bool csr_enabled) {
    if (!decode_cohort_union_rows(rows, csr_capacity)) return DecodeCohortUnionBody::none;
    if (wmma_window) return DecodeCohortUnionBody::wmma_window;
    return csr_enabled ? DecodeCohortUnionBody::csr : DecodeCohortUnionBody::none;
}

inline constexpr unsigned kDecodeDownVectorHalves = 8U;

// Split-K = 1 admission for EXL3/Trellis MoE decode on gfx1151 (40 CUs):
// when the Split-K = 1 grid already fills the device >= 3.2x (128 CTAs on 40 CUs),
// running all library splits sequentially inside one CTA (preserving ascending split
// accumulation order) eliminates FP32 split-partial global roundtrips, split arrival
// atomics, and agent-scope spin-sleeps with bitwise identical outputs.
inline constexpr unsigned kDecodeSplitK1DefaultCus = 40U;
inline constexpr unsigned kDecodeSplitK1MinNum = 16U;
inline constexpr unsigned kDecodeSplitK1MinDen = 5U;  // 16 / 5 = 3.2x

[[nodiscard]] constexpr bool decode_splitk1_fills_device(unsigned splitk1_ctas,
                                                         unsigned compute_units = kDecodeSplitK1DefaultCus) {
    return compute_units > 0U &&
           std::uint64_t{splitk1_ctas} * kDecodeSplitK1MinDen >=
               std::uint64_t{compute_units} * kDecodeSplitK1MinNum;
}

#if defined(__HIPCC__)
inline bool decode_splitk1_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_MOE_EXL3_SPLITK1", true, strix::EnvFlagMatch::exact);
    return on;
}

inline bool decode_wide_down_stage(unsigned rows) {
    // Single-row default-on candidate for the integrated gfx1151 measurement.
    static const bool on = strix::envcfg::flag("STRIX_MOE_EXL3_DOWN_V128", true, strix::EnvFlagMatch::exact);
    return on && rows == 1U;
}

// Copy the materialized FP16 bytes verbatim, to the same LDS offsets as the
// scalar copy. Every thread calls this before the projection's existing barrier.
template <unsigned Threads>
__device__ __forceinline__ bool stage_decode_down_wide([[maybe_unused]] _Float16* stage,
                                                        [[maybe_unused]] const _Float16* input,
                                                        [[maybe_unused]] unsigned width,
                                                        [[maybe_unused]] bool selected) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1151__)
    using Quad = std::uint32_t __attribute__((ext_vector_type(4), may_alias));
    using GlobalQuad = const Quad __attribute__((address_space(1)));
    using LocalQuad = Quad __attribute__((address_space(3)));
    if (selected && width % kDecodeDownVectorHalves == 0U &&
        reinterpret_cast<std::uintptr_t>(input) % alignof(Quad) == 0U) {
        const auto* from = (GlobalQuad*)input;
        auto* to = (LocalQuad*)stage;
        for (unsigned q = threadIdx.x; q < width / kDecodeDownVectorHalves; q += Threads) to[q] = from[q];
        return true;
    }
#endif
    return false;
}
#endif

// A schedule describes arithmetic partitions, not a performance qualification.
template <unsigned GateSplits, unsigned DownSplits, unsigned SplitChannels, unsigned Waves>
struct DecodeSchedule {
    static_assert(GateSplits > 0 && DownSplits > 0);
    static_assert(SplitChannels % 128U == 0 && Waves > 0);
    static constexpr unsigned kGateSplits = GateSplits;
    static constexpr unsigned kDownSplits = DownSplits;
    static constexpr unsigned kSplitChannels = SplitChannels;
    static constexpr unsigned kWaves = Waves;
    static constexpr bool kAscendingSplitSums = true;
    static constexpr bool kHalfMaterializedDownInput = true;
};
// Output frame of the down projection over 256-column groups. Part 0 = every group (the incumbent launch); Part 1 / 2 =
// the first / second half of the groups (a 2-way column split): launch group g owns group g + kFirstGroup and stores
// its columns at row stride Hidden / 2 relative to the half's first column. Element arithmetic and order are Part 0's.
template <unsigned Part, unsigned Hidden, unsigned GroupWidth = 256U>
struct DownFrame {
    static_assert(Part <= 2U && GroupWidth > 0U && Hidden % GroupWidth == 0U);
    static_assert(Part == 0U || Hidden % (2U * GroupWidth) == 0U);
    static constexpr unsigned kGroups = Hidden / GroupWidth;
    static constexpr unsigned kLaunchGroups = Part == 0U ? kGroups : kGroups / 2U;
    static constexpr unsigned kFirstGroup = Part == 2U ? kGroups / 2U : 0U;
    static constexpr unsigned kFirstColumn = kFirstGroup * GroupWidth;
    static constexpr unsigned kRowStride = Part == 0U ? Hidden : Hidden / 2U;
    static constexpr unsigned group(unsigned launch_group) { return launch_group + kFirstGroup; }
    static constexpr std::size_t out_index(unsigned row, unsigned column) {
        return static_cast<std::size_t>(row) * kRowStride + (column - kFirstColumn);
    }
};
}  // namespace strix::moe_core
