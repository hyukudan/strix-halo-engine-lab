#pragma once

#include <stdexcept>
#include <array>
#include <atomic>
#include <cstdint>
#include <string_view>
#include "strix/env_flags.hpp"

// Shared small-row IU4 staging plan. The automatic table is measured on gfx1151;
// force measures every legal group for qualification.
namespace strix::core::iu4_rows {

struct Iu4Plan { unsigned S, GC; };
enum class RowReduction { legacy, canonical };
// Default canonical: S and GC do not depend on the row count, so every wave sums the same K groups in the same order
// at 1..8 rows and a speculative verify window computes each row with the bits of the one-row decode step (MTP ids ==
// plain ids). legacy (GC follows the row bucket) stays available explicitly; its bits change with the row count.
inline RowReduction parse_row_reduction(std::string_view value) {
    if (value.empty() || value == "canonical") return RowReduction::canonical;
    if (value == "legacy") return RowReduction::legacy;
    throw std::invalid_argument("STRIX_IU4_ROW_REDUCTION must be legacy or canonical");
}
constexpr std::string_view row_reduction_name(RowReduction policy) {
    return policy == RowReduction::canonical ? "canonical" : "legacy";
}
constexpr std::string_view row_reduction_contract(RowReduction policy) {
    return policy == RowReduction::canonical ? "iu4-g64g96-gc32-v1" : "iu4-row-buckets-v1";
}
struct RowReductionResolution {
    RowReduction requested = RowReduction::canonical;
    RowReduction effective = RowReduction::legacy;  // inactive (native weights): no IU4 launch at all
    bool active = false;
};
inline RowReductionResolution resolve_row_reduction(bool active, std::string_view value) {
    const auto requested = parse_row_reduction(value);
    return {requested, active ? requested : RowReduction::legacy, active};
}
// K / 64 groups with an instantiated plan. 16 / 48 (K 1024 / 3072: MLA query up / gate projections of a 3072-wide model)
// keep one plan for every row count, like 32 / 40, so the row bits never depend on the window.
constexpr bool supports_groups(unsigned groups) {
    return groups == 16U || groups == 32U || groups == 40U || groups == 48U || groups == 64U || groups == 96U ||
           groups == 128U || groups == 144U;
}
enum class SingleDecodePolicy { split, automatic, force };
inline SingleDecodePolicy parse_single_decode_policy(std::string_view value) {
    if (value == "0") return SingleDecodePolicy::split;
    if (value.empty() || value == "1" || value == "auto") return SingleDecodePolicy::automatic;
    if (value == "force") return SingleDecodePolicy::force;
    throw std::invalid_argument("STRIX_IU4_R8_SINGLE_DECODE must be 0, 1, auto, or force");
}
constexpr std::string_view single_decode_policy_name(SingleDecodePolicy policy) {
    return policy == SingleDecodePolicy::split ? "split" : policy == SingleDecodePolicy::force ? "force" : "auto";
}
struct SingleDecodeResolution {
    SingleDecodePolicy requested = SingleDecodePolicy::automatic;
    SingleDecodePolicy effective = SingleDecodePolicy::split;
    std::string_view reason = "native-weights";
};
inline SingleDecodeResolution resolve_single_decode_policy(bool active, std::string_view value) {
    const auto requested = parse_single_decode_policy(value);
    const auto effective = active ? requested : SingleDecodePolicy::split;
    return {requested, effective, !active ? "native-weights" : effective == SingleDecodePolicy::split ? "explicit-off" :
        effective == SingleDecodePolicy::force ? "diagnostic-force" : "measured-g96-r7-r8-n2560"};
}

struct ExecutionPolicy {
    SingleDecodePolicy single_decode = SingleDecodePolicy::automatic;
    RowReduction reduction = RowReduction::canonical;
    bool rotated_a8 = false;
};
inline std::atomic<std::uint64_t> single_decode_launches{0};
namespace detail {
inline ExecutionPolicy& execution_policy_storage(const ExecutionPolicy* resolved = nullptr) {
    // Standalone callers resolve once; engines install their resolved startup
    // policy before launching any workers. No environment bookkeeping at dispatch.
    static ExecutionPolicy policy = [resolved] {
        if (resolved) return *resolved;
        const char* single = envcfg::text("STRIX_IU4_R8_SINGLE_DECODE");
        const char* reduction = envcfg::text("STRIX_IU4_ROW_REDUCTION");
        return ExecutionPolicy{parse_single_decode_policy(single ? single : ""),
                               parse_row_reduction(reduction ? reduction : "")};
    }();
    return policy;
}
}  // namespace detail
inline const ExecutionPolicy& execution_policy() { return detail::execution_policy_storage(); }
// Startup only, before workers exist. Diagnostics may reinstall only between
// synchronized runs. The plan is immutable for the lifetime of an execution.
inline void configure_execution_policy(ExecutionPolicy policy) {
    detail::execution_policy_storage(&policy) = policy;
}
constexpr Iu4Plan iu4_plan(unsigned rows, unsigned groups, RowReduction reduction = RowReduction::legacy) {
    if (groups == 16U) return {4U, 16U};
    if (groups == 32U) return {4U, 32U};
    if (groups == 40U) return {4U, 40U};
    // Use 24-group passes for G48 and G144: one 48-group pass would stage 8 x 3072 FP16 = 48 KiB at rows 7-8 (budget 40 KiB).
    if (groups == 48U || groups == 144U) return {4U, 24U};
    if (groups == 128U) return {8U, 32U};
    if (reduction == RowReduction::canonical) return {8U, 32U};
    if (groups == 64U) return rows >= 6U ? Iu4Plan{8U, 32U} : Iu4Plan{8U, 64U};
    return rows >= 4U ? Iu4Plan{8U, 32U} : Iu4Plan{8U, 96U};
}
// The rotated A8 trait runs the canonical plan with whole 256-input blocks, at least one per wave and pass. A launcher
// instantiates the legacy-tagged plan whenever both plans coincide, so admission keys on the executed plan, never on the
// reduction tag: otherwise A8 would run at some row buckets of a width and not at others.
constexpr bool rotated_a8_runs(unsigned rows, unsigned groups, RowReduction instantiated) {
    const Iu4Plan run = iu4_plan(rows, groups, instantiated);
    const Iu4Plan canonical = iu4_plan(rows, groups, RowReduction::canonical);
    return run.S == canonical.S && run.GC == canonical.GC && canonical.GC % 4U == 0U && canonical.GC >= 4U * canonical.S;
}
constexpr bool staged_single_decode_admitted(unsigned rows, unsigned groups) {
    if (rows < 7U || rows > 8U) return false;
    const auto p = iu4_plan(rows, groups);
    constexpr unsigned lds_bytes = 64U * 1024U;
    const unsigned old_bytes = rows * p.GC * 128U;
    const unsigned new_bytes = old_bytes + rows * 32U * p.S * 8U;
    return old_bytes <= lds_bytes && new_bytes <= lds_bytes &&
           lds_bytes / old_bytes == lds_bytes / new_bytes;
}
// Cold and warm, direct and producer-A8 activations all win at this shape;
// keeping the LDS block count alone selected the losing G40 regime instead.
constexpr bool measured_single_decode_admitted(unsigned rows, unsigned groups, unsigned outputs) {
    return (rows == 7U || rows == 8U) && groups == 96U && outputs == 2560U;
}
constexpr bool gfx1151_wave32(std::string_view arch, unsigned wave_size) {
    return wave_size == 32U && (arch == "gfx1151" || arch.starts_with("gfx1151:"));
}
constexpr bool measured_single_decode_device(std::string_view arch, unsigned wave_size) {
    return gfx1151_wave32(arch, wave_size);
}
// force is diagnostic: measure every legal group before qualifying a crossover.
constexpr bool single_decode_applies(unsigned rows, unsigned groups, SingleDecodePolicy policy, unsigned outputs,
                                    bool device_qualified) {
    if (rows < 7U || rows > 8U || !supports_groups(groups)) return false;
    return policy == SingleDecodePolicy::force ||
           (policy == SingleDecodePolicy::automatic && device_qualified && measured_single_decode_admitted(rows, groups, outputs));
}
constexpr unsigned packed_loads(unsigned rows, unsigned groups, SingleDecodePolicy policy, unsigned outputs, bool device_qualified) {
    return rows >= 7U && !single_decode_applies(rows, groups, policy, outputs, device_qualified) ? 2U : 1U;
}

// Segments of one launch split by copy: bit m of `copied` is set when segment m has an INT4 copy. A partly copied launch
// (a verify window grouping GDN qkv / z with the uncopied Q8_0 beta / alpha) runs the copied segments on INT4 and the
// rest on Q8_0, each list in segment order. Every INT4 block and every Q8_0 output reads only its own segment, so an
// output keeps the bits of a launch of its segment alone (the plain one-row step launches qkv and z that way).
inline constexpr unsigned kMaxSplitSegments = 8U;
struct SegmentSplit {
    std::array<unsigned, kMaxSplitSegments> copied{}, rest{};
    unsigned copied_count = 0U, rest_count = 0U;
    constexpr bool partial() const { return copied_count != 0U && rest_count != 0U; }
};
constexpr SegmentSplit split_segments(unsigned count, unsigned copied) {
    if (count > kMaxSplitSegments) throw std::invalid_argument("iu4 segment split: too many segments");
    SegmentSplit split{};
    for (unsigned m = 0U; m < count; ++m) {
        if ((copied >> m) & 1U) split.copied[split.copied_count++] = m;
        else split.rest[split.rest_count++] = m;
    }
    return split;
}
// Output boundaries of the launch restricted to segments order[0..count): out[0] = 0, out[i + 1] = out[i] + the
// outputs of segment order[i]. Output j of sub-segment i is row j - out[i] of original segment order[i].
template <class Index>
constexpr void subset_first(const Index* first, const unsigned* order, unsigned count, Index* out) {
    out[0] = 0;
    for (unsigned i = 0U; i < count; ++i) out[i + 1U] = static_cast<Index>(out[i] + (first[order[i] + 1U] - first[order[i]]));
}

}  // namespace strix::core::iu4_rows
