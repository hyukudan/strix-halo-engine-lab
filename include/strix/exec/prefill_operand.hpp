#pragma once
// Engine-neutral tall-prefill operand admission, tier gating, and scratch-sizing policy.
//
// Shared across CUDA, HIP, and host execution engines (header-only, host-only, zero GPU/model includes):
//   - PrefillTier (`exact` vs `fast` / `turbo`):
//       * `exact` NEVER admits bit-changing tall-prefill IMMA (`int4_g128` A8 IMMA MoE, `q8_a8` IMMA
//         dense/head projections, BF16 FlashMLA prefill, or BF16 big-GEMM router) unless explicitly
//         forced via an environment override (`STRIX_PREFILL_IMMA=1` / legacy model alias).
//       * `fast` and `turbo` admit tall-prefill IMMA for non-speculative, non-cohort prefill chunks
//         at or above `min_rows` (default 128), while honoring explicit `=0` rollback overrides.
//   - Tall-prefill-only admission (`!speculative && !cohort && rows >= min_rows`):
//       * Short prefill (`rows < min_rows`), speculative verify passes (`speculative == true`), and
//         multi-slot decode cohorts (`cohort == true`) NEVER receive BM=64 IMMA (even under `fast`/`turbo`
//         or explicit env overrides).
//   - Scratch sizing helpers:
//       * `plan_moe_a8_scratch_alias(...)`: 256-byte aligned non-overlapping layout for aliasing A8 g32
//         MoE SwiGLU activations (`codes`, `deltas`, `sums`) inside an FP32 `act_scratch` buffer.
//       * `plan_prefill_imma_scratch(...)`: workspace element/byte sizing for prefill A8 activations
//         and optional Q8_0 tiled repack scratch.
//   - Per-op geometry & dispatch helpers (`admit_int4_g128_moe_imma`, `admit_q8_a8_imma_linear`,
//     `admit_q8_a8_imma_grouped`, `select_q8_a8_imma_dispatch`).

#include "strix/env_flags.hpp"

#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::exec {

inline constexpr std::uint32_t kPrefillImmaMinRows = 128U;
inline constexpr std::uint32_t kPrefillA8GroupSize = 32U;
inline constexpr std::size_t kPrefillA8ScratchAlign = 256U;
inline constexpr std::size_t kPrefillQ8TiledAlign = 512U;
inline constexpr std::uint32_t kPrefillQ8RawGemmWidthMultiple = 64U;
inline constexpr std::uint32_t kPrefillQ8OutMultiple = 16U;
inline constexpr std::size_t kPrefillQ8BlockBytes = 34U;

// Engine-neutral environment lever names (recorded via strix::envcfg).
inline constexpr std::string_view kEnvPrefillImma = "STRIX_PREFILL_IMMA";
inline constexpr std::string_view kEnvPrefillQ8Imma = "STRIX_PREFILL_Q8_IMMA";
inline constexpr std::string_view kEnvPrefillImmaMinRows = "STRIX_PREFILL_IMMA_MIN_ROWS";

enum class PrefillTier : std::uint8_t {
    exact = 0,
    fast = 1,
    turbo = 2,
};

[[nodiscard]] constexpr std::string_view prefill_tier_name(PrefillTier tier) noexcept {
    switch (tier) {
    case PrefillTier::exact: return "exact";
    case PrefillTier::fast: return "fast";
    case PrefillTier::turbo: return "turbo";
    }
    return "exact";
}

[[nodiscard]] constexpr bool prefill_tier_admits_bit_changing(PrefillTier tier) noexcept {
    return tier == PrefillTier::fast || tier == PrefillTier::turbo;
}

[[nodiscard]] constexpr std::optional<PrefillTier> parse_prefill_tier(std::string_view name) noexcept {
    if (name == "exact" || name == "default" || name == "baseline") return PrefillTier::exact;
    if (name == "fast") return PrefillTier::fast;
    if (name == "turbo") return PrefillTier::turbo;
    return std::nullopt;
}

[[nodiscard]] inline PrefillTier parse_prefill_tier_or_throw(std::string_view name) {
    if (const auto parsed = parse_prefill_tier(name); parsed.has_value()) {
        return *parsed;
    }
    throw std::invalid_argument(
        "unknown prefill profile '" + std::string(name) + "' (expected exact|default|fast|turbo)");
}

struct PrefillOperandOverrides {
    std::optional<bool> imma;
    std::optional<bool> q8_imma;
    std::optional<std::uint32_t> min_rows;
};

struct PrefillEnvNames {
    std::string_view imma = kEnvPrefillImma;
    std::string_view q8_imma = kEnvPrefillQ8Imma;
    std::string_view min_rows = kEnvPrefillImmaMinRows;
    // Optional backwards-compatible model-specific env aliases consulted when the engine-neutral lever is unset.
    std::string_view legacy_imma{};
    std::string_view legacy_q8_imma{};
};

struct PrefillOperandPolicy {
    PrefillTier tier = PrefillTier::exact;
    bool imma_enabled = false;
    bool q8_imma_enabled = false;
    bool imma_forced = false;
    bool q8_imma_forced = false;
    std::uint32_t min_rows = kPrefillImmaMinRows;
};

struct PrefillPassContext {
    std::uint32_t rows = 0U;
    bool speculative = false;
    bool cohort = false;
};

struct PrefillOperandDecision {
    bool tall_prefill = false;
    bool int4_moe_imma = false;
    bool q8_a8_imma = false;
    bool flash_mla_prefill = false;
    bool big_router_gemm = false;
};

[[nodiscard]] constexpr PrefillOperandPolicy resolve_prefill_operand_policy(
    PrefillTier tier,
    const PrefillOperandOverrides& overrides = {}) noexcept {
    PrefillOperandPolicy out{};
    out.tier = tier;
    const bool tier_default = prefill_tier_admits_bit_changing(tier);
    out.imma_enabled = overrides.imma.has_value() ? *overrides.imma : tier_default;
    out.q8_imma_enabled = overrides.q8_imma.has_value() ? *overrides.q8_imma : out.imma_enabled;
    out.imma_forced = overrides.imma.has_value() && *overrides.imma && !tier_default;
    out.q8_imma_forced = overrides.q8_imma.has_value() && *overrides.q8_imma && !tier_default;
    if (overrides.min_rows.has_value() && *overrides.min_rows > 0U) {
        out.min_rows = *overrides.min_rows;
    }
    return out;
}

namespace detail {

[[nodiscard]] inline std::optional<bool> parse_optional_env_bool(
    std::string_view primary_name,
    const char* primary_raw,
    std::string_view legacy_name,
    const char* legacy_raw) {
    if (primary_raw != nullptr && primary_raw[0] != '\0') {
        const std::string key(primary_name);
        return ::strix::envcfg::parse_strict_flag(key.c_str(), primary_raw, false);
    }
    if (!legacy_name.empty() && legacy_raw != nullptr && legacy_raw[0] != '\0') {
        const std::string key(legacy_name);
        return ::strix::envcfg::parse_strict_flag(key.c_str(), legacy_raw, false);
    }
    return std::nullopt;
}

[[nodiscard]] inline std::optional<std::uint32_t> parse_optional_env_u32(
    std::string_view name,
    const char* raw,
    std::uint32_t lo,
    std::uint32_t hi) {
    if (raw == nullptr || raw[0] == '\0') return std::nullopt;
    const std::string key(name);
    if (raw[0] == '-' || std::isspace(static_cast<unsigned char>(raw[0]))) {
        ::strix::detail::env_reject(key.c_str(), raw, "not a positive integer");
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(raw, &end, 10);
    if (end == raw || *end != '\0' || errno == ERANGE) {
        ::strix::detail::env_reject(key.c_str(), raw, "not an integer");
    }
    if (v < static_cast<unsigned long long>(lo) || v > static_cast<unsigned long long>(hi)) {
        ::strix::detail::env_reject(
            key.c_str(), raw, "out of range [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    }
    return static_cast<std::uint32_t>(v);
}

}  // namespace detail

// Resolves PrefillOperandPolicy from a custom lookup callback (unit-test friendly, no process-env mutation).
template <class Lookup>
[[nodiscard]] inline PrefillOperandPolicy resolve_prefill_operand_policy_with_lookup(
    PrefillTier tier,
    Lookup&& lookup,
    const PrefillEnvNames& names = {},
    bool record_envcfg = false) {
    auto fetch = [&](std::string_view name) -> const char* {
        if (name.empty()) return nullptr;
        const std::string key(name);
        return lookup(key.c_str());
    };

    const char* raw_imma = fetch(names.imma);
    const char* raw_legacy_imma = fetch(names.legacy_imma);
    const char* raw_q8 = fetch(names.q8_imma);
    const char* raw_legacy_q8 = fetch(names.legacy_q8_imma);
    const char* raw_min_rows = fetch(names.min_rows);

    PrefillOperandOverrides ov{};
    ov.imma = detail::parse_optional_env_bool(names.imma, raw_imma, names.legacy_imma, raw_legacy_imma);
    ov.q8_imma = detail::parse_optional_env_bool(names.q8_imma, raw_q8, names.legacy_q8_imma, raw_legacy_q8);
    ov.min_rows = detail::parse_optional_env_u32(names.min_rows, raw_min_rows, 9U, 65536U);

    const PrefillOperandPolicy resolved = resolve_prefill_operand_policy(tier, ov);

    if (record_envcfg) {
        if (!names.imma.empty()) {
            const std::string key(names.imma);
            ::strix::envcfg::record(key.c_str(), (raw_imma && raw_imma[0] != '\0') ? raw_imma : nullptr,
                                    resolved.imma_enabled ? "1" : "0");
        }
        if (!names.legacy_imma.empty() && raw_legacy_imma != nullptr && raw_legacy_imma[0] != '\0') {
            const std::string key(names.legacy_imma);
            ::strix::envcfg::record(key.c_str(), raw_legacy_imma, resolved.imma_enabled ? "1" : "0");
        }
        if (!names.q8_imma.empty()) {
            const std::string key(names.q8_imma);
            ::strix::envcfg::record(key.c_str(), (raw_q8 && raw_q8[0] != '\0') ? raw_q8 : nullptr,
                                    resolved.q8_imma_enabled ? "1" : "0");
        }
        if (!names.legacy_q8_imma.empty() && raw_legacy_q8 != nullptr && raw_legacy_q8[0] != '\0') {
            const std::string key(names.legacy_q8_imma);
            ::strix::envcfg::record(key.c_str(), raw_legacy_q8, resolved.q8_imma_enabled ? "1" : "0");
        }
        if (!names.min_rows.empty()) {
            const std::string key(names.min_rows);
            ::strix::envcfg::record(key.c_str(), (raw_min_rows && raw_min_rows[0] != '\0') ? raw_min_rows : nullptr,
                                    std::to_string(resolved.min_rows));
        }
    }
    return resolved;
}

// Resolves PrefillOperandPolicy from the process environment (via strix::envcfg, zero raw getenv).
[[nodiscard]] inline PrefillOperandPolicy resolve_prefill_operand_policy_from_env(
    PrefillTier tier,
    const PrefillEnvNames& names = {}) {
    return resolve_prefill_operand_policy_with_lookup(
        tier,
        [](const char* name) noexcept -> const char* { return ::strix::envcfg::lookup_unrecorded(name); },
        names,
        /*record_envcfg=*/true);
}

// Tall-prefill-only admission: speculative passes and decode cohorts NEVER admit BM=64 IMMA or Q8 IMMA.
[[nodiscard]] constexpr PrefillOperandDecision admit_prefill_operands(
    const PrefillOperandPolicy& policy,
    const PrefillPassContext& pass) noexcept {
    PrefillOperandDecision out{};
    out.tall_prefill = !pass.speculative && !pass.cohort && (pass.rows >= policy.min_rows);
    if (!out.tall_prefill) return out;
    out.int4_moe_imma = policy.imma_enabled;
    out.q8_a8_imma = policy.q8_imma_enabled;
    out.flash_mla_prefill = policy.imma_enabled;
    out.big_router_gemm = policy.imma_enabled;
    return out;
}

// Whether workspace allocation needs prefill A8/Q8 IMMA scratch for a given chunk ceiling.
[[nodiscard]] constexpr bool prefill_operand_needs_scratch(
    const PrefillOperandPolicy& policy,
    std::uint32_t max_chunk_rows) noexcept {
    return (policy.imma_enabled || policy.q8_imma_enabled) && (max_chunk_rows >= policy.min_rows);
}

namespace detail {
[[nodiscard]] constexpr bool checked_mul(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (a != 0U && b > (std::numeric_limits<std::size_t>::max() / a)) return false;
    out = a * b;
    return true;
}
[[nodiscard]] constexpr bool checked_add(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (b > (std::numeric_limits<std::size_t>::max() - a)) return false;
    out = a + b;
    return true;
}
[[nodiscard]] constexpr bool checked_align_up(std::size_t bytes, std::size_t alignment, std::size_t& out) noexcept {
    if (alignment <= 1U) {
        out = bytes;
        return true;
    }
    const std::size_t rem = bytes % alignment;
    if (rem == 0U) {
        out = bytes;
        return true;
    }
    return checked_add(bytes, alignment - rem, out);
}
}  // namespace detail

[[nodiscard]] constexpr std::size_t align_up_bytes(std::size_t bytes, std::size_t alignment) noexcept {
    std::size_t out = 0U;
    return detail::checked_align_up(bytes, alignment, out) ? out : std::numeric_limits<std::size_t>::max();
}

// Byte offsets for aliasing A8 g32 MoE SwiGLU activation buffers (`codes`, `deltas`, `sums`)
// inside an FP32 `act_scratch` buffer with `alignment`-byte (default 256 B) non-overlapping sub-regions.
struct MoeA8ScratchAliasLayout {
    std::size_t codes_offset = 0U;   // int8_t[rows * top_k * intermediate]
    std::size_t deltas_offset = 0U;  // float[rows * top_k * (intermediate / 32)]
    std::size_t sums_offset = 0U;    // int32_t[rows * top_k * (intermediate / 32)]
    std::size_t total_bytes = 0U;
    bool valid = false;

    [[nodiscard]] constexpr bool fits(std::size_t available_bytes) const noexcept {
        return valid && total_bytes <= available_bytes;
    }
};

[[nodiscard]] constexpr MoeA8ScratchAliasLayout plan_moe_a8_scratch_alias(
    std::uint32_t rows,
    std::uint32_t top_k,
    std::uint32_t intermediate,
    std::size_t alignment = kPrefillA8ScratchAlign) noexcept {
    MoeA8ScratchAliasLayout out{};
    if (rows == 0U || top_k == 0U || intermediate == 0U || (intermediate % kPrefillA8GroupSize) != 0U) {
        return out;
    }
    if (alignment < alignof(float) || (alignment & (alignment - 1U)) != 0U) {
        return out;
    }
    std::size_t assign = 0U, codes_raw = 0U, codes_bytes = 0U;
    std::size_t groups = 0U, deltas_raw = 0U, deltas_bytes = 0U;
    std::size_t sums_raw = 0U, sums_bytes = 0U, sums_off = 0U, total = 0U;
    if (!detail::checked_mul(rows, top_k, assign) ||
        !detail::checked_mul(assign, intermediate, codes_raw) ||
        !detail::checked_align_up(codes_raw, alignment, codes_bytes) ||
        !detail::checked_mul(assign, intermediate / kPrefillA8GroupSize, groups) ||
        !detail::checked_mul(groups, sizeof(float), deltas_raw) ||
        !detail::checked_align_up(deltas_raw, alignment, deltas_bytes) ||
        !detail::checked_mul(groups, sizeof(std::int32_t), sums_raw) ||
        !detail::checked_align_up(sums_raw, alignment, sums_bytes) ||
        !detail::checked_add(codes_bytes, deltas_bytes, sums_off) ||
        !detail::checked_add(sums_off, sums_bytes, total)) {
        return out;
    }
    out.codes_offset = 0U;
    out.deltas_offset = codes_bytes;
    out.sums_offset = sums_off;
    out.total_bytes = total;
    out.valid = true;
    return out;
}

// Element counts and byte total for prefill A8 activation scratch + optional Q8_0 tiled repack scratch.
struct PrefillImmaScratchPlan {
    std::size_t a8_max_elems = 0U;
    std::size_t a8_groups = 0U;
    std::size_t q8_tiled_elems = 0U;
    std::size_t q8_tiled_groups = 0U;
    std::size_t total_bytes = 0U;
};

[[nodiscard]] constexpr PrefillImmaScratchPlan plan_prefill_imma_scratch(
    std::uint32_t max_rows,
    std::size_t max_in_width,
    std::size_t max_q8_weight_elems,
    bool include_q8_tiled = true) noexcept {
    PrefillImmaScratchPlan out{};
    if (max_rows == 0U) return out;
    std::size_t in_aligned = 0U, a8_elems = 0U, a8_codes_b = 0U, a8_deltas_b = 0U, a8_sums_b = 0U, total = 0U;
    const std::size_t in_base = max_in_width < kPrefillA8GroupSize ? kPrefillA8GroupSize : max_in_width;
    if (!detail::checked_align_up(in_base, kPrefillA8GroupSize, in_aligned) ||
        !detail::checked_mul(max_rows, in_aligned, a8_elems)) {
        return out;
    }
    const std::size_t a8_groups = a8_elems / kPrefillA8GroupSize;
    if (!detail::checked_align_up(a8_elems, kPrefillA8ScratchAlign, a8_codes_b) ||
        !detail::checked_align_up(a8_groups * sizeof(float), kPrefillA8ScratchAlign, a8_deltas_b) ||
        !detail::checked_align_up(a8_groups * sizeof(std::int32_t), kPrefillA8ScratchAlign, a8_sums_b) ||
        !detail::checked_add(a8_codes_b, a8_deltas_b, total) ||
        !detail::checked_add(total, a8_sums_b, total)) {
        return out;
    }
    out.a8_max_elems = a8_elems;
    out.a8_groups = a8_groups;
    if (include_q8_tiled) {
        const std::size_t q8_base =
            max_q8_weight_elems < kPrefillQ8TiledAlign ? kPrefillQ8TiledAlign : max_q8_weight_elems;
        std::size_t q8_elems = 0U, q8_codes_b = 0U, q8_scales_b = 0U;
        if (!detail::checked_align_up(q8_base, kPrefillQ8TiledAlign, q8_elems) ||
            !detail::checked_align_up(q8_elems, kPrefillA8ScratchAlign, q8_codes_b) ||
            !detail::checked_align_up((q8_elems / kPrefillA8GroupSize) * sizeof(std::uint16_t),
                                      kPrefillA8ScratchAlign, q8_scales_b) ||
            !detail::checked_add(total, q8_codes_b, total) ||
            !detail::checked_add(total, q8_scales_b, total)) {
            return PrefillImmaScratchPlan{};
        }
        out.q8_tiled_elems = q8_elems;
        out.q8_tiled_groups = q8_elems / kPrefillA8GroupSize;
    }
    out.total_bytes = total;
    return out;
}

// Admits fused int4_g128 A8 IMMA MoE prefill when policy allows it, A8 input fits, and aliased scratch fits.
[[nodiscard]] constexpr bool admit_int4_g128_moe_imma(
    const PrefillOperandDecision& decision,
    std::uint32_t rows,
    std::uint32_t hidden,
    std::uint32_t top_k,
    std::uint32_t intermediate,
    std::size_t a8_max_elems,
    std::size_t act_scratch_bytes,
    MoeA8ScratchAliasLayout* layout_out = nullptr) noexcept {
    if (!decision.int4_moe_imma || rows == 0U || rows > 4096U || hidden == 0U || intermediate == 0U) return false;
    if ((hidden % 128U) != 0U || (intermediate % 128U) != 0U) return false;
    std::size_t input_elems = 0U;
    if (!detail::checked_mul(rows, hidden, input_elems) || input_elems > a8_max_elems) return false;
    const MoeA8ScratchAliasLayout layout = plan_moe_a8_scratch_alias(rows, top_k, intermediate);
    if (!layout.fits(act_scratch_bytes)) return false;
    if (layout_out != nullptr) *layout_out = layout;
    return true;
}

// Admits Q8_0 x A8 IMMA for a dense single projection [out_rows, in_cols].
[[nodiscard]] constexpr bool admit_q8_a8_imma_linear(
    const PrefillOperandDecision& decision,
    std::uint32_t rows,
    std::uint32_t in_cols,
    std::uint32_t out_rows,
    std::size_t a8_max_elems,
    std::size_t q8_tiled_max_elems) noexcept {
    if (!decision.q8_a8_imma || rows == 0U || in_cols == 0U || out_rows == 0U) return false;
    if ((in_cols % kPrefillA8GroupSize) != 0U || (out_rows % kPrefillQ8OutMultiple) != 0U) return false;
    if (static_cast<std::size_t>(rows) * static_cast<std::size_t>(in_cols) > a8_max_elems) return false;
    if (static_cast<std::size_t>(out_rows) * static_cast<std::size_t>(in_cols) > q8_tiled_max_elems) return false;
    return true;
}

// Admits Q8_0 x A8 IMMA for a per-head / grouped projection [groups, group_out, group_in].
[[nodiscard]] constexpr bool admit_q8_a8_imma_grouped(
    const PrefillOperandDecision& decision,
    std::uint32_t rows,
    std::uint32_t groups,
    std::uint32_t group_in,
    std::uint32_t group_out,
    std::size_t a8_max_elems,
    std::size_t q8_tiled_max_elems) noexcept {
    if (!decision.q8_a8_imma || rows == 0U || groups == 0U || group_in == 0U || group_out == 0U) return false;
    if ((group_in % kPrefillA8GroupSize) != 0U || (group_out % kPrefillQ8OutMultiple) != 0U) return false;
    std::size_t total_in = 0U, total_out = 0U, act_elems = 0U, wt_elems = 0U;
    if (!detail::checked_mul(groups, group_in, total_in) ||
        !detail::checked_mul(groups, group_out, total_out) ||
        !detail::checked_mul(rows, total_in, act_elems) ||
        !detail::checked_mul(total_out, group_in, wt_elems)) {
        return false;
    }
    return act_elems <= a8_max_elems && wt_elems <= q8_tiled_max_elems;
}

enum class Q8A8ImmaDispatch : std::uint8_t {
    none = 0,
    raw_gemm64 = 1,
    tiled_repack = 2,
};

// Selects direct raw Q8_0 x A8 IMMA (zero repack) vs tiled-repack fallback based on geometry and alignment.
[[nodiscard]] constexpr Q8A8ImmaDispatch select_q8_a8_imma_dispatch(
    std::uint32_t width,
    std::uint32_t total_out,
    std::uint32_t per_group,
    std::uintptr_t weight_addr,
    std::uintptr_t codes_addr) noexcept {
    if (width == 0U || total_out == 0U || per_group == 0U) return Q8A8ImmaDispatch::none;
    if ((width % kPrefillA8GroupSize) != 0U || (total_out % kPrefillQ8OutMultiple) != 0U) {
        return Q8A8ImmaDispatch::none;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(width / kPrefillA8GroupSize) * kPrefillQ8BlockBytes;
    const bool raw_gemm64_ok =
        ((width % kPrefillQ8RawGemmWidthMultiple) == 0U) &&
        ((row_bytes % 4U) == 0U) &&
        ((weight_addr & 3U) == 0U) &&
        ((codes_addr & 15U) == 0U) &&
        (per_group == total_out ||
         ((per_group % kPrefillQ8RawGemmWidthMultiple) == 0U && (total_out % per_group) == 0U));
    return raw_gemm64_ok ? Q8A8ImmaDispatch::raw_gemm64 : Q8A8ImmaDispatch::tiled_repack;
}

}  // namespace strix::exec
