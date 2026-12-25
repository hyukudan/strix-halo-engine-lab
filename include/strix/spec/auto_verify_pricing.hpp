#pragma once

// Device-agnostic automatic verify and drafter cost pricing derived from resident tensor byte counts and
// strix::device::Profile (bandwidth, bandwidth efficiency, launch overhead).
//
// Replaces hardcoded per-GPU verify ratio arrays, wall-ms drafter constants, and per-card bandwidth constants
// with a physics-based cold prior that anchors to a measured R=1 probe, layers over persisted CostTableCache
// entries (verify_cost_table.hpp), and feeds online MoeVerifyFit learning (block_parallel.hpp).
//
// Home: shared (strix::spec, host-only; no model headers, no raw getenv, no device kernels).
#include "strix/device/profiles.hpp"
#include "strix/spec/block/block_parallel.hpp"
#include "strix/spec/cost/verify_cost_table.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace strix::spec {

inline constexpr double kPricingBytesPerGb = 1e9;

// Resident byte counts of a loaded model target (measured directly from allocated weight buffers + KV geometry).
struct TargetResidentBytes {
    std::uint64_t fixed_weight_bytes = 0;  // weights read once per pass (attention, shared expert, head, router, dense)
    std::uint64_t per_row_kv_bytes = 0;    // bytes read per verify row (selected KV / latent / indexer keys + activations)
    std::uint64_t expert_bytes = 0;        // bytes of one routed expert of one MoE layer (gate + up + down)
    std::uint32_t experts = 0;             // routed experts per MoE layer (0 for dense targets)
    std::uint32_t top_k = 0;               // active experts per token per MoE layer
    std::uint32_t moe_layers = 0;          // number of routed-MoE layers (0 for dense targets)
};

// Safely derives bytes per single routed expert from aggregate resident routed-expert bytes.
[[nodiscard]] inline std::uint64_t bytes_per_routed_expert(std::uint64_t total_routed_expert_bytes,
                                                           std::uint32_t experts,
                                                           std::uint32_t moe_layers) noexcept {
    if (experts == 0U || moe_layers == 0U) return 0U;
    const std::uint64_t denom = static_cast<std::uint64_t>(experts) * static_cast<std::uint64_t>(moe_layers);
    return denom == 0U ? 0U : total_routed_expert_bytes / denom;
}

// Derives strix::spec::MoeVerifyBytes directly from loaded resident tensor byte counts.
[[nodiscard]] inline MoeVerifyBytes derive_moe_verify_bytes(const TargetResidentBytes& bytes) noexcept {
    MoeVerifyBytes out{};
    out.fixed_gb = static_cast<double>(bytes.fixed_weight_bytes) / kPricingBytesPerGb;
    out.per_row_gb = static_cast<double>(bytes.per_row_kv_bytes) / kPricingBytesPerGb;
    if (bytes.experts > 0U && bytes.top_k > 0U && bytes.moe_layers > 0U) {
        out.expert_gb = static_cast<double>(bytes.expert_bytes) / kPricingBytesPerGb;
        out.experts = bytes.experts;
        out.top_k = std::min(bytes.top_k, bytes.experts);
        out.moe_layers = bytes.moe_layers;
    }
    return out;
}

// Resident byte footprint and launch count of a drafter (parallel block pass or sequential chain steps).
struct DrafterCostBytes {
    double flush_gb = 0.0;             // GB (1e9 bytes) read once per drafter block pass or flush
    double step_gb = 0.0;              // marginal GB (1e9 bytes) read per sequential draft or correction step
    std::uint32_t launches = 0U;       // kernel/graph launches per flush pass
    std::uint32_t step_launches = 0U;  // kernel/graph launches per sequential step / correction slot
};

// Derives DrafterCostBytes directly from loaded drafter resident byte counts and launch geometry.
[[nodiscard]] inline DrafterCostBytes derive_drafter_cost_bytes(std::uint64_t flush_weight_bytes,
                                                                std::uint64_t step_weight_bytes = 0U,
                                                                std::uint32_t flush_launches = 0U,
                                                                std::uint32_t step_launches = 0U) noexcept {
    DrafterCostBytes out{};
    out.flush_gb = static_cast<double>(flush_weight_bytes) / kPricingBytesPerGb;
    out.step_gb = static_cast<double>(step_weight_bytes) / kPricingBytesPerGb;
    out.launches = flush_launches;
    out.step_launches = step_launches;
    return out;
}

// Execution calibration parameters combined with strix::device::Profile::memory_gbytes_ps.
// Callers may override defaults with device-profile execution calibration fields or measured runtime values.
struct PricingCalibration {
    double bw_efficiency = 0.80;         // sustained fraction of profile.memory_gbytes_ps in (0, 1]
    double launch_overhead_us = 4.0;     // per-kernel / graph-segment launch overhead (microseconds)
    std::uint32_t verify_launches = 1U;  // kernel/graph launches per verify pass
    double fallback_gbps = 200.0;        // conservative bandwidth floor for unmeasured profiles (memory_gbytes_ps == 0)
    double min_verify_ms = 0.1;          // positive floor for any verify wall (ms)
    double min_draft_ms = 0.01;          // positive floor for a non-zero draft wall (ms)
};

// Cold or warm drafter seed timings (ms) feeding BlockConfig::chain_seed_flush_ms / chain_seed_step_ms.
struct DrafterSeedCosts {
    double flush_ms = 0.0;
    double step_ms = 0.0;
};

namespace detail {

[[nodiscard]] inline double sanitize_nonneg(double v, double fallback = 0.0) noexcept {
    return (std::isfinite(v) && v >= 0.0) ? v : fallback;
}

[[nodiscard]] inline double sanitize_positive(double v, double fallback) noexcept {
    return (std::isfinite(v) && v > 0.0) ? v : fallback;
}

[[nodiscard]] inline double sanitize_bw_efficiency(double eff) noexcept {
    if (!std::isfinite(eff) || !(eff > 0.0)) return 0.80;
    return std::min(eff, 1.0);
}

[[nodiscard]] inline MoeVerifyBytes sanitize_moe_bytes(const MoeVerifyBytes& in) noexcept {
    MoeVerifyBytes out{};
    out.fixed_gb = sanitize_nonneg(in.fixed_gb);
    out.per_row_gb = sanitize_nonneg(in.per_row_gb);
    if (in.experts > 0U && in.top_k > 0U && in.moe_layers > 0U) {
        out.expert_gb = sanitize_nonneg(in.expert_gb);
        out.experts = in.experts;
        out.top_k = std::min(in.top_k, in.experts);
        out.moe_layers = in.moe_layers;
    } else {
        // Degenerate valid MoE geometry (1 expert, top_k=1, 1 layer, 0 expert bytes) keeps
        // strix::spec::MoeVerifyCost and strix::spec::MoeVerifyFit usable for dense targets too.
        out.expert_gb = 0.0;
        out.experts = 1U;
        out.top_k = 1U;
        out.moe_layers = 1U;
    }
    return out;
}

}  // namespace detail

// Effective streaming bandwidth (GB/s) from strix::device::Profile + PricingCalibration.
// Always strictly positive and finite, including on unmeasured / custom / zero-bandwidth profiles.
[[nodiscard]] inline double effective_bandwidth_gbps(const device::Profile& profile,
                                                     const PricingCalibration& cal = {}) noexcept {
    const double eff = detail::sanitize_bw_efficiency(cal.bw_efficiency);
    const double fallback = detail::sanitize_positive(cal.fallback_gbps, 200.0);
    const double peak = (!profile.unmeasured && std::isfinite(profile.memory_gbytes_ps) && profile.memory_gbytes_ps > 0.0)
        ? profile.memory_gbytes_ps
        : fallback;
    return std::max(peak * eff, 1e-3);
}

// Derives a valid strix::spec::MoeVerifyCost (directly consumable by strix::spec::MoeVerifyFit and seed_ms)
// from resident model bytes, strix::device::Profile, and an optional measured R=1 probe wall (plain_probe_ms).
//
// Never throws and never yields negative, NaN, or Inf coefficients:
// - When plain_probe_ms is omitted, uses pure bandwidth + launch overhead cold pricing.
// - When plain_probe_ms is provided and exceeds R=1 streaming time, fixed_ms absorbs measured launch/OS latency.
// - When plain_probe_ms is faster than nominal R=1 streaming time (e.g., cache residency or an unmeasured profile
//   whose fallback_gbps was conservative), self-calibrates effective bandwidth from the R=1 probe so R=1 matches
//   plain_probe_ms and R>=2 preserves the byte-ratio curve without failing.
[[nodiscard]] inline MoeVerifyCost auto_moe_verify_cost(const MoeVerifyBytes& raw_bytes,
                                                        const device::Profile& profile,
                                                        std::optional<double> plain_probe_ms = std::nullopt,
                                                        const PricingCalibration& cal = {},
                                                        std::uint32_t ranks = 1U,
                                                        double trip_ms = 0.0,
                                                        std::uint32_t trips = 0U,
                                                        bool grouped = true) noexcept {
    const MoeVerifyBytes m = detail::sanitize_moe_bytes(raw_bytes);
    const std::uint32_t safe_ranks = std::max(ranks, 1U);
    const double safe_trip_ms = detail::sanitize_nonneg(trip_ms);
    const double min_ms = detail::sanitize_positive(cal.min_verify_ms, 0.1);
    const double launch_ms = static_cast<double>(cal.verify_launches) * detail::sanitize_nonneg(cal.launch_overhead_us) * 1e-3;

    double eff_gbps = effective_bandwidth_gbps(profile, cal);
    const double agg_gbps = eff_gbps * static_cast<double>(safe_ranks);
    const double r1_expert_reads = static_cast<double>(m.top_k) * static_cast<double>(m.moe_layers);
    const double r1_gb = m.fixed_gb + m.per_row_gb + r1_expert_reads * m.expert_gb;
    const double trips_total_ms = static_cast<double>(trips) * safe_trip_ms;

    MoeVerifyCost cost{};
    cost.experts = m.experts;
    cost.top_k = m.top_k;
    cost.layers = m.moe_layers;
    cost.trip_ms = safe_trip_ms;
    cost.trips = trips;
    cost.grouped = grouped;

    const bool has_probe = plain_probe_ms.has_value() && std::isfinite(*plain_probe_ms) && (*plain_probe_ms > 0.0);
    if (has_probe) {
        const double target_r1 = std::max(*plain_probe_ms, min_ms);
        const double avail_ms = target_r1 - trips_total_ms;
        const double stream_r1_ms = (r1_gb / agg_gbps) * 1000.0;
        double ms_per_gb = 1000.0 / agg_gbps;
        if (avail_ms <= 0.0) {
            // Probe is smaller than nominal collective trips: scale trips down to fit and keep zero streaming floor.
            cost.trip_ms = trips > 0U ? (target_r1 / static_cast<double>(trips)) : 0.0;
            cost.per_expert_ms = 0.0;
            cost.per_row_ms = 0.0;
            cost.fixed_ms = 0.0;
            return cost;
        }
        if (r1_gb > 0.0 && avail_ms < stream_r1_ms) {
            // Realized R=1 throughput beats nominal profile bandwidth: anchor streaming rate to the probe.
            const double anchored_agg_gbps = r1_gb / (avail_ms * 1e-3);
            ms_per_gb = 1000.0 / anchored_agg_gbps;
        }
        cost.per_expert_ms = m.expert_gb * ms_per_gb;
        cost.per_row_ms = m.per_row_gb * ms_per_gb;
        const double var_r1_ms = cost.per_row_ms + r1_expert_reads * cost.per_expert_ms;
        cost.fixed_ms = std::max(avail_ms - var_r1_ms, 0.0);
        return cost;
    }

    const double ms_per_gb = 1000.0 / agg_gbps;
    cost.per_expert_ms = m.expert_gb * ms_per_gb;
    cost.per_row_ms = m.per_row_gb * ms_per_gb;
    cost.fixed_ms = launch_ms + m.fixed_gb * ms_per_gb;
    const double r1_ms = cost.fixed_ms + trips_total_ms + cost.per_row_ms + r1_expert_reads * cost.per_expert_ms;
    if (r1_ms < min_ms) cost.fixed_ms += (min_ms - r1_ms);
    return cost;
}

// Evaluates a monotonic, positive, finite verify seed curve (ms) for R = 1 .. max_rows.
[[nodiscard]] inline std::vector<double> auto_verify_seed_curve(const MoeVerifyBytes& bytes,
                                                                const device::Profile& profile,
                                                                std::uint32_t max_rows,
                                                                std::optional<double> plain_probe_ms = std::nullopt,
                                                                const PricingCalibration& cal = {},
                                                                std::uint32_t ranks = 1U,
                                                                double trip_ms = 0.0,
                                                                std::uint32_t trips = 0U,
                                                                bool grouped = true) {
    std::vector<double> curve;
    if (max_rows == 0U) return curve;
    const MoeVerifyCost cost =
        auto_moe_verify_cost(bytes, profile, plain_probe_ms, cal, ranks, trip_ms, trips, grouped);
    const double min_ms = detail::sanitize_positive(cal.min_verify_ms, 0.1);
    curve.resize(max_rows);
    for (std::uint32_t r = 1U; r <= max_rows; ++r) {
        double ms = seed_ms(cost, r);
        if (!std::isfinite(ms) || ms < min_ms) ms = min_ms;
        if (r > 1U && ms < curve[r - 2U]) ms = curve[r - 2U];
        curve[r - 1U] = ms;
    }
    return curve;
}

// Derives cold drafter flush_ms and step_ms directly from DrafterCostBytes and strix::device::Profile.
// Always non-negative and finite; never divides by zero on unmeasured profiles.
[[nodiscard]] inline DrafterSeedCosts auto_drafter_seed_costs(const DrafterCostBytes& bytes,
                                                              const device::Profile& profile,
                                                              const PricingCalibration& cal = {},
                                                              std::uint32_t ranks = 1U) noexcept {
    const std::uint32_t safe_ranks = std::max(ranks, 1U);
    const double agg_gbps = effective_bandwidth_gbps(profile, cal) * static_cast<double>(safe_ranks);
    const double launch_ms = detail::sanitize_nonneg(cal.launch_overhead_us) * 1e-3;
    const double min_draft = detail::sanitize_positive(cal.min_draft_ms, 0.01);

    const double flush_gb = detail::sanitize_nonneg(bytes.flush_gb);
    const double step_gb = detail::sanitize_nonneg(bytes.step_gb);

    DrafterSeedCosts out{};
    if (flush_gb > 0.0 || bytes.launches > 0U) {
        out.flush_ms = std::max((flush_gb / agg_gbps) * 1000.0 + static_cast<double>(bytes.launches) * launch_ms, min_draft);
    }
    if (step_gb > 0.0 || bytes.step_launches > 0U) {
        out.step_ms = std::max((step_gb / agg_gbps) * 1000.0 + static_cast<double>(bytes.step_launches) * launch_ms, 0.0);
        if (out.step_ms < min_draft) out.step_ms = min_draft;
    }
    return out;
}

// Combined cold + optional warm CostTableCache pricing bundle ready to seed BlockDrafter and MoeVerifyFit.
struct AutoVerifyPricing {
    MoeVerifyCost verify_cost{};            // directly feeds strix::spec::MoeVerifyFit
    std::vector<double> verify_curve;       // R = 1 .. max_rows (ms), monotonic and positive finite
    DrafterSeedCosts draft_costs{};         // flush_ms / step_ms (ms)
    double effective_gbps = 0.0;            // effective per-rank bandwidth used (GB/s)
    std::uint32_t warm_verify_entries = 0U; // count of verify.r* entries merged from CostTableCache
    std::uint32_t warm_draft_entries = 0U;  // count of draft.k* entries merged from CostTableCache

    [[nodiscard]] MoeVerifyFit make_fit(MoeFitConfig config = {}) const {
        return MoeVerifyFit(verify_cost, config);
    }
};

// Resolves complete verify + drafter seed pricing by combining:
//   1. Cold physics model from resident bytes + strix::device::Profile (optionally anchored to plain_probe_ms), and
//   2. Optional warm entries from a loaded strix::CostTableCache (verify.r* and draft.k*).
// Preserves monotonicity, positivity, and finiteness across all entries.
[[nodiscard]] inline AutoVerifyPricing resolve_auto_verify_pricing(const MoeVerifyBytes& target_bytes,
                                                                   const DrafterCostBytes& drafter_bytes,
                                                                   const device::Profile& profile,
                                                                   std::uint32_t max_rows,
                                                                   std::optional<double> plain_probe_ms = std::nullopt,
                                                                   const CostTableCache* warm_cache = nullptr,
                                                                   const PricingCalibration& cal = {},
                                                                   std::uint32_t ranks = 1U,
                                                                   double trip_ms = 0.0,
                                                                   std::uint32_t trips = 0U,
                                                                   bool grouped = true) {
    AutoVerifyPricing out{};
    out.effective_gbps = effective_bandwidth_gbps(profile, cal);

    // If no live probe was given but CostTableCache has a warm R=1 anchor, anchor verify_cost to it.
    std::optional<double> anchor_ms = plain_probe_ms;
    if (!anchor_ms.has_value() && warm_cache != nullptr) {
        if (const auto r1 = warm_cache->warm(verify_cost_entry(1U)); r1 && std::isfinite(r1->ms) && r1->ms > 0.0) {
            anchor_ms = r1->ms;
        }
    }

    out.verify_cost = auto_moe_verify_cost(target_bytes, profile, anchor_ms, cal, ranks, trip_ms, trips, grouped);
    out.draft_costs = auto_drafter_seed_costs(drafter_bytes, profile, cal, ranks);

    if (max_rows == 0U) return out;

    const double min_verify = detail::sanitize_positive(cal.min_verify_ms, 0.1);
    const double min_draft = detail::sanitize_positive(cal.min_draft_ms, 0.01);

    out.verify_curve.resize(max_rows);
    for (std::uint32_t r = 1U; r <= max_rows; ++r) {
        double ms = seed_ms(out.verify_cost, r);
        if (warm_cache != nullptr) {
            if (const auto e = warm_cache->warm(verify_cost_entry(r)); e && std::isfinite(e->ms) && e->ms > 0.0) {
                ms = e->ms;
                ++out.warm_verify_entries;
            }
        }
        if (!std::isfinite(ms) || ms < min_verify) ms = min_verify;
        if (r > 1U && ms < out.verify_curve[r - 2U]) ms = out.verify_curve[r - 2U];
        out.verify_curve[r - 1U] = ms;
    }

    if (warm_cache != nullptr && max_rows > 1U) {
        const std::uint32_t max_k = max_rows - 1U;
        std::uint32_t lo_k = 0U, hi_k = 0U;
        double lo_ms = 0.0, hi_ms = 0.0;
        for (std::uint32_t k = 1U; k <= max_k; ++k) {
            if (const auto e = warm_cache->warm(draft_cost_entry(k)); e && std::isfinite(e->ms) && e->ms > 0.0) {
                ++out.warm_draft_entries;
                if (lo_k == 0U) {
                    lo_k = k;
                    lo_ms = e->ms;
                }
                hi_k = k;
                hi_ms = e->ms;
            }
        }
        if (lo_k != 0U) {
            if (hi_k > lo_k) {
                const double slope = std::max((hi_ms - lo_ms) / static_cast<double>(hi_k - lo_k), 0.0);
                out.draft_costs.step_ms = slope;
                out.draft_costs.flush_ms =
                    std::max(lo_ms - static_cast<double>(lo_k - 1U) * slope, min_draft);
            } else {
                out.draft_costs.flush_ms = std::max(lo_ms, min_draft);
            }
        }
    }

    return out;
}

// Seeds a BlockDrafter with resolved verify curve and optional warm CostTableCache draft/verify entries.
inline void seed_drafter_from_pricing(BlockDrafter& drafter,
                                      const AutoVerifyPricing& pricing,
                                      const CostTableCache* warm_cache = nullptr) {
    const auto max_rows = static_cast<std::uint32_t>(pricing.verify_curve.size());
    if (max_rows > 0U) {
        drafter.seed_verify_curve(std::span<const double>(pricing.verify_curve), max_rows);
    }
    if (warm_cache != nullptr && max_rows > 0U) {
        (void)seed_verify_costs(*warm_cache, drafter, max_rows);
        if (max_rows > 1U) {
            (void)seed_draft_costs(*warm_cache, drafter, max_rows - 1U);
        }
    }
}

// Records online-learned verify walls from MoeVerifyFit into CostTableCache using verify_cost_table.hpp entry keys.
// Returns the number of verify entries recorded.
inline std::uint32_t record_fit_to_cache(CostTableCache& cache,
                                         const MoeVerifyFit& fit,
                                         std::uint32_t max_rows) {
    if (fit.passes() == 0U || max_rows == 0U) return 0U;
    const std::uint32_t n = std::min(max_rows, MoeVerifyFit::max_rows);
    std::uint32_t recorded = 0U;
    for (std::uint32_t r = 1U; r <= n; ++r) {
        const double ms = fit.verify_ms(r);
        if (!std::isfinite(ms) || !(ms > 0.0)) continue;
        cache.record(verify_cost_entry(r), {ms, fit.passes()});
        ++recorded;
    }
    return recorded;
}

}  // namespace strix::spec
