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
// Contract: all byte counts are full-model 1-node equivalents (total resident target bytes read across the whole
// model, NOT per-rank shard bytes). For multi-rank tensor-parallel targets (ranks > 1), auto_moe_verify_cost
// divides streaming bytes by aggregate effective bandwidth (effective_bandwidth_gbps(profile, cal) * ranks).
struct TargetResidentBytes {
    std::uint64_t fixed_weight_bytes = 0;  // full-model weights read once per pass (attention, shared expert, head, router, dense)
    std::uint64_t per_row_kv_bytes = 0;    // full-model bytes read per verify row (selected KV / latent / indexer keys + activations)
    std::uint64_t expert_bytes = 0;        // full-model bytes of one routed expert of one MoE layer (gate + up + down)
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
// Byte counts are full-drafter 1-node equivalents; auto_drafter_seed_costs divides by
// effective_bandwidth_gbps(profile, cal) * drafter_ranks (drafter_ranks = 1 for replicated or rank-0 drafters).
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
    std::uint32_t drafter_ranks = 1U;    // ranks across which drafter weights are TP-sharded (1 = replicated / rank-0)
    double drafter_trip_ms = 0.0;        // collective exchange latency per drafter flush pass (ms; 0 for rank-0 / replicated)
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
// Uses drafter_ranks / drafter_trip_ms (falling back to cal.drafter_ranks / cal.drafter_trip_ms, default 1 / 0.0)
// so replicated or rank-0 drafters on TP2+ targets are priced at 1x rather than wrongly divided by target TP ranks.
[[nodiscard]] inline DrafterSeedCosts auto_drafter_seed_costs(const DrafterCostBytes& bytes,
                                                              const device::Profile& profile,
                                                              const PricingCalibration& cal = {},
                                                              std::optional<std::uint32_t> drafter_ranks = std::nullopt,
                                                              std::optional<double> drafter_trip_ms = std::nullopt) noexcept {
    const std::uint32_t safe_ranks = std::max(drafter_ranks.value_or(cal.drafter_ranks), 1U);
    const double safe_trip_ms = detail::sanitize_nonneg(drafter_trip_ms.value_or(cal.drafter_trip_ms));
    const double agg_gbps = effective_bandwidth_gbps(profile, cal) * static_cast<double>(safe_ranks);
    const double launch_ms = detail::sanitize_nonneg(cal.launch_overhead_us) * 1e-3;
    const double min_draft = detail::sanitize_positive(cal.min_draft_ms, 0.01);

    const double flush_gb = detail::sanitize_nonneg(bytes.flush_gb);
    const double step_gb = detail::sanitize_nonneg(bytes.step_gb);

    DrafterSeedCosts out{};
    if (flush_gb > 0.0 || bytes.launches > 0U || safe_trip_ms > 0.0) {
        out.flush_ms = std::max((flush_gb / agg_gbps) * 1000.0 + static_cast<double>(bytes.launches) * launch_ms + safe_trip_ms,
                                min_draft);
    }
    if (step_gb > 0.0 || bytes.step_launches > 0U) {
        out.step_ms = std::max((step_gb / agg_gbps) * 1000.0 + static_cast<double>(bytes.step_launches) * launch_ms, min_draft);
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
// Preserves monotonicity, positivity, finiteness, and verify_cost <-> verify_curve[0] consistency across all entries.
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
                                                                   bool grouped = true,
                                                                   std::optional<std::uint32_t> drafter_ranks = std::nullopt,
                                                                   std::optional<double> drafter_trip_ms = std::nullopt) {
    AutoVerifyPricing out{};
    out.effective_gbps = effective_bandwidth_gbps(profile, cal);

    const double min_verify = detail::sanitize_positive(cal.min_verify_ms, 0.1);
    const double min_draft = detail::sanitize_positive(cal.min_draft_ms, 0.01);

    const bool has_live_probe =
        plain_probe_ms.has_value() && std::isfinite(*plain_probe_ms) && (*plain_probe_ms > 0.0);

    double warm_r1_ms = 0.0;
    std::vector<double> warm_verify(max_rows, 0.0);
    std::uint32_t first_warm_r = 0U;
    double first_warm_ms = 0.0;
    if (warm_cache != nullptr) {
        if (const auto r1 = warm_cache->warm(verify_cost_entry(1U)); r1 && std::isfinite(r1->ms) && r1->ms > 0.0) {
            warm_r1_ms = r1->ms;
        }
        for (std::uint32_t r = 1U; r <= max_rows; ++r) {
            if (const auto e = warm_cache->warm(verify_cost_entry(r)); e && std::isfinite(e->ms) && e->ms > 0.0) {
                warm_verify[r - 1U] = e->ms;
                if (first_warm_r == 0U) {
                    first_warm_r = r;
                    first_warm_ms = e->ms;
                }
            }
        }
    }

    // Anchor verify_cost: live plain_probe_ms wins; otherwise use warm R=1, or infer R=1 from the narrowest warm width
    // using the cold byte-ratio shape so a stale cold prior cannot flat-clamp faster warm widths.
    std::optional<double> anchor_ms = has_live_probe ? plain_probe_ms : std::nullopt;
    if (!anchor_ms.has_value()) {
        if (warm_r1_ms > 0.0) {
            anchor_ms = warm_r1_ms;
        } else if (first_warm_r > 1U && first_warm_ms > 0.0) {
            const MoeVerifyCost cold_prior =
                auto_moe_verify_cost(target_bytes, profile, std::nullopt, cal, ranks, trip_ms, trips, grouped);
            const double cold_r1 = seed_ms(cold_prior, 1U);
            const double cold_rf = seed_ms(cold_prior, first_warm_r);
            if (std::isfinite(cold_r1) && cold_r1 > 0.0 && std::isfinite(cold_rf) && cold_rf > 0.0) {
                anchor_ms = std::max(first_warm_ms * (cold_r1 / cold_rf), min_verify);
            }
        }
    }

    out.verify_cost = auto_moe_verify_cost(target_bytes, profile, anchor_ms, cal, ranks, trip_ms, trips, grouped);
    out.draft_costs = auto_drafter_seed_costs(drafter_bytes, profile, cal, drafter_ranks, drafter_trip_ms);

    if (max_rows == 0U) return out;

    // Monotonic cold curve derived from out.verify_cost.
    std::vector<double> cold(max_rows, min_verify);
    for (std::uint32_t r = 1U; r <= max_rows; ++r) {
        double ms = seed_ms(out.verify_cost, r);
        if (!std::isfinite(ms) || ms < min_verify) ms = min_verify;
        if (r > 1U && ms < cold[r - 2U]) ms = cold[r - 2U];
        cold[r - 1U] = ms;
    }

    // Build anchored/warm observation points. When plain_probe_ms > 0, verify_curve[0] stays anchored to
    // cold[0] (== max(plain_probe_ms, min_verify)), and warm R >= 2 entries rescale cleanly by cold[0] / warm_r1_ms
    // when warm_r1_ms is present so warm curve shape is preserved without desyncing R=1.
    std::vector<double> anchored(max_rows, 0.0);
    std::vector<std::uint32_t> anchor_idx;
    anchor_idx.reserve(max_rows);
    const double warm_scale = (has_live_probe && warm_r1_ms > 0.0) ? (cold[0] / warm_r1_ms) : 1.0;

    for (std::uint32_t i = 0U; i < max_rows; ++i) {
        if (i == 0U && has_live_probe) {
            anchored[0] = cold[0];
            anchor_idx.push_back(0U);
            continue;
        }
        if (warm_verify[i] > 0.0) {
            double ms = warm_verify[i] * warm_scale;
            if (!std::isfinite(ms) || ms < min_verify) ms = min_verify;
            anchored[i] = ms;
            anchor_idx.push_back(i);
            ++out.warm_verify_entries;
        }
    }

    // Enforce non-decreasing order across anchored points themselves, then interpolate/extrapolate unmeasured
    // gaps with the cold shape so stale cold priors never flat-clamp valid warm widths.
    for (std::size_t k = 1U; k < anchor_idx.size(); ++k) {
        const std::uint32_t prev = anchor_idx[k - 1U];
        const std::uint32_t curr = anchor_idx[k];
        if (anchored[curr] < anchored[prev]) anchored[curr] = anchored[prev];
    }

    out.verify_curve.resize(max_rows);
    if (anchor_idx.empty()) {
        out.verify_curve = std::move(cold);
    } else {
        const std::uint32_t first = anchor_idx.front();
        const std::uint32_t last = anchor_idx.back();
        if (first > 0U) {
            const double lead_scale = anchored[first] / cold[first];
            for (std::uint32_t i = 0U; i < first; ++i) {
                out.verify_curve[i] = std::min(anchored[first], std::max(cold[i] * lead_scale, min_verify));
            }
        }
        for (std::size_t k = 0U; k < anchor_idx.size(); ++k) {
            const std::uint32_t lo = anchor_idx[k];
            out.verify_curve[lo] = anchored[lo];
            if (k + 1U < anchor_idx.size()) {
                const std::uint32_t hi = anchor_idx[k + 1U];
                const double cold_span = cold[hi] - cold[lo];
                const double val_span = anchored[hi] - anchored[lo];
                for (std::uint32_t i = lo + 1U; i < hi; ++i) {
                    const double t = (cold_span > 1e-12)
                        ? std::clamp((cold[i] - cold[lo]) / cold_span, 0.0, 1.0)
                        : static_cast<double>(i - lo) / static_cast<double>(hi - lo);
                    out.verify_curve[i] = anchored[lo] + t * val_span;
                }
            }
        }
        for (std::uint32_t i = last + 1U; i < max_rows; ++i) {
            out.verify_curve[i] = std::max(anchored[last] * (cold[i] / cold[last]), out.verify_curve[i - 1U]);
        }
        for (std::uint32_t i = 0U; i < max_rows; ++i) {
            if (!std::isfinite(out.verify_curve[i]) || out.verify_curve[i] < min_verify) {
                out.verify_curve[i] = min_verify;
            }
            if (i > 0U && out.verify_curve[i] < out.verify_curve[i - 1U]) {
                out.verify_curve[i] = out.verify_curve[i - 1U];
            }
        }
        // Keep verify_cost <-> verify_curve[0] strictly synced on sparse-warm paths (first_warm_r > 1, no live probe).
        if (first > 0U && !has_live_probe) {
            out.verify_cost = auto_moe_verify_cost(target_bytes, profile, out.verify_curve[0], cal, ranks, trip_ms,
                                                   trips, grouped);
        }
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
                const double target_ms = std::max(lo_ms, min_draft);
                if (lo_k == 1U) {
                    out.draft_costs.flush_ms = target_ms;
                } else {
                    // Single warm depth k > 1: scale cold flush_ms and step_ms proportionally so
                    // flush_ms + (lo_k - 1) * step_ms == target_ms without over-pricing depth lo_k.
                    const double steps = static_cast<double>(lo_k - 1U);
                    const double cold_total = out.draft_costs.flush_ms + steps * out.draft_costs.step_ms;
                    if (cold_total > 0.0 && std::isfinite(cold_total)) {
                        const double scale = target_ms / cold_total;
                        out.draft_costs.flush_ms = std::clamp(out.draft_costs.flush_ms * scale, min_draft, target_ms);
                        out.draft_costs.step_ms = std::max((target_ms - out.draft_costs.flush_ms) / steps, 0.0);
                    } else {
                        out.draft_costs.flush_ms = target_ms;
                        out.draft_costs.step_ms = 0.0;
                    }
                }
            }
        }
    }

    return out;
}

// Seeds a BlockDrafter with the monotonized resolved verify curve and optional warm CostTableCache draft entries
// (draft.k*). Does NOT re-seed raw unclamped verify.r* entries from warm_cache, which were already merged and
// monotonized into pricing.verify_curve by resolve_auto_verify_pricing.
inline void seed_drafter_from_pricing(BlockDrafter& drafter,
                                      const AutoVerifyPricing& pricing,
                                      const CostTableCache* warm_cache = nullptr) {
    const auto max_rows = static_cast<std::uint32_t>(pricing.verify_curve.size());
    if (max_rows > 0U) {
        drafter.seed_verify_curve(std::span<const double>(pricing.verify_curve), max_rows);
    }
    if (warm_cache != nullptr && max_rows > 1U) {
        (void)seed_draft_costs(*warm_cache, drafter, max_rows - 1U);
    }
}

// Records online-learned verify walls from MoeVerifyFit into CostTableCache using verify_cost_table.hpp entry keys.
// Skips persistence when all observed passes were skipped outliers (folded == 0) so untouched cold priors are never
// written as warm entries, and records the actual folded sample count. Returns the number of verify entries recorded.
inline std::uint32_t record_fit_to_cache(CostTableCache& cache,
                                         const MoeVerifyFit& fit,
                                         std::uint32_t max_rows) {
    const std::uint64_t folded = fit.passes() > fit.skipped() ? (fit.passes() - fit.skipped()) : 0ULL;
    if (folded == 0ULL || max_rows == 0U) return 0U;
    const std::uint32_t n = std::min(max_rows, MoeVerifyFit::max_rows);
    std::uint32_t recorded = 0U;
    for (std::uint32_t r = 1U; r <= n; ++r) {
        const double ms = fit.verify_ms(r);
        if (!std::isfinite(ms) || !(ms > 0.0)) continue;
        cache.record(verify_cost_entry(r), {ms, folded});
        ++recorded;
    }
    return recorded;
}

}  // namespace strix::spec
