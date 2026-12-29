#pragma once

#include "strix/profile/quality.hpp"
#include "strix/serve/json.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strix::serve {

inline constexpr std::size_t kMaxClusterWorkers = 64;

// Serve a request on a whole worker, or on an admitted group. A sharded
// service is a single endpoint even though every forward involves its peers.
enum class ClusterExecutionMode : std::uint8_t {
    local_single, lockstep_pair, replicated_dp, asymmetric_dp_with_prefill_offload, sharded_required, count
};
[[nodiscard]] std::string_view cluster_mode_name(ClusterExecutionMode mode) noexcept;

// Qualified TP(K) step curve for a specific worker clique (bitmask of K >= 2 ranks).
// Index = live lanes - 1; 0 or absent at a width means no qualified price.
struct CliqueCurve {
    std::uint64_t member_mask = 0;
    std::vector<double> step_ms;
};

// Measured window_ring prefill duration (ms) for a (world N, windows K, window width W) tuple.
// When supplied in ClusterCurve::ring_curves, choose_cluster_mode() evaluates decoupled ring
// prefill from measured (N, K, W) entries (K >= 2, slowest participating rank, odd-window
// ceil(K / N) ceiling, setup/prefix cost, and peer opportunity cost) instead of the linear
// pair_prefill_ms_per_ktok fallback.
struct RingCurve {
    std::uint32_t world = 0;       // N >= 2 participating ring ranks
    std::uint32_t windows = 0;     // K >= 2 prompt windows (ceil(prompt_tokens / width))
    std::uint32_t width = 0;       // W > 0 tokens per window
    double ring_ms = 0;            // measured total ring prefill time in ms (> 0)
    std::uint64_t member_mask = 0; // optional clique mask (0 = generic N-rank calibration)
};

// Index = live lanes - 1. Prices are per user, per committed token (including
// speculation, padding and repeated passes). Never extrapolate pair support.
struct ClusterCurve {
    std::vector<double> local_ms;
    std::vector<double> lockstep_ms;  // 0 or absent at this width = no qualified price
    std::vector<std::vector<double>> worker_local_ms{}; // optional per-worker local curves [r][w - 1]
    std::vector<CliqueCurve> tp_cliques{};              // optional per-clique TP(K) curves
    std::vector<RingCurve> ring_curves{};               // optional measured (N, K, W) ring prefill table
};

struct ClusterPolicy {
    ClusterCurve curve;
    std::string execution_identity;
    profile::Name tier = profile::Name::standard;
    double prefill_ms_per_ktok = 0;
    double prefix_credit = 0;      // credit for a routing hint only, [0,1]
    double min_gain = 0;           // fractional gain over the best independent placement
    double pair_setup_ms = 0;
    double pair_prefill_ms_per_ktok = 0; // 0 declines long joint prefill
    std::uint32_t long_prefill_tokens = 0;
    bool memory_fit_single_node = true;
    bool defer_unprotected_prefill = true; // wait for idle if bounded mixing is unavailable
    bool allow_ring_prefill_dp_decode = false; // decouple ring prefill from lockstep decode when peer is idle
    std::uint32_t rejoin_dwell_ms = 100; // minimum time after a confirmed split
    std::uint32_t arrival_gather_ms = 0; // optional bounded lookahead at an idle, detachable pair
    double ring_peer_opportunity_ms = 0; // optional per-borrowed-peer opportunity cost (ms) for ring prefill
};

[[nodiscard]] ClusterPolicy parse_cluster_policy(const Json& value);
void validate_cluster_policy(const ClusterPolicy& policy);
[[nodiscard]] Json cluster_policy_json(const ClusterPolicy& policy);

// Both workers must name the same group and identity. The binding publishes
// only widths for which it can reserve BOTH ranks and verify the continuation.
// exact certifies equality to the local arithmetic, not just between peers.
struct ClusterWorker {
    std::string group;
    std::uint32_t rank = 0;
    std::uint32_t lockstep_slots = 0;
    profile::Name tier = profile::Name::standard;
    bool exact = false;
    bool can_split = false;
};
[[nodiscard]] Json cluster_worker_json(const ClusterWorker& worker);
void validate_cluster_worker(const ClusterWorker& worker);
[[nodiscard]] ClusterWorker cluster_worker_from_json(const Json& value);

struct ClusterLoad {
    std::uint64_t active = 0;  // other jobs, excluding this admission
    double pending_prefill_tokens = 0;
    std::uint64_t prompt_tokens = 0;
    double prefix_hit_tokens = 0;
    double output_tokens = 0;
    double prefill_ms_per_ktok = 0;
    double fallback_decode_ms = 0;
    std::size_t worker_index = static_cast<std::size_t>(-1); // optional: selects worker_local_ms[worker_index]
};

struct ClusterCost {
    double ms = 0;
    double uncached_tokens = 0;
    double prefix_saved_ms = 0;
};

// Cost of adding one lane, including the delay it introduces for incumbents.
[[nodiscard]] ClusterCost cluster_admission_cost(const ClusterPolicy& policy, const ClusterLoad& load);

// Variable-width per-worker local lane cap (up to kMaxClusterWorkers), preserving
// brace-init and std::array<uint64_t, K> assignment for existing N==2 call sites.
struct LocalLimits : std::vector<std::uint64_t> {
    using std::vector<std::uint64_t>::vector;
    using std::vector<std::uint64_t>::operator=;
    LocalLimits() = default;
    LocalLimits(const LocalLimits&) = default;
    LocalLimits(LocalLimits&&) noexcept = default;
    LocalLimits& operator=(const LocalLimits&) = default;
    LocalLimits& operator=(LocalLimits&&) noexcept = default;
    LocalLimits(std::vector<std::uint64_t> values) : std::vector<std::uint64_t>(std::move(values)) {}
    template <std::size_t N>
    LocalLimits(const std::array<std::uint64_t, N>& values)
        : std::vector<std::uint64_t>(values.begin(), values.end()) {}
    LocalLimits& operator=(const std::vector<std::uint64_t>& values) {
        std::vector<std::uint64_t>::operator=(values);
        return *this;
    }
    LocalLimits& operator=(std::vector<std::uint64_t>&& values) noexcept {
        std::vector<std::uint64_t>::operator=(std::move(values));
        return *this;
    }
    template <std::size_t N>
    LocalLimits& operator=(const std::array<std::uint64_t, N>& values) {
        this->assign(values.begin(), values.end());
        return *this;
    }
};

struct ClusterDemand {
    std::uint64_t requests = 0;  // after admission, including all pending prompts
    bool lockstep_capable = false;
    bool lockstep_exact = false;
    bool pair_active = false;
    bool can_split = false;
    bool prefill_pressure = false;
    double prefix_saved_ms = 0;
    double output_tokens = 0;
    double prompt_tokens = 0;
    double local_prefill_ms_per_ktok = 0;
    std::uint64_t batch_size = 1; // compatible queued arrivals, including this request

    LocalLimits local_limits{UINT64_MAX, UINT64_MAX};
    bool ring_prefill_capable = false; // peer idle and eligible for ring prefill independent of decode rejoin

    // N-node heterogeneous extensions (default 0 / empty preserves N==2 behavior).
    std::uint64_t active_workers_mask = 0;    // 0 => all workers in local_limits / worker_local_ms
    std::uint64_t lockstep_eligible_mask = 0; // 0 => active_workers_mask when lockstep_capable
    std::uint64_t prefill_capable_mask = 0;   // idle/prefill-eligible workers for HYBRID_PD hint
    std::uint64_t decode_busy_mask = 0;       // workers running active decode lanes for HYBRID_PD hint
    std::vector<double> worker_prefill_ms_per_ktok{};
    std::vector<std::uint64_t> worker_inflight{};
    double ring_peer_opportunity_ms = 0; // optional dynamic peer opportunity cost (ms) for ring prefill

    [[nodiscard]] std::uint64_t priced_width() const noexcept {
        const auto extra = batch_size > 1 ? batch_size - 1 : 0;
        return extra > ~std::uint64_t{0} - requests ? ~std::uint64_t{0} : requests + extra;
    }
};

struct ClusterDecision {
    ClusterExecutionMode mode = ClusterExecutionMode::local_single;
    std::string_view reason = "idle";
    std::uint64_t requests = 0;
    double dp_tokens_s = 0, pair_tokens_s = 0;
    double dp_worst_ms = 0, pair_ms = 0;
    double prefix_saved_ms = 0;
    bool held = false;
    bool prefill_ring = false; // advisory: ring prefill beats local with peer idle; ReplicaProxy still dispatches local until worker protocol reserves peer
    double marginal_ms = 0;
    double uncached_tokens = 0;
    std::size_t selected = 0;
    std::uint64_t priced_width = 0;
    std::uint64_t tp_mask = 0;        // selected TP(K) clique mask (popcount == tp_size >= 2 when lockstep_pair)
    std::uint32_t tp_size = 0;        // clique size K when TP(K) is selected
    std::uint64_t decode_mask = 0;    // HYBRID_PD decode worker mask (D_mask)
    std::uint64_t prefill_mask = 0;   // HYBRID_PD prefill worker mask (P_mask)
    std::uint64_t dp_active_mask = 0; // workers assigned >= 1 lane in DP assignment
    std::size_t fastest_single = 0;   // fastest single local worker index r_fast
    std::uint32_t worker_count = 0;   // number of workers considered in dp_lanes
    std::array<std::uint32_t, kMaxClusterWorkers> dp_lanes{};
    std::uint32_t ring_world = 0;     // selected ring world N when prefill_ring is true from RingCurve
    std::uint32_t ring_windows = 0;   // selected window count K = ceil(prompt_tokens / ring_width)
    std::uint32_t ring_width = 0;     // selected window width W (tokens)
    double ring_ms = 0;               // effective ring prefill total cost (ms) when prefill_ring is true
};

[[nodiscard]] std::vector<std::string_view> cluster_price_warnings(const ClusterPolicy& policy);

// Fresh-cohort crossover. The caller intersects it with live ownership,
// health, capacity, route qualification, worker generations and session pins.
[[nodiscard]] ClusterDecision choose_cluster_mode(const ClusterPolicy& policy, const ClusterDemand& demand);

struct ClusterCounters {
    std::array<std::uint64_t, static_cast<std::size_t>(ClusterExecutionMode::count)> decisions{};
    std::uint64_t changes = 0, held = 0, prefill_deferrals = 0;
    ClusterDecision last{};
    void record(const ClusterDecision& decision) noexcept;
    [[nodiscard]] Json json() const;
};

} // namespace strix::serve
