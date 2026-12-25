#pragma once

#include "strix/pair/placement_inputs.hpp"
#include "strix/serve/adaptive_cluster.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace strix::serve {

// Optional undirected link override between two ranks for heterogeneous interconnects
// (e.g. USB4 between a fast pair and TCP to a third worker).
struct ClusterLinkEdge {
    std::uint32_t a = 0;
    std::uint32_t b = 0;
    pair::tp::TripCost link{};
};

// Offline decode projection. Bind the checkpoint's partition spec and measured
// rates. The base step excludes routed banks and per-lane state. Its trips carry
// the bytes not already included in the observed one-lane exchange latency.
// split / replicated lane bytes can also include bandwidth-equivalent work.
// A projection alone never advertises a qualified serving route.
struct ClusterRoofline {
    pair::tp::StepModel base;
    double split_lane_bytes = 0;
    double replicated_lane_bytes = 0;
    double marginal_wire_bytes = 0; // sum over the trips, per additional lane
    // Optional heterogeneous pairwise link overrides (undirected). Pairs without an
    // explicit edge fall back to cluster.link.
    std::vector<ClusterLinkEdge> pairwise_links{};
    // Optional quantization granularity for column/head split shares (0 = continuous proportional shares).
    std::uint32_t split_units = 0;
};

namespace detail {

[[nodiscard]] inline bool compute_clique_shares(const std::vector<std::uint32_t>& members,
    const pair::partition::Cluster& cluster, double resident_bytes, std::uint32_t split_units,
    std::vector<double>& out_shares) {
    const std::size_t k = members.size();
    out_shares.assign(k, 0.0);
    std::vector<double> rates(k, 0.0);
    std::vector<double> caps(k, 1.0);
    double total_cap = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        const std::size_t r = members[i];
        rates[i] = cluster.rates[r];
        if (resident_bytes > 0.0 && r < cluster.memory_bytes.size() && cluster.memory_bytes[r] > 0.0) {
            caps[i] = std::min(1.0, cluster.memory_bytes[r] / resident_bytes);
        }
        total_cap += caps[i];
    }
    if (total_cap + 1e-12 < 1.0) return false;

    if (split_units > 0U) {
        std::vector<std::uint32_t> unit_caps(k, split_units);
        std::uint64_t total_unit_cap = 0;
        for (std::size_t i = 0; i < k; ++i) {
            const double raw = std::floor(caps[i] * static_cast<double>(split_units) + 1e-9);
            std::uint32_t cap_u = raw <= 0.0 ? 0U
                : raw >= static_cast<double>(split_units) ? split_units
                : static_cast<std::uint32_t>(raw);
            while (cap_u > 0U && static_cast<double>(cap_u) / static_cast<double>(split_units) > caps[i] + 1e-12) {
                --cap_u;
            }
            unit_caps[i] = cap_u;
            total_unit_cap += cap_u;
        }
        if (total_unit_cap < split_units) return false;

        // Discrete water-fill: preserve exact split_units quantization even when memory caps clamp ranks.
        std::vector<std::uint32_t> alloc(k, 0U);
        std::vector<bool> pinned(k, false);
        std::uint32_t remaining = split_units;
        for (std::size_t iter = 0; iter <= k && remaining > 0U; ++iter) {
            std::vector<std::size_t> active_idx;
            std::vector<double> active_rates;
            active_idx.reserve(k);
            active_rates.reserve(k);
            for (std::size_t i = 0; i < k; ++i) {
                if (!pinned[i] && unit_caps[i] > 0U) {
                    active_idx.push_back(i);
                    active_rates.push_back(rates[i]);
                }
            }
            if (active_idx.empty()) return false;
            const auto sub_shares = pair::tp::split_units(remaining, active_rates);
            bool exceeded = false;
            for (std::size_t a = 0; a < active_idx.size(); ++a) {
                const std::size_t i = active_idx[a];
                const std::uint32_t u = sub_shares[a].size();
                if (u > unit_caps[i]) {
                    alloc[i] = unit_caps[i];
                    pinned[i] = true;
                    remaining -= unit_caps[i];
                    exceeded = true;
                }
            }
            if (!exceeded) {
                for (std::size_t a = 0; a < active_idx.size(); ++a) {
                    alloc[active_idx[a]] = sub_shares[a].size();
                }
                remaining = 0U;
                break;
            }
        }
        if (remaining != 0U) return false;
        for (std::size_t i = 0; i < k; ++i) {
            out_shares[i] = static_cast<double>(alloc[i]) / static_cast<double>(split_units);
        }
        return true;
    }

    // Water-fill proportional to rank read rates subject to per-rank memory caps.
    std::vector<bool> pinned(k, false);
    double remaining = 1.0;
    for (std::size_t iter = 0; iter <= k; ++iter) {
        double active_rate = 0.0;
        for (std::size_t i = 0; i < k; ++i)
            if (!pinned[i]) active_rate += rates[i];
        if (!(active_rate > 0.0)) break;
        bool exceeded = false;
        for (std::size_t i = 0; i < k; ++i) {
            if (pinned[i]) continue;
            const double share = remaining * (rates[i] / active_rate);
            if (share > caps[i] + 1e-12) {
                out_shares[i] = caps[i];
                pinned[i] = true;
                remaining = std::max(0.0, remaining - caps[i]);
                exceeded = true;
            }
        }
        if (!exceeded) {
            for (std::size_t i = 0; i < k; ++i)
                if (!pinned[i]) out_shares[i] = remaining * (rates[i] / active_rate);
            break;
        }
    }
    double sum = 0.0;
    for (double s : out_shares) sum += s;
    return std::abs(sum - 1.0) <= 1e-6;
}

[[nodiscard]] inline pair::tp::TripCost clique_bottleneck_link(const std::vector<std::uint32_t>& members,
    const pair::partition::Cluster& cluster, const std::vector<ClusterLinkEdge>& edges) {
    if (edges.empty()) return cluster.link;
    auto edge_for = [&](std::uint32_t u, std::uint32_t v) -> pair::tp::TripCost {
        for (const auto& e : edges) {
            if ((e.a == u && e.b == v) || (e.a == v && e.b == u)) return e.link;
        }
        return cluster.link;
    };
    bool first = true;
    pair::tp::TripCost bottleneck{};
    for (std::size_t i = 0; i < members.size(); ++i) {
        for (std::size_t j = i + 1; j < members.size(); ++j) {
            const auto link = edge_for(members[i], members[j]);
            if (first) {
                bottleneck = link;
                first = false;
            } else {
                bottleneck.latency_ms = std::max(bottleneck.latency_ms, link.latency_ms);
                if (bottleneck.bytes_per_ms == 0.0 || link.bytes_per_ms == 0.0) {
                    bottleneck.bytes_per_ms = 0.0;
                } else {
                    bottleneck.bytes_per_ms = std::min(bottleneck.bytes_per_ms, link.bytes_per_ms);
                }
            }
        }
    }
    return bottleneck;
}

[[nodiscard]] inline std::vector<std::uint64_t> candidate_clique_masks(std::size_t n,
    const pair::partition::Cluster& cluster, const std::vector<ClusterLinkEdge>& edges) {
    std::vector<std::uint64_t> masks;
    auto add_unique = [&](std::uint64_t mask) {
        if (mask && std::find(masks.begin(), masks.end(), mask) == masks.end()) masks.push_back(mask);
    };
    if (n <= 6U) {
        const std::uint64_t total = 1ULL << n;
        for (std::uint64_t mask = 3U; mask < total; ++mask) {
            if ((mask & (mask - 1U)) != 0U) add_unique(mask);
        }
        return masks;
    }
    // Scalable path for N in [7, 64]: fastest-K cliques (K = 2..N) plus fast pairwise-edge cliques.
    std::vector<std::uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0U);
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        return cluster.rates[a] > cluster.rates[b];
    });
    std::uint64_t prefix = 1ULL << order[0];
    for (std::size_t k = 1; k < n; ++k) {
        prefix |= 1ULL << order[k];
        add_unique(prefix);
    }
    for (const auto& e : edges) {
        if (e.a < n && e.b < n && e.a != e.b) add_unique((1ULL << e.a) | (1ULL << e.b));
    }
    return masks;
}

} // namespace detail

[[nodiscard]] inline ClusterCurve project_cluster_curve(const pair::partition::Spec& model,
    const pair::partition::Cluster& cluster, const ClusterRoofline& profile, std::uint32_t max_width) {
    const auto physical = [](double x) { return std::isfinite(x) && x >= 0; };
    const auto wire_bytes = [&](double bytes, const pair::tp::TripCost& link) {
        return physical(bytes) && (!bytes || link.bytes_per_ms > 0);
    };
    const std::size_t n = cluster.rates.size();
    if (n < 2U || n > kMaxClusterWorkers || !max_width || !physical(cluster.link.latency_ms) ||
        !physical(cluster.link.bytes_per_ms) || !physical(model.expert_bytes) ||
        !physical(model.resident_bytes) || !physical(profile.base.fixed_ms) ||
        !physical(profile.base.split_bytes) || !physical(profile.base.replicated_bytes) ||
        !physical(profile.split_lane_bytes) || !physical(profile.replicated_lane_bytes) ||
        !wire_bytes(profile.marginal_wire_bytes, cluster.link))
        throw std::invalid_argument("cluster roofline: invalid width, step or link");
    if (cluster.memory_bytes.size() > n)
        throw std::invalid_argument("cluster roofline: memory_bytes exceeds rank count");
    for (double mem : cluster.memory_bytes)
        if (!physical(mem)) throw std::invalid_argument("cluster roofline: invalid memory_bytes");
    for (double rate : cluster.rates)
        if (!physical(rate) || !rate) throw std::invalid_argument("cluster roofline: invalid rate");
    for (const auto& trip : profile.base.trips)
        if (!wire_bytes(trip.bytes, cluster.link)) throw std::invalid_argument("cluster roofline: invalid trip");
    for (const auto& e : profile.pairwise_links) {
        if (e.a >= n || e.b >= n || e.a == e.b || !physical(e.link.latency_ms) || !physical(e.link.bytes_per_ms) ||
            !wire_bytes(profile.marginal_wire_bytes, e.link))
            throw std::invalid_argument("cluster roofline: invalid pairwise link");
        for (const auto& trip : profile.base.trips)
            if (!wire_bytes(trip.bytes, e.link)) throw std::invalid_argument("cluster roofline: invalid pairwise trip");
    }

    ClusterCurve curve;
    curve.local_ms.reserve(max_width);
    curve.lockstep_ms.reserve(max_width);
    curve.worker_local_ms.resize(n);

    std::vector<bool> worker_fits_whole(n, true);
    bool any_whole = false;
    for (std::size_t r = 0; r < n; ++r) {
        if (model.resident_bytes > 0.0 && r < cluster.memory_bytes.size() && cluster.memory_bytes[r] > 0.0 &&
            model.resident_bytes > cluster.memory_bytes[r]) {
            worker_fits_whole[r] = false;
        } else {
            curve.worker_local_ms[r].reserve(max_width);
            any_whole = true;
        }
    }

    // Prepare candidate TP(K) cliques with proportional (and memory-capped) shares.
    struct PreparedClique {
        std::uint64_t mask = 0;
        std::vector<std::uint32_t> members;
        std::vector<double> rates;
        std::vector<double> shares;
        pair::tp::TripCost link{};
        double rounds = 1.0;
        std::vector<double> step_ms;
    };
    std::vector<PreparedClique> cliques;
    for (const std::uint64_t mask : detail::candidate_clique_masks(n, cluster, profile.pairwise_links)) {
        PreparedClique c;
        c.mask = mask;
        for (std::uint32_t r = 0; r < n; ++r) {
            if ((mask >> r) & 1U) {
                c.members.push_back(r);
                c.rates.push_back(cluster.rates[r]);
            }
        }
        if (c.members.size() < 2U) continue;
        if (!detail::compute_clique_shares(c.members, cluster, model.resident_bytes, profile.split_units, c.shares))
            continue;
        c.link = detail::clique_bottleneck_link(c.members, cluster, profile.pairwise_links);
        c.rounds = static_cast<double>(pair::partition::detail::join_rounds(c.members.size(), cluster));
        c.step_ms.reserve(max_width);
        cliques.push_back(std::move(c));
    }

    auto step = profile.base;
    for (std::uint32_t i = 0; i < max_width; ++i) {
        const auto width = i + 1U;
        const double active = model.experts ? model.experts *
            pair::place::expert_union_fraction(model.top_k, model.experts, width) : 0;
        step.split_bytes = profile.base.split_bytes + profile.split_lane_bytes * width +
                           active * model.layers * model.expert_bytes;
        step.replicated_bytes = profile.base.replicated_bytes + profile.replicated_lane_bytes * width;

        double best_local = std::numeric_limits<double>::infinity();
        for (std::size_t r = 0; r < n; ++r) {
            if (!worker_fits_whole[r]) continue;
            const double alone = (step.split_bytes + step.replicated_bytes) / cluster.rates[r] + step.fixed_ms;
            if (!physical(alone) || !(alone > 0.0))
                throw std::invalid_argument("cluster roofline: invalid projected local price");
            curve.worker_local_ms[r].push_back(alone);
            best_local = std::min(best_local, alone);
        }
        // If no single rank fits the whole model in memory, keep the fastest rank's compute
        // roofline as the reference local curve while leaving worker_local_ms[r] empty.
        if (!any_whole) {
            for (std::size_t r = 0; r < n; ++r) {
                const double alone = (step.split_bytes + step.replicated_bytes) / cluster.rates[r] + step.fixed_ms;
                if (!physical(alone) || !(alone > 0.0))
                    throw std::invalid_argument("cluster roofline: invalid projected local price");
                best_local = std::min(best_local, alone);
            }
        }
        if (!physical(best_local) || !(best_local > 0.0))
            throw std::invalid_argument("cluster roofline: invalid projected price");
        curve.local_ms.push_back(best_local);

        double best_clique_ms = std::numeric_limits<double>::infinity();
        for (auto& c : cliques) {
            const auto estimate = pair::tp::estimate(step, c.rates, c.shares, c.link);
            const double wire = profile.marginal_wire_bytes > 0
                ? (profile.marginal_wire_bytes * i / c.link.bytes_per_ms) * c.rounds : 0.0;
            const double group_ms = estimate.compute_ms + estimate.link_ms * c.rounds + wire;
            if (!physical(group_ms) || !(group_ms > 0.0))
                throw std::invalid_argument("cluster roofline: invalid projected price");
            c.step_ms.push_back(group_ms);
            best_clique_ms = std::min(best_clique_ms, group_ms);
        }
        curve.lockstep_ms.push_back(std::isfinite(best_clique_ms) ? best_clique_ms : 0.0);
    }

    curve.tp_cliques.reserve(cliques.size());
    for (auto& c : cliques) curve.tp_cliques.push_back({c.mask, std::move(c.step_ms)});
    return curve;
}

} // namespace strix::serve
