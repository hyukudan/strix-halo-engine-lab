#pragma once

#include "strix/pair/placement_inputs.hpp"
#include "strix/serve/adaptive_cluster.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace strix::serve {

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
};

[[nodiscard]] inline ClusterCurve project_cluster_curve(const pair::partition::Spec& model,
    const pair::partition::Cluster& cluster, const ClusterRoofline& profile, std::uint32_t max_width) {
    const auto physical = [](double x) { return std::isfinite(x) && x >= 0; };
    const auto wire_bytes = [&](double bytes) {
        return physical(bytes) && (!bytes || cluster.link.bytes_per_ms > 0);
    };
    if (cluster.rates.size() != 2 || !max_width || !physical(cluster.link.latency_ms) ||
        !physical(cluster.link.bytes_per_ms) || !physical(model.expert_bytes) ||
        !physical(profile.base.fixed_ms) || !physical(profile.base.split_bytes) ||
        !physical(profile.base.replicated_bytes) || !physical(profile.split_lane_bytes) ||
        !physical(profile.replicated_lane_bytes) || !wire_bytes(profile.marginal_wire_bytes))
        throw std::invalid_argument("cluster roofline: invalid width, step or link");
    for (double rate : cluster.rates)
        if (!physical(rate) || !rate) throw std::invalid_argument("cluster roofline: invalid rate");
    for (const auto& trip : profile.base.trips)
        if (!wire_bytes(trip.bytes)) throw std::invalid_argument("cluster roofline: invalid trip");
    constexpr std::array<double, 2> shares{0.5, 0.5};
    ClusterCurve curve;
    curve.local_ms.reserve(max_width);
    curve.lockstep_ms.reserve(max_width);
    auto step = profile.base;
    for (std::uint32_t i = 0; i < max_width; ++i) {
        const auto width = i + 1U;
        const double active = model.experts ? model.experts *
            pair::place::expert_union_fraction(model.top_k, model.experts, width) : 0;
        step.split_bytes = profile.base.split_bytes + profile.split_lane_bytes * width +
                           active * model.layers * model.expert_bytes;
        step.replicated_bytes = profile.base.replicated_bytes + profile.replicated_lane_bytes * width;
        const auto estimate = pair::tp::estimate(step, cluster.rates, shares, cluster.link);
        const double wire = profile.marginal_wire_bytes > 0 ? profile.marginal_wire_bytes * i / cluster.link.bytes_per_ms : 0;
        if (!physical(estimate.one_rank_ms) || !estimate.one_rank_ms ||
            !physical(estimate.group_ms + wire) || !(estimate.group_ms + wire > 0))
            throw std::invalid_argument("cluster roofline: invalid projected price");
        curve.local_ms.push_back(estimate.one_rank_ms);
        curve.lockstep_ms.push_back(estimate.group_ms + wire);
    }
    return curve;
}

} // namespace strix::serve
