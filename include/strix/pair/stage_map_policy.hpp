#pragma once

#include "strix/model_description.hpp"
#include "strix/pair/stage_map.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace strix::pair {

// Row cost of one layer by sub-block, in ms per row: its recurrent mixer (gdn), its attention (qsa) and its
// feed-forward / MoE half (moe). A layer without a sub-block declares 0 for it. The mixer (gdn + qsa) runs before
// the layer's half cut, the feed-forward half after it.
struct LayerCostVector {
    double gdn = 0.0, qsa = 0.0, moe = 0.0;
    [[nodiscard]] double total() const noexcept { return gdn + qsa + moe; }
    [[nodiscard]] double first_half_share() const noexcept { return (gdn + qsa) / total(); }
};

struct StageMapPolicy {
    std::uint32_t virtual_stages;
    std::uint32_t min_layers;
    std::uint64_t max_windows;
    std::vector<double> layer_ms_per_row;       // one total per layer (the sum of its vector when vectors are declared)
    std::vector<LayerCostVector> layer_cost{};  // layer_cost_ms_per_row; empty for the flat declaration
    std::vector<double> layer_ms_per_pair{};    // attention cost per causal query/key pair; empty when not declared
    std::vector<double> rank_speed{};           // declared relative speed per rank; empty = equal ranks

    // The flat declaration replaces only the row cost: the causal-pair, seam and tail prices keep their existing
    // sources. A vector declaration also places each layer's half cut at its mixer share, and a declared pair cost
    // replaces the layer's pair price (all of it before the half cut: pairs are attention work).
    // The parser fills the optional vectors with one entry per layer; a policy built by hand must do the same.
    void require_layer_tables() const {
        if ((!layer_cost.empty() && layer_cost.size() != layer_ms_per_row.size()) ||
            (!layer_ms_per_pair.empty() && layer_ms_per_pair.size() != layer_ms_per_row.size()))
            throw std::invalid_argument("pair stage policy: layer_cost and layer_ms_per_pair need one entry per layer cost");
    }
    // Where the policy is bound to a world: declared rank speeds name every rank of it, no more and no fewer.
    void require_ranks(std::size_t world) const {
        if (!rank_speed.empty() && rank_speed.size() != world)
            throw std::invalid_argument("pair stage policy: rank_speed declares " + std::to_string(rank_speed.size()) +
                                        " ranks, the placement has " + std::to_string(world));
    }
    void apply_layer_costs(StageCostModel& costs) const {
        if (layer_ms_per_row.size() != costs.layers.size())
            throw std::invalid_argument("pair stage policy: wrong number of layer costs");
        require_layer_tables();
        for (std::size_t layer = 0; layer < layer_ms_per_row.size(); ++layer) {
            costs.layers[layer].ms_per_row = layer_ms_per_row[layer];
            if (!layer_cost.empty()) costs.layers[layer].first_half_row_share = layer_cost[layer].first_half_share();
            if (!layer_ms_per_pair.empty()) {
                costs.layers[layer].ms_per_pair = layer_ms_per_pair[layer];
                costs.layers[layer].first_half_pair_share = 1.0;
            }
        }
    }
    // Row cost of every layer for a window that starts after `context_rows` rows: the declared row cost plus the
    // pair cost of one row against that context (balance_map and balance_map_ranked take one number per layer).
    [[nodiscard]] std::vector<double> layer_ms_at(std::uint64_t context_rows) const {
        require_layer_tables();
        auto out = layer_ms_per_row;
        for (std::size_t layer = 0; layer < layer_ms_per_pair.size(); ++layer)
            out[layer] += layer_ms_per_pair[layer] * static_cast<double>(context_rows);
        return out;
    }
};

// [multi_device.prefill_stage_map]
//   virtual_stages, min_layers, max_windows   positive integers
//   layer_ms_per_row = [c0, c1, ...]                       one positive cost per layer, or
//   layer_cost_ms_per_row = [[gdn, qsa, moe], ...]          one vector per layer (each >= 0, sum > 0)
//   layer_ms_per_pair = [p0, p1, ...]                      optional, one per layer, >= 0
//   rank_speed = [s0, s1, ...]                             optional, positive, one per rank
[[nodiscard]] inline std::optional<StageMapPolicy> read_stage_map_policy(
    const model_description::ModelDescription& description, std::size_t layers) {
    const auto* section = description.find("multi_device.prefill_stage_map");
    if (!section) return std::nullopt;
    const auto* table = std::get_if<model_description::Value::Table>(&section->data);
    if (!table) throw std::invalid_argument("pair stage policy: prefill_stage_map must be a table");

    const auto positive_integer = [&](std::string_view key, std::uint64_t limit) {
        const auto entry = table->find(key);
        const auto* value = entry == table->end() ? nullptr : std::get_if<std::int64_t>(&entry->second.data);
        if (!value || *value <= 0 || static_cast<std::uint64_t>(*value) > limit)
            throw std::invalid_argument("pair stage policy: invalid " + std::string(key));
        return static_cast<std::uint64_t>(*value);
    };
    const auto array = [&](std::string_view key) -> const model_description::Value::Array* {
        const auto entry = table->find(key);
        if (entry == table->end()) return nullptr;
        const auto* values = std::get_if<model_description::Value::Array>(&entry->second.data);
        if (!values) throw std::invalid_argument("pair stage policy: " + std::string(key) + " must be an array");
        return values;
    };
    // NaN for anything that is not a number, so one range check refuses it.
    const auto number = [](const model_description::Value& value) {
        if (const auto* real = std::get_if<double>(&value.data)) return *real;
        if (const auto* integer = std::get_if<std::int64_t>(&value.data)) return static_cast<double>(*integer);
        return std::numeric_limits<double>::quiet_NaN();
    };

    StageMapPolicy policy{
        static_cast<std::uint32_t>(positive_integer("virtual_stages", std::numeric_limits<std::uint32_t>::max())),
        static_cast<std::uint32_t>(positive_integer("min_layers", std::numeric_limits<std::uint32_t>::max())),
        positive_integer("max_windows", std::numeric_limits<std::uint64_t>::max()),
        {},
    };
    const auto* flat = array("layer_ms_per_row");
    const auto* vectors = array("layer_cost_ms_per_row");
    if (flat && vectors)
        throw std::invalid_argument("pair stage policy: declare layer_ms_per_row or layer_cost_ms_per_row, not both");
    policy.layer_ms_per_row.reserve(layers);
    if (vectors) {
        if (vectors->size() != layers)
            throw std::invalid_argument("pair stage policy: layer_cost_ms_per_row needs one [gdn, qsa, moe] vector per model layer");
        for (const auto& value : *vectors) {
            const auto* parts = std::get_if<model_description::Value::Array>(&value.data);
            if (!parts || parts->size() != 3U)
                throw std::invalid_argument("pair stage policy: a layer cost vector is [gdn, qsa, moe]");
            const LayerCostVector cost{number((*parts)[0]), number((*parts)[1]), number((*parts)[2])};
            if (!(cost.gdn >= 0.0) || !(cost.qsa >= 0.0) || !(cost.moe >= 0.0) || !std::isfinite(cost.total()) ||
                !(cost.total() > 0.0))
                throw std::invalid_argument("pair stage policy: layer cost vectors must be finite, non-negative and not all zero");
            policy.layer_cost.push_back(cost);
            policy.layer_ms_per_row.push_back(cost.total());
        }
    } else {
        if (!flat || flat->size() != layers)
            throw std::invalid_argument("pair stage policy: layer_ms_per_row needs one cost per model layer");
        for (const auto& value : *flat) {
            const double cost = number(value);
            if (!std::isfinite(cost) || cost <= 0.0)
                throw std::invalid_argument("pair stage policy: layer_ms_per_row costs must be finite and positive");
            policy.layer_ms_per_row.push_back(cost);
        }
    }
    if (const auto* pairs = array("layer_ms_per_pair")) {
        if (pairs->size() != layers)
            throw std::invalid_argument("pair stage policy: layer_ms_per_pair needs one cost per model layer");
        for (const auto& value : *pairs) {
            const double cost = number(value);
            if (!std::isfinite(cost) || cost < 0.0)
                throw std::invalid_argument("pair stage policy: layer_ms_per_pair costs must be finite and non-negative");
            policy.layer_ms_per_pair.push_back(cost);
        }
    }
    if (const auto* speeds = array("rank_speed")) {
        if (speeds->size() < 2U)
            throw std::invalid_argument("pair stage policy: rank_speed needs one speed per rank");
        for (const auto& value : *speeds) {
            const double speed = number(value);
            if (!std::isfinite(speed) || speed <= 0.0)
                throw std::invalid_argument("pair stage policy: rank_speed values must be finite and positive");
            policy.rank_speed.push_back(speed);
        }
    }
    return policy;
}

namespace detail {
// Stage costs a planner may price: finite and non-negative. A NaN or an infinity would otherwise end as "no legal
// cuts" or as a map returned as if it were optimal.
inline void require_stage_costs(std::span<const double> layer_ms, double tail_ms) {
    if (!std::isfinite(tail_ms) || tail_ms < 0.0 ||
        std::ranges::any_of(layer_ms, [](double ms) { return !std::isfinite(ms) || ms < 0.0; }))
        throw std::invalid_argument("pair stage map: layer and tail costs must be finite and non-negative");
}
} // namespace detail

// balance_map for ranks of unequal speed. Stage s runs on rank s % world (world = rank_speed.size()) and takes its
// layers' time divided by that rank's relative speed; the cuts minimise the slowest stage. Equal speeds give exactly
// the cuts of balance_map. Scheduling only: every layer sees the same windows in prompt order, so the bits do not
// depend on the map.
[[nodiscard]] inline StageMap balance_map_ranked(std::span<const double> layer_ms, double tail_ms, std::uint32_t v,
    const std::function<bool(std::uint32_t)>& legal, std::span<const double> rank_speed) {
    const auto world = static_cast<unsigned>(rank_speed.size());
    if (world < 2U || std::ranges::any_of(rank_speed, [](double s) { return !std::isfinite(s) || !(s > 0.0); }))
        throw std::invalid_argument("pair stage map: rank speeds must be finite and positive, one per rank");
    detail::require_stage_costs(layer_ms, tail_ms);
    if (std::ranges::all_of(rank_speed, [&](double s) { return s == rank_speed.front(); }))
        return balance_map(layer_ms, tail_ms, v, legal, world);
    const auto layers = static_cast<std::uint32_t>(layer_ms.size());
    if (v == 0U || v > layers / world) throw std::invalid_argument("pair stage map: invalid world or more stages than layers");
    const std::uint32_t stages = world * v;
    std::vector<double> prefix(layers + 1U, 0.0);
    for (std::uint32_t l = 0; l < layers; ++l) prefix[l + 1U] = prefix[l] + layer_ms[l];
    // Finite inputs can still sum, or divide by a small speed, to infinity: such a table cannot be ordered.
    const double slowest_rank = *std::ranges::min_element(rank_speed);
    if (!std::isfinite((prefix[layers] + tail_ms) / slowest_rank))
        throw std::invalid_argument("pair stage map: layer costs over rank speeds are not finite");
    // Stage k (1-based) covers layers [a, b) on rank (k - 1) % world.
    const auto stage_ms = [&](std::uint32_t k, std::uint32_t a, std::uint32_t b) {
        return (prefix[b] - prefix[a] + (b == layers ? tail_ms : 0.0)) / rank_speed[(k - 1U) % world];
    };
    constexpr double inf = std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> best(stages + 1U, std::vector<double>(layers + 1U, inf));
    std::vector<std::vector<std::uint32_t>> from(stages + 1U, std::vector<std::uint32_t>(layers + 1U, 0U));
    best[0][0] = 0.0;
    for (std::uint32_t k = 1; k <= stages; ++k)
        for (std::uint32_t e = k; e <= layers; ++e) {
            if (e != layers && (k == stages || !legal(e))) continue;
            for (std::uint32_t a = k - 1U; a < e; ++a) {
                if (best[k - 1U][a] == inf) continue;
                const double worst = std::max(best[k - 1U][a], stage_ms(k, a, e));
                if (worst < best[k][e]) { best[k][e] = worst; from[k][e] = a; }
            }
        }
    if (best[stages][layers] == inf) throw std::invalid_argument("pair stage map: no legal cuts");
    StageMap map;
    map.world = world;
    map.cuts.assign(stages + 1U, StageCut(0U));
    for (std::uint32_t k = stages, e = layers; k > 0U; e = from[k][e], --k) map.cuts[k] = StageCut(e);
    map.validate(layers);
    return map;
}

// Slowest stage of `map` in ms per unit of the layer costs, with each stage on its rank's speed (what
// balance_map_ranked minimises; a planner compares maps with it).
[[nodiscard]] inline double slowest_stage_ms(const StageMap& map, std::span<const double> layer_ms, double tail_ms,
    std::span<const double> rank_speed) {
    if (map.layers() != layer_ms.size() || map.world != rank_speed.size())
        throw std::invalid_argument("pair stage map: the map, the layer costs and the rank speeds differ in size");
    detail::require_stage_costs(layer_ms, tail_ms);
    if (std::ranges::any_of(rank_speed, [](double s) { return !std::isfinite(s) || !(s > 0.0); }))
        throw std::invalid_argument("pair stage map: rank speeds must be finite and positive, one per rank");
    double slowest = 0.0;
    for (std::uint32_t s = 0; s < map.stages(); ++s) {
        if (map.cuts[s].half || map.cuts[s + 1U].half)
            throw std::invalid_argument("pair stage map: rank-speed pricing takes whole-layer cuts");
        double ms = s + 1U == map.stages() ? tail_ms : 0.0;
        for (std::uint32_t l = map.cuts[s].layer; l < map.cuts[s + 1U].layer; ++l) ms += layer_ms[l];
        slowest = std::max(slowest, ms / rank_speed[map.owner(s)]);
    }
    return slowest;
}

// Shares of a workload that ranks split between them (experts, prompt rows), proportional to rank speed and summing
// to 1. No rank falls below `min_share` (0 <= min_share <= 1 / ranks); the excess is taken from the others in
// proportion. Equal speeds give equal shares exactly.
[[nodiscard]] inline std::vector<double> rank_speed_shares(std::span<const double> rank_speed, double min_share = 0.0) {
    const auto ranks = rank_speed.size();
    if (ranks < 2U || std::ranges::any_of(rank_speed, [](double s) { return !std::isfinite(s) || !(s > 0.0); }))
        throw std::invalid_argument("rank speed shares: speeds must be finite and positive, one per rank");
    if (!(min_share >= 0.0) || min_share * static_cast<double>(ranks) > 1.0)
        throw std::invalid_argument("rank speed shares: min_share must lie in [0, 1 / ranks]");
    std::vector<double> shares(ranks, 1.0 / static_cast<double>(ranks));
    if (std::ranges::all_of(rank_speed, [&](double s) { return s == rank_speed.front(); })) return shares;
    // Relative to the fastest rank, so a sum of large finite speeds cannot overflow.
    const double fastest = *std::ranges::max_element(rank_speed);
    std::vector<double> relative(ranks);
    for (std::size_t r = 0; r < ranks; ++r) relative[r] = rank_speed[r] / fastest;
    // Ranks pinned at the floor keep it; the rest share what remains by speed. At most `ranks` rounds.
    std::vector<bool> pinned(ranks, false);
    for (std::size_t round = 0; round < ranks; ++round) {
        double free_speed = 0.0, remaining = 1.0;
        for (std::size_t r = 0; r < ranks; ++r) {
            if (pinned[r]) remaining -= min_share;
            else free_speed += relative[r];
        }
        bool changed = false;
        for (std::size_t r = 0; r < ranks; ++r) {
            if (pinned[r]) { shares[r] = min_share; continue; }
            shares[r] = remaining * relative[r] / free_speed;
            if (shares[r] < min_share) { pinned[r] = true; changed = true; }
        }
        if (!changed) break;
    }
    return shares;
}

// `count` indivisible units (experts) by `shares`: largest remainder, ties to the lower rank. With count >= ranks
// every rank with a positive share keeps at least one unit; a rank whose share is exactly 0 receives none.
[[nodiscard]] inline std::vector<std::uint32_t> apportion(std::uint32_t count, std::span<const double> shares) {
    const auto ranks = shares.size();
    const double sum = std::accumulate(shares.begin(), shares.end(), 0.0);
    if (ranks == 0U || !(sum > 0.999 && sum < 1.001) || std::ranges::any_of(shares, [](double s) { return !(s >= 0.0); }))
        throw std::invalid_argument("apportion: shares must be non-negative and sum to 1");
    std::vector<std::uint32_t> units(ranks, 0U);
    std::vector<double> remainder(ranks, 0.0);
    std::uint32_t given = 0;
    for (std::size_t r = 0; r < ranks; ++r) {
        const double exact = static_cast<double>(count) * shares[r] / sum;
        units[r] = static_cast<std::uint32_t>(std::min(std::floor(exact), static_cast<double>(count - given)));
        remainder[r] = exact - static_cast<double>(units[r]);
        given += units[r];
    }
    for (; given < count; ++given) {
        const auto next = static_cast<std::size_t>(std::ranges::max_element(remainder) - remainder.begin());
        ++units[next];
        remainder[next] -= 1.0;
    }
    if (count >= ranks)
        for (std::size_t r = 0; r < ranks; ++r) {
            if (units[r] != 0U || !(shares[r] > 0.0)) continue;
            const auto donor = static_cast<std::size_t>(std::ranges::max_element(units) - units.begin());
            --units[donor];
            ++units[r];
        }
    return units;
}

// Running relative speed of each rank from its own measurements: observe(rank, busy_ms, work) takes the time a rank
// was busy for `work` units (rows x layer cost of a stage step, tokens of a decode wave; the same unit on every
// rank). speeds() is relative to the fastest rank (1.0); until every rank has a sample it reports the prior. The
// deadband keeps a map or an expert partition from following noise: rebalance_due() turns true only when some
// rank's speed moved by more than `deadband` (relative) from the speeds last adopted with rebalance().
// Not thread-safe: one owner observes and reads it, or the caller serialises every call.
class RankSpeedCalibration {
public:
    explicit RankSpeedCalibration(std::size_t ranks, double alpha = 0.15, double deadband = 0.03)
        : RankSpeedCalibration(std::vector<double>(ranks, 1.0), alpha, deadband) {}
    // `prior`: the declared rank_speed of the policy (or the speeds of a previous run).
    RankSpeedCalibration(std::vector<double> prior, double alpha = 0.15, double deadband = 0.03)
        : alpha_(alpha), deadband_(deadband), ms_per_unit_(prior.size(), 0.0), adopted_(std::move(prior)) {
        if (adopted_.size() < 2U || !(alpha > 0.0 && alpha <= 1.0) || !(deadband >= 0.0) ||
            std::ranges::any_of(adopted_, [](double s) { return !std::isfinite(s) || !(s > 0.0); }))
            throw std::invalid_argument("rank speed calibration: two or more ranks, alpha in (0, 1], deadband >= 0");
        normalise(adopted_);
        if (std::ranges::any_of(adopted_, [](double s) { return !(s > 0.0); }))
            throw std::invalid_argument("rank speed calibration: prior speeds are too far apart to compare");
    }
    void observe(std::size_t rank, double busy_ms, double work) {
        if (rank >= ms_per_unit_.size()) throw std::out_of_range("rank speed calibration: rank outside the world");
        if (work == 0.0) return;  // A step without work cannot provide a cost per unit.
        const double sample = busy_ms / work;
        // An idle or unmeasured step is not a sample, nor is one whose speed (1 / sample) is not a finite number.
        if (!std::isfinite(sample) || !(sample > 0.0) || !std::isfinite(1.0 / sample)) return;
        auto& estimate = ms_per_unit_[rank];
        estimate = estimate > 0.0 ? estimate + alpha_ * (sample - estimate) : sample;
    }
    [[nodiscard]] bool calibrated() const noexcept {
        return std::ranges::all_of(ms_per_unit_, [](double ms) { return ms > 0.0; });
    }
    [[nodiscard]] std::vector<double> speeds() const {
        if (!calibrated()) return adopted_;
        std::vector<double> out(ms_per_unit_.size());
        for (std::size_t r = 0; r < out.size(); ++r) out[r] = 1.0 / ms_per_unit_[r];
        normalise(out);
        return out;
    }
    [[nodiscard]] bool rebalance_due() const {
        if (!calibrated()) return false;
        const auto now = speeds();
        for (std::size_t r = 0; r < now.size(); ++r)
            if (std::abs(now[r] - adopted_[r]) > deadband_ * adopted_[r]) return true;
        return false;
    }
    // Adopts the measured speeds as the new reference and returns them.
    std::vector<double> rebalance() {
        adopted_ = speeds();
        return adopted_;
    }
    [[nodiscard]] const std::vector<double>& adopted() const noexcept { return adopted_; }

private:
    static void normalise(std::vector<double>& speeds) {
        const double fastest = *std::ranges::max_element(speeds);
        for (auto& s : speeds) s /= fastest;
    }
    double alpha_, deadband_;
    std::vector<double> ms_per_unit_;
    std::vector<double> adopted_;
};

} // namespace strix::pair
