#pragma once
// Shared deployment provider for engines whose pair executors are organized by layer:
//   pipeline       each rank keeps its layer range (embedding on rank 0, head on the last rank) and that range's state;
//   tp2            each rank keeps the whole model and the whole state, plus the step's gather buffers;
//   disaggregated  the pair prefills by layer range, then rank 0 receives the peer's layer state and decodes alone,
//                  so rank 0 keeps the whole model and the whole state.
// The engine binds only its own calculators: the checkpoint tensor census per layer and its per-layer state at a
// context. Only the topologies whose executor the binary links are advertised. No model-size table lives here.

#include <algorithm>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "strix/deploy/binding.hpp"
#include "strix/deploy/plan.hpp"
#include "strix/pair/partition.hpp"
#include "strix/plan/rank_split.hpp"

namespace strix::deploy {

struct LayerInventory {
    std::string model;
    std::string profile = "exact";              // active profile of the binary
    std::string link;                           // pair transport the binary opens
    std::vector<std::string> topologies;        // executors present, in preference order
    std::vector<std::uint64_t> layer_weights;   // per layer, from the checkpoint tensor census
    std::uint64_t embed_weights = 0, head_weights = 0;
    std::uint64_t whole_model_weights = 0;      // kept only by a rank holding the whole model (e.g. a next-token block)
    // Per-sequence state of one layer at `context` positions (caches, recurrent state, rings).
    std::function<std::uint64_t(std::uint32_t layer, std::uint32_t context)> layer_state;
    std::uint64_t seam_row_bytes = 0;           // one row crossing the stage boundary
    std::uint32_t prefill_rows = 0;             // rows of one prefill window (seam frames)
    std::uint64_t tp_gather_bytes = 0;          // tp2 join buffers per rank
    std::uint32_t cut = 0;                      // runtime layer cut; 0 = the shared uniform cut
    std::uint32_t decoder = 0;                  // disaggregated: the rank that receives the state and decodes
    std::uint32_t max_slots = 1;                // sessions one rank may hold; each keeps its own layer state
    std::uint64_t decode_seam_row_bytes = 0;     // zero uses the prefill seam row for the per-step receipt
    [[nodiscard]] std::uint32_t layers() const { return static_cast<std::uint32_t>(layer_weights.size()); }
    [[nodiscard]] std::uint32_t pipeline_cut() const { return cut ? cut : strix::plan::uniform_rank_cut(layers()); }
    [[nodiscard]] std::uint64_t decode_seam_bytes() const { return decode_seam_row_bytes ? decode_seam_row_bytes : seam_row_bytes; }
};

class LayerPairProvider final : public FootprintProvider {
public:
    explicit LayerPairProvider(const LayerInventory& inventory,
                               std::span<const pair::partition::Group> groups = {}) : inv_(inventory), groups_(groups) {
        if (inv_.layers() < 2 || !inv_.layer_state) throw std::invalid_argument("layer pair inventory incomplete");
        if (groups_.empty() && (inv_.pipeline_cut() == 0 || inv_.pipeline_cut() >= inv_.layers()))
            throw std::invalid_argument("layer pair cut outside the model");
        if (!groups_.empty()) {
            std::uint32_t end = 0;
            for (std::size_t rank = 0; rank < groups_.size(); ++rank) {
                const auto& g = groups_[rank];
                if (g.ranks.size() != 1U || g.ranks.front() != rank || g.layer_begin != end || g.layer_end <= end)
                    throw std::invalid_argument("pipeline groups must be contiguous nonempty layer ranges in rank order");
                end = g.layer_end;
            }
            if (groups_.size() < 2U || end != inv_.layers())
                throw std::invalid_argument("pipeline groups must cover the model across at least two ranks");
        }
    }
    std::string model() const override { return inv_.model; }
    std::vector<std::string> topologies() const override { return inv_.topologies; }
    std::vector<Format> formats(const std::string&) const override { return {{"native", "native"}}; }
    std::uint32_t max_slots() const override { return inv_.max_slots ? inv_.max_slots : 1U; }
    Footprint footprint(const Spec& spec, const Candidate& c, std::uint32_t rank) const override {
        if (spec.profile != "auto" && spec.profile != inv_.profile)
            throw std::invalid_argument("profile pin differs from active profile");
        if (c.topology == "pipeline" && !groups_.empty()) {
            if (c.ranks != groups_.size() || rank >= c.ranks)
                throw std::invalid_argument(inv_.model + " pipeline groups must match the measured nodes");
        } else if (c.ranks != 2 || rank > 1) {
            throw std::invalid_argument(inv_.model + " pair binding requires two measured nodes");
        }
        if (!inv_.link.empty() && spec.link != inv_.link && !(spec.link == "usb4-auto" && inv_.link == "usb4auto"))
            throw std::invalid_argument("deployment link differs from the pair transport");
        const auto cut = inv_.pipeline_cut(), layers = inv_.layers();
        Footprint f;
        const auto range = [&](std::uint32_t begin, std::uint32_t end, Footprint& out) {
            out.kv_total = 0;
            for (auto l = begin; l < end; ++l) {
                out.weights = checked_add(out.weights, inv_.layer_weights[l]);
                out.kv_total = checked_add(out.kv_total, checked_mul(inv_.layer_state(l, c.context), c.slots ? c.slots : 1U));
            }
            if (begin == 0) out.weights = checked_add(out.weights, inv_.embed_weights);
            if (end == layers) out.weights = checked_add(out.weights, inv_.head_weights);
            if (begin == 0 && end == layers) out.weights = checked_add(out.weights, inv_.whole_model_weights);
        };
        // One window's seam frame in each direction.
        const auto frames = checked_mul(checked_mul(2, inv_.seam_row_bytes), inv_.prefill_rows ? inv_.prefill_rows : 1U);
        if (c.topology == "pipeline") {
            if (groups_.empty()) range(rank ? cut : 0, rank ? layers : cut, f);
            else range(groups_[rank].layer_begin, groups_[rank].layer_end, f);
            f.staging = frames;
        } else if (c.topology == "tp2") {
            range(0, layers, f);
            f.staging = inv_.tp_gather_bytes;
        } else if (c.topology == "disaggregated") {
            if (inv_.decoder > 1) throw std::invalid_argument("disaggregated decoder outside the pair");
            if (rank == inv_.decoder) {
                range(0, layers, f);
                Footprint peer;
                range(rank ? 0 : cut, rank ? cut : layers, peer);
                // The peer's layer state arrives once after the prefill.
                f.staging = checked_add(frames, peer.kv_total);
            } else {
                range(rank ? cut : 0, rank ? layers : cut, f);
                f.staging = frames;
            }
        } else {
            throw std::invalid_argument(inv_.model + ": topology " + c.topology + " has no executor in this binary");
        }
        return f;
    }

private:
    const LayerInventory& inv_;
    std::span<const pair::partition::Group> groups_;
};

// Resolve a pair spec through the shared planner and record the layer cut in the plan.
[[nodiscard]] inline Plan resolve_layer_pair(Spec spec, const std::vector<DeviceFacts>& devices, const LayerInventory& inv,
                                            std::span<const pair::partition::Group> groups = {}) {
    if (!spec.nodes) spec.nodes = static_cast<std::uint32_t>(devices.size());
    if (spec.link == "auto" && !inv.link.empty()) spec.link = inv.link;
    const auto requested = spec.topology == "replicas" ? std::string("replica") : spec.topology;
    if (requested != "auto" && std::find(inv.topologies.begin(), inv.topologies.end(), requested) == inv.topologies.end()) {
        Plan refused;
        refused.requested = std::move(spec);
        refused.devices = devices;
        refused.refusal = inv.model + ": topology " + requested + " has no executor in this binary";
        return refused;
    }
    auto plan = resolve(spec, devices, LayerPairProvider(inv, groups));
    if (!plan.refused) {
        const bool pipeline = plan.chosen.topology == "pipeline" && !groups.empty();
        const auto cut = pipeline ? groups.front().layer_end : inv.pipeline_cut();
        plan.route_json = "{\"scope\":\"layer-pair\",\"cut\":" + std::to_string(cut) +
            ",\"prefill_rows\":" + std::to_string(inv.prefill_rows) + ",\"decoder\":" + std::to_string(inv.decoder) +
            ",\"workspace\":\"margin\"";
        if (pipeline && groups.size() > 2U) {
            plan.route_json += ",\"cuts\":[" + std::to_string(cut);
            for (const auto& g : groups.subspan(1, groups.size() - 2U))
                plan.route_json += "," + std::to_string(g.layer_end);
            plan.route_json += ']';
        }
        plan.route_json += '}';
    }
    return plan;
}

// For a rank runner that has already selected its executor and context. A
// cheaper placement in the inventory cannot qualify a different execution.
[[nodiscard]] inline Plan resolve_bound_layer_pair(Spec spec, const std::vector<DeviceFacts>& devices,
                                                   const LayerInventory& inv, const std::string& topology,
                                                   std::uint32_t context) {
    if (spec.topology == "auto") spec.topology = topology;
    if (!pinned(spec, "context")) spec.context = context;
    if (spec.topology != topology || spec.context != context) {
        Plan refused;
        refused.refusal = spec.topology != topology ? "deployment topology differs from selected executor " + topology
                                                    : "deployment context differs from selected context";
        refused.requested = std::move(spec);
        refused.devices = devices;
        return refused;
    }
    return resolve_layer_pair(std::move(spec), devices, inv);
}

} // namespace strix::deploy
