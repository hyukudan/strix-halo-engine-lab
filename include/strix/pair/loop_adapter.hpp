#pragma once
// The low-rank A projection consumes the complete row. B accumulates into precisely
// the columns owned by the trunk projection, in the same compact order as its state.
#include "strix/core/loop_adapter.hpp"
#include "strix/pair/split_plan.hpp"
#include "strix/pair/tp_layout.hpp"

#include <array>

namespace strix::pair::tp {

struct AdapterColumns {
    std::span<const Segment> qkv;
    Segment query, kv, hidden, mlp;
    unsigned value_heads;  // alpha and beta are replicated before selecting local heads

    [[nodiscard]] std::vector<Segment> rows(core::AdapterSite site) const {
        using S = core::AdapterSite;
        switch (site) {
        case S::gdn_qkv: return {qkv.begin(), qkv.end()};
        case S::gdn_a: case S::gdn_b: return {{0U, value_heads}};
        case S::attn_q: return {query};
        case S::attn_k: case S::attn_v: return {kv};
        case S::gdn_out: case S::attn_o: case S::mlp_down: return {hidden};
        case S::mlp_up: return {mlp};
        case S::count: break;
        }
        throw std::invalid_argument("TP adapter: unknown projection site");
    }
};

// Four joins per visit: mixed heads, output projection, gated MLP, down.
// The first and third can carry prepared halves only for an IU4-only consumer.
struct LoopLayerTraffic {
    unsigned heads = 0, width = 0;
    std::array<std::uint64_t, 4> trunk{}, folded{};

    void add_fold(core::AdapterSite site, std::uint64_t bytes) {
        using S = core::AdapterSite;
        switch (site) {
        case S::attn_q: case S::attn_k: case S::attn_v: case S::gdn_qkv: folded[0] += bytes; return;
        case S::gdn_out: case S::attn_o: folded[1] += bytes; return;
        case S::mlp_up: folded[2] += bytes; return;
        case S::mlp_down: folded[3] += bytes; return;
        case S::gdn_a: case S::gdn_b: return;  // replicated
        case S::count: break;
        }
        throw std::invalid_argument("TP adapter: unknown folded projection");
    }
};

struct LoopTraffic {
    std::vector<split::Stage> stages;
    double gather_row = 0;  // mean joined bytes for the trunk link probe
};

// Price the actual visit order, split units and local B rows. The remaining
// bytes (including A, entry, mixers and gains) are read in full on both ranks.
[[nodiscard]] inline LoopTraffic loop_traffic(const core::LoopPlan& plan, std::span<const LoopLayerTraffic> layers,
                                             std::uint64_t pass_bytes, unsigned hidden, unsigned intermediate,
                                             unsigned unit, bool halves, std::uint64_t head_bytes,
                                             unsigned split_vocab, bool full_logits) {
    core::require_fixed_loop_exit(plan);
    if (!plan.valid() || !plan.looped() || plan.kv != core::LoopKv::per_pass || plan.state != core::LoopState::per_pass ||
        plan.layers != layers.size() || !unit || !hidden || !intermediate || hidden % unit || intermediate % unit ||
        split_vocab % unit)
        throw std::invalid_argument("invalid looped TP geometry");
    LoopTraffic out;
    auto& stages = out.stages;
    stages = split::uniform_layers(plan.visits(), 0, 1, 4, 0, 0);
    auto remaining = pass_bytes;
    const auto charge = [&](std::uint64_t bytes) {
        if (bytes > remaining) throw std::invalid_argument("looped TP shares exceed the one-rank pass");
        remaining -= bytes;
        return static_cast<double>(bytes);
    };
    for (unsigned v = 0; v < plan.visits(); ++v) {
        const auto visit = plan.visit(v);
        const auto& layer = layers[visit.physical_layer];
        if (!layer.heads || !layer.width) throw std::invalid_argument("empty looped TP heads");
        const bool adapted = visit.pass || !plan.is_core(visit.physical_layer);
        const auto operand = [&](unsigned consumer) { return halves && !(adapted && layer.folded[consumer]) ? 2.0 : 4.0; };
        const unsigned units[] = {layer.heads, hidden / unit, intermediate / unit, hidden / unit};
        const double joined[] = {operand(1) * layer.width, 4.0 * hidden, operand(3) * intermediate, 4.0 * hidden};
        for (unsigned i = 0; i < 4U; ++i) {
            auto& stage = stages[std::size_t{v} * 4U + i];
            stage.axis = i ? split::Axis::columns : split::Axis::heads;
            stage.units = units[i];
            stage.bytes = charge(layer.trunk[i]);
            if (adapted) stage.bytes += charge(layer.folded[i]);
            stage.join_bytes_per_row = joined[i];
            out.gather_row += joined[i];
        }
    }
    out.gather_row /= static_cast<double>(stages.size());
    if (split_vocab) {
        stages.push_back({.name = "head", .layer = plan.visits() - 1U, .axis = split::Axis::vocab,
                          .units = split_vocab / unit, .bytes = charge(head_bytes),
                          .join = full_logits ? split::Join::gather : split::Join::pick,
                          .join_bytes_per_row = full_logits ? 4.0 * split_vocab : 8.0});
    }
    stages.push_back({.name = "replicated", .layer = plan.visits() - 1U, .bytes = static_cast<double>(remaining)});
    return out;
}

}  // namespace strix::pair::tp
