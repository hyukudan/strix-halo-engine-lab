#pragma once

#include "strix/exec/layer_sweep.hpp"
#include "strix/models/magi2/magi2_uma_residency.hpp"

#include <span>
#include <vector>

namespace strix::magi2 {
// Local expert file is headerless, in routed-layer, head, expert order.
// Each record concatenates the four planes in slot_offsets order. Fixed
// tensors including secondary tables live separately; no remote file needed.
struct RankShard {
    Bytes first_head, head_count, expert_payload, fixed_payload;

    Bytes offset(Bytes key) const {
        const auto id = key % experts_per_layer;
        const auto head = id / uma::width;
        if (key >= expert_instances || head < first_head || head >= first_head + head_count)
            throw std::out_of_range("nonlocal MAGI-2 expert");
        return ((key / experts_per_layer) * head_count * uma::width +
                id - first_head * uma::width) * slot_bytes;
    }
};

inline RankShard rank_shard(const uma::Plan& plan, Bytes rank) {
    if (rank >= plan.ranks) throw std::out_of_range("invalid MAGI-2 rank");
    const auto count = uma::heads / plan.ranks;
    return {rank * count, count, expert_instances / plan.ranks * slot_bytes, plan.fixed_per_rank};
}

inline RankShard admit_shard(const uma::Plan& plan, Bytes rank, Bytes first_head, Bytes head_count,
                             Bytes expert_payload, Bytes fixed_payload, Bytes disk_budget) {
    const auto shard = rank_shard(plan, rank);
    if (first_head != shard.first_head || head_count != shard.head_count ||
        expert_payload != shard.expert_payload || fixed_payload != shard.fixed_payload ||
        expert_payload > disk_budget || fixed_payload > disk_budget - expert_payload)
        throw std::invalid_argument("invalid or oversized MAGI-2 rank shard");
    return shard;
}

// Frequencies are indexed by global routed-layer, head. Empty means equal
// frequencies. Warm the pinned list once, then reuse it across evaluations.
class SweepScheduler {
    std::array<std::vector<Bytes>, moe_layers> cold_;
    std::vector<Bytes> pinned_;
    Bytes bank_slots_{};
public:
    SweepScheduler(const uma::Plan& plan, Bytes rank, std::span<const uma::Counts> frequency = {}) {
        const auto shard = rank_shard(plan, rank);
        if (!frequency.empty() && frequency.size() != moe_layers * uma::heads)
            throw std::invalid_argument("incomplete MAGI-2 frequency trace");
        for (Bytes l = 0; l < moe_layers; ++l) {
            for (Bytes h = shard.first_head; h < shard.first_head + shard.head_count; ++h) {
                auto order = uma::natural_order();
                if (!frequency.empty()) {
                    const auto& counts = frequency[l * uma::heads + h];
                    std::stable_sort(order.begin(), order.end(),
                        [&](auto a, auto b) { return counts[a] > counts[b]; });
                }
                uma::Set pins;
                for (Bytes i = 0; i < plan.quota(l, h); ++i) pins.set(order.at(i));
                for (Bytes i = 0; i < uma::width; ++i)
                    (pins[i] ? pinned_ : cold_[l]).push_back(l * experts_per_layer + h * uma::width + i);
            }
            bank_slots_ = std::max<Bytes>(bank_slots_, cold_[l].size());
        }
    }
    std::span<const Bytes> pinned() const { return pinned_; }
    std::span<const Bytes> cold(Bytes layer) const { return cold_.at(layer); }
    Bytes bank_bytes_required() const { return bank_slots_ * slot_bytes; }

    void admit_staging(Bytes reserve, Bytes workspace, Bytes ring) const {
        if (workspace > reserve || ring > reserve - workspace ||
            bank_bytes_required() > (reserve - workspace - ring) / 2)
            throw std::invalid_argument("insufficient MAGI-2 sweep reserve");
    }

    // The schedule and both destination banks must outlive the returned run.
    template<class Upload>
    exec::LayerSweep run(Upload upload) const & {
        return {moe_layers, [this, upload = std::move(upload)](Bytes l, Bytes bank, std::stop_token stop) mutable {
            if (!cold(l).empty()) upload(cold(l), bank, stop);
        }};
    }
    template<class Upload> exec::LayerSweep run(Upload) const && = delete;
};
} // namespace strix::magi2
