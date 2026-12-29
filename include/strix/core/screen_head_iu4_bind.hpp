#pragma once
#include "strix/core/screen_head_iu4.hpp"
#include <utility>

namespace strix::core::screen_head_iu4 {

// Local IDs address a contiguous G64 SOA slice. Only full-row scores
// (including exhaustive rescans) may cross the rank boundary.
struct Shard {
    unsigned offset, rows;

    constexpr bool admits(unsigned vocab, unsigned world) const {
        return (world == 1 || world == 2) && rows && vocab % world == 0 &&
               rows == vocab / world && (offset == 0 || (world == 2 && offset == rows));
    }
    constexpr std::size_t code_bytes(unsigned cols) const { return std::size_t(rows) * (cols / 2); }
    constexpr std::size_t scale_count(unsigned cols) const { return std::size_t(rows) * (cols / 64); }
};

struct ShardWinner {
    double score;
    unsigned id;
    unsigned rejected;

    static ShardWinner local(Shard shard, unsigned id, double score) {
        if (id >= shard.rows || !std::isfinite(score)) return {0, 0, 1};
        return {score, shard.offset + id, 0};
    }

    // A rejection dominates on both peers so they enter the same fallback collective.
    ShardWinner merge(ShardWinner peer) const {
        if (rejected || peer.rejected) return {0, 0, 1};
        return peer.score > score || (peer.score == score && peer.id < id) ? peer : *this;
    }
};

// Bind once per immutable G64 head. Both borrowed planes must outlive
// the binding. Inputs are contiguous post-normalization FP32 rows.
// Returns raw greedy results only, with the host binary64 score identity.
template<unsigned Width>
class BindingFor {
    ScreenHeadFor<Width> index;
    std::size_t vocab;

public:
    BindingFor(std::span<const std::uint8_t> codes, std::span<const std::uint16_t> scales)
        : index(codes, scales), vocab(codes.size() / (Width / 2)) {}
    BindingFor(const BindingFor &) = delete;
    BindingFor &operator=(const BindingFor &) = delete;

    std::size_t vocabulary() const noexcept { return vocab; }

    // One traversal of the rotated prefix for the entire batch.
    [[nodiscard]] std::vector<Result> argmax_batch(std::span<const float> hidden,
                                                   Options policy = {}) const {
        return index.run(hidden, policy);
    }

    [[nodiscard]] Result argmax_single(std::span<const float> hidden, Options policy = {}) const {
        if (hidden.size() != Width) throw std::invalid_argument("expected one IU4 hidden row");
        auto results = argmax_batch(hidden, policy);
        return std::move(results.front());
    }
};
using Binding = BindingFor<width>;

} // namespace strix::core::screen_head_iu4
