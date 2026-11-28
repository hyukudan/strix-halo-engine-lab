#pragma once

#include "minimax/dspark/hip_minimax_dspark.hpp"
#include "strix/minimax/engine.hpp"
#include "strix/spec/greedy_prefix.hpp"

#include <array>
#include <bit>

namespace strix::minimax::serve {

inline std::array<std::uint32_t, dspark::block> draft_block(
    engine::Engine& eng, dspark::DeviceDrafter& drafter, std::uint32_t slot,
    std::uint32_t anchor, std::uint64_t pos, std::uint32_t count) {
    drafter.forward_block(slot, eng.embed_row(anchor), eng.embed_row(dspark::noise_token), pos, nullptr);
    const auto [base, width] = eng.vocab_range();
    const float* logits = eng.head_logits(drafter.y(), dspark::block);
    std::array<std::uint32_t, dspark::block> tokens{};
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto mine = drafter.markov_step_host(anchor, logits + static_cast<std::size_t>(i) * width,
                                                   base, base + width, nullptr);
        const auto peer = eng.peer2(std::bit_cast<std::uint32_t>(mine.value), mine.id);
        anchor = dspark::combine(mine, {std::bit_cast<float>(peer[0]), peer[1]}).id;
        tokens[i] = anchor;
    }
    return tokens;
}

inline std::size_t kept_rows(std::span<const engine::Row> rows, std::span<const std::uint32_t> greedy) {
    std::array<std::uint32_t, dspark::block> drafts{};
    for (std::size_t i = 1; i < rows.size(); ++i) drafts[i - 1] = rows[i].token;
    return 1 + spec::greedy_matching_prefix(std::span(drafts).first(rows.size() - 1), greedy);
}

inline void append_draft_taps(dspark::DeviceDrafter& drafter, const engine::Row& first, const float* taps,
                              std::size_t kept, bool stage) {
    if (stage) drafter.append_deferred(first.slot, taps, kept, first.pos, nullptr);
    else drafter.append(first.slot, taps, kept, first.pos, nullptr);
}

}  // namespace strix::minimax::serve
