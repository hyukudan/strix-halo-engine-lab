#pragma once
#include "minimax_dspark_policy.hpp"
#include "minimax_verified_rows.hpp"

#include "minimax/dspark/hip_minimax_dspark.hpp"
#include "minimax/dspark/markov_cand.hpp"
#include "minimax/dspark/markov_form.hpp"
#include "strix/minimax/engine.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::minimax::serve {

// The candidate Markov chain of the served drafter (STRIX_MM_MARKOV=cand, the mm_defaults value the rank CLI already
// runs): one payload exchange per drafted block instead of 7 x (a scan of this rank's half of W2, a host sync and an
// 8-byte exchange). Both ranks hold the same form (agreed at startup) and call it in lockstep with the same inputs.
// Drafts only: the target verifies every proposed token, so emitted tokens are the target's greedy tokens either way.
struct CandChain {
    dspark::CandMarkov* markov = nullptr;  // nullptr = the full chain
    bool device_exchange = true;
    bool check = true;                     // one 8-byte chain-hash exchange per draft call (STRIX_MM_MARKOV_CHECK)
    std::uint64_t blocks = 0, fallbacks = 0, checks = 0;
};

using dspark::chain_hash;
using dspark::kChainHashSeed;

// One block's chain over the candidate set. false on both ranks alike (a nonfinite base logit in either half): the
// caller runs the full chain for that block. logits: this rank's head rows [7][vocabulary half] (device).
inline bool cand_block(engine::Engine& eng, CandChain& chain, const float* logits, std::uint32_t anchor,
                       std::array<std::uint32_t, dspark::block>& out) {
    static_assert(dspark::CandMarkov::kRows == dspark::block);
    using Cand = dspark::CandMarkov;
    const bool ok = chain.device_exchange
        ? chain.markov->draft(logits, anchor, Cand::DeviceExchange([&](const void* o, void* in, std::size_t b, hipStream_t s) {
              eng.exchange_device(o, in, b, s);
          }), out, nullptr)
        : chain.markov->draft(logits, anchor, Cand::Exchange([&](const void* o, void* in, std::size_t b) {
              eng.exchange_bytes(o, in, b);
          }), out, nullptr);
    ++(ok ? chain.blocks : chain.fallbacks);
    return ok;
}

// Both ranks must hold the same chains: the candidate lists are concatenated in rank order, so the picks agree only
// through the total order of the comparison. A mismatch is seen by both ranks and fails both.
inline void check_chains(engine::Engine& eng, CandChain& chain, std::uint64_t hash) {
    if (!chain.check) return;
    ++chain.checks;
    const auto theirs = eng.peer2(static_cast<std::uint32_t>(hash), static_cast<std::uint32_t>(hash >> 32U));
    if (theirs[0] != static_cast<std::uint32_t>(hash) || theirs[1] != static_cast<std::uint32_t>(hash >> 32U))
        throw std::runtime_error("markov cand: ranks disagree on the draft chain");
}

// Builds the [t_0, t_1, ..., t_{block-1}] previous-token array expected by DeviceDrafter::confidence_host():
// row 0 predicts t_1 from anchor t_0, row k predicts t_{k+1} from t_k. Any trailing positions past `tokens.size()`
// carry the last valid token id so confidence_kernel never indexes past vocab.
[[nodiscard]] inline std::array<std::uint32_t, dspark::block> block_confidence_prev(
    std::uint32_t anchor, std::span<const std::uint32_t> tokens) noexcept {
    std::array<std::uint32_t, dspark::block> prev{};
    std::uint32_t current = anchor;
    for (std::uint32_t i = 0; i < dspark::block; ++i) {
        prev[i] = current;
        if (i < tokens.size()) current = tokens[i];
    }
    return prev;
}

inline std::array<std::uint32_t, dspark::block> draft_block(
    engine::Engine& eng, dspark::DeviceDrafter& drafter, std::uint32_t slot,
    std::uint32_t anchor, std::uint64_t pos, std::uint32_t count, bool merge_peer = true,
    CandChain* cand = nullptr, std::array<float, dspark::block>* confidence = nullptr) {
    const std::uint32_t initial_anchor = anchor;
    drafter.forward_block(slot, eng.embed_row(anchor), eng.embed_row(dspark::noise_token), pos, nullptr);
    const auto [base, width] = eng.vocab_range();
    const float* logits = eng.head_logits(drafter.y(), dspark::block);
    std::array<std::uint32_t, dspark::block> tokens{};
    const auto fill_confidence = [&]() {
        if (confidence == nullptr) return;
        confidence->fill(0.0F);
        if (!dspark_confidence_enabled() || count == 0U) return;
        const auto prev = block_confidence_prev(initial_anchor, std::span<const std::uint32_t>(tokens.data(), count));
        const auto scores = drafter.confidence_host(prev, nullptr);
        for (std::uint32_t i = 0; i < count; ++i) (*confidence)[i] = scores[i];
    };
    // A slot owner's local-shard draft (merge_peer false) has no peer half to combine: it keeps its own chain.
    if (merge_peer && cand != nullptr && cand->markov != nullptr) {
        std::array<std::uint32_t, dspark::block> chain{};
        if (cand_block(eng, *cand, logits, anchor, chain)) {
            check_chains(eng, *cand, chain_hash(kChainHashSeed, chain));
            for (std::uint32_t i = 0; i < count; ++i) tokens[i] = chain[i];
            fill_confidence();
            return tokens;
        }
    }
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto mine = drafter.apply_transition_bias_host(anchor, logits + static_cast<std::size_t>(i) * width,
                                                   base, base + width, nullptr);
        anchor = mine.id;
        if (merge_peer) {
            const auto peer = eng.peer2(std::bit_cast<std::uint32_t>(mine.value), mine.id);
            anchor = dspark::combine(mine, {std::bit_cast<float>(peer[0]), peer[1]}).id;
        }
        tokens[i] = anchor;
    }
    fill_confidence();
    return tokens;
}

inline std::size_t kept_rows(std::span<const engine::Row> rows, std::span<const std::uint32_t> greedy) {
    return verified_rows(rows, greedy);
}

inline void append_draft_taps(dspark::DeviceDrafter& drafter, const engine::Row& first, const float* taps,
                              std::size_t kept, bool stage) {
    if (stage) drafter.append_deferred(first.slot, taps, kept, first.pos, nullptr);
    else drafter.append(first.slot, taps, kept, first.pos, nullptr);
}

}  // namespace strix::minimax::serve
