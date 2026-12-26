#pragma once

// Shared parallel block-drafter chain traits and host scoring/fusion helpers (home: strix::spec, vendor-free).
// Parameterizes block-draft variants (e.g., slot0 + hidden_correction vs fuse012 + logit_correction + LC confidence)
// as data/traits rather than duplicating per-version pipelines in model directories.
#include "strix/spec/block/block_parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::spec::block_chain {

// Per-slot autoregressive correction chain applied after the parallel draft trunk's final norm.
enum class ChainCorrection : std::uint8_t {
    none,             // uncorrected argmax on base logits
    hidden_residual,  // y_j' = bf(y_j + C(y_j, E(prev))), gather full LM head [vocab][hidden], rescore head . y_j'
    logit_low_rank,   // r_j = LC(y_j, E(prev)) [lc_rank], gather low-rank out_proj [vocab][lc_rank],
                      // rescore base[id] + slot_scale[j] * bf(lc_out[id] . r_j)
};

// Pure-data traits of one parallel block drafter's fusion, proposal layout, correction chain, and confidence head.
struct BlockChainTraits {
    Fusion fusion = Fusion::slot0;
    ChainCorrection correction = ChainCorrection::hidden_residual;
    bool anchor_proposes = false;     // true: row j proposes slot j (R = k); false: row j + 1 proposes slot j (R = k + 1)
    bool confidence_with_lc = false;  // true: confidence head reads [y_j, bf(slot_scale[j] * r_j)]
    std::uint32_t hidden = 0;
    std::uint32_t vocab = 0;
    std::uint32_t candidates = 256;   // top-K candidate shortlist width per slot (0 = full vocab)
    std::uint32_t lc_ff = 0;          // logit_low_rank SwiGLU intermediate width
    std::uint32_t lc_rank = 0;        // logit_low_rank bottleneck rank
    std::uint32_t lc_slots = 0;       // max slots covered by slot_scale
};

// Row index of proposal 0 within the draft block (0 when anchor_proposes, 1 otherwise).
[[nodiscard]] constexpr std::uint32_t proposal_row_offset(const BlockChainTraits& t) noexcept {
    return t.anchor_proposes ? 0U : 1U;
}

// Minimum valid block row count (1 when anchor_proposes, 2 otherwise).
[[nodiscard]] constexpr std::uint32_t min_block_rows(const BlockChainTraits& t) noexcept {
    return t.anchor_proposes ? 1U : 2U;
}

// Draft block rows required to emit `k` proposals (prefix = 0).
[[nodiscard]] constexpr std::uint32_t block_rows_for(const BlockChainTraits& t, std::uint32_t k) noexcept {
    return k == 0U ? 0U : k + proposal_row_offset(t);
}

// Maximum proposals that fit within `max_rows` draft block rows.
[[nodiscard]] constexpr std::uint32_t max_proposals_for_rows(const BlockChainTraits& t, std::uint32_t max_rows) noexcept {
    if (t.anchor_proposes) return max_rows;
    return max_rows > 0U ? max_rows - 1U : 0U;
}

// Effective shortlist width clamped to [1, vocab].
[[nodiscard]] constexpr std::uint32_t effective_candidates(const BlockChainTraits& t) noexcept {
    if (t.vocab == 0U) return 0U;
    return (t.candidates > 0U && t.candidates < t.vocab) ? t.candidates : t.vocab;
}

// Width of each gathered candidate row (lc_rank for logit_low_rank, hidden for hidden_residual / none).
[[nodiscard]] constexpr std::uint32_t gather_width(const BlockChainTraits& t) noexcept {
    return t.correction == ChainCorrection::logit_low_rank ? t.lc_rank : t.hidden;
}

// Input width of the per-slot confidence head.
[[nodiscard]] constexpr std::uint32_t confidence_width(const BlockChainTraits& t) noexcept {
    return t.hidden + (t.confidence_with_lc ? t.lc_rank : 0U);
}

// Number of leading block rows fused with the anchor's eh projection.
[[nodiscard]] constexpr std::uint32_t fusion_slots(const BlockChainTraits& t, std::uint32_t rows) noexcept {
    switch (t.fusion) {
    case Fusion::none: return 0U;
    case Fusion::slot0: return std::min(rows, 1U);
    case Fusion::fuse012: return std::min(rows, 3U);
    case Fusion::every_row: return rows;
    }
    return 0U;
}

// Validates trait consistency; throws std::invalid_argument on invalid geometry or incompatible flags.
void validate(const BlockChainTraits& t);

// Applies an optional block-size override (0 = keep policy default) bounded by `max_verify_rows` and validates.
// When `policy.logit_correction` is set, refuses overrides above `policy.block` (the model's slot_scale table).
[[nodiscard]] BlockPolicy override_block_policy(BlockPolicy policy, std::uint32_t block_override,
                                                std::uint32_t max_verify_rows);

// Draft block rows required for a verify window of `verify_width` rows (anchor + drafts); 0 if verify_width < 2.
[[nodiscard]] std::uint32_t arm_draft_rows(const BlockPolicy& policy, std::uint32_t verify_width) noexcept;

// Selects the top `k` candidate token IDs from `logits` in canonical (value desc, token id asc) order.
void select_top_candidates(std::span<const float> logits, std::uint32_t k, std::vector<std::uint32_t>& out_ids);

// Argmax over `cand_ids` scored by `scores` (value desc, lower token ID on ties); throws on non-finite scores.
[[nodiscard]] std::uint32_t pick_best_candidate(std::span<const std::uint32_t> cand_ids,
                                                std::span<const float> scores);

// Low-rank logit correction candidate argmax: score[q] = base_logits[id] + slot_scale * bf16(raw_deltas[q]).
// Throws on out-of-range candidate IDs or non-finite scores.
[[nodiscard]] std::uint32_t pick_logit_corrected_candidate(std::span<const std::uint32_t> cand_ids,
                                                           std::span<const float> base_logits,
                                                           std::span<const float> raw_deltas, float slot_scale);

// Host reference equivalent of launch_fuse_slots_bf16: x[s, i] = bf16(x[s, i] + bf16(gate_s[i] * eh0[i])) for s < slots.
void fuse_slots_bf16(std::span<float> x, std::span<const float> eh0, std::span<const float> gate0,
                     std::span<const float> gate1, std::span<const float> gate2, std::uint32_t hidden,
                     std::uint32_t slots);

// Host reference equivalent of launch_concat_scaled_bf16: out = [y, bf16(slot_scale * lc_lat)].
void concat_scaled_bf16(std::span<const float> y, std::span<const float> lc_lat, float slot_scale,
                        std::span<float> out);

// Converts a raw confidence dot product and scalar bias into a finite sigmoid probability; throws on non-finite logit.
[[nodiscard]] float confidence_probability(float raw_dot, float bias);

}  // namespace strix::spec::block_chain
