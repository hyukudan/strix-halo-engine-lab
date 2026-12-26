#include "strix/spec/block/block_chain.hpp"

#include "strix/numeric/declared.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace strix::spec::block_chain {

void validate(const BlockChainTraits& t) {
    if (t.hidden == 0U || t.vocab == 0U)
        throw std::invalid_argument("block_chain: hidden and vocab must be > 0");
    if (t.correction == ChainCorrection::logit_low_rank) {
        if (t.lc_ff == 0U || t.lc_rank == 0U || t.lc_slots == 0U)
            throw std::invalid_argument("block_chain: logit_low_rank requires lc_ff, lc_rank, lc_slots > 0");
    }
    if (t.confidence_with_lc && (t.correction != ChainCorrection::logit_low_rank || t.lc_rank == 0U))
        throw std::invalid_argument("block_chain: confidence_with_lc requires logit_low_rank with lc_rank > 0");
}

BlockPolicy override_block_policy(BlockPolicy policy, std::uint32_t block_override, std::uint32_t max_verify_rows) {
    if (block_override != 0U) {
        if (policy.logit_correction && block_override > policy.block)
            throw std::invalid_argument("block_chain: block override exceeds logit_correction slot count");
        policy.block = block_override;
    }
    if (policy.block > max_verify_rows)
        throw std::invalid_argument("block_chain: block rows above the verify rows");
    ::strix::spec::validate(policy);
    return policy;
}

std::uint32_t arm_draft_rows(const BlockPolicy& policy, std::uint32_t verify_width) noexcept {
    if (verify_width < 2U) return 0U;
    const std::uint32_t max_k = policy.anchor_proposes ? policy.block : (policy.block > 0U ? policy.block - 1U : 0U);
    const std::uint32_t k = std::min(verify_width - 1U, max_k);
    if (k == 0U) return 0U;
    return rows_needed(policy, 0U, k);
}

void select_top_candidates(std::span<const float> logits, std::uint32_t k, std::vector<std::uint32_t>& out_ids) {
    const auto vocab = static_cast<std::uint32_t>(logits.size());
    if (vocab == 0U || k == 0U) {
        out_ids.clear();
        return;
    }
    const std::uint32_t keep = std::min(k, vocab);
    // Strict weak ordering: finite values descending, ties by ascending token ID, NaNs last.
    const auto better = [logits](std::uint32_t a, std::uint32_t b) {
        const float va = logits[a];
        const float vb = logits[b];
        const bool na = std::isnan(va);
        const bool nb = std::isnan(vb);
        if (na != nb) return !na;
        if (na) return a < b;
        return va > vb || (va == vb && a < b);
    };
    out_ids.resize(keep);
    for (std::uint32_t t = 0; t < keep; ++t) out_ids[t] = t;
    std::make_heap(out_ids.begin(), out_ids.end(), better);  // heap top = worst kept id
    for (std::uint32_t t = keep; t < vocab; ++t) {
        if (better(t, out_ids.front())) {
            std::pop_heap(out_ids.begin(), out_ids.end(), better);
            out_ids.back() = t;
            std::push_heap(out_ids.begin(), out_ids.end(), better);
        }
    }
    std::sort_heap(out_ids.begin(), out_ids.end(), better);
}

std::uint32_t pick_best_candidate(std::span<const std::uint32_t> cand_ids, std::span<const float> scores) {
    if (cand_ids.empty() || cand_ids.size() != scores.size())
        throw std::invalid_argument("block_chain: candidate id/score size mismatch");
    if (!std::isfinite(scores[0])) throw std::runtime_error("block_chain: non-finite candidate score");
    std::uint32_t best = 0;
    for (std::size_t q = 1; q < cand_ids.size(); ++q) {
        const float a = scores[q];
        if (!std::isfinite(a)) throw std::runtime_error("block_chain: non-finite candidate score");
        const float b = scores[best];
        if (a > b || (a == b && cand_ids[q] < cand_ids[best])) best = static_cast<std::uint32_t>(q);
    }
    return cand_ids[best];
}

std::uint32_t pick_logit_corrected_candidate(std::span<const std::uint32_t> cand_ids,
                                             std::span<const float> base_logits,
                                             std::span<const float> raw_deltas, float slot_scale) {
    if (cand_ids.empty() || cand_ids.size() != raw_deltas.size())
        throw std::invalid_argument("block_chain: logit correction candidate size mismatch");
    if (!std::isfinite(slot_scale)) throw std::runtime_error("block_chain: non-finite logit correction slot scale");
    const auto score_of = [&](std::size_t q) {
        const std::uint32_t id = cand_ids[q];
        if (id >= base_logits.size()) throw std::out_of_range("block_chain: candidate id outside vocab");
        const float sc = base_logits[id] + slot_scale * ::strix::numeric::round_to_bf16(raw_deltas[q]);
        if (!std::isfinite(sc)) throw std::runtime_error("block_chain: non-finite logit corrected score");
        return sc;
    };
    std::uint32_t best_id = cand_ids[0];
    float best_score = score_of(0);
    for (std::size_t q = 1; q < cand_ids.size(); ++q) {
        const float sc = score_of(q);
        const std::uint32_t id = cand_ids[q];
        if (sc > best_score || (sc == best_score && id < best_id)) {
            best_score = sc;
            best_id = id;
        }
    }
    return best_id;
}

void fuse_slots_bf16(std::span<float> x, std::span<const float> eh0, std::span<const float> gate0,
                     std::span<const float> gate1, std::span<const float> gate2, std::uint32_t hidden,
                     std::uint32_t slots) {
    if (slots == 0U || hidden == 0U) return;
    if (slots > 3U) throw std::invalid_argument("block_chain: fuse_slots_bf16 supports at most 3 slots");
    if (eh0.size() < hidden || x.size() < std::size_t{slots} * hidden)
        throw std::invalid_argument("block_chain: fuse_slots_bf16 buffer too small");
    const std::span<const float> gates[3]{gate0, gate1, gate2};
    for (std::uint32_t s = 0; s < slots; ++s) {
        if (gates[s].size() < hidden) throw std::invalid_argument("block_chain: fuse_slots_bf16 gate too small");
        float* const row = x.data() + std::size_t{s} * hidden;
        const float* const g = gates[s].data();
        for (std::uint32_t i = 0; i < hidden; ++i) {
            const float term = ::strix::numeric::round_to_bf16(g[i] * eh0[i]);
            row[i] = ::strix::numeric::round_to_bf16(row[i] + term);
        }
    }
}

void concat_scaled_bf16(std::span<const float> y, std::span<const float> lc_lat, float slot_scale,
                        std::span<float> out) {
    if (out.size() < y.size() + lc_lat.size())
        throw std::invalid_argument("block_chain: concat_scaled_bf16 output too small");
    std::copy(y.begin(), y.end(), out.begin());
    for (std::size_t i = 0; i < lc_lat.size(); ++i)
        out[y.size() + i] = ::strix::numeric::round_to_bf16(slot_scale * lc_lat[i]);
}

float confidence_probability(float raw_dot, float bias) {
    const float logit = raw_dot + bias;
    if (!std::isfinite(logit)) throw std::runtime_error("block_chain: non-finite confidence score");
    return ::strix::numeric::declared_sigmoid(logit);
}

}  // namespace strix::spec::block_chain
