#include "strix/ernie/forward.hpp"

#include "moe_core/reference.hpp"
#include "strix/moe/activation_policy.hpp"
#include "strix/moe/declared_exp.hpp"

#include <stdexcept>
#include <utility>

namespace strix::ernie {

ReferenceActivation candidate_activation(CandidateActivation activation, bool declared) {
    switch (activation) {
    case CandidateActivation::swiglu:
        return [](float gate, float up, float, float) {
            return moe::swiglu_sigmoid_product<moe::NativeGluMath>(gate, up);
        };
    case CandidateActivation::soft_clip:
        if (declared)
            return [](float gate, float up, float beta, float linear_beta) {
                return moe::SoftcappedSwiglu<moe::declared_math::DeclaredGluMath>{beta, linear_beta}(gate, up);
            };
        return [](float gate, float up, float beta, float linear_beta) {
            return moe::SoftcappedSwiglu<moe::NativeGluMath>{beta, linear_beta}(gate, up);
        };
    case CandidateActivation::hard_clip:
        return [](float gate, float up, float beta, float linear_beta) {
            const auto clamped = moe::swiglu_clamp(gate, up, beta, linear_beta);
            return moe::swiglu_sigmoid_product<moe::NativeGluMath>(clamped.gate, clamped.up);
        };
    }
    throw std::invalid_argument("ERNIE: invalid candidate activation");
}

CpuReference::CpuReference(ReferenceShape shape, ReferenceRead read, ReferenceActivation activation,
                           ReferenceProject project, ExpertObserver expert_observer,
                           AttentionHeadExecutor execute_heads, std::size_t max_rows)
    : shape_(shape), read_(std::move(read)), project_(std::move(project)),
      execute_heads_(std::move(execute_heads)),
      block_(shape_, read_, activation, project_, std::move(expert_observer)),
      sequence_(std::size_t{shape_.hidden} * data::extras::hc_mult, shape_.vocab, data::dims::max_context, max_rows) {}

ReferenceRows CpuReference::embed_rows(std::span<const std::uint32_t> tokens) const {
    return sequence_.embed_rows(tokens, [&](auto token) { return block_.embed(token); });
}

LayerResult CpuReference::layer_row(unsigned layer, std::span<const float> streams, AttentionHistory& history,
                                    bool index_prefill) const {
    return block_.block(layer, streams, [&](auto input) {
        return attention_reference(layer, shape_, read_, input, history, project_, execute_heads_, index_prefill);
    });
}

ReferenceRows CpuReference::prefill(ReferenceRows rows, unsigned first_layer, unsigned end_layer,
                                    const LayerBoundaryObserver& boundary, const LayerObserver& observe) const {
    return sequence_.prefill(std::move(rows), first_layer, end_layer, boundary, observe,
        [&](auto layer, auto& row, auto& history, bool index_prefill) {
            return layer_row(layer, row, history, index_prefill);
        });
}

std::vector<float> CpuReference::head_input(std::span<const float> row) const {
    return block_.head_input(row);
}

std::vector<float> CpuReference::append(std::span<const std::uint32_t> tokens, const LayerObserver& observe) {
    return sequence_.append(tokens, observe,
        [&](auto token) { return block_.embed(token); },
        [&](auto layer, auto& row, auto& history, bool index_prefill) {
            return layer_row(layer, row, history, index_prefill);
        },
        [&](auto& row) { return block_.raw_logits(row); });
}

} // namespace strix::ernie
