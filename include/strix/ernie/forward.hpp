#pragma once

#include "strix/ernie/attention.hpp"

#include "strix/session/reference_sequence.hpp"

namespace strix::ernie {

using LayerObserver = session::ReferenceLayerObserver<LayerResult>;
using ReferenceRows = session::ReferenceRows;
using LayerBoundaryObserver = session::ReferenceBoundaryObserver;

// Candidate arithmetic for checkpoint exploration. The logits are the raw head
// output. Keep this identity separate from a validated checkpoint reference.
enum class CandidateActivation { swiglu, soft_clip, hard_clip };
// declared: exp / tanh of the activation are the declared functions (moe::declared_math::DeclaredGluMath, the device's
// bits on every platform; the host CLI's --order row-sweep), otherwise the platform libm.
[[nodiscard]] ReferenceActivation candidate_activation(CandidateActivation activation, bool declared = false);

class CpuReference {
public:
    CpuReference(ReferenceShape shape, ReferenceRead read, ReferenceActivation activation,
                 ReferenceProject project = {}, ExpertObserver expert_observer = {},
                 AttentionHeadExecutor execute_heads = {}, std::size_t max_rows = data::dims::max_context);

    // Append a suffix using one layer at a time. Only the last row uses the
    // vocabulary head. A failed forward invalidates this sequence.
    [[nodiscard]] std::vector<float> append(std::span<const std::uint32_t> tokens,
                                           const LayerObserver& observe = {});
    // Diagnostic over an independent position-zero sequence. Boundaries are
    // indexed by the next layer to execute, including kLayerCount at the head.
    [[nodiscard]] ReferenceRows embed_rows(std::span<const std::uint32_t> tokens) const;
    [[nodiscard]] ReferenceRows prefill(ReferenceRows rows, unsigned first_layer, unsigned end_layer,
                                        const LayerBoundaryObserver& boundary = {},
                                        const LayerObserver& observe = {}) const;
    [[nodiscard]] std::vector<float> head_input(std::span<const float> row) const;
private:
    [[nodiscard]] LayerResult layer_row(unsigned layer, std::span<const float> streams, AttentionHistory& history,
                                        bool index_prefill) const;
    ReferenceShape shape_;
    ReferenceRead read_;
    ReferenceProject project_;
    AttentionHeadExecutor execute_heads_;
    FirstRowReference block_;
    session::ReferenceSequence<AttentionHistory, LayerResult, kLayerCount> sequence_;
};

} // namespace strix::ernie
