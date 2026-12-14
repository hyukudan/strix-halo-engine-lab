#pragma once

#include "strix/serial_request.hpp"
#include "strix/serve/constraint_selection.hpp"
#include "strix/serve/engine.hpp"
#include "strix/token_sampling.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::serve {

// A fresh, target-only request. The adapter exposes no cached prefix or
// multi-row capability, even if the underlying engine supports other modes.
// The cursor retains ownership of position, token budget and cancellation.
class SerialTargetRows final : public SerialGreedyStepBackend {
public:
    SerialTargetRows(SerialGreedyStepBackend& target, TokenSampler* sampler, ConstraintRowSelection* constraint)
        : target_(target), sampler_(sampler), constraint_(constraint) {
        if (sampler_ && constraint_)
            throw std::invalid_argument("serial target does not admit sampled constraints");
        if (constraint_) constraint_->set_execution("serial-host");
    }

    std::vector<float> execute(std::uint32_t token, std::uint64_t position) override {
        return target_.execute(token, position);
    }
    void execute_state(std::uint32_t token, std::uint64_t position) override {
        target_.execute_state(token, position);
    }
    std::uint32_t execute_greedy(std::uint32_t token, std::uint64_t position, std::uint64_t vocab) override {
        if (!sampler_ && !constraint_) return target_.execute_greedy(token, position, vocab);
        if (constraint_) constraint_->prepare();
        const auto row = execute(token, position);
        if (row.size() != vocab) throw std::runtime_error("serial target logits do not match vocabulary");
        if (sampler_) return sampler_->decide(row, position + 1U, nullptr).token;
        const auto selected = constraint_->select(row);
        constraint_->commit();
        return selected;
    }

private:
    SerialGreedyStepBackend& target_;
    TokenSampler* sampler_;
    ConstraintRowSelection* constraint_;
};

inline std::uint64_t run_serial_target(SerialTargetRows& rows, const SerialGreedyRequest& request,
    const std::function<bool(std::uint32_t)>& emit,
    const std::function<void(GenerationProgress)>& progress = {}) {
    SerialGreedyTokenCursor cursor(request);
    const auto prompt = request.prefix_tokens.size();
    while (!cursor.done()) {
        const auto emitted = cursor.result().generated_tokens.size();
        cursor.advance(rows);
        const auto& result = cursor.result();
        if (progress && result.final_position <= prompt)
            progress({cursor.prefilling() ? GenerationPhase::prefill : GenerationPhase::decode,
                      result.final_position, 0, prompt});
        if (result.generated_tokens.size() != emitted && !emit(result.generated_tokens.back())) cursor.cancel();
    }
    return cursor.result().final_position;
}

}  // namespace strix::serve
