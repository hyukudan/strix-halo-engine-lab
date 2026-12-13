#pragma once

namespace strix::attn_core {
struct PreparedGqaGlueRedirectArgs;
}

namespace strix::attn_core::dense {

// Contiguous KV groups to evaluate. Count zero retains the full grid.
// Cache storage and row strides always describe all groups.
struct PreparedHeadRange {
    unsigned first = 0, count = 0;
    [[nodiscard]] constexpr bool valid(unsigned groups) const noexcept {
        return first <= groups && count <= groups - first && (count || !first);
    }
};

// The one-row step's epilogue request (append_prepared_bf16 with a device position). gate_logits / gated: the output
// gate's product as the output store's epilogue; tickets: kv_heads zeroed counters for the in-flash split merge.
// gated_written is set when the step route ran the gate (other routes leave it false; the caller gates as before).
struct PreparedBf16StepEpilogue {
    const float* gate_logits = nullptr;
    float* gated = nullptr;
    unsigned* tickets = nullptr;
    bool gated_written = false;
    // Non-null: the one-row glue this step owns (PreparedGqaGlueDeferral: the preparation enqueued nothing). The step
    // runs it as its prologue (PreparedBf16StepProloguePolicy) on the epilogue route, else the grouped glue launch
    // first; glue_wide: prepared_gqa_glue_wide of the glue.
    const PreparedGqaGlueRedirectArgs* glue = nullptr;
    bool glue_wide = false;
    PreparedHeadRange groups{};

    // The step route takes the epilogue only with both the gate's operands (the product needs the logits and a
    // destination); tickets stay optional. Anything else is the incumbent step (separate gate and combine launches).
    constexpr bool admits() const { return gated != nullptr && gate_logits != nullptr; }
};

}  // namespace strix::attn_core::dense
