#pragma once
// Destination rule of GLM's token-ordered MoE gate/up input pre-pass (host and device, so the host tests check the rule
// the kernel runs). Token t owns the pair slots t*9 + k: k = 0..7 its routed experts (ids[t][k]), k = 8 the shared expert.
// Matrix m (0 gate, 1 up) of slot k goes to operand row 2*(t*9 + k) + m, the row the tile-ordered pre-pass
// (I4ReferenceSchedule) writes for the same pair. Routed rows take the A4 image when the call quantises; the shared
// expert's row stays FP16 (its WMMA-X linear reads a.input). A token whose ids are not strictly ascending and < experts
// contributes no routed pair to the device plan (PlanPolicy::load, kDropInvalid), so its routed rows are not written.
#if defined(__HIPCC__)
#define STRIX_GLM_IR_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_GLM_IR_INLINE inline
#endif
namespace strix::glm::pf::exact_moe::input_rows {
inline constexpr unsigned kTopK = 8, kSlots = kTopK + 1;
struct Dest {
    unsigned expert;  // routed expert id, or `experts` for the shared expert
    unsigned row;     // operand row 2 * pair + m
    bool quant;       // routed: A4 image (when the call quantises); shared: FP16 row
};
// The device plan's drop rule for one token's routed ids.
STRIX_GLM_IR_INLINE bool invalid(const unsigned (&ids)[kTopK], unsigned experts) {
    bool bad = false;
    for (unsigned k = 0; k < kTopK; ++k) bad = bad || ids[k] >= experts || (k && ids[k] <= ids[k - 1]);
    return bad;
}
// Slot k of a token is written unless it is a routed slot of an invalid token.
STRIX_GLM_IR_INLINE bool admit(bool bad, unsigned k) { return !(k < kTopK && bad); }
STRIX_GLM_IR_INLINE Dest dest(const unsigned (&ids)[kTopK], unsigned experts, unsigned token, unsigned k, unsigned m) {
    const bool shared = k == kTopK;
    return {shared ? experts : ids[k], 2U * (token * kSlots + k) + m, !shared};
}
}  // namespace strix::glm::pf::exact_moe::input_rows
#undef STRIX_GLM_IR_INLINE
