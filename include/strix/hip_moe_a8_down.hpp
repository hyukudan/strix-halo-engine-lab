#pragma once
#include "strix/moe_a8_down_contract.hpp"
#include <hip/hip_runtime.h>
namespace strix::moe_q4k_a8 {
// Explicit owned non-null eager stream. Reject capture before ANY enqueue.
// No allocation, synchronization, reset, route merge or session publication.
// Full bundle is validated before either enqueue. Rawdots are intermediate:
// caller MUST preserve the existing final finite scan, ordered merge, commit
// and deferred publication. Nonfinite weight/overflow results are not published
// as a successful session by this API.
void enqueue_down_activation_quantize(const DownRequest&,const DownBindings&,hipStream_t);
void enqueue_down_rawdots(const DownRequest&,const DownBindings&,hipStream_t);
// Union rows form (validate_down_union): R <= 8 rows, K-quant / int4_g128 down; plan = the one enqueue_probe_union wrote.
// Bitwise those of R enqueue_down_activation_quantize / enqueue_down_rawdots calls; each distinct expert read once.
// When `range.active()`, down_activation skips peer-owned slots outside [range.first, range.end) while validating all
// routes against [0, range.total_experts).
void enqueue_down_activation_quantize_union(const DownRequest&,const DownBindings&,std::uint32_t rows,DeviceBytes plan,hipStream_t,
                                            UnionPlanLayout layout = UnionPlanLayout::row_mask, ExpertRange range = {});
void enqueue_down_rawdots_union(const DownRequest&,const DownBindings&,std::uint32_t rows,DeviceBytes plan,hipStream_t,
                                            UnionPlanLayout layout = UnionPlanLayout::row_mask);
// Owned-slot masked BF16-steps combine for EP2 expert-ID sharding: sums w[r,k] * eo[r,k] only over slots k where
// routes[r,k] lies in [expert_first, expert_end), leaving peer-owned slots unread (0.0F when a row has no owned slots).
// Exact BF16-step rounding matching moe_core::combine_body<CombineForm::bf16_steps>; graph-capture safe.
void enqueue_combine_owned_bf16(const float* route_weights, const float* eo, const std::uint32_t* routes, float* y,
                                std::uint32_t rows, std::uint32_t top_k, std::uint32_t width,
                                std::uint32_t expert_first, std::uint32_t expert_end, bool round_eo,
                                hipStream_t stream);
// Same rawdots, plus the ordered expert-slot merge, finite test, commit and first-error publication inside the
// same launch (strix/moe_slot_merge.hpp): bitwise the incumbent separate serial tail, so the caller enqueues no
// tail. tickets: moe_slot_merge::ticket_words(hidden) words, zero on entry (the caller's prologue clears them);
// the launch leaves them zero. output holds bf16 bits when output_bf16, else f32.
struct SlotMergeTail {
    std::uint32_t* tickets=nullptr;
    const float* route_weights=nullptr;
    float* accumulation=nullptr;
    void* output=nullptr;
    bool output_bf16=false, bf16_commit=false;
    void* record=nullptr; // strix::DeferredMoeFirstError
    std::uint32_t domain=0;
};
void enqueue_down_rawdots(const DownRequest&,const DownBindings&,const SlotMergeTail&,hipStream_t);
}
