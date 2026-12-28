#pragma once
// Shared CUDA (sm_120a / sm_89 / sm_86) kernels for Multi-head Latent Attention (MLA),
// Compressed Group Indexer (gated softmax + APE pooling, 16-head ReLU group score & exact radix top-K),
// BF16-double RMSNorm, interleaved BF16 RoPE, coalesced Q8_0 decode/per-head GEMV, and sigmoid ascending router.
//
// Home: shared CUDA core (src/cuda/core); model-agnostic.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::mla_ops {

inline constexpr std::uint32_t kMaxMultiQ8 = 4U;

// Replicates BF16-rounded token embeddings [rows, hidden] into 4-stream residual [rows, 4 * hidden].
cudaError_t enqueue_broadcast_4stream(const float* emb, float* stream_x, std::uint32_t rows,
                                      std::uint32_t hidden, cudaStream_t stream = nullptr);

// FP32 output, BF16 gain, 256-lane halving tree. Allows x == y.
// Leaves launch errors for the caller's existing stream/launch checks.
void launch_rms_bf16_gain(const float* x, const std::uint16_t* gain, float* y, unsigned rows,
                          unsigned width, float epsilon, cudaStream_t stream, bool double_root = false);

// Fixed-width variant retains the final scratch-read barrier and FP32 square root.
void launch_rms_bf16_gain_4096(const float* x, const std::uint16_t* gain, float* y, unsigned rows,
                               float epsilon, cudaStream_t stream);

// RMSNorm with BF16 double rounding: y[r, i] = bf16(gain[i] * bf16(x[r, i] * r)),
// where r = 1 / declared_sqrt(ss / width + eps). Supports contiguous or strided rows (in-place allowed),
// plus optional fused A8 g32 store (requires width % 32 == 0 and a8_deltas != nullptr).
cudaError_t enqueue_rmsnorm_bf16_double(const float* x, std::uint32_t in_stride, const float* gain,
                                        float* y, std::uint32_t out_stride, std::uint32_t rows,
                                        std::uint32_t width, float eps, cudaStream_t stream = nullptr,
                                        std::int8_t* a8_codes = nullptr, float* a8_deltas = nullptr,
                                        std::int32_t* a8_sums = nullptr);

// Interleaved-pair BF16 RoPE (pairs (2j, 2j+1) at dim_offset within each head of [rows, heads, head_stride]).
// Uses positions[r] if non-null, else (*d_pos0 + r) if d_pos0 != nullptr, else (pos0 + r).
// When dst_bf16 != nullptr, writes BF16-rounded rotated pairs directly into dst_bf16 at
// (dst_row_stride, dst_head_stride, dst_dim_offset) instead of writing back to FP32 x.
// Matches strix::ops::rope::reference_apply(..., Round::bf16).
cudaError_t enqueue_rope_interleaved_bf16(float* x, std::uint32_t rows, std::uint32_t heads,
                                          std::uint32_t row_stride, std::uint32_t head_stride,
                                          std::uint32_t dim_offset, std::uint32_t pairs,
                                          const float* cos_table, const float* sin_table,
                                          std::uint32_t pos0, const std::uint32_t* positions,
                                          cudaStream_t stream = nullptr,
                                          const std::uint32_t* d_pos0 = nullptr,
                                          std::uint16_t* dst_bf16 = nullptr,
                                          std::uint32_t dst_row_stride = 0U,
                                          std::uint32_t dst_head_stride = 0U,
                                          std::uint32_t dst_dim_offset = 0U);

// In-place BF16 rounding with optional broadcast bias [cols]: y[r, c] = bf16(y[r, c] + (bias ? bias[c] : 0)).
cudaError_t enqueue_bf16_round_bias(float* y, const float* bias, std::uint32_t rows,
                                    std::uint32_t cols, cudaStream_t stream = nullptr);

// SwiGLU with declared_exp and BF16 output rounding: out = bf16(silu(gate) * up) with optional clamp limit.
// Pass +inf (strix::ops::glu::no_clamp) for unclamped SwiGLU.
// Optional fused A8 g32 store (requires count % 32 == 0 and a8_deltas != nullptr; out may be nullptr when fused).
cudaError_t enqueue_swiglu_bf16(const float* gate, const float* up, float* out, std::size_t count,
                                float limit, cudaStream_t stream = nullptr,
                                std::int8_t* a8_codes = nullptr, float* a8_deltas = nullptr,
                                std::int32_t* a8_sums = nullptr);

// Elementwise sigmoid gate with declared_exp and BF16 rounding: out = bf16(o * sigmoid(gate)).
// Optional fused A8 g32 store (requires count % 32 == 0 and a8_deltas != nullptr; out may be nullptr when fused).
cudaError_t enqueue_sigmoid_gate_bf16(const float* o, const float* gate, float* out, std::size_t count,
                                      cudaStream_t stream = nullptr,
                                      std::int8_t* a8_codes = nullptr, float* a8_deltas = nullptr,
                                      std::int32_t* a8_sums = nullptr);

// Elementwise BF16-rounded sum: out[i] = bf16(a[i] + b[i]).
cudaError_t enqueue_add_bf16(const float* a, const float* b, float* out, std::size_t count,
                             cudaStream_t stream = nullptr);

// Cache-only variants leave the FP32 input untouched. CKV rows contain width
// normalized channels followed by 2*pairs rotary channels. IK rows contain width
// channels. Both use the same slot mapping as enqueue_store_bf16_rows.
cudaError_t enqueue_ckv_norm_rope_store_bf16(
    const float* x, const float* gain, std::uint16_t* dst, std::uint32_t rows, std::uint32_t width, float eps,
    std::uint32_t pairs, const float* cos_table, const float* sin_table,
    std::uint32_t pos0, std::uint32_t ring_slots, cudaStream_t stream = nullptr,
    const std::uint32_t* d_pos0 = nullptr);

cudaError_t enqueue_ik_norm_store_bf16(
    const float* x, const float* gain, std::uint16_t* dst, std::uint32_t rows, std::uint32_t width, float eps,
    std::uint32_t pos0, std::uint32_t ring_slots, cudaStream_t stream = nullptr,
    const std::uint32_t* d_pos0 = nullptr);

// Stores FP32 rows [rows, width] (stride src_stride) as BF16 uint16_t into cache at slot:
//   ring_slots == 0 ? (eff_pos0 + r) : ((eff_pos0 + r) & (ring_slots - 1)) [or % ring_slots],
// where eff_pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0.
cudaError_t enqueue_store_bf16_rows(const float* src, std::uint32_t src_stride, std::uint16_t* dst,
                                    std::uint32_t rows, std::uint32_t width, std::uint32_t pos0,
                                    std::uint32_t ring_slots, cudaStream_t stream = nullptr,
                                    const std::uint32_t* d_pos0 = nullptr);

// Batched multi-slot BF16 cache row store: row r writes into cache slice slot_ids[r] at position positions[r].
cudaError_t enqueue_store_bf16_rows_batched(const float* src, std::uint32_t src_stride, std::uint16_t* dst,
                                            std::uint32_t rows, std::uint32_t width,
                                            const std::uint32_t* slot_ids, const std::uint32_t* positions,
                                            std::size_t slot_elem_stride, std::uint32_t ring_slots,
                                            cudaStream_t stream = nullptr);

// Packs absorbed MLA queries: q_lat [rows, heads, kv_lora] + q_rope from qv [rows, heads, qk_nope + qk_rope]
// (at offset qk_nope) -> BF16 qt [rows, heads, kv_lora + qk_rope] in one launch.
cudaError_t enqueue_pack_mla_query_bf16(const float* q_lat, const float* qv, std::uint16_t* qt,
                                        std::uint32_t rows, std::uint32_t heads, std::uint32_t kv_lora,
                                        std::uint32_t qk_nope, std::uint32_t qk_rope,
                                        cudaStream_t stream = nullptr);

// Coalesced Q8_0 linear GEMV/multi-row (FP32 activation, zero quantization loss, fused optional bias & BF16 round).
// Supports up to kMaxMultiQ8 sibling projections sharing `x` in one launch.
struct Q8SplitWeight {
    const std::int8_t* codes;     // 16-byte aligned, 32 contiguous bytes per block
    const std::uint16_t* scales;  // one FP16 bit pattern per block, same row-major order
};

template <typename Weight>
struct Q8MultiDescT {
    Weight w[kMaxMultiQ8]{};
    const float* bias[kMaxMultiQ8]{};
    float* y[kMaxMultiQ8]{};
    std::uint32_t out[kMaxMultiQ8]{};
    std::uint32_t n = 0;
    bool round_bf16 = true;
};

using Q8MultiDesc = Q8MultiDescT<const std::uint8_t*>;
using Q8SplitMultiDesc = Q8MultiDescT<Q8SplitWeight>;

cudaError_t enqueue_q8_linear_f32_multi(const Q8MultiDesc& desc, const float* x, std::uint32_t in_cols,
                                        std::uint32_t rows, cudaStream_t stream = nullptr);

cudaError_t enqueue_q8_linear_f32_multi(const Q8SplitMultiDesc& desc, const float* x, std::uint32_t in_cols,
                                        std::uint32_t rows, cudaStream_t stream = nullptr);

inline cudaError_t enqueue_q8_linear_f32(Q8SplitWeight w, const float* x, float* y,
                                         std::uint32_t in_cols, std::uint32_t out_cols, std::uint32_t rows,
                                         const float* bias = nullptr, bool round_bf16 = true,
                                         cudaStream_t stream = nullptr) {
    Q8SplitMultiDesc desc{};
    desc.n = 1U;
    desc.w[0] = w;
    desc.bias[0] = bias;
    desc.y[0] = y;
    desc.out[0] = out_cols;
    desc.round_bf16 = round_bf16;
    return enqueue_q8_linear_f32_multi(desc, x, in_cols, rows, stream);
}

// Per-head Q8_0 linear for MLA absorption / expansion:
//   W: [heads, head_out, row_bytes(Q8_0, head_in)]
//   x: [rows, heads, head_in] with strides (x_row_stride, x_head_stride)
//   y: [rows, heads, head_out] with strides (y_row_stride, y_head_stride)
// Alignment-safe for any head_in % 32 == 0 (including 192 -> 204 B/row and 512 -> 544 B/row).
// Supply exactly one output. Fast shapes can write BF16 directly with y strides
// in elements (e.g. 576 per head), leaving the trailing RoPE channels untouched.
cudaError_t enqueue_head_q8_linear_f32(const std::uint8_t* w, const float* x, float* y,
                                       std::uint32_t rows, std::uint32_t heads,
                                       std::uint32_t head_in, std::uint32_t head_out,
                                       std::uint32_t x_row_stride, std::uint32_t x_head_stride,
                                       std::uint32_t y_row_stride, std::uint32_t y_head_stride,
                                       bool round_bf16, cudaStream_t stream = nullptr,
                                       std::uint16_t* dst_bf16 = nullptr);

// Scatter the last ring-sized suffix, or gather the single predecessor for shared-list attention.
cudaError_t enqueue_selection_ring(
    const std::uint32_t* lists, const std::uint32_t* counts, std::uint32_t* dst_lists, std::uint32_t* dst_counts,
    std::uint32_t rows, std::uint32_t stride, std::uint32_t slots, const std::uint32_t* d_pos0,
    bool predecessor, cudaStream_t stream);

// Absorbed MLA attention over BF16 latent cache [slots, 576] (kv_lora=512, qk_rope=64) with learnable sinks.
// Supports:
//   - Sliding window ring (window > 0, ring_mask = ring_slots - 1, sparse_lists == nullptr)
//   - Indexed dense causal (window == 0, sparse_lists == nullptr)
//   - Indexed sparse selected lists (sparse_lists != nullptr, sparse_counts != nullptr)
// Uses multi-head-per-CTA shared-KV loading + Split-KV reduction for decode/verify rows.
struct MlaAttentionParams {
    const std::uint16_t* qt = nullptr;          // [rows, heads, 576] BF16
    const std::uint16_t* latent = nullptr;      // [cache_slots, 576] BF16
    const float* sinks = nullptr;               // [heads] F32
    float* out = nullptr;                       // [rows, heads, 512] F32
    float* split_m = nullptr;                   // [rows, heads, max_splits] F32 (optional for R >= 8)
    float* split_l = nullptr;                   // [rows, heads, max_splits] F32
    float* split_o = nullptr;                   // [rows, heads, max_splits, 512] F32
    const std::uint32_t* sparse_lists = nullptr;   // optional [rows, list_stride] (or [1, list_stride] when shared_sparse_list)
    const std::uint32_t* sparse_counts = nullptr;  // optional [rows] (or [1] when shared_sparse_list)
    std::uint32_t list_stride = 2048U;
    std::uint32_t rows = 1U;
    std::uint32_t heads = 32U;
    std::uint32_t pos0 = 0U;
    std::uint32_t window = 0U;      // >0 for sliding window, 0 for indexed
    std::uint32_t ring_mask = 0U;   // ring_slots - 1 for sliding window
    std::uint32_t max_splits = 16U;
    float scale = 0.0625F;          // 1 / sqrt(qk_head = 256)
    bool shared_sparse_list = false;  // true: DFly2 draft mode — all rows share sparse_lists[0..sparse_counts[0]-1] + causal suffix pos0..pos0+r
    const std::uint32_t* slot_ids = nullptr;     // optional [rows] cache slice index per row (batched multi-slot cohort)
    const std::uint32_t* positions = nullptr;    // optional [rows] token position per row (else pos0 + r)
    std::size_t latent_slot_stride = 0U;         // uint16 elements between slot slices in latent
    std::uint32_t max_pos = 0U;                  // max(positions[0..rows-1]) when positions != nullptr, or optional max pos bound with d_pos0
    std::uint32_t split_max_rows = 8U;           // max rows eligible for Split-KV scratch (default 8)
    const std::uint32_t* d_pos0 = nullptr;       // optional device pointer to pos0 (graph-capturable; ignores scalar pos0 when non-null)
    std::uint32_t split_max_kv = 0U;             // optional static KV upper bound for fixed num_splits when d_pos0 != nullptr (0 => max_pos+1 / window / max_splits)
    bool fast_flash_prefill = false;             // opt-in BF16 Tensor Core multi-query FlashMLA for dense/sliding (R >= 32) and indexed sparse (R > 8) prefill chunks
    std::int8_t* out_a8_codes = nullptr;         // optional fused A8 g32 output [rows * heads, 512]
    float* out_a8_deltas = nullptr;              // optional fused A8 g32 deltas [rows * heads, 16]
    bool out_a8_only = false;                    // when true and FlashMLA v2 runs with out_a8_codes, skip writing FP32 `out`
};

cudaError_t enqueue_mla_attention(const MlaAttentionParams& p, cudaStream_t stream = nullptr);

// Compressed group indexer pooling: pools `num_groups` closed groups starting at `first_group`
// from BF16 token key ring [ring_slots, 128] using Q8_0 value/gate [128, 128], APE [4, 128],
// RMSNorm [128], and interleaved BF16 RoPE on [64..127] at slot g * 4 -> BF16 group_keys[g].
struct IndexerPoolParams {
    const std::uint16_t* token_ring = nullptr;  // [ring_slots, 128] BF16
    std::uint32_t ring_slots = 0U;
    const std::uint8_t* w_value_q8 = nullptr;   // Q8_0 [128, 128]
    const std::uint8_t* w_gate_q8 = nullptr;    // Q8_0 [128, 128]
    const float* ape = nullptr;                 // F32 [4, 128]
    const float* norm_w = nullptr;              // F32 [128]
    const float* cos_table = nullptr;           // [context, 32] BF16-valued F32
    const float* sin_table = nullptr;           // [context, 32] BF16-valued F32
    std::uint16_t* group_keys = nullptr;        // [group_cap, 128] BF16
    std::uint32_t first_group = 0U;
    std::uint32_t num_groups = 0U;
    float rms_eps = 1e-5F;
    const std::uint32_t* slot_ids = nullptr;     // optional [num_groups] cache slice index per pooled group
    const std::uint32_t* group_ids = nullptr;    // optional [num_groups] group index per block (else first_group + blockIdx.x)
    std::size_t token_slot_stride = 0U;          // uint16 elements between slot slices in token_ring
    std::size_t group_slot_stride = 0U;          // uint16 elements between slot slices in group_keys
    const std::uint32_t* d_pos0 = nullptr;       // optional device pointer to pos0 (graph-capturable; pools groups in [*d_pos0/4 .. (*d_pos0+rows)/4) when group_ids == nullptr)
    std::uint32_t rows = 0U;                     // token rows stored at *d_pos0 when d_pos0 != nullptr (0 => pool num_groups starting at *d_pos0/4)
};

cudaError_t enqueue_indexer_pool_groups(const IndexerPoolParams& p, cudaStream_t stream = nullptr);

// Compressed group indexer 16-head ReLU group scoring + exact radix top-511 + own-group tail expansion.
// Only called for rows with pos >= 2048 (own = pos / 4 >= 512).
// Writes ascending-group-ID expanded token indices into `lists[r, ...]` and token count into `counts[r]`.
struct IndexerSelectParams {
    const std::uint16_t* group_keys = nullptr;  // [group_cap, 128] BF16
    const float* iq = nullptr;                  // [rows, 16, 128] FP32 (post-RoPE)
    const float* hw = nullptr;                  // [rows, 16] FP32 (unscaled indexer.proj outputs)
    std::uint32_t* score_keys = nullptr;        // [rows, group_cap] scratch uint32
    std::uint32_t* lists = nullptr;             // [rows, list_stride] output token indices
    std::uint32_t* counts = nullptr;            // [rows] output token counts
    std::uint32_t rows = 1U;
    std::uint32_t pos0 = 0U;
    std::uint32_t group_cap = 0U;
    std::uint32_t pick_groups = 511U;
    std::uint32_t ratio = 4U;
    std::uint32_t list_stride = 2048U;
    float head_scale = 0.0220970869F;           // (1 / sqrt(16)) * (1 / sqrt(128)) = 0x3CB504F3
    const std::uint32_t* slot_ids = nullptr;     // optional [rows] cache slice index per row
    const std::uint32_t* positions = nullptr;    // optional [rows] token position per row (else pos0 + r)
    std::size_t group_slot_stride = 0U;          // uint16 elements between slot slices in group_keys
    std::uint32_t max_pos = 0U;                  // max(positions[0..rows-1]) when positions != nullptr, or optional max pos bound with d_pos0 (0 => group_cap)
    const std::uint32_t* d_pos0 = nullptr;       // optional device pointer to pos0 (graph-capturable; ignores scalar pos0 when non-null)
};

cudaError_t enqueue_indexer_score_select(const IndexerSelectParams& p, cudaStream_t stream = nullptr);

// Sigmoid + bias ordered top-K router selection with ascending expert IDs and renormalized scaled weights.
// Matches strix::hy4::route() (0 ULP). Supports experts <= 512, top_k <= 32.
cudaError_t enqueue_sigmoid_route_select_ascending(std::uint32_t rows, const float* logits,
                                                   std::uint32_t experts, const float* bias,
                                                   std::uint32_t top_k, float route_scale,
                                                   std::uint32_t* ids, float* weights,
                                                   cudaStream_t stream = nullptr);

}  // namespace strix::cuda::core::mla_ops
