#pragma once
#include "strix/cuda_core/norms.hpp"
#include "strix/cuda_core/types.hpp"

namespace strix::cuda_core {

// Gated DeltaNet decode (one layer) with DEFERRED COMMIT. Value heads map to key heads TILED: v head t uses key head t % key_heads.
struct GdnDims {
    std::uint32_t key_heads = 16, key_dim = 128, value_heads = 48, value_dim = 128, conv_kernel = 4;  // conv 4, dims 128 only
    [[nodiscard]] __host__ __device__ std::uint32_t qk_width() const noexcept { return key_heads * key_dim; }
    [[nodiscard]] __host__ __device__ std::uint32_t v_width() const noexcept { return value_heads * value_dim; }
    [[nodiscard]] __host__ __device__ std::uint32_t conv_channels() const noexcept { return 2 * qk_width() + v_width(); }
};

struct GdnLayer {
    const float* conv_w = nullptr;     // [channels][4], tap 3 multiplies the newest input
    const float* ssm_a = nullptr;      // [value_heads] stored = -exp(A_log)
    const float* dt_bias = nullptr;    // [value_heads]
    const float* norm_gain = nullptr;  // [value_dim] plain gain (not 1+w)
};

// Recurrent state. delta_base holds TWO sides [2][value_heads][key_dim][value_dim]; *parity (device scalar, 0/1) names the
// committed side. A window reads the committed side and writes the other; conv is the committed conv state [channels][3]
// (last three raw inputs, oldest first), only changed by gdn_commit.
struct GdnState {
    float* conv = nullptr;
    float* delta_base = nullptr;
};

// Per-layer window buffers kept until commit (the apply pass needs them): raw = qkv inputs [rows][channels]; qkv_c = conv+silu
// +l2norm output [rows][channels]; a_raw/b_raw [rows][value_heads] (the projections' outputs).
struct GdnRowSpan {
    const float* raw = nullptr;
    float* qkv_c = nullptr;
    const float* a_raw = nullptr;
    const float* b_raw = nullptr;
};

// The physical launches of gdn_row_span. Enqueue convolution before recurrence in stream order.
cudaError_t gdn_row_span_convolution(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win,
                                   std::uint32_t rows, cudaStream_t stream, const std::uint32_t* leaf_dev = nullptr);
cudaError_t gdn_row_span_recurrence(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win,
                                  const float* z, float* out, std::uint32_t rows, float eps, const std::uint32_t* parity_dev,
                                  cudaStream_t stream, const std::uint32_t* leaf_dev = nullptr);

// gdn_row_span of one linear row (rows == 1, leaf_dev == null) runs the conv inside the delta window: one launch, bitwise
// gdn_row_span_convolution + gdn_row_span_recurrence (lever STRIX_CUDA_GDN_CONV_FOLD, default on; =0 two launches).
// Test hook: -1 = follow the lever, 0 = off, 1 = on.
bool gdn_conv_fold_enabled();
void gdn_conv_fold_set(int mode);
// Window forward for `rows` (1..32): conv+silu, l2norm of q (scaled 1/sqrt(key_dim)) and k, then the delta rule with rows
// processed sequentially from the committed state into the shadow side, o = S^T q, gated RMSNorm (swish) with z.
// beta = sigmoid(b); g = ssm_a * softplus(a + dt_bias) (softplus: x > 20 -> x, else log1p(exp(x))); S *= exp(g);
// d = (v - S^T k) * beta; S += k (x) d; o = S^T q (k ascending, per v column sequential). out: [rows][value_width].
cudaError_t gdn_row_span(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win, const float* z,
                       float* out, std::uint32_t rows, float eps, const std::uint32_t* parity_dev, cudaStream_t stream,
                       const std::uint32_t* leaf_dev = nullptr);
// leaf_dev (token-tree window, strix/spec/tree_window.hpp): device u32 mask; a row whose bit is set gets the output a linear
// window of its path gives (conv over the current taps, delta rule from the current S, same operations) and advances neither
// the taps nor S, so the next row continues from its parent (the last non-leaf row). nullptr = the linear kernels, unchanged.

constexpr std::uint32_t kMaxGdnLayers = 64;
struct GdnCommitLayer {
    GdnLayer layer;
    GdnState state;
    GdnRowSpan win;
};
// Accepts the first k of `window_rows` rows of the last window for the n layers: updates the conv states from the raw inputs;
// k == window_rows flips the parity (the shadow side becomes committed); 0 < k < window_rows first re-applies rows 0..k-1 to the
// committed side into the shadow side (same arithmetic as the window forward, no output), then flips. k == 0 is a no-op.
cudaError_t gdn_commit(const GdnDims& d, const GdnCommitLayer* layers, std::uint32_t n, std::uint32_t window_rows,
                       std::uint32_t k, std::uint32_t* parity_dev, cudaStream_t stream);
// Token-tree commit (strix/spec/tree_window.hpp PathCommit): accepts the rows of [0, end) of the last window except `skip`
// (leaves not on the path; the row end - 1 is never skipped). replay = re-apply those rows to the committed side first (false
// only when they are exactly the rows the window applied: every non-leaf row); conv taps = the last three accepted rows; flip.
// gdn_commit(k) == gdn_commit_path(end = k, skip = 0, replay = k < window_rows).
cudaError_t gdn_commit_path(const GdnDims& d, const GdnCommitLayer* layers, std::uint32_t n, std::uint32_t window_rows,
                            std::uint32_t end, std::uint32_t skip, bool replay, std::uint32_t* parity_dev, cudaStream_t stream);

// ---- Multi-session decode: several sessions (state slots) in one batch. A GROUP is a run of consecutive rows of ONE state slot
// (a decode lane carries 1 row, a verify window several). Device tables [groups]: row0 (first row of the group in the batch buffers),
// nrows, state_slot (index of the session state). parity is [state slots]. Per-layer state buffers hold [slot][...] blocks:
// conv_stride floats per slot for conv ([channels][3]), delta_stride floats per slot for delta_base ([2][heads][128][128]).
// Arithmetic per group is exactly gdn_row_span / gdn_commit on that slot's state (rows sequential inside the group).
struct GdnSlotTable {
    const std::uint32_t* row0 = nullptr;
    const std::uint32_t* nrows = nullptr;
    const std::uint32_t* state_slot = nullptr;
    std::uint32_t* parity = nullptr;
    std::size_t conv_stride = 0, delta_stride = 0;
};
cudaError_t gdn_row_span_slots(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win, const float* z,
                             float* out, std::uint32_t groups, const GdnSlotTable& t, float eps, cudaStream_t stream);
// accept: device [groups] rows accepted per group (null = all rows of every group). partial: some group has 0 < accept < nrows
// (re-applies the accepted rows to the committed side first). Flips the parity of groups with accept > 0.
cudaError_t gdn_commit_slots(const GdnDims& d, const GdnCommitLayer* layers, std::uint32_t n, std::uint32_t groups,
                             const GdnSlotTable& t, const std::uint32_t* accept, bool partial, cudaStream_t stream);

// PREFILL chunk of any `rows` (>= 1): bitwise the same state/outputs as running the rows through gdn_row_span windows of <= 32 and
// committing them (conv: row-parallel kernel with the same per-row arithmetic; delta rule: the same sequential kernel over all
// rows; conv state advanced to the chunk end). The delta result lands on the shadow side: call gdn_prefill_flip once after ALL
// layers of the chunk ran (every layer reads the committed side). win.raw/qkv_c/a_raw/b_raw hold [rows][...] buffers.
cudaError_t gdn_prefill_layer(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win, const float* z,
                              float* out, std::uint32_t rows, float eps, const std::uint32_t* parity_dev, cudaStream_t stream);
cudaError_t gdn_prefill_flip(std::uint32_t* parity_dev, cudaStream_t stream);
// FAST chunked delta rule for the PREFILL chunk (gdn_chunk.hpp, identity gdn-chunk16-f32-v1): same conv, conv-state and shadow-side
// contract as gdn_prefill_layer, delta rule evaluated per 16-row chunk (parallel chunk precompute + 192-block chunk scan + gated
// norm). Outputs and the new state differ from the serial recurrence in the last bits (reassociation, triangular solve): callers
// carry the identity suffix. ws = device workspace of >= gdn_chunk_workspace_floats(d, rows) floats; ws == nullptr = serial kernel.
// defer_norm (chunked path only): the gated RMSNorm (third kernel) is NOT applied; `out` keeps the raw delta-rule output and the caller
// owns the norm: gdn_chunk_norm, or a consumer that folds the same arithmetic (FAST4 gated_norm_quantize_enqueue, bitwise equal).
// scan: the K2 trait of the chunk family (gdn_chunk.hpp Scan): 0 = f32 (gdn-chunk16-f32-v1), 1 = tf32 (gdn-chunk16-tf32-v2).
struct GdnChunkWork {
    float* ws = nullptr;
    std::size_t floats = 0;
    bool defer_norm = false;
    std::uint8_t scan = 0;
};
[[nodiscard]] std::size_t gdn_chunk_workspace_floats(const GdnDims& d, std::uint32_t rows);
cudaError_t gdn_prefill_layer(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win, const float* z,
                              float* out, std::uint32_t rows, float eps, const std::uint32_t* parity_dev, const GdnChunkWork& chunk,
                              cudaStream_t stream);
// The gated RMSNorm of the chunked path, in place on out (rows x v_width): y = out * inv_head * norm_gain[pos] * silu(z) per value head
// (arithmetic: src/cuda/core/recur_norm.cuh). What gdn_chunk_delta runs last unless defer_norm.
cudaError_t gdn_chunk_norm(const GdnDims& d, const float* norm_gain, const float* z, float* out, std::uint32_t rows, float eps,
                           cudaStream_t stream);
// Delta part only (win.qkv_c already holds the conv output); used by gdn_prefill_layer and the device fixture.
cudaError_t gdn_chunk_delta(const GdnDims& d, const GdnLayer& layer, const GdnState& state, const GdnRowSpan& win, const float* z,
                            float* out, std::uint32_t rows, float eps, const std::uint32_t* parity_dev, const GdnChunkWork& w,
                            cudaStream_t stream);

}  // namespace strix::cuda_core
