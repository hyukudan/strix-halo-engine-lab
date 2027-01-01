#pragma once
#include "strix/device/decode_geometry.hpp"
#include "strix/attn/fp8_plan.hpp"
#include "strix/attn/head_shapes.hpp"
#include "strix/attn/kv_grouped_rows.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "strix/attn/prepared_lanes.hpp"
#include "strix/cuda_core/types.hpp"
#include "strix/cuda_core/attention_policy.hpp"  // FlashPipe, FlashTail

namespace strix::lowprec::kv_q { struct Lane; }

namespace strix::cuda_core {

struct AttentionDims {
    std::uint32_t heads = 0, kv_heads = 0, head_dim = 256;  // GQA: q head h reads kv head h / (heads / kv_heads)
    float scale = 1.0f;
    std::uint32_t max_positions = 0;  // KV cache capacity per kv head
};

// Paged BF16 uses the prepared split reduction order. Resident lane images
// and their generation array have stable device addresses across replays.
// Query/output rows are FP32, with contiguous head features. K/V slabs are
// BF16 [head][physical row][feature]. The caller pins every page it submits.
[[nodiscard]] std::size_t paged_bf16_split_workspace_bytes(const AttentionDims&, unsigned lanes);
cudaError_t attention_decode_paged_split_bf16(const AttentionDims&, unsigned lanes,
                                              const lowprec::kv_q::Lane* device_lanes,
                                              const std::uint64_t* generations, void* workspace,
                                              std::size_t bytes, cudaStream_t stream,
                                              const unsigned* failure = nullptr);

class PreparedPagedBf16Prefill {
public:
    [[nodiscard]] static cudaError_t prepare(const AttentionDims&, unsigned lanes, unsigned max_chunk,
                                               FlashPipe, PreparedPagedBf16Prefill&);
    [[nodiscard]] cudaError_t enqueue(const lowprec::kv_q::Lane* device_lanes, const std::uint64_t* generations,
                                      cudaStream_t, const unsigned* failure = nullptr) const;
    [[nodiscard]] bool four_stage() const noexcept { return four_stage_; }
    [[nodiscard]] bool longest_first() const noexcept { return longest_first_; }
private:
    AttentionDims dims_{};
    unsigned lanes_ = 0, max_chunk_ = 0;
    FlashPipe pipe_ = FlashPipe::pad2;
    bool four_stage_ = false, longest_first_ = false;
};

// KV cache BF16, layout [kv_head][max_positions][head_dim] (one buffer each for K and V).
// pos0 is a DEVICE scalar (graph capture: the step's start position changes without re-capture).
// Stores rows k/v ([rows][kv_heads][head_dim] FP32, contiguous) at positions pos0 + r, rounding RNE to BF16.
cudaError_t kv_store(const AttentionDims& d, const float* k, const float* v, __nv_bfloat16* k_cache,
                     __nv_bfloat16* v_cache, const std::uint32_t* pos0_dev, std::uint32_t rows, cudaStream_t stream, const RowMap& rm = {});

// The decode attention prologue in one launch: rmsnorm(q_src -> q, q_gain) when q_src != null, rmsnorm(k -> k, k_gain) in
// place, rope_apply on q and k, then kv_store(k, v). Block (head, row) runs the norm_kernel<rms, NREG = 1> schedule (thread
// t holds element t, the same square sum, block_sum256 tree and inverse), the rope_kernel pair rotation and the kv_store
// RNE rounding, so q, k and both caches are bitwise those of the five launches. Views: q_src / q as rmsnorm's (rows x
// d.heads x d.head_dim), k and v contiguous [rows][d.kv_heads][d.head_dim]. cudaErrorNotSupported, nothing launched, when
// d.head_dim > 256 (the five launches still serve it) or the lever STRIX_CUDA_QK_ROPE_STORE=0.
cudaError_t qk_norm_rope_kv_store(const AttentionDims& d, const float* q_src, const GroupedView& q_src_view,
                                  const float* q_gain, float* q, const GroupedView& q_view, float* k, const float* k_gain,
                                  const float* v, std::uint32_t rotary_dim, const float* cos_table, const float* sin_table,
                                  float eps, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, const std::uint32_t* pos0_dev,
                                  std::uint32_t rows, cudaStream_t stream, const RowMap& rm = {});
// Lever state of qk_norm_rope_kv_store; test hook: -1 = follow the lever (default on), 0 = off, 1 = on.
bool qk_rope_store_enabled();
void qk_rope_store_set(int mode);

// Token-tree commit (strix/spec/tree_window.hpp): copies the K and V row at index `from` to index `to` (every KV head) in each of
// the `layers` single-session caches (bits copied, no conversion). One launch for all layers.
constexpr std::uint32_t kMaxKvMoveLayers = 64;
struct KvLayerCaches {
    __nv_bfloat16* k[kMaxKvMoveLayers];
    __nv_bfloat16* v[kMaxKvMoveLayers];
};
cudaError_t kv_move_row(const AttentionDims& d, const KvLayerCaches& caches, std::uint32_t layers, std::uint32_t from, std::uint32_t to,
                        cudaStream_t stream);

constexpr std::uint32_t kAttnChunk = device::decode_geometry::split_keys;  // positions per reduction chunk
[[nodiscard]] __host__ __device__ inline std::uint32_t attn_max_chunks(const AttentionDims& d) { return device::decode_geometry::attention_chunks(d.max_positions); }

// Floats of scratch attention_decode needs for `rows`: scores + chunk max + chunk denominators + chunk value partials.
inline std::size_t attention_scratch_floats(const AttentionDims& d, std::uint32_t rows) {
    const std::size_t rh = static_cast<std::size_t>(rows) * d.heads, mc = attn_max_chunks(d);
    return rh * d.max_positions + 2 * rh * mc + rh * mc * d.head_dim;
}

// Row r (position pos0 + r) attends to cache positions 0 .. pos0 + r (causal inside the window; the window's own K/V
// must have been stored first). q: FP32 view (rows x heads x head_dim). gate (optional, same shape, its own strides):
// out *= sigmoid(gate). ORDER per (row, head), positions split into 256-position chunks by absolute position:
// score_p = fl(dot) * scale, dot = lane owns 8 consecutive dims sequentially then xor butterfly 16..1; m = max over all positions
// (exact); e_p = expf(s_p - m); chunk denominator = block tree (thread t holds position chunk*256 + t, zero past the length) of norms.hpp;
// chunk value partial_d = sum over the chunk positions ascending of fl(e_p * v[p][d]); denom = chunk denominators added ascending,
// acc = chunk partials added ascending, out = acc / denom. Independent of rows and launch shape. head_dim 256, group <= 8.
cudaError_t attention_decode(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate,
                             const GroupedView& gv, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                             const std::uint32_t* pos0_dev, std::uint32_t rows, float* out /*[rows][heads][head_dim]*/,
                             float* scratch, cudaStream_t stream, const RowMap& rm = {});

// Single-row, linear decode. Each phase enqueues one physical launch of attention_decode.
// Enqueue scores, values and combine in order with the same scratch buffer.
enum class AttentionDecodePhase : std::uint8_t { scores, values, combine };
cudaError_t attention_decode_row_phase(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate,
                                       const GroupedView& gv, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                       const std::uint32_t* pos0_dev, float* out, float* scratch, AttentionDecodePhase phase,
                                       cudaStream_t stream);

// PREFILL attention (FAST class, NOT bitwise equal to attention_decode): causal flash attention over the BF16 KV cache for a chunk of
// `rows` query rows at positions pos0 .. pos0 + rows - 1 (the chunk's own K/V must already be stored by kv_store). Q is rounded to bf16,
// scores and the online softmax are FP32, P is rounded to bf16 for the PV mma (FP32 accumulate); out = o * sigmoid(gate) like
// attention_decode. head_dim 256, GQA group <= 8. q/gate/out use the same grouped views as attention_decode.
// FlashPipe = shared-memory pipeline of the K/V tiles only (scheduling): every pipe gives the SAME bits (same tiles, same order per row).
//   pad2: padded rows, 2 stages, two barriers per tile (the original form, kept as the off switch);
//   swz3: XOR-swizzled dense rows, 3 stages (prefetch distance 2), one barrier per tile.
// FlashTail = wave-tail split (scheduling only, SAME bits): with T = ceil(rows/128) * heads CTAs on S SMs (1 CTA/SM), the last
// T mod S tiles form a partial wave that bills a whole CTA time. split: those tiles run as jobs of w active warps (w = 1/2/4, the
// smallest with (T mod S) * 8 / w <= S, or tail_warps if non-zero), so the partial wave spreads over the idle SMs. Every warp keeps its
// 16 rows, its head and the tile count of its 128-row block, so each output row runs the same instructions on the same tiles.
// Live slices of the prepared / planned forms (scheduling only, SAME bits): a warp whose 16 rows all lie at or past `rows`
// (one-row step, verify-row, lane and planned calls; a prompt's last tile) only copies K/V and meets the barriers, so a one-row
// call does 1/8 of the tile's mma work.
// The plain prompt flash (both pipes) serves the native-path users; the prepared forms serve head_shapes::kPreparedHeadDim.
inline constexpr std::uint32_t kPrefillFlashHeadDim = ::strix::attn::head_shapes::kNativeHeadDim;
inline constexpr std::uint32_t kPrefillFlashRowsPerTile = 128;  // query rows per CTA tile (8 warps x 16 rows)
inline constexpr std::uint32_t kPrefillFlashKeysPerTile = 32;   // keys per K/V tile
// Host shape validation of attention_prefill_flash (no CUDA call, overflow-safe). The launch returns cudaErrorInvalidValue
// before any CUDA call exactly when this is false, so a caller or a harness can refuse a wrong shape before any device work;
// it does not cover pointers or the CUDA calls of the launch itself (device attribute, function attribute, launch), which
// can still fail after it passes. Admitted: head_dim 256, at least one query head, GQA group 1..8, a non-empty row range
// inside the cache, row and key tile ceilings that stay inside 32 bits (pos0 + rows <= 2^32 - 1 - 128 - 32, the prepared
// forms' step limit), and a grid whose largest tail plan (8 jobs per tile) fits grid.x (<= 2^31 - 1).
[[nodiscard]] inline bool can_launch_prefill_flash(const AttentionDims& d, std::uint32_t pos0, std::uint32_t rows) {
    constexpr std::uint32_t limit = 0xFFFFFFFFu - kPrefillFlashRowsPerTile - kPrefillFlashKeysPerTile;
    if (d.head_dim != kPrefillFlashHeadDim || d.heads == 0 || rows == 0 || d.kv_heads == 0 || d.heads % d.kv_heads != 0 ||
        d.heads / d.kv_heads > 8 || pos0 > d.max_positions || rows > d.max_positions - pos0 || pos0 > limit || rows > limit - pos0)
        return false;
    const std::uint64_t tiles = (static_cast<std::uint64_t>(rows) + kPrefillFlashRowsPerTile - 1) / kPrefillFlashRowsPerTile * d.heads;
    return tiles * 8 <= 0x7FFFFFFFull;
}
cudaError_t attention_prefill_flash(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate, const GroupedView& gv,
                                    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, std::uint32_t pos0, std::uint32_t rows,
                                    float* out, cudaStream_t stream, FlashPipe pipe = FlashPipe::pad2, FlashTail tail = FlashTail::off,
                                    std::uint32_t tail_warps = 0);

struct PreparedBf16Flash {
    const float* relative_bias = nullptr;  // [query row][query head][backward distance], natural units.
    const float* sinks = nullptr;          // [query row][query head], natural units, zero values.
    std::uint32_t relative_extent = 0;
    std::uint32_t window = 0;  // Zero retains the full prefix. Causal and per-row masks count the current query.
    bool wrapped = false;     // Cache slot = absolute position % max_positions.
    bool bidirectional = false;  // Entire block plus preceding context; no bias or sinks.
    bool row_window = false;     // Block with context bounded by each query's inclusive window (bidirectional or causal block).
};

// Projected relative bias of the prepared prompt flash (the shared attn_core::RelativeBiasProjection chain, width
// kPreparedProjectedBiasWidth): the flash computes logit(row, head, d) itself from the features [query row][query
// head][16] FP32 and the BF16 weights [16][extent] (extent = PreparedBf16Flash::relative_extent) with the chain and
// rounding of the image's producer (core::row_transforms::ShortBf16Projection<16>, ascending), so the scores carry the
// bits of the image route and PreparedBf16Flash::relative_bias is not read.
// Live operands: features and weights are read by the launch itself, so they must stay valid and unmodified until the
// stream work that carries it has completed. They must be disjoint from the output image and from the whole K and V
// cache ranges (the append writes the cache before the flash reads the features, and CTAs write output rows while
// others read the features); can_launch_prepared_bf16_projected and the launches refuse any byte overlap, host-side,
// before any enqueue. Features and weights may share memory with each other and with q.
// Failure word: the optional `failure` of the projected launches is one 4-byte-aligned unsigned that the flash (and the
// append's finite check) raise atomically, so it must stay valid until the stream work that carries it has completed. It
// must share no byte with any operand the launch or the append reads or writes: features, weights, q, sinks, the output
// image, the whole K and V caches and (append) the K and V rows; prepare_prepared_bf16_projected and the launches refuse
// any overlap or misalignment, host-side, before any enqueue.
struct PreparedBf16Projection {
    const float* features = nullptr;
    const std::uint16_t* weights = nullptr;
};
inline constexpr std::uint32_t kPreparedProjectedBiasWidth = 16;
inline constexpr std::uint32_t kPreparedProjectedBiasMaxExtent = 1024;  // [d][16] BF16 weights: 32 KB of smem

// Schedule trait of the one-row prepared step with a device position (scheduling only, SAME bits): the relative bias of
// the next 32-key tile is loaded while the current tile computes, instead of after its scores. Admitted by the launch shape: a sliding window of at least kPreparedFlashBiasAheadMinWindow keys that lies inside the bias extent, so
// every visible key reads a bias value and a full window walks 8+ key tiles. Elsewhere (full causal prefix, a short
// window, a window wider than the extent, no bias table) the incumbent instance runs unchanged.
inline constexpr std::uint32_t kPreparedFlashBiasAheadMinWindow = 256;
[[nodiscard]] inline bool prepared_flash_bias_ahead(const PreparedBf16Flash& p) {
    return p.relative_bias != nullptr && !p.bidirectional && !p.row_window && p.window >= kPreparedFlashBiasAheadMinWindow &&
           p.window <= p.relative_extent;
}

// Enabled on eligible shapes by default. STRIX_CUDA_FLASH_BIAS_AHEAD=0 restores the incumbent schedule.
[[nodiscard]] bool use_prepared_flash_bias_ahead(const PreparedBf16Flash& p);

// Cache append for the prepared slot-major layout. K/V inputs are contiguous
// [row][kv_head][dim] FP32 and cache values are rounded to BF16 nearest-even.
// In wrapped mode, the caller reserves the live window tail as well as these rows.
cudaError_t kv_store_prepared_bf16(const AttentionDims& d, const float* k, const float* v,
                                   __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, std::uint32_t pos0,
                                   std::uint32_t rows, bool wrapped, cudaStream_t stream,
                                   const std::uint32_t* device_position = nullptr,
                                   std::uint32_t retained_window = 0, unsigned* failure = nullptr);

// Full bidirectional self-attention on FP32 [row][Q,K,V][head][dim], D64 or D128.
// Scratch holds two FP32 row images (Q and BF16 K/V). A decline queues no work.
cudaError_t try_bidirectional_qkv_flash(const AttentionDims& d, const float* qkv, float* out,
                                        void* scratch, cudaStream_t stream, bool& launched);

// Validate the prepared binding before enqueuing any cache writes.
[[nodiscard]] bool can_launch_prepared_bf16_flash(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                  const float* q, const __nv_bfloat16* k_cache,
                                                  const __nv_bfloat16* v_cache, std::uint32_t pos0,
                                                  std::uint32_t rows, float* out, FlashPipe pipe);

// D128 prepared GQA binding of the shared BF16 flash core, for contiguous Q/output
// [row][head][dim] and BF16 K/V [slot][kv_head][dim]. Store the chunk's own K/V
// before launch. A wrapped cache must fit the whole live prefix of the chunk.
// FP32 online softmax and BF16 PV operands. Relative bias is added after QK scaling.
// A device position can address either one causal row or a whole block (bidirectional
// or causal-block row_window) at replay. The caller must stage valid K/V and attest the replay position
// fits the cache. An out-of-bounds block writes no output.
cudaError_t attention_prefill_prepared_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                            const float* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                            std::uint32_t pos0, std::uint32_t rows, float* out, cudaStream_t stream,
                                            FlashPipe pipe = FlashPipe::pad2,
                                            const std::uint32_t* device_position = nullptr);

// Qualification entry for split-KV block attention (bidirectional or causal-block row_window). Callers
// own the pre-appended cache and must qualify the numerical identity before
// binding this route in a production tier.
std::size_t prepared_bf16_block_split_workspace_floats(const AttentionDims& d, unsigned rows, unsigned window);
cudaError_t attention_prefill_prepared_bf16_split_block(
    const AttentionDims& d, const PreparedBf16Flash& prepared, const float* q,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, std::uint32_t pos0, std::uint32_t rows,
    float* out, std::span<float> workspace, cudaStream_t stream, const std::uint32_t* device_position = nullptr);

// Experimental FP16-cache decode flash, one row at a time, D128 or D256. Q and output are contiguous FP32.
// K/V are FP16 [slot][kv_head][dim]; the caller provides finite FP16 K/V and FP32 Q in the finite FP16 range.
// QK uses RNE(Q) and its FP16 residual, P V uses one FP16 probability and FP32 accumulation.
// With a device position, pos is its inclusive upper bound. A row beyond that bound leaves output untouched.
// Select explicitly under a bit-changing policy. Cache bytes and the result's numerical identity are caller-owned.
cudaError_t attention_decode_prepared_f16x2(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                             const float* q, const __half* k, const __half* v,
                                             std::uint32_t pos, float* out, cudaStream_t stream,
                                             const std::uint32_t* device_position = nullptr);
// Same input contract with position-canonical split-K. Supply disjoint,
// 16-byte aligned FP32 workspace of decode_split_capacity(max_positions,
// window) * heads * (head_dim + 2) floats. The merge introduces a FAST identity.
cudaError_t attention_decode_prepared_split_f16x2(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                   const float* q, const __half* k, const __half* v,
                                                   std::uint32_t pos, float* out, float* partial, std::size_t partial_floats,
                                                   cudaStream_t stream, const std::uint32_t* device_position = nullptr);


// One dense visit can store positions [device_rows, max_positions) in a
// second, mapped allocation with the same row representation.
struct PreparedKvTail {
    void* keys = nullptr;
    void* values = nullptr;
    std::uint32_t device_rows = 0;
};

cudaError_t append_attention_prepared_bf16_tail(const AttentionDims& dims, const PreparedBf16Flash& prepared,
                                               const float* q, const float* k, const float* v, void* keys, void* values,
                                               std::uint32_t first, std::uint32_t rows, float* out,
                                               cudaStream_t stream, unsigned* failure, PreparedKvTail tail);

// Prepared causal D128 attention over interleaved E4M3/E8M0 token rows.
// Appends the prepared K/V and reads the same physical row layout in the flash.
cudaError_t append_attention_prepared_fp8(const AttentionDims& dims, const PreparedBf16Flash& prepared,
                                         const float* q, const float* k, const float* v, void* keys, void* values,
                                         std::uint32_t first, std::uint32_t rows, float* out,
                                         cudaStream_t stream, unsigned* failure, PreparedKvTail tail = {},
                                         kv::Writer writer = kv::Writer::standard);

// Same prepared flash tile family, with page-addressed BF16 or compact K/V.
struct PreparedPagedRowSplit {
    std::span<float> workspace;
    bool pack_queries{};
};

// A device position supplies the first live row of this fixed-width page
// append. The owner must validate that the entire live range is mapped.
cudaError_t append_attention_prepared_paged(const AttentionDims& dims, const PreparedBf16Flash& prepared,
                                           const float* q, const float* k, const float* v,
                                           attn::kv_grouped_rows::Pages pages, kv::Form form,
                                           std::uint32_t first, std::uint32_t rows, float* out,
                                           cudaStream_t stream, unsigned* failure, const std::uint32_t* device_position = nullptr,
                                           PreparedPagedRowSplit row_split = {}, bool kv_written = false,
                                           kv::Writer writer = kv::Writer::standard);

// DECODE schedule of the prepared D128 GQA binding (FAST class, NOT bitwise equal to attention_prefill_prepared_bf16):
// one row at the DEVICE position *device_position, same operands, mask, relative bias and sink as the prepared flash.
// Keys are cut by strix/attention_split_plan.hpp (chunks counted from the first visible key; the plan depends only on
// (position, window)). Grid (kv_heads, decode_split_capacity): one CTA = one KV head, its heads / kv_heads <= 4 query
// heads (K/V read once per group) and one chunk; Q, scores, softmax and P V in FP32 (BF16 K/V widened), scores one key per
// thread, P V per (dimension pair, key quarter q: pass keys q, q + 4, ... ascending), quarters added in order, block
// reductions in fixed order. The last CTA of a KV head (device ticket, which it resets)
// merges the chunk partials in ascending chunk order after the sink term: deterministic, independent of the device and
// of CTA arrival. workspace: decode_split_workspace_bytes(d, window) bytes, 16-byte aligned; its ticket words must be
// zero before the first launch (decode_split_workspace_init) and are zero again after every completed launch.
[[nodiscard]] std::size_t decode_split_workspace_bytes(const AttentionDims& d, std::uint32_t window);
cudaError_t decode_split_workspace_init(void* workspace, const AttentionDims& d, std::uint32_t window, cudaStream_t stream);
[[nodiscard]] bool can_launch_prepared_decode_split(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                    const float* q, const __nv_bfloat16* k_cache,
                                                    const __nv_bfloat16* v_cache, const std::uint32_t* device_position,
                                                    float* out, const void* workspace, std::size_t workspace_bytes);
cudaError_t attention_decode_prepared_split_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                 const float* q, const __nv_bfloat16* k_cache,
                                                 const __nv_bfloat16* v_cache, const std::uint32_t* device_position,
                                                 float* out, void* workspace, std::size_t workspace_bytes,
                                                 cudaStream_t stream);

// LANES form of the decode schedule above (strix/attn/prepared_lanes.hpp): lane i is one query row at its own HOST
// position lanes[i].first_position over its own K / V planes (cache_slots, wrapped); q, out and the relative bias and
// sink images hold lane i at packed row i. Lane i runs the one-row body with its own plan
// (attn_split::decode_split_plan(position, window)), its own ticket words and record area: its bits are those of the
// one-row launch of that row (cohort / verify-width invariant). Attention only: lanes may share one cache (verify rows
// of one sequence). Grid capacity = decode_split_capacity(d.max_positions, window); a lane whose plan needs more chunks
// is refused (attn_split::lane_fits); a non-wrapped lane needs position < cache_slots. One launch per 16 lanes, in stream
// order. workspace: decode_split_lanes_workspace_bytes(d, window), 16-byte aligned, tickets zeroed once by
// decode_split_lanes_workspace_init and zero again after every completed launch.
[[nodiscard]] std::size_t decode_split_lanes_workspace_bytes(const AttentionDims& d, std::uint32_t window);
cudaError_t decode_split_lanes_workspace_init(void* workspace, const AttentionDims& d, std::uint32_t window,
                                              cudaStream_t stream);
[[nodiscard]] bool can_launch_prepared_decode_split_lanes(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                          const float* q,
                                                          std::span<const attn::lanes::PreparedBf16Lane> lanes,
                                                          const float* out, const void* workspace,
                                                          std::size_t workspace_bytes);
cudaError_t attention_decode_prepared_split_lanes_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                       const float* q,
                                                       std::span<const attn::lanes::PreparedBf16Lane> lanes, float* out,
                                                       void* workspace, std::size_t workspace_bytes,
                                                       cudaStream_t stream);

// Append then attend on the same stream. If supplied, failure is a device flag
// OR-ed with 1 for invalid operands or results before the stream completes.
cudaError_t append_attention_prepared_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                           const float* q, const float* k, const float* v,
                                           __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, std::uint32_t pos0,
                                           std::uint32_t rows, float* out, cudaStream_t stream,
                                           FlashPipe pipe = FlashPipe::pad2, unsigned* failure = nullptr,
                                           const std::uint32_t* device_position = nullptr, bool kv_written = false);

// The same append + attend with the relative bias projected inside the prompt flash (PreparedBf16Projection): no
// [row][head][distance] image is read or checked, the output and the cache bytes are those of the image route on the
// projected image, and `failure` is raised in the same cases (the flash reports a non-finite logit at any distance,
// masked or not, as the image's finite check does).
// prepared.relative_bias must be null and prepared.relative_extent in (0, kPreparedProjectedBiasMaxExtent], a multiple
// of 8; features and weights 16-byte aligned. Prompt rows only: not bidirectional, no device position.
[[nodiscard]] bool can_launch_prepared_bf16_projected(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                      const PreparedBf16Projection& projection, const float* q,
                                                      const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                                      std::uint32_t pos0, std::uint32_t rows, float* out,
                                                      FlashPipe pipe);
// The dynamic shared-memory ceiling of each flash specialization is set once per device (to the largest extent the
// opt-in limit admits), so concurrent launches of different extents never change a kernel attribute.
// prepare_prepared_bf16_projected does every fallible host step of a projected launch (admission, overlap, failure
// word, device opt-in) without enqueuing anything. The returned value is opaque and owns the validated launch: the flash
// specialization, its dynamic shared memory, and the dims, operands, extent and failure word that were admitted, so a
// submission cannot name a different shape or a different failure word than the one checked.
// launch_prepared_bf16_projected enqueues exactly that launch on a stream (current device), without repeating any setup,
// so its errors are only those of the launch itself (cudaErrorInvalidValue for a value that was never prepared or whose
// preparation was refused). append_attention_prepared_bf16 prepares before it writes the K/V cache and launches the
// prepared value after the write, so a refused append leaves the cache untouched and an admitted one always attends.
class PreparedProjectedLaunch {
public:
    [[nodiscard]] bool admitted() const { return smem_bytes_ > 0; }

private:
    friend cudaError_t prepare_prepared_bf16_projected(const AttentionDims&, const PreparedBf16Flash&,
                                                       const PreparedBf16Projection&, const float*,
                                                       const __nv_bfloat16*, const __nv_bfloat16*, std::uint32_t,
                                                       std::uint32_t, float*, FlashPipe, unsigned*,
                                                       PreparedProjectedLaunch&);
    friend cudaError_t prepare_prepared_bf16_projected(const AttentionDims&, const PreparedBf16Flash&,
                                                       const PreparedBf16Projection&, const float*,
                                                       const __nv_bfloat16*, const __nv_bfloat16*, std::uint32_t,
                                                       std::uint32_t, float*, FlashPipe, unsigned*,
                                                       PreparedProjectedLaunch&, bool&);
    friend cudaError_t prepare_prepared_bf16_projected(const AttentionDims&, const PreparedBf16Flash&,
                                                       const PreparedBf16Projection&, const float*,
                                                       attn::kv_grouped_rows::Pages, kv::Form, std::uint32_t,
                                                       std::uint32_t, float*, FlashPipe, unsigned*,
                                                       PreparedProjectedLaunch&, bool&);
    friend cudaError_t launch_prepared_bf16_projected(const PreparedProjectedLaunch&, cudaStream_t);
    FlashPipe pipe_ = FlashPipe::pad2;
    int smem_bytes_ = 0;
    bool four_stages_ = false;
    bool longest_first_ = false;  // 0: not prepared
    AttentionDims dims_{};
    PreparedBf16Flash prepared_{};
    PreparedBf16Projection projection_{};
    const float* q_ = nullptr;
    const __nv_bfloat16* k_cache_ = nullptr;
    const __nv_bfloat16* v_cache_ = nullptr;
    attn::kv_grouped_rows::Pages pages_{};
    kv::Form kv_form_ = kv::Form::bf16;
    std::uint32_t pos0_ = 0, rows_ = 0;
    float* out_ = nullptr;
    unsigned* failure_ = nullptr;
};
[[nodiscard]] cudaError_t prepare_prepared_bf16_projected(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                          const PreparedBf16Projection& projection, const float* q,
                                                          const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                                          std::uint32_t pos0, std::uint32_t rows, float* out,
                                                          FlashPipe pipe, unsigned* failure,
                                                          PreparedProjectedLaunch& launch);
// The same preparation with the refusal kept apart from runtime errors: cudaSuccess with `declined` true is a predictable
// refusal (geometry, overlaps, failure word, an extent above the device opt-in), nothing enqueued; any other status is a
// runtime error of the setup (`declined` false). The overload above reports a refusal as cudaErrorInvalidValue.
[[nodiscard]] cudaError_t prepare_prepared_bf16_projected(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                          const PreparedBf16Projection& projection, const float* q,
                                                          const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                                          std::uint32_t pos0, std::uint32_t rows, float* out,
                                                          FlashPipe pipe, unsigned* failure,
                                                          PreparedProjectedLaunch& launch, bool& declined);
// Paged K/V form of the projected prompt flash: same projected bias chain and finite contract over page-addressed K/V.
[[nodiscard]] cudaError_t prepare_prepared_bf16_projected(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                          const PreparedBf16Projection& projection, const float* q,
                                                          attn::kv_grouped_rows::Pages pages, kv::Form form,
                                                          std::uint32_t pos0, std::uint32_t rows, float* out,
                                                          FlashPipe pipe, unsigned* failure,
                                                          PreparedProjectedLaunch& launch, bool& declined);
cudaError_t launch_prepared_bf16_projected(const PreparedProjectedLaunch& launch, cudaStream_t stream);

// A whole projected append (K/V store, then the projected flash, then the finite check), prepared once: the flash
// preparation above, the K/V store admission and the disjointness of the K/V input rows from the failure word. The value
// owns the admitted operands; submit_append_prepared_bf16 enqueues exactly that append and repeats no fallible setup, so a
// caller may prepare, decide its route, enqueue its own producers of q / k / v, then submit.
class PreparedProjectedAppend {
public:
    [[nodiscard]] bool admitted() const { return launch_.admitted(); }

private:
    friend cudaError_t prepare_append_prepared_bf16(const AttentionDims&, const PreparedBf16Flash&,
                                                    const PreparedBf16Projection&, const float*, const float*,
                                                    const float*, __nv_bfloat16*, __nv_bfloat16*, std::uint32_t,
                                                    std::uint32_t, float*, FlashPipe, unsigned*,
                                                    PreparedProjectedAppend&, bool&);
    friend cudaError_t prepare_append_prepared_bf16(const AttentionDims&, const PreparedBf16Flash&,
                                                    const PreparedBf16Projection&, const float*, const float*,
                                                    const float*, attn::kv_grouped_rows::Pages, kv::Form, kv::Writer,
                                                    std::uint32_t, std::uint32_t, float*, FlashPipe, unsigned*,
                                                    PreparedProjectedAppend&, bool&);
    friend cudaError_t submit_append_prepared_bf16(const PreparedProjectedAppend&, cudaStream_t, bool);
    PreparedProjectedLaunch launch_;
    AttentionDims dims_{};
    const float* q_ = nullptr;
    const float* k_ = nullptr;
    const float* v_ = nullptr;
    const float* sinks_ = nullptr;
    __nv_bfloat16* k_cache_ = nullptr;
    __nv_bfloat16* v_cache_ = nullptr;
    attn::kv_grouped_rows::Pages pages_{};
    kv::Form kv_form_ = kv::Form::bf16;
    kv::Writer kv_writer_ = kv::Writer::standard;
    std::uint32_t pos0_ = 0, rows_ = 0;
    bool wrapped_ = false;
    float* out_ = nullptr;
    unsigned* failure_ = nullptr;
};
// cudaSuccess with `declined` true: a predictable refusal, nothing enqueued (the caller keeps another route); any other
// status is a runtime error. append_attention_prepared_bf16 (projected) is prepare + submit, a refusal returned as
// cudaErrorInvalidValue.
[[nodiscard]] cudaError_t prepare_append_prepared_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                       const PreparedBf16Projection& projection, const float* q,
                                                       const float* k, const float* v, __nv_bfloat16* k_cache,
                                                       __nv_bfloat16* v_cache, std::uint32_t pos0, std::uint32_t rows,
                                                       float* out, FlashPipe pipe, unsigned* failure,
                                                       PreparedProjectedAppend& append, bool& declined);
[[nodiscard]] cudaError_t prepare_append_prepared_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                       const PreparedBf16Projection& projection, const float* q,
                                                       const float* k, const float* v,
                                                       attn::kv_grouped_rows::Pages pages, kv::Form form,
                                                       kv::Writer writer, std::uint32_t pos0, std::uint32_t rows,
                                                       float* out, FlashPipe pipe, unsigned* failure,
                                                       PreparedProjectedAppend& append, bool& declined);
cudaError_t submit_append_prepared_bf16(const PreparedProjectedAppend& append, cudaStream_t stream,
                                         bool kv_written = false);
cudaError_t attention_prefill_prepared_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                            const PreparedBf16Projection& projection, const float* q,
                                            const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                            std::uint32_t pos0, std::uint32_t rows, float* out, cudaStream_t stream,
                                            FlashPipe pipe = FlashPipe::pad2, unsigned* failure = nullptr);
cudaError_t append_attention_prepared_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                           const PreparedBf16Projection& projection,
                                           const float* q, const float* k, const float* v,
                                           __nv_bfloat16* k_cache, __nv_bfloat16* v_cache, std::uint32_t pos0,
                                           std::uint32_t rows, float* out, cudaStream_t stream,
                                           FlashPipe pipe = FlashPipe::pad2, unsigned* failure = nullptr);

// A resident FAST split image, exclusive to this stream. An empty span
// selects the caller's incumbent arithmetic. The optional device position
// replaces the host placeholder for a captured one-row append.
struct PreparedBf16EagerRowSplit {
    std::span<float> workspace{};
    const std::uint32_t* position = nullptr;
};

// Decode lanes (strix/attn/prepared_lanes.hpp, the backend-neutral lane contract): lane l is packed
// row l of these images, with its own cache and position. Row widths: queries/output heads x dim,
// keys/values kv_heads x dim, relative logits heads x extent, sinks heads.
struct PreparedBf16LaneImages {
    const float* q = nullptr;
    const float* k = nullptr;
    const float* v = nullptr;
    const float* relative_bias = nullptr;
    const float* sinks = nullptr;
    float* out = nullptr;
};
// A caller that has resolved a FAST/TURBO split candidate may supply a disjoint device workspace
// for up to eight records (head_dim + 2 floats) per query in a launch block. An empty or short span
// keeps the ordered flash. A sharded row has a distinct numerical identity.
cudaError_t append_attention_prepared_paged_lanes(const AttentionDims& dims, const PreparedBf16Flash& shape,
                                                 const PreparedBf16LaneImages& images,
                                                 std::span<const attn::kv_grouped_rows::Lane> lanes, kv::Form form,
                                                 cudaStream_t stream, unsigned* failure,
                                                 attn::kv_grouped_rows::DeviceLaneBlock metadata = {},
                                                 std::span<float> split_records = {}, PreparedPagedRowSplit row_split = {}, bool kv_written = false,
                                                 kv::Writer writer = kv::Writer::standard);

// Lane-batched prepared append + attend: for every lane, the result of append_attention_prepared_bf16
// on that lane's row alone (rows = 1 at its first_position, its cache_slots and wrapped), issued as one
// cache store and one flash grid per launch block, then one finite check over the packed rows. The packed
// flash shares a K/V head across query heads and consecutive positions of its sequence. The default
// layout keeps the one-row arithmetic and operands, independently of the other lanes (EXACT, batch invariant). `shape`
// supplies window and relative extent (its bias, sinks and wrapped are per lane); d.max_positions is
// ignored (per lane). Lanes write distinct caches, or one sequence's consecutive rows on one cache whose ring
// holds them (attn::lanes::sequence_lane_caches: a verify window's rows, each at its own position; a block stores
// every row before its flash and a lane reads only positions up to its own, so it reads the keys of the row-by-row
// sequence). Refused: bidirectional shapes, any other shared cache, any lane the one-lane call refuses; every
// lane is admitted before the first store. The optional FAST packed layout
// shares one matrix panel's K/V operands across positions.
[[nodiscard]] bool can_launch_prepared_bf16_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                  const PreparedBf16LaneImages& images,
                                                  std::span<const attn::lanes::PreparedBf16Lane> lanes,
                                                  FlashPipe pipe);
cudaError_t append_attention_prepared_bf16_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                 const PreparedBf16LaneImages& images,
                                                 std::span<const attn::lanes::PreparedBf16Lane> lanes,
                                                 cudaStream_t stream, FlashPipe pipe = FlashPipe::pad2,
                                                 unsigned* failure = nullptr,
                                                 PreparedDecodeLanes layout = PreparedDecodeLanes::legacy,
                                                 unsigned multiprocessors = 0U,
                                                 PreparedBf16EagerRowSplit row_split = {}, bool kv_written = false);
// Unsplit blocks (bidirectional or causal-block row_window) with one width and an independent prepared
// ring per lane. The caller enqueues each block's K/V store before the flash.
cudaError_t attention_prefill_prepared_bf16_blocks(const AttentionDims& dims, const PreparedBf16Flash& shape,
    const PreparedBf16LaneImages& image, unsigned rows, std::span<const attn::lanes::PreparedBf16Lane> lanes,
    cudaStream_t stream, attn::lanes::DeviceLanePositions positions = {}, attn::lanes::DeviceLaneCaches caches = {});
// Launch plan of attention_prefill_flash (host arithmetic; exposed for tests and the effective-config print).
struct FlashPlan {
    std::uint32_t tiles = 0, full = 0, tail_tiles = 0, tail_warps = 8, jobs = 0;
};
FlashPlan flash_plan(std::uint32_t rows, std::uint32_t heads, std::uint32_t sms, FlashTail tail, std::uint32_t tail_warps = 0);
// Launch geometry of attention_prefill_flash for the wave planner (strix/wave_fit.hpp): q rows per CTA, CTAs per q-row tile
// (one per q head), SMs, resident CTAs per SM from the occupancy of the real kernel. Keep it in step with the kernel.
struct FlashGrid {
    std::uint32_t tile_rows = 0, ctas_per_tile = 0, sms = 0, ctas_per_sm = 0;
};
cudaError_t attention_prefill_flash_grid(const AttentionDims& d, FlashPipe pipe, int device, FlashGrid* out);
// FAST8 prefill attention (bit-changing; under the FAST8 prefill policy and its quality gate only). An e4m3 SHADOW of the BF16 KV cache
// (the BF16 cache stays the source of truth for decode and for every other path): per kv head K8 [P8][head_dim] e4m3 + ks [P8] FP32
// (k = K8 * ks, ks = amax / 448 per position), V8T [head_dim][P8] e4m3 transposed + vs [P8] (v = V8T * vs); P8 = max_positions rounded up
// to kAttn8Align. Allocate kv_shadow_e4m3_bytes and populate live positions before launching attention.
// STRIX_CUDA_FP8_NEUTRAL_TAIL=0 restores padded reads for comparison and requires zero-initialized padding.
constexpr std::uint32_t kAttn8Align = attn::fp8::capacity_alignment;
struct KvShadowE4m3 {
    std::uint8_t* k8 = nullptr;   // [kv_heads][P8][head_dim]
    float* ks = nullptr;          // [kv_heads][P8]
    std::uint8_t* v8t = nullptr;  // [kv_heads][head_dim][P8], mma key order inside 32-key groups
    float* vs = nullptr;          // [kv_heads][P8]
};
[[nodiscard]] std::uint32_t attn8_capacity(const AttentionDims& d);
[[nodiscard]] std::size_t kv_shadow_e4m3_bytes(const AttentionDims& d);  // k8 + ks + v8t + vs
// Re-quantises cache positions pos_begin .. pos_begin + count - 1 (all kv heads) from the BF16 cache into the shadow.
cudaError_t kv_shadow_e4m3(const AttentionDims& d, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const KvShadowE4m3& sh,
                           std::uint32_t pos_begin, std::uint32_t count, cudaStream_t stream);
// Same contract as attention_prefill_flash (rows at pos0 .., causal, gated output) with Q quantised per (row, head) to e4m3, S = Q8 K8^T
// and O += P'' V8 on e4m3 tensor cores (FP32 accumulate), online softmax FP32. Keys 0 .. pos0 + rows - 1 must be in the shadow.
cudaError_t attention_prefill_flash8(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate, const GroupedView& gv,
                                     const KvShadowE4m3& sh, std::uint32_t pos0, std::uint32_t rows, float* out, cudaStream_t stream);
// FAST8 DECODE / VERIFY attention (bit-changing vs attention_decode; class "d8", own identity and quality gate; never under an exact
// profile). Same contract as attention_decode (rows at device positions *pos0_dev + r or rm.pos[r], ascending; row r attends keys
// 0 .. its position; gated output [rows][heads][head_dim]) over the e4m3 shadow, with the flash8 arithmetic (Q8 per (row, head),
// S and P''V on e4m3 mma, FP32 online softmax). Work item = (kAttn8Chunk-key chunk, kv head, 128 (row, q head) pairs): the q heads
// of a kv head and all rows share each K/V tile read. Per (row, head) the bits depend only on that row's q and the shadow keys
// 0 .. its position (absolute chunks, per-row tile skip and per-row P'' scale), so verify of R rows == R one-row calls and the
// launch shape never matters. Keys 0 .. last row's position must be in the shadow (kv_shadow_e4m3 / kv_shadow_e4m3_rows).
// rm.self selects the physical shadow row for each query's own key. Ancestors stay indexed by logical position.
// rm.slot is not supported (the shadow has no slot dimension): returns cudaErrorNotSupported. Scratch: attention_decode8_scratch_floats.
constexpr std::uint32_t kAttn8Chunk = attn::fp8::split_keys;
[[nodiscard]] inline std::size_t attn8_max_chunks(const AttentionDims& d) { return (static_cast<std::size_t>(d.max_positions) + kAttn8Chunk - 1) / kAttn8Chunk; }

namespace detail {
struct KvDecodeRowMapSupport {
    bool slots, indexed_self;

    [[nodiscard]] constexpr bool supports(const RowMap& rm) const {
        return (slots || rm.slot == nullptr) && (indexed_self || rm.self == nullptr);
    }
};

inline constexpr KvDecodeRowMapSupport kBf16KvRowMap{.slots = true, .indexed_self = true};
inline constexpr KvDecodeRowMapSupport kE4m3KvRowMap{.slots = false, .indexed_self = true};
inline constexpr KvDecodeRowMapSupport kPacked4KvRowMap{.slots = false, .indexed_self = false};
}  // namespace detail

// Capability of the selected reader for the supplied attention shape.
[[nodiscard]] inline bool attention_decode_kv_supports_tree(const AttentionDims& d, bool e4m3, bool packed4) {
    if (packed4) return detail::kPacked4KvRowMap.indexed_self;
    if (e4m3) return detail::kE4m3KvRowMap.indexed_self && attn8_capacity(d) != 0;
    return detail::kBf16KvRowMap.indexed_self;
}
[[nodiscard]] std::size_t attention_decode8_scratch_floats(const AttentionDims& d, std::uint32_t rows);
// Quantises the shadow at the positions of `rows` decode rows (same bytes as kv_shadow_e4m3 for those positions); call after kv_store.
cudaError_t kv_shadow_e4m3_rows(const AttentionDims& d, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const KvShadowE4m3& sh,
                                const std::uint32_t* pos0_dev, std::uint32_t rows, cudaStream_t stream, const RowMap& rm = {});
cudaError_t attention_decode8(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate, const GroupedView& gv,
                              const KvShadowE4m3& sh, const std::uint32_t* pos0_dev, std::uint32_t rows, float* out, float* scratch,
                              cudaStream_t stream, const RowMap& rm = {});
// Decode / verify attention of one layer with its K/V READ FORM as a trait: kv8 == nullptr -> the exact BF16 walk
// (attention_decode, row-shared plan); kv8 != nullptr -> the FAST e4m3 form (the step rows are quantised into the shadow,
// then attention_decode8). The BF16 cache stays the source of truth in both forms (kv_store before this call). Scratch:
// max(attention_scratch_floats, attention_decode8_scratch_floats). Engines bind this one entry, never the two bodies.
inline cudaError_t attention_decode_kv(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate,
                                       const GroupedView& gv, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                       const KvShadowE4m3* kv8, const std::uint32_t* pos0_dev, std::uint32_t rows, float* out,
                                       float* scratch, cudaStream_t stream, const RowMap& rm = {}) {
    if (kv8 == nullptr) return attention_decode(d, q, qv, gate, gv, k_cache, v_cache, pos0_dev, rows, out, scratch, stream, rm);
    if (!detail::kE4m3KvRowMap.supports(rm)) return cudaErrorNotSupported;
    if (const cudaError_t e = kv_shadow_e4m3_rows(d, k_cache, v_cache, *kv8, pos0_dev, rows, stream, rm); e != cudaSuccess) return e;
    return attention_decode8(d, q, qv, gate, gv, *kv8, pos0_dev, rows, out, scratch, stream, rm);
}
// NVFP4 SHADOW of the BF16 cache (--kv nvfp4; FAST class, bit-changing, own identity; contract strix/attn/kv_nvfp4_decode.hpp):
// two planes (K, V) of kv::plane_layout(Form::nvfp4_g16_row, {kv_heads, head_dim}, max_positions) = the row-codec values of
// kv-nvfp4-g16-row-pow2-v1, [head][position] arrays of E2M1 codes, E4M3 group multipliers and an outer power of two. The BF16 cache
// stays the source of truth; a tile holding a sink key or a recent key is read from it (policy in the contract header).
struct KvShadowNvfp4 {
    std::uint8_t* k = nullptr;    // K plane, kv_shadow_nvfp4_plane_bytes bytes
    std::uint8_t* v = nullptr;    // V plane
    unsigned* failure = nullptr;  // device word, zero-initialised by the owner: bit 0 = a non-finite BF16 master row was encoded
                                  // (Int4G16 also bit 2 = a group scale overflowed half)
    bool int4 = false;            // Int4G16 trait (--kv int4, kv-shadow-i4g16-v1 values, kn::int4_layout): same writer and read body
    bool rne = false;  // full E4M3 group scale, same plane strides and reader
};
[[nodiscard]] std::size_t kv_shadow_nvfp4_plane_bytes(const AttentionDims& d, bool int4 = false);  // 0: geometry not supported
// Encodes cache positions pos_begin .. pos_begin + count - 1 (all kv heads) into the shadow (the shared row codec body).
cudaError_t kv_shadow_nvfp4(const AttentionDims& d, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const KvShadowNvfp4& sh,
                            std::uint32_t pos_begin, std::uint32_t count, cudaStream_t stream);
// Same bytes for the positions of `rows` decode rows (device positions *pos0_dev + r or rm.pos[r]); call after kv_store.
cudaError_t kv_shadow_nvfp4_rows(const AttentionDims& d, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const KvShadowNvfp4& sh,
                                 const std::uint32_t* pos0_dev, std::uint32_t rows, cudaStream_t stream, const RowMap& rm = {});
[[nodiscard]] std::size_t attention_decode_nvfp4_scratch_floats(const AttentionDims& d, std::uint32_t rows);
// Same contract as attention_decode (rows at device positions, ascending, gated output [rows][heads][head_dim]) with the K/V read
// of the NVFP4 shadow (keys 0 .. last row position must be in it). rm.slot / rm.self are not supported (cudaErrorNotSupported).
cudaError_t attention_decode_nvfp4(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate, const GroupedView& gv,
                                   const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const KvShadowNvfp4& sh,
                                   const std::uint32_t* pos0_dev, std::uint32_t rows, float* out, float* scratch, cudaStream_t stream,
                                   const RowMap& rm = {});
// attention_decode_kv with the NVFP4 shadow as the read-form trait (the step rows are encoded into the shadow, then read).
inline cudaError_t attention_decode_kv(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate,
                                       const GroupedView& gv, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                       const KvShadowNvfp4* kv4, const std::uint32_t* pos0_dev, std::uint32_t rows, float* out,
                                       float* scratch, cudaStream_t stream, const RowMap& rm = {}) {
    if (kv4 == nullptr) return attention_decode(d, q, qv, gate, gv, k_cache, v_cache, pos0_dev, rows, out, scratch, stream, rm);
    if (!detail::kPacked4KvRowMap.supports(rm)) return cudaErrorNotSupported;
    if (const cudaError_t e = kv_shadow_nvfp4_rows(d, k_cache, v_cache, *kv4, pos0_dev, rows, stream, rm); e != cudaSuccess) return e;
    return attention_decode_nvfp4(d, q, qv, gate, gv, k_cache, v_cache, *kv4, pos0_dev, rows, out, scratch, stream, rm);
}
// p[i] = base + step * i for i < n (small device helper used to address attention windows).
cudaError_t iota_u32(std::uint32_t* p, std::uint32_t n, std::uint32_t base, std::uint32_t step, cudaStream_t stream);

}  // namespace strix::cuda_core
