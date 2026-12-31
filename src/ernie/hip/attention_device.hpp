#pragma once

#include "strix/env_flags.hpp"
// ERNIE 5.5 Flash Preview device AttentionLayer (model adapter, header-only, binds shared families only):
// == ernie::attention_reference (src/ernie/attention.cpp) for the checkpoint contract set of the host chats
// (checkpoint-attention, kv-no-head-norm, vha-swap, checkpoint-stores; see device_layer.hpp), row by row in position order.
//
// Shared families bound (no ERNIE kernel bodies here; every step is a shared op fed with this model's data and shapes):
//   projections   device::linear (core/dense_linear row sweep, FP8 e4m3_b128 rows; BF16 store = checkpoint_stores)
//   norms         ops/norm rms_bf16_rows (gained, BF16 once; per-head unweighted plain; the declared square root: Bf16Declared*Traits)
//   RoPE          ops/rope (interleaved pairs, tables from attn::hybrid_rope_row = the host's floats, Round::bf16)
//   attention     attn_core/dense_decode (main schedule + the optional sink): HCA window layers Dim 512, group 64,
//                 kv 1, K = V; MLA layers in the host's ABSORBED form as one shared latent head: Dim 768 = latent 512 |
//                 rotary 64 | 192 zeros (the zero tail adds exactly +0 to every dot), K = V = the cache row,
//                 ctx[0, 512) = the latent output
//   VHA, gate     attn_core/value_head_mix (tile form of the folded BF16 matrix of the host fold) and Bf16RoundedSigmoidProduct
//   layouts       core/row_transforms StridedCopy (head / group gathers for the per-head and per-group sweeps)
//
// FAST attend (the ERNIE FAST profile, Weights::decoded_tile(); EXACT never takes it): launches of >= kFlashRows rows run
// the same key lists (window_pool::Keys, the selected IdList, the causal prefix) through attn_core/sparse_flash_keys.hpp
// on the shared sparse flash core (bf16 WMMA, online softmax; FAST bits), 2 launch rows of 32 heads per position. The
// cache, the lists and every other step are the exact form's; decode and short verify windows keep dense_decode.
//
// MLA absorb: q_latent[h][d] = sum_i q[h][i] W_K[h][i][d] over the 192 nope channels of kv_b_proj. The sweep reads rows
// of a matrix, so the key rows of each head are repacked on the host (the same FP8 codes, the same F32 block scales:
// weight bits = the host decode) as a transposed FP8 matrix T_h [512][256]: the 192 input channels are shifted by
// (h * 448) % 128 zero channels so that every 128-column block lies in one 128-row scale block of the checkpoint (a
// head's 448 rows are not block aligned); the sweep input is the head's q row read from that shifted offset (the
// zero-weighted neighbours are finite values of the adjacent rows). The value up-projection is a row slice of the
// FP8 matrix itself (rows h * 448 + 192 .. + 256).
//
// HCA compressor (shared bodies, attn_core/compressor_pool.hpp): every row compressor value / gate projections (row
// sweep, BF16 stores) feed a ring of the last 128 rows; the row at position % 128 == 127 pools its group (declared exp
// softmax with the APE), the shared norm / rope (position + 1 - 128) / BF16 round make the pooled row, stored behind the
// position rows of the same cache. The attend walks the key list of attn_core/window_pool_keys.hpp (the window rows,
// then every pooled row completed at or before the row), through the Keys trait of dense_decode.
//
// MLA selection (index_device.hpp, shared score / select families): every row stores its FP4-round-tripped index key; from
// position 2176 on the indexer scores the rows below the window, keeps the top 2048 and attends the selected list plus
// the window (dense_decode attend with a selected list through the Keys trait). Below 2176 the list is dense.
//
// Scope: HCA and MLA positions < max_positions (<= the model maximum context, the cache and the tables are sized by it). Anything else returns
// hipErrorNotSupported. The cache and scratch are owned by the object (freed by its destructor); reset() restarts at
// position 0 and keeps all uploaded weights, folded matrices, tables and absorb images.
#include "strix/hip/legacy_intrinsics.hpp"  // the WMMA spellings attn_core/wmma_types.hpp (via cache_rows) expects of its includer
#include "strix/hip/legacy_launch.hpp"

#include "attn_core/decode_qkv_post_hip.hpp"
#include "attn_core/cache_rows.hpp"
#include "attn_core/compressor_pool.hpp"
#include "attn_core/dense_decode.hpp"
#include "attn_core/sparse_flash_keys.hpp"
#include "attn_core/window_pool_keys.hpp"
#include "attn_core/value_head_mix.hpp"
#include "attn_core/value_head_mix_reference.hpp"
#include "core/row_transforms.hpp"
#include "ernie/hip/device_weights.hpp"
#include "ernie/hip/index_device.hpp"
#include "ernie/hip/step_clock.hpp"
#include "ops/norm/rms_bf16_rows.hpp"
#include "ops/rope/rope_device.hpp"
#include "strix/attn/hybrid_rope.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "xport/tp_rows_join_hip.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace strix::ernie::device {

// Transient buffers of the attention layers of one rank: one layer runs at a time, so every layer bound to the object
// carves its per-launch buffers from the same arena (bump offsets from 0 per layer; HCA and MLA layers overlap), sized
// for `rows` rows per launch and `max_positions` selection scores per row. The MLA absorbed-query rows keep a zero tail
// (dims 576..767 of each head, read by the exact Dim-768 attend), so they live in their own region, zeroed once.
class AttentionScratch {
public:
    // Per-row floats of the larger layer kind (MLA: q-lora, gate, mix, q, kv, ctx, absorbed / latent / value rows, index
    // rows, list ids and histogram) plus the pooled rows of an HCA launch; AttentionLayer throws if a carve overflows.
    static constexpr std::size_t kRowFloats = 1024U + 16384U + 32768U + 32768U + 576U + 49152U + 16384U + 32768U + 32768U +
                                              16384U + 128U + 2U * 8192U + 2U * 64U + 256U + 2176U + 1U;
    AttentionScratch(unsigned rows, unsigned max_positions) : rows_(rows), max_positions_(max_positions) {
        if (rows == 0U || rows % 128U != 0U) throw std::invalid_argument("ERNIE AttentionScratch: rows (a multiple of 128)");
        bytes_ = (std::size_t{rows} * (kRowFloats + max_positions) + std::size_t{rows / 128U + 1U} * 512U) * sizeof(float) +
                 64U * kAlign;
        zero_bytes_ = std::size_t{rows} * 64U * 768U * sizeof(float);
        check(hipMalloc(&arena_, bytes_), "attention scratch");
        check(hipMalloc(&zero_rows_, zero_bytes_), "attention scratch (zero-tail rows)");
        check(hipMemset(zero_rows_, 0, zero_bytes_), "attention scratch (zero-tail rows)");
    }
    AttentionScratch(const AttentionScratch&) = delete;
    AttentionScratch& operator=(const AttentionScratch&) = delete;
    ~AttentionScratch() {
        (void)hipFree(arena_);
        (void)hipFree(zero_rows_);
    }
    [[nodiscard]] unsigned rows() const { return rows_; }
    [[nodiscard]] unsigned max_positions() const { return max_positions_; }
    [[nodiscard]] std::size_t bytes() const { return bytes_ + zero_bytes_; }
    // [offset, offset + bytes) of the arena (offset advanced, 256-B aligned); throws past the end.
    float* carve(std::size_t& offset, std::size_t bytes) const {
        const std::size_t at = (offset + kAlign - 1U) / kAlign * kAlign;
        if (at + bytes > bytes_) throw std::runtime_error("ERNIE AttentionScratch: arena too small");
        offset = at + bytes;
        return reinterpret_cast<float*>(static_cast<unsigned char*>(arena_) + at);
    }
    [[nodiscard]] float* zero_tail_rows(std::size_t bytes) const {
        if (bytes > zero_bytes_) throw std::runtime_error("ERNIE AttentionScratch: zero-tail rows too small");
        return static_cast<float*>(zero_rows_);
    }

private:
    static constexpr std::size_t kAlign = 256U;
    unsigned rows_, max_positions_;
    std::size_t bytes_ = 0, zero_bytes_ = 0;
    void* arena_ = nullptr;
    void* zero_rows_ = nullptr;
};

class AttentionLayer {
public:
    static constexpr unsigned kMaxRows = 128U;
    // HCA bound: the model maximum context (the max_positions argument of the object sizes the cache and the tables).
    static constexpr unsigned kHcaLimit = static_cast<unsigned>(data::dims::max_context);
    [[nodiscard]] bool is_mla() const { return mla_; }  // MLA layer (else HCA)

    // `tensor_prefix` (non-empty) and `rope_base` (> 0) bind the HCA operator chain to another block's weights and a plain
    // interleaved RoPE (the drafter's blocks "model.mtp.I."; layer selects the HCA shape, e.g. 1). Defaults: the target layer.
    // `shared` (optional): the rank's transient buffers (AttentionScratch, launches of up to shared->rows() rows); without it
    // the object owns buffers for kMaxRows rows.
    // `history`: pooled = the target HCA layer (window rows + one compressed row per completed 128-row group);
    // window_only = a block without a compressor (the drafter, KvSource::own_ring of the sliding window): the key list of
    // every position is its window rows alone (window_pool::Keys with no pooled rows), at any position below the bound,
    // and a drafter block attends the window that ends at the block's last row.
    enum class History { pooled, window_only };
    AttentionLayer(Weights& w, unsigned layer, unsigned max_positions, const std::string& tensor_prefix = {},
                   double rope_base = 0.0, const AttentionScratch* shared = nullptr, History history = History::pooled,
                   unsigned slots = 1U, bool hca_group_sweep = false)
        : w_(w), layer_(layer), mla_(layer_is_mla(layer)), shared_(shared), rows_cap_(shared != nullptr ? shared->rows() : kMaxRows),
          fast_attend_(w.decoded_tile()), index_bf16_(w.index_bf16()), hca_group_sweep_(hca_group_sweep),
          ratio_(history == History::pooled ? kRatio : kNoPool) {
        if (slots == 0U) throw std::invalid_argument("ERNIE AttentionLayer: zero slots");
        if (history == History::window_only && layer_is_mla(layer))
            throw std::invalid_argument("ERNIE AttentionLayer: window-only history is an HCA-shape block");
        if (shared != nullptr && max_positions > shared->max_positions())
            throw std::invalid_argument("ERNIE AttentionLayer: positions past the shared scratch");
        namespace a = data::attention;
        if (layer >= kLayerCount || max_positions == 0U) throw std::invalid_argument("ERNIE AttentionLayer: layer / bound");
        max_positions_ = max_positions;
        limit_ = mla_ ? kMlaLimit : kHcaLimit;
        if (max_positions_ > limit_) max_positions_ = limit_;
        heads_ = static_cast<unsigned>(a::mla::n_heads);
        if (heads_ != kHeadsMla) throw std::invalid_argument("ERNIE AttentionLayer: 64 heads (value head mix, attend shapes)");
        eps_ = static_cast<float>(a::rms_norm_eps);
        prefix_ = (tensor_prefix.empty() ? target_layer_prefix(layer) : tensor_prefix) + "self_attn.";
        qlora_ = transient(kQRank);
        gate_ = transient((mla_ ? 16384U : 8192U));
        mix_ = transient(16384U * (mla_ ? 1U : 2U));
        // Weights (pre-uploaded: load time is not first-token time).
        const std::string p = prefix_;
        gate_proj_ = &w.matrix(p + "gate_proj.weight");
        o_proj_ = &w.matrix(p + "o_proj.weight");
        folded_ = w.upload_floats(fold_vha());
        sinks_ = w.vector(p + (mla_ ? "core_attention.softmax_offset" : "core_attention.attn_sink"));
        if (!mla_) {
            q_down_ = &w.matrix(p + "linear_q_down_proj.weight");
            q_up_ = &w.matrix(p + "linear_q_up_proj.weight");
            kv_ = &w.matrix(p + "linear_kv_proj.weight");
            o_group_ = &w.matrix(p + "linear_o_group_proj");
            q_norm_ = gain(p + "q_layernorm.weight");
            kv_norm_ = gain(p + "kv_layernorm.weight");
            // window layers: the compressed (YaRN) domain, theta 160000
            const attn::HybridYarn yarn{static_cast<double>(a::rope_scaling::original_max_position_embeddings),
                                        a::rope_scaling::factor, a::rope_scaling::beta_fast, a::rope_scaling::beta_slow};
            if (rope_base > 0.0) build_rope(rope_base, nullptr);
            else build_rope(a::compress_rope_theta, &yarn);
            q_ = transient(32768U);
            kv_buf_ = transient(512U);
            ctx_ = transient(32768U);
            hg_ = transient(32768U);
            og_ = transient(8192U);
            // the host keeps no compressor state for a shorter bound; a window-only block has no compressor
            keep_compressor_ = ratio_ == kRatio && max_positions_ >= kRatio;
            pool_rows_ = max_positions_ / kRatio + 1U;
            pool_base_ = max_positions_;
            cache_ = cache(std::size_t{max_positions_ + pool_rows_} * 512U);
            if (keep_compressor_) {
                comp_v_ = &w.matrix(p + "core_attention.compressor.linear_wkv.weight");
                comp_g_ = &w.matrix(p + "core_attention.compressor.linear_wgate.weight");
                comp_ape_ = w.vector(p + "core_attention.compressor.ape", std::size_t{kRatio} * 512U);
                comp_norm_ = gain(p + "core_attention.compressor.norm.weight");
                cv_ = transient(512U);
                cg_ = transient(512U);
                ring_v_ = scratch(std::size_t{kRatio} * 512U);
                ring_g_ = scratch(std::size_t{kRatio} * 512U);
                pooled_ = transient_total(std::size_t{rows_cap_ / kRatio + 1U} * 512U);
                std::vector<std::uint32_t> at(pool_rows_);  // the rope position of a group: its first row
                for (unsigned g = 0; g < pool_rows_; ++g) at[g] = g * kRatio;
                pool_positions_ = static_cast<std::uint32_t*>(alloc(at.size() * sizeof(std::uint32_t)));
                check(hipMemcpy(pool_positions_, at.data(), at.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice), "pool positions");
            }
        } else {
            q_down_ = &w.matrix(p + "q_a_proj.weight");
            q_up_ = &w.matrix(p + "q_b_proj.weight");
            kv_ = &w.matrix(p + "kv_a_proj_with_mqa.weight");
            q_norm_ = gain(p + "q_a_layernorm.weight");
            kv_norm_ = gain(p + "kv_a_layernorm.weight");
            build_rope(static_cast<double>(a::rope_theta), nullptr);
            build_absorb(p + "kv_b_proj.weight");
            q_ = transient(16384U);
            kv_buf_ = transient(576U);
            ctx_ = transient(kHeadsMla * kMlaDim);
            qt_ = transient(16384U);
            ql_ = transient(kHeadsMla * 512U);
            qk_ = zero_tail_rows(std::size_t{kHeadsMla} * kMlaDim);  // the zero tail of qk_ stays +0
            ol_ = transient(kHeadsMla * 512U);
            oh_ = transient(16384U);
            cache_ = cache(std::size_t{max_positions_} * kMlaCacheWidth);
            init_index(p);
        }
        std::vector<std::uint32_t> iota(max_positions_);
        std::iota(iota.begin(), iota.end(), 0U);
        positions_ = static_cast<std::uint32_t*>(alloc(iota.size() * sizeof(std::uint32_t)));
        check(hipMemcpy(positions_, iota.data(), iota.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice), "positions");
        histories_.reserve(slots);
        histories_.push_back({cache_, ring_v_, ring_g_, idx_keys_, 0U});
        for (unsigned lane = 1U; lane < slots; ++lane) {
            const auto elements = mla_ ? std::size_t{max_positions_} * kMlaCacheWidth
                                       : std::size_t{max_positions_ + pool_rows_} * 512U;
            histories_.push_back({cache(elements),
                keep_compressor_ ? scratch(std::size_t{kRatio} * 512U) : nullptr,
                keep_compressor_ ? scratch(std::size_t{kRatio} * 512U) : nullptr,
                mla_ ? scratch(std::size_t{max_positions_} * idx::kDim) : nullptr, 0U});
        }
    }
    AttentionLayer(const AttentionLayer&) = delete;
    AttentionLayer& operator=(const AttentionLayer&) = delete;
    ~AttentionLayer() {
        for (auto* p : owned_) (void)hipFree(p);
    }

    [[nodiscard]] unsigned layer() const { return layer_; }
    [[nodiscard]] unsigned piece_rows() const { return rows_cap_; }  // rows per rows() launch
    void reset() { position_ = 0; }
    void select_slot(unsigned lane) {
        if (lane == active_slot_) return;
        const auto& history = histories_.at(lane);
        histories_[active_slot_].position = position_;
        active_slot_ = lane;
        cache_ = history.cache;
        ring_v_ = history.ring_v;
        ring_g_ = history.ring_g;
        idx_keys_ = history.index_keys;
        position_ = history.position;
    }
    [[nodiscard]] static constexpr unsigned row_align() noexcept { return kRatio; }
    [[nodiscard]] std::size_t snapshot_bytes(unsigned rows) const {
        if (rows > max_positions_ || rows % kRatio != 0U) throw std::invalid_argument("ERNIE KV snapshot extent");
        const auto words = mla_ ? std::size_t{rows} * kMlaCacheWidth
                                : (std::size_t{rows} + rows / kRatio) * 512U;
        return words * sizeof(std::uint16_t) + (mla_ ? std::size_t{rows} * idx::kDim * sizeof(float) : 0U);
    }
    [[nodiscard]] std::size_t range_bytes(unsigned row_begin, unsigned row_end) const {
        if (row_begin > row_end || row_end > max_positions_ || row_begin % kRatio != 0U || row_end % kRatio != 0U)
            throw std::invalid_argument("ERNIE KV range extent");
        return snapshot_bytes(row_end - row_begin);
    }
    void export_rows(unsigned row_begin, unsigned row_end, std::span<std::byte> bytes, hipStream_t stream) {
        if (bytes.size() != range_bytes(row_begin, row_end) || row_end > position_)
            throw std::logic_error("ERNIE KV export outside the live range");
        range_copy(row_begin, row_end, bytes.data(), nullptr, stream);
    }
    void import_rows(unsigned row_begin, unsigned row_end, std::span<const std::byte> bytes, hipStream_t stream) {
        if (bytes.size() != range_bytes(row_begin, row_end))
            throw std::invalid_argument("ERNIE KV import image size");
        range_copy(row_begin, row_end, nullptr, bytes.data(), stream);
        if (row_end > position_) position_ = row_end;
    }
    void capture_prefix(unsigned rows, std::span<std::byte> bytes, hipStream_t stream) {
        if (rows > position_ || bytes.size() != snapshot_bytes(rows))
            throw std::logic_error("ERNIE KV capture outside the live prefix");
        snapshot_copy(rows, rows, bytes.data(), nullptr, stream);
    }
    void restore_prefix(unsigned source_rows, unsigned rows, std::span<const std::byte> bytes, hipStream_t stream) {
        if (rows > source_rows || bytes.size() != snapshot_bytes(source_rows))
            throw std::invalid_argument("ERNIE KV restore image size");
        snapshot_copy(source_rows, rows, nullptr, bytes.data(), stream);
        position_ = rows;
    }
    // Fixture diagnostics: after each projection the rows' output is copied to a snapshot buffer (name = the tensor role,
    // e.g. "linear_q_up_proj.weight"); off by default (no copies).
    void enable_debug() { debug_ = true; }
    [[nodiscard]] const std::uint16_t* debug_cache() const { return cache_; }  // BF16 rows [position][width] (width 512 / 576)
    [[nodiscard]] const std::uint16_t* debug_pool_cache() const { return cache_ + std::size_t{pool_base_} * 512U; }  // HCA: pooled rows [group][512]
    [[nodiscard]] const float* snapshot(const std::string& name) const {
        const auto it = snaps_.find(name);
        return it == snaps_.end() ? nullptr : it->second;
    }
    [[nodiscard]] unsigned position() const { return position_; }
    // Speculative verify: drop the rows at and after `to` (their cache slots are rewritten by the next rows()).
    void rewind(unsigned to) {
        if (to <= position_) position_ = to;
    }
    // Block-drafter forms (HCA only; neither moves position()). context_rows: the key/value rows of `f` [n][4096] stored
    // at slots [position, position + n). block_rows: the n rows of x as one bidirectional block at slots
    // [position, position + n): every row attends all slots [0, position + n) (context + the whole block), the block's own
    // key/value rows overwrite the slots after the context. block_lanes: the blocks of several slots in one call, x = the
    // segments' rows in order; the row-wise projections run once over every row, the rope, the cache store and the
    // attend of a segment run on its own slot's history at its own position (the launches block_rows makes for it), so
    // a segment's rows carry the bits of its own block_rows call. The selected slot is unchanged on return.
    hipError_t context_rows(const float* f, unsigned n, unsigned position, hipStream_t stream) {
        constexpr unsigned kWidth = 512U;
        if (mla_ || n == 0U || n > rows_cap_ || position + n > max_positions_) return hipErrorNotSupported;
        hipError_t e = linear<true>(*kv_, f, kv_buf_, n, stream);
        if (e == hipSuccess) e = rms(kv_buf_, kv_norm_, kv_buf_, n, kWidth, kWidth, kWidth, stream);
        if (e == hipSuccess) e = rope(kv_buf_, n, position, 1U, kWidth, 0U, 448U, false, stream);
        if (e == hipSuccess)
            e = store_cache(kv_buf_, n, position, kWidth, stream);
        return e;
    }
    struct BlockSegment {
        unsigned slot = 0, rows = 0, position = 0;
    };
    hipError_t block_rows(const float* x, unsigned n, unsigned position, float* out, hipStream_t stream) {
        const BlockSegment segment{active_slot_, n, position};
        return block_lanes(x, std::span(&segment, 1U), out, stream);
    }
    hipError_t block_lanes(const float* x, std::span<const BlockSegment> segments, float* out, hipStream_t stream) {
        if (mla_ || segments.empty() || (keep_compressor_ && segments.size() > 1U)) return hipErrorNotSupported;
        unsigned n = 0;
        for (const auto& segment : segments) {
            if (segment.rows == 0U || segment.slot >= histories_.size() ||
                std::uint64_t{segment.position} + segment.rows > max_positions_)
                return hipErrorNotSupported;
            n += segment.rows;
        }
        if (n > rows_cap_) return hipErrorNotSupported;
        const unsigned selected = active_slot_;
        const auto status = hca(x, n, segments.front().position, out, stream, true, segments);
        select_slot(selected);
        return status;
    }
    // Fixture diagnostics (MLA): the dequantised index key rows [position][128], the last call's selected lists and counts.
    [[nodiscard]] const float* debug_index_keys() const { return idx_keys_; }
    [[nodiscard]] const std::uint32_t* debug_index_ids() const { return idx_ids_; }  // [row][idx::kListMax]
    [[nodiscard]] const std::uint32_t* debug_index_counts() const { return idx_counts_; }
    // MLA only: store the index keys of rows [position, position + rows) without running the layer (the cache rows stay
    // unwritten: fixture fill of long prefixes whose attention output is not compared).
    hipError_t index_fill(const float* x, unsigned rows, unsigned position, hipStream_t stream) {
        if (!mla_ || rows == 0U || position != position_ || rows > rows_cap_ || position + rows > max_positions_)
            return hipErrorInvalidValue;
        namespace i = idx;
        if (const hipError_t e = linear<true>(*idx_wk_, x, idx_raw_k_, rows, stream); e != hipSuccess) return e;
        i::key_kernel<i::Shape><<<rows, 32, 0, stream>>>(idx_raw_k_, idx_gain_, idx_bias_, eps_, cos_, sin_, position, idx_keys_);
        if (const hipError_t e = hipGetLastError(); e != hipSuccess) return e;
        position_ += rows;
        return hipSuccess;
    }
    [[nodiscard]] std::size_t device_bytes() const { return bytes_; }
    // Opt-in sub-step clock of rows() (nullptr = none, the unchanged path).
    void set_clock(StepClock* clock) { clock_ = clock; }
    // Two-rank share of an HCA layer (ERNIE pair TP decode; nullptr = one rank). The owner set the Weights row windows of
    // this layer's q_up (heads [32r, 32r + 32)), gate_proj and o_group (groups [4r, 4r + 4)) and o_proj (outputs
    // [2048r, 2048r + 2048)) before the layer was built. MLA layers ignore it (replicated: every rank runs them whole).
    void set_tp(xport::tp_rows_join::RowsJoin* join) { tp_ = mla_ ? nullptr : join; }

    // x: FP32 rows [rows][4096]; out: FP32 rows [rows][4096]; positions [position, position + rows) consecutive and
    // position == the next unwritten cache row (the object appends the rows to its own cache).
    hipError_t rows(const float* x, unsigned rows, unsigned position, exec::Phase phase, float* out, hipStream_t stream) {
        if (rows == 0U || position != position_) return hipErrorInvalidValue;
        if (rows > rows_cap_ || position + rows > max_positions_) return hipErrorNotSupported;
        step_begin(clock_, mla_ ? Step::mla_qkv : Step::hca_qkv, stream);
        hipError_t status = hipSuccess;
        if (mla_ && position < idx::kDenseRows && position + rows > idx::kDenseRows) {
            // a launch never straddles the dense-list bound: the rows below it keep the causal prefix walk
            const unsigned head = idx::kDenseRows - position;
            status = mla(x, head, position, phase, out, stream);
            if (status == hipSuccess)
                status = mla(x + std::size_t{head} * kRowWidth, rows - head, idx::kDenseRows, phase,
                             out + std::size_t{head} * kRowWidth, stream);
        } else {
            status = mla_ ? mla(x, rows, position, phase, out, stream) : hca(x, rows, position, out, stream);
        }
        step_end(clock_, stream);
        if (status == hipSuccess) position_ += rows;
        return status;
    }

private:
    static constexpr unsigned kMlaCacheWidth = 576U, kMlaDim = 768U;

    // FAST attend shapes (model data for attn_core/sparse_flash_keys.hpp): 64 heads = 2 launch rows of 32; HCA rows [512]
    // (K = V), MLA cache rows [latent 512 | rotary 64] and absorbed queries padded to 768.
    struct HcaFlash {
        static constexpr unsigned kHeads = 32U, kGroups = 2U, kDim = 512U, kRope = 0U, kRowStride = 512U, kQueryStride = 512U;
        static constexpr float kScale = 0.044194173824159216F;  // 512^-1/2
        static constexpr bool kSink = true;
    };
    struct MlaFlash {
        static constexpr unsigned kHeads = 32U, kGroups = 2U, kDim = 512U, kRope = 64U, kRowStride = kMlaCacheWidth, kQueryStride = kMlaDim;
        static constexpr float kScale = 0.0625F;  // (192 + 64)^-1/2, exact
        static constexpr bool kSink = true;
    };
    // Rows per launch from which the FAST attend takes the flash form (2 work-groups per row: >= 128 fill the device).
    static constexpr unsigned kFlashRows = 64U;
    [[nodiscard]] bool flash(unsigned rows) const { return fast_attend_ && rows >= kFlashRows; }

    static constexpr unsigned kQRank = 1024U, kMlaLimit = static_cast<unsigned>(data::dims::max_context), kRatio = 128U, kWindow = 128U, kHeadsMla = 64U,
                              kNoPool = 0xffffffffU,  // window_only: (t + 1) / kNoPool = 0 pooled rows at every bound
                              kRowWidth = 4096U;  // x / out rows

#define STRIX_ERNIE_ATT(expr) \
    do { if (const hipError_t status_ = (expr); status_ != hipSuccess) return status_; } while (0)

    float* scratch(std::size_t floats) { return static_cast<float*>(alloc(floats * sizeof(float))); }
    // Per-launch buffers: `per_row` floats for each of rows_cap_ rows (transient_total: `floats` in all), carved from the
    // shared arena when the rank gives one, else owned.
    float* transient_total(std::size_t floats) {
        return shared_ != nullptr ? shared_->carve(carve_, floats * sizeof(float)) : scratch(floats);
    }
    float* transient(std::size_t per_row) { return transient_total(std::size_t{rows_cap_} * per_row); }
    float* zero_tail_rows(std::size_t per_row) {
        if (shared_ != nullptr) return shared_->zero_tail_rows(std::size_t{rows_cap_} * per_row * sizeof(float));
        float* p = scratch(std::size_t{rows_cap_} * per_row);
        check(hipMemset(p, 0, std::size_t{rows_cap_} * per_row * sizeof(float)), "zero q");
        return p;
    }
    // A compressor-aligned frontier starts the next carry group from empty.
    // Only completed pooled rows, raw KV and MLA index keys enter the image.
    void snapshot_copy(unsigned source_rows, unsigned rows, std::byte* output, const std::byte* input, hipStream_t stream) {
        std::size_t at = 0;
        const auto copy = [&](void* device, std::size_t size) {
            if (output) check(hipMemcpyAsync(output + at, device, size, hipMemcpyDeviceToHost, stream), "KV capture");
            else check(hipMemcpyAsync(device, input + at, size, hipMemcpyHostToDevice, stream), "KV restore");
        };
        const auto kv_row = (mla_ ? kMlaCacheWidth : 512U) * sizeof(std::uint16_t);
        copy(cache_, rows * kv_row);
        at = source_rows * kv_row;
        if (mla_) copy(idx_keys_, std::size_t{rows} * idx::kDim * sizeof(float));
        else copy(cache_ + std::size_t{pool_base_} * 512U, std::size_t{rows / kRatio} * 512U * sizeof(std::uint16_t));
    }
    void range_copy(unsigned row_begin, unsigned row_end, std::byte* output, const std::byte* input, hipStream_t stream) {
        const unsigned rows = row_end - row_begin;
        if (rows == 0U) return;
        std::size_t at = 0;
        const auto copy = [&](void* device, std::size_t size) {
            if (output) check(hipMemcpyAsync(output + at, device, size, hipMemcpyDeviceToHost, stream), "KV range export");
            else check(hipMemcpyAsync(device, input + at, size, hipMemcpyHostToDevice, stream), "KV range import");
            at += size;
        };
        const auto kv_row = (mla_ ? kMlaCacheWidth : 512U) * sizeof(std::uint16_t);
        copy(reinterpret_cast<std::byte*>(cache_) + std::size_t{row_begin} * kv_row, std::size_t{rows} * kv_row);
        if (mla_) {
            copy(idx_keys_ + std::size_t{row_begin} * idx::kDim, std::size_t{rows} * idx::kDim * sizeof(float));
        } else {
            const std::size_t pool_row_bytes = 512U * sizeof(std::uint16_t);
            copy(reinterpret_cast<std::byte*>(cache_ + std::size_t{pool_base_} * 512U) +
                     std::size_t{row_begin / kRatio} * pool_row_bytes,
                 std::size_t{rows / kRatio} * pool_row_bytes);
        }
    }
    hipError_t store_cache(const float* input, unsigned rows, unsigned first, unsigned width, hipStream_t stream) {
        return attn_core::cache_rows::store_rows({input, width, nullptr, first, rows, {width, 0U}, cache_, nullptr}, stream);
    }
    std::uint16_t* cache(std::size_t elements) { return static_cast<std::uint16_t*>(alloc(elements * sizeof(std::uint16_t))); }
    void* alloc(std::size_t bytes) {
        void* p = nullptr;
        check(hipMalloc(&p, bytes), "attention allocate");
        owned_.push_back(p);
        bytes_ += bytes;
        return p;
    }
    // A BF16 gain as the raw bits the shared norm rows read (checkpoint gains are BF16: exact).
    const std::uint16_t* gain(const std::string& name) {
        const auto values = w_.host_values(name);
        std::vector<std::uint16_t> bits(values.size());
        for (std::size_t i = 0; i < bits.size(); ++i) bits[i] = weight::scalar_float::bf16_encode(values[i]);
        auto* d = static_cast<std::uint16_t*>(w_.allocate(bits.size() * sizeof(std::uint16_t)));
        check(hipMemcpy(d, bits.data(), bits.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice), "upload gain");
        return d;
    }
    // vha-swap: U and V swapped; the checkpoint contract folds I + V U^T into a BF16 heads x heads matrix.
    std::vector<float> fold_vha() {
        const unsigned rank = static_cast<unsigned>(data::attention::vha_rank);
        const auto count = std::size_t{heads_} * rank;
        auto u = w_.host_values(prefix_ + "vha_postmix_U", count), v = w_.host_values(prefix_ + "vha_postmix_V", count);
        std::swap(u, v);
        return attn_core::fold_value_head_mix_reference(heads_, rank, u, v, true);
    }
    void build_rope(double base, const attn::HybridYarn* yarn) {
        constexpr unsigned pairs = 32U;
        std::vector<float> c(std::size_t{max_positions_} * pairs), s(c.size());
        for (unsigned p = 0; p < max_positions_; ++p)
            attn::hybrid_rope_row(p, base, yarn, std::span(c).subspan(std::size_t{p} * pairs, pairs),
                                  std::span(s).subspan(std::size_t{p} * pairs, pairs));
        cos_ = w_.upload_floats(c);
        sin_ = w_.upload_floats(s);
    }
    void build_absorb(const std::string& name) {
        using Fp8 = Weights::Fp8;
        const auto& t = w_.tensor(name);
        const auto rows = static_cast<std::size_t>(t.shape[0]), columns = static_cast<std::size_t>(t.shape[1]);
        if (t.wire_dtype != "F8_E4M3" || rows != std::size_t{heads_} * 448U || columns != 512U)
            throw std::runtime_error("ERNIE AttentionLayer: kv_b_proj layout " + name);
        std::vector<std::uint8_t> codes(rows * columns);
        w_.read_raw(t, codes, name);
        std::vector<float> scales(Fp8::scale_rows(rows) * Fp8::scale_columns(columns));
        const auto& s = w_.tensor(inverse_scale_name(name));
        weight::RawTensor raw{};
        raw.name = inverse_scale_name(name);
        raw.wire_dtype = s.wire_dtype;
        raw.payload = s.payload;
        if (!weight::read_float_slice(raw, scales)) throw std::runtime_error("ERNIE AttentionLayer: scale plane of " + name);
        const std::size_t scale_cols = Fp8::scale_columns(columns);  // 4
        const auto row_bytes = wd::row_bytes(wd::Format::e4m3_b128, 256U);
        std::vector<std::uint8_t> tcodes(512U * 256U), image(512U * row_bytes);
        std::vector<float> tscales(4U * 2U);
        for (unsigned h = 0; h < heads_; ++h) {
            const unsigned first = h * 448U, pad = first % 128U, block = (first - pad) / 128U;
            std::ranges::fill(tcodes, std::uint8_t{0});
            for (unsigned d = 0; d < 512U; ++d)
                for (unsigned i = 0; i < 192U; ++i) tcodes[std::size_t{d} * 256U + pad + i] = codes[std::size_t{first + i} * 512U + d];
            for (unsigned bd = 0; bd < 4U; ++bd)
                for (unsigned cb = 0; cb < 2U; ++cb) tscales[bd * 2U + cb] = scales[std::size_t{block + cb} * scale_cols + bd];
            const Fp8 fp8(tcodes, tscales, 512U, 256U);
            for (unsigned d = 0; d < 512U; ++d) fp8.pack_row_blocks(d, std::span(image.data() + std::size_t{d} * row_bytes, row_bytes));
            absorb_.push_back(w_.upload_matrix(name + "#absorb" + std::to_string(h), wd::Format::e4m3_b128, 256U, 512U, image));
            absorb_pad_.push_back(pad);
        }
        const Matrix& kvb = w_.matrix(name);
        for (unsigned h = 0; h < heads_; ++h) value_.push_back(slice(kvb, h * 448U + 192U, 256U));
    }
    hipError_t snap(const char* name, const float* src, std::size_t count, hipStream_t stream) {
        if (!debug_) return hipSuccess;
        auto& dst = snaps_[name];
        if (dst == nullptr) dst = scratch(std::size_t{rows_cap_} * kHeadsMla * kMlaDim);
        return hipMemcpyAsync(dst, src, count * sizeof(float), hipMemcpyDeviceToDevice, stream);
    }
    static Matrix slice(const Matrix& m, unsigned first_row, unsigned outputs) {
        Matrix r = m;
        r.view.data += std::size_t{first_row} * m.view.row_bytes;
        r.view.outputs = outputs;
        return r;
    }

    template <typename F>
    hipError_t elements(std::size_t n, F f, hipStream_t stream) { return core::row_transforms::elements(n, f, stream); }

    hipError_t rms(const float* in, const std::uint16_t* scale, float* out, unsigned rows, unsigned width, std::size_t in_row,
                   std::size_t out_row, hipStream_t stream, bool plain = false) {
        const ops::norm::Bf16RmsRows args{in, scale, out, rows, width, in_row, out_row};
        if (plain)
            return ops::norm::enqueue_rms_bf16_rows_rounded_numerator<ops::norm::Bf16DeclaredSqrtPlainTraits>(
                args, eps_, ops::norm::RmsRowsReduction::parallel, stream);
        return ops::norm::enqueue_rms_bf16_rows<ops::norm::Bf16DeclaredSqrtTraits>(args, eps_, ops::norm::RmsRowsReduction::parallel, stream);
    }
    hipError_t rope(float* x, unsigned rows, unsigned position, unsigned vectors, unsigned row_stride, unsigned vector_stride,
                    unsigned offset, bool inverse, hipStream_t stream, const std::uint32_t* positions = nullptr) {
        ops::rope::View v;
        v.x = x;
        v.rows = rows;
        v.vectors = vectors;
        v.row_stride = row_stride;
        v.vector_stride = vector_stride;
        v.offset = offset;
        v.pairs = 32U;
        v.cos = cos_;
        v.sin = sin_;
        v.positions = positions != nullptr ? positions : positions_ + position;
        v.inverse = inverse;
        ops::rope::launch<ops::rope::Round::bf16>(v, stream);
        return hipGetLastError();
    }
    template <bool Round = false>
    hipError_t copy(const float* in, float* out, unsigned width, unsigned vectors, unsigned rows, std::size_t in_row,
                    std::size_t in_vector, std::size_t out_row, std::size_t out_vector, hipStream_t stream) {
        return elements(std::size_t{rows} * vectors * width,
                        core::row_transforms::StridedCopyStore<Round>{in, out, width, vectors, in_row, in_vector, out_row, out_vector}, stream);
    }
    hipError_t head_mix(const float* in, float* out, unsigned rows, unsigned width, attn_core::value_head_mix::Rounding rounding,
                        hipStream_t stream) {
        // tile form of the shared folded mix (same chains, same bits as the per-element FoldedHeadMix; heads_ == 64);
        // rounding: the checkpoint stores' BF16 rounds of its input / output columns, folded into its load / store
        return attn_core::value_head_mix::folded<kHeadsMla>(in, folded_, out, rows, width, stream, rounding);
    }
    struct Projection {
        const Matrix* weights;
        const float* input;
        float* output;
    };
    template <bool Round = true, std::size_t Count>
    static hipError_t project(const std::array<Projection, Count>& projections, unsigned rows, hipStream_t stream) {
        static_assert(Count > 0 && Count <= dl::kWideTightGroupMax);
        const auto format = projections.front().weights->format;
        if (rows <= 16U && std::ranges::all_of(projections, [format](const Projection& p) { return p.weights->format == format; })) {
            dl::WideTightGroup group{};
            for (unsigned i = 0; i < Count; ++i) {
                group.w[i] = projections[i].weights->view;
                group.in[i] = projections[i].input;
                group.out[i] = projections[i].output;
            }
            if (format == wd::Format::e4m3_b128)
                return dl::enqueue_wide_tight_rows_group<wd::Format::e4m3_b128, Round>(group, Count, rows, stream);
            if (format == wd::Format::bf16)
                return dl::enqueue_wide_tight_rows_group<wd::Format::bf16, Round>(group, Count, rows, stream);
        }
        for (const auto& p : projections)
            STRIX_ERNIE_ATT(linear<Round>(*p.weights, p.input, p.output, rows, stream));
        return hipSuccess;
    }

    // Each group owns disjoint rows. Group full and tail sweeps only for
    // the same E4M3 row-sweep arithmetic as linear<true>.
    template <unsigned Groups>
    hipError_t project_output_groups(unsigned rows, unsigned inputs, unsigned outputs, hipStream_t stream) {
        const dl::TightGroupSweep plan{Groups, rows, inputs, outputs};
        if (hca_group_sweep_ && o_group_->format == wd::Format::e4m3_b128 &&
            !core::decoded_f16::use_decoded_tile(o_group_->tile, rows) &&
            plan.eligible(dl::kLongDecode<wd::Format::e4m3_b128>, reinterpret_cast<std::uintptr_t>(hg_),
                          reinterpret_cast<std::uintptr_t>(og_)))
            return dl::enqueue_tight_group_sweep<wd::Format::e4m3_b128, true>(o_group_->view, hg_, og_, plan, stream);

        std::array<Matrix, Groups> groups;
        std::array<Projection, Groups> projections;
        for (unsigned g = 0; g < Groups; ++g) {
            groups[g] = slice(*o_group_, g * outputs, outputs);
            projections[g] = {&groups[g], hg_ + plan.offset(g, 0U) * inputs, og_ + plan.offset(g, 0U) * outputs};
        }
        return project(projections, rows, stream);
    }

    static hipError_t project_heads(const std::vector<Matrix>& weights, const float* input, float* output,
                                    unsigned in_width, unsigned out_width, unsigned rows, const unsigned* padding,
                                    hipStream_t stream) {
        constexpr unsigned batch = dl::kWideTightGroupMax;
        static_assert(kHeadsMla % batch == 0U);
        for (unsigned first = 0; first < kHeadsMla; first += batch) {
            std::array<Projection, batch> projections;
            for (unsigned i = 0; i < batch; ++i) {
                const unsigned h = first + i;
                projections[i] = {&weights[h], input + std::size_t{h} * rows * in_width - (padding ? padding[h] : 0U),
                                  output + std::size_t{h} * rows * out_width};
            }
            STRIX_ERNIE_ATT(project<false>(projections, rows, stream));
        }
        return hipSuccess;
    }

    hipError_t qkv_post(unsigned rows, unsigned pos, const attn_core::decode_qkv_post::Plane& query,
                        const attn_core::decode_qkv_post::Plane& kv, const char* kv_label, hipStream_t stream) {
        namespace post = attn_core::decode_qkv_post;
        using QueryNorm = ops::norm::Bf16DeclaredSqrtPlainTraits;
        using KvNorm = ops::norm::Bf16DeclaredSqrtTraits;
        const post::Args args{query, kv, 32U, cos_, sin_, positions_ + pos, eps_,
                              cache_ + attn::cache_rows::row_offset({kv.width, 0U}, pos)};
        const bool fuse = !debug_ && exec::hip_decode::fuse_small_ops(exec::hip_decode::small_ops_enabled(), rows);
        const unsigned query_stride = query.heads * query.width;
        return post::submit(args, fuse, hipSuccess,
            [&] { return post::enqueue<QueryNorm, KvNorm>(args, stream); }, [&](post::Leaf leaf) -> hipError_t {
                switch (leaf) {
                case post::Leaf::query_norm:
                    return rms(query.data, query.gain, query.data, rows * query.heads, query.norm_width,
                               query.width, query.width, stream, true);
                case post::Leaf::query_rope:
                    return rope(query.data, rows, pos, query.heads, query_stride, query.width, query.rotary_offset,
                                false, stream);
                case post::Leaf::query_round:
                    return elements(std::size_t{rows} * query_stride, core::row_transforms::Bf16Round{query.data}, stream);
                case post::Leaf::kv_norm:
                    STRIX_ERNIE_ATT(snap(kv_label, kv.data, std::size_t{rows} * kv.width, stream));
                    return rms(kv.data, kv.gain, kv.data, rows, kv.norm_width, kv.width, kv.width, stream);
                case post::Leaf::kv_rope:
                    return rope(kv.data, rows, pos, 1U, kv.width, 0U, kv.rotary_offset, false, stream);
                case post::Leaf::kv_cache:
                    return store_cache(kv.data, rows, pos, kv.width, stream);
                }
                return hipErrorInvalidValue;
            });
    }

    // The compressor of rows [pos, pos + n): projections, the pool of every group that closes in them, the carry ring.
    hipError_t compress(const float* x, unsigned n, unsigned pos, hipStream_t stream) {
        namespace cp = attn_core::compressor_pool;
        STRIX_ERNIE_ATT(project(std::array{Projection{comp_v_, x, cv_}, Projection{comp_g_, x, cg_}}, n, stream));
        const unsigned first = pos / kRatio, closed = (pos + n) / kRatio - first;
        const cp::PoolArgs a{cv_, cg_, comp_ape_, ring_v_, ring_g_, pooled_, pos, n, first, 512U};
        if (closed != 0U) {
            STRIX_ERNIE_ATT(cp::pool<kRatio>(a, stream));
            STRIX_ERNIE_ATT(rms(pooled_, comp_norm_, pooled_, closed, 512U, 512U, 512U, stream));
            STRIX_ERNIE_ATT(rope(pooled_, closed, 0U, 1U, 512U, 0U, 448U, false, stream, pool_positions_ + first));
            STRIX_ERNIE_ATT(store_cache(pooled_, closed, pool_base_ + first, 512U, stream));
        }
        return cp::carry_store<kRatio>(a, stream);
    }
    // hca() as this rank's share (set_tp): q_down / kv / compressor replicated (every rank keeps the whole cache); per-head
    // query, attend of this rank's 32 heads -> join -> value-head mix + inverse rope of all heads (replicated) -> this
    // rank's 4 o groups and their gate -> join -> this rank's o_proj outputs -> join. Every value has the bits of hca():
    // per-head and per-output rows are independent of the other heads / rows; the mix reads the joined heads.
    hipError_t hca_tp(const float* x, unsigned n, unsigned pos, float* out, hipStream_t stream) {
        constexpr unsigned kWidth = 512U, kQ = 64U * 512U, kHalfHeads = 32U, kQh = kHalfHeads * kWidth, kGroupsH = 4U,
                           kGroupIn = 4096U, kGroupOut = 1024U, kOutH = 2048U;
        namespace dd = attn_core::dense_decode;
        auto& join = *tp_;
        const unsigned r = join.rank();
        if (q_up_->view.outputs != kQh || gate_proj_->view.outputs != kGroupsH * kGroupOut ||
            o_group_->view.outputs != kGroupsH * kGroupOut || o_proj_->view.outputs != kOutH || fast_attend_)
            return hipErrorInvalidValue;
        STRIX_ERNIE_ATT(project(std::array{Projection{q_down_, x, qlora_}, Projection{kv_, x, kv_buf_}}, n, stream));
        STRIX_ERNIE_ATT(rms(qlora_, q_norm_, qlora_, n, kQRank, kQRank, kQRank, stream));
        STRIX_ERNIE_ATT(project(std::array{Projection{q_up_, qlora_, q_}, Projection{gate_proj_, qlora_, gate_}}, n, stream));
        STRIX_ERNIE_ATT(rms(q_, nullptr, q_, n * kHalfHeads, kWidth, kWidth, kWidth, stream, true));
        STRIX_ERNIE_ATT(rope(q_, n, pos, kHalfHeads, kQh, kWidth, 448U, false, stream));
        STRIX_ERNIE_ATT(elements(std::size_t{n} * kQh, core::row_transforms::Bf16Round{q_}, stream));
        STRIX_ERNIE_ATT(rms(kv_buf_, kv_norm_, kv_buf_, n, kWidth, kWidth, kWidth, stream));
        STRIX_ERNIE_ATT(rope(kv_buf_, n, pos, 1U, kWidth, 0U, 448U, false, stream));
        STRIX_ERNIE_ATT(store_cache(kv_buf_, n, pos, kWidth, stream));
        if (keep_compressor_) STRIX_ERNIE_ATT(compress(x, n, pos, stream));
        step_next(clock_, Step::hca_attend, stream);
        float* heads = join.begin(std::size_t{n} * kQh);
        const dd::Params p{n, kHalfHeads, 1U, kWidth, 0U, pos, eps_, 1.0F / std::sqrt(static_cast<float>(kWidth)), 0.0, false};
        const attn_core::window_pool::Keys keys{kWindow, ratio_, pool_base_};
        dd::attend_sink_keys<kWidth, dd::DeclaredExpMath>(p, q_, q_, cache_, cache_, heads, sinks_ + std::size_t{r} * kHalfHeads,
                                                          keys, stream);
        STRIX_ERNIE_ATT(hipGetLastError());
        // Folded value-head mix begins with this very BF16 store. Move it before the wire pack in wide prefill.
        if (join.uses_bf16())
            STRIX_ERNIE_ATT(elements(std::size_t{n} * kQh, core::row_transforms::Bf16Round{heads}, stream));
        join.expect_next(std::size_t{n} * kGroupsH * kGroupOut);
        join.join_into(n, kQh, ctx_, stream);  // ctx_ [n][64][512]
        step_next(clock_, Step::hca_out, stream);
        if (join.uses_bf16()) {
            STRIX_ERNIE_ATT((attn_core::value_head_mix::folded_slice<64U, kHalfHeads>(
                ctx_, folded_, mix_, n, kWidth, r * kHalfHeads, stream, {false, 448U})));
            STRIX_ERNIE_ATT(rope(mix_, n, pos, kHalfHeads, kQh, kWidth, 448U, true, stream));
            STRIX_ERNIE_ATT(copy(mix_, hg_, kGroupIn, kGroupsH, n, kQh, kGroupIn, kGroupIn,
                                 std::size_t{n} * kGroupIn, stream));
        } else {
            STRIX_ERNIE_ATT(head_mix(ctx_, mix_, n, kWidth, {true, 448U}, stream));
            STRIX_ERNIE_ATT(rope(mix_, n, pos, 64U, kQ, kWidth, 448U, true, stream));
            STRIX_ERNIE_ATT(copy(mix_ + std::size_t{r} * kGroupsH * kGroupIn, hg_, kGroupIn, kGroupsH, n, kQ,
                                 kGroupIn, kGroupIn, std::size_t{n} * kGroupIn, stream));
        }
        STRIX_ERNIE_ATT(project_output_groups<kGroupsH>(n, kGroupIn, kGroupOut, stream));
        float* grouped = ctx_;  // [n][4096] this rank's groups, ctx_ is free again
        STRIX_ERNIE_ATT(copy(og_, grouped, kGroupOut, kGroupsH, n, kGroupOut, std::size_t{n} * kGroupOut, kGroupsH * kGroupOut,
                             kGroupOut, stream));
        float* gated = join.begin(std::size_t{n} * kGroupsH * kGroupOut);
        STRIX_ERNIE_ATT(elements(std::size_t{n} * kGroupsH * kGroupOut,
                                 core::row_transforms::Bf16RoundedSigmoidProduct<core::row_transforms::DeclaredSigmoidExp>{grouped, gate_, gated}, stream));
        join.expect_next(std::size_t{n} * kOutH);
        join.join_into(n, std::size_t{kGroupsH} * kGroupOut, ctx_, stream);  // [n][8192]
        STRIX_ERNIE_ATT(linear<true>(*o_proj_, ctx_, join.begin(std::size_t{n} * kOutH), n, stream));
        join.join_into(n, kOutH, out, stream);
        return hipSuccess;
    }

    // block: the drafter's bidirectional blocks, one per segment (block_lanes); otherwise the target rows [pos, pos + n).
    hipError_t hca(const float* x, unsigned n, unsigned pos, float* out, hipStream_t stream, bool block = false,
                   std::span<const BlockSegment> segments = {}) {
        if (tp_ && !block) return hca_tp(x, n, pos, out, stream);
        constexpr unsigned kWidth = 512U, kQ = 64U * 512U, kGroups = 8U, kGroupIn = 4096U, kGroupOut = 1024U;
        namespace dd = attn_core::dense_decode;
        STRIX_ERNIE_ATT(project(std::array{Projection{q_down_, x, qlora_}, Projection{kv_, x, kv_buf_}}, n, stream));
        STRIX_ERNIE_ATT(snap("linear_q_down_proj.weight", qlora_, std::size_t{n} * kQRank, stream));
        STRIX_ERNIE_ATT(rms(qlora_, q_norm_, qlora_, n, kQRank, kQRank, kQRank, stream));
        STRIX_ERNIE_ATT(snap("in:q_up", qlora_, std::size_t{n} * kQRank, stream));
        STRIX_ERNIE_ATT(project(std::array{Projection{q_up_, qlora_, q_}, Projection{gate_proj_, qlora_, gate_}}, n, stream));
        STRIX_ERNIE_ATT(snap("linear_q_up_proj.weight", q_, std::size_t{n} * kQ, stream));
        if (!block) {
            STRIX_ERNIE_ATT(qkv_post(n, pos, {q_, 64U, kWidth, kWidth, nullptr, 448U, true},
                                    {kv_buf_, 1U, kWidth, kWidth, kv_norm_, 448U, false},
                                    "linear_kv_proj.weight", stream));
        } else {
            for (unsigned row0 = 0; const auto& segment : segments) {  // each block's rope and cache rows in its own slot
                select_slot(segment.slot);
                STRIX_ERNIE_ATT(qkv_post(segment.rows, segment.position,
                                        {q_ + std::size_t{row0} * kQ, 64U, kWidth, kWidth, nullptr, 448U, true},
                                        {kv_buf_ + std::size_t{row0} * kWidth, 1U, kWidth, kWidth, kv_norm_, 448U, false},
                                        "linear_kv_proj.weight", stream));
                row0 += segment.rows;
            }
        }
        if (keep_compressor_) STRIX_ERNIE_ATT(compress(x, n, pos, stream));
        STRIX_ERNIE_ATT(snap("q_attn", q_, std::size_t{n} * kQ, stream));
        if (!block) step_next(clock_, Step::hca_attend, stream);
        if (!block && flash(n)) {
            namespace sk = attn_core::sparse::keys;
            using Keys = attn_core::window_pool::Keys;
            const Keys keys{kWindow, ratio_, pool_base_};
            const typename sk::Policy<HcaFlash, Keys>::Args a{cache_, keys, pos, q_, sinks_, ctx_};
            sk::attend<HcaFlash, Keys>(a, n, keys.last(pos + n - 1U) + 1U, stream);
        } else if (!block) {
            const dd::Params p{n, 64U, 1U, kWidth, 0U, pos, eps_, 1.0F / std::sqrt(static_cast<float>(kWidth)), 0.0, false};
            const attn_core::window_pool::Keys keys{kWindow, ratio_, pool_base_};
            dd::attend_sink_keys<kWidth, dd::DeclaredExpMath>(p, q_, q_, cache_, cache_, ctx_, sinks_, keys, stream);
        } else {  // bidirectional drafter block: every row attends the key list of the block's last row (pos + n - 1),
                  // i.e. the window rows ending there (inside the first window: rows [0, pos + n), the dense prefix)
            const attn_core::window_pool::Keys keys{kWindow, ratio_, pool_base_};
            for (unsigned row0 = 0; const auto& segment : segments) {
                select_slot(segment.slot);
                const dd::Params p{1U, 64U, 1U, kWidth, 0U, segment.position + segment.rows - 1U, eps_,
                                   1.0F / std::sqrt(static_cast<float>(kWidth)), 0.0, false};
                for (unsigned r = row0; r < row0 + segment.rows; ++r)
                    dd::attend_sink_keys<kWidth, dd::DeclaredExpMath>(p, q_ + std::size_t{r} * kQ, q_ + std::size_t{r} * kQ,
                                                                       cache_, cache_, ctx_ + std::size_t{r} * kQ, sinks_,
                                                                       keys, stream);
                row0 += segment.rows;
            }
        }
        STRIX_ERNIE_ATT(hipGetLastError());
        STRIX_ERNIE_ATT(snap("ctx", ctx_, std::size_t{n} * kQ, stream));
        if (!block) step_next(clock_, Step::hca_out, stream);
        // checkpoint stores: BF16(ctx) -> mix -> inverse rope -> BF16(mix). The mix reads BF16(ctx) and stores BF16 for the
        // columns the rope leaves alone ([0, 448) of each head); the rope rounds the 64 it rotates: the same bits, two
        // elementwise passes over [rows][32768] fewer.
        STRIX_ERNIE_ATT(head_mix(ctx_, mix_, n, kWidth, {true, 448U}, stream));
        if (!block) {
            STRIX_ERNIE_ATT(rope(mix_, n, pos, 64U, kQ, kWidth, 448U, true, stream));
        } else {
            for (unsigned row0 = 0; const auto& segment : segments) {  // the inverse rope at each block's own positions
                STRIX_ERNIE_ATT(rope(mix_ + std::size_t{row0} * kQ, segment.rows, segment.position, 64U, kQ, kWidth, 448U,
                                     true, stream));
                row0 += segment.rows;
            }
        }
        STRIX_ERNIE_ATT(snap("in:o_group", mix_, std::size_t{n} * kQ, stream));
        // grouped O: 8 groups of 8 heads (4096 columns each) -> 1024 each
        STRIX_ERNIE_ATT(copy(mix_, hg_, kGroupIn, kGroups, n, kQ, kGroupIn, kGroupIn, std::size_t{n} * kGroupIn, stream));
        STRIX_ERNIE_ATT(project_output_groups<kGroups>(n, kGroupIn, kGroupOut, stream));
        float* grouped = ctx_;  // [n][8192], ctx_ is free again
        STRIX_ERNIE_ATT(copy(og_, grouped, kGroupOut, kGroups, n, kGroupOut, std::size_t{n} * kGroupOut, kGroups * kGroupOut,
                             kGroupOut, stream));
        STRIX_ERNIE_ATT(snap("linear_o_group_proj", grouped, std::size_t{n} * kGroups * kGroupOut, stream));
        STRIX_ERNIE_ATT(snap("gate_proj.weight", gate_, std::size_t{n} * kGroups * kGroupOut, stream));
        STRIX_ERNIE_ATT(elements(std::size_t{n} * kGroups * kGroupOut,
                                 core::row_transforms::Bf16RoundedSigmoidProduct<core::row_transforms::DeclaredSigmoidExp>{grouped, gate_, grouped}, stream));
        STRIX_ERNIE_ATT(snap("in:o_proj", grouped, std::size_t{n} * kGroups * kGroupOut, stream));
        return linear<true>(*o_proj_, grouped, out, n, stream);
    }

    void init_index(const std::string& p) {
        namespace i = idx;
        const std::string ix = p + "core_attention.indexer.";
        idx_wk_ = &w_.matrix(ix + "wk.weight");
        idx_wq_ = &w_.matrix(ix + "wq_b.weight");
        idx_wp_ = &w_.matrix(ix + "weights_proj.weight");
        idx_gain_ = w_.vector(ix + "k_norm.weight", i::kDim);
        idx_bias_ = w_.vector(ix + "k_norm.bias", i::kDim);
        idx_gate_bias_ = w_.vector(ix + "flashindexer_bias", i::kHeads);
        const auto gate = w_.host_values(ix + "linear_gate.weight", std::size_t{i::kHeads} * i::kHidden);
        std::vector<float> gate_t(gate.size());  // [head][input] -> [input][head]: the sequential chain reads coalesced
        for (unsigned h = 0; h < i::kHeads; ++h)
            for (unsigned k = 0; k < i::kHidden; ++k) gate_t[std::size_t{k} * i::kHeads + h] = gate[std::size_t{h} * i::kHidden + k];
        idx_gate_t_ = w_.upload_floats(gate_t);
        idx_keys_ = scratch(std::size_t{max_positions_} * i::kDim);
        idx_raw_k_ = transient(i::kDim);
        idx_raw_q_ = transient(i::kHeads * i::kDim);
        idx_q_ = transient(i::kHeads * i::kDim);
        idx_wraw_ = transient(i::kHeads);
        idx_w_ = transient(i::kHeads);
        idx_scores_ = transient(max_positions_);
        idx_hist_ = reinterpret_cast<std::uint32_t*>(transient(256U));
        idx_ids_ = reinterpret_cast<std::uint32_t*>(transient(i::kListMax));
        idx_counts_ = reinterpret_cast<std::uint32_t*>(transient(1U));
    }

    // Index keys of the rows (always: later rows select among them), and, once a row can see more than the dense list,
    // the queries, the head weights, the scan and the selected lists of the rows.
    hipError_t index_rows(const float* x, unsigned n, unsigned pos, exec::Phase phase, hipStream_t stream) {
        namespace i = idx;
        STRIX_ERNIE_ATT(linear<true>(*idx_wk_, x, idx_raw_k_, n, stream));
        i::key_kernel<i::Shape><<<n, 32, 0, stream>>>(idx_raw_k_, idx_gain_, idx_bias_, eps_, cos_, sin_, pos, idx_keys_);
        STRIX_ERNIE_ATT(hipGetLastError());
        const auto heads = i::scoring_heads(pos, phase);  // rows() splits at kDenseRows
        if (!heads) return hipSuccess;
        const bool prefill = heads == i::kPrefillHeads;
        STRIX_ERNIE_ATT(linear<true>(*idx_wq_, qlora_, idx_raw_q_, n, stream));
        i::query_kernel<i::Shape><<<dim3(n, i::kHeads), 32, 0, stream>>>(idx_raw_q_, cos_, sin_, pos, idx_q_);
        STRIX_ERNIE_ATT(hipGetLastError());
        STRIX_ERNIE_ATT(linear<true>(*idx_wp_, x, idx_wraw_, n, stream));
        const float scale = 1.0F / std::sqrt(static_cast<float>(i::kDim * i::kHeads));
        i::weights_kernel<i::Shape><<<n, i::kHeads, 0, stream>>>(x, idx_wraw_, idx_gate_t_, idx_gate_bias_, scale, prefill, idx_w_);
        STRIX_ERNIE_ATT(hipGetLastError());
        // index_bf16 (FAST / TURBO, strix/profiles/ernie.hpp; EXACT never sets it): BF16 tensor scores on the prefill
        // launches that take the flash attend. Decode rows and every exact launch keep the FP32 scan.
        return i::select_rows(idx_keys_, idx_q_, idx_w_, pos, n, max_positions_, idx_scores_, idx_hist_, idx_ids_, idx_counts_,
                              stream, index_bf16_ && prefill && flash(n));
    }

    hipError_t mla(const float* x, unsigned n, unsigned pos, exec::Phase phase, float* out, hipStream_t stream) {
        constexpr unsigned kQk = 256U, kQAll = 64U * 256U, kLatent = 512U, kRotary = 64U, kComb = kMlaCacheWidth;
        namespace dd = attn_core::dense_decode;
        STRIX_ERNIE_ATT(project(std::array{Projection{q_down_, x, qlora_}, Projection{kv_, x, kv_buf_}}, n, stream));
        STRIX_ERNIE_ATT(snap("q_a_proj.weight", qlora_, std::size_t{n} * kQRank, stream));
        STRIX_ERNIE_ATT(rms(qlora_, q_norm_, qlora_, n, kQRank, kQRank, kQRank, stream));
        STRIX_ERNIE_ATT(snap("in:q_up", qlora_, std::size_t{n} * kQRank, stream));
        STRIX_ERNIE_ATT(project(std::array{Projection{q_up_, qlora_, q_}, Projection{gate_proj_, qlora_, gate_}}, n, stream));
        STRIX_ERNIE_ATT(snap("q_b_proj.weight", q_, std::size_t{n} * kQAll, stream));
        STRIX_ERNIE_ATT(qkv_post(n, pos, {q_, 64U, kQk, 0U, nullptr, 192U, false},
                                {kv_buf_, 1U, kComb, kLatent, kv_norm_, kLatent, false},
                                "kv_a_proj_with_mqa.weight", stream));
        step_next(clock_, Step::mla_index, stream);
        STRIX_ERNIE_ATT(index_rows(x, n, pos, phase, stream));
        step_next(clock_, Step::mla_qkv, stream);
        // absorbed query: head-major gather, one sweep per head on the shifted input window, then the shared layout
        STRIX_ERNIE_ATT(copy(q_, qt_, kQk, 64U, n, kQAll, kQk, kQk, std::size_t{n} * kQk, stream));
        STRIX_ERNIE_ATT(project_heads(absorb_, qt_, ql_, kQk, kLatent, n, absorb_pad_.data(), stream));
        STRIX_ERNIE_ATT(copy(ql_, qk_, kLatent, 64U, n, kLatent, std::size_t{n} * kLatent, std::size_t{kHeadsMla} * kMlaDim,
                             kMlaDim, stream));
        STRIX_ERNIE_ATT(copy(q_ + 192U, qk_ + kLatent, kRotary, 64U, n, kQAll, kQk, std::size_t{kHeadsMla} * kMlaDim, kMlaDim,
                             stream));
        STRIX_ERNIE_ATT(snap("q_attn", qk_, std::size_t{n} * kHeadsMla * kMlaDim, stream));
        step_next(clock_, Step::mla_attend, stream);
        const dd::Params p{n, 64U, 1U, kMlaDim, 0U, pos, eps_, 1.0F / std::sqrt(static_cast<float>(kQk)), 0.0, false};
        const bool fast = flash(n);  // FAST: ctx_ [row][head][512]; exact: [row][head][768] (latent output at +0)
        const unsigned ctx_dim = fast ? kLatent : kMlaDim;
        if (fast) {
            namespace sk = attn_core::sparse::keys;
            if (pos + n > idx::kDenseRows) {
                using Keys = dd::RowListKeys<idx::IdList>;
                const typename sk::Policy<MlaFlash, Keys>::Args a{cache_, Keys{idx::IdList{idx_ids_, idx_counts_}, pos}, pos, qk_,
                                                                  sinks_, ctx_};
                sk::attend<MlaFlash, Keys>(a, n, idx::kListMax, stream);
            } else {
                const typename sk::Policy<MlaFlash, dd::LinearKeys>::Args a{cache_, dd::LinearKeys{}, pos, qk_, sinks_, ctx_};
                sk::attend<MlaFlash, dd::LinearKeys>(a, n, pos + n, stream);
            }
        } else if (pos + n > idx::kDenseRows) {
            using Keys = dd::RowListKeys<idx::IdList>;
            dd::attend_sink_keys<kMlaDim, dd::DeclaredExpMath, Keys, kMlaCacheWidth>(
                p, qk_, qk_, cache_, cache_, ctx_, sinks_, Keys{idx::IdList{idx_ids_, idx_counts_}, pos}, stream,
                idx::kListMax);  // a row walks at most its list (the row-share table band)
        } else {
            dd::attend_sink<kMlaDim, dd::DeclaredExpMath, kMlaCacheWidth>(p, qk_, qk_, cache_, cache_, ctx_, sinks_, stream);
        }
        STRIX_ERNIE_ATT(hipGetLastError());
        STRIX_ERNIE_ATT(snap("ctx", ctx_, std::size_t{n} * kHeadsMla * kMlaDim, stream));
        step_next(clock_, Step::mla_out, stream);
        // value up-projection per head on the latent output, then the [row][head][256] layout
        STRIX_ERNIE_ATT(copy(ctx_, ol_, kLatent, 64U, n, std::size_t{kHeadsMla} * ctx_dim, ctx_dim, kLatent,
                             std::size_t{n} * kLatent, stream));
        STRIX_ERNIE_ATT(project_heads(value_, ol_, oh_, kLatent, kQk, n, nullptr, stream));
        STRIX_ERNIE_ATT(copy<true>(oh_, q_, kQk, 64U, n, kQk, std::size_t{n} * kQk, kQAll, kQk, stream));
        STRIX_ERNIE_ATT(head_mix(q_, mix_, n, kQk, {false, kQk}, stream));  // tile form of FoldedHeadMixStore<true>
        STRIX_ERNIE_ATT(snap("pre_gate_heads", mix_, std::size_t{n} * kQAll, stream));
        STRIX_ERNIE_ATT(snap("gate_proj.weight", gate_, std::size_t{n} * kQAll, stream));
        STRIX_ERNIE_ATT(elements(std::size_t{n} * kQAll,
                                 core::row_transforms::Bf16RoundedSigmoidProduct<core::row_transforms::DeclaredSigmoidExp>{mix_, gate_, mix_}, stream));
        STRIX_ERNIE_ATT(snap("in:o_proj", mix_, std::size_t{n} * kQAll, stream));
        return linear<true>(*o_proj_, mix_, out, n, stream);
    }

#undef STRIX_ERNIE_ATT

    Weights& w_;
    unsigned layer_;
    bool mla_;
    xport::tp_rows_join::RowsJoin* tp_ = nullptr;  // set_tp: two-rank share of an HCA layer
    unsigned max_positions_ = 0, limit_ = 0, heads_ = 64, position_ = 0;
    float eps_ = 1e-6F;
    std::string prefix_;
    bool debug_ = false;
    std::map<std::string, float*> snaps_;
    std::vector<void*> owned_;
    std::size_t bytes_ = 0;
    StepClock* clock_ = nullptr;
    const AttentionScratch* shared_ = nullptr;
    unsigned rows_cap_ = kMaxRows;
    std::size_t carve_ = 0;  // bump offset into shared_ (this layer's carve)
    bool fast_attend_ = false;  // FAST profile: the flash attend of >= kFlashRows rows (see flash())
    bool index_bf16_ = false;   // FAST profile: BF16 tensor index scores on flash prefill launches (Weights::index_bf16)
    bool hca_group_sweep_ = false;
    unsigned ratio_ = kRatio;   // pooled history: rows per compressed row; window_only: kNoPool
    const Matrix *q_down_ = nullptr, *q_up_ = nullptr, *kv_ = nullptr, *gate_proj_ = nullptr, *o_proj_ = nullptr,
                 *o_group_ = nullptr;
    const std::uint16_t *q_norm_ = nullptr, *kv_norm_ = nullptr;
    const float *folded_ = nullptr, *sinks_ = nullptr, *cos_ = nullptr, *sin_ = nullptr;
    std::uint32_t* positions_ = nullptr;
    float *qlora_ = nullptr, *gate_ = nullptr, *mix_ = nullptr, *q_ = nullptr, *kv_buf_ = nullptr, *ctx_ = nullptr,
          *hg_ = nullptr, *og_ = nullptr, *qt_ = nullptr, *ql_ = nullptr, *qk_ = nullptr, *ol_ = nullptr, *oh_ = nullptr;
    struct HistorySlot {
        std::uint16_t* cache;
        float *ring_v, *ring_g, *index_keys;
        unsigned position;
    };
    std::vector<HistorySlot> histories_;
    unsigned active_slot_ = 0U;
    std::uint16_t* cache_ = nullptr;
    // HCA compressor: weights, the carry ring (rows of the last 128 positions, slot = position % 128), the pooled rows.
    bool keep_compressor_ = false;
    unsigned pool_rows_ = 0, pool_base_ = 0;
    const Matrix *comp_v_ = nullptr, *comp_g_ = nullptr;
    const float* comp_ape_ = nullptr;
    const std::uint16_t* comp_norm_ = nullptr;
    float *cv_ = nullptr, *cg_ = nullptr, *ring_v_ = nullptr, *ring_g_ = nullptr, *pooled_ = nullptr;
    std::uint32_t* pool_positions_ = nullptr;
    std::vector<Matrix> absorb_, value_;
    std::vector<unsigned> absorb_pad_;
    // MLA indexer (index_device.hpp)
    const Matrix *idx_wk_ = nullptr, *idx_wq_ = nullptr, *idx_wp_ = nullptr;
    const float *idx_gain_ = nullptr, *idx_bias_ = nullptr, *idx_gate_bias_ = nullptr, *idx_gate_t_ = nullptr;
    float *idx_keys_ = nullptr, *idx_raw_k_ = nullptr, *idx_raw_q_ = nullptr, *idx_q_ = nullptr, *idx_wraw_ = nullptr,
          *idx_w_ = nullptr, *idx_scores_ = nullptr;
    std::uint32_t *idx_hist_ = nullptr, *idx_ids_ = nullptr, *idx_counts_ = nullptr;
};

} // namespace strix::ernie::device
