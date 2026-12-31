#pragma once
// ERNIE 5.5 Flash Preview device rank (HIP): the rank's layers over the shared operator bindings (src/ernie/hip/*) and
// the Device of the pair session protocol (include/strix/ernie/pair_session.hpp). The native rank
// (apps/ernie_rank_main.hip) and the strix-serve service (src/ernie/serve/hip_session.hip) both run this class.
//   rank 0: embedding (BF16 rows on four streams) + layers [0, 22) -> stream rows on the host (the seam)
//   rank 1: seam rows -> layers [22, 43) -> head (mHC closure, final RMS, BF16 lm_head) -> logits of the last row
// Each layer = attention site (ResidualSite collapse -> AttentionLayer -> expand) then FFN site (-> FfnLayer). A step is
// layer-major over all its rows (up to kMaxRows, one prompt window): the attention site runs in pieces of kAttentionRows rows
// from the step start (one shared AttentionScratch for every layer; each row's arithmetic does not depend on the piece:
// projections, norms and the attend are per row, the compressor pools any closing group, an MLA launch splits at the
// dense-list bound), the FFN site over every row of the step at once.
// Step graphs: every decode / verify step's layers (the pure-GPU region between the embed upload or seam upload and the
// seam download or head, so no host or socket call is captured) run through the rank's StepGraphCache
// (step_graph_cache.hpp): captured, updated in place under their launch-topology key, launched once.
#include "core/head_readback.hpp"
#include "ernie/hip/attention_device.hpp"
#include "ernie/hip/block_device.hpp"
#include "ernie/hip/device_weights.hpp"
#include "ernie/hip/ffn_device.hpp"
#include "ernie/hip/step_graph_cache.hpp"
#include "ernie/hip/step_graph_hip.hpp"
#include "strix/env_flags.hpp"
#include "strix/ernie/serve_slots.hpp"
#include "strix/pair/window_ring.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/profiles/ernie.hpp"
#include "xport/hip_pipe_staging.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <utility>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace strix::ernie::device {

static_assert(kFlat == pair::kFlatFloats);
static_assert(idx::kDenseRows == pair::kDenseIndexRows);
static_assert(AttentionLayer::kMaxRows == pair::kAttentionPiece, "prompt windows are multiples of the attention piece");
using pair::kLayers, pair::kCut, pair::kMaxRows;
// Rows per attention launch: fills the grids of the attention projections (a 128-row launch of a 1024-wide projection is 8
// work-groups) and stays inside the AttentionScratch arena (~1 MB per row + the selection scores).
inline constexpr unsigned kAttentionRows = 2048U;
namespace layers = ::strix::pair::layers;

template <class T> T* device_alloc(std::size_t n) {
    void* p = nullptr;
    check(hipMalloc(&p, n * sizeof(T)), "scratch");
    return static_cast<T*>(p);
}

class RankForward {
public:
    // positions: the request context (--ctx); the attention caches, rope tables and selection buffers are sized by it.
    // rows_cap: rows of one layers() call (the pair prompt window by default). ffn_tp / attn_tp: the two-rank
    // tensor-parallel share of every layer (FfnTp, AttentionLayer::set_tp; nullptr = one rank, the unchanged path).
    // prefill_iu4: the layers of the opt-in W4A4 routed prefill (one-rank layers only).
    RankForward(Weights& w, unsigned first, unsigned last, unsigned positions, unsigned slots = 1U, unsigned rows_cap = kMaxRows,
                const FfnTp* ffn_tp = nullptr, xport::tp_rows_join::RowsJoin* attn_tp = nullptr,
                PrefillIu4 prefill_iu4 = {}, bool hca_group_sweep = false)
        : first_(first), last_(last), rows_cap_(rows_cap), site_scratch_(w, rows_cap),
          ffn_scratch_(ffn_chunk_rows(rows_cap, ffn_tp != nullptr, w.grouped_experts(), prefill_iu4.any())),
          attn_scratch_(std::min(kAttentionRows, (rows_cap + 127U) / 128U * 128U), positions) {  // scratch rows: whole 128-row pieces
        for (unsigned l = first; l < last; ++l) {
            const auto p = "model.layers." + std::to_string(l) + ".";
            sites_.push_back(std::make_unique<ResidualSite>(w, p + "self_attention_hyper_connection.",
                                                                 p + "input_layernorm.weight", site_scratch_));
            sites_.push_back(std::make_unique<ResidualSite>(w, p + "mlp_hyper_connection.",
                                                                 p + "post_attention_layernorm.weight", site_scratch_));
            ffn_.push_back(std::make_unique<FfnLayer>(w, l, ffn_scratch_, 1.0F, ffn_tp,
                                                      FfnLayer::Iu4{prefill_iu4.gate_up_on(l), prefill_iu4.down_on(l)}));
        }
        for (unsigned l = first; l < last; ++l) attention_.push_back(std::make_unique<AttentionLayer>(w, l, positions, std::string{}, 0.0, &attn_scratch_,
            AttentionLayer::History::pooled, slots, hca_group_sweep));
        for (auto& a : attention_) a->set_tp(attn_tp);
        streams_ = device_alloc<float>(std::size_t{rows_cap} * kFlat);
        next_ = device_alloc<float>(std::size_t{rows_cap} * kFlat);
        x_ = device_alloc<float>(std::size_t{rows_cap} * kHidden);
        branch_ = device_alloc<float>(std::size_t{rows_cap} * kHidden);
    }
    ~RankForward() {
        for (void* p : {static_cast<void*>(streams_), static_cast<void*>(next_), static_cast<void*>(x_),
                        static_cast<void*>(branch_)})
            (void)hipFree(p);
    }
    void rewind(unsigned to) {  // speculative verify: drop the rows at and after `to` in every attention cache
        for (auto& a : attention_) a->rewind(to);
    }
    void reset() {  // a new chat: fresh attention caches from position 0
        for (auto& a : attention_) a->reset();
    }
    void select_slot(unsigned slot) {
        for (auto& attention : attention_) attention->select_slot(slot);
    }
    std::size_t image_bytes(unsigned rows) const {
        std::size_t bytes = 0;
        for (const auto& layer : attention_) bytes += layer->snapshot_bytes(rows);
        return bytes;
    }
    std::vector<std::byte> capture_image(unsigned lane, unsigned rows, hipStream_t stream) {
        select_slot(lane);
        std::vector<std::byte> image(image_bytes(rows));
        std::size_t offset = 0;
        for (const auto& layer : attention_) {
            const auto size = layer->snapshot_bytes(rows);
            layer->capture_prefix(rows, std::span(image).subspan(offset, size), stream);
            offset += size;
        }
        check(hipStreamSynchronize(stream), "KV capture sync");
        return image;
    }
    void restore_image(unsigned lane, unsigned source_rows, unsigned rows,
                       std::span<const std::byte> image, hipStream_t stream) {
        if (rows > source_rows || image.size() != image_bytes(source_rows))
            throw std::invalid_argument("ERNIE KV rank image extent");
        select_slot(lane);
        std::size_t offset = 0;
        for (const auto& layer : attention_) {
            layer->restore_prefix(source_rows, rows, image.subspan(offset, layer->snapshot_bytes(source_rows)), stream);
            offset += layer->snapshot_bytes(source_rows);
        }
        check(hipStreamSynchronize(stream), "KV restore sync");
    }
    [[nodiscard]] unsigned layer_count() const { return last_ - first_; }
    [[nodiscard]] std::size_t layer_range_bytes(unsigned i, unsigned row_begin, unsigned row_end) const {
        return attention_.at(i)->range_bytes(row_begin, row_end);
    }
    void export_layer_rows(unsigned i, unsigned row_begin, unsigned row_end, std::span<std::byte> out,
                           hipStream_t stream) {
        attention_.at(i)->export_rows(row_begin, row_end, out, stream);
    }
    void import_layer_rows(unsigned i, unsigned row_begin, unsigned row_end, std::span<const std::byte> in,
                           hipStream_t stream) {
        attention_.at(i)->import_rows(row_begin, row_end, in, stream);
    }
    float* streams() { return streams_; }
    // Opt-in per-step clock (nullptr = none, the unchanged path): site steps, attention sub-steps, FFN inner steps.
    void set_clock(StepClock* clock) {
        clock_ = clock;
        for (auto& f : ffn_) f->set_clock(clock);
        for (auto& a : attention_) a->set_clock(clock);
    }
    // Called after each layer with the attention-site and block outputs (device rows [rows][4][4096]).
    using Observer = std::function<void(unsigned layer, const float* attention, const float* block, unsigned rows)>;
    using SlotObserver = std::function<void(unsigned slot, unsigned layer, const float* attention, const float* block,
                                            unsigned rows)>;
    // The host cursors of a draft observer (the drafter's tap write positions) around a recorded step: saved before the
    // capture, restored when the runtime refused it, so the eager rerun writes the taps where the capture would have.
    struct DraftCheckpoint {
        std::function<void()> save, restore;
        explicit operator bool() const { return save && restore; }
    };
    [[nodiscard]] bool clocked() const { return clock_ != nullptr; }
    // Runs the rank's layers on rows [rows][4][4096] at `position`, in place in streams().
    void layers(unsigned rows, unsigned position, exec::Phase phase, hipStream_t s, const Observer& observe = {}) {
        for (unsigned i = 0; i < last_ - first_; ++i) {
            layer(i, rows, position, phase, s);
            if (observe) observe(first_ + i, next_, streams_, rows);
        }
    }
    // One local layer (index i from the rank's first layer) in place in streams().
    void layer(unsigned i, unsigned rows, unsigned position, exec::Phase phase, hipStream_t s) {
        attention_site(i, rows, position, phase, s);
        ffn_site(i, rows, s);
    }
    // The step's rows run through the attention in pieces of AttentionLayer::kMaxRows rows from the step start, ascending
    // (collapse -> attention -> expand per piece): the attention sees the pieces it always saw, in the same order.
    void attention_site(unsigned i, unsigned rows, unsigned position, exec::Phase phase, hipStream_t s) {
        attention_slice(i, 0U, rows, position, phase, s);
    }
    void attention_slice(unsigned i, unsigned first_row, unsigned rows, unsigned position, exec::Phase phase, hipStream_t s) {
        const auto& att = *sites_[2U * i];
        const unsigned piece = attention_[i]->piece_rows();
        for (unsigned at = 0; at < rows; at += piece) {
            const unsigned n = std::min(piece, rows - at);
            const std::size_t flat = std::size_t{first_row + at} * kFlat, hidden = std::size_t{first_row + at} * kHidden;
            step_begin(clock_, Step::attn_collapse, s);
            check(att.collapse(streams_ + flat, n, x_ + hidden, s), "attention collapse");
            step_end(clock_, s);
            check(attention_[i]->rows(x_ + hidden, n, position + at, phase, branch_ + hidden, s), "attention");  // own sub-steps
            step_begin(clock_, Step::attn_expand, s);
            check(att.expand(branch_ + hidden, streams_ + flat, n, next_ + flat, s), "attention expand");
            step_end(clock_, s);
        }
    }
    void ffn_site(unsigned i, unsigned rows, hipStream_t s) {
        ffn_slice(i, 0U, rows, s);
    }
    void ffn_slice(unsigned i, unsigned first_row, unsigned rows, hipStream_t s) {
        const auto& mlp = *sites_[2U * i + 1U];
        const auto flat = std::size_t{first_row} * kFlat;
        const auto hidden = std::size_t{first_row} * kHidden;
        step_begin(clock_, Step::ffn_collapse, s);
        check(mlp.collapse(next_ + flat, rows, x_ + hidden, s), "ffn collapse");
        step_end(clock_, s);
        check(ffn_[i]->rows(x_ + hidden, rows, branch_ + hidden, s), "ffn");  // marks ffn_pre / experts / ffn_post when a clock is set
        step_begin(clock_, Step::ffn_expand, s);
        check(mlp.expand(branch_ + hidden, next_ + flat, rows, streams_ + flat, s), "ffn expand");
        step_end(clock_, s);
    }
    void grouped_layers(std::span<const session::SlotBook::Group> groups, unsigned rows, exec::Phase phase, bool separate_ffn,
                        hipStream_t stream, const SlotObserver& draft) {
        for (unsigned i = 0; i < last_ - first_; ++i) {
            for (const auto& group : groups) {
                attention_[i]->select_slot(group.slot);
                attention_slice(i, group.row0, group.rows, group.pos0, phase, stream);
            }
            if (separate_ffn) {
                for (const auto& group : groups) ffn_slice(i, group.row0, group.rows, stream);
            } else {
                ffn_site(i, rows, stream);
            }
            if (draft) for (const auto& group : groups) {
                const auto offset = std::size_t{group.row0} * kFlat;
                draft(group.slot, first_ + i, next_ + offset, streams_ + offset, group.rows);
            }
        }
    }
    [[nodiscard]] unsigned first() const { return first_; }
    [[nodiscard]] unsigned last() const { return last_; }
    // Device bytes of the shared transient buffers: residual sites, FFN, and the step rows (streams, next, x, branch).
    [[nodiscard]] std::size_t scratch_bytes() const {
        return site_scratch_.bytes() + ffn_scratch_.bytes() + attn_scratch_.bytes() +
               sizeof(float) * std::size_t{rows_cap_} * (2U * kFlat + 2U * kHidden);
    }

private:
    unsigned first_, last_, rows_cap_;
    SiteScratch site_scratch_;  // transient buffers of every residual site (one site runs at a time)
    FfnScratch ffn_scratch_;    // transient buffers of every FFN
    AttentionScratch attn_scratch_;  // transient buffers of every attention layer (launches of up to kAttentionRows rows)
    std::vector<std::unique_ptr<ResidualSite>> sites_;
    std::vector<std::unique_ptr<AttentionLayer>> attention_;
    std::vector<std::unique_ptr<FfnLayer>> ffn_;
    float *streams_ = nullptr, *next_ = nullptr, *x_ = nullptr, *branch_ = nullptr;
    StepClock* clock_ = nullptr;
};

// Optional per-step probes of the native rank (host trace of the layers, seam digest); empty in the service.
struct Probe {
    std::function<void(const pair::StepInfo&)> begin;
    RankForward::Observer observer;                                   // after each layer, when set
    std::function<void()> end;                                        // after the layers of the step
    std::function<void(const pair::StepInfo&, std::span<const float>)> seam;  // the step's seam rows
    std::function<void(const ::strix::pair::layers::PrefillStats&)> prefill;   // the prompt's flow-shop timeline
};

// The Device of the pair session protocol on this rank's layers.
class HipRank {
public:
    explicit HipRank(const pair::Settings& settings, Probe probe = {}, unsigned slots = 1U, bool local = false)
        : rank_(settings.rank), w_(settings.model, CheckpointReadPolicy{.drafter = rank_ == 1U || local}, settings.expert_pack,
                                   settings.decoded_tile, settings.expert_grouping, settings.prompt_e4m3_f16,
                                   settings.index_bf16),
          first_(rank_ == 0U ? 0U : kCut), last_(rank_ == 0U && !local ? kCut : kLayers),
          separate_ffn_(settings.prompt_e4m3_f16 || (settings.expert_grouping && settings.decoded_tile)),
          forward_(w_, first_, last_, settings.context, slots, kMaxRows, nullptr, nullptr, settings.prefill_iu4,
                   settings.schedule.hca_group_sweep),
          probe_(std::move(probe)), host_rows_(std::size_t{kMaxRows} * kFlat) {
        // The head runs on the last row of a step (plain decode) or on a DSpark verify window (<= 128 rows), never on a
        // whole prompt step: its rows (logits rows x vocab FP32) are sized by those, not by kMaxRows.
        if (rank_ == 1U || local) {
            head_ = std::make_unique<Head>(w_, AttentionLayer::kMaxRows);
            readback_ = std::make_unique<core::HeadReadback>(AttentionLayer::kMaxRows, head_->vocab(),
                                                             settings.schedule.compact_head);
        }
        check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "stream");
        graph_backend_.bind(stream_, rank_);
        check(hipDeviceSynchronize(), "load sync");
    }
    HipRank(const HipRank&) = delete;
    HipRank& operator=(const HipRank&) = delete;
    ~HipRank() {
        if (stream_) (void)hipStreamSynchronize(stream_);
        report_graphs();
        graphs_.clear();  // the executables go before the stream they launch on
        if (head_input_) (void)hipFree(head_input_);
        if (stream_) (void)hipStreamDestroy(stream_);
    }

    void local_groups(std::span<const session::SlotBook::Group> plan, std::span<const pair::ServeGroup> groups,
                      std::span<const std::uint32_t> ids, bool prompt, bool final, pair::ServeReply& reply) {
        embed_upload(ids);
        run_grouped(plan, static_cast<unsigned>(ids.size()), prompt, slot_draft_observer_);
        serve_head(plan, groups, prompt, final, reply);
    }
    std::span<const float> lead_group(std::span<const session::SlotBook::Group> plan,
                                      std::span<const std::uint32_t> ids) {
        const auto rows = static_cast<unsigned>(ids.size());
        embed_upload(ids);
        run_grouped(plan, rows, false, {});
        return download_rows(rows);
    }
    void follow_group(std::span<const session::SlotBook::Group> plan, std::span<const pair::ServeGroup> groups,
                      std::span<const float> seam, pair::ServeReply& reply) {
        const auto rows = plan.back().row0 + plan.back().rows;
        if (seam.size() != std::size_t{rows} * kFlat) throw std::invalid_argument("ernie rank: grouped seam extent");
        check(hipMemcpyAsync(forward_.streams(), seam.data(), seam_bytes(rows), hipMemcpyHostToDevice, stream_),
              "decode round seam upload");
        run_grouped(plan, rows, false, slot_draft_observer_);
        serve_head(plan, groups, false, true, reply);
    }
    std::size_t image_bytes(unsigned rows) const { return forward_.image_bytes(rows); }
    std::vector<std::byte> capture_image(unsigned lane, unsigned rows) {
        return forward_.capture_image(lane, rows, stream_);
    }
    void restore_image(unsigned lane, unsigned source_rows, unsigned rows, std::span<const std::byte> image) {
        forward_.restore_image(lane, source_rows, rows, image, stream_);
    }

    [[nodiscard]] Weights& weights() { return w_; }
    [[nodiscard]] RankForward& forward() { return forward_; }
    [[nodiscard]] Head* head() { return head_.get(); }  // rank 1 only (nullptr on rank 0)
    [[nodiscard]] hipStream_t stream() const { return stream_; }
    [[nodiscard]] unsigned first() const { return first_; }
    [[nodiscard]] unsigned last() const { return last_; }
    [[nodiscard]] unsigned rank() const { return rank_; }
    void select_slot(unsigned lane) {
        forward_.select_slot(lane);
        active_slot_ = lane;
    }
    void rewind(unsigned position) { forward_.rewind(position); }
    void observe_draft(RankForward::Observer observer) {
        slot_draft_observer_ = {};
        if (observer) slot_draft_observer_ = [observer = std::move(observer)](
            unsigned slot, unsigned layer, const float* attention, const float* block, unsigned rows) {
            if (slot == 0U) observer(layer, attention, block, rows);
        };
    }
    void observe_slot_drafts(RankForward::SlotObserver observer) { slot_draft_observer_ = std::move(observer); }
    // The draft observer's host cursors (RankDsparkBinding); without one a step with a draft observer is not recorded.
    void checkpoint_drafts(RankForward::DraftCheckpoint checkpoint) { draft_checkpoint_ = std::move(checkpoint); }
    // The rank's step graphs (counters of the strix-ernie-step-graphs/v1 receipt).
    [[nodiscard]] const graph::CacheStats& graph_stats() const { return graphs_.stats(); }
    void read_embedding(std::uint32_t id, std::span<float> row) {
        w_.host().read(draft_tensors::embedding, row, std::size_t{id} * kHidden);
    }

    void reset() {  // a new request: fresh attention caches from position 0
        prompt_logits_.clear();
        prompt_id_.reset();
        forward_.reset();
        check(hipDeviceSynchronize(), "reset sync");
    }
    // Rank 0: embedding rows on four streams (host decode of the BF16 rows: the host engine's embed()), layers, seam.
    // One decode step; the prompt runs through stage_ops() on the shared layer pipeline.
    std::span<const float> lead_rows(std::span<const std::uint32_t> ids, const pair::StepInfo& info) {
        const auto rows = static_cast<unsigned>(ids.size());
        embed_upload(ids);
        run_layers(info, rows);
        const auto seam = download_rows(rows);
        if (probe_.seam) probe_.seam(info, seam);
        return seam;
    }
    // The prompt windows on this rank as shared layer-pipeline stage operations (strix/pair/layer_pipeline.hpp).
    //   forward: rank 0 embeds the window's ids and runs its layers; rank 1 runs its layers on the rows the seam load put
    //   in streams(), and on the last window the head on the window's last row (a greedy id or the requested logits).
    //   seam: the window's residual rows (streams(), rows x 65,536 B) <-> the frame's staging, on this rank's stream.
    // The probe's seam rows are those of the first window (the seam digest of the prompt).
    // base: the position of the pipeline's first row (a lane resumed on its retained prefix, pair::prefill_prompt; the
    // caller rewound the lane to base). 0 = a whole prompt from position 0.
    layers::StageOps stage_ops(unsigned chat, bool need_scores, std::uint32_t base = 0U) {
        layers::StageOps ops;
        ops.row_bytes = seam_bytes(1U);
        ops.forward = [this, chat, need_scores, base](std::span<const std::uint32_t> ids, const layers::Window& w, bool head) {
            const pair::StepInfo info{chat, base + w.start, w.rows, exec::Phase::prefill};
            const bool probed = probe_.seam && info.first();
            if (rank_ == 0U) embed_upload(ids);
            else if (probed) probe_.seam(info, download_rows(w.rows));
            run_layers(info, w.rows, true);
            if (rank_ == 0U && probed) probe_.seam(info, download_rows(w.rows));
            if (head) {
                if (!head_) throw std::logic_error("ernie rank: only rank 1 has the head");
                prompt_logits_.clear();
                prompt_id_.reset();
                const auto* last = forward_.streams() + std::size_t{w.rows - 1U} * kFlat;
                if (!need_scores && readback_->compact()) {
                    std::uint32_t token = 0;
                    greedy_rows(last, std::span(&token, 1));
                    prompt_id_ = token;
                    return;
                }
                check(head_->rows(last, 1U, stream_), "head");
                prompt_logits_.resize(head_->vocab());
                check(hipMemcpyAsync(prompt_logits_.data(), head_->logits(), prompt_logits_.size() * sizeof(float),
                                     hipMemcpyDeviceToHost, stream_), "logits download");
            }
        };
        ops.seam = [this](::strix::pair::PipeFrame& frame, bool save, std::size_t bytes) {
            frame.staging->copy(save, 0, forward_.streams(), bytes);
        };
        ops.fence = [this] { check(hipStreamSynchronize(stream_), "stage fence"); };
        return ops;
    }
    // Opt-in window-ring prefill adapter (strix/pair/window_ring.hpp), gated by STRIX_ERNIE_PF_WINDOW_RING (default 0).
    // Requires `base` and every window's [start, start + rows) to be aligned to AttentionLayer::row_align() (kRatio = 128).
    // On layer 0 of each window owned by this rank, `prompt_ids` slices are embedded into forward_.streams() (kept resident
    // across layers [0, layer_count()) of that window).
    [[nodiscard]] static bool window_ring_enabled() noexcept {
        return ::strix::envcfg::flag("STRIX_ERNIE_PF_WINDOW_RING", false);
    }
    ::strix::pair::ring::Ops window_ring_ops(std::span<const std::uint32_t> prompt_ids, std::uint32_t base = 0U) {
        ::strix::pair::ring::Ops ops;
        ops.run = [this, prompt_ids, base](std::size_t, const layers::Window& w, std::uint32_t l) {
            if (l == 0U) {
                if (std::size_t{w.start} + w.rows > prompt_ids.size())
                    throw std::out_of_range("ernie rank: window ring prompt slice out of range");
                embed_upload(prompt_ids.subspan(w.start, w.rows));
            }
            forward_.layer(l, w.rows, base + w.start, exec::Phase::prefill, stream_);
        };
        ops.bytes = [this, base](const layers::Window& w, std::uint32_t l) {
            return forward_.layer_range_bytes(l, base + w.start, base + w.start + w.rows);
        };
        ops.save = [this, base](const layers::Window& w, std::uint32_t l, std::span<std::byte> out) {
            forward_.export_layer_rows(l, base + w.start, base + w.start + w.rows, out, stream_);
            check(hipStreamSynchronize(stream_), "window ring export sync");
        };
        ops.load = [this, base](const layers::Window& w, std::uint32_t l, std::span<const std::byte> in) {
            forward_.import_layer_rows(l, base + w.start, base + w.start + w.rows, in, stream_);
            check(hipStreamSynchronize(stream_), "window ring import sync");
        };
        return ops;
    }
    void observe_prefill(const ::strix::pair::layers::PrefillStats& stats) const {
        if (probe_.prefill) probe_.prefill(stats);
    }
    // The seam staging of the pipe: pinned host memory + device snapshot, ordered on this rank's stream.
    std::shared_ptr<::strix::pair::PipeStaging> make_staging(std::size_t bytes) {
        return ::strix::pair::make_hip_pipe_staging(bytes, [s = stream_] { return s; });
    }
    [[nodiscard]] std::uint32_t prompt_token() {
        if (prompt_id_) return *prompt_id_;
        const auto scores = head_logits();
        if (scores.empty()) throw std::logic_error("ernie rank: missing prompt pick");
        return core::first_argmax(scores);
    }
    // Logits of the last prompt row (rank 1, after the prompt pipeline); waits for the device.
    std::span<const float> head_logits() {
        check(hipStreamSynchronize(stream_), "prompt head sync");
        return prompt_logits_;
    }
    // Rank 1: the step's rows (one decode row or a verify window in one call): seam rows, layers, head on every row,
    // logits [rows][vocab] to the host (sampled requests; greedy uses follow_ids).
    void follow_rows(const pair::StepInfo& info, std::span<const float> seam, std::vector<float>& logits) {
        follow_head(info, seam);
        logits.resize(std::size_t{info.rows} * head_->vocab());
        check(hipMemcpyAsync(logits.data(), head_->logits(), logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream_),
              "logits download");
        check(hipStreamSynchronize(stream_), "head sync");
    }
    // All raw picks, only the last score row for a final-only policy.
    void follow_final(const pair::StepInfo& info, std::span<const float> seam, std::span<std::uint32_t> ids,
                      std::vector<float>& logits) {
        if (!info.rows || ids.size() != info.rows) throw std::invalid_argument("ernie rank: final id count");
        follow_head(info, seam);
        logits.resize(head_->vocab());
        const core::ScoreReadback last{info.rows - 1U, logits};
        readback_->read(head_->logits(), ids, stream_, std::span(&last, 1));
    }
    // Rank 1 greedy: the exact screen, then the resident full-head pick
    // when the screen declines. A rejected pick replays the host rule.
    void follow_ids(const pair::StepInfo& info, std::span<const float> seam, std::span<std::uint32_t> ids) {
        if (probe_.seam) probe_.seam(info, seam);
        check(hipMemcpyAsync(forward_.streams(), seam.data(), seam_bytes(info.rows), hipMemcpyHostToDevice, stream_),
              "seam upload");
        run_layers(info, info.rows);
        if (ids.size() != info.rows) throw std::invalid_argument("ernie rank: greedy id count");
        greedy_rows(forward_.streams(), ids);
    }

private:
    void greedy_rows(const float* first, std::span<std::uint32_t> ids) {
        const auto rows = static_cast<unsigned>(ids.size());
        if (head_->tokens(first, rows, ids, stream_)) return;
        check(head_->rows(first, rows, stream_), "head");
        readback_->read(head_->logits(), ids, stream_);
    }

    void serve_head(std::span<const session::SlotBook::Group> plan, std::span<const pair::ServeGroup> groups,
                    bool prompt, bool final, pair::ServeReply& reply) {
        reply.reset(groups.size());
        if (prompt && !final) {
            check(hipStreamSynchronize(stream_), "prompt piece sync");
            return;
        }
        const auto rows = prompt ? static_cast<unsigned>(plan.size()) : plan.back().row0 + plan.back().rows;
        float* head_rows = forward_.streams();
        if (prompt && plan.size() == 1U && readback_->compact()) {
            head_rows += std::size_t{plan.front().row0 + plan.front().rows - 1U} * kFlat;
        } else if (prompt) {
            if (!head_input_) head_input_ = device_alloc<float>(std::size_t{pair::kServeSlots} * kFlat);
            head_rows = head_input_;
            for (std::size_t i = 0; i < plan.size(); ++i) {
                const auto last = plan[i].row0 + plan[i].rows - 1U;
                check(hipMemcpyAsync(head_rows + i * kFlat, forward_.streams() + std::size_t{last} * kFlat,
                                     seam_bytes(1U), hipMemcpyDeviceToDevice, stream_), "prompt head rows");
            }
        }
        reply.ids.resize(rows);
        std::array<core::ScoreReadback, pair::kServeSlots> copies{};
        std::size_t count = 0;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            if (groups[i].scores == 0U) continue;
            const auto score_rows = !prompt && groups[i].scores == 2U ? plan[i].rows : 1U;
            const auto first = prompt ? i : plan[i].row0 + plan[i].rows - score_rows;
            reply.scores[i].resize(std::size_t{score_rows} * head_->vocab());
            copies.at(count++) = {first, reply.scores[i]};
        }
        if (!count) return greedy_rows(head_rows, reply.ids);

        check(head_->rows(head_rows, rows, stream_), "group head");
        readback_->read(head_->logits(), reply.ids, stream_, std::span(copies).first(count));
    }
    static std::size_t seam_bytes(unsigned rows) { return std::size_t{rows} * kFlat * sizeof(float); }
    // Host decode of the embedding rows (BF16 -> FP32, copied to the four streams) and upload to streams().
    void embed_upload(std::span<const std::uint32_t> ids) {
        const auto rows = static_cast<unsigned>(ids.size());
        for (unsigned r = 0; r < rows; ++r) {
            const auto row = std::span(host_rows_).subspan(std::size_t{r} * kFlat, kFlat);
            read_embedding(ids[r], row.first(kHidden));
            for (unsigned st = 1; st < kStreams; ++st)
                std::memcpy(row.data() + std::size_t{st} * kHidden, row.data(), kHidden * sizeof(float));
        }
        check(hipMemcpyAsync(forward_.streams(), host_rows_.data(), seam_bytes(rows), hipMemcpyHostToDevice, stream_),
              "embed upload");
    }
    // streams() rows to the host (waits): the span is valid until the next call.
    std::span<const float> download_rows(unsigned rows) {
        check(hipMemcpyAsync(host_rows_.data(), forward_.streams(), seam_bytes(rows), hipMemcpyDeviceToHost, stream_),
              "seam download");
        check(hipStreamSynchronize(stream_), "seam sync");
        return std::span<const float>(host_rows_).first(std::size_t{rows} * kFlat);
    }
    void follow_head(const pair::StepInfo& info, std::span<const float> seam) {
        if (!head_) throw std::logic_error("ernie rank: only rank 1 has the head");
        if (probe_.seam) probe_.seam(info, seam);
        check(hipMemcpyAsync(forward_.streams(), seam.data(), seam_bytes(info.rows), hipMemcpyHostToDevice, stream_),
              "seam upload");
        run_layers(info, info.rows);
        check(head_->rows(forward_.streams(), info.rows, stream_), "head");
    }
    // One lane's step (a decode row or a verify window; prompt: a prompt-pipeline window, never recorded).
    void run_layers(const pair::StepInfo& info, unsigned rows, bool prompt = false) {
        if (probe_.begin) probe_.begin(info);
        const graph::GroupRows group{active_slot_, info.position, rows};
        const auto groups = prompt ? std::span<const graph::GroupRows>{} : std::span<const graph::GroupRows>(&group, 1U);
        run_step(groups, static_cast<bool>(slot_draft_observer_), [&] {
            if (slot_draft_observer_) {
                forward_.layers(rows, info.position, info.phase, stream_, [&](unsigned layer, const float* attention,
                                                                             const float* block, unsigned count) {
                    if (probe_.observer) probe_.observer(layer, attention, block, count);
                    slot_draft_observer_(active_slot_, layer, attention, block, count);
                });
            } else {
                forward_.layers(rows, info.position, info.phase, stream_, probe_.observer);
            }
        }, [&] { forward_.rewind(info.position); });
        if (probe_.end) probe_.end();
    }
    // A grouped round (lane groups at their own positions; rows = all rows of the round).
    void run_grouped(std::span<const session::SlotBook::Group> plan, unsigned rows, bool prompt,
                     const RankForward::SlotObserver& draft) {
        group_rows_.clear();
        if (!prompt)
            for (const auto& group : plan) group_rows_.push_back({group.slot, group.pos0, group.rows});
        run_step(group_rows_, static_cast<bool>(draft),
                 [&] {
                     forward_.grouped_layers(plan, rows, prompt ? exec::Phase::prefill : exec::Phase::verify, separate_ffn_,
                                             stream_, draft);
                 },
                 [&] {
                     for (const auto& group : plan) {
                         forward_.select_slot(group.slot);
                         forward_.rewind(group.pos0);
                     }
                 });
    }
    // The step through the rank's graph cache. rewind: back to the step's first position on every lane of the step (a
    // refused capture advanced the attention frontiers on the host; its device launches never ran).
    template <class Work, class Rewind>
    void run_step(std::span<const graph::GroupRows> groups, bool taps, Work&& work, Rewind&& undo) {
        graph::StepInput in;
        in.first_layer = first_;
        in.last_layer = last_;
        in.groups = groups;
        in.separate_ffn = separate_ffn_;
        in.taps = taps;
        in.host_taps = host_taps_;
        in.taps_checkpoint = static_cast<bool>(draft_checkpoint_);
        in.clock = forward_.clocked();
        in.probe = probe_.begin || probe_.observer || probe_.end;
        in.enabled = graphs_.enabled();
        in.epoch = ::strix::serve::launch_epoch();
        const auto plan = graph::plan_step(in);
        const bool checkpoint = plan.records() && taps;
        if (checkpoint) draft_checkpoint_.save();
        (void)graphs_.run(plan, step_route(groups), work, [&] {
            undo();
            if (checkpoint) draft_checkpoint_.restore();
        });
    }
    // plain: one lane's decode row; cohort: a decode round of several lanes; resident_verify: any verify window.
    static ::strix::exec::GraphRoute step_route(std::span<const graph::GroupRows> groups) {
        using ::strix::exec::GraphRoute;
        if (!std::ranges::all_of(groups, [](const graph::GroupRows& group) { return group.rows == 1U; }))
            return GraphRoute::resident_verify;
        return groups.size() == 1U ? GraphRoute::plain : GraphRoute::cohort;
    }
    void report_graphs() const {
        const auto& stats = graphs_.stats();
        if (stats.steps == 0U) return;
        const auto& lru = graphs_.lru();
        std::string why;
        for (std::size_t i = 1; i < stats.declines.size(); ++i) {
            if (stats.declines[i] == 0U) continue;
            if (!why.empty()) why += ',';
            why += std::string(graph::decline_names[i]) + ':' + std::to_string(stats.declines[i]);
        }
        const auto u = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
        std::fprintf(stderr, "strix-ernie-step-graphs/v1 rank=%u enabled=%d steps=%llu captures=%llu launches=%llu "
                     "updates=%llu recaptures=%llu evictions=%llu refusals=%llu warmups=%llu eager=%llu keys=%zu/%zu "
                     "eager_why=%s\n", rank_, graphs_.enabled() ? 1 : 0, u(stats.steps), u(stats.captures),
                     u(stats.launches), u(stats.updates), u(stats.update_failures + lru.recaptures), u(lru.evictions),
                     u(stats.refusals), u(stats.warmups), u(stats.eager), graphs_.size(), graphs_.limit(),
                     why.empty() ? "-" : why.c_str());
    }
    unsigned rank_;
    unsigned active_slot_ = 0U;
    Weights w_;
    unsigned first_, last_;
    bool separate_ffn_;
    RankForward forward_;
    Probe probe_;
    RankForward::SlotObserver slot_draft_observer_;
    std::unique_ptr<Head> head_;
    hipStream_t stream_ = nullptr;
    float* head_input_ = nullptr;
    std::unique_ptr<core::HeadReadback> readback_;
    std::vector<float> host_rows_, prompt_logits_;
    std::optional<std::uint32_t> prompt_id_;
    // Step graphs: declared last, so the executables are destroyed first (after the destructor's stream fence).
    RankForward::DraftCheckpoint draft_checkpoint_;
    bool host_taps_ = ::strix::envcfg::flag("STRIX_ERNIE_DSPARK_HOST_TAPS", false);  // the binding's diagnostic switch
    std::vector<graph::GroupRows> group_rows_;
    graph::HipStepGraphBackend graph_backend_;
    graph::StepGraphCache<graph::HipStepGraphBackend> graphs_{graph_backend_, ::strix::serve::forward_graphs_enabled()};
};

}  // namespace strix::ernie::device
