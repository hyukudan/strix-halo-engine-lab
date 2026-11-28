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
#include "ernie/hip/attention_device.hpp"
#include "ernie/hip/block_device.hpp"
#include "ernie/hip/device_weights.hpp"
#include "ernie/hip/ffn_device.hpp"
#include "strix/ernie/pair_session.hpp"
#include "xport/hip_pipe_staging.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <utility>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strix::ernie::device {

static_assert(kFlat == pair::kFlatFloats);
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
    RankForward(Weights& w, unsigned first, unsigned last, unsigned positions)
        : first_(first), last_(last), site_scratch_(w, kMaxRows), ffn_scratch_(kMaxRows),
          attn_scratch_(std::min(kAttentionRows, kMaxRows), positions) {
        for (unsigned l = first; l < last; ++l) {
            const auto p = "model.layers." + std::to_string(l) + ".";
            sites_.push_back(std::make_unique<ResidualSite>(w, p + "self_attention_hyper_connection.",
                                                                 p + "input_layernorm.weight", site_scratch_));
            sites_.push_back(std::make_unique<ResidualSite>(w, p + "mlp_hyper_connection.",
                                                                 p + "post_attention_layernorm.weight", site_scratch_));
            ffn_.push_back(std::make_unique<FfnLayer>(w, l, ffn_scratch_));
        }
        for (unsigned l = first; l < last; ++l) attention_.push_back(std::make_unique<AttentionLayer>(w, l, positions, std::string{}, 0.0, &attn_scratch_));
        streams_ = device_alloc<float>(std::size_t{kMaxRows} * kFlat);
        next_ = device_alloc<float>(std::size_t{kMaxRows} * kFlat);
        x_ = device_alloc<float>(std::size_t{kMaxRows} * kHidden);
        branch_ = device_alloc<float>(std::size_t{kMaxRows} * kHidden);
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
    float* streams() { return streams_; }
    // Opt-in per-step clock (nullptr = none, the unchanged path): site steps, attention sub-steps, FFN inner steps.
    void set_clock(StepClock* clock) {
        clock_ = clock;
        for (auto& f : ffn_) f->set_clock(clock);
        for (auto& a : attention_) a->set_clock(clock);
    }
    // Called after each layer with the attention-site and block outputs (device rows [rows][4][4096]).
    using Observer = std::function<void(unsigned layer, const float* attention, const float* block, unsigned rows)>;
    // Runs the rank's layers on rows [rows][4][4096] at `position`, in place in streams().
    void layers(unsigned rows, unsigned position, hipStream_t s, const Observer& observe = {}) {
        for (unsigned i = 0; i < last_ - first_; ++i) {
            layer(i, rows, position, s);
            if (observe) observe(first_ + i, next_, streams_, rows);
        }
    }
    // One local layer (index i from the rank's first layer) in place in streams().
    void layer(unsigned i, unsigned rows, unsigned position, hipStream_t s) {
        attention_site(i, rows, position, s);
        ffn_site(i, rows, s);
    }
    // The step's rows run through the attention in pieces of AttentionLayer::kMaxRows rows from the step start, ascending
    // (collapse -> attention -> expand per piece): the attention sees the pieces it always saw, in the same order.
    void attention_site(unsigned i, unsigned rows, unsigned position, hipStream_t s) {
        const auto& att = *sites_[2U * i];
        const unsigned piece = attention_[i]->piece_rows();
        for (unsigned at = 0; at < rows; at += piece) {
            const unsigned n = std::min(piece, rows - at);
            const std::size_t flat = std::size_t{at} * kFlat, hidden = std::size_t{at} * kHidden;
            step_begin(clock_, Step::attn_collapse, s);
            check(att.collapse(streams_ + flat, n, x_ + hidden, s), "attention collapse");
            step_end(clock_, s);
            check(attention_[i]->rows(x_ + hidden, n, position + at, branch_ + hidden, s), "attention");  // own sub-steps
            step_begin(clock_, Step::attn_expand, s);
            check(att.expand(branch_ + hidden, streams_ + flat, n, next_ + flat, s), "attention expand");
            step_end(clock_, s);
        }
    }
    void ffn_site(unsigned i, unsigned rows, hipStream_t s) {
        const auto& mlp = *sites_[2U * i + 1U];
        step_begin(clock_, Step::ffn_collapse, s);
        check(mlp.collapse(next_, rows, x_, s), "ffn collapse");
        step_end(clock_, s);
        check(ffn_[i]->rows(x_, rows, branch_, s), "ffn");  // marks ffn_pre / experts / ffn_post when a clock is set
        step_begin(clock_, Step::ffn_expand, s);
        check(mlp.expand(branch_, next_, rows, streams_, s), "ffn expand");
        step_end(clock_, s);
    }
    [[nodiscard]] unsigned first() const { return first_; }
    [[nodiscard]] unsigned last() const { return last_; }
    // Device bytes of the shared transient buffers: residual sites, FFN, and the step rows (streams, next, x, branch).
    [[nodiscard]] std::size_t scratch_bytes() const {
        return site_scratch_.bytes() + ffn_scratch_.bytes() + attn_scratch_.bytes() +
               sizeof(float) * std::size_t{kMaxRows} * (2U * kFlat + 2U * kHidden);
    }

private:
    unsigned first_, last_;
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
    HipRank(unsigned rank, const std::string& model, unsigned positions, Probe probe = {}, const std::string& expert_pack = {})
        : rank_(rank), w_(model, CheckpointReadPolicy{.drafter = rank == 1U}, expert_pack), first_(rank == 0U ? 0U : kCut), last_(rank == 0U ? kCut : kLayers),
          forward_(w_, first_, last_, positions), probe_(std::move(probe)), host_rows_(std::size_t{kMaxRows} * kFlat) {
        // The head runs on the last row of a step (plain decode) or on a DSpark verify window (<= 128 rows), never on a
        // whole prompt step: its rows (logits rows x vocab FP32) are sized by those, not by kMaxRows.
        if (rank == 1U) head_ = std::make_unique<Head>(w_, AttentionLayer::kMaxRows);
        check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "stream");
        check(hipDeviceSynchronize(), "load sync");
    }
    HipRank(const HipRank&) = delete;
    HipRank& operator=(const HipRank&) = delete;
    ~HipRank() { if (stream_) (void)hipStreamDestroy(stream_); }

    [[nodiscard]] Weights& weights() { return w_; }
    [[nodiscard]] RankForward& forward() { return forward_; }
    [[nodiscard]] Head* head() { return head_.get(); }  // rank 1 only (nullptr on rank 0)
    [[nodiscard]] hipStream_t stream() const { return stream_; }
    [[nodiscard]] unsigned first() const { return first_; }
    [[nodiscard]] unsigned last() const { return last_; }
    [[nodiscard]] unsigned rank() const { return rank_; }
    void rewind(unsigned position) { forward_.rewind(position); }
    void observe_draft(RankForward::Observer observer) { draft_observer_ = std::move(observer); }
    void read_embedding(std::uint32_t id, std::span<float> row) {
        w_.host().read(draft_tensors::embedding, row, std::size_t{id} * kHidden);
    }

    void reset() {  // a new request: fresh attention caches from position 0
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
    //   in streams(), and on the last window the head on the window's last row (logits to the host, read by head_logits()).
    //   seam: the window's residual rows (streams(), rows x 65,536 B) <-> the frame's staging, on this rank's stream.
    // The probe's seam rows are those of the first window (the seam digest of the prompt).
    layers::StageOps stage_ops(unsigned chat) {
        layers::StageOps ops;
        ops.row_bytes = seam_bytes(1U);
        ops.forward = [this, chat](std::span<const std::uint32_t> ids, const layers::Window& w, bool head) {
            const pair::StepInfo info{chat, w.start, w.rows, w.start == 0U};
            const bool probed = probe_.seam && info.first;
            if (rank_ == 0U) embed_upload(ids);
            else if (probed) probe_.seam(info, download_rows(w.rows));
            run_layers(info, w.rows);
            if (rank_ == 0U && probed) probe_.seam(info, download_rows(w.rows));
            if (head) {
                if (!head_) throw std::logic_error("ernie rank: only rank 1 has the head");
                check(head_->rows(forward_.streams() + std::size_t{w.rows - 1U} * kFlat, 1U, stream_), "head");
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
    void observe_prefill(const ::strix::pair::layers::PrefillStats& stats) const {
        if (probe_.prefill) probe_.prefill(stats);
    }
    // The seam staging of the pipe: pinned host memory + device snapshot, ordered on this rank's stream.
    std::shared_ptr<::strix::pair::PipeStaging> make_staging(std::size_t bytes) {
        return ::strix::pair::make_hip_pipe_staging(bytes, [s = stream_] { return s; });
    }
    // Logits of the last prompt row (rank 1, after the prompt pipeline); waits for the device.
    std::span<const float> head_logits() {
        check(hipStreamSynchronize(stream_), "prompt head sync");
        return prompt_logits_;
    }
    // Rank 1: the step's rows (one decode row or a verify window): seam rows, layers, head on every row, logits
    // [rows][vocab] to the host.
    void follow_rows(const pair::StepInfo& info, std::span<const float> seam, std::vector<float>& logits) {
        if (probe_.seam) probe_.seam(info, seam);
        check(hipMemcpyAsync(forward_.streams(), seam.data(), seam_bytes(info.rows), hipMemcpyHostToDevice, stream_),
              "seam upload");
        run_layers(info, info.rows);
        check(head_->rows(forward_.streams(), info.rows, stream_), "head");
        logits.resize(std::size_t{info.rows} * head_->vocab());
        check(hipMemcpyAsync(logits.data(), head_->logits(), logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream_),
              "logits download");
        check(hipStreamSynchronize(stream_), "head sync");
    }
    // Rank 1, greedy steps: follow_rows, then only the ids of the rows (ids.size() == info.rows). Up to the head's
    // screen lanes the shared EXACT screened head picks them on the device (Head::tokens); otherwise (more rows, no
    // screen, a non-finite status) the full head and first_argmax. The ids are the same either way.
    void follow_ids(const pair::StepInfo& info, std::span<const float> seam, std::span<std::uint32_t> ids) {
        if (probe_.seam) probe_.seam(info, seam);
        check(hipMemcpyAsync(forward_.streams(), seam.data(), seam_bytes(info.rows), hipMemcpyHostToDevice, stream_),
              "seam upload");
        run_layers(info, info.rows);
        if (head_->tokens(forward_.streams(), info.rows, ids, stream_)) return;
        check(head_->rows(forward_.streams(), info.rows, stream_), "head");
        const std::size_t vocab = head_->vocab();
        id_logits_.resize(std::size_t{info.rows} * vocab);
        check(hipMemcpyAsync(id_logits_.data(), head_->logits(), id_logits_.size() * sizeof(float), hipMemcpyDeviceToHost,
                             stream_), "logits download");
        check(hipStreamSynchronize(stream_), "head sync");
        for (unsigned r = 0; r < info.rows; ++r)
            ids[r] = pair::first_argmax(std::span<const float>(id_logits_).subspan(std::size_t{r} * vocab, vocab));
    }

private:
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
    void run_layers(const pair::StepInfo& info, unsigned rows) {
        if (probe_.begin) probe_.begin(info);
        if (draft_observer_) {
            forward_.layers(rows, info.position, stream_, [&](unsigned layer, const float* attention, const float* block,
                                                             unsigned count) {
                if (probe_.observer) probe_.observer(layer, attention, block, count);
                draft_observer_(layer, attention, block, count);
            });
        } else {
            forward_.layers(rows, info.position, stream_, probe_.observer);
        }
        if (probe_.end) probe_.end();
    }
    unsigned rank_;
    Weights w_;
    unsigned first_, last_;
    RankForward forward_;
    Probe probe_;
    RankForward::Observer draft_observer_;
    std::unique_ptr<Head> head_;
    hipStream_t stream_ = nullptr;
    std::vector<float> host_rows_, prompt_logits_, id_logits_;
};

}  // namespace strix::ernie::device
