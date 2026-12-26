#pragma once
// ERNIE 5.5 Flash Preview pair tensor-parallel rank (model adapter): both ranks run all 43 layers on the same rows and
// join their halves through the shared pair gather (strix/pair/gather_fn.hpp, xport/tp_rows_join_hip.hpp), instead of the
// 22 / 21 layer cut where one rank waits while the other runs its layers.
// Share of a rank (the Weights row windows are set before any layer loads, so each node keeps only its halves):
//   HCA attention: q_up heads [32r, 32r + 32), gate_proj / o_group groups [4r, 4r + 4), o_proj outputs [2048r, + 2048);
//   q_down, kv, compressor, caches replicated (AttentionLayer::hca_tp). MLA layers: whole on both ranks.
//   MoE: routed experts kept by id (pair::experts::Residency, equal halves), shared GLU by intermediate rows, shared down
//   and fc2 by output rows (FfnTp); dense FFN: gate / up by intermediate rows, down by output rows.
//   Head: lm_head by vocabulary halves (MultiMax hinges are per logit); each rank's first maximum, then the pick of the
//   two (value, id) pairs (the larger value; rank 0's on a tie = the lower id): the one-rank first maximum.
//   Embedding, residual sites, router, latent norm: replicated.
// EXACT: every joined value is a row of the one-rank launch and every reduction reads the joined rows in the one-rank
// order, so both ranks hold the one-rank streams bit for bit and pick the same ids as the layer-cut pair.
#include "ernie/hip/rank_device.hpp"
#include "strix/env_flags.hpp"
#include "strix/ernie/tp_prefill_plan.hpp"
#include "strix/pair/expert_residency.hpp"
#include "strix/pair/gather_fn.hpp"
#include "strix/pair/int8_g256_wire.hpp"
#include "xport/tp_rows_join_hip.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strix::ernie::device {

// The row windows of rank `rank` of two (model data of the split: tensor names and halves).
inline void set_tp_windows(Weights& w, unsigned rank, bool head_split) {
    namespace names = data::weights::checkpoint::tensor_names;
    const auto half = [&](const std::string& name) {
        const auto rows = static_cast<std::size_t>(w.tensor(name).shape.at(0));
        if (rows % 2U != 0U) throw std::runtime_error("ERNIE TP: odd rows in " + name);
        w.set_row_window(name, rank * rows / 2U, rows / 2U);
    };
    if (head_split) half("lm_head.weight");  // the head by vocabulary: ids [rank * V / 2, (rank + 1) * V / 2)
    for (unsigned l = 0; l < kLayers; ++l) {
        const auto p = target_layer_prefix(l);
        if (!layer_is_mla(l)) {
            const auto a = p + "self_attn.";
            for (const char* t : {"linear_q_up_proj.weight", "gate_proj.weight", "linear_o_group_proj", "o_proj.weight"}) half(a + t);
        }
        if (layer_has_moe(l)) {
            const auto m = std::string(p).append(names::moe_prefix);
            for (const char* t : {"shared_experts.w1.weight", "shared_experts.w3.weight", "shared_experts.w2.weight", "fc2_latent_proj.weight"})
                half(m + t);
        } else {
            for (const char* t : {"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"}) half(p + t);
        }
    }
}

class TpRank {
public:
    static constexpr unsigned kRows = FfnTp::kRows;          // decode / verify capacity (unchanged)
    // Widest prompt step of the wide prefill (default; pair::tp_prefill_piece keeps its attention pieces at 128 rows).
    // STRIX_ERNIE_TP_PREFILL_ROWS=128 restores one attention piece per step; both ranks must set the same value.
    static constexpr unsigned kPrefillRows = pair::kTpPrefillRows;
    static constexpr unsigned kWideMinRows = pair::kTpWideMinRows;  // keep short prompts on the small-step schedule
    static constexpr std::size_t kSmallWireFloats = 512U * 1024U;
    // The MoE join carries top-k latent rows plus one half of the shared GLU, which also has latent width.
    static constexpr std::size_t kWireRowFloats = kFfnTopK * kFfnLatent + kFfnExpertWidth / 2U;
    static constexpr std::size_t wire_floats(unsigned prefill_rows) {
        return pair::tp_prefill_wire_values(prefill_rows, kWireRowFloats);
    }
    static constexpr std::size_t gather_bytes(bool wide, unsigned prefill_rows = kPrefillRows) {
        return wide ? std::max(kSmallWireFloats * sizeof(float), wire_floats(prefill_rows) * sizeof(std::uint16_t))
                    : kSmallWireFloats * sizeof(float);
    }
    // Bounds of the widest step: one join message and the join buffers of a rank (device memory next to the weights).
    static_assert(kRows == pair::kTpStepRows);
    static_assert(pair::tp_prefill_wire_values(kPrefillRows, kWireRowFloats) * sizeof(std::uint16_t) <= (std::size_t{64} << 20U),
                  "one TP prefill join message stays within 64 MiB");
    static_assert(pair::tp_prefill_wire_bytes(kPrefillRows, kWireRowFloats) <= (std::uint64_t{1} << 30U),
                  "the TP prefill join buffers of a rank stay within 1 GiB");
    [[nodiscard]] static unsigned prefill_rows_from_env() {
        return pair::tp_prefill_rows(envcfg::integer("STRIX_ERNIE_TP_PREFILL_ROWS", static_cast<int>(kPrefillRows)));
    }
    struct PrefillStats {
        unsigned piece_rows = kRows;
        std::uint64_t joins = 0, wire_bytes = 0;
    };
    struct PrefillWitness {
        std::uint64_t state, scores;
    };

    // Speculation keeps the full lm_head on both ranks and binds the DSpark tensors on the drafter rank.
    // Plain decode can split the head by vocabulary. The caller owns the stream used by the pair gather.
    // prompt_e4m3_f16: the explicit E4M3 projection staging (Weights) on this rank's row halves; prompt windows only
    // (more than 16 rows), so decode and verify rows keep the row sweep. Both ranks agree it (pair::prompt_program).
    // decoded_tile / index_bf16: the caller's resolved cells (pair::Settings after any decline), never the raw
    // environment; the default is the checkpoint-order rows. Both ranks agree them (pair::pair_arithmetic).
    // turbo: enables INT8_G256 TP2 join wire compression by default when STRIX_TP2_WIRE_INT8 is unset/empty.
    TpRank(unsigned rank, const std::string& model, unsigned positions, ::strix::pair::GatherFn gather, hipStream_t stream,
           bool speculate, bool wide_prefill, bool split_head, bool prompt_e4m3_f16 = false,
           unsigned prefill_rows = kPrefillRows, bool decoded_tile = false, bool index_bf16 = false,
           pair::ExactSchedule schedule = {}, bool turbo = false)
        : rank_(rank), stream_(stream), wide_prefill_(wide_prefill), head_split_(split_head),
          prefill_rows_(pair::tp_prefill_rows(prefill_rows)),
          w_(model, tp_checkpoint_read_policy(rank, speculate), {}, decoded_tile, true, prompt_e4m3_f16,
             decoded_tile && index_bf16) {
        set_tp_windows(w_, rank, head_split_);  // before any layer loads: this node uploads only its halves
        const auto residency = ::strix::pair::experts::Residency::by_rates(kFfnExperts, std::array{1.0, 1.0});
        const unsigned rows_cap = wide_prefill_ ? prefill_rows_ : kRows;
        const std::size_t slot = wide_prefill_ ? wire_floats(prefill_rows_) : kSmallWireFloats;
        wire_ = device_alloc<float>(4U * slot);  // two [2][slot] buffers
        join_ = xport::tp_rows_join::RowsJoin(rank, gather, wire_, slot);
        if (wide_prefill_) {
            wire_bf16_ = device_alloc<std::uint16_t>(4U * slot);
            wire_error_ = device_alloc<unsigned>(1U);
            join_.bind_bf16(wire_bf16_, slot, wire_error_);
        }
        int8_wire_ = ::strix::pair::int8_g256_wire::int8_wire_enabled(turbo);
        if (int8_wire_) {
            const std::size_t i8_slot = ::strix::pair::int8_g256_wire::wire_words(slot);
            wire_i8_ = device_alloc<std::uint32_t>(4U * i8_slot);
            join_.bind_int8_g256(wire_i8_, i8_slot);
        }
        ffn_.join = &join_;
        ffn_.first = residency.first(rank);
        ffn_.end = residency.end(rank);
        ffn_.local_ids = device_alloc<std::uint32_t>(std::size_t{rows_cap} * kFfnTopK);
        ffn_.eo = device_alloc<float>(std::size_t{rows_cap} * kFfnTopK * kFfnLatent);
        ffn_.act = device_alloc<float>(std::size_t{rows_cap} * FfnTp::kActMax);
        const std::size_t standin = std::size_t{kFfnLatent} * wd::row_bytes(wd::Format::mxfp4_b32, kFfnExpertWidth);
        ffn_.standin = device_alloc<float>(standin / sizeof(float) + 1U);
        check(hipMemset(ffn_.standin, 0, standin), "stand-in");
        forward_ = std::make_unique<RankForward>(w_, 0U, kLayers, positions, 1U, rows_cap, &ffn_, &join_,
                                                 PrefillIu4{}, schedule.hca_group_sweep);
        head_ = std::make_unique<Head>(w_, kRows, !head_split_);  // replicated head: the screened head
        if (!head_split_ && schedule.compact_head)
            readback_ = std::make_unique<core::HeadReadback>(kRows, head_->vocab(), true);
        check(hipDeviceSynchronize(), "load sync");
        host_rows_.resize(std::size_t{rows_cap} * kFlat);
    }
    TpRank(const TpRank&) = delete;
    TpRank& operator=(const TpRank&) = delete;
    ~TpRank() {
        forward_.reset();
        head_.reset();
        for (void* p : {static_cast<void*>(wire_), static_cast<void*>(wire_bf16_), static_cast<void*>(wire_i8_),
                        static_cast<void*>(wire_error_), static_cast<void*>(ffn_.local_ids), static_cast<void*>(ffn_.eo),
                        static_cast<void*>(ffn_.act), static_cast<void*>(ffn_.standin)})
            (void)hipFree(p);
    }

    [[nodiscard]] unsigned rank() const { return rank_; }
    [[nodiscard]] Weights& weights() { return w_; }
    [[nodiscard]] hipStream_t stream() const { return stream_; }
    [[nodiscard]] std::uint64_t joins() const { return join_.calls(); }
    [[nodiscard]] const PrefillStats& prefill_stats() const { return prefill_; }
    [[nodiscard]] unsigned prefill_rows() const { return prefill_rows_; }
    void profile_prefill(StepClock* clock) { prefill_clock_ = clock; }
    [[nodiscard]] std::uint32_t kept_first() const { return ffn_.first; }
    [[nodiscard]] std::uint32_t kept_end() const { return ffn_.end; }
    void request_scores(bool sampled) {
        if (sampled && head_split_) throw std::invalid_argument("ERNIE TP sampling requires a complete vocabulary");
        logits_.clear();
        score_rows_ = sampled;
    }
    void read_scores(std::uint32_t row, std::span<float> output) const {
        const auto width = static_cast<std::size_t>(head_->vocab());
        const auto first = std::size_t{row} * width;
        if (!score_rows_ || output.size() != width || first + width > logits_.size())
            throw std::logic_error("ERNIE TP: sampled row scores unavailable");
        std::ranges::copy(std::span(logits_).subspan(first, width), output.begin());
    }
    void reset() {
        logits_.clear();
        forward_->reset();
        check(hipDeviceSynchronize(), "reset sync");
    }
    // Speculative verify: drop the rows at and after `position` in every attention cache (both ranks, same position).
    void rewind(unsigned position) {
        logits_.clear();
        forward_->rewind(position);
    }
    // The drafter's taps: called after every layer with the joined residual rows (both ranks hold the one-rank streams).
    void observe_draft(RankForward::Observer observer) { observer_ = std::move(observer); }
    // The whole head (the drafter's lm_head): nullptr when the head is split by vocabulary.
    [[nodiscard]] Head* head() { return head_split_ ? nullptr : head_.get(); }
    void read_embedding(std::uint32_t id, std::span<float> row) {
        w_.host().read(draft_tensors::embedding, row, std::size_t{id} * kHidden);
    }
    // One verify window: rows `ids` at [position, position + ids.size()) as ONE piece (ids.size() <= kRows), the greedy id
    // after every row in `top` (rows are batch invariant: each row has the bits of the one-row step).
    void step_rows(std::span<const std::uint32_t> ids, unsigned position, std::span<std::uint32_t> top) {
        if (ids.empty() || ids.size() > kRows || top.size() != ids.size())
            throw std::logic_error("ERNIE TP: a verify window is 1.." + std::to_string(kRows) + " rows with one id per row");
        const auto rows = static_cast<unsigned>(ids.size());
        embed_upload(ids);
        if (int8_wire_) join_.use_int8_g256(true);
        forward_->layers(rows, position, exec::Phase::verify, stream_, observer_);
        if (int8_wire_) join_.use_int8_g256(false);
        pick(forward_->streams(), rows, top);
    }
    // Prefill and decode use the same resident layers and append to the same caches. Only the prompt pieces can use
    // the wide path. The last row's head runs after restoring the full-width wire used by ordinary decode.
    std::uint32_t step(std::span<const std::uint32_t> ids, unsigned position, exec::Phase phase) {
        if (ids.empty()) throw std::invalid_argument("ERNIE TP: empty step");
        const bool prefill = phase == exec::Phase::prefill;
        const bool wide = prefill && pair::tp_prefill_wide(ids.size(), wide_prefill_);
        const unsigned piece = wide ? prefill_rows_ : kRows;
        const auto joins_before = join_.calls();
        const auto bytes_before = join_.sent_bytes();
        if (wide) check(hipMemsetAsync(wire_error_, 0, sizeof(unsigned), stream_), "TP prefill wire reset");
        auto* const clock = prefill ? prefill_clock_ : nullptr;
        if (clock) {
            clock->clear();
            forward_->set_clock(clock);
        }
        unsigned rows = 0;
        for (std::size_t at = 0; at < ids.size(); at += rows) {
            rows = pair::tp_prefill_piece(ids.size() - at, piece, wide);
            join_.use_int8_g256(int8_wire_);
            join_.use_bf16(!int8_wire_ && wide && rows > kRows);
            embed_upload(ids.subspan(at, rows));
            forward_->layers(rows, position + static_cast<unsigned>(at), phase, stream_, observer_);
            if (clock) clock->drain(stream_);
        }
        if (clock) forward_->set_clock(nullptr);
        join_.use_int8_g256(false);
        join_.use_bf16(false);
        unsigned wire_error = 0;
        if (wide) check(hipMemcpyAsync(&wire_error, wire_error_, sizeof(wire_error), hipMemcpyDeviceToHost, stream_),
                        "TP prefill wire status");
        std::uint32_t id = 0;
        pick(forward_->streams() + std::size_t{rows - 1U} * kFlat, 1U, std::span(&id, 1));
        if (wide) {
            check(hipStreamSynchronize(stream_), "TP prefill wire sync");
            if (wire_error != 0U) throw std::runtime_error("ERNIE TP prefill: a packed join received unrounded data");
        }
        if (prefill) {
            prefill_ = {piece, join_.calls() - joins_before, join_.sent_bytes() - bytes_before};
            last_prompt_row_ = rows - 1U;
        }
        return id;
    }

    // Qualification only. Call immediately after prefill, before the next decode or verify step reuses the rows.
    [[nodiscard]] PrefillWitness prefill_witness(unsigned prompt_rows) {
        const auto image = forward_->capture_image(0U, prompt_rows, stream_);
        const float* last = forward_->streams() + std::size_t{last_prompt_row_} * kFlat;
        check(head_->rows(last, 1U, stream_), "TP witness logits");
        std::vector<float> scores(head_->vocab());
        check(hipMemcpyAsync(scores.data(), head_->logits(), scores.size() * sizeof(float), hipMemcpyDeviceToHost, stream_),
              "TP witness logits download");
        check(hipStreamSynchronize(stream_), "TP witness logits sync");
        return {hash_bytes(image), hash_bytes(std::as_bytes(std::span(scores)))};
    }

private:
    static std::uint64_t hash_bytes(std::span<const std::byte> bytes) {
        std::uint64_t h = 14695981039346656037ULL;
        for (auto v : bytes) h = (h ^ std::to_integer<unsigned>(v)) * 1099511628211ULL;
        return h;
    }

    // The greedy id after each of `rows` rows from `first`. Replicated head: the screened head (else the full head + first
    // maximum) on every rank. Split head: each rank's first maximum of its vocabulary half, then per row the pick of the
    // two (value, id) pairs through the join (the larger value; rank 0's on a tie = the lower id): the one-rank first maximum.
    void pick(const float* first, unsigned rows, std::span<std::uint32_t> top) {
        if (!head_split_ && !score_rows_ && head_->tokens(first, rows, top, stream_)) return;
        check(head_->rows(first, rows, stream_), "head");
        if (readback_ && !score_rows_) {
            readback_->read(head_->logits(), top, stream_);
            return;
        }
        const unsigned share = head_->vocab();  // the whole vocabulary, or this rank's half
        logits_.resize(std::size_t{rows} * share);
        check(hipMemcpyAsync(logits_.data(), head_->logits(), logits_.size() * sizeof(float), hipMemcpyDeviceToHost, stream_),
              "logits download");
        check(hipStreamSynchronize(stream_), "head sync");
        pick_.resize(2U * std::size_t{rows});
        for (unsigned r = 0; r < rows; ++r) {
            const auto row = std::span<const float>(logits_).subspan(std::size_t{r} * share, share);
            const std::uint32_t local = pair::first_argmax(row);  // strix::ernie::pair (pair_session.hpp)
            top[r] = local;
            pick_[2U * r] = row[local];  // ids < 2^24 are exact in FP32
            pick_[2U * r + 1U] = static_cast<float>(rank_ * share + local);
        }
        if (!head_split_) return;
        picks_.resize(4U * std::size_t{rows});  // rank 0's (maximum, id) rows, then rank 1's
        check(hipMemcpyAsync(join_.begin(2U * std::size_t{rows}), pick_.data(), pick_.size() * sizeof(float),
                             hipMemcpyHostToDevice, stream_), "pick upload");
        check(hipMemcpyAsync(picks_.data(), join_.swap(stream_), picks_.size() * sizeof(float), hipMemcpyDeviceToHost, stream_),
              "pick download");
        check(hipStreamSynchronize(stream_), "pick sync");
        const std::size_t peer = 2U * std::size_t{rows};
        for (unsigned r = 0; r < rows; ++r)
            top[r] = static_cast<std::uint32_t>(picks_[2U * r] >= picks_[peer + 2U * r] ? picks_[2U * r + 1U]
                                                                                         : picks_[peer + 2U * r + 1U]);
    }

    void embed_upload(std::span<const std::uint32_t> ids) {
        const auto rows = static_cast<unsigned>(ids.size());
        for (unsigned r = 0; r < rows; ++r) {
            const auto row = std::span(host_rows_).subspan(std::size_t{r} * kFlat, kFlat);
            w_.host().read(draft_tensors::embedding, row.first(kHidden), std::size_t{ids[r]} * kHidden);
            for (unsigned st = 1; st < kStreams; ++st)
                std::memcpy(row.data() + std::size_t{st} * kHidden, row.data(), kHidden * sizeof(float));
        }
        check(hipMemcpyAsync(forward_->streams(), host_rows_.data(), std::size_t{rows} * kFlat * sizeof(float),
                             hipMemcpyHostToDevice, stream_), "embed upload");
    }

    unsigned rank_;
    hipStream_t stream_ = nullptr;
    bool wide_prefill_;
    bool score_rows_ = false;
    bool head_split_;  // the lm_head by vocabulary halves (see the constructor)
    unsigned prefill_rows_;  // widest prompt step of the wide prefill (whole attention pieces)
    Weights w_;
    float* wire_ = nullptr;
    std::uint16_t* wire_bf16_ = nullptr;
    std::uint32_t* wire_i8_ = nullptr;
    unsigned* wire_error_ = nullptr;
    bool int8_wire_ = false;
    PrefillStats prefill_;
    StepClock* prefill_clock_ = nullptr;
    unsigned last_prompt_row_ = 0;
    xport::tp_rows_join::RowsJoin join_;
    FfnTp ffn_{};
    std::unique_ptr<RankForward> forward_;
    std::unique_ptr<Head> head_;
    std::unique_ptr<core::HeadReadback> readback_;
    std::vector<float> host_rows_, logits_;
    std::vector<float> pick_;   // this rank's (maximum, id) per row
    std::vector<float> picks_;  // rank 0's rows then rank 1's (maximum, id)
    RankForward::Observer observer_;  // the drafter's taps (empty: none)
};

}  // namespace strix::ernie::device
