#pragma once
// ERNIE tensor-parallel pair decode with the drafter (model adapter): the shared cohort (serve::FixedKvCohort + the lone-
// lane speculator, the same resolver as the layer-cut pair: cohort_config, PairDraft) on rank 0, over the shared
// speculative pair round (strix/spec/verify/pair_round.hpp): rank 0 drafts (DSpark taps on rank 0: every layer runs on both
// ranks, so the taps are the one-rank rows) and every verify / commit also runs on rank 1 (pair_follow), so both ranks run
// the identical sequence of TP passes. The prompt runs on both ranks before the rounds (TpRank::step on the same ids: its
// joins pair the ranks). The drafts decide which rows are verified, never an id: EXACT (the ids of plain greedy decode).
// Device (both ranks): reset(), step(prompt, position, phase) -> greedy id after the last row, step_rows(ids, position, top)
// (one verify window, the greedy id after every row), rewind(position), read_embedding(id, row).

#include "strix/ernie/pair_speculation.hpp"
#include "strix/spec/verify/pair_round.hpp"
#include "strix/receipt/token_witness.hpp"

#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::ernie::pair {

// The verify target of one request on one rank: verify = one TP window at the committed position, commit = keep a prefix.
template <class Device>
class TpTarget final : public spec::VerifyTarget {
public:
    explicit TpTarget(Device& device, std::uint32_t position, receipt::TargetWitness* witness = nullptr)
        : device_(device), position_(position), witness_(witness) {}
    void verify(std::span<const std::uint32_t> tokens, std::vector<std::uint32_t>& greedy) override {
        if (rows_ != 0U) throw std::logic_error("ernie tp: unresolved verify");
        if (tokens.empty() || tokens.size() > verify_room(position_))
            throw std::logic_error("ernie tp: verify outside compressor group");
        greedy.resize(tokens.size());
        device_.step_rows(tokens, position_, greedy);
        if (witness_) witness_->verify(tokens, greedy);
        rows_ = static_cast<std::uint32_t>(tokens.size());
    }
    void commit(std::uint32_t k) override {
        if (rows_ == 0U || k > rows_) throw std::logic_error("ernie tp: commit outside the last verify");
        if (k < rows_) device_.rewind(position_ + k);
        if (witness_) witness_->commit(k);
        position_ += k;
        rows_ = 0;
    }
    [[nodiscard]] std::uint32_t position() const { return position_; }
    [[nodiscard]] std::uint32_t staged() const { return rows_; }

private:
    Device& device_;
    std::uint32_t position_ = 0, rows_ = 0;
    receipt::TargetWitness* witness_;
};

// Rank 0's resident slot of the shared cohort (the PairSlot interface): the prompt on the TP pair, then every window
// through the pair round leader (its rows go to rank 1 first). The drafter hooks run here (FollowerDraft of the binding).
template <class Device>
class TpSlot {
public:
    TpSlot(Device& device, spec::pair_round::Exchange exchange, FollowerDraft draft, bool model, bool sampled = false,
           receipt::TargetWitness* witness = nullptr)
        : device_(device), exchange_(std::move(exchange)), draft_(std::move(draft)), model_requested_(model),
          sampled_(sampled), witness_(witness) {
        if constexpr (requires { device_.request_scores(sampled); }) device_.request_scores(sampled);
        else if (sampled) throw std::invalid_argument("ERNIE TP: this target cannot score sampled rows");
    }

    void allocate_slots(std::uint32_t) {}
    [[nodiscard]] std::uint32_t max_slot_window() const { return kVerifyRows; }
    [[nodiscard]] std::uint32_t max_slot_window(std::uint32_t) const { return target_ ? verify_room(target_->position()) : 1U; }
    [[nodiscard]] bool model_ready() const { return model_ready_ && live_; }

    std::uint32_t prefill_slot_first(std::uint32_t, std::span<const std::uint32_t> prompt, bool first) {
        if (!first) throw std::logic_error("ernie tp: the prompt runs as one call");
        if (lead_) throw std::logic_error("ernie tp: one request per slot");
        device_.reset();
        const auto rows = static_cast<std::uint32_t>(prompt.size());
        // The drafter observes the prompt rows (its taps), so it starts before the prompt runs.
        model_ready_ = model_requested_ && draft_.start && draft_.start(rows);
        live_ = model_ready_;
        const std::uint32_t id = device_.step(prompt, 0U, exec::Phase::prefill);
        score_rows_ = sampled_ ? 1U : 0U;
        if (witness_) witness_->prefill(prompt, id);
        // Commit the captured prompt taps before the first proposal at this frontier, as on the layer-cut follower.
        if (live_ && draft_.keep) draft_.keep(0U, rows);
        target_ = std::make_unique<TpTarget<Device>>(device_, rows, witness_);
        lead_ = std::make_unique<spec::pair_round::PairVerifyLeader>(*target_, exchange_,
                                                                     [this] { return std::uint64_t{target_->position()}; });
        return id;
    }
    void stage_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top,
                           bool read_scores = false) {
        if (read_scores && !sampled_) throw std::logic_error("ERNIE TP: scored verify was not requested");
        if (ids.size() != top.size()) throw std::logic_error("ernie tp: verify ids and top differ");
        score_rows_ = 0U;
        lead().verify(ids, greedy_);
        if (sampled_) score_rows_ = target_->staged();
        std::copy(greedy_.begin(), greedy_.end(), top.begin());
    }
    void commit_slot_window(std::uint32_t, std::span<const std::uint32_t>, std::uint32_t keep) {
        auto& leader = lead();
        const std::uint32_t position = target_->position();
        if (keep < target_->staged()) score_rows_ = 0U;
        leader.commit(keep);
        if (live_ && draft_.keep) draft_.keep(position, keep);
    }
    void decode_slots(std::span<const std::uint32_t>, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        if (ids.size() != 1U || top.size() != 1U) throw std::logic_error("ernie tp: a decode step is one row");
        stage_slot_window(0U, ids, top);
        commit_slot_window(0U, ids, 1U);
    }
    [[nodiscard]] bool final_logits_supported() const { return sampled_; }
    [[nodiscard]] std::uint32_t logit_width() const { return static_cast<std::uint32_t>(draft_data::dims::vocab); }
    void read_slot_logits(std::uint32_t row, std::span<float> output) const {
        if (row >= score_rows_) throw std::logic_error("ERNIE TP: no current score row");
        if constexpr (requires { device_.read_scores(row, output); }) device_.read_scores(row, output);
        else throw std::logic_error("ERNIE TP: sampled logits unavailable");
    }
    void read_slot_window_logits(std::uint32_t, std::uint32_t row, std::span<float> output) const {
        read_slot_logits(row, output);
    }
    // The shared selector retired the model arm: stop feeding the drafter for this request (once).
    void set_live(bool live) {
        if (live || !live_) return;
        if (draft_.live) draft_.live(false);
        live_ = false;
    }
    void release_slot(std::uint32_t) {
        if (lead_ && target_->staged()) commit_slot_window(0U, {}, 0U);
        score_rows_ = 0U;
        if (lead_) lead_->finish();  // the end message: rank 1 checks the position and leaves pair_follow
        lead_.reset();
        target_.reset();
    }
    void abort() {}  // rank 1 fails on its next round with the transport's error
    void propose(std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& out) {
        constexpr auto width = static_cast<std::size_t>(draft_data::dims::hidden);
        std::vector<float> embedding(width * (send_noise_ ? 2U : 1U));
        device_.read_embedding(anchor, std::span(embedding).first(width));
        if (send_noise_) {
            device_.read_embedding(dspark_declaration.noise_token, std::span(embedding).last(width));
            send_noise_ = false;
        }
        out.resize(depth);
        draft_.propose(embedding, anchor, target_->position(), out);
    }

private:
    spec::pair_round::PairVerifyLeader& lead() {
        if (!lead_) throw std::logic_error("ernie tp: window before the prompt");
        return *lead_;
    }
    Device& device_;
    spec::pair_round::Exchange exchange_;
    FollowerDraft draft_;
    bool model_requested_, sampled_, model_ready_ = false, live_ = false, send_noise_ = true;
    std::unique_ptr<TpTarget<Device>> target_;
    std::unique_ptr<spec::pair_round::PairVerifyLeader> lead_;
    std::vector<std::uint32_t> greedy_;
    std::uint32_t score_rows_ = 0;
    receipt::TargetWitness* witness_;
};

// Rank 0: one request on the TP pair through the shared cohort (the layer-cut pair's resolver: cohort_config). mode "off"
// or depth 0: plain greedy rounds of one row. Rank 1 runs tp_follow() on the same prompt at the same time.
template <class Device>
LeadResult tp_generate(Device& device, spec::pair_round::Exchange exchange, FollowerDraft draft, const LeadRequest& request,
                       std::string_view mode = draft_data::drafter::policy::default_arm, std::uint32_t depth = kVerifyRows - 1U,
                       receipt::TargetWitness* witness = nullptr) {
    const auto context = std::min(request.context, kContextMax);
    if (request.sample || request.prompt.empty() || request.prompt.size() >= context || request.max_tokens == 0U)
        throw std::invalid_argument("ERNIE TP: invalid generation request");
    const bool model = mode == "auto" || mode == dspark_declaration.id;
    auto slot = std::make_unique<TpSlot<Device>>(device, std::move(exchange), std::move(draft),
                                                   model, token_sampling_enabled(request.sampling), witness);
    auto* const resident = slot.get();
    serve::FixedKvCohort<TpSlot<Device>> backend(std::move(slot), context, kVerifyRows, 1U);
    backend.bind_lanes(std::make_unique<PairDraft<TpSlot<Device>>>(*resident, mode));
    serve::CohortDecoder decoder(backend, cohort_config(context, mode, depth));
    serve::CohortRequest run;
    run.prompt.assign(request.prompt.begin(), request.prompt.end());
    run.max_tokens = request.max_tokens;
    run.context_tokens = context - static_cast<std::uint32_t>(request.prompt.size());
    run.stop.assign(request.stops.begin(), request.stops.end());
    run.sampling = request.sampling;
    run.sampler_options.acceptance = SampledAcceptance::coupled;
    run.publish = request.publish;
    run.reuse = run.retain = false;
    decoder.submit(std::move(run));
    decoder.run();
    resident->release_slot(0U);  // the end message if the cohort has not released the slot (no-op after a release)
    auto results = decoder.take_finished();
    const auto& result = results.at(0);
    if (!result.error.empty()) throw std::runtime_error(result.error);
    return {static_cast<std::uint32_t>(result.ids.size()), result.first_ms - result.submit_ms,
            result.done_ms - result.submit_ms, std::string(result.finish), result.steps + 1U, result.lane_speculation};
}

// Rank 1: the same prompt on the TP pair, then the leader's verify / commit rounds until its end message.
template <class Device>
spec::pair_round::FollowResult tp_follow(Device& device, spec::pair_round::Exchange exchange,
                                         std::span<const std::uint32_t> prompt, receipt::TargetWitness* witness = nullptr) {
    device.reset();
    const auto pick = device.step(prompt, 0U, exec::Phase::prefill);
    if (witness) witness->prefill(prompt, pick);
    TpTarget<Device> target(device, static_cast<std::uint32_t>(prompt.size()), witness);
    return spec::pair_round::pair_follow(target, std::move(exchange), [&target] { return std::uint64_t{target.position()}; });
}

}  // namespace strix::ernie::pair
