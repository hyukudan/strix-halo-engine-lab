#pragma once
// ERNIE tensor-parallel pair behind the shared HTTP cohort (model adapter): one resident lane. Rank 0 binds this slot
// provider to serve::FixedKvCohort (the resolver of the layer pair: cohort_config, PairDraft); every request is the
// native TP request of tp_speculation.hpp (TpSlot on rank 0, tp_follow on rank 1), framed by the lead-only prompt
// contract of pair_session.hpp (send_tp_prompt / receive_tp_prompt, lead_done at shutdown). The pair holds one KV
// history, so the provider serves exactly one lane; more lanes stay on the layer pair.
// Host: the pair's host channel (send / receive, optionally abort). Device: the TP device of tp_speculation.hpp.

#include "strix/ernie/tp_speculation.hpp"

#include <atomic>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::ernie::pair {

template <class Device, class Host>
class TpServeSlots {
public:
    // scores: the device holds the whole vocabulary on this rank (sampled and final-score requests are served).
    TpServeSlots(Device& device, Host& host, spec::pair_round::Exchange exchange, FollowerDraft draft,
                 std::string mode, std::uint32_t context, bool scores)
        : device_(device), host_(host), exchange_(std::move(exchange)), draft_(std::move(draft)), mode_(std::move(mode)),
          context_(context), scores_(scores) {}
    TpServeSlots(const TpServeSlots&) = delete;
    TpServeSlots& operator=(const TpServeSlots&) = delete;
    ~TpServeSlots() {
        if (failed_) return;
        try {
            close();
            lead_done(host_);
        } catch (const std::exception&) {}  // the follower already left its loop
    }

    [[nodiscard]] std::string_view mode() const { return mode_; }
    [[nodiscard]] std::uint64_t requests() const { return chats_; }
    // Readiness of the pair: false from the first failed step (or abort) on. A failed step leaves the two ranks at
    // different rows and the link aborted, so the provider never recovers; the service reports it on /health so a
    // router stops placing requests here. Safe from any thread.
    [[nodiscard]] bool healthy() const noexcept { return !failed_.load(std::memory_order_acquire); }
    void allocate_slots(std::uint32_t slots) const {
        if (slots != 1U) throw std::logic_error("ernie tp serve: the tensor pair serves one lane");
    }
    [[nodiscard]] std::uint32_t max_slot_window() const { return kVerifyRows; }
    [[nodiscard]] std::uint32_t max_slot_window(std::uint32_t lane) const {
        return slot_ ? slot_->max_slot_window(lane) : kVerifyRows;
    }
    [[nodiscard]] bool model_ready(std::uint32_t) const { return slot_ && slot_->model_ready(); }
    [[nodiscard]] bool final_logits_supported() const { return scores_; }
    [[nodiscard]] std::uint32_t logit_width() const { return static_cast<std::uint32_t>(draft_data::dims::vocab); }
    [[nodiscard]] static constexpr const char* prefill_group_refusal() noexcept { return "ernie-tp-single-prompt-executor"; }

    // Per-request score policy, as on the layer pair: 0 = ids, 1 = final scores, 2 = sampled window scores.
    void bind_slot(std::uint32_t lane, std::uint64_t, std::span<const std::uint32_t> traits) {
        check_lane(lane);
        if (traits.size() > 1U || (!traits.empty() && traits.front() > 2U))
            throw std::logic_error("ernie tp serve: invalid score policy");
        if (slot_) throw std::logic_error("ernie tp serve: rebinding an open slot");
        scored_ = traits.empty() || traits.front() != 0U;
        if (scored_ && !scores_) throw std::invalid_argument("ernie tp serve: score rows need the whole head on rank 0");
    }

    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> prompt, bool first) {
        if (failed_) throw std::runtime_error("ernie tp serve: pair link aborted");
        check_lane(lane);
        if (!first) throw std::logic_error("ernie tp serve: the prompt runs as one call");
        if (prompt.empty() || prompt.size() >= context_) throw std::invalid_argument("ernie tp serve: prompt outside the context");
        return guarded([&] {
            close();  // a request the cohort did not release
            const bool model = mode_ == "auto" || mode_ == dspark_declaration.id;
            slot_.emplace(device_, exchange_, draft_, model, scored_ && scores_);
            const auto rows = static_cast<std::uint32_t>(prompt.size());
            send_tp_prompt(host_, static_cast<unsigned>(chats_), prompt, context_ - rows);  // rank 1 runs the same prompt
            ++chats_;
            return slot_->prefill_slot_first(0U, prompt, true);
        });
    }
    void stage_slot_window(std::uint32_t lane, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top,
                           bool read_scores = false) {
        check_lane(lane);
        guarded([&] { open().stage_slot_window(0U, ids, top, read_scores); return 0U; });
    }
    void commit_slot_window(std::uint32_t lane, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        check_lane(lane);
        guarded([&] { open().commit_slot_window(0U, ids, keep); return 0U; });
    }
    void decode_slots(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        if (lanes.size() != 1U) throw std::logic_error("ernie tp serve: a decode step is one lane");
        check_lane(lanes.front());
        guarded([&] { open().decode_slots(lanes, ids, top); return 0U; });
    }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const { open().read_slot_logits(row, out); }
    void read_slot_window_logits(std::uint32_t lane, std::uint32_t row, std::span<float> out) const {
        check_lane(lane);
        open().read_slot_window_logits(lane, row, out);
    }
    void release_slot(std::uint32_t lane) {
        check_lane(lane);
        if (failed_) {
            slot_.reset();
            return;
        }
        guarded([&] { close(); return 0U; });
    }
    void set_live(std::uint32_t, bool live) {
        if (slot_) slot_->set_live(live);
    }
    void propose(std::uint32_t, std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& out) {
        open().propose(anchor, depth, out);
    }
    void abort() {
        if (failed_.exchange(true, std::memory_order_acq_rel)) return;
        if constexpr (requires { host_.abort("ernie tp serve cohort stopped"); }) host_.abort("ernie tp serve cohort stopped");
    }

private:
    using Slot = TpSlot<Device>;
    static void check_lane(std::uint32_t lane) {
        if (lane != 0U) throw std::logic_error("ernie tp serve: the tensor pair serves lane 0");
    }
    Slot& open() {
        if (failed_) throw std::runtime_error("ernie tp serve: pair link aborted");
        if (!slot_) throw std::logic_error("ernie tp serve: window before the prompt");
        return *slot_;
    }
    const Slot& open() const {
        if (failed_ || !scored_ || !slot_) throw std::logic_error("ernie tp serve: no current scores");
        return *slot_;
    }
    void close() {  // the end message of the open request: rank 1 checks the position and waits for the next prompt
        if (slot_) slot_->release_slot(0U);
        slot_.reset();
    }
    // A failed pair step leaves the two ranks at different rows: the pair stops (rank 1 sees the transport's error).
    template <class Step>
    auto guarded(Step&& step) {
        try {
            return step();
        } catch (...) {
            slot_.reset();
            abort();
            throw;
        }
    }

    Device& device_;
    Host& host_;
    spec::pair_round::Exchange exchange_;
    FollowerDraft draft_;
    std::string mode_;
    std::uint32_t context_;
    bool scores_, scored_ = false;
    std::atomic<bool> failed_{false};  // the owner thread writes, /health reads (healthy)
    std::uint64_t chats_ = 0;
    std::optional<Slot> slot_;
};

// Rank 1 of the served TP pair: every prompt the lead frames, then its rounds, until the lead's done header.
template <class Device, class Host>
std::uint64_t tp_serve_follow(Device& device, Host& host, const spec::pair_round::Exchange& exchange, std::uint32_t context) {
    std::vector<std::uint32_t> prompt;
    for (std::uint64_t chat = 0;; ++chat) {
        unsigned budget = 0;
        if (!receive_tp_prompt(host, static_cast<unsigned>(chat), context, prompt, budget)) return chat;
        (void)tp_follow(device, exchange, prompt);
    }
}

}  // namespace strix::ernie::pair
