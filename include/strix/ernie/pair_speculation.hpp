#pragma once

#include "strix/ernie/pair_session.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"

namespace strix::ernie::pair {

// One resident pair slot. The shared cohort owns verify/commit and drives LaneSpeculator.
template <class Device, class Link>
class PairSlot {
public:
    PairSlot(Device& device, Link& link, const LeadRequest& request, bool model)
        : device_(device), link_(link), request_(request), model_requested_(model) {}

    void allocate_slots(std::uint32_t) {}
    [[nodiscard]] std::uint32_t max_slot_window() const { return kVerifyRows; }
    [[nodiscard]] std::uint32_t max_slot_window(std::uint32_t) const { return verify_room(position_); }
    [[nodiscard]] bool model_ready() const { return model_ready_; }

    std::uint32_t prefill_slot_first(std::uint32_t, std::span<const std::uint32_t> prompt, bool first) {
        if (!first) throw std::logic_error("ernie pair: prompt must use the layer pipeline as one call");
        device_.reset();
        position_ = static_cast<std::uint32_t>(prompt.size());
        const auto limit = std::min(request_.max_tokens, request_.context - position_);
        const auto flags = kSpeculate | (model_requested_ ? kModel : 0U);
        started_ = true;
        send_value(link_, RequestHeader{kRequestProtocol, position_, limit, request_.chat, flags, request_.window});
        link_.send(std::as_bytes(prompt));
        (void)prefill_prompt(device_, link_, 0U, prompt, request_.window, request_.chat);
        std::uint32_t id = 0;
        receive_value(link_, id);
        if (model_requested_) {
            std::uint32_t ready = 0;
            receive_value(link_, ready);
            model_ready_ = ready != 0U;
        }
        opened_ = true;
        return id;
    }

    void stage_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        if (ids.empty() || ids.size() != top.size() || ids.size() > verify_room(position_))
            throw std::logic_error("ernie pair: verify outside compressor group");
        send_value(link_, WindowCommand{WindowOp::verify, static_cast<std::uint32_t>(ids.size())});
        // The window in one forward: the rank's rows are batch invariant (bits of every row = the serial one-row step).
        const auto rows = static_cast<unsigned>(ids.size());
        const auto seam = device_.lead_rows(ids, StepInfo{request_.chat, position_, rows, false});
        if (seam.size() != std::size_t{rows} * kFlatFloats) throw std::logic_error("ernie pair: wrong verify seam size");
        link_.send(std::as_bytes(seam));
        link_.receive(std::as_writable_bytes(top));
    }
    void commit_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        if (keep < ids.size()) device_.rewind(position_ + keep);
        send_value(link_, WindowCommand{WindowOp::commit, keep});
        position_ += keep;
    }
    void decode_slots(std::span<const std::uint32_t>, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        stage_slot_window(0U, ids, top);
        commit_slot_window(0U, ids, 1U);
    }
    void release_slot(std::uint32_t) {
        if (!opened_) return;
        send_value(link_, WindowCommand{WindowOp::end, 0U});
        opened_ = started_ = false;
    }
    void abort() {
        if constexpr (requires { link_.abort(std::string{}); }) {
            if (started_) link_.abort("ernie pair verify stopped");
        }
    }
    void propose(std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& out) {
        constexpr auto width = static_cast<std::size_t>(draft_data::dims::hidden);
        std::vector<float> embedding(width * (send_noise_ ? 2U : 1U));
        device_.read_embedding(anchor, std::span(embedding).first(width));
        if (send_noise_) {
            device_.read_embedding(dspark_declaration.noise_token, std::span(embedding).last(width));
            send_noise_ = false;
        }
        send_value(link_, WindowCommand{WindowOp::propose, depth, anchor});
        link_.send(std::as_bytes(std::span(embedding)));
        out.resize(depth);
        link_.receive(std::as_writable_bytes(std::span(out)));
    }

private:
    Device& device_;
    Link& link_;
    const LeadRequest& request_;
    bool model_requested_, model_ready_ = false;
    bool send_noise_ = true, started_ = false, opened_ = false;
    std::uint32_t position_ = 0;
};

template <class Slot>
class PairDraft final : public serve::FixedKvLaneBinding, private spec::ChainDrafter {
public:
    PairDraft(Slot& slot, std::string_view mode) : slot_(slot), mode_(mode) {}

    bool ready(std::uint32_t) const override { return mode_ == draft_data::speculation::lookup_arm || slot_.model_ready(); }

    spec::ChainDrafter* chain_drafter(std::uint32_t, std::uint32_t anchor, std::uint64_t position) override {
        if (!slot_.model_ready()) return nullptr;
        anchor_ = anchor;
        position_ = position;
        return this;
    }

    std::vector<spec::ChainArm> chain_arms(std::uint32_t lane, std::uint32_t anchor, std::uint64_t position) override {
        if (mode_ != "auto" || !ready(lane)) return {};
        std::vector<spec::ChainArm> arms;  // the model's preference order (speculation.arms): arm 0 starts
        for (const auto name : draft_data::speculation::arms) {
            if (name == draft_data::speculation::lookup_arm)
                arms.push_back({.name = std::string(name),
                                .probe_max_tokens = draft_data::speculation::lookup_probe_max_tokens});
            else if (name == dspark_declaration.id)
                arms.push_back({.chain = chain_drafter(lane, anchor, position), .name = std::string(name),
                                .available = [](std::uint64_t at, std::uint32_t rows) { return rows > 1U && fits(at); },
                                .copy = false});
        }
        return arms;
    }
    void tune(spec::BlockConfig& config) const override {
        if (!slot_.model_ready()) return;
        config = spec::parallel_block_config(dspark_block_policy, draft_data::speculation::pass_prior_ms, config);
        config.copy = mode_ != dspark_declaration.id;
        config.hybrid = false;
    }
    void seed(spec::BlockDrafter& drafter) const override {
        for (std::uint32_t row = 1; row <= kVerifyRows; ++row)
            drafter.seed_verify_ms(row, static_cast<double>(draft_data::speculation::verify_prior_ms[row - 1U]));
    }

private:
    static bool fits(std::uint64_t position) {
        return position <= model::narrow<std::uint64_t>(draft_data::speculation::context_positions) -
                           dspark_declaration.block;
    }

    void draft(std::span<const std::uint32_t>, std::uint32_t depth, std::vector<std::uint32_t>& out) override {
        if (fits(position_)) slot_.propose(anchor_, depth, out);
        else out.clear();
    }
    void accept(std::span<const std::uint32_t> emitted) override {
        if (!emitted.empty()) anchor_ = emitted.back();
        position_ += emitted.size();
    }
    Slot& slot_;
    std::string_view mode_;
    std::uint32_t anchor_ = 0;
    std::uint64_t position_ = 0;
};

template <class Device, class Link>
LeadResult generate(Device& device, Link& link, const LeadRequest& request, std::string_view mode = draft_data::speculation::default_arm) {
    const auto context = std::min(request.context, kContextMax);
    if (mode == "off" || request.sample || request.prompt.empty() ||
        request.prompt.size() >= context || request.max_tokens <= 1U)
        return lead_generate(device, link, request);
    check_window(request.window);
    const bool model = mode == "auto" || mode == dspark_declaration.id;
    // The session uses the same context ceiling in the wire header and the cohort.
    auto bounded = request;
    bounded.context = context;
    auto slot = std::make_unique<PairSlot<Device, Link>>(device, link, bounded, model);
    auto* const resident = slot.get();
    serve::FixedKvCohort<PairSlot<Device, Link>> backend(std::move(slot), context, kVerifyRows, 1U);
    backend.bind_lanes(std::make_unique<PairDraft<PairSlot<Device, Link>>>(*resident, mode));
    serve::CohortConfig config;
    config.prompt_slice = context;
    config.context_draft = false;
    config.lane_speculation = {.enabled = true, .max_rows = kVerifyRows, .log = true};
    serve::CohortDecoder decoder(backend, std::move(config));
    serve::CohortRequest run;
    run.prompt.assign(request.prompt.begin(), request.prompt.end());
    run.max_tokens = request.max_tokens;
    run.context_tokens = context - static_cast<std::uint32_t>(request.prompt.size());
    run.stop.assign(request.stops.begin(), request.stops.end());
    run.publish = request.publish;
    run.reuse = run.retain = false;
    decoder.submit(std::move(run));
    try {
        decoder.run();
    } catch (...) {
        resident->abort();
        throw;
    }
    auto results = decoder.take_finished();
    const auto& result = results.at(0);
    if (!result.error.empty()) {
        resident->abort();
        throw std::runtime_error(result.error);
    }
    return {static_cast<std::uint32_t>(result.ids.size()), result.first_ms - result.submit_ms,
            result.done_ms - result.submit_ms, std::string(result.finish), result.steps + 1U, result.lane_speculation};
}

}  // namespace strix::ernie::pair
