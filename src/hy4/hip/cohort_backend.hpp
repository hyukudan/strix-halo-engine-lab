#pragma once

// Hy4 HIP binding of the shared packed slot cohort and its per-lane MTP drafts.
// Forward::forward_slots computes every row bitwise as the slot alone (hy4_hip_forward.hpp, "slots"); the engine contract
// is rows::SlotEngine (hy4_hip_rows.hpp). Declared: the verify forward's rows (rows::kMaxVerifyRows, every lane's rows of a
// round together), the prompt geometry, the widest MTP pass and the drafter arms of models/hy4-flash.toml.
// Hy4 also supplies the DFly2 forward and its single-active-slot admission check.

#include "hy4/hip/hy4_hip_forward.hpp"
#include "hy4/hip/hy4_hip_rows.hpp"
#include "hy4/hy4_speculation.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"
#include "strix/spec/lane/draft_width.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::hy4::hipbind {

// The model's declared drafter arms (models/hy4-flash.toml [speculation]): the MTP chain per lane, then lookup.
inline constexpr std::string_view kCohortArms[] = {"mtp", "lookup"};
[[nodiscard]] constexpr std::span<const std::string_view> cohort_arms() noexcept {
    return std::span<const std::string_view>(kCohortArms).subspan(draft_data::mtp ? 0U : 1U,
                                                                 (draft_data::mtp ? 1U : 0U) + (draft_data::lookup ? 1U : 0U));
}

// Extends rows::SlotEngine<Fwd> with per-slot state capture/restore (target KV,
// MTP KV, and DFly2 predecessor/selection history) plus host<->device f32 transfers
// for SlotMtpDrafts' tail hidden row.
template <class Fwd>
class RetainingSlotEngine : public rows::SlotEngine<Fwd> {
    using Base = rows::SlotEngine<Fwd>;
public:
    RetainingSlotEngine(Fwd& f, std::uint32_t prefill_cap) : Base(f, prefill_cap), forward_ref_(f) {}

    void release_slot(std::uint32_t lane) {
        if constexpr (requires { this->forward().clear_slot_image(lane); })
            this->forward().clear_slot_image(lane);
        Base::release_slot(lane);
    }

    [[nodiscard]] bool slot_state_includes_mtp() const noexcept { return true; }
    void read_f32(const float* device, std::size_t floats, float* host) {
        this->forward().read_f32(device, floats, host);
    }
    void write_f32(float* device, const float* host, std::size_t floats) {
        this->forward().write_f32(device, host, floats);
    }

    [[nodiscard]] ::strix::session::RankState capture_slot(std::uint32_t lane, std::uint32_t rows) {
        auto& f = this->forward();
        auto image = std::make_shared<std::vector<std::byte>>(f.slot_state_bytes(rows));
        f.export_slot_state(lane, rows, *image);
        return {image, image->size()};
    }
    [[nodiscard]] bool restore_slot(std::uint32_t lane, const ::strix::session::RankState& state, std::uint32_t rows) {
        auto& f = this->forward();
        const auto* image = static_cast<const std::vector<std::byte>*>(state.owner.get());
        if (!image || image->size() != f.slot_state_bytes(rows)) return false;
        // Mark the slot live in Base (for lone_slot / DFly2 admission) before restoring its state.
        Base::reset_slot(lane);
        try {
            f.import_slot_state(lane, rows, *image);
        } catch (...) {
            Base::release_slot(lane);
            throw;
        }
        return true;
    }

    [[nodiscard]] std::string slot_state_layout() const
        requires requires(const Fwd& f) { { f.slot_state_layout() } -> std::convertible_to<std::string>; } {
        return forward_ref_.slot_state_layout();
    }
    [[nodiscard]] std::vector<std::uint8_t> encode_slot_state(const ::strix::session::RankState& state) const {
        const auto* image = static_cast<const std::vector<std::byte>*>(state.owner.get());
        if (!image) throw std::invalid_argument("hy4 slot state: empty payload");
        std::vector<std::uint8_t> out(image->size());
        if (!out.empty()) std::memcpy(out.data(), image->data(), out.size());
        return out;
    }
    [[nodiscard]] ::strix::session::RankState decode_slot_state(std::span<const std::uint8_t> raw) const {
        auto image = std::make_shared<std::vector<std::byte>>(raw.size());
        if (!raw.empty()) std::memcpy(image->data(), raw.data(), raw.size());
        return {image, image->size()};
    }

private:
    const Fwd& forward_ref_;
};

// Packed proposals use the shared MTP chain. The lone-lane selector can also
// read that slot's DFly2 predecessor after prompt or packed verification.
template <class Fwd, class Engine = rows::SlotEngine<Fwd>>
class CohortDrafts : public ::strix::serve::SlotMtpDrafts<Engine, spec::EngineChainDev> {
    using Base = ::strix::serve::SlotMtpDrafts<Engine, spec::EngineChainDev>;
    struct Block {
        rows::DflyForward<Fwd, true> forward;
        spec::ParallelBlockDrafter chain;
        Block(Fwd& f, std::uint32_t lane) : forward(f, lane), chain(rows::DflySource<Fwd>::policy(0U), forward) {}
    };
public:
    CohortDrafts(Engine& engine, std::uint32_t lanes, typename Base::Declared declared)
        : Base(engine, lanes, declared), engine_(engine), blocks_(lanes) {}
    void set_drafting(bool on) {
        Base::set_drafting(on);
        enabled_ = on;
    }
    void release(std::uint32_t lane) {
        Base::release(lane);
        if (lane < blocks_.size()) blocks_[lane].reset();
    }
    bool restore_lane_state(std::uint32_t lane, const typename Base::DraftSnapshot& snap, std::uint32_t rows)
        requires Base::kDraftState {
        if (lane < blocks_.size()) blocks_[lane].reset();
        return Base::restore_lane_state(lane, snap, rows);
    }
    [[nodiscard]] std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t lane, std::uint32_t anchor) {
        auto& f = engine_.forward();
        if (!enabled_ || !f.has_dfly()) return Base::lane_chain_arms(lane, anchor);
        auto* mtp = Base::lane_chain_drafter(lane, anchor);
        const auto position = f.slot_committed(lane);
        auto& state = blocks_.at(lane);
        state = std::make_unique<Block>(f, lane);
        state->chain.start(anchor, position);
        // Keep the arm list stable across a suspend/resume. Recheck the live
        // width on every offer, including an explicit wider lane policy.
        auto block = rows::block_arm(state->chain, state->chain.policy(), rows::block_options({}),
            [this,lane](std::uint64_t p, std::uint32_t width) {
                if (!engine_.lone_slot(lane) || spec::ChainDraftWidthScope::live_lanes() > 1U) return false;
                auto& forward = engine_.forward();
                forward.bind_slot(lane);
                return forward.dfly_room(p, width);
            }, mtp != nullptr);
        if (!mtp) return {block, rows::block_lookup_fallback(block)};
        auto arms = rows::ordered_arms({mtp, "mtp"}, std::move(block), position, false);
        return {std::move(arms[0]), std::move(arms[1])};
    }
private:
    Engine& engine_;
    std::vector<std::unique_ptr<Block>> blocks_;
    bool enabled_ = true;
};

using SlotEngine = RetainingSlotEngine<Forward>;
using SlotDrafts = CohortDrafts<Forward, SlotEngine>;
using SlotCohort = ::strix::serve::PackedSlotCohort<SlotEngine, SlotDrafts>;

// The engine glue and the shared cohort over it (the shared cohort is final: held, not derived); cohort() is the
// CohortBackend the shared decoder / session drive.
class HipCohortBackend {
public:
    // prompt_rows: the widest prompt piece of one lane (the serve passes whole prompts: the lone serve's prefill, so a
    // lane's ids equal the lone run's; Forward::prefill windows inside the piece).
    HipCohortBackend(Forward& forward, std::uint32_t lanes, std::uint32_t prompt_rows, bool group_prompts = false,
                     bool wide = false)
        : engine_(forward, prompt_rows),
          cohort_(engine_, lanes, wide ? rows::serve_verify_rows(lanes) : rows::kMaxVerifyRows, forward.max_positions(),
                  SlotDrafts::Declared{wide ? std::min(rows::serve_verify_rows(lanes), Forward::kMtpPassRows)
                                           : Forward::kNextnRows, cohort_arms()}),
          round_supported_(wide && forward.supports_mtp_round()) {
        set_round_drafts(true);
        if (wide) cohort_.drafts().set_round_verify_rows(cohort_.rows_per_forward());
        const bool shared = group_prompts && forward.slot_prefill_uses_verify_rows();
        const auto solo_rows = wide ? std::max(prompt_rows, cohort_.rows_per_forward()) : prompt_rows;
        auto passes = ::strix::serve::packed_short_prompt_passes(solo_rows, rows::kMaxVerifyRows, 0U,
                                                                shared, shared && !wide);
        if (!forward.slot_prefill_uses_verify_rows()) passes.group_reason = "hy4-solo-tiled-prefill";
        cohort_.set_prompt_passes(passes);
    }
    HipCohortBackend(const HipCohortBackend&) = delete;
    HipCohortBackend& operator=(const HipCohortBackend&) = delete;

    [[nodiscard]] SlotCohort& cohort() { return cohort_; }
    [[nodiscard]] std::uint32_t lanes() const { return cohort_.lanes(); }
    void set_drafting(bool on) { cohort_.drafts().set_drafting(on); }
    void set_round_drafts(bool on, bool trace = false) {
        cohort_.drafts().set_round_drafts(on && round_supported_, trace);
    }
    [[nodiscard]] bool supports_round_drafts() const { return round_supported_; }
    [[nodiscard]] std::uint32_t prompt_rows() const { return engine_.prefill_cap(); }
    // lanes' own speculator steps or the round, chosen per live count from measured cost (CohortConfig::lane_speculation)
    [[nodiscard]] bool select_by_live() const { return lanes() > 1U; }

private:
    SlotEngine engine_;  // constructed before the shared cohort that holds a reference to it
    SlotCohort cohort_;
    const bool round_supported_;
};

}  // namespace strix::hy4::hipbind
