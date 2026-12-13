#pragma once
// Gemma4 / Nemotron Bolt E4B binding of the shared draft multipliers (strix/spec/draft/draft_multipliers.hpp) and of
// the shared paged KV switch (strix/paged_levers.hpp). This engine's drafter is a DraftSession, not a ChainDrafter,
// so the thin adapter here is a DraftSession decorator around the model's DFlash arm that calls the shared gear and
// the shared paged lookup stream; nothing of either mechanism lives in this directory.
//
//   STRIX_BLOCK_DRAFT_BURST=1     the burst gear bounds the window a DFlash pass is asked for. The drafter is a
//                                 block of 8 (g4-dflash-v1.1), so the gear moves between B4 (3 drafts) and B8 (7); B16
//                                 is bounded by the block.
//   STRIX_PAGED_TRIGRAM_LOOKUP=1  the paged-history trigram lookup proposes first; DFlash serves the rounds it does not
//                                 match. The history is the stream's committed rows (the tokens stage_rows reports).
//   STRIX_PAGED_KV_MODE           this engine's decode attention reads its own contiguous KV: a bound mode is refused
//                                 by name (require_paged_kv).
// FAST and TURBO admit the two draft multipliers; every other profile declines them by name (strix-decline/v1). With
// the switches unset multiplier_factory returns the inner factory itself: the incumbent path, pointer for pointer.
// Drafts only: the target transaction verifies every row, so greedy ids equal the run without them.
//
// The enqueued cohort proposal (enqueue_proposal / enqueue_model_proposal / finish_proposal: a native round submitted
// before the lane waits, the shared cohort decoder's round at several live lanes) is decorated as the scalar offers
// are: the gear bounds the room the inner session is asked for and, on the hybrid offer, a paged-history match is the
// lane's reply without a drafter pass (the model-only offer keeps the model). Not decorated: the array forms propose
// / propose_window, which have no channel for a shorter window. Those rounds pass through and the gear ignores them.
#include "gemma4/dflash/dflash.hpp"
#include "gemma4/engine/coordinator.hpp"
#include "strix/family_unbound_levers.hpp"
#include "strix/paged_levers.hpp"
#include "strix/spec/draft/draft_multipliers.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::gemma4::engine::multipliers {

inline constexpr std::string_view kFamily = "nemotron-3.5-bolt-e4b";
inline constexpr paged_levers::FamilyRoute kPagedKvRoute{"gemma4 decode attention", false};

// Launch-time check of STRIX_PAGED_KV_MODE for this engine: the form to bind (off when unset), else the named refusal.
inline session::paged_kv::ModePolicy require_paged_kv(profile::Name tier,
    const paged_levers::KvPolicy& policy = paged_levers::kv_policy()) {
    return paged_levers::require_family_kv(policy, tier, false, kPagedKvRoute);
}

// The single-device loader owns a pack it checked, including auto discovery.
// Routes without that binding must still refuse an explicit pack by name.
// The paged KV switch and the draft multipliers are this file's own bindings.
inline constexpr family_unbound::Route kUnboundLevers{kFamily, "gemma4 forward", true, false, true, true, nullptr};
inline void require_unbound_levers(profile::Name tier, std::ostream& log,
    const family_unbound::Lookup& env = family_unbound::process_env(), bool checked_pack = false) {
    auto route = kUnboundLevers;
    route.rot_lut_pack = checked_pack;
    family_unbound::require(route, env, tier, false, log);
}

// What a run admitted, resolved once at startup (the declines are recorded there).
struct Plan {
    bool burst = false, lookup = false;
    std::uint32_t block = dflash::block;             // rows of the DFlash block
    std::uint32_t context = dflash::position_limit;  // positions a stream may reach
    [[nodiscard]] bool active() const noexcept { return burst || lookup; }
};

[[nodiscard]] inline spec::multipliers::Request request(profile::Name tier, std::string_view route) {
    spec::multipliers::Request out;
    out.family = kFamily;
    out.route = route;
    out.tier = tier;
    out.drafter_block = dflash::block;
    out.context_tokens = dflash::position_limit;
    out.verify_rows = dflash::block;
    return out.with_environment();
}
[[nodiscard]] inline Plan resolve(const spec::multipliers::Request& asked, std::ostream& log) {
    const spec::multipliers::DraftMultipliers resolved(asked, log);
    Plan plan;
    plan.burst = resolved.burst_admission() == spec::multipliers::BurstAdmission::on;
    plan.lookup = resolved.lookup_admission() == ::strix::lookup::paged_engine::Admission::on;
    plan.block = asked.drafter_block;
    plan.context = asked.context_tokens;
    return plan;
}

class MultiplierSession final : public DraftSession {
public:
    MultiplierSession(std::unique_ptr<DraftSession> inner, const Plan& plan) : inner_(std::move(inner)), plan_(plan) {
        if (plan.burst) gear_.emplace(plan.block);
        if (plan.lookup) stream_ = std::make_unique<spec::multipliers::PagedLookupStream>(plan.context, plan.block);
    }

    std::array<std::uint32_t, 7> propose(std::uint32_t anchor, std::uint64_t position) override {
        ours_ = false;
        return inner_->propose(anchor, position);
    }
    std::array<std::uint32_t, 7> propose_window(std::uint32_t anchor, std::uint64_t position, std::uint32_t k) override {
        ours_ = false;
        return inner_->propose_window(anchor, position, k);
    }
    Confident propose_admitted(std::uint32_t anchor, std::uint64_t position, std::uint32_t k, bool forced) override {
        const auto depth = begin(k);
        if (auto copy = from_lookup(anchor, position, depth)) return *copy;
        return inner_->propose_admitted(anchor, position, depth, forced);
    }
    Confident propose_confident(std::uint32_t anchor, std::uint64_t position, std::uint32_t kmax,
                                const ConfidenceConfig& config) override {
        const auto depth = begin(kmax);
        if (auto copy = from_lookup(anchor, position, depth)) return *copy;
        return inner_->propose_confident(anchor, position, depth, config);
    }
    bool enqueue_proposal(const strix::serve::CohortProposal& lane) override { return enqueue(lane, false); }
    bool enqueue_model_proposal(const strix::serve::CohortProposal& lane) override { return enqueue(lane, true); }
    RoundProposal finish_proposal() override {
        if (auto copy = std::exchange(queued_copy_, std::nullopt)) return {*copy, 0.0};
        return inner_->finish_proposal();
    }

    void attach(StreamState& state) override { inner_->attach(state); }
    [[nodiscard]] HiddenDemand hidden_demand() const override { return inner_->hidden_demand(); }
    [[nodiscard]] bool wants_taps() const override { return inner_->wants_taps(); }
    [[nodiscard]] spec::TapRequest prompt_taps() const override { return inner_->prompt_taps(); }
    void stage_prompt(const spec::PromptGroup& group) override {
        inner_->stage_prompt(group);
        remember(group.next, group.positions);
    }
    [[nodiscard]] bool multi_stream_candidate() const override { return inner_->multi_stream_candidate(); }
    [[nodiscard]] bool confidence_capable() const override { return inner_->confidence_capable(); }
    [[nodiscard]] ConfidenceConfig resolve_confidence(const ConfidenceConfig& config) const override {
        return inner_->resolve_confidence(config);
    }
    [[nodiscard]] bool can_seed_prompt() const override { return inner_->can_seed_prompt(); }
    bool seed(std::span<const std::uint32_t> tokens, std::span<const float> hidden) override {
        if (!inner_->seed(tokens, hidden)) return false;
        if (gear_) gear_->reset();
        if (stream_) {
            stream_->reset();
            stream_->feed(tokens, 0U);
        }
        return true;
    }
    void append(std::span<const float> taps, std::span<const std::uint64_t> positions) override {
        inner_->append(taps, positions);
    }
    void stage_rows(std::span<const float> taps, std::span<const float> hidden, std::span<const std::uint32_t> next,
                    std::span<const std::uint64_t> positions) override {
        inner_->stage_rows(taps, hidden, next, positions);
        remember(next, positions);
    }
    void remember(std::span<const std::uint32_t> next, std::span<const std::uint64_t> positions) {
        staged_.assign(next.begin(), next.end());
        staged_position_ = positions.empty() ? 0U : positions.front() + 1U;
    }
    void stage(std::span<const float> taps, std::span<const std::uint64_t> positions) override {
        inner_->stage(taps, positions);
    }
    void publish() override {
        inner_->publish();
        if (staged_.empty()) return;
        if (ours_) {
            if (gear_) gear_->settle(static_cast<std::uint32_t>(staged_.size()));
            if (stream_ && served_) static_cast<void>(stream_->note_emitted(staged_));
        }
        if (stream_) stream_->feed(staged_, staged_position_);
        staged_.clear();
        ours_ = served_ = false;
    }
    void discard() noexcept override {
        inner_->discard();
        staged_.clear();
        queued_copy_.reset();
        if (gear_) gear_->cancel();
        ours_ = served_ = false;
    }
    void report(strix::serve::Json& receipt) const override {
        inner_->report(receipt);
        strix::serve::Json detail{strix::serve::Json::Object{}};
        if (gear_) {
            const auto& s = gear_->stats();
            detail.set("burst_rounds", s.rounds);
            detail.set("burst_clamped", s.clamped);
            detail.set("burst_block", std::uint64_t{gear_->block()});
        }
        if (stream_) {
            const auto& s = stream_->stats();
            detail.set("lookup_rounds", s.rounds);
            detail.set("lookup_hits", s.lane_hits);
            detail.set("lookup_proposed", s.proposed);
            detail.set("lookup_accepted", s.accepted);
            detail.set("lookup_identity", std::string(::strix::lookup::device_paged_lookup_identity));
        }
        receipt.set("draft_multipliers", detail);
    }
    std::unique_ptr<DraftSession> clone(StreamState& state) const override {
        auto inner = inner_->clone(state);
        if (!inner) return nullptr;
        auto copy = std::make_unique<MultiplierSession>(std::move(inner), Plan{});
        copy->plan_ = plan_;
        copy->gear_ = gear_;
        if (stream_) copy->stream_ = stream_->clone();
        copy->staged_ = staged_;
        copy->staged_position_ = staged_position_;
        copy->ours_ = ours_;
        copy->served_ = false;  // a proposal in flight is not part of a checkpoint
        return copy;
    }

    [[nodiscard]] const spec::multipliers::BurstGearbox* gear() const noexcept { return gear_ ? &*gear_ : nullptr; }
    [[nodiscard]] const spec::multipliers::PagedLookupStream* stream() const noexcept { return stream_.get(); }

private:
    // The depth of this pass (the gear's when bound) and the mark that the round is this session's.
    std::uint32_t begin(std::uint32_t k) {
        ours_ = true;
        served_ = false;
        return gear_ && k != 0U ? gear_->draft(k) : k;
    }
    // A round offer: the gear's room, then the lookup's copy (hybrid offers only) or the inner session's queue. An
    // offer the inner session declines is not this session's round (the caller falls back to the scalar offer).
    bool enqueue(const strix::serve::CohortProposal& lane, bool model_only) {
        queued_copy_.reset();
        auto bounded = lane;
        bounded.room = begin(lane.room);
        if (!model_only && lane.output == strix::serve::CohortOutput::greedy) {
            if (auto copy = from_lookup(lane.pending, lane.position, bounded.room)) {
                queued_copy_ = std::move(copy);
                return true;
            }
        }
        const bool queued = bounded.room != 0U &&
            (model_only ? inner_->enqueue_model_proposal(bounded) : inner_->enqueue_proposal(bounded));
        if (!queued) {
            if (gear_) gear_->cancel();
            ours_ = false;
        }
        return queued;
    }
    std::optional<Confident> from_lookup(std::uint32_t anchor, std::uint64_t position, std::uint32_t depth) {
        if (!stream_ || depth == 0U) return std::nullopt;
        const auto copy = stream_->propose(anchor, position, std::min(depth, dflash::max_drafts));
        if (copy.empty()) return std::nullopt;
        Confident out{{}, 0, 0, false};
        std::copy(copy.begin(), copy.end(), out.tokens.begin());
        out.window = out.drafted = static_cast<std::uint32_t>(copy.size());
        served_ = true;
        return out;
    }

    std::unique_ptr<DraftSession> inner_;
    Plan plan_;
    std::optional<spec::multipliers::BurstGearbox> gear_;
    std::unique_ptr<spec::multipliers::PagedLookupStream> stream_;
    std::vector<std::uint32_t> staged_;
    std::uint64_t staged_position_ = 0;
    std::optional<Confident> queued_copy_;  // a round offer the lookup answered (finish_proposal returns it)
    bool ours_ = false, served_ = false;
};

// The DFlash arm with the admitted multipliers around it; the inner factory itself when nothing is admitted.
[[nodiscard]] inline DraftFactory multiplier_factory(DraftFactory inner, const Plan& plan) {
    if (!inner || !plan.active()) return inner;
    return [inner = std::move(inner), plan]() -> std::unique_ptr<DraftSession> {
        auto session = inner();
        if (!session) return nullptr;
        return std::make_unique<MultiplierSession>(std::move(session), plan);
    };
}

}  // namespace strix::gemma4::engine::multipliers
