#pragma once
// Draft multipliers every model family binds the same way: the burst gear of a block drafter and the paged-history
// trigram lookup ahead of the neural drafter. Home: shared (strix::spec, host, backend-neutral: emitted ids only; no
// engine, checkpoint or device type).
//
// Both are proposal and scheduling policy: the target verifies every draft row, so under a greedy rule the emitted
// ids equal the run without them. Both are opt-in and default off; with the switches unset no object here is
// constructed and an engine's arms are the incumbent ones, pointer for pointer.
//
//   STRIX_BLOCK_DRAFT_BURST     0 (default) | 1: the three-gear burst controller (AsymmetricBurstController,
//                               strix/spec/verify_width_optimizer.hpp) bounds the depth of the block drafter's pass:
//                               B4 drafts 3, B8 drafts 7, B16 drafts 15, each bounded by the drafter's block. The
//                               gear moves on the rows a round emitted. FAST and TURBO admit it; EXACT, the default
//                               profile, quality and baseline runs decline it by name.
//   STRIX_PAGED_TRIGRAM_LOOKUP  0 (default) | 1 (strix/paged_levers.hpp): the paged-history trigram lookup
//                               (paged-trigram-lookup-v1) proposes first; the neural drafter serves the rounds it
//                               does not match. Same tier rule.
//
// Burst thresholds. A model's drafter policy may supply its own BurstHysteresisConfig; structural_burst_policy() is the
// policy derived from the gear sizes alone (a gear is left upward by a round that fills it), with no measured value
// of any model or machine. It is a candidate, not a qualified default.
//
// Pieces
//   BurstGearbox            one stream's gear, bounded by the drafter block
//   BurstChain              ChainDrafter decorator: clamps the depth, settles the gear on accept
//   PagedLookupStream       one stream's history over PagedLookupEngineAdapter (one slot): feed / propose
//   PagedLookupFirstChain   ChainDrafter decorator: the lookup proposal when it matches, else the inner drafter
//   DraftMultipliers        the owner an engine holds per stream: resolves both switches for the run's tier, records
//                           every decline (strix-decline/v1) and decorates the engine's arms
// An engine whose drafter is not a ChainDrafter (a family-specific session) binds BurstGearbox and PagedLookupStream
// directly from its own thin adapter.
#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/paged_levers.hpp"
#include "strix/profile/decline.hpp"
#include "strix/spec/block/block_drafter.hpp"
#include "strix/spec/lookup/paged_lookup_engine_adapter.hpp"
#include "strix/spec/selector/chain_arm.hpp"
#include "strix/spec/verify_width_optimizer.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::spec::multipliers {

// ---- the burst switch -------------------------------------------------------------------------------------------------
inline constexpr const char* kBurstEnv = "STRIX_BLOCK_DRAFT_BURST";

enum class BurstMode { off, on };

[[nodiscard]] inline BurstMode burst_mode_from(const char* value) {
    if (value == nullptr || value[0] == '\0') return BurstMode::off;
    const std::string_view text(value);
    if (text == "0") return BurstMode::off;
    if (text == "1") return BurstMode::on;
    ::strix::detail::env_reject(kBurstEnv, value, "expected 0 or 1");
}
[[nodiscard]] inline BurstMode burst_mode() {
    static const BurstMode mode = [] {
        // The flag read records the switch; the strict parse rejects anything but 0 and 1.
        static_cast<void>(envcfg::flag("STRIX_BLOCK_DRAFT_BURST", false, EnvFlagMatch::exact));
        return burst_mode_from(envcfg::lookup_unrecorded(kBurstEnv));
    }();
    return mode;
}

// The policy the gear sizes imply: B8 -> B16 when a round emits a full B8 window (the anchor and 7 drafts), B16 holds
// while a round still emits that many, B4 is entered when the smoothed emission falls under two rows and left by a
// full B4 window.
[[nodiscard]] constexpr BurstHysteresisConfig structural_burst_policy() noexcept {
    BurstHysteresisConfig policy;
    policy.b8_to_b16_promote = 8U;
    policy.b16_hold_min = 8U;
    policy.b4_enter_ema = 2.0;
    policy.b4_recover_min = 4U;
    policy.ema_alpha = 0.5;
    policy.initial_ema = 8.0;
    return policy;
}

// Fewest block rows a drafter needs for the gear to choose between two depths (B4 and B8).
inline constexpr std::uint32_t kBurstMinBlock = 5U;

enum class BurstAdmission { off, tier, selection, block, on };

[[nodiscard]] constexpr const char* burst_admission_name(BurstAdmission admission) noexcept {
    switch (admission) {
        case BurstAdmission::off: return "off";
        case BurstAdmission::tier: return "tier";
        case BurstAdmission::selection: return "selection";
        case BurstAdmission::block: return "block";
        case BurstAdmission::on: return "on";
    }
    return "off";
}
// FAST and TURBO admit the gear; a sampled selection declines it (the draft depth would enter the sampled stream);
// a drafter with fewer than kBurstMinBlock rows has one depth only.
[[nodiscard]] constexpr BurstAdmission resolve_burst(BurstMode mode, bool tier_admitted, bool greedy,
    std::uint32_t drafter_block) noexcept {
    if (mode == BurstMode::off) return BurstAdmission::off;
    if (!tier_admitted) return BurstAdmission::tier;
    if (!greedy) return BurstAdmission::selection;
    if (drafter_block < kBurstMinBlock) return BurstAdmission::block;
    return BurstAdmission::on;
}
// One rule for both multipliers (the rule of strix::paged_levers::lookup_tier_admitted).
[[nodiscard]] constexpr bool tier_admitted(profile::Name tier, bool baseline) noexcept {
    return paged_levers::lookup_tier_admitted(tier, baseline);
}

// ---- the gear of one stream ---------------------------------------------------------------------------------------------
struct BurstStats {
    std::uint64_t rounds = 0;      // rounds this drafter drafted
    std::uint64_t clamped = 0;     // rounds whose requested depth was lowered
    std::uint64_t to_b4 = 0, to_b8 = 0, to_b16 = 0;  // gear changes
};

class BurstGearbox {
public:
    explicit BurstGearbox(std::uint32_t drafter_block, const BurstHysteresisConfig& policy = structural_burst_policy())
        : drafter_block_(drafter_block), controller_(policy) {
        if (drafter_block < 2U) throw std::invalid_argument("burst gear: a block drafter has at least two rows");
    }

    [[nodiscard]] std::uint32_t drafter_block() const noexcept { return drafter_block_; }
    [[nodiscard]] BurstGear gear() const noexcept { return controller_.gear(); }
    // Rows of the gear's block, bounded by the drafter's block.
    [[nodiscard]] std::uint32_t block() const noexcept { return std::min(controller_.block_size(), drafter_block_); }
    // Proposals the next pass may draft.
    [[nodiscard]] std::uint32_t depth() const noexcept { return block() - 1U; }

    // The depth of a pass that asked for `requested` proposals; the pass is then this stream's (settle() counts it).
    [[nodiscard]] std::uint32_t draft(std::uint32_t requested) noexcept {
        const std::uint32_t allowed = std::min(requested, depth());
        ++stats_.rounds;
        if (allowed != requested) ++stats_.clamped;
        pending_ = true;
        return allowed;
    }
    // The depth draft() would return, without starting a pass.
    [[nodiscard]] std::uint32_t peek(std::uint32_t requested) const noexcept { return std::min(requested, depth()); }
    // The round emitted `emitted` rows (the accepted drafts and the target's next token). A round this stream did not
    // draft says nothing about its drafter and leaves the gear alone.
    void settle(std::uint32_t emitted) noexcept {
        if (!pending_) return;
        pending_ = false;
        if (emitted == 0U) return;  // a cancelled round
        const auto before = controller_.gear();
        const auto after = controller_.observe_round(emitted);
        if (after == before) return;
        if (after == BurstGear::b4) ++stats_.to_b4;
        else if (after == BurstGear::b8) ++stats_.to_b8;
        else ++stats_.to_b16;
    }
    // A cancelled pass (nothing verified).
    void cancel() noexcept { pending_ = false; }
    // A new sequence starts in B8.
    void reset() noexcept {
        controller_.reset();
        pending_ = false;
    }
    [[nodiscard]] const BurstStats& stats() const noexcept { return stats_; }
    [[nodiscard]] const AsymmetricBurstController& controller() const noexcept { return controller_; }

private:
    std::uint32_t drafter_block_;
    AsymmetricBurstController controller_;
    BurstStats stats_{};
    bool pending_ = false;
};

// ChainDrafter decorator: the inner drafter at the gear's depth. Everything else is the inner drafter's.
class BurstChain final : public ChainDrafter {
public:
    BurstChain(ChainDrafter& inner, BurstGearbox& gear) : inner_(inner), gear_(gear) {}

    void set_row_rule(const RowRule& rule) override { inner_.set_row_rule(rule); }
    void set_first_position(std::uint64_t position) override { inner_.set_first_position(position); }
    void draft(std::span<const std::uint32_t> prefix, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        inner_.draft(prefix, gear_.draft(k), out);
    }
    // A pre-launched verify is sized by the requested depth: a pass the gear lowers takes the read-then-verify order.
    bool draft_prelaunch(std::span<const std::uint32_t> prefix, std::uint32_t k, std::vector<std::uint32_t>& out,
                         const PrelaunchFn& launch) override {
        if (gear_.peek(k) != k) return false;
        if (!inner_.draft_prelaunch(prefix, k, out, launch)) return false;
        static_cast<void>(gear_.draft(k));
        return true;
    }
    void accept(std::span<const std::uint32_t> emitted) override {
        gear_.settle(static_cast<std::uint32_t>(emitted.size()));
        inner_.accept(emitted);
    }
    void accept_path(std::span<const std::uint32_t> emitted, std::span<const std::uint32_t> rows) override {
        gear_.settle(static_cast<std::uint32_t>(emitted.size()));
        inner_.accept_path(emitted, rows);
    }
    [[nodiscard]] bool defer_draft() noexcept override { return inner_.defer_draft(); }
    [[nodiscard]] std::uint32_t max_extension(std::uint32_t prefix, std::uint32_t chain_max_k) const noexcept override {
        return inner_.max_extension(prefix, chain_max_k);
    }
    void price_verify(const Arbiter& arbiter, std::uint64_t context, strix::spec::ChainPrice price) override {
        inner_.price_verify(arbiter, context, price);
    }
    [[nodiscard]] std::span<const std::uint32_t> runner_ups() const override { return inner_.runner_ups(); }
    [[nodiscard]] std::span<const float> runner_up_gaps() const override { return inner_.runner_up_gaps(); }

private:
    ChainDrafter& inner_;
    BurstGearbox& gear_;
};

// ---- the paged lookup of one stream -------------------------------------------------------------------------------------
// History contract of the adapter (strix/spec/lookup/paged_lookup_engine_adapter.hpp): the committed model input,
// with the pending token extending the query only. feed() takes the stream's tokens in position order; the last token
// fed is the pending one. A feed that does not continue the stream starts a new history.
class PagedLookupStream {
public:
    // `capacity_tokens`: context bound of the stream (bounded by the format's 1 Mi tokens). `verify_rows`: rows of the
    // widest verify window, anchor included (the 15-token copy needs 16).
    explicit PagedLookupStream(std::uint32_t capacity_tokens, std::uint32_t verify_rows = kVerifyOptMaxBlock)
        : adapter_(lookup::paged_engine::Config{1U, std::clamp(capacity_tokens, 1U, lookup::paged::kMaxHistory),
              std::max(verify_rows, 2U)}) {
        adapter_.open(0U);
    }
    // A stream with the same history and pending token (a lane checkpoint): the index is rebuilt from the tokens.
    [[nodiscard]] std::unique_ptr<PagedLookupStream> clone() const {
        auto out = std::make_unique<PagedLookupStream>(adapter_.config().slot_capacity_tokens, adapter_.config().verify_rows);
        if (!pending_) return out;
        const auto history = adapter_.host(0U).view();
        std::vector<std::uint32_t> tokens(std::size_t{history.size} + 1U);
        for (std::uint32_t p = 0; p < history.size; ++p) tokens[p] = history.at(p);
        tokens[history.size] = *pending_;
        out->feed(tokens, position_ - std::min<std::uint64_t>(position_, history.size));
        return out;
    }

    void reset() {
        adapter_.rewind(0U, 0U);
        pending_.reset();
        proposal_.clear();
    }
    // Tokens at positions [first, first + tokens.size()).
    void feed(std::span<const std::uint32_t> tokens, std::uint64_t first) {
        if (tokens.empty()) return;
        if (pending_ && position_ + 1U != first) reset();
        if (pending_) static_cast<void>(adapter_.commit(0U, std::span<const std::uint32_t>(&*pending_, 1U)));
        static_cast<void>(adapter_.commit(0U, tokens.first(tokens.size() - 1U)));
        pending_ = tokens.back();
        position_ = first + tokens.size() - 1U;
        proposal_.clear();
    }
    // Tokens that follow the pending one.
    void follow(std::span<const std::uint32_t> tokens) { feed(tokens, pending_ ? position_ + 1U : 0U); }

    [[nodiscard]] bool has_pending() const noexcept { return pending_.has_value(); }
    [[nodiscard]] std::uint32_t pending() const noexcept { return pending_.value_or(0U); }
    [[nodiscard]] std::uint64_t position() const noexcept { return position_; }

    // Up to `k` draft tokens that follow the pending token; empty when the history has no match. The span is valid
    // until the next feed, reset or propose.
    [[nodiscard]] std::span<const std::uint32_t> propose(std::uint32_t k, std::span<const std::uint32_t> stops = {}) {
        proposal_.clear();
        if (!pending_ || k == 0U || !adapter_.proposing(0U)) return {};
        lookup::paged_engine::Lane lane;
        lane.slot = 0U;
        lane.pending = *pending_;
        lane.room = std::min(k, adapter_.room(0U, std::uint64_t{k} + 1U));
        lane.stops = stops;
        const auto round = adapter_.propose(std::span<const lookup::paged_engine::Lane>(&lane, 1U));
        if (!round.matched(0U)) return {};
        const auto draft = round.draft(0U);
        proposal_.assign(draft.begin(), draft.end());
        return proposal_;
    }
    // The same, for a caller that names the anchor: no proposal unless the anchor is the pending token at `position`.
    [[nodiscard]] std::span<const std::uint32_t> propose(std::uint32_t anchor, std::uint64_t position, std::uint32_t k,
        std::span<const std::uint32_t> stops = {}) {
        if (!pending_ || *pending_ != anchor || position_ != position) {
            proposal_.clear();
            return {};
        }
        return propose(k, stops);
    }
    // Draft tokens of the last proposal the target confirmed (`emitted`: the round's verified outputs).
    std::uint32_t note_emitted(std::span<const std::uint32_t> emitted) noexcept {
        std::uint32_t accepted = 0;
        while (accepted < proposal_.size() && accepted < emitted.size() && proposal_[accepted] == emitted[accepted])
            ++accepted;
        adapter_.note_accepted(accepted);
        return accepted;
    }
    [[nodiscard]] const lookup::paged_engine::Stats& stats() const noexcept { return adapter_.stats(); }
    [[nodiscard]] const lookup::paged_engine::PagedLookupEngineAdapter& adapter() const noexcept { return adapter_; }
    [[nodiscard]] std::uint32_t consumed() const { return adapter_.consumed(0U); }

private:
    lookup::paged_engine::PagedLookupEngineAdapter adapter_;
    std::optional<std::uint32_t> pending_;
    std::uint64_t position_ = 0;
    std::vector<std::uint32_t> proposal_;
};

// ChainDrafter decorator: a pass without a copy prefix drafts from the lookup when it matches; every other pass is the
// inner drafter's. The stream follows every accepted round, whoever drafted it.
class PagedLookupFirstChain final : public ChainDrafter {
public:
    PagedLookupFirstChain(ChainDrafter& inner, PagedLookupStream& stream) : inner_(inner), stream_(stream) {}

    void set_row_rule(const RowRule& rule) override { inner_.set_row_rule(rule); }
    void set_first_position(std::uint64_t position) override { inner_.set_first_position(position); }
    void draft(std::span<const std::uint32_t> prefix, std::uint32_t k, std::vector<std::uint32_t>& out) override {
        if (probe(prefix, k)) {
            out.assign(cached_.begin(), cached_.end());
            served_ = true;
            priced_.reset();
            return;
        }
        served_ = false;
        if (priced_) inner_.price_verify(*priced_->arbiter, priced_->context, priced_->price);
        priced_.reset();
        inner_.draft(prefix, k, out);
    }
    // A lookup proposal is host ids: the pass takes the read-then-verify order (draft() follows with the same ids).
    bool draft_prelaunch(std::span<const std::uint32_t> prefix, std::uint32_t k, std::vector<std::uint32_t>& out,
                         const PrelaunchFn& launch) override {
        if (probe(prefix, k)) return false;
        served_ = false;
        return inner_.draft_prelaunch(prefix, k, out, launch);
    }
    void accept(std::span<const std::uint32_t> emitted) override {
        settle(emitted);
        inner_.accept(emitted);
    }
    void accept_path(std::span<const std::uint32_t> emitted, std::span<const std::uint32_t> rows) override {
        settle(emitted);
        inner_.accept_path(emitted, rows);
    }
    [[nodiscard]] bool defer_draft() noexcept override { return inner_.defer_draft(); }
    [[nodiscard]] std::uint32_t max_extension(std::uint32_t prefix, std::uint32_t chain_max_k) const noexcept override {
        return inner_.max_extension(prefix, chain_max_k);
    }
    // The inner drafter prices its own pass: it hears the price only when the pass is its own.
    void price_verify(const Arbiter& arbiter, std::uint64_t context, strix::spec::ChainPrice price) override {
        priced_ = Price{&arbiter, context, price};
    }
    [[nodiscard]] std::span<const std::uint32_t> runner_ups() const override {
        return served_ ? std::span<const std::uint32_t>{} : inner_.runner_ups();
    }
    [[nodiscard]] std::span<const float> runner_up_gaps() const override {
        return served_ ? std::span<const float>{} : inner_.runner_up_gaps();
    }
    [[nodiscard]] std::uint64_t served_rounds() const noexcept { return served_rounds_; }

private:
    struct Price {
        const Arbiter* arbiter;
        std::uint64_t context;
        ChainPrice price;
    };
    // True when the lookup serves a pass of depth k (the proposal is cached for the draft() of the same pass).
    bool probe(std::span<const std::uint32_t> prefix, std::uint32_t k) {
        if (!prefix.empty() || k == 0U) return false;
        if (!cached_depth_ || *cached_depth_ != k) {
            const auto proposal = stream_.propose(k);
            cached_.assign(proposal.begin(), proposal.end());
            cached_depth_ = k;
        }
        return !cached_.empty();
    }
    void settle(std::span<const std::uint32_t> emitted) {
        if (served_ && !emitted.empty()) {
            ++served_rounds_;
            static_cast<void>(stream_.note_emitted(emitted));
        }
        served_ = false;
        cached_depth_.reset();
        cached_.clear();
        stream_.follow(emitted);
    }

    ChainDrafter& inner_;
    PagedLookupStream& stream_;
    std::vector<std::uint32_t> cached_;
    std::optional<std::uint32_t> cached_depth_;
    std::optional<Price> priced_;
    bool served_ = false;
    std::uint64_t served_rounds_ = 0;
};

// ---- the owner of one stream --------------------------------------------------------------------------------------------
struct Request {
    std::string_view family;            // receipt name of the engine
    std::string_view route;             // receipt name of the route that owns the stream ("cli", "serve-lane", ...)
    profile::Name tier = profile::Name::standard;
    bool baseline = false;
    bool greedy = true;                 // false: a sampled selection
    std::uint32_t drafter_block = 0;    // rows of the block drafter (0: none bound)
    std::uint32_t context_tokens = 0;   // context bound of the stream
    std::uint32_t verify_rows = kVerifyOptMaxBlock;  // widest verify window, anchor included
    BurstMode burst = BurstMode::off;
    lookup::PagedLookupMode lookup = lookup::PagedLookupMode::off;

    // The two switches of this process.
    [[nodiscard]] Request with_environment() const {
        Request out = *this;
        out.burst = burst_mode();
        out.lookup = paged_levers::lookup_mode();
        return out;
    }
};

class DraftMultipliers {
public:
    DraftMultipliers() = default;  // both off
    DraftMultipliers(const Request& request, std::ostream& log)
        : family_(request.family), route_(request.route),
          burst_(resolve_burst(request.burst, tier_admitted(request.tier, request.baseline), request.greedy,
              request.drafter_block)),
          lookup_(lookup::paged_engine::resolve(request.lookup, tier_admitted(request.tier, request.baseline), true,
              request.verify_rows, request.greedy)) {
        if (lookup_ == lookup::paged_engine::Admission::on && request.context_tokens == 0U)
            lookup_ = lookup::paged_engine::Admission::route;
        const std::string regime = "family=" + family_ + " route=" + route_;
        if (request.burst == BurstMode::on && burst_ != BurstAdmission::on)
            profile::record_decline({kBurstEnv, "1", "0", profile::DeclineOrigin::resolver, regime,
                burst_reason(burst_, request.drafter_block)}, log);
        if (request.lookup == lookup::PagedLookupMode::on && lookup_ != lookup::paged_engine::Admission::on)
            profile::record_decline({paged_levers::kLookupEnv, "1", "0", profile::DeclineOrigin::resolver, regime,
                lookup_reason(lookup_)}, log);
        if (burst_ == BurstAdmission::on) gear_.emplace(request.drafter_block);
        if (lookup_ == lookup::paged_engine::Admission::on)
            stream_.emplace(request.context_tokens, request.verify_rows);
    }
    DraftMultipliers(const DraftMultipliers&) = delete;
    DraftMultipliers& operator=(const DraftMultipliers&) = delete;

    [[nodiscard]] bool active() const noexcept { return gear_.has_value() || stream_.has_value(); }
    [[nodiscard]] BurstAdmission burst_admission() const noexcept { return burst_; }
    [[nodiscard]] lookup::paged_engine::Admission lookup_admission() const noexcept { return lookup_; }
    [[nodiscard]] BurstGearbox* gear() noexcept { return gear_ ? &*gear_ : nullptr; }
    [[nodiscard]] PagedLookupStream* stream() noexcept { return stream_ ? &*stream_ : nullptr; }
    [[nodiscard]] bool wants_prompt() const noexcept { return stream_.has_value(); }

    // A request starts: `anchor` is the pending token at `position`; `prompt` (optional) the tokens before it. Without
    // a prompt the history starts at the anchor and the lookup copies from the generated text only.
    void begin(std::uint32_t anchor, std::uint64_t position, std::span<const std::uint32_t> prompt = {}) {
        if (gear_) gear_->reset();
        if (!stream_) return;
        stream_->reset();
        const auto kept = static_cast<std::size_t>(std::min<std::uint64_t>(position, prompt.size()));
        if (kept != 0U) stream_->feed(prompt.last(kept), position - kept);
        stream_->feed(std::span<const std::uint32_t>(&anchor, 1U), position);
    }

    // The engine's drafter with the admitted multipliers around it. `is_block`: the block drafter (the gear's subject).
    // The decorators live here: the result is valid until the next wrap() / apply() and while `chain` is.
    [[nodiscard]] ChainDrafter* wrap(ChainDrafter* chain, bool is_block) {
        burst_chain_.reset();
        lookup_chain_.reset();
        if (chain == nullptr) return nullptr;
        ChainDrafter* out = chain;
        if (gear_ && is_block) out = &burst_chain_.emplace(*out, *gear_);
        if (stream_) out = &lookup_chain_.emplace(*out, *stream_);
        return out;
    }
    // Decorates one arm of the request: the block arm when the engine offers it, else the first arm with a drafter.
    // The other arms are untouched; with both multipliers off so is every arm.
    void apply(std::vector<ChainArm>& arms, const ChainDrafter* block) {
        if (!active()) return;
        ChainArm* subject = nullptr;
        for (auto& arm : arms)
            if (arm.chain != nullptr && arm.chain == block) subject = &arm;
        if (subject == nullptr && stream_)
            for (auto& arm : arms)
                if (arm.chain != nullptr) {
                    subject = &arm;
                    break;
                }
        if (subject == nullptr) return;
        subject->chain = wrap(subject->chain, subject->chain == block);
    }

    // A route of the engine that drafts without the arms above (a resident device round): the admitted multipliers do
    // not run there. Recorded once per owner.
    void decline_route(std::string_view route, std::string_view reason, std::ostream& log) {
        if (!active() || route_declined_) return;
        route_declined_ = true;
        const std::string regime = "family=" + family_ + " route=" + std::string(route);
        if (gear_)
            profile::record_decline({kBurstEnv, "1", "0", profile::DeclineOrigin::backend, regime, std::string(reason)}, log);
        if (stream_)
            profile::record_decline({paged_levers::kLookupEnv, "1", "0", profile::DeclineOrigin::backend, regime,
                std::string(reason)}, log);
    }

    // One line for the startup stream and --print-effective-config.
    [[nodiscard]] std::string describe() const {
        std::string out = "strix-draft-multipliers/v1 family=" + family_ + " route=" + route_ +
                          " burst=" + burst_admission_name(burst_);
        if (gear_) out += " drafter_block=" + std::to_string(gear_->drafter_block());
        out += std::string(" paged_lookup=") + lookup::paged_engine::admission_name(lookup_);
        if (stream_) out += " identity=" + std::string(lookup::device_paged_lookup_identity);
        return out;
    }
    // Counters for the end-of-run receipt.
    [[nodiscard]] std::string stats_line() const {
        std::string out = "strix-draft-multipliers-stats/v1 family=" + family_ + " route=" + route_;
        if (gear_) {
            const auto& s = gear_->stats();
            out += " burst_rounds=" + std::to_string(s.rounds) + " burst_clamped=" + std::to_string(s.clamped) +
                   " to_b4=" + std::to_string(s.to_b4) + " to_b8=" + std::to_string(s.to_b8) + " to_b16=" +
                   std::to_string(s.to_b16);
        }
        if (stream_) {
            const auto& s = stream_->stats();
            out += " lookup_rounds=" + std::to_string(s.rounds) + " lookup_hits=" + std::to_string(s.lane_hits) +
                   " lookup_proposed=" + std::to_string(s.proposed) + " lookup_accepted=" + std::to_string(s.accepted) +
                   " history_tokens=" + std::to_string(s.committed);
        }
        return out;
    }

private:
    [[nodiscard]] static std::string burst_reason(BurstAdmission admission, std::uint32_t block) {
        switch (admission) {
            case BurstAdmission::tier: return "the burst gear needs a FAST or TURBO profile (a baseline run keeps the incumbent depth)";
            case BurstAdmission::selection: return "a sampled selection keeps the incumbent draft depth";
            case BurstAdmission::block:
                return block == 0U ? std::string("no block drafter is bound")
                                   : "the block drafter has " + std::to_string(block) + " rows: one depth only";
            case BurstAdmission::off:
            case BurstAdmission::on: break;
        }
        return "off";
    }
    [[nodiscard]] static std::string lookup_reason(lookup::paged_engine::Admission admission) {
        using lookup::paged_engine::Admission;
        switch (admission) {
            case Admission::tier: return "the paged lookup needs a FAST or TURBO profile (EXACT declines it until an identity receipt covers its verify windows)";
            case Admission::route: return "the route states no context bound for the history";
            case Admission::selection: return "a sampled selection declines the lookup drafter";
            case Admission::controller: return "the controller reschedules the forward";
            case Admission::window: return "the verify window has no draft row";
            case Admission::off:
            case Admission::on: break;
        }
        return "off";
    }

    std::string family_, route_;
    BurstAdmission burst_ = BurstAdmission::off;
    lookup::paged_engine::Admission lookup_ = lookup::paged_engine::Admission::off;
    std::optional<BurstGearbox> gear_;
    std::optional<PagedLookupStream> stream_;
    std::optional<BurstChain> burst_chain_;
    std::optional<PagedLookupFirstChain> lookup_chain_;
    bool route_declined_ = false;
};

}  // namespace strix::spec::multipliers
