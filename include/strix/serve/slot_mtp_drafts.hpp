#pragma once
// Per-lane MTP drafts of a slot cohort (strix/serve/cohort_decode.hpp device drafts), for every backend whose engine
// runs one shared spec::MtpChain per slot: Engine::Rows (hidden_post, optional hidden_pre: device rows of a forward),
// has_mtp(), config().hidden, select_mtp_slot(slot) and the chain's MTP calls; the round (propose_round) runs every
// asked lane's chain in one pass per catch-up chunk and per depth step where the engine has the MTP round hook
// (spec::MtpRoundEngine). A lane's chain is fed ONLY rows the slot committed: prompt rows when they are committed,
// decode rows when commit keeps them; a prompt piece's final row waits for its successor (the next piece's first id
// or the first committed decode id). The cohort backend calls begin / prompt / stage / commit around its forwards and
// forwards the decoder's draft hooks here; acceptance stays in the shared decoder.
// Home: shared (serve). A family declares its data only: chain device glue (Dev), widest MTP pass, declared arms.

#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/serial_slot.hpp"
#include "strix/spec/selector/declared_arms.hpp"
#include "strix/spec/mtp/mtp_chain.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strix::serve {

template <class Engine, class Dev>
class SlotMtpDrafts {
public:
    using Rows = typename Engine::Rows;
    using Chain = spec::MtpChain<Engine, Dev>;
    // An engine whose capture_slot / restore_slot retains per-slot MTP KV and that
    // exposes synchronous device<->host f32 transfers for the tail hidden row.
    static constexpr bool kDraftState = requires(Engine& e, const float* src, float* dst, std::size_t n) {
        { e.slot_state_includes_mtp() } -> std::convertible_to<bool>;
        e.read_f32(src, n, dst);
        e.write_f32(dst, src, n);
    };
    struct DraftSnapshot {
        std::uint32_t mtp_pos = 0;
        bool active = false;
        std::vector<float> tail;
    };
    struct Declared {
        std::uint32_t mtp_rows = 16;  // widest MTP pass of the engine
        std::span<const std::string_view> arms{};
    };
    // A staged decode group of the last forward: `rows` rows of `lane` from packed row `row0`.
    struct Staged {
        std::uint32_t lane = 0, row0 = 0, rows = 0;
    };

    SlotMtpDrafts(Engine& engine, std::uint32_t lanes, Declared declared)
        : e_(engine), lanes_(lanes), d_(declared), drafts_(lanes) {}

    template <class Phases>
    SlotMtpDrafts(SerialSlot<Engine, Phases>& slot, std::uint32_t lanes, Declared declared)
        : SlotMtpDrafts(slot.serial_engine(), lanes, declared) {
        if (lanes != 1U) throw std::invalid_argument("serial MTP requires one lane");
        serial_ = true;  // the engine already addresses its one cache, no packed selection
    }

    void set_drafting(bool enabled) { drafting_ = enabled; }
    void set_round_drafts(bool enabled, bool trace = false) {
        round_drafts_ = enabled;  // false = each lane drafts on its own
        trace_round_drafts_ = trace;
    }
    void set_round_verify_rows(std::uint32_t rows) { round_verify_rows_ = rows; }
    [[nodiscard]] bool on() const { return drafting_ && e_.has_mtp(); }

    // Rows `row` .. of a forward's output (hidden rows shifted; every other field as the forward left it).
    [[nodiscard]] Rows at(Rows rows, std::size_t row) const {
        const std::size_t shift = row * e_.config().hidden;
        if (rows.hidden_post) rows.hidden_post += shift;
        if constexpr (requires { rows.hidden_pre; })
            if (rows.hidden_pre) rows.hidden_pre += shift;
        return rows;
    }

    // Committed prompt rows of `lane`: `out` = the forward's rows from the piece's first row. `first` starts the
    // request (the lane's chain forgets its positions; the engine resets the slot).
    void prompt(std::uint32_t lane, bool first, const Rows& out, std::span<const std::uint32_t> tokens) {
        if (!on() || tokens.empty()) return;
        auto& slot = drafts_.at(lane);
        if (!slot) slot = std::make_unique<SlotDraft>(e_, serial_ ? std::nullopt : std::optional{lane}, d_.mtp_rows);
        if (first) slot->reset();
        slot->prefill(out, tokens);
    }
    // The staged decode window of the last forward: ids and top are the forward's packed rows (all of them).
    void stage(const Rows& out, std::span<const Staged> groups, std::span<const std::uint32_t> ids,
               std::span<const std::uint32_t> top) {
        staged_.clear();
        if (!on()) return;
        pending_ = out;
        staged_.assign(groups.begin(), groups.end());
        ids_.assign(ids.begin(), ids.end());
        top_.assign(top.begin(), top.end());
    }
    // The verified inputs already contain all successors except the last. Replace that raw pick
    // with the actual next anchor before feeding the committed hidden rows to the chain.
    void select_successors(std::span<const std::uint32_t> keep, std::span<const std::uint32_t> terminal) {
        if (keep.size() != staged_.size() || terminal.size() != keep.size())
            throw std::invalid_argument("slot drafts: one successor per staged group");
        for (std::size_t i = 0; i < keep.size(); ++i) {
            const auto& group = staged_[i];
            if (keep[i] > group.rows) throw std::invalid_argument("slot drafts: keep exceeds staged rows");
            if (keep[i]) top_.at(group.row0 + keep[i] - 1U) = terminal[i];
        }
    }
    // After the engine committed accept[g] leading rows of staged group g.
    void commit(std::span<const std::uint32_t> accept) {
        if (staged_.empty()) return;
        if (accept.size() != staged_.size()) throw std::logic_error("slot drafts: commit does not match the window");
        for (std::size_t i = 0; i < staged_.size(); ++i) {
            const auto& group = staged_[i];
            auto* const draft = drafts_.at(group.lane).get();
            if (!draft || accept[i] == 0U) continue;
            const auto ids = std::span<const std::uint32_t>(ids_).subspan(group.row0, accept[i]);
            const auto rows = at(pending_, group.row0);
            // Serial sampling may select a successor other than the greedy pick.
            // Hold the final hidden row until accept or the next real anchor.
            if (serial_) draft->prefill(rows, ids);
            else draft->observe(rows, ids, top_.at(group.row0 + accept[i] - 1U));
        }
        staged_.clear();
    }

    // CohortBackend::propose: what this round's propose_round drafted for the lane, else the lane's own chain.
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) {
        tokens.clear();
        probability.clear();
        if (lane < round_.size() && round_[lane].held) {
            auto& held = round_[lane];
            held.held = false;
            tokens.assign(held.ids.begin(), held.ids.begin() + static_cast<std::ptrdiff_t>(
                                                                 std::min<std::size_t>(room, held.ids.size())));
            return;
        }
        auto* const draft = lane < drafts_.size() ? drafts_[lane].get() : nullptr;
        if (draft && draft->ready()) draft->draft({}, room, tokens);
    }
    // The first proposal carries the prompt's actual successor (which may be sampled). Queue the saved hidden row
    // before drafting so fresh lanes can share the very first catch-up pass.
    void propose_round(std::span<const CohortProposal> lanes) {
        if (!on()) return;
        round_.resize(lanes_);
        for (auto& h : round_) h.held = false;
        chains_.clear();
        slots_round_.clear();
        depth_.clear();
        // This is an upper bound on proposals before the measured shared row
        // planner buys a prefix. A chain round still offers one depth across
        // every eligible lane when the spare target rows are scarce.
        const bool bounded = round_verify_rows_ != 0U && !lanes.empty();
        auto depth_cap = std::numeric_limits<std::uint32_t>::max();
        if (bounded) {
            const auto peers = static_cast<std::uint32_t>(lanes.size());
            const auto spare = round_verify_rows_ > peers ? round_verify_rows_ - peers : 0U;
            depth_cap = std::max(1U, spare / peers + (spare % peers != 0U ? 1U : 0U));
        }
        for (const auto& p : lanes) {
            auto* const draft = p.lane < drafts_.size() ? drafts_[p.lane].get() : nullptr;
            if (!draft || p.room == 0U) continue;
            if (!draft->ready() && p.position == draft->chain().mtp_position() + 1U) draft->finish_prompt(p.pending);
            if (!draft->ready()) continue;
            chains_.push_back(&draft->chain());
            slots_round_.push_back(p.lane);
            depth_.push_back(std::min(p.room, depth_cap));
        }
        bool batched = false;
        if (round_drafts_ && chains_.size() >= 2U) {
            out_.resize(chains_.size());
            batched = Chain::draft_round(e_, chains_, slots_round_, depth_, out_);
        }
        if (trace_round_drafts_ && !lanes.empty())
            std::fprintf(stderr, "strix-mtp-round/v1 requested=%zu ready=%zu batched=%u reason=%s\n",
                         lanes.size(), chains_.size(), static_cast<unsigned>(batched), batched ? "packed-mtp" :
                         !round_drafts_ ? "serial-policy" : chains_.size() < 2U ? "insufficient-ready-lanes" : "engine-fallback");
        if (!batched && !bounded) return;
        for (std::size_t i = 0; i < chains_.size(); ++i) {
            const auto slot = slots_round_[i];
            auto& h = round_[slot];
            if (batched) h.ids.swap(out_[i]);
            else drafts_[slot]->draft({}, depth_[i], h.ids);
            h.held = true;
        }
    }
    // CohortBackend::lane_chain_drafter / lane_chain_arms (lone-lane speculation): the lane's chain, its prompt tail
    // completed with the anchor.
    [[nodiscard]] spec::ChainDrafter* lane_chain_drafter(std::uint32_t lane, std::uint32_t anchor) {
        auto* const draft = on() && lane < drafts_.size() ? drafts_[lane].get() : nullptr;
        if (draft) draft->finish_prompt(anchor);
        return draft;
    }
    [[nodiscard]] std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t lane, std::uint32_t anchor) {
        return spec::bind_declared_arms(d_.arms, [&](std::string_view name) {
            return name == "mtp" ? lane_chain_drafter(lane, anchor) : nullptr;
        });
    }
    void release(std::uint32_t lane) {
        if (lane < drafts_.size() && drafts_[lane]) drafts_[lane]->set_row_rule({});
        if (lane < round_.size()) round_[lane].held = false;
    }

    [[nodiscard]] bool supports_lane_state() const {
        if constexpr (kDraftState) return !on() || e_.slot_state_includes_mtp();
        else return !on();
    }
    // Prepare `lane`'s MTP KV cache for engine capture at `rows` committed target rows
    // and return the host-side draft state (mtp_pos + tail hidden row).
    [[nodiscard]] DraftSnapshot capture_lane_state(std::uint32_t lane, std::uint32_t rows)
        requires kDraftState {
        DraftSnapshot snap;
        if (!on() || rows == 0U) return snap;
        auto* const draft = lane < drafts_.size() ? drafts_[lane].get() : nullptr;
        if (!draft) throw std::logic_error("slot drafts: capture on a lane without draft state");
        const std::uint32_t target_mtp = rows - 1U;
        if (draft->chain().mtp_position() < target_mtp)
            throw std::logic_error("slot drafts: MTP position trails the captured frontier");
        if (!serial_) e_.select_mtp_slot(lane);
        draft->chain().flush_kv_through(target_mtp);
        snap.active = true;
        snap.mtp_pos = target_mtp;
        snap.tail.resize(e_.config().hidden);
        e_.read_f32(draft->tail(), snap.tail.size(), snap.tail.data());
        return snap;
    }
    [[nodiscard]] bool can_restore_lane_state(const DraftSnapshot& snap, std::uint32_t rows) const noexcept
        requires kDraftState {
        if (!on()) return true;
        return snap.active && rows != 0U && snap.mtp_pos == rows - 1U && snap.tail.size() == e_.config().hidden;
    }
    bool restore_lane_state(std::uint32_t lane, const DraftSnapshot& snap, std::uint32_t rows)
        requires kDraftState {
        if (lane < round_.size()) round_[lane].held = false;
        if (!on()) {
            if (lane < drafts_.size() && drafts_[lane]) drafts_[lane]->reset();
            return true;
        }
        if (!can_restore_lane_state(snap, rows)) return false;
        auto& slot = drafts_.at(lane);
        if (!slot) slot = std::make_unique<SlotDraft>(e_, serial_ ? std::nullopt : std::optional{lane}, d_.mtp_rows);
        slot->restore(snap.mtp_pos, snap.tail);
        return true;
    }

private:
    // One lane's chain on its slot's MTP cache. A committed piece's final row has no known successor until the next
    // piece or anchor: its hidden row waits in tail_.
    class SlotDraft final : public spec::ChainDrafter {
    public:
        SlotDraft(Engine& engine, std::optional<std::uint32_t> slot, std::uint32_t mtp_rows)
            : engine_(engine), slot_(slot), chain_(engine, false, mtp_rows),
              tail_(Dev::alloc(engine, engine.config().hidden)) {}
        ~SlotDraft() override { Dev::release(engine_, tail_); }
        SlotDraft(const SlotDraft&) = delete;
        SlotDraft& operator=(const SlotDraft&) = delete;
        void reset() {
            chain_.reset();
            chain_.set_row_rule({});
            tail_pending_ = false;
        }
        [[nodiscard]] bool ready() const { return !tail_pending_; }
        void finish_prompt(std::uint32_t successor) {
            if (!tail_pending_) return;
            if (slot_) engine_.select_mtp_slot(*slot_);
            Rows out{};
            out.hidden_post = tail_;
            chain_.observe_prefill(out, 1, &successor, successor);
            tail_pending_ = false;
        }
        void prefill(const Rows& out, std::span<const std::uint32_t> tokens) {
            finish_prompt(tokens.front());
            if (tokens.size() > 1U) observe(out, tokens.first(tokens.size() - 1U), tokens.back());
            const std::size_t hidden = engine_.config().hidden;
            Dev::copy(engine_, tail_, out.hidden_post + (tokens.size() - 1U) * hidden, hidden);
            tail_pending_ = true;
        }
        void observe(const Rows& out, std::span<const std::uint32_t> tokens, std::uint32_t successor) {
            finish_prompt(tokens.front());
            if (slot_) engine_.select_mtp_slot(*slot_);
            chain_.observe_prefill(out, static_cast<std::uint32_t>(tokens.size()), tokens.data(), successor);
            if (!tokens.empty()) {
                const std::size_t hidden = engine_.config().hidden;
                Dev::copy(engine_, tail_, out.hidden_post + (tokens.size() - 1U) * hidden, hidden);
            }
        }
        [[nodiscard]] const float* tail() const noexcept { return tail_; }
        void restore(std::uint32_t mtp_pos, std::span<const float> tail_host)
            requires kDraftState {
            chain_.set_row_rule({});
            chain_.restore_position(mtp_pos);
            engine_.write_f32(tail_, tail_host.data(), tail_host.size());
            tail_pending_ = true;
        }
        void set_row_rule(const spec::RowRule& rule) override { chain_.set_row_rule(rule); }
        void draft(std::span<const std::uint32_t> prefix, std::uint32_t depth, std::vector<std::uint32_t>& tokens) override {
            if (slot_) engine_.select_mtp_slot(*slot_);
            chain_.draft(prefix, depth, tokens);
        }
        [[nodiscard]] Chain& chain() { return chain_; }
        void accept(std::span<const std::uint32_t> emitted) override {
            if (!slot_ && !emitted.empty()) finish_prompt(emitted.back());
        }

    private:
        Engine& engine_;
        std::optional<std::uint32_t> slot_;
        Chain chain_;
        float* tail_;
        bool tail_pending_ = false;
    };
    struct Held {
        bool held = false;
        std::vector<std::uint32_t> ids;
    };

    Engine& e_;
    std::uint32_t lanes_;
    Declared d_;
    std::vector<std::unique_ptr<SlotDraft>> drafts_;
    Rows pending_{};
    std::vector<Staged> staged_;
    std::vector<std::uint32_t> ids_, top_;
    bool serial_ = false;
    bool drafting_ = true, round_drafts_ = true, trace_round_drafts_ = false;
    std::uint32_t round_verify_rows_ = 0U;
    std::vector<Held> round_;
    std::vector<Chain*> chains_;
    std::vector<std::uint32_t> slots_round_, depth_;
    std::vector<std::vector<std::uint32_t>> out_;
};

}  // namespace strix::serve
