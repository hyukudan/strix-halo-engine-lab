#pragma once

// qwen35 CUDA binding of the shared multi-request decoder (strix/serve/cohort_decode.hpp).
// Home: shared scheduling (serve::CohortDecoder); this file is only the family adapter onto the engine's slot API.
// CudaEngine::forward_slots computes every row bitwise as the slot alone (cuda_engine.hpp, "Multi-session"), which is
// the backend invariant the decoder needs: each request's ids equal its solo greedy run whatever shares the forward.

#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/qwen35/cuda_spec.hpp"
#include "strix/spec/declared_arms.hpp"
#include "strix/serve/cohort_decode.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::qwen35 {

class CudaCohortBackend final : public serve::CohortBackend {
public:
    static constexpr std::uint32_t kRowsPerForward = 32;  // forward_slots: total rows over all groups <= 32

    CudaCohortBackend(CudaEngine& engine, std::uint32_t lanes) : e_(engine), lanes_(lanes), drafts_(lanes) {
        if (lanes == 0) throw std::invalid_argument("cohort backend: lanes >= 1");
        e_.configure_slots(lanes, true);
    }
    void set_drafting(bool enabled) { drafting_ = enabled; }
    [[nodiscard]] std::uint32_t lanes() const override { return lanes_; }
    [[nodiscard]] std::uint32_t rows_per_forward() const override { return kRowsPerForward; }
    [[nodiscard]] std::uint32_t max_positions() const override { return e_.options().max_positions; }

    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        if (first) e_.reset_slot(lane);
        SlotDraft* draft = nullptr;
        if (device_drafts()) {
            auto& slot = drafts_.at(lane);
            if (!slot) slot = std::make_unique<SlotDraft>(e_, lane);
            if (first) slot->reset();
            draft = slot.get();
        }
        for (std::size_t off = 0; off < tokens.size(); off += kRowsPerForward) {
            const SlotRows g{lane, static_cast<std::uint32_t>(std::min<std::size_t>(kRowsPerForward, tokens.size() - off))};
            const auto out = e_.forward_slots(&g, 1, tokens.data() + off, LogitRows::none, true);
            if (draft) draft->prefill(out, tokens.subspan(off, g.rows));
        }
    }

    void verify(std::span<const serve::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        slots_.resize(groups.size());
        for (std::size_t i = 0; i < groups.size(); ++i) slots_[i] = {groups[i].lane, groups[i].rows};
        pending_ = e_.forward_slots(slots_.data(), static_cast<std::uint32_t>(slots_.size()), tokens.data(),
                                    LogitRows::all, false);
        e_.read_top(pending_, static_cast<std::uint32_t>(top.size()), top.data());
        if (device_drafts()) {
            pending_ids_.assign(tokens.begin(), tokens.end());
            pending_top_.assign(top.begin(), top.end());
        }
    }

    [[nodiscard]] bool supports_final_logits() const override { return true; }

    std::span<const float> read_final_logits(std::uint32_t lane) override {
        std::uint32_t row_end = 0;
        for (const auto& slot : slots_) {
            row_end += slot.rows;
            if (slot.slot != lane) continue;
            logits_.resize(e_.config().vocab);
            e_.read_logits(pending_, row_end - 1U, logits_.data());
            return logits_;
        }
        throw std::logic_error("cohort backend: final logits requested for a lane outside the window");
    }

    void commit(std::span<const std::uint32_t> accept) override {
        e_.commit_slots(accept.data());
        if (!device_drafts()) return;
        std::size_t row = 0;
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            const auto& group = slots_[i];
            auto* const draft = drafts_[group.slot].get();
            if (draft && accept[i] != 0U) {
                const auto ids = std::span<const std::uint32_t>(pending_ids_).subspan(row, accept[i]);
                auto out = pending_;
                out.hidden_post += row * e_.config().hidden;
                draft->observe(out, ids, pending_top_[row + accept[i] - 1U]);
            }
            row += group.rows;
        }
    }

    [[nodiscard]] bool device_drafts() const override { return drafting_ && e_.has_mtp(); }
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) override {
        tokens.clear();
        probability.clear();
        if (lane < round_.size() && round_[lane].held) {  // drafted by this round's propose_round
            auto& held = round_[lane];
            held.held = false;
            tokens.assign(held.ids.begin(), held.ids.begin() + std::min<std::size_t>(room, held.ids.size()));
            return;
        }
        auto* const draft = drafts_.at(lane).get();
        if (draft && draft->ready()) draft->draft({}, room, tokens);
    }

    // Every asked lane's MTP chain in one round (SpecEngine::Chain::draft_round: one MTP pass per catch-up chunk and per
    // depth step for all lanes, one id read). A lane whose drafter is not ready keeps the per-lane answer (none).
    void propose_round(std::span<const serve::CohortProposal> lanes) override {
        round_.resize(lanes_);
        for (auto& h : round_) h.held = false;
        if (!round_drafts_ || lanes.size() < 2U) return;
        chains_.clear();
        slots_round_.clear();
        depth_.clear();
        for (const auto& p : lanes) {
            auto* const draft = drafts_.at(p.lane).get();
            if (!draft || !draft->ready() || p.room == 0U) continue;
            chains_.push_back(&draft->chain());
            slots_round_.push_back(p.lane);
            depth_.push_back(p.room);
        }
        if (chains_.size() < 2U) return;
        out_.resize(chains_.size());
        if (!SpecEngine::Chain::draft_round(e_, chains_, slots_round_, depth_, out_)) return;
        for (std::size_t i = 0; i < chains_.size(); ++i) {
            auto& h = round_[slots_round_[i]];
            h.ids.swap(out_[i]);
            h.held = true;
        }
    }
    // Round drafting (default on; false = each lane drafts on its own, the rollback).
    void set_round_drafts(bool on) { round_drafts_ = on; }

    [[nodiscard]] spec::ChainDrafter* lane_chain_drafter(std::uint32_t lane, std::uint32_t anchor,
                                                        std::uint64_t) override {
        auto* const draft = device_drafts() ? drafts_.at(lane).get() : nullptr;
        if (draft) draft->finish_prompt(anchor);
        return draft;
    }

    [[nodiscard]] std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t lane, std::uint32_t anchor,
                                                             std::uint64_t position) override {
        return spec::bind_declared_arms(model_data::qwen3_8_27b::drafter::arms, [&](std::string_view name) {
            return name == "mtp" ? lane_chain_drafter(lane, anchor, position) : nullptr;
        });
    }

    void release(std::uint32_t) override {}  // the slot is reset by the next request's first prefill

private:
    // Feed the shared MTP chain only rows that the slot actually committed. A
    // prompt slice's final row has no known successor until the next slice or anchor.
    class SlotDraft final : public spec::ChainDrafter {
    public:
        SlotDraft(CudaEngine& engine, std::uint32_t slot)
            : engine_(engine), slot_(slot), chain_(engine, false, kRowsPerForward),
              tail_(CudaChainDev::alloc(engine, engine.config().hidden)) {}
        ~SlotDraft() override { CudaChainDev::release(engine_, tail_); }

        void reset() {
            chain_.reset();
            tail_pending_ = false;
        }
        [[nodiscard]] bool ready() const { return !tail_pending_; }
        void finish_prompt(std::uint32_t successor) {
            if (!tail_pending_) return;
            engine_.select_mtp_slot(slot_);
            RowsOut out{};
            out.hidden_post = tail_;
            chain_.observe_prefill(out, 1, &successor, successor);
            tail_pending_ = false;
        }
        void prefill(const RowsOut& out, std::span<const std::uint32_t> tokens) {
            finish_prompt(tokens.front());
            if (tokens.size() > 1U) observe(out, tokens.first(tokens.size() - 1U), tokens.back());
            const auto hidden = engine_.config().hidden;
            CudaChainDev::copy(engine_, tail_, out.hidden_post + (tokens.size() - 1U) * hidden, hidden);
            tail_pending_ = true;
        }
        void observe(const RowsOut& out, std::span<const std::uint32_t> tokens, std::uint32_t successor) {
            finish_prompt(tokens.front());
            engine_.select_mtp_slot(slot_);
            chain_.observe_prefill(out, static_cast<std::uint32_t>(tokens.size()), tokens.data(), successor);
        }
        void draft(std::span<const std::uint32_t> prefix, std::uint32_t depth,
                   std::vector<std::uint32_t>& tokens) override {
            engine_.select_mtp_slot(slot_);
            chain_.draft(prefix, depth, tokens);
        }
        [[nodiscard]] SpecEngine::Chain& chain() { return chain_; }
        // Both the packed round and LaneSpeculator feed the same commit hook.
        void accept(std::span<const std::uint32_t>) override {}

    private:
        CudaEngine& engine_;
        std::uint32_t slot_;
        SpecEngine::Chain chain_;
        float* tail_;
        bool tail_pending_ = false;
    };

    CudaEngine& e_;
    std::uint32_t lanes_;
    std::vector<SlotRows> slots_;
    RowsOut pending_{};
    std::vector<float> logits_;
    std::vector<std::unique_ptr<SlotDraft>> drafts_;
    std::vector<std::uint32_t> pending_ids_, pending_top_;
    bool drafting_ = true;
    struct Held {
        bool held = false;
        std::vector<std::uint32_t> ids;
    };
    std::vector<Held> round_;
    std::vector<SpecEngine::Chain*> chains_;
    std::vector<std::uint32_t> slots_round_, depth_;
    std::vector<std::vector<std::uint32_t>> out_;
    bool round_drafts_ = true;
};

}  // namespace strix::qwen35
