#pragma once

#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/lane_state_file.hpp"
#include "strix/session/kv.hpp"
#include "strix/session/slot_rows.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace strix::serve {

// Prompt passes of their own (PackedSlotCohort::set_prompt_passes; default: a prompt shares the decode forward's rows).
// rows: the widest prompt pass (0 = the decode forward's row limit; an engine whose prompt pass runs its own windows can
// take far more rows than a verify pass); members: prompt groups one such pass carries (0 = every slot); ride: prompt
// rows may ride in the decode forward beside verify rows (CohortBackend::forward_prompt_rows, within the row limit).
struct PackedPromptPasses {
    std::uint32_t rows = 0;
    std::uint32_t members = 0;
    bool ride = true;
    // Independent row budget for a fully eager pass of several prompt members.
    // Zero uses rows for both lone and grouped calls.
    std::uint32_t group_rows = 0;
    PromptPieceRule pieces{};  // optional bit-safe cuts of a lone prompt chunk
    bool emits_first = true;   // false holds back the prompt's last token for decode
    const char* group_reason = "packed-slot-rows";
    bool chunked = false;  // the packed route is valid for arbitrary prompt cuts
};

// A wider native prefill window is optional. When the packed forward has the solo
// row arithmetic, its own width is still available for short whole prompts.
[[nodiscard]] constexpr PackedPromptPasses packed_short_prompt_passes(std::uint32_t solo_rows,
    std::uint32_t packed_rows, std::uint32_t wide_rows, bool group, bool ride, PromptPieceRule pieces = {}) noexcept {
    return {.rows = solo_rows, .members = group ? 0U : 1U, .ride = ride,
            .group_rows = group ? std::max(packed_rows, wide_rows) : 0U, .pieces = pieces};
}

// No device drafter (the default Drafts of PackedSlotCohort).
struct NoSlotDrafts {
    struct Staged {
        std::uint32_t lane = 0, row0 = 0, rows = 0;
    };
    template <class... Args>
    explicit NoSlotDrafts(Args&&...) {}
};

// Binds a rectangular or ragged slot engine to the shared scheduler. A forward
// appends the leading prompt groups and stages the remaining groups until commit.
// The engine owns all state and supplies the scores in packed row order.
// Drafts (optional, e.g. strix/serve/slot_mtp_drafts.hpp): a per-lane device drafter fed with the rows each forward
// commits (Engine::slot_rows(): the last forward's device rows) and asked through the decoder's draft hooks; it is
// built as Drafts(engine, slots, draft_args...).
template <class Engine, class Drafts = NoSlotDrafts>
class PackedSlotCohort final : public CohortBackend {
    static constexpr bool kDrafts = !std::is_same_v<Drafts, NoSlotDrafts>;
    static constexpr bool kBoundedWindow = requires { Engine::kMaxSlotWindow; };
    static constexpr std::uint32_t kSlotWindow = [] {
        if constexpr (kBoundedWindow) return Engine::kMaxSlotWindow;
        else return std::numeric_limits<std::uint32_t>::max();
    }();
    static_assert(kSlotWindow != 0U);
    static constexpr bool kDeviceSamples = requires(Engine& engine, TokenSampler& sampler) {
        { engine.sample_slot_row(std::uint32_t{}, sampler, std::uint64_t{}) } -> std::convertible_to<std::uint32_t>;
    };
    static constexpr bool kLogits = requires(Engine& engine, std::span<float> output) {
        engine.read_slot_logits(std::uint32_t{}, output);
    };
    // Engine lane state capture/restore is target-only unless Drafts also
    // implements draft state capture/restore (kDraftsLaneState). When Drafts has
    // no draft state hooks, lane state stays gated at runtime on !drafts_.on().
    static constexpr bool kEngineLaneState = requires(Engine& engine, const session::RankState& state) {
        { engine.capture_slot(std::uint32_t{}, std::uint32_t{}) } -> std::same_as<session::RankState>;
        { engine.restore_slot(std::uint32_t{}, state, std::uint32_t{}) } -> std::same_as<bool>;
    };
    static constexpr bool kDraftsLaneState = kDrafts && requires(Drafts& d) {
        { d.supports_lane_state() } -> std::convertible_to<bool>;
        { d.capture_lane_state(std::uint32_t{}, std::uint32_t{}) } -> std::same_as<typename Drafts::DraftSnapshot>;
        { d.can_restore_lane_state(std::declval<const typename Drafts::DraftSnapshot&>(), std::uint32_t{}) } -> std::convertible_to<bool>;
        { d.restore_lane_state(std::uint32_t{}, std::declval<const typename Drafts::DraftSnapshot&>(), std::uint32_t{}) } -> std::convertible_to<bool>;
    };
    static constexpr bool kEngineLaneFiles = kEngineLaneState && requires(const Engine& engine, const session::RankState& state,
                                                                          std::span<const std::uint8_t> raw) {
        { engine.slot_state_layout() } -> std::convertible_to<std::string>;
        { engine.encode_slot_state(state) } -> std::same_as<std::vector<std::uint8_t>>;
        { engine.decode_slot_state(raw) } -> std::same_as<session::RankState>;
    };
    template <class D, bool Enabled>
    struct LanePayloadHelper {
        struct Type { session::RankState engine; };
    };
    template <class D>
    struct LanePayloadHelper<D, true> {
        struct Type {
            session::RankState engine;
            typename D::DraftSnapshot draft;
        };
    };
    using PackedLaneState = typename LanePayloadHelper<Drafts, kDraftsLaneState>::Type;

    [[nodiscard]] bool lane_state_active() const {
        if constexpr (!kEngineLaneState) return false;
        else if constexpr (kDraftsLaneState) return drafts_.supports_lane_state();
        else if constexpr (kDrafts) return !drafts_.on();
        else return true;
    }
    [[nodiscard]] std::string lane_file_layout() const {
        if constexpr (kEngineLaneFiles) {
            if constexpr (kDraftsLaneState) return engine_.slot_state_layout() + "|drafts=v1";
            else return engine_.slot_state_layout();
        }
        return {};
    }

public:
    template <class... DraftArgs>
    PackedSlotCohort(Engine& engine, std::uint32_t slots, std::uint32_t row_limit, std::uint32_t context,
                     DraftArgs&&... draft_args)
        : engine_(engine), slots_(slots), row_limit_(row_limit), context_(context),
          starts_(slots, kAbsent), widths_(slots), picks_(row_limit), logits_(kLogits ? engine.vocab() : 0U),
          drafts_(engine, slots, std::forward<DraftArgs>(draft_args)...) {
        if (slots == 0 || slots > row_limit || context == 0)
            throw std::invalid_argument("invalid packed cohort geometry");
        groups_.reserve(slots);
        ids_.reserve(row_limit);
        staged_.reserve(slots);
        discard_counts_.reserve(slots);
        engine_.configure_slots(slots);
    }

    [[nodiscard]] Drafts& drafts() { return drafts_; }

    // Before the first forward. A pass of prompts alone takes up to passes.rows rows (>= the row limit) in at most
    // passes.members groups; a forward with verify rows keeps the row limit.
    void set_prompt_passes(PackedPromptPasses passes) {
        if (passes.rows != 0U && passes.rows < row_limit_)
            throw std::invalid_argument("packed cohort prompt passes narrower than the forward");
        if (passes.members > slots_) throw std::invalid_argument("packed cohort prompt members above the slots");
        prompt_rows_ = passes.rows != 0U ? passes.rows : row_limit_;
        prompt_members_ = passes.members != 0U ? passes.members : slots_;
        group_rows_ = passes.group_rows;
        ride_ = passes.ride;
        chunked_ = passes.chunked;
        pieces_ = passes.pieces;
        emits_first_ = passes.emits_first;
        group_reason_ = passes.group_reason;
        const auto rows = std::max(prompt_rows_, group_rows_);
        if (picks_.size() < rows) picks_.resize(rows);
    }

    [[nodiscard]] std::uint32_t lanes() const override { return slots_; }
    [[nodiscard]] std::uint32_t rows_per_forward() const override { return row_limit_; }
    [[nodiscard]] std::uint32_t max_batch_verify_rows() const override { return row_limit_; }
    // A packed projection may tile across slots even when each sequence's
    // attention lists can describe only one narrow window.
    [[nodiscard]] std::uint32_t max_window(std::uint32_t lane) const override {
        if constexpr (kBoundedWindow) return std::min(row_limit_, kSlotWindow);
        else return CohortBackend::max_window(lane);
    }
    [[nodiscard]] std::uint32_t max_positions() const override { return context_; }
    [[nodiscard]] bool prefill_emits_first() const override { return emits_first_; }
    [[nodiscard]] bool supports_final_logits() const override { return kLogits; }
    [[nodiscard]] PromptLeafPlan prompt_leaf_plan() const override {
        if constexpr (kLogits && kEngineLaneState)
            if (emits_first_ && lane_state_active()) return {1U, static_cast<std::uint32_t>(logits_.size())};
        return {};
    }
    [[nodiscard]] bool reads_window_rows() const override { return kLogits; }
    [[nodiscard]] bool reads_host_window_rows() const override { return kLogits; }
    [[nodiscard]] bool samples_on_device() const override { return kDeviceSamples; }
    [[nodiscard]] bool samples_windows_in_round() const override {
        return requires(Engine& engine, std::span<CohortSampleWindow> windows) { engine.sample_slot_windows(windows); };
    }
    void sample_windows(std::span<CohortSampleWindow> windows) override {
        if constexpr (requires { engine_.sample_slot_windows(windows); }) {
            for (auto& sample : windows) {
                if (sample.drafts.size() + 1U != widths_.at(sample.lane))
                    throw std::invalid_argument("packed cohort sampled window dimensions");
                sample.lane = row(sample.lane, 0U);
            }
            engine_.sample_slot_windows(windows);
        }
    }
    bool sample_window(std::uint32_t lane, TokenSampler& sampler, std::uint64_t first,
                       std::span<std::uint32_t> ids) override {
        if constexpr (requires { engine_.sample_slot_window(std::uint32_t{}, sampler, first, ids); }) {
            if (ids.size() != widths_.at(lane)) throw std::invalid_argument("packed cohort sampled window dimensions");
            return engine_.sample_slot_window(row(lane, 0U), sampler, first, ids);
        }
        return false;
    }
    std::uint32_t sample_final(std::uint32_t lane, TokenSampler& sampler, std::uint64_t position) override {
        return sample_row(lane, widths_.at(lane) - 1U, sampler, position);
    }
    std::uint32_t sample_row(std::uint32_t lane, std::uint32_t offset,
                             TokenSampler& sampler, std::uint64_t position) override {
        if constexpr (kDeviceSamples) return engine_.sample_slot_row(row(lane, offset), sampler, position);
        return CohortBackend::sample_row(lane, offset, sampler, position);
    }
    // Phase-program co-forward (PhaseProgram): a prompt piece runs as the lone prompt pass prefill() runs, the
    // decode rows as verify() runs, one after the other in one step. It replaces the fused ride while enabled; the
    // piece bound defaults to the widest lone prompt pass.
    void set_phase_program(PhaseProgram program) {
        if (program.enabled && program.piece_rows == 0U) program.piece_rows = prompt_rows_;
        if (program.piece_rows > prompt_rows_)
            throw std::invalid_argument("packed cohort phase piece above its prompt pass");
        phase_ = program;
    }
    [[nodiscard]] PhaseProgram phase_program() const override { return phase_; }
    [[nodiscard]] ForwardPromptRows forward_prompt_rows() const override {
        if (phase_.enabled) return CohortBackend::forward_prompt_rows();
        if (!ride_) return {};
        return {row_limit_, kSlotWindow < row_limit_ ? kSlotWindow : 0U, 0, context_, chunked_ ? row_limit_ : 0U};
    }
    [[nodiscard]] PromptPieceRule prompt_piece_rule() const override { return pieces_; }
    [[nodiscard]] PrefillGroupCapacity prompt_group_capacity() const override {
        const auto rows = group_rows_ != 0U ? group_rows_ : prompt_rows_;
        const auto window = group_rows_ != 0U ? group_rows_ : row_limit_;
        const auto member_rows = prompt_members_ > 1U ? std::min(rows, kSlotWindow) : rows;
        return {.members = prompt_members_, .rows = rows, .member_rows = member_rows, .windows = prompt_members_,
                .local_rows = rows, .window_rows = window, .reason = group_reason_, .burst_rows = group_rows_,
                .max_rows_per_pass = rows, .max_members_per_pass = prompt_members_};
    }

    [[nodiscard]] bool supports_embed_rows() const override { return static_cast<bool>(embed_binder_); }
    void bind_lane_embeds(std::uint32_t lane, std::shared_ptr<const session::EmbedTable> table) override {
        if (!embed_binder_) {
            CohortBackend::bind_lane_embeds(lane, std::move(table));
            return;
        }
        if (lane_embeds_.empty()) lane_embeds_.resize(slots_);
        lane_embeds_.at(lane) = std::move(table);
    }
    using EmbedBinder = std::function<void(std::uint32_t slot, const std::shared_ptr<const session::EmbedTable>&)>;
    void set_embed_binder(EmbedBinder binder) { embed_binder_ = std::move(binder); }

    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        const CohortPrompt prompt{lane, tokens, first};
        prefill_group(std::span(&prompt, 1));
    }

    void prefill_group(std::span<const CohortPrompt> prompts) override {
        if (prompts.size() > prompt_members_)
            throw std::invalid_argument("packed cohort prompt pass above its members");
        const auto limit = prompts.size() > 1U && group_rows_ != 0U ? group_rows_ : prompt_rows_;
        forward(prompts, {}, {}, {}, limit);
    }

    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        verify_with_prompts({}, groups, tokens, top);
    }

    void verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                             std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) override {
        if (phase_.enabled && !prompts.empty()) {
            run_phase_programs(prompts, groups, tokens, top);
            return;
        }
        // A mixed round can lose its final decode lane to speculation or cancellation.
        // Its riders still have the ordinary packed geometry.
        forward(prompts, groups, tokens, top, row_limit_);
    }

private:
    void forward(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                 std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top, std::uint32_t limit) {
        if (pending_groups_ != 0U) throw std::logic_error("packed cohort: unresolved verify window");
        if constexpr (kBoundedWindow) {
            // Validate before resetting a rider or replacing any previous row mappings.
            if (prompts.size() != 1U || !groups.empty())
                for (const auto& prompt : prompts)
                    if (prompt.tokens.size() > kSlotWindow)
                        throw std::invalid_argument("packed cohort prompt exceeds the slot window");
            for (const auto& group : groups)
                if (group.rows > kSlotWindow)
                    throw std::invalid_argument("packed cohort verify exceeds the slot window");
        }
        groups_.clear();
        ids_.clear();
        packed_rows_ = 0;
        std::ranges::fill(starts_, kAbsent);
        for (const auto& prompt : prompts) {
            if (prompt.tokens.size() > limit)
                throw std::invalid_argument("packed cohort prompt exceeds the forward");
            append(prompt.lane, static_cast<std::uint32_t>(prompt.tokens.size()), limit);
            ids_.insert(ids_.end(), prompt.tokens.begin(), prompt.tokens.end());
        }
        const auto prompt_rows = ids_.size();
        std::size_t decode_rows = 0;
        for (const auto& group : groups) {
            append(group.lane, group.rows, limit);
            decode_rows += group.rows;
        }
        if (decode_rows != tokens.size() || tokens.size() != top.size() || groups_.empty())
            throw std::invalid_argument("packed cohort tokens do not match the groups");
        ids_.insert(ids_.end(), tokens.begin(), tokens.end());
        for (const auto& prompt : prompts) {
            if (prompt.first) engine_.reset_slot(prompt.lane);
            if (embed_binder_ && prompt.first) {
                const auto& table = prompt.lane < lane_embeds_.size() ? lane_embeds_[prompt.lane] : empty_embed_;
                embed_binder_(prompt.lane, table);
            }
        }
        if constexpr (requires { engine_.set_serial_score_demand(true); }) {
            // Serial decode has one group. The replica protocol carries reads_scores on both ranks.
            if (groups.size() == 1U && prompts.empty()) engine_.set_serial_score_demand(groups.front().reads_scores);
        }
        const auto eager = static_cast<std::uint32_t>(prompts.size());
        const auto picks = std::span(picks_).first(ids_.size());
        const bool want_head = emits_first_ || !groups.empty();
        const auto score_row0 = static_cast<std::uint32_t>(emits_first_ ? 0U : prompt_rows);
        if constexpr (requires { engine_.forward_slots(groups_, ids_, eager, picks, want_head, score_row0); })
            engine_.forward_slots(groups_, ids_, eager, picks, want_head, score_row0);
        else if constexpr (requires { engine_.forward_slots(groups_, ids_, eager, picks, want_head); })
            engine_.forward_slots(groups_, ids_, eager, picks, want_head);
        else
            engine_.forward_slots(groups_, ids_, eager, picks);
        pending_groups_ = groups.size();
        std::ranges::copy(std::span(picks_).subspan(prompt_rows, decode_rows), top.begin());
        if constexpr (kDrafts) {
            selected_commit_ = false;
            if (drafts_.on()) {
                const auto rows = engine_.slot_rows();
                for (const auto& prompt : prompts) {
                    const auto& table = prompt.lane < lane_embeds_.size() ? lane_embeds_[prompt.lane] : empty_embed_;
                    if (table && std::ranges::any_of(prompt.tokens, session::is_embed_id)) {
                        const auto resolved = session::real_token_ids(prompt.tokens, table.get());
                        drafts_.prompt(prompt.lane, prompt.first, drafts_.at(rows, starts_[prompt.lane]), resolved);
                    } else {
                        drafts_.prompt(prompt.lane, prompt.first, drafts_.at(rows, starts_[prompt.lane]), prompt.tokens);
                    }
                }
                staged_.clear();
                for (const auto& group : groups) {
                    staged_.push_back({group.lane, starts_[group.lane], group.rows});
                    selected_commit_ |= group.output == CohortOutput::scores;
                }
                drafts_.stage(rows, staged_, ids_, std::span(picks_).first(ids_.size()));
            }
        }
    }

public:
    std::uint32_t prefill_top(std::uint32_t lane) override {
        return picks_[row(lane, widths_.at(lane) - 1U)];
    }
    std::span<const float> read_final_logits(std::uint32_t lane) override {
        return read_row_logits(lane, widths_.at(lane) - 1U);
    }
    std::span<const float> read_row_logits(std::uint32_t lane, std::uint32_t offset) override {
        if constexpr (kLogits) {
            engine_.read_slot_logits(row(lane, offset), std::span(logits_));
            return logits_;
        }
        return CohortBackend::read_row_logits(lane, offset);
    }

    void commit(std::span<const std::uint32_t> keep) override {
        engine_.commit_slots(keep);
        pending_groups_ = 0U;
        if constexpr (kDrafts) drafts_.commit(keep);
    }
    [[nodiscard]] bool selected_commit_pending() const override {
        return pending_groups_ != 0U && selected_commit_;
    }
    void commit_selected(std::span<const std::uint32_t> keep, std::span<const std::uint32_t> terminal) override {
        if constexpr (kDrafts) drafts_.select_successors(keep, terminal);
        commit(keep);
    }
    [[nodiscard]] bool aborts_verify_lanes() const override {
        if constexpr (requires { engine_.aborts_slot_windows(); }) return engine_.aborts_slot_windows();
        return false;
    }
    void discard_verify() override {
        if (pending_groups_ == 0U) return;
        discard_counts_.assign(pending_groups_, 0U);
        commit(discard_counts_);
    }

    [[nodiscard]] bool device_drafts() const override {
        if constexpr (kDrafts) return drafts_.on();
        else return false;
    }
    using CohortBackend::propose;  // the proposal overload forwards to this lane implementation
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) override {
        if constexpr (kDrafts) drafts_.propose(lane, room, tokens, probability);
        else CohortBackend::propose(lane, room, tokens, probability);
    }
    [[nodiscard]] bool proposes_in_round() const override { return kDrafts; }
    void propose_round(std::span<const CohortProposal> lanes) override {
        if constexpr (kDrafts) drafts_.propose_round(lanes);
    }
    [[nodiscard]] spec::ChainDrafter* lane_chain_drafter(std::uint32_t lane, std::uint32_t anchor,
                                                        std::uint64_t position) override {
        if constexpr (kDrafts) return drafts_.lane_chain_drafter(lane, anchor);
        else return CohortBackend::lane_chain_drafter(lane, anchor, position);
    }
    [[nodiscard]] std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t lane, std::uint32_t anchor,
                                                             std::uint64_t position) override {
        if constexpr (kDrafts) return drafts_.lane_chain_arms(lane, anchor);
        else return CohortBackend::lane_chain_arms(lane, anchor, position);
    }
    [[nodiscard]] bool lane_state_supported() const override { return lane_state_active(); }
    [[nodiscard]] bool decode_rows_reusable() const override { return lane_state_active(); }
    session::RankState capture_lane(std::uint32_t lane, std::uint64_t rows, LaneStatePurpose purpose) override {
        if constexpr (kEngineLaneState) {
            if (lane_state_active()) {
                if (rows == 0U || rows > context_) throw std::invalid_argument("invalid packed cohort capture frontier");
                const auto r = static_cast<std::uint32_t>(rows);
                if constexpr (kDraftsLaneState) {
                    // Flush per-lane draft KV before engine capture copies the slot's caches.
                    auto draft = drafts_.capture_lane_state(lane, r);
                    auto eng = engine_.capture_slot(lane, r);
                    const std::uint64_t extra = draft.active
                        ? sizeof(std::uint32_t) + draft.tail.size() * sizeof(float) : 0U;
                    auto payload = std::make_shared<PackedLaneState>(PackedLaneState{std::move(eng), std::move(draft)});
                    const auto bytes = payload->engine.bytes + extra;
                    return {std::move(payload), bytes};
                } else {
                    return engine_.capture_slot(lane, r);
                }
            }
        }
        return CohortBackend::capture_lane(lane, rows, purpose);
    }
    bool restore_lane(std::uint32_t lane, const session::RankState& state, std::uint64_t rows) override {
        if constexpr (kEngineLaneState) {
            if (lane_state_active()) {
                if (rows == 0U || rows > context_) return false;
                const auto r = static_cast<std::uint32_t>(rows);
                if constexpr (kDraftsLaneState) {
                    const auto* payload = static_cast<const PackedLaneState*>(state.owner.get());
                    if (!payload || !drafts_.can_restore_lane_state(payload->draft, r)) return false;
                    if (!engine_.restore_slot(lane, payload->engine, r)) return false;
                    if (!drafts_.restore_lane_state(lane, payload->draft, r)) {
                        engine_.reset_slot(lane);
                        engine_.release_slot(lane);
                        return false;
                    }
                    return true;
                } else {
                    return engine_.restore_slot(lane, state, r);
                }
            }
        }
        return CohortBackend::restore_lane(lane, state, rows);
    }
    [[nodiscard]] bool lane_state_files() const override {
        if constexpr (kEngineLaneFiles) return lane_state_active();
        return false;
    }
    [[nodiscard]] bool lane_state_files_async_safe() const override {
        return lane_state_files();
    }
    void save_lane_state(const session::RankState& state, const std::string& file) override {
        if constexpr (kEngineLaneFiles) {
            if (lane_state_active()) {
                (void)save_lane_state_digested(state, file);
                return;
            }
        }
        CohortBackend::save_lane_state(state, file);
    }
    [[nodiscard]] std::optional<std::vector<LaneStateFileDigest>> save_lane_state_digested(
        const session::RankState& state, const std::string& file) override {
        if constexpr (kEngineLaneFiles) {
            if (lane_state_active()) {
                lane_state_file::FileDigest d{};
                if constexpr (kDraftsLaneState) {
                    const auto* payload = static_cast<const PackedLaneState*>(state.owner.get());
                    if (!payload) throw std::invalid_argument("packed cohort: empty lane state");
                    const auto eng = engine_.encode_slot_state(payload->engine);
                    const std::uint64_t eng_bytes = eng.size();
                    const std::uint32_t active = payload->draft.active ? 1U : 0U;
                    const std::uint32_t mtp_pos = payload->draft.mtp_pos;
                    const std::uint32_t tail_floats = static_cast<std::uint32_t>(payload->draft.tail.size());
                    const std::size_t header = sizeof(eng_bytes) + 3U * sizeof(std::uint32_t);
                    std::vector<std::uint8_t> out(header + eng.size() + std::size_t{tail_floats} * sizeof(float));
                    std::size_t at = 0;
                    const auto put = [&](const void* src, std::size_t n) {
                        if (n != 0U) std::memcpy(out.data() + at, src, n);
                        at += n;
                    };
                    put(&eng_bytes, sizeof(eng_bytes));
                    put(&active, sizeof(active));
                    put(&mtp_pos, sizeof(mtp_pos));
                    put(&tail_floats, sizeof(tail_floats));
                    put(eng.data(), eng.size());
                    if (tail_floats != 0U) put(payload->draft.tail.data(), std::size_t{tail_floats} * sizeof(float));
                    d = lane_state_file::write_digested(file, lane_file_layout(), out);
                } else {
                    d = lane_state_file::write_digested(file, lane_file_layout(), engine_.encode_slot_state(state));
                }
                return std::vector<LaneStateFileDigest>{{file, d.bytes, d.fnv}};
            }
        }
        return CohortBackend::save_lane_state_digested(state, file);
    }
    session::RankState load_lane_state(const std::string& file) override {
        if constexpr (kEngineLaneFiles) {
            if (lane_state_active()) {
                const auto raw = lane_state_file::read(file, lane_file_layout());
                return decode_packed_lane_raw(raw);
            }
        }
        return CohortBackend::load_lane_state(file);
    }
    [[nodiscard]] bool load_lane_state_verified(
        const std::string& file, std::span<const LaneStateFileDigest> expected,
        session::RankState& out) override {
        if constexpr (kEngineLaneFiles) {
            if (lane_state_active() && expected.size() == 1U && expected.front().path == file) {
                const auto raw = lane_state_file::read_verified(
                    file, lane_file_layout(), expected.front().bytes, expected.front().fnv);
                out = decode_packed_lane_raw(raw);
                return true;
            }
        }
        return CohortBackend::load_lane_state_verified(file, expected, out);
    }

    void release(std::uint32_t lane) override {
        starts_.at(lane) = kAbsent;
        if (lane < lane_embeds_.size()) lane_embeds_[lane].reset();
        if constexpr (requires { drafts_.release(lane); }) drafts_.release(lane);
        engine_.release_slot(lane);
    }

private:
    session::RankState decode_packed_lane_raw(const std::vector<std::uint8_t>& raw) {
        if constexpr (kEngineLaneFiles) {
            if constexpr (kDraftsLaneState) {
                const std::size_t header = sizeof(std::uint64_t) + 3U * sizeof(std::uint32_t);
                if (raw.size() < header) throw std::runtime_error("packed cohort: truncated lane state file");
                std::size_t at = 0;
                const auto take = [&](void* dst, std::size_t n) {
                    std::memcpy(dst, raw.data() + at, n);
                    at += n;
                };
                std::uint64_t eng_bytes = 0;
                std::uint32_t active = 0, mtp_pos = 0, tail_floats = 0;
                take(&eng_bytes, sizeof(eng_bytes));
                take(&active, sizeof(active));
                take(&mtp_pos, sizeof(mtp_pos));
                take(&tail_floats, sizeof(tail_floats));
                const std::uint64_t tail_bytes = std::uint64_t{tail_floats} * sizeof(float);
                if (active > 1U || eng_bytes > raw.size() - header || tail_bytes != raw.size() - header - eng_bytes)
                    throw std::runtime_error("packed cohort: corrupt lane state file");
                auto eng = engine_.decode_slot_state(
                    std::span<const std::uint8_t>(raw.data() + at, static_cast<std::size_t>(eng_bytes)));
                at += static_cast<std::size_t>(eng_bytes);
                typename Drafts::DraftSnapshot draft;
                draft.active = active != 0U;
                draft.mtp_pos = mtp_pos;
                draft.tail.resize(tail_floats);
                if (tail_floats != 0U) std::memcpy(draft.tail.data(), raw.data() + at, static_cast<std::size_t>(tail_bytes));
                const std::uint64_t extra = draft.active ? sizeof(std::uint32_t) + tail_bytes : 0U;
                auto payload = std::make_shared<PackedLaneState>(PackedLaneState{std::move(eng), std::move(draft)});
                const auto bytes = payload->engine.bytes + extra;
                return {std::move(payload), bytes};
            } else {
                return engine_.decode_slot_state(raw);
            }
        }
        throw std::logic_error("packed cohort: lane state files unavailable");
    }

    static constexpr auto kAbsent = std::numeric_limits<std::uint32_t>::max();
    Engine& engine_;
    std::uint32_t slots_, row_limit_, context_;
    std::uint32_t prompt_rows_ = row_limit_, prompt_members_ = slots_, group_rows_ = 0;
    const char* group_reason_ = "packed-slot-rows";
    bool ride_ = true, emits_first_ = true, chunked_ = false;
    PromptPieceRule pieces_{};
    PhaseProgram phase_{};
    std::vector<std::uint32_t> starts_, widths_, picks_, ids_;
    std::vector<float> logits_;
    std::vector<session::SlotRows> groups_;
    std::uint32_t packed_rows_ = 0;
    std::size_t pending_groups_ = 0;
    bool selected_commit_ = false;
    std::vector<std::uint32_t> discard_counts_;
    Drafts drafts_;
    std::vector<typename Drafts::Staged> staged_;
    EmbedBinder embed_binder_;
    std::vector<std::shared_ptr<const session::EmbedTable>> lane_embeds_;
    std::shared_ptr<const session::EmbedTable> empty_embed_;

    void append(std::uint32_t lane, std::uint32_t rows, std::uint32_t limit) {
        if (lane >= slots_ || starts_[lane] != kAbsent || rows == 0 || rows > limit - packed_rows_)
            throw std::invalid_argument("invalid packed cohort group");
        starts_[lane] = packed_rows_;
        widths_[lane] = rows;
        packed_rows_ += rows;
        groups_.push_back({lane, rows});
    }

    [[nodiscard]] std::uint32_t row(std::uint32_t lane, std::uint32_t offset) const {
        const auto start = starts_.at(lane);
        if (start == kAbsent || offset >= widths_[lane])
            throw std::logic_error("packed cohort score row is unavailable");
        return start + offset;
    }
};

}  // namespace strix::serve
