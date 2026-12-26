#pragma once

// Qwen Flash (HIP MTP engine) binding of the shared multi-request decoder (strix/serve/cohort_decode.hpp): the HIP twin
// of src/qwen35/cuda/cohort_backend.hpp. Scheduling, admission and acceptance belong to serve::CohortDecoder; this file
// only maps the decoder's lane calls onto the engine's slots (the MtpBatchRunner lane API):
// - prefill: the slot's whole tiled prompt; the first id is the prompt's own last-row prediction (prefill_emits_first).
// - propose_round / propose: the engine's cohort draft phase (hip_mtp_greedy_cohort_draft), one open cycle per lane.
// - verify: HipMtpWindowVerifier::forward_cohort over the owner chunks of strix::cohort_chunk_plan (each lane's rows on
//   the smallest 2/4/8-row prefix owner; padding rows are never read); top = the target selections of the real rows.
// - commit: commit_cohort keeps the decoder's rows, then finish_cycle publishes them to the lane's drafter.
// Every window row is its serial row's arithmetic (the engine's window invariant), so each request's ids equal its
// lone run whatever shares the pass.

#include "hip_mtp_decode_bridge.hpp"
#include "strix/cohort_small_plan.hpp"
#include "strix/cohort_step_plan.hpp"
#include "strix/spec/mtp/hip_mtp_greedy_runtime.hpp"
#include "strix/spec/mtp/hip_mtp_window_verifier.hpp"
#include "strix/serve/cohort_budget_tail.hpp"
#include "strix/serve/cohort_regimes.hpp"
#include "strix/serve/round_class_price.hpp"
#include "strix/known_window_cohort.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/profiles/qwen.hpp"
#include "strix/qwen/cohort_regime_seeds.hpp"
#include "strix/spec/draft/adaptive_draft.hpp"
#include "strix/serve/packed_slot_cohort.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::decode_cli {

class HipMtpCohortBackend final : public serve::CohortBackend {
    // The Flash binding supplies existing prompt, draft and selection hooks.
    // PackedSlotCohort owns row packing and the pending decode transaction.
    struct PackedSlots {
        HipMtpCohortBackend& binding;
        void configure_slots(std::uint32_t slots) {
            if (slots != binding.lanes_) throw std::logic_error("HIP packed slot count differs from the runner");
        }
        std::uint32_t vocab() const { return static_cast<std::uint32_t>(binding.runner_.vocabulary()); }
        void reset_slot(std::uint32_t) { throw std::logic_error("HIP Flash prompts use the tiled prompt pass"); }
        void release_slot(std::uint32_t slot) { binding.release(slot); }
        bool aborts_slot_windows() const { return true; }
        void forward_slots(std::span<const session::SlotRows> slots, std::span<const std::uint32_t> tokens,
                           std::uint32_t eager, std::span<std::uint32_t> top) {
            binding.forward_slots(slots, tokens, eager, top);
        }
        void commit_slots(std::span<const std::uint32_t> keep) { binding.commit_slots(keep); }
    };
public:
    static constexpr std::uint32_t kOwnerRows = 8;  // the largest prefix owner: one lane's window at most
    static constexpr std::uint32_t kWideRows = kCohortWidthLimits.front().joint_rows;
    static constexpr std::uint32_t kWideMinLanes = 5U;
    // Draft rows per lane by live lanes (serve::CohortConfig::max_draft_by_live): a round of at most
    // max(cohort_priced_rows(), 2 * lanes) rows (one 16-row cohort step by default; STRIX_COHORT_ROWS=32 = the joint
    // cycle's budget) on owners of at most 8 rows (strix::cohort_draft_rows_by_live), planned in cohort steps like the
    // joint cycle (plan_pass). The decoder buys rows by price inside it.
    // class_priced: the decoder prices each round's depth class before drafting (FAST / TURBO with
    // serve::round_class_price_enabled): the budget is the joint rows (strix::cohort_priced_rows(bool)).
    [[nodiscard]] static std::vector<std::uint32_t> draft_rows_by_live(std::uint32_t lanes, bool wide_verify,
                                                                       bool class_priced = false) {
        auto rows = cohort_draft_rows_by_live(cohort_round_budget(lanes, class_priced), kOwnerRows, lanes);
        if (!wide_verify) return rows;
        for (std::uint32_t live = kWideMinLanes; live <= lanes; ++live) {
            const auto width = std::min(live, kCohortOperatorMaxSessions);
            rows[live - 1U] = cohort_draft_rows_for_width(cohort_round_budget(width, class_priced), kOwnerRows, width);
        }
        return rows;
    }

    struct VerifyPolicy {
        bool wide_verify = false;
        bool plain_shared = false;
        bool incumbent_trial = false;
        bool speculation_floor = false;  // serve::CohortConfig::speculation_floor (qwen::profile::served_speculation_floor)
        std::uint32_t fixed_depth_rows = 0U;  // serve::CohortConfig::fixed_depth_rows (qwen::profile::served_fixed_depth_rows)
        std::string_view mode = "off";
        std::string_view costs_source = "off";
        serve::CohortRegimes regimes;
    };

    [[nodiscard]] static VerifyPolicy resolve_verify_policy(const Options& options, std::string_view model_name,
                                                            std::string_view gpu_arch = {}) {
        const bool qwen4 = model_name == model_data::qwen4_35b_a3b::name;
        const auto tier = options.product_profile.profile;
        const char* setting = strix::envcfg::text("STRIX_SERVE_COHORT_REGIMES");
        VerifyPolicy out;
        out.wide_verify = !options.baseline && strix::envcfg::strict_flag("STRIX_SERVE_WIDE_VERIFY", false);
        out.plain_shared = !options.baseline && strix::envcfg::strict_flag("STRIX_SERVE_COHORT_PLAIN_SHARED", false);
        out.speculation_floor = ::strix::qwen::profile::served_speculation_floor(
            qwen4 && model_data::qwen4_35b_a3b::drafter::policy::served_speculation_floor, options.baseline, tier);
        out.fixed_depth_rows = ::strix::qwen::profile::served_fixed_depth_rows(
            qwen4 ? model_data::qwen4_35b_a3b::drafter::policy::fixed_depth_rows::hip : 0, options.baseline, tier);
        out.incumbent_trial = qwen4 && setting && std::string_view(setting) == "off";
        if (options.baseline || !qwen4 || tier == profile::Name::quality) return out;
        const std::string_view mode_env = setting ? std::string_view(setting) : std::string_view{};
        const char* costs = (mode_env.empty() || mode_env == "auto")
            ? strix::envcfg::text("STRIX_SERVE_COHORT_REGIME_COSTS")
            : nullptr;
        const auto resolved = qwen::resolve_cohort_regimes(
            options.baseline, model_name, tier, mode_env,
            costs ? std::string_view(costs) : std::string_view{}, gpu_arch);
        out.mode = resolved.mode;
        out.costs_source = resolved.costs_source;
        out.regimes = resolved.regimes;
        return out;
    }

    // Binds the lane-prompt pieces (bind_prompt_pieces) too: call it after set_phase_program.
    [[nodiscard]] serve::CohortConfig cohort_config(bool drafts, bool lane_spec) {
        serve::CohortConfig config;
        if (config.lagged_commit) {
            const auto* reason = serve::lagged_commit_decline(drafts, lane_spec, lags_resident_greedy());
            config.lagged_commit = reason == nullptr;
            std::fprintf(stderr, "qwen HIP cohort lagged_commit requested=1 effective=%u reason=%s\n",
                         config.lagged_commit ? 1U : 0U, reason ? reason : "admitted");
        }
        // Device drafts own each lane's window proposals (forward_round requires verify rows to be a prefix of
        // st.drafts); per-slot n-gram/frame/context/block drafters live inside HipMtpGreedyRuntime, not CohortDecoder.
        config.context_draft = false;
        config.max_draft = drafts ? kOwnerRows - 1U : 0U;
        if (drafts)
            config.max_draft_by_live = draft_rows_by_live(static_cast<std::uint32_t>(runner_.slots_capacity), wide_verify_,
                                                          class_priced_ && serve::round_class_price_enabled());
        // The round class price is a FAST / TURBO schedule: EXACT keeps the configured step budget and the drafted
        // depth independent of measured round walls.
        config.round_class_price = class_priced_;
        config.price_mixed_rows = lane_spec;
        config.prompt_slice = max_positions_;
        config.prompt_share = 0;
        config.trace_steps = trace();
        bind_prompt_pieces(config);
        return config;
    }
    // Shared chunked prefill (serve::bind_mixed_service): beside decoding lanes a prompt is handed in pieces of one
    // prompt tile T (prompt share 0: one decode round per piece) and the lane's prompt advances unit by unit as they
    // arrive (prefill_request). Whole prompts when no lane decodes. Off: STRIX_SERVE_PROMPT_PIECES=0, a co-forward
    // phase program (its prompt rides the verify step as one lone tiled run), no tiled prompt, or a context <= T.
    void bind_prompt_pieces(serve::CohortConfig& config) {
        const auto tile = runner_.tile_rows();
        const char* reason = phase_.enabled ? "co-forward" : tile == 0U ? "no-tiled-prompt" : nullptr;
        pieces_ = false;
        if (reason == nullptr) {
            serve::bind_mixed_service(config, {tile, 0.0}, kPieceRule, max_positions_);
            pieces_ = config.prompt_slice_decoding != 0U;
            if (!pieces_) reason = tile >= max_positions_ ? "context-within-one-tile" : "off-switch";
        }
        std::fprintf(stderr, "qwen prompt pieces: %s rows=%u share=%g%s%s\n", pieces_ ? "on" : "off",
                     config.prompt_slice_decoding, config.prompt_share, reason ? " reason=" : "", reason ? reason : "");
    }
    // Any cut keeps the bits: the lane runs only whole units of its own prompt (lane_prompt_advance), so a piece end
    // inside a unit only moves that unit to the call that reaches past it.
    [[nodiscard]] serve::PromptPieceRule prompt_piece_rule() const override {
        return pieces_ ? kPieceRule : serve::PromptPieceRule{};
    }

    // The request's constraint (the HTTP layer's per-request MtpConstraintRow over the same ConstraintSelection as the
    // decoder's selection transaction), by request id; null = the request is not served with an in-pass selection.
    using ConstraintOf = std::function<std::shared_ptr<MtpConstraintRow>(std::uint64_t request_id)>;
    // The request's image prompt (--vision, deferred), by request id; bound at admission through bind_lane (an image
    // request carries kImageTrait). Null = text.
    using ImageOf = std::function<std::shared_ptr<HipImagePrompt>(std::uint64_t request_id)>;
    static constexpr std::uint32_t kImageTrait = 0x494d4731U;
    HipMtpCohortBackend(MtpBatchRunner& runner, std::uint32_t max_positions, bool wide_verify, ConstraintOf constraint_of = {},
                        bool full_draft_round = false, serve::CohortRegimes regimes = {}, ImageOf image_of = {},
                        std::optional<bool> plain_shared = std::nullopt)
        : constraint_of_(std::move(constraint_of)), image_of_(std::move(image_of)), runner_(runner), lanes_(static_cast<std::uint32_t>(runner.slots())), max_positions_(max_positions),
          wide_verify_(wide_verify),
          plain_shared_(plain_shared ? *plain_shared : strix::envcfg::strict_flag("STRIX_SERVE_COHORT_PLAIN_SHARED", false)),
          full_draft_round_(full_draft_round), regimes_(regimes), state_(lanes_) {
        if (lanes_ == 0U || max_positions_ < kOwnerRows) throw std::invalid_argument("cohort backend: slots and context");
        runner_.use_external_scheduler();
        if (strix::envcfg::flag("STRIX_HIP_PACKED_SLOTS", false))
            packed_.emplace(packed_slots_, lanes_, rows_per_forward(), max_positions_);
    }
    HipMtpCohortBackend(const HipMtpCohortBackend&) = delete;
    HipMtpCohortBackend& operator=(const HipMtpCohortBackend&) = delete;

    [[nodiscard]] std::uint32_t lanes() const override { return lanes_; }
    [[nodiscard]] std::uint32_t rows_per_forward() const override {
        return wide_verify_ ? std::min(kWideRows, rows_per_round()) : rows_per_round();
    }
    [[nodiscard]] std::uint32_t rows_per_round() const override { return kOwnerRows * lanes_; }
    [[nodiscard]] serve::CohortVerifyWork verify_work() const override { return verify_work_; }
    [[nodiscard]] std::uint32_t max_positions() const override { return max_positions_; }
    [[nodiscard]] std::uint32_t max_window(std::uint32_t lane) const override {
        const auto& slot = runner_.lane(lane);
        // An image lane below its override boundary verifies its pending row alone (forward_round), eager, under its scope.
        if (runner_.lane_image_bound(lane)) return 1U;
        const auto rows = slot.window ? std::min<std::uint32_t>(kOwnerRows, slot.window->logical_rows()) : 1U;
        if (!slot.greedy) return rows;
        if (regime_ == serve::CohortRegime::incumbent) {
            // Only windows forward_round can give a prefix owner (its cohort_owner_rows): past the lineage history cap
            // or the context room no owner fits and the lane steps its pending row alone. Every owner fits: `rows`.
            const auto* verifier = slot.greedy->window_verifier();
            const auto& session = slot.greedy->target_session();
            return cohort_max_window(rows, [&](std::uint32_t owner) {
                return verifier && verifier->cohort_fits(session, owner, owner - 1U, max_positions_);
            });
        }
        auto admitted = 1U;
        for (auto owner = 2U; owner <= rows && fits_prefix(lane, owner, owner); owner *= 2U) admitted = owner;
        return admitted;
    }
    // Image requests: the lane's image prompt by request id (traits carry kImageTrait; text requests make no call).
    void bind_lane(std::uint32_t lane, std::uint64_t request_id, std::span<const std::uint32_t> traits) override {
        auto& st = state_.at(lane);
        st.image.reset();
        if (std::find(traits.begin(), traits.end(), kImageTrait) == traits.end()) return;
        st.image = image_of_ ? image_of_(request_id) : nullptr;
        if (!st.image) throw std::invalid_argument("cohort backend: an image request without its image prompt");
    }
    void bind_cache_conversation(std::uint32_t lane, std::string_view id, bool retain) override {
        state_.at(lane).conversation = {std::string(id), retain ? serve::CacheRetention::server_policy : serve::CacheRetention::no_store};
    }

    [[nodiscard]] bool prefill_emits_first() const override { return true; }
    // Phase-program co-forward (serve::PhaseProgram): a prompt runs as its lone tiled run (prefill_scoped) and the
    // decode rows as verify, in one scheduler step; the first id stays in the lane's pending state (prefill_top).
    void set_phase_program(serve::PhaseProgram program) { phase_ = program; }
    [[nodiscard]] serve::PhaseProgram phase_program() const override { return phase_; }
    // The decoder's own prompt calls carry the whole prompt (CohortPrefillScope::prompt): a prompt handed in pieces
    // starts on its first piece and runs the units the handed rows reach (lane_prompt_advance); its last piece ends it.
    // A whole prompt, an image prompt and a call without the whole prompt keep prefill_scoped.
    void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                         const serve::CohortPrefillScope& scope) override {
        auto& st = state_.at(lane);
        if (first) st.stepped = pieces_ && !scope.final && !st.image && scope.prompt.size() == scope.prompt_rows &&
                                tokens.size() < scope.prompt.size() && std::equal(tokens.begin(), tokens.end(), scope.prompt.begin());
        if (!st.stepped) return prefill_scoped(lane, tokens, first, scope.prompt_rows);
        try {
            if (first) {
                st.prompt.assign(scope.prompt.begin(), scope.prompt.end());
                st.open = false;
                st.handed = 0;
                st.ended = false;
                runner_.lane_prompt_begin(lane, st.prompt, st.sampler, st.constraint, {}, st.conversation);
            }
            if (st.handed + tokens.size() > st.prompt.size() || (scope.final && st.handed + tokens.size() != st.prompt.size()) ||
                !std::equal(tokens.begin(), tokens.end(), st.prompt.begin() + static_cast<std::ptrdiff_t>(st.handed)))
                throw std::logic_error("cohort backend: a prompt piece out of step with the lane's prompt");
            st.handed += tokens.size();
            if (trace()) std::fprintf(stderr, "cohort backend: lane %u prompt piece %zu rows to %llu of %zu\n", lane,
                                      tokens.size(), static_cast<unsigned long long>(st.handed), st.prompt.size());
            // A last unit reaching past a piece end may end the prompt before its last piece: the piece then only counts.
            if (!st.ended) st.ended = runner_.lane_prompt_advance(lane, scope.final ? UINT64_MAX : st.handed);
            if (scope.final && !st.ended) throw std::logic_error("cohort backend: the lane's prompt did not end on its last piece");
        } catch (...) {
            st.stepped = false;
            st.ended = false;
            report("prefill");
            throw;
        }
        if (!scope.final) return;
        st.stepped = false;
        st.ended = false;
        lane_ready(lane);
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        const auto held = first ? 0U : state_.at(lane).prompt.size();
        prefill_scoped(lane, tokens, first, held + tokens.size());
    }
    // The tiled prompt reads the whole prompt in one run: slices are collected until the last one.
    void prefill_scoped(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                        std::uint64_t prompt_tokens) override {
        auto& st = state_.at(lane);
        if (first) {
            st.prompt.clear();
            st.open = false;
        }
        st.prompt.insert(st.prompt.end(), tokens.begin(), tokens.end());
        if (st.prompt.size() < prompt_tokens) return;
        if (st.prompt.size() != prompt_tokens) throw std::logic_error("cohort backend: prompt slices exceed the prompt");
        if (trace()) std::fprintf(stderr, "cohort backend: lane %u prompt %zu rows\n", lane, st.prompt.size());
        try {
            runner_.lane_prompt(lane, st.prompt, st.sampler, st.constraint, st.image, st.conversation);
        } catch (...) {
            report("prefill");
            throw;
        }
        lane_ready(lane);
    }
    // Grouped whole prompts (serve::plan_prefill_group): the runner's own prompt groups (segmented tiled blocks and
    // serial-suffix window cohorts, MtpBatchRunner::lane_prompt_group); every member's bits equal its lone prompt.
    [[nodiscard]] serve::PrefillGroupCapacity prompt_group_capacity() const override {
        if (!runner_.prompt_groups_on() && !runner_.prompt_cohort_on()) {
            auto capacity = CohortBackend::prompt_group_capacity();
            capacity.reason = "qwen-prompt-group-and-window-off";
            return capacity;
        }
        // The runner's prompt group sweeps every prefilling slot into its pass: none while a lane's prompt is in pieces.
        if (std::any_of(state_.begin(), state_.end(), [](const Lane& st) { return st.stepped; }))
            return serve::PrefillGroupCapacity::refused("qwen-prompt-piece-open");
        serve::PrefillGroupCapacity c;
        c.members = lanes_;
        c.reason = "hip-mtp-runner-groups";
        return c;
    }
    void prefill_group(std::span<const serve::CohortPrompt> members) override {
        std::vector<std::size_t> indices;
        std::vector<std::span<const std::uint32_t>> prompts;
        for (const auto& m : members) {
            auto& st = state_.at(m.lane);
            if (!m.first) throw std::logic_error("cohort backend: a grouped prompt must be whole");
            st.prompt.assign(m.tokens.begin(), m.tokens.end());
            st.open = false;
            indices.push_back(m.lane);
        }
        std::vector<std::shared_ptr<TokenSampler>> samplers;
        std::vector<std::shared_ptr<MtpConstraintRow>> constraints;
        std::vector<std::shared_ptr<HipImagePrompt>> images;
        std::vector<MtpCacheConversation> conversations;
        // Each request's cancel signal reaches its lane (restore poll and prompt units of lane_prompt_group).
        std::vector<std::function<bool()>> cancels;
        for (const auto& m : members) cancels.push_back(m.cancelled ? *m.cancelled : std::function<bool()>{});
        bool any_image = false;
        for (const auto i : indices) {
            prompts.emplace_back(state_[i].prompt);
            samplers.push_back(state_[i].sampler);
            constraints.push_back(state_[i].constraint);
            images.push_back(state_[i].image);
            conversations.push_back(state_[i].conversation);
            any_image = any_image || static_cast<bool>(state_[i].image);
        }
        if (trace()) std::fprintf(stderr, "cohort backend: prompt group of %zu lanes\n", indices.size());
        guarded("prefill_group", [&] {
            runner_.lane_prompt_group(indices, prompts, samplers, constraints,
                                      any_image ? std::span<const std::shared_ptr<HipImagePrompt>>(images)
                                                : std::span<const std::shared_ptr<HipImagePrompt>>{},
                                      conversations, cancels);
        });
        // A member cancelled inside the group holds no pending row; the scheduler ends it as cancelled.
        for (const auto i : indices)
            if (!runner_.lane_cancelled(i)) lane_ready(static_cast<std::uint32_t>(i));
    }
    // A lane whose native owner the runner retired (indeterminate restore fence): admission never selects it.
    [[nodiscard]] bool lane_retired(std::uint32_t lane) const override { return runner_.lane_retired(lane); }
    [[nodiscard]] std::uint32_t prefill_top(std::uint32_t lane) override {
        return runner_.lane(lane).pending.predicted_token();
    }

    // keep: the route is not FAST / TURBO. Every tier now takes the owner-width step plan (cohort_plan_step_rows);
    // EXACT routes keep the configured cohort step (the former 16-row / per-member order) only with
    // STRIX_COHORT_EXACT_CONFIGURED_STEP=1 (strix::cohort_keep_configured_step).
    // FAST / TURBO (keep false) also take the joint priced budget under the decoder's round class price; EXACT keeps
    // the step budget. Call before cohort_config.
    void keep_configured_step(bool keep) noexcept {
        if (strix::cohort_keep_configured_step(!keep, strix::cohort_exact_configured_step_requested())) wide_rows_complete_ = true;
        class_priced_ = !keep;
    }

    // Sampled requests (serve::CohortBackend::bind_sampler): the decoder's sampler becomes the slot's request sampler,
    // as the batched route's own admission sets it. The engine then draws on the device exactly as that route does:
    // the prompt's final row through the tiled prompt's final sampler, every verify window through the window
    // verifier's sampled selection (all rows at once, the coupled stopping rule, drafted distributions), counting each
    // decision once on this sampler. sample_final / sample_row hand the decoder those ids; they never draw again.
    void bind_sampler(std::uint32_t lane, const std::shared_ptr<TokenSampler>& sampler) override {
        state_.at(lane).sampler = sampler;
    }
    // Constrained requests (serve::CohortBackend::bind_selection): as on the batched route, the prompt's final row
    // selects through the request's MtpConstraintRow (committed with the prompt) and every verify window runs the
    // decoder's transaction inside the pass (HipMtpCohortVerifyRequest::transaction: reset, expect, row selection on
    // the device's logits, decided prefix); commit seals it and the receipt is published once the rows are committed.
    // The window's selection stops at the request's stop ids, as the batched route's (its stop_tokens): a row after a
    // selected EOS is never decided, so a drafted EOS cannot walk the selection into its terminal-state refusal.
    bool bind_selection(std::uint32_t lane, std::uint64_t request_id,
                        const std::shared_ptr<MtpSelectionTransaction>& selection,
                        std::span<const std::uint32_t> stop) override {
        auto& st = state_.at(lane);
        st.constraint = constraint_of_ ? constraint_of_(request_id) : nullptr;
        st.selection = st.constraint ? selection : nullptr;
        if (st.selection) st.stop.assign(stop.begin(), stop.end());
        else st.stop.clear();
        return st.constraint != nullptr;
    }
    [[nodiscard]] PassSelection pass_selection(std::uint32_t lane) override {
        const auto& st = state_.at(lane);
        if (!st.selection || !step_) throw std::logic_error("cohort backend: a pass selection outside its window");
        return {st.selected, st.refusal};
    }
    [[nodiscard]] bool samples_on_device() const override { return true; }
    [[nodiscard]] bool samples_rejection_windows() const override { return true; }
    [[nodiscard]] std::span<const std::uint32_t> decided_sample_rows(std::uint32_t lane) const override {
        const auto& st = state_.at(lane);
        if (step_ && st.sampler && !st.sampler->coupled()) return st.decided;
        return {};
    }
    [[nodiscard]] bool reads_window_rows() const override { return true; }
    std::uint32_t sample_final(std::uint32_t lane, TokenSampler& sampler, std::uint64_t position) override {
        const auto& st = state_.at(lane);
        if (st.sampler.get() != &sampler) throw std::logic_error("cohort backend: a sample of a lane without its sampler");
        if (!step_) return prefill_top(lane);  // the prompt's final row, drawn by the tiled prompt
        return sample_row(lane, 0U, sampler, position);
    }
    std::uint32_t sample_row(std::uint32_t lane, std::uint32_t row, TokenSampler& sampler, std::uint64_t) override {
        const auto& st = state_.at(lane);
        if (st.sampler.get() != &sampler || !step_) throw std::logic_error("cohort backend: a window sample outside its window");
        if (row >= st.decided.size()) throw std::logic_error("cohort backend: a window row the device sampling did not decide");
        return st.decided[row];
    }

    [[nodiscard]] std::uint32_t bind_decode_round(std::span<const std::uint32_t> lanes, std::uint32_t offered,
                                                  std::uint32_t spare) override {
        // One decode round is one A/B cohort cycle (STRIX_COHORT_AB): the parity it begins on holds for its drafts,
        // windows and commit, then the cycle advances (end_ab_round); a round that never committed advances it here.
        if (known_window_cohort_ab() && lanes.size() > 1U) {
            ab_round_.abandon();
            ab_round_.begin();
        }
        regime_ = select_regime(lanes);
        regime_lanes_.clear();
        if (regime_ == serve::CohortRegime::incumbent) return offered;
        regime_lanes_.assign(lanes.begin(), lanes.end());
        round_begin_ = std::chrono::steady_clock::now();
        const auto width = static_cast<unsigned>(lanes.size());
        auto cap = std::min({offered, spare / width, regimes_.admitted_cap(regime_, width)});
        for (const auto lane : lanes) cap = std::min(cap, max_window(lane) - 1U);
        round_acceptance_ = regime_ == serve::CohortRegime::wide ? acceptance(lanes) : 0.0;
        offered_depth_ = regime_prices_.depth(regime_, width, cap, round_acceptance_);
        price_shape_ = offered_depth_ == 0U;
        return offered_depth_;
    }

    [[nodiscard]] std::uint32_t draft_cap_by_width(std::span<const std::uint32_t> lanes,
                                                   std::uint32_t incumbent) const override {
        const auto regime = select_regime(lanes);
        return regime == serve::CohortRegime::incumbent ? incumbent
            : regimes_.admitted_cap(regime, static_cast<unsigned>(lanes.size()));
    }

    [[nodiscard]] std::uint32_t decode_round_rows(std::span<const std::uint32_t> lanes,
                                                 std::uint32_t offered) const override {
        const auto regime = select_regime(lanes);
        return regime == serve::CohortRegime::incumbent ? offered
            : std::min(offered, serve::CohortRegimes::row_budget(regime));
    }

    [[nodiscard]] std::uint32_t decode_rows_per_forward(std::span<const std::uint32_t> lanes) const override {
        const auto regime = select_regime(lanes);
        return regime == serve::CohortRegime::incumbent ? rows_per_forward()
            : std::min(rows_per_round(), serve::CohortRegimes::row_budget(regime));
    }

    [[nodiscard]] bool uses_bound_decode_depth() const override {
        return regime_ != serve::CohortRegime::incumbent;
    }

    // A lone live text greedy lane runs the single-request cycle (MtpBatchRunner::solo_cycle = mtp_native_cycle, the
    // command's own loop body) on the lane's greedy runtime, which slot start configures as that command does (window
    // verifier and its controller, wide copy, context draft, history copy). Sampled, selected, image and packed lanes
    // keep the cohort pass. STRIX_SERVE_NATIVE_CYCLE=0 (set_native_cycle(false)) keeps the cohort pass for every lane.
    void set_native_cycle(bool on) noexcept { native_cycle_ = on; }
    [[nodiscard]] bool native_cycle_available(std::uint32_t lane) const override {
        if (!native_cycle_ || packed_ || lane >= state_.size()) return false;
        const auto& st = state_[lane];
        if (st.open || st.sampler || st.constraint || st.selection || st.image || runner_.lane_image_bound(lane)) return false;
        const auto& slot = runner_.lane(lane);
        return slot.greedy && slot.pending.valid() && !slot.request.sampler && !slot.request.constraint;
    }
    NativeCycle native_cycle(std::uint32_t lane, std::uint32_t anchor, std::uint64_t /*position*/, std::uint32_t room,
                             std::span<const std::uint32_t> stops, std::vector<std::uint32_t>& out) override {
        if (!native_cycle_available(lane) || room == 0U) throw std::logic_error("cohort backend: native cycle unavailable");
        auto& slot = runner_.lane(lane);
        if (slot.pending.predicted_token() != anchor)
            throw std::logic_error("cohort backend: the decoder's anchor differs from the lane's pending row");
        const auto start = std::chrono::steady_clock::now();
        auto cycle = runner_.solo_cycle(slot, room, stops);
        auto& result = cycle.result;
        if (result.emitted_tokens.empty() || result.emitted_tokens.size() > room || result.selection_failure)
            throw std::runtime_error("cohort backend: the native cycle made no admissible progress");
        NativeCycle record;
        record.proposed = result.proposed_candidates;
        record.accepted = std::min(result.accepted_candidates, result.proposed_candidates);
        record.rows = record.proposed + 1U;
        record.verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        out.assign(result.emitted_tokens.begin(), result.emitted_tokens.end());
        publish(lane, std::move(result), out.back());
        return record;
    }

    [[nodiscard]] bool device_drafts() const override { return true; }
    void propose_round(std::span<const serve::CohortProposal> lanes) override {
        guarded("propose_round", [&] {
            if (regime_ != serve::CohortRegime::incumbent)
                price_shape_ = lanes.size() == regime_lanes_.size() &&
                    std::ranges::all_of(lanes, [&](const auto& lane) { return lane.room == offered_depth_; });
            std::vector<Open> open;
            for (const auto& p : lanes) open.push_back({p.lane, p.room});
            draft(open);
        });
    }
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) override {
        auto& st = state_.at(lane);
        if (!st.open) guarded("propose", [&] {
            const Open one[1] = {{lane, room}};
            draft(one);
        });
        const auto n = std::min<std::size_t>(room, st.drafts.size());
        tokens.assign(st.drafts.begin(), st.drafts.begin() + static_cast<std::ptrdiff_t>(n));
        probability.assign(st.probabilities.begin(),
                           st.probabilities.begin() + static_cast<std::ptrdiff_t>(std::min(n, st.probabilities.size())));
    }

    void verify(std::span<const serve::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        if (step_) throw std::logic_error("cohort backend: verify while a window is pending");
        verify_work_ = {};
        if (packed_ && packed_admitted(groups)) {
            packed_->verify(groups, tokens, top);
            packed_pending_ = true;
        } else {
            groups_.assign(groups.begin(), groups.end());
            forward_round(tokens, top, false);
        }
    }

    void commit(std::span<const std::uint32_t> accept) override {
        if (!packed_pending_) {
            commit_round(accept, false);
            end_ab_round(accept);
            return;
        }
        try {
            packed_->commit(accept);
            packed_pending_ = false;
            end_ab_round(accept);
        } catch (...) {
            packed_pending_ = false;
            packed_.reset();
            throw;
        }
    }

    [[nodiscard]] bool aborts_verify_lanes() const override { return packed_pending_; }
    void discard_verify() override {
        if (!packed_pending_) return;
        try {
            packed_->discard_verify();
            packed_pending_ = false;
        } catch (...) {
            packed_pending_ = false;
            packed_.reset();
            throw;
        }
    }

private:
    [[nodiscard]] double acceptance(std::span<const std::uint32_t> lanes) const {
        double sum = 0.0;
        for (const auto lane : lanes) sum += state_[lane].first_draft.rate();
        return sum / static_cast<double>(lanes.size());
    }

    [[nodiscard]] serve::CohortRegime select_regime(std::span<const std::uint32_t> lanes) const {
        const auto candidate = regimes_.select(static_cast<unsigned>(lanes.size()));
        if (candidate == serve::CohortRegime::incumbent || packed_) return serve::CohortRegime::incumbent;
        // A constrained lane joins the speculative and batched regimes: fits_pending already proves its prefix
        // owner serial equivalent (cohort_prefix_fits), and its window keeps only the decoder's rows (forward_round).
        if (std::ranges::any_of(lanes, [&](std::uint32_t lane) {
                const auto& st = state_[lane];
                const bool image_bound = runner_.lane_image_bound(lane);
                return strix::cohort_regime_lane_declines(!!st.sampler, !!st.selection, image_bound,
                                                          !image_bound && fits_pending(lane),
                                                          candidate == serve::CohortRegime::wide);
            })) return serve::CohortRegime::incumbent;
        return candidate;
    }

    bool packed_admitted(std::span<const serve::CohortGroup> groups) const {
        for (const auto& g : groups)
            if (runner_.lane_image_bound(g.lane)) return false;  // image rows below the boundary: the eager lone row
        return !groups.empty() && std::ranges::all_of(groups, [&](const auto& group) {
            const auto& state = state_.at(group.lane);
            if (state.sampler || state.selection) return false;
            return cohort_owner_rows(group.rows, [&](std::uint32_t rows) {
                return fits(group.lane, rows, true);
            }) != 0U;
        });
    }

    void forward_slots(std::span<const session::SlotRows> slots, std::span<const std::uint32_t> tokens,
                       std::uint32_t eager, std::span<std::uint32_t> top) {
        if (eager != 0U) throw std::logic_error("HIP Flash prompts use the tiled prompt pass");
        groups_.clear();
        for (const auto& slot : slots) groups_.push_back({slot.slot, slot.rows});
        forward_round(tokens, top, true);
        if (!packed_receipt_ && std::ranges::any_of(chunks_, [](std::size_t n) { return n > 1U; })) {
            std::fprintf(stderr, "cohort backend: packed slot forward/commit active groups=%zu\n", slots.size());
            packed_receipt_ = true;
        }
    }

    void commit_slots(std::span<const std::uint32_t> keep) {
        commit_round(keep, true);
        end_ab_round(keep);
    }
    void end_ab_round(std::span<const std::uint32_t> accept) {
        std::uint64_t emitted = 0;
        for (const auto a : accept) emitted += a;
        ab_round_.end(emitted);
    }

    void forward_round(std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top, bool packed) {
        const auto same_lanes = std::ranges::equal(groups_, regime_lanes_, {}, &serve::CohortGroup::lane);
        pass_regime_ = same_lanes ? regime_ : serve::CohortRegime::incumbent;
        const bool budget_tail = !packed && pass_regime_ == serve::CohortRegime::incumbent &&
            groups_.size() <= serve::CohortRegimes::max_speculative && cohort_auto() &&
            !known_window_cohort_feature_off("budget_tail") &&
            serve::cohort_budget_tail_fits(budget_tail_groups(), kOwnerRows, kWideRows,
                [&](const serve::CohortGroup& group, std::uint32_t owner) {
                    // A sampled or constrained window of two or more rows on a serial-equivalent owner
                    // (fits_prefix) joins the wide pass; its lone pending row verifies alone (forward_round).
                    const auto& state = state_.at(group.lane);
                    return strix::cohort_budget_tail_lane_admitted(group.rows, state.sampler || state.selection,
                        runner_.lane_image_bound(group.lane), [&] { return fits_prefix(group.lane, owner, group.rows); });
                });
        // Use the batched target plan without changing the round's draft offer or price samples.
        const auto regime = budget_tail ? serve::CohortRegime::batched : pass_regime_;
        const bool tiled_wide = regime != serve::CohortRegime::incumbent;
        const bool wide = tiled_wide || (wide_verify_ && groups_.size() >= kWideMinLanes);
        regime_lanes_.clear();
        regime_ = serve::CohortRegime::incumbent;
        try {
            std::vector<Open> closed;
            for (const auto& g : groups_)
                if (!state_.at(g.lane).open) closed.push_back({g.lane, 0U});
            if (!closed.empty()) draft(closed);
            step_ = true;
            first_row_.assign(groups_.size(), 0U);
            solo_.clear();
            solo_.resize(groups_.size());
            std::vector<std::size_t> shared;  // the groups of the shared pass, with their prefix owners
            std::vector<std::uint32_t> owners;
            std::size_t off = 0;
            for (std::size_t i = 0; i < groups_.size(); ++i) {
                const auto& g = groups_[i];
                auto& slot = runner_.lane(g.lane);
                auto& st = state_[g.lane];
                if (g.rows == 0U || off + g.rows > tokens.size() || tokens[off] != slot.pending.predicted_token())
                    throw std::logic_error("cohort backend: a verify group does not start at the lane's pending token");
                // The decoder's draft rows are a prefix of the lane's drafts. The window runs on the drafts, on the
                // smallest 2/4/8-row owner that holds the decoder's rows: rows past them are computed, never read or kept.
                const auto first = tokens.begin() + static_cast<std::ptrdiff_t>(off + 1U);
                if (g.rows - 1U > st.drafts.size() ||
                    !std::equal(first, first + static_cast<std::ptrdiff_t>(g.rows - 1U), st.drafts.begin()))
                    throw std::logic_error("cohort backend: the verify rows are not the lane's drafts");
                st.decided.clear();
                st.selected = 0;
                st.refusal.clear();
                // Every lane's window carries all its drafts (rows past the decoder's are computed, never kept), as
                // the private route's cohort window does. A sampled window's decoder keeps a prefix of the decided
                // rows; a constrained window keeps every row its selection decides (the sealed receipt covers
                // them), so its selection decides at most the decoder's rows (selection_rows, plan_pass).
                const auto width = packed || regime != serve::CohortRegime::incumbent || st.selection
                    ? static_cast<std::size_t>(g.rows - 1U) : st.drafts.size();
                st.candidates.assign(st.drafts.begin(), st.drafts.begin() + static_cast<std::ptrdiff_t>(width));
                // An image lane below its override boundary: no shared window; its pending row verifies alone below.
                const bool image_bound = runner_.lane_image_bound(g.lane);
                if (image_bound && packed) throw std::logic_error("cohort backend: an image lane below its boundary in a packed pass");
                if (image_bound) st.candidates.clear();
                else if (st.image) runner_.lane_image_release(g.lane);
                st.candidate_p.clear();
                if (st.probabilities.size() == st.drafts.size())
                    st.candidate_p.assign(st.probabilities.begin(),
                                          st.probabilities.begin() + static_cast<std::ptrdiff_t>(width));
                first_row_[i] = static_cast<std::uint32_t>(off);
                off += g.rows;
                // An exact R2 owner can carry the pending row of a plain greedy lane.
                // Its second input is padding and the scheduler can only keep row zero.
                std::uint32_t owner = 0;
                if (regime != serve::CohortRegime::incumbent) {
                    // The explicit trial lends a plain row an R2 prefix owner when another lane can share the pass;
                    // a sampled or constrained lone pending row verifies alone.
                    if (g.rows == 1U) {
                        if (strix::cohort_policy_row_verifies_alone(g.rows, st.sampler || st.selection)) continue;
                        if (plain_shared_) {
                            if (!strix::cohort_plain_lane_shares_pass(groups_.size(), fits_pending(g.lane), false)) continue;
                        } else if (regime == serve::CohortRegime::wide || groups_.size() == 1U) continue;
                    }
                    owner = cohort_owner_rows(g.rows, [&](std::uint32_t rows) {
                        return fits_prefix(g.lane, rows, g.rows);
                    });
                } else if (!packed && st.candidates.empty()) {
                    if ((!wide && !plain_shared_) ||
                        !strix::cohort_plain_lane_shares_pass(groups_.size(), fits_pending(g.lane),
                                                              image_bound || st.sampler || st.selection)) continue;
                    owner = 2U;
                } else {
                    owner = cohort_owner_rows(g.rows, [&](std::uint32_t rows) { return fits(g.lane, rows, packed); });
                }
                if (owner == 0U)
                    throw std::runtime_error("cohort backend: lane " + std::to_string(g.lane) + " window of " +
                                             std::to_string(g.rows) + " rows fits no prefix owner");
                shared.push_back(i);
                owners.push_back(owner);
            }
            // One-row lanes that cannot fit a physical prefix owner use the serial verifier.
            std::size_t next_shared = 0;
            for (std::size_t i = 0; !packed && i < groups_.size(); ++i) {
                if (next_shared < shared.size() && shared[next_shared] == i) {
                    ++next_shared;
                    continue;
                }
                const auto lane = groups_[i].lane;
                auto& slot = runner_.lane(lane);
                auto& r = *slot.greedy;
                auto& st = state_[lane];
                const HipImagePrompt::Use image_use(slot.request.image);  // its own scope (no-op for text / released)
                auto verified = r.window_verifier()->verify(r.target_session(), r.target_dispatcher(), slot.pending, {},
                                                            max_positions_, {}, {}, {}, {}, st.selection.get());
                ++verify_work_.passes;
                ++verify_work_.physical_rows;
                verify_work_.max_pass_rows = std::max(verify_work_.max_pass_rows, 1U);
                if (st.selection) {
                    // a lone constrained row: decided, or refused by the policy (no row)
                    st.selected = static_cast<std::uint32_t>(verified.emitted_tokens.size());
                    if (st.selected > 1U) throw std::logic_error("cohort backend: a lone pending row decided more than one row");
                    if (verified.selection_failure) st.refusal = *verified.selection_failure;
                    if (st.selected != 0U) top[first_row_[i]] = verified.emitted_tokens.front();
                    solo_[i].emplace(std::move(verified));
                    continue;
                }
                if (verified.emitted_tokens.size() != 1U)
                    throw std::logic_error("cohort backend: a lone pending row did not decide exactly one row");
                top[first_row_[i]] = verified.emitted_tokens.front();
                if (state_[lane].sampler) state_[lane].decided.assign(1U, verified.emitted_tokens.front());
                solo_[i].emplace(std::move(verified));
            }
            requests_.clear();
            request_group_.clear();
            primaries_.clear();
            primary_owners_.clear();
            chunks_.clear();
            pass_chunks_.clear();
            if (!shared.empty()) plan_pass(shared, owners, wide, packed, regime);
            if (trace()) {
                const auto name = serve::cohort_regime_name(regime);
                std::fprintf(stderr, "cohort backend: pass lanes %zu forwards %u chunks %zu solo %zu "
                             "rows=%zu physical=%u peak=%u regime=%.*s budget_tail=%u\n",
                             requests_.size(), verify_work_.passes, chunks_.size(), groups_.size() - shared.size(),
                             tokens.size(), verify_work_.physical_rows, verify_work_.max_pass_rows,
                             static_cast<int>(name.size()), name.data(), static_cast<unsigned>(budget_tail));
            }
            if (shared.empty()) return;
            pass_ = HipMtpWindowVerifier::forward_cohort(requests_, primaries_, chunks_, pass_chunks_, tiled_wide);
            for (std::size_t a = 0; a < requests_.size(); ++a) {
                const auto i = request_group_[a];
                const auto selected = HipMtpWindowVerifier::selected(*pass_, a);
                auto& st = state_[groups_[i].lane];
                if (st.sampler) {
                    // device sampling decides a prefix (it stops after a rejected draft); the decoder asks no further
                    if (selected.empty()) throw std::logic_error("cohort backend: a sampled window decided no row");
                    const auto n = std::min<std::size_t>(selected.size(), groups_[i].rows);
                    st.decided.assign(selected.begin(), selected.begin() + static_cast<std::ptrdiff_t>(n));
                    std::copy_n(st.decided.begin(), n, top.begin() + first_row_[i]);
                    continue;
                }
                if (st.selection) {
                    // the selection's decided prefix (rows after a corrected draft are not decided), or its refusal
                    if (selected.size() > groups_[i].rows)
                        throw std::logic_error("cohort backend: a constrained window decided past its output limit");
                    st.selected = static_cast<std::uint32_t>(selected.size());
                    if (const auto failure = HipMtpWindowVerifier::selection_failure(*pass_, a)) st.refusal = *failure;
                    std::copy_n(selected.begin(), st.selected, top.begin() + first_row_[i]);
                    continue;
                }
                if (selected.size() < groups_[i].rows) throw std::logic_error("cohort backend: undecided window rows");
                std::copy_n(selected.begin(), groups_[i].rows, top.begin() + first_row_[i]);
            }
        } catch (...) {
            report("verify");
            abandon();
            throw;
        }
    }

    void commit_round(std::span<const std::uint32_t> accept, bool packed) {
        if (!step_ || accept.size() != groups_.size()) throw std::logic_error("cohort backend: commit without its window");
        try {
            if (pass_) {
                std::vector<std::uint32_t> keep(requests_.size());
                for (std::size_t a = 0; a < requests_.size(); ++a) {
                    const auto i = request_group_[a];
                    const auto& st = state_[groups_[i].lane];
                    keep[a] = packed ? accept[i] :
                        (st.selection ? std::min(accept[i], st.selected)
                                      : std::clamp<std::uint32_t>(accept[i], 1U, groups_[i].rows));
                }
                auto verified = HipMtpWindowVerifier::commit_cohort(std::move(pass_), keep);
                std::vector<std::uint32_t> last(requests_.size(), 0U);
                members_.clear();
                for (std::size_t a = 0; a < requests_.size(); ++a) {
                    const auto lane = groups_[request_group_[a]].lane;
                    auto& slot = runner_.lane(lane);
                    if (!verified[a].emitted_tokens.empty()) last[a] = verified[a].emitted_tokens.back();
                    members_.push_back({slot.greedy.get(), &slot.pending, 0U, max_positions_, {}, lane, nullptr});
                }
                // One finish phase for the pass: the lanes drafted as one packed cohort settle together.
                auto results = hip_mtp_greedy_cohort_finish(members_, std::move(verified));
                for (std::size_t a = 0; a < requests_.size(); ++a)
                    publish(groups_[request_group_[a]].lane, std::move(results[a]), last[a]);
            }
            for (std::size_t i = 0; i < groups_.size(); ++i) {
                if (!solo_[i]) continue;
                if (accept[i] != 1U) throw std::logic_error("cohort backend: a lone pending row keeps exactly one row");
                const auto lane = groups_[i].lane;
                const auto last = solo_[i]->emitted_tokens.empty() ? 0U : solo_[i]->emitted_tokens.back();
                auto& slot = runner_.lane(lane);
                const HipImagePrompt::Use image_use(slot.request.image);
                publish(lane, slot.greedy->finish_cycle(slot.pending, std::move(*solo_[i]), max_positions_, {}), last);
            }
            solo_.clear();
            observe_regime(accept);
            step_ = false;
        } catch (...) {
            report("commit");
            abandon();
            throw;
        }
    }

public:
    void release(std::uint32_t lane) override {
        auto& st = state_.at(lane);
        st.conversation = {};
        st.open = false;  // an open draft cycle ends with the request's greedy runtime
        st.stepped = false;  // a prompt released between its pieces: the runner cancels it at the unit boundary
        st.ended = false;
        st.handed = 0;
        st.prompt.clear();
        st.sampler.reset();
        st.decided.clear();
        st.distributions.clear();
        st.constraint.reset();
        st.selection.reset();
        st.stop.clear();
        st.selected = 0;
        st.refusal.clear();
        st.image.reset();
        st.first_draft = {};
        if (trace()) std::fprintf(stderr, "cohort backend: lane %u release\n", lane);
        runner_.lane_release(lane);
    }

private:
    struct Open {
        std::uint32_t lane = 0, room = 0;
    };
    struct Lane {
        std::vector<std::uint32_t> prompt;          // slices collected until the whole prompt (stepped: the whole prompt)
        bool stepped = false;                       // the prompt advances as its pieces arrive (prefill_request)
        std::uint64_t handed = 0;                   // stepped: prompt rows handed so far
        bool ended = false;                         // stepped: the runner ended the prompt (its units all ran)
        bool open = false;                          // a draft cycle is open (drafted, not yet verified)
        spec::DraftAcceptance first_draft;
        std::vector<std::uint32_t> drafts;          // the cycle's drafted candidates
        std::vector<float> probabilities;           // their draft probabilities
        std::vector<std::uint32_t> candidates;      // the rows the decoder verifies (a prefix of drafts)
        std::vector<float> candidate_p;
        std::vector<TokenDraft> distributions;      // a sampled lane's draft distributions (one per draft)
        std::shared_ptr<TokenSampler> sampler;      // the decoder's sampler of a sampled request (bind_sampler)
        std::vector<std::uint32_t> decided;         // ids the last verify sampled on the device (sampled lanes)
        std::shared_ptr<MtpConstraintRow> constraint;         // the request's prompt-row selection (bind_selection)
        std::vector<std::uint32_t> stop;                      // a selected request's stop ids (its windows' terminal ids)
        std::shared_ptr<MtpSelectionTransaction> selection;  // the decoder's window selection, run in the pass
        std::uint32_t selected = 0;                 // rows the last verify's selection decided
        std::string refusal;                        // its refusal (no row decided)
        std::shared_ptr<HipImagePrompt> image;      // the request's image prompt (bind_lane; null = text)
        MtpCacheConversation conversation;
    };

    // The pass plan of the shared lanes (group index, prefix-owner rows), as the engine's budget cohorts plan one
    // group (hip_mtp_greedy_runtime.hip budget_cohorts): a pass of at most 8 rows runs the default small plan
    // (cohort_chunk_plan); a wider pass bins the lanes into cohort steps of cohort_step_rows() rows (16 by default,
    // strix::cohort_step_plan, rows descending), each chunk of two or more on an idle 8-row owner, any other chunk alone.
    void plan_pass(const std::vector<std::size_t>& shared, const std::vector<std::uint32_t>& owners,
                   bool wide, bool packed, serve::CohortRegime regime) {
        const auto add = [&](std::size_t k, std::uint32_t rows) {
            const auto i = shared[k];
            const auto lane = groups_[i].lane;
            auto& slot = runner_.lane(lane);
            auto& st = state_[lane];
            auto& r = *slot.greedy;
            const auto distributions = st.sampler ? std::span<const TokenDraft>(st.distributions).first(st.candidates.size())
                                                  : std::span<const TokenDraft>{};
            // a constrained window decides (and keeps) at most the decoder's rows (selection_rows), through its first
            // stop id (bind_selection): the last decided row is the published pending row; a wide pass trims the
            // expert union and the sampled rows to the decoder's rows, for a sampled or constrained window only on
            // a serial-equivalent owner of two or more of them (fits_prefix)
            const auto eos = st.selection ? std::span<const std::uint32_t>(st.stop) : std::span<const std::uint32_t>{};
            const auto active = strix::cohort_request_active_rows(wide, groups_[i].rows, st.sampler || st.selection,
                [&] { return fits_prefix(lane, rows, groups_[i].rows); });
            requests_.push_back({r.window_verifier(), &r.target_session(), &slot.pending, st.candidates,
                                 st.candidate_p, max_positions_, eos, rows, distributions, st.selection.get(),
                                 st.selection ? groups_[i].rows : 0U, active, packed ? groups_[i].rows : 0U});
            request_group_.push_back(i);
        };
        const auto alone = [&](std::size_t k, std::uint32_t rows) {
            primaries_.push_back(nullptr);
            chunks_.push_back(1U);
            add(k, rows);
        };
        // Lanes in stable descending window order, then the private route's budget groups (shared plan).
        std::vector<std::size_t> order(shared.size());
        for (std::size_t k = 0; k < order.size(); ++k) order[k] = k;
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return owners[a] > owners[b]; });
        std::vector<std::uint32_t> rows;
        for (const auto k : order) rows.push_back(owners[k]);
        const bool tiled_wide = regime != serve::CohortRegime::incumbent;
        const auto budget = tiled_wide ? serve::CohortRegimes::row_budget(regime)
            : wide ? kWideRows : std::max(cohort_joint_rows(), 2U * static_cast<std::uint32_t>(shared.size()));
        std::uint32_t shared_rows = 0;
        for (const auto& group : cohort_budget_groups(rows, budget)) {
            std::vector<std::size_t> g;  // indices into shared
            std::vector<std::uint32_t> g_rows;
            std::uint32_t total = 0;
            for (const auto j : group) {
                g.push_back(order[j]);
                g_rows.push_back(rows[j]);
                total += rows[j];
            }
            const auto first_chunk = chunks_.size();
            // A budget-tail group of six owner rows shares one 8-row primary (cohort_tail_repair) instead of running
            // every dense family once per lane; a sampled or constrained lane keeps the owner it was planned with.
            if (tiled_wide && cohort_tail_repair_enabled())
                total = strix::cohort_tail_repair(std::span(g_rows), [&](std::size_t k, std::uint32_t grown) {
                    const auto& member = groups_[shared[g[k]]];
                    const auto& state = state_[member.lane];
                    return !state.sampler && !state.selection && fits_prefix(member.lane, grown, member.rows);
                });
            if (!wide && cohort_default_small_group(total, cohort_small_default())) {
                small_plan(shared, g, g_rows, packed, add);
            } else if (g.size() == 1U) {
                alone(g[0], g_rows[0]);
            } else {
                // One model per cohort: the first planned member's window answers for every lane, once.
                if (!wide_rows_complete_) {
                    const auto window = runner_.lane(groups_[shared[g[0]]].lane).greedy->window_verifier()->owner_with_rows(g_rows[0]);
                    wide_rows_complete_ = window && window->cohort_wide_rows_complete();
                }
                const auto step_rows = tiled_wide ? kOwnerRows : cohort_plan_step_rows(*wide_rows_complete_, kOwnerRows);
                const auto steps = cohort_step_chunks<HipKnownPrefixWindow>(
                    g_rows, step_rows, kOwnerRows, [&](std::size_t k, std::uint32_t n) {
                        return runner_.lane(groups_[shared[g[k]]].lane).greedy->window_verifier()->owner_with_rows(n);
                    }, tiled_wide ? budget : 0U);
                for (const auto& step : steps) {
                    if (step.primary) {
                        primaries_.push_back(step.primary.get());
                        primary_owners_.push_back(step.primary);
                        chunks_.push_back(step.members.size());
                        for (const auto j : step.members) add(g[j], g_rows[j]);
                        continue;
                    }
                    for (const auto j : step.members) alone(g[j], g_rows[j]);
                }
            }
            if (wide) pass_chunks_.push_back(chunks_.size() - first_chunk);
            shared_rows += total;
            if (wide) verify_work_.max_pass_rows = std::max(verify_work_.max_pass_rows, total);
        }
        if (!wide) verify_work_.max_pass_rows = std::max(verify_work_.max_pass_rows, shared_rows);
        verify_work_.physical_rows += shared_rows;
        verify_work_.passes += static_cast<std::uint32_t>(wide ? pass_chunks_.size() : 1U);
    }
    // The default small plan of one group of at most 8 rows (cohort_chunk_plan, owner chunks of 2/4/8 rows).
    template <class Add>
    void small_plan(const std::vector<std::size_t>& shared, const std::vector<std::size_t>& g,
                    const std::vector<std::uint32_t>& g_rows, bool packed, const Add& add) {
        const auto plan = cohort_chunk_plan(g_rows, [&](std::size_t k, std::uint32_t rows) {
            return fits(groups_[shared[g[k]]].lane, rows, packed);
        });
        const auto first = requests_.size();
        for (const auto& q : plan.requests) add(g[q.lane], q.rows);
        std::size_t at = first;
        for (const auto chunk : plan.chunks) {
            HipKnownPrefixWindow* primary = nullptr;
            if (chunk > 1U) {
                std::uint32_t rows = 0;
                for (std::size_t k = 0; k < chunk; ++k) rows += requests_[at + k].rows;
                for (std::size_t k = 0; k < chunk && !primary; ++k)
                    if (requests_[at + k].rows != rows)
                        if (auto owner = requests_[at + k].verifier->owner_with_rows(rows)) {
                            primary = owner.get();
                            primary_owners_.push_back(std::move(owner));
                        }
                if (!primary) throw std::runtime_error("cohort backend: no idle owner of a chunk's total rows");
            }
            primaries_.push_back(primary);
            chunks_.push_back(chunk);
            at += chunk;
        }
    }
    [[nodiscard]] bool fits(std::uint32_t lane, std::uint32_t rows, bool packed) const {
        const auto& slot = runner_.lane(lane);
        const auto* verifier = slot.greedy ? slot.greedy->window_verifier() : nullptr;
        if (!verifier) return false;
        const auto& session = slot.greedy->target_session();
        return packed ? verifier->cohort_slot_fits(session, rows, max_positions_)
                      : verifier->cohort_fits(session, rows, state_[lane].candidates.size(), max_positions_);
    }
    // The round's groups as the budget tail admits them. This backend decides a sampled lane's rows inside its
    // window verifier (sampled_selection, positional) and serves no final scores (supports_final_logits), so a
    // sampled group's output and score flags do not change its pass; the owner predicate admits the lane.
    [[nodiscard]] std::span<const serve::CohortGroup> budget_tail_groups() {
        tail_groups_.assign(groups_.begin(), groups_.end());
        strix::cohort_window_sampled_as_greedy(std::span(tail_groups_),
                                               [&](std::uint32_t lane) { return !!state_.at(lane).sampler; });
        return tail_groups_;
    }
    [[nodiscard]] bool fits_pending(std::uint32_t lane) const {
        return fits_prefix(lane, 2U, 1U);
    }

    [[nodiscard]] bool fits_prefix(std::uint32_t lane, std::uint32_t rows, std::uint32_t active) const {
        const auto& slot = runner_.lane(lane);
        const auto* verifier = slot.greedy ? slot.greedy->window_verifier() : nullptr;
        return verifier && verifier->cohort_prefix_fits(slot.greedy->target_session(), rows, active, max_positions_);
    }

    void observe_regime(std::span<const std::uint32_t> keep) {
        if (pass_regime_ == serve::CohortRegime::incumbent) return;
        std::uint32_t accepted = 0U, committed = 0U, proposed = 0U;
        bool clean = price_shape_ && verify_work_.passes == 1U;
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            proposed += groups_[i].rows - 1U;
            clean &= keep[i] != 0U;
            if (keep[i] == 0U) continue;
            committed += keep[i];
            accepted += keep[i] - 1U;
            if (groups_[i].rows > 1U)
                state_[groups_[i].lane].first_draft.observe(1U, keep[i] > 1U ? 1U : 0U);
        }
        if (clean && committed != 0U) {
            const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - round_begin_).count();
            regime_prices_.observe(pass_regime_, groups_.size(), offered_depth_, ms / committed);
        }
        if (trace()) {
            const auto name = serve::cohort_regime_name(pass_regime_);
            std::fprintf(stderr, "strix-cohort-regime/v1 regime=%.*s width=%zu depth=%u proposed=%u accepted=%u "
                         "committed=%u passes=%u physical_rows=%u alpha=%.3f parity=%llu\n",
                         static_cast<int>(name.size()), name.data(), groups_.size(), offered_depth_, proposed, accepted,
                         committed, verify_work_.passes, verify_work_.physical_rows, round_acceptance_,
                         static_cast<unsigned long long>(known_window_cohort_cycle() & 1U));
        }
    }

    // One cohort draft phase for these lanes: each opens a cycle with at most `room` drafts.
    void draft(std::span<const Open> lanes) {
        members_.clear();
        std::uint32_t cap = 1;
        for (const auto& o : lanes) {
            auto& slot = runner_.lane(o.lane);
            if (!slot.greedy || !slot.pending.valid())
                throw std::logic_error("cohort backend: draft on lane " + std::to_string(o.lane) + " without a request (greedy " +
                                       std::to_string(slot.greedy != nullptr) + ", pending " + std::to_string(slot.pending.valid()) +
                                       ", active " + std::to_string(slot.active) + ", prompt " +
                                       std::to_string(state_.at(o.lane).prompt.size()) + ")");
            if (state_.at(o.lane).open) continue;
            const auto room = std::min<std::uint32_t>(o.room, max_window(o.lane) - 1U);
            members_.push_back({slot.greedy.get(), &slot.pending, room, max_positions_, {}, o.lane, nullptr});
            cap = std::max(cap, room + 1U);
        }
        if (members_.empty()) return;
        const bool full_batch = full_draft_round_ || regime_ != serve::CohortRegime::incumbent;
        const auto open = hip_mtp_greedy_cohort_draft(members_, cap, nullptr, full_batch && cap > 1U);
        for (std::size_t m = 0; m < members_.size(); ++m) {
            auto& st = state_[members_[m].slot];
            const auto* r = members_[m].runtime;
            st.open = open[m];
            const auto drafted = r->drafted_candidates();
            const auto p = r->drafted_probabilities();
            auto n = std::min<std::size_t>(drafted.size(), members_[m].maximum_candidates);
            if (st.sampler) {
                // a sampled window verifies drafts with their distributions only (none without sampled speculation)
                const auto d = r->drafted_distributions();
                n = std::min(n, d.size());
                st.distributions.assign(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(n));
            }
            st.drafts.assign(drafted.begin(), drafted.begin() + static_cast<std::ptrdiff_t>(n));
            st.probabilities.assign(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(std::min(n, p.size())));
            if (!st.open) throw std::logic_error("cohort backend: a lane's cycle did not open (EOS pending)");
        }
    }

    [[nodiscard]] static bool trace() {
        static const bool on = strix::envcfg::flag("STRIX_COHORT_TRACE_STEPS", false);
        return on;
    }
    template <class F>
    static void guarded(const char* phase, F&& body) {
        try {
            body();
        } catch (...) {
            report(phase);
            throw;
        }
    }
    // One stderr line per failed engine phase (the serve loop ends on the exception; this keeps its reason).
    static void report(const char* phase) noexcept {
        try {
            throw;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "cohort backend: %s failed: %s\n", phase, e.what());
        } catch (...) {
            std::fprintf(stderr, "cohort backend: %s failed\n", phase);
        }
    }
    // A verified window's end: the lane's next pending row (its predicted token = the last kept id). A constrained
    // window's sealed receipt is published here, once its rows are committed (the batched route's apply()); a refused
    // window kept no row and its pending row is unchanged.
    void publish(std::uint32_t lane, HipMtpGreedyCycleResult result, std::uint32_t last) {
        auto& slot = runner_.lane(lane);
        state_[lane].open = false;
        if (result.selection_receipt) {
            result.selection_receipt->publish();
            result.selection_receipt.reset();
        }
        const bool kept = !result.emitted_tokens.empty();
        slot.pending = std::move(result.final_target);
        if (!slot.pending.valid() || (kept && slot.pending.predicted_token() != last))
            throw std::logic_error("cohort backend: the published pending row differs from the kept selection");
    }
    // After a lane's prompt: the request runs on the greedy MTP runtime (a constrained request whose selection
    // route is not the MTP window, e.g. --http-selection-mtp off, has none and is refused here).
    void lane_ready(std::uint32_t lane) const {
        if (runner_.lane(lane).greedy) return;
        if (state_.at(lane).constraint)
            throw std::invalid_argument("--serve-route cohort: this constraint's selection route is not the MTP window");
        throw std::logic_error("cohort backend: the lane has no greedy MTP runtime");
    }
    // A failed step: the pending window (if any) fails its verifiers; every open cycle of the step's lanes fails.
    void abandon() noexcept {
        pass_.reset();
        solo_.clear();
        step_ = false;
        for (const auto& g : groups_) {
            if (g.lane >= state_.size()) continue;
            auto& st = state_[g.lane];
            if (!st.open) continue;
            st.open = false;
            if (auto& greedy = runner_.lane(g.lane).greedy) greedy->fail_cycle();
        }
    }

    ConstraintOf constraint_of_;
    ImageOf image_of_;
    MtpBatchRunner& runner_;
    std::uint32_t lanes_;
    std::uint32_t max_positions_;
    bool wide_verify_;
    bool plain_shared_;
    bool full_draft_round_;
    bool class_priced_ = false;  // keep_configured_step(false): FAST / TURBO priced budget (draft_rows_by_live)
    bool native_cycle_ = false;  // set_native_cycle (serve_http_cohort: STRIX_SERVE_NATIVE_CYCLE, default on)
    serve::CohortRegimes regimes_;
    serve::CohortRegime regime_ = serve::CohortRegime::incumbent;
    std::vector<std::uint32_t> regime_lanes_;
    std::vector<Lane> state_;
    std::vector<serve::CohortGroup> groups_;
    std::vector<serve::CohortGroup> tail_groups_;  // groups_ as the budget tail admits them (budget_tail_groups)
    std::vector<std::uint32_t> first_row_;
    std::vector<HipMtpGreedyCohortMember> members_;
    std::vector<HipMtpCohortVerifyRequest> requests_;
    std::vector<std::size_t> request_group_;
    std::vector<HipKnownPrefixWindow*> primaries_;
    std::vector<std::shared_ptr<HipKnownPrefixWindow>> primary_owners_;
    std::vector<std::size_t> chunks_;
    std::vector<std::size_t> pass_chunks_;
    serve::CohortVerifyWork verify_work_;
    std::shared_ptr<HipMtpWindowVerifier::CohortPass> pass_;
    std::vector<std::optional<HipMtpVerifiedTargetRows>> solo_;  // lanes without drafts, verified alone
    bool step_ = false;                                         // a verify waits for its commit
    PackedSlots packed_slots_{*this};
    std::optional<serve::PackedSlotCohort<PackedSlots>> packed_;
    serve::PhaseProgram phase_{};
    static constexpr serve::PromptPieceRule kPieceRule{1U, 0U};
    bool pieces_ = false;  // bind_prompt_pieces bound pieces beside decoding lanes
    bool packed_pending_ = false;
    bool packed_receipt_ = false;
    std::optional<bool> wide_rows_complete_;  // the lanes' windows run every chunk-shared family wide (plan_pass)
    serve::CohortRegime pass_regime_ = serve::CohortRegime::incumbent;
    serve::CohortRegimePlanner regime_prices_;
    std::chrono::steady_clock::time_point round_begin_{};
    strix::KnownWindowCohortAbRound ab_round_;  // the A/B cycle of the open round (end_ab_round)
    double round_acceptance_ = 0.0;
    std::uint32_t offered_depth_ = 0U;
    bool price_shape_ = false;
};

}  // namespace strix::decode_cli
