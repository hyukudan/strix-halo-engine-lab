#pragma once
// GLM served through the shared multi-request decoder: the FixedKvCohort decoder of the GLM pair engine.
//
// Host-only template over the engine operations `Ops` (apps/glm_serve_main.cpp EngineOps on the device, a fake engine
// in the CPU tests). No scheduling lives here: the shared CohortDecoder plans the steps, the draft rows and the prompt
// pieces; this adapter only turns its calls into the engine's calls, as the private lead made them:
//  - decode_slots (one row per lane) = Engine::step, rows in ascending slot order (Lead::step_all). With the drafter on
//    and room for a draft per lane (2 * lanes <= kMaxRows, the G2 rule), the rows run as one-row verify windows
//    instead (spec_stage + spec_keep), so every lane's drafter chain stays seeded (G2 with k = 0).
//  - stage_slot_rows / commit_slot_rows (the mixed pass) = ONE Engine::verify_multi of every lane's window
//    (spec_stage), then per lane Engine::commit of the kept rows and the drafter catch-up over them (spec_keep): the
//    split of EngineOps::spec_verify, which composes the same two halves. With eager_drafts (default) each rank keeps
//    the window's greedy rows inside the stage call (serve::greedy_window_keep, the decoder's own rule without stop
//    ids, over the merged ids both ranks hold), commits them, and extends the lane's drafter chain to the next step's
//    depth (draft_depth), as the lead did after each verify. commit_slot_rows then only checks the decoder's keep:
//    equal, or fewer on a lane that ends there (stop id, cancel; its next use is a fresh prompt, which resets the slot).
//    A drafted step sends ONE control message (the stage). Without eager_drafts the kept rows are recorded and the next
//    engine call settles them (no commit message, but a propose message per lane).
//  - propose_slot = the lane's MTP drafter chain (SlotSpec seeded by the prefill bootstrap or the last catch-up),
//    extended by spec_draft up to the room the decoder asks for; propose_slot_local names the asks the resident chain
//    already covers (a rank 0 query, no message).
//  - prefill_slot_first = Engine::prefill / prefill_mtp, returning the greedy id of the prompt's last row. The geometry
//    is the shared solo-prefill policy (strix/serve/solo_prefill.hpp): a prompt opened by a call holding all its rows
//    (no other lane decoding) runs as ONE engine call, which the engine cuts into its max-rows calls as the rank CLI
//    does (so the FAST admission sees the CLI regime); a prompt opened beside decoding lanes runs in the lead's chunks
//    (cut points at multiples of the chunk from position 0, `last` on the prompt's final chunk) to its end.
// Every engine call is collective on the pair (both ranks make it; ids are merged): rank 1 runs the same adapter behind
// follow_cohort with ReplicaOptions{local_ops = true (commit and release are bookkeeping; their engine work rides in
// the next call), collective_reads = true (propose runs drafter forwards)}.
//
// Exactness: Engine::step and verify_multi are batch invariant per row (each lane's ids equal its run alone), the kept
// rows are the greedy acceptance of the decoder (longest prefix where draft j + 1 equals the target's pick at row j),
// the same rule as sp::accept_greedy. A non-finite row the plain run would process (inside the kept rows) fails the
// request, as plain greedy does. A rank settles eagerly only the rows before a window's first non-finite flag
// (serve::finite_window_keep): a stop id or cancel the decoder applies before that row commits cleanly, and a keep that
// reaches the flagged row is the abort above.
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/cohort_draft_context.hpp"
#include "strix/serve/cohort_passes.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/pair_lane_spec.hpp"
#include "strix/serve/pair_sampled_windows.hpp"
#include "strix/serve/round_mtp.hpp"
#include "strix/serve/speculative_lookahead.hpp"
#include "strix/serve/prompt_piece.hpp"
#include "strix/serve/solo_prefill.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/spec/cost/miss_budget_controller.hpp"
#include "strix/spec/lookup/suffix_tail.hpp"
#include "strix/spec/verify/chained_verify.hpp"

#include "strix/model_data/glm_5_3_flash.hpp"
#include "glm_serve_control.hpp"
#include "glm/prefill/glm_pf_wmma.hpp"
#include "glm/spec/glm_spec_host.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <memory>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::glm::serve {

using ::strix::serve::FixedKvCohort;
using ::strix::serve::PromptPieceRule;
using ::strix::serve::SlotRows;

// Prompts below this many rows may share one grouped prompt pass: up to ~256 rows a lone short prompt reads most routed
// experts once anyway (union of 8-of-288 routes), so grouping such prompts reads them once for all members.
inline constexpr std::uint32_t kGroupShortRows = 257U;
inline constexpr std::uint32_t kMaxLookupDrafts =
    static_cast<std::uint32_t>(model_data::glm_5_3_flash::drafter::policy::hip::max_lookup_drafts);

// Verify rows of one spec_stage call: per row the merged greedy id and the non-finite flag (0 = finite).
struct SpecStageOut {
    std::vector<std::uint32_t> id, flag;
};

using ::strix::serve::SpecKeep;

inline constexpr std::string_view kWmmaPrefixVariant = "pf-wmma-v1";

struct CohortDecoderConfig {
    std::uint32_t slots = 0;          // engine slots (the cohort's lanes)
    std::uint64_t capacity = 0;       // positions of one slot
    bool mtp = false;                 // prompts prefilled with the MTP bootstrap (drafter chain seeded)
    std::uint32_t kmax = 0;           // drafts of one window (the CLI kmax); 0 = one row per lane, plain steps only
    std::uint32_t prefill_chunk = 0;  // rows of one prefill call (the lead's chunk); 0 = the whole piece in one call
    // Solo-prefill parity (serve::SoloPrefill::whole_when_solo, STRIX_SERVE_SOLO_WHOLE_PROMPT): a prompt read while no
    // other lane decodes runs in the CLI geometry; prefill_chunk then bounds only prompts read beside decoding lanes.
    bool solo_whole_prompt = true;
    bool batch_mtp = false;          // run the catch-up and each proposal depth on packed slots
    bool sparse_drafts = false;       // allow ragged draft rows after every lane has its anchor
    bool eager_drafts = true;         // keep + drafts inside the stage call (one message per drafted step)
    ::strix::serve::PairLaneSpec lane_spec = ::strix::serve::PairLaneSpec::legacy;
    std::uint32_t step_rows = kMaxRows;  // physical target capacity agreed by the pair
    std::uint32_t mtp_rows = kMaxRows;   // native packed drafter workspace
    bool price_seeded_drafts = true;   // G2 catch-up already produced the first draft
    bool lane_spec_regime = false;  // speculate by the shared regime default (serve::apply_lane_spec_regime)
    bool sampled_windows = false;
    // Per-request prompt lookup in the shared cohort (CohortConfig::context_draft): each lane's own context index
    // (reset at admission, never another request's tokens) continues or replaces the MTP chain's proposal; the window is
    // verified by the target as any draft (greedy keep / coupled sampling). Defaults ON when STRIX_SPEC_ARBITER and
    // adaptive are on (STRIX_GLM_COHORT_LOOKUP=0 disables); declined for rejection-sampled windows (no proposal dist).
    bool context_lookup = false;
    // WP-5 suffix-tail extension (STRIX_SPEC_SUFFIX_TAIL=1, default off) and
    // miss-budget width gating (STRIX_SPEC_MISS_BUDGET=1, default off).
    bool suffix_tail = false;
    bool miss_budget = false;
    ::strix::serve::DraftContextPolicy draft_context{};
    bool draft_lookahead = ::strix::serve::speculative_graph_lookahead_enabled();
    bool wide_scores = ::strix::serve::wide_cohort_rows_enabled();
    bool prefix_mode_key = false;
    bool media = false;  // image chunks use the pair embed-frame seam, one prompt at a time
};

// Effective draft cap when per-request prompt context lookup is enabled: lookup copy drafts can fill up to
// kMaxLookupDrafts (within step_rows - 1) on C1 without inflating MTP drafting beyond kmax.
[[nodiscard]] inline std::uint32_t cohort_lookup_draft_cap(const CohortDecoderConfig& c) noexcept {
    if (!c.context_lookup || c.kmax == 0U || c.step_rows <= 1U) return c.kmax;
    return std::min(std::max(c.kmax, kMaxLookupDrafts), c.step_rows - 1U);
}

// Keep STRIX_GLM_SERVE_LANE_SPEC unset on the legacy route for modes that --cohort rejects.
// Explicit values (1, plain, 0) are preserved so the caller can still reject explicit incompatible requests.
[[nodiscard]] inline ::strix::serve::PairLaneSpec resolve_glm_lane_spec(
    const char* value, bool mtp_on, bool serve_g2, bool legacy_only_mode) {
    return ::strix::serve::pair_lane_spec_default(
        "STRIX_GLM_SERVE_LANE_SPEC", value, mtp_on && serve_g2 && !legacy_only_mode);
}

struct GlmCohortLookupSelection {
    bool asked = false;
    bool explicit_env = false;
    bool enabled = false;
};

[[nodiscard]] inline GlmCohortLookupSelection resolve_glm_cohort_lookup(
    const char* env_value, bool spec_arbiter, bool adaptive, std::uint32_t kmax, bool rejection_windows) {
    const bool lookup_default = spec_arbiter && adaptive;
    const bool explicit_env = env_value != nullptr && *env_value != '\0';
    const bool asked = ::strix::envcfg::parse_flag(env_value, lookup_default, ::strix::EnvFlagMatch::exact);
    return {asked, explicit_env, asked && spec_arbiter && adaptive && kmax != 0U && !rejection_windows};
}

// Draft depth for `live` lanes = the lane's fair share of the step's spare rows, ceil((kMaxRows - live) / live), 0 once
// all anchors fill the forward, or the policy requires one draft per lane and that would exceed the budget.
[[nodiscard]] inline std::uint32_t draft_depth(std::uint32_t kmax, std::uint32_t live, bool sparse = false,
                                               std::uint32_t rows = kMaxRows) {
    const auto spare = ::strix::serve::cohort_draft_rows(live, rows, !sparse);
    return spare == 0U ? 0U : std::min(kmax, (spare + live - 1U) / live);
}

[[nodiscard]] inline bool suffix_tail_enabled() noexcept {
    return ::strix::envcfg::flag("STRIX_SPEC_SUFFIX_TAIL", false);
}

[[nodiscard]] inline bool miss_budget_enabled() noexcept {
    return ::strix::envcfg::flag("STRIX_SPEC_MISS_BUDGET", false);
}

// Default-safe WP-5 suffix-tail adapter for GLM neural draft chains.
// Returns 0 when disabled, when the chain is empty, on non-matching text, or
// when `max_total_rows` leaves no room beyond the anchor + existing chain.
[[nodiscard]] inline unsigned extend_glm_suffix_tail(
    const ::strix::spec::DualSam& sam, std::vector<std::uint32_t>& chain, unsigned max_total_rows,
    std::span<const double> costs = {}, double survival = 1.0, double expected = 1.0, double prior = 1.0,
    unsigned min_match = 4U, unsigned wide_match = 8U, unsigned max_tail = ::strix::spec::kSamMaxDraft) {
    const unsigned cap = std::min(max_total_rows, ::strix::spec::kSpecMaxVerifyRows);
    if (chain.empty() || cap <= chain.size() + 1U || max_tail == 0U) return 0U;
    std::vector<double> fallback_costs;
    std::span<const double> cost_span = costs;
    if (cost_span.size() <= cap) {
        fallback_costs.resize(std::size_t{cap} + 1U, 0.0);
        const double denom = static_cast<double>(std::max(1U, cap - 1U));
        for (std::size_t r = 1U; r < fallback_costs.size(); ++r)
            fallback_costs[r] = 1.0 + static_cast<double>(r - 1U) / denom;
        cost_span = fallback_costs;
    }
    ::strix::spec::SuffixTailPolicy policy{cost_span};
    policy.survival = survival;
    policy.expected = expected;
    policy.prior = prior;
    policy.max_total_rows = cap;
    policy.min_match = min_match;
    policy.wide_match = wide_match;
    policy.max_tail = max_tail;
    return ::strix::spec::append_suffix_tail(sam, chain, policy);
}

template <class Ops>
class GlmCohortDecoder {
    static constexpr bool kOpsScores = ::strix::serve::ScoredRoundOps<Ops>;
    static constexpr bool kOpsDraftContext = requires(Ops& ops, const WireRow& row,
        std::span<const std::uint32_t> tokens) {
        ops.keep_deferred_draft_context(row, 0U, std::size_t{});
        ops.reseed_draft_context(0U, std::size_t{}, std::uint64_t{}, tokens);
    };

public:
    GlmCohortDecoder(Ops& ops, CohortDecoderConfig config) : ops_(ops), cfg_(config) {
        const auto slots = wide() ? ::strix::serve::kPairLaneSpecSlots : cfg_.step_rows;
        if (cfg_.step_rows == 0U || cfg_.step_rows > exec::kCohortTableMaxRows || cfg_.mtp_rows == 0U)
            throw std::invalid_argument("GLM cohort decoder: invalid target row capacity");
        if (cfg_.slots == 0U || cfg_.slots > slots || cfg_.capacity == 0U)
            throw std::invalid_argument("GLM cohort decoder: invalid slots or capacity");
        if (wide() && (!cfg_.eager_drafts || (drafts_on() && !cfg_.batch_mtp)))
            throw std::invalid_argument("GLM cohort decoder: split verify needs immediate catch-up and packed MTP drafts");
        if (cfg_.kmax >= std::min(cfg_.step_rows, cfg_.mtp_rows)) throw std::invalid_argument("GLM cohort decoder: kmax + 1 exceeds the step rows");
        if (cfg_.kmax != 0U && !cfg_.mtp) throw std::invalid_argument("GLM cohort decoder: drafts need the MTP drafter");
        pos_.assign(cfg_.slots, 0U);
        prefill_wmma_.assign(cfg_.slots, false);
        regime_.assign(cfg_.slots, ::strix::serve::PrefillRegime::interleaved);
        regime_open_.assign(cfg_.slots, true);
        if (cfg_.sampled_windows && (!kOpsScores || !cfg_.mtp))
            throw std::invalid_argument("GLM cohort decoder: sampled windows need a scored MTP backend");
        if constexpr (kOpsDraftContext) {
            if (cfg_.draft_context.rows_per_slot != 0U)
                draft_context_ = std::make_unique<::strix::serve::DraftContextTape>(cfg_.slots, cfg_.draft_context);
        }
        if (cfg_.miss_budget) miss_budget_.resize(cfg_.slots);
    }

    void allocate_slots(std::uint32_t lanes) {
        if (lanes == 0U || lanes > cfg_.slots) throw std::invalid_argument("GLM cohort decoder: lanes exceed the slots");
    }

    // ---- prompts
    // Total prompt rows of the next prefill call (FixedKvCohort's PrefillPolicy, from prefill_scoped); 0 = unknown,
    // the call is then the prompt's last piece.
    void set_prompt_rows(std::uint64_t rows) noexcept { prompt_rows_ = rows; }
    void set_prompt_scope(const ::strix::serve::CohortPrefillScope& scope) noexcept {
        prompt_rows_ = scope.prompt_rows;
        prompt_positions_ = scope.positions;
    }

    void bind_slot(std::uint32_t slot, std::uint64_t request, std::span<const std::uint32_t> traits) {
        check_slot(slot);
        if constexpr (requires { ops_.bind_cohort_slot(slot, request, traits); })
            ops_.bind_cohort_slot(slot, request, traits);
    }

    // The engine snapshot is the trunk at a prompt frontier. Draft chains are re-seeded by the suffix bootstrap;
    // decoded rows are deliberately not reusable as prompt rows. The shared KV home owns storage and pair handles.
    [[nodiscard]] bool slot_state_supported() const {
        return requires(Ops& ops, const std::vector<std::uint8_t>& bytes) {
            ops.state_bytes_upto(0U, std::uint64_t{});
            ops.restore_state(0U, bytes, std::uint64_t{});
            ops.prefix_store_allowed(std::uint64_t{});
            ops.prefix_state_bound(std::uint64_t{});
        };
    }
    [[nodiscard]] bool decode_rows_reusable() const { return false; }
    [[nodiscard]] std::string_view prefill_variant(std::uint32_t slot) const {
        return cfg_.prefix_mode_key && prefill_wmma_[slot] ? kWmmaPrefixVariant : std::string_view{};
    }
    [[nodiscard]] std::uint64_t restore_alignment() const { return std::max(1U, cfg_.prefill_chunk); }
    [[nodiscard]] session::RankState capture_slot_state(std::uint32_t slot, std::uint64_t rows,
        ::strix::serve::CohortBackend::LaneStatePurpose purpose) {
        check_slot(slot);
        if constexpr (requires { ops_.state_bytes_upto(slot, rows); ops_.prefix_store_allowed(rows); ops_.prefix_state_bound(rows); }) {
            settle_keeps();
            if (purpose != ::strix::serve::CohortBackend::LaneStatePurpose::prompt || rows != pos_[slot] ||
                (prefill_wmma_[slot] && !cfg_.prefix_mode_key) || rows % restore_alignment() != 0U ||
                !ops_.prefix_store_allowed(ops_.prefix_state_bound(rows)))
                return {};
            auto image = std::make_shared<const PromptState>(PromptState{rows, prefill_wmma_[slot], ops_.state_bytes_upto(slot, rows)});
            return {image, image->bytes.size()};
        }
        return {};
    }
    bool restore_slot_state(std::uint32_t slot, const session::RankState& state, std::uint64_t rows) {
        check_slot(slot);
        if constexpr (requires(const std::vector<std::uint8_t>& bytes) { ops_.restore_state(slot, bytes, rows); }) {
            if (!state.owner || rows == 0U || rows >= cfg_.capacity || rows % restore_alignment() != 0U) return false;
            const auto image = std::static_pointer_cast<const PromptState>(state.owner);
            if ((image->wmma && !cfg_.prefix_mode_key) || image->rows != rows || image->bytes.size() != state.bytes) return false;
            settle_keeps();
            if (draft_context_) draft_context_->drop(slot);
            ops_.reset(slot);
            ops_.restore_state(slot, image->bytes, rows);
            pos_[slot] = rows;
            prefill_wmma_[slot] = image->wmma;  // continue the captured arithmetic on both ranks
            regime_open_[slot] = true;    // the suffix's first call decides its geometry
            return true;
        }
        return false;
    }

    std::uint32_t prefill_slot_first(std::uint32_t slot, std::span<const std::uint32_t> tokens, bool first) {
        check_slot(slot);
        settle_keeps();
        if (tokens.empty()) throw std::invalid_argument("GLM cohort decoder: empty prompt piece");
        if (first) {
            if (draft_context_) draft_context_->drop(slot);
            ops_.reset(slot);
            pos_[slot] = 0U;
        }
        const std::uint64_t end = pos_[slot] + tokens.size();
        if (end >= cfg_.capacity) throw std::invalid_argument("GLM cohort decoder: prompt exceeds the slot capacity");
        const std::uint64_t total = prompt_rows_ != 0U ? prompt_rows_ : end;
        if (end > total) throw std::logic_error("GLM cohort decoder: prompt piece past the prompt");
        if (first) regime_open_[slot] = true;
        if (regime_open_[slot]) {
            // The call that opens the prompt (or a restored suffix) holds every row only while no other lane decodes.
            regime_[slot] = solo_.regime(tokens.size(), total - pos_[slot]);
            regime_open_[slot] = false;
        }
        if (first)
            prefill_wmma_[slot] = select_wmma(total, prompt_positions_, kPromptPrefillLanes,
                                              solo_.admission_rows(regime_[slot]));
        const pf::wmma_x::ProfileScope arithmetic(prefill_wmma_[slot]);
        std::uint32_t next = 0;
        std::size_t at = 0;
        while (at < tokens.size()) {
            const auto n = static_cast<std::size_t>(solo_.call_rows(regime_[slot], pos_[slot], tokens.size() - at));
            const auto chunk = tokens.subspan(at, n);
            const bool last = pos_[slot] + n == total;
            if constexpr (requires { ops_.cohort_prefill(slot, chunk, pos_[slot], last, cfg_.mtp); })
                next = ops_.cohort_prefill(slot, chunk, pos_[slot], last, cfg_.mtp);
            else
                next = cfg_.mtp ? ops_.prefill_mtp(slot, chunk, pos_[slot], last) : ops_.prefill(slot, chunk, pos_[slot]);
            pos_[slot] += n;
            at += n;
        }
        scored_round_.note_prefill(slot, next);
        return next;
    }

    // A group shares one numerical policy. Resolve each whole prompt at the
    // physical group width before resetting any slot. A mixed group runs as
    // individual prompts so a short member cannot inherit another's policy.
    void prefill_group_first(std::span<const std::uint32_t> slots, std::span<const std::span<const std::uint32_t>> prompts,
                             std::span<std::uint32_t> firsts) {
        if constexpr (kOpsGroups) {
            settle_keeps();
            if (slots.empty() || slots.size() > cfg_.slots || prompts.size() != slots.size() || firsts.size() != slots.size())
                throw std::invalid_argument("GLM cohort decoder: group members, prompts and firsts differ");
            if (!group_ready()) throw std::logic_error("GLM cohort decoder: grouped prompts need the MTP chunked bootstrap");
            const std::uint64_t member_rows = group_member_rows();
            std::uint64_t rows = 0;
            for (std::size_t i = 0; i < slots.size(); ++i) {
                check_slot(slots[i]);
                for (std::size_t j = 0; j < i; ++j)
                    if (slots[j] == slots[i]) throw std::invalid_argument("GLM cohort decoder: a slot appears twice in a group");
                if (prompts[i].empty() || prompts[i].size() > member_rows)
                    throw std::invalid_argument("GLM cohort decoder: a group member is a whole prompt of one chunk");
                rows += prompts[i].size();
            }
            if (rows > ops_.prefill_group_rows()) throw std::invalid_argument("GLM cohort decoder: group rows exceed the pass");
            // The group wire sends whole prompt lengths, without generation
            // budgets. Both ranks use that same prefill-only key.
            const auto width = static_cast<unsigned>(slots.size());
            unsigned selected = 0;
            for (const auto prompt : prompts)
                if (select_wmma(prompt.size(), 0U, width, 0U)) ++selected;  // a member is one whole-prompt call
            if (selected != 0U && selected != width) {
                for (std::size_t i = 0; i < slots.size(); ++i) {
                    set_prompt_scope({prompts[i].size(), 0U});
                    firsts[i] = prefill_slot_first(slots[i], prompts[i], true);
                }
                return;
            }
            for (const auto slot : slots) {
                if (draft_context_) draft_context_->drop(slot);
                ops_.reset(slot);
                pos_[slot] = 0U;
                prefill_wmma_[slot] = selected != 0U;
                regime_[slot] = ::strix::serve::PrefillRegime::solo;  // one whole-prompt call per member
                regime_open_[slot] = false;
            }
            const pf::wmma_x::ProfileScope arithmetic(selected != 0U);
            ops_.prefill_mtp_group(slots, prompts, firsts);
            for (std::size_t i = 0; i < slots.size(); ++i) pos_[slots[i]] = prompts[i].size();
        } else {
            (void)slots, (void)prompts, (void)firsts;
            throw std::logic_error("GLM cohort decoder: the engine offers no grouped prompt pass");
        }
    }
    // Members: every slot when the engine runs the grouped MTP bootstrap, else 1 (no grouping: each prompt alone).
    [[nodiscard]] ::strix::serve::PrefillGroupCapacity prefill_group_capacity() const {
        ::strix::serve::PrefillGroupCapacity c;
        if constexpr (kOpsGroups) {
            if (group_ready() && !cfg_.media) {
                c.members = cfg_.slots;
                c.rows = ops_.prefill_group_rows();
                c.member_rows = group_member_rows();
                if (c.members >= 2U && c.rows >= 2U) {
                    c.max_members_per_pass = std::min<std::uint64_t>(c.members, 64U);
                    c.max_rows_per_pass = c.rows;
                }
                c.reason = "glm-grouped-mtp-bootstrap";
                return c.with_opt_in_burst(c.rows);
            }
            c.members = 1U;
            if (cfg_.media) {
                c.reason = "glm-group-media";
            } else if (!cfg_.mtp) {
                c.reason = "glm-group-no-mtp";
            } else if constexpr (requires { ops_.prefill_pipeline(); }) {
                if (ops_.prefill_pipeline() == 2U) c.reason = "glm-group-pipeline-2";
                else c.reason = "glm-group-engine-unsupported";
            } else {
                c.reason = "glm-group-engine-unsupported";
            }
            return c;
        }
        c.members = 1U;
        c.reason = "glm-group-engine-unsupported";
        return c;
    }
    // Group membership is known only at dispatch. The engine keeps each
    // member's solo pieces (xfer::group_pieces) within a common policy.
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows) const {
        (void)rows;
        return 0U;
    }

    // Cut points (serve::SoloPrefill): with the solo regime bound, one call is one chunk and pieces beside decoding
    // lanes land on chunk multiples; otherwise the lead's cut points, multiples of the chunk (from position 0), and
    // one call reads at most one chunk.
    [[nodiscard]] PromptPieceRule prefill_piece_rule() const { return solo_.piece_rule(); }
    [[nodiscard]] std::uint64_t prefill_call_chunk_rows(std::uint64_t rows) const { return solo_.call_chunk(rows); }
    [[nodiscard]] const ::strix::serve::SoloPrefill& solo_prefill() const noexcept { return solo_; }
    // The geometry the slot's current prompt runs in (decided by its opening call).
    [[nodiscard]] ::strix::serve::PrefillRegime prefill_regime(std::uint32_t slot) const {
        check_slot(slot);
        return regime_[slot];
    }

    void with_decode_overlap(::strix::serve::DecodeOverlap& overlap, const std::function<void()>& forward)
        requires requires(Ops& ops) { ops.with_decode_overlap(overlap, forward); }
    {
        ops_.with_decode_overlap(overlap, forward);
    }

    // ---- one row per lane
    void set_verify_live_lanes(std::uint32_t live) noexcept { verify_live_lanes_ = live; }

    // A decode round reaches this pass only when none of its lanes reads final scores (a sampled lane's round takes
    // the scored stage_slot_rows path, which settles every tape of its pass first): each row commits the target's
    // greedy pick, so the deferred draft context below only ever holds greedy lanes' rows.
    void decode_slots(const std::vector<std::uint32_t>& window, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top) {
        ::strix::serve::check_slot_decode(kWho, window, tokens.size(), top.size(), {cfg_.slots, 1U, max_mixed_round_rows()});
        work_ = {};
        bool defer_context = false;
        if constexpr (kOpsDraftContext) {
            if (draft_context_) {
                settle_keeps();
                defer_context = draft_context_->begin(verify_live_lanes_, window, draft_context_replay());
            }
        }
        for (std::size_t first = 0; first < window.size(); first += cfg_.step_rows) {
            const auto count = std::min<std::size_t>(cfg_.step_rows, window.size() - first);
            decode_pass(std::span(window).subspan(first, count), tokens.subspan(first, count), top.subspan(first, count),
                        defer_context);
            count_pass(count);
        }
    }

    void decode_pass(std::span<const std::uint32_t> window, std::span<const std::uint32_t> tokens,
                     std::span<std::uint32_t> top, bool defer_context) {
        settle_keeps();
        order_by_slot(window);
        rows_.clear();
        for (const auto k : order_) rows_.push_back(row(window[k], tokens[k], 0U));
        if (wide() ? drafts_on() : draft_depth(cfg_.kmax, static_cast<std::uint32_t>(window.size()), cfg_.sparse_drafts, cfg_.step_rows) != 0U) {
            // G2 with no drafts: one-row windows keep every lane's drafter chain seeded (catch-up at each kept row)
            const auto v = ops_.spec_stage(std::span<const WireRow>(rows_));
            check_rows(v, rows_.size());
            for (std::size_t r = 0; r < rows_.size(); ++r) {
                if (v.flag[r] != 0U) throw std::runtime_error("non-finite required row: request aborted (as plain greedy)");
                top[order_[r]] = v.id[r];
            }
            for (std::size_t r = 0; r < rows_.size(); ++r) {
                const std::uint32_t cu[] = {v.id[r]};
                if constexpr (kOpsDraftContext) {
                    if (defer_context) {
                        const auto& target = rows_[r];
                        draft_context_->append(target.slot, target.pos, cu[0], [&](std::size_t destination) {
                            ops_.keep_deferred_draft_context(target, static_cast<std::uint32_t>(r), destination);
                        });
                    }
                }
                if (!defer_context) keep_now(rows_[r].slot, static_cast<std::uint32_t>(r), rows_[r].pos, 1U, cu);
                ++pos_[rows_[r].slot];
            }
            settle_keeps();
            if (cfg_.eager_drafts && !wide()) {
                pass_slots_.clear();
                for (const auto& w : rows_) pass_slots_.push_back(w.slot);
                predraft();
            }
            return;
        }
        const auto ids = ops_.step(std::span<const WireRow>(rows_));
        if (ids.size() != rows_.size()) throw std::runtime_error("GLM cohort decoder: step returned a wrong row count");
        for (std::size_t r = 0; r < rows_.size(); ++r) {
            top[order_[r]] = ids[r];
            ++pos_[rows_[r].slot];
        }
    }

    [[nodiscard]] bool mixed_slot_scores_supported() const noexcept requires(kOpsScores) {
        return cfg_.sampled_windows;
    }
    [[nodiscard]] bool mixed_window_sampling_enabled() const noexcept requires(kOpsScores) {
        return cfg_.sampled_windows;
    }
    [[nodiscard]] std::uint32_t max_mixed_score_rows() const requires(kOpsScores) { return max_mixed_round_rows(); }
    [[nodiscard]] bool samples_on_device() const noexcept requires(kOpsScores) { return cfg_.sampled_windows; }
    [[nodiscard]] bool samples_windows_in_round() const requires(kOpsScores) {
        return cfg_.sampled_windows && ops_.cohort_device_sampling();
    }
    [[nodiscard]] bool samples_rejection_windows() const noexcept requires(kOpsScores) {
        return cfg_.sampled_windows;
    }
    [[nodiscard]] std::uint32_t logit_width() const requires(kOpsScores) { return ops_.cohort_vocabulary(); }

    [[nodiscard]] std::span<const float> slot_window_logits(std::uint32_t slot, std::uint32_t row) requires(kOpsScores) {
        return scored_round_.score_row(ops_, slot, row);
    }
    std::uint32_t sample_slot_window_row(std::uint32_t slot, std::uint32_t row, TokenSampler& sampler,
                                         std::uint64_t position) requires(kOpsScores) {
        return sampler.decide(scored_round_.score_row(ops_, slot, row), position, nullptr).token;
    }
    std::uint32_t sample_slot_row(std::uint32_t row, TokenSampler& sampler, std::uint64_t position) requires(kOpsScores) {
        return scored_round_.sample_row(ops_, row, sampler, position, pos_);
    }
    void sample_slot_windows(std::span<::strix::serve::CohortSampleWindow> windows, bool mixed) requires(kOpsScores) {
        if (!mixed) throw std::logic_error("GLM cohort decoder: no staged score image");
        scored_round_.sample(ops_, windows);
    }

    // ---- verify windows (the mixed pass)
    [[nodiscard]] std::uint32_t max_slot_window() const {
        return drafts_on() ? cohort_lookup_draft_cap(cfg_) + 1U : 1U;
    }
    [[nodiscard]] std::uint32_t max_mixed_rows() const { return cfg_.step_rows; }
    [[nodiscard]] std::uint32_t max_mixed_round_rows() const {
        return ::strix::serve::pair_round_rows(cfg_.lane_spec, cfg_.slots, cfg_.step_rows);
    }
    [[nodiscard]] ::strix::serve::CohortVerifyWork mixed_slot_work() const { return work_; }
    [[nodiscard]] ::strix::serve::CohortVerifyWork decode_slot_work() const { return work_; }

    void stage_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top) {
        if (staged_ || round_staged_ || scored_round_.pending())
            throw std::logic_error("GLM cohort decoder: a staged pass is still open");
        work_ = {};
        if (!wide()) {
            stage_pass(lanes, tokens, top);
            return;
        }
        ::strix::serve::check_slot_windows(kWho, lanes, tokens.size(), top.size(),
                                          {cfg_.slots, max_slot_window(), max_mixed_round_rows()});
        round_keep_.resize(lanes.size());
        round_draft_.resize(lanes.size());
        round_flag_.resize(tokens.size());
        ::strix::serve::for_each_slot_pass(lanes, cfg_.step_rows, [&](std::size_t first, std::size_t count,
                                                               std::size_t offset, std::size_t rows) {
            const auto pass = lanes.subspan(first, count);
            try {
                // The catch-up reads Engine::last_hidden(), so it must run before the next physical verify.
                stage_pass(pass, tokens.subspan(offset, rows), top.subspan(offset, rows));
            } catch (...) {
                staged_ = false;
                kept_.clear();
                throw;
            }
            for (std::size_t i = 0; i < count; ++i) {
                round_keep_[first + i] = eager_keep_[i];
                round_draft_[first + i] = eager_draft_[i];
                for (std::uint32_t j = 0; j < pass[i].rows; ++j)
                    round_flag_[offset + lane_offset_[i] + j] = staged_out_.flag[staged_row0_[i] + j];
            }
            staged_ = false;
            count_pass(rows);
        });
        if (wide_lookahead_) {
            std::array<std::uint32_t, ::strix::serve::kPairLaneSpecSlots> rooms{};
            for (std::size_t i = 0U; i < lanes.size(); ++i) {
                if (round_draft_[i] == 0U) continue;
                const auto slot = lanes[i].slot;
                rooms[slot] = ::strix::serve::round_mtp_room(pos_[slot], cfg_.capacity, lanes[i].rows, cfg_.kmax);
            }
            extend_drafts(rooms);
        }
        round_staged_ = true;
    }

    void stage_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top, std::span<const ::strix::serve::CohortGroup> groups)
        requires(kOpsScores) {
        if (!std::ranges::any_of(groups, &::strix::serve::CohortGroup::reads_scores)) {
            stage_slot_rows(lanes, tokens, top);
            return;
        }
        if (!cfg_.sampled_windows || staged_ || round_staged_ || scored_round_.pending())
            throw std::logic_error("GLM cohort decoder: cannot open a scored verify round");
        work_ = scored_round_.stage(ops_, lanes, tokens.size(), top.size(), groups,
            {cfg_.slots, max_slot_window(), max_mixed_round_rows()}, cfg_.wide_scores ? cfg_.step_rows : std::min(kMaxRows, cfg_.step_rows),
            [this] { settle_keeps(); work_ = {}; },
            [&](std::span<const SlotRows> pass, std::size_t offset, std::size_t rows) {
                stage_pass(pass, tokens.subspan(offset, rows), top.subspan(offset, rows), false);
                staged_ = false;
                return ::strix::serve::ScoredPassRows{staged_row0_, staged_out_.flag};
            });
    }

    [[nodiscard]] bool selected_commit_pending() const noexcept requires(kOpsScores) {
        return scored_round_.pending();
    }

    void commit_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                          std::span<const std::uint32_t> keep, std::span<const std::uint32_t> terminal)
        requires(kOpsScores) {
        kept_ = scored_round_.commit(lanes, tokens, keep, terminal, pos_);
    }

    void stage_pass(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                    std::span<std::uint32_t> top, bool eager = true) {
        if (staged_) throw std::logic_error("GLM cohort decoder: a staged pass is still open");
        ::strix::serve::check_slot_windows(kWho, lanes, tokens.size(), top.size(),
                                           {cfg_.slots, max_slot_window(), cfg_.step_rows});
        settle_keeps();
        if (draft_context_)
            for (const auto& lane : lanes) reseed_context(lane.slot);
        lane_offset_.assign(lanes.size(), 0U);
        std::size_t at = 0;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            lane_offset_[i] = static_cast<std::uint32_t>(at);
            at += lanes[i].rows;
        }
        // verify_multi takes the windows sorted by slot (Engine::verify_multi), each at consecutive positions
        lane_order_.resize(lanes.size());
        std::iota(lane_order_.begin(), lane_order_.end(), std::size_t{0});
        std::ranges::sort(lane_order_, [&](std::size_t a, std::size_t b) { return lanes[a].slot < lanes[b].slot; });
        rows_.clear();
        staged_row0_.assign(lanes.size(), 0U);
        for (const auto i : lane_order_) {
            staged_row0_[i] = static_cast<std::uint32_t>(rows_.size());
            for (std::uint32_t j = 0; j < lanes[i].rows; ++j)
                rows_.push_back(row(lanes[i].slot, tokens[lane_offset_[i] + j], j));
        }
        staged_out_ = ops_.spec_stage(std::span<const WireRow>(rows_));
        check_rows(staged_out_, rows_.size());
        for (std::size_t i = 0; i < lanes.size(); ++i)
            for (std::uint32_t j = 0; j < lanes[i].rows; ++j)
                top[lane_offset_[i] + j] = staged_out_.id[staged_row0_[i] + j];
        staged_ = true;
        if (!eager || !cfg_.eager_drafts) return;
        // Both ranks: keep each window's greedy rows now (commit + catch-up, slot order), then draft the next step.
        eager_keep_.assign(lanes.size(), 0U);
        eager_draft_.assign(lanes.size(), 0U);
        pass_slots_.clear();
        for (const auto i : lane_order_) {
            const std::uint32_t row0 = staged_row0_[i];
            const auto win = tokens.subspan(lane_offset_[i], lanes[i].rows);
            const std::uint32_t k = ::strix::serve::greedy_window_keep(
                win, std::span<const std::uint32_t>(staged_out_.id).subspan(row0, lanes[i].rows));
            // Only the rows before the first non-finite flag are settled: a stop id (or cancel) the decoder applies
            // before that row ends the lane inside them, and a keep that reaches the flagged row is the request abort
            // at commit (as plain greedy). Rows from the flag on are never committed, and a cut lane drafts nothing.
            const std::uint32_t kept = ::strix::serve::finite_window_keep(
                k, std::span<const std::uint32_t>(staged_out_.flag).subspan(row0, lanes[i].rows));
            if (kept == 0U) continue;
            catch_up_.assign(win.begin() + 1, win.begin() + kept);
            catch_up_.push_back(staged_out_.id[row0 + kept - 1U]);
            keep_now(lanes[i].slot, row0, pos_[lanes[i].slot], kept, catch_up_);
            pos_[lanes[i].slot] += kept;
            eager_keep_[i] = kept;
            if (kept == k) {
                eager_draft_[i] = 1U;
                pass_slots_.push_back(lanes[i].slot);
            }
        }
        settle_keeps();
        if (!wide()) predraft();
    }

    void commit_slot_rows(std::span<const SlotRows> lanes, std::span<const std::uint32_t> tokens,
                          std::span<const std::uint32_t> keep) {
        if (scored_round_.pending()) {
            scored_round_.discard(keep);
            return;
        }
        if (wide()) {
            if (!round_staged_) throw std::logic_error("GLM cohort decoder: commit without a staged round");
            round_staged_ = false;
            if (lanes.size() != round_keep_.size() || tokens.size() != round_flag_.size())
                throw std::logic_error("GLM cohort decoder: commit differs from the staged round");
            ::strix::serve::check_slot_keeps(kWho, lanes, keep);
            std::size_t offset = 0;
            for (std::size_t i = 0; i < lanes.size(); ++i) {
                for (std::size_t j = 0; j < keep[i]; ++j)
                    if (round_flag_[offset + j] != 0U)
                        throw std::runtime_error("non-finite required row: request aborted (as plain greedy)");
                if (keep[i] > round_keep_[i])
                    throw std::logic_error("GLM cohort decoder: the decoder kept rows past the greedy window");
                offset += lanes[i].rows;
            }
            return;
        }
        if (!staged_) throw std::logic_error("GLM cohort decoder: commit without a staged pass");
        staged_ = false;  // resolved whatever happens below: the engine holds no second checkpoint
        if (lanes.size() != lane_offset_.size())
            throw std::invalid_argument("GLM cohort decoder: one kept count per staged window");
        ::strix::serve::check_slot_keeps(kWho, lanes, keep);
        // first the aborts (a kept row the plain run would process is non-finite), then the commits in slot order
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            for (std::uint32_t j = 0; j < keep[i]; ++j)
                if (staged_out_.flag[staged_row0_[i] + j] != 0U)
                    throw std::runtime_error("non-finite required row: request aborted (as plain greedy)");
        }
        if (cfg_.eager_drafts) {
            // the stage call kept the greedy rows; the decoder keeps the same, or fewer on a lane that ends here
            for (std::size_t i = 0; i < lanes.size(); ++i)
                if (keep[i] > eager_keep_[i])
                    throw std::logic_error("GLM cohort decoder: the decoder kept rows past the greedy window");
            return;
        }
        for (const auto i : lane_order_) {
            if (keep[i] == 0U) continue;  // discarded window (its lane was released): nothing committed
            const std::uint32_t row0 = staged_row0_[i];
            // catch-up pairs (h_j, x_{j+1}) of the kept rows: the accepted drafts, then the target's pick after them
            catch_up_.assign(tokens.begin() + lane_offset_[i] + 1, tokens.begin() + lane_offset_[i] + keep[i]);
            catch_up_.push_back(staged_out_.id[row0 + keep[i] - 1U]);
            // settled by the next engine call (settle_keeps): the commit itself is rank-local bookkeeping
            kept_.push_back({lanes[i].slot, row0, pos_[lanes[i].slot], keep[i], catch_up_});
            pos_[lanes[i].slot] += keep[i];
        }
    }

    // ---- drafts: the lane's MTP chain
    [[nodiscard]] bool device_drafts() const { return drafts_on(); }

    // propose_slot(slot, room) makes no drafter forward now: a rank 0 query (both ranks hold the same chain).
    [[nodiscard]] bool propose_slot_local(std::uint32_t slot, std::uint32_t room) const {
        if (slot >= cfg_.slots || !kept_.empty()) return false;
        if (!drafts_on() || room == 0U) return true;
        if (draft_context_ && draft_context_->pending(slot)) return false;
        if (!usable(slot)) return true;
        return ops_.spec_state(slot).drafts.size() >= std::min(room, cfg_.kmax);
    }

    [[nodiscard]] bool proposes_in_round() const { return cfg_.batch_mtp && drafts_on(); }

    [[nodiscard]] bool proposal_round_is_local(std::span<const ::strix::serve::CohortProposal> lanes) const {
        return std::ranges::all_of(lanes, [this](const auto& p) { return propose_slot_local(p.lane, p.room); });
    }

    void propose_slots(std::span<const ::strix::serve::CohortProposal> lanes) {
        settle_keeps();
        std::array<std::uint32_t, ::strix::serve::kPairLaneSpecSlots> rooms{};
        for (const auto& p : lanes) {
            check_slot(p.lane);
            rooms[p.lane] = std::min(p.room, cfg_.kmax);
            if (rooms[p.lane] != 0U) reseed_context(p.lane);
        }
        extend_drafts(rooms);
    }

    void propose_slot(std::uint32_t slot, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                      std::vector<double>& probability) {
        check_slot(slot);
        settle_keeps();
        tokens.clear();
        probability.clear();
        if (!drafts_on() || room == 0U) return;
        reseed_context(slot);
        std::uint32_t want = std::min(room, cfg_.kmax);
        if (cfg_.miss_budget) {
            const unsigned capped = miss_budget_[slot].limit(want + 1U);
            want = capped > 1U ? capped - 1U : 0U;
            if (want == 0U) return;
        }
        if (!usable(slot)) return;
        while (ops_.spec_state(slot).drafts.size() < want) {
            (void)ops_.spec_draft(slot);
            if (!usable(slot)) return;  // the drafter flagged a row: no drafts until the next catch-up seeds the chain
        }
        const auto& st = ops_.spec_state(slot);
        const std::size_t n = std::min<std::size_t>(want, st.drafts.size());
        tokens.assign(st.drafts.begin(), st.drafts.begin() + static_cast<std::ptrdiff_t>(n));
        for (std::size_t j = 0; j < n; ++j) probability.push_back(j < st.conf.size() ? double(st.conf[j]) : 0.0);
    }

    // Optional miss-budget telemetry feed for a completed pass (no-op when disabled).
    void observe_miss_budget(std::uint32_t slot, ::strix::spec::MissSample sample,
                             unsigned rows, unsigned accepted, double plain_ms) noexcept {
        if (!cfg_.miss_budget || slot >= miss_budget_.size()) return;
        miss_budget_[slot].observe(sample, rows, accepted, plain_ms);
    }

    [[nodiscard]] unsigned miss_budget_limit(std::uint32_t slot, unsigned room) const noexcept {
        if (!cfg_.miss_budget || slot >= miss_budget_.size()) return room;
        return miss_budget_[slot].limit(room);
    }

    [[nodiscard]] bool supports_kv_recompute() const { return true; }

    // The next prompt resets the slot (Engine::reset): a released lane's unsettled keep is dropped (its commit and
    // catch-up would only feed state the reset discards).
    void release_slot(std::uint32_t slot) {
        check_slot(slot);
        if (draft_context_) draft_context_->drop(slot);
        std::erase_if(kept_, [slot](const SpecKeep& k) { return k.slot == slot; });
    }

    [[nodiscard]] std::uint64_t position(std::uint32_t slot) const { return pos_.at(slot); }

private:
    struct PromptState {
        std::uint64_t rows;
        bool wmma;
        std::vector<std::uint8_t> bytes;
    };
    auto draft_context_replay() requires(kOpsDraftContext) {
        return [this](std::uint32_t slot, std::size_t source, std::uint64_t first,
                      std::span<const std::uint32_t> tokens) {
            ops_.reseed_draft_context(slot, source, first, tokens);
        };
    }

    void reseed_context(std::uint32_t slot) {
        if constexpr (kOpsDraftContext) {
            if (draft_context_) draft_context_->settle(slot, draft_context_replay());
        }
    }

    // One lane's committed window, not yet applied to the engine: Engine::commit of its kept rows and the drafter
    // catch-up over them (spec_keep), run at the start of the next engine call on each rank, in commit order.
    // Both ranks after a drafted decode or verify pass: extend the chain of every lane of the pass to the next step's
    // depth for that many live lanes (a larger ask of the decoder drafts the rest by propose, with a message).
    void predraft() {
        const std::uint32_t want = draft_depth(cfg_.kmax, static_cast<std::uint32_t>(pass_slots_.size()), cfg_.sparse_drafts, cfg_.step_rows);
        if (!drafts_on() || want == 0U) return;
        if (cfg_.batch_mtp) {
            std::array<std::uint32_t, ::strix::serve::kPairLaneSpecSlots> rooms{};
            for (const auto slot : pass_slots_)
                if (pos_[slot] + want + 1U < cfg_.capacity) rooms[slot] = want;
            extend_drafts(rooms);
            return;
        }
        for (const auto slot : pass_slots_) {
            if (pos_[slot] + want + 1U >= cfg_.capacity) continue;
            if (!usable(slot)) continue;  // an unseeded or flagged chain drafts nothing (as propose_slot)
            while (ops_.spec_state(slot).drafts.size() < want) {
                (void)ops_.spec_draft(slot);
                if (!usable(slot)) break;  // the drafter flagged a row: no drafts until the next catch-up
            }
        }
    }
    // Each lane advances at most one draft per pass, from its own last
    // hidden row. Mirrors the round proposals when eager drafting can prepare
    // them inside verify's replicated call.
    void extend_drafts(std::span<const std::uint32_t> rooms) {
        ::strix::serve::extend_round_mtp<::strix::serve::kPairLaneSpecSlots>(rooms.first(cfg_.slots), cfg_.mtp_rows,
            [this](std::uint32_t slot, std::uint32_t room) {
                return usable(slot) && ops_.spec_state(slot).drafts.size() < room;
            }, [this](std::span<const std::uint32_t> slots) {
                if (slots.size() == 1U) (void)ops_.spec_draft(slots.front());
                else ops_.spec_draft_batch(slots);
            });
    }

    void keep_now(std::uint32_t slot, std::uint32_t row0, std::uint64_t pos, std::uint32_t keep,
                  std::span<const std::uint32_t> catch_up) {
        if (!cfg_.batch_mtp) ops_.spec_keep(slot, row0, pos, keep, catch_up);
        else kept_.push_back({slot, row0, pos, keep, {catch_up.begin(), catch_up.end()}});
    }
    void settle_keeps() {
        ::strix::serve::for_each_keep_pass(std::span<const SpecKeep>(kept_), cfg_.batch_mtp, cfg_.step_rows, cfg_.mtp_rows,
            [this](const SpecKeep& k) { ops_.spec_keep(k.slot, k.row0, k.pos, k.keep, k.catch_up); },
            [this](std::span<const SpecKeep> pass) { ops_.spec_keep_batch(pass); });
        kept_.clear();
    }

    [[nodiscard]] bool wide() const noexcept { return cfg_.lane_spec != ::strix::serve::PairLaneSpec::legacy; }
    void count_pass(std::size_t rows) {
        if (!wide()) return;
        const auto n = static_cast<std::uint32_t>(rows);
        ++work_.passes;
        ++work_.eager;
        work_.physical_rows += n;
        work_.max_pass_rows = std::max(work_.max_pass_rows, n);
    }
    [[nodiscard]] bool drafts_on() const noexcept { return cfg_.kmax != 0U; }
    [[nodiscard]] bool usable(std::uint32_t slot) const {
        const auto& st = ops_.spec_state(slot);
        return st.seeded && !st.disabled && st.p == pos_[slot] && !st.drafts.empty();
    }
    static constexpr const char* kWho = "GLM cohort decoder";
    static constexpr bool kOpsGroups = requires(Ops& o, const Ops& v, std::span<const std::uint32_t> s,
                                                std::span<const std::span<const std::uint32_t>> p, std::span<std::uint32_t> f) {
        o.prefill_mtp_group(s, p, f);
        { v.prefill_group_supported() } -> std::convertible_to<bool>;
        { v.prefill_group_rows() } -> std::convertible_to<std::uint64_t>;
    };
    // `rows`: the call rows the prompt runs in (serve::SoloPrefill::admission_rows; 0 = the CLI's whole-prompt calls).
    [[nodiscard]] bool select_wmma(std::uint64_t total, std::uint64_t positions, unsigned lanes, unsigned rows) const {
        if constexpr (requires { ops_.select_turbo_prefill(total, 0U, true, lanes, rows); }) {
            const auto generated = static_cast<unsigned>(std::min<std::uint64_t>(
                positions > total ? positions - total : 0U, UINT32_MAX));
            return ops_.select_turbo_prefill(total, generated, true, lanes, rows);
        } else {
            (void)total, (void)positions, (void)lanes, (void)rows;
            return false;
        }
    }
    [[nodiscard]] bool group_ready() const {
        if constexpr (kOpsGroups) return cfg_.mtp && ops_.prefill_group_supported();
        else return false;
    }
    // A member is one prefill call of its solo run: at most one chunk, the engine's piece and below the capacity.
    [[nodiscard]] std::uint64_t group_member_rows() const {
        if constexpr (kOpsGroups) {
            std::uint64_t n = std::min<std::uint64_t>(ops_.prefill_group_rows(), cfg_.capacity - 1U);
            if (cfg_.prefill_chunk != 0U) n = std::min<std::uint64_t>(n, cfg_.prefill_chunk);
            return n;
        } else {
            return 0U;
        }
    }
    void check_slot(std::uint32_t slot) const { ::strix::serve::check_slot_index(kWho, slot, cfg_.slots); }
    static void check_rows(const SpecStageOut& v, std::size_t rows) {
        if (v.id.size() < rows || v.flag.size() < rows)
            throw std::runtime_error("GLM cohort decoder: verify returned a wrong row count");
    }
    [[nodiscard]] WireRow row(std::uint32_t slot, std::uint32_t token, std::uint32_t j) const {
        const std::uint64_t pos = pos_[slot] + j;
        if (pos + 1U >= cfg_.capacity) throw std::invalid_argument("GLM cohort decoder: row past the slot capacity");
        return WireRow{slot, token, pos};
    }
    void order_by_slot(std::span<const std::uint32_t> window) {
        order_.resize(window.size());
        std::iota(order_.begin(), order_.end(), std::size_t{0});
        std::ranges::sort(order_, [&](std::size_t a, std::size_t b) { return window[a] < window[b]; });
    }

    Ops& ops_;
    CohortDecoderConfig cfg_;
    std::unique_ptr<::strix::serve::DraftContextTape> draft_context_;
    std::uint32_t verify_live_lanes_ = 0U;
    const bool wide_lookahead_ = cfg_.lane_spec == ::strix::serve::PairLaneSpec::speculate &&
        cfg_.batch_mtp && cfg_.draft_lookahead;
    std::vector<std::uint64_t> pos_;  // per slot: the next position (rows committed)
    std::uint64_t prompt_rows_ = 0;
    std::uint64_t prompt_positions_ = 0;
    std::vector<bool> prefill_wmma_;
    ::strix::serve::SoloPrefill solo_{cfg_.prefill_chunk, cfg_.capacity, cfg_.solo_whole_prompt};
    std::vector<::strix::serve::PrefillRegime> regime_;  // per slot: the geometry of its current prompt
    std::vector<bool> regime_open_;                       // per slot: the next prefill call decides regime_
    std::vector<std::size_t> order_, lane_order_;
    std::vector<WireRow> rows_;
    std::vector<std::uint32_t> lane_offset_, staged_row0_, catch_up_, eager_keep_, eager_draft_, pass_slots_;
    SpecStageOut staged_out_;
    bool staged_ = false;
    bool round_staged_ = false;
    std::vector<std::uint32_t> round_flag_, round_keep_, round_draft_;
    ::strix::serve::ScoredRound scored_round_;
    ::strix::serve::CohortVerifyWork work_{};
    std::vector<SpecKeep> kept_;  // committed windows the next engine call settles (commit order)
    std::vector<::strix::spec::MissBudgetController> miss_budget_;  // allocated only when cfg_.miss_budget is true
};

// The shared decoder's scheduling data for the GLM pair: drafts are the MTP chain (plus the opt-in per-request lookup,
// CohortDecoderConfig::context_lookup), at most kmax per window; the row-cost prior is the lead's G2 seed (30 + 11 * rows + 2.5 * windows ms) until
// the decoder's own fit of the observed steps replaces it; one prompt slice = one lead chunk between decode rounds.
// Prompt pacing = the lead's PrefillInterleave base: a chunk owes the decoding requests ONE decode round
// (PrefillDecodeDebt), so every step runs one prompt slice and one decode pass. That is prompt_share 0 (no time
// debt); the default share 1 holds the next admission until the decoders got as many ms as the prompt pass took,
// i.e. ~prompt_ms / step_ms rounds (a 33-row GLM pair prompt ~360-460 ms vs a 1-lane step ~80 ms: ~5 rounds).
[[nodiscard]] inline ::strix::serve::CohortConfig glm_cohort_scheduling(const CohortDecoderConfig& c,
                                                                      bool short_first = true) {
    ::strix::serve::CohortConfig config;
    config.admission = short_first ? ::strix::serve::QueueSelection::short_first : ::strix::serve::QueueSelection::fifo;
    config.context_draft = c.context_lookup;
    config.group_sampled_prompts = !c.sampled_windows;
    config.bind_verify_live_lanes = c.draft_context.rows_per_slot != 0U;
    config.max_draft = c.kmax;
    config.prior = ::strix::serve::CycleCost{30.0, 11.0, 2.5, 0.0};
    config.prompt_share = 0.0;
    // Solo prompts in the CLI geometry (the whole slot per slice), pieces of the lead's chunk beside decoding lanes;
    // STRIX_SERVE_SOLO_WHOLE_PROMPT=0 (solo_whole_prompt false): one lead chunk per slice, as before.
    ::strix::serve::bind_solo_prefill(config, {c.prefill_chunk, c.capacity, c.solo_whole_prompt});
    // The backend offers groups only for the bitwise-eligible chunked MTP bootstrap.
    config.prompt_group.short_rows = kGroupShortRows;
    if (c.lane_spec != ::strix::serve::PairLaneSpec::legacy) {
        config.burst_admission = true;
        // Opt-in one-pass burst admission (STRIX_SERVE_BURST_ONE_PASS=1): preserves default C1/C8 and EXACT timing.
        config.burst_one_pass = false;
        if (c.lane_spec == ::strix::serve::PairLaneSpec::speculate) {
            ::strix::serve::configure_pair_lane_spec(config, c.slots, c.step_rows, c.mtp_rows, 0.0,
                                                      static_cast<double>(spec::kSeededMtpStepMs),
                                                      c.price_seeded_drafts && c.batch_mtp);
            if (c.lane_spec_regime) ::strix::serve::apply_lane_spec_regime(config);
            if (c.context_lookup && !config.max_draft_by_live.empty()) {
                const auto lookup_cap = cohort_lookup_draft_cap(c);
                config.max_draft = std::max(config.max_draft, lookup_cap);
                config.max_draft_by_live[0] = std::max(config.max_draft_by_live[0], lookup_cap);
            }
        }
        return config;
    }
    // Draft depth per live lane count = the lane's fair share of the step's spare rows, ceil((kMaxRows - live) / live),
    // with optional ragged windows when only a subset of lanes can draft. Every extra proposed draft is
    // one MTP forward on both ranks before the row plan runs; the lead drafts lazily (draft_round only for a row its
    // cost model buys), so a deeper chain than the forward can verify is pure cost (C4: 12 drafts for 4 spare rows).
    config.max_draft_by_live.resize(c.slots);
    for (std::uint32_t live = 1; live <= c.slots; ++live)
        config.max_draft_by_live[live - 1U] = draft_depth(c.kmax, live, c.sparse_drafts, c.step_rows);
    if (c.context_lookup && !config.max_draft_by_live.empty()) {
        const auto lookup_cap = cohort_lookup_draft_cap(c);
        config.max_draft = std::max(config.max_draft, lookup_cap);
        config.max_draft_by_live[0] = std::max(config.max_draft_by_live[0], lookup_cap);
    }
    return config;
}

// The decoder bound to the shared backend: the prefill policy hands each call its prompt's total rows.
template <class Ops>
[[nodiscard]] std::unique_ptr<FixedKvCohort<GlmCohortDecoder<Ops>>> make_glm_cohort(Ops& ops, CohortDecoderConfig config) {
    using Decoder = GlmCohortDecoder<Ops>;
    auto decoder = std::make_unique<Decoder>(ops, config);
    const auto lanes = config.slots;
    const auto context = static_cast<std::uint32_t>(std::min<std::uint64_t>(config.capacity, ~std::uint32_t{0}));
    return std::make_unique<FixedKvCohort<Decoder>>(
        std::move(decoder), context, config.step_rows, lanes,
        [](Decoder& d, const ::strix::serve::CohortPrefillScope& scope, bool) { d.set_prompt_scope(scope); },
        ::strix::serve::pair_round_rows(config.lane_spec, lanes, config.step_rows));
}

}  // namespace strix::glm::serve
