#pragma once
#include "strix/spec/mtp/hip_mtp_runtime.hpp"
#include "strix/spec/verify/mtp_selection_transaction.hpp"
#include "strix/spec/lookup/mtp_context_draft.hpp"
#include "strix/spec/lookup/mtp_ngram_draft.hpp"
#include "strix/spec/lookup/mtp_frame_draft.hpp"
#include "strix/spec/mtp/mtp_shared_execution_witness.hpp"
#include "strix/spec/verify/block_proposer.hpp"
#include "strix/spec/lookup/history_copy.hpp"
#include "strix/spec/lookup/paged_lookup_draft.hpp"
#include "strix/spec/dflash/burst_depth.hpp"
#include "strix/spec/cost/miss_budget_controller.hpp"
namespace strix {
class HipMtpWindowVerifier;
class HipKnownPrefixWindow;
struct HipMtpVerifiedTargetRows;
struct HipMtpGreedyCycleResult {
    std::vector<std::uint32_t> emitted_tokens;
    std::shared_ptr<MtpSelectionReceipt> selection_receipt;
    std::optional<std::string> selection_failure;
    std::vector<std::optional<ModelContentIdentity>> output_logits_digests; // emitted rows, diagnostic only
    std::uint32_t proposed_candidates=0,accepted_candidates=0;
    std::uint64_t consumed_target_rows=0;
    std::uint64_t target_forwards=0; // own dispatches; shared cohort execution is counted separately
    std::optional<double> verify_wall_ms; // single-cycle host wall, through target selection and commit
    bool eos=false,terminal_budget=false;
    HipMtpTargetHiddenTicket final_target;
    bool attempted_target_window=false,accepted_target_window=false,target_checkpoint_restored=false;
    std::uint32_t target_r2_dispatches=0,target_projection_launches_saved=0;
    std::uint32_t target_window_rows=0; // verifier choice: owner rows, 1 = serial; 0 without verifier
    MtpSharedExecutionCycle shared; // cohort cycles: shared verification window / batched draft launches (witness)
};
// Explicit qualified native MTP consumer, with serial or prepared closed-window target verification.
// Native execution/performance qualification is separate from source admission.
// Each returned token comes from a completed target head. Accepted candidates
// only decide how far to continue; they never replace actual target selection.
// The caller retains exclusive target session/dispatcher/resource ownership.
class HipMtpGreedyRuntime final {
public:
    HipMtpGreedyRuntime(std::shared_ptr<HipMtpRuntime>,
        QualifiedMtpDraftPlan,ActivatedMtpDraftPlan,
        std::shared_ptr<HipMtpTargetHidden>,SerialSessionContext&,
        const ExecutionRuntimeResources&,DirectLaunchDispatcher&,
        std::shared_ptr<const void> actual_target_resource_owner);
    ~HipMtpGreedyRuntime();
    HipMtpGreedyRuntime(const HipMtpGreedyRuntime&)=delete;
    HipMtpGreedyRuntime& operator=(const HipMtpGreedyRuntime&)=delete;
    // Explicit prepared closed-window target verification. Must be configured
    // before the first cycle; absent configuration preserves serial verification.
    void use_window_verifier(std::shared_ptr<HipMtpWindowVerifier>);
    // Draft chains stop after the first draft below this max softmax probability
    // (0 = full depth); the verifier receives every draft probability.
    void set_draft_min_probability(float);
    void set_draft_confidence_depth(spec::MtpConfidenceDepth);
    // At most this many predictor drafts per cycle (0 = no cap; default STRIX_MTP_DRAFT_DEPTH_MAX): drafts only.
    void set_depth_grouping(bool enabled) noexcept;
    [[nodiscard]] bool depth_grouping() const noexcept;
    void set_draft_depth_max(std::uint32_t);
    [[nodiscard]] std::uint32_t draft_depth_max() const noexcept;
    // Context n-gram extension of the draft chain (strix/mtp_ngram_draft.hpp): `prompt` is the request's
    // prompt. Needs the window verifier and greedy selection; set before the first cycle. Cohort cycles
    // (begin_cycle_draft without the cost model) do not use it.
    void enable_ngram_draft(std::span<const std::uint32_t> prompt,MtpNgramDraftConfig config={});
    [[nodiscard]] const MtpNgramDraftStats* ngram_stats() const noexcept;
    // Opt-in context copy/n-gram drafter (strix/mtp_context_draft.hpp) instead of the extension above:
    // same prerequisites; it may also replace the chain with a gated context span before any predictor forward.
    // observe_only (after enable_ngram_draft): ordinary cycles keep the extension above unchanged; the context
    // drafter only learns from host shadows of each cycle and supplies propose_wide.
    void enable_context_draft(std::span<const std::uint32_t> prompt,MtpContextDraftConfig config={},bool observe_only=false,
        bool lookup_first=false,bool cohort_lookup_first=false);
    [[nodiscard]] const MtpContextDraftStats* context_stats() const noexcept;
    // Opt-in strict tool-call frame proposals (strix/mtp_frame_draft.hpp): inside a tool call, the common
    // continuation of the request's earlier frames extends the confident chain like the n-gram extension (and
    // takes precedence over it in that cycle). Same prerequisites as enable_ngram_draft; set before the first cycle.
    void enable_frame_draft(std::span<const std::uint32_t> prompt,MtpFrameDraftConfig config);
    [[nodiscard]] const MtpFrameDraftStats* frame_stats() const noexcept;
    [[nodiscard]] bool enable_history_copy(std::span<const std::uint32_t> prompt);
    // External block proposals (strix/spec/verify/block_proposer.hpp): before each eligible cycle with the window
    // verifier, `proposer` may supply the candidates (up to the cycle's draft depth). A non-empty proposal replaces
    // the cycle's predictor chain and context sources, as a gated context span does (no predictor forward; the
    // predictor reconciles from the committed rows); the window verifies every row, so each emitted id is the
    // target's selection. The proposer hears every committed cycle and every failed one. Null unbinds; idle only.
    void set_block_proposer(std::shared_ptr<spec::BlockProposer> proposer,
                            std::span<const std::uint32_t> prompt={},bool exact=true);
    // The open (or last) cycle's candidates came from the block proposer.
    [[nodiscard]] bool block_proposed_cycle() const noexcept;
    [[nodiscard]] const lookup::HistoryCopyStats* history_copy_stats() const noexcept;
    // Opt-in paged-history trigram lookup drafter (strix/spec/lookup/paged_lookup_draft.hpp, STRIX_PAGED_TRIGRAM_LOOKUP):
    // the request takes one slot of the shared owner with `prompt` as its history and asks it before the history-copy
    // drafter and the predictor chain; a hit drafts the cycle without a predictor forward. Same prerequisites as
    // enable_history_copy; false (nothing bound) when they do not hold or the owner has no free slot. The slot is
    // returned when the runtime is destroyed. The target verifies every row, so emitted tokens never depend on it.
    [[nodiscard]] bool enable_paged_lookup(std::shared_ptr<lookup::paged_engine::PagedLookupDraft> owner,
        std::span<const std::uint32_t> prompt);
    // The bound owner and slot (null / no value: not bound).
    [[nodiscard]] lookup::paged_engine::PagedLookupDraft* paged_lookup() const noexcept;
    [[nodiscard]] std::optional<std::uint32_t> paged_lookup_slot() const noexcept;
    // The lane a cohort round prefetches for this request (one device query for every lane before the members'
    // draft_begin): the slot, the pending token of `initial` and the copy room of a `rows`-row verify window.
    // nullopt: not bound, or the pending token is one of `eos`.
    [[nodiscard]] std::optional<lookup::paged_engine::Lane> paged_lookup_lane(const HipMtpTargetHiddenTicket& initial,
        std::uint32_t rows,std::uint32_t token_budget,std::span<const std::uint32_t> eos_tokens) const;
    // Set by hip_mtp_paged_lookup_prefetch: the lanes of the cohort query that holds this request's row, so the
    // next draft_begin reads it at that width's copy cap. One cycle only.
    void note_paged_lookup_round(std::uint32_t lanes) noexcept;
    // Opt-in burst depth selector (strix/spec/dflash/burst_depth.hpp): the lane's burst gear bounds the predictor
    // drafts of a cycle and, in a cost-model cycle, the logistic-survival Dinkelbach cut keeps the leading drafts
    // worth their verify rows. Needs the window verifier, the draft head, greedy selection and an adaptive depth
    // policy; false (nothing bound) otherwise. Set before the first cycle. Drafts only.
    [[nodiscard]] bool enable_burst_depth(const spec::dflash::BurstDepthPolicy& policy);
    // Score reached predictor rows on the solo route. A lookup or other external suffix supplies no labels.
    [[nodiscard]] bool enable_burst_depth(const spec::dflash::BurstDepthPolicy& policy, bool survival_feedback);
    [[nodiscard]] const spec::dflash::BurstDepthSelector* burst_depth() const noexcept;
    // Opt-in cache-miss row budget controller (strix/spec/cost/miss_budget_controller.hpp).
    // Disabled by default so existing Qwen3.8/Qwen4 routes and defaults remain unchanged.
    void enable_miss_budget(bool enabled) noexcept;
    void observe_miss_budget(spec::MissSample sample, unsigned rows, unsigned accepted, double plain_ms) noexcept;
    [[nodiscard]] const spec::MissBudgetController* miss_budget() const noexcept;
    // Prime source positions in order with actual next prompt tokens. The last
    // prompt row is reserved for begin/cycle with its actual target prediction.
    void prime_prompt(std::span<const HipMtpReplayRow>);
    // Fresh serial prompt ingestion retains only the adjacent target tickets;
    // each known next prompt token primes the preceding predictor row. Returns
    // the final prompt row and its actual first generated pending selection.
    [[nodiscard]] HipMtpTargetHiddenTicket prefill_prompt(std::span<const std::uint32_t>);
    // initial_target.predicted_token is an already emitted, unconsumed pending
    // token. Consume it and return only subsequent newly verified outputs.
    // EOS pending consumes nothing; terminal EOS/budget leaves the last output
    // pending. Continue with final_target without emitting that token twice.
    [[nodiscard]] HipMtpGreedyCycleResult cycle(const HipMtpTargetHiddenTicket& initial_target,
        std::uint32_t maximum_candidates,std::uint32_t token_budget,
        std::span<const std::uint32_t> eos_tokens={},MtpSelectionTransaction* transaction=nullptr);
    [[nodiscard]] bool failed() const noexcept;
    [[nodiscard]] const HipMtpRuntime& native_runtime() const noexcept;
    // STRIX_SERVE_CYCLE_PACK: the next finish_cycle leaves its reconciliation completion deferred; the cohort
    // completes every member's owner with one packed fence right after its finish loop.
    void defer_reconcile_for_cycle_pack(bool on) noexcept;
    // A draft chain is open: draft_end() will finish it (and complete its predictor owner).
    [[nodiscard]] bool draft_chain_open() const noexcept;
    // cycle() in two phases, for a caller that verifies the drafts of several sessions at once
    // (hip_mtp_greedy_cohort_cycle). begin_cycle_draft drafts for initial_target exactly as cycle
    // does (cost_model = false drafts up to the minimum probability only) and returns the draft
    // depth limit; drafting() is false afterwards only when the pending token is EOS (nothing to
    // verify). finish_cycle publishes the target-verified rows as cycle does. An exception between
    // the phases must be followed by fail_cycle().
    std::uint32_t begin_cycle_draft(const HipMtpTargetHiddenTicket& initial_target,
        std::uint32_t maximum_candidates,std::uint32_t token_budget,
        std::span<const std::uint32_t> eos_tokens,bool cost_model,bool allow_history_copy=true,bool multi_lane=false);
    // begin_cycle_draft in phases (HipMtpRuntime::propose_chain_begin and the rest), so that a cohort
    // enqueues draft step k of every session before waiting for any: draft_begin (same arguments and
    // result; drafting() false: nothing to draft), then while draft_launch_step() and draft_after_step(),
    // then draft_end(). Each session's launches, waits and drafts are those of begin_cycle_draft.
    std::uint32_t draft_begin(const HipMtpTargetHiddenTicket& initial_target,
        std::uint32_t maximum_candidates,std::uint32_t token_budget,
        std::span<const std::uint32_t> eos_tokens,bool cost_model,bool allow_history_copy=true,bool multi_lane=false);
    [[nodiscard]] bool draft_launch_step();
    [[nodiscard]] bool draft_after_step();
    void draft_end();
    [[nodiscard]] bool drafting() const noexcept;
    // Multi-session draft batch (STRIX_MTP_DRAFT_BATCH=1): the native runtime of an open fast greedy predictor chain
    // (after draft_begin), or null; draft_after_step/draft_end keep their meaning for a batched chain.
    [[nodiscard]] HipMtpRuntime* draft_batch_runtime() noexcept;
    // Why draft_batch_runtime() is null (none when it is not); diagnostics only (shared-execution witness).
    [[nodiscard]] MtpDraftBatchDecline draft_batch_decline() const noexcept;
    [[nodiscard]] std::span<const std::uint32_t> drafted_candidates() const noexcept;
    [[nodiscard]] std::span<const float> drafted_probabilities() const noexcept;
    // Candidates from this index on came from a context source (the n-gram extension or the context drafter),
    // SIZE_MAX when none did: their probabilities are learned acceptances, not predictor probabilities.
    [[nodiscard]] std::size_t drafted_external_first() const noexcept;
    [[nodiscard]] std::size_t drafted_external_count() const noexcept;
    // Cohort cycles (opt-in, after draft_end): the context source of the request (enable_ngram_draft or
    // enable_context_draft) continues the confident predictor prefix up to `rows`-1 candidates, keeping only the
    // leading context rows whose learned acceptance is at least `gate` (the chain gate). Returns the context rows
    // added (0: drafts unchanged). The verifier treats them as external rows; the target verifies every row, so
    // emitted tokens never depend on it.
    std::size_t extend_cohort_drafts(std::uint32_t rows,double gate);
    // Cross-request lookup (opt-in): the n-gram extension also continues from the committed context of these
    // other requests' n-gram drafters when its own context has no match (strix/mtp_ngram_draft.hpp set_peers).
    // Pointers are borrowed until the next call; the caller refreshes them before each cycle.
    void set_ngram_peers(std::span<const HipMtpGreedyRuntime* const> peers);
    // Sampled decoding: the distribution of every drafted candidate (empty when the target selects first-max).
    [[nodiscard]] std::span<const TokenDraft> drafted_distributions() const noexcept;
    [[nodiscard]] HipMtpGreedyCycleResult finish_cycle(const HipMtpTargetHiddenTicket& initial_target,
        HipMtpVerifiedTargetRows verified,std::uint32_t token_budget,std::span<const std::uint32_t> eos_tokens);
    void fail_cycle() noexcept;
    // Wide copy verify (opt-in, --mtp-copy-wide-rows; apps/hip_mtp_wide_copy.hpp): the caller verifies rows-1
    // context tokens after initial's pending token with one external rows-row known forward. propose_wide returns
    // them (the context drafter's gated wide span, or `forced` when given: diagnostics only) or empty, and then
    // nothing changed. A non-empty proposal opens the cycle: only replay_wide_row, finish_wide_cycle, abandon_wide_cycle (or
    // fail_cycle) may follow. It needs an idle healthy owner with the window verifier, greedy selection, a non-EOS
    // pending token, at least `rows` output budget and `rows` free target and predictor positions, and is empty
    // during the cooldown after an abandoned wide cycle (until the committed frontier passes its rejected row).
    [[nodiscard]] std::vector<std::uint32_t> propose_wide(const HipMtpTargetHiddenTicket& initial,std::uint32_t rows,
        std::uint32_t token_budget,std::span<const std::uint32_t> eos_tokens,std::span<const std::uint32_t> forced={});
    // After restoring the pre-window checkpoint, advance the target alone.
    // Predictor state is published exactly once by finish_wide_cycle.
    [[nodiscard]] HipMtpTargetHiddenTicket replay_wide_row(std::uint32_t token);
    // Publishes the externally verified wide prefix: the target session already committed rows 0..k
    // (inputs[0] is initial's pending token, inputs[r] the accepted proposal row r) and final_target is row k's
    // actual ticket (its prediction is emitted.back()). hidden[0] is initial.view() and hidden[r] row r-1's wide
    // tap: the predictor primes the k+1 teacher rows (hidden[r], inputs[r]) as the tiled prompt does; the context
    // drafter finishes the cycle (verified proposal rows, accepted rows) and the draft context observes the outputs.
    [[nodiscard]] HipMtpGreedyCycleResult finish_wide_cycle(const HipMtpTargetHiddenTicket& initial,
        HipMtpTargetHiddenTicket final_target,std::span<const MtpDeviceView> hidden,std::span<const std::uint32_t> inputs,
        std::vector<std::uint32_t> emitted,std::uint32_t verified,std::uint32_t rows,
        std::uint32_t token_budget,std::span<const std::uint32_t> eos_tokens);
    // A rejected wide cycle whose target state the caller restored to the proposal's frontier: nothing is
    // committed and the runtime returns to its state before propose_wide (proposal state, candidates, predictor
    // untouched). `truth` is the target's selections up to and including the rejected row: the context drafter
    // learns from it, and no wide cycle is proposed again until the committed frontier passes that row.
    void abandon_wide_cycle(std::span<const std::uint32_t> truth);
    [[nodiscard]] HipMtpWindowVerifier* window_verifier() const noexcept;
    [[nodiscard]] SerialSessionContext& target_session() const noexcept;
    [[nodiscard]] DirectLaunchDispatcher& target_dispatcher() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// One generation cycle of several independent sessions, each with its own window-verified greedy
// runtime. Every session drafts as in cycle() (up to the minimum probability; no cost-model stop)
// and gets the prefix owner verify() would size for its drafts; sessions are packed into cohorts
// of 4 or 8 rows (a smaller window may be rounded up with padding rows, which are never accepted)
// verified by one cohort window each. A session whose owner does not fit, or that is left alone,
// verifies with its own verify(). Each result is the session's own cycle result: every emitted
// token is that session's target greedy token. An EOS pending token emits nothing (result eos).
struct HipMtpGreedyCohortMember {
    HipMtpGreedyRuntime* runtime=nullptr;
    const HipMtpTargetHiddenTicket* initial=nullptr;
    std::uint32_t maximum_candidates=0,budget=0;
    std::span<const std::uint32_t> eos;
    std::uint32_t slot=0;
    MtpSelectionTransaction* transaction=nullptr;
};
struct HipMtpGreedyCohortStats {std::uint64_t cohort_windows=0,cohort_sessions=0,cohort_rows=0,solo_windows=0,cohort_chunks=0;
    MtpSharedExecutionStats shared;};
class MtpBatchWindowController;
// The draft phase of hip_mtp_greedy_cohort_cycle alone, for a caller that verifies through
// HipMtpWindowVerifier::forward_cohort / commit_cohort and publishes with finish_cycle (the shared multi-request
// decoder): every member drafts as in that cycle with `cap` rows per session (the pending row included). Result:
// member m has an open cycle (false: its pending token is EOS); each open cycle ends with finish_cycle or fail_cycle.
// full_batches lets a round wider than the native MTP owner issue as many owner passes as it needs.
[[nodiscard]] std::vector<bool> hip_mtp_greedy_cohort_draft(std::span<const HipMtpGreedyCohortMember> members,
    std::uint32_t cap,HipMtpGreedyCohortStats* stats=nullptr,bool full_batches=false);
// The finish phase of such a cycle: finish_cycle of every member (initial = its pending row before the window) with
// its rows from HipMtpWindowVerifier::commit_cohort, under the cycle-pack reconciliation of hip_mtp_greedy_cohort_cycle
// (members drafted as one packed cohort settle their predictor reconciliation together).
// One device query of the paged lookup for every bound lane of a cohort round, before the members' draft_begin
// (the cohort cycles here call it). rows: each member's verify rows this round (one value: every member's).
void hip_mtp_paged_lookup_prefetch(std::span<const HipMtpGreedyCohortMember> members,std::span<const std::uint32_t> rows);
[[nodiscard]] std::vector<HipMtpGreedyCycleResult> hip_mtp_greedy_cohort_finish(
    std::span<const HipMtpGreedyCohortMember> members,std::vector<HipMtpVerifiedTargetRows> verified);
[[nodiscard]] std::vector<HipMtpGreedyCycleResult> hip_mtp_greedy_cohort_cycle(
    std::span<const HipMtpGreedyCohortMember> members,HipMtpGreedyCohortStats* stats=nullptr,
    MtpBatchWindowController* joint=nullptr,MtpBatchWindowController* policy_joint=nullptr);
// Serve cycle receipt (STRIX_SERVE_RECEIPT=1, strix/serve/cycle_receipt.hpp). Wall time the calling thread spent
// proposing drafts since the previous call (0 with the switch unset), and the resolved state of the runtime's
// serve levers for the activation lines.
[[nodiscard]] double hip_mtp_take_serve_draft_ms() noexcept;
struct HipMtpServeLever {std::string name,env;bool active=false;std::string value;};
[[nodiscard]] std::vector<HipMtpServeLever> hip_mtp_serve_levers();
} // namespace strix
