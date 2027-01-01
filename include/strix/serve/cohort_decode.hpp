#pragma once

#include "strix/serve/cohort_pass_limits.hpp"
#include "strix/serve/decode_route.hpp"
#include "strix/spec/round_receipt.hpp"
#include "strix/spec/verify/batched_sampled_window.hpp"
#include "strix/exec/descriptor.hpp"
#include "strix/exec/route_counters.hpp"
#include "strix/spec/lookup/mtp_context_draft.hpp"
#include "strix/spec/draft/dual_sam_policy.hpp"
#include "strix/spec/verify/mtp_selection_transaction.hpp"
#include "strix/serve/cycle_receipt.hpp"
#include "strix/serve/prefill_group.hpp"
#include "strix/serve/mixed_prompt_windows.hpp"
#include "strix/serve/prompt_piece.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/serve/short_first.hpp"
#include "strix/serve/slot_draft_gate.hpp"
#include "strix/serve/solo_prefill.hpp"
#include "strix/session/slot_rows.hpp"
#include "strix/session/prompt_leaf.hpp"
#include "strix/session/embed_rows.hpp"
#include "strix/serve/spec_lagged_commit.hpp"
#include "strix/serve/step_planner.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/selector/chain_arm.hpp"
#include "strix/token_sampling.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <chrono>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Shared multi-request decoder: several requests decode in ONE forward per step.
//
// One weight read serves every row of a step, so at decode the shared bytes (weights) are paid once and each extra
// row only pays its own K/V and compute. The decoder is the backend-neutral contract that turns that into aggregate
// throughput: requests join and leave at step boundaries, prompts are read in slices between decode rounds
// (StepPlanner: decode first, short-first with aging, prompt debt), and every step's rows are priced by plan_rows:
// each running request holds its certain row (the pending token) and draft rows are bought only while their chance of
// yielding a token per measured millisecond beats the step's rate. Step cost comes from a least-squares fit of the
// observed steps (fixed + row * rows + lane * lanes), seeded by the engine's prior.
//
// A row's chance is the lane's kept histogram: per draft row index, the rows the target verified on this request and
// the ones it kept (row 0 also from offers the plan did not buy: the target's next token tells whether it was right),
// with the drafter's claim as the prior mean (accept_weight rows). While no request waits, the cohort drains and ends
// with its slowest lane, so plan_rows paces the lanes (RowLimits::drain): a lane that ends first anyway buys no drafts.
//
// Greedy requests verify shared context drafts (merged with the backend's device drafts when it has a drafter)
// against the target's greedy choice; a per-lane selection transaction (JSON, thinking budget) may cut the window.
// Sampled requests can verify drafts when the backend exposes scored rows or a native verifier
// (CohortConfig::sampled_drafts). Coupled acceptance preserves solo IDs under the backend's batch invariance contract.
//
// Lone-lane speculation (CohortConfig::lane_speculation, off by default): while at most max_live requests are live,
// each greedy decoding lane runs the command line's speculator step instead of the round (spec::BlockSpeculator over a
// spec::BlockDrafter with the shared Arbiter, strix/serve/lane_speculation.hpp); when more requests are live the lane
// takes the round again. A hand-over happens only between two speculator steps (each is one verify + commit).
//
// Pure host code: no device types. Engines bind CohortBackend; the arithmetic lives here.
namespace strix::spec {
class BlockDrafter;
class ChainDrafter;
struct BlockConfig;
}  // namespace strix::spec

namespace strix::session {
struct RankState;
}  // namespace strix::session

namespace strix::serve {

class DecodeOverlap;
struct CohortHostStep;

// Output consumers select the score, sampler or pick epilogue for a lane.
enum class CohortOutput : std::uint8_t { greedy, scores, sampled };

// One request's rows in a forward: `rows` consecutive rows of one lane (its pending token, then its drafts).
// reads_scores: whether anything may read the lane's final scores (read_final_logits, sample_final). Default true =
// every group is read, the contract before the flag existed. Only a caller that proves the lane has no score consumer
// (CohortDecoder: a greedy lane with no sampler and no logit-reading selection) passes false; a backend may then serve
// the forward with a pick form that writes no scores. A read of a group passed as false must still return the row's
// exact final logits (a backend recovers them); the flag is a cost hint, never a correctness input.
struct CohortGroup {
    std::uint32_t lane = 0;
    std::uint32_t rows = 1;
    bool reads_scores = true;
    std::uint64_t generation = 0;  // zero for legacy callers
    std::uint64_t position = 0;    // committed position before the pending input
    std::uint32_t offset = 0;      // first row in the flat token/output spans
    CohortOutput output = CohortOutput::scores;
    std::uint32_t live_lanes = 0;  // optional scheduler width for a standalone verify; 0 = unavailable
    // A kept prompt window (CohortConfig::mixed_windows). A backend with a mixed pass runs every verify that carries
    // one through that pass, alone or beside decode rows, so the prompt's rows take one arithmetic route whatever
    // the traffic around them (served, alone, one-row tail and KV replay alike).
    bool prompt_window = false;
};

// One member of a grouped prompt pass: `tokens` appended to `lane` as prefill(lane, tokens, first) would.
struct CohortPrompt {
    std::uint32_t lane = 0;
    std::span<const std::uint32_t> tokens = {};
    bool first = true;
    std::uint64_t positions = 0;  // prompt plus generation budget
    bool final = true;          // this piece contains the final prompt row
    std::uint64_t prompt_rows = 0;  // full prompt length for phase-program operand selection
    bool reads_scores = false;  // retain this prompt score over the decode program
    // The request's cancel signal (the lane's CohortRequest::cancelled, alive for the pass; null or empty = none). A
    // backend may poll it inside the pass (e.g. a grouped prefix restore: no write before its issue, that lane alone
    // rolled back after); a member it abandons is ended as cancelled by the decoder after the pass, the other members
    // are unaffected.
    const std::function<bool()>* cancelled = nullptr;
};

enum class ForwardRowRole : std::uint8_t { decode = 1U, verify = 2U, prompt = 4U };

// Flat binding order for a mixed resident pass. Score rows are the trailing
// rows of this member (all verify rows, or the final row of a complete prompt).
struct CohortForwardMember {
    std::uint32_t lane;
    std::span<const std::uint32_t> tokens;
    std::uint32_t scores;
    bool first;
    ForwardRowRole role = ForwardRowRole::decode;
    bool reads_scores = false;
    bool prompt_window = false;  // A held-back prompt on the verify route.
    std::uint32_t live_lanes = 0;
    std::uint64_t prompt_rows = 0;
    std::uint64_t positions = 0;
};

struct CohortPrefillScope {
    std::uint64_t prompt_rows = 0;
    std::uint64_t positions = 0;
    bool final = true;  // this piece contains the prompt's final row
    std::uint32_t live_lanes = 1;  // valid for a live decode weight selection
    // Extents of a scheduled decode batch. A lone scheduled row leaves them zero.
    std::uint64_t min_decode_positions = 0;
    std::uint64_t max_decode_positions = 0;
    // The lane's whole prompt, set by the decoder on its own prompt calls (empty on phase programs, prompt replays and
    // replica calls); valid during the call. A backend whose prefill plans on the whole prompt (its unit sequence, tile
    // or cache key) can start on the first piece and advance as the pieces arrive (bounded slices beside decoders).
    std::span<const std::uint32_t> prompt{};
    // The decoder reads the lane's state at this piece's end (a burst prefix checkpoint, CohortConfig::burst_prefix_rows):
    // the backend must hold the slot's state there when the call returns (a stepped task cannot stop open).
    bool checkpoint = false;
    // A later piece of this prompt is such a checkpoint (the boundary lies beyond this piece's end). A backend that
    // would open one whole-prompt task on this piece keeps the unbounded schedule's calls up to the checkpoint instead.
    bool checkpoint_ahead = false;
    // The request's cancel signal (the lane's CohortRequest::cancelled, alive for the call; null or empty = none). A
    // backend may poll it inside prefill_request (e.g. a TP2 window-ring prefill); if the request is cancelled during
    // the pass, the decoder ends the lane as cancelled without publishing a first token.
    const std::function<bool()>* cancelled = nullptr;
};

[[nodiscard]] bool unified_token_budget_enabled(bool enabled_by_default = true);

// Prompt rows a backend's decode forward carries beside its verify rows (CohortBackend::forward_prompt_rows): the
// engine's data, never learned. rows: prompt rows of one forward, all lanes (0 = prompts run only in passes of their
// own: prefill / prefill_group / slices). lane_rows: of one lane per forward (0 = rows). first_rows: of the first piece
// of a prompt (0 = lane_rows). prompt_rows: the longest prompt (rows still to append when the lane is first served)
// that rides in decode forwards; a longer prompt keeps the prompt passes for all its rows.
struct ForwardPromptRows {
    std::uint32_t rows = 0;
    std::uint32_t lane_rows = 0;
    std::uint32_t first_rows = 0;
    std::uint64_t prompt_rows = 0;
    // Nonzero opts into chunked scheduling, including partially read and prompt-only batches.
    // This is the total physical width of a mixed pass. It can exceed the decode-only width.
    std::uint32_t co_forward_rows = 0;
    std::uint32_t members = 0;  // combined prompt and decode lanes (0 = all admitted lanes)
    bool decode_windows = true; // false admits only the pending row per decoding lane
    std::uint32_t unified_verify_rows = 0;  // packed scores, including the terminal row of each completed prompt
    std::uint32_t unified_window_rows = 0;  // staged rows per decode lane in the mixed pass (0 = backend window limit)
    bool decode_first = false;              // resident packet puts verify before prompt chunks
    bool phase_programs = false;            // schedule whole pieces, with separate prefill and verify programs
    // Phase programs: the weight image (head included) each phase reads, true = the low-bit compact copy. The
    // prefill program serves every prompt piece on prefill_compact and the verify program every decode row on
    // decode_compact, as the solo programs do; the two may differ (a low-bit decode head beside a BF16 prompt head).
    bool prefill_compact = false;
    bool decode_compact = false;
    [[nodiscard]] constexpr bool enabled() const noexcept { return rows != 0U && prompt_rows != 0U; }
    [[nodiscard]] constexpr std::uint32_t piece(bool first) const noexcept {
        const std::uint32_t lane = lane_rows != 0U && lane_rows < rows ? lane_rows : rows;
        return first && first_rows != 0U && first_rows < lane ? first_rows : lane;
    }
    // Both programs spend the same step budget, even when submitted separately.
    void validate_combined_rows(std::span<const CohortPrompt> prompts, std::size_t decode_rows) const {
        if (co_forward_rows == 0U) return;  // no chunked step budget
        if (decode_rows > co_forward_rows)
            throw std::invalid_argument("cohort: co-forward exceeds its combined row limit");
        std::size_t room = co_forward_rows - decode_rows;
        for (const auto& prompt : prompts) {
            if (prompt.tokens.size() > room)
                throw std::invalid_argument("cohort: co-forward exceeds its combined row limit");
            room -= prompt.tokens.size();
        }
    }
};

// Phase-program co-forward for any backend (CohortBackend::phase_program). The backend names nothing but the bounds
// of its OWN two programs; one scheduler step then runs each prompt piece on its prefill program (prefill_request,
// one call per piece, cut where the solo schedule cuts: CohortDecoder::piece_rows) and the decode rows on its verify
// program (verify). There is no fused pass, so every pass keeps its solo bits; only the step boundary moves, and
// decoding lanes keep emitting while a later arrival prefills. piece_rows: the widest prompt piece one prefill call
// takes (0 = the solo call width); first_rows: the widest first piece (0 = piece_rows); prompt_rows: the longest
// prompt admitted (0 = any). prefill_compact / decode_compact: the weight image each phase reads (ForwardPromptRows).
struct PhaseProgram {
    bool enabled = false;
    std::uint32_t piece_rows = 0;
    std::uint32_t first_rows = 0;
    std::uint64_t prompt_rows = 0;
    bool prefill_compact = false;
    bool decode_compact = false;
};

// The step limits of a phase program beside a decode forward of `decode_rows` rows (none when disabled).
[[nodiscard]] constexpr ForwardPromptRows phase_program_rows(const PhaseProgram& program,
                                                             std::uint32_t decode_rows) noexcept {
    if (!program.enabled) return {};
    constexpr std::uint32_t kSoloCall = 1U << 30;  // the piece is the solo schedule's call (piece_rows(fixed))
    const std::uint32_t piece = program.piece_rows != 0U ? program.piece_rows : kSoloCall;
    ForwardPromptRows rows{};
    rows.rows = piece;
    rows.lane_rows = piece;
    rows.first_rows = program.first_rows;
    rows.prompt_rows = program.prompt_rows != 0U ? program.prompt_rows : ~std::uint64_t{0};
    rows.co_forward_rows = piece + (decode_rows < kSoloCall ? decode_rows : kSoloCall);
    rows.phase_programs = true;
    rows.prefill_compact = program.prefill_compact;
    rows.decode_compact = program.decode_compact;
    return rows;
}

// A prompt's first id (and, when the member reads scores, its final logits) kept across the decode program of the
// same phase-program step: the verify pass may reuse the scratch the prefill left them in.
struct CohortPhaseReply {
    std::uint32_t lane = 0;
    std::uint32_t pick = 0;
    std::vector<float> logits;
};

// One lane of a round proposal (CohortBackend::propose_round): the lane and the most draft rows its window may carry.
struct CohortProposal {
    std::uint32_t lane = 0;
    std::uint32_t room = 0;
    std::uint64_t generation = 0;
    std::uint64_t position = 0;
    std::uint32_t pending = 0;
    CohortOutput output = CohortOutput::greedy;
    const TokenSampler* sampler = nullptr;  // Local request policy, borrowed for the proposal call.
};

// One sampled lane of a decode round (CohortBackend::sample_round). token is the answer: the id
// sample_final(lane, *sampler, position) would return.
struct CohortSample {
    std::uint32_t lane = 0;
    TokenSampler* sampler = nullptr;
    std::uint64_t position = 0;
    std::uint32_t token = 0;
    std::uint64_t generation = 0;
};

// Selection of the scored rows of one staged verify window. The adapter maps
// its lane to the matching rows of the resident score buffer before sampling.
struct CohortSampleWindow {
    std::uint32_t lane = 0;
    TokenSampler* sampler = nullptr;
    std::uint64_t position = 0;
    std::span<const std::uint32_t> drafts;
    std::span<const std::uint32_t> stop;
    spec::SampledWindowResult result;
};

// Engine side of the contract. Lanes are independent sessions held by the backend.
// The greedy id and final logits of each row depend only on that lane's committed state and the row's inputs.
// The greedy acceptance of one verify window (rows = the pending row then its drafts, top = the target's pick per row):
// the pending row is always kept, and each draft row equal to the target's pick before it, while that pick is not a
// stop id. The decoder's rule for greedy lanes; a replica rank that must know the kept rows of a window without a
// message calls the same rule (with no stop ids it keeps at least as many rows as the decoder).
[[nodiscard]] inline std::uint32_t greedy_window_keep(std::span<const std::uint32_t> rows, std::span<const std::uint32_t> top,
                                                      std::span<const std::uint32_t> stop = {}) {
    std::uint32_t a = 1;
    while (a < rows.size() && a <= top.size() && rows[a] == top[a - 1U]) {
        bool stopped = false;
        for (const auto s : stop) stopped = stopped || s == top[a - 1U];
        if (stopped) break;
        ++a;
    }
    return a;
}

// The rows of a greedy window kept by a rank that cannot see the request's stop ids: `keep` (greedy_window_keep) cut
// at the first non-finite flag. A flagged row aborts the request only if plain greedy processes it, which a stop id
// before it prevents, so the rows before the first flag are the part a rank may commit eagerly; a decoder keep inside
// them is clean, and one that reaches the flagged row is the request abort. `flags` holds one word per window row.
[[nodiscard]] inline std::uint32_t finite_window_keep(std::uint32_t keep, std::span<const std::uint32_t> flags) {
    std::uint32_t n = 0;
    while (n < keep && n < flags.size() && flags[n] == 0U) ++n;
    return n;
}

// Model proposals selected by the lanes' arbiters. Each job has its own
// speculative state and outputs. A backend may execute the jobs together.
struct CohortChainDraft {
    std::uint32_t lane;
    spec::ChainDrafter& chain;
    std::span<const std::uint32_t> prefix;
    std::uint32_t depth;
    std::vector<std::uint32_t>& ids;
    double& wall_ms;
    const spec::BlockDrafter& clock;
};

class ConversationLaneCache;

// An immutable checkpoint from one running backend. Lanes that restore it
// hold their own references to its shared KV pages.
struct CohortPrefixImage {
    virtual ~CohortPrefixImage() = default;
};

struct CohortRoundCosts;

class CohortBackend {
public:
    virtual ~CohortBackend() = default;
    [[nodiscard]] virtual exec::RouteCounters startup_route_counters() const noexcept { return {}; }
    // Bind host lookahead only around this forward. The callback has no device,
    // transport or user-visible side effects. Default backends run as before.
    [[nodiscard]] virtual bool supports_decode_overlap() const { return false; }
    virtual void with_decode_overlap(DecodeOverlap&, const std::function<void()>& forward) { forward(); }
    [[nodiscard]] virtual std::uint32_t lanes() const = 0;             // sessions the backend holds
    [[nodiscard]] virtual std::uint32_t rows_per_forward() const = 0;  // physical rows of one forward, all groups
    // A backend may split an atomic logical round into several physical passes.
    [[nodiscard]] virtual std::uint32_t rows_per_round() const { return rows_per_forward(); }
    // Positive only when verify() can run a rectangle of consecutive rows
    // per lane in one physical pass and commit its window prefixes independently.
    [[nodiscard]] virtual std::uint32_t max_batch_verify_rows() const { return 0U; }
    // Logical verify budget. A split implementation stages each lane's complete
    // window in one pass and commits all kept prefixes in one transaction.
    [[nodiscard]] virtual std::uint32_t max_round_verify_rows() const {
        return std::min(rows_per_forward(), max_batch_verify_rows());
    }
    // Optional live cap for a target-only mixed round, within its admitted grant.
    [[nodiscard]] virtual WideVerifyPlan wide_verify_plan() const { return {}; }
    virtual void finish_wide_verify_calibration() {}
    [[nodiscard]] virtual std::uint32_t limit_verify_rows(std::uint32_t, std::uint32_t offered) const { return offered; }
    [[nodiscard]] virtual std::uint32_t max_positions() const = 0;     // positions one lane can hold
    // Starts or continues the lane's prompt: appends `tokens` to the lane's committed state (no logits needed).
    // first = true resets the lane before the rows.
    virtual void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) = 0;
    // For profile policies based on the whole prompt even when serving yields between slices.
    virtual void prefill_scoped(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                                std::uint64_t /*prompt_tokens*/) {
        prefill(lane, tokens, first);
    }
    virtual void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                                 const CohortPrefillScope& scope) {
        prefill_scoped(lane, tokens, first, scope.prompt_rows);
    }
    // One forward over `groups` (tokens in group order). top[i] = greedy id after row i. The rows stay a pending
    // window until commit(). A greedy-only backend may already commit the
    // guaranteed row inside verify() when every group has exactly one row.
    virtual void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                        std::span<std::uint32_t> top) = 0;
    [[nodiscard]] virtual bool prefers_device_greedy_prefix() const { return false; }
    // Greedy mixed verify with a kept-row count per group, including the
    // anchor. The picks, stop semantics and commit contract match verify().
    // False declines before staging; the caller then runs ordinary verify.
    virtual bool verify_greedy_prefixes(std::span<const CohortGroup>, std::span<const std::uint32_t>,
                                        std::span<std::uint32_t>, std::span<const std::span<const std::uint32_t>>,
                                        std::span<std::uint32_t>) { return false; }
    // Optional data for the most recent verify. Zero passes means the binding did not supply counters.
    [[nodiscard]] virtual CohortVerifyWork verify_work() const { return {}; }
    // Completed target round, including any independently verified lanes.
    virtual void trace_decode_round(std::uint64_t, const CohortVerifyWork&, std::size_t, unsigned) const {}
    [[nodiscard]] virtual bool supports_final_logits() const { return false; }
    // A nonzero plan certifies complete, synchronous pre-policy FP32 scores
    // and a restorable prompt image including every continuation and draft
    // plane. The cache belongs to one backend instance. Change generation
    // before replacing assets, topology, layout, arithmetic or replay state.
    struct PromptLeafPlan {
        std::uint64_t generation = 0;
        std::uint32_t vocabulary = 0;
        const char* topology = "single";
    };
    [[nodiscard]] virtual PromptLeafPlan prompt_leaf_plan() const { return {}; }
    // Between verify and commit, reads the final row of a sampled lane from the pending window.
    // The returned span is valid until the next backend call.
    virtual std::span<const float> read_final_logits(std::uint32_t lane);
    // Device sampling: the sampled id of a lane is decided on the device (e.g. after an on-device vocabulary
    // exchange), not by the host sampler over read_final_logits. When true, wherever the decoder would call
    // sampler.decide(read_final_logits(lane), position, nullptr) it calls sample_final(lane, sampler, position)
    // instead (same points, same order). sample_final returns the id decide() would return for that row, drawing
    // sampler.uniforms(position, false).plain, and records the decision with sampler.count(decision) exactly once, as
    // decide() does, so the sampler's stats and receipt stay the host path's. Default false: never called.
    [[nodiscard]] virtual bool samples_on_device() const { return false; }
    [[nodiscard]] virtual bool samples_policy_on_device(const TokenSamplingPolicy&) const { return samples_on_device(); }
    virtual std::uint32_t sample_final(std::uint32_t lane, TokenSampler& sampler, std::uint64_t position);
    // Keeps accept[g] (1..rows) leading rows of group g of the last verify, discards the rest.
    virtual void commit(std::span<const std::uint32_t> accept) = 0;
    // Opt in to zero keeps for cancelled groups. Staged rows must be rolled back;
    // an eager guaranteed row may be retired by release without publishing it.
    [[nodiscard]] virtual bool aborts_verify_lanes() const { return false; }
    virtual void commit_or_abort(std::span<const std::uint32_t> keep) { commit(keep); }
    // A staged backend can require the next input as well as the kept row count.
    // terminal[g] is the last selected token when keep[g] is positive.
    [[nodiscard]] virtual bool selected_commit_pending() const { return false; }
    virtual void commit_selected(std::span<const std::uint32_t> keep, std::span<const std::uint32_t>) {
        commit_or_abort(keep);
    }
    // Drains an outstanding transaction after a failed decision or submission.
    virtual void discard_verify() {}
    // Prompt windows (CohortConfig::mixed_windows): starts a fresh sequence on `lane` with nothing committed, as
    // prefill(lane, tokens, true) would before its rows, so the prompt's rows can follow as kept verify windows
    // (verify + commit with every row kept). False declines (the default): the prompt keeps its prefill route.
    [[nodiscard]] virtual bool begin_prompt_window(std::uint32_t) { return false; }
    // True when a lane's prompt can be served as kept verify windows at all (the windows run on the verify body).
    [[nodiscard]] virtual bool supports_prompt_windows() const { return false; }
    virtual void release(std::uint32_t lane) = 0;  // the lane is free
    // Replay the original prompt pieces and committed greedy IDs to restore the
    // target state exactly. The replay may use the lane's advertised verify window.
    [[nodiscard]] virtual bool supports_kv_recompute() const { return false; }


    // Optional hooks. Each default keeps the behaviour of a backend that does not bind it.

    // Select a resident weight route before the first prompt row or prefix restore.
    // positions includes the prompt and the maximum output allowed by the request.
    // A non-null result names the effective route in the request's completion receipt.
    virtual const char* request_weight_route(std::uint32_t /*lane*/, std::uint64_t /*positions*/) { return nullptr; }
    virtual const char* request_weight_route_scoped(std::uint32_t lane, const CohortPrefillScope& scope) {
        return request_weight_route(lane, scope.positions);
    }
    // The prompt uses a separate image. Select the decode image at the decode
    // boundary, using the request extent for one live lane and a common image
    // for several live lanes. The callback returns a stable receipt label.
    [[nodiscard]] virtual bool live_decode_weight_routes() const { return false; }
    // Opt into reselecting as the active width or the decode batch's extents change.
    [[nodiscard]] virtual bool live_decode_weight_widths() const { return false; }
    // Ordinary prompt pieces have one KV identity across requests and decode
    // weight routes, including when replayed after a slot is reassigned.
    [[nodiscard]] virtual bool supports_decode_independent_prompt_kv() const { return false; }

    // Device drafter (MTP head, EAGLE, ...): the proposal the backend's last forward made for the lane's next window,
    // at most `room` draft rows after the pending token; probability[r] = the drafter's chance of row r given the rows
    // before it (empty or short = the decoder's prior). Asked for greedy lanes before each decode round. The decoder
    // merges it with its context drafter (MtpContextDraft::begin_cycle: a long exact copy span may replace it) and
    // plan_rows buys the rows; the outcome reaches the backend through verify / commit as for any draft.
    [[nodiscard]] virtual bool device_drafts() const { return false; }
    virtual void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                         std::vector<double>& probability);
    virtual void propose(const CohortProposal& lane, std::vector<std::uint32_t>& tokens,
                         std::vector<double>& probability) {
        propose(lane.lane, lane.room, tokens, probability);
    }
    // Round proposal: a drafter that serves N lanes in one pass (one draft forward per round instead of one per lane).
    // Optionally narrow the requested rooms to prefixes of a prior resident
    // proposal, using submission metadata alone. A successful offer is
    // consumed by the corresponding resident verify hook.
    virtual bool reserve_resident_round(std::span<CohortProposal>, std::size_t /*stop_ids*/) { return false; }
    // STRIX_SERVE_ROUND_CHAIN (strix/serve/round_chain.hpp): a managed fixed-depth round of these verify windows (lane
    // slot, K + 1 rows) is settled and chains with device-resident proposals, so the cohort may grant it resident
    // inputs although its depth is managed. Default: false (the round keeps host-fed proposals).
    [[nodiscard]] virtual bool chains_resident_round(std::span<const session::SlotRows> /*windows*/) const { return false; }
    virtual void verify_resident_greedy(std::span<const CohortGroup>, std::span<const std::uint32_t>,
        std::span<std::uint32_t>, std::span<const std::span<const std::uint32_t>>, std::span<std::uint32_t>,
        std::span<std::uint32_t>) {
        throw std::logic_error("cohort backend does not stage resident proposals");
    }
    // Split resident greedy round (STRIX_SPEC_LAGGED_COMMIT). submit_resident_greedy enqueues the round and returns
    // its reply slot; collect_resident_greedy waits for that reply and leaves picks, keeps and usable rows in the
    // spans given to submit. The defaults are the synchronous round: submit runs verify_resident_greedy whole (the
    // reply is read inside it) and collect has nothing left to read, so the ids are those of the unsplit call.
    // lags_resident_greedy() is true only for a backend that can enqueue round N+1 from device-resident inputs
    // while round N is uncommitted; a backend that keeps false is always collected before its next submission.
    // waited: the host blocked on the round's reply fence when it was collected (spec_fence_waits_per_round).
    struct ResidentTicket {
        unsigned slot = 0U;
        bool collected = false;
        bool waited = true;
    };
    virtual ResidentTicket submit_resident_greedy(std::span<const CohortGroup> groups,
        std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top,
        std::span<const std::span<const std::uint32_t>> stops, std::span<std::uint32_t> keep,
        std::span<std::uint32_t> usable) {
        resident_reply_waits().begin();
        verify_resident_greedy(groups, tokens, top, stops, keep, usable);
        return {0U, true, resident_reply_waits().blocked()};
    }
    virtual void collect_resident_greedy(ResidentTicket& ticket) { ticket.collected = true; }
    [[nodiscard]] virtual bool lags_resident_greedy() const { return false; }
    // True when the backend's attention plan or graph key reads the host context band of the round (the lagged
    // commit gate then keeps a lag window inside one band, LagRoundView::plan_by_band).
    [[nodiscard]] virtual bool plans_by_context_band() const { return false; }
    // A lagging backend (lags_resident_greedy) enqueues a round whose groups carry the host's last committed view: it
    // reads each lane's position and anchor token from its device-advanced state instead. After collect, two words per
    // group (position, anchor token) name what the device used; the cohort checks them against its committed lane at
    // commit time. Empty = not reported.
    [[nodiscard]] virtual std::span<const std::uint32_t> resident_round_anchors(const ResidentTicket&) const { return {}; }
    // Device-resolved lag start (STRIX_SPEC_LAGGED_COMMIT, EXACT). Backend contract, all-or-nothing:
    // - resolves_lag_start() true: round N+1 may be submitted while round N is unread, with any device keep in N
    //   (partial keeps included). Each lane's N+1 window starts at committed + keep_N, read on the device from N's
    //   accepted count; its anchor is N's pick at keep_N - 1 and its draft rows come from the device draft ring at that
    //   frontier. The host passes kLagPlaceholderId in every row (its view is stale) and the rows fixed by the plan;
    //   the device rolls N's rejected rows back by accepted length and runs no second verify pass for N+1. A host cut
    //   below keep_N (stop, max tokens, an ended lane) cancels the lane's N+1 window (commit keep 0).
    // - resident_round_inputs(ticket), after collect: the resolved input ids of the round (one per row, in the order
    //   of the submitted tokens), none a placeholder; empty = not reported.
    // The defaults (false / empty) keep the synchronous contract: a partial keep in N reads N before N+1 is staged.
    [[nodiscard]] virtual bool resolves_lag_start() const { return false; }
    [[nodiscard]] virtual std::span<const std::uint32_t> resident_round_inputs(const ResidentTicket&) const {
        return {};
    }
    [[nodiscard]] virtual bool supports_resident_sampled() const { return false; }
    // A scored resident round writes its actual proposal IDs back in place.
    // Only the leading usable rows of each physical group may be sampled or committed.
    // sample_windows accepts that prefix and sample_row handles its fallback.
    virtual void verify_resident_sampled(std::span<const CohortGroup>, std::span<std::uint32_t>,
        std::span<std::uint32_t>, std::span<const std::span<const std::uint32_t>>, std::span<std::uint32_t>) {
        throw std::logic_error("cohort backend does not stage sampled resident proposals");
    }

    // A binding may select a regime at the decode boundary and further cap the offered draft depth.
    [[nodiscard]] virtual std::uint32_t bind_decode_round(std::span<const std::uint32_t>, std::uint32_t offered,
                                                         std::uint32_t /*spare*/) {
        return offered;
    }

    // A qualified width may replace the ordinary per-live-lane cap before
    // request, workspace and row-price limits are applied.
    [[nodiscard]] virtual std::uint32_t draft_cap_by_width(std::span<const std::uint32_t>,
                                                          std::uint32_t incumbent) const {
        return incumbent;
    }

    // Live-plan geometry is separate from the backend's standing capacity.
    [[nodiscard]] virtual std::uint32_t decode_round_rows(std::span<const std::uint32_t>,
                                                          std::uint32_t offered) const { return offered; }
    [[nodiscard]] virtual std::uint32_t decode_rows_per_forward(std::span<const std::uint32_t>) const {
        return rows_per_forward();
    }
    // The bound depth already chose the paid verify shape for this round.
    [[nodiscard]] virtual bool uses_bound_decode_depth() const { return false; }

    // When device_drafts() is true and the round asks at least one lane, the decoder calls propose_round ONCE per
    // decode round, before that round's propose calls, with every lane it will ask (greedy lanes with room > 0, in
    // the order of the propose calls, each with the room propose will receive). propose(lane, room) then hands out
    // what the round left for the lane. The ids are the same as without the round: propose's answer must not depend
    // on whether propose_round ran. Default: no-op (each propose drafts on its own).
    virtual void propose_round(std::span<const CohortProposal> /*lanes*/) {}
    // True when propose_round does work (a backend keeping the default no-op returns false): a replica sends the
    // round to its peer only when the peer has a round to run.
    [[nodiscard]] virtual bool proposes_in_round() const { return false; }
    // True when propose_round requires all active lanes contiguous (e.g. a dense multi-slot drafter)
    // even when some lanes already have a lookup copy-first draft. Non-copy lanes still receive their
    // device draft while copy_first lanes keep their copy draft without calling propose().
    [[nodiscard]] virtual bool propose_round_requires_all_active() const { return false; }
    // A managed drafter binds each slot before the request can prefill. The
    // target remains usable when a draft KV slot or its committed taps are absent.
    virtual void admit_round_draft_lane(std::uint32_t) {}
    [[nodiscard]] virtual bool round_draft_ready(std::uint32_t, std::uint64_t) const { return true; }
    // Whether the greedy drafter at this frontier can use the wide verifier's proposal layout.
    [[nodiscard]] virtual bool wide_draft_eligible(std::uint64_t) const { return true; }
    // A backend can skip the whole round hook when every proposal is already
    // resolved and the hook would do no work or change either rank's state.
    [[nodiscard]] virtual bool proposal_round_is_local(std::span<const CohortProposal>) const { return false; }
    // True when propose(lane, room) runs no engine work now (its drafts are already resident, or it declines): a pure
    // query, which a replica answers on rank 0 alone. Both ranks must hold the same drafter state when it is true.
    [[nodiscard]] virtual bool proposal_is_local(std::uint32_t /*lane*/, std::uint32_t /*room*/) const { return false; }
    // A round sampler gets one call for the lanes admitted by samples_policy_on_device(), in group order after
    // verify. Each token, draw and count must match sample_final(lane, *sampler, position). The default sample_round
    // calls sample_final per entry in order.
    [[nodiscard]] virtual bool samples_in_round() const { return false; }
    virtual void sample_round(std::span<CohortSample> lanes);
    // Sample one or more complete windows from the current verify's scores.
    // Multiple submissions may share the same score image. A zero keep leaves
    // that window to the reference decision path. The caller owns sampler
    // counters and the verify transaction.
    [[nodiscard]] virtual bool samples_windows_in_round() const { return false; }
    [[nodiscard]] virtual bool samples_rejection_windows() const { return false; }
    // Native verification may already have selected and counted the committed prefix of a sampled window.
    [[nodiscard]] virtual std::span<const std::uint32_t> decided_sample_rows(std::uint32_t) const { return {}; }
    virtual void sample_windows(std::span<CohortSampleWindow>) {}
    // Sampled-lane drafts (CohortConfig::sampled_drafts): true when any row of a sampled
    // lane's pending window can be decided, not only its last: read_row_logits(lane, row) returns the final logits of
    // row `row` (0-based in the lane's group of the last verify; valid until the next backend call), and with
    // samples_on_device sample_row(lane, row, sampler, position) returns the id sample_final would return for that row
    // (same draws and count). A lane's rows after the first are asked only in order and only while the draft row before
    // them was kept. Default false: never called.
    [[nodiscard]] virtual bool reads_window_rows() const { return false; }
    [[nodiscard]] virtual bool reads_mixed_window_rows() const { return reads_window_rows(); }
    // A device sampler may decide a whole window without exposing its logits. Host policies require
    // read_row_logits for every reachable row, with the same FP32 scores as a one-row verify.
    [[nodiscard]] virtual bool reads_host_window_rows() const { return false; }
    // Zero means the route retains every scored row in its ordinary round.
    // A nonzero limit permits sampled windows when the round fits one score image.
    [[nodiscard]] virtual std::uint32_t max_scored_verify_rows() const { return 0U; }
    // Decide all rows in a single native call when the last window's scores remain resident.
    // The caller publishes only the accepted prefix and counts only the rows it uses.
    virtual bool sample_window(std::uint32_t, TokenSampler&, std::uint64_t, std::span<std::uint32_t>) { return false; }
    virtual std::span<const float> read_row_logits(std::uint32_t lane, std::uint32_t row);
    virtual std::uint32_t sample_row(std::uint32_t lane, std::uint32_t row, TokenSampler& sampler,
                                     std::uint64_t position);
    // Opt in only for exact, isolated forks including recurrent and draft
    // state. False leaves the fresh destination ready for ordinary prefill.
    virtual bool supports_lane_fork() const { return false; }
    virtual bool fork_lane_from(std::uint32_t /*src*/, std::uint32_t /*dst*/, std::uint64_t /*rows*/) {
        return false;
    }

    // Retained prefixes (the backend's own prefix store). Before a lane's first prompt rows: restores the longest
    // retained prefix of `prompt` into the lane and returns its rows, at most prompt.size() - 1 (0 = none: the lane then
    // starts with prefill(first = true)). The lane's state after restore(n) equals prefill(prompt[0, n), first = true).
    // When prefill_emits_first() is true it may return prompt.size(): the whole prompt is restored, no prefill runs, and
    // prefill_top / read_final_logits then serve the prompt's last row as if prefill had just read it.
    [[nodiscard]] virtual std::uint64_t restore(std::uint32_t lane, std::span<const std::uint32_t> prompt);
    [[nodiscard]] virtual bool may_restore_prefix() const { return false; }
    // A finished request's committed tokens (its prompt, then its emitted ids but the last), before release(lane); the
    // backend may retain them for a later restore. Not called for refused or cancelled requests.
    virtual void capture(std::uint32_t lane, std::span<const std::uint32_t> committed);
    // Optional resident checkpoint. The payload holds the mutable state at
    // rows; any borrowed append-only planes must survive until lane reuse.
    [[nodiscard]] virtual std::uint64_t lane_checkpoint_bytes(std::uint32_t, std::uint64_t) { return 0U; }
    [[nodiscard]] virtual std::vector<std::uint8_t> capture_lane_checkpoint(std::uint32_t, std::uint64_t) { return {}; }
    virtual bool restore_lane_checkpoint(std::uint32_t, std::uint64_t, std::span<const std::uint8_t>) { return false; }
    // Cross-lane prefix ownership. A nonzero budget certifies one exact
    // prefill identity for ordinary text requests across this backend. The
    // snapshot owns the committed pages and mutable image up to rows. A
    // successful restore leaves no staged work and lets prefill resume at rows.
    [[nodiscard]] virtual unsigned paged_kv_block_rows() const { return 0U; }
    [[nodiscard]] virtual std::uint64_t paged_prefix_budget() const { return 0U; }
    [[nodiscard]] virtual bool lazy_resident_lanes() const { return false; }
    // Lazy resident lanes only (lazy_resident_lanes() true). grow_lanes: back, in one wave, the free lanes the
    // queue will use (best effort, returns the lanes grown; free_lanes in admission order). prepare_lane: make one
    // lane usable before its request is published; throws ResidentKvCapacityError / DeviceAllocationError for that
    // request only. settle_startup_lanes: return the lanes the startup calibration grew (no live lane).
    virtual std::uint32_t grow_lanes(std::span<const std::uint32_t>, std::uint32_t) { return 0U; }
    virtual void prepare_lane(std::uint32_t) {}
    // Lazy lanes: this lane already holds its memory (preparing it allocates nothing). False when unknown.
    [[nodiscard]] virtual bool lane_backed(std::uint32_t) const { return false; }
    // A lane whose device owner the backend retired (an indeterminate restore fence, a poisoned session): admission
    // never selects it again. With every lane retired and none live, waiting requests end with an error.
    [[nodiscard]] virtual bool lane_retired(std::uint32_t) const { return false; }
    // Deferred lazy growth (STRIX_SERVE_KV_LAZY_DEFER): admission takes backed free lanes first
    // (prefer_backed_lanes), and lane_pending names a lane the backfill worker is still preparing (the request waits
    // queued while anything runs instead of the owner thread waiting for the batch). False when off or unknown.
    [[nodiscard]] virtual bool prefer_backed_lanes() const { return false; }
    [[nodiscard]] virtual bool lane_pending(std::uint32_t) { return false; }
    virtual std::uint32_t settle_startup_lanes() { return 0U; }
    // Lazy lanes: finish and install any lane allocation still running beside the forwards (owner thread, between
    // forwards), so the next pass runs with one allocator. Called before a failed pass's requests are retried.
    // Returns the lanes installed. No-op without a background allocator.
    virtual std::uint32_t settle_background_lanes() { return 0U; }
    // Idle release (lazy lanes): return the backed free lanes whose idle hold expired at `now` (never a live lane;
    // returns the lanes released). next_idle_release: when the next held lane becomes due (none: nothing pending).
    virtual std::uint32_t release_idle_lanes(std::chrono::steady_clock::time_point) { return 0U; }
    // One receipt line of the backend's counters over the busy window that just closed (the decoder printed its
    // "serve run" line); the counters restart for the next window. Empty: nothing to report.
    [[nodiscard]] virtual std::string run_window_receipt() { return {}; }
    // Background backfill (lazy lanes): between forwards, install the lanes a finished backfill allocated and start
    // the next wave while `live` lanes keep most backed lanes busy (serve::lazy_backfill_wave). Residency only.
    virtual void backfill_lanes(std::uint32_t /*live*/) {}
    // Lazy lanes: one strix-lazy-memory/v1 receipt line (phase = ready, startup-calibrated, first-wave, idle-release).
    virtual void report_lane_memory(const char*) {}
    [[nodiscard]] virtual std::optional<std::chrono::steady_clock::time_point> next_idle_release() const {
        return std::nullopt;
    }
    [[nodiscard]] virtual std::uint64_t lane_prefix_bytes(std::uint32_t, std::uint64_t) { return 0U; }
    [[nodiscard]] virtual std::unique_ptr<const CohortPrefixImage> capture_lane_prefix(std::uint32_t, std::uint64_t) {
        return {};
    }
    virtual bool restore_lane_prefix(std::uint32_t, std::uint64_t, const CohortPrefixImage&) { return false; }
    // Grouped prompt service: N short prompts that are ready together share ONE pass (serve::plan_prefill_group).
    // capacity: the backend's limits for a group pass (members < 2 = no grouping, the default).
    // route_class: the backend's route class of a prompt of `rows` run alone (R1: a group carries one class).
    // prefill_group: one pass over the members; each member's state and bits equal prefill(lane, tokens, first).
    [[nodiscard]] virtual PrefillGroupCapacity prompt_group_capacity() const;
    [[nodiscard]] virtual std::uint32_t prompt_route_class(std::uint64_t rows) const;
    [[nodiscard]] virtual std::uint32_t prompt_route_class_scoped(std::uint64_t rows, std::uint64_t) const {
        return prompt_route_class(rows);
    }
    virtual void prefill_group(std::span<const CohortPrompt> members);
    // Length of the leading group that can use one physical packed prefill pass. A return below two
    // declines packing. Each piece must have the state and terminal scores of its scoped solo prefill.
    [[nodiscard]] virtual std::size_t packable_prompt_prefix(std::span<const CohortPrompt>) const { return 0U; }
    virtual void prefill_packed_prompts(std::span<const CohortPrompt> members);
    // Prompt rows inside the decode forward. forward_prompt_rows: the limits (default: none, prompts run in passes of
    // their own). verify_with_prompts runs both phases in one scheduler step and appends each member's tokens as
    // prefill(lane, tokens, first) would, plus verify(groups, tokens, top) (groups may be empty: a forward of prompt
    // rows only). A backend that declares limits guarantees each admitted piece leaves the
    // lane's committed state, and a whole-prompt lane's last-row scores, bitwise as its prefill does (EXACT holds).
    // The prompt rows are committed by the call (they are not part of the pending window: commit() covers the groups
    // only, and is not called when groups is empty). For prefill_emits_first, the first id of a member whose piece
    // ends its prompt comes from that piece's last row: prefill_top / read_final_logits / sample_final(lane) serve it
    // after the call, before commit (a phase-program step keeps it in phase_reply instead). Default: the phase
    // programs when phase_program() is enabled (run_phase_programs), else the prefills, then the verify.
    // Default: the limits of the backend's phase program (none unless phase_program() is enabled and several lanes
    // can decode beside a prompt).
    [[nodiscard]] virtual ForwardPromptRows forward_prompt_rows() const {
        return lanes() > 1U ? phase_program_rows(phase_program(), rows_per_forward()) : ForwardPromptRows{};
    }
    // The generic phase-program adapter (PhaseProgram): a backend enables it with the bounds of its prefill program;
    // its prefill_request and verify are then the two programs of a co-forward step (verify_with_prompts default).
    // Default: disabled.
    [[nodiscard]] virtual PhaseProgram phase_program() const { return {}; }
    // The reply a phase-program step kept for a prompt that ended in it (nullptr: none kept, read the backend).
    [[nodiscard]] const CohortPhaseReply* phase_reply(std::uint32_t lane) const noexcept {
        for (const auto& reply : phase_replies_)
            if (reply.lane == lane) return &reply;
        return nullptr;
    }
    // A backend may decline a prompt whose scoped numerical route cannot share the current forward.
    [[nodiscard]] virtual bool co_forward_prompt_eligible(const CohortPrefillScope&) const { return true; }
    // A phase-program backend may interleave its resident programs for this packet.
    [[nodiscard]] virtual bool admits_staged_programs(std::span<const CohortPrompt>,
                                                       std::span<const CohortGroup>, std::size_t) const {
        return false;
    }

    virtual void verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                                     std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top);
    // First token from the prefill. Default false: the last prompt token is the lane's first decode row. True: the
    // lane's WHOLE prompt is read by prefill / prefill_group (the last slice ends with the last prompt token), and the
    // first generated id is decided from that prefill's last row: prefill_top(lane) = its greedy id, and
    // read_final_logits(lane) reads its final logits (sampled or logit-reading lanes), both valid until the next
    // backend call. For an engine whose prefill row is not bit-equal to a decode row of the same position, this keeps
    // the first id the prefill's own. A one-token prompt is then admissible.
    [[nodiscard]] virtual bool prefill_emits_first() const { return false; }
    // Rows beyond one prompt slice that a prefill call takes in the same pass (the final slice of a prompt absorbs a
    // remainder of up to this many rows instead of running a short extra slice). 0 = slices are exact.
    [[nodiscard]] virtual std::uint32_t prompt_tail_rows() const { return 0U; }
    // Bounded prompt slices while other lanes decode (CohortConfig::prompt_slice_decoding). prompt_piece_rule: where
    // one of the backend's prefill chunks may be cut without changing any row's bits (default: nowhere, bounded slices
    // refused). prompt_call_chunk: rows of the FIRST chunk the backend runs for a prefill call of `rows` rows (default:
    // the call is one chunk). The decoder cuts only inside the chunks the unbounded schedule runs, so the bits of a
    // prompt do not depend on whether other lanes were decoding.
    [[nodiscard]] virtual PromptPieceRule prompt_piece_rule() const { return {}; }
    // Stepped prompts (strix/serve/stepped_prompt.hpp): the backend plans its prefill on the whole prompt
    // (CohortPrefillScope::prompt) and steps its own task as pieces arrive. A pair replica then sends the whole prompt
    // and the scope to the follower (ReplicatedCohort::prefill_request); other backends keep prefill_scoped.
    [[nodiscard]] virtual bool prompt_steps() const { return false; }
    [[nodiscard]] virtual std::uint64_t prompt_call_chunk(std::uint64_t rows) const { return rows; }
    [[nodiscard]] virtual std::uint32_t prefill_top(std::uint32_t lane);
    // The most rows (the pending token plus drafts) the lane's next verify group may carry; at least 1. Default:
    // unbounded (the decoder's own limits apply). For a device rule that holds a lane to fewer rows at some positions.
    [[nodiscard]] virtual std::uint32_t max_window(std::uint32_t lane) const;
    // Per-request engine data. At admission, before restore / prefill, the decoder calls bind_lane(lane, request id,
    // request.traits) once per request whose traits are non-empty (a request without traits makes no bind call, so a
    // follower rank that predates bind_lane serves it unchanged). traits is an engine-defined word list (route class, sampled flag, whole prompt
    // length, pool reservation, ...); it is the only per-request data a follower rank receives, so a backend whose
    // prefill depends on the request reads it from here. Default: no-op.
    virtual void bind_lane(std::uint32_t lane, std::uint64_t request_id, std::span<const std::uint32_t> traits);
    // Request-owned image rows, bound before restore/prefill and released with the lane. Text requests make no call.
    [[nodiscard]] virtual bool supports_embed_rows() const { return false; }
    virtual void bind_lane_embeds(std::uint32_t, std::shared_ptr<const session::EmbedTable>) {
        throw std::invalid_argument("cohort backend does not support embedding rows");
    }
    virtual void bind_cache_conversation(std::uint32_t, std::string_view, bool) {}
    // The lane's sampler (sampled requests only). At admission, after bind_lane and before restore / prefill, the
    // decoder hands the backend the TokenSampler it owns for the request; the object lives until release(lane). A
    // backend that samples inside its own forwards (the engine's device sampler on the prompt's final row and on each
    // verify window, as its single-request route does) draws and counts on THIS object, then answers sample_final /
    // sample_row with the ids it decided and does not count them again: the decision is recorded exactly once and the
    // sampler's stats and receipt stay the decoder's. Default: no-op (sampling stays sample_final / read logits).
    virtual void bind_sampler(std::uint32_t lane, const std::shared_ptr<TokenSampler>& sampler);
    // A host selector may own sampling itself. Retain the final prompt scores for its first
    // decision even when there is no separate sampler. Like bind_sampler, this is local to
    // the deciding rank, before restore / prefill, and ends at release.
    virtual void bind_score_selection(std::uint32_t /*lane*/) {}
    // The lane's output selection (requests with a selection that does not read logits). At admission, after
    // bind_sampler and before restore / prefill. Returning true: the backend selects inside its own forwards, as its
    // single-request route does (the prompt's final row through the engine's row selector, each verify window through
    // `selection`: reset, expect the window's drafts, select row by row on the device's logits, seal at commit and
    // publish once the rows are committed). The decoder then neither resets, selects nor seals that selection: the
    // first id is prefill_top, a window's kept rows are the first pass_selection(lane).rows ids of the group's top, and
    // a window that decided no row ends the request with pass_selection(lane).refusal. Default false: the decoder
    // selects (select_greedy_window over the rows' greedy ids). `stop` is the request's stop ids (CohortRequest::stop;
    // a backend copies what it keeps): a backend's window selection stops at the first selected stop id, as the engine's
    // single-request route does, so a selection never decides a row after its terminal id.
    virtual bool bind_selection(std::uint32_t lane, std::uint64_t request_id,
                                const std::shared_ptr<MtpSelectionTransaction>& selection,
                                std::span<const std::uint32_t> stop);
    // Between verify and commit, for a lane whose selection the backend runs (bind_selection true): the rows its
    // selection decided (a prefix of the group; rows after a corrected draft are not decided) and, when it stopped on
    // a policy refusal, the refusal's text.
    struct PassSelection {
        std::uint32_t rows = 0;
        std::string refusal;
    };
    [[nodiscard]] virtual PassSelection pass_selection(std::uint32_t lane);
    // An engine control message (sessions, drafter taps, imports): an engine-defined word list the engine's own owner
    // passes through CohortDecoder::control. Under ReplicatedCohort every rank receives the same message at the same
    // point between backend calls. Default: no-op.
    virtual void control(std::span<const std::uint32_t> words);
    // Lone-lane speculation (CohortConfig::lane_speculation). The lane's speculator verifies through verify / commit
    // (one group of the lane, reads_scores false) and needs no other backend call; these hooks only add the engine's
    // data, as SerialGenerationDecoder::chain_drafter / tune_speculation / seed_speculation do for the command line.
    // lane_chain_drafter: the engine's model drafter attached to the lane, continuing from `anchor` (the lane's pending
    // token, not committed) at `position` (the lane's committed positions); asked when the lane starts speculating and
    // again when it resumes after taking the round (the drafter restarts from that point). Owned by the backend, valid
    // until the lane is released or asked again. nullptr (default) = the copy (lookup) source only.
    [[nodiscard]] virtual spec::ChainDrafter* lane_chain_drafter(std::uint32_t /*lane*/, std::uint32_t /*anchor*/,
                                                                 std::uint64_t /*position*/) {
        return nullptr;
    }
    // Several model drafters for the lane under the shared per-regime selector (spec::ArmSelector), asked before
    // lane_chain_drafter at the same points and with the same arguments; two or more arms replace the single drafter
    // (the command line's SerialGenerationDecoder::chain_arms: the same arms, names, probe gates and tie declarations).
    // Each drafter continues from (anchor, position), owned by the backend, valid until the lane is released or asked
    // again; on a resume the backend returns the same arms in the same order (else the lane continues lookup-only).
    // Empty (default) = the single drafter of lane_chain_drafter.
    [[nodiscard]] virtual std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t /*lane*/, std::uint32_t /*anchor*/,
                                                                      std::uint64_t /*position*/) {
        return {};
    }
    // The lane's token stream at a speculation start or resume: every id up to and including the anchor, in order
    // (the prompt and what the lane committed since). Told before lane_chain_arms / lane_chain_drafter at the same
    // points, so a drafter that keeps a view of the lane's ids (a shortlist head's hot-rare table) follows the stream
    // on the lone-lane route as it does on the command line. Default: ignored.
    virtual void lane_observe_stream(std::uint32_t /*lane*/, std::span<const std::uint32_t> /*stream*/) {}
    // Execute all offered model jobs synchronously. The default runs each chain on its own.
    virtual void draft_chains(std::span<const CohortChainDraft> jobs);
    // The engine's speculator data (arbiter windows, hybrid, chain seeds, clock) and cost seeds (verify walls, chain
    // survival). Never change emitted ids. Default: none.
    virtual void tune_lane_speculation(spec::BlockConfig& /*config*/) const {}
    virtual void seed_lane_speculation(spec::BlockDrafter& /*drafter*/) const {}
    // Whether the model drafter's inputs for the lane are complete (e.g. the target rows it reads were kept while the
    // lane took the round). Asked before every lane_chain_drafter call; false = the lane speculates lookup-only for the
    // rest of its request. Default true.
    [[nodiscard]] virtual bool lane_speculation_ready(std::uint32_t /*lane*/) const { return true; }
    // A native slot can draft, verify and commit on its own ordered stream.
    // An empty result declines before submission. A nonempty reply is the
    // already-committed prefix for this request, including a stop draw.
    [[nodiscard]] virtual bool resident_draft_available(bool /*sampled*/) const { return false; }
    [[nodiscard]] virtual exec::ResidentDraftVerifyOutput resident_draft_step(std::uint32_t, std::uint32_t,
        std::uint64_t, std::uint32_t, std::span<const std::uint32_t>, TokenSampler*) { return {}; }
    // Device split of the last native step (STRIX_SERVE_SPEC_ROUND_RECEIPT); empty when it was not timed.
    [[nodiscard]] virtual std::optional<spec::RoundDeviceTimes> resident_round_device_times() const { return std::nullopt; }
    // The backend's own single-request cycle (draft, verify and commit on the lane's runtime): the same function the
    // engine's single-request command runs, so a lone served lane and that command share one decode loop and one
    // lever set. The decoder calls it on the native route (DecodeRoute::native: one live greedy lane, no selection)
    // in place of NativeLaneDecoder. `anchor` is the lane's pending id at committed `position` (the backend checks it
    // against its own pending row); `out` receives the committed ids (1..room; the last is the next anchor).
    // Unavailable (the default) keeps the shared native lane.
    struct NativeCycle {
        std::uint32_t rows = 0;      // target rows the cycle verified (1 = a plain step)
        std::uint32_t proposed = 0;  // drafted candidates it offered
        std::uint32_t accepted = 0;  // candidates it kept
        double draft_ms = 0.0, verify_ms = 0.0;
    };
    [[nodiscard]] virtual bool native_cycle_available(std::uint32_t /*lane*/) const { return false; }
    virtual NativeCycle native_cycle(std::uint32_t /*lane*/, std::uint32_t /*anchor*/, std::uint64_t /*position*/,
                                     std::uint32_t /*room*/, std::span<const std::uint32_t> /*stops*/,
                                     std::vector<std::uint32_t>& /*out*/) {
        throw std::logic_error("cohort backend: no native cycle");
    }
    // (Appended last.) Lane state for the shared KV home (CohortConfig::lane_home, serve/cohort_lane_store.hpp): the
    // named-session capture / restore / view of one lane. Only lane_state_supported() == true backends are asked.
    // capture_lane freezes the lane's committed rows [0, rows) and every recurrent / conv / draft piece the next row
    // reads, as an immutable owner that outlives the lane (a later restore into ANY lane of this backend). `purpose`
    // view = a borrowed read of the live lane (no copy required); resume / prompt = a frozen copy. The decoder calls
    // it only at a step boundary (no window in flight). Fixed-size positional backends can also capture an
    // aligned leading prefix of the committed rows.
    // restore_lane installs such a state into a FRESH lane (released or never used) as one transaction: true = the
    // lane now equals prefill(tokens[0, rows), first = true); false = declined, the lane is untouched; a throw leaves
    // the lane unusable until release(lane). decode_rows_reusable: whether rows that decode / verify windows committed
    // equal the rows a prefill of the same tokens writes (bitwise). A fixed-size positional backend may keep a
    // complete turn with non-reusable reply rows only if it certifies the leading prefill rows separately.
    enum class LaneStatePurpose : std::uint32_t { view = 0, resume = 1, prompt = 2 };
    [[nodiscard]] virtual bool lane_state_supported() const { return false; }
    [[nodiscard]] virtual session::RankState capture_lane(std::uint32_t lane, std::uint64_t rows,
                                                          LaneStatePurpose purpose);
    [[nodiscard]] virtual bool restore_lane(std::uint32_t lane, const session::RankState& state, std::uint64_t rows);
    [[nodiscard]] virtual bool decode_rows_reusable() const { return false; }
    // A read-only upper bound for fixed_prefill_row_bytes. Unknown provenance is a miss.
    [[nodiscard]] virtual std::uint64_t lane_prefill_rows(const session::RankState&) const { return 0U; }
    // A phase-sensitive decoder may reuse only a leading part of a turn as
    // prompt input. Bound both the token index and the captured lane image.
    [[nodiscard]] virtual std::uint64_t lane_reuse_limit(std::uint32_t) const { return UINT64_MAX; }
    // Rows a lane-state restore may end at so the lane's next prefill tiles like the cold one (ids equal the cold
    // run): the home cuts a restored prefix to a multiple of it. 1 = any row.
    // Snapshot writes use the arithmetic actually executed, which may depend on scheduling.
    [[nodiscard]] virtual std::string_view lane_prefill_variant(std::uint32_t) const { return {}; }
    [[nodiscard]] virtual std::uint64_t lane_restore_alignment() const { return 1U; }
    // Lane state files (the shared KV home's disk tier, CohortLaneStore::save_turn / load_turn): save_lane_state writes
    // THIS backend's share of a state capture_lane returned to `file` (serve/lane_state_file.hpp: the backend's layout
    // key and an integrity trailer); load_lane_state reads one back as a state restore_lane accepts. A pair backend
    // writes / reads each rank's share on its own rank (file + ".r<rank>"). false / throw = not offered.
    struct LaneStateFileDigest {
        std::string path;
        std::uint64_t bytes = 0;
        std::uint64_t fnv = 0;
    };
    [[nodiscard]] virtual bool lane_state_files() const { return false; }
    // True when save_lane_state / save_lane_state_digested / lane_state_local_files /
    // prune_lane_state_generations / discard_lane_state_generation are thread-safe to run from a single
    // background writer thread concurrently with decoder operations on other lanes (immutable host snapshot
    // serialization + local filesystem I/O only). Multi-rank backends that serialize control messages over
    // the owner-thread transport must return false.
    [[nodiscard]] virtual bool lane_state_files_async_safe() const { return false; }
    virtual void save_lane_state(const session::RankState& state, const std::string& file);
    [[nodiscard]] virtual session::RankState load_lane_state(const std::string& file);
    // Optional single-pass digest hooks: a backend that computes the whole-file byte count and FNV-64 during
    // write / read returns them here so CohortLaneStore avoids re-reading the file on save and double-reading
    // it on load. Default fallbacks preserve full compatibility with backends overriding save_lane_state / load_lane_state.
    [[nodiscard]] virtual std::optional<std::vector<LaneStateFileDigest>> save_lane_state_digested(
        const session::RankState& state, const std::string& file) {
        save_lane_state(state, file);
        return std::nullopt;
    }
    [[nodiscard]] virtual bool load_lane_state_verified(
        const std::string& /*file*/, std::span<const LaneStateFileDigest> /*expected*/,
        session::RankState& /*out*/) {
        return false;
    }
    // The files save_lane_state(state, file) has completed on this rank when it returns (a pair names its own rank's
    // share). The home digests them into the saved turn's manifest and checks them again before load_lane_state.
    [[nodiscard]] virtual std::vector<std::string> lane_state_local_files(const std::string& file) const { return {file}; }
    // After the home publishes a generation in `directory` (retaining `keep_generation` and removing older sibling
    // `gen-*` directories locally), notify a multi-rank backend so peer ranks remove their sibling `gen-*`
    // directories on their own disks. Best-effort; default is a no-op.
    virtual void prune_lane_state_generations(const std::string& /*directory*/, std::string_view /*keep_generation*/) {}
    // Best-effort peer cleanup for an abandoned save (`generation` non-empty: remove only `directory/gen-<generation>`
    // and `directory` if empty) or a removed corrupt root (`generation` empty: remove all `gen-*` directories inside
    // `directory` and `directory` if empty). Default is a no-op.
    virtual void discard_lane_state_generation(const std::string& /*directory*/, std::string_view /*generation*/) {}
    // Read-only score for a free physical lane. Report only rows restore() can safely reuse for these traits.
    // Zero opts out. The query must neither bind the lane nor trigger a backend operation.
    [[nodiscard]] virtual std::uint64_t resident_prefix_rows(std::uint32_t, std::span<const std::uint32_t>,
                                                            std::span<const std::uint32_t>) const noexcept { return 0; }
    // Whether the selected live route uses the incumbent decode image.
    // Called after the route has been applied, before arming decode lookahead.
    [[nodiscard]] virtual bool incumbent_decode_weight_route() const { return false; }

protected:
    // One phase-program step (PhaseProgram): every piece on prefill_request in prompt order, the first id of each
    // prompt that ends here kept (phase_reply), then verify(groups) when any lane decodes.
    void run_phase_programs(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                            std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top);

private:
    friend class CohortDecoder;
    std::vector<CohortPhaseReply> phase_replies_;
    // The loaded backend owns calibration for the life of the serving process.
    // Request/decoder turnover reuses it. Different loaded images price locally.
    std::shared_ptr<CohortRoundCosts> round_costs_;
};

struct CohortCacheStats {
    std::uint64_t entries = 0;
    std::uint64_t bytes = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t restored_rows = 0;
    std::uint64_t capture_failed = 0;
    std::uint64_t restore_declined = 0;
    std::uint64_t restore_failed = 0;
    std::uint64_t miss_no_match = 0;
    std::uint64_t miss_ineligible = 0;
    std::uint64_t miss_declined = 0;
    std::uint64_t miss_failed = 0;
};

struct CohortRequest;
struct CohortTurn;  // serve/cohort_lane_store.hpp
// The shared KV home of a cohort (named sessions, retained prefixes, progress checkpoints, complete-turn snapshots).
// Set in CohortConfig::lane_home, it owns the restore / capture policy.
// Called on the decoder's thread at step boundaries only. Implementation:
// serve/cohort_lane_store.hpp (CohortLaneStore, over session::KvStore + session::PrefixCache).
class CohortLaneHome {
public:
    virtual ~CohortLaneHome() = default;
    [[nodiscard]] virtual std::uint64_t resident_prefix_rows(std::uint32_t, const CohortRequest&) const noexcept { return 0; }
    [[nodiscard]] virtual std::uint64_t restored_reply_rows(std::uint32_t) const noexcept { return 0; }
    virtual void forget_resident(std::uint32_t) noexcept {}
    // Tie-break equal prefix lengths on idle lanes. Zero preserves lane order.
    [[nodiscard]] virtual unsigned idle_lane_priority(std::uint32_t) const noexcept { return 0U; }
    // True when the home can keep an interior root checkpoint (CohortRequest::stable_prefix) via prompt_read.
    [[nodiscard]] virtual bool supports_root_checkpoint() const noexcept { return false; }
    [[nodiscard]] virtual CohortCacheStats cache_stats() const noexcept { return {}; }
    // A prefill piece just committed these rows, before first-token publication.
    virtual void prefill_checkpoint(std::uint32_t, const CohortRequest&,
                                    std::span<const std::uint32_t>) noexcept {}
    // Non-zero when a retainable prompt whose length is not a multiple of the backend's restore alignment must pause
    // at that aligned boundary to capture its prefix state (e.g., hybrid recurrent+KV backends that cannot slice state
    // backward after prefill).
    [[nodiscard]] virtual std::uint64_t aligned_capture_boundary(const CohortRequest&,
                                                                 std::uint64_t /*prompt_start*/) const noexcept {
        return 0U;
    }
    // Before the lane's first prompt row (after bind_lane): rows of `request.prompt` restored into `lane`, at most
    // prompt.size() - 1 (0 = none: the lane prefills from row 0). Throws = the request fails at admission.
    virtual std::uint64_t admit(std::uint32_t lane, const CohortRequest& request) = 0;
    // The full-prompt exception returns the leased row together with P. A
    // miss follows the ordinary admission path with its P-1 ceiling.
    virtual std::uint64_t admit_with_leaf(std::uint32_t lane, const CohortRequest& request,
            const session::PromptLeafKey&, std::shared_ptr<const session::PromptLeaf>&) {
        return admit(lane, request);
    }
    virtual void prompt_leaf(std::uint32_t lane, const CohortRequest& request,
            std::span<const std::uint32_t> committed, std::shared_ptr<const session::PromptLeaf>) noexcept {
        prompt_read(lane, request, committed);
    }
    // The lane's prompt rows were all read and no decode row is committed yet: `committed` = prompt[0, rows) the lane
    // holds. A progress checkpoint may capture it. Never throws (a failed checkpoint is the home's own accounting).
    virtual void prompt_read(std::uint32_t lane, const CohortRequest& request,
                             std::span<const std::uint32_t> committed) noexcept = 0;
    // True when prompt_read() retains shared prompt checkpoints across lanes (false for resident-only or no-op homes).
    [[nodiscard]] virtual bool supports_prompt_checkpoints() const noexcept { return false; }
    // The request leaves the lane, before release(lane). `committed` = the lane's committed inputs (prompt ++ ids,
    // cut at the lane's position); `complete` = it ended by stop / length / context without error or cancellation.
    // Called for every admitted request, also failed / cancelled ones. Never throws.
    virtual void retire(std::uint32_t lane, const CohortRequest& request, std::span<const std::uint32_t> committed,
                        bool complete) noexcept = 0;
};

struct CohortRequest {
    std::uint64_t id = 0;
    // >= 2 tokens: the last one is the first decode row (>= 1 token when the backend's prefill emits the first id)
    std::vector<std::uint32_t> prompt;
    std::uint32_t max_tokens = 128;
    std::vector<std::uint32_t> stop;    // ids that end the request (emitted, then the request leaves)
    TokenSamplingPolicy sampling{};
    // The sampler's options for a sampled request (request identity, acceptance). An engine that replaces its own
    // job sampler passes the options that sampler would have had, so a seeded request keeps its draws.
    TokenSamplerOptions sampler_options{};
    std::shared_ptr<SamplingHistory> sampling_history{};
    std::function<bool()> cancelled = {};
    std::function<void(std::uint64_t)> prefilled = {}; // completed prompt rows before the anchor
    // Called after the backend commits, with the emitted prefix through stop.
    // False releases the lane at this boundary.
    std::function<bool(std::span<const std::uint32_t>)> publish = {};
    // Retained prefixes: reuse = may start from the backend's retained prefix (restore); retain = the finished
    // request's committed tokens are offered to the backend (capture).
    bool reuse = true, retain = true;
    // Output selection (JSON constraint, thinking budget, logit transform). The transaction owns any sampling.
    // With selection_reads_logits the policy reads each reached row's scores on a reads_host_window_rows
    // backend, or runs one row per step with read_final_logits. Otherwise it selects from greedy ids.
    // A policy refusal (MtpSelectionError) ends the request with that error.
    std::shared_ptr<MtpSelectionTransaction> selection = {};
    bool selection_reads_logits = false;
    // Resolve only after the policy has taken ownership of any sampler. A
    // serial selection consumes one final row, including at temperature zero.
    [[nodiscard]] CohortOutput resolved_output() const noexcept {
        if (selection) return selection_reads_logits ? CohortOutput::scores : CohortOutput::greedy;
        return token_sampling_enabled(sampling) ? CohortOutput::sampled : CohortOutput::greedy;
    }
    // (Appended last, so positional initialisers of the leading fields stay valid.)
    // The engine's context ceiling: the most ids the lane can emit before its context is full (0 = none: a request
    // with prompt + max_tokens > max_positions is refused). When set, the request runs to min(max_tokens,
    // context_tokens) ids and finishes "context" when the ceiling, not max_tokens, ended it (a tie is "length"). The
    // ceiling must fit the lane: prompt + context_tokens - 1 <= max_positions (the last id is never a row).
    std::uint32_t context_tokens = 0;
    std::vector<std::uint32_t> traits = {};  // engine-defined per-request words, passed to CohortBackend::bind_lane
    // Named session of the request (CohortConfig::lane_home; ignored without one): the conversation / template /
    // topology and optional protected name of a complete-turn snapshot, and the bound of its retained bytes.
    std::shared_ptr<const CohortTurn> turn = {};
    // Resident conversation policy may retain committed reply inputs. A job with incompatible lane state can opt out.
    bool retain_resident_reply = true;
    std::string cache_conversation = {}; // label for backend prefix retention of a full-history request
    std::shared_ptr<const session::EmbedTable> embeds = {};
    std::string prefill_variant{};  // requested prompt snapshot arithmetic (empty = base profile)
    std::string cache_template = "rendered-ids-v1";
    bool prompt_scores = false;  // a final row cannot satisfy prompt logprobs
    std::function<double()> visible_age_ms{};  // negative for non-streaming consumers
    // Unique per validated parallel job. Only siblings may fork this frontier.
    std::shared_ptr<const std::size_t> fork_frontier = {};
    // Leading system/tools token boundary (GenerationJob::stable_prefix); 0 = unknown/none.
    std::uint32_t stable_prefix = 0;
    // Intra-request RAM-only shared prefix boundary (GenerationJob::ephemeral_prefix); never persisted as a disk root.
    std::uint32_t ephemeral_prefix = 0;
    // Optional ReplicaRouter block-chain hashes carried from GenerationJob for prefix eviction telemetry.
    std::vector<std::uint64_t> prefix_route_chains = {};
    bool prefix_route_chains_tracked = false;
};

struct CohortResult {
    std::uint64_t id = 0;
    std::vector<std::uint32_t> ids;     // generated ids
    std::string error;                  // non-empty: refused (never ran) or ended by a selection refusal
    std::uint64_t restored = 0;         // prompt rows restored from a retained prefix (not prefilled)
    bool first_from_prefill = false;    // the first id was decided from the prefill's last row
    double submit_ms = 0, first_ms = 0, done_ms = 0;  // decoder clock
    std::uint32_t steps = 0;            // decode steps the request ran in
    std::uint64_t drafted = 0, accepted = 0;
    bool cancelled = false;
    std::string_view sampling = "greedy";
    std::string sampling_receipt;
    // (Appended last, so positional initialisers of the leading fields stay valid.)
    // Why the request ended: "stop", "length", "context" (CohortRequest::context_tokens), "cancelled" or "error".
    std::string_view finish = "error";
    // Lone-lane speculation receipt (CohortConfig::lane_speculation; empty when the lane never ran a speculator step):
    // one JSON object of integers and booleans (CohortDecoder::finish).
    std::string lane_speculation{};  // a default member initialiser: positional initialisers may stop before it
    std::uint64_t weight_extent = 0;
    const char* weight_route = nullptr;  // backend route name with static storage
    std::uint32_t lane = UINT32_MAX;    // refused before admission if unset
    std::uint64_t restored_reply = 0;  // restored rows that were reply inputs of a previous request
    std::uint32_t native_steps = 0;
    // An optional receipt of a finished request (sampling, lane speculation) could not be built for lack of host
    // memory. The owner ends such a request with the failure reserved at its admission, never as a success without
    // its receipt (CohortSession: serve::deliver_completion).
    bool receipt_incomplete = false;
    bool leaf_replayed = false;
    std::uint64_t ngram_rows = 0;
    std::uint64_t ngram_accepted = 0;
};

struct CohortTimelineEvent {
    std::string_view kind;  // admit, prefill, decode, cancel, finish
    std::uint64_t sequence, request, step;
    std::uint32_t lane;
    std::uint64_t rows;
    double start_ms, duration_ms;
};

struct CohortConfig;
struct LaneDepthCosts;
struct LaneDepthCalibration;
// The draft rows a lane may carry while `live` lanes hold a request (CohortConfig::max_draft_by_live).
[[nodiscard]] std::uint32_t max_draft_for_live(const CohortConfig& config, std::uint32_t live) noexcept;

class NativeLaneDraftPolicy;

enum class MixedVerifyPass { split, single, prefer_single };

// Automatic native rounds need separate admission from the per-lane drafter.
enum class LaneCostPolicy { legacy, measured, off, exact, unqualified };

// Whole-workload AB and BA receipts for this loaded model, device and numeric
// configuration. The reference uses the same fixed schedule as EXACT. Bind only
// quality-qualified candidates. Widths and limits are the actual decode regime.
struct QualifiedCohortSchedule {
    std::uint32_t lanes = 0, verify_rows = 0, physical_rows = 0;
    std::size_t context_band = 0;
    double ab_gain = 0.0, ba_gain = 0.0;  // candidate tokens/s divided by fixed tokens/s in each order
    std::optional<bool> speculate{};
    std::optional<std::uint32_t> draft_cap{};
    std::optional<CycleCost> mixed_cost{};  // any measured_verify_ms storage must outlive the decoder
    std::string id;  // stable schedule identity from the qualification receipt
};

// Startup-only opt-in for collecting new prices and running probe schedules.
[[nodiscard]] bool cohort_schedule_calibration_enabled(bool exact_schedule);

// Startup calibration for one standalone prefill pass and its following decode
// round. Bind the cost for the engine, backend, and numerical route in use.
struct RollingPrefillCost {
    PrefillGroupCost prefill;
    double decode_fixed_ms = 0.0;
    double decode_lane_ms = 0.0;

    [[nodiscard]] constexpr double decode_ms(std::size_t lanes) const noexcept {
        return decode_fixed_ms + decode_lane_ms * static_cast<double>(lanes);
    }
};

// The failure requeue's class (CohortConfig::failure_requeue_limit): true only for a memory refusal, i.e. a device
// allocation the runtime refused (DeviceAllocationError) or a resident lane the memory budget refused
// (ResidentKvCapacityError). A contract error (std::logic_error) and every other runtime failure are not retried: the
// request ends with the error and the client receives it.
[[nodiscard]] bool retryable_failure(const std::exception& ex) noexcept;

struct CohortConfig {
    static MtpContextDraftConfig default_draft() {
        MtpContextDraftConfig c;
        c.copy_edit = true;
        return c;
    }
    // Failure requeue: a lane whose backend pass fails with a memory refusal (retryable_failure: a device allocation
    // the runtime refused, or a resident lane the memory budget refused; never a contract error or another runtime
    // failure, which answer the client) before it emitted any id goes back to the queue (its original order and submit time) instead of finishing with an error, at most
    // this many times per request; it is recomputed from its first row like any admission (no delivered id is
    // replayed). nullopt = STRIX_SERVE_FAILURE_REQUEUE, else 2 on lazy resident lanes (a background allocator runs
    // beside the forwards) and 0 otherwise (the previous behaviour). Receipt strix-serve-requeue/v1 at construction.
    std::optional<unsigned> failure_requeue_limit;
    bool context_draft = true;
    MtpContextDraftConfig draft = default_draft();  // n-gram suffix drafts plus long copy spans (copy_edit)
    double min_p = 0.0;                 // the drafter's min_probability
    std::uint32_t max_draft = 7;        // draft rows per lane per step (window = 1 + drafts)
    // Draft rows per lane by live lanes (the engine's data): entry n - 1 caps max_draft while n lanes hold a request
    // (prompting or decoding); lanes beyond the table take its last entry; empty = max_draft at every width. A prompt
    // that arrives raises the live count at once, so a lane that drafts alone drops to the capped window at its next
    // round. Example {7, 0}: drafts only while one lane is live (a backend whose windows are their own forward).
    std::vector<std::uint32_t> max_draft_by_live{};
    // Explicit live-width limit on all draft offers, including adaptive rounds.
    std::uint32_t draft_regime_max_live = 0;
    // Incumbent draft premium gate (strip every lane of a round to one row when its band walls say the drafted round
    // does not pay). On by default in every regime (the incumbent; no matched served A/B qualifies a withdrawal).
    // Off: every decoding lane drafts every round and the row planner prices the rows.
    // STRIX_SERVE_DRAFT_PREMIUM=0 / =1 overrides this value.
    bool draft_premium = true;
    CycleCost prior{};                  // the engine's measured prior: fixed + row * rows + lane * lanes (ms)
    bool learn_cost = true;             // replace the prior by the fit of the observed steps
    std::uint32_t fit_min_steps = 8;    // steps with at least two distinct row counts before the fit is used
    double accept_prior = 0.8;
    // Weight (verified rows) of the drafter's claim against the lane's kept histogram; <= 0 = the claim alone.
    double accept_weight = 2.0;
    // Admission by bytes: every request reserves prompt + max_tokens + 1 positions. Greedy also reserves max_draft.
    std::uint64_t memory_budget = 0, position_bytes = 0, lane_bytes = 0;
    // The backend may also require one contiguous reservation at admission.
    // This predicate runs on the cohort owner, before the next lane is bound.
    std::function<bool(const CohortRequest&)> request_fits = {};
    // A logical cohort can contain more lanes than one physical decode pass.
    std::uint32_t decode_lanes_per_step = 0;
    // Prompt service (StepPlanner time slicing).
    std::uint32_t prompt_slice = 512;   // prompt rows per slice
    // Prompt rows per slice while another lane decodes (0 = prompt_slice). The slice then cuts the backend chunk the
    // unbounded schedule runs (CohortBackend::prompt_piece_rule / prompt_call_chunk; prompt_slice is the most rows one
    // backend call runs as one chunk), so a decoding lane waits about one such slice and the prompt keeps its bits.
    std::uint32_t prompt_slice_decoding = 0;
    // Gap-bounded pieces (0 = every piece is prompt_slice_decoding rows): while another lane decodes, a piece takes the
    // most rows whose predicted pass (prompt_pass_fixed_ms + the previous pass's observed ms per row) plus the last
    // decode round fits prompt_gap_ms (gap_bounded_rows, step_planner.hpp), at least prompt_slice_decoding, at most
    // prompt_slice. The previous pass prices the next one, so a piece follows the cost of deeper positions and of more
    // decoding lanes. A grant prices ONE backend pass: beside a decoding lane a call never runs two backend chunks (a
    // region of a chunk plus a remainder the backend runs on its own is issued chunk by chunk, a decode round between).
    // A piece never takes more rows than its grant when a bit-safe cut within the grant exists (prompt_piece_within,
    // the actual chunk, an absorbed tail included); a piece whose predicted pass still exceeds the target (the floor,
    // or the smallest bit-safe piece when no cut fits) is recorded (CohortDecoder::gap_overshoots). The row cost is
    // learned only from calls of one backend pass of at least the floor.
    // STRIX_SERVE_PROMPT_GAP_MS=<ms> overrides this value (default 0 = off, backward-compatible).
    double prompt_gap_ms = 0.0;
    double prompt_pass_fixed_ms = 0.0;  // the backend's fixed cost of one prefill pass (data: weights re-read per pass)
    double prompt_share = 1.0;          // ms of decode owed per ms of prompt while lanes decode
    // Burst admission (the engine's data; STRIX_SERVE_BURST_ADMISSION=0/1 overrides it): while every decoding lane
    // holds only its prefill's first id (no decode pass ran for it yet) and another whole prompt waits in a lane, a
    // step that ran a prompt pass skips the decode round. The prompts of a burst are then read back to back and all
    // its lanes start decoding together: a backend whose decode step costs about the same for one lane as for all of
    // them runs no thin passes during the admission and no staggered tail. Once any lane has run a decode pass the
    // plan is the planner's. Scheduling only: every lane's ids are those of its solo run.
    bool burst_admission = false;
    // One-pass burst (the engine's data; STRIX_SERVE_BURST_ONE_PASS=0/1 overrides it): while no lane decodes, the
    // prompt group takes every waiting whole prompt (older than the head too) up to the executor's certified ONE
    // physical pass (PrefillGroupPolicy::widened_for_burst: max_members_per_pass members <= 64, max_rows_per_pass rows),
    // skipping up to kBurstPackingLookahead prompts that do not fit; the session's arrival gather then keeps collecting
    // while requests keep arriving (CohortSessionHooks::arrival_gather_max). Beside a decoding lane nothing changes.
    // Scheduling only: every member runs its solo route class (R1), so its ids are those of its solo run.
    bool burst_one_pass = false;
    // Prompt windows (the engine's data; STRIX_SERVE_MIXED_WINDOWS=0/1 overrides it, default off): one token budget
    // per step. Running lanes take their rows first (pending row + bought drafts); whole prompts of at most
    // mixed_window_prompt_rows rows (STRIX_SERVE_MIXED_PROMPT_ROWS) fill the rest of the SAME verify forward as kept
    // windows of the backend's window width (MixedWindowPolicy), so a running lane never waits for a prompt pass.
    // The route is chosen per prompt (its length, greedy output, cold start), never by live width; a window's bits
    // are its lone window's. It replaces the phase-program co-forward (forward_prompts) when both are requested.
    bool mixed_windows = false;
    std::uint64_t mixed_window_prompt_rows = 256;
    // Opt-in row-budget scheduling (STRIX_SERVE_ROLLING_PREFILL). A certified
    // one-pass arena may absorb backlog and the cold start can span admission
    // turns when its startup calibration can price the next decode deadline.
    bool rolling_prefill = false;
    std::optional<RollingPrefillCost> rolling_prefill_cost;
    // Prompt groups beside decoding lanes (STRIX_SERVE_DECODING_GROUP_ROWS=<rows>, 0 = off: one slice per group; bound
    // by the CUDA TURBO wide program, never under EXACT): while lanes decode, a separate prompt group may take the
    // executor's group passes (PrefillGroupCapacity::passes x member rows, at most this many rows) and up to
    // kBurstMaxMembers members, as the cold burst does, so waiting prompts prefill several per pass instead of one
    // or two per decode round. Scheduling only: every member runs its solo route class (the group's R1 contract).
    std::uint32_t decoding_group_rows = 0U;
    // Prefill drain (STRIX_SERVE_PREFILL_DRAIN=<tokens>, 0 = off; bound by the CUDA TURBO wide program, never under
    // EXACT): while separate prompt passes serve admitted prompts (no co-forward riders, no rolling or gap pricing),
    // the decode round waits until the prompt rows served since the last round reach this budget or no waiting
    // prompt fits it, so a burst enters the cohort in one iteration instead of one prompt per decode round. Each
    // prompt still runs the separate pass it would run later (same call, same rows): only the step boundary moves.
    std::uint32_t prefill_drain_tokens = 0U;
    // Prefix sharing inside a burst (the engine's data; needs a shared KV home in prompt mode and the unbounded
    // prompt schedule; STRIX_SERVE_BURST_PREFIX=0 or STRIX_SERVE_BURST_PREFIX_ROWS=0 is the off switch): a waiting
    // request whose prompt shares at least burst_prefix_rows rows (cut down to a multiple of burst_prefix_align,
    // leaving each prompt its last token) with a live lane that has not read that far waits at admission. That lane's
    // prompt piece ends at the shared boundary, the home keeps a checkpoint there (CohortLaneHome::prompt_read), and
    // the waiting request is then admitted and restores it instead of reading the same rows again. When
    // burst_prefix_rows == 0 and burst_prefix_auto is true, CohortDecoder enables a safe default (at least
    // kDefaultBurstPrefixRows, aligned to backend.lane_restore_alignment()) whenever lane_home supports prompt
    // checkpoints and backend.lane_state_supported() holds. Scheduling only: a restored lane's ids are those of its
    // solo run when the backend continues a state bitwise at an aligned boundary (the alignment's job).
    static constexpr std::uint32_t kDefaultBurstPrefixRows = 64;
    std::uint32_t burst_prefix_rows = 0;
    std::uint32_t burst_prefix_align = 0;
    bool burst_prefix_auto = true;
    std::uint64_t short_first_rows = 2048;
    PromptOrder prompt_order = PromptOrder::short_class;
    // Unit of the eight-overtake starvation bound (short_first.hpp OvertakeUnit): one charge per overtaking request,
    // so a prompt served in pieces ages a waiting prompt once, not once per piece. STRIX_SERVE_OVERTAKE_UNIT=step
    // restores the incumbent charge per step. Scheduling only: no lane's ids change.
    OvertakeUnit overtake_unit = OvertakeUnit::request;
    // Grouped prompts share the backend's admitted capacity. Beside decode
    // the ordinary policy uses one prompt slice. Rolling prefill can use the
    // certified one-pass arena when the prompt backlog exceeds that slice.
    PrefillGroupPolicy prompt_group{};
    bool balance_verify_windows = false;
    bool prompt_group_one_pass = false;  // deliver first ids between physical prefill passes
    // Prompt rows inside the decode forward (default on; false = the off switch): while a lane decodes, prompts within
    // the backend's CohortBackend::forward_prompt_rows ride in the decode round's forward (oldest first, after every
    // decoding lane's verify rows) instead of passes of their own. A backend with no limits keeps its own passes.
    bool forward_prompts = true;
    // Pack concurrent cold prefill pieces into a certified single pass (STRIX_SERVE_PACK_PROMPT_CHUNKS=0/1).
    bool pack_prompt_chunks = false;
    // Off restores the previous prompt-first row grants and ignores the optional limits.
    bool unified_token_budget = true;
    // Zero lets the backend's admitted capacity set that limit.
    std::uint32_t max_num_batched_tokens = 0;
    std::uint32_t max_num_seqs = 0;
    // Pace the prompt tail of a unified forward using the remaining target capacity.
    bool adaptive_prefill = true;
    // One stderr line per step (CohortDecoder::step): the prompt rows and wall of the step's prefill call, the decode
    // lanes and wall of its decode round, the scheduler's idle time before it, the prompts waiting and the decode
    // time owed (prompt_share). Diagnostic only: no schedule or bits change.
    bool trace_steps = false;
    // Use the backend's shared verify pass and price equal-width windows.
    // STRIX_SERVE_UNIFORM_VERIFY_WINDOWS=0/1 overrides the engine value for backends with batched verify.
    bool uniform_verify_windows = false;
    // Explicit speculative arm of a split-round A/B. Verify the first device
    // proposal per eligible lane when the budget holds a depth-one round.
    bool verify_first_device_draft = false;
    // Drafts on sampled lanes (default on; false = the off switch). A resident owner supplies its proposal
    // distributions and commits the window. In the round, coupled acceptance uses the backend's per-row sampler.
    // Rejection acceptance can verify round proposals on host-readable rows, treating each offered ID as a point
    // mass. Round offers for that route must be independent of the target acceptance and residual draws.
    bool sampled_drafts = true;
    // A native lane uses the same slot and target as the cohort. The policy supplies optional model draft pricing.
    DecodeRoute decode_route = DecodeRoute::cohort;
    std::function<std::unique_ptr<NativeLaneDraftPolicy>()> make_native_draft_policy{};
    // Lone-lane speculation (off by default: every engine keeps the round). While live() <= max_live, a greedy decoding
    // lane (no sampler, no selection policy) runs one spec::BlockSpeculator step per scheduler step instead of the round:
    // at most max_rows rows (anchor + drafts; also capped by rows_per_forward, the backend's max_window and the lane's
    // budget and positions). probe_loss is the model TOML's [speculation.probe_loss] value (spec::apply_probe_loss), as
    // the command line's family speculation_probe_loss. Ids equal the round's (both are the target's greedy choice).
    struct LaneSpeculation {
        bool enabled = false;
        std::uint32_t max_live = 1;
        std::uint32_t max_rows = 8;
        double probe_loss = 0.0;  // spec::kFixedReprobeInterval
        // One stderr line per finished request that ran a speculator step: `strix-lane-spec {the receipt's fields,
        // "stats": the strix-spec-stats JSON of the lane's drafter}` (diagnostic only: no schedule or bits change).
        bool log = false;
        std::vector<std::uint32_t> max_draft_by_live{};  // empty uses the full verify width at every admitted lane count
        // Choice by live lanes from measured cost (the engine's data, off by default; STRIX_SERVE_LANE_SELECT_BY_LIVE=0/1
        // overrides it). With select_by_live, a step with
        // 2 <= live() <= max_live does not always speculate: one selector per width (live lanes, or decoding lanes
        // for batch_verify) picks "round" (plain decode) or "lanes" (each greedy lane runs
        // its own speculator step) from each step's measured emitted ids per ms (speculator steps plus the round). A
        // backend whose windows run one lane per forward pays one forward per speculating lane, so lanes win at few live
        // lanes and lose to the round at many; where the crossing lies is measured, not declared. Steps with prompt rows
        // run the active arm and are not samples. Scheduling only: every emitted id is the target's greedy choice.
        bool select_by_live = false;
        spec::ArmSelectorConfig selector{};
        spec::ArmSelectorConfig arm_selector{};  // policy between drafters of one request
        spec::AdaptiveDraftPolicy adaptive_draft{};
        std::shared_ptr<const LaneDepthCosts> depth_costs{};  // explicit table or frozen work prior
        std::shared_ptr<const LaneDepthCalibration> startup_depth_calibration{};
        std::shared_ptr<const LaneDepthCosts> startup_depth_costs{};  // greedy singleton only
        // Put the lanes' greedy offers in one physical verify when the backend
        // advertises mixed windows. The ordinary arm keeps one row per lane.
        bool batch_verify = false;
        // Prefer one pass while it has draft room. A full pass may use split
        // verify for greedy model drafts. Plain decode keeps its own capacity.
        MixedVerifyPass verify_pass = MixedVerifyPass::split;
        // Explicit model source. A declined resident append returns the lane
        // to ordinary decode without starting the foreground lookup selector.
        bool model_only = false;
        // Probe automatic batched drafting against the plain incumbent.
        bool plain_incumbent = false;
        // Automatic native batches price the full verify cycle before drafting.
        LaneCostPolicy cost_policy = LaneCostPolicy::legacy;
        // A shared round proposer can span multiple physical target passes.
        bool round_proposer = false;
        // Explicit host-only copy source with an optional model fallback.
        spec::SamConfig dual_sam{};
    } lane_speculation;
    // Round drafting chosen per regime from measured cost (default on; enabled = false is the off switch). The verify
    // of a drafted round costs more than its plain step, and how much depends on the decoding lanes: a dense target
    // that reads its weights once for all rows still pays per-lane device drafting (one drafter chain per lane) and
    // per-row attention, so a source that wins at one lane can lose at eight. One spec::ArmSelector per decoding lane
    // count (the regime) picks the round's source among "drafts" (device + context, the incumbent), "context" (context
    // drafts only: no device proposal is asked; listed when the backend has device drafts and the lane a context
    // drafter) and "off" (no draft rows), from each round's measured tokens per ms (proposal, verify and commit). Rounds
    // that carry prompt rows run the active arm and are not samples. Scheduling only: every emitted id is the target's
    // verified choice, so ids equal those of any single source (EXACT holds). Below min_lanes the round keeps its
    // drafts (one lane runs the qualified lane policy).
    struct RoundArms {
        bool enabled = true;
        std::uint32_t min_lanes = 2;
        double min_round_ms = 1.0;  // the previous round's wall below this: the active arm runs, no sample
        spec::ArmSelectorConfig selector = default_selector();
        static spec::ArmSelectorConfig default_selector() {
            spec::ArmSelectorConfig c;
            c.first_probe = 2;   // a round sums every lane's tokens: fewer passes measure a rate than one lane needs
            c.probe_passes = 4;
            c.probe_every = 32;
            return c;
        }
    } round_arms;
    QueueSelection admission = QueueSelection::short_first;
    double admission_max_wait_ms = 0.0;  // 0 leaves the overtake bound as the only age guard
    // An adapter with packed page credits sets both. Legacy position_bytes is the one-row case.
    std::uint64_t position_page_rows = 1U, position_page_bytes = 0U;
    // Extra provisional rows beyond the normal verify window, charged while
    // the request is live. Zero is the incumbent byte admission rule.
    std::uint32_t kv_lookahead_rows = 0U;
    // (Appended last.) The shared KV home (CohortLaneHome): null = the backend's own restore / capture (round 1).
    // Borrowed: it must outlive the decoder (CohortSession owns its CohortLaneStore).
    CohortLaneHome* lane_home = nullptr;
    // Owner-thread diagnostic sink. The callback receives no token IDs and failures in it are isolated.
    std::function<void(const CohortTimelineEvent&)> timeline = {};
    // Price no-rider packed draft rounds by physical rows and context: the rows bought stay inside
    // max_draft_by_live and the packed verify capacity (pricing never reopens a declined depth).
    bool price_mixed_rows = false;
    bool ragged_verify = false;  // Opt-in C2 through C16 dynamic proposal allocation.
    // Measure complete greedy rounds at each decoding width and context band
    // and choose the draft depth before asking a batched drafter for work.
    // STRIX_SERVE_ADAPTIVE_DRAFT_DEPTH=0/1 overrides the engine's setting.
    bool adaptive_draft_depth = false;
    // FAST/TURBO speculation floor (speculation_grant.hpp): a round whose price chose plain drafts at the floor
    // depth, under the live per-width loss guard. Engine opt-in (Inkling binds it); STRIX_SERVE_SPEC_FLOOR=1/0
    // overrides the binding for every engine. Never EXACT. Scheduling only: the ids do not depend on it.
    bool speculation_floor = false;
    // FAST/TURBO fixed cohort plan default (speculation_grant.hpp fixed_cohort_plan_requested): an engaged empty
    // qualified-schedule table keeps one target row per lane at every width above one. Engine data, bound per
    // backend; STRIX_SERVE_FIXED_COHORT_PLAN=1/0 overrides it. Scheduling only: the ids do not depend on it.
    bool fixed_cohort_plan = false;
    // FAST/TURBO fixed served depth band (FixedServeDepth, fixed_kv_cohort.hpp): a batched round whose fixed shape
    // (live lanes x (K + 1) rows) fits these rows offers every lane the fixed depth, wider rounds keep the price.
    // Engine data per backend, 0 = no band; STRIX_SERVE_FIXED_DEPTH=1/0 overrides it. Never EXACT. Scheduling only.
    std::uint32_t fixed_depth_rows = 0U;
    // EXACT tier (every engine, every backend): the schedule is a function of the requests, never of measured wall
    // time. The decoder clears lane_speculation.select_by_live, adaptive_draft_depth and price_mixed_rows after
    // reading the A/B switches, so experimental overrides cannot select them, and disables learned costs and
    // measured round arms even without deterministic_mixed_rounds.
    // This keeps verify widths repeatable where target arithmetic depends on the physical row count.
    bool exact_schedule = false;
    // The backend's mixed pass picks its arithmetic by physical row count (ResidentArithmeticPolicy::
    // width_dependent_mixed_kind, e.g. CUDA TURBO): prompt windows decline, their ids would depend on live width.
    bool width_dependent_mixed_arithmetic = false;
    // Wide-verify route arbiter (STRIX_SERVE_WIDE_ARBITER overrides at construction, default off): wide vs narrow
    // verify per round by realized yield, a wall-clock decision. Refused unless the engine bound deterministic mixed
    // arithmetic (deterministic_mixed_rounds as bound, before its env override) on a backend whose mixed arithmetic
    // does not follow the row count: only then are the ids of both routes the same.
    bool wide_route_arbiter = false;
    // A selection lane (constraint, penalty, bias, logprobs) rides a wide round as a one-row anchor next to at least
    // one drafted greedy lane, as a sampled lane does, instead of sending every lane of the round to the narrow plan.
    // Schedule only: the lane's rows are decided by the same host policy. STRIX_SERVE_WIDE_SELECTION_ANCHOR=0/1
    // overrides at construction; false restores the round that any selection lane makes narrow.
    bool wide_selection_anchors = true;
    // Let a mixed greedy verify decide each lane's prefix on the device.
    // STRIX_SERVE_DEVICE_GREEDY_PREFIX=0/1 overrides the engine's setting.
    bool device_greedy_prefix = false;
    // Lagged speculative commit (STRIX_SPEC_LAGGED_COMMIT, EXACT): with a backend that lags_resident_greedy, the step
    // enqueues resident greedy round N+1 before it reads, decides and commits round N. Off: every round is read in
    // its own step (the synchronous path).
    bool lagged_commit = spec_lagged_commit_enabled();
    bool group_sampled_prompts = true; // group must expose each member's final scores and bootstrap state
    bool bind_verify_live_lanes = false;  // send admission width to width-sensitive standalone verify policies
    // Price each lane's proposal before asking its model drafter for work.
    // Applies to ragged greedy and position-coupled verify windows.
    bool dynamic_draft_depth = true;
    // Rounds that buy verify rows after drafting draft only the depth class priced before the drafter
    // (serve::RoundClassPrices); AND-ed with STRIX_SERVE_ROUND_CLASS_PRICE (serve::round_class_price_enabled).
    bool round_class_price = true;
    // Let a native greedy round keep its proposal IDs on device even when
    // its lanes also have lookup indices. Those indices follow committed IDs
    // and can still supply proposals when the round declines resident input.
    bool resident_drafts_with_lookup = false;
    // A batched draft may change position-wise draws under rejection
    // sampling. Only position-coupled samples share this exact draft route.
    bool batch_coupled_drafts_only = false;
    // Bind for FAST mixed rounds. STRIX_SERVE_DETERMINISTIC_MIXED_ROUNDS
    // overrides the default at decoder construction. Clock-free rounds
    // use admitted limits, the work prior and acceptance history.
    bool deterministic_mixed_rounds = false;
    // Prompt admission first (STRIX_SERVE_SCHEDULED_SPECULATION, default off,
    // never EXACT): while a prompt waits or has prefill left, every draft
    // path is held and the decoding lanes take plain steps between the
    // prefill passes. Round drafts bind lazily at their first grant.
    bool admission_first_drafts = false;
    // Use the startup depth calibration's device and program identity for
    // frozen managed-round prices. Missing prices keep multi-lane decode plain.
    bool calibrated_round_work = false;
    // Opt into receipt-based admission. An empty table uses the fixed schedule
    // at every width. STRIX_SERVE_QUALIFIED_SCHEDULE=0 disables the table.
    // Nullopt preserves callers that manage calibration themselves.
    std::optional<std::vector<QualifiedCohortSchedule>> qualified_schedules{};
    // A bound, batch-invariant greedy target may price mixed rounds on its
    // resident device at startup. Zero leaves the clock-free default.
    std::uint32_t round_calibration_vocabulary = 0U;
    std::shared_ptr<const LaneDepthCalibration> wide_verify_calibration{};
    bool visible_prefill = false;
    bool prompt_leaf_replay = false;  // STRIX_SERVE_PROMPT_LEAF, explicit pending device qualification
    // Per-slot dynamic draft gate (strix/serve/slot_draft_gate.hpp): default off. When enabled, wide multi-lane
    // rounds (>= min_lanes) admit drafts only for lanes whose EWMA first-draft acceptance beats the marginal
    // verify + draft cost of an extra row. Scheduling only: emitted IDs are unchanged (EXACT holds).
    SlotDraftGateConfig slot_draft_gate{};
    // Optional cap on live lanes that may run the paid device drafter (e.g. DSpark/MTP) in non-model, non-wide
    // cohort device-draft rounds (does not gate block_offers chains). Zero (default) leaves existing behavior
    // unchanged; when non-zero, lanes above this width still keep their draft rooms for zero-cost lookup/copy
    // drafts while device drafter proposals are withheld.
    std::uint32_t device_draft_max_live = 0U;
};

// Resolve the shared startup override for the largest live cohort that may speculate lane by lane.
[[nodiscard]] std::uint32_t lane_speculation_max_live(std::uint32_t configured);

// The lane-speculation regime: one rule for every engine (scheduling only, the ids stay the target's picks). Drafting
// beside other live lanes wins while at most 4 lanes are live and loses from 8 up (integrated-build receipts 12-01, ids
// identical on/off: Gemma 4 E4B C1 x2.71, C4 +15 %, C8 -17.8 %; GLM pair C1 +40 %, C4 +14 %, C8 -7.8 %; DS41 pair C1
// +62 %, C8 -4.5 %). It is the DEFAULT: an engine switch left unset turns lane speculation on where the engine can
// draft and keeps every wider round plain (apply_lane_spec_regime); an explicit switch (=1) is the full-width arm.
inline constexpr std::uint32_t kLaneSpecRegimeMaxLive = 4;
// The widest live cohort that drafts: STRIX_SERVE_LANE_SPEC_MAX_LIVE (the A/B switch, 1..4096) or the regime.
[[nodiscard]] std::uint32_t lane_spec_regime_max_live();
// Optional ceiling on live lanes that may run zero-cost lookup/copy drafting above the paid lane-spec regime
// (STRIX_SERVE_LOOKUP_MAX_LIVE, 0..4096; 0 = disabled / conservative default). When > regime max_live and
// context_draft is enabled, apply_lane_spec_regime keeps paid device drafting capped at the regime ceiling
// (device_draft_max_live) while keeping free lookup drafting open up to lookup_draft_max_live (e.g. C=5..32).
[[nodiscard]] std::uint32_t lookup_draft_max_live(std::uint32_t configured = 0U);
// An engine's lane-speculation switch with the regime default: unset = drafts_available, otherwise the explicit flag.
[[nodiscard]] bool lane_spec_switch(const char* setting, bool drafts_available);
// True when the switch is unset (empty counts as unset): the engine runs the regime default, not an explicit arm.
[[nodiscard]] bool lane_spec_by_regime(const char* setting);
// Caps a per-live draft table (spec::draft_depth_for_lanes: entry n-1 for n live lanes, the last entry covers every
// wider width, empty = `cap` everywhere): widths 1..max_live keep their depth, every wider width gets 0.
void cap_draft_by_live(std::vector<std::uint32_t>& by_live, std::uint32_t max_live, std::uint32_t cap);
// The regime on a cohort configuration: the per-live draft table and the lone-lane speculator stop above
// the configured cap. STRIX_SERVE_LANE_SPEC_MAX_LIVE can override it at startup.
void apply_lane_spec_regime(CohortConfig& config, std::uint32_t max_live = kLaneSpecRegimeMaxLive);
// Binds the acceptance estimator (LaneSpeculation::adaptive_draft) to the per-live table this configuration's verify
// path admits: the batched round's max_draft_by_live (capped by max_draft) when lane speculation verifies in rounds,
// otherwise the lane speculator's own table (capped by its window). The decoder binds it once at construction;
// STRIX_SPEC_ADAPTIVE_TABLE=verify makes it the effective cap, the declared default only records it.
void bind_adaptive_verify_table(CohortConfig& config);

// A service can opt in to mixed verification while keeping its legacy selector when the switch is unset.
struct ServedMixedRounds {
    bool enabled = false;
    bool requested = false;
    bool price_rows = false;
    bool batch_proposals = false;
    // Opt-in name of the native proposal batch for this family. The shared
    // STRIX_SERVE_ROUND_PROPOSER is default-on for the fixed-KV cohort
    // (Inkling); services that keep the batch opt-in read their own name so
    // one switch never has two defaults.
    const char* proposer_switch = "STRIX_SERVE_ROUND_PROPOSER";
};

[[nodiscard]] ServedMixedRounds resolve_served_mixed_rounds(const char* family_setting,
                                                            const char* proposer_setting);
// Binds the shared scheduler and returns whether the executor's native proposal batch was admitted.
[[nodiscard]] bool bind_served_mixed_rounds(CohortConfig& config, ServedMixedRounds policy, std::uint32_t slots,
    bool exact, const char* round_refusal = nullptr, const char* proposal_refusal = nullptr);

// Opt-in serving bindings. An explicit common switch takes precedence over the family alias.
// An unavailable route reports its reason only when the corresponding switch was requested.
[[nodiscard]] bool bind_lane_spec_opt_in(const char* alias, const char* unavailable = nullptr);
void bind_lane_spec_regime(CohortConfig& config, std::uint32_t measured_max_live, const char* unavailable = nullptr);

// Binds a mixed-service policy (prompt_piece.hpp) to a cohort: pieces of the policy's rows beside decoding lanes where
// the backend's rule cuts a `chunk`-row call, and, where it binds, the policy's prompt share. STRIX_SERVE_PROMPT_SHARE
// (a number >= 0) replaces the share (the off switch of a policy's share), STRIX_SERVE_STEP_TRACE=1 sets trace_steps.
// STRIX_SERVE_PROMPT_PIECES=0 binds no pieces (whole prompt calls beside decoding lanes, the off switch of every binder).
void bind_mixed_service(CohortConfig& config, MixedServicePieces pieces, PromptPieceRule rule, std::uint64_t chunk);
// Solo-prefill parity (strix/serve/solo_prefill.hpp): while the policy binds, the unbounded slice is the whole slot (a
// prompt read with no other lane decoding runs in the CLI geometry) and a prompt read beside decoding lanes runs in
// pieces of policy.interleave_rows (bind_mixed_service, its STRIX_SERVE_PROMPT_PIECES=0 off switch included); else the
// incumbent: every slice is policy.interleave_rows rows (the whole slot when 0). Sets prompt_slice and the pieces.
void bind_solo_prefill(CohortConfig& config, const SoloPrefill& policy);

// Rows of the next prompt slice of a lane with `left` prompt rows unread. `want` is the planner's grant, `unit` the
// configured slice. A full grant on the final slice absorbs a remainder of up to `tail` rows (the backend's
// CohortBackend::prompt_tail_rows) so the prompt runs as ONE pass instead of a pass plus a short, weight-bound pass.
[[nodiscard]] constexpr std::uint64_t prompt_slice_rows(std::uint64_t want, std::uint64_t unit, std::uint64_t left,
                                                        std::uint64_t tail) {
    if (want >= left) return left;
    return tail != 0U && want == unit && left - want <= tail ? left : want;
}

// The configuration checks of bounded prompt slices and gap-bounded pieces, shared by the CohortDecoder constructor
// and by a launcher that validates its options before any device work. `rule` = the backend's prompt_piece_rule(),
// `slice_first_chunk` = its prompt_call_chunk(config.prompt_slice). Throws std::invalid_argument.
void validate_prompt_pieces(const CohortConfig& config, PromptPieceRule rule, std::uint64_t slice_first_chunk);

class CohortDecoder {
public:
    CohortDecoder(CohortBackend& backend, CohortConfig config);
    CohortDecoder(CohortBackend& backend, CohortConfig config, bool defer_startup_calibration);
    ~CohortDecoder();
    CohortDecoder(const CohortDecoder&) = delete;
    CohortDecoder& operator=(const CohortDecoder&) = delete;

    // Publishes startup prices on the idle owner before it admits requests.
    void calibrate_startup();
    // One single-lane startup request so the draft replay ladder is recorded
    // before the listener opens (STRIX_SERVE_SPECULATIVE_REPLAY_WARM).
    void warm_speculative_replay();
    void submit(CohortRequest request);       // queued; joins at the next step boundary
    // Passes an engine control message to the backend now, between steps (CohortBackend::control).
    void control(std::span<const std::uint32_t> words);
    [[nodiscard]] bool idle() const noexcept;  // nothing queued or running
    [[nodiscard]] std::uint64_t lazy_lane_declines() const noexcept { return lazy_lane_declines_; }
    [[nodiscard]] std::uint64_t lazy_lane_pending() const noexcept { return lazy_lane_pending_; }
    [[nodiscard]] std::uint64_t failure_requeues() const noexcept { return failure_requeues_; }
    [[nodiscard]] unsigned failure_requeue_limit() const noexcept { return failure_requeue_limit_; }
    void step(std::uint64_t external_queued = 0U, CohortHostStep* timing = nullptr);
    // Lazy lanes: return the lanes whose idle hold expired (between forwards; step() calls it too). The owner of an
    // idle cohort waits at most until idle_release_due() instead of blocking, so an idle server shrinks.
    std::uint32_t release_idle_lanes();
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> idle_release_due() const;
    void run();                               // steps until idle
    // The finished results, in completion order. A request's completion never allocates: room for its result is
    // reserved when it is submitted (finished_ keeps that capacity). The returned vector is allocated here, by the
    // consumer; when that fails (std::bad_alloc) no result is lost: they stay queued for the next call.
    std::vector<CohortResult> take_finished();
    // The finished results, in completion order, without allocating and without a failure mode: submit reserves a
    // second result buffer of the same size as finished_, and the drain swaps the two. An owner that holds logical
    // leases past a lane's release (CohortSession) drains here in the turn that released the lane, before any
    // admission can give that lane to another request. The span stays valid until the next drain_finished(),
    // release_drained(), take_finished() or submit().
    [[nodiscard]] std::span<CohortResult> drain_finished() noexcept;
    // Drops the last drained batch (its ids and receipts); the reserved capacity stays.
    void release_drained() noexcept { drained_.clear(); }
    [[nodiscard]] bool has_finished() const noexcept { return !finished_.empty(); }
    // Device owner only. A change of physical ownership cannot carry an
    // unread verify across the boundary, even with stable lane membership.
    void fence_ownership();
    // Static upper bound for a prompt beside active decode, after schedule
    // admission. The individual lane still has to pass the runtime checks.
    [[nodiscard]] std::uint32_t phase_prompt_limit() const;

    [[nodiscard]] CycleCost cost() const;      // the cost the next plan uses (fit or prior)
    // The cost of a step of `lanes` decoding lanes from a set of observed steps. At a steady cohort size the lane count
    // barely moves and is collinear with the fixed term; the three-term fit can then give a negative lane cost, and
    // clamping it to 0 would leave lanes * |lane_ms| in fixed_ms (an inflated step cost makes every saved step look
    // dear, so plan_rows over-buys draft rows). A negative lane cost is folded into the fixed cost at `lanes`, where
    // the fit is exact; a fit that is not positive there falls back to the prior.
    [[nodiscard]] static CycleCost fitted_cost(const CycleLedger::FitSums& sums, const CohortConfig& config,
                                               std::uint32_t lanes);
    [[nodiscard]] std::uint32_t live() const noexcept;
    [[nodiscard]] std::uint32_t peak_live() const noexcept { return peak_live_; }
    [[nodiscard]] std::uint64_t steps() const noexcept { return steps_; }
    [[nodiscard]] std::uint64_t preemptions() const noexcept { return preemptions_; }
    [[nodiscard]] std::uint64_t recomputed_kv_rows() const noexcept { return recomputed_kv_rows_; }

    [[nodiscard]] std::uint64_t physical_rows() const noexcept { return rows_; }
    [[nodiscard]] bool burst_admission() const noexcept { return config_.burst_admission; }
    [[nodiscard]] bool burst_one_pass() const noexcept { return config_.burst_one_pass; }
    [[nodiscard]] double prompt_gap_ms() const noexcept { return config_.prompt_gap_ms; }
    // Owner thread only, at a step boundary. A positive gap needs a configured bit-safe prompt piece.
    void set_prompt_gap_ms(double);
    [[nodiscard]] std::uint64_t prefill_passes() const noexcept { return prefill_passes_; }
    [[nodiscard]] std::uint64_t prefill_rows() const noexcept { return prefill_rows_; }
    [[nodiscard]] std::uint64_t decode_passes() const noexcept { return decode_passes_; }
    [[nodiscard]] double decode_ms() const noexcept { return decode_ms_; }
    [[nodiscard]] double prompt_ms() const noexcept { return prompt_ms_; }
    // Grouped prompt passes run and the prompts they served.
    [[nodiscard]] std::uint64_t prompt_groups() const noexcept { return prompt_groups_; }
    [[nodiscard]] std::uint64_t grouped_prompts() const noexcept { return grouped_prompts_; }
    // Prefix sharing inside a burst (CohortConfig::burst_prefix_rows): admissions that waited for a live lane's shared
    // boundary, and the boundary checkpoints those lanes handed to the KV home.
    [[nodiscard]] std::uint64_t burst_prefix_waits() const noexcept { return burst_prefix_waits_; }
    [[nodiscard]] std::uint64_t burst_prefix_checkpoints() const noexcept { return burst_prefix_checkpoints_; }
    // Prompt rows served inside decode forwards (CohortConfig::forward_prompts), and the forwards that carried them.
    [[nodiscard]] std::uint64_t forward_prompt_rows() const noexcept { return forward_prompt_rows_; }
    [[nodiscard]] std::uint64_t forward_prompt_passes() const noexcept { return forward_prompt_passes_; }
    // Prompt windows (CohortConfig::mixed_windows): rows, pieces, steps that merged them into a decode verify,
    // and steps that ran them in a verify of their own; the resolved policy (window_rows 0 = off).
    [[nodiscard]] std::uint64_t window_rows() const noexcept { return window_rows_; }
    [[nodiscard]] std::uint64_t window_pieces() const noexcept { return window_pieces_; }
    [[nodiscard]] std::uint64_t window_merged_steps() const noexcept { return window_merged_; }
    [[nodiscard]] std::uint64_t window_alone_steps() const noexcept { return window_alone_; }
    // Window steps whose round also carried draft rows; steps that held drafts while a window waited (a prefill-route
    // prompt); merged plans that granted no window (served alone instead); merged failures retried without windows.
    [[nodiscard]] std::uint64_t window_drafted_steps() const noexcept { return window_drafted_; }
    [[nodiscard]] std::uint64_t window_held_steps() const noexcept { return window_held_; }
    [[nodiscard]] std::uint64_t window_nofit_steps() const noexcept { return window_nofit_; }
    [[nodiscard]] std::uint64_t window_retries() const noexcept { return window_retried_; }
    [[nodiscard]] const MixedWindowPolicy& prompt_windows() const noexcept { return prompt_windows_; }
    [[nodiscard]] std::uint64_t burst_retries() const noexcept { return burst_retries_; }
    // Gap-bounded pieces whose predicted pass + decode round exceeded prompt_gap_ms (the floor or an indivisible piece
    // was the only choice), and the largest predicted excess (ms).
    [[nodiscard]] bool visible_prefill() const noexcept { return config_.visible_prefill; }
    [[nodiscard]] bool host_selection_windows() const {
        return config_.max_draft != 0U && backend_.rows_per_round() > 1U &&
            backend_.reads_host_window_rows() && (config_.context_draft || backend_.device_drafts());
    }
    [[nodiscard]] std::uint64_t gap_overshoots() const noexcept { return gap_overshoots_; }
    [[nodiscard]] double gap_overshoot_ms() const noexcept { return gap_overshoot_ms_; }
    // Lone-lane speculation (CohortConfig::lane_speculation): speculator steps run, hand-overs to the round
    // (suspends), restarts after one (resumes), and requests that continued lookup-only because the model drafter's
    // inputs were not complete at a start (CohortBackend::lane_speculation_ready false, or no drafter on a resume).
    [[nodiscard]] std::uint64_t lane_speculation_steps() const noexcept { return lane_spec_steps_; }
    [[nodiscard]] std::uint64_t lane_speculation_suspends() const noexcept { return lane_spec_suspends_; }
    [[nodiscard]] std::uint64_t lane_speculation_resumes() const noexcept { return lane_spec_resumes_; }
    [[nodiscard]] std::uint64_t lane_speculation_lookup_only() const noexcept { return lane_spec_lookup_only_; }
    // Lanes returned from the resident route to the chain by measured price (STRIX_SERVE_RESIDENT_ESCAPE).
    [[nodiscard]] std::uint64_t resident_escapes() const noexcept { return resident_escapes_; }
    // Speculator starts where CohortBackend::lane_speculation_ready answered false (every lane, every request).
    [[nodiscard]] std::uint64_t lane_speculation_ready_false() const noexcept { return lane_spec_ready_false_; }
    // The acceptance estimator as bound (bind_adaptive_verify_table) and what its cap cost on live rounds.
    [[nodiscard]] const spec::AdaptiveDraftPolicy& adaptive_draft_policy() const noexcept {
        return config_.lane_speculation.adaptive_draft;
    }
    [[nodiscard]] const spec::AdaptiveDraftLedger& adaptive_draft_ledger() const noexcept { return adaptive_ledger_; }
    // Lane speculation by live lanes (LaneSpeculation::select_by_live): steps run per arm (0 = "round", 1 = "lanes") over
    // every regime, and the receipt by width (decoding lanes for batch_verify, otherwise live lanes).
    [[nodiscard]] std::uint64_t lane_select_steps(std::size_t arm) const noexcept { return arm < 2 ? lane_select_steps_[arm] : 0U; }
    [[nodiscard]] std::string lane_select_receipt(std::uint32_t live) const;
    // Round arms (CohortConfig::round_arms): rounds run per arm ("drafts", "context", "off"; index order) over every
    // regime, and the receipt of the regime of `lanes` decoding lanes (empty when that regime never chose).
    // Rounds whose draft rows did not pay for the measured drafted-round premium (RoundRegime draft premium gate).
    [[nodiscard]] std::uint64_t premium_stripped_rounds() const noexcept { return premium_stripped_rounds_; }
    [[nodiscard]] std::uint64_t slot_draft_gate_admitted_lanes() const noexcept { return slot_gate_admitted_; }
    [[nodiscard]] std::uint64_t slot_draft_gate_gated_lanes() const noexcept { return slot_gate_gated_; }
    [[nodiscard]] std::uint64_t slot_draft_gate_reprobes() const noexcept { return slot_gate_reprobes_; }
    [[nodiscard]] std::uint64_t round_arm_rounds(std::size_t arm) const noexcept { return arm < 3 ? round_arm_rounds_[arm] : 0U; }
    [[nodiscard]] std::string round_arms_receipt(std::uint32_t lanes) const;
    // Decode time (ms) still owed to decoding lanes for prompt time (CohortConfig::prompt_share).
    [[nodiscard]] double prompt_debt_ms() const noexcept { return planner_.debt_ms(); }
    // Test hook: a fixed clock step (ms) per call instead of the wall clock; 0 = wall clock.
    void set_fake_clock(double ms_per_read) noexcept { fake_clock_ms_ = ms_per_read; }
    // Test hook: advances the fake clock by `ms` (a backend's modelled pass cost); no effect on the wall clock.
    void advance_fake_clock(double ms) noexcept { fake_now_ += ms; }
    // The wide route arbiter as resolved at construction (refused without bound mixed arithmetic), and the clean
    // samples its keys took per route, [narrow, wide].
    [[nodiscard]] bool wide_route_arbiter() const noexcept { return config_.wide_route_arbiter; }
    [[nodiscard]] std::array<std::uint64_t, 2> wide_route_samples() const;
    // Lagged commit (CohortConfig::lagged_commit): resident greedy replies read, and the reads that waited on the fence.
    [[nodiscard]] std::array<std::uint64_t, 2> lagged_commit_reads() const noexcept {
        return {lag_gate_.rounds(), lag_gate_.fence_waits()};
    }
    [[nodiscard]] CohortCacheStats cache_stats() const noexcept;

private:
    struct Lane;
    struct StepScratch;
    struct RoundRegime;
    struct VerificationScratch {
        std::vector<CohortGroup> groups;
        std::vector<std::uint32_t> tokens, top, keep;
    };
    struct Waiting {
        CohortRequest request;
        double submit_ms = 0;
        unsigned skips = 0;
        std::uint64_t order = 0, bytes = 0;
        bool share_wait = false;  // counted once in burst_prefix_waits
        std::unique_ptr<Lane> suspended;
        bool preemption_granted = false;
        unsigned failure_requeues = 0U;  // times this request's lane failed a pass and was requeued
        std::string failure_reserve;     // the request's failure text, reserved at submit (serve::record_failure)


    };
    // CohortConfig::burst_prefix_rows: true = the waiting request waits for a live lane's shared boundary checkpoint
    // (that lane's share_at is set here).
    [[nodiscard]] bool burst_prefix_wait(const CohortRequest& request);
    double now_ms();
    void admit();
    void calibrate_startup_depth();
    void calibrate_startup_rounds(bool work_pricing = false, std::optional<std::size_t> wide_class = {});
    void settle_lazy_startup();
    [[nodiscard]] bool frozen_round_work_table() const;
    [[nodiscard]] bool preempt_waiter(bool slots_full);
    // A free lane admission may select: unoccupied and not retired by the backend (CohortBackend::lane_retired).
    [[nodiscard]] bool open_lane(std::size_t index) const;
    // Every lane retired and none live: the waiting requests can never be admitted; they end with an error.
    [[nodiscard]] bool fail_waiting_without_lanes();
    void recompute_lane(std::uint32_t slot, Lane& lane);
    void timeline(std::string_view kind, const Lane&, std::uint64_t rows, double start_ms,
                  double duration_ms = 0.0) noexcept;
    [[nodiscard]] double timeline_now_ms();
    void finish(Lane& lane, std::string error = {});
    void complete_request(CohortResult&& result);
    // Fails every lane of a failed backend pass, even when a release throws; rethrows the first such error once.
    // A lane that emitted nothing is requeued instead (requeue_failed_lane) only when `retryable` (retryable_failure).
    // The error is "stage: what", built per lane; without host memory for it, the lane's reserved text (never empty).
    void fail_lanes(std::span<Lane* const> lanes, std::string_view stage, std::string_view what, bool retryable);
    // "stage: what" for one lane's failure, allocation-safe (the lane's reserve: serve::record_failure).
    [[nodiscard]] static std::string lane_failure(Lane& lane, std::string_view stage, std::string_view what) noexcept;
    // fail_lanes' retry branch: true when the lane went back to the queue (CohortConfig::failure_requeue_limit).
    [[nodiscard]] bool requeue_failed_lane(Lane& lane, std::string_view error);
    // CohortBackend::settle_background_lanes outside a startup trial; a runtime failure is logged and counts as none.
    std::uint32_t settle_background_lanes();
    // Rows of the lane's next prefill call under bounded slices (prompt_slice_decoding != 0): the unbounded call at a
    // region start when the grant covers it (beside a decoding lane, `bounded`: only its first backend chunk), else
    // one piece of the backend chunk being read (prompt_piece_rows). Under a priced grant (`priced`, gap pieces) the
    // piece is the largest bit-safe cut of the actual chunk within the grant (prompt_piece_within); `over` = none fit.
    [[nodiscard]] std::uint64_t piece_rows(Lane& lane, std::uint64_t want, std::uint32_t full_slice, bool bounded,
                                           bool priced, bool& over, bool fixed = false);
    [[nodiscard]] std::optional<std::uint64_t> reserved_bytes(const CohortRequest& r) const;
    void observe_cost(std::uint32_t rows, std::uint32_t lanes, double ms);

    CohortBackend& backend_;
    LaggedCommitGate lag_gate_{spec_lagged_commit_enabled()};
    std::array<std::uint64_t, kLagBlockCount> lag_blocks_{};
    // Rounds enqueued under the lagged commit and not yet read (oldest first), each in its own reply slot. The spans
    // given to submit_resident_greedy point into the slot's storage, which lives until the round is committed.
    struct LaggedRound {
        std::vector<CohortGroup> groups;
        std::vector<std::uint32_t> tokens, top, keep, usable, commit;
        std::vector<std::vector<std::uint32_t>> stop_ids;
        std::vector<std::span<const std::uint32_t>> stops;
        CohortBackend::ResidentTicket ticket;
    };
    std::array<LaggedRound, LaggedCommitGate::kSlots> lag_rounds_;
    std::array<unsigned, LaggedCommitGate::kSlots> lag_queue_{};
    unsigned lag_queued_ = 0U;
    // The lane a lagged group was enqueued for, or null when it ended (or its slot was reused) since.
    [[nodiscard]] Lane* lagged_lane(const CohortGroup& group) const;
    // Before the step admits or plans: reads the in-flight round now when the gate blocks the next one.
    void flush_lagged_round(std::uint64_t external_queued);
    // Reads, decides and commits the oldest lagged round; a lane that ended since gets keep 0 (commit_or_abort).
    void finish_lagged_round();
    // Finishes the lanes held in lag_ended_ (ended in a lagged round while a later round of theirs was in flight).
    void finish_lagged_ended();
    std::vector<Lane*> lag_ended_;
    // Appends a lane's emitted ids through max_tokens / stop and publishes them; true = the request ends here.
    // `before` = ids before the call, `published` = ids handed to the publisher.
    bool emit_ids(Lane& l, std::span<const std::uint32_t> emitted, std::size_t& before, std::size_t& published);
    CohortConfig config_;
    struct ScheduleReceipt {
        const QualifiedCohortSchedule* plan = nullptr;
        std::string_view reason;
        bool lane_speculation = false;
        bool operator==(const ScheduleReceipt&) const = default;
    };
    std::vector<ScheduleReceipt> schedule_receipts_;  // last choice at each pure decode width
    bool use_qualified_schedules_ = false;
    bool calibrate_schedules_ = false;
    bool mixed_prompt_admission_ = false;
    std::unique_ptr<ConversationLaneCache> paged_prefix_home_;
    enum class KvReplay { none, prompt, full };
    KvReplay kv_replay_ = KvReplay::none;
    std::uint64_t preemptions_ = 0U, recomputed_kv_rows_ = 0U;
    // A failed one-pass burst wider than an ordinary group is retried once in ordinary groups, so a backend failure
    // (e.g. page exhaustion) fails at most an ordinary group of requests, not the whole burst.
    bool burst_narrow_ = false;
    MixedWindowPolicy prompt_windows_{};  // resolved at load (window_rows 0 = off)
    std::uint64_t window_rows_ = 0U, window_pieces_ = 0U, window_merged_ = 0U, window_alone_ = 0U;
    std::uint64_t window_drafted_ = 0U, window_held_ = 0U, window_nofit_ = 0U, window_retried_ = 0U;
    std::uint64_t burst_retries_ = 0U;

    struct WeightTurn {
        std::uint64_t solo_order;
        std::uint32_t width;
        std::uint64_t min_positions;
        std::uint64_t max_positions;
        bool operator==(const WeightTurn&) const = default;
    };
    std::optional<WeightTurn> weight_turn_;
    const char* weight_turn_route_ = nullptr;
    StepPlanner planner_;
    std::deque<Waiting> waiting_;
    std::vector<std::unique_ptr<Lane>> lanes_;  // index = backend lane; null = free
    std::vector<CohortResult> finished_;
    std::vector<CohortResult> drained_;  // the other half of the drain (drain_finished): same reserved capacity
    VerificationScratch verification_;
    std::unique_ptr<StepScratch> step_scratch_;
    std::uint64_t order_ = 0, steps_ = 0, rows_ = 0, used_bytes_ = 0;
    std::uint64_t admission_blocked_ = 0;
    std::chrono::steady_clock::time_point idle_release_retry_{};  // after a release that returned nothing
    std::uint64_t lazy_lane_pending_ = 0;   // admissions deferred to a lane the backfill worker is preparing
    std::uint64_t lazy_lane_declines_ = 0;  // lazy lane preparations refused (request requeued or failed alone)
    std::uint64_t failure_requeues_ = 0;    // failed-pass lanes requeued (CohortConfig::failure_requeue_limit)
    unsigned failure_requeue_limit_ = 0U;   // resolved at construction
    bool settle_before_admit_ = false;      // a requeued failure: the next admission settles background allocation
    std::uint64_t burst_prefix_waits_ = 0, burst_prefix_checkpoints_ = 0;
    std::uint64_t prompt_groups_ = 0, grouped_prompts_ = 0, gap_overshoots_ = 0;
    std::uint64_t forward_prompt_rows_ = 0, forward_prompt_passes_ = 0;
    std::uint64_t prefill_passes_ = 0, prefill_rows_ = 0, decode_passes_ = 0, timeline_sequence_ = 0;
    std::uint64_t lane_spec_steps_ = 0, lane_spec_suspends_ = 0, lane_spec_resumes_ = 0, lane_spec_lookup_only_ = 0;
    std::uint64_t resident_escapes_ = 0;
    bool resident_escape_ = false;
    std::uint64_t lane_spec_ready_false_ = 0;
    std::uint32_t lane_spec_rows_ = 0;  // the lane speculator's widest window (max_rows within rows_per_forward)
    spec::AdaptiveDraftLedger adaptive_ledger_{};  // strix-adaptive-ledger/v1 at shutdown
    double gap_overshoot_ms_ = 0;
    double rolling_prefill_gap_ms_ = 0;  // implicit gap priced once from the admitted geometry
    std::uint32_t peak_live_ = 0;
    // Busy-window receipt ("serve run", cycle_receipt.hpp) under STRIX_SERVE_RECEIPT=1: steady (the peak cohort's
    // rounds), tail (smaller rounds after it) and the whole wall of one burst, each with its tokens.
    RunWindow run_window_{};
    CycleReceiptLog cycle_log_{};
    std::uint64_t tail_rounds_ = 0U, tail_trimmed_ = 0U;  // priced / shallower tail rounds of the open window
    bool run_receipt_on_ = true;  // off for startup trial decoders
    double decode_ms_ = 0, prompt_ms_ = 0, fake_clock_ms_ = 0, fake_now_ = 0;
    // Gap-bounded pieces: ms per row of the last prefill pass (its fixed cost removed) and of the last decode round.
    double last_row_ms_ = 0, last_decode_ms_ = 0;
    double last_step_end_ms_ = 0;  // trace_steps: the end of the previous step (scheduler idle before the next)
    struct LaneRegime;
    std::vector<std::unique_ptr<LaneRegime>> lane_regimes_;  // index = live lanes of the step
    std::uint64_t lane_select_steps_[2] = {0, 0};
    std::vector<std::unique_ptr<RoundRegime>> round_regimes_;  // index = decoding lanes of the round
    std::uint64_t premium_stripped_rounds_ = 0;  // rounds whose draft rows the draft premium gate dropped
    std::uint64_t slot_gate_admitted_ = 0, slot_gate_gated_ = 0, slot_gate_reprobes_ = 0;
    std::uint64_t round_arm_rounds_[3] = {};
    CycleLedger::FitSums sums_{};  // observed decode steps: y = ms, r = physical rows, l = lanes (CycleLedger::fit)
};

}  // namespace strix::serve
