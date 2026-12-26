#include "strix/serve/replicated_cohort.hpp"
#include "strix/serve/cohort_session.hpp"
#include "strix/serve/deployment.hpp"
#include "strix/device_allocation_error.hpp"
#include "strix/env_flags.hpp"
#include "strix/spec/verify/pair_round.hpp"

#include "strix/pair/lockstep.hpp"
#include "strix/profile/decline.hpp"
#include "strix/session/checkpoint_io.hpp"
#include "strix/session/kv.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdio>
#include <deque>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>

namespace strix::serve {
namespace {

// Control block layout (32-bit words).
constexpr std::uint32_t kMagic = 0x53524335U;  // "SRC5" (SRC4 + lane file failure feedback, prune, discard)
enum Word : std::uint32_t {
    kWMagic = 0, kWOp, kWRoundLo, kWRoundHi, kWAckLo, kWAckHi, kWRank, kWArg, kWFlag,
    kWRecords,       // deferred commit / release records
    kWDeferred,      // words of the deferred section (it leads the payload)
    kWPayload,       // payload words: deferred section, then the call's body
    kWInline,        // first inline payload word
};
constexpr std::uint32_t kInlineWords = kReplicaBlockWords - kWInline;
// Rank 1's block (op kOpNone) reports its lane state table in the words rank 0's block uses for the call: what it
// holds, the handles it gave up to stay within the announced budget (rank 0 then declines their restore before it
// installs anything), and whether it declined the install of the message before. A rank 1 without a table sends
// zeros, which read as "nothing to report".
enum FeedbackWord : std::uint32_t {
    kFHandles = kWArg,       // handles listed from kWInline (two words each)
    kFFlags = kWFlag,        // kFbMore | kFbRefused | kFbSaveFailed | kFbLoadFailed
    kFBytesLo = kWRecords,   // bytes of the shares rank 1 holds under the budget
    kFBytesHi = kWDeferred,
    kFEntries = kWPayload,   // shares rank 1 holds
};
constexpr std::uint32_t kFbMore = 1U;        // more given-up handles follow in the next block
constexpr std::uint32_t kFbRefused = 2U;     // rank 1 declined the lane state install of the message before
constexpr std::uint32_t kFbSaveFailed = 4U;  // rank 1 failed to write its lane state share of the message before
constexpr std::uint32_t kFbLoadFailed = 8U;  // rank 1 failed to read its lane state share of the message before
constexpr std::uint32_t kFeedbackHandles = kInlineWords / 2U;
// Verify group rows word: the rows, and the group's score-read flag (CohortGroup::reads_scores) in the high bit.
constexpr std::uint32_t kGroupRead = 0x80000000U;

enum Op : std::uint32_t {
    kOpNone = 0, kOpPrefill = 1, kOpVerify = 2, kOpFlush = 3, kOpStop = 4, kOpPrefillGroup = 5,
    kOpLogits = 6,   // collective_reads: read_final_logits(arg)
    kOpPropose = 7,  // collective_reads: propose(arg, room = flag); sampled lanes include proposal state
    kOpSample = 8,   // collective_reads: sample_final(arg, sampler, position); body = sample_words()
    kOpPrefillScoped = 9,  // prefill_scoped(arg, tokens, flag, prompt_tokens); body = prompt_tokens lo, hi, tokens
    kOpProposeRound = 10,  // collective_reads: propose_round(arg entries); body = proposal_words() per entry
    kOpSampleRound = 11,   // collective_reads: sample_round(arg entries); body = lane + sample_words() per entry
    kOpRowLogits = 12,     // collective_reads: read_row_logits(arg, row = flag)
    kOpSampleRow = 13,     // collective_reads: sample_row(arg, row = flag, sampler, position); body = sample_words()
    // verify_with_prompts(members, groups, tokens): arg groups, flag members; body = lane, rows per group, then lane,
    // first/final flags, rows per member, then the members' tokens, then the verify tokens
    kOpVerifyPrompts = 14,
    // prefill_request(arg, tokens, scope) of a stepping backend (CohortBackend::prompt_steps): flag = kReq* bits; body =
    // prompt_rows lo, hi, positions lo, hi, live_lanes, the piece's tokens, then (kReqAttached) the lane's whole prompt
    kOpPrefillRequest = 15,
    kOpHandoff = 16,  // arg = ClusterOwnership, followed by its control votes
    kOpDetachedPing = 17,
    // collective_window_samples: sample_window(arg, sampler, position, flag rows); body = sample_words()
    kOpSampleWindow = 18,
    kOpLast = kOpSampleWindow,
};
// Variable records: [kind, n, n words]. Commit: accept[]. Capture: lane, committed[]. Restore: lane, rows, prompt[0, rows]
// (prompt[0, rows) when the whole prompt was restored).
// Bind: lane, id lo, id hi, traits[]. Control: words[].
// Lane state (CohortBackend::capture_lane / restore_lane): capture = lane, rows lo, rows hi, purpose, handle lo, handle
// hi; restore = lane, rows lo, rows hi, handle lo, handle hi; drop = handle lo, handle hi.
enum Record : std::uint32_t {
    kRecCommit = 1, kRecRelease = 2, kRecCapture = 3, kRecRestore = 4, kRecBind = 5, kRecControl = 6,
    kRecLaneCapture = 7, kRecLaneRestore = 8, kRecLaneDrop = 9,
    // lane state files: handle lo, handle hi, path bytes, path packed 4 bytes per word (little-endian)
    kRecLaneSave = 10, kRecLaneLoad = 11, kRecDiscardVerify = 12, kRecSelectedCommit = 13,
    // rank 0's lane state budget (ReplicaOptions::lane_state_budget_bytes) for rank 1's shares: bytes lo, bytes hi.
    // Sent once, before any lane state record, and only when a budget is set.
    kRecLaneBudget = 14,
    // sibling generation cleanup after rank 0 publishes a generation: path = directory + "/gen-" + keep_generation
    kRecLanePrune = 15,
    // best-effort peer generation discard (abandoned save or corrupt root cleanup):
    // handle == 1: remove single generation dir at path (directory + "/gen-" + generation) and parent if empty
    // handle == 0: remove all gen-* subdirs inside path (directory) and path if empty
    kRecLaneDiscard = 16,
    // lane fork: src, dst, rows lo, rows hi
    kRecLaneFork = 17
};
constexpr std::uint32_t kReqFirst = 1U, kReqFinal = 2U, kReqAttached = 4U, kReqPrompt = 8U, kReqCheckpoint = 16U;
constexpr std::size_t kReqHeadWords = 5U;
constexpr std::uint32_t kLaneCaptureWords = 6U, kLaneRestoreWords = 5U, kLaneDropWords = 2U, kLaneBudgetWords = 2U,
                        kLaneForkWords = 4U;

using Block = std::array<std::uint32_t, kReplicaBlockWords>;

std::uint32_t lo(std::uint64_t v) { return static_cast<std::uint32_t>(v & 0xffffffffU); }
std::uint32_t hi(std::uint64_t v) { return static_cast<std::uint32_t>(v >> 32U); }
std::uint64_t join(std::uint32_t l, std::uint32_t h) { return (std::uint64_t{h} << 32U) | l; }

pair::LockstepHeader header_for(std::uint64_t round, std::uint32_t rank) {
    return {round, round == 0 ? pair::kNoRound : round - 1U, rank};
}

void put_header(Block& b, const pair::LockstepHeader& h, std::uint32_t op) {
    b.fill(0U);
    b[kWMagic] = kMagic;
    b[kWOp] = op;
    b[kWRoundLo] = lo(h.round);
    b[kWRoundHi] = hi(h.round);
    b[kWAckLo] = lo(h.ack_round);
    b[kWAckHi] = hi(h.ack_round);
    b[kWRank] = h.rank;
}

pair::LockstepHeader get_header(const Block& b) {
    if (b[kWMagic] != kMagic) throw pair::ProtocolError("cohort replica: bad control block magic");
    return {join(b[kWRoundLo], b[kWRoundHi]), join(b[kWAckLo], b[kWAckHi]), b[kWRank]};
}

std::uint32_t words_of(std::size_t n, const char* what) {
    if (n > std::numeric_limits<std::uint32_t>::max())
        throw std::length_error(std::string("cohort replica: ") + what + " exceeds 2^32 words");
    return static_cast<std::uint32_t>(n);
}

constexpr std::size_t kProposalWords = 8U;
std::array<std::uint32_t, kProposalWords> proposal_words(const CohortProposal& p) {
    return {p.lane, p.room, lo(p.generation), hi(p.generation), lo(p.position), hi(p.position), p.pending,
            static_cast<std::uint32_t>(p.output)};
}
CohortProposal proposal_of(std::span<const std::uint32_t> w) {
    if (w.size() != kProposalWords || w[7] > static_cast<std::uint32_t>(CohortOutput::sampled))
        throw pair::ProtocolError("cohort replica: bad proposal state");
    return {w[0], w[1], join(w[2], w[3]), join(w[4], w[5]), w[6], static_cast<CohortOutput>(w[7])};
}

// sample_final body: position (2 words), the sampler's policy (6) and options (5); rank 1 rebuilds an equal sampler.
constexpr std::size_t kSampleWords = 13;
std::array<std::uint32_t, kSampleWords> sample_words(const TokenSampler& sampler, std::uint64_t position) {
    const auto& p = sampler.policy();
    const auto& o = sampler.options();
    return {lo(position), hi(position), std::bit_cast<std::uint32_t>(p.temperature), p.top_k,
            std::bit_cast<std::uint32_t>(p.top_p), std::bit_cast<std::uint32_t>(p.min_p), lo(p.seed), hi(p.seed),
            static_cast<std::uint32_t>(o.acceptance), std::bit_cast<std::uint32_t>(o.argmax_draft_below),
            lo(o.request_identity), hi(o.request_identity), o.force_reject_row};
}
TokenSampler sampler_of(std::span<const std::uint32_t> w) {
    TokenSamplingPolicy p;
    p.temperature = std::bit_cast<float>(w[2]);
    p.top_k = w[3];
    p.top_p = std::bit_cast<float>(w[4]);
    p.min_p = std::bit_cast<float>(w[5]);
    p.seed = join(w[6], w[7]);
    TokenSamplerOptions o;
    o.acceptance = static_cast<SampledAcceptance>(w[8]);
    o.argmax_draft_below = std::bit_cast<float>(w[9]);
    o.request_identity = join(w[10], w[11]);
    o.force_reject_row = w[12];
    return TokenSampler(p, o);
}

void check_replica_link(const dist::Transport& link, std::uint32_t frame_words) {
    if (frame_words == 0U) throw std::invalid_argument("cohort replica: frame_words >= 1");
    if (!link.supports_peer_abort()) throw std::invalid_argument("cohort replica: transport requires peer cancellation");
}

void abort_link(dist::Transport& link, const char* reason) noexcept {
    try {
        link.abort(reason);
    } catch (...) {
        // Under memory pressure even building the reason string can fail. Retry without it.
        try {
            link.abort({});
        } catch (...) {  // Keep the original exception.
        }
    }
}

}  // namespace

struct ReplicatedCohort::LaneDrops {
    std::mutex mutex;
    std::vector<std::uint64_t> handles;
};

struct ReplicatedCohort::LaneShare {
    session::RankState local;
    std::uint64_t handle = 0;
    std::shared_ptr<LaneDrops> drops;
    LaneShare(session::RankState state, std::uint64_t h, std::shared_ptr<LaneDrops> d)
        : local(std::move(state)), handle(h), drops(std::move(d)) {}
    LaneShare(const LaneShare&) = delete;
    LaneShare& operator=(const LaneShare&) = delete;
    ~LaneShare() {
        try {
            const std::lock_guard<std::mutex> lock(drops->mutex);
            drops->handles.push_back(handle);
        } catch (...) {  // rank 1 keeps one stale share until it stops: memory, never a wrong restore
        }
    }
};

// Only this progress thread may exchange while detached. Pause takes the
// same lock as the exchange, so stop and rejoin cannot overlap a heartbeat.
// Pings borrow the next step header without consuming a backend round.
struct ReplicatedCohort::DetachedControl {
    dist::Transport& link;
    ClusterHandoff& owner;
    std::mutex mutex;
    std::condition_variable changed;
    std::uint64_t round = 0;
    bool active = false, stopping = false;
    std::thread thread;

    DetachedControl(dist::Transport& transport, ClusterHandoff& handoff)
        : link(transport), owner(handoff), thread([this] { progress(); }) {}
    ~DetachedControl() {
        {
            const std::lock_guard lock(mutex);
            stopping = true;
            changed.notify_one();
        }
        thread.join();
    }
    void set(bool enabled, std::uint64_t next) {
        const std::lock_guard lock(mutex);
        active = enabled;
        round = next;
        changed.notify_one();
    }
    void progress() noexcept {
        try {
            std::unique_lock lock(mutex);
            while (!stopping) {
                changed.wait(lock, [&] { return active || stopping; });
                if (stopping) break;
                if (changed.wait_for(lock, owner.heartbeat_interval()) != std::cv_status::timeout || !active) continue;
                Block out{}, in{};
                const auto mine = header_for(round, 0U);
                put_header(out, mine, kOpDetachedPing);
                link.exchange(std::as_bytes(std::span(out)), std::as_writable_bytes(std::span(in)));
                pair::check_pair(mine, get_header(in));
            }
        } catch (...) {
            owner.fail();
        }
    }
};

void bind_cohort_ownership(ReplicaOptions& options, dist::Transport& link, CohortReplicaOwner owner,
                           std::uint32_t rank, std::uint32_t slots, bool drafting, std::string_view execution) {
    if (options.handoff || options.lane_state_budget_bytes)
        throw std::invalid_argument("cohort ownership: already bound or distributed lane home enabled");
    if (owner.worker.rank != rank || owner.worker.lockstep_slots > slots ||
        (owner.worker.tier == profile::Name::standard && !owner.worker.exact) ||
        (drafting && !owner.whole_drafter))
        throw std::invalid_argument("cohort ownership: incompatible rank, width, arithmetic or local draft state");
    if (execution.empty() || !owner.endpoint.execution_identity || owner.endpoint.execution_identity() != execution ||
        !owner.endpoint.capacity_provider)
        throw std::invalid_argument("cohort ownership: worker identity and independent capacity required");

    // Validate the plan, peer failure notification and both votes' callbacks
    // before installing the endpoint. A refusal leaves the replica unbound.
    auto handoff = std::make_shared<ClusterHandoff>(rank, owner.generation, owner.resident, link, std::move(owner.hooks));
    bind_cluster_admission(owner.endpoint, std::move(owner.worker), handoff, std::move(owner.admission));
    options.handoff = std::move(handoff);
}

ReplicatedCohort::ReplicatedCohort(CohortBackend& local, dist::Transport& link, ReplicaOptions options)
    : local_(local), lane_drops_(std::make_shared<LaneDrops>()), link_(link), options_(options) {
    check_replica_link(link_, options_.frame_words);
    if (options_.handoff && (options_.handoff->rank() != 0 || !options_.handoff->bound_to(link_) ||
                             options_.lane_state_budget_bytes))
        throw std::invalid_argument("cohort replica: handoff requires rank 0 and no distributed lane home");
    if (options_.handoff) detached_ = std::make_unique<DetachedControl>(link_, *options_.handoff);
    lane_stats_.budget_bytes = options_.lane_state_budget_bytes;
    if (options_.lane_state_budget_bytes != 0U) {  // leads the first message: rank 1 bounds its table from the start
        const std::uint32_t head[kLaneBudgetWords] = {lo(options_.lane_state_budget_bytes),
                                                      hi(options_.lane_state_budget_bytes)};
        defer(kRecLaneBudget, head, {});
    }
}

ReplicatedCohort::~ReplicatedCohort() {
    if (!closed_) abort_replica("cohort replica: rank 0 ended without close()");
}

std::uint32_t ReplicatedCohort::lanes() const { return local_.lanes(); }
std::uint32_t ReplicatedCohort::rows_per_forward() const { return local_.rows_per_forward(); }
std::uint32_t ReplicatedCohort::max_positions() const { return local_.max_positions(); }
bool ReplicatedCohort::supports_final_logits() const { return local_.supports_final_logits(); }
std::span<const float> ReplicatedCohort::read_final_logits(std::uint32_t lane) {
    if (options_.collective_reads) send(kOpLogits, lane, 0U, {});
    return local_.read_final_logits(lane);
}
bool ReplicatedCohort::samples_on_device() const { return local_.samples_on_device(); }
std::uint32_t ReplicatedCohort::sample_final(std::uint32_t lane, TokenSampler& sampler, std::uint64_t position) {
    if (!options_.collective_reads || local_only() || (options_.window_scores_on_lead && selected_commit_pending()))
        return local_.sample_final(lane, sampler, position);
    send(kOpSample, lane, 0U, sample_words(sampler, position));
    try {
        return local_.sample_final(lane, sampler, position);
    } catch (const std::exception& error) {
        abort_replica(error.what());
        throw;
    } catch (...) {
        abort_replica("cohort replica: rank 0 sample failed");
        throw;
    }
}
bool ReplicatedCohort::samples_in_round() const { return local_.samples_in_round(); }
bool ReplicatedCohort::samples_windows_in_round() const {
    return (!options_.collective_reads || options_.window_scores_on_lead) && local_.samples_windows_in_round();
}
bool ReplicatedCohort::samples_rejection_windows() const {
    return (!options_.collective_reads || options_.window_scores_on_lead) && local_.samples_rejection_windows();
}
void ReplicatedCohort::sample_windows(std::span<CohortSampleWindow> windows) {
    if (samples_windows_in_round()) local_.sample_windows(windows);
}
bool ReplicatedCohort::reads_window_rows() const { return local_.reads_window_rows(); }
bool ReplicatedCohort::reads_mixed_window_rows() const { return local_.reads_mixed_window_rows(); }
std::uint32_t ReplicatedCohort::max_scored_verify_rows() const { return local_.max_scored_verify_rows(); }
std::span<const float> ReplicatedCohort::read_row_logits(std::uint32_t lane, std::uint32_t row) {
    if (options_.collective_reads && !(options_.window_scores_on_lead && selected_commit_pending()))
        send(kOpRowLogits, lane, row, {});
    return local_.read_row_logits(lane, row);
}
std::uint32_t ReplicatedCohort::sample_row(std::uint32_t lane, std::uint32_t row, TokenSampler& sampler,
                                           std::uint64_t position) {
    if (options_.collective_reads && !local_only() && !(options_.window_scores_on_lead && selected_commit_pending()))
        send(kOpSampleRow, lane, row, sample_words(sampler, position));
    return local_.sample_row(lane, row, sampler, position);
}
bool ReplicatedCohort::supports_lane_fork() const { return local_.supports_lane_fork(); }
bool ReplicatedCohort::fork_lane_from(std::uint32_t src, std::uint32_t dst, std::uint64_t rows) {
    check_open();
    if (local_only()) return local_.fork_lane_from(src, dst, rows);
    if (!local_.fork_lane_from(src, dst, rows)) return false;  // nothing sent: both ranks' dst lanes untouched
    const std::uint32_t head[kLaneForkWords] = {src, dst, lo(rows), hi(rows)};
    defer(kRecLaneFork, head, {});
    // Rank 1 forks its dst lane now and reports any refusal in the next block (two-flush handshake
    // matching restore_lane so both ranks agree before the next forward).
    peer_refused_ = false;
    send(kOpFlush, 0U, 0U, {});
    send(kOpFlush, 0U, 0U, {});
    if (!peer_refused_) return true;
    // Rank 1 declined the fork (its dst lane is untouched). Reset rank 0's dst lane cleanly
    // (release + rebind, replayed on rank 1) so both ranks fall back to cold prefill in lockstep.
    peer_refused_ = false;
    Bind bound;
    if (dst < binds_.size()) bound = binds_[dst];
    release(dst);
    if (bound.bound) bind_lane(dst, bound.request_id, bound.traits);
    if (bound.sampler) bind_sampler(dst, bound.sampler);
    if (bound.score_selection) bind_score_selection(dst);
    return false;
}
// A window's rows in one native call. Without collective_reads the base contract stands (no window call: the rows are
// decided one sample_row each). With collective_reads the call is offered only to a binding that asked for it
// (collective_window_samples): rank 1 then makes the same call, as it does for sample_row, so both ranks enter the one
// gather and the one publish of the window. A backend that declines returns false on both ranks and runs no engine work.
bool ReplicatedCohort::sample_window(std::uint32_t lane, TokenSampler& sampler, std::uint64_t position,
                                     std::span<std::uint32_t> picks) {
    if (!options_.collective_reads || !options_.collective_window_samples) return false;
    if (!local_only() && !(options_.window_scores_on_lead && selected_commit_pending()))
        send(kOpSampleWindow, lane, words_of(picks.size(), "window rows"), sample_words(sampler, position));
    return local_.sample_window(lane, sampler, position, picks);
}
void ReplicatedCohort::sample_round(std::span<CohortSample> lanes) {
    if (options_.collective_reads && !local_only()) {
        body_.clear();
        for (const auto& s : lanes) {
            if (s.sampler == nullptr) throw std::logic_error("cohort replica: a round sample without its sampler");
            body_.push_back(s.lane);
            const auto w = sample_words(*s.sampler, s.position);
            body_.insert(body_.end(), w.begin(), w.end());
        }
        send(kOpSampleRound, words_of(lanes.size(), "samples"), 0U, body_);
    }
    local_.sample_round(lanes);
}
bool ReplicatedCohort::prefill_emits_first() const { return local_.prefill_emits_first(); }
std::uint32_t ReplicatedCohort::prefill_top(std::uint32_t lane) { return local_.prefill_top(lane); }
std::uint32_t ReplicatedCohort::max_window(std::uint32_t lane) const { return local_.max_window(lane); }

void ReplicatedCohort::abort_replica(const char* reason) noexcept {
    closed_ = true;
    aborted_ = true;
    if (options_.handoff) options_.handoff->fail();
    abort_link(link_, reason);
}

template<class Call>
void ReplicatedCohort::run_published(Call&& local, const char* reason) {
    try {
        local();
    } catch (const std::exception& error) {
        abort_replica(error.what());
        throw;
    } catch (...) {
        abort_replica(reason);
        throw;
    }
}

void ReplicatedCohort::check_open() const {
    if (aborted_ || (options_.handoff && options_.handoff->ownership() == ClusterOwnership::failed))
        throw std::runtime_error("cohort replica: link aborted by an earlier failure");
    if (closed_) throw std::logic_error("cohort replica: call after close()");
}

bool ReplicatedCohort::local_only() const noexcept {
    return options_.handoff && options_.handoff->ownership() == ClusterOwnership::local;
}

void ReplicatedCohort::bind_handoff(CohortSessionHooks& hooks, GenerationQueue& queue) {
    if (!options_.handoff || hooks.ownership_pending || hooks.service_ownership)
        throw std::invalid_argument("cohort replica: missing or duplicate ownership binding");
    options_.handoff->set_owner_wake([&queue] { queue.wake_control(); });
    hooks.ownership_pending = [this] { return options_.handoff->pending(); };
    hooks.service_ownership = [this](std::uint32_t live) {
        options_.handoff->service([&](ClusterOwnership target) { return handoff(target, live); });
    };
}

bool ReplicatedCohort::handoff(ClusterOwnership target, std::uint32_t live) {
    check_open();
    if (!options_.handoff) throw std::logic_error("cohort replica: ownership change unbound");
    if (target != ClusterOwnership::joint && target != ClusterOwnership::local)
        throw std::invalid_argument("cohort replica: invalid ownership");
    if (target == options_.handoff->ownership()) return true;
    if (live > 1 && !options_.handoff->supports_multi_lane()) return false;
    detached_->set(false, round_);
    send(kOpHandoff, static_cast<std::uint32_t>(target), 0U, {});
    bool changed = false;
    run_published([&] {
        changed = options_.handoff->transition(target, [this](auto out, auto in) { link_.exchange(out, in); }, live);
    }, "cohort replica: ownership transition failed");
    if (local_only()) detached_->set(true, round_);
    return changed;
}

void ReplicatedCohort::send(std::uint32_t op, std::uint32_t arg, std::uint32_t flag, std::span<const std::uint32_t> body) {
    check_open();
    if (local_only() && op != kOpStop && op != kOpHandoff) return;
    defer_drops();
    try {
        const std::uint32_t deferred = words_of(deferred_.size(), "deferred records");
        const std::uint32_t payload = words_of(deferred_.size() + body.size(), "payload");
        const auto mine = header_for(round_, 0U);
        Block out{}, in{};
        put_header(out, mine, op);
        out[kWArg] = arg;
        out[kWFlag] = flag;
        out[kWRecords] = deferred_records_;
        out[kWDeferred] = deferred;
        out[kWPayload] = payload;
        // Payload word i is deferred_[i] for i < deferred, else body[i - deferred].
        const auto word = [&](std::size_t i) { return i < deferred_.size() ? deferred_[i] : body[i - deferred_.size()]; };
        const std::size_t inline_n = std::min<std::size_t>(payload, kInlineWords);
        for (std::size_t i = 0; i < inline_n; ++i) out[kWInline + i] = word(i);
        link_.exchange(std::as_bytes(std::span(out)), std::as_writable_bytes(std::span(in)));
        const auto peer = get_header(in);
        pair::check_pair(mine, peer);
        absorb_lane_feedback(in);
        std::vector<std::uint32_t> frame;
        for (std::size_t at = inline_n; at < payload;) {
            const std::size_t n = std::min<std::size_t>(payload - at, options_.frame_words);
            frame.resize(n);
            for (std::size_t i = 0; i < n; ++i) frame[i] = word(at + i);
            link_.send(std::as_bytes(std::span(frame)));
            at += n;
        }
    } catch (const std::exception& error) {
        abort_replica(error.what());
        throw;
    } catch (...) {
        abort_replica("");
        throw;
    }
    deferred_.clear();
    deferred_records_ = 0;
    if (lane_records_deferred_) {  // rank 1 applies them in this round and reports in the block of the next one
        lane_records_deferred_ = false;
        lane_feedback_due_ = true;
        lane_feedback_round_ = round_ + 1U;
    }
    ++round_;
}

// Rank 1's report in its block of this round: everything it applied through the round before.
void ReplicatedCohort::absorb_lane_feedback(std::span<const std::uint32_t> in) {
    const std::uint32_t handles = in[kFHandles], flags = in[kFFlags];
    if (handles > kFeedbackHandles || (flags & ~(kFbMore | kFbRefused | kFbSaveFailed | kFbLoadFailed)) != 0U)
        throw pair::ProtocolError("cohort replica: bad lane state report from rank 1");
    const bool load_failed = (flags & kFbLoadFailed) != 0U;
    for (std::uint32_t i = 0; i < handles; ++i) {
        const std::uint64_t handle = join(in[kWInline + 2U * i], in[kWInline + 2U * i + 1U]);
        // a share rank 0 already dropped needs no mark (handles are never reused)
        if (lane_live_.count(handle) != 0U && peer_absent_.insert(handle).second &&
            !(load_failed && handle == loading_lane_handle_))
            ++lane_stats_.peer_evicted;
    }
    peer_more_ = (flags & kFbMore) != 0U;
    if ((flags & kFbRefused) != 0U) peer_refused_ = true;
    if ((flags & kFbSaveFailed) != 0U) peer_save_failed_ = true;
    if (load_failed) peer_load_failed_ = true;
    lane_stats_.peer_bytes = join(in[kFBytesLo], in[kFBytesHi]);
    lane_stats_.peer_entries = in[kFEntries];
    if (lane_feedback_due_ && round_ >= lane_feedback_round_ && !peer_more_) lane_feedback_due_ = false;
}

// Whether rank 1 still holds its share of `handle`. Rank 1 gives a share up to stay within the announced budget or
// when a disk load fails; with a budget set, flush pending feedback so the marks are complete before deciding.
bool ReplicatedCohort::peer_holds_lane_state(std::uint64_t handle) {
    if (options_.lane_state_budget_bytes != 0U) {
        while (lane_records_deferred_ || lane_feedback_due_) send(kOpFlush, 0U, 0U, {});
    }
    return peer_absent_.count(handle) == 0U;
}

ReplicaLaneStats ReplicatedCohort::lane_state_stats() const noexcept { return lane_stats_; }

void ReplicatedCohort::prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
    send(kOpPrefill, lane, first ? 1U : 0U, tokens);
    run_published([&] { local_.prefill(lane, tokens, first); }, "cohort replica: rank 0 prefill failed");
}

// The whole prompt's length travels with the slice: a backend whose prefill route depends on it (prefill_scoped) runs
// the same route on both ranks.
void ReplicatedCohort::prefill_scoped(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                                      std::uint64_t prompt_tokens) {
    if (local_only()) check_open();
    else {
        body_.assign({lo(prompt_tokens), hi(prompt_tokens)});
        body_.insert(body_.end(), tokens.begin(), tokens.end());
        send(kOpPrefillScoped, lane, first ? 1U : 0U, body_);
    }
    run_published([&] { local_.prefill_scoped(lane, tokens, first, prompt_tokens); },
                  "cohort replica: rank 0 prefill failed");
}

// Prompt cuts and the batch verify rectangle are rank 0 queries: rank 1 runs the calls rank 0 makes, cut where rank 0
// cut them, so both ranks read the same rows.
std::uint32_t ReplicatedCohort::prompt_tail_rows() const { return local_.prompt_tail_rows(); }
PromptPieceRule ReplicatedCohort::prompt_piece_rule() const { return local_.prompt_piece_rule(); }
std::uint64_t ReplicatedCohort::prompt_call_chunk(std::uint64_t rows) const { return local_.prompt_call_chunk(rows); }
std::uint32_t ReplicatedCohort::max_batch_verify_rows() const { return local_.max_batch_verify_rows(); }

void ReplicatedCohort::verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                              std::span<std::uint32_t> top) {
    if (local_only()) {
        check_open();
        return run_published([&] { local_.verify(groups, tokens, top); }, "cohort replica: rank 0 verify failed");
    }
    std::uint64_t rows = 0;
    body_.clear();
    body_.reserve(2U * groups.size() + tokens.size());
    for (const auto& g : groups) {
        if (g.rows >= kGroupRead) throw std::invalid_argument("cohort replica: verify group rows out of range");
        body_.push_back(g.lane);
        body_.push_back(g.rows | (g.reads_scores ? kGroupRead : 0U));  // the score-read flag rides with the rows
        rows += g.rows;
    }
    if (rows != tokens.size() || top.size() != tokens.size())
        throw std::invalid_argument("cohort replica: verify rows, tokens and top disagree");
    body_.insert(body_.end(), tokens.begin(), tokens.end());
    // The verify frame carries each group's score-read flag: both ranks run the scheduler's groups as they are (a
    // greedy lane with no score consumer may take a pick-only or windowed route on both). Finish any group allocation
    // before rank 1 can start.
    read_groups_.assign(groups.begin(), groups.end());
    const auto live = groups.empty() ? 0U : groups.front().live_lanes;
    if (live != 0U && (live < groups.size() || live > local_.lanes()))
        throw std::invalid_argument("cohort replica: invalid verify live width");
    send(kOpVerify, words_of(groups.size(), "groups"), live, body_);
    run_published([&] { local_.verify(read_groups_, tokens, top); }, "cohort replica: rank 0 verify failed");
}

ForwardPromptRows ReplicatedCohort::forward_prompt_rows() const { return local_.forward_prompt_rows(); }

void ReplicatedCohort::verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                                           std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) {
    if (prompts.empty()) {
        if (!groups.empty()) verify(groups, tokens, top);
        return;
    }
    if (local_only()) {
        check_open();
        return run_published([&] { local_.verify_with_prompts(prompts, groups, tokens, top); },
                             "cohort replica: rank 0 verify failed");
    }
    if (local_.phase_program().enabled) {
        run_phase_programs(prompts, groups, tokens, top);  // replicated prefill_scoped calls, then a replicated verify
        return;
    }
    std::uint64_t rows = 0;
    body_.clear();
    for (const auto& g : groups) {
        body_.push_back(g.lane);
        body_.push_back(g.rows);
        rows += g.rows;
    }
    if (rows != tokens.size() || top.size() != tokens.size())
        throw std::invalid_argument("cohort replica: verify rows, tokens and top disagree");
    const bool chunked = local_.forward_prompt_rows().co_forward_rows != 0U;
    for (const auto& m : prompts) {
        body_.push_back(m.lane);
        body_.push_back((m.first ? 1U : 0U) | (chunked && !m.final ? 2U : 0U));
        body_.push_back(words_of(m.tokens.size(), "prompt member"));
    }
    for (const auto& m : prompts) body_.insert(body_.end(), m.tokens.begin(), m.tokens.end());
    body_.insert(body_.end(), tokens.begin(), tokens.end());
    read_groups_.assign(groups.begin(), groups.end());  // as verify: both ranks run every group as read
    for (auto& g : read_groups_) g.reads_scores = true;
    send(kOpVerifyPrompts, words_of(groups.size(), "groups"), words_of(prompts.size(), "prompt members"), body_);
    run_published([&] { local_.verify_with_prompts(prompts, read_groups_, tokens, top); },
                  "cohort replica: rank 0 verify failed");
}

void ReplicatedCohort::commit(std::span<const std::uint32_t> accept) {
    check_open();
    if (local_only()) return local_.commit(accept);
    if (options_.local_ops) local_.commit(accept);
    deferred_.push_back(kRecCommit);
    deferred_.push_back(words_of(accept.size(), "commit"));
    deferred_.insert(deferred_.end(), accept.begin(), accept.end());
    ++deferred_records_;
    if (!options_.local_ops) {
        send(kOpFlush, 0U, 0U, {});
        local_.commit(accept);
    }
}

void ReplicatedCohort::commit_selected(std::span<const std::uint32_t> keep,
                                      std::span<const std::uint32_t> terminal) {
    check_open();
    if (keep.empty() || keep.size() != terminal.size())
        throw std::invalid_argument("cohort replica: one selected token per kept count");
    if (local_only()) return local_.commit_selected(keep, terminal);
    deferred_.reserve(deferred_.size() + 2U + keep.size() + terminal.size());
    if (options_.local_ops) local_.commit_selected(keep, terminal);
    defer(kRecSelectedCommit, keep, terminal);
    if (!options_.local_ops) {
        send(kOpFlush, 0U, 0U, {});
        local_.commit_selected(keep, terminal);
    }
}

void ReplicatedCohort::discard_verify() {
    if (aborted_ || closed_) {
        local_.discard_verify();
        return;
    }
    if (options_.local_ops) local_.discard_verify();
    defer(kRecDiscardVerify, {}, {});
    if (!options_.local_ops) {
        send(kOpFlush, 0U, 0U, {});
        local_.discard_verify();
    }
}

void ReplicatedCohort::defer(std::uint32_t kind, std::span<const std::uint32_t> head, std::span<const std::uint32_t> body) {
    if (local_only()) return;
    deferred_.push_back(kind);
    deferred_.push_back(words_of(head.size() + body.size(), "record"));
    deferred_.insert(deferred_.end(), head.begin(), head.end());
    deferred_.insert(deferred_.end(), body.begin(), body.end());
    ++deferred_records_;
}

void ReplicatedCohort::defer_drops() {
    std::vector<std::uint64_t> handles;
    {
        const std::lock_guard<std::mutex> lock(lane_drops_->mutex);
        handles.swap(lane_drops_->handles);
    }
    for (const auto h : handles) {
        const std::uint32_t head[kLaneDropWords] = {lo(h), hi(h)};
        defer(kRecLaneDrop, head, {});
        lane_live_.erase(h);
        peer_absent_.erase(h);
    }
}

bool ReplicatedCohort::lane_state_supported() const { return !options_.handoff && local_.lane_state_supported(); }

namespace {
std::vector<std::uint32_t> path_words(std::uint64_t handle, const std::string& path) {
    std::vector<std::uint32_t> w{lo(handle), hi(handle), static_cast<std::uint32_t>(path.size())};
    if (path.size() > 4096U) throw std::invalid_argument("cohort replica: lane state path longer than 4096 bytes");
    for (std::size_t i = 0; i < path.size(); i += 4U) {
        std::uint32_t v = 0;
        for (std::size_t b = 0; b < 4U && i + b < path.size(); ++b)
            v |= static_cast<std::uint32_t>(static_cast<unsigned char>(path[i + b])) << (8U * b);
        w.push_back(v);
    }
    return w;
}
std::string words_path(std::span<const std::uint32_t> r) {  // r = the record's words after [kind, n]
    std::string path(r[2], ' ');
    for (std::size_t i = 0; i < path.size(); ++i)
        path[i] = static_cast<char>((r[3U + i / 4U] >> (8U * (i % 4U))) & 0xFFU);
    return path;
}
bool is_generation_dir_name(std::string_view name) noexcept {
    constexpr std::string_view kPrefix = "gen-";
    constexpr std::size_t kHexChars = 16U;
    if (name.size() != kPrefix.size() + kHexChars || name.compare(0U, kPrefix.size(), kPrefix) != 0) return false;
    return std::ranges::all_of(name.substr(kPrefix.size()), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}
} // namespace

bool ReplicatedCohort::lane_state_files() const { return !options_.handoff && local_.lane_state_files(); }

void ReplicatedCohort::save_lane_state(const session::RankState& state, const std::string& file) {
    (void)save_lane_state_digested(state, file);
}

std::optional<std::vector<CohortBackend::LaneStateFileDigest>> ReplicatedCohort::save_lane_state_digested(
    const session::RankState& state, const std::string& file) {
    check_open();
    if (options_.handoff) throw std::logic_error("cohort replica: no dual-role lane home");
    const auto* share = static_cast<const LaneShare*>(state.owner.get());
    if (share == nullptr || share->drops != lane_drops_)
        throw std::logic_error("cohort replica: save_lane_state of a state this cohort did not capture");
    // not offered (the contract's throw) when rank 1 gave its share up: half a state on disk could never be loaded
    if (!peer_holds_lane_state(share->handle))
        throw std::runtime_error("cohort replica: rank 1 no longer holds its share of this lane state");
    auto local_digests = local_.save_lane_state_digested(share->local, file + ".r0");
    const auto words = path_words(share->handle, file);
    defer(kRecLaneSave, words, {});
    // The caller publishes the saved turn when this returns, so rank 1's share must be complete by then: the first
    // message delivers the record, and rank 1 answers the second only after it applied it. A rank 1 disk failure is
    // reported in its feedback block so rank 0 throws without publishing the manifest and the pair stays alive.
    if (!local_only()) {
        peer_save_failed_ = false;
        send(kOpFlush, 0U, 0U, {});
        send(kOpFlush, 0U, 0U, {});
        if (peer_save_failed_) {
            peer_save_failed_ = false;
            throw std::runtime_error("cohort replica: rank 1 failed to write its lane state share");
        }
    }
    return local_digests;
}

std::vector<std::string> ReplicatedCohort::lane_state_local_files(const std::string& file) const {
    return local_.lane_state_local_files(file + ".r0");
}

void ReplicatedCohort::prune_lane_state_generations(const std::string& directory, std::string_view keep_generation) {
    if (aborted_ || closed_ || local_only() || options_.handoff) return;
    const std::string keep_name = "gen-" + std::string(keep_generation);
    if (directory.empty() || !is_generation_dir_name(keep_name)) return;
    const std::string keep_path = directory + "/" + keep_name;
    if (keep_path.size() > 4096U) return;
    const auto words = path_words(0U, keep_path);
    defer(kRecLanePrune, words, {});
    send(kOpFlush, 0U, 0U, {});
}

void ReplicatedCohort::discard_lane_state_generation(const std::string& directory, std::string_view generation) {
    if (aborted_ || closed_ || local_only() || options_.handoff || directory.empty()) return;
    if (generation.empty()) {
        if (directory.size() > 4096U) return;
        const auto words = path_words(0U, directory);
        defer(kRecLaneDiscard, words, {});
        send(kOpFlush, 0U, 0U, {});
        return;
    }
    const std::string target_name = "gen-" + std::string(generation);
    if (!is_generation_dir_name(target_name)) return;
    const std::string target_path = directory + "/" + target_name;
    if (target_path.size() > 4096U) return;
    const auto words = path_words(1U, target_path);
    defer(kRecLaneDiscard, words, {});
    send(kOpFlush, 0U, 0U, {});
}

session::RankState ReplicatedCohort::load_lane_state(const std::string& file) {
    check_open();
    if (options_.handoff) throw std::logic_error("cohort replica: no dual-role lane home");
    auto mine = local_.load_lane_state(file + ".r0");
    const std::uint64_t handle = ++next_lane_handle_;
    const auto words = path_words(handle, file);
    defer(kRecLaneLoad, words, {});
    lane_live_.insert(handle);
    lane_records_deferred_ = true;
    const std::uint64_t bytes = mine.bytes;
    session::RankState out{std::make_shared<const LaneShare>(std::move(mine), handle, lane_drops_), bytes};
    if (!local_only()) {
        struct ClearLoading {
            std::uint64_t& slot;
            ~ClearLoading() { slot = 0U; }
        } clear_loading{loading_lane_handle_};
        loading_lane_handle_ = handle;
        peer_load_failed_ = false;
        send(kOpFlush, 0U, 0U, {});
        send(kOpFlush, 0U, 0U, {});
        if (peer_load_failed_) {
            peer_load_failed_ = false;
            throw std::runtime_error("cohort replica: rank 1 cannot read its lane state share");
        }
    }
    return out;
}

bool ReplicatedCohort::load_lane_state_verified(
    const std::string& file, std::span<const LaneStateFileDigest> expected, session::RankState& out) {
    check_open();
    if (options_.handoff) throw std::logic_error("cohort replica: no dual-role lane home");
    session::RankState mine;
    if (!local_.load_lane_state_verified(file + ".r0", expected, mine)) return false;
    const std::uint64_t handle = ++next_lane_handle_;
    const auto words = path_words(handle, file);
    defer(kRecLaneLoad, words, {});
    lane_live_.insert(handle);
    lane_records_deferred_ = true;
    const std::uint64_t bytes = mine.bytes;
    session::RankState result{std::make_shared<const LaneShare>(std::move(mine), handle, lane_drops_), bytes};
    if (!local_only()) {
        struct ClearLoading {
            std::uint64_t& slot;
            ~ClearLoading() { slot = 0U; }
        } clear_loading{loading_lane_handle_};
        loading_lane_handle_ = handle;
        peer_load_failed_ = false;
        send(kOpFlush, 0U, 0U, {});
        send(kOpFlush, 0U, 0U, {});
        if (peer_load_failed_) {
            peer_load_failed_ = false;
            throw std::runtime_error("cohort replica: rank 1 cannot read its lane state share");
        }
    }
    out = std::move(result);
    return true;
}
bool ReplicatedCohort::decode_rows_reusable() const { return local_.decode_rows_reusable(); }

std::uint64_t ReplicatedCohort::lane_prefill_rows(const session::RankState& state) const {
    // Rank 0 bounds the candidate. The existing restore protocol still requires
    // rank 1 to accept its own share before either rank can reuse it.
    const auto* share = static_cast<const LaneShare*>(state.owner.get());
    if (options_.handoff || share == nullptr || share->drops != lane_drops_) return 0U;
    return local_.lane_prefill_rows(share->local);
}

session::RankState ReplicatedCohort::capture_lane(std::uint32_t lane, std::uint64_t rows, LaneStatePurpose purpose) {
    check_open();
    if (options_.handoff) return {};
    const std::uint64_t handle = ++next_lane_handle_;
    const std::uint32_t head[kLaneCaptureWords] = {lane, lo(rows), hi(rows), static_cast<std::uint32_t>(purpose),
                                                   lo(handle), hi(handle)};
    session::RankState mine;
    if (options_.local_ops) {
        mine = local_.capture_lane(lane, rows, purpose);
        defer(kRecLaneCapture, head, {});
        lane_records_deferred_ = true;
    } else {  // an engine whose capture talks to the other rank: rank 1 enters it with rank 0
        defer(kRecLaneCapture, head, {});
        lane_records_deferred_ = true;
        send(kOpFlush, 0U, 0U, {});
        try {
            mine = local_.capture_lane(lane, rows, purpose);
        } catch (...) {
            const std::lock_guard<std::mutex> lock(lane_drops_->mutex);
            lane_drops_->handles.push_back(handle);  // rank 1's share goes with the next message
            throw;
        }
    }
    const std::uint64_t bytes = mine.bytes;
    lane_live_.insert(handle);
    return {std::make_shared<const LaneShare>(std::move(mine), handle, lane_drops_), bytes};
}

bool ReplicatedCohort::restore_lane(std::uint32_t lane, const session::RankState& state, std::uint64_t rows) {
    check_open();
    if (options_.handoff) return false;
    // The home hands back only states this backend captured (CohortBackend::restore_lane contract).
    const auto* share = static_cast<const LaneShare*>(state.owner.get());
    if (share == nullptr || share->drops != lane_drops_)
        throw std::logic_error("cohort replica: restore_lane of a state this cohort did not capture");
    // Rank 1 gave its share up to stay within the budget: declined before either rank installs anything.
    if (!peer_holds_lane_state(share->handle)) {
        ++lane_stats_.declined;
        return false;
    }
    if (!local_.restore_lane(lane, share->local, rows)) return false;  // nothing sent: both lanes as they were
    const std::uint32_t head[kLaneRestoreWords] = {lane, lo(rows), hi(rows), lo(share->handle), hi(share->handle)};
    defer(kRecLaneRestore, head, {});
    // Rank 1 installs its share now and answers in its next block, so the outcome is known before the lane's next
    // row: two control messages per restored request, none per decode step.
    peer_refused_ = false;
    send(kOpFlush, 0U, 0U, {});
    send(kOpFlush, 0U, 0U, {});
    if (!peer_refused_) return true;
    // Rank 1 declined a state rank 0 installed (its lane is untouched). Rank 0's lane goes back to a fresh one the
    // documented way, release and the request's binding again, replayed on rank 1 like any other call; the caller
    // sees a declined restore and prefills from row 0 on both ranks.
    peer_refused_ = false;
    ++lane_stats_.peer_refused;
    strix::profile::record_decline(
        {"cohort-replica-lane-restore", "restore", "prefill-from-row-0", strix::profile::DeclineOrigin::backend, {},
         "cohort replica: rank 1 declined a lane state install (lane " + std::to_string(lane) +
             "); the request prefills from row 0 on both ranks"},
        std::cerr);
    Bind bound;
    if (lane < binds_.size()) bound = binds_[lane];
    release(lane);
    if (bound.bound) bind_lane(lane, bound.request_id, bound.traits);
    if (bound.sampler) bind_sampler(lane, bound.sampler);
    if (bound.score_selection) bind_score_selection(lane);
    return false;
}

std::uint64_t ReplicatedCohort::restore(std::uint32_t lane, std::span<const std::uint32_t> prompt) {
    check_open();
    if (options_.handoff) return 0;  // independent captures cannot certify both ranks after a split
    const std::uint64_t rows = local_.restore(lane, prompt);
    if (rows == 0) return 0;  // nothing restored: rank 1's lane starts with the same prefill(first = true)
    // rank 1 restores from the prompt cut after the restored rows plus the anchor, so it cannot restore more; a
    // whole-prompt restore (prefill_emits_first, rows == prompt.size()) has no anchor and sends the whole prompt
    if (rows > prompt.size()) throw std::logic_error("cohort replica: restore returned more rows than the prompt");
    const std::uint32_t head[2] = {lane, words_of(rows, "restore")};
    defer(kRecRestore, head, prompt.first(std::min(static_cast<std::size_t>(rows) + 1U, prompt.size())));
    if (!options_.local_ops) send(kOpFlush, 0U, 0U, {});
    return rows;
}

void ReplicatedCohort::capture(std::uint32_t lane, std::span<const std::uint32_t> committed) {
    check_open();
    if (options_.handoff) return;
    if (options_.local_ops) local_.capture(lane, committed);
    const std::uint32_t head[1] = {lane};
    defer(kRecCapture, head, committed);
    if (!options_.local_ops) {
        send(kOpFlush, 0U, 0U, {});
        local_.capture(lane, committed);
    }
}

void ReplicatedCohort::bind_lane(std::uint32_t lane, std::uint64_t request_id, std::span<const std::uint32_t> traits) {
    check_open();
    if (lane >= binds_.size()) binds_.resize(std::size_t{lane} + 1U);
    binds_[lane].bound = true;
    binds_[lane].request_id = request_id;
    binds_[lane].traits.assign(traits.begin(), traits.end());
    if (options_.local_ops) local_.bind_lane(lane, request_id, traits);
    const std::uint32_t head[3] = {lane, lo(request_id), hi(request_id)};
    defer(kRecBind, head, traits);
    if (!options_.local_ops) {
        send(kOpFlush, 0U, 0U, {});
        local_.bind_lane(lane, request_id, traits);
    }
}

void ReplicatedCohort::bind_sampler(std::uint32_t lane, const std::shared_ptr<TokenSampler>& sampler) {
    check_open();
    if (lane >= binds_.size()) binds_.resize(std::size_t{lane} + 1U);
    binds_[lane].sampler = sampler;
    local_.bind_sampler(lane, sampler);  // rank-local: no record, no wire word
}

void ReplicatedCohort::bind_score_selection(std::uint32_t lane) {
    check_open();
    if (lane >= binds_.size()) binds_.resize(std::size_t{lane} + 1U);
    binds_[lane].score_selection = true;
    local_.bind_score_selection(lane);
}

void ReplicatedCohort::control(std::span<const std::uint32_t> words) {
    check_open();
    if (options_.local_ops) local_.control(words);
    defer(kRecControl, {}, words);
    if (!options_.local_ops) {
        send(kOpFlush, 0U, 0U, {});
        local_.control(words);
    }
}

bool ReplicatedCohort::device_drafts() const { return local_.device_drafts(); }

void ReplicatedCohort::propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                               std::vector<double>& probability) {
    // drafts reach rank 1 as verify rows; a two-rank drafter also needs rank 1 inside the proposal itself
    // (a proposal that runs no engine work now is a rank 0 query: both ranks already hold its drafts)
    if (options_.collective_reads && !options_.local_proposals && !local_.proposal_is_local(lane, room))
        send(kOpPropose, lane, room, {});
    local_.propose(lane, room, tokens, probability);
}

void ReplicatedCohort::propose(const CohortProposal& lane, std::vector<std::uint32_t>& tokens,
                               std::vector<double>& probability) {
    if (lane.output != CohortOutput::sampled) {
        propose(lane.lane, lane.room, tokens, probability);
        return;
    }
    if (options_.collective_reads && !local_only() && !local_.proposal_is_local(lane.lane, lane.room))
        send(kOpPropose, lane.lane, lane.room, proposal_words(lane));
    local_.propose(lane, tokens, probability);
}

bool ReplicatedCohort::proposes_in_round() const { return local_.proposes_in_round(); }

bool ReplicatedCohort::proposal_is_local(std::uint32_t lane, std::uint32_t room) const {
    return local_.proposal_is_local(lane, room);
}

bool lead_owns_proposal_round(std::span<const CohortProposal> lanes) noexcept {
    return std::ranges::all_of(lanes, [](const CohortProposal& lane) {
        return spec::pair_round::slot_drafter_rank(lane.lane, 2U) == 0U;
    });
}

bool local_slot_proposal_rounds_enabled() {
    return envcfg::flag("STRIX_SERVE_LOCAL_SLOT_PROPOSALS", true, EnvFlagMatch::exact);
}

void ReplicatedCohort::propose_round(std::span<const CohortProposal> lanes) {
    if (local_.proposal_round_is_local(lanes)) return;
    // a two-rank drafter runs the round's pass on both ranks; a rank 0 drafter is a query like propose; a backend
    // without a round (the default no-op) sends nothing
    if (options_.collective_reads && !local_only() && !options_.local_proposals && local_.proposes_in_round() &&
        !(options_.local_slot_proposal_rounds && lead_owns_proposal_round(lanes))) {
        body_.clear();
        for (const auto& p : lanes) {
            const auto words = proposal_words(p);
            body_.insert(body_.end(), words.begin(), words.end());
        }
        send(kOpProposeRound, words_of(lanes.size(), "proposals"), 0U, body_);
    }
    local_.propose_round(lanes);
}

PrefillGroupCapacity ReplicatedCohort::prompt_group_capacity() const { return local_.prompt_group_capacity(); }

std::uint32_t ReplicatedCohort::prompt_route_class(std::uint64_t rows) const { return local_.prompt_route_class(rows); }

void ReplicatedCohort::prefill_group(std::span<const CohortPrompt> members) {
    if (local_only()) {
        check_open();
        return run_published([&] { local_.prefill_group(members); }, "cohort replica: rank 0 prefill failed");
    }
    body_.clear();
    for (const auto& m : members) {
        body_.push_back(m.lane);
        body_.push_back(m.first ? 1U : 0U);
        body_.push_back(words_of(m.tokens.size(), "group member"));
    }
    for (const auto& m : members) body_.insert(body_.end(), m.tokens.begin(), m.tokens.end());
    send(kOpPrefillGroup, words_of(members.size(), "group"), 0U, body_);
    run_published([&] { local_.prefill_group(members); }, "cohort replica: rank 0 prefill failed");
}

// A stepping backend plans its prefill on the whole prompt (CohortPrefillScope::prompt): the follower gets the same
// scope, the whole prompt once per pieced prompt (it keeps a copy per lane). Whole calls (first and final) and other
// backends keep prefill_scoped, so their calls and wire bytes are those of the incumbent.
void ReplicatedCohort::prefill_request(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                                       const CohortPrefillScope& scope) {
    if (local_only()) {
        check_open();
        return run_published([&] { local_.prefill_request(lane, tokens, first, scope); },
                             "cohort replica: rank 0 prefill failed");
    }
    if (!local_.prompt_steps() || (first && scope.final && !scope.checkpoint)) {
        if (scope.cancelled == nullptr) {
            prefill_scoped(lane, tokens, first, scope.prompt_rows);
            return;
        }
        // Keep the wire form of prefill_scoped on rank 1 while forwarding rank 0's local cancel signal to local_.
        body_.assign({lo(scope.prompt_rows), hi(scope.prompt_rows)});
        body_.insert(body_.end(), tokens.begin(), tokens.end());
        send(kOpPrefillScoped, lane, first ? 1U : 0U, body_);
        CohortPrefillScope local = scope;
        local.min_decode_positions = local.max_decode_positions = 0U;
        run_published([&] { local_.prefill_request(lane, tokens, first, local); },
                      "cohort replica: rank 0 prefill failed");
        return;
    }
    if (lane >= prompt_sent_.size()) prompt_sent_.resize(std::size_t{lane} + 1U, 0U);
    if (first) prompt_sent_[lane] = 0U;
    const bool with_prompt = !scope.prompt.empty();
    const bool attach = with_prompt && prompt_sent_[lane] == 0U;
    std::uint32_t flag = (first ? kReqFirst : 0U) | (scope.final ? kReqFinal : 0U) | (with_prompt ? kReqPrompt : 0U) |
                         (attach ? kReqAttached : 0U) | (scope.checkpoint ? kReqCheckpoint : 0U);
    body_.assign({lo(scope.prompt_rows), hi(scope.prompt_rows), lo(scope.positions), hi(scope.positions), scope.live_lanes});
    body_.insert(body_.end(), tokens.begin(), tokens.end());
    if (attach) body_.insert(body_.end(), scope.prompt.begin(), scope.prompt.end());
    send(kOpPrefillRequest, lane, flag, body_);
    prompt_sent_[lane] = scope.final || !with_prompt ? 0U : 1U;
    CohortPrefillScope local = scope;
    local.min_decode_positions = local.max_decode_positions = 0U;  // not on the wire: both ranks see the same scope
    run_published([&] { local_.prefill_request(lane, tokens, first, local); }, "cohort replica: rank 0 prefill failed");
}

void ReplicatedCohort::release(std::uint32_t lane) {
    if (lane < prompt_sent_.size()) prompt_sent_[lane] = 0U;
    if (lane < binds_.size()) {
        binds_[lane].bound = false;
        binds_[lane].sampler.reset();
        binds_[lane].score_selection = false;
    }
    if (aborted_ || local_only()) {  // a dead or detached peer has no matching lane
        local_.release(lane);
        return;
    }
    check_open();
    if (options_.local_ops) local_.release(lane);
    deferred_.push_back(kRecRelease);
    deferred_.push_back(lane);
    ++deferred_records_;
    if (!options_.local_ops) {
        send(kOpFlush, 0U, 0U, {});
        local_.release(lane);
    }
}

void ReplicatedCohort::keepalive() { send(kOpFlush, 0U, 1U, {}); }  // flag 1: an idle keepalive (on_keepalive)

void ReplicatedCohort::close() {
    if (aborted_) return;  // the abort already ended rank 1
    if (detached_) detached_->set(false, round_);
    send(kOpStop, 0U, 0U, {});
    if (options_.handoff) options_.handoff->close();
    closed_ = true;
}

std::uint64_t follow_cohort(CohortBackend& local, dist::Transport& link, ReplicaOptions options) {
    check_replica_link(link, options.frame_words);
    if (options.handoff && (options.handoff->rank() != 1 || !options.handoff->bound_to(link) ||
                            options.lane_state_budget_bytes))
        throw std::invalid_argument("cohort replica: follower handoff requires rank 1");
    std::uint64_t round = 0;
    Block out{}, in{};
    std::vector<std::uint32_t> payload, top;
    std::vector<CohortGroup> groups;
    std::vector<CohortPrompt> members;
    std::vector<std::uint32_t> drafts;
    std::vector<double> probability;
    std::vector<CohortProposal> proposals;
    std::vector<CohortSample> samples;
    std::vector<TokenSampler> samplers;
    std::vector<std::uint32_t> window_picks;
    // Rank 1's shares of rank 0's captured lane states. Rank 0's home decides what is kept; with a budget announced
    // (kRecLaneBudget) rank 1 also bounds the bytes of its own shares, least recently used first, and reports the
    // handles it gave up so rank 0 declines their restore. Views are borrowed reads of a live lane and are not charged.
    struct LaneEntry {
        session::RankState state;
        std::uint64_t used = 0;
        bool charged = false;
    };
    std::map<std::uint64_t, LaneEntry> lane_states;
    std::vector<std::uint64_t> lane_given_up;    // sorted handles rank 0 still names whose share went here
    std::vector<std::uint64_t> lane_report;      // given-up handles not yet in a block
    std::uint64_t lane_budget = 0, lane_bytes = 0, lane_tick = 0;
    bool lane_refused = false;                   // the install of the message before was declined here
    bool lane_save_failed = false;               // the lane file write of the message before failed here
    bool lane_load_failed = false;               // the lane file read of the message before failed here
    const auto has_given_up = [&](std::uint64_t handle) noexcept -> bool {
        return std::binary_search(lane_given_up.begin(), lane_given_up.end(), handle);
    };
    const auto erase_given_up = [&](std::uint64_t handle) noexcept -> bool {
        const auto it = std::lower_bound(lane_given_up.begin(), lane_given_up.end(), handle);
        if (it == lane_given_up.end() || *it != handle) return false;
        lane_given_up.erase(it);
        return true;
    };
    // Pre-reserve give_up storage before bad_alloc-guarded paths so recording a failure cannot itself allocate.
    const auto reserve_give_up = [&](std::size_t extra) {
        if (lane_given_up.capacity() - lane_given_up.size() < extra)
            lane_given_up.reserve(lane_given_up.size() + extra);
        if (lane_report.capacity() - lane_report.size() < extra)
            lane_report.reserve(lane_report.size() + extra);
    };
    const auto give_up = [&](std::uint64_t handle) {
        const auto it = std::lower_bound(lane_given_up.begin(), lane_given_up.end(), handle);
        if (it == lane_given_up.end() || *it != handle) lane_given_up.insert(it, handle);
        lane_report.push_back(handle);
    };
    const auto shrink_lane_states = [&](std::uint64_t keep) {
        while (lane_budget != 0U && lane_bytes > lane_budget) {
            auto victim = lane_states.end();
            for (auto it = lane_states.begin(); it != lane_states.end(); ++it)
                if (it->second.charged && it->first != keep &&
                    (victim == lane_states.end() || it->second.used < victim->second.used))
                    victim = it;
            if (victim == lane_states.end()) break;
            lane_bytes -= victim->second.state.bytes;
            give_up(victim->first);
            lane_states.erase(victim);
        }
    };
    const auto keep_lane_state = [&](std::uint64_t handle, session::RankState state, bool charged) -> bool {
        if (charged && lane_budget != 0U && state.bytes > lane_budget) {  // can never fit: not kept
            give_up(handle);
            return false;
        }
        // Reserve capacity for any evictions before mutating lane_states so shrink_lane_states cannot throw.
        reserve_give_up(lane_states.size() + 1U);
        const std::uint64_t bytes = state.bytes;
        const auto [it, inserted] = lane_states.emplace(handle, LaneEntry{std::move(state), ++lane_tick, charged});
        if (inserted && charged) lane_bytes += bytes;
        shrink_lane_states(handle);
        return true;
    };
    std::vector<std::vector<std::uint32_t>> lane_prompts;     // kOpPrefillRequest: the lanes' whole prompts
    try {
        for (;;) {
            const auto mine = header_for(round, 1U);
            put_header(out, mine, kOpNone);
            {
                const auto listed = static_cast<std::uint32_t>(std::min<std::size_t>(lane_report.size(), kFeedbackHandles));
                for (std::uint32_t i = 0; i < listed; ++i) {
                    out[kWInline + 2U * i] = lo(lane_report[i]);
                    out[kWInline + 2U * i + 1U] = hi(lane_report[i]);
                }
                if (listed != 0U) lane_report.erase(lane_report.begin(), lane_report.begin() + listed);
                out[kFHandles] = listed;
                out[kFFlags] = (lane_report.empty() ? 0U : kFbMore) | (lane_refused ? kFbRefused : 0U) |
                               (lane_save_failed ? kFbSaveFailed : 0U) | (lane_load_failed ? kFbLoadFailed : 0U);
                out[kFBytesLo] = lo(lane_bytes);
                out[kFBytesHi] = hi(lane_bytes);
                out[kFEntries] = static_cast<std::uint32_t>(std::min<std::size_t>(lane_states.size(), 0xffffffffU));
                lane_refused = false;
                lane_save_failed = false;
                lane_load_failed = false;
            }
            link.exchange(std::as_bytes(std::span(out)), std::as_writable_bytes(std::span(in)));
            pair::check_pair(mine, get_header(in));
            const std::uint32_t op = in[kWOp], words = in[kWPayload], deferred = in[kWDeferred];
            if (op < kOpPrefill || op > kOpLast) throw pair::ProtocolError("cohort replica: unknown operation");
            if (op == kOpDetachedPing) {
                if (!options.handoff || options.handoff->ownership() != ClusterOwnership::local ||
                    words || deferred || in[kWRecords] || in[kWArg] || in[kWFlag])
                    throw pair::ProtocolError("cohort replica: invalid detached heartbeat");
                continue;
            }
            if (op == kOpHandoff && (!options.handoff || in[kWArg] > 1 || in[kWFlag] || words != deferred))
                throw pair::ProtocolError("cohort replica: invalid or unbound ownership change");
            if (options.handoff && options.handoff->ownership() == ClusterOwnership::local &&
                ((op != kOpHandoff && op != kOpStop) || words))
                throw pair::ProtocolError("cohort replica: work sent to a detached peer");
            if ((op == kOpLogits || op == kOpPropose || op == kOpSample || op == kOpProposeRound ||
                 op == kOpSampleRound || op == kOpRowLogits || op == kOpSampleRow || op == kOpSampleWindow) &&
                !options.collective_reads)
                throw pair::ProtocolError("cohort replica: collective read on a follower without collective_reads");
            if (op == kOpSampleWindow && !options.collective_window_samples)
                throw pair::ProtocolError("cohort replica: sampled window call on a follower that does not bind it");
            if (deferred > words) throw pair::ProtocolError("cohort replica: deferred section beyond the payload");
            payload.resize(words);
            const std::uint32_t inline_n = std::min(words, kInlineWords);
            std::copy_n(in.begin() + kWInline, inline_n, payload.begin());
            for (std::uint32_t at = inline_n; at < words;) {
                const std::uint32_t n = std::min(words - at, options.frame_words);
                link.receive(std::as_writable_bytes(std::span(payload).subspan(at, n)));
                at += n;
            }
            // Validate the whole message before the backend sees any of it.
            const std::span<const std::uint32_t> records(payload.data(), deferred);
            const std::span<const std::uint32_t> body(payload.data() + deferred, words - deferred);
            std::uint32_t count = 0;
            for (std::size_t at = 0; at < records.size(); ++count) {
                if (at + 2U > records.size()) throw pair::ProtocolError("cohort replica: truncated record");
                const std::uint32_t kind = records[at];
                if (kind == kRecCommit) at += 2U + std::size_t{records[at + 1U]};
                else if (kind == kRecSelectedCommit) {
                    const std::size_t n = records[at + 1U];
                    if (n == 0U || n % 2U != 0U || n / 2U > local.lanes())
                        throw pair::ProtocolError("cohort replica: bad selected commit record");
                    at += 2U + n;
                } else if (kind == kRecRelease) at += 2U;
                else if (kind == kRecDiscardVerify) {
                    if (records[at + 1U] != 0U) throw pair::ProtocolError("cohort replica: bad discard record");
                    at += 2U;
                }
                else if (kind == kRecCapture || kind == kRecRestore) {
                    const std::size_t n = records[at + 1U];
                    if (n < (kind == kRecCapture ? 1U : 3U)) throw pair::ProtocolError("cohort replica: short record");
                    // restore: rows + anchor words, or exactly rows words for a whole-prompt restore (a backend whose
                    // prefill emits the first id may restore the whole prompt)
                    if (kind == kRecRestore && at + 4U <= records.size() && std::size_t{records[at + 3U]} + 3U != n &&
                        !(local.prefill_emits_first() && std::size_t{records[at + 3U]} + 2U == n))
                        throw pair::ProtocolError("cohort replica: restore rows and prompt disagree");
                    at += 2U + n;
                } else if (kind == kRecBind || kind == kRecControl) {
                    const std::size_t n = records[at + 1U];
                    if (kind == kRecBind && n < 3U) throw pair::ProtocolError("cohort replica: short record");
                    at += 2U + n;
                } else if (kind == kRecLaneCapture || kind == kRecLaneRestore || kind == kRecLaneDrop ||
                           kind == kRecLaneBudget) {
                    const std::size_t n = records[at + 1U];
                    const std::size_t want = kind == kRecLaneCapture   ? kLaneCaptureWords
                                             : kind == kRecLaneRestore ? kLaneRestoreWords
                                             : kind == kRecLaneBudget  ? kLaneBudgetWords
                                                                       : kLaneDropWords;
                    if (n != want) throw pair::ProtocolError("cohort replica: bad lane state record");
                    if (kind == kRecLaneCapture && at + 6U <= records.size() &&
                        records[at + 5U] > static_cast<std::uint32_t>(CohortBackend::LaneStatePurpose::prompt))
                        throw pair::ProtocolError("cohort replica: bad lane state purpose");
                    at += 2U + n;
                } else if (kind == kRecLaneSave || kind == kRecLaneLoad || kind == kRecLanePrune ||
                           kind == kRecLaneDiscard) {
                    const std::size_t n = records[at + 1U];
                    if (n < 3U || at + 5U > records.size() || records[at + 4U] > 4096U ||
                        n != 3U + (std::size_t{records[at + 4U]} + 3U) / 4U)
                        throw pair::ProtocolError("cohort replica: bad lane state file record");
                    if (kind == kRecLaneDiscard && join(records[at + 2U], records[at + 3U]) > 1U)
                        throw pair::ProtocolError("cohort replica: bad lane discard mode");
                    at += 2U + n;
                } else if (kind == kRecLaneFork) {
                    if (records[at + 1U] != kLaneForkWords)
                        throw pair::ProtocolError("cohort replica: bad lane fork record");
                    at += 2U + kLaneForkWords;
                } else throw pair::ProtocolError("cohort replica: unknown record");
                if (at > records.size()) throw pair::ProtocolError("cohort replica: truncated commit record");
            }
            if (count != in[kWRecords]) throw pair::ProtocolError("cohort replica: record count mismatch");
            groups.clear();
            std::span<const std::uint32_t> tokens = body;
            if (op == kOpVerify) {
                const std::uint64_t n = in[kWArg];
                if (2U * n > body.size()) throw pair::ProtocolError("cohort replica: truncated groups");
                const auto live = in[kWFlag];
                if (live != 0U && (live < n || live > local.lanes()))
                    throw pair::ProtocolError("cohort replica: invalid verify live width");
                std::uint64_t rows = 0;
                for (std::uint64_t g = 0; g < n; ++g) {
                    const std::uint32_t word = body[2U * g + 1U];
                    groups.push_back({.lane = body[2U * g], .rows = word & ~kGroupRead,
                                      .reads_scores = (word & kGroupRead) != 0U, .live_lanes = live});  // as rank 0
                    rows += word & ~kGroupRead;
                }
                tokens = body.subspan(2U * n);
                if (rows != tokens.size()) throw pair::ProtocolError("cohort replica: group rows and tokens disagree");
            } else if (op == kOpVerifyPrompts) {
                const std::uint64_t n = in[kWArg], m = in[kWFlag];
                if (m == 0U || 2U * n + 3U * m > body.size()) throw pair::ProtocolError("cohort replica: truncated mixed verify");
                std::uint64_t rows = 0, prompt_rows = 0;
                for (std::uint64_t g = 0; g < n; ++g) {
                    groups.push_back({body[2U * g], body[2U * g + 1U], true});
                    rows += body[2U * g + 1U];
                }
                const auto heads = body.subspan(2U * n, 3U * m);
                for (std::uint64_t k = 0; k < m; ++k) prompt_rows += heads[3U * k + 2U];
                if (2U * n + 3U * m + prompt_rows + rows != body.size())
                    throw pair::ProtocolError("cohort replica: mixed verify rows and tokens disagree");
                members.clear();
                std::size_t at = 2U * n + 3U * m;
                for (std::uint64_t k = 0; k < m; ++k) {
                    const std::size_t r = heads[3U * k + 2U];
                    const auto flags = heads[3U * k + 1U];
                    if (flags > 3U) throw pair::ProtocolError("cohort replica: invalid mixed prompt flags");
                    members.push_back({heads[3U * k], body.subspan(at, r), (flags & 1U) != 0U, 0U, (flags & 2U) == 0U});
                    at += r;
                }
                tokens = body.subspan(at);
            } else if (op == kOpPrefillGroup) {
                const std::uint64_t n = in[kWArg];
                if (n == 0 || 3U * n > body.size()) throw pair::ProtocolError("cohort replica: truncated group");
                std::uint64_t rows = 0;
                for (std::uint64_t m = 0; m < n; ++m) rows += body[3U * m + 2U];
                if (rows != body.size() - 3U * n) throw pair::ProtocolError("cohort replica: group rows and tokens disagree");
            } else if (op == kOpSample || op == kOpSampleRow || op == kOpSampleWindow) {
                if (body.size() != kSampleWords || body[8] > static_cast<std::uint32_t>(SampledAcceptance::coupled))
                    throw pair::ProtocolError("cohort replica: bad sample call");
                if (op == kOpSampleWindow && in[kWFlag] == 0U) throw pair::ProtocolError("cohort replica: empty sampled window");
            } else if (op == kOpPrefillScoped) {
                if (body.size() < 2U) throw pair::ProtocolError("cohort replica: truncated scoped prefill");
            } else if (op == kOpPrefillRequest) {
                if (body.size() < kReqHeadWords || in[kWFlag] > 31U)
                    throw pair::ProtocolError("cohort replica: bad prefill request");
            } else if (op == kOpPropose && !body.empty()) {
                const auto p = proposal_of(body);
                if (p.lane != in[kWArg] || p.room != in[kWFlag] || p.output != CohortOutput::sampled)
                    throw pair::ProtocolError("cohort replica: inconsistent sampled proposal");
            } else if (op == kOpProposeRound) {
                if (in[kWArg] == 0U || body.size() != kProposalWords * std::uint64_t(in[kWArg]))
                    throw pair::ProtocolError("cohort replica: bad round proposal");
                proposals.clear();
                for (std::size_t i = 0; i < body.size(); i += kProposalWords)
                    proposals.push_back(proposal_of(body.subspan(i, kProposalWords)));
            } else if (op == kOpSampleRound) {
                const std::uint64_t n = in[kWArg];
                if (n == 0U || body.size() != n * (1U + kSampleWords))
                    throw pair::ProtocolError("cohort replica: bad round sample");
                for (std::uint64_t i = 0; i < n; ++i)
                    if (body[i * (1U + kSampleWords) + 1U + 8U] > static_cast<std::uint32_t>(SampledAcceptance::coupled))
                        throw pair::ProtocolError("cohort replica: bad round sample");
            } else if (op != kOpPrefill && !body.empty()) {
                throw pair::ProtocolError("cohort replica: body on a call without one");
            }
            // Apply: rank 0's queued commits / releases first, in its order, then the call.
            for (std::size_t at = 0; at < records.size();) {
                if (records[at] == kRecCommit) {
                    const std::size_t n = records[at + 1U];
                    local.commit(records.subspan(at + 2U, n));
                    at += 2U + n;
                } else if (records[at] == kRecSelectedCommit) {
                    const std::size_t n = records[at + 1U] / 2U;
                    local.commit_selected(records.subspan(at + 2U, n), records.subspan(at + 2U + n, n));
                    at += 2U + 2U * n;
                } else if (records[at] == kRecDiscardVerify) {
                    local.discard_verify();
                    at += 2U;
                } else if (records[at] == kRecCapture) {
                    const std::size_t n = records[at + 1U];
                    local.capture(records[at + 2U], records.subspan(at + 3U, n - 1U));
                    at += 2U + n;
                } else if (records[at] == kRecBind) {
                    const std::size_t n = records[at + 1U];
                    local.bind_lane(records[at + 2U], join(records[at + 3U], records[at + 4U]),
                                    records.subspan(at + 5U, n - 3U));
                    at += 2U + n;
                } else if (records[at] == kRecControl) {
                    const std::size_t n = records[at + 1U];
                    local.control(records.subspan(at + 2U, n));
                    at += 2U + n;
                } else if (records[at] == kRecRestore) {
                    const std::size_t n = records[at + 1U];
                    if (local.restore(records[at + 2U], records.subspan(at + 4U, n - 2U)) != records[at + 3U])
                        throw pair::ProtocolError("cohort replica: the ranks restored different retained prefixes");
                    at += 2U + n;
                } else if (records[at] == kRecLaneCapture) {
                    const auto r = records.subspan(at + 2U, kLaneCaptureWords);
                    const std::uint64_t handle = join(r[4], r[5]);
                    if (lane_states.count(handle) != 0U || has_given_up(handle))
                        throw pair::ProtocolError("cohort replica: lane state handle reused");
                    const auto purpose = static_cast<CohortBackend::LaneStatePurpose>(r[3]);
                    keep_lane_state(handle, local.capture_lane(r[0], join(r[1], r[2]), purpose),
                                    purpose != CohortBackend::LaneStatePurpose::view);
                    at += 2U + kLaneCaptureWords;
                } else if (records[at] == kRecLaneBudget) {
                    lane_budget = join(records[at + 2U], records[at + 3U]);
                    shrink_lane_states(0U);
                    at += 2U + kLaneBudgetWords;
                } else if (records[at] == kRecLaneRestore) {
                    const auto r = records.subspan(at + 2U, kLaneRestoreWords);
                    const std::uint64_t handle = join(r[3], r[4]);
                    const auto it = lane_states.find(handle);
                    // A share given up here, or an install this backend declines, leaves rank 1's lane untouched: the
                    // answer goes back in the next block and rank 0 returns its lane to a fresh one. Only a handle rank
                    // 0 never captured is a protocol error.
                    if (it == lane_states.end()) {
                        if (!has_given_up(handle))
                            throw pair::ProtocolError("cohort replica: restore of an unknown lane state");
                        lane_refused = true;
                    } else if (!local.restore_lane(r[0], it->second.state, join(r[1], r[2]))) {
                        lane_refused = true;
                    } else {
                        it->second.used = ++lane_tick;
                    }
                    at += 2U + kLaneRestoreWords;
                } else if (records[at] == kRecLaneSave || records[at] == kRecLaneLoad) {
                    const std::size_t n = records[at + 1U];
                    const auto r = records.subspan(at + 2U, n);
                    const std::uint64_t handle = join(r[0], r[1]);
                    if (records[at] == kRecLaneSave) {
                        const auto it = lane_states.find(handle);
                        if (it == lane_states.end()) {
                            if (!has_given_up(handle))
                                throw pair::ProtocolError("cohort replica: save of an unknown lane state");
                            lane_save_failed = true;
                        } else {
                            // The home writes every saved turn into a new directory it created on rank 0's disk: this
                            // rank's share goes under the same path on its own disk. A disk or host allocation error
                            // here reports failure back to rank 0 (which aborts manifest publication) without stopping
                            // the pair.
                            std::string file;
                            std::filesystem::path file_path;
                            std::filesystem::path parent;
                            const auto fail_save = [&](const char* what) noexcept {
                                std::fprintf(stderr, "cohort replica: rank 1 save_lane_state failed (%s): %s\n",
                                             file.empty() ? "<unbuilt-path>" : file.c_str(), what);
                                std::error_code ec;
                                if (!file_path.empty()) std::filesystem::remove(file_path, ec);
                                if (!parent.empty()) std::filesystem::remove(parent, ec);  // only if empty
                                lane_save_failed = true;
                            };
                            try {
                                file = words_path(r) + ".r1";
                                file_path = std::filesystem::path(file);
                                parent = file_path.parent_path();
                                if (!parent.empty()) session::checkpoint_io::create_directories(parent, true);
                                local.save_lane_state(it->second.state, file);
                                it->second.used = ++lane_tick;
                            } catch (const pair::ProtocolError&) {
                                throw;
                            } catch (const DeviceAllocationError&) {
                                throw;
                            } catch (const std::runtime_error& e) {
                                fail_save(e.what());
                            } catch (const std::bad_alloc& e) {
                                fail_save(e.what());
                            }
                        }
                    } else {
                        if (lane_states.count(handle) != 0U || has_given_up(handle))
                            throw pair::ProtocolError("cohort replica: lane state handle reused");
                        // Reserve give_up storage before entering the bad_alloc-guarded load/keep path so that
                        // reporting a host allocation failure inside fail_load cannot itself allocate or throw.
                        reserve_give_up(1U);
                        std::string file;
                        const auto fail_load = [&](const char* what) noexcept {
                            std::fprintf(stderr, "cohort replica: rank 1 load_lane_state failed (%s): %s\n",
                                         file.empty() ? "<unbuilt-path>" : file.c_str(), what);
                            give_up(handle);
                            lane_load_failed = true;
                        };
                        try {
                            file = words_path(r) + ".r1";
                            auto loaded = local.load_lane_state(file);
                            const std::uint64_t loaded_bytes = loaded.bytes;
                            if (!keep_lane_state(handle, std::move(loaded), true)) {
                                std::fprintf(stderr,
                                             "cohort replica: rank 1 loaded lane state (%s) exceeds budget (%llu > %llu bytes)\n",
                                             file.c_str(), static_cast<unsigned long long>(loaded_bytes),
                                             static_cast<unsigned long long>(lane_budget));
                                lane_load_failed = true;
                            }
                        } catch (const pair::ProtocolError&) {
                            throw;
                        } catch (const DeviceAllocationError&) {
                            throw;
                        } catch (const std::runtime_error& e) {
                            fail_load(e.what());
                        } catch (const std::bad_alloc& e) {
                            fail_load(e.what());
                        }
                    }
                    at += 2U + n;
                } else if (records[at] == kRecLanePrune) {
                    const std::size_t n = records[at + 1U];
                    const auto r = records.subspan(at + 2U, n);
                    const std::filesystem::path keep_path(words_path(r));
                    const auto parent = keep_path.parent_path();
                    const auto keep_name = keep_path.filename().string();
                    if (!parent.empty() && is_generation_dir_name(keep_name)) {
                        std::error_code ec;
                        for (std::filesystem::directory_iterator it(parent, ec), end; !ec && it != end; it.increment(ec)) {
                            const auto name = it->path().filename().string();
                            if (!is_generation_dir_name(name) || name == keep_name) continue;
                            std::error_code removed;
                            if (it->is_directory(removed)) std::filesystem::remove_all(it->path(), removed);
                        }
                    }
                    at += 2U + n;
                } else if (records[at] == kRecLaneDiscard) {
                    const std::size_t n = records[at + 1U];
                    const auto r = records.subspan(at + 2U, n);
                    const std::uint64_t mode = join(r[0], r[1]);
                    const std::filesystem::path target(words_path(r));
                    std::error_code ec;
                    if (mode == 1U) {
                        const auto name = target.filename().string();
                        const auto parent = target.parent_path();
                        if (!parent.empty() && is_generation_dir_name(name) &&
                            std::filesystem::is_directory(target, ec) && !ec) {
                            std::filesystem::remove_all(target, ec);
                            std::filesystem::remove(parent, ec);  // only if empty
                        }
                    } else if (mode == 0U && !target.empty()) {
                        for (std::filesystem::directory_iterator it(target, ec), end; !ec && it != end; it.increment(ec)) {
                            const auto name = it->path().filename().string();
                            if (!is_generation_dir_name(name)) continue;
                            std::error_code removed;
                            if (it->is_directory(removed)) std::filesystem::remove_all(it->path(), removed);
                        }
                        std::filesystem::remove(target, ec);  // only if empty
                    }
                    at += 2U + n;
                } else if (records[at] == kRecLaneDrop) {
                    const std::uint64_t handle = join(records[at + 2U], records[at + 3U]);
                    if (const auto it = lane_states.find(handle); it != lane_states.end()) {
                        if (it->second.charged) lane_bytes -= it->second.state.bytes;
                        lane_states.erase(it);
                    } else if (!erase_given_up(handle)) {
                        throw pair::ProtocolError("cohort replica: drop of an unknown lane state");
                    }
                    at += 2U + kLaneDropWords;
                } else if (records[at] == kRecLaneFork) {
                    const auto r = records.subspan(at + 2U, kLaneForkWords);
                    try {
                        if (!local.fork_lane_from(r[0], r[1], join(r[2], r[3]))) lane_refused = true;
                    } catch (const std::bad_alloc&) {
                        lane_refused = true;
                    } catch (const DeviceAllocationError&) {
                        lane_refused = true;
                    }
                    at += 2U + kLaneForkWords;
                } else {
                    local.release(records[at + 1U]);
                    at += 2U;
                }
            }
            ++round;
            switch (op) {
            case kOpPrefill:
                local.prefill(in[kWArg], body, in[kWFlag] != 0U);
                break;
            case kOpPrefillScoped:
                local.prefill_scoped(in[kWArg], body.subspan(2U), in[kWFlag] != 0U, join(body[0], body[1]));
                break;
            case kOpPrefillRequest: {
                const std::uint32_t lane = in[kWArg], flag = in[kWFlag];
                if (body.size() < kReqHeadWords) throw pair::ProtocolError("cohort replica: short prefill request");
                const std::uint64_t prompt_rows = join(body[0], body[1]);
                const std::size_t attached = (flag & kReqAttached) != 0U ? static_cast<std::size_t>(prompt_rows) : 0U;
                if (body.size() < kReqHeadWords + attached + 1U)
                    throw pair::ProtocolError("cohort replica: prefill request without its rows");
                if (lane >= lane_prompts.size()) lane_prompts.resize(std::size_t{lane} + 1U);
                auto& whole = lane_prompts[lane];
                const auto piece = body.subspan(kReqHeadWords, body.size() - kReqHeadWords - attached);
                if (attached != 0U) whole.assign(body.end() - static_cast<std::ptrdiff_t>(attached), body.end());
                if ((flag & kReqPrompt) != 0U && whole.size() != prompt_rows)
                    throw pair::ProtocolError("cohort replica: prefill request names a prompt the follower lacks");
                CohortPrefillScope scope{.prompt_rows = prompt_rows,
                                         .positions = join(body[2], body[3]),
                                         .final = (flag & kReqFinal) != 0U,
                                         .live_lanes = body[4]};
                if ((flag & kReqPrompt) != 0U) scope.prompt = whole;
                scope.checkpoint = (flag & kReqCheckpoint) != 0U;
                local.prefill_request(lane, piece, (flag & kReqFirst) != 0U, scope);
                if (scope.final) whole.clear();
                break;
            }
            case kOpPrefillGroup: {
                const std::size_t n = in[kWArg];
                members.clear();
                std::size_t at = 3U * n;
                for (std::size_t m = 0; m < n; ++m) {
                    const std::size_t rows = body[3U * m + 2U];
                    members.push_back({body[3U * m], body.subspan(at, rows), body[3U * m + 1U] != 0U});
                    at += rows;
                }
                local.prefill_group(members);
                break;
            }
            case kOpVerify:
                top.resize(tokens.size());
                local.verify(groups, tokens, top);  // rank 0 selects; rank 1 only advances its share of the forward
                break;
            case kOpVerifyPrompts:
                top.resize(tokens.size());
                local.verify_with_prompts(members, groups, tokens, top);  // members parsed above (prompt order)
                break;
            case kOpLogits:
                (void)local.read_final_logits(in[kWArg]);  // rank 1's share of the gather; rank 0 decides
                break;
            case kOpSample: {
                auto sampler = sampler_of(body);  // rank 1's share of the device decision; rank 0's id rules
                (void)local.sample_final(in[kWArg], sampler, join(body[0], body[1]));
                break;
            }
            case kOpPropose:
                if (body.empty()) local.propose(in[kWArg], in[kWFlag], drafts, probability);
                else local.propose(proposal_of(body), drafts, probability);
                // Rank 0's drafts rule.
                break;
            case kOpRowLogits:
                (void)local.read_row_logits(in[kWArg], in[kWFlag]);  // rank 1's share of the gather; rank 0 decides
                break;
            case kOpSampleRow: {
                auto sampler = sampler_of(body);  // rank 1's share of the device decision; rank 0's id rules
                (void)local.sample_row(in[kWArg], in[kWFlag], sampler, join(body[0], body[1]));
                break;
            }
            case kOpSampleWindow: {
                auto sampler = sampler_of(body);  // rank 1's share of the window's one decision call; rank 0's ids rule
                window_picks.assign(in[kWFlag], 0U);
                (void)local.sample_window(in[kWArg], sampler, join(body[0], body[1]), window_picks);
                break;
            }
            case kOpProposeRound:
                local.propose_round(proposals);  // rank 1's share of the round's drafter pass
                break;
            case kOpSampleRound: {
                // rank 1's share of the device decisions, with samplers equal to rank 0's; rank 0's ids rule
                const std::size_t n = in[kWArg], stride = 1U + kSampleWords;
                samplers.clear();
                samples.clear();
                for (std::size_t i = 0; i < n; ++i) samplers.push_back(sampler_of(body.subspan(i * stride + 1U, kSampleWords)));
                for (std::size_t i = 0; i < n; ++i)
                    samples.push_back({body[i * stride], &samplers[i], join(body[i * stride + 1U], body[i * stride + 2U]), 0U});
                local.sample_round(samples);
                break;
            }
            case kOpHandoff:
                options.handoff->transition(static_cast<ClusterOwnership>(in[kWArg]),
                    [&link](auto out_bytes, auto in_bytes) { link.exchange(out_bytes, in_bytes); });
                break;
            case kOpStop:
                if (options.handoff) options.handoff->close();
                return round;
            case kOpFlush:
                if (in[kWFlag] != 0U && options.on_keepalive) options.on_keepalive();
                break;
            default:
                break;  // flush: the records were the message
            }
        }
    } catch (const std::exception& error) {
        if (options.handoff) options.handoff->fail();
        abort_link(link, error.what());
        throw;
    } catch (...) {
        if (options.handoff) options.handoff->fail();
        abort_link(link, "cohort replica: rank 1 failed");
        throw;
    }
}

}  // namespace strix::serve
