#pragma once

#include "strix/dist/transport.hpp"
#include "strix/serve/cluster_handoff.hpp"
#include "strix/serve/cohort_decode.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <span>
#include <string_view>
#include <vector>

// Two-rank serving over the shared multi-request decoder: rank 0 owns the scheduler, rank 1 replays its steps.
//
// A model split over two nodes runs every forward on both ranks at once (each holds part of the layers; the forward
// exchanges activations by itself). The serving question is only how rank 1 learns which rows to run. The rank-0
// scheduler (CohortDecoder, or anything driving a CohortBackend) talks to a ReplicatedCohort, which is itself a
// CohortBackend: before each local call that runs a forward it sends the call (lane / groups, tokens) to rank 1, where
// follow_cohort() makes the same call on rank 1's backend. Both ranks therefore make the same backend calls with the
// same arguments in the same order, and the forward's own exchange keeps them in step.
//
// bind_lane (lane, 64-bit request id, traits) and control (engine word list) are replicated the same way as commit and
// release: rank 1's backend sees them in rank 0's order, between the same forward calls.
//
// Commit and release run no forward on most engines (rank-local state: frontiers, slot tables), so by default they are
// applied locally at once and ride on the next message to rank 1, which applies them before that message's call: one
// control message per step. An engine whose commit or release talks to the other rank sets
// ReplicaOptions::local_ops = false and each of those calls is sent as its own message.
//
// Control messages: a fixed block of kReplicaBlockWords 32-bit words, exchanged (both ranks send one) with the shared
// lockstep header (strix/pair/lockstep.hpp: round, acknowledged round, rank), so a dropped, duplicated or stale message
// or two ranks started with the same id fail with pair::ProtocolError before rank 1 touches its backend. Payload words
// beyond the block's inline area follow from rank 0 in frames of at most ReplicaOptions::frame_words words. Words are
// host order: both ranks are the same architecture.
//
// Both ranks require a link whose abort wakes the peer and check that capability before sending or receiving a frame.
//
// Pure host code: no device types. Engines bind CohortBackend on each rank; the replication lives here.
namespace strix::serve {

struct CohortSessionHooks;
class GenerationQueue;

inline constexpr std::uint32_t kReplicaBlockWords = 64;  // 256-byte control block

// Independent slot owners can draft on rank 0 while rank 1 waits for the verify.
[[nodiscard]] bool lead_owns_proposal_round(std::span<const CohortProposal> lanes) noexcept;
[[nodiscard]] bool local_slot_proposal_rounds_enabled();

struct ReplicaOptions {
    bool local_ops = true;                  // commit / release are rank-local: they ride on the next message
    std::uint32_t frame_words = 16384;      // payload words per follow-up frame (the transport's message cap)
    // Collective reads: read_final_logits, sample_final and propose are calls (rank 1 makes the same call on its backend), for an
    // engine whose final logits are gathered from both ranks' vocabulary shares or whose drafter is a two-rank
    // forward. false: both are rank 0 queries (rank 1's backend never sees them).
    bool collective_reads = false;
    // Rank 1, after an idle keepalive (ReplicatedCohort::keepalive, no forward in flight on either rank): the engine's
    // idle work at that boundary, e.g. a GPU-direct transport retiring its preposted receives. Empty = nothing (the
    // default; plain flushes never call it).
    std::function<void()> on_keepalive;
    // Sample on both ranks while drafting entirely on the lead.
    bool local_proposals = false;
    // The verify call already gathered its score rows on rank 0.
    // Prompt sampling can still be collective.
    bool window_scores_on_lead = false;
    // With collective_reads: CohortBackend::sample_window is a call (rank 1 makes the same call on its backend, with
    // an equal sampler), for an engine that decides a window's rows in one collective gather, decision and publish.
    // Both ranks set it alike. false (the default): sample_window is not offered and each row is a sample_row call.
    bool collective_window_samples = false;
    bool local_slot_proposal_rounds = false;  // split-owner backends that can omit the peer when all drafts are local
    // Rank 0: the byte budget of the lane state home (the value its CohortLaneStore budgets rank 0's shares with).
    // Rank 0 announces it and rank 1 bounds the bytes of ITS shares with the same value, so one setting governs both
    // ranks and the two cannot be started with different budgets. 0 = rank 1 keeps every share rank 0's home holds
    // (bounded only by the home's entry count). Rank 1 ignores its own copy of this field.
    std::uint64_t lane_state_budget_bytes = 0;
    // Both sides must explicitly bind complete local replicas. A conventional
    // sharded pair never accepts ownership changes.
    std::shared_ptr<ClusterHandoff> handoff{};
};

// An independently serving worker supplies its own endpoint, local reservation
// and device hooks. A sharded pair supplies none of these. Worker admission
// and the pair control loop must use the very same ownership epoch.
struct CohortReplicaOwner {
    DeploymentCallbacks& endpoint;
    ClusterWorker worker;
    std::uint64_t generation;
    ClusterReplicaPlan resident;
    ClusterHandoffHooks hooks;
    ClusterAdmission admission;
    bool whole_drafter = false;  // including the local draft cursor and taps
};

void bind_cohort_ownership(ReplicaOptions& options, dist::Transport& link, CohortReplicaOwner owner,
                           std::uint32_t rank, std::uint32_t slots, bool drafting, std::string_view execution);

// Rank 0's view of the pair's lane states (ReplicatedCohort::lane_state_stats): the announced budget, what rank 1
// reported holding in its last block, the shares rank 1 gave up to stay within the budget, the restores rank 0
// declined for that reason before installing anything, and the installs rank 1 declined after rank 0 installed.
struct ReplicaLaneStats {
    std::uint64_t budget_bytes = 0, peer_bytes = 0, peer_entries = 0;
    std::uint64_t peer_evicted = 0, declined = 0, peer_refused = 0;
};

// Rank 0 side. Forwards every query to `local`; mirrors every state change to rank 1.
class ReplicatedCohort final : public CohortBackend {
public:
    ReplicatedCohort(CohortBackend& local, dist::Transport& link, ReplicaOptions options = {});
    ~ReplicatedCohort() override;
    ReplicatedCohort(const ReplicatedCohort&) = delete;
    ReplicatedCohort& operator=(const ReplicatedCohort&) = delete;

    [[nodiscard]] std::uint32_t lanes() const override;
    [[nodiscard]] std::uint32_t rows_per_forward() const override;
    [[nodiscard]] std::uint32_t rows_per_round() const override { return local_.rows_per_round(); }
    [[nodiscard]] std::uint32_t max_positions() const override;
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override;
    // A call: rank 1 runs prefill_scoped with the same prompt length (a route chosen by it is the same on both ranks).
    void prefill_scoped(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                        std::uint64_t prompt_tokens) override;
    // A call with its scope when the backend steps whole-prompt tasks (prompt_steps): rank 1 gets the same scope and
    // the lane's whole prompt (sent once per pieced prompt); else prefill_scoped.
    void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                         const CohortPrefillScope& scope) override;
    [[nodiscard]] bool prompt_steps() const override { return local_.prompt_steps(); }
    // Rank 0 queries: where prompt slices may be cut, how one prefill call chunks, and the batch verify rectangle.
    [[nodiscard]] std::uint32_t prompt_tail_rows() const override;
    [[nodiscard]] PromptPieceRule prompt_piece_rule() const override;
    [[nodiscard]] std::uint64_t prompt_call_chunk(std::uint64_t rows) const override;
    [[nodiscard]] std::uint32_t max_batch_verify_rows() const override;
    [[nodiscard]] std::uint32_t max_round_verify_rows() const override { return local_.max_round_verify_rows(); }
    [[nodiscard]] CohortVerifyWork verify_work() const override { return local_.verify_work(); }
    [[nodiscard]] bool supports_decode_overlap() const override { return local_.supports_decode_overlap(); }
    void with_decode_overlap(DecodeOverlap& overlap, const std::function<void()>& forward) override {
        local_.with_decode_overlap(overlap, forward);
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override;
    [[nodiscard]] bool supports_final_logits() const override;
    [[nodiscard]] PromptLeafPlan prompt_leaf_plan() const override {
        if (!lane_state_supported()) return {};
        auto plan = local_.prompt_leaf_plan();
        plan.topology = "replicated-pair";
        return plan;
    }
    // rank 0 decides; with collective_reads rank 1 makes the same read (its share of the gather) and discards it
    std::span<const float> read_final_logits(std::uint32_t lane) override;
    // Device sampling is a replicated trait (rank 0 query: both ranks bind the same engine). sample_final is treated
    // like read_final_logits: with collective_reads it is a call (both ranks enter the device exchange), sent with the
    // lane, the position and the sampler's policy and options, from which rank 1 builds an equal sampler (same uniforms
    // per position) for its own sample_final; rank 0's id rules and rank 1's sampler stats are discarded. Without
    // collective_reads it is a rank 0 query.
    [[nodiscard]] bool samples_on_device() const override;
    std::uint32_t sample_final(std::uint32_t lane, TokenSampler& sampler, std::uint64_t position) override;
    // Round sampling follows sample_final: samples_in_round is a rank 0 query; with collective_reads sample_round is ONE
    // call carrying every entry's lane, position, policy and options (rank 1 rebuilds equal samplers), else a rank 0
    // query.
    [[nodiscard]] bool samples_in_round() const override;
    [[nodiscard]] bool samples_windows_in_round() const override;
    [[nodiscard]] bool samples_rejection_windows() const override;
    void sample_windows(std::span<CohortSampleWindow>) override;
    void sample_round(std::span<CohortSample> lanes) override;
    // One native call for a sampled window's rows: offered only with collective_window_samples (see ReplicaOptions);
    // otherwise false, and the rows are decided one sample_row each.
    bool sample_window(std::uint32_t lane, TokenSampler& sampler, std::uint64_t position,
                       std::span<std::uint32_t> picks) override;
    // Window rows (sampled drafts) follow read_final_logits / sample_final: reads_window_rows is a rank 0 query;
    // with collective_reads read_row_logits and sample_row are calls (rank 1 makes the same read or decision and
    // discards it), else rank 0 queries.
    [[nodiscard]] bool reads_window_rows() const override;
    [[nodiscard]] bool reads_host_window_rows() const override { return local_.reads_host_window_rows(); }
    [[nodiscard]] bool reads_mixed_window_rows() const override;
    [[nodiscard]] std::uint32_t max_scored_verify_rows() const override;
    std::span<const float> read_row_logits(std::uint32_t lane, std::uint32_t row) override;
    std::uint32_t sample_row(std::uint32_t lane, std::uint32_t row, TokenSampler& sampler,
                             std::uint64_t position) override;
    // GPU/local lane fork: forwarded to `local_` and replicated to rank 1 via kRecLaneFork with
    // refusal rollback (identical to restore_lane) so TP2 ranks never diverge.
    [[nodiscard]] bool supports_lane_fork() const override;
    [[nodiscard]] bool fork_lane_from(std::uint32_t src, std::uint32_t dst, std::uint64_t rows) override;
    void commit(std::span<const std::uint32_t> accept) override;
    [[nodiscard]] bool selected_commit_pending() const override { return local_.selected_commit_pending(); }
    [[nodiscard]] bool aborts_verify_lanes() const override {
        return selected_commit_pending() && local_.aborts_verify_lanes();
    }
    void commit_selected(std::span<const std::uint32_t> keep, std::span<const std::uint32_t> terminal) override;
    void discard_verify() override;
    void release(std::uint32_t lane) override;
    [[nodiscard]] bool supports_kv_recompute() const override { return local_.supports_kv_recompute(); }

    // Optional hooks. Device drafts and the group capacity / route class are rank 0 queries (drafts reach rank 1 as
    // verify rows; a pair engine reports the capacity both ranks agreed, serve::agree_prefill_group); with
    // collective_reads propose is a call instead. prefill_emits_first, prefill_top and max_window are rank 0 queries
    // (the prefill's greedy id is the forward's own result on both ranks, as verify's top is). A restore that
    // found rows and a capture ride on the next message like commit / release; rank 1 must restore the same rows (its
    // retained store is a replica: the same captures in the same order), else ProtocolError. A group pass is a call.
    // Lone-lane hooks are rank 0 queries. A binding that drafts on both
    // ranks enters the follower via this replica's collective proposal calls.
    [[nodiscard]] spec::ChainDrafter* lane_chain_drafter(std::uint32_t lane, std::uint32_t anchor,
                                                         std::uint64_t position) override {
        return local_.lane_chain_drafter(lane, anchor, position);
    }
    [[nodiscard]] std::vector<spec::ChainArm> lane_chain_arms(std::uint32_t lane, std::uint32_t anchor,
                                                              std::uint64_t position) override {
        return local_.lane_chain_arms(lane, anchor, position);
    }
    void lane_observe_stream(std::uint32_t lane, std::span<const std::uint32_t> stream) override {
        local_.lane_observe_stream(lane, stream);
    }
    void tune_lane_speculation(spec::BlockConfig& config) const override { local_.tune_lane_speculation(config); }
    void seed_lane_speculation(spec::BlockDrafter& drafter) const override { local_.seed_lane_speculation(drafter); }
    [[nodiscard]] bool lane_speculation_ready(std::uint32_t lane) const override {
        return local_.lane_speculation_ready(lane);
    }
    [[nodiscard]] bool device_drafts() const override;
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) override;
    void propose(const CohortProposal& lane, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) override;
    // The round's drafter pass follows propose: one call for the lanes on a collective backend.
    void propose_round(std::span<const CohortProposal> lanes) override;
    [[nodiscard]] bool proposes_in_round() const override;
    [[nodiscard]] bool proposal_is_local(std::uint32_t lane, std::uint32_t room) const override;
    [[nodiscard]] std::uint64_t restore(std::uint32_t lane, std::span<const std::uint32_t> prompt) override;
    [[nodiscard]] bool may_restore_prefix() const override { return !options_.handoff && local_.may_restore_prefix(); }
    // Rank 0 scores free lanes. The selected lane and the actual restore still follow the replicated protocol.
    [[nodiscard]] std::uint64_t resident_prefix_rows(std::uint32_t lane, std::span<const std::uint32_t> prompt,
                                                    std::span<const std::uint32_t> traits) const noexcept override {
        return local_.resident_prefix_rows(lane, prompt, traits);
    }
    void capture(std::uint32_t lane, std::span<const std::uint32_t> committed) override;
    // Lane state for the shared KV home (CohortLaneStore): each rank keeps its own share of a lane's state. rank 0's
    // capture_lane captures its lane and returns a state that names a handle; the capture rides on the next message
    // like capture(), and rank 1 captures the same lane at the same point of the call sequence into its handle table.
    // restore_lane installs rank 0's share and, when it succeeds, rank 1 installs the share of the same handle before
    // the next call and answers in its next control block. A refused rank 0 install sends nothing (both lanes stay as
    // they were). A refused rank 1 install is not a failure of the pair: rank 0 returns its lane to a fresh one
    // (release, then the request's binding again, replayed on rank 1) and restore_lane returns false, so the request
    // prefills from row 0 on both ranks. Only a handle rank 0 never captured is a ProtocolError. When rank 0 drops a
    // state (the home evicts it) the handle's drop rides on the next message. bytes are rank 0's share (each rank's
    // memory holds its own share): rank 0's home bounds rank 0's shares, and with ReplicaOptions::lane_state_budget_bytes
    // rank 1 bounds its own shares with the same value, least recently used first. A share rank 1 gave up is reported
    // in its block; restore_lane and save_lane_state then decline that state before either rank touches a lane.
    [[nodiscard]] bool lane_state_supported() const override;
    [[nodiscard]] session::RankState capture_lane(std::uint32_t lane, std::uint64_t rows,
                                                  LaneStatePurpose purpose) override;
    [[nodiscard]] bool restore_lane(std::uint32_t lane, const session::RankState& state, std::uint64_t rows) override;
    [[nodiscard]] bool decode_rows_reusable() const override;
    [[nodiscard]] std::uint64_t lane_prefill_rows(const session::RankState& state) const override;
    [[nodiscard]] std::uint64_t lane_reuse_limit(std::uint32_t lane) const override { return local_.lane_reuse_limit(lane); }
    [[nodiscard]] std::string_view lane_prefill_variant(std::uint32_t lane) const override {
        return local_.lane_prefill_variant(lane);
    }
    [[nodiscard]] std::uint64_t lane_restore_alignment() const override { return local_.lane_restore_alignment(); }
    // Lane state files: rank 0 writes / reads its share at file + ".r0" now; the same record makes rank 1 write / read
    // its share of the same handle at file + ".r1" (on its own disk). Both save_lane_state and load_lane_state wait
    // for rank 1's reply (two control messages) so the home never publishes a turn whose rank 1 share failed to write,
    // and a failed rank 1 read or write throws on rank 0 without stopping the pair (rank 1 gives up the failed load
    // handle and keeps running; named-session save_turn / load_turn propagate the error while best-effort disk root
    // persistence degrades cleanly to a cold prefill).
    [[nodiscard]] bool lane_state_files() const override;
    // Multi-rank save/prune/discard serialize control messages over the owner-thread transport link.
    [[nodiscard]] bool lane_state_files_async_safe() const override { return false; }
    void save_lane_state(const session::RankState& state, const std::string& file) override;
    [[nodiscard]] std::optional<std::vector<LaneStateFileDigest>> save_lane_state_digested(
        const session::RankState& state, const std::string& file) override;
    [[nodiscard]] session::RankState load_lane_state(const std::string& file) override;
    [[nodiscard]] bool load_lane_state_verified(
        const std::string& file, std::span<const LaneStateFileDigest> expected,
        session::RankState& out) override;
    [[nodiscard]] std::vector<std::string> lane_state_local_files(const std::string& file) const override;
    void prune_lane_state_generations(const std::string& directory, std::string_view keep_generation) override;
    void discard_lane_state_generation(const std::string& directory, std::string_view generation) override;
    [[nodiscard]] PrefillGroupCapacity prompt_group_capacity() const override;
    [[nodiscard]] std::uint32_t prompt_route_class(std::uint64_t rows) const override;
    void prefill_group(std::span<const CohortPrompt> members) override;
    // Prompt rows inside the decode forward: the limits are rank 0's backend's; the mixed forward runs on both ranks.
    [[nodiscard]] ForwardPromptRows forward_prompt_rows() const override;
    // Generic phase programs of rank 0 (PhaseProgram) replay as the solo calls they are: prefill_scoped per piece and
    // verify, so rank 1 needs no program of its own and the wire carries no new op.
    [[nodiscard]] PhaseProgram phase_program() const override { return local_.phase_program(); }
    [[nodiscard]] bool co_forward_prompt_eligible(const CohortPrefillScope& scope) const override {
        return local_.co_forward_prompt_eligible(scope);
    }
    void verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                             std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) override;
    [[nodiscard]] bool prefill_emits_first() const override;
    [[nodiscard]] std::uint32_t prefill_top(std::uint32_t lane) override;
    [[nodiscard]] std::uint32_t max_window(std::uint32_t lane) const override;
    // Per-request binding and engine control messages are rank-local in effect: like commit / release they ride on the
    // next message (local_ops) or go as their own message, and rank 1's backend receives the same call with the same
    // words (a 64-bit request id travels as two words) at the same point in the call sequence.
    void bind_lane(std::uint32_t lane, std::uint64_t request_id, std::span<const std::uint32_t> traits) override;
    // A sampled request's sampler binds rank 0's lane only and sends nothing: rank 0 decides every sampled id and the
    // ids reach rank 1 as prompt / verify rows. A backend that samples on the device with collective_reads makes
    // rank 1 build its own equal sampler from the policy sent by sample_final / sample_round.
    void bind_sampler(std::uint32_t lane, const std::shared_ptr<TokenSampler>& sampler) override;
    void bind_score_selection(std::uint32_t lane) override;
    void control(std::span<const std::uint32_t> words) override;

    // Delivers the queued commits / releases with no forward (an idle heartbeat for transports with a timeout).
    void keepalive();
    // Owner thread only, at a completed decoder boundary. The control call
    // serializes the final deferred commit ahead of the checkpoint vote.
    // Single-lane v1 bindings require live <= 1; bindings providing
    // ClusterHandoffHooks::quiesce_lanes validate and split live >= 2 lanes
    // immediately without draining (0 B KV wire).
    [[nodiscard]] bool handoff(ClusterOwnership target, std::uint32_t live);
    // Install once before constructing the session. Its queue must outlive
    // admission. Wake an idle owner immediately via its existing control path.
    void bind_handoff(CohortSessionHooks& hooks, GenerationQueue& queue);
    // Delivers the queued operations and ends follow_cohort() on rank 1. Further calls throw std::logic_error.
    // After a failure aborted the link (a transport error, or a rank 0 verify failure) the peer is gone: release() frees
    // only rank 0's lane, close() does nothing, and every other call throws std::runtime_error without touching the
    // link, so a CohortDecoder fails each request as a backend failure and keeps running.
    void close();
    [[nodiscard]] std::uint64_t rounds() const noexcept { return round_; }  // control messages sent
    [[nodiscard]] ReplicaLaneStats lane_state_stats() const noexcept;

private:
    [[nodiscard]] bool local_only() const noexcept;
    void abort_replica(const char* reason) noexcept;
    // Runs rank 0's half of a call already published to rank 1. Rank 1 may be inside the backend's collective (a tensor
    // pair's prefill gathers), so a local failure aborts the link before it propagates, as verify does.
    template<class Call> void run_published(Call&& local, const char* reason);
    void check_open() const;  // runtime_error after an abort, logic_error after close()
    void send(std::uint32_t op, std::uint32_t arg, std::uint32_t flag, std::span<const std::uint32_t> body);
    void defer(std::uint32_t kind, std::span<const std::uint32_t> head, std::span<const std::uint32_t> body);
    void defer_drops();  // the handles of dropped lane states, as records
    void absorb_lane_feedback(std::span<const std::uint32_t> block);  // rank 1's lane state report
    [[nodiscard]] bool peer_holds_lane_state(std::uint64_t handle);    // after rank 1 answered every capture / load

    // Handles of lane states rank 0 dropped since the last message (filled by the states' owners when they go), and
    // the owner of one captured state (rank 0's share plus its handle).
    struct LaneDrops;
    struct LaneShare;

    CohortBackend& local_;
    std::shared_ptr<LaneDrops> lane_drops_;
    std::uint64_t next_lane_handle_ = 0;
    dist::Transport& link_;
    ReplicaOptions options_;
    struct DetachedControl;
    std::unique_ptr<DetachedControl> detached_;
    std::vector<std::uint32_t> deferred_;  // encoded commit / release records not yet on the wire
    std::uint32_t deferred_records_ = 0;
    std::vector<std::uint32_t> body_;
    std::vector<std::uint8_t> prompt_sent_;  // prefill_request: the follower holds the lane's whole prompt
    std::vector<CohortGroup> read_groups_;  // verify groups as both ranks run them (every group read)
    std::uint64_t round_ = 0;
    // Lane states: the handles rank 0's home holds, those of them rank 1 gave up, the request binding of each lane (a
    // declined rank 1 install frees and rebinds the lane), and how far rank 1's report is behind the records sent.
    struct Bind {
        bool bound = false;
        std::uint64_t request_id = 0;
        std::vector<std::uint32_t> traits;
        std::shared_ptr<TokenSampler> sampler;  // rank 0 only (bind_sampler), bound again after a refused restore
        bool score_selection = false;
    };
    std::set<std::uint64_t> lane_live_, peer_absent_;
    std::vector<Bind> binds_;
    ReplicaLaneStats lane_stats_{};
    std::uint64_t lane_feedback_round_ = 0;  // the round whose block answers the last capture / load sent
    std::uint64_t loading_lane_handle_ = 0;  // handle of a load_lane_state in flight (failed load != budget eviction)
    bool lane_records_deferred_ = false, lane_feedback_due_ = false, peer_more_ = false, peer_refused_ = false;
    bool peer_save_failed_ = false, peer_load_failed_ = false;
    bool closed_ = false;
    bool aborted_ = false;  // closed by a failure (abort_replica), not by close()
};

// Rank 1 side: applies rank 0's calls to `local` until close(). Returns the control messages handled.
// A protocol error or a backend failure aborts the link (dist::Transport::abort) and is rethrown.
std::uint64_t follow_cohort(CohortBackend& local, dist::Transport& link, ReplicaOptions options = {});

}  // namespace strix::serve
