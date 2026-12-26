#pragma once
#include "strix/serve/cache_retention.hpp"

#include "strix/profile/decline.hpp"
#include "strix/serve/chat_template.hpp"

#include "strix/serve/short_first.hpp"
#include "strix/token_penalties.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <limits>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::session {
class EmbedTable;
}

namespace strix::levers {
struct LeverSet;
}

namespace strix { struct SamplingHistory; }
namespace strix::serve {

class ConstraintProgram;
struct ThinkingPolicy {
    std::uint32_t max_thinking_tokens = 0, answer_room_tokens = 0, reasoning_limit = 0;
    std::vector<std::uint32_t> closure_ids;
};
struct LogitTransform {
    double presence = 0, frequency = 0, repetition = 1;
    std::vector<std::pair<std::uint32_t, double>> bias;
    // The penalty part: the shared definition every entry point applies (strix/token_penalties.hpp).
    [[nodiscard]] TokenPenalties penalties() const noexcept { return {presence, frequency, repetition}; }
    bool active() const { return penalties().active() || !bias.empty(); }
};
struct TokenScore {
    std::uint32_t id = 0;
    std::optional<double> logprob;
    std::vector<std::pair<std::uint32_t, double>> top;
    bool forced_control = false;
};
// Serial host commits publish scores before token IDs; HTTP readers copy under this lock.
struct SelectionScores {
    mutable std::mutex mutex;
    std::vector<TokenScore> tokens;
};
struct ConstraintSpec {
    LogitTransform transform;
    bool logprobs = false;
    std::uint32_t top_logprobs = 0;
    std::vector<std::uint32_t> prompt_ids;
    std::shared_ptr<SelectionScores> scores = std::make_shared<SelectionScores>();
    // Null for a thinking-only policy: ordinary greedy selection in the answer.
    std::shared_ptr<const ConstraintProgram> program;
    std::vector<std::uint32_t> eos_ids;
    std::optional<std::uint32_t> end_thinking_id;
    bool starts_in_reasoning = false;
    std::optional<ThinkingPolicy> thinking;
    std::string identity; // "json-object" or "strix-json-schema-v1"
};

// Reported by the executing engine, never inferred from decoded output.
struct ConstraintVerdict {
    std::string status = "in_progress";
    bool accepting = false;
    std::string phase = "answer";
    std::string reason;
    std::string execution;
    std::string closure = "natural";
    std::uint32_t reasoning_tokens = 0;
    std::vector<std::uint32_t> forced_ids{};
    std::string execution_fallback{};
    // Host selection cost (wall time, every selected row including rejected window rows): mask build, select
    // (transforms, argmax, scores) and, on MTP windows, the whole row (readback + mask + select).
    std::uint64_t profile_rows = 0, profile_window_rows = 0, profile_known_rows = 0;
    double profile_mask_ms = 0, profile_select_ms = 0, profile_window_row_ms = 0;
    // Mask-ahead: rows whose mask came from the host worker (mask_ms then holds only the wait), and every
    // mask the worker walked with its own time (off the selection thread; includes masks no row needed).
    std::uint64_t profile_ahead_rows = 0, profile_ahead_masks = 0;
    // Rows decided by ranked membership (maximum refused, a next-best logit admitted): no mask walk.
    std::uint64_t profile_ranked_rows = 0;
    double profile_ahead_ms = 0;
};

// Armed instrumentation: one process-wide word, unarmed until a GET /metrics or GET /api/status?detail=1 arms it
// (ApiService). The arming expires: each arming request carries its service's expiry (ApiConfig::observe_expiry_seconds:
// default 60 s, STRIX_SERVE_OBSERVE_EXPIRY_S, 0 = never) and the armed period ends at the latest of its requests' times
// plus their expiries (never, once a request without an expiry armed it), when the process-wide expiry thread disarms;
// the next arming request arms again. Unarmed, every instrumentation path is this one relaxed load: the engine threads
// only read the word (none of them reads a clock or takes a lock for the expiry). What was observed stays across periods.
// The word counts the transitions: odd = armed. Arming (even to odd) and the expiry (odd to even) each add one under the
// arming lock, so it is written once per transition (later scrapes only read it: the line the engine threads read stays
// shared; the time of the last arming request lives elsewhere). A request is observed when it was submitted in an armed
// period and the word still holds that period when it finishes: an expiry (or an expiry and a new arming) in between
// changes it, and since every reader reads this one location, a thread that saw the instrumentation unarmed reads the
// changed word afterwards (no ordering between two variables is needed).
inline std::atomic<std::uint64_t> serve_observe_period_{0};
[[nodiscard]] inline std::uint64_t observe_period() noexcept { return serve_observe_period_.load(std::memory_order_relaxed); }
[[nodiscard]] inline bool observe_armed() noexcept { return (observe_period() & 1U) != 0U; }
// An arming request (HTTP threads): arms when unarmed; the period lasts at least `expiry_seconds` more (0: it does not
// expire). True: this call started a period.
bool observe_arm(double expiry_seconds);
// Permanent arming for services with process-lifetime instrumentation.
inline void observe_arm() { (void)observe_arm(0.0); }
// Ends the armed period now (tests; a service that wants the instrumentation off at once).
void observe_disarm();

struct SamplingParameters {
    double temperature = 0.0; // 0 = greedy (exact)
    double top_p = 1.0;
    std::uint32_t top_k = 0;
    double min_p = 0.0;
    std::uint64_t seed = 0;
    bool seeded = false;
    std::shared_ptr<SamplingHistory> history{};
};

// A coalesced host snapshot: computed prefill and restored cache counts are separate.
enum class GenerationPhase { queued, prefill, decode };
struct GenerationProgress {
    GenerationPhase phase = GenerationPhase::queued;
    std::uint64_t prefilled_tokens = 0, cached_tokens = 0, total_tokens = 0;
    bool operator==(const GenerationProgress&) const = default;
};

// One generation on the engine. on_tokens runs on the engine thread after each completed decode
// step with the newly verified tokens (stop tokens included); returning false stops generation.

// Internal typed family data, never populated from a public session identifier.
// Admission must validate the concrete type before acquiring model state.
struct GenerationContext {
    virtual ~GenerationContext() = default;
    // True only when this context is safe to share read-only across independent
    // SkeletonOrchestrator child jobs (planner + parallel branches) with modified prompts
    // and cleared job.output.
    [[nodiscard]] virtual bool skeleton_safe() const noexcept { return false; }
};

// Optional family presentation. Producers run on the SAME execution owner;
// the shared HTTP drain consumes deltas. No family callback writes HTTP bytes.
class GenerationOutput {
public:
    struct Delta { std::string content, reasoning; Json tool_calls = {}; };
    void publish(Delta delta) {
        if (delta.content.empty() && delta.reasoning.empty() && !delta.tool_calls.size()) return;
        std::lock_guard lock(mutex_); deltas_.push_back(std::move(delta));
    }
    std::vector<Delta> drain() {
        std::lock_guard lock(mutex_); std::vector<Delta> out; out.swap(deltas_); return out;
    }
    // Optional owner-side parser, called at token-piece boundaries before the
    // ticket wakes its HTTP drain. Capture family context weakly: it owns this
    // presentation, while completed tickets may outlive the execution context.
    std::function<bool(std::span<const std::uint32_t>)> consume_tokens = {};
    // Run by the HTTP drain after ticket completion and before reading the final deltas.
    std::function<void()> finish_tokens = {};
    // Tool delimiters are decided by the parser, even when identical bytes occur in content.
    bool tool_frames_parsed = false;
    // True only when this presentation is driven solely by consume_tokens / finish_tokens
    // on the final emitted token stream (safe for SkeletonOrchestrator parent tickets).
    bool skeleton_safe = false;
    // Written by the producer before ticket completion or by finish_tokens.
    AssistantOutput parsed;
    Json receipt;
private:
    std::mutex mutex_;
    std::vector<Delta> deltas_;
};

// Bind a byte-stream parser to the execution owner and HTTP drain. The drain
// finishes the same parser after the last token. Neither callback owns its
// presentation, and parser errors never fall back to raw control bytes.
template<class Parser, class TokenBytes, class Delta, class Output>
std::shared_ptr<GenerationOutput> parsed_generation_output(std::shared_ptr<Parser> parser, TokenBytes bytes,
                                                           Delta delta, Output result) {
    auto output = std::make_shared<GenerationOutput>();
    output->tool_frames_parsed = true;
    const std::weak_ptr<GenerationOutput> weak = output;
    output->consume_tokens = [weak, parser, bytes, delta](std::span<const std::uint32_t> ids) {
        const auto sink = weak.lock();
        if (!sink) return false;
        for (auto id : ids) sink->publish(delta(parser->push(bytes(id))));
        return true;
    };
    output->finish_tokens = [weak, parser, delta, result] {
        if (const auto sink = weak.lock()) {
            sink->publish(delta(parser->finish()));
            sink->parsed = result(parser->output());
        }
    };
    return output;
}

// The rest of a prompt that is still being tokenized (GenerationJob::prompt_tail). `prompt` must hold exactly the
// first prompt.size() ids; take() appends every further id that is final and returns true once the prompt is complete.
// wait: block until at least one more id is final or the prompt is complete. Ids never change once appended.
class PromptTail {
public:
    virtual ~PromptTail() = default;
    virtual bool take(std::vector<std::uint32_t>& prompt, bool wait) = 0;
};

// A reservation is usable only under the committed ownership epoch. The
// erasure keeps the queue independent of the transport and handoff binding.
struct ClusterLease {
    std::shared_ptr<void> guard;
    std::uint64_t epoch = 0;
    bool (*valid)(const void*, std::uint64_t) noexcept = nullptr;
    explicit operator bool() const noexcept { return guard && (!valid || valid(guard.get(), epoch)); }
};

struct GenerationJob {
    std::function<void()> on_admitted; // optional: session preflight passed, before execution
    std::function<void(GenerationProgress)> on_progress; // optional, host-only completed prefill units
    std::shared_ptr<const ConstraintSpec> constraint; // null: existing route; otherwise JSON and/or thinking selection
    CacheRetention cache_retention = CacheRetention::server_policy;
    std::string session_id;
    std::string cache_conversation;
    std::vector<std::uint32_t> prompt;
    // Optional early admission: the prompt is still being tokenized. `prompt` holds the ids final so far (the first
    // chunk at least) and the session runtime appends the rest from here; it runs prefill only on ids it holds and
    // never treats the prompt as complete before the stream is. Queue selection sees the current size. Null: the
    // prompt is complete (every existing caller).
    std::shared_ptr<PromptTail> prompt_tail;
    // chat requests: the prompt's first tokens that render the system prompt and the tools (a prefix every turn of the
    // conversation, and often other conversations, repeat: a prefix cache may snapshot there); 0: none known
    std::uint32_t stable_prefix = 0;
    // named chat sessions (ApiConfig::session_anchor): the prompt's tokens before its generation header, proven
    // against the prompt's own ids. The next turn's prompt repeats them whatever the reply re-renders to (reasoning
    // the client does not send back, stripped whitespace), so a session engine may keep its state there; 0: none
    std::uint32_t session_anchor = 0;
    // Snapshot publication hints. The engine still checks its capture geometry,
    // restore identity, cache permissions and the committed frontier.
    std::optional<std::uint64_t> prefix_intermediate_limit = {};
    std::vector<std::uint32_t> message_starts = {};
    std::uint32_t max_tokens = 256;
    std::vector<std::uint32_t> stop_tokens;
    SamplingParameters sampling;
    // Request field "ngram_draft": true/false forces the context n-gram draft extension on/off for this
    // request; unset = the engine's default (auto: on where admissible, its learned gate decides).
    std::optional<bool> ngram_draft;
    // Request field "draft_depth_max" (batched decoding, measurement): at most this many predictor drafts per
    // cycle for this request (0/absent = the engine's setting). Drafts only: never the request's output.
    std::uint32_t draft_depth_max = 0;
    // Request field "copy_rows" (measurement): the widest context-copy verify window of this request in rows (1..16;
    // <= 8 = no wide copy window; 0/absent = the engine's setting). Drafts only: never the request's output.
    std::uint32_t copy_rows = 0;
    // Request field "window_rows" (measurement): window row budget of the cohort steps this request runs in (1..16;
    // 0/absent = the engine's setting; above 8 the marginal rule still decides). Packing only: never the request's output.
    std::uint32_t window_rows = 0;
    // Request field "tool_draft" (batched decoding): strict tool-call frame proposals on/off for this request;
    // unset = the engine's setting (on by default; STRIX_BATCH_TOOL_DRAFT=0 turns it off). Drafts only.
    std::optional<bool> tool_draft;
    // Request field "ngram_peers" (batched decoding): cross-request lookup on/off for this request's n-gram
    // extension; unset = the engine's setting (STRIX_BATCH_NGRAM_PEERS, off by default). Drafts only.
    std::optional<bool> ngram_peers;
    std::function<bool(std::span<const std::uint32_t>)> on_tokens;
    // Set by GenerationQueue::submit: the request was submitted after the instrumentation armed, so every armed
    // measurement of it (first token, drafts) is complete. Engines measure only these requests. When the armed period
    // expires before the request finishes, the queue reports it as not observed (GenerationTicket::observed), and an
    // engine reports its armed-only measurements only when observation_complete() still holds at its finish (else they
    // stopped at the expiry and are partial).
    bool observed = false;
    std::uint64_t observed_period = 0;  // set by submit: observe_period() then
    [[nodiscard]] bool observation_complete() const noexcept { return observed && observe_period() == observed_period; }
    std::string session; // empty: ordinary scheduler, unchanged numerical route
    std::shared_ptr<GenerationContext> family_context;
    std::shared_ptr<GenerationOutput> output = {};
    std::function<bool()> client_gone = {}; // connection lifetime guarded by the shared frontend
    // Resolves the virtual ids of prompt (strix/session/embed_rows.hpp); null: the prompt holds none.
    std::shared_ptr<const session::EmbedTable> embeds = {};
    // Diagnostic only: record committed publish groups without requesting scores or changing decode.
    bool trace_emissions = false;
    // Installed by the owner queue at admission. All lanes on this loaded engine
    // share its resolved startup values. Prompt-specific decisions are scoped at submission.
    std::shared_ptr<const levers::LeverSet> levers = {};
    // Keep rank ownership through queued, running and cancelled work, even
    // when the HTTP client disconnects before the backend releases the lane.
    ClusterLease cluster_lease{};
    // Unique per validated parallel job. Only siblings may fork this frontier.
    std::shared_ptr<const std::size_t> fork_frontier = {};
    // Intra-request RAM-only shared prefix boundary (e.g. Skeleton-of-Thought planner/branch prompt);
    // unlike stable_prefix, this is never persisted to cross-request disk root caches.
    std::uint32_t ephemeral_prefix = 0;
    // Optional ReplicaRouter block-chain hashes for this request's HTTP prompt (populated by ApiService).
    // Carried onto cached prefix snapshots so eviction telemetry reports the exact chains to forget.
    std::vector<std::uint64_t> prefix_route_chains = {};
    bool prefix_route_chains_tracked = false;
};

struct TokenEmission {
    std::int64_t steady_ns = 0;
    std::uint64_t count = 0;
};

struct GenerationStats {
    int error_status = 0; // request-local HTTP status; zero uses the execution-failure default
    std::string error_code;
    std::optional<ConstraintVerdict> constraint;
    std::uint64_t prompt_tokens = 0, cached_tokens = 0, generated_tokens = 0;
    std::uint64_t cycles = 0, proposed = 0, accepted = 0;
    // Context n-gram extension rows proposed / accepted (0 when it did not run or never opened).
    std::uint64_t ngram_rows = 0, ngram_accepted = 0;
    std::uint64_t tool_rows = 0, tool_accepted = 0; // strict tool-call frame rows (batched decoding, default on)
    std::uint64_t source_shadow = 0, source_scored = 0, source_right = 0, frame_cycles = 0, frame_shadow = 0; // diagnostics
    double queue_ms = 0.0, prefill_ms = 0.0, decode_ms = 0.0;
    // first_token_ms, set by engines for observed requests (GenerationJob::observed): submit to the first published
    // token; engines on GenerationQueue::take/finish measure it from TakenJob::submitted (the queue adds nothing),
    // engines on GenerationQueue::run from their generate() entry (run() adds queue_ms). Absent: not reported.
    // imported_tokens, set by engines for every request: prompt tokens whose state was imported from another device;
    // computed prefill = prompt - cached - imported (the status's prefill rate uses it for every request; the field
    // and the C8 totals are reported for observed requests only).
    std::optional<double> first_token_ms;
    std::uint64_t imported_tokens = 0;
    // "stop" (a stop token), "length" (max_tokens), "context" (context full), "cancelled".
    std::string finish = "length";
    std::string sampling = "greedy";
    // Engine receipts added to the response's "strix" object: (member name, JSON value text). Empty: none.
    std::vector<std::pair<std::string, std::string>> engine_extra;
    // Levers this request asked for (its tier column, explicit setting or --all-on) and did not run, one record each
    // (strix/profile/decline.hpp; DeclineOrigin::request for a resident lever outside the request's regime). The
    // response's "strix" object states them as "declined"; empty: none (the member is absent).
    std::vector<profile::Decline> declined;
    // Steady-clock nanoseconds of the job's execution span, stamped by the queue when the job finishes (0: not
    // stamped). The power receipt of a request is taken over this span, not over the time its response is rendered.
    std::int64_t exec_begin_ns = 0, exec_end_ns = 0;
    bool emission_trace = false;
    std::vector<TokenEmission> token_emissions;
};

// A request-local failure preserves its terminal receipt without poisoning the engine.
class GenerationRequestError : public std::runtime_error {
public:
    GenerationRequestError(GenerationStats result, const std::string& message)
        : std::runtime_error(message), stats(std::move(result)) {}
    GenerationStats stats;
};

class GenerationEngine {
public:
    virtual ~GenerationEngine() = default;
    virtual GenerationStats generate(GenerationJob& job) = 0;
    [[nodiscard]] virtual std::uint64_t context_tokens() const = 0;
    // The sampling modes this engine executes; others are rejected or downgraded by the API.
    [[nodiscard]] virtual bool supports_sampling() const { return false; }
    [[nodiscard]] virtual bool supports_constraints() const { return false; }
    [[nodiscard]] virtual bool supports_logit_transforms() const { return false; }
    [[nodiscard]] virtual bool supports_sampled_transforms() const { return false; }
    [[nodiscard]] virtual bool supports_thinking_budget() const { return false; }
    [[nodiscard]] virtual bool supports_sampled_thinking_budget() const { return false; }
    // GenerationJob::embeds (prompts with provided rows, e.g. images): the serial owner admits them only when true.
    [[nodiscard]] virtual bool supports_embed_rows() const { return false; }
    [[nodiscard]] virtual std::vector<std::string> constraint_execution_routes() const { return {}; }
};

// A request in flight: the engine thread publishes tokens into it and the HTTP thread drains them.
class GenerationTicket {
public:
    // Streaming drains opt in after binding their callbacks. Negative means
    // no streaming consumer. Zero means no complete visible delta yet.
    void track_visibility() noexcept { visible_at_.store(0); }
    void request_visibility() noexcept { visibility_requested_.store(true); }
    void visible_delta() noexcept {
        if (visibility_requested_.load()) visible_at_.store(visible_clock());
    }
    [[nodiscard]] double visible_age_ms() const noexcept {
        const auto stamp = visible_at_.load();
        if (stamp < 0) return -1.0;
        if (stamp == 0) return std::numeric_limits<double>::infinity();
        return static_cast<double>(visible_clock() - stamp) / 1000.0;
    }

    // HTTP side.
    void cancel() noexcept { cancelled_.store(true); notify(); }
    [[nodiscard]] bool cancelled() const noexcept { return cancelled_.load(); }
    // Waits for new tokens or completion (or the timeout); returns the new tokens.
    // wake_on_cancel false: a cancellation does not end the wait (a caller that cancelled waits for the finish)
    std::vector<std::uint32_t> wait(std::chrono::milliseconds timeout, bool& done, bool wake_on_cancel = true);
    // Wait without consuming tokens until session admission or completion.
    // Ends the current (or next) wait() without tokens: an engine that hands output to the HTTP thread by another
    // path (Gemma4's batched deltas) wakes it instead of the HTTP thread polling.
    void wake();
    bool wait_admission(std::chrono::milliseconds timeout);
    void admit();
    [[nodiscard]] std::shared_ptr<GenerationOutput> output() const { return output_; }
    void attach_output(std::shared_ptr<GenerationOutput> output) { output_ = std::move(output); }
    [[nodiscard]] GenerationProgress progress() const;
    [[nodiscard]] GenerationStats stats() const;
    [[nodiscard]] std::string error() const;
    // Engine side. Progress replaces the snapshot without allocating or waking the HTTP thread.
    void report_progress(GenerationProgress progress);
    bool publish(std::span<const std::uint32_t> tokens);
    // Ordinary cohort output: make decode progress and the IDs visible together.
    bool publish_decode(std::uint64_t prompt_tokens, std::span<const std::uint32_t> tokens);
    void finish(GenerationStats stats, std::string error = {});
    // Waiting jobs ahead; running jobs do not contribute. The immutable submission
    // snapshot is safe to expose even if the engine takes the job before headers.
    [[nodiscard]] std::uint64_t submitted_queue_position() const noexcept { return submitted_queue_position_; }
    [[nodiscard]] std::uint64_t queue_position() const noexcept { return queue_position_.load(); }
    // The job was submitted after the instrumentation armed (GenerationJob::observed; fixed before the job is queued) and
    // its armed period did not expire before it finished (the queue clears it then, before finishing the ticket).
    [[nodiscard]] bool observed() const noexcept { return observed_; }
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> first_token_at() const;
    [[nodiscard]] std::optional<double> measured_first_token_ms() const;
    std::atomic<std::uint64_t> queue_position_{0};
private:
    void notify();
    bool publish_impl(std::span<const std::uint32_t>, std::optional<std::uint64_t> prompt_tokens);
    [[nodiscard]] bool has_tokens() const noexcept { return staged_count_ != 0U || !pending_.empty(); }
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<std::uint32_t> pending_;
    // Ordinary replies fit while the consumer keeps up. A slow reader spills into pending_ in order.
    std::array<std::uint32_t, 16> staged_ids_;
    std::size_t staged_count_ = 0;
    bool trace_emissions_ = false;
    std::vector<TokenEmission> token_emissions_;
    std::shared_ptr<GenerationOutput> output_;
    GenerationProgress progress_;
    GenerationStats stats_;
    std::string error_;
    bool admitted_ = false;
    bool done_ = false;
    bool woken_ = false;
    static std::int64_t visible_clock() noexcept {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    std::atomic<std::int64_t> visible_at_{-1};
    std::atomic<bool> visibility_requested_{false};
    std::atomic<bool> cancelled_{false};
    bool observed_ = false;
    std::optional<std::chrono::steady_clock::time_point> first_token_at_;
    std::optional<double> measured_first_token_ms_;
    std::uint64_t submitted_queue_position_ = 0;
    std::uint64_t period_ = 0;  // observe_period() at submit
    friend class GenerationQueue;
};

// A job taken by a batching engine (GenerationQueue::take). on_tokens already publishes into the
// ticket; the engine reports the end with GenerationQueue::finish.
struct TakenJob {
    GenerationJob job;
    std::shared_ptr<GenerationTicket> ticket;
    std::chrono::steady_clock::time_point submitted, started;
    bool reordered = false;  // selection left older queue entries behind
};

// Fixed-bucket histogram (cumulative only when rendered): counts[i] = observations <= bounds[i] and > bounds[i - 1];
// counts[N] = above the last bound.
template <std::size_t N>
struct ObserveHistogram {
    std::array<std::uint64_t, N + 1> counts{};
    double sum = 0.0;
    std::uint64_t count = 0;
    // the bucket of a value (N: above the last bound), N + 1 when it is not an observation (NaN, negative, absurd)
    static std::size_t bucket(double value, const std::array<double, N>& bounds) noexcept {
        if (!(value >= 0.0) || value > 1e12) return N + 1;
        std::size_t i = 0;
        while (i < N && value > bounds[i]) ++i;
        return i;
    }
    void add(std::size_t i, double value) noexcept {
        if (i > N) return;
        ++counts[i];
        sum += value;
        ++count;
    }
    void observe(double value, const std::array<double, N>& bounds) noexcept { add(bucket(value, bounds), value); }
};
inline constexpr std::array<double, 10> ttft_seconds_bounds{0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0};
inline constexpr std::array<double, 12> decode_tok_s_bounds{1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 75.0, 100.0};

// What the queue observed: observed requests (submitted after arming) that finished without an error; the prompt
// accounting only of those that produced a token (their prompt was read). It sums every armed period (an expiry keeps it).
struct ObserveSnapshot {
    std::uint64_t requests = 0, prompt_tokens = 0, cached_tokens = 0, imported_tokens = 0, computed_tokens = 0;
    ObserveHistogram<ttft_seconds_bounds.size()> ttft_seconds;            // from first_token_ms, when reported
    ObserveHistogram<decode_tok_s_bounds.size()> decode_tokens_per_second; // generated / decode time, >= 2 tokens
};

// One observed request's contribution, computed before the queue lock (which then only adds it). No member
// initializers: an unobserved request never initializes one; GenerationQueue::observe_delta() sets every member.
struct ObserveDelta {
    std::uint64_t requests, prompt_tokens, cached_tokens, imported_tokens, computed_tokens;
    std::size_t ttft_bucket, decode_bucket;  // N + 1: none
    double ttft_seconds, decode_tokens_per_second;
};

struct QueueSnapshot {
    std::uint64_t queued = 0, running = 0, completed = 0, failed = 0, cancelled = 0;
    std::uint64_t prompt_tokens = 0, cached_tokens = 0, generated_tokens = 0;
    double busy_seconds = 0.0;
};

// FIFO is the default; MiniMax short-first also gives cancellation precedence.
// Serial generate() measures TTFT from entry, unlike native batched producers.
enum class QueueCompletion { taken, serial };

// Generation jobs executed on the thread that calls run() or take().
class GenerationQueue {
public:
#ifdef STRIX_SERVE_QUEUE_TEST
    inline static std::chrono::steady_clock::time_point (*test_now)() = std::chrono::steady_clock::now;
#endif
    // Stable layout across production owners and instrumented replay queues.
    // Only test builds update these counters; ordinary queue operations keep
    // their existing fast path. Shared archives must agree on member offsets.
    struct Work { unsigned take_locks = 0, cancel_visits = 0, selection_visits = 0, lookahead_locks = 0, lookahead_visits = 0; };
    mutable Work work;
    explicit GenerationQueue(std::size_t max_queued = 64) : max_queued_(max_queued) {}
    // Lazily capture after engine initialization, before request admission or execution.
    [[nodiscard]] const std::shared_ptr<const levers::LeverSet>& request_levers() const;
    // Install before starting the owner. HTTP wakeups share the existing idle wait.
    void set_idle_control(std::function<void()> control) { idle_control_ = std::move(control); }
    void wake_control();
    // Wait without reserving/removing a candidate. Timed owners use this for
    // idle protocol deadlines and bounded control work. A blocked FIFO head
    // must pass generation_ready=false to avoid waking repeatedly on itself.
    // Control callbacks retain take()'s outside-the-lock dispatch semantics.
    void wait_for_work_until(std::chrono::steady_clock::time_point deadline,
                             bool generation_ready = true) {
        std::function<void()> control;
        {
            std::unique_lock lock(mutex_);
            ready_.wait_until(lock, deadline, [&] {
                return stopping_ || control_pending_ || (generation_ready && !entries_.empty());
            });
            if (control_pending_ && !stopping_) {
                control_pending_ = false;
                control = idle_control_;
            }
        }
        if (control) control();
    }
    // nullptr when the queue is full or shut down.
    std::shared_ptr<GenerationTicket> submit(GenerationJob job);
    // Atomic queue admission, without waiting for any execution slot.
    // Empty result means no child was admitted.
    std::vector<std::shared_ptr<GenerationTicket>> submit_group(std::vector<GenerationJob> jobs);
    // Runs jobs until shutdown(); `observe` (optional) sees every finished job's stats.
    void run(GenerationEngine& engine, const std::function<void(const GenerationStats&)>& observe = {});
    // One FIFO entry, including cancelled work, with run()'s idle-control wake
    // boundary. No cancellation sweep or completion occurs during reservation.
    std::optional<TakenJob> take_serial(bool wait);
    // Batching engines, which decode several jobs at once and take new ones between steps instead of
    // run(): chooses a job with the requested policy (FIFO by default), waiting when `wait`.
    // nullopt when none is queued; cancelled entries are finished here. Selection preserves
    // submission times and updates arrival-order queue positions after removal.
    std::optional<TakenJob> take(bool wait, bool short_first = false);
    std::optional<TakenJob> take_ordered(bool wait, QueueSelection selection,
        const std::function<bool(std::chrono::steady_clock::time_point)>& reorder = {});
    // Under the queue lock, reorder may veto short-first using the FIFO head's submission time;
    // timed_eligible sees original submission times. Callbacks must not re-enter the queue.
    std::optional<TakenJob> take(bool wait, QueueSelection selection,
        const std::function<bool(const GenerationJob&)>& eligible = {},
        const std::function<bool(std::chrono::steady_clock::time_point)>& reorder = {},
        const std::function<bool(const GenerationJob&, std::chrono::steady_clock::time_point)>& timed_eligible = {},
        const std::function<void()>& overtake_blocked = {});
    // When supplied, blocked is written under the SAME lock as the failed
    // selection: true only for an observed inadmissible head, false for an
    // exhausted/empty observation. Pass !blocked to wait_for_work_until; a later
    // submission must not be reclassified by a separate has_queued_work read.
    std::optional<TakenJob> take(bool wait, QueueSelection selection,
        const std::function<bool(const GenerationJob&)>& eligible,
        const std::function<bool(std::chrono::steady_clock::time_point)>& reorder,
        const std::function<bool(const GenerationJob&, std::chrono::steady_clock::time_point)>& timed_eligible,
        const std::function<void()>& overtake_blocked, bool* blocked);
    // Explicit QueueSelection calls process only the initial batch; retry nullopt until stopping.
    // The bool/default API retains upstream FIFO/DeepSeek cancellation and wait semantics.
    [[nodiscard]] bool has_queued_work() const;
    // Idle owner loops: block until work is queued, the queue stops, or the deadline passes, instead of polling with
    // a short sleep. A control wake (wake_control) does not end the wait: take(false) never clears it, so waking on it
    // would spin. Returns has_queued_work() at return.
    bool wait_work_until(std::chrono::steady_clock::time_point deadline) const;
    [[nodiscard]] bool has_waiting(const std::function<bool(const GenerationJob&, std::chrono::steady_clock::time_point)>& eligible) const;
    // At most `max` waiting (not cancelled) entries in queue order, under the queue lock. The visitor must
    // be cheap (no cache lock, no hashing) and must not re-enter the queue; it returns false to stop.
    void visit_waiting(std::size_t max,
        const std::function<bool(const GenerationJob&, const std::shared_ptr<GenerationTicket>&)>& visit) const;
    // The end of a taken job: fills queue_ms, updates the totals and finishes its ticket.
    // Engines may call it inside their own timed regions (a batching runner that times a prompt unit and completes a
    // request in it). The observation it adds reads and writes only the queue's own counters, never an engine's
    // scheduling state; its cost is fixed: one branch unarmed, and armed a contribution computed from the job's stats
    // before the lock plus a few additions under it (no allocation, no syscall). A runner's timed region that encloses
    // the call therefore sees at most that constant, on top of the totals update it already contained.
    void finish(TakenJob& job, GenerationStats stats, std::string error = {},
        const std::function<void(const GenerationStats&)>& observe = {},
        QueueCompletion protocol = QueueCompletion::taken);
    [[nodiscard]] bool stopping() const;
    // Close admission atomically with submit, preserving all accepted work and the owner loop.
    // Returns true only on the first call.
    bool begin_drain();
    [[nodiscard]] bool draining() const;
    [[nodiscard]] bool drained() const;
    // Direct backend work outside generation (for example feature export) shares drain admission.
    bool try_begin_external_work();
    void finish_external_work();
    void shutdown();
    [[nodiscard]] QueueSnapshot snapshot() const;
    [[nodiscard]] ObserveSnapshot observed() const;
    [[nodiscard]] ObserveSnapshot latency() const;
private:
    void enqueue_locked(GenerationJob job, const std::shared_ptr<GenerationTicket>& ticket);
    std::optional<TakenJob> take_selected(bool wait, QueueSelection selection, bool cancel_first, bool finite,
        const std::function<bool(const GenerationJob&)>& eligible = {},
        const std::function<bool(std::chrono::steady_clock::time_point)>& reorder = {},
        const std::function<bool(const GenerationJob&, std::chrono::steady_clock::time_point)>& timed_eligible = {},
        const std::function<void()>& overtake_blocked = {},
        bool* blocked = nullptr);
    static bool still_observed(GenerationTicket& ticket) noexcept;
    static ObserveDelta observe_delta(const GenerationStats& stats, const std::string& error,
        std::optional<double> fallback_first_token_ms = std::nullopt) noexcept;
    static void add_observed(ObserveSnapshot& target, const ObserveDelta& d) noexcept;
    void observe_locked(const ObserveDelta& d) noexcept;
    struct Entry { GenerationJob job; std::shared_ptr<GenerationTicket> ticket; std::chrono::steady_clock::time_point submitted; std::uint32_t overtakes = 0; };
    mutable std::mutex mutex_;
    mutable std::condition_variable ready_;  // mutable: wait_work_until is const
    std::deque<Entry> entries_;
    std::size_t max_queued_;
    mutable std::once_flag request_levers_once_;
    mutable std::shared_ptr<const levers::LeverSet> request_levers_;
    bool stopping_ = false;
    bool draining_ = false;
    std::uint64_t external_running_ = 0;
    bool control_pending_ = false;
    std::function<void()> idle_control_;
    QueueSnapshot totals_;
    ObserveSnapshot observed_;
    ObserveSnapshot latency_;
};

}  // namespace strix::serve
