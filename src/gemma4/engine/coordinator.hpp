#pragma once

#include "strix/session/prompt_windows.hpp"

#include "gemma4/contracts/g4_types.hpp"
#include "gemma4/dflash/dflash.hpp"
#include "auto_policy.hpp"
#include "native_memory.hpp"
#include "strix/env_flags.hpp"
#include "strix/serial_request.hpp"
#include "strix/serve/deployment.hpp"
#include "strix/serve/json.hpp"
#include "strix/spec/lane/round_depth.hpp"
#include "strix/spec/prompt_taps.hpp"
#include "strix/token_sampling.hpp"
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>

// Optional DraftSession hooks for autoregressive drafters are available (e4b-eagle / MTP check these).
#define STRIX_G4_DRAFT_ROWS_API 1
#define STRIX_G4_DRAFT_KV_API 1
// DraftSession::multi_stream_candidate (auto drafting at >1 live stream, window <= k cap).
#define STRIX_G4_DRAFT_MULTI_API 1
// DraftSession::confidence_capable / propose_confident (drafter-confidence-gated C1 window, STRIX_G4_MTP_CONF).
#define STRIX_G4_DRAFT_CONFIDENCE_API 1

namespace strix::serve { struct SamplingParameters; }

#include "strix/serve/cohort_decode.hpp"

namespace strix::gemma4::engine {

// Backends own cache allocation and transaction type. Scheduling knows only the frozen
// Target/RowPlan/KvTxn contract. All assets and the backend outlive the coordinator.
// Rows of the next prompt chunk the coordinator gives prefill_rows for one stream alone (no decode budget):
// chunks end on multiples of `chunk` or at the anchor. Up to eight tail rows and the anchor do not go to
// prefill_rows. 0 = none left. The two-node route (pair.hpp) schedules its stage A with the same rule.
[[nodiscard]] inline std::size_t prompt_chunk_rows(std::size_t prompt, std::size_t processed, std::uint64_t position,
                                                  std::size_t chunk) {
    return session::prompt_windows::next_aligned_chunk(prompt, processed, position, chunk, 8, 1);
}
[[nodiscard]] inline auto prompt_prefix(std::size_t prompt, std::size_t chunk) {
    return session::prompt_windows::grouped_prefix(prompt, chunk, prompt_chunk_rows);
}
class StreamState {
public:
    virtual ~StreamState() = default;
    virtual std::unique_ptr<KvTxn> begin() = 0;
    [[nodiscard]] virtual std::uint64_t frontier() const = 0;
    [[nodiscard]] virtual std::string digest() const = 0;
    // Optional read-only KV view of a producing target layer (MTP drafters): committed snapshot + optional overlay of
    // `transaction`. The coordinator drafts before any candidate row exists, so it passes nullptr. false = unavailable.
    virtual bool kv_view(std::uint32_t layer, const KvTxn* transaction, KvView& out) const {
        (void)layer; (void)transaction; (void)out; return false;
    }
    // Optional: a new stream admitting `admitted` positions whose committed state equals this one byte for byte
    // (same digest; the same passes give the same outputs). nullptr = unsupported.
    [[nodiscard]] virtual std::unique_ptr<StreamState> fork(std::uint32_t admitted) const { (void)admitted; return nullptr; }
    // Retained object + backing allocation bytes, excluding allocator bookkeeping.
    // Unknown payloads must not claim a complete host retention budget.
    [[nodiscard]] virtual std::optional<std::uint64_t> retained_bytes() const { return std::nullopt; }
    // The same bytes where the state can state them even though retained_bytes() is withheld by the backend's
    // accounting activation (the device's legacy default route keeps its estimate-only receipt). Read by the cohort
    // route's prefix retention; the Coordinator's prefix and turn caches charge through retained_bytes() only.
    [[nodiscard]] virtual std::optional<std::uint64_t> payload_bytes() const { return retained_bytes(); }
    [[nodiscard]] virtual std::optional<memory::Payload> native_payload() const { return {}; }
    // Called once by the coordinator right after the stream is created or forked for a request (before any pass):
    // `prompt_tokens` of the request and `lanes` = requests live on the coordinator including this one. A backend
    // whose numerics depend on the request regime (the TURBO decode attention bands) binds them here.
    virtual void bind_request(std::uint32_t prompt_tokens, std::uint32_t lanes) { (void)prompt_tokens; (void)lanes; }
    // The decode attention form bind_request chose for this request (for example "exact" or "g4-dattn-f2": the KV
    // precision its decode reads), named in the request's receipt. Empty when the backend has no per-request form (the
    // process form of the effective configuration applies).
    [[nodiscard]] virtual std::string decode_attention() const { return {}; }
};
// The per-request decode attention resolver of a serving backend: strix::attn::cache_shadow::Form value (0 exact,
// 2 kv8) of a request with `prompt_tokens`, a stream admitting `admitted` positions and `lanes` live requests. It is
// the profile resolution the one-prompt CLI uses (profile::resolve + its decode regime), called per request.
using DecodeAttentionBands = std::function<std::int32_t(std::uint32_t prompt_tokens, std::uint32_t admitted, std::uint32_t lanes)>;
// Many-row prompt prefill observer, bound by the two-node route (pair.hpp PairDecoder) and empty otherwise: begin()
// runs before the first chunk of a prompt prefilled from position 0, chunk() after every single-stream chunk call.
// While begin() has engaged the observer (it returns true) a multi-stream prefill call refuses.
struct PromptPrefillHook {
    std::function<bool(std::span<const std::uint32_t> prompt)> begin;
    std::function<void()> chunk;
    std::function<bool()> engaged;
};
inline PromptPrefillHook prompt_prefill_hook;
// Rows of one exact many-row prefill call (no logits): taps per row and, when
// requested, the final-norm hidden rows that RowPlan::export_hidden returns: every row for HiddenDemand::all_rows;
// for last_committed at least the call's (each item's) last row: one row, or every row from a backend that
// does not narrow (the consumer reads the last).
// A backend may return either as a view of its own memory instead (valid until
// its next prefill_rows call), and may omit taps nobody asked for.
struct PrefillRows {
    std::vector<float> taps, hidden;
    std::uint32_t tap_width = 0;
    std::span<const float> tap_view, hidden_view;
    spec::DeviceTapRows device_taps;
    // Prefill levers that ran for this call (receipt counters, prefill::Lever bits).
    std::uint32_t levers = 0;
    double host_ms = 0; // backend host time outside its device work (receipt timings.prefill_host_ms)
    [[nodiscard]] std::span<const float> tap_rows() const { return tap_view.empty() ? std::span<const float>(taps) : tap_view; }
    [[nodiscard]] std::span<const float> hidden_rows() const { return hidden_view.empty() ? std::span<const float>(hidden) : hidden_view; }
    [[nodiscard]] spec::PromptRows prompt_rows(std::size_t count, std::size_t width, HiddenDemand wanted,
                                                spec::TapRequest request, bool finite_checked) const {
        auto exported = wanted == HiddenDemand::none ? std::span<const float>{} : hidden_rows();
        if (wanted == HiddenDemand::last_committed && exported.size() == count * width) exported = exported.last(width);
        if (tap_width != 5U * width || (wanted == HiddenDemand::last_committed && exported.size() != width) ||
            (wanted == HiddenDemand::all_rows && exported.size() != count * width))
            throw std::invalid_argument("invalid backend prefill layout");
        const spec::PromptRows result{tap_width, width, tap_rows(), device_taps, exported};
        result.validate(count, request, finite_checked);
        return result;
    }
};
// One stream's prompt chunk in a batched prefill call.
struct PrefillItem {
    KvTxn* transaction = nullptr;
    std::span<const std::uint32_t> tokens;
};
class Backend : public Target {
public:
    // Optional exact many-row prefill (prefill-exact). prefill_rows evaluates
    // consecutive positions of a fresh transaction; its committed KV, taps and
    // hidden rows equal forward_rows passes over the same rows. 0 = unsupported.
    // TapRequest::none may omit taps. A resident request may return host rows instead.
    [[nodiscard]] virtual std::size_t prefill_chunk_rows() const { return 0; }
    // true when prefill_rows writes the same KV, taps and hidden bytes as forward_rows passes over the same rows
    // under this backend's decode identity; then where prompt chunks end cannot change outputs. false (default)
    // for a prefill whose arithmetic differs from decode (an int8-activation decode beside an FP32 prefill, a WMMA
    // prefill identity): the coordinator keeps prompt chunk boundaries independent of scheduling.
    [[nodiscard]] virtual bool prefill_matches_decode() const { return false; }
    // A qualified many-row route can defer a drafter's replaceable hidden row until later prompt rows.
    [[nodiscard]] virtual bool defer_prefill_draft_hidden() const { return false; }
    virtual PrefillRows prefill_rows(KvTxn& transaction, std::span<const std::uint32_t> tokens, HiddenDemand hidden, spec::TapRequest taps) {
        (void)transaction; (void)tokens; (void)hidden; (void)taps;
        throw std::logic_error("backend has no many-row prefill");
    }
    // Whether this backend's prefill route has a byte record for batched passes; false keeps one call per stream.
    virtual bool prefill_batch_supported() const { return false; }
    // Distinguish chunks that need their own arithmetic from chunks that can share the pass.
    // Zero is a solo pass. Other values only group with the same route class.
    virtual std::uint32_t prefill_batch_class(std::size_t rows, HiddenDemand) const {
        return prefill_batch_supported() && (prefill_matches_decode() || rows > 8U) ? 1U : 0U;
    }
    // Several streams' fresh transactions in one many-row pass, at most prefill_chunk_rows() rows in total: one
    // PrefillRows per item, each equal to prefill_rows on that item alone. Called only for admitted batch classes.
    virtual std::vector<PrefillRows> prefill_rows_batch(std::span<const PrefillItem> items, HiddenDemand hidden, spec::TapRequest taps) {
        (void)items; (void)hidden; (void)taps;
        return {};
    }
    // Capped logits of one final-norm hidden row, equal to forward_rows' logits
    // for that row. false = unsupported.
    virtual bool head_logits(std::span<const float> hidden, std::vector<float>& logits) {
        (void)hidden; (void)logits;
        return false;
    }
    // Exact input continuation requires qualified arithmetic and complete rollback copies.
    [[nodiscard]] virtual bool input_continuation_supported() const { return false; }
    // Separate native cache-work admission. Unknown by default; this never
    // derives device scratch from HostTarget worker geometry.
    [[nodiscard]] virtual std::optional<std::uint64_t> native_turn_work_bound() const { return {}; }
    // Existing device/pinned buffer payload only; not full service memory/RSS.
    [[nodiscard]] virtual std::optional<memory::Payload> native_buffer_payload() const { return {}; }
    [[nodiscard]] virtual bool uses_packed_serve() const { return false; }
    // Guaranteed minimum allocation for a prefix fork trimmed to its frontier.
    // Unknown layouts leave it at zero. The owner still charges the actual copy.
    [[nodiscard]] virtual std::uint64_t prefix_payload_floor(std::uint32_t) const { return 0; }
    virtual std::unique_ptr<StreamState> create_stream() = 0;
    virtual std::unique_ptr<StreamState> create_stream(std::uint32_t admitted_context) {
        (void)admitted_context;
        return create_stream();
    }
    [[nodiscard]] virtual const ModelConfig& config() const = 0;
    [[nodiscard]] virtual strix::serve::Json identity() const = 0;
    // A row-only backend uses decode for every prompt position. A many-row
    // implementation must also name and confirm its actual prompt arithmetic.
    [[nodiscard]] bool exact_prompt_state(const strix::serve::Json& resolved) const {
        const auto matches = [&](const char* name, std::string_view expected) {
            const auto* value = resolved.find(name);
            return value && value->is_string() && value->as_string() == expected;
        };
        return matches("identity",arithmetic_id) && matches("cache_dtype","F32") && !resolved.find("rot_lut") &&
            (!resolved.find("decode_attention") || matches("decode_attention","exact")) &&
            (!resolved.find("prefill_identity") || matches("prefill_identity","prefill-exact")) &&
            (!prefill_chunk_rows() || (resolved.find("prefill_identity") && prefill_matches_decode()));
    }
    // Returns a resident read-only alias only for this exact host matrix.
    // An empty result requests the explicit copy fallback.
    [[nodiscard]] virtual LinearView resident_embedding(LinearView source) const {
        (void)source;
        return {};
    }
    [[nodiscard]] virtual LinearView resident_head(LinearView source) const {
        return resident_embedding(source);
    }
};
class DraftSession : public gemma4::DraftContext {
public:
    virtual std::array<std::uint32_t, 7> propose(std::uint32_t anchor, std::uint64_t position) = 0;
    // Optional hooks for autoregressive drafters (e4b-eagle). Defaults keep DFlash behaviour and bytes unchanged.
    // The admitted window k is known before drafting, because chained draft cost grows with depth.
    virtual std::array<std::uint32_t, 7> propose_window(std::uint32_t anchor, std::uint64_t position, std::uint32_t k) {
        (void)k;
        return propose(anchor, position);
    }
    // Called once after creation with the request's own stream (drafters that read committed target KV).
    virtual void attach(StreamState& state) { (void)state; }
    // Final-norm hidden rows this session reads from the target (RowPlan::export_hidden; none = zero cost).
    // last_committed: stage_rows reads only the hidden of positions.back(); the caller then passes that one row with
    // the group holding the last committed row (hidden may also hold every row of the group: the last is read) and
    // empty hidden with the other groups, so prefill keeps no other row alive. all_rows: one row per position.
    [[nodiscard]] virtual HiddenDemand hidden_demand() const { return HiddenDemand::none; }
    // false: stage_rows ignores its taps, so prompt prefill may skip copying them.
    [[nodiscard]] virtual bool wants_taps() const { return true; }
    [[nodiscard]] virtual spec::TapRequest prompt_taps() const {
        return wants_taps() ? spec::TapRequest::host : spec::TapRequest::none;
    }
    virtual void stage_prompt(const spec::PromptGroup& group) {
        if (group.device && wants_taps()) throw std::logic_error("drafter requires host taps");
        stage_rows(group.taps, group.hidden, group.next, group.positions);
    }
    // true: a drafter whose cost grows per depth from a small base (MTP). Only such sessions are planned, probed
    // or measured by the multi-stream auto policy; it still admits them only on their measured cost. Default
    // false keeps DFlash (fixed block cost) C1-only exactly as before.
    [[nodiscard]] virtual bool multi_stream_candidate() const { return false; }
    // Side-effect-free capability before renting or copying a target stream.
    // seed() still validates this particular payload after attach().
    [[nodiscard]] virtual bool can_seed_prompt() const { return false; }
    // Optional: start from a committed prefix restored without staging its rows. tokens = the committed tokens
    // [0, F) followed by the token after them; hidden = the final hidden row of position F-1 (empty when
    // hidden_demand() is none). Must leave the session as staging and publishing those rows would. false = unsupported.
    virtual bool seed(std::span<const std::uint32_t> tokens, std::span<const float> hidden) {
        (void)tokens; (void)hidden; return false;
    }
    // Drafter-confidence-gated window (ConfidenceConfig): the session drafts in chunks up to kmax depths, stopping
    // once the cumulative top-1 probability falls below tau, and returns the window to verify (<= drafted <= kmax)
    // plus the depths it drafted. Only confidence_capable() sessions are asked; the default keeps propose_window.
    struct Confident {
        std::array<std::uint32_t, 7> tokens{};
        std::uint32_t window = 0, drafted = 0;
        bool rule = true; // false: the window did not come from the confidence rule (prompt-lookup proposal)
    };
    // Return the actual number of proposals when a drafter cannot fill its admitted window.
    virtual Confident propose_admitted(std::uint32_t anchor, std::uint64_t position, std::uint32_t k, bool forced) {
        (void)forced;
        return {propose_window(anchor, position, k), k, k, false};
    }
    // A native drafter can submit a lane's proposal before another lane
    // waits for its result. Returning false keeps the existing scalar offer.
    struct RoundProposal {
        Confident draft;
        double draft_ms = 0.0;
    };
    virtual bool enqueue_proposal(const strix::serve::CohortProposal&) { return false; }
    // A caller which already chose the model arm may enqueue through a hybrid too.
    virtual bool enqueue_model_proposal(const strix::serve::CohortProposal& lane) { return enqueue_proposal(lane); }
    virtual RoundProposal finish_proposal() { throw std::logic_error("Gemma4: no pending draft offer"); }
    [[nodiscard]] virtual bool confidence_capable() const { return false; }
    // The window configuration this session runs with: an env-explicit config as is, a per-drafter (default ON) one
    // resolved from the drafter's config file / builtin default. Non-capable sessions never run the window.
    [[nodiscard]] virtual ConfidenceConfig resolve_confidence(const ConfidenceConfig& config) const {
        return confidence_capable() ? config : ConfidenceConfig{};
    }
    virtual Confident propose_confident(std::uint32_t anchor, std::uint64_t position, std::uint32_t kmax,
                                        const ConfidenceConfig& config) {
        (void)config;
        return {propose_window(anchor, position, kmax), kmax, kmax};
    }
    // Committed rows plus the token that follows each row (prompt[j+1] in prefill, verdict.emitted[j] in decode)
    // and, when wanted, their hidden rows. Same staging/publication protocol as stage().
    virtual void stage_rows(std::span<const float> taps, std::span<const float> hidden,
                            std::span<const std::uint32_t> next_tokens, std::span<const std::uint64_t> positions) {
        (void)hidden;
        (void)next_tokens;
        stage(taps, positions);
    }
    // The coordinator stages accepted taps before target commit, then publishes
    // draft context. Device sessions override these with C's atomic stage API.
    virtual void stage(std::span<const float> taps, std::span<const std::uint64_t> positions) {
        pending_taps_.assign(taps.begin(),taps.end());
        pending_positions_.assign(positions.begin(),positions.end());
    }
    virtual void publish() { append(pending_taps_,pending_positions_); discard(); }
    virtual void discard() noexcept { pending_taps_.clear(); pending_positions_.clear(); }
    // Session-specific receipt fields (prompt lookup); default adds nothing, so other sessions' receipts are unchanged.
    virtual void report(strix::serve::Json& receipt) const { (void)receipt; }
    // Full lane checkpoint support is separate from prompt seeding. A clone
    // must freeze every proposal/context cursor and bind the supplied stream.
    // Unsupported drafters refuse full snapshots; prompt reuse still seeds a
    // fresh drafter through seed(), and never inherits sampling state.
    virtual std::unique_ptr<DraftSession> clone(StreamState&) const { return nullptr; }
private:
    std::vector<float> pending_taps_;
    std::vector<std::uint64_t> pending_positions_;
};
[[nodiscard]] inline spec::TapRequest prompt_taps(const DraftSession* draft) {
    return draft ? draft->prompt_taps() : spec::TapRequest::none;
}
struct DraftRoundOffer {
    DraftSession* session = nullptr;
    strix::serve::CohortProposal lane;
    bool model_only = false;
    bool pending = false;

    bool enqueue() const {
        return model_only ? session->enqueue_model_proposal(lane) : session->enqueue_proposal(lane);
    }
};

using DraftFactory = std::function<std::unique_ptr<DraftSession>()>;

enum class DraftMode { off, on, automatic };
struct Sampling {
    float temperature = 0.0F, top_p = 1.0F;
    std::uint32_t top_k = 0;
    std::uint64_t seed = 0, draws = 0; // draws is the session progress cursor, independent of the RNG key
    float min_p = 0.0F;
    std::uint64_t request_identity = 0;
    bool explicit_temperature = false;  // distinguishes a startup override of zero from a default
    [[nodiscard]] TokenSamplingPolicy policy() const noexcept { return {temperature,top_k,top_p,min_p,seed}; }
    [[nodiscard]] std::optional<TokenSampler> make_sampler() const;
    void validate() const;
};
[[nodiscard]] Sampling sampling_from_request(const strix::serve::SamplingParameters&, std::uint64_t draws);
// Standalone selection for a capped row. Sampled selection requires the output token's absolute position.
std::uint32_t select_token(std::span<const float> logits, const Sampling& sampling, std::uint64_t& draws,
                           std::optional<std::uint64_t> position = std::nullopt);
// Diagnostic ranking of raw capped logits (descending, low-ID ties).
std::vector<std::uint32_t> candidate_order(std::span<const float> logits, std::uint32_t top_k = 0);

struct Request {
    std::vector<std::uint32_t> prompt, stop_ids{1, 106};
    std::size_t max_tokens = 256;
    Sampling sampling;
    DraftMode dflash = DraftMode::automatic;
    std::uint32_t draft_k = 7;
    // Shared quality-kit hook (strix/serial_request.hpp; apps/bitcalc_measurement.hpp): called once per decode
    // selection with (step, logits row position, greedy winner, FP32 logits); the token it returns is emitted and fed
    // back (teacher forcing). Needs greedy plain decode (temperature 0, dflash off); arithmetic is unchanged.
    strix::GreedyEmissionHook emission_hook{};
    bool retain_prompt_prefix = false; // a checkpoint can consume the otherwise dead last hidden row
};
[[nodiscard]] strix::serve::Json effective_config(const Backend& backend, const Request& request,
    bool drafter_available, std::size_t streams = 1);
// Replica router admission (strix::serve::bind_worker_execution_identity): `deployment` with the execution identity
// of this worker, from the loaded backend's identity (model, rope tables, arithmetic) and the effective configuration
// of `request` (the text the session cache keys on) under profile `tier`. Unchanged when the backend reports no model.
[[nodiscard]] strix::serve::DeploymentCallbacks router_deployment(strix::serve::DeploymentCallbacks deployment,
    const Backend& backend, const Request& request, bool drafter_available, std::string_view tier);
// Private cost partition: identical model/assets and prompt. This is stricter
// than pooling unrelated languages; the key is never published in receipts.
[[nodiscard]] std::string measurement_key(const Backend& backend, const Request& request);
enum class Status { running, stopped, length, cancelled, failed };
// A committed target state kept for reuse: its tokens [0, F), a fork of the state at F and the final hidden row of
// position F-1 (for drafters that read it; empty otherwise). prefill_written: every row was written by prefill_rows.
struct PrefixSnapshot {
    std::vector<std::uint32_t> tokens;
    std::shared_ptr<const StreamState> state;
    std::vector<float> hidden;
    bool prefill_written = false;
    enum class Purpose { prefix, complete_turn };
    Purpose purpose = Purpose::prefix;
    std::vector<float> logits, taps;
    std::string identity;
    [[nodiscard]] std::optional<std::uint64_t> retained_bytes() const;
};
struct Result {
    Status status = Status::running;
    std::vector<std::uint32_t> ids;
    std::string error, digest; // digest is final on completion/cancellation; receipt() also supports live inspection
    // STRIX_G4_LOGITS_DIGEST=1 (identity checks only): FNV-1a 64 chained over the raw bytes of every
    // emitted decode row's logits, in emission order; greedy rows then export logits (same tokens).
    std::uint64_t logits_fnv64 = 14695981039346656037ULL, logits_rows = 0;
    std::uint64_t frontier = 0, rng_draws = 0;
    dflash::Acceptance acceptance;
    double setup_ms = 0, prefill_ms = 0, decode_ms = 0, draft_ms = 0, context_ms = 0, verify_ms = 0, commit_ms = 0;
    std::uint64_t target_calls = 0, target_rows = 0;
    std::size_t peak_streams = 1;
    std::string decode_attention; // StreamState::decode_attention of the request ("" = the process form)
    std::array<std::uint64_t, 8> windows{};
    std::uint64_t probes = 0;
    std::uint64_t multistream_auto_cycles = 0, multistream_auto_proposals = 0;
    std::uint32_t multistream_auto_max_window = 0; // largest auto window drafted while >1 stream was live
    std::uint64_t cached_tokens = 0; // prompt rows restored from a prefix snapshot instead of prefilled
    // Why an offered prefix snapshot was not restored (the request then prefilled from row 0); null when none was
    // offered or it was restored. A static string: the receipt names it as prefix_decline.
    const char* prefix_decline = nullptr;
    std::uint64_t prefill_frontier = 0; // rows [0, prefill_frontier) were all written by prefill_rows
    // Drafter-confidence-gated C1 cycles (STRIX_G4_MTP_CONF): cycles, depths drafted, drafted depths not verified.
    std::uint64_t confidence_cycles = 0, confidence_drafted = 0, confidence_unverified = 0;
    // Cycles that ran the cost-aware long-context rule, and the stream's last measured draft-ms-per-depth / one-row ratio.
    std::uint64_t confidence_long_cycles = 0;
    double confidence_draft_ratio = 0;
    // Prompt prefill chunks per engaged prefill lever (receipt "prefill_levers", only when any ran).
    std::map<std::string, std::uint64_t> prefill_levers;
    // PINNED_TAPS: how the last prompt chunk delivered target taps ("skipped (no consumer)" or "pinned-async").
    std::string prefill_taps;
    // Host time of prompt prefill chunks with the device idle: the backend's own share plus the
    // coordinator's work around each call (checks, drafter staging, commit).
    std::uint64_t prefill_calls = 0;
    double prefill_host_ms = 0;
    // PREFILL_BATCH: this request's chunks that shared a prefill call with other streams, and the widest such call.
    std::uint64_t prefill_batched_calls = 0, prefill_batch_streams = 0;
    // Executed, not scheduled: the most streams whose decode rows one forward_rows pass carried with this request's,
    // and this request's decode passes that ran in a step where another stream executed a prefill_rows call
    // (receipts with STRIX_SERVE_RECEIPT=1 or STRIX_G4_LOGITS_DIGEST=1).
    std::uint64_t decode_pass_streams_max = 0, decode_beside_prefill_calls = 0;
};
const char* status_name(Status status);

// Evidence is separated by live-stream count and k, never extrapolated from C1
// to C4. Full cycle times include drafting, target, context update and commit.
class CostModel {
public:
    void observe(std::size_t streams, std::uint32_t k, double ms, std::size_t emitted,
        std::uint64_t position = 0, const std::string& workload = {});
    [[nodiscard]] std::uint32_t choose(std::size_t streams, std::uint32_t max_k,
        std::uint64_t position = 0, const std::string& workload = {}) const;
private:
    struct Bin { double n = 0, time = 0, time2 = 0, tokens = 0, tokens2 = 0; };
    std::map<std::string,std::array<std::array<Bin,8>,8>> bins_;
};

class Coordinator {
public:
    explicit Coordinator(Backend& backend, DraftFactory drafts = {}, std::shared_ptr<CostModel> costs = {});
    ~Coordinator();
    // A completed slot may be replaced; generation IDs never repeat after reuse. With `prefix` (its tokens a prefix
    // of the prompt's first prompt.size()-1 tokens) the stream starts from a fork of that state and prefills only
    // the rest; Result::cached_tokens says how many rows it skipped (0 when the backend or drafter cannot reuse it).
    std::size_t submit(Request request, std::shared_ptr<const PrefixSnapshot> prefix = {});
    std::size_t submit_at(std::size_t slot, Request request, std::shared_ptr<const PrefixSnapshot> prefix = {});
    // Explicit mode: no change to legacy Request admission or aggregate defaults.
    void submit_input_at(std::size_t slot);
    void stage_input(std::size_t slot, std::span<const std::uint32_t>);
    void configure_decode(std::size_t slot, Sampling, std::span<const std::uint32_t> stops, std::size_t allowance);
    void resume(std::size_t slot);
    // Quiescent successful terminal transition; caller protects the complete
    // slot with capture_lane/restore_lane through logical publication too.
    void commit_pending(std::size_t slot);
    // Releases the drafter of a finished (stopped / length) request lane, keeping its receipt keys. commit_pending
    // does it; a caller that takes a rollback checkpoint of the lane first calls it before the checkpoint.
    void retire_draft(std::size_t slot);
    [[nodiscard]] bool sealed_turn(std::size_t slot) const;
    [[nodiscard]] std::shared_ptr<PrefixSnapshot> turn_snapshot(std::size_t slot) const;
    [[nodiscard]] bool input_mode(std::size_t slot) const;
    [[nodiscard]] std::size_t input_remaining(std::size_t slot) const;
    [[nodiscard]] std::span<const std::uint32_t> input_history(std::size_t slot) const;
    [[nodiscard]] std::span<const std::uint32_t> queued_input(std::size_t slot) const;
    [[nodiscard]] std::optional<std::uint32_t> pending(std::size_t slot) const;
    [[nodiscard]] std::span<const float> retained_logits(std::size_t slot) const;
    void release(std::size_t slot);
    [[nodiscard]] std::vector<std::uint32_t> history(std::size_t slot, std::uint64_t from = 0) const;
    [[nodiscard]] std::size_t prompt_offset(std::size_t slot) const;
    [[nodiscard]] const Request& request(std::size_t slot) const;
    [[nodiscard]] std::shared_ptr<const void> capture_lane(std::size_t slot) const;
    // Complete live allocation query plus conservative future final-row payload;
    // never creates a stream or capture to estimate headroom.
    [[nodiscard]] std::optional<std::uint64_t> turn_retained_bound(std::size_t slot) const;
    [[nodiscard]] std::optional<std::uint64_t> turn_work_bound() const;
    [[nodiscard]] std::optional<std::uint64_t> captured_lane_bytes(const std::shared_ptr<const void>&) const;
    void restore_lane(std::size_t slot, const std::shared_ptr<const void>&);
    // The slot's committed state as a snapshot (nullptr when the backend cannot fork). Between steps only.
    [[nodiscard]] std::shared_ptr<PrefixSnapshot> snapshot(std::size_t slot) const;
    void cancel(std::size_t slot);
    // At most one forward_rows call, with <=8 total causal/independent rows.
    bool step();
    struct LaneAdvance { std::size_t slot; std::function<bool()> cancelled; };
    // One bounded compute/planner step, with explicit participants. No queue,
    // lease, cache, continuation, publication or completion ownership here.
    bool advance(std::span<const LaneAdvance> lanes, bool subset = false);
    // At most `streams` many-row prefill chunks per step, round-robin across slots (0 = every eligible stream,
    // the default). Decoding streams still step every call; outputs are unchanged.
    void set_prefill_limit(std::size_t streams) { prefill_limit_ = streams; }
    // At most `rows` prompt rows per many-row prefill chunk while another stream is decoding (0 = whole chunks, the
    // default), when the backend's prefill rows equal its decode rows (otherwise whole chunks). Outputs are unchanged.
    void set_prefill_budget(std::size_t rows) { prefill_budget_ = rows; }
    void run();
    [[nodiscard]] const Result& result(std::size_t slot) const;
    [[nodiscard]] strix::serve::Json receipt(std::size_t slot) const;
private:
    struct Slot;
    [[nodiscard]] StreamCandidate stream_candidate(const Slot&) const;
    friend class SessionEngine;
    enum class Rollback { local, session };
    bool advance_bounded(std::span<const LaneAdvance>, bool subset, const spec::RoundDepth::Choice* depth,
                         Rollback owner = Rollback::local, std::size_t mixed_pass = 0);
    bool advance_staged(std::span<const LaneAdvance> lanes) {
        return advance_bounded(lanes, true, nullptr, Rollback::session);
    }
    bool advance_with_depth(std::span<const LaneAdvance>, spec::RoundDepth&, const spec::RoundDepth::Choice&);
    Backend& backend_;
    DraftFactory drafts_;
    std::shared_ptr<CostModel> costs_;
    MultiStreamPolicy multi_;
    const bool adaptive_draft_depth_ = envcfg::flag("STRIX_SERVE_ADAPTIVE_DRAFT_DEPTH", false);
    std::map<std::tuple<std::size_t, std::size_t, std::uint32_t>, spec::RoundDepth> draft_depths_;
    ConfidenceConfig confidence_ = ConfidenceConfig::from_environment();
    std::vector<std::unique_ptr<Slot>> slots_;
    std::uint64_t generation_ = 0, steps_ = 0;
    std::size_t prefill_limit_ = 0, prefill_cursor_ = 0, prefill_budget_ = 0;
};

} // namespace strix::gemma4::engine
