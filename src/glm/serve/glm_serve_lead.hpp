#pragma once
// GLM TP2 server: the lead loop (rank 0) and the follower (rank 1), host-only templates over the engine calls
// (Eng: reset(slot), prefill(slot, tokens, pos0) -> next, step(span<const WireRow>) -> tokens), so the scheduling and
// the protocol run against a fake engine in the CPU tests.
//
// Lead (rank 0): a slot table of up to `slots` requests. Each iteration runs ONE decode step with one row {slot, last
// token, position} per decoding request (rows in ascending slot order), then one chunk of the prompt in prefill (a
// queued request is admitted FIFO into the lowest free slot when no prompt is in prefill; --prefill-chunk 0 prefills
// it whole, stalling decode for the whole prompt). Tokens are emitted per request (stop ids, max_tokens, context capacity, cancellation); a
// finished request frees its slot at once. Serial mode (the OFF switch) admits only when nothing runs.
// Exactness: Engine::step is batch invariant per row and prefill is per slot, so each request's tokens equal its run
// alone; the self-test checks it.
#include "glm/serve/glm_serve_control.hpp"
#include "strix/serve/conversation_keep.hpp"
#include "glm/spec/glm_spec_host.hpp"
#include "glm/serve/glm_serve_import.hpp"
#include "strix/serve/engine.hpp"
#include "strix/serve/prefill_interleave.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/env_flags.hpp"
#include "strix/spec/cost/miss_budget_controller.hpp"
#include "strix/spec/lookup/suffix_tail.hpp"
#include "strix/spec/selector/arm_selector.hpp"
#include "strix/spec/selector/drafting.hpp"
#include "strix/session/prefill_session.hpp"
#include "strix/session/embed_rows.hpp"
#include "strix/vision/image_prompt.hpp"
#include "strix/session/mark_plan.hpp"
#include "glm/serve/glm_session_owner.hpp"
#include "strix/serve/glm_chat.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace strix::glm::serve {

// GLM-5 generation_config.json stops: <|endoftext|>, <|user|>, <|observation|>.
inline const std::vector<std::uint32_t>& default_stop_ids() {
    static const std::vector<std::uint32_t> ids(strix::serve::glm_stop_tokens.begin(), strix::serve::glm_stop_tokens.end());
    return ids;
}

enum class Next { decode, stop, length, context };
inline const char* finish_name(Next n) {
    switch (n) {
        case Next::stop: return "stop";
        case Next::length: return "length";
        case Next::context: return "context";
        case Next::decode: break;
    }
    return "length";
}
// After token `t` (the request's `generated`-th) was produced: its row would be at `next_pos` in the next step.
inline Next decide(std::uint32_t t, std::uint32_t generated, std::uint32_t max_tokens, std::uint64_t next_pos,
                   std::uint64_t capacity, std::span<const std::uint32_t> stops) {
    if (std::find(stops.begin(), stops.end(), t) != stops.end()) return Next::stop;
    if (generated >= max_tokens) return Next::length;
    if (next_pos >= capacity) return Next::context;
    return Next::decode;
}

// Lowest-free slot allocation keeps live slots compact while requests finish in order; a request finishing ahead of a
// higher slot leaves a gap until the next admission fills it (counted: gap steps take the per-row KDA path).
class SlotTable {
public:
    explicit SlotTable(std::uint32_t slots) : used_(slots, false) {}
    std::optional<std::uint32_t> alloc() {
        for (std::uint32_t s = 0; s < used_.size(); ++s)
            if (!used_[s]) {
                used_[s] = true;
                return s;
            }
        return std::nullopt;
    }
    void release(std::uint32_t s) { used_.at(s) = false; }
    [[nodiscard]] bool used(std::uint32_t s) const { return used_.at(s); }
    [[nodiscard]] std::uint32_t live() const { return static_cast<std::uint32_t>(std::count(used_.begin(), used_.end(), true)); }
    [[nodiscard]] bool full() const { return live() == used_.size(); }
    [[nodiscard]] std::uint32_t size() const { return static_cast<std::uint32_t>(used_.size()); }
private:
    std::vector<bool> used_;
};

// Root row of a prompt of n tokens whose first `stable` tokens are the leading system messages: a multiple of
// kPrefixRootBlock strictly inside them and at least 2 rows before the end (session::root_mark); 0: no root.
inline constexpr std::uint32_t kPrefixRootBlock = 1024;
[[nodiscard]] inline std::uint64_t prefix_root_row(std::uint64_t stable, std::uint64_t n) {
    return strix::session::root_mark(stable, n, kPrefixRootBlock, 2);
}

struct LeadConfig {
    std::uint32_t slots = 8;
    std::uint64_t capacity = 8192;
    std::uint64_t prefix_cache_bytes = 0, prefix_identity = 0;
    // Reply-end store (opt-in, default off): a finished reply (stop / length) snapshots its slot at the committed row
    // frontier so the next conversation turn restores there. A decode-produced state is not proven bitwise equal to a
    // prefill-produced one, so with this off every wire byte and every decision is the prompt-end behaviour.
    bool prefix_reply_store = false;
    // Root store (default on, STRIX_GLM_SERVE_PREFIX_ROOT=0 off): a prompt whose leading system messages
    // (GenerationJob::stable_prefix) repeat in other conversations also keeps its state at the root row
    // session::root_mark(stable_prefix, n, kPrefixRootBlock, 2) on its way through the prefill, so a sibling chat (same
    // system prompt, another user turn) restores there. The KDA state can not be cut from a longer entry, so the
    // prefill call ends at the root row and the entry is a prompt-prefill state at a prompt row frontier (the
    // prompt-end class). The rows every call computes are unchanged.
    bool prefix_root = true;
    // MemAvailable probe for the pressure rule (kept entries go before a request is starved); empty: /proc/meminfo.
    // host_floor: the RAM margin of the store rule (the serve sets the margin it resolved from the environment).
    std::function<std::optional<std::uint64_t>()> host_available;
    std::uint64_t host_floor = kPrefixMemoryMargin;
    bool batch = true;               // false: serial admission (one request at a time)
    bool short_first = true;         // admit the shortest waiting prompt first (bounded overtakes); false: FIFO
    double heartbeat_seconds = 1.0;  // idle: one heartbeat round per interval keeps rank 1 and the link alive
    bool quiesce_idle_transport = false;  // live GPU-direct path may have a receive posted after work
    std::vector<std::uint32_t> stops = default_stop_ids();
    // C1 MTP self-speculation: with exactly one request in flight (and none waiting in batched mode) it decodes through
    // the engine's single-slot verify loop, `mtp_cycles` verify cycles per control round; prompts are prefilled with
    // the MTP bootstrap so any request can take the path. Off: plain step() at every concurrency.
    bool mtp = false;
    // Import gate: right after each prompt's prefill (or import) both ranks digest the slot's state (state_digest);
    // Lead::take_digests() returns them per request.
    bool state_digest = false;
    unsigned mtp_cycles = 1;
    // Decode-first prefill interleave: while at least one request decodes, a new prompt is prefilled in chunks of
    // `prefill_chunk` tokens (Engine::prefill at pos0 > 0), one chunk per iteration after the decode step; with nothing
    // decoding the whole remaining prompt goes in one call (small calls are slower). 0: always the whole prompt.
    unsigned prefill_chunk = 512;
    // Grouping of those chunks by the decode cohort (shared policy, strix/serve/prefill_interleave.hpp): after a first
    // chunk of `prefill_chunk` tokens, larger chunks while few requests decode, each followed by as many decode rounds
    // as base chunks it holds, including across prompt completion. `prefill_chunk_cap`: grouping cap (0 = no bound);
    // base/whole-prompt calls can exceed it and the engine must split them internally.
    strix::serve::PrefillInterleave interleave;
    unsigned prefill_chunk_cap = 0;
    // Request-fixed dense core (strix::glm::pf::dense_policy::pin_*; empty: off): the end of a chunk of a prompt is moved to
    // one that keeps every row on the core the rank CLI gives it (traffic only decides when the chunk runs), and a root
    // store whose cut would change a row's core is skipped. Arguments: prompt tokens, rows done, proposed tokens/end.
    std::function<std::size_t(std::size_t, std::size_t, std::size_t)> pin_chunk;
    std::function<bool(std::size_t, std::size_t, std::size_t)> pin_admits;  // a chunk [done, end) keeps every row's core
    std::function<bool(std::size_t, std::size_t, std::size_t)> pin_root;    // the same, and a root cut reusable by any prompt
    // Prefill units (STRIX_GLM_SERVE_PREFILL_UNITS=1; 0 rows = token chunks): an MTP prompt chunked beside decoding
    // requests runs as one engine session paused at layer boundaries of its pieces of `prefill_units_rows` rows (the
    // engine's max_rows), `prefill_units_layers` units per piece (strix/session/prefill_session.hpp LayerUnits).
    std::uint32_t prefill_units_rows = 0;
    std::uint32_t prefill_units_layers = 45;
    bool prefill_units_even = false;  // the engine cuts even pieces (sequence-parallel prefill): LayerUnits::even
    // Engine admission for all pieces of the remaining prompt; absent means token chunks.
    std::function<bool(std::uint64_t)> prefill_units_admit;
    // 1: one `prefill-timeline` line per chunked prompt on stderr.
    unsigned prefill_timeline = 0;
    bool prefill_chunk_mtp = true;   // false: MTP-bootstrap prompts are prefilled whole (only plain prompts chunk)
    // Batched self-speculation (G2): with MTP on and more than one request decoding (or one while a prompt is in
    // prefill), every decoding slot verifies a window (anchor + adaptive drafts) in ONE verify call of <= 8 rows; window
    // sizes from rank 0's cost table (expected tokens per cycle cost, the MiniMax rule). Off: batched plain steps.
    // Handover: with more decoding slots than leave room for drafts (2 x slots > 8 rows), or when the window sizes come
    // out without any draft, the cycle is a plain step (no drafter calls); the drafters are re-seeded (one anchor-only
    // window cycle with catch-ups) when the slot count changes or after `g2_retry` plain steps.
    bool g2 = false;
    bool g2_sparse = false;   // allow drafts for a subset of the active slots when rows are tight
    bool spec_lookup = false;  // shared lookup and arm selection per greedy batch lane
    // WP-5 suffix-tail extension (STRIX_SPEC_SUFFIX_TAIL=1, default off) and
    // miss-budget width gating (STRIX_SPEC_MISS_BUDGET=1, default off).
    bool suffix_tail = strix::envcfg::flag("STRIX_SPEC_SUFFIX_TAIL", false);
    bool miss_budget = strix::envcfg::flag("STRIX_SPEC_MISS_BUDGET", false);
    unsigned kmax = 3;
    unsigned g2_retry = 16;
    // RTX prefill route (off when unset): a prompt of >= import_min_tokens is announced to both ranks (import_expect)
    // and handed to rtx_prefill, which asks the RTX producer to send each rank its state (false = not reachable). One
    // such prompt waits at a time, beside the prefill place (other prompts are admitted and prefilled, other slots keep
    // decoding); it skips the chunked prefill: once both ranks report it staged, import_state restores the slot and
    // runs the last prompt token. On a failure or after import_timeout_s it is prefilled in chunks as usual.
    std::function<bool(std::span<const std::uint32_t> prompt, std::uint32_t id)> rtx_prefill;
    // Optional: true once the RTX request of `id` failed (its sender gave up), so the slot falls back at once.
    std::function<bool(std::uint32_t id)> rtx_failed;
    double import_listen_grace_s = 0.0;  // both ranks report their endpoint bound -> this long more before the RTX call
    std::uint64_t import_min_tokens = 4096;
    double import_timeout_s = 120.0;
    // 'DSA once' hand-off (Begin.version 2; both ranks' receivers set alike): import_state relays rank 0's DSA components
    // to rank 1 over the pair link before the restore.
    bool import_dsa_once = false;
    bool sampling = false;
    // Sampled requests (temperature > 0) decode through MTP at one request (C1): the lead's sampler decides every verify
    // row with the resolved acceptance (strix::serve::decide_pair_window); coupled keeps the tokens of plain sampling of
    // the same seed when verify rows equal plain-step rows bit for bit (gate SP1a). Never in batched verify (G2). Off:
    // plain steps. Set only from the resolved row serve_sampled_mtp (rank_defaults::resolve_sampled_mtp).
    bool sampled_mtp = false;
    // The entry point's sampler options (strix::validate_sampling_startup_environment with the acceptance rule the row
    // resolved: coupled or rejection with sampled MTP on; off: the shared default, which plain steps ignore).
    TokenSamplerOptions sampler_options{};
};

// The sampled-MTP flags of a request's sampler: drafts are drawn from the drafter rows unless coupled acceptance draws
// them as the drafter's argmax (below its temperature gate), which the engine's merged argmax already is.
inline std::uint32_t sampled_run_flags(const strix::TokenSampler& sampler) {
    const bool argmax_drafts = sampler.coupled() && sampler.draft_policy().top_k == 1U;
    return kRunSample | (argmax_drafts ? 0U : kRunSampleDrafts) | (sampler.coupled() ? 0U : kRunRejection);
}


// Self-test trace (Lead::set_trace): what happened when, per request (key = its ticket). first: the request's prefill
// returned its first token; token: one emitted token (the first included); finish: the request ended; step: one plain
// step (rows, slots not consecutive); mtp: one MTP round (tokens); prefill: one prefill call [start, t] (rows = tokens).
struct TraceEvent {
    enum Kind : std::uint8_t { first, token, finish, step, mtp, prefill };
    std::chrono::steady_clock::time_point t;
    const void* key = nullptr;
    Kind kind = token;
    std::uint32_t rows = 0;
    bool gap = false;
    std::chrono::steady_clock::time_point start{};
};

struct LeadStats {
    std::uint64_t steps = 0, rows = 0, prefills = 0, prefill_tokens = 0, prefill_chunks = 0, gap_steps = 0, rounds = 0, heartbeats = 0;
    std::uint64_t prefix_hits = 0, prefix_misses = 0, prefix_stores = 0, prefix_evictions = 0, prefix_bytes = 0;
    std::uint64_t prefix_pressure_evictions = 0, prefix_refused = 0, prefix_hit_tokens_prompt = 0, prefix_hit_tokens_reply = 0;
    std::uint64_t prefix_hits_reply = 0, prefix_stores_reply = 0, prefix_reply_skipped = 0;
    std::uint64_t prefix_root_stores = 0, prefix_root_refused = 0;  // LeadConfig::prefix_root stores (in prefix_stores too)
    std::uint64_t finished = 0, active = 0;
    std::uint64_t rows_hist[kMaxRows + 1]{};  // steps by row count
    double step_seconds = 0, prefill_seconds = 0;
    std::uint64_t mtp_rounds = 0, mtp_tokens = 0, mtp_enters = 0, mtp_leaves = 0, mtp_bootstraps = 0;
    double mtp_seconds = 0;
    std::uint64_t g2_lookup_drafts = 0, g2_lookup_accepted = 0;
    std::uint64_t g2_cycles = 0, g2_rows = 0, g2_windows = 0, g2_drafts = 0, g2_accepted = 0, g2_tokens = 0, g2_draft_calls = 0;
    std::uint64_t g2_plain = 0, g2_reseeds = 0;  // plain steps chosen by the G2 policy (handover), re-seeding cycles
    double g2_seconds = 0;
    std::uint64_t imports = 0, import_fallbacks = 0;  // slots restored from the RTX / prefilled after a failed import
    double import_wait_seconds = 0;                   // announce -> both ranks staged (imported prompts)
    std::uint64_t imported_tokens = 0;                // prompt tokens whose state came from the RTX
};

// The follower (rank 1): hello, then pure replay until shutdown.
template<class Eng>
void follow(Eng& eng, Channel& ch, const Hello& hello, std::uint32_t slots, std::uint64_t capacity,
            bool sampling = false, bool* turbo_prefill = nullptr) {
    ch.hello(hello, sampling, turbo_prefill);
    std::optional<PrefixCache> cache;
    if (hello.prefix_cache_bytes) cache.emplace(hello.prefix_cache_bytes);
    for (;;) {
        Control reply;
        reply.cmd = static_cast<std::uint32_t>(Cmd::reply);
        if constexpr (requires { eng.import_report(); }) {  // this rank's staging status of the pending import
            const ImportReport r = eng.import_report();
            reply.import_id = r.id;
            reply.import_status = r.status;
            reply.import_token = r.token;
        }
        const Control c = ch.exchange(reply);
        if (static_cast<Cmd>(c.cmd) == Cmd::shutdown) return;
        std::vector<std::uint32_t> prompt;
        ch.with_failure_notice([&] {
            (void)replay(eng, ch, c, prompt, false, slots, capacity, cache ? &*cache : nullptr);
        });
    }
}

template<class Eng>
class Lead {
public:
    using Clock = std::chrono::steady_clock;
    Lead(Eng& eng, Channel& ch, strix::serve::GenerationQueue& queue, LeadConfig cfg, std::atomic<bool>& stop)
        : eng_(eng), ch_(ch), queue_(queue), cfg_(std::move(cfg)), stop_(stop), table_(cfg_.slots), active_(cfg_.slots),
          mtp_on_(cfg_.mtp), chunk_(cfg_.prefill_chunk), g2_on_(cfg_.g2 && cfg_.mtp), calib_(cfg_.slots),
          owner_(queue_, cfg_.capacity, cfg_.slots,
              [this](strix::serve::SessionRuntime&) {
                  try { ch_.with_failure_notice([this] { control_turn(); }); }
                  catch (const std::exception& e) { failure_ = std::string("engine failure: ") + e.what(); throw; }
                  catch (...) { failure_ = "engine failure"; throw; }
              }, [this] { return drained_; }, [this] { return stop_.load(); },
              [this] { fail_all(failure_.empty() ? "server shutting down" : failure_); },
              [this] {
                  if (failing_) {
                      // No further rank message/flush is safe when the peer's
                      // state is unknown. Retire local host work before devices.
                      if constexpr (requires { eng_.owner_abandon(); }) eng_.owner_abandon();
                      return;
                  }
                  Control bye;
                  bye.cmd = static_cast<std::uint32_t>(Cmd::shutdown);
                  (void)ch_.exchange(bye);
                  count_round();
              }, [this] { failing_ = true; },
              // image prompts are admitted only on an engine that takes their rows
              requires(Eng& e, std::shared_ptr<const strix::session::EmbedTable> t) { e.bind_embeds(t); }) {
        if (cfg_.prefix_cache_bytes) prefix_cache_.emplace(cfg_.prefix_cache_bytes);
        for (unsigned n = 0; n <= kMaxRows; ++n)
            for (unsigned r = 0; r <= kMaxRows; ++r) cost_[n][r] = 30.0 + 11.0 * r + 2.5 * n;  // ms, measured EMA from here
    }

    // Runs until `stop` (then cancels what runs) or the queue shuts down with nothing running; sends shutdown last.
    // On an engine / protocol failure every running request finishes with the error, then it rethrows (no shutdown
    // round: the peer's state is unknown).
    void loop() {
        begin_serving();
        owner_.runtime().run();
    }
    // Round clock and idle-transport quiesce for a loop started by the shared serve lifecycle (runtime().run()).
    void begin_serving() {
        last_round_ = Clock::now();
        quiesce_due_ = cfg_.quiesce_idle_transport;
    }
    strix::serve::SessionRuntime& runtime() noexcept { return owner_.runtime(); }
    // True once the runtime reported a failed loop (set before it unwinds).
    [[nodiscard]] bool failing() const noexcept { return failing_; }

    [[nodiscard]] LeadStats stats() const {
        std::lock_guard<std::mutex> l(m_);
        return stats_;
    }
    // Decode rounds so far (plain steps + MTP rounds), for the self-test's staggered arrivals.
    [[nodiscard]] std::uint64_t progress() const {
        std::lock_guard<std::mutex> l(m_);
        return stats_.steps + stats_.mtp_rounds;
    }

    // Runtime switch of the C1 MTP path (LeadConfig::mtp; any thread). Prompts admitted while it is off are prefilled
    // plainly and never take the path (the engine refuses a drafter on them).
    void set_mtp(bool on) { mtp_on_.store(on && cfg_.mtp); }
    [[nodiscard]] bool supports_sampling() const noexcept { return cfg_.sampling; }
    // Batched self-speculation on/off (LeadConfig::g2; any thread; takes effect at the next cycle).
    void set_g2(bool on) { g2_on_.store(on && cfg_.g2 && cfg_.mtp); }
    // Selftest driver: clear on the engine thread before admitting its next request.
    // Lowers (never raises above the hello budget) the kept-prefix ceiling; applied by the lead loop.
    void lower_prefix_budget(std::uint64_t bytes) { prefix_budget_request_.store(bytes); }
    void clear_prefix_cache() {
        prefix_clear_.store(true);
        while (prefix_clear_.load() && !stop_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // This rank's keep (nullptr without a grant). Engine thread only, or after loop() returned (tests compare ledgers).
    [[nodiscard]] const PrefixCache* prefix_cache() const noexcept { return prefix_cache_ ? &*prefix_cache_ : nullptr; }
    // RTX route for prompts admitted from now on (any thread; the gate's own-prefill arm turns it off).
    void set_route(bool on) { route_on_.store(on); }
    // Import gate digests (LeadConfig::state_digest): per request (key = its ticket), rank 0's then rank 1's words.
    struct StateDigest {
        const void* key = nullptr;
        std::uint64_t frontier = 0;
        std::vector<std::uint32_t> rank0, rank1;
    };
    std::vector<StateDigest> take_digests() {
        std::lock_guard<std::mutex> l(m_);
        std::vector<StateDigest> out;
        out.swap(digests_);
        return out;
    }
    // Prefill chunk for prompts admitted from now on (any thread; 0 = whole prompt).
    void set_prefill_chunk(unsigned n) { chunk_.store(n); }
    // Self-test trace on/off (any thread); take_trace() returns the events since the last call.
    void set_trace(bool on) { trace_on_.store(on); }
    std::vector<TraceEvent> take_trace() {
        std::lock_guard<std::mutex> l(m_);
        std::vector<TraceEvent> out;
        out.swap(trace_);
        return out;
    }

private:
    struct LaneDrafts {
        explicit LaneDrafts(std::span<const std::uint32_t> prompt, bool with_suffix = false) {
            context.commit(prompt);
            if (with_suffix) suffix.emplace(prompt);
            selector.add("mtp");
            copy_arm = selector.add("lookup", 0.0, [this](std::uint64_t, std::uint32_t) { return !copy.tokens.empty(); });
        }
        strix::spec::ContextProposer context;
        std::optional<strix::spec::DualSam> suffix;
        strix::spec::MissBudgetController miss_budget;
        strix::spec::ArmSelector selector;
        strix::spec::Proposal copy;
        spec::Calibration confidence;
        std::size_t copy_arm = strix::spec::ArmSelector::kNone;
    };
    struct Active {
        session::KvHandle state;
        strix::serve::GenerationJob* request = nullptr; // borrowed until Runtime completion
        std::uint32_t last = 0, generated = 0;
        std::uint64_t pos = 0;
        std::vector<std::uint32_t> stops;
        Clock::time_point t_admit, t_first;
        double prefill_ms = 0, restore_ms = 0;
        std::uint64_t hit_tokens = 0;
        strix::serve::KeepKind hit_kind = strix::serve::KeepKind::prompt_end;
        std::vector<std::uint32_t> image_key;
        const std::vector<std::uint32_t>& cache_key() const { return image_key.empty() ? request->prompt : image_key; }
        std::vector<std::uint32_t> emitted;  // reply tokens (only with prefix_reply_store)
        std::optional<double> first_token_ms;
        bool mtp_ok = false;  // prefilled with the MTP bootstrap
        bool wmma_prefill = false;  // separate numerical identity through reply completion
        std::unique_ptr<LaneDrafts> batch_drafts;
        std::optional<strix::TokenSampler> sampler;
        std::uint64_t imported = 0;  // prompt tokens restored from the RTX state (GenerationStats::imported_tokens)
        std::string route;           // RTX route receipt (JSON object; empty: the route was not tried)
    };
    // The prompt being prefilled (at most one): its slot is allocated, `done` tokens are in the engine.
    struct Prefilling {
        std::uint32_t slot = 0;
        std::size_t done = 0;
        unsigned chunk = 0;  // fixed at admission
        bool prefill_route_resolved = false;
        std::vector<std::uint64_t> roots;  // ascending root/ephemeral marks still to store (LeadConfig::prefix_root)
        std::size_t root_idx = 0;
        Active a;
        // RTX route: the import this prompt waits for (0: none, or fallen back to the chunked prefill)
        std::uint32_t import_id = 0;
        Clock::time_point import_t0, import_t_req;
        bool import_requested = false;  // the RTX was asked to send
        // decode-cohort interleave: cost of this prompt's latest chunk,
        // decode rounds / time since its last chunk, and the timeline receipt
        double ms_per_token = 0, decode_ms = 0;
        unsigned decode_rounds = 0;
        strix::serve::PrefillTimeline timeline;
        // prefill units (LeadConfig::prefill_units_rows): one engine session over [done, n), its layer units
        bool units = false;
        std::uint64_t units_done = 0, units_total = 0;
        double ms_per_unit = 0;
    };

    void control_turn() {
        if (stop_.load()) { drained_ = true; return; }
        if (prefix_clear_.exchange(false) && cfg_.prefix_cache_bytes) {
            Control c;
            c.cmd = static_cast<std::uint32_t>(Cmd::prefix_clear);
            (void)control_round(c);
            std::lock_guard<std::mutex> l(m_);
            stats_.prefix_bytes = 0;
        }
        // a lowered kept-prefix budget (memory pressure): both ranks drop LRU entries until the ledger fits again
        if (const auto b = prefix_budget_request_.exchange(kNoBudget); b != kNoBudget && cfg_.prefix_cache_bytes) {
            prefix_cache_->set_budget(std::min<std::uint64_t>(b, cfg_.prefix_cache_bytes));
            for (const auto id : prefix_cache_->shrink_plan()) evict_kept(id, true);
            sync_prefix_stats();
        }
        // cancellations between steps
        for (std::uint32_t s = 0; s < cfg_.slots; ++s)
            if (active_[s] && runtime().ticket_cancelled(active_[s]->state)) finish(s, "cancelled");
        if (pf_ && runtime().ticket_cancelled(pf_->a.state)) drop_prefill(pf_);
        if (imp_ && runtime().ticket_cancelled(imp_->a.state)) {
            if (imp_->import_id != 0) drop_import(imp_->import_id);  // both receivers stop at once
            drop_prefill(imp_);
        }
        // a fallen-back import takes the prefill place once it is free
        if (imp_ && imp_->import_id == 0 && !pf_) {
            pf_ = std::move(imp_);
            imp_.reset();
        }
        // admission: one prompt in prefill at a time (+ at most one waiting for its RTX state)
        if (!pf_ && !table_.full() && (cfg_.batch || table_.live() == 0)) {
            // short_first only reorders admission (shared select_waiting, 8-overtake bound); a request's tokens never change
            if (runtime().reserve_fifo(false, cfg_.short_first)) {
                admit();
                last_round_ = Clock::now();
            }
        }
        const unsigned decoding = decoding_count();
        if (decoding == 0) decode_debt_.clear();
        if (decoding == 0 && !pf_ && !imp_) {
            if (table_.live() != 0) return;
            if (queue_.has_queued_work()) return;
            if (queue_.stopping()) { drained_ = true; return; }
            if (quiesce_due_ || std::chrono::duration<double>(Clock::now() - last_round_).count() >= cfg_.heartbeat_seconds) {
                Control hb;
                hb.cmd = static_cast<std::uint32_t>(Cmd::heartbeat);
                if (quiesce_due_) {
                    hb.pflags = kHeartbeatQuiesce;
                    (void)control_round(hb);
                    quiesce_due_ = false;
                } else {
                    note_peer(ch_.exchange(hb));
                    count_round();
                }
                {
                    std::lock_guard<std::mutex> l(m_);
                    ++stats_.heartbeats;
                }
                last_round_ = Clock::now();
            }
            // Idle: wake on a submit at once (was a 2 ms poll). The 20 ms cap bounds how late stop_ and the
            // prefix-clear flag (plain atomics, no queue wake) are seen; the heartbeat deadline keeps its cadence.
            const auto hb_due = last_round_ + std::chrono::duration_cast<Clock::duration>(
                                                  std::chrono::duration<double>(cfg_.heartbeat_seconds));
            (void)queue_.wait_work_until(std::min(hb_due, Clock::now() + std::chrono::milliseconds(20)));
            return;
        }
        // decode first: the running requests' round, then the import poll of a prompt waiting for its RTX state
        // (the C1 MTP path stays open meanwhile), then one chunk of the prompt in prefill
        const bool importing = imp_ && imp_->import_id != 0;
        if (decoding > 0) {
            const auto d0 = Clock::now();
            if (!(decoding == 1 && !pf_ && mtp_round())) {
                if (g2_ready()) g2_cycle();
                else step_all();
            }
            decode_debt_.decoded();
            if (pf_) {
                pf_->decode_ms += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
                ++pf_->decode_rounds;
            }
        }
        if (importing && decoding == 0 && !pf_) {  // nothing else runs: a heartbeat keeps the follower's status coming
            Control hb;
            hb.cmd = static_cast<std::uint32_t>(Cmd::heartbeat);
            (void)control_round(hb);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (importing) poll_import();
        // A grouped chunk is followed by its decode rounds (PrefillInterleave); with nothing decoding none is owed.
        if (decoding_count() == 0) decode_debt_.clear();
        if (pf_ && decode_debt_.ready()) prefill_chunk();
        last_round_ = Clock::now();
    }

    strix::serve::GenerationJob& request(const Active& a) {
        const auto& borrowed = runtime().inspect(a.state).job;
        if (a.request != &borrowed) throw std::logic_error("GLM borrowed request mismatch");
        return *a.request;
    }
    const void* ticket_key(const Active& a) { return runtime().inspect(a.state).ticket.get(); }

    unsigned decoding_count() const {
        unsigned n = 0;
        for (const auto& a : active_) n += a ? 1U : 0U;
        return n;
    }

    void count_round() {
        std::lock_guard<std::mutex> l(m_);
        ++stats_.rounds;
    }

    // Request-local rejection: never reaches the engine or the peer.
    void reject(int status, const std::string& code, const std::string& msg) {
        strix::serve::GenerationStats st;
        st.error_status = status;
        st.error_code = code;
        st.prompt_tokens = runtime().reservation()->job.prompt.size();
        runtime().refuse(std::move(st), msg);
    }

    void admit() {
        const auto& job = runtime().reservation()->job;
        const std::size_t n = job.prompt.size();
        if (job.sampling.temperature != 0.0) {
            if (!supports_sampling()) return reject(400, "invalid_request", "temperature: sampling is unavailable");
            if (!job.session.empty() || !job.session_id.empty())
                return reject(400, "invalid_request", "temperature: sessions require greedy selection");
        }
        if (n == 0) return reject(400, "invalid_request", "empty prompt");
        const bool image = job.embeds != nullptr;
        if (n >= cfg_.capacity)
            return reject(400, "context_length_exceeded",
                          "prompt of " + std::to_string(n) + " tokens does not fit the context of " + std::to_string(cfg_.capacity) + " positions");
        std::optional<strix::TokenSampler> sampler;
        try { sampler = strix::serve::make_pair_sampler(job, cfg_.sampler_options); }
        catch (const std::invalid_argument& error) { return reject(400, "invalid_request", error.what()); }
        auto lease = runtime().activate(0, true); // retain original queue take timestamp
        const auto slot = table_.alloc();
        if (!slot) throw std::logic_error("admit without a free slot");
        // Install the native record before any allocating metadata operation or
        // callback. Escaping admission failures must release this physical slot.
        pf_.emplace();
        Prefilling& p = *pf_;
        p.slot = *slot;
        p.a.state = lease.state;
        p.a.request = &lease.taken.job;
        p.a.stops = cfg_.stops;
        for (const auto t : request(p.a).stop_tokens)
            if (std::find(p.a.stops.begin(), p.a.stops.end(), t) == p.a.stops.end()) p.a.stops.push_back(t);
        p.a.t_admit = Clock::now();
        p.a.sampler = std::move(sampler);
        // MTP prefill and verify produce greedy choices; a sampled request decodes through MTP only with sampled_mtp
        // (its verify rows are then decided by its sampler), otherwise by plain forwards throughout.
        p.a.mtp_ok = (!p.a.sampler || cfg_.sampled_mtp) && mtp_on_.load();
        p.chunk = p.a.mtp_ok && !cfg_.prefill_chunk_mtp ? 0U : chunk_.load();
        runtime().publish_progress(p.a.state, {strix::serve::GenerationPhase::prefill, 0, 0, n});
        // Preserve the optional FAST import route's identity selection; native snapshots never replace an eligible import.
        const bool import_route = !image && !p.a.sampler && cfg_.rtx_prefill && route_on_.load() && !imp_ &&
                                  n >= 2 && n >= cfg_.import_min_tokens;
        // A restore that reaches a mark leaves nothing to store for it (prefill_chunk skips marks <= `done`).
        if (cfg_.prefix_cache_bytes && cfg_.prefix_root && !import_route) {
            const auto s = prefix_root_row(request(p.a).stable_prefix, n);
            const auto e = prefix_root_row(request(p.a).ephemeral_prefix, n);
            if (s != 0) p.roots.push_back(s);
            if (e != 0 && e != s) p.roots.push_back(e);
            std::sort(p.roots.begin(), p.roots.end());
        }
        if (cfg_.prefix_cache_bytes) {
            if (image) p.a.image_key = strix::vision::image_cache_key(request(p.a).prompt, request(p.a).embeds);
            const auto* e = import_route ? nullptr : prefix_cache_->lookup(p.a.cache_key(), p.a.mtp_ok, cfg_.prefix_identity);
            const std::uint64_t held = e ? e->id : 0;
            if (held) (void)prefix_cache_->acquire(held);  // the entry being restored cannot be a pressure victim
            relieve_pressure();
            if (e) {
                const std::uint64_t frontier = e->frontier;
                const auto kind = e->kind;
                // Close C1 before restoring any device state; restored requests bootstrap fresh host control.
                Control c;
                c.cmd = static_cast<std::uint32_t>(Cmd::prefix_restore);
                c.pslot = p.slot;
                c.ppos = frontier;
                c.prefix_id = held;
                c.prefix_identity = cfg_.prefix_identity;
                c.pflags = p.a.mtp_ok ? kPrefillMtp : 0U;
                // pf_ already binds this ticket if paired restore fails.
                if (mtp_slot_ >= 0) leave();
                const auto t0 = Clock::now();
                try { (void)engine_round(c); } catch (...) { prefix_cache_->release(held); throw; }
                prefix_cache_->release(held);
                pf_->done = c.ppos;
                pf_->a.hit_tokens = c.ppos;
                pf_->a.hit_kind = kind;
                pf_->a.restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                { std::lock_guard<std::mutex> l(m_);
                  ++stats_.prefix_hits;
                  if (kind == strix::serve::KeepKind::reply_end) { ++stats_.prefix_hits_reply; stats_.prefix_hit_tokens_reply += frontier; }
                  else stats_.prefix_hit_tokens_prompt += frontier; }
                return;
            }
            std::lock_guard<std::mutex> l(m_);
            ++stats_.prefix_misses;
        }
        if (import_route) {
            // RTX route: both ranks start receiving (off their decode path); poll_import() asks the RTX once both
            // listen, then commits or falls back to the chunked prefill. Not an engine command: seeds stay valid.
            p.import_id = next_import_id_++;
            if (next_import_id_ == 0) next_import_id_ = 1;
            p.import_t0 = Clock::now();
            Control e;
            e.cmd = static_cast<std::uint32_t>(Cmd::import_expect);
            e.import_id = p.import_id;
            e.plen = static_cast<std::uint32_t>(n);
            imp_ = std::move(pf_); // preserve cleanup ownership before a throwing protocol round
            pf_.reset();
            (void)control_round(e, &request(imp_->a).prompt);
            return;
        }
    }

    // Both ranks forget the hand-off staged (or still being received) under `id`: a fallback or a cancelled request.
    void drop_import(std::uint32_t id) {
        Control d;
        d.cmd = static_cast<std::uint32_t>(Cmd::import_drop);
        d.import_id = id;
        (void)control_round(d);
    }
    // A cancelled prompt in prefill or waiting for its import: its slot is freed (the next prefill there resets it).
    void drop_prefill(std::optional<Prefilling>& p) {
        if (p->units) {  // both ranks drop the engine's session (a paused piece holds the row buffers)
            Control x;
            x.cmd = static_cast<std::uint32_t>(Cmd::prefill);
            x.pslot = p->slot;
            x.ppos = p->done;
            x.pflags = kPrefillMtp | kPrefillUnits | (p->a.wmma_prefill ? kPrefillTurbo : 0U);
            x.budget = 0;
            (void)engine_round(x);
            p->units = false;
        }
        strix::serve::GenerationStats st;
        st.finish = "cancelled";
        st.prompt_tokens = request(p->a).prompt.size();
        strix::serve::record_job_sampling(st, p->a.sampler ? &*p->a.sampler : nullptr);
        runtime().complete_native(p->a.state, std::move(st));
        table_.release(p->slot);
        p.reset();
    }

    // One prefill call: the next chunk of the prompt in prefill (the first chunk resets its slot), or all of the rest
    // when no request decodes (adaptive: chunking only bounds the decode stall of running requests). The last chunk
    // returns the first token and moves the request to decoding.
    void prefill_chunk() {
        if (mtp_slot_ >= 0) leave();
        Prefilling& p = *pf_;
        const auto& prompt = request(p.a).prompt;
        const std::size_t n = prompt.size();
        const unsigned lanes = decoding_count();
        Control c;
        c.cmd = static_cast<std::uint32_t>(Cmd::prefill);
        c.pslot = p.slot;
        c.ppos = p.done;
        std::size_t m = 0;      // prompt tokens this call completes
        std::uint64_t u = 0;    // prefill units: layer units of this call
        bool last = false;
        std::vector<std::uint32_t> chunk;
        // Prefill units: an MTP prompt that would be chunked beside decoding requests runs as ONE prefill_mtp session
        // over the rest of the prompt (pieces of max_rows rows, as the whole-prompt call) paused at layer boundaries.
        // Each call runs the base chunk's work in layer units of the current piece (LayerUnits::base_units) through
        // the same pacer; grouping is capped at one base-equivalent: a layer unit has no per-call pass to amortize.
        // A prompt that fits one base chunk keeps the token call (one call either way).
        // A root still to store keeps the token calls up to it (a units session runs to the end of the prompt).
        while (p.root_idx < p.roots.size() && p.roots[p.root_idx] <= p.done) ++p.root_idx;
        const std::uint64_t next_root = p.root_idx < p.roots.size() ? p.roots[p.root_idx] : 0;
        if (p.units || (!p.a.wmma_prefill && next_root == 0 && cfg_.prefill_units_rows != 0 && p.a.mtp_ok && p.chunk != 0 && lanes != 0 && n - p.done > p.chunk &&
                        cfg_.prefill_units_admit && cfg_.prefill_units_admit(n - p.done) &&
                        (!cfg_.pin_admits || cfg_.pin_admits(n, p.done, n)))) {  // the session's max_rows pieces must be admitted calls
            const bool start = !p.units;
            if (start) {
                const strix::session::LayerUnits lu{n - p.done, cfg_.prefill_units_rows, cfg_.prefill_units_layers, cfg_.prefill_units_even};
                p.units = true;
                p.units_done = 0;
                p.units_total = lu.total();
            }
            const strix::session::LayerUnits lu{n - p.done, cfg_.prefill_units_rows, cfg_.prefill_units_layers, cfg_.prefill_units_even};
            const std::uint64_t base = lu.base_units(p.chunk, p.units_done);
            const auto plan = cfg_.interleave.plan(base, p.units_total - p.units_done, lanes, base, p.ms_per_unit);
            u = plan.tokens;
            decode_debt_.charge(plan);
            last = p.units_done + u == p.units_total;
            m = last ? n - p.done : 0;
            c.resets = start && p.done == 0 ? 1U << p.slot : 0U;
            c.plen = start ? static_cast<std::uint32_t>(n - p.done) : 0U;
            c.budget = static_cast<std::uint32_t>(u);
            c.pflags = kPrefillMtp | kPrefillUnits | (start ? kPrefillStart : 0U) | (last ? kPrefillLast : 0U);
            if (start) chunk.assign(prompt.begin() + static_cast<std::ptrdiff_t>(p.done), prompt.end());
        } else {
            auto plan = cfg_.interleave.plan(p.chunk, n - p.done, lanes, cfg_.prefill_chunk_cap, p.ms_per_token);
            if (cfg_.pin_chunk) plan.tokens = cfg_.pin_chunk(n, p.done, plan.tokens);
            if (next_root > p.done) {
                const auto to_root = static_cast<std::size_t>(next_root - p.done);
                // The root store needs a cut at the root: taken only when that cut keeps every row's core.
                if (plan.tokens >= to_root && (!cfg_.pin_root || cfg_.pin_root(n, p.done, p.done + to_root))) plan.tokens = to_root;
            }
            m = plan.tokens;
            decode_debt_.charge(plan);
            last = p.done + m == n;
            c.resets = p.done == 0 ? 1U << p.slot : 0U;
            c.plen = static_cast<std::uint32_t>(m);
            c.pflags = (p.a.mtp_ok ? kPrefillMtp : 0U) | (last ? kPrefillLast : 0U);
            chunk.assign(prompt.begin() + static_cast<std::ptrdiff_t>(p.done), prompt.begin() + static_cast<std::ptrdiff_t>(p.done + m));
        }
        // Resolve once using the full prompt. Other slots can decode between
        // chunks without changing this prompt's arithmetic or its lane count.
        if constexpr (requires { eng_.select_turbo_prefill(n, request(p.a).max_tokens, false, kPromptPrefillLanes, 0U); }) {
            if (!p.prefill_route_resolved) {
                p.prefill_route_resolved = true;
                const bool fresh = p.done == 0 && p.roots.empty() && (p.a.mtp_ok || !cfg_.mtp) &&
                    !p.a.sampler && !request(p.a).embeds && p.import_id == 0;
                const auto rows = p.units ? cfg_.prefill_units_rows : last ? 0U : static_cast<unsigned>(m);
                p.a.wmma_prefill = eng_.select_turbo_prefill(n, request(p.a).max_tokens, fresh, kPromptPrefillLanes, rows);
            }
            if (p.a.wmma_prefill) c.pflags |= kPrefillTurbo;
        }
        // Image rows: the engine of this rank resolves the chunk's virtual ids against the request's table; the
        // follower gets the rows of the chunk's spans in the embed frame after the tokens (once per image).
        if (request(p.a).embeds) {
            if constexpr (requires { eng_.bind_embeds(request(p.a).embeds); }) eng_.bind_embeds(request(p.a).embeds);
            else throw std::logic_error("image prompt on an engine without embedding rows");
            if (std::any_of(chunk.begin(), chunk.end(), [](std::uint32_t id) { return strix::session::is_embed_id(id); }))
                c.pflags |= kPrefillEmbeds;
        }
        const bool timeline = cfg_.prefill_timeline != 0 && (p.done != 0 || !last || p.units);  // chunked prompts only
        strix::serve::PrefillTimeline::Chunk tc;
        control_ms_ = 0;
        const auto t0 = Clock::now();
        strix::serve::PairSamplingRow choice;
        if (last && p.a.sampler && request(p.a).max_tokens != 0) {
            c.pflags |= kPrefillSample;
            choice = {&*p.a.sampler, n};
        }
        const auto out = engine_round(c, &chunk, choice.sampler ? std::span(&choice, 1) :
                                      std::span<strix::serve::PairSamplingRow>{});
        const auto t1 = Clock::now();
        const double chunk_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (p.units) {
            if (lanes != 0 && u != 0) p.ms_per_unit = std::max(chunk_ms / static_cast<double>(u), 1e-9);
            p.units_done += u;
            if (out.empty() || (out.at(0) == kPrefillPending) == last)
                throw std::logic_error("prefill units: the engine's completion differs from the lead's unit arithmetic");
        } else if (lanes != 0 && m != 0) {
            p.ms_per_token = std::max(chunk_ms / static_cast<double>(m), 1e-9);
        }
        if (timeline) {
            tc.tokens = static_cast<std::uint32_t>(m);
            tc.decoding = lanes;
            tc.decode_rounds = p.decode_rounds;
            tc.chunk_ms = chunk_ms;
            tc.control_ms = control_ms_;
            tc.decode_ms = p.decode_ms;
            p.timeline.add(tc);
            if (last) {
                p.timeline.window_ms = std::chrono::duration<double, std::milli>(t1 - p.a.t_admit).count();
                std::fprintf(stderr, "serve %s\n", p.timeline.line().c_str());
            }
        }
        p.decode_ms = 0;
        p.decode_rounds = 0;
        p.done += m;
        {
            std::lock_guard<std::mutex> l(m_);
            ++stats_.prefill_chunks;
            stats_.prefill_tokens += m;
            stats_.prefill_seconds += std::chrono::duration<double>(t1 - t0).count();
            if (trace_on_.load()) {
                TraceEvent e;
                e.t = t1;
                e.start = t0;
                e.key = ticket_key(p.a);
                e.kind = TraceEvent::prefill;
                e.rows = static_cast<std::uint32_t>(m);
                trace_.push_back(e);
            }
            if (last) {
                ++stats_.prefills;
                if (p.a.mtp_ok) ++stats_.mtp_bootstraps;
                ++stats_.active;
            }
        }
        if (!last) {
            if (next_root != 0 && p.done == next_root) {
                store_root(p, next_root);
                ++p.root_idx;
            }
            runtime().publish_progress(p.a.state, {strix::serve::GenerationPhase::prefill, p.done, 0, n});
            return;
        }
        // Native FAST snapshots must never restore WMMA state on an unmatched request.
        if (cfg_.prefix_cache_bytes && !p.a.wmma_prefill) store_prefix(p);
        const auto ready = cfg_.prefix_cache_bytes ? Clock::now() : t1;
        const std::uint32_t slot = p.slot;
        Active a = std::move(p.a);
        pf_.reset();
        a.prefill_ms = std::chrono::duration<double, std::milli>(ready - a.t_admit).count();
        a.t_first = ready;
        a.pos = n;
        calib_[slot] = spec::Calibration{};  // a new request: fresh acceptance statistics
        const void* key = ticket_key(a);
        const bool mtp_ok = a.mtp_ok;
        active_[slot] = std::move(a);
        if (cfg_.state_digest) digest_state(slot, n);
        if (request(*active_[slot]).max_tokens == 0) return finish(slot, "length");
        const bool sampled = active_[slot]->sampler.has_value();
        emit(slot, out.at(0));
        trace(key, TraceEvent::first);  // after its first token: the steady window counts decode tokens only
        // A sampled first token differs from the greedy one the MTP prefill seeded its drafter with: the decoder opens
        // from mtp_enter on the prompt's last row (it produced the sampled token) instead of that seed.
        if (mtp_ok && !sampled) seed_slot_ = static_cast<int>(slot);
        else if (mtp_ok && active_[slot]) last_rows_ = {WireRow{slot, out.at(0), n - 1}};
    }

    void sync_prefix_stats() {
        const auto k = prefix_cache_->stats();
        std::lock_guard<std::mutex> l(m_);
        stats_.prefix_stores = k.stores;
        stats_.prefix_evictions = k.evictions;
        stats_.prefix_pressure_evictions = k.pressure_evictions;
        stats_.prefix_refused = k.refused;
        stats_.prefix_stores_reply = k.stores_by_kind[1];
        stats_.prefix_bytes = k.bytes;
    }

    // Both ranks erase `id` (rank 0 chose it; rank 1 replays).
    void evict_kept(std::uint64_t id, bool pressure) {
        Control ev;
        ev.cmd = static_cast<std::uint32_t>(Cmd::prefix_evict);
        ev.prefix_id = id;
        ev.pflags = pressure ? kPrefixPressure : 0U;
        (void)control_round(ev);
    }

    // Live requests win over kept prefixes. Reclaim the larger rank's shortfall using the same unleased LRU entries.
    void relieve_pressure() {
        if (!prefix_cache_ || prefix_cache_->size() == 0) return;
        std::uint64_t shortfall = 0;
        if (cfg_.host_available) {
            shortfall = prefix_pressure_shortfall(cfg_.host_available(), cfg_.host_floor);
        } else if constexpr (requires { eng_.prefix_store_allowed(std::uint64_t{0}); }) {
            if (!eng_.prefix_store_allowed(std::uint64_t{0})) shortfall = 1;
        } else {
            shortfall = prefix_pressure_shortfall(prefix_memory_bytes(), cfg_.host_floor);
        }
        if (ch_.paired()) {
            Control probe;
            probe.cmd = static_cast<std::uint32_t>(Cmd::prefix_pressure);
            probe.prefix_bytes = shortfall;
            (void)control_round(probe, nullptr, {}, &shortfall);
        }
        if (!shortfall) return;
        for (const auto id : prefix_cache_->reclaim_plan(shortfall)) evict_kept(id, true);
        sync_prefix_stats();
    }

    // Two-phase paired store (prompt-end at the end of prefill, reply-end at the end of a reply). `key` is exactly the
    // `rows` restored ids. Returns true when both ranks admitted it.
    bool store_snapshot(std::uint32_t slot, bool mtp, std::uint64_t rows, bool reply, std::vector<std::uint32_t>& key) {
        Control c;
        c.cmd = static_cast<std::uint32_t>(Cmd::prefix_prepare);
        c.pslot = slot;
        c.ppos = rows;
        c.prefix_id = next_prefix_id_++;
        c.prefix_identity = cfg_.prefix_identity;
        c.pflags = (mtp ? kPrefillMtp : 0U) | (reply ? kPrefixReply : 0U);
        c.plen = static_cast<std::uint32_t>(key.size());
        // Both ranks release the same entries before staging. Erasure is final even when the subsequent
        // store is refused at either rank's RAM floor, snapshot copy or layout vote.
        if constexpr (requires { eng_.prefix_state_bound(rows); eng_.state_bytes_upto(slot, rows); }) {
            std::vector<std::uint64_t> room;
            try {
                room = prefix_cache_->room_plan(eng_.prefix_state_bound(rows), PrefixCache::key_of(mtp, c.prefix_identity), key);
            } catch (...) {
                // Use the ordinary prepare/refusal path if the optional room plan could not be built.
            }
            for (const auto id : room) evict_kept(id, false);
        }
        const auto vote = control_round(c, &key);
        bool ok = vote.at(0) != 0;
        if (ok) {
            std::vector<std::uint64_t> victims;
            ok = prefix_cache_->victims(victims);
            if (ok)
                for (const auto id : victims) evict_kept(id, false);  // equal key first, then LRU; rank 1 replays
        }
        c.cmd = static_cast<std::uint32_t>(Cmd::prefix_commit);
        c.prefix_ok = ok ? 1U : 0U;
        (void)control_round(c);  // both prepared, or both discard; never invalidate the final prefill seed
        sync_prefix_stats();
        return ok;
    }

    // Prompt-end store: the key is the prompt, with or without MTP. The trunk rows [0, n) are exact for any
    // continuation; the MTP row n - 1 pairs the last hidden with y0 instead of the follow-up's token n, a drafter-only
    // difference that every chunk boundary of the chunked MTP prefill already makes (drafts are always verified).
    // Keying on prompt + y0 missed every chat follow-up: the generation prompt ends inside "<think>" and the next
    // request renders that turn as "<think></think>...", so its token n is "</think>", not y0.
    void store_prefix(Prefilling& p) {
        auto key = p.a.cache_key();
        (void)store_snapshot(p.slot, p.a.mtp_ok, key.size(), false, key);
    }

    // Root store (LeadConfig::prefix_root): the prefill call just ended at the root row, so the slot holds exactly the
    // prompt rows [0, root) (the chunk boundary every chunked prefill has; with MTP the drafter row root - 1 is the
    // chunk-boundary case of store_prefix). Key = those ids. Refusal is counted, never an error.
    void store_root(Prefilling& p, std::uint64_t row) {
        const auto& prompt = p.a.cache_key();
        std::vector<std::uint32_t> key(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(row));
        const bool ok = store_snapshot(p.slot, p.a.mtp_ok, row, false, key);
        std::lock_guard<std::mutex> l(m_);
        ++(ok ? stats_.prefix_root_stores : stats_.prefix_root_refused);
    }

    // Reply-end store (opt-in). The slot holds rows [0, pos): the prompt, then every emitted token except the last
    // one (it is pending: produced by the final step but not yet fed back). A stop token is that pending token too.
    // The store is refused unless the lead can prove the slot is exactly at that committed row frontier: plain
    // (non-MTP) decode only (MTP verify windows / the C1 decoder can leave the engine ahead of the emitted tokens and
    // hold deferred KDA rows), a normal finish, and pos == prompt + emitted - 1. A refused store is counted, never
    // an error; the existing prompt-end entry stays.
    // An imported slot is refused too: its prompt rows carry the optional FAST import identity, while every entry
    // here is keyed by the native prefix identity and is restored by native-route requests (an import-eligible
    // request never looks up). Like the prompt-end store, which the import path never reaches.
    void store_reply(std::uint32_t slot, const char* why) {
        const Active& a = *active_[slot];
        const std::string w = why;
        if (w != "stop" && w != "length") return;  // cancelled / context / failed: not a committed reply
        const auto& prompt = request(a).prompt;
        const bool exact = !a.mtp_ok && a.imported == 0 && a.generated >= 2 && a.emitted.size() == a.generated &&
                           a.pos == prompt.size() + a.emitted.size() - 1 && a.pos < cfg_.capacity;
        if (!exact) {
            if (a.generated >= 2) { std::lock_guard<std::mutex> l(m_); ++stats_.prefix_reply_skipped; }
            return;
        }
        auto key = a.cache_key();
        key.insert(key.end(), a.emitted.begin(), a.emitted.end() - 1);
        (void)store_snapshot(slot, false, a.pos, true, key);
    }

    // Import gate: both ranks digest the slot's state at frontier n (no engine change: seeds stay valid); the decode
    // clock of the request restarts after it.
    void digest_state(std::uint32_t slot, std::size_t n) {
        Control d;
        d.cmd = static_cast<std::uint32_t>(Cmd::state_digest);
        d.pslot = slot;
        d.ppos = n;
        auto words = control_round(d);
        StateDigest g;
        g.key = ticket_key(*active_[slot]);
        g.frontier = n;
        const std::size_t half = words.size() / 2;
        g.rank0.assign(words.begin(), words.begin() + static_cast<std::ptrdiff_t>(half));
        g.rank1.assign(words.begin() + static_cast<std::ptrdiff_t>(half), words.end());
        {
            std::lock_guard<std::mutex> l(m_);
            digests_.push_back(std::move(g));
        }
        active_[slot]->t_first = Clock::now();
    }

    void step_all() {
        if (mtp_slot_ >= 0) leave();
        std::vector<WireRow> rows;
        Control c;
        c.cmd = static_cast<std::uint32_t>(Cmd::step);
        std::array<strix::serve::PairSamplingRow, kMaxRows> choices{};
        for (std::uint32_t s = 0; s < cfg_.slots; ++s) {
            if (!active_[s]) continue;
            auto& a = *active_[s];
            const auto r = c.nrows++;
            c.row[r] = {s, a.last, a.pos};
            rows.push_back(c.row[r]);
            if (a.sampler) {
                c.pflags |= 1U << r;
                choices[r] = {&*a.sampler, a.pos + 1};
            }
        }
        if (c.pflags) c.pflags |= kStepSample;
        const auto t0 = Clock::now();
        const auto out = engine_round(c, nullptr, choices);
        last_rows_ = rows;
        {
            std::lock_guard<std::mutex> l(m_);
            ++stats_.steps;
            stats_.rows += rows.size();
            ++stats_.rows_hist[rows.size()];
            if (!consecutive_slots(rows)) ++stats_.gap_steps;
            if (trace_on_.load())
                trace_.push_back({Clock::now(), nullptr, TraceEvent::step, static_cast<std::uint32_t>(rows.size()), !consecutive_slots(rows)});
            stats_.step_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
        }
        for (std::size_t r = 0; r < rows.size(); ++r) {
            Active& a = *active_[rows[r].slot];
            ++a.pos;
            emit(rows[r].slot, out[r]);
        }
    }

    // Publishes token t of the slot's request (stop tokens included: the API strips them) and decides what follows.
    void emit(std::uint32_t s, std::uint32_t t) {
        Active& a = *active_[s];
        a.last = t;
        ++a.generated;
        if (cfg_.prefix_reply_store && cfg_.prefix_cache_bytes && !a.wmma_prefill) a.emitted.push_back(t);
        if (a.generated == 1 && request(a).observed)
            a.first_token_ms = std::chrono::duration<double, std::milli>(Clock::now() - runtime().inspect(a.state).submitted).count();
        trace(ticket_key(a), TraceEvent::token);
        const std::uint32_t one[1] = {t};
        if (cfg_.g2 && (cfg_.spec_lookup || cfg_.suffix_tail || cfg_.miss_budget) && cfg_.kmax != 0 && a.mtp_ok && !a.sampler) {
            if (!a.batch_drafts) a.batch_drafts = std::make_unique<LaneDrafts>(request(a).prompt, cfg_.suffix_tail);
            if (cfg_.spec_lookup) a.batch_drafts->context.commit(one);
            if (a.batch_drafts->suffix) a.batch_drafts->suffix->commit(one);
        }
        const bool open = runtime().publish(a.state, std::span<const std::uint32_t>(one, 1), true, true);
        const Next n = decide(t, a.generated, request(a).max_tokens, a.pos, cfg_.capacity, a.stops);
        if (n != Next::decode) return finish(s, finish_name(n));
        if (!open) return finish(s, "cancelled");
    }

    void finish(std::uint32_t s, const char* why, const std::string& error = {}) {
        if (mtp_slot_ == static_cast<int>(s)) {
            if (failing_) mtp_slot_ = -1;
            else leave();
        }
        Active& a = *active_[s];
        if (cfg_.prefix_reply_store && cfg_.prefix_cache_bytes && !a.wmma_prefill && error.empty() && !failing_) store_reply(s, why);
        trace(ticket_key(a), TraceEvent::finish);
        strix::serve::GenerationStats st;
        st.finish = why;
        st.prompt_tokens = request(a).prompt.size();
        st.generated_tokens = a.generated;
        strix::serve::record_job_sampling(st, a.sampler ? &*a.sampler : nullptr);  // sampling-v1 and its receipt
        st.prefill_ms = a.prefill_ms;
        st.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - a.t_first).count();
        st.first_token_ms = a.first_token_ms;
        st.imported_tokens = a.imported;
        if (cfg_.prefix_cache_bytes) {
            st.engine_extra.emplace_back("prefix_cache", "{\"hit_tokens\":" + std::to_string(a.hit_tokens) +
                ",\"prefill_tokens\":" + std::to_string(st.prompt_tokens - a.imported - a.hit_tokens) +
                ",\"restore_ms\":" + std::to_string(a.restore_ms) +
                (cfg_.prefix_reply_store ? std::string(",\"kind\":\"") + (a.hit_tokens == 0 ? "none" : a.hit_kind == strix::serve::KeepKind::reply_end ? "reply_end" : "prompt_end") + "\"" : std::string()) + "}");
        }
        if (!a.route.empty()) st.engine_extra.emplace_back("prefill_route", a.route);
        if (a.wmma_prefill) st.engine_extra.emplace_back("glm_pf_wmma", "true");
        runtime().complete_native(a.state, std::move(st), error);
        active_[s].reset();
        table_.release(s);
        std::lock_guard<std::mutex> l(m_);
        ++stats_.finished;
        --stats_.active;
    }

    // One engine command: the control round, then the same engine calls as the follower. Every engine command ends
    // the validity of a prefill seed and of the last step's rows (the drafter reads the engine's last hidden rows).
    std::vector<std::uint32_t> engine_round(Control& c, std::vector<std::uint32_t>* prompt = nullptr,
                                            std::span<const strix::serve::PairSamplingRow> choices = {}) {
        seed_slot_ = -1;
        last_rows_.clear();
        quiesce_due_ = cfg_.quiesce_idle_transport;
        return control_round(c, prompt, choices);
    }
    // A control round without an engine command (import_expect, heartbeat): seeds and last rows stay valid.
    std::vector<std::uint32_t> control_round(Control& c, std::vector<std::uint32_t>* prompt = nullptr,
                                             std::span<const strix::serve::PairSamplingRow> choices = {},
                                             std::uint64_t* paired_pressure = nullptr) {
        const auto before = ch_.round();
        const auto x0 = Clock::now();
        note_peer(ch_.exchange(c));
        control_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - x0).count();
        std::vector<std::uint32_t> none;
        auto out = replay(eng_, ch_, c, prompt ? *prompt : none, true, cfg_.slots, cfg_.capacity,
                          prefix_cache_ ? &*prefix_cache_ : nullptr, choices, paired_pressure);
        { std::lock_guard<std::mutex> l(m_); stats_.rounds += ch_.round() - before; }
        return out;
    }
    // The follower's import status from its last reply block (one round behind; every round updates it).
    void note_peer(const Control& r) {
        peer_import_id_ = r.import_id;
        peer_import_status_ = r.import_status;
        peer_import_token_ = r.import_token;
    }

    // The prompt in prefill waits for its RTX state: commit it once both ranks staged it; on a failure or the timeout
    // the prompt falls back to its own chunked prefill (whose first chunk resets the slot on both ranks).
    void poll_import() {
        Prefilling& p = *imp_;
        std::uint32_t mine = static_cast<std::uint32_t>(ImportStatus::failed);
        if constexpr (requires { eng_.import_report(); }) {
            const ImportReport r = eng_.import_report();
            mine = r.id == p.import_id ? r.status : static_cast<std::uint32_t>(ImportStatus::pending);
        }
        const std::uint32_t peer = peer_import_id_ == p.import_id ? peer_import_status_ : static_cast<std::uint32_t>(ImportStatus::pending);
        const auto ready = static_cast<std::uint32_t>(ImportStatus::ready), failed = static_cast<std::uint32_t>(ImportStatus::failed);
        const double waited = std::chrono::duration<double>(Clock::now() - p.import_t0).count();
        bool rtx_down = false;
        if (!p.import_requested && mine != failed && peer != failed) {
            // The RTX sender connects once, without retry: ask it only after both ranks report their endpoint bound.
            const auto listening = [](std::uint32_t st) { return st == static_cast<std::uint32_t>(ImportStatus::listening) || st == static_cast<std::uint32_t>(ImportStatus::ready); };
            if (listening(mine) && listening(peer) && waited >= cfg_.import_listen_grace_s) {
                p.import_requested = true;
                p.import_t_req = Clock::now();
                rtx_down = !cfg_.rtx_prefill(std::span<const std::uint32_t>(request(p.a).prompt), p.import_id);
            } else if (waited < cfg_.import_timeout_s) {
                return;
            }
        }
        if (p.import_requested && cfg_.rtx_failed && cfg_.rtx_failed(p.import_id)) rtx_down = true;
        const bool ok = mine == ready && peer == ready;
        if (!ok && !rtx_down && mine != failed && peer != failed && waited < cfg_.import_timeout_s) return;
        if (!ok)
            return import_fallback(false, mine == failed ? "rank0_staging_failed" : peer == failed ? "rank1_staging_failed"
                                          : rtx_down    ? "rtx_unavailable"
                                                        : "timeout");
        // Keep receiving/reporting while another prompt owns the engine session, even between pieces.
        // The import's suffix starts a new prefill session; only the lead may order that on both ranks.
        if (pf_ && pf_->units) return;
        commit_import(waited);
    }

    // The import is abandoned: the prompt takes the chunked prefill from position 0 once the prefill place is free
    // (decode-first as any prompt). After an import_state round (`now`) the slot is reset on both ranks at once.
    void import_fallback(bool now, const char* why) {
        {
            std::lock_guard<std::mutex> l(m_);
            ++stats_.import_fallbacks;
        }
        imp_->a.route = std::string("{\"route\":\"pair\",\"fallback\":\"") + why + "\"}";
        const std::uint32_t id = imp_->import_id;
        imp_->import_id = 0;
        if (!now && id != 0) drop_import(id);  // the receivers may still run: free them on both ranks now
        if (now) {
            Control r;
            r.cmd = static_cast<std::uint32_t>(Cmd::heartbeat);
            r.resets = 1U << imp_->slot;
            (void)engine_round(r);
        }
        if (!pf_) {
            pf_ = std::move(imp_);
            imp_.reset();
        }
    }

    // import_state: the slot restored from the staged state on both ranks, then its last prompt token through the
    // same prefill / MTP bootstrap call as its own prefill; the request then decodes. No chunked prefill.
    void commit_import(double waited) {
        if (mtp_slot_ >= 0) leave();
        Prefilling& p = *imp_;
        const std::size_t n = request(p.a).prompt.size();
        Control c;
        c.cmd = static_cast<std::uint32_t>(Cmd::import_state);
        c.resets = 1U << p.slot;
        c.pslot = p.slot;
        c.plen = static_cast<std::uint32_t>(n);
        c.pflags = (p.a.mtp_ok ? kPrefillMtp : 0U) | (cfg_.import_dsa_once ? kImportDsaOnce : 0U);
        c.import_id = p.import_id;
        const auto t0 = Clock::now();
        const std::uint32_t y0 = engine_round(c, &request(p.a).prompt).at(0);
        // Both ranks' outcome: the follower reports it in the reply of the next round (a heartbeat; seeds stay valid).
        // Either rank failed (its slot is reset), or the first tokens differ: the prompt prefills itself instead.
        Control hb;
        hb.cmd = static_cast<std::uint32_t>(Cmd::heartbeat);
        (void)control_round(hb);
        const auto restored = static_cast<std::uint32_t>(ImportStatus::restored);
        bool ok = y0 != kImportFailed && peer_import_id_ == p.import_id && peer_import_status_ == restored && peer_import_token_ == y0;
        if constexpr (requires { eng_.import_report(); }) {
            const ImportReport r = eng_.import_report();
            ok = ok && r.id == p.import_id && r.status == restored;
        }
        // (a failure in the prepare / restored votes aborts on both ranks: "both_restore_failed")
        if (!ok) return import_fallback(true, y0 == kImportFailed && peer_import_status_ != restored ? "both_restore_failed"
                                              : y0 == kImportFailed                                  ? "rank0_restore_failed"
                                              : peer_import_status_ != restored                      ? "rank1_restore_failed"
                                                                                                     : "first_token_mismatch");
        const auto t1 = Clock::now();
        p.a.imported = n - 1;
        {
            std::uint64_t relay_bytes = 0;
            double relay_ms = 0;
            if constexpr (requires { eng_.last_relay.bytes; }) {  // rank 0's side of the DSA relay (dsa_once)
                relay_bytes = eng_.last_relay.bytes;
                relay_ms = eng_.last_relay.ms;
            }
            char buf[384];
            std::snprintf(buf, sizeof buf,
                          "{\"route\":\"rtx\",\"identity\":\"glm-pf-rtx-native-v1 (FAST)\",\"imported_tokens\":%llu,\"wait_ms\":%.1f,\"listen_ms\":%.1f,\"staged_ms\":%.1f,\"commit_ms\":%.1f,"
                          "\"dsa_once\":%s,\"relay_bytes\":%llu,\"relay_ms\":%.1f}",
                          static_cast<unsigned long long>(n - 1), waited * 1000.0,
                          std::chrono::duration<double, std::milli>(p.import_t_req - p.import_t0).count(),
                          std::chrono::duration<double, std::milli>(t0 - p.import_t_req).count(),
                          std::chrono::duration<double, std::milli>(t1 - t0).count(), cfg_.import_dsa_once ? "true" : "false",
                          static_cast<unsigned long long>(cfg_.import_dsa_once ? relay_bytes : 0), cfg_.import_dsa_once ? relay_ms : 0.0);
            p.a.route = buf;
        }
        {
            std::lock_guard<std::mutex> l(m_);
            ++stats_.imports;
            stats_.import_wait_seconds += waited;
            stats_.imported_tokens += n - 1;
            ++stats_.prefills;
            ++stats_.prefill_chunks;
            stats_.prefill_tokens += 1;
            stats_.prefill_seconds += std::chrono::duration<double>(t1 - t0).count();
            if (p.a.mtp_ok) ++stats_.mtp_bootstraps;
            ++stats_.active;
        }
        const std::uint32_t slot = p.slot;
        Active a = std::move(p.a);
        imp_.reset();
        a.prefill_ms = std::chrono::duration<double, std::milli>(t1 - a.t_admit).count();
        a.t_first = t1;
        a.pos = n;
        calib_[slot] = spec::Calibration{};  // a new request: fresh acceptance statistics (as after its own prefill)
        const void* key = ticket_key(a);
        const bool mtp_ok = a.mtp_ok;
        active_[slot] = std::move(a);
        if (cfg_.state_digest) digest_state(slot, n);
        if (request(*active_[slot]).max_tokens == 0) return finish(slot, "length");
        emit(slot, y0);
        trace(key, TraceEvent::first);
        if (mtp_ok) seed_slot_ = static_cast<int>(slot);
    }

    // Close the open MTP decoder (its deferred KDA rows are applied) at a cycle boundary.
    void leave() {
        Control c;
        c.cmd = static_cast<std::uint32_t>(Cmd::mtp_leave);
        c.pslot = static_cast<std::uint32_t>(mtp_slot_);
        mtp_slot_ = -1;
        (void)engine_round(c);
        std::lock_guard<std::mutex> l(m_);
        ++stats_.mtp_leaves;
    }

    // The C1 path: the only request decodes through MTP verify cycles (no prompt in prefill). Entry needs a fresh
    // drafter seed: the request's MTP prefill (the last engine command), or the row the last plain step produced for
    // it (mtp_enter). Otherwise a plain step runs first. Returns false to take the plain step.
    bool mtp_round() {
        if (!mtp_on_.load()) return false;
        if (cfg_.batch && queue_.has_queued_work()) return false;  // admission first, then batched steps
        std::uint32_t s = 0;
        while (!active_[s]) ++s;
        Active& a = *active_[s];
        if (!a.mtp_ok) return false;
        if (mtp_slot_ != static_cast<int>(s)) {
            const SlotSpec& st = eng_.spec_state(s);
            if (!a.sampler && seed_slot_ != static_cast<int>(s) && st.seeded && !st.disabled && st.drafts.size() == 1 && st.p == a.pos) {
                // from batched self-speculation: the slot's drafter seed of its last window
                Control e;
                e.cmd = static_cast<std::uint32_t>(Cmd::mtp_enter);
                e.pflags = kEnterSeed;
                e.row[0] = {s, a.last, a.pos};
                (void)engine_round(e);
                seed_slot_ = static_cast<int>(s);
                std::lock_guard<std::mutex> l(m_);
                ++stats_.mtp_enters;
            }
            if (seed_slot_ != static_cast<int>(s)) {
                std::size_t r = 0;
                while (r < last_rows_.size() && last_rows_[r].slot != s) ++r;
                if (r == last_rows_.size() || a.pos == 0 || a.pos >= cfg_.capacity) return false;
                Control e;
                e.cmd = static_cast<std::uint32_t>(Cmd::mtp_enter);
                e.pslot = static_cast<std::uint32_t>(r);
                // sampled drafts: the seed draft is drawn from the drafter row too (the lead's sampler)
                strix::serve::PairSamplingRow enter_choice;
                if (a.sampler && (sampled_run_flags(*a.sampler) & kRunSampleDrafts) != 0) {
                    e.pflags = sampled_run_flags(*a.sampler);
                    enter_choice.sampler = &*a.sampler;
                }
                e.row[0] = {s, a.last, a.pos - 1};  // the step row that produced a.last
                (void)engine_round(e, nullptr, enter_choice.sampler ? std::span(&enter_choice, 1) :
                                   std::span<strix::serve::PairSamplingRow>{});
                seed_slot_ = static_cast<int>(s);
                std::lock_guard<std::mutex> l(m_);
                ++stats_.mtp_enters;
            }
            mtp_slot_ = static_cast<int>(s);
            mtp_budget_ = 1U + static_cast<std::uint32_t>(std::min<std::uint64_t>(request(a).max_tokens - a.generated,
                                                                                  cfg_.capacity - a.pos));
        }
        Control c;
        c.cmd = static_cast<std::uint32_t>(Cmd::mtp_run);
        c.pslot = s;
        c.budget = mtp_budget_;
        c.cycles = std::clamp(cfg_.mtp_cycles, 1U, kMaxMtpCycles);
        strix::serve::PairSamplingRow choice;
        if (a.sampler) {
            c.pflags = sampled_run_flags(*a.sampler);
            choice.sampler = &*a.sampler;
            choice.stops = a.stops;  // the window ends at a stop id: no row past it is decided or committed
        }
        const auto t0 = Clock::now();
        const auto out = engine_round(c, nullptr, choice.sampler ? std::span(&choice, 1) :
                                      std::span<strix::serve::PairSamplingRow>{});
        {
            std::lock_guard<std::mutex> l(m_);
            ++stats_.mtp_rounds;
            stats_.mtp_tokens += out.size();
            stats_.mtp_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
            if (trace_on_.load()) trace_.push_back({Clock::now(), nullptr, TraceEvent::mtp, static_cast<std::uint32_t>(out.size()), false});
        }
        for (const auto t : out) {
            if (!active_[s]) break;  // finished (stop / cancel): the rest of the cycle is discarded
            ++active_[s]->pos;
            emit(s, t);
        }
        if (out.empty() && active_[s]) throw std::logic_error("MTP round produced no token for an unfinished request");
        return true;
    }

    // ---- batched self-speculation (G2)
    bool g2_ready() const {
        if (!g2_on_.load() || !mtp_on_.load()) return false;
        unsigned n = 0;
        for (const auto& a : active_) {
            if (a && (!a->mtp_ok || a->sampler)) return false;  // batched verify decides greedily
            n += a ? 1U : 0U;
        }
        return n > 0;
    }
    // The G2 policy's plain step (no drafter calls): the slots' drafter seeds lapse with it.
    void g2_plain_step() {
        step_all();
        ++g2_plain_streak_;
        std::lock_guard<std::mutex> l(m_);
        ++stats_.g2_plain;
    }
    double cost_ms(unsigned n, unsigned rows) const { return cost_[std::min(n, kMaxRows)][std::min(rows, kMaxRows)]; }

    // One more draft for slot s (an MTP extension step of its drafter chain).
    void draft_round(std::uint32_t s) {
        Control c;
        c.cmd = static_cast<std::uint32_t>(Cmd::spec_draft);
        c.pslot = s;
        const auto t0 = Clock::now();
        (void)engine_round(c);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        draft_ms_ = 0.8 * draft_ms_ + 0.2 * ms;
        std::lock_guard<std::mutex> l(m_);
        ++stats_.g2_draft_calls;
    }

    // One cycle of every decoding slot: windows sized greedily by expected tokens per cycle cost (each step takes the
    // slot whose next draft has the largest survival-weighted acceptance probability, while the rate improves; a draft
    // not yet proposed costs one drafter step), then ONE spec_verify; tokens emitted per slot.
    void g2_cycle() {
        if (mtp_slot_ >= 0) leave();
        const auto n = decoding_count();
        if (strix::serve::cohort_draft_rows(n, kMaxRows, !cfg_.g2_sparse) == 0) {
            g2_last_n_ = n;
            return g2_plain_step();
        }
        const auto pass_start = Clock::now();
        struct Win {
            std::uint32_t s = 0;
            unsigned k = 0, kcap = 0;
            float surv = 1;
            std::uint32_t remaining = 0;
            std::vector<float> conf;
            std::vector<std::uint32_t> suffix_chain;
            LaneDrafts* lane = nullptr;
            std::size_t arm = strix::spec::ArmSelector::kNone;
            bool copy() const { return lane && arm == lane->copy_arm; }
        };
        std::vector<Win> w;
        for (std::uint32_t s = 0; s < cfg_.slots; ++s) {
            if (!active_[s]) continue;
            const Active& a = *active_[s];
            Win x;
            x.s = s;
            x.remaining = static_cast<std::uint32_t>(std::min<std::uint64_t>(request(a).max_tokens - a.generated, cfg_.capacity - a.pos));
            const SlotSpec& st = eng_.spec_state(s);
            const bool usable = st.seeded && !st.disabled && st.p == a.pos && !st.drafts.empty();
            unsigned room = std::min(spec::draft_limit(cfg_.kmax, x.remaining, a.pos, cfg_.capacity), kMaxRows - 1U);
            x.lane = a.batch_drafts.get();
            if (cfg_.miss_budget && x.lane && room > 0U) {
                const unsigned capped = x.lane->miss_budget.limit(room + 1U);
                room = capped > 1U ? capped - 1U : 0U;
            }
            x.kcap = usable ? room : 0U;
            if (cfg_.spec_lookup && x.lane && room > 0U) {
                x.lane->context.propose(x.lane->copy, {}, room);
                x.arm = x.lane->selector.begin_pass(a.pos, room + 1U);
                if (x.copy()) x.kcap = static_cast<unsigned>(x.lane->copy.tokens.size());
            }
            w.push_back(std::move(x));
        }
        bool any_usable = false;
        for (const auto& x : w) any_usable = any_usable || x.kcap > 0;
        const bool reseed = !any_usable;
        if (reseed) {
            // no drafter seed to draft from: a plain step, unless the slot set changed or the plain run is long enough to
            // try again (an anchor-only window cycle: plain rows + the catch-ups that seed every slot)
            if (n == g2_last_n_ && g2_plain_streak_ < cfg_.g2_retry) return g2_plain_step();
        }
        g2_last_n_ = n;
        unsigned rows = n;
        double gain = 0, cost = cost_ms(n, rows);
        while (rows < kMaxRows) {
            int best = -1;
            float bg = 0;
            for (std::size_t i = 0; i < w.size(); ++i) {
                if (w[i].k >= w[i].kcap) continue;
                const SlotSpec& st = eng_.spec_state(w[i].s);
                const bool copy = w[i].copy();
                const float c = copy ? 1.0F : w[i].k < st.conf.size() ? st.conf[w[i].k] : st.conf.back();
                const auto& calibration = copy ? w[i].lane->confidence : calib_[w[i].s];
                const float g = w[i].surv * calibration.probability(w[i].k + 1, c);
                if (g > bg) {
                    bg = g;
                    best = static_cast<int>(i);
                }
            }
            if (best < 0) break;
            Win& x = w[static_cast<std::size_t>(best)];
            const bool need = !x.copy() && x.k >= eng_.spec_state(x.s).drafts.size();
            const double extra = cost_ms(n, rows + 1) - cost_ms(n, rows) + (need ? draft_ms_ : 0.0);
            if ((n + gain + bg) / (cost + extra) <= (n + gain) / cost) break;
            if (need) {
                draft_round(x.s);
                cost += draft_ms_;
                const SlotSpec& st = eng_.spec_state(x.s);
                if (st.disabled || st.drafts.size() <= x.k) {
                    x.kcap = x.k;
                    continue;
                }
                bg = x.surv * calib_[x.s].probability(x.k + 1, st.conf[x.k]);
            }
            cost += cost_ms(n, rows + 1) - cost_ms(n, rows);
            x.conf.push_back(x.copy() ? 1.0F : eng_.spec_state(x.s).conf[x.k]);
            ++x.k;
            ++rows;
            x.surv = bg;
            gain += bg;
        }
        if (!reseed && rows == n) {
            // A selected copy can buy zero rows. Price that result so its probe
            // cannot strand the lane in a regime where the copy pays nothing.
            g2_plain_step();
            const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - pass_start).count();
            for (const auto& x : w) {
                if (x.arm == strix::spec::ArmSelector::kNone || !active_[x.s]) continue;
                const std::uint32_t token = active_[x.s]->last;
                x.lane->selector.end_pass(x.arm, std::span<const std::uint32_t>(&token, 1), wall_ms);
            }
            return;
        }
        g2_plain_streak_ = 0;
        if (reseed) {
            std::lock_guard<std::mutex> l(m_);
            ++stats_.g2_reseeds;
        }
        if (cfg_.suffix_tail && !reseed) {
            // Optional WP-5 suffix-tail extension within the remaining verify rows of this pass.
            std::vector<double> costs(kMaxRows + 1U, 0.0);
            for (unsigned r = 1U; r <= kMaxRows; ++r) costs[r] = cost_ms(n, r);
            for (auto& x : w) {
                if (rows >= kMaxRows || x.copy() || x.k == 0U || !x.lane || !x.lane->suffix) continue;
                const unsigned max_add = std::min({kMaxRows - rows,
                    x.remaining > x.k + 1U ? x.remaining - x.k - 1U : 0U,
                    static_cast<unsigned>(strix::spec::kSamMaxDraft)});
                if (max_add == 0U) continue;
                const auto& drafts = eng_.spec_state(x.s).drafts;
                x.suffix_chain.assign(drafts.begin(), drafts.begin() + static_cast<std::ptrdiff_t>(x.k));
                strix::spec::SuffixTailPolicy policy{costs};
                policy.max_total_rows = x.k + 1U + max_add;
                policy.survival = x.surv;
                policy.expected = 1.0 + gain;
                policy.max_tail = max_add;
                const unsigned added = strix::spec::append_suffix_tail(*x.lane->suffix, x.suffix_chain, policy);
                if (added > 0U) {
                    x.conf.insert(x.conf.end(), added, static_cast<float>(policy.prior));
                    x.k += added;
                    rows += added;
                } else {
                    x.suffix_chain.clear();
                }
            }
        }
        Control c;
        c.cmd = static_cast<std::uint32_t>(Cmd::spec_verify);
        for (std::size_t i = 0; i < w.size(); ++i) {
            const Active& a = *active_[w[i].s];
            c.row[c.nrows++] = {w[i].s, a.last, a.pos};
            const auto& drafts = !w[i].suffix_chain.empty() ? w[i].suffix_chain
                               : w[i].copy() ? w[i].lane->copy.tokens : eng_.spec_state(w[i].s).drafts;
            for (unsigned j = 0; j < w[i].k; ++j) c.row[c.nrows++] = {w[i].s, drafts[j], a.pos + 1 + j};
            c.sbudget[i] = w[i].remaining;
        }
        const auto t0 = Clock::now();
        const auto out = engine_round(c);
        const auto finished = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(finished - t0).count();
        const double wall_ms = std::chrono::duration<double, std::milli>(finished - pass_start).count();
        cost_[std::min(n, kMaxRows)][c.nrows] = 0.8 * cost_[std::min(n, kMaxRows)][c.nrows] + 0.2 * ms;
        std::size_t at = 0;
        std::uint64_t drafts = 0, accepted = 0, emitted = 0, lookup_drafts = 0, lookup_accepted = 0;
        for (std::size_t i = 0; i < w.size(); ++i) {
            if (at >= out.size()) throw std::logic_error("spec_verify: short output");
            const std::uint32_t cnt = out[at++];
            if (cnt == 0 || at + cnt > out.size()) throw std::logic_error("spec_verify: bad window output");
            const Win& x = w[i];
            const unsigned m = cnt - 1;  // accepted drafts when the window ended with a bonus
            auto& calibration = x.copy() ? x.lane->confidence : calib_[x.s];
            if (cnt < x.remaining && m <= x.k)  // not terminal: a bonus ended it
                for (unsigned d = 1; d <= x.k && d <= m + 1; ++d) calibration.observe(d, x.conf[d - 1], d <= m);
            if (x.arm != strix::spec::ArmSelector::kNone)
                x.lane->selector.end_pass(x.arm, std::span<const std::uint32_t>(out).subspan(at, cnt), wall_ms);
            drafts += x.k;
            accepted += std::min<unsigned>(m, x.k);
            if (x.copy()) {
                lookup_drafts += x.k;
                lookup_accepted += std::min<unsigned>(m, x.k);
            }
            emitted += cnt;
            for (std::uint32_t j = 0; j < cnt; ++j) {
                const std::uint32_t t = out[at++];
                if (!active_[x.s]) continue;  // finished (stop / cancel): the rest of its window is discarded
                ++active_[x.s]->pos;
                emit(x.s, t);
            }
        }
        std::lock_guard<std::mutex> l(m_);
        ++stats_.g2_cycles;
        stats_.g2_rows += c.nrows;
        stats_.g2_windows += n;
        stats_.g2_drafts += drafts;
        stats_.g2_accepted += accepted;
        stats_.g2_lookup_drafts += lookup_drafts;
        stats_.g2_lookup_accepted += lookup_accepted;
        stats_.g2_tokens += emitted;
        stats_.g2_seconds += ms / 1000.0;
        ++stats_.rows_hist[c.nrows];
        if (trace_on_.load()) trace_.push_back({Clock::now(), nullptr, TraceEvent::step, c.nrows, false});
    }

    void trace(const void* key, TraceEvent::Kind kind) {
        if (!trace_on_.load()) return;
        std::lock_guard<std::mutex> l(m_);
        trace_.push_back({Clock::now(), key, kind, 0, false});
    }

    void fail_all(const std::string& error) {
        for (std::uint32_t s = 0; s < cfg_.slots; ++s)
            if (active_[s]) finish(s, "length", error);
        for (auto* p : {&pf_, &imp_})
            if (*p) {
                strix::serve::GenerationStats st;
                st.prompt_tokens = request((*p)->a).prompt.size();
                strix::serve::record_job_sampling(st, (*p)->a.sampler ? &*(*p)->a.sampler : nullptr);
                runtime().complete_native((*p)->a.state, std::move(st), error);
                table_.release((*p)->slot);
                p->reset();
            }
    }

    Eng& eng_;
    Channel& ch_;
    strix::serve::GenerationQueue& queue_;
    LeadConfig cfg_;
    std::atomic<bool>& stop_;
    SlotTable table_;
    std::vector<std::optional<Active>> active_;
    std::optional<Prefilling> pf_;
    strix::serve::PrefillDecodeDebt decode_debt_;
    std::optional<Prefilling> imp_;  // the prompt waiting for its RTX state (its slot allocated), off the prefill place
    std::uint32_t next_import_id_ = 1, peer_import_id_ = 0, peer_import_status_ = 0, peer_import_token_ = 0;
    std::atomic<bool> mtp_on_;
    std::atomic<unsigned> chunk_;
    std::atomic<bool> g2_on_;
    std::vector<spec::Calibration> calib_;  // per slot (rank 0: window sizes)
    double cost_[kMaxRows + 1][kMaxRows + 1]{};  // ms of a spec_verify round by [windows][rows]
    double draft_ms_ = 2.5;
    unsigned g2_last_n_ = 0, g2_plain_streak_ = 0;
    std::atomic<bool> trace_on_{false};
    std::vector<TraceEvent> trace_;
    std::vector<StateDigest> digests_;
    std::atomic<bool> route_on_{true};
    bool failing_ = false;
    int mtp_slot_ = -1;   // slot of the open MTP decoder
    int seed_slot_ = -1;  // slot whose drafter seed is fresh (MTP prefill / mtp_enter was the last engine command)
    std::uint32_t mtp_budget_ = 0;
    std::vector<WireRow> last_rows_;  // rows of the last engine command when it was a step
    mutable std::mutex m_;
    LeadStats stats_;
    std::optional<PrefixCache> prefix_cache_;
    std::uint64_t next_prefix_id_ = 1;
    std::atomic<bool> prefix_clear_{false};
    static constexpr std::uint64_t kNoBudget = ~0ULL;
    std::atomic<std::uint64_t> prefix_budget_request_{kNoBudget};
    Clock::time_point last_round_ = Clock::now();
    bool quiesce_due_ = false;
    double control_ms_ = 0;  // control exchanges since the last prefill chunk started (timeline)
    bool drained_ = false;
    std::string failure_;
    // Destroy Runtime first: cleanup borrows native records and engine/channel.
    GlmSessionOwner owner_;
};

}  // namespace strix::glm::serve
