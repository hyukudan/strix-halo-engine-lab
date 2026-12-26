#pragma once
#include "strix/serve/pair_sampling.hpp"
// Rank-0 native planner; SessionRuntime owns requests and leases.
// Engine/runner/clock are compile-time seams for host control traces.
#include "minimax_sched.hpp"
#include "minimax_control.hpp"
#include "minimax_api.hpp"
#include "minimax_session.hpp"
#include "session_engine.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/resident_plan.hpp"
#include "strix/serve/session_runtime.hpp"
#include "strix/session/state_image.hpp"
#include "minimax/dspark/minimax_dspark.hpp"
#include "minimax/dspark/minimax_auto.hpp"
#include "minimax/serve/minimax_speculation.hpp"
#include "strix/spec/lookup/index.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <type_traits>
#include <functional>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <unordered_map>
#include "strix/levers.hpp"
namespace strix::minimax::serve::lead {
namespace mm = strix::minimax::engine;
namespace sv = strix::serve;
namespace ms = strix::minimax::serve;
namespace ds = strix::minimax::dspark;
// Resident-slot reuse of a prefill prefix (opt-in, exactly "1"; both ranks must vote).
inline bool prefix_cache_requested() {
    return strix::envcfg::flag("STRIX_MM_SERVE_PREFIX", false, strix::EnvFlagMatch::exact);
}
// Conversation mode on top of it (opt-in, exactly "1"; both ranks must vote): a finished reply keeps its slot's rows
// and the follow-up turn restarts prefill at that frontier. Not bitwise equal to a cold full prefill.
inline bool conversation_cache_requested() {
    return strix::envcfg::flag("STRIX_MM_SERVE_CONVERSATION", false, strix::EnvFlagMatch::exact);
}
using Clock = std::chrono::steady_clock;
using ms::Command;
using ms::Control;
using ms::exchange;
constexpr std::uint32_t kStepRows = 8;
inline double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b-a).count(); }
using Drafts = ms::SessionDraft;
// ---- rank 0: scheduler policy (runtime switchable) and counters ----
using Sched = ms::Sched;
struct Policy : ms::RequestPolicy {
    bool nest = true;
    bool short_first = true;
    ds::Mode dspark_mode = ds::Mode::automatic;
    ds::Prior dspark_prior = ds::Prior::structural_v1;
    std::uint32_t inflight = static_cast<std::uint32_t>(ms::draft_data::inflight);  // maximum live requests with DSpark contexts
    std::uint32_t draft_slots = 8;  // at most this many slots draft in one cycle
    std::uint64_t context_rows = 0;  // longest prompt that may hold a DSpark context (0 = one engine chunk, max_rows)
    bool lookup = ms::draft_data::lookup;             // prompt-lookup windows (STRIX_MM_LOOKUP at startup; /admin/sched "lookup")
    std::uint64_t epoch = 0;      // bumped by every change (the lead resets its cost tables / gates)
};
struct Counters {
    double step_s = 0, prefill_s = 0, draft_s = 0, idle_s = 0, stall_s = 0;
    unsigned max_unit_layers = 0;
    std::uint64_t cancels = 0;  // open prefills abandoned (client gone)
    // DSpark coverage: cycles with >= 2 windows (k >= 1), of which with unequal k; windows with a rejected draft
    std::uint64_t multi_windows = 0, unequal_windows = 0, rejections = 0;
    // prompt lookup: windows drafted from the request's own context, their rows and accepted tokens; host time
    std::uint64_t lookup_windows = 0, lookup_drafted = 0, lookup_accepted = 0;
    double lookup_s = 0;
    std::uint64_t steps = 0, step_rows = 0, units = 0, prefills = 0, drafts = 0, drafted = 0, accepted = 0, plain_cycles = 0,
                  draft_cycles = 0;
    std::array<std::uint64_t, kStepRows + 1> rows_hist{};
};
// Per-request extras beyond sv::GenerationStats, for the reply's timings and the request log.
using Extra = ms::RequestExtra;
struct Shared {
    std::mutex m;
    Policy policy;
    Counters counters;
    std::string unlimited_reason, nest_reason;
    unsigned nest_rows = 0;
    std::uint64_t active_id = 0, parked_id = 0;
    bool nest_taps = false;
    bool prefix_reuse = false; // negotiated once, both ranks and alignment
    bool conversation = false; // negotiated once, both ranks, needs prefix_reuse
    bool sampling = false; // negotiated once before the first command
    TokenSamplerOptions sampler_options{};
    strix::session::Identity prefix_identity;
    std::function<bool(std::uint64_t)> prefill_int4_regime;
    std::uint32_t dspark_live = 0, dspark_contexts = 0;
    std::unordered_map<const sv::GenerationTicket*, Extra> extras;
};

struct Running {
    explicit Running(sv::SessionLease lease) : job(lease.taken), state(lease.state), stats(lease.stats) {}
    sv::TakenJob& job; // borrowed from SessionRuntime, never owns the ticket
    strix::session::KvHandle state;
    std::uint32_t slot = 0;
    std::uint64_t reused = 0;
    std::uint64_t pos = 0;  // position of `last` (the next input token)
    std::uint32_t last = 0;
    sv::GenerationStats& stats;
    Extra x;
    ms::RequestPolicy policy;  // effective operation policy, retained for prefill, cancellation and decoder residency
    Clock::time_point decode_start, first_emit, last_emit;
    std::uint64_t request_id = 0;  // stable across slot reuse, for the optional timeline
    Clock::time_point prefill_start;
    ms::NestQuota nest_quota;
    bool prefilling = false;
    bool context = false;  // DSpark: the drafter context of this slot is complete
    std::optional<strix::TokenSampler> sampler;
    ds::Prior dspark_prior = ds::Prior::structural_v1;
    std::unique_ptr<ms::BlockChain> chain;  // on the heap: an optional holder of its function member trips maybe-uninitialized
    std::unique_ptr<ms::SpecLane> speculator;
    bool drafted = false;
};

inline bool is_stop(const Running& r, std::uint32_t id) {
    return std::find(r.job.job.stop_tokens.begin(), r.job.job.stop_tokens.end(), id) != r.job.job.stop_tokens.end();
}

// Cycle costs measured by rank 0 (seconds), by total rows and step shape: plain (one row per slot), one slot's window
// (fused MSA), mixed (several slots, at least one window: per-row MSA). Unmeasured row counts are scaled from the
// measured ones of the same shape by 1 + 0.12 (R - r) (the measurement verify slope), then from plain.
struct Costs {
    std::array<std::array<double, kStepRows + 1>, 3> v{};
    void reset() { *this = Costs{}; }
    static void ema(double& c, double x) { c = c <= 0 ? x : 0.8 * c + 0.2 * x; }
    void observe(unsigned shape, std::uint32_t rows, double s) {
        if (shape < v.size() && rows <= kStepRows) ema(v[shape][rows], s);
    }
    [[nodiscard]] bool has_observations() const noexcept {
        for (const auto& row : v)
            for (const double x : row)
                if (x > 0.0) return true;
        return false;
    }
    [[nodiscard]] double at(unsigned shape, std::uint32_t rows) const {
        const double scale = 1.0 + 0.12 * static_cast<double>(rows > 0U ? rows - 1U : 0U);
        for (unsigned sh : {shape, 0U}) {
            if (sh >= v.size()) continue;
            if (rows <= kStepRows && v[sh][rows] > 0) return v[sh][rows];
            double base = 0;
            int n = 0;
            for (std::uint32_t r = 1; r <= kStepRows; ++r)
                if (v[sh][r] > 0) {
                    base += v[sh][r] / (1.0 + 0.12 * (r - 1));
                    ++n;
                }
            if (n > 0) return base / n * scale;
        }
        return 0.05 * scale;
    }
    [[nodiscard]] std::vector<double> verify_curve_ms(unsigned shape, std::uint32_t max_rows) const {
        std::vector<double> out;
        out.reserve(max_rows);
        for (std::uint32_t r = 1U; r <= max_rows; ++r) out.push_back(at(shape, r) * 1e3);
        return out;
    }
};

inline void log_request(const Running& r, const char* finish) {
    std::fprintf(stderr, "mmserve-dspark mode=%s reason=%s prior=%s\n", r.x.dspark_mode.c_str(), r.x.dspark_reason.c_str(), ds::prior_name(r.dspark_prior));
    if (r.speculator) {
        const auto& selector = r.speculator->selector();
        for (std::size_t i = 0; i < selector.size(); ++i) {
            const auto& arm = selector.stats(i);
            std::fprintf(stderr, "mmserve-spec slot=%u arm=%s passes=%llu probes=%llu wins=%llu switches=%llu\n",
                         r.slot, arm.name.c_str(), static_cast<unsigned long long>(arm.passes),
                         static_cast<unsigned long long>(arm.probes), static_cast<unsigned long long>(arm.wins),
                         static_cast<unsigned long long>(selector.switches()));
        }
    }
    std::fprintf(stderr, "mmserve-policy sched=%s service_ms=%.1f max_unit_layers=%u short_first=%u fallback=%s nested=%u parent_request=%llu task_id=%llu\n",
                 r.x.sched.c_str(), r.x.service_ms, r.x.max_unit_layers, r.x.short_first ? 1U : 0U, r.x.fallback_reason.c_str(), r.x.nested ? 1U : 0U,
                 static_cast<unsigned long long>(r.x.parent_request), static_cast<unsigned long long>(r.request_id));
    std::fprintf(stderr,
                 "{\"event\":\"mmserve-req\",\"slot\":%u,\"prompt_tokens\":%llu,\"prompt_fnv\":\"%s\",\"tokens\":%llu,\"ids_fnv\":\"%s\","
                 "\"finish\":\"%s\",\"queue_ms\":%.1f,\"ttft_ms\":%.1f,\"prefill_ms\":%.1f,\"prefill_units\":%llu,\"decode_ms\":%.1f,"
                 "\"task_id\":%llu,\"parent_task_id\":%llu,\"nest_count\":%llu,\"park_wall_ms\":%.1f,\"nest_service_ms\":%.1f,\"nest_switch_ms\":%.1f,\"max_gap_ms\":%.1f,\"stall_ms\":%.1f,\"cycles\":%llu,\"drafted\":%llu,\"accepted\":%llu,\"context\":%s}\n",
                 r.slot, static_cast<unsigned long long>(r.stats.prompt_tokens), sv::resident::hex64(r.x.prompt_fnv).c_str(),
                 static_cast<unsigned long long>(r.stats.generated_tokens), sv::resident::hex64(r.x.ids_fnv).c_str(), finish,
                 std::chrono::duration<double, std::milli>(r.job.started - r.job.submitted).count(), r.x.ttft_ms, r.x.prefill_wall_ms,
                 static_cast<unsigned long long>(r.x.units), r.stats.decode_ms,
                 static_cast<unsigned long long>(r.request_id), static_cast<unsigned long long>(r.x.parent_request),
                 static_cast<unsigned long long>(r.x.nest_count), r.x.park_wall_ms, r.x.nest_service_ms, r.x.nest_switch_ms, r.x.max_gap_ms, r.x.stall_ms,
                 static_cast<unsigned long long>(r.x.cycles), static_cast<unsigned long long>(r.x.drafted),
                 static_cast<unsigned long long>(r.x.accepted), r.x.context ? "true" : "false");
}

// ---- rank 0: the scheduler ----
template<class Engine, class Runner, class Time = std::chrono::steady_clock>
class Lead {
    static constexpr bool has_sampling_backend = requires (Runner& runner, std::span<const sv::PairSamplingRow> choices,
                                                            std::span<std::uint32_t> tokens) {
        runner.sample_outputs(tokens.size(), 1U, choices, tokens);
    };
public:
    [[nodiscard]] bool supports_sampling() const noexcept { return has_sampling_backend && sh_.sampling; }
    Lead(Engine& eng, Runner& run, sv::GenerationQueue& queue, Shared& shared, std::uint64_t max_rows, bool taps, std::atomic<bool>& stop,
         ms::SessionService* session = nullptr, std::shared_ptr<PrefixStateCache> cache_owner = {})
        : eng_(eng), run_(run), sh_(shared), slots_(eng.slots()), capacity_(eng.capacity()), max_rows_(max_rows),
          plans_(slots_), stop_(stop), session_(session), taps_(taps),
          backend_(run), adapter_(backend_, slots_, capacity_, [this](auto h) { release_native(h); },
              [this] { return eng_.prefill_progress(); }, false, ms::paired::InputProfile::off,
              has_sampling_backend && shared.sampling),
          store_(slots_, 2, adapter_.storage_hooks()), runtime_(queue, adapter_, store_, {}, owner_hooks(), std::move(cache_owner)) {
        adapter_.attach(store_);
        if (sh_.prefix_reuse) {
            if constexpr (requires { eng_.prefill_reuse_rows(); }) reuse_rows_ = eng_.prefill_reuse_rows();
            if (!reuse_rows_ || !sh_.prefix_identity.known() || sh_.prefix_identity.ranks != 2)
                throw std::invalid_argument("MiniMax resident identity/alignment unavailable");
            conversation_ = sh_.conversation;
        } else if (sh_.conversation) throw std::invalid_argument("MiniMax conversation mode needs prefix reuse");
        lock_ = strix::pair::Lockstep(static_cast<std::uint32_t>(eng_.rank()), run.control_round);
        const char* v = ::strix::levers::raw("STRIX_MM_SERVE_TIMELINE");
        timeline_on_ = v != nullptr && std::strcmp(v, "1") == 0;
        if (timeline_on_) timeline_origin_ = Time::now();
        // STRIX_MM_LOOKUP_TOKENS (index capacity)
        if (const char* t = ::strix::levers::raw("STRIX_MM_LOOKUP_TOKENS"); t != nullptr && *t)
            lookup_tokens_ = static_cast<std::uint32_t>(std::clamp(std::atoll(t), 1024LL, 1LL << 20));
    }

    sv::SessionRuntime& runtime() noexcept { return runtime_; }
    void loop() try { runtime().run(); }
    catch (...) { eng_.abort("control channel: protocol failure"); throw; }

private:
    sv::SessionHooks owner_hooks() {
        sv::SessionHooks h;
        h.identity = sh_.prefix_identity;
        h.resident_identity = [this](const sv::GenerationJob& job) {
            auto id = sh_.prefix_identity;
            if (sh_.prefill_int4_regime)
                id.profile += sh_.prefill_int4_regime(job.prompt.size()) ? ":int4" : ":native";
            return id;
        };
        h.control_turn = [this](sv::SessionRuntime&) { control_turn(); };
        h.closing = [this] { close_native(); };
        h.failed = [this] { eng_.abort("control channel: protocol failure"); };
        h.stopped = [this] {
            flush_timeline();
            Control bye; bye.command = static_cast<std::uint32_t>(Command::shutdown);
            (void)exchange(eng_, bye, lock_);
        };
        h.stop_requested = [this] { return stop_.load(); };
        h.now = [] { return Time::now(); };
        if constexpr (requires { Time::sleep_for(std::chrono::milliseconds(2)); })
            h.wait = [](auto d) { Time::sleep_for(d); };
        h.validate_session = [this](const sv::GenerationJob& j) {
            if (!session_ || j.session.empty() || !j.session_id.empty())
                throw std::invalid_argument("unsupported named session");
        };
        return h;
    }
    void control_turn() {
        refresh_policy();
        sync_taps();
        bool worked = false;
        // a client gone while its prefill is open: the task is abandoned at this unit boundary (both ranks)
        for (std::uint32_t slot = 0; slot < slots_; ++slot) {
            auto& r = plans_[slot];
            if (!r || !r->prefilling || !r->job.ticket->cancelled()) continue;
            Control c;
            c.command = static_cast<std::uint32_t>(Command::cancel);
            c.task_id = r->request_id;
            (void)exchange(eng_, c, lock_);
            const auto progress = eng_.prefill_progress(eng_.prefill_progress(true).id == c.task_id);
            run_.prefill_cancel(c.task_id);
            if (timeline_on_) timeline("cancel", Time::now(), "ticket", slot, progress.layer, progress.layer, timeline_task(progress));
            layer_.reset_pending();
            r->decode_start = Time::now();
            r->stats.prefill_ms = elapsed(r->prefill_start);
            finish(r, "cancelled");
            if (slot == parked_slot_) parked_slot_ = slots_;
            add([](Counters& k) { ++k.cancels; });
        }
        if (!eng_.prefill_active() && eng_.prefill_progress(true).open) unpark();
        if (eng_.prefill_active() && !eng_.prefill_progress(true).open && pol_.nest) {
            if (!admit(true) && nested_needs_decode_ && decoding_count() > 0) {
                cycle();
                (void)admit(true);  // re-evaluate real ages after the complete cycle
            }
        }
        {
            std::lock_guard<std::mutex> l(sh_.m);
            sh_.active_id = eng_.prefill_active() ? eng_.prefill_progress().id : 0;
            sh_.parked_id = eng_.prefill_progress(true).open ? eng_.prefill_progress(true).id : 0;
        }
        for (auto& r : plans_)
            if (r && r->policy.sched == Sched::interleave && !r->prefilling && r->job.ticket->cancelled()) finish(r, "cancelled");
        // admission: one open prefill at a time
        if (!eng_.prefill_open()) worked |= admit();
        if (eng_.prefill_open()) {
            const auto& policy = plans_[prefill_slot_]->policy;
            const bool off = plans_[prefill_slot_]->policy.sched == Sched::off;
            const bool fresh = plans_[prefill_slot_]->x.units == 0;  // a started task keeps interleaving
            // Whole admissions share a deadline; started tasks retain layer boundaries.
            const auto n = decoding_count();
            const bool whole = plans_[prefill_slot_]->x.nested || off || ms::runs_whole(fresh, predicted_rest_ms(), policy.service_ms, n > 0,
                live_gap_ms(policy.gap_ms), cycle_ms(std::min(n + 1, kStepRows)), longest_wait_ms(), ms::control_margin_ms);
            if (off || whole) {
                prefill_unit(~0U);
                last_round_ = Time::now();
                // Reconsider the next candidate against all last-emission deadlines. Never wait for arrivals.
                return;
            }
        }
        if (decoding_count() > 0 && (!eng_.prefill_open() || !deadline_serviced_)) {
            cycle();
            worked = true;
        }
        if (eng_.prefill_open()) {
            // A cycle just serviced every decoder. If a single layer still cannot fit, advance once;
            // no schedule can meet that target without changing the numerical unit.
            prefill_unit(std::max(1U, unit_layers()));
            worked = true;
        }
        if (worked) {
            last_round_ = Time::now();
            return;
        }
        if (std::chrono::duration<double>(Time::now() - last_round_).count() > 1.0) {  // keep rank 1 and the link alive
            Control hb;
            hb.command = static_cast<std::uint32_t>(Command::heartbeat);
            const auto hb0 = timeline_on_ ? Time::now() : Clock::time_point{};
            (void)exchange(eng_, hb, lock_);
            // Both ranks at an idle heartbeat, with no exchange in flight.
            // Native runners retire preposted direct receives before their
            // DMA deadline; pure host runners need no transport hook.
            if constexpr (requires { run_.quiesce(); }) run_.quiesce();
            if (timeline_on_) timeline("heartbeat", hb0, "deadline");
            last_round_ = Time::now();
        }
        const auto idle0 = Time::now();
        // Idle pause. Real clock: a submit wakes the loop at once, capped at 20 ms (and at the 1 s heartbeat) so the
        // stop flag stays prompt; queued work that is not admitted keeps the short poll so the loop never spins. An
        // injected test clock keeps its own 2 ms sleep.
        auto pause = std::chrono::milliseconds(2);
        if constexpr (std::is_same_v<Time, std::chrono::steady_clock>) {
            if (!runtime_.has_waiting([](const sv::GenerationJob&, std::chrono::steady_clock::time_point) { return true; })) {
                const auto due = std::chrono::duration_cast<std::chrono::milliseconds>(
                    last_round_ + std::chrono::seconds(1) - idle0);
                pause = std::clamp(due, std::chrono::milliseconds(1), std::chrono::milliseconds(20));
            }
        }
        runtime_.wait_for(pause);
        add([&](Counters& c) { c.idle_s += secs(idle0, Time::now()); });
        if (timeline_on_) timeline("idle", idle0, "defer");
        flush_timeline();
    }
    void close_native() {
        for (const bool parked : {false, true}) {
            const auto p = eng_.prefill_progress(parked);
            if (!p.open) continue;
            Control c;
            c.command = static_cast<std::uint32_t>(Command::cancel);
            c.task_id = p.id;
            (void)exchange(eng_, c, lock_);
            run_.prefill_cancel(p.id);
        }
        for (auto& r : plans_)
            if (r) finish(r, "cancelled");
    }
    void release_native(strix::session::KvHandle h) {
        // Invalidate any partial native task before this physical slot can be
        // leased again. Completed slots are overwritten by native prefill;
        // no unqualified cache or old suffix becomes visible through the store.
        for (bool parked : {false, true}) {
            const auto p = eng_.prefill_progress(parked);
            if (!p.open || p.slot != h.slot || p.generation != h.generation) continue;
            Control c; c.command = static_cast<std::uint32_t>(Command::cancel);
            c.task_id = p.id;
            (void)exchange(eng_, c, lock_); run_.prefill_cancel(p.id);
        }
    }

    static double elapsed(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Time::now() - start).count(); }
    template <class F> void add(F f) {
        std::lock_guard<std::mutex> l(sh_.m);
        f(sh_.counters);
    }
    // The engine's draft taps follow DSpark on / off (taps cost capture work in every call): switched on both ranks with
    // no prefill open; requests admitted while they were off have no drafter context.
    void sync_taps() {
        bool active = false;
        for (const auto& r : plans_) active |= r && r->context;
        const bool want = run_.dd != nullptr && (pol_.dspark_mode == ds::Mode::on ||
                          (pol_.dspark_mode == ds::Mode::automatic && active));
        if (want == taps_ || eng_.prefill_open() || parked_slot_ < slots_) return;
        Control c;
        c.command = static_cast<std::uint32_t>(Command::taps);
        c.pflags = want ? 1U : 0U;
        (void)exchange(eng_, c, lock_);
        eng_.set_taps(want);
        taps_ = want;
    }
    void refresh_policy() {
        std::lock_guard<std::mutex> l(sh_.m);
        if (sh_.policy.epoch != pol_.epoch) {  // reset optimization gates, retain deadline safety estimates
            std::uint32_t retiring = 0;
            for (const auto& r : plans_) if (r && r->context) retiring |= 1U << r->slot;
            if (retiring != 0) {
                Control c;
                c.command = static_cast<std::uint32_t>(Command::retire);
                c.append = retiring;
                (void)exchange(eng_, c, lock_);
                run_.retire_contexts(retiring);
            }
            for (auto& r : plans_) if (r) {
                r->context = false;
                r->x.context = false;
                r->x.dspark_reason = "plain:policy_epoch";
                // Retired contexts must also drop their captured model proposal callback.
                if (!r->prefilling)
                    start_speculation(*r, sh_.policy.lookup);
            }
            costs_.reset();
            // Deadline safety samples survive policy/counter epochs.
        }
        pol_ = sh_.policy;
        sh_.dspark_live = inflight();
        sh_.dspark_contexts = 0;
        for (const auto& r : plans_) if (r && r->context) ++sh_.dspark_contexts;
    }
    std::uint32_t decoding_count() const {
        std::uint32_t n = 0;
        for (const auto& r : plans_) n += r && !r->prefilling ? 1U : 0U;
        return n;
    }
    std::uint32_t inflight() const {
        std::uint32_t n = 0;
        for (const auto& r : plans_) n += r ? 1U : 0U;
        return n;
    }

    void finish(std::optional<Running>& r, const std::string& why) {
        if (r->slot == parked_slot_) {
            r->x.park_wall_ms += elapsed(park_start_);
            const double switch_ms = ms::nest_switch_ms(elapsed(nest_start_), nest_service_ms_);
            r->x.nest_switch_ms += switch_ms;
            nest_switch_upper_ms_ = std::max(nest_switch_upper_ms_, switch_ms);
        }
        r->stats.finish = why;
        r->stats.decode_ms = elapsed(r->decode_start);
        r->stats.cycles = r->x.cycles;
        r->stats.proposed = r->x.drafted;
        r->stats.accepted = r->x.accepted;
        // armed instrumentation (requests the queue marked observed at submission): submit -> first emitted token, the
        // time emit() already took right before that token's publish; none when no token was emitted
        if (r->job.job.observed && r->stats.generated_tokens > 0) r->stats.first_token_ms = r->x.ttft_ms;
        log_request(*r, why.c_str());
        {
            std::lock_guard<std::mutex> l(sh_.m);
            sh_.extras[r->job.ticket.get()] = r->x;
        }
        const auto state = r->state;
        const auto resident = reuse_rows_ ? (r->prefilling ? r->reused : r->stats.prompt_tokens) : 0;
        const auto safe = reuse_rows_ ? resident - resident % reuse_rows_ : 0;
        // Conversation mode: a reply that ended on its own (stop / length) in a plain, non-nested lane without a drafter
        // context keeps its consumed rows (prompt + reply up to the last committed token; the final emitted token is
        // the pending anchor and stays in the next turn's suffix). Everything else keeps the aligned prompt record.
        const bool keep_reply = conversation_ && !r->prefilling && !r->context && !r->x.nested && (why == "stop" || why == "length");
        const auto consumed = keep_reply ? store_.consumed(state) : 0;
        const auto prompt_rows = r->stats.prompt_tokens;
        r.reset();
        if (keep_reply && consumed >= prompt_rows) runtime_.complete(state, {}, sv::ResidentClaim{consumed, consumed - prompt_rows});
        else runtime_.complete(state, {}, safe);
    }

    // Emits `ids` of request r in order until a stop token, a cancellation or its token limit; returns false when r ended.
    bool emit(std::optional<Running>& r, std::span<const std::uint32_t> ids, std::uint32_t* emitted = nullptr) {
        for (const auto id : ids) {
            if (emitted != nullptr) ++*emitted;
            const auto now = Time::now();
            if (r->stats.generated_tokens == 0) {
                r->first_emit = now;
                r->x.ttft_ms = std::chrono::duration<double, std::milli>(now - r->job.submitted).count();
            } else r->x.max_gap_ms = std::max(r->x.max_gap_ms, std::chrono::duration<double, std::milli>(now - r->last_emit).count());
            r->last_emit = now;
            r->x.ids_fnv = strix::session::state_image::fnv64(std::as_bytes(std::span(&id, 1)), r->x.ids_fnv);
            adapter_.commit(r->state, id);
            const bool more = runtime_.publish(r->state, std::span(&id, 1));
            if (is_stop(*r, id)) {
                finish(r, "stop");
                return false;
            }
            if (!more) {
                finish(r, "cancelled");
                return false;
            }
            if (r->stats.generated_tokens >= r->job.job.max_tokens) {
                finish(r, "length");
                return false;
            }
        }
        return true;
    }

    bool protected_decoder(Clock::time_point submitted) const {
        for (const auto& r : plans_)
            if (r && !r->prefilling && !r->job.ticket->cancelled() && ms::protects(submitted, r->first_emit, r->stats.generated_tokens > 0)) return true;
        return false;
    }
    bool waiting_child(const sv::GenerationJob& job, Clock::time_point submitted,
                       Clock::time_point parent_submitted, Clock::time_point started) const {
        return (!session_ || job.session.empty()) && job.prompt.size() <= std::min(512U, eng_.nested_rows()) && job.prompt.size() > 0 &&
            job.prompt.size() + 1 < capacity_ && ms::waiting_short(submitted, parent_submitted, started);
    }
    bool nested_candidate(const sv::GenerationJob& job, Clock::time_point submitted) {
        const auto reject = [&](const char* reason) {
            if (timeline_on_) timeline("nest-reject", Time::now(), reason, prefill_slot_, 0, 0,
                "\"candidate_rows\":" + std::to_string(job.prompt.size()));
            return false;
        };
        if (!eng_.prefill_active()) return reject("no boundary");
        const auto& parent = *plans_[prefill_slot_];
        if (!ms::nest_timing(parent.policy.sched == Sched::off, protected_decoder(submitted),
            waiting_child(job, submitted, parent.job.submitted, parent.prefill_start))) return reject("timing");
        const auto n = decoding_count();
        const double gap = live_gap_ms(pol_.gap_ms);
        const double predicted = predicted_prompt_ms(job.prompt.size());
        const auto fits = [&](double wait) {
            return job.prompt.size() + 1 < capacity_ && ms::nest_fits(job.prompt.size(), eng_.nested_rows(), pol_.nest,
                parent.policy.sched == Sched::interleave, pol_.sched == Sched::interleave,
                *eng_.prefill_unlimited_reason() == 0 && parent.x.units > 0,
                eng_.prefill_progress(true).open, inflight() < slots_, parent.nest_quota,
                predicted, gap, wait, cycle_ms(std::min(n + 1, kStepRows)), nest_switch_upper_ms_, n > 0);
        };
        const bool ready = fits(longest_wait_ms());
        if (ready) return true;
        if (fits(0)) { nested_needs_decode_ = true; return reject("decode-needed"); }
        if (timeline_on_) {
            if (parent.x.units == 0 || *eng_.prefill_unlimited_reason() != 0) return reject("no boundary");
            if (eng_.prefill_progress(true).open || inflight() >= slots_ || eng_.nested_rows() == 0) return reject("bank");
            if (!parent.nest_quota.eligible() || parent.nest_quota.wall_ms >= 2 * std::min(1300.0, gap)) return reject("quota");
            return reject("fit");
        }
        return false;
    }
    void unpark() {
        const auto slot = parked_slot_;
        if (slot >= slots_ || !plans_[slot]) throw std::runtime_error("nested parent reservation lost");
        Control c;
        c.command = static_cast<std::uint32_t>(Command::resume_parked);
        c.task_id = plans_[slot]->request_id;
        const auto start = Time::now();
        (void)exchange(eng_, c, lock_);
        eng_.prefill_resume_parked(c.task_id);
        if (timeline_on_) timeline("unpark", start, "nested", slot, eng_.prefill_layer(), eng_.prefill_layer(),
            timeline_task(eng_.prefill_progress()));
        const double wall = elapsed(park_start_);
        plans_[slot]->nest_quota.wall_ms += wall;
        plans_[slot]->x.park_wall_ms += wall;
        prefill_slot_ = slot;
        parked_slot_ = slots_;
        layer_.reset_pending();
        // The child's first emission starts a real deadline; decode only if the next parent unit cannot fit.
        deadline_serviced_ = unit_layers() > 0;
        const double switch_ms = ms::nest_switch_ms(elapsed(nest_start_), nest_service_ms_);
        plans_[slot]->x.nest_switch_ms += switch_ms;
        nest_switch_upper_ms_ = std::max(nest_switch_upper_ms_, switch_ms);
    }

    bool admit(bool nested = false) {
        nested_needs_decode_ = false;
        const auto a0 = Time::now();
        std::uint32_t free_slot = slots_;
        for (std::uint32_t s = 0; s < slots_; ++s)
            if (!plans_[s]) {
                free_slot = s;
                break;
            }
        if (free_slot >= slots_) return false;
        if (session_ && !nested && inflight() == 0 && session_->tasks.pending.load(std::memory_order_relaxed)) {
            if (auto task = session_->tasks.take()) {
                try { task->result.set_value(dispatch_session(task->body)); }
                catch (...) { task->result.set_value(sv::session_error("unavailable", "session execution stopped")); throw; }
                return true;
            }
        }
        // Reserve one selected candidate without opening device state; it remains ahead of later arrivals.
        if (!runtime_.reservation()) {
            pending_short_first_ = false;
            (void)runtime_.reserve(pol_.sched == Sched::interleave && pol_.short_first ?
                sv::QueueSelection::short_first : sv::QueueSelection::fifo,
                [&](Clock::time_point submitted) {
                    pending_short_first_ = ms::reorder_prompts(pol_.sched, pol_.short_first, protected_decoder(submitted));
                    return pending_short_first_;
                }, nested ? std::function<bool(const sv::GenerationJob&, Clock::time_point)>(
                    [&](const sv::GenerationJob& j, Clock::time_point submitted) { return nested_candidate(j, submitted); }) :
                    std::function<bool(const sv::GenerationJob&, Clock::time_point)>{},
                nested && timeline_on_ ? std::function<void()>([&] {
                    timeline("nest-reject", Time::now(), "overtake");
                }) : std::function<void()>{});
        }
        const auto* pending = runtime_.reservation();
        if (!pending) return false;
        // Nested take is an atomic eligibility-aware reservation. Consume it in this admission;
        // never hold a rejected/oversized nested candidate ahead of later eligible queue entries.
        if (pending->ticket->cancelled()) {
            runtime_.refuse();
            return true;
        }
        if (pending->job.sampling.temperature != 0.0 &&
            (!supports_sampling() || !pending->job.session.empty() || !pending->job.session_id.empty())) {
            sv::GenerationStats stats;
            stats.error_status = 400;
            stats.error_code = "invalid_request";
            runtime_.refuse(std::move(stats), supports_sampling() ? "temperature: sessions require greedy selection" :
                            "temperature: sampling is unavailable");
            return true;
        }
        if (session_ && !pending->job.session.empty()) {
            if (nested || inflight() != 0) return false;
            auto lease = runtime_.activate();
            auto* t = &lease.taken;
            auto command = sv::Json::object(); command.set("op", sv::Json("generate")); command.set("id", sv::Json(t->job.session));
            auto tokens = sv::Json::array(), stops = sv::Json::array();
            for (auto id : t->job.prompt) tokens.push(sv::Json(std::uint64_t(id)));
            for (auto id : t->job.stop_tokens) stops.push(sv::Json(std::uint64_t(id)));
            command.set("tokens", std::move(tokens)); command.set("stops", std::move(stops));
            command.set("count", sv::Json(std::uint64_t(t->job.max_tokens)));
            command.set("defer_park", sv::Json(true));  // answered first, parked below before anything else runs
            const auto begin = Time::now();
            auto& stats = lease.stats;
            ms::SessionService::Publish publish = [&](std::span<const std::uint32_t> ids) {
                if (stats.generated_tokens == 0 && t->job.observation_complete()) stats.first_token_ms = elapsed(t->submitted);
                return runtime_.publish(lease.state, ids, !t->ticket->cancelled() && !runtime_.stopping());
            };
            publish.state = [&](auto history, auto pending_token) { adapter_.observe_named(lease.state,history,pending_token); };
            auto reply = dispatch_session(command.dump(), publish);
            stats.decode_ms = elapsed(begin);
            if (const auto* error = reply.find("error")) runtime_.complete(lease.state, error->find("code")->as_string() + ": " + error->find("message")->as_string());
            else {
                std::vector<std::uint32_t> ids;
                for (const auto& id : reply.find("token_ids")->as_array()) ids.push_back(static_cast<std::uint32_t>(id.as_int()));
                stats.generated_tokens = ids.size(); stats.cached_tokens = reply.find("hit")->as_bool() ? stats.prompt_tokens : 0;
                const auto* finish = reply.find("finish");
                stats.finish = t->ticket->cancelled() || runtime_.stopping() ? "cancelled" : finish ? finish->as_string() :
                               ids.size() < t->job.max_tokens ? "stop" : "length";
                const auto session_id = t->job.session;
                runtime_.complete(lease.state);
                // The reply is out; park the conversation (capture + receipts on both ranks) before the next admission
                // can reuse the slot. A failed park only loses the stored state: the next turn is a miss.
                auto park = sv::Json::object(); park.set("op", sv::Json("park_active")); park.set("id", sv::Json(session_id));
                const auto parked = dispatch_session(park.dump());
                if (const auto* park_error = parked.find("error"))
                    std::fprintf(stderr, "session park after reply failed: %s\n", park_error->dump().c_str());
            }
            return true;
        }
        const auto& candidate = pending->job.prompt;
        const auto n = decoding_count();
        const bool nesting = !nested && pending->reordered && pol_.nest && pol_.sched == Sched::interleave &&
            candidate.size() > 512 && inflight() + 1 < slots_ && *eng_.prefill_unlimited_reason() == 0 &&
            runtime_.has_waiting([&](const sv::GenerationJob& j, Clock::time_point submitted) {
                return waiting_child(j, submitted, pending->submitted, a0) &&
                    ms::nest_fits(j.prompt.size(), eng_.nested_rows(), true, true, true, true, false, true,
                        ms::NestQuota{}, predicted_prompt_ms(j.prompt.size()), live_gap_ms(pol_.gap_ms),
                        longest_wait_ms(), cycle_ms(std::min(n + 1, kStepRows)), nest_switch_upper_ms_, n > 0);
            });
        const bool off = ms::off_admission(pol_.sched, protected_decoder(pending->submitted), nested || nesting);
        if (!nested && !off && n > 0) {
            const double gap = live_gap_ms(pol_.gap_ms), next = cycle_ms(std::min(n + 1, kStepRows));
            const double predicted = predicted_prompt_ms(candidate.size());
            const bool whole = ms::runs_whole(true, predicted, pol_.service_ms, true, gap, next,
                                              longest_wait_ms(), ms::control_margin_ms);
            if (!whole && !deadline_serviced_) {
                step_reason_ = "defer";
                return false;
            }
        }
        const auto& candidate_prompt = pending->job.prompt;
        if (candidate_prompt.empty() || candidate_prompt.size() + 1 >= capacity_) {
            runtime_.refuse({}, "prompt of " + std::to_string(candidate_prompt.size()) + " tokens does not fit the context (" +
                                      std::to_string(capacity_) + ")");
            return true;
        }
        std::optional<strix::TokenSampler> sampler;
        if constexpr (has_sampling_backend) {
            try { sampler = sv::make_pair_sampler(pending->job, sh_.sampler_options); }
            catch (const std::invalid_argument& error) {
                sv::GenerationStats stats;
                stats.error_status = 400;
                stats.error_code = "invalid_request";
                runtime_.refuse(std::move(stats), error.what());
                return true;
            }
        }
        auto lease = runtime_.activate(!nested ? (conversation_ ? 1 : reuse_rows_) : 0);
        auto* t = &lease.taken;
        auto& prompt = t->job.prompt;
        free_slot = lease.state.slot; // shared cache selects the longest FREE resident slot
        Running r(lease);
        r.sampler = std::move(sampler);
        if (r.sampler) r.stats.sampling = "sampling-v1";
        r.policy = pol_;
        r.dspark_prior = pol_.dspark_prior;
        if (!nested && off) r.policy.sched = Sched::off;  // effective operation policy, including cancellation/DSpark residency
        r.request_id = ++request_id_;
        r.x.task_id = r.request_id;
        r.slot = free_slot;
        r.prefilling = true;
        r.stats.prompt_tokens = prompt.size();
        r.x.prompt_fnv = strix::session::state_image::fnv64(std::as_bytes(std::span(prompt)));
        r.x.ids_fnv = 14695981039346656037ULL;
        // Capture the target taps before asking the selector to price the model arm.
        const bool wants = run_.dd && pol_.dspark_mode != ds::Mode::off &&
                           (pol_.dspark_mode == ds::Mode::on || pol_.dspark_prior != ds::Prior::unqualified_v1) &&
                           inflight() + 1 <= pol_.inflight && !nested &&
                           (lease.stats.cached_tokens == 0 || pol_.dspark_mode == ds::Mode::on) &&
                           prompt.size() <= (pol_.context_rows != 0 ? pol_.context_rows : max_rows_) &&
                           prompt.size() + ds::block + 1 < capacity_ &&
                           t->job.max_tokens > 2;
        if (wants && !taps_ && !eng_.prefill_open() && parked_slot_ >= slots_) {
            Control c; c.command = static_cast<std::uint32_t>(Command::taps); c.pflags = 1;
            (void)exchange(eng_, c, lock_); eng_.set_taps(true); taps_ = true;
        }
        r.context = wants && taps_;
        r.x.dspark_mode = ds::mode_name(pol_.dspark_mode);
        r.x.dspark_reason = r.context ? "auto:selector" : !run_.dd ? "plain:assets_missing" : "plain:ineligible";
        r.reused = lease.stats.cached_tokens;
        if (reuse_rows_) {  // reported only when resident reuse is on, so the default response is unchanged
            r.x.resident_reported = true;
            r.x.reply_extended = lease.resident_reply;
        }
        if (r.context && r.reused) { runtime_.abandon_resident(lease.state); r.reused = 0; }
        r.x.context = r.context;
        r.x.prefill_computed = prompt.size() - r.reused;
        r.x.sched = pol_.sched == Sched::off ? "off" : "interleave";
        r.x.service_ms = pol_.service_ms;
        r.x.short_first = pending_short_first_;
        r.x.fallback_reason = eng_.prefill_unlimited_reason();
        if (off) r.x.fallback_reason = pol_.sched == Sched::off ? "sched_off" : "no_protected_decoder";
        const bool admission_whole = timeline_on_ && (r.policy.sched == Sched::off || ms::runs_whole(true, predicted_prompt_ms(prompt.size()),
            pol_.service_ms, n > 0, live_gap_ms(pol_.gap_ms), cycle_ms(std::min(n + 1, kStepRows)), longest_wait_ms(), ms::control_margin_ms));
        const auto parent_id = nested ? plans_[prefill_slot_]->request_id : 0;
        if (nested) {
            auto& parent = *plans_[prefill_slot_];
            parent.nest_quota.admitted();
            ++parent.x.nest_count;
            parked_slot_ = prefill_slot_;
            nest_start_ = a0;
            nest_service_ms_ = 0;
            park_start_ = Time::now();
            Control park;
            park.command = static_cast<std::uint32_t>(Command::park);
            park.task_id = parent_id;
            (void)exchange(eng_, park, lock_);
            const auto progress = eng_.prefill_progress();
            eng_.prefill_park(parent_id);
            if (timeline_on_) timeline("park", park_start_, "nested", parent.slot, progress.layer, progress.layer,
                timeline_task(progress, r.request_id));
            r.x.nested = true;
            r.x.parent_request = parent_id;
        }
        Control c;
        c.task_id = r.request_id;
        c.parent_task_id = parent_id;
        c.bank = nested ? 1U : 0U;
        c.slot_generation = lease.state.generation;
        c.command = static_cast<std::uint32_t>(nested ? Command::nest : Command::prefill);
        c.pslot = free_slot;
        const auto suffix = std::span<const std::uint32_t>(prompt).subspan(static_cast<std::size_t>(r.reused));
        c.pstart = static_cast<std::uint32_t>(r.reused);
        c.plen = static_cast<std::uint32_t>(suffix.size());
        c.pflags = r.context ? 1U : 0U;
        (void)exchange(eng_, c, lock_);
        if (!r.reused) run_.send_prompt(prompt);
        else { std::vector<std::uint32_t> wire(suffix.begin(),suffix.end()); run_.send_prompt(wire); }
        const auto begin0 = timeline_on_ ? Time::now() : Clock::time_point{};
        adapter_.begin(lease.state, suffix, r.context, c.task_id, parent_id, r.reused);
        layer_.reset_pending();
        r.prefill_start = Time::now();
        plans_[free_slot].emplace(std::move(r));
        prefill_slot_ = free_slot;
        add([](Counters& k) { ++k.prefills; });
        if (timeline_on_) timeline(nested ? "nest" : "admit", a0, admission_whole ? "whole" : "deadline", prefill_slot_, 0, 0, timeline_prefill(prefill_slot_, true) + "," + timeline_task(eng_.prefill_progress()), begin0);
        return true;
    }

    // predicted rest of the open prefill (ms): the open unit's remaining layers, then 60 layers of each later unit (groups
    // of up to two max_rows chunks, the engine's default pf_group)
    double predicted_rest_ms() const {
        const std::uint64_t unit = eng_.prefill_unit_rows();
        double ms = layer_.fixed_ms + static_cast<double>(60 - eng_.prefill_layer()) * layer_.upper_layer_ms(unit);
        for (std::uint64_t left = eng_.prefill_rows_left() - unit; left > 0;) {
            const std::uint64_t u = std::min<std::uint64_t>(left, 2 * max_rows_);
            ms += layer_.fixed_ms + 60.0 * layer_.upper_layer_ms(u);
            left -= u;
        }
        return ms;
    }
    // decode cycle cost (ms) with n decoding requests: the measured complete cycle, else the step-cost estimate; 0 for none
    double cycle_ms(std::uint32_t n) const {
        if (n == 0) return 0;
        double upper = costs_.at(0, n);
        for (unsigned r = 1; r <= kStepRows; ++r)
            upper = std::max(upper, cycle_cost_[r] * (1.0 + 0.12 * (n - 1)) / (1.0 + 0.12 * (r - 1)));
        return 1e3 * upper;
    }
    // longest time a decoding request has waited since its last token (ms)
    double longest_wait_ms() const {
        double w = 0;
        for (const auto& r : plans_)
            if (r && !r->prefilling) w = std::max(w, elapsed(r->last_emit));
        return w;
    }
    double live_gap_ms(double candidate) const {
        for (const auto& r : plans_)
            if (r) candidate = std::min(candidate, r->policy.gap_ms);
        return candidate;
    }
    double predicted_prompt_ms(std::uint64_t rows) const {
        double predicted = 0;
        while (rows > 0) {
            const auto u = std::min<std::uint64_t>(rows, 2 * max_rows_);
            predicted += layer_.fixed_ms + 60 * layer_.upper_layer_ms(u);
            rows -= u;
        }
        return predicted;
    }
    unsigned unit_layers() const {
        const auto& policy = plans_[prefill_slot_]->policy;
        if (plans_[prefill_slot_]->policy.sched == Sched::off) return ~0U;
        // Preserve the observed-gap goal rather than spending all of the default 1500 ms.
        return ms::unit_layers(policy.service_ms, decoding_count() > 0, std::min(live_gap_ms(policy.gap_ms), 1300.0),
            cycle_ms(decoding_count()), layer_.fixed_ms,
            layer_.upper_layer_ms(std::max<std::uint64_t>(1, eng_.prefill_unit_rows())), longest_wait_ms(), ms::control_margin_ms);
    }

    void select_sampled(std::uint32_t mask, std::span<const sv::PairSamplingRow> choices,
                        std::span<std::uint32_t> tokens) {
        if constexpr (has_sampling_backend)
            run_.sample_outputs(tokens.size(), mask, choices, tokens);
        else
            throw std::logic_error("control channel: sampling unavailable");
    }

    void prefill_unit(unsigned layers) {
        deadline_serviced_ = false;
        const auto u0 = timeline_on_ ? Time::now() : Clock::time_point{};
        if (*eng_.prefill_unlimited_reason() != 0) layers = ~0U;
        Control c;
        c.command = static_cast<std::uint32_t>(Command::unit);
        c.layers = layers;
        c.bank = eng_.prefill_progress().bank;
        auto& r = plans_[prefill_slot_];
        c.task_id = r->request_id;
        c.pflags = r->sampler ? ms::kSampleOutput : 0U;
        (void)exchange(eng_, c, lock_);
        const std::uint64_t unit_rows = eng_.prefill_unit_rows(), left0 = eng_.prefill_rows_left();
        const unsigned layer0 = eng_.prefill_layer();
        const auto summary = timeline_on_ ? timeline_prefill(prefill_slot_, layers == ~0U) : std::string{};
        const auto t0 = Time::now();
        std::uint32_t next = 0;
        const bool done = adapter_.unit(r->state, layers, &next);
        auto picked = next;
        if (done && r->sampler) {
            const sv::PairSamplingRow row{&*r->sampler, r->stats.prompt_tokens};
            select_sampled(1U, std::span(&row, 1), std::span(&picked, 1));
        }
        const auto returned = timeline_on_ ? Time::now() : Clock::time_point{};
        const double ms = elapsed(t0);
        if (parked_slot_ < slots_) {
            plans_[parked_slot_]->x.nest_service_ms += ms;
            nest_service_ms_ += ms;
        }
        // layer time of units that stayed inside one chunk / group (or ended the last one)
        if (!done && eng_.prefill_rows_left() == left0 && eng_.prefill_layer() > layer0) layer_.observe(unit_rows, eng_.prefill_layer() - layer0, ms);
        else if (done && left0 == unit_rows) layer_.observe(unit_rows, 60 - layer0, ms);
        else layer_.reset_pending();  // a resume spanning groups has no single-bucket sample
        if (done) layer_.reset_pending();
        ++r->x.units;
        r->x.max_unit_layers = std::max(r->x.max_unit_layers,
            layers == ~0U || *eng_.prefill_unlimited_reason() != 0 ? ~0U : layers);
        // the decoding requests stalled for this unit
        double stalled = 0;
        for (auto& o : plans_)
            if (o && !o->prefilling) {
                o->x.stall_ms += ms;
                stalled += ms / 1e3;
            }
        add([&](Counters& k) {
            k.prefill_s += ms / 1e3;
            k.stall_s += stalled;
            ++k.units;
            k.max_unit_layers = std::max(k.max_unit_layers, r->x.max_unit_layers);
        });
        if (!r->x.nested) r->nest_quota.progressed = true;
        if (!done) {
            if (timeline_on_) timeline("unit", u0, layers == ~0U ? "whole" : "deadline", prefill_slot_, layer0, eng_.prefill_rows_left() != left0 ? 60 : eng_.prefill_layer(), summary, t0, returned);
            return;
        }
        if (r->x.nested) {
            Control check;
            check.command = static_cast<std::uint32_t>(Command::check);
            check.task_id = r->request_id;
            check.plen = next;
            const auto checked = timeline_on_ ? Time::now() : Clock::time_point{};
            const auto reply = exchange(eng_, check, lock_);
            if (timeline_on_) timeline("check", checked, "nested", prefill_slot_, 60, 60, timeline_task(eng_.prefill_progress()));
            if (reply.plen != next) {
                eng_.abort("nested completion token mismatch");
                throw std::runtime_error("nested completion token mismatch");
            }
        }
        r->prefilling = false;
        r->stats.prefill_ms = elapsed(r->prefill_start);
        r->x.prefill_wall_ms = r->stats.prefill_ms;
        r->pos = r->stats.prompt_tokens;
        r->last = picked;
        start_speculation(*r, pol_.lookup);
        r->decode_start = Time::now();
        if (!r->job.ticket->cancelled()) (void)emit(r, std::span(&picked, 1));
        else finish(r, "cancelled");
        if (parked_slot_ < slots_) unpark();
        if (timeline_on_) timeline("unit", u0, layers == ~0U ? "whole" : "deadline", prefill_slot_, layer0, 60, summary, t0, returned);
    }

    // One decode cycle over every decoding request: a plain batch step, or DSpark drafts + verify windows within 8 rows.
    void cycle() {
        const auto op0 = Time::now();
        std::vector<std::uint32_t> order;
        // Lookup can select an unconsumed pending ID from the last physical row.
        // Keep the incumbent serial/model boundary when lookup is disabled.
        for (std::uint32_t s = 0; s < slots_; ++s)
            if (plans_[s] && !plans_[s]->prefilling) {
                const auto action = ms::decode_action(plans_[s]->policy.sched == Sched::interleave && plans_[s]->job.ticket->cancelled(),
                                                       plans_[s]->pos + (pol_.lookup ? 0U : 1U) >= capacity_);
                if (action != ms::DecodeAction::step) {
                    finish(plans_[s], action == ms::DecodeAction::cancel ? "cancelled" : "context");
                    continue;
                }
                order.push_back(s);
            }
        if (order.empty()) return;
        const auto n = static_cast<std::uint32_t>(order.size());
        std::uint32_t append = 0;
        for (auto s : order)
            if (plans_[s]->context) append |= 1U << s;
        Control c;
        c.command = static_cast<std::uint32_t>(Command::step);
        c.append = append;
        std::array<sv::PairSamplingRow, kStepRows> choices{};
        std::vector<std::pair<std::uint32_t, std::uint32_t>> span_of;
        std::uint32_t draft_calls = 0;
        const auto c0 = Time::now();
        for (std::size_t i = 0; i < order.size(); ++i) {
            const auto s = order[i];
            auto& r = plans_[s];
            const auto first = c.rows;
            const auto lanes_left = n - static_cast<std::uint32_t>(i);
            const auto rows = std::min<std::uint64_t>((kStepRows - first) / lanes_left, capacity_ - r->pos - (pol_.lookup ? 0U : 1U));
            const auto remaining = static_cast<std::uint32_t>(r->job.job.max_tokens - r->stats.generated_tokens);
            r->drafted = false;
            if (r->chain) r->chain->position(r->last, r->pos);
            const bool ready = r->context && r->pos + ds::block + 1 < capacity_ && draft_calls < pol_.draft_slots;
            const auto tokens = r->speculator->prepare({remaining, static_cast<std::uint32_t>(rows), r->pos, 0, {}, n}, ready);
            for (auto id : tokens) {
                const auto pos = r->pos + c.rows - first;
                if (r->sampler) {
                    c.pflags |= 1U << c.rows;
                    choices[c.rows] = {&*r->sampler, pos + 1U};
                }
                c.row[c.rows++] = mm::Row{s, id, pos};
            }
            if (r->drafted) ++draft_calls;
            span_of.emplace_back(first, c.rows - first);
        }
        const auto t_draft = secs(c0, Time::now());
        const auto sample_mask = c.pflags;
        if (sample_mask) c.pflags |= ms::kSampleOutput;
        const auto summary = timeline_on_ ? timeline_step(c) : std::string{};
        const auto t0 = Time::now();
        (void)exchange(eng_, c, lock_);
        const auto control_end = timeline_on_ ? Time::now() : Clock::time_point{};
        std::array<strix::session::KvHandle,kStepRows> bindings{};
        for (std::uint32_t i=0;i<c.rows;++i) bindings[i]=plans_[c.row[i].slot]->state;
        ms::SampledStepTaps taps(c, sample_mask);
        auto next = adapter_.step(std::span(c.row, c.rows), append & ~taps.deferred, std::span(bindings).first(c.rows));
        if (sample_mask) select_sampled(sample_mask, choices, next);
        auto t_done = Time::now();
        double t_step = secs(t0, t_done);
        const bool windows = c.rows > n;
        std::array<std::vector<std::uint32_t>, kStepRows> pending_emits;
        std::uint32_t accepted_total = 0, drafted_total = 0, windows_n = 0, rejected_n = 0;
        std::uint32_t lk_windows = 0, lk_drafted = 0, lk_accepted = 0;
        std::uint32_t k_min = ~0U, k_max = 0;
        for (std::size_t i = 0; i < order.size(); ++i) {
            const auto s = order[i];
            auto& r = plans_[s];
            const auto [first, rows] = span_of[i];
            ++r->x.cycles;
            auto& emitted = pending_emits[i];
            const auto v = r->speculator->finish(std::span(next).subspan(first, rows), r->job.job.stop_tokens,
                                                  t_step * 1000.0, emitted);
            if (v.source == strix::spec::Source::lookup) {
                ++lk_windows;
                lk_drafted += v.proposed;
                lk_accepted += v.accepted;
            } else if (v.source == strix::spec::Source::model) {
                drafted_total += v.proposed;
                accepted_total += v.accepted;
                ++windows_n;
                k_min = std::min(k_min, v.proposed);
                k_max = std::max(k_max, v.proposed);
                rejected_n += v.accepted < v.proposed ? 1U : 0U;
            }
            r->x.drafted += v.proposed;
            r->x.accepted += v.accepted;
            r->pos += v.emitted;
            r->last = emitted.back();
            if (taps.deferred) taps.keep[i] = v.emitted;
            else (void)emit(r, emitted);
        }
        if (taps.deferred) {
            // Emission can retire a slot. Finish both ranks' appends first.
            const auto commit_start = Time::now();
            taps.commit(eng_, run_, c, true);
            t_done = Time::now();
            t_step += secs(commit_start, t_done);
            for (std::size_t i = 0; i < order.size(); ++i) (void)emit(plans_[order[i]], pending_emits[i]);
        }
        costs_.observe(windows ? (n == 1 ? 1U : 2U) : 0U, c.rows, t_step);
        add([&](Counters& k2) {
            k2.step_s += t_step;
            k2.draft_s += t_draft;
            ++k2.steps;
            k2.step_rows += c.rows;
            ++k2.rows_hist[c.rows];
            if (windows_n >= 2) ++k2.multi_windows;
            if (windows_n >= 2 && k_min != k_max) ++k2.unequal_windows;
            k2.rejections += rejected_n;
            k2.lookup_windows += lk_windows;
            k2.lookup_drafted += lk_drafted;
            k2.lookup_accepted += lk_accepted;
            if (draft_calls) {
                ++k2.draft_cycles;
                k2.drafts += draft_calls;
                k2.drafted += drafted_total;
                k2.accepted += accepted_total;
            } else {
                ++k2.plain_cycles;
            }
        });
        deadline_serviced_ = true;
        cycle_cost_[n] = std::max(cycle_cost_[n], secs(op0, Time::now()));
        if (timeline_on_) timeline("step", op0, step_reason_, 0, 0, 60, summary, control_end, t_done);
        step_reason_ = "deadline";
    }

    // Only the enabled branch reads clocks or builds/queues records. No device synchronization.
    std::string timeline_task(const mm::PfProgress& p, std::uint64_t child = 0) const {
        return "\"task\":" + std::to_string(p.id) + ",\"parent_task\":" + std::to_string(p.parent) +
            ",\"child_task\":" + std::to_string(child) + ",\"bank\":" + std::to_string(p.bank) +
            ",\"slot_generation\":" + std::to_string(p.generation) + ",\"rows\":" + std::to_string(p.rows) +
            ",\"checkpoint\":" + std::to_string(p.layer) + ",\"predicted_ms\":" + std::to_string(predicted_prompt_ms(p.rows));
    }
    std::string timeline_prefill(std::uint32_t slot, bool whole = false) const {
        const auto& r = *plans_[slot];
        auto left = whole ? eng_.prefill_rows_left() : eng_.prefill_unit_rows();
        std::string out = "\"rows\":" + std::to_string(left) + ",\"members\":[";
        for (bool first = true; left > 0; first = false) {
            const auto rows = std::min(left, max_rows_);
            if (!first) out += ",";
            out += std::to_string(rows);
            left -= rows;
        }
        out += "],\"slots\":[{\"slot\":" + std::to_string(slot) + ",\"request\":" + std::to_string(r.request_id) +
               ",\"pos\":" + std::to_string(r.stats.prompt_tokens - eng_.prefill_rows_left()) + ",\"token_index\":0}]";
        return out;
    }
    std::string timeline_step(const Control& c) const {
        std::string out = "\"rows\":" + std::to_string(c.rows) + ",\"slots\":[";
        for (unsigned i = 0; i < c.rows; ++i) {
            const auto& r = *plans_[c.row[i].slot];
            if (i > 0) out += ",";
            out += "{\"slot\":" + std::to_string(c.row[i].slot) + ",\"request\":" + std::to_string(r.request_id) +
                   ",\"pos\":" + std::to_string(c.row[i].pos) + ",\"token_index\":" + std::to_string(r.stats.generated_tokens + c.row[i].pos - r.pos) + "}";
        }
        return out + "]";
    }
    void timeline(const char* kind, Clock::time_point start, const char* reason, std::uint32_t slot = 0,
                  unsigned layer0 = 0, unsigned layer1 = 0, const std::string& summary = {},
                  Clock::time_point control_end = {}, Clock::time_point run_end = {}) {
        if (!timeline_on_) return;
        const auto end = Time::now();
        const auto op = timeline_op_++;
        if (timeline_records_.size() == 65536) { ++timeline_dropped_; return; }
        const auto us = [&](Clock::time_point t) { return std::chrono::duration_cast<std::chrono::microseconds>(t - timeline_origin_).count(); };
        if (control_end == Clock::time_point{}) control_end = end;
        if (run_end == Clock::time_point{}) run_end = end;
        const bool prefill = std::strcmp(kind, "admit") == 0 || std::strcmp(kind, "unit") == 0;
        std::string row = summary.empty() ? prefill ? timeline_prefill(slot) : "\"rows\":0,\"slots\":[]" : summary;
        timeline_records_.push_back("{\"event\":\"mmserve-timeline\",\"op\":" + std::to_string(op) + ",\"epoch\":" + std::to_string(pol_.epoch) +
            ",\"kind\":\"" + kind + "\",\"t_start_us\":" + std::to_string(us(start)) + ",\"t_end_us\":" + std::to_string(us(end)) +
            ",\"control_end_us\":" + std::to_string(us(control_end)) + ",\"run_end_us\":" + std::to_string(us(run_end)) +
            ",\"round\":" + std::to_string(lock_.round() - 1) + ",\"layer0\":" + std::to_string(layer0) + ",\"layer1\":" + std::to_string(layer1) + ",\"reason\":\"" + reason + "\",\"age_ms\":" +
            std::to_string(longest_wait_ms()) + ",\"slack_ms\":" + std::to_string(ms::remaining_ms(live_gap_ms(pol_.gap_ms), cycle_ms(decoding_count()), longest_wait_ms())) + "," + row + "}");
    }
    void flush_timeline() {
        if (!timeline_on_) return;
        for (const auto& record : timeline_records_) std::fprintf(stderr, "%s\n", record.c_str());
        timeline_records_.clear();
        if (timeline_dropped_ > 0) {
            std::fprintf(stderr, "{\"event\":\"mmserve-timeline-drops\",\"count\":%llu}\n", static_cast<unsigned long long>(timeline_dropped_));
            timeline_dropped_ = 0;
        }
    }

    sv::Json dispatch_session(const std::string& body, const ms::SessionService::Publish& publish = {}) {
        runtime_.invalidate_residents();
        if constexpr (requires { run_.invalidate_residents(); }) run_.invalidate_residents();
        Control c; c.command = static_cast<std::uint32_t>(Command::session); c.plen = static_cast<std::uint32_t>(body.size());
        (void)exchange(eng_, c, lock_);
        const auto wire = ms::session_wire(eng_, body, body.size());
        const auto available = eng_.peer(session_ && session_->execute ? 1U : 0U);
        auto reply = available ? session_->execute(wire, publish) : sv::session_error("session_budget", "peer session precondition failed", 507);
        eng_.set_taps(taps_);
        return reply;
    }

    Engine& eng_;
    Runner& run_;
    Shared& sh_;
    const std::uint32_t slots_;
    const std::uint64_t capacity_;
    const std::uint64_t max_rows_;
    std::vector<std::optional<Running>> plans_;
    bool pending_short_first_ = false;
    bool deadline_serviced_ = false;
    const char* step_reason_ = "deadline";
    bool timeline_on_ = false;
    Clock::time_point timeline_origin_;
    std::uint64_t timeline_op_ = 0, timeline_dropped_ = 0, request_id_ = 0;
    std::vector<std::string> timeline_records_;
    strix::pair::Lockstep lock_{0};
    std::uint32_t prefill_slot_ = 0;
    std::uint32_t parked_slot_ = slots_;
    Clock::time_point park_start_;
    Clock::time_point nest_start_;
    double nest_switch_upper_ms_ = 20, nest_service_ms_ = 0;
    bool nested_needs_decode_ = false;
    Policy pol_;
    Costs costs_;
    std::uint32_t lookup_tokens_ = static_cast<std::uint32_t>(ms::draft_data::lookup_tokens);
    void start_speculation(Running& r, bool copy) {
        r.speculator.reset();
        r.chain.reset();
        if (r.context) {
            r.chain = std::make_unique<ms::BlockChain>(
                ms::BlockChain::ScoredProposal([this, &r](std::uint32_t anchor, std::uint64_t pos, std::uint32_t k,
                                                          std::vector<std::uint32_t>& out,
                                                          std::vector<float>& confidence) {
                    Control c;
                    c.command = static_cast<std::uint32_t>(Command::draft);
                    c.dslots = 1;
                    c.dslot[0] = r.slot;
                    c.danchor[0] = anchor;
                    c.dpos[0] = pos;
                    (void)exchange(eng_, c, lock_);
                    const auto d = adapter_.draft(r.state, anchor, pos);
                    out.assign(d.tokens.begin(), d.tokens.begin() + k);
                    if (d.has_confidence) confidence.assign(d.confidence.begin(), d.confidence.begin() + k);
                    else confidence.clear();
                    r.drafted = true;
                }));
        }
        auto config = ms::spec_lane_config(kStepRows, copy, lookup_tokens_);
        config.prefer_model = pol_.dspark_mode == ds::Mode::on;
        config.clock_ms = [] { return std::chrono::duration<double, std::milli>(Time::now().time_since_epoch()).count(); };
        config.verify_ms = costs_.verify_curve_ms(slots_ > 1U ? 2U : 1U, kStepRows);
        r.speculator = std::make_unique<ms::SpecLane>(config, r.chain.get());
        r.speculator->start(store_.tokens(r.state), r.last);
    }
    std::array<double, kStepRows + 1> cycle_cost_{};
    ms::LayerModel layer_;
    std::atomic<bool>& stop_;
    ms::SessionService* session_ = nullptr;
    bool taps_ = false;  // the engine's taps (set to the startup policy before READY, then sync_taps)
    Clock::time_point last_round_ = Time::now();
    ms::SessionBackend<Runner> backend_;
    ms::SessionEngine adapter_;
    strix::session::KvStore store_;
    sv::SessionRuntime runtime_;
    std::uint64_t reuse_rows_ = 0;
    bool conversation_ = false;
};

} // namespace strix::minimax::serve::lead
