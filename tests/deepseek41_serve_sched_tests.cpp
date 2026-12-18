#include "strix/deepseek41_prefix_cache.hpp"
#include "strix/deepseek41_serve_sched.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include "strix/serve/engine.hpp"
#include "strix/serve/prefill_admission.hpp"
#include <string>
#include <vector>

// The serve's decode-priority scheduling rules (deepseek41_serve_sched.hpp): deferred admission decisions and the unit
// plan of an interleaved prefill (unit ends on multiples of 8, never a unit or a remainder shorter than min_rows, every
// default piece end kept, the prompt covered exactly).
namespace {

namespace ds = strix::deepseek41;
namespace sc = strix::deepseek41::sched;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// due-first (serve::DecodeDeadline): an overdue decoder takes the next decode step before more prompt work. The
// deadline is the caller's persistent gap clock; it never fires with nothing decoding, a clock step back or when off.
void due_first_policy() {
    strix::serve::DecodeDeadline d;
    expect(!d.enabled() && !d.due(8, 1e9), "default off: never due");
    d.due_ms = 100.0;
    expect(d.enabled() && !d.due(4, 99.9) && d.due(4, 100.0) && d.due(1, 5000.0), "due from the deadline on");
    expect(!d.due(0, 1e9), "nothing decodes: nothing is due");
    expect(!d.due(4, -1.0), "a clock step back is never due");
    // default options: due-first off, and it does not touch the prefill path, units or budgets
    std::map<std::string, std::string> env;
    const auto o = sc::options_from(true, [&](const char* k) { return env[k]; });
    expect(!o.due_first.enabled(), "options default: due-first off");
    auto on = o;
    on.due_first.due_ms = 100.0;
    const auto two = [](double) { return 2U; };
    expect(on.min_rows == o.min_rows && on.target_ms() == o.target_ms() && sc::row_budget(on, false) == sc::row_budget(o, false) &&
           sc::tick_budget(on, true, false, two) == sc::tick_budget(o, true, false, two), "same prefill path and units either way");
    // composed with admit-first: a due decoder overrides a hold that the selector would still grant (gap < its bound)
    strix::serve::AdmitFirst a;
    a.select = strix::serve::AdmitFirst::Select::always;
    const bool hold = a.prompt_before_decode(8, 3, 4, 150.0);
    expect(hold && !(!on.due_first.due(4, 150.0) && hold), "due-first releases an admit-first hold");
}

void service_options() {
    std::map<std::string, std::string> env;
    const auto options = [&] { return sc::options_from(true, [&](const char* k) { return env[k]; }); };
    auto o = options();
    expect(sc::row_budget(o, true) == UINT32_MAX, "fine service keeps ordinary piece endpoints");
    expect(sc::unit_budget(o, [](double ms) { return ms == 250.0 ? 2U : 0U; }) == 2U, "lead predicts default service units");
    expect(sc::unit_budget(o, [](double) { return 0U; }) == 1U, "cold service makes progress");
    expect(o.resumable() && o.target_ms() == 250.0 && o.short_first, "default fine service, including idle");
    const auto two = [](double) { return 2U; };
    expect(sc::whole_idle_tick(o, 30975U), "idle task permits one D1 suffix");
    expect(o.idle_whole && sc::tick_budget(o, false, false, two) == 0U, "idle tick: the rest of the piece at once");
    expect(sc::tick_budget(o, true, false, two) == 2U, "decoders: service units");
    expect(sc::tick_budget(o, false, true, two) == 2U, "another prompt waits: service units");
    env["STRIX_DS41_SERVE_IDLE_WHOLE"] = "0";
    expect(!sc::whole_idle_tick(options(), 30975U), "bounded idle tick excludes D1 prefixes");
    expect(!options().idle_whole && sc::tick_budget(options(), false, false, two) == 2U, "IDLE_WHOLE=0: service units while idle");
    env["STRIX_DS41_SERVE_IDLE_WHOLE"] = "2";
    {
        bool threw = false;
        try { (void)options(); } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "IDLE_WHOLE is 0 or 1");
    }
    env.erase("STRIX_DS41_SERVE_IDLE_WHOLE");
    env["STRIX_DS41_SERVE_SERVICE_MS"] = "0";
    o = options();
    expect(!o.resumable() && sc::row_budget(o, true) == UINT32_MAX, "zero service restores idle whole pieces");
    expect(sc::row_budget(o, false) == 256U, "zero service retains rows beside decoders");
    env["STRIX_DS41_SERVE_SERVICE_MS"] = "250";
    env["STRIX_DS41_SERVE_SCHED_UNIT_ROWS"] = "128";
    expect(!options().resumable() && sc::row_budget(options(), true) == 128U, "explicit rows override idle shortcut and service");
    env["STRIX_DS41_SERVE_SCHED_UNIT_BUDGET"] = "3";
    expect(options().unit_budget == 3 && options().resumable(), "fixed budget overrides rows");
    expect(sc::unit_budget(options(), [](double) { return 99U; }) == 3U, "fixed units bypass prediction");
    expect(!sc::whole_idle_tick(options(), 30975U), "fixed units exclude D1 prefixes");
    expect(sc::tick_budget(options(), false, false, [](double) { return 99U; }) == 3U, "legacy units keep their budget while idle");
    env["STRIX_DS41_SERVE_SCHED_UNIT_MS"] = "12";
    expect(options().target_ms() == 12.0 && options().unit_budget == 0, "legacy ms overrides fixed budget");
    env["STRIX_DS41_SERVE_SCHED_UNIT_MS"] = "0";
    expect(options().resumable() && options().unit_budget == 3U, "zero legacy ms preserves fixed budget");
    expect(sc::unit_budget(options(), [](double) { return 99U; }) == 3U, "zero legacy ms uses fixed units");
    env["STRIX_DS41_SERVE_SCHED_UNIT_BUDGET"] = "0";
    expect(!options().resumable() && sc::row_budget(options(), true) == 128U, "zero legacy ms and budget use explicit rows");
    for (const auto* v : {"nan", "inf", "-1", "1e999", "250x"}) {
        env["STRIX_DS41_SERVE_SERVICE_MS"] = v;
        bool rejected = false;
        try { (void)options(); } catch (const std::exception&) { rejected = true; }
        expect(rejected, "invalid service target rejected");
    }
}

void admit_first_policy() {
    using A = strix::serve::AdmitFirst;
    A a;
    expect(a.select == A::Select::automatic && a.min_live == 5U && a.max_decode_gap_ms == 1000.0, "regime selector defaults");
    expect(!a.engaged(4) && a.engaged(5) && a.engaged(8), "automatic: engaged from the measured crossover");
    expect(!a.prompt_before_decode(4, 3, 1, 0.0), "few live requests: decode first");
    expect(a.prompt_before_decode(8, 7, 1, 0.0) && a.prompt_before_decode(8, 1, 7, 999.0), "many live requests: waiting prompts first");
    expect(!a.prompt_before_decode(8, 0, 4, 0.0), "nothing waits: decode steps as usual");
    expect(!a.prompt_before_decode(8, 3, 0, 0.0), "nothing decodes: nothing to hold");
    expect(!a.prompt_before_decode(8, 7, 1, 1000.0), "the decode gap is bounded");
    expect(!a.prompt_before_decode(8, 7, 1, -1.0), "a clock step back never holds");
    std::map<std::string, std::string> env;
    const auto options = [&] { return sc::options_from(true, [&](const char* k) { return env[k]; }); };
    expect(options().admit_first.select == A::Select::automatic && std::string(options().admit_first.name()) == "auto", "default on with the selector");
    env["STRIX_SERVE_ADMIT_FIRST"] = "0";
    expect(!options().admit_first.engaged(64) && !options().admit_first.prompt_before_decode(64, 7, 1, 0.0), "forced off at every concurrency");
    env["STRIX_SERVE_ADMIT_FIRST"] = "1";
    expect(options().admit_first.engaged(1) && options().admit_first.prompt_before_decode(2, 1, 1, 0.0), "forced on at every concurrency");
    env["STRIX_SERVE_ADMIT_FIRST"] = "auto";
    env["STRIX_SERVE_ADMIT_FIRST_MIN_LIVE"] = "3";
    env["STRIX_SERVE_ADMIT_FIRST_GAP_MS"] = "250";
    a = options().admit_first;
    expect(a.engaged(3) && !a.engaged(2) && a.max_decode_gap_ms == 250.0, "crossover and gap overrides");
    expect(!a.prompt_before_decode(8, 7, 1, 250.0), "overridden gap bound");
    env["STRIX_SERVE_ADMIT_FIRST_GAP_MS"] = "0";
    expect(!options().admit_first.prompt_before_decode(8, 7, 1, 0.0), "gap 0 is the decode-first order");
    const auto rejected = [&](const char* k, const char* v) {
        auto saved = env; env[k] = v; bool threw = false;
        try { (void)options(); } catch (const std::exception&) { threw = true; }
        env = saved; return threw;
    };
    expect(rejected("STRIX_SERVE_ADMIT_FIRST", "maybe") && rejected("STRIX_SERVE_ADMIT_FIRST_MIN_LIVE", "0") &&
           rejected("STRIX_SERVE_ADMIT_FIRST_GAP_MS", "-1"), "invalid selector values rejected");
    // the selector only orders work: prefill units and budgets do not depend on it
    env.clear();
    const auto base = options();
    env["STRIX_SERVE_ADMIT_FIRST"] = "1";
    const auto on = options();
    const auto two = [](double) { return 2U; };
    expect(on.mode == base.mode && on.min_rows == base.min_rows && on.unit_rows == base.unit_rows && on.target_ms() == base.target_ms() &&
           sc::row_budget(on, false) == sc::row_budget(base, false) && sc::tick_budget(on, true, true, two) == sc::tick_budget(base, true, true, two),
           "same prefill path and units either way");
}

void short_first() {
    struct Entry { unsigned rows, skips = 0; };
    std::vector<Entry> pending{{100}, {20}, {20}};
    const auto choose = [&](bool enabled) {
        return strix::serve::select_waiting(pending, enabled, [](const auto& e) { return e.rows; },
            [](auto& e) -> unsigned& { return e.skips; });
    };
    expect(choose(false) == 0, "FIFO off switch");
    expect(choose(true) == 1, "shortest first and FIFO ties");
    for (unsigned i = 1; i < 8; ++i) expect(choose(true) == 1, "short work can overtake");
    expect(choose(true) == 0, "eight overtakes bound long request starvation");

    strix::serve::GenerationQueue queue;
    strix::serve::GenerationJob long_job, short_job;
    long_job.prompt.resize(100); short_job.prompt.resize(10);
    auto long_ticket = queue.submit(std::move(long_job));
    auto short_ticket = queue.submit(std::move(short_job));
    auto first = queue.take(false, true);
    expect(first && first->ticket == short_ticket, "queue uses shortest admission");
    expect(queue.snapshot().queued == 1 && queue.snapshot().running == 1, "reordered pool accounting");
    queue.finish(*first, {});
    auto second = queue.take(false, true);
    expect(second && second->ticket == long_ticket, "older owner preserved");
    queue.finish(*second, {});
    strix::serve::GenerationJob older;
    older.prompt.resize(100);
    auto older_ticket = queue.submit(std::move(older));
    for (unsigned i = 0; i < 9; ++i) {
        strix::serve::GenerationJob newcomer;
        newcomer.prompt.resize(10);
        auto newcomer_ticket = queue.submit(std::move(newcomer));
        auto picked = queue.take(false, true);
        expect(picked && picked->ticket == (i < 8 ? newcomer_ticket : older_ticket), "queue bounded overtaking with continuous arrivals");
        queue.finish(*picked, {});
    }
    auto last = queue.take(false, false);
    expect(last.has_value(), "unselected arrival remains queued");
    queue.finish(*last, {});
    expect(queue.snapshot().queued == 0 && queue.snapshot().running == 0, "all reordered tickets finished once");
}

void control_trace() {
    const sc::UnitCompletion boundary{false, 256U, 3U};
    expect(boundary == sc::UnitCompletion{false, 256U, 3U}, "matching unit completion");
    expect(!(boundary == sc::UnitCompletion{true, 256U, 3U}), "done mismatch rejected");
    expect(!(boundary == sc::UnitCompletion{false, 512U, 3U}), "row mismatch rejected");
    expect(!(boundary == sc::UnitCompletion{false, 256U, 4U}), "within-piece position mismatch rejected");
    struct FakeTask {
        unsigned units = 0, cancels = 0;
        bool valid = true, owned = true;
        std::vector<std::string> trace;
        bool step(unsigned, unsigned budget) {
            units += budget;
            if (units >= 6) owned = false;
            return !owned;
        }
        void cancel() { ++cancels; owned = false; valid = false; }
        sc::UnitResult receive(unsigned budget, bool abort) {
            trace.push_back(abort ? "abort" : "unit");
            const auto result = sc::apply_unit(*this, 256, budget, abort);
            if (!abort) trace.push_back("ack");
            return result;
        }
    } lead, follower;
    const auto tick = [&](unsigned budget, bool abort) {
        const auto a = lead.receive(budget, abort);
        const auto b = follower.receive(budget, abort);
        expect(a == b && lead.units == follower.units && lead.valid == follower.valid, "both ranks obey identical control");
        expect(lead.trace == follower.trace, "both ranks exchange identical unit and ack traces");
    };
    sc::Options service;
    tick(sc::unit_budget(service, [](double) { return 1U; }), false);
    // Idle prompt returns to the scheduler before completion; the arrival is visible now.
    expect(lead.units == 1, "idle arrival polled before full piece");
    tick(2, false);
    tick(99, true);  // an abort must never execute the supplied budget
    expect(lead.units == 3 && lead.cancels == 1 && !lead.valid && !lead.owned, "abort releases at boundary without settling");
    expect(lead.trace == std::vector<std::string>{"unit", "ack", "unit", "ack", "abort"}, "idle and normal units ack once; abort has no ack");
    lead = {}; follower = {};  // fresh task after slot reuse
    tick(6, false);
    expect(lead.units == 6 && follower.units == 6 && !lead.owned && !follower.owned, "completion agrees after reuse");
    expect(lead.trace == std::vector<std::string>{"unit", "ack"}, "final unit acks once");
    lead = {}; follower = {};
    tick(99, true);
    expect(lead.units == 0 && lead.cancels == 1, "immediate abort does not begin work");
    // Idle whole pieces: budget 0 runs the rest of the piece (SlotPrefill::step: run/extend, or the open task to its end),
    // after bounded units beside decoders and on a fresh piece; both ranks follow the same control.
    struct PieceTask {
        unsigned units = 0, pieces = 0;
        bool owned = true;
        bool step(unsigned, unsigned budget) {
            units = budget == 0U ? 6U : std::min(6U, units + budget);
            if (units == 6U) {
                owned = false;
                ++pieces;
            }
            return !owned;
        }
        void cancel() { owned = false; }
    } plead, pfollow;
    const auto ptick = [&](unsigned budget) {
        const auto a = sc::apply_unit(plead, 256, budget, false), b = sc::apply_unit(pfollow, 256, budget, false);
        expect(a == b && plead.units == pfollow.units && plead.pieces == pfollow.pieces, "whole pieces: both ranks agree");
        return a;
    };
    const auto two = [](double) { return 2U; };
    expect(ptick(sc::tick_budget(service, true, false, two)) != sc::UnitResult::complete && plead.units == 2, "decoders: bounded unit");
    expect(ptick(sc::tick_budget(service, false, false, two)) == sc::UnitResult::complete && plead.units == 6, "idle: the rest of the open piece");
    plead = {}; pfollow = {};  // the next piece
    expect(ptick(sc::tick_budget(service, false, false, two)) == sc::UnitResult::complete && plead.pieces == 1, "idle: a fresh piece at once");
    plead = {}; pfollow = {};
    expect(ptick(sc::tick_budget(service, false, true, two)) != sc::UnitResult::complete, "another prompt waits: bounded unit");
    expect(ptick(sc::tick_budget(service, false, false, two)) == sc::UnitResult::complete, "then the rest once it is alone");
    expect(lead.trace == std::vector<std::string>{"abort"}, "immediate abort has no ack");
    lead = {}; follower = {};  // whole-cache hit: begin completes without a unit command
    lead.owned = false; follower.owned = false;
    expect(lead.trace.empty() && follower.trace.empty(), "whole-cache hit exchanges no unit or ack on either rank");
}

void admission() {
    sc::Options o;
    o.mode = sc::Mode::defer;
    expect(sc::admit(o, 8192, 0, 0.0, 0.0) == sc::Admit::idle, "nobody decodes: admit");
    expect(sc::admit(o, 8192, 4, 0.0, 15.5) == sc::Admit::defer, "8K next to 4 streams with 15.5 s left: defer (4 x 14.0 s > 15.5 s)");
    expect(sc::admit(o, 512, 4, 0.0, 15.5) == sc::Admit::cost, "512 next to 4 streams with 15.5 s left: admit (4 x 1.04 s <= 15.5 s)");
    expect(sc::admit(o, 8192, 4, 30.0, 15.5) == sc::Admit::starved, "waited the starvation bound: admit");
    expect(sc::admit(o, 8192, 4, 1.0, 15.5, true) == sc::Admit::draining, "draining: admit");
    const std::vector<std::uint64_t> rem{10, 232, 0};
    expect(sc::wait_estimate(rem, 0.067) > 15.5 && sc::wait_estimate(rem, 0.067) < 15.6, "W = largest remaining x step time");
    expect(sc::tdev_seconds(o, 2048) > 3.6 && sc::tdev_seconds(o, 2048) < 3.65, "T_dev(2K) = 0.17 + 2048 x 1.69 ms");
}

// Walk a prompt with next_unit_end and check the units.
void units(std::uint32_t resume, std::uint32_t shared, std::uint32_t total, std::uint32_t block, std::uint32_t max_rows, std::uint32_t budget,
           std::uint32_t min_rows) {
    const auto ends = ds::plan_prefill_pieces(resume, shared, total, block, max_rows, min_rows);
    const std::string tag = "units(" + std::to_string(resume) + "," + std::to_string(total) + ", block " + std::to_string(block) + ", budget " +
                            std::to_string(budget) + ")";
    std::uint32_t at = resume, n = 0;
    std::vector<std::uint32_t> seen;
    while (at < total && n < 100000U) {
        const auto e = sc::next_unit_end(at, ends, budget, min_rows);
        expect(e > at && e <= total, tag + ": unit end inside the prompt");
        expect(e == total || e % 8U == 0U, tag + ": unit end on a multiple of 8");
        expect(e - at >= min_rows, tag + ": unit of at least min_rows rows");
        expect(budget == 0U || e - at <= budget || std::binary_search(ends.begin(), ends.end(), e), tag + ": unit within the budget or a default end");
        seen.push_back(e);
        at = e;
        ++n;
    }
    expect(at == total, tag + ": prompt covered");
    for (const auto d : ends) expect(std::binary_search(seen.begin(), seen.end(), d), tag + ": default end " + std::to_string(d) + " kept");
    if (budget == 0U) expect(seen == ends, tag + ": budget 0 = the default pieces");
}

}  // namespace

// STRIX_DS41_SERVE_SCHED x prefill path (P17.2: unset = interleave for the device prefill, off for rows; defer /
// interleave with rows rejected up front).
void modes() {
    const auto throws = [](const std::string& m, bool device) {
        try {
            (void)sc::mode_for(m, device);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    expect(sc::mode_for("", true) == sc::Mode::interleave, "unset + device: interleave");
    expect(sc::mode_for("", false) == sc::Mode::off, "unset + rows: off");
    for (const bool device : {true, false}) {
        expect(sc::mode_for("off", device) == sc::Mode::off && sc::mode_for("0", device) == sc::Mode::off, "off / 0: off on either path");
        expect(throws("bogus", device), "an unknown mode is rejected");
    }
    expect(sc::mode_for("interleave", true) == sc::Mode::interleave && sc::mode_for("1", true) == sc::Mode::interleave, "interleave / 1 + device");
    expect(sc::mode_for("defer", true) == sc::Mode::defer, "defer + device");
    expect(throws("interleave", false) && throws("1", false) && throws("defer", false), "interleave / defer + rows: rejected");
}

// The hello's serve identity (sched::serve_identity_text): different decode identities or DSpark setups never compare
// equal; the same configuration always does.
void identities() {
    const auto model = strix::session::cache_text_digest("model");
    const auto weights = strix::model_content_identity_hex(model);
    const auto producer = [&](const std::string& draft) {
        return strix::session::CacheIdentity{model, "draft_sha256=" +
            strix::model_content_identity_hex(strix::session::cache_text_digest(draft))};
    };
    for (const auto tier : {strix::profile::Name::standard, strix::profile::Name::fast, strix::profile::Name::turbo}) {
        const auto id = sc::worker_identity(producer("abc"), tier, "head=split|slots=8");
        const auto* word = tier == strix::profile::Name::standard ? "exact" :
                           tier == strix::profile::Name::fast ? "fast" : "turbo";
        expect(id.starts_with("strix-worker-v1|deepseek41|" + weights + "|" + word + "|route="),
               "adaptive worker exposes target and tier");
        expect(id != sc::worker_identity(producer("axc"), tier, "head=split|slots=8"),
               "same-size drafter edits cannot alias the worker identity");
        expect(id != sc::worker_identity(producer("abc"), tier, "head=other|slots=8") &&
               id != sc::worker_identity(producer("abc"), tier, "head=split|slots=4"),
               "loaded head and serving geometry affect the worker identity");
    }
    const auto ep = ds::prefix_namespace_from_env(false).text, tp = ds::prefix_namespace_from_env(true).text;
    expect(ep != tp, "namespace: EP and expert-TP decode differ");
    expect(sc::serve_identity_text(ep, 0, 2, "controller", "full") != sc::serve_identity_text(tp, 0, 2, "controller", "full"), "identity: EP vs expert TP differ");
    expect(sc::serve_identity_text(ep, 100, 1, "controller", "full") != sc::serve_identity_text(ep, 100, 2, "controller", "full"), "identity: DSpark ranks 1 vs 2 differ");
    expect(sc::serve_identity_text(ep, 0, 2, "controller", "full") != sc::serve_identity_text(ep, 100, 2, "controller", "full"), "identity: DSpark on vs off differ");
    expect(sc::serve_identity_text(ep, 100, 2, "controller", "full") != sc::serve_identity_text(ep, 100, 2, "fixed:5", "full"), "identity: window policies differ");
    expect(sc::serve_identity_text(ep, 0, 1, "controller", "full") == sc::serve_identity_text(ep, 0, 2, "fixed:5", "auto:x"), "identity: without DSpark its options do not matter");
    expect(sc::serve_identity_text(tp, 100, 2, "controller", "full") == sc::serve_identity_text(tp, 100, 2, "controller", "full"), "identity: same config equal");
}

// --prefill-rows auto: the measured pair point (context 49152, rank 0 drafting a 7.42 GiB file: device free 34.4 GiB,
// MemAvailable 38.7, own weights 7.62) admits 16384; every reserve and the context bound it.
void auto_rows() {
    constexpr std::uint64_t GiB = std::uint64_t{1} << 30U;
    const auto gib = [&](double v) { return static_cast<std::uint64_t>(v * static_cast<double>(GiB)); };
    sc::AutoPrefillRoom r;
    {
        sc::AutoPrefillRoom hybrid;
        hybrid.hybrid_scratch = 41823632U + 31464448U;
        hybrid.device_free = hybrid.margin + sc::prefill_piece_bytes(4096U, 49152U) + hybrid.hybrid_scratch;
        {
            auto fixed = hybrid;
            fixed.device_free += fixed.own_weights + fixed.drafter + 100U;
            fixed.mem_available = fixed.device_free;
            expect(sc::fixed_group_fits(fixed, 100U, 4096U, 49152U), "group fits at boundary");
            --fixed.mem_available;
            expect(!sc::fixed_group_fits(fixed, 100U, 4096U, 49152U), "host one byte short");
            fixed.mem_available = 0U;
            --fixed.device_free;
            expect(!sc::fixed_group_fits(fixed, 100U, 4096U, 49152U), "device one byte short");
            expect(!sc::fixed_group_fits(fixed, UINT64_MAX, 4096U, 49152U), "group cannot wrap");
        }
        expect(sc::auto_prefill_rows(49152U, hybrid) == 4096U, "hybrid arena fits exactly");
        ++hybrid.hybrid_scratch;
        expect(sc::auto_prefill_rows(49152U, hybrid) == 2048U, "hybrid arena cannot spend the margin");
    }
    r.wide_pieces = true;  // the serve's default envelope (context 49152, default window, no slabs)
    r.device_free = gib(34.4);
    r.mem_available = gib(38.7);
    r.own_weights = gib(7.62);
    r.drafter = sc::drafter_peak_bytes(7966294016ULL);
    expect(sc::auto_prefill_rows(49152, r) == 16384U, "auto rows: measured pair point -> 16384");
    expect(sc::prefill_piece_bytes(16384, 49152) > gib(6.37 - 1.25), "auto rows: scratch estimate covers the measured 6.37 GiB at 16384 rows less the local-row streams");
    expect(sc::prefill_piece_bytes(32768, 49152) > gib(11.69 - 2.50), "auto rows: scratch estimate covers the measured 11.69 GiB at 32768 rows less the local-row streams");
    expect(sc::drafter_peak_bytes(7966294016ULL) > gib(15.1), "auto rows: drafter peak covers the measured 15.1 GiB");
    auto t = r;
    t.mem_available = gib(31.0);  // the smaller of device free and MemAvailable limits
    expect(sc::auto_prefill_rows(49152, t) == 8192U, "auto rows: MemAvailable limits");
    t = r;
    t.drafter = 0;  // rank 1 without a drafter: room for 32768-row pieces
    expect(sc::auto_prefill_rows(49152, t) == 16384U, "auto rows: no drafter -> 16384 (32768 is not a candidate)");
    t = r;
    t.drafter = 0;  // the serve loads the drafter first: free memory already without its resident 10.4 GiB
    t.device_free = gib(24.0);
    t.mem_available = gib(27.8);
    expect(sc::auto_prefill_rows(49152, t) == 16384U, "auto rows: drafter loaded first -> 16384");
    t.wide_pieces = false;  // outside the measured envelope (large context, other window / slabs): at most 16384
    expect(sc::auto_prefill_rows(49152, t) == 16384U, "auto rows: no 32768 outside the measured envelope");
    // A FAST / TURBO server: the whole-prompt band (D1 + bounded replay up to 32,768) asks the prefill to hold 32,768 rows when they
    // fit under the same rule; the default pieces stay the measured 16,384 (auto_piece_rows).
    t.wide_pieces = true;
    expect(sc::auto_prefill_rows(49152, t, 32768U) == 32768U, "auto rows: the whole-prompt band holds 32768 rows when they fit");
    expect(sc::auto_piece_rows(32768U) == 16384U && sc::auto_piece_rows(8192U) == 8192U, "auto rows: default pieces stay <= 16384");
    expect(sc::auto_prefill_rows(36864, t, 32768U) == 32768U, "auto rows: context 36864 holds a 32768-row whole prompt");
    {
        auto split = t;
        constexpr auto bytes = sc::prefill_piece_bytes(32768U, 36864U);
        split.whole_row_savings = 1950ULL << 20U;
        split.own_weights = 900ULL << 20U;
        split.mem_available = split.own_weights + split.margin + bytes - split.whole_row_savings;
        expect(sc::auto_prefill_rows(36864U, split, 32768U) == 32768U, "whole prompt fits at the exact split credit");
        --split.mem_available;
        expect(sc::auto_prefill_rows(36864U, split, 32768U) == 16384U, "one byte short cannot spend the margin");
        split.whole_row_savings = bytes;
        expect(sc::auto_prefill_rows(36864U, split, 32768U) == 16384U, "credit cannot erase all prompt storage");
        split.device_free = split.margin + split.own_weights + sc::prefill_piece_bytes(16384U, 36864U) - 1U;
        expect(sc::auto_prefill_rows(36864U, split, 32768U) == 8192U, "smaller pieces cannot spend the whole-prompt credit");
        split.drafter = ~std::uint64_t{0};
        expect(!sc::auto_prefill_rows(36864U, split, 32768U), "an overflowing reserve cannot admit any piece");
    }
    expect(sc::auto_prefill_rows(49152, t, 16384U) == 16384U, "auto rows: a band inside the default pieces changes nothing");
    expect(sc::auto_prefill_rows(16384, t, 32768U) == 16384U, "auto rows: never above the context");
    t.wide_pieces = false;
    expect(sc::auto_prefill_rows(49152, t, 32768U) == 16384U, "auto rows: the band stays inside the measured envelope");
    expect(sc::auto_prefill_rows(49152, r, 32768U) == 16384U, "auto rows: the band never squeezes the margin (drafter peak reserved)");
    {
        std::map<std::string, std::string> env;
        const auto look = [&](const char* k) { const auto it = env.find(k); return it == env.end() ? std::string() : it->second; };
        expect(sc::auto_wide_pieces(look), "auto rows: the serve default is inside the envelope");
        for (const char* k : {"STRIX_DS41_PREFILL_WINDOW", "STRIX_DS41_PREFILL_SLABS", "STRIX_DS41_PREFILL_FP16_DENSE", "STRIX_DS41_PREFILL_BF16_ATTN", "STRIX_DS41_PREFILL_EXPERT_TP"}) {
            env = {{k, k == std::string("STRIX_DS41_PREFILL_WINDOW") ? "64" : "1"}};
            expect(!sc::auto_wide_pieces(look), std::string("auto rows: outside with ") + k);
        }
        env = {{"STRIX_DS41_PREFILL_SLABS", "0"}};
        expect(sc::auto_wide_pieces(look), "auto rows: SLABS=0 stays inside");
    }
    {   // the conversation context is a term of the budget, never a gate: 64K / 128K / 256K / 1M
        namespace pb = strix::ds41::prefill_budget;
        std::uint64_t before = 0;
        for (const std::uint32_t ctx : {65536U, 131072U, 262144U, 1048576U}) {
            const auto b16 = sc::prefill_piece_budget(16384U, ctx), b32 = sc::prefill_piece_budget(32768U, ctx);
            expect(b16.total() == sc::prefill_piece_bytes(16384U, ctx), "budget: the estimate is the itemised sum");
            expect(b16.caches == b32.caches && b16.lanes == b32.lanes, "budget: caches and lanes follow the context alone");
            expect(b16.rows == sc::prefill_piece_budget(16384U, 65536U).rows, "budget: the row buffers follow the capacity alone");
            expect(b32.candidates > b16.candidates && b16.context_scaled() > before, "budget: grows with the context and the capacity");
            before = b16.context_scaled();
            const std::size_t positions = pb::cache_positions(ctx, 8U);
            expect(b16.caches == 5U * (positions / 2U) * 356U + 4U * 356U, "budget: three ratio-2 and one ratio-1 KV / index cache pair");
            expect(b16.lanes == 4U * 8U * (positions + 1U) * 8U, "budget: four lanes of eight rows of scores and keys");
            // the room that exactly holds a piece admits it, one byte less does not; the context never refuses by itself
            sc::AutoPrefillRoom room;
            room.wide_pieces = true;
            room.margin = gib(3.0);
            room.device_free = room.margin + b32.total();
            expect(sc::auto_prefill_rows(ctx, room, 32768U) == 32768U, "budget: a whole 32768-row prompt is admitted where its budget fits");
            --room.device_free;
            expect(sc::auto_prefill_rows(ctx, room, 32768U) == 16384U, "budget: one byte short keeps the normal 16384-row piece");
            room.device_free = room.margin + b16.total();
            expect(sc::auto_prefill_rows(ctx, room, 32768U) == 16384U && sc::auto_prefill_rows(ctx, room) == 16384U, "budget: the normal piece at its exact budget");
            --room.device_free;
            expect(sc::auto_prefill_rows(ctx, room) == 8192U, "budget: one byte short of the normal piece -> 8192");
            room.wide_pieces = false;  // a prefill form outside the statement keeps the normal piece whatever the room
            room.device_free = gib(200.0);
            expect(sc::auto_prefill_rows(ctx, room, 32768U) == 16384U, "budget: unstated prefill forms keep the normal piece");
            expect(sc::auto_piece_rows(32768U) == 16384U, "budget: the normal piece of a wider capacity stays 16384");
            std::printf("prefill budget, context %7u: 16384 rows %.2f GiB, 32768 rows %.2f GiB (context-scaled %.0f / %.0f MiB: caches %.0f, lanes %.0f, candidates %.0f / %.0f)\n",
                        ctx, static_cast<double>(b16.total()) / static_cast<double>(GiB), static_cast<double>(b32.total()) / static_cast<double>(GiB),
                        static_cast<double>(b16.context_scaled()) / 1048576.0, static_cast<double>(b32.context_scaled()) / 1048576.0,
                        static_cast<double>(b16.caches) / 1048576.0, static_cast<double>(b16.lanes) / 1048576.0,
                        static_cast<double>(b16.candidates) / 1048576.0, static_cast<double>(b32.candidates) / 1048576.0);
        }
        // 1M positions: the context-scaled buffers are about 1.25 GiB at the normal piece (the byte table alone was 2.0 GiB)
        const auto m = sc::prefill_piece_budget(16384U, 1048576U);
        expect(m.context_scaled() > gib(1.2) && m.context_scaled() < gib(1.3), "budget: 1M context-scaled buffers");
        expect(m.candidates < pb::legacy_candidate_bytes(16416U, 1048608U, 8U) / 15U, "budget: candidate bits of one rank's windows");
    }
    t = r;
    t.device_free = gib(20.0);
    expect(sc::auto_prefill_rows(49152, t) == 0U, "auto rows: nothing fits -> 0 (refuse, no unchecked 2048 floor)");
    t.device_free = gib(26.46 + 2.0);  // reserve 26.46 GiB + the 2048-row piece (1.75 GiB at 49152): only the floor fits
    expect(sc::auto_prefill_rows(49152, t) == 2048U, "auto rows: only the 2048 floor fits -> 2048");
    t.mem_available = 0;  // unknown MemAvailable: device free alone
    t.device_free = gib(34.4);
    expect(sc::auto_prefill_rows(49152, t) == 16384U, "auto rows: MemAvailable unknown");
    t = r;
    t.own_weights = gib(12.5);  // more weights to load (e.g. no trellis sharing) shrink the piece
    expect(sc::auto_prefill_rows(49152, t) == 4096U, "auto rows: own weights reserved");
    expect(sc::auto_prefill_rows(12000, r) == 8192U, "auto rows: at most the context");
    expect(sc::auto_prefill_rows(1000, r) == 1000U, "auto rows: short context -> the context (fallback)");
    expect(sc::auto_prefill_rows(20, r) == 32U, "auto rows: at least 32");
    for (const std::uint32_t ctx : {32U, 1000U, 4096U, 49152U, 1048576U})
        for (const double free : {0.0, 10.0, 40.0, 120.0}) {
            t = r;
            t.device_free = gib(free);
            const auto rows = sc::auto_prefill_rows(ctx, t);
            expect(rows == 0U || (rows >= 32U && rows % 8U == 0U && (rows <= ctx || rows == 32U)), "auto rows: valid --prefill-rows value or no fit");
            const std::uint64_t avail = std::min(t.device_free, t.mem_available), reserve = t.own_weights + t.drafter + t.margin;
            expect(rows == 0U || sc::prefill_piece_bytes(rows, ctx) <= avail - std::min(avail, reserve), "auto rows: a returned size always fits (no unchecked floor)");
        }
}

void paired_admission() {
    using strix::serve::PrefillAdmission;
    using strix::serve::PrefillRowVote;
    const PrefillRowVote wide{32768U, 96ULL << 30U}, limited{8192U, 0U};
    const auto normal = sc::kAutoPrefillRows[0];
    const auto lead = PrefillAdmission::paired(0U, wide, limited, 32768U, normal);
    const auto follow = PrefillAdmission::paired(1U, limited, wide, 32768U, normal);
    for (const auto& vote : {lead, follow}) {
        expect(vote.admitted == 8192U && vote.piece_rows == 8192U, "peer limits both capacity and piece width");
        expect(vote.ranks[0].value == 32768U && vote.ranks[1].value == 8192U, "both ranks record the votes in rank order");
        auto info = strix::serve::Json::object();
        vote.record(info, "whole_prompt_prefill");
        const auto* plan = info.find("prefill_admission");
        const auto* declined = info.find("declined_levers");
        expect(plan && plan->find("piece_rows")->as_int() == 8192 && declined &&
               declined->as_array().front().find("limiting_ranks")->as_array().front().find("rank")->as_int() == 1,
               "capabilities report the admitted piece and the limiting rank");
        const auto* memory = plan ? plan->find("rank_mem_available_gib") : nullptr;
        expect(memory && memory->as_array().size() == 2U && memory->as_array()[0].as_double() == 96.0 &&
               memory->as_array()[1].is_null(), "rank memory retains order and marks unknown readings");
    }
    const auto both = PrefillAdmission::paired(0U, wide, wide, 32768U, normal);
    expect(both.admitted == 32768U && both.piece_rows == 16384U, "whole capacity leaves normal interleaving boundaries");
    const auto manual = PrefillAdmission::fixed(32768U);
    expect(!manual.automatic && manual.piece_rows == manual.admitted, "explicit pieces keep their requested size");
    expect(PrefillAdmission::paired(1U, {}, wide, 32768U, normal).admitted == 0U, "zero peer capacity cannot be raised");
}

void dspark_coop() {
    const auto native2 = sc::resolve_dspark_coop(nullptr, false, true, 2U);
    expect(native2.requested && native2.effective && !native2.explicit_request && !native2.declined() &&
           std::string(native2.reason).empty(), "native route, two drafters: cooperative by default");
    const auto explicit2 = sc::resolve_dspark_coop("1", false, true, 2U);
    expect(explicit2.effective && explicit2.explicit_request && !explicit2.declined(), "an explicit request the route executes");
    const auto off = sc::resolve_dspark_coop("0", false, true, 2U);
    expect(!off.requested && !off.effective && !off.declined() && std::string(off.reason) == "STRIX_DS41_DSPARK_COOP=0",
           "the off switch is not a declined request");
    for (const std::uint32_t ranks : {1U, 2U}) {
        const auto cohort = sc::resolve_dspark_coop(nullptr, true, true, ranks);
        expect(cohort.requested && !cohort.effective && !cohort.declined() &&
               std::string(cohort.reason).find("lane speculation") != std::string::npos,
               "cohort without lane speculation: the default is reported as not effective, with the reason");
        const auto asked = sc::resolve_dspark_coop("1", true, true, ranks);
        expect(!asked.effective && asked.declined(), "cohort without lane speculation: an explicit request is declined, never advertised");
        expect(!sc::resolve_dspark_coop("0", true, true, ranks).declined(), "cohort without lane speculation: off stays off without a decline");
    }
    const auto one = sc::resolve_dspark_coop("1", false, true, 1U);
    expect(!one.effective && one.declined() && std::string(one.reason).find("--dspark-ranks 2") != std::string::npos,
           "native route, one drafter: no cooperative draft");
    const auto none = sc::resolve_dspark_coop(nullptr, false, false, 2U);
    expect(!none.effective && !none.declined() && std::string(none.reason) == "no drafter is loaded", "no drafter: nothing to cooperate on");
    expect(!sc::resolve_dspark_coop("", false, true, 2U).explicit_request && sc::resolve_dspark_coop("", false, true, 2U).effective,
           "an empty value is the default, as the switch always read it");
    expect(sc::resolve_dspark_coop("00", false, true, 2U).effective, "only the exact value 0 turns it off");
    const auto pair = sc::resolve_dspark_coop(nullptr, true, true, 2U, true);
    expect(pair.effective && !pair.declined() && std::string(pair.reason).empty(), "cohort lane pair cooperates by default");
    expect(sc::resolve_dspark_coop("1", true, true, 1U, true).declined(), "one cohort drafter cannot cooperate");
    const auto local = sc::resolve_dspark_coop("0", true, true, 2U, true);
    expect(!local.effective && !local.declined(), "cohort opt-out");
    for (const auto rank : {0U, 1U}) {
        expect(sc::dspark_context_slots(true, true, true, 8U, 2U, rank, pair.effective) == 8U, "EP2 needs every slot");
        expect(sc::dspark_context_slots(true, true, true, 8U, 2U, rank, local.effective) == 4U, "owner-local contexts");
    }
}

// The drafter contexts a rank allocates (sched::dspark_context_slots): per slot on the native route (cooperative
// drafts address any slot), per owned slot on the non-cooperative cohort route.
void dspark_contexts() {
    // native route: unchanged, one context per slot on every drafting rank
    expect(sc::dspark_context_slots(false, false, true, 16U, 2U, 0U) == 16U && sc::dspark_context_slots(false, false, true, 16U, 2U, 1U) == 16U,
           "native route, two drafters: every slot on both ranks (cooperative drafts)");
    expect(sc::dspark_context_slots(false, false, true, 16U, 1U, 0U) == 16U && sc::dspark_context_slots(false, false, true, 16U, 1U, 1U) == 0U,
           "native route, one drafter: rank 0 only");
    // owner-local cohort route: the slots the rank owns
    expect(sc::dspark_context_slots(true, true, true, 16U, 2U, 0U) == 8U && sc::dspark_context_slots(true, true, true, 16U, 2U, 1U) == 8U,
           "cohort route, two drafters: half the slots on each rank");
    expect(sc::dspark_context_slots(true, true, true, 5U, 2U, 0U) == 3U && sc::dspark_context_slots(true, true, true, 5U, 2U, 1U) == 2U,
           "cohort route, odd slot count: rank 0 owns the extra slot");
    expect(sc::dspark_context_slots(true, true, true, 16U, 1U, 0U) == 16U && sc::dspark_context_slots(true, true, true, 16U, 1U, 1U) == 0U,
           "cohort route, one drafter: all slots on rank 0, none on rank 1");
    expect(sc::dspark_context_slots(true, true, true, 1U, 2U, 0U) == 1U && sc::dspark_context_slots(true, true, true, 1U, 2U, 1U) == 0U,
           "cohort route, one slot: the second drafter owns nothing and loads nothing");
    for (std::uint32_t slots = 0; slots <= 40U; ++slots)
        expect(sc::dspark_context_slots(true, true, true, slots, 2U, 0U) + sc::dspark_context_slots(true, true, true, slots, 2U, 1U) == slots,
               "owner-local cohort route: the pair holds one context per slot");
    expect(sc::dspark_context_slots(true, false, true, 16U, 2U, 0U) == 0U, "cohort route without lane speculation: no drafter is loaded");
    expect(sc::dspark_context_slots(false, false, false, 16U, 2U, 0U) == 0U && sc::dspark_context_slots(true, true, false, 16U, 2U, 0U) == 0U,
           "no drafter: no contexts");
}

int main() {
    dspark_coop();
    dspark_contexts();
    paired_admission();
    service_options();
    auto_rows();
    admit_first_policy();
    due_first_policy();
    short_first();
    control_trace();
    admission();
    modes();
    identities();
    for (const std::uint32_t total : {9U, 16U, 17U, 100U, 128U, 512U, 513U, 2048U, 2053U, 8192U, 8199U})
        for (const std::uint32_t budget : {0U, 16U, 24U, 256U, 4096U}) {
            units(0, 0, total, 4096, 4096, budget, 9);
            if (total > 512U) units(256, 384, total, 256, 4096, budget, 9);
            if (total > 1024U) units(0, 0, total, 1024, 1024, budget, 9);
        }
    if (failures == 0) std::printf("deepseek41 serve sched tests pass\n");
    return failures == 0 ? 0 : 1;
}
