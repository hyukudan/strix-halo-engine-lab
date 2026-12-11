// Chunked copy-on-write arithmetic lineage: exact chunk cuts and rolling identity (T1),
// long-horizon scale and latency (T2), copy isolation and tamper detection across chunks (T3),
// and the context-scaled MTP window history bound with its memory charge (T4).
#include "strix/arithmetic_lineage.hpp"
#include "strix/model_contract.hpp"
#include "strix/spec/mtp/mtp_payload_geometry.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using strix::ArithmeticIntervalLog;
using strix::ArithmeticLineage;
using strix::ArithmeticProducer;
using strix::ArithmeticRowInterval;

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || defined(__SANITIZE_UNDEFINED__)
#define STRIX_LINEAGE_SLOW_BUILD 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer) || __has_feature(undefined_behavior_sanitizer)
#define STRIX_LINEAGE_SLOW_BUILD 1
#endif
#endif
#if !defined(STRIX_LINEAGE_SLOW_BUILD) && !defined(NDEBUG)
#define STRIX_LINEAGE_SLOW_BUILD 1
#endif
#if defined(STRIX_LINEAGE_SLOW_BUILD)
constexpr double kLatencyBoundMs = 10000.0;
#else
constexpr double kLatencyBoundMs = 250.0;
#endif

int failures = 0;
void expect(bool ok, const char* message) {
    if (!ok) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

static_assert(std::is_nothrow_move_assignable_v<ArithmeticLineage> &&
              std::is_nothrow_move_constructible_v<ArithmeticLineage>);
static_assert(std::is_nothrow_copy_constructible_v<ArithmeticIntervalLog> &&
              std::is_nothrow_copy_assignable_v<ArithmeticIntervalLog>);
static_assert(std::random_access_iterator<ArithmeticIntervalLog::const_iterator>);

std::uint64_t reference_identity(const std::vector<ArithmeticRowInterval>& items) {
    return strix::arithmetic_history_identity(std::span<const ArithmeticRowInterval>(items));
}

bool same_items(const ArithmeticIntervalLog& log, const std::vector<ArithmeticRowInterval>& items) {
    if (log.size() != items.size() || log.to_vector() != items) return false;
    std::size_t n = 0;
    for (const auto& item : log) {
        if (!(item == items[n]) || !(log[n] == items[n])) return false;
        ++n;
    }
    return n == items.size() && (items.empty() || (log.front() == items.front() && log.back() == items.back()));
}

// T1: every prefill/window cut is preserved across chunk boundaries; only identical
// adjacent serial rows coalesce; the rolling identity equals the flat schema.
void exact_chunk_cuts_and_rolling_identity() {
    expect(reference_identity({}) == 0x80a16221b9a65c9aULL, "empty STRIXLI2 identity is FNV(domain, 0)");
    {
        // Golden shared with lab/native_campaign/numerical/test_raw_import.py.
        auto serial = strix::prepare_serial_row_lineage({}, 0, 61, 71);
        serial = strix::prepare_serial_row_lineage(serial, 1, 61, 71);
        expect(serial.intervals.size() == 1U && serial.history_identity == 0x2ff7ddec21db7b1eULL,
               "two coalesced serial rows hash to the shared STRIXLI2 golden");
    }
    ArithmeticLineage lineage;
    std::vector<ArithmeticRowInterval> flat;
    std::uint64_t position = 0;
    const std::vector<std::size_t> boundaries{1, 63, 64, 65, 127, 128, 129, 256, 300};
    std::size_t next_boundary = 0, serial_rows = 0;
    for (std::size_t step = 0; flat.size() < 300U; ++step) {
        const auto kind = step % 5U;
        if (kind == 0U || kind == 1U) { // two identical serial rows coalesce into one interval
            for (int r = 0; r < 2; ++r) {
                lineage = strix::prepare_serial_row_lineage(lineage, position, 9, 19);
                ++position;
                ++serial_rows;
            }
            if (!flat.empty() && flat.back().producer == ArithmeticProducer::serial_row) flat.back().end = position;
            else flat.push_back({position - 2U, position, ArithmeticProducer::serial_row, 9, 19, 9});
        } else if (kind == 2U) {
            lineage = strix::prepare_prefill_chunk_lineage(lineage, position, position + 4U, 3, 5, 7);
            flat.push_back({position, position + 4U, ArithmeticProducer::prefill_chunk, 3, 5, 7});
            position += 4U;
        } else { // adjacent windows with identical recipes keep both cuts
            lineage = strix::prepare_known_window_chunk_lineage(lineage, position, position + 2U, 11, 22, 33);
            flat.push_back({position, position + 2U, ArithmeticProducer::known_window_chunk, 11, 22, 33});
            position += 2U;
        }
        expect(lineage.intervals.certified(), "producer appends keep the log certified");
        if (next_boundary < boundaries.size() && flat.size() >= boundaries[next_boundary]) {
            ++next_boundary;
            expect(same_items(lineage.intervals, flat), "chunked log equals the flat interval sequence at a chunk boundary");
            expect(lineage.history_identity == reference_identity(flat) &&
                   strix::arithmetic_history_identity(lineage.intervals) == reference_identity(flat),
                   "rolling prefix identity equals the flat STRIXLI2 identity at a chunk boundary");
            expect(strix::arithmetic_lineage_valid(lineage, position) &&
                   !strix::arithmetic_lineage_valid(lineage, position + 1U) &&
                   !strix::arithmetic_lineage_valid(lineage, position - 1U),
                   "certified validity is exact at the frontier only");
            const ArithmeticIntervalLog rebuilt(flat.begin(), flat.end());
            expect(rebuilt == lineage.intervals && rebuilt.certified(),
                   "independently built histories compare equal and certify");
        }
    }
    expect(serial_rows > 0U && flat.size() == 300U, "fixture spans five chunks");
    std::size_t windows = 0, prefills = 0;
    for (const auto& item : lineage.intervals) {
        windows += item.producer == ArithmeticProducer::known_window_chunk ? 1U : 0U;
        prefills += item.producer == ArithmeticProducer::prefill_chunk ? 1U : 0U;
    }
    expect(windows == 150U && prefills == 75U, "no window or prefill cut is coalesced");

    // Serial-only summary from sealed chunks plus tail.
    ArithmeticLineage serial;
    for (std::uint64_t p = 0; p < 130U; ++p) {
        serial = strix::prepare_serial_row_lineage(serial, p, 5, 6U + p % 4U); // reductions alternate: no coalescing
    }
    expect(serial.intervals.size() == 130U, "serial rows with changing reductions keep each row");
    expect(strix::arithmetic_lineage_serial_only(serial, 5, 130) && !strix::arithmetic_lineage_serial_only(serial, 4, 130) &&
           !strix::arithmetic_lineage_serial_only(lineage, 9, position),
           "serial-only summary spans sealed chunks and tail");
    auto mixed = strix::prepare_known_window_chunk_lineage(serial, 130, 132, 5, 6, 5);
    expect(!strix::arithmetic_lineage_serial_only(mixed, 5, 132), "a window interval ends serial-only history");
    expect(strix::prepare_known_window_chunk_lineage({}, 7, 9, 11, 22, 33).intervals.empty(),
           "unknown prior history stays unknown");
}

// T2: 131,072 consecutive windows (a 262,144-token horizon at two rows per window).
void long_horizon_scale_and_latency() {
    constexpr std::uint64_t windows = 131072U;
    ArithmeticLineage session;
    ArithmeticLineage lease_base, lease_committed;
    const auto start = std::chrono::steady_clock::now();
    bool ok = true;
    for (std::uint64_t k = 0; k < windows; ++k) {
        lease_base = session; // capture lease base copy
        // Owner R4 commits a two-row prefix: the verifier rewrites the full-owner cut from the base.
        auto full = strix::prepare_known_window_chunk_lineage(session, 2U * k, 2U * k + 4U, 4, 40, 400);
        const auto& tail = std::as_const(full.intervals).back();
        session = strix::prepare_known_window_chunk_lineage(lease_base, tail.begin, tail.begin + 2U,
            tail.numerical_plan_identity, tail.reduction_plan_identity, tail.state_update_identity);
        lease_committed = session;
        ok = ok && strix::arithmetic_lineage_valid(session, 2U * k + 2U) &&
            strix::arithmetic_lineage_matches(session, lease_committed, 2U * k + 2U) &&
            session.intervals.size() == lease_base.intervals.size() + 1U;
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << "lineage scale: " << windows << " windows in " << elapsed << " ms ("
              << elapsed * 1000.0 / static_cast<double>(windows) << " us/window)\n";
    expect(ok, "every window frontier validates and matches its committed copy");
    expect(session.intervals.size() == windows, "131072 windows retain 131072 intervals");
    expect(strix::arithmetic_lineage_valid(session, 2U * windows), "262144-token lineage is valid");
    const auto& history = std::as_const(session.intervals); // read-only access keeps the certificate
    expect(history[0].begin == 0U && history[windows - 1U].end == 2U * windows, "first and last cuts are exact");
    expect(session.intervals.certified() && lease_base.intervals.certified(), "steady state stays certified");
    // O(1) per window is proven above by the certificates and shared chunks; the wall-clock bound
    // only catches gross regressions (an O(n) window would take minutes). Sanitizer and unoptimized
    // builds get a generous bound so loaded or instrumented runners never flake.
    expect(elapsed < kLatencyBoundMs, "131072-window lineage latency gate");
    // One full slow walk agrees with the O(1) digest.
    const auto flat = session.intervals.to_vector();
    expect(session.history_identity == reference_identity(flat), "rolling identity at 131072 equals the flat walk");
}

ArithmeticLineage windows_lineage(std::uint64_t count) {
    ArithmeticLineage lineage;
    for (std::uint64_t k = 0; k < count; ++k)
        lineage = strix::prepare_known_window_chunk_lineage(lineage, 2U * k, 2U * k + 2U, 1U + k % 3U, 2, 3);
    return lineage;
}

// T3: copies share chunks, mutation detaches only the copy, and tampering anywhere is detected.
void cow_isolation_and_tamper_detection() {
    const auto session = windows_lineage(200); // 3 sealed chunks + 8-interval tail
    const auto original = session.intervals.to_vector();
    expect(session.intervals.certified() && strix::arithmetic_lineage_valid(session, 400), "fixture is valid");
    struct Site { std::size_t index; const char* name; };
    for (const Site site : {Site{0, "chunk 0"}, Site{70, "chunk 1"}, Site{199, "tail chunk"}}) {
        auto copy = session;
        expect(copy.intervals == session.intervals, "a copy compares equal before mutation");
        if (site.index == 199U) ++copy.intervals.back().reduction_plan_identity;
        else if (site.index == 0U) ++copy.intervals.front().reduction_plan_identity;
        else ++copy.intervals[site.index].reduction_plan_identity;
        expect(!copy.intervals.certified(), site.name);
        expect(same_items(session.intervals, original) && strix::arithmetic_lineage_valid(session, 400) &&
               session.history_identity == reference_identity(original),
               "mutating a copy leaves the shared original untouched");
        expect(!strix::arithmetic_lineage_valid(copy, 400) && !strix::arithmetic_lineage_matches(copy, session, 400) &&
               copy.intervals != session.intervals,
               "a recipe tamper is detected until the identity is recomputed");
        copy.history_identity = strix::arithmetic_history_identity(copy.intervals);
        auto expected = original;
        ++expected[site.index].reduction_plan_identity;
        expect(copy.history_identity == reference_identity(expected) && strix::arithmetic_lineage_valid(copy, 400) &&
               !strix::arithmetic_lineage_matches(copy, session, 400),
               "a rehashed foreign recipe is a different valid history");
        const auto extended = strix::prepare_known_window_chunk_lineage(copy, 400, 402, 1, 2, 3);
        expected.push_back({400, 402, ArithmeticProducer::known_window_chunk, 1, 2, 3});
        expect(extended.intervals.certified() && same_items(extended.intervals, expected) &&
               extended.history_identity == reference_identity(expected),
               "the next producer append recertifies a rehashed history exactly");
        auto gap = copy;
        gap.intervals[site.index].end -= 1U;
        gap.history_identity = strix::arithmetic_history_identity(gap.intervals);
        expect(!strix::arithmetic_lineage_valid(gap, 400), "a rehashed gap stays invalid");
        bool refused = false;
        try { (void)strix::prepare_known_window_chunk_lineage(gap, 400, 402, 1, 2, 3); }
        catch (const std::invalid_argument&) { refused = true; }
        expect(refused, "a producer refuses to extend a rehashed gap");
    }
    {
        // Forks append independently; neither sees the other's tail.
        auto a = strix::prepare_known_window_chunk_lineage(session, 400, 402, 7, 8, 9);
        auto b = strix::prepare_known_window_chunk_lineage(session, 400, 404, 7, 8, 9);
        expect(std::as_const(a.intervals).back().end == 402U && std::as_const(b.intervals).back().end == 404U && session.intervals.size() == 200U &&
               strix::arithmetic_lineage_valid(a, 402) && strix::arithmetic_lineage_valid(b, 404) &&
               strix::arithmetic_lineage_valid(session, 400), "forked tails are isolated");
    }
    {
        // A read through mutable access withdraws the certificate but stays valid; the next append recertifies.
        auto touched = session;
        const auto end = touched.intervals[150].end;
        expect(end == 302U && !touched.intervals.certified() && strix::arithmetic_lineage_valid(touched, 400),
               "untampered mutable access stays valid through the slow walk");
        const auto next = strix::prepare_known_window_chunk_lineage(touched, 400, 402, 1, 2, 3);
        expect(next.intervals.certified() && strix::arithmetic_lineage_valid(next, 402), "append recertifies");
    }
    {
        // Insertion and initializer-list fixtures validate through the same rules.
        auto inserted = session;
        inserted.intervals.insert(inserted.intervals.begin(), {0, 1, ArithmeticProducer::serial_row, 1, 1, 1});
        inserted.history_identity = strix::arithmetic_history_identity(inserted.intervals);
        expect(inserted.intervals.size() == 201U && !strix::arithmetic_lineage_valid(inserted, 400),
               "an inserted overlapping interval is invalid");
        ArithmeticLineage fixture;
        fixture.intervals = {{0, 2, ArithmeticProducer::prefill_chunk, 1, 2, 3}, {2, 3, ArithmeticProducer::serial_row, 4, 5, 4}};
        fixture.history_identity = strix::arithmetic_history_identity(fixture.intervals);
        expect(strix::arithmetic_lineage_valid(fixture, 3) && fixture.intervals.certified(), "initializer fixture validates");
        fixture.intervals.resize(1);
        expect(fixture.intervals.size() == 1U && fixture.intervals.back().end == 2U, "resize truncates");
        fixture.intervals.clear();
        expect(fixture.intervals.empty() && fixture.intervals.capacity() == 0U, "clear releases chunks");
    }
}

// T4: context-scaled automatic history bound, explicit ceiling, and O(1) capture lease charge.
void history_bound_and_memory_charge() {
    strix::ModelContract m;
    m.max_position_embeddings = 262144U;
    m.hidden_size = 2048U;
    m.hc_count = 4U;
    m.vocab_size = 248320U;
    using strix::mtp_payload::history_intervals;
    expect(history_intervals(m, 8192U, 8192U, true) == 8192U, "automatic history at 8K context keeps 8192");
    expect(history_intervals(m, 32768U, 8192U, true) == 32768U, "automatic history follows 32K context");
    expect(history_intervals(m, 262144U, 8192U, true) == 262144U, "automatic history follows 256K context");
    expect(history_intervals(m, 262144U, 64U, false) == 64U, "explicit history stays a hard ceiling");
    expect(history_intervals(m, 262144U, 8192U, false) == 8192U, "explicit 8192 stays 8192");
    expect(history_intervals(m, 0U, 8192U, true) == 8192U && history_intervals(m, 262145U, 8192U, true) == 8192U,
           "invalid capacities keep the declared bound for the owner's refusal");
    expect(history_intervals(m, 1024U, 8192U, true) == 8192U, "automatic history never shrinks below the declared bound");

    using strix::mtp_payload::window_capture;
    expect(window_capture(m, 8U, 8192U, 1000U) == window_capture(m, 8U, 262144U, 1000U),
           "capture lease charge is independent of history length");
    bool refused = false;
    try { (void)window_capture(m, 8U, 0U, 1000U); } catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "zero history still refuses");
    // Per-slot lineage charge with three owners and four capture pools each (HTTP slot accounting).
    const auto slot_lineage = [](std::uint64_t history) {
        return strix::mtp_payload::session_lineage_spine_bytes(history) +
            3U * 4U * strix::mtp_payload::window_capture_lineage_lease_bytes;
    };
    const auto legacy = [](std::uint64_t history) { return 3U * 4U * history * 2U * sizeof(ArithmeticRowInterval); };
    const auto growth = slot_lineage(history_intervals(m, 262144U, 8192U, true)) - slot_lineage(8192U);
    expect(growth < (20ULL << 20U), "256K slot lineage charge stays < 20 MiB above the 8K baseline");
    expect(legacy(262144U) - legacy(8192U) > (270ULL << 20U), "legacy per-pool history charge grew by > 270 MiB (292.6 MB)");
    std::cout << "slot lineage charge: 8K=" << slot_lineage(8192U) << " B, 256K=" << slot_lineage(262144U)
              << " B (legacy 256K=" << legacy(262144U) << " B)\n";
}
// Moves leave the source empty, so later queries on it are defined (like std::vector).
void moved_from_log_is_empty() {
    const auto reference = windows_lineage(200); // sealed chunks plus a tail
    const auto empty_digest = ArithmeticIntervalLog{}.digest();
    auto check_empty = [&](const ArithmeticIntervalLog& log, const char* what) {
        const auto d = log.digest();
        expect(log.empty() && log.size() == 0U && log.capacity() == 0U && !log.certified() &&
                   log.begin() == log.end() && log.to_vector().empty() && log == ArithmeticIntervalLog{} &&
                   d.prefix_hash == empty_digest.prefix_hash && !d.well_formed,
               what);
    };
    {
        auto source = reference;
        ArithmeticLineage target{std::move(source)};
        check_empty(source.intervals, "move construction leaves the source empty");
        expect(target.intervals == reference.intervals && target.intervals.certified(),
               "move construction transfers the history");
        source.intervals.push_back(reference.intervals[0]);
        expect(source.intervals.size() == 1U, "a moved-from log is reusable");
    }
    {
        auto source = reference;
        ArithmeticLineage target = windows_lineage(3);
        target = std::move(source);
        check_empty(source.intervals, "move assignment leaves the source empty");
        expect(target.intervals == reference.intervals && strix::arithmetic_lineage_valid(target, 400),
               "move assignment transfers the history");
        auto& alias = target.intervals;
        target.intervals = std::move(alias);
        expect(target.intervals == reference.intervals, "self move assignment keeps the history");
    }
}
} // namespace

int main() {
    try {
        exact_chunk_cuts_and_rolling_identity();
        long_horizon_scale_and_latency();
        cow_isolation_and_tamper_detection();
        history_bound_and_memory_charge();
        moved_from_log_is_empty();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    if (failures) return EXIT_FAILURE;
    std::cout << "arithmetic lineage scale tests passed\n";
    return EXIT_SUCCESS;
}
