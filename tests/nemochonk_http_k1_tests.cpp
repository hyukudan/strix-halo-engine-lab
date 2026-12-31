#include "models/nemochonk/nano_multislot_mtp.hpp"
#include "strix/models/nemochonk/nano_launch_defaults.hpp"
#include "strix/serve/cohort_ngram_adapter.hpp"

#include <array>
#include <span>
#include <stdexcept>
#include <string>

namespace {
using namespace strix::nemochonk::nano_serve::k1;
namespace launch = strix::nemochonk::nano_launch;

void check(bool ok, const char* what, std::size_t slot) {
    if (!ok) throw std::runtime_error(std::string(what) + " at slot " + std::to_string(slot));
}

struct Case {
    Source source;
    Id draft;
    std::array<Id, 2> target;
    unsigned keep;
    Status end;
    Restore restore;
};

constexpr Id eos = 99;
constexpr Case cases[]{
    {Source::mtp, 20, {20, 21}, 2, Status::running, Restore::none},
    {Source::mtp, 20, {31, 32}, 1, Status::running, Restore::after_anchor},
    {Source::copy, 42, {42, 43}, 2, Status::running, Restore::none},
    {Source::copy, 43, {51, 52}, 1, Status::running, Restore::after_anchor},
    {Source::mtp, eos, {eos, 61}, 1, Status::stop, Restore::after_anchor},
    {Source::copy, 45, {45, 71}, 0, Status::cancelled, Restore::before_anchor},
    {Source::none, 0, {81, 82}, 1, Status::length, Restore::none},
    {Source::none, 0, {91, 92}, 1, Status::context, Restore::none},
};
} // namespace

int main() {
    constexpr auto slots = std::size(cases);
    static_assert(launch::mtp_defaults("fast", slots, false, false, 0).depth_if_loaded == 1);
    static_assert(!launch::mtp_defaults("exact", slots, false, false, 0).discover);
    bool refused = false;
    try {
        launch::validate_drafts("exact", slots, 1);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "exact row cap", slots);

    // Multislot HTTP K=1 is supported via NanoCohortBackend and defaults on for single-device HIP turbo.
    static_assert(launch::http_mtp_eligible("turbo", 2, false, true));
    static_assert(launch::http_multislot_k1_supported);
    static_assert(launch::http_k1_default(true, "turbo", 2, false, false));
    static_assert(launch::http_k1_default(true, "turbo", 4, false, false));
    static_assert(!launch::http_k1_default(true, "turbo", 5, false, false));
    static_assert(!launch::http_k1_default(true, "turbo", 8, false, false));
    static_assert(!launch::http_k1_default(true, "exact", 2, false, false));
    static_assert(!launch::http_k1_default(true, "fast", 2, false, false));
    static_assert(!launch::http_k1_default(true, "turbo", 2, true, false));
    static_assert(!launch::http_k1_default(true, "turbo", 2, false, true));
    static_assert(!launch::http_k1_default(false, "turbo", 2, false, false));
    launch::validate_http_mtp(1, true);
    launch::validate_http_mtp(2, false);
    launch::validate_http_mtp(2, true);

    // Align the match length for this fixture. The scheduler includes pending,
    // while the KV-aligned ring ends immediately before it.
    strix::serve::CohortNgramAdapter cohort(slots, 64, strix::lookup::history_copy_anchor);
    std::array<strix::lookup::HistoryCopyRing, slots> rings{};
    std::array<Lane, slots> lanes{};
    for (Id s = 0; s < slots; ++s) {
        const Id prompt[]{0,1,2,3,4,5,6,7,40+s,43,44,0,1,2,3,4,5,6};
        rings[s].append(prompt);
        const Id pending = s == 0 || s == 1 || s == 4 ? 8U : 7U;
        lanes[s] = {Status::running, rings[s].size, pending, s == 6 ? 1U : 5U};
        cohort.admit(s, prompt);
        cohort.append(s, {&lanes[s].pending, 1});
    }

    constexpr std::size_t order[]{5, 1, 7, 0, 3, 6, 4, 2};
    const auto batch = cohort.plan(order);
    check(batch && batch->count == slots && batch->verify_rows == 13, "copy plan", slots);
    unsigned rows = 0;
    for (std::size_t i = 0; i < slots; ++i) {
        const auto s = order[i];
        const auto& hint = batch->lanes[i];
        const auto& expected = cases[s];
        const auto start = lanes[s];
        auto& ring = rings[s];
        check(hint.slot == s && hint.draft == cohort.propose(s), "scheduler order", s);
        if (start.pending == 7) check(hint.draft == 40 + s, "lane-local hit", s);
        else check(!hint.draft, "unexpected hit", s);

        // Copy offsets are advisory. Repack after MTP fallback and both caps.
        const auto context = s == 7 ? start.position + 1 : 64U;
        const auto round = plan(start, context, 100, s == 4 ? eos : 20U, hint.draft ? &ring : nullptr);
        check(round.source == expected.source && round.draft == expected.draft, "proposal", s);
        rows += round.rows();
        const auto result = resolve(round, expected.target, eos, {}, s == 5);
        check(result.keep == expected.keep && result.restore == expected.restore &&
              result.accept_mask() == (expected.keep == 2), "rollback", s);
        const auto emitted = std::span(result.output).first(result.keep);
        check(std::equal(emitted.begin(), emitted.end(), expected.target.begin()), "output", s);
        lanes[s] = result.next;
        check(result.next.status == expected.end && result.next.position == start.position + expected.keep &&
              result.next.remaining == start.remaining - expected.keep &&
              result.next.pending == (emitted.empty() ? start.pending : emitted.back()), "lane state", s);

        commit_history(ring, round, result);
        cohort.append(s, emitted);
        check(ring.size == result.next.position, "history length", s);
        if (result.keep) check(ring.at(start.position) == start.pending, "anchor", s);
        if (result.keep == 2) check(ring.at(start.position + 1) == round.draft, "accepted draft", s);
    }
    check(rows == 14, "verify rows", slots);
    check(cohort.propose(5) == 45, "cancel changed history", 5);
    cohort.evict(5);
    cohort.admit(5);
    check(!cohort.propose(5), "stale history on reuse", 5);

    constexpr std::size_t active[]{3, 2, 1, 0};
    const auto next = cohort.plan(active);
    check(next && next->count == 4 && next->verify_rows == 5, "second plan", slots);
    for (const auto s : active) {
        const auto round = plan(lanes[s], 64, 100, 20, &rings[s]);
        const auto hint = cohort.propose(s);
        if (s == 2) check(hint == 44 && round.source == Source::copy && round.draft == *hint, "continuation", s);
        else check(!hint && round.source == Source::mtp, "discarded history", s);
    }
}
