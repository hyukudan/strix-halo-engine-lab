#include "strix/spec/lookup/history_copy.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"
#ifdef STRIX_HISTORY_COPY_NATIVE_TEST
#include "strix/spec/mtp/hip_mtp_history_copy.hpp"
#endif

#include <array>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace strix::lookup;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

HistoryCopyProposal host_proposal(const HistoryCopyRing& history, std::uint32_t pending, std::uint32_t room,
    std::span<const std::uint32_t> stops = {}) {
    auto proposal = propose_history_copy(history, pending, room);
    proposal.stop_at(stops);
    return proposal;
}

// The probe rule in the form of the former one-block device pass: newest = the largest matching source over every
// source, rows = the minimum over every matching source of its agreement with the newest (at most room, max_draft).
HistoryCopyProposal reduction_proposal(const HistoryCopyRing& history, std::uint32_t pending, std::uint32_t room) {
    const HistoryCopyQuery query{history, pending};
    HistoryCopyProposal proposal;
    std::uint32_t newest = 0;
    for (std::uint32_t source = 0; source < query.sources(); ++source)
        if (query.matches(source)) newest = std::max(newest, source + 1U);
    if (!newest) return proposal;
    auto rows = std::min(room, max_draft);
    for (std::uint32_t source = 0; source < query.sources(); ++source)
        if (query.matches(source)) rows = std::min(rows, query.agrees(source, newest - 1U, std::min(room, max_draft)));
    query.copy(newest - 1U, rows, proposal);
    return proposal;
}

// The shared host probe equals the reduction over small-alphabet histories (many anchors, partial consensus) and
// wrapped rings, for every room 0..9.
void check_host_equals_reduction() {
    std::mt19937 random(7U);
    std::uint64_t hits = 0, partial = 0;
    for (std::uint32_t trial = 0; trial < 400U; ++trial) {
        HistoryCopyRing history;
        const auto length = 16U + static_cast<std::uint32_t>(random() % (trial % 4U == 0U ? 2600U : 300U));
        const auto alphabet = 2U + trial % 3U;
        for (std::uint32_t i = 0; i < length; ++i) history.append(static_cast<std::uint32_t>(random() % alphabet));
        const auto pending = static_cast<std::uint32_t>(random() % alphabet);
        for (std::uint32_t room = 0; room < 10U; ++room) {
            const auto host = propose_history_copy(history, pending, room);
            const auto reduced = reduction_proposal(history, pending, room);
            require(host.count == reduced.count &&
                std::ranges::equal(std::span(host.tokens).first(host.count), std::span(reduced.tokens).first(reduced.count)),
                "host probe equals the reduction rule");
            hits += host.count != 0U;
            partial += host.count != 0U && host.count < std::min(room, max_draft);
        }
    }
    require(hits && partial, "the corpus exercises hits and partial consensus");
}

void check(std::span<const std::uint32_t> prompt, std::uint32_t pending, std::uint32_t room,
    std::span<const std::uint32_t> expected, std::span<const std::uint32_t> stops = {}) {
    HistoryCopyRing history;
    history.append(prompt);
    const auto host = host_proposal(history, pending, room, stops);
    require(std::ranges::equal(std::span(host.tokens).first(host.count), expected), "host proposal");
#ifdef STRIX_HISTORY_COPY_NATIVE_TEST
    strix::HipMtpHistoryCopy device(prompt);
    const auto gpu = device.propose(pending, room, stops, false);
    require(std::ranges::equal(std::span(gpu.tokens).first(gpu.count), expected), "device proposal");
    device.cancel();
    const auto retry = device.propose(pending, room, stops, false);
    require(std::ranges::equal(std::span(retry.tokens).first(retry.count), expected), "device retry at cancelled frontier");
#endif
}

void check_lookup() {
    constexpr std::array anchor{1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
    constexpr std::array suffix{9U, 10U, 11U, 12U, 13U, 14U, 15U, 16U};
    std::vector<std::uint32_t> history(anchor.begin(), anchor.end());
    history.insert(history.end(), suffix.begin(), suffix.end());
    history.insert(history.end(), anchor.begin(), anchor.end() - 1);
    check(history, 8U, 42U, std::span(suffix).first(max_draft));
    check(history, 8U, 1U, std::span(suffix).first(1));
    check(history, 8U, 0U, {});
    check(history, 18U, 4U, {});
    check(std::span(history).last(12), 8U, 4U, {});
    check(history, 8U, 4U, std::span(suffix).first(2), std::array{10U});
    auto collision = history;
    collision[0] = 90U; // same last-token lookup key, different 8-token anchor
    check(collision, 8U, 4U, {});
    auto disagree = history;
    std::array second{9U, 91U};
    disagree.insert(disagree.begin(), second.begin(), second.end());
    disagree.insert(disagree.begin(), anchor.begin(), anchor.end());
    check(disagree, 8U, 4U, std::span(suffix).first(1));
    disagree[8] = 99U;
    check(disagree, 8U, 4U, {});

    HistoryCopyRing ring;
    ring.append(history);
    for (std::uint32_t i = 0; i < history_copy_capacity - 10U; ++i) ring.append(100U);
    for (const auto token : history) ring.append(token);
    const auto wrapped = host_proposal(ring, 8U, 4U);
    require(ring.size == history_copy_capacity && ring.first != 0U &&
        std::ranges::equal(std::span(wrapped.tokens).first(wrapped.count), std::span(suffix).first(4)), "wrapped ring");
    std::vector<std::uint32_t> expired(history);
    expired.resize(history_copy_capacity + history.size(), 100U);
    expired.insert(expired.end(), anchor.begin(), anchor.end() - 1);
    check(expired, 8U, 4U, {});
}

void check_continuations() {
    constexpr std::array anchor{1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
    constexpr std::array tail{21U, 22U, 23U, 24U, 25U};
    for (unsigned k = 1; k <= tail.size(); ++k) {
        for (unsigned available = 0; available <= k; ++available) {
            HistoryCopyRing ring;
            // The first continuation starts in the last physical slot.
            for (unsigned i = 0; i < history_copy_capacity - anchor.size() - 1U; ++i)
                ring.append(0U);
            ring.append(anchor);
            ring.append(std::span(tail).first(available));
            ring.append(std::span(anchor).first(7));
            require(!host_proposal(ring, 99U, k).count, "anchor miss");
            const auto draft = host_proposal(ring, 8U, k);
            require(draft.count == available &&
                std::equal(draft.tokens, draft.tokens + draft.count, tail.begin()), "wrapped source EOF");
            if (available != k) continue;

            for (unsigned reject = 0; reject < k; ++reject) {
                auto target = tail;
                target[reject] = 99U;
                const auto accepted = strix::spec::greedy_matching_prefix(
                    std::span(draft.tokens).first(k), target);
                auto committed = ring;
                committed.append(8U);
                committed.append(std::span(draft.tokens).first(accepted));
                require(accepted == reject && committed.first == ring.first + 1U + reject &&
                    committed.at(committed.size - 1U) == (reject ? tail[reject - 1U] : 8U),
                    "rejected suffix and pending correction stay outside history");
            }
        }
    }
}

void check_seed(std::uint32_t seed) {
    std::mt19937 random(seed);
    std::array<std::uint32_t, 24> cell{};
    for (auto& token : cell) token = static_cast<std::uint32_t>(random()) | 1U;
    std::vector<std::uint32_t> route;
    for (std::size_t i = 0; i < 10; ++i) route.insert(route.end(), cell.begin(), cell.end());
    const std::uint32_t eos = 0;
    route[167] ^= 2U;
    route[237] = eos;

    for (const auto room : {1U, 3U, 7U}) {
        HistoryCopyRing history;
        HistoryCopyLedger ledger;
        const auto prompt = std::span(route).first(32);
        history.append(prompt);
#ifdef STRIX_HISTORY_COPY_NATIVE_TEST
        strix::HipMtpHistoryCopy device(prompt);
#endif
        const auto expected = std::span(route).subspan(33, 205);
        std::vector<std::uint32_t> emitted;
        std::size_t neural = 0;
        while (emitted.size() < expected.size()) {
            const auto offset = emitted.size();
            const auto pending = route[32 + offset];
            const auto truth = expected.subspan(offset);
            const auto stops = std::span(&eos, 1);
            const auto limit = static_cast<std::uint32_t>(std::min<std::size_t>(room, truth.size() - 1U));
            HistoryCopyProposal copy;
            if (ledger.may_probe({history, pending}, limit, false)) {
                copy = host_proposal(history, pending, limit, stops);
                ledger.proposed(copy.count, 0.0);
            }
            const auto picks = std::span(copy.tokens).first(copy.count);
#ifdef STRIX_HISTORY_COPY_NATIVE_TEST
            const auto native = device.propose(pending, limit, stops, false);
            require(std::ranges::equal(picks, std::span(native.tokens).first(native.count)), "seeded device continuation");
#endif
            if (picks.empty()) ++neural;
            const auto rows = strix::spec::greedy_verified_rows(picks, truth, truth.size(), stops);
            const auto output = truth.first(rows);
            const auto accepted = strix::spec::greedy_matching_prefix(picks, output.first(rows - 1U));
            ledger.finish(history, pending, output, copy.count, static_cast<std::uint32_t>(accepted));
#ifdef STRIX_HISTORY_COPY_NATIVE_TEST
            device.finish(pending, output, copy.count, static_cast<std::uint32_t>(accepted));
#endif
            emitted.insert(emitted.end(), output.begin(), output.end());
        }
        const auto& stats = ledger.stats();
#ifdef STRIX_HISTORY_COPY_NATIVE_TEST
        require(device.stats().hits == stats.hits && device.stats().probes == stats.probes &&
            device.stats().accepted == stats.accepted, "seeded device ledger");
#endif
        require(std::ranges::equal(emitted, expected) && emitted.back() == eos, "seeded greedy identity and EOS");
        require(stats.hits && stats.hits < stats.probes && stats.accepted < stats.proposed && neural &&
            neural + stats.hits < expected.size(), "seeded hit skips neural, miss drafts, and rejection occurs");
        require(history.at(history.size - 1U) == route[236], "EOS remains pending");
        std::cout << "seed=" << seed << " room=" << room << " hits=" << stats.hits
                  << " misses=" << stats.probes - stats.hits << " accepted=" << stats.accepted
                  << " proposed=" << stats.proposed << '\n';
    }
}

void check_admission_and_cancel() {
    using Mode = HistoryCopyMode;
    using Admission = HistoryCopyAdmission;
    require(parse_history_copy_mode("") == Mode::off && parse_history_copy_mode("off") == Mode::off &&
        parse_history_copy_mode("gpu") == Mode::gpu, "mode parser");
    require(history_copy_default == Mode::off, "greedy lookup draft defaults off (opt-in STRIX_MTP_HISTORY_COPY=gpu)");
    require(resolve_history_copy(Mode::off, true, true) == Admission::off, "explicit off");
    require(resolve_history_copy(Mode::gpu, true, true) == Admission::gpu, "explicit gpu admitted on an eligible route");
    require(resolve_history_copy(Mode::gpu, false, true) == Admission::tier, "a declining tier (EXACT, QUALITY)");
    require(resolve_history_copy(Mode::gpu, true, false) == Admission::route, "prefix window required");
    require(resolve_history_copy(Mode::gpu, true, true, false) == Admission::selection, "greedy only");
    require(resolve_history_copy(Mode::gpu, true, true, true, false) == Admission::controller, "ordinary controller only");
    require(resolve_history_copy(Mode::gpu, true, true) == Admission::gpu, "explicit eligible route");

    HistoryCopyRing history;
    HistoryCopyLedger ledger;
    history.append(std::array{4U, 5U, 6U});
    require(!ledger.may_probe({history, 7U}, 0U, false) &&
        !ledger.may_probe({history, 7U}, 1U, true) &&
        !ledger.may_probe({history, 7U}, 1U, false), "room, priority and short history");
    ledger.proposed(2U, 0.1);
    ledger.finish(history, 7U, {}, 2U, 2U);
    ledger.cancel();
    require(history.size == 3U && history.at(2U) == 6U && ledger.stats().accepted == 0U &&
        ledger.stats().cancelled == 1U, "cancellation leaves committed state and is idempotent");
    ledger.proposed(2U, 0.1);
    ledger.finish(history, 7U, std::array{99U}, 2U, 0U);
    require(history.size == 4U && history.at(3U) == 7U && ledger.stats().verified == 2U &&
        ledger.stats().accepted == 0U, "rejected proposal does not enter history");
}
} // namespace

int main() try {
    check_continuations();
    check_lookup();
    check_host_equals_reduction();
    check_admission_and_cancel();
    for (const auto seed : {1U, 17U, 42U, 99U}) check_seed(seed);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
