// Host contract for bounded post-mix tap storage and its committed suffix.
#include "strix/spec/dflash/post_mix_ledger.hpp"
#include "strix/spec/target_tap.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {
using strix::spec::dflash::post_mix_tap_ring;
using Ledger = strix::spec::dflash::PostMixTapLedger;
using Capture = Ledger::Capture;

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void geometry() {
    static_assert(post_mix_tap_ring(1U << 20U, 2048U, 8U) == 4096U);
    static_assert(post_mix_tap_ring(1U << 18U, 2048U, 16U) == 4096U);
    static_assert(post_mix_tap_ring(4096U, 2048U, 8U) == 0U);
    static_assert(post_mix_tap_ring(4097U, 2048U, 8U) == 4096U);
    static_assert(post_mix_tap_ring(1024U, 0U, 8U) == 0U);
    static_assert(post_mix_tap_ring(1024U, 32U, 0U) == 0U);
    static_assert(post_mix_tap_ring(128U, 24U, 8U) == 32U);
    static_assert(post_mix_tap_ring(UINT32_MAX, UINT32_MAX - 1U, 8U) == 0U);
    static_assert(post_mix_tap_ring(UINT32_MAX, 1U << 31U, 8U) == 0U);
    static_assert(post_mix_tap_ring(UINT32_MAX, (1U << 31U) - 8U, 8U) == 1U << 31U);
    for (const auto slots : {7U, 128U}) {
        bool refused = false;
        try { Ledger invalid(1U, 64U, slots); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "invalid ring accepted");
    }
    Ledger strict(2U, 1024U, 16U);
    check(!strict.commit_through(0U), "full-context drafter accepted a bounded history");
    check(strict.capture(0U, 0U) == Capture::restart, "new request did not reopen the ledger");
    check(!strict.commit_through(0U, 17U), "oversized window");
    strict.begin_sequence();
    check(!strict.commit_through(1025U, 8U), "logical capacity exceeded");
}

void prompt_suffix() {
    constexpr unsigned slots = 4096U, window = 2048U;
    for (const unsigned end : {8192U, 16384U, 262143U, 1048575U, 1048576U}) {
        Ledger ledger(5U, 1048576U, slots);
        for (unsigned layer = 0U; layer < 5U; ++layer) {
            const auto first = ledger.capture(layer, 0U);
            check(first == (layer ? Capture::ignore : Capture::store), "retired marker wrote through an alias");
            for (auto p = end - window; p < end; ++p)
                check(ledger.capture(layer, p) == Capture::store, "lost a live prompt tap");
            check(ledger.pending_rows() <= slots, "pending masks span the full prompt");
        }
        check(!ledger.complete(0U) && ledger.complete(end - 1U), "overwritten row marked complete");
        check(ledger.commit_through(end, window) && ledger.serves(end, window), "incomplete suffix");
        check(ledger.base() == end - window && ledger.pending_rows() == 0U, "wrong visible suffix");
        ledger.begin_sequence();
        check(ledger.commit_through(end, window) && !ledger.serves(end, window) && ledger.awaiting_store(),
              "stale restored prefix");
        check(ledger.capture(1U, end - 1U) == Capture::restart && !ledger.awaiting_store(),
              "failure word must clear on first new store");
    }
}

void rotating_plane() {
    namespace tap = strix::spec::target_tap;
    constexpr unsigned window = 24U, slots = 32U, width = 3U, depth = 8U;
    constexpr std::array layers{0U, 2U, 4U};
    const auto contract = strix::spec::TargetTapContract::post_mix_stream0(width, 1U, layers);
    const auto pitch = contract.tap_width();
    Ledger ledger(3U, 4096U, slots);
    std::vector<std::uint16_t> ring(slots * pitch), flat(4096U * pitch);
    unsigned failure = 0U, end = 0U;
    const auto generation = ledger.generation();
    for (unsigned step = 0U; step < 400U; ++step) {
        for (unsigned layer = 0U; layer < layers.size(); ++layer) {
            std::array<std::uint16_t, width * depth> source{};
            for (unsigned row = 0U; row < depth; ++row) {
                check(ledger.capture(layer, end + row) == Capture::store, "live tap silently dropped");
                for (unsigned j = 0U; j < width; ++j)
                    source[row * width + j] = static_cast<std::uint16_t>(step * 72U + layer * 24U + row * width + j);
            }
            for (const auto count : {slots, 0U}) {
                const auto op = tap::copy_post_mix_stream0(contract, 5U, layers[layer], source.data(), depth,
                                                            count ? ring.data() : flat.data(), end, count, &failure);
                for (std::size_t i = 0U; i < op.elements; ++i) op.copy(i);
            }
        }
        // Verify all possible prefixes, including abandonment and a complete pass.
        end += step % (depth + 1U);
        check(ledger.commit_through(end, window) && ledger.serves(end, window), "rejection lost the live window");
        check(ledger.generation() == generation && !ledger.complete(end), "rotation invalidated a projection");
        const auto first = end > window ? end - window : 0U;
        const auto spans = strix::attn::cache_rows::slot_spans({pitch, slots}, first, end);
        auto logical = std::uint64_t{first};
        for (unsigned i = 0U; i < spans.count; ++i) {
            const auto [slot, rows] = spans.span[i];
            const auto* begin = ring.data() + slot * pitch;
            check(std::equal(begin, begin + rows * pitch, flat.data() + logical * pitch), "stale or reordered BF16");
            logical += rows;
        }
        check(logical == end && !failure, "wrong projection range");
    }
    // A speculative write well beyond the declared block may retire even *committed* rows. Rejecting that
    // write must not make those overwritten rows available. Rewind below the floor, then rebuild the window.
    check(ledger.capture(1U, end + slots) == Capture::store && !ledger.serves(end, window), "alias still live");
    check(ledger.commit_through(end, window) && !ledger.serves(end, window), "rejected tail resurrected an alias");
    end -= slots;
    check(ledger.commit_through(end, window) && ledger.base() == end, "rewind past retired history");
    for (unsigned layer = 0U; layer < layers.size(); ++layer)
        for (auto p = end; p < end + window; ++p) (void)ledger.capture(layer, p);
    end += window;
    check(ledger.commit_through(end, window) && ledger.serves(end, window), "did not recover");
    (void)ledger.capture(0U, end);
    check(ledger.commit_through(end + 1U, window) && !ledger.serves(end + 1U, window), "partial mask reused");
}
}  // namespace

int main() {
    strix::spec::dflash::PostMixProducerFence<int> fence(7);
    std::vector<int> waits;
    for (const int writer : {7, 3, 3, 2, 2, 7})
        fence.order_writer(writer, [&](int prior) { waits.push_back(prior); });
    check(waits == std::vector<int>{7, 3, 2}, "ring writes missing a stream edge");
    // Failure-word ownership transfers only once the wait succeeds. A cancelled request can
    // start a new one on a different writer even if the previous request had no reader.
    bool failed = false;
    try {
        fence.order_writer(4, [](int) { throw std::runtime_error("event failure"); });
    } catch (const std::runtime_error&) {
        failed = true;
    }
    check(failed, "event failure swallowed");
    waits.clear();
    for (const int writer : {4, 4, 6, 6, 4})
        fence.order_writer(writer, [&](int prior) { waits.push_back(prior); });
    check(waits == std::vector<int>{7, 4, 6}, "lost failure-word clear or redundant stream edge");
    geometry();
    prompt_suffix();
    rotating_plane();
}
