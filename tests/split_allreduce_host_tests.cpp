#include "strix/dist/split_allreduce_hip.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void fail_check(const char* expr, int line) {
    std::fprintf(stderr, "CHECK FAILED at line %d: %s\n", line, expr);
    ++g_failures;
}

#define CHECK(expr)               \
    do {                          \
        if (!(expr)) {            \
            fail_check(#expr, __LINE__); \
        }                         \
    } while (false)

struct FakeIdentity {
    std::uint64_t req = 0;
};

struct FakeEvent {
    enum class Kind { expect_next, start, finish, cancel } kind;
    std::size_t offset = 0;
    std::size_t bytes = 0;
    std::uint64_t req = 0;
};

struct FakeDirect {
    const std::byte* tx_base = nullptr;
    std::byte* rx_base = nullptr;
    int in_flight = 0;
    int cancel_calls = 0;
    bool throw_on_start = false;
    bool throw_on_finish = false;
    std::string fail_msg;
    std::string last_cancel_reason;
    std::vector<FakeEvent> log;

    void expect_next(std::size_t bytes, unsigned rings) {
        CHECK(rings == 0U);
        log.push_back(FakeEvent{FakeEvent::Kind::expect_next, 0U, bytes, 0U});
    }

    void start(int /*stream*/, const void* local, std::size_t bytes, const FakeIdentity& id) {
        CHECK(in_flight == 0);
        if (throw_on_start) {
            throw std::runtime_error("simulated start failure");
        }
        ++in_flight;
        const auto off = static_cast<std::size_t>(static_cast<const std::byte*>(local) - tx_base);
        log.push_back(FakeEvent{FakeEvent::Kind::start, off, bytes, id.req});
    }

    void finish(int /*stream*/, void* remote) {
        CHECK(in_flight == 1);
        if (throw_on_finish) {
            --in_flight;
            throw std::runtime_error("simulated finish failure");
        }
        --in_flight;
        const auto off = static_cast<std::size_t>(static_cast<std::byte*>(remote) - rx_base);
        log.push_back(FakeEvent{FakeEvent::Kind::finish, off, 0U, 0U});
    }

    bool signal_cancel(const char* reason) noexcept {
        ++cancel_calls;
        last_cancel_reason = reason ? reason : "";
        log.push_back(FakeEvent{FakeEvent::Kind::cancel, 0U, 0U, 0U});
        return true;
    }

    [[nodiscard]] std::string failure() const { return fail_msg; }
};

void check_partition(const strix::dist::SplitAllReducePlan& plan,
                     std::size_t payload_bytes,
                     std::size_t max_chunk,
                     std::size_t expected_chunks) {
    CHECK(plan.valid());
    CHECK(plan.chunk_count() == expected_chunks);
    std::size_t off = 0U;
    std::size_t min_len = payload_bytes;
    std::size_t max_len = 0U;
    for (std::size_t i = 0U; i < plan.chunk_count(); ++i) {
        const auto& c = plan.chunk(i);
        CHECK(c.offset == off);
        CHECK(c.bytes > 0U);
        CHECK(c.bytes <= max_chunk);
        off += c.bytes;
        if (c.bytes < min_len) min_len = c.bytes;
        if (c.bytes > max_len) max_len = c.bytes;
    }
    CHECK(off == payload_bytes);
    CHECK(max_len - min_len <= plan.alignment);
}

void test_chunk_splitting_6_34mb() {
    constexpr std::size_t kMixerBytes = 6'340'608U;  // T=2048 mixer/dense join

    // Ring 1024 (~2 MiB cap) -> 4 equal chunks of 1,585,152 bytes each
    {
        constexpr std::size_t kRing1024 = 2'097'152U;
        const auto p = strix::dist::plan_equal_chunks(kMixerBytes, kRing1024, 4U);
        check_partition(p, kMixerBytes, kRing1024, 4U);
        for (const auto& c : p.chunks) CHECK(c.bytes == 1'585'152U);
    }

    // Ring 2048 (~4 MiB cap) -> 2 equal chunks of 3,170,304 bytes each
    {
        constexpr std::size_t kRing2048 = 4'194'304U;
        const auto p = strix::dist::plan_equal_chunks(kMixerBytes, kRing2048, 4U);
        check_partition(p, kMixerBytes, kRing2048, 2U);
        for (const auto& c : p.chunks) CHECK(c.bytes == 3'170'304U);
    }

    // Ring 4096 (~8 MiB cap) -> 1 chunk of 6,340,608 bytes
    {
        constexpr std::size_t kRing4096 = 8'388'608U;
        const auto p = strix::dist::plan_equal_chunks(kMixerBytes, kRing4096, 4U);
        check_partition(p, kMixerBytes, kRing4096, 1U);
        CHECK(p.chunk(0U).bytes == kMixerBytes);
    }

    // Ring 1024 with slightly smaller usable cap (e.g. 2,084,864 after header reserve)
    {
        constexpr std::size_t kRing1024Usable = 2'084'864U;
        const auto p = strix::dist::plan_equal_chunks(kMixerBytes, kRing1024Usable, 4U);
        check_partition(p, kMixerBytes, kRing1024Usable, 4U);
        for (const auto& c : p.chunks) CHECK(c.bytes == 1'585'152U);
    }
}

void test_invalid_and_zero_sizes() {
    CHECK(!strix::dist::plan_equal_chunks(0U, 4096U).valid());
    CHECK(!strix::dist::plan_equal_chunks(4096U, 0U).valid());
    CHECK(!strix::dist::plan_equal_chunks(0U, 0U).valid());

    // Unaligned payload splits cleanly
    const auto p_unaligned = strix::dist::plan_equal_chunks(1003U, 400U, 4U);
    CHECK(p_unaligned.valid());
    std::size_t sum = 0U;
    for (const auto& c : p_unaligned.chunks) {
        CHECK(c.bytes > 0U && c.bytes <= 400U);
        sum += c.bytes;
    }
    CHECK(sum == 1003U);

    // Alignment larger than max_chunk falls back cleanly to byte alignment
    const auto p_tiny = strix::dist::plan_equal_chunks(10U, 3U, 16U);
    CHECK(p_tiny.valid());
    CHECK(p_tiny.chunk_count() == 4U);
    sum = 0U;
    for (const auto& c : p_tiny.chunks) {
        CHECK(c.bytes > 0U && c.bytes <= 3U);
        sum += c.bytes;
    }
    CHECK(sum == 10U);

    // Hint validation
    CHECK(strix::dist::validate_next_ep_hint(0U, 0U) == 0U);
    bool threw = false;
    try {
        (void)strix::dist::validate_next_ep_hint(1024U, 0U);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    // Greedy vs equal-split next hint for 7,925,760 bytes @ 4 MiB ring
    CHECK(strix::dist::validate_next_ep_hint(7'925'760U, 4'194'304U, false) == 4'194'304U);
    CHECK(strix::dist::validate_next_ep_hint(7'925'760U, 4'194'304U, true) == 3'962'880U);
}

// F1 regression: preceding exchange's expect_next() hint MUST match chunk(0).bytes
// of the subsequent equal-split mixer join for every ring size.
void test_preceding_hint_matches_split_first_chunk() {
    constexpr std::size_t kMixerBytes = 6'340'608U;
    const std::size_t ring_caps[] = {2'084'864U, 2'097'152U, 4'194'304U, 8'388'608U};
    for (const std::size_t cap : ring_caps) {
        const auto next_plan = strix::dist::plan_equal_chunks(kMixerBytes, cap, 4U);
        const std::size_t hint = strix::dist::validate_next_ep_hint(kMixerBytes, cap, true, 4U);
        CHECK(next_plan.valid());
        CHECK(hint == next_plan.chunk(0U).bytes);
        CHECK(hint <= cap);
    }
}

void test_state_transitions_two_chunks() {
    std::byte tx[1]{};
    std::byte rx[1]{};
    FakeDirect direct{tx, rx, 0, 0, false, false, {}, {}, {}};
    std::uint64_t seq = 10U;

    auto split = strix::dist::make_split_allreduce(
        &direct, 0, tx, rx, 6'340'608U, 4'194'304U, 7'925'760U,
        [&]() { return FakeIdentity{seq++}; });

    CHECK(split.state() == strix::dist::SplitAllReduceState::idle);
    CHECK(split.chunk_count() == 2U);
    CHECK(split.next_hint_bytes() == 4'194'304U);

    // advance/finish before start must throw
    bool threw = false;
    try {
        (void)split.advance();
    } catch (const std::logic_error&) {
        threw = true;
    }
    CHECK(threw);

    split.start();
    CHECK(split.state() == strix::dist::SplitAllReduceState::in_flight);
    CHECK(split.has_more());

    // finish() with chunk 1 unstarted must throw
    threw = false;
    try {
        split.finish();
    } catch (const std::logic_error&) {
        threw = true;
    }
    CHECK(threw);

    const bool more = split.advance();
    CHECK(!more);
    CHECK(!split.has_more());
    CHECK(split.current_chunk() == 1U);

    // advance() on final chunk must throw
    threw = false;
    try {
        (void)split.advance();
    } catch (const std::logic_error&) {
        threw = true;
    }
    CHECK(threw);

    split.finish();
    CHECK(split.is_done());
    CHECK(split.state() == strix::dist::SplitAllReduceState::done);
    CHECK(direct.in_flight == 0);
    CHECK(direct.cancel_calls == 0);

    // Verify exact event sequence:
    // expect_next(c1), start(c0), finish(c0), expect_next(next_ep_hint), start(c1), finish(c1)
    CHECK(direct.log.size() == 6U);
    CHECK(direct.log[0].kind == FakeEvent::Kind::expect_next && direct.log[0].bytes == 3'170'304U);
    CHECK(direct.log[1].kind == FakeEvent::Kind::start && direct.log[1].offset == 0U &&
          direct.log[1].bytes == 3'170'304U && direct.log[1].req == 10U);
    CHECK(direct.log[2].kind == FakeEvent::Kind::finish && direct.log[2].offset == 0U);
    CHECK(direct.log[3].kind == FakeEvent::Kind::expect_next && direct.log[3].bytes == 4'194'304U);
    CHECK(direct.log[4].kind == FakeEvent::Kind::start && direct.log[4].offset == 3'170'304U &&
          direct.log[4].bytes == 3'170'304U && direct.log[4].req == 11U);
    CHECK(direct.log[5].kind == FakeEvent::Kind::finish && direct.log[5].offset == 3'170'304U);
}

void test_error_propagation_and_exceptions() {
    std::byte tx[1]{};
    std::byte rx[1]{};

    // Failure reported by direct->failure()
    {
        FakeDirect direct{tx, rx, 0, 0, false, false, "simulated checksum mismatch", {}, {}};
        std::uint64_t seq = 1U;
        auto split = strix::dist::make_split_allreduce(
            &direct, 0, tx, rx, 6'340'608U, 4'194'304U, 0U,
            [&]() { return FakeIdentity{seq++}; });
        split.start();
        bool threw = false;
        try {
            (void)split.advance();
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("simulated checksum mismatch") != std::string::npos;
        }
        CHECK(threw);
        CHECK(split.state() == strix::dist::SplitAllReduceState::failed);
        CHECK(direct.cancel_calls == 0);
    }

    // F3: exception thrown by direct->start() marks failed and does not cancel in dtor
    {
        FakeDirect direct{tx, rx, 0, 0, true, false, {}, {}, {}};
        std::uint64_t seq = 1U;
        {
            auto split = strix::dist::make_split_allreduce(
                &direct, 0, tx, rx, 6'340'608U, 4'194'304U, 0U,
                [&]() { return FakeIdentity{seq++}; });
            bool threw = false;
            try {
                split.start();
            } catch (const std::runtime_error&) {
                threw = true;
            }
            CHECK(threw);
            CHECK(split.state() == strix::dist::SplitAllReduceState::failed);
        }
        CHECK(direct.cancel_calls == 0);
    }

    // F3: exception thrown by direct->finish() marks failed and does not cancel in dtor
    {
        FakeDirect direct{tx, rx, 0, 0, false, true, {}, {}, {}};
        std::uint64_t seq = 1U;
        {
            auto split = strix::dist::make_split_allreduce(
                &direct, 0, tx, rx, 6'340'608U, 4'194'304U, 0U,
                [&]() { return FakeIdentity{seq++}; });
            split.start();
            bool threw = false;
            try {
                (void)split.advance();
            } catch (const std::runtime_error&) {
                threw = true;
            }
            CHECK(threw);
            CHECK(split.state() == strix::dist::SplitAllReduceState::failed);
        }
        CHECK(direct.cancel_calls == 0);
    }
}

void test_abandon_cancels_and_move_disarms() {
    std::byte tx[1]{};
    std::byte rx[1]{};

    // F2: destroying an in-flight SplitAllReduce calls signal_cancel(), never finish()
    {
        FakeDirect direct{tx, rx, 0, 0, false, false, {}, {}, {}};
        std::uint64_t seq = 1U;
        {
            auto split = strix::dist::make_split_allreduce(
                &direct, 0, tx, rx, 6'340'608U, 4'194'304U, 0U,
                [&]() { return FakeIdentity{seq++}; });
            split.start();
        }
        CHECK(direct.cancel_calls == 1);
        CHECK(direct.last_cancel_reason == "split all-reduce abandoned");
        bool saw_finish = false;
        for (const auto& ev : direct.log) {
            if (ev.kind == FakeEvent::Kind::finish) saw_finish = true;
        }
        CHECK(!saw_finish);
    }

    // F2: move constructor disarms source so source dtor does not cancel
    {
        FakeDirect direct{tx, rx, 0, 0, false, false, {}, {}, {}};
        std::uint64_t seq = 1U;
        auto s1 = strix::dist::make_split_allreduce(
            &direct, 0, tx, rx, 6'340'608U, 4'194'304U, 0U,
            [&]() { return FakeIdentity{seq++}; });
        s1.start();
        auto s2 = std::move(s1);
        CHECK(s1.is_done());
        CHECK(s2.state() == strix::dist::SplitAllReduceState::in_flight);
        CHECK(direct.cancel_calls == 0);
        while (s2.has_more()) (void)s2.advance();
        s2.finish();
        CHECK(direct.cancel_calls == 0);
        CHECK(direct.in_flight == 0);
    }
}

void test_alignment_36_i4b64() {
    constexpr std::size_t kAlign = 36U;

    // Helper: verify contiguous sum, max_chunk bound, and alignment of every non-final boundary.
    auto check_aligned = [](const strix::dist::SplitAllReducePlan& p,
                            std::size_t total,
                            std::size_t max_chunk,
                            std::size_t expected_chunks) {
        CHECK(p.valid());
        CHECK(p.alignment == kAlign);
        CHECK(p.chunk_count() == expected_chunks);
        std::size_t off = 0U;
        for (std::size_t i = 0U; i < p.chunk_count(); ++i) {
            const auto& c = p.chunk(i);
            CHECK(c.offset == off);
            CHECK(c.bytes > 0U);
            CHECK(c.bytes <= max_chunk);
            if (i + 1U < p.chunk_count()) {
                CHECK((c.bytes % kAlign) == 0U);
            }
            off += c.bytes;
        }
        CHECK(off == total);
    };

    // Exact multiple, 3 chunks (3 * 36 = 108, max_chunk = 50)
    check_aligned(strix::dist::plan_equal_chunks(108U, 50U, kAlign), 108U, 50U, 3U);

    // Exact multiple, large balanced 3 chunks (9 * 36 = 324, max_chunk = 144)
    {
        const auto p = strix::dist::plan_equal_chunks(324U, 144U, kAlign);
        check_aligned(p, 324U, 144U, 3U);
        for (const auto& c : p.chunks) CHECK(c.bytes == 108U);
    }

    // Non-multiple where merging remainder into last chunk would exceed max_chunk:
    // 100 bytes @ max_chunk=50, align=36 -> [0,36), [36,72), [72,100)
    {
        const auto p = strix::dist::plan_equal_chunks(100U, 50U, kAlign);
        check_aligned(p, 100U, 50U, 3U);
        CHECK(p.chunk(0U).bytes == 36U);
        CHECK(p.chunk(1U).bytes == 36U);
        CHECK(p.chunk(2U).bytes == 28U);
    }

    // Non-multiple where remainder fits in last aligned chunk:
    // 100 bytes @ max_chunk=70, align=36 -> [0,36), [36,100)
    {
        const auto p = strix::dist::plan_equal_chunks(100U, 70U, kAlign);
        check_aligned(p, 100U, 70U, 2U);
        CHECK(p.chunk(0U).bytes == 36U);
        CHECK(p.chunk(1U).bytes == 64U);
    }

    // Small buffer smaller than alignment -> single chunk
    {
        const auto p = strix::dist::plan_equal_chunks(20U, 100U, kAlign);
        check_aligned(p, 20U, 100U, 1U);
        CHECK(p.chunk(0U).bytes == 20U);
    }

    // chunks == 1 (exact multiple <= max_chunk)
    {
        const auto p = strix::dist::plan_equal_chunks(72U, 72U, kAlign);
        check_aligned(p, 72U, 72U, 1U);
        CHECK(p.chunk(0U).bytes == 72U);
    }

    // alignment == 0 is normalized to 1
    {
        const auto p = strix::dist::plan_equal_chunks(10U, 4U, 0U);
        CHECK(p.valid());
        CHECK(p.alignment == 1U);
        CHECK(p.chunk_count() == 3U);
        std::size_t sum = 0U;
        for (const auto& c : p.chunks) {
            CHECK(c.bytes > 0U && c.bytes <= 4U);
            sum += c.bytes;
        }
        CHECK(sum == 10U);
    }

    // Non-multiple where 1-byte remainder merges into last aligned chunk (109 @ max_chunk=50, align=36)
    {
        const auto p = strix::dist::plan_equal_chunks(109U, 50U, kAlign);
        check_aligned(p, 109U, 50U, 3U);
        CHECK(p.chunk(0U).bytes == 36U);
        CHECK(p.chunk(1U).bytes == 36U);
        CHECK(p.chunk(2U).bytes == 37U);
    }

    // Non-multiple with 4 chunks where remainder cannot merge into last aligned chunk (136 @ max_chunk=50, align=36)
    {
        const auto p = strix::dist::plan_equal_chunks(136U, 50U, kAlign);
        check_aligned(p, 136U, 50U, 4U);
        CHECK(p.chunk(0U).bytes == 36U);
        CHECK(p.chunk(1U).bytes == 36U);
        CHECK(p.chunk(2U).bytes == 36U);
        CHECK(p.chunk(3U).bytes == 28U);
    }

    // max_chunk == alignment (73 @ max_chunk=36, align=36 -> [36, 36, 1])
    {
        const auto p = strix::dist::plan_equal_chunks(73U, 36U, kAlign);
        check_aligned(p, 73U, 36U, 3U);
        CHECK(p.chunk(0U).bytes == 36U);
        CHECK(p.chunk(1U).bytes == 36U);
        CHECK(p.chunk(2U).bytes == 1U);
    }

    // Realistic ring cap with alignment=36 and a remainder, plus hint agreement check
    {
        constexpr std::size_t kRing1024Usable = 2'084'864U;
        constexpr std::size_t kPayload = 6'340'625U;  // not divisible by 36
        const auto p = strix::dist::plan_equal_chunks(kPayload, kRing1024Usable, kAlign);
        check_aligned(p, kPayload, kRing1024Usable, 4U);
        const std::size_t hint = strix::dist::validate_next_ep_hint(kPayload, kRing1024Usable, true, kAlign);
        CHECK(hint == p.chunk(0U).bytes);
        CHECK(hint <= kRing1024Usable);
        CHECK((hint % kAlign) == 0U);
    }

    // Small brute-force sweep verifying invariants for arbitrary (payload, max_chunk, alignment)
    for (const std::size_t align : {std::size_t{0}, std::size_t{1}, std::size_t{4}, std::size_t{36}}) {
        const std::size_t norm_align = align == 0U ? 1U : align;
        for (const std::size_t max_chunk : {std::size_t{1}, std::size_t{3}, std::size_t{35}, std::size_t{36},
                                            std::size_t{37}, std::size_t{50}, std::size_t{72}, std::size_t{100}}) {
            for (std::size_t payload = 1U; payload <= 200U; ++payload) {
                const auto p = strix::dist::plan_equal_chunks(payload, max_chunk, align);
                CHECK(p.valid());
                CHECK(p.alignment == norm_align);
                std::size_t off = 0U;
                for (std::size_t i = 0U; i < p.chunk_count(); ++i) {
                    const auto& c = p.chunk(i);
                    CHECK(c.offset == off);
                    CHECK(c.bytes > 0U);
                    CHECK(c.bytes <= max_chunk);
                    if (norm_align <= max_chunk && i + 1U < p.chunk_count()) {
                        CHECK((c.bytes % norm_align) == 0U);
                    }
                    off += c.bytes;
                }
                CHECK(off == payload);
            }
        }
    }
}

void test_single_and_four_chunks() {
    std::byte tx[1]{};
    std::byte rx[1]{};
    FakeDirect direct{tx, rx, 0, 0, false, false, {}, {}, {}};
    std::uint64_t seq = 0U;

    // 1 chunk (ring 4096)
    auto s1 = strix::dist::make_split_allreduce(
        &direct, 0, tx, rx, 6'340'608U, 8'388'608U, 7'925'760U,
        [&]() { return FakeIdentity{seq++}; });
    s1.start();
    CHECK(!s1.has_more());
    s1.finish();
    CHECK(s1.is_done());
    CHECK(direct.in_flight == 0);

    // 4 chunks (ring 1024)
    direct.log.clear();
    auto s4 = strix::dist::make_split_allreduce(
        &direct, 0, tx, rx, 6'340'608U, 2'097'152U, 0U,
        [&]() { return FakeIdentity{seq++}; });
    CHECK(s4.chunk_count() == 4U);
    s4.start();
    while (s4.has_more()) (void)s4.advance();
    s4.finish();
    CHECK(s4.is_done());
    CHECK(direct.in_flight == 0);
}

}  // namespace

int main() {
    test_chunk_splitting_6_34mb();
    test_invalid_and_zero_sizes();
    test_alignment_36_i4b64();
    test_preceding_hint_matches_split_first_chunk();
    test_state_transitions_two_chunks();
    test_error_propagation_and_exceptions();
    test_abandon_cancels_and_move_disarms();
    test_single_and_four_chunks();
    if (g_failures != 0) {
        std::fprintf(stderr, "split_allreduce_host_tests: FAIL (%d failures)\n", g_failures);
        return 1;
    }
    std::puts("split_allreduce_host_tests: PASS");
    return 0;
}
