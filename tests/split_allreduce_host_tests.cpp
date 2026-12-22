#include "strix/dist/split_allreduce_hip.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct FakeIdentity {
    std::uint64_t req = 0;
};

struct FakeEvent {
    enum class Kind { expect_next, start, finish } kind;
    std::size_t offset = 0;
    std::size_t bytes = 0;
    std::uint64_t req = 0;
};

struct FakeDirect {
    const std::byte* tx_base = nullptr;
    std::byte* rx_base = nullptr;
    int in_flight = 0;
    std::string fail_msg;
    std::vector<FakeEvent> log;

    void expect_next(std::size_t bytes, unsigned rings) {
        assert(rings == 0U);
        log.push_back(FakeEvent{FakeEvent::Kind::expect_next, 0U, bytes, 0U});
    }

    void start(int /*stream*/, const void* local, std::size_t bytes, const FakeIdentity& id) {
        assert(in_flight == 0);
        ++in_flight;
        const auto off = static_cast<std::size_t>(static_cast<const std::byte*>(local) - tx_base);
        log.push_back(FakeEvent{FakeEvent::Kind::start, off, bytes, id.req});
    }

    void finish(int /*stream*/, void* remote) {
        assert(in_flight == 1);
        --in_flight;
        const auto off = static_cast<std::size_t>(static_cast<std::byte*>(remote) - rx_base);
        log.push_back(FakeEvent{FakeEvent::Kind::finish, off, 0U, 0U});
    }

    [[nodiscard]] std::string failure() const { return fail_msg; }
};

void check_partition(const strix::dist::SplitAllReducePlan& plan,
                     std::size_t payload_bytes,
                     std::size_t max_chunk,
                     std::size_t expected_chunks) {
    assert(plan.valid());
    assert(plan.chunk_count() == expected_chunks);
    std::size_t off = 0U;
    std::size_t min_len = payload_bytes;
    std::size_t max_len = 0U;
    for (std::size_t i = 0U; i < plan.chunk_count(); ++i) {
        const auto& c = plan.chunk(i);
        assert(c.offset == off);
        assert(c.bytes > 0U);
        assert(c.bytes <= max_chunk);
        off += c.bytes;
        if (c.bytes < min_len) min_len = c.bytes;
        if (c.bytes > max_len) max_len = c.bytes;
    }
    assert(off == payload_bytes);
    assert(max_len - min_len <= plan.alignment);
}

void test_chunk_splitting_6_34mb() {
    constexpr std::size_t kMixerBytes = 6'340'608U;  // T=2048 mixer/dense join

    // Ring 1024 (~2 MiB cap) -> 4 equal chunks of 1,585,152 bytes each
    {
        constexpr std::size_t kRing1024 = 2'097'152U;
        const auto p = strix::dist::plan_equal_chunks(kMixerBytes, kRing1024, 4U);
        check_partition(p, kMixerBytes, kRing1024, 4U);
        for (const auto& c : p.chunks) assert(c.bytes == 1'585'152U);
    }

    // Ring 2048 (~4 MiB cap) -> 2 equal chunks of 3,170,304 bytes each
    {
        constexpr std::size_t kRing2048 = 4'194'304U;
        const auto p = strix::dist::plan_equal_chunks(kMixerBytes, kRing2048, 4U);
        check_partition(p, kMixerBytes, kRing2048, 2U);
        for (const auto& c : p.chunks) assert(c.bytes == 3'170'304U);
    }

    // Ring 4096 (~8 MiB cap) -> 1 chunk of 6,340,608 bytes
    {
        constexpr std::size_t kRing4096 = 8'388'608U;
        const auto p = strix::dist::plan_equal_chunks(kMixerBytes, kRing4096, 4U);
        check_partition(p, kMixerBytes, kRing4096, 1U);
        assert(p.chunk(0U).bytes == kMixerBytes);
    }

    // Ring 1024 with slightly smaller usable cap (e.g. 2,084,864 after header reserve)
    {
        constexpr std::size_t kRing1024Usable = 2'084'864U;
        const auto p = strix::dist::plan_equal_chunks(kMixerBytes, kRing1024Usable, 4U);
        check_partition(p, kMixerBytes, kRing1024Usable, 4U);
        for (const auto& c : p.chunks) assert(c.bytes == 1'585'152U);
    }
}

void test_invalid_and_zero_sizes() {
    assert(!strix::dist::plan_equal_chunks(0U, 4096U).valid());
    assert(!strix::dist::plan_equal_chunks(4096U, 0U).valid());
    assert(!strix::dist::plan_equal_chunks(0U, 0U).valid());

    // Unaligned payload splits cleanly
    const auto p_unaligned = strix::dist::plan_equal_chunks(1003U, 400U, 4U);
    assert(p_unaligned.valid());
    std::size_t sum = 0U;
    for (const auto& c : p_unaligned.chunks) {
        assert(c.bytes > 0U && c.bytes <= 400U);
        sum += c.bytes;
    }
    assert(sum == 1003U);

    // Alignment larger than max_chunk falls back cleanly to byte alignment
    const auto p_tiny = strix::dist::plan_equal_chunks(10U, 3U, 16U);
    assert(p_tiny.valid());
    assert(p_tiny.chunk_count() == 4U);
    sum = 0U;
    for (const auto& c : p_tiny.chunks) {
        assert(c.bytes > 0U && c.bytes <= 3U);
        sum += c.bytes;
    }
    assert(sum == 10U);

    // Hint validation
    assert(strix::dist::validate_next_ep_hint(0U, 0U) == 0U);
    bool threw = false;
    try {
        (void)strix::dist::validate_next_ep_hint(1024U, 0U);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    // Greedy vs equal-split next hint for 7,925,760 bytes @ 4 MiB ring
    assert(strix::dist::validate_next_ep_hint(7'925'760U, 4'194'304U, false) == 4'194'304U);
    assert(strix::dist::validate_next_ep_hint(7'925'760U, 4'194'304U, true) == 3'962'880U);
}

void test_state_transitions_two_chunks() {
    std::byte tx[1]{};
    std::byte rx[1]{};
    FakeDirect direct{tx, rx, 0, {}, {}};
    std::uint64_t seq = 10U;

    auto split = strix::dist::make_split_allreduce(
        &direct, 0, tx, rx, 6'340'608U, 4'194'304U, 7'925'760U,
        [&]() { return FakeIdentity{seq++}; });

    assert(split.state() == strix::dist::SplitAllReduceState::idle);
    assert(split.chunk_count() == 2U);
    assert(split.next_hint_bytes() == 4'194'304U);

    // advance/finish before start must throw
    bool threw = false;
    try {
        (void)split.advance();
    } catch (const std::logic_error&) {
        threw = true;
    }
    assert(threw);

    split.start();
    assert(split.state() == strix::dist::SplitAllReduceState::in_flight);
    assert(split.has_more());

    // finish() with chunk 1 unstarted must throw
    threw = false;
    try {
        split.finish();
    } catch (const std::logic_error&) {
        threw = true;
    }
    assert(threw);

    const bool more = split.advance();
    assert(!more);
    assert(!split.has_more());
    assert(split.current_chunk() == 1U);

    // advance() on final chunk must throw
    threw = false;
    try {
        (void)split.advance();
    } catch (const std::logic_error&) {
        threw = true;
    }
    assert(threw);

    split.finish();
    assert(split.state() == strix::dist::SplitAllReduceState::done);
    assert(direct.in_flight == 0);

    // Verify exact event sequence:
    // expect_next(c1), start(c0), finish(c0), expect_next(next_ep_hint), start(c1), finish(c1)
    assert(direct.log.size() == 6U);
    assert(direct.log[0].kind == FakeEvent::Kind::expect_next && direct.log[0].bytes == 3'170'304U);
    assert(direct.log[1].kind == FakeEvent::Kind::start && direct.log[1].offset == 0U &&
           direct.log[1].bytes == 3'170'304U && direct.log[1].req == 10U);
    assert(direct.log[2].kind == FakeEvent::Kind::finish && direct.log[2].offset == 0U);
    assert(direct.log[3].kind == FakeEvent::Kind::expect_next && direct.log[3].bytes == 4'194'304U);
    assert(direct.log[4].kind == FakeEvent::Kind::start && direct.log[4].offset == 3'170'304U &&
           direct.log[4].bytes == 3'170'304U && direct.log[4].req == 11U);
    assert(direct.log[5].kind == FakeEvent::Kind::finish && direct.log[5].offset == 3'170'304U);
}

void test_error_propagation() {
    std::byte tx[1]{};
    std::byte rx[1]{};
    FakeDirect direct{tx, rx, 0, "simulated checksum mismatch", {}};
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
    assert(threw);
    assert(split.state() == strix::dist::SplitAllReduceState::failed);
}

void test_single_and_four_chunks() {
    std::byte tx[1]{};
    std::byte rx[1]{};
    FakeDirect direct{tx, rx, 0, {}, {}};
    std::uint64_t seq = 0U;

    // 1 chunk (ring 4096)
    auto s1 = strix::dist::make_split_allreduce(
        &direct, 0, tx, rx, 6'340'608U, 8'388'608U, 7'925'760U,
        [&]() { return FakeIdentity{seq++}; });
    s1.start();
    assert(!s1.has_more());
    s1.finish();
    assert(s1.state() == strix::dist::SplitAllReduceState::done);
    assert(direct.in_flight == 0);

    // 4 chunks (ring 1024)
    direct.log.clear();
    auto s4 = strix::dist::make_split_allreduce(
        &direct, 0, tx, rx, 6'340'608U, 2'097'152U, 0U,
        [&]() { return FakeIdentity{seq++}; });
    assert(s4.chunk_count() == 4U);
    s4.start();
    while (s4.has_more()) (void)s4.advance();
    s4.finish();
    assert(s4.state() == strix::dist::SplitAllReduceState::done);
    assert(direct.in_flight == 0);
}

}  // namespace

int main() {
    test_chunk_splitting_6_34mb();
    test_invalid_and_zero_sizes();
    test_state_transitions_two_chunks();
    test_error_propagation();
    test_single_and_four_chunks();
    std::puts("split_allreduce_host_tests: PASS");
    return 0;
}
