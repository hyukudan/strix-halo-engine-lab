#include "strix/models/magi2/magi2_strix_sharding.hpp"

#include <cassert>

using namespace strix::magi2::sharding;

static_assert(pp2_bytes(8192) == 402653184);
static_assert(replicated_ep2_bytes(8192) == 4831838208ULL);
static_assert(hybrid_ep2_bytes(8192) == 16106127360ULL);
static_assert(tp2_intermediate_bytes(8192) == 25769803776ULL);
static_assert(pp2_return_bytes(0, 0) == 0);
static_assert(pp2_return_bytes(3, 5) == 928);
static_assert(pp2_return_bytes(0, 8192) == 1048576);
static_assert(EP2::dispatch_bytes == 0);

int main() {
    for (unsigned block = 0; block < 40; ++block) {
        assert(PP2::blocks[0].owns(block) == (block < 20));
        assert(PP2::blocks[1].owns(block) == (block >= 20));
    }
    for (unsigned head = 0; head < 16; ++head) {
        assert(EP2::heads[0].owns(head) == (head < 8));
        assert(EP2::heads[1].owns(head) == (head >= 8));
        for (unsigned expert = 0; expert < 256; ++expert)
            assert(EP2::slot(head, expert) == head * 256 + expert);
    }

    const PacketHeader expected{.phase = Phase::ffn, .step = 3, .layer = 21,
                                .chunk = 7, .rank = 1, .payload_bytes = 12288};
    auto mismatch = [&](auto field, auto value) {
        strix::exec::DistributedCohortScheduler scheduler(1);
        assert(accept_header(scheduler, expected, expected));
        auto packet = expected;
        packet.*field = value;
        assert(!accept_header(scheduler, expected, packet));
        assert(scheduler.aborted());
        assert(!accept_header(scheduler, expected, expected));
    };
    mismatch(&PacketHeader::magic, 0U);
    mismatch(&PacketHeader::version, std::uint16_t{2});
    mismatch(&PacketHeader::phase, Phase::attention);
    mismatch(&PacketHeader::step, 2U);
    mismatch(&PacketHeader::layer, 22U);
    mismatch(&PacketHeader::chunk, 8U);
    mismatch(&PacketHeader::rank, 0U);
    mismatch(&PacketHeader::payload_bytes, 12290ULL);

    // 1 + 2, cancellation, negative sum, then both halfway tie directions.
    using Row = std::array<std::uint16_t, 5>;
    Row a{0x3f80, 0x4000, 0xbf80, 0x3f80, 0x3f81};
    Row b{0x4000, 0xc000, 0xbf00, 0x3b80, 0x3b80};
    const Row reference{0x4040, 0, 0xbfc0, 0x3f80, 0x3f82};
    const auto original = a;
    combine_partials(a, b);
    combine_partials(b, original);
    assert(a == reference && b == reference);
    try {
        combine_partials(a, std::span(b).first(4));
        assert(false);
    } catch (const std::invalid_argument&) {
        assert(a == reference);
    }
}
