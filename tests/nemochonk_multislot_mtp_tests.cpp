#ifdef NDEBUG
#undef NDEBUG
#endif
#include "models/nemochonk/flash_projection_tiles.hpp"
#include "strix/exec/dsa_slot_plan.hpp"
#include "models/nemochonk/nano_multislot_mtp.hpp"

#include <cassert>
#include <cstdio>

using namespace strix::nemochonk::nano_serve::k1;

static void test_flash_projection_tiles() {
    using namespace strix::nemochonk::flash_fast;
    static_assert(batch_q8_projection(16, 4096, 3));
    static_assert(!batch_q8_projection(1, 4096, 3));
    static_assert(!batch_q8_projection(16, 4095, 3));
    static_assert(!batch_q8_projection(16, 4096, 0));

    for (unsigned batch = 0; batch <= 17; ++batch) {
        const bool supported = batch == 2 || batch == 3 || batch == 4 ||
                               batch == 6 || batch == 8 || batch == 16;
        unsigned visits[16]{};
        unsigned launches = 0;
        float buffer[16 * 128]{};
        const bool fused = dispatch_flash_tiles(batch, [&]<int N>(ProjectionTile tile) {
            assert(tile.first + N <= batch);
            assert(unsigned(N) == (batch == 16 ? 8U : batch));
            assert(tile.at(buffer, 3) == buffer + tile.first * 3);
            assert(tile.at(buffer, 128) == buffer + tile.first * 128);
            ++launches;
            for (unsigned i = 0; i < N; ++i) ++visits[tile.first + i];
        });
        assert(fused == supported);
        assert(launches == (batch == 16 ? 2U : unsigned(supported)));
        for (unsigned i = 0; i < 16; ++i)
            assert(visits[i] == unsigned(supported && i < batch));
    }
}

static void test_dsa_slots() {
    struct Cache { unsigned used; };
    std::array<Cache, 16> caches{};
    for (unsigned c = 0; c < 16; ++c) caches[c].used = 2048U + c;
    auto make = [&](unsigned count, unsigned width, bool enabled = true) {
        return strix::exec::plan_dsa_slots(std::span(caches).first(count), width,
                                           4096U, 2048U, 4U, enabled);
    };
    for (unsigned count : {4U, 8U, 16U}) {
        for (unsigned width : {1U, 2U}) {
            const auto batch = make(count, width);
            assert(batch.valid() && batch.projection_rows == count * width);
            unsigned packed[32]{};
            for (unsigned c = 0; c < count; ++c)
                for (unsigned t = 0; t < width; ++t)
                    packed[batch.row(c, t)] = 100U * c + t;
            for (unsigned i = 0; i < batch.projection_rows; ++i) {
                assert(packed[i] == 100U * (i / width) + i % width);
                assert(batch.row(batch.slot_of(i), batch.token_of(i)) == i);
            }
        }
    }
    assert(make(2, 1).projection_rows == 0);
    assert(make(8, 1, false).projection_rows == 0);
    assert(!make(0, 1).valid() && !make(4, 0).valid());
    caches[3].used = 2047;
    const auto mixed = make(8, 2);
    assert(mixed.valid() && mixed.projection_rows == 0);
    assert(mixed.first_selected(2046) == 2 && mixed.first_selected(2047) == 1);
    assert(mixed.first_selected(2048) == 0);
    caches[7].used = 4095;
    assert(make(8, 1).valid() && !make(8, 2).valid());
    caches[7].used = ~0U;
    assert(!make(8, 1, false).valid());
}

int main() {
    test_dsa_slots();
    test_flash_projection_tiles();
    constexpr Id eos = 99;
    constexpr Lane live{Status::running, 10, 7, 5};
    constexpr Lane hole{Status::inactive, 13, 8, 4};
    const auto pair = plan(live, 32, 100, 0);
    assert(pair.rows() == 2 && pair.source == Source::mtp); // zero is a valid id
    const auto gap = plan(hole, 32, 100, 0);
    const std::array mixed{
        resolve(pair, {0, 3}, eos),
        resolve(gap, {0, 3}, eos),
        resolve(pair, {4, eos}, eos),
        resolve(pair, {0, 3}, eos, {}, true)
    };
    const auto& [hit, idle, miss, cancel] = mixed;
    assert(hit.keep == 2 && hit.accept_mask() == 1 && hit.restore == Restore::none);
    assert(hit.next.position == 12 && hit.next.remaining == 3 && hit.next.pending == 3);
    assert(hit.output[0] == 0 && hit.output[1] == 3);
    assert(gap.rows() == 0 && idle.keep == 0 && idle.restore == Restore::none);
    assert(idle.next.position == 13 && idle.next.pending == 8 && idle.next.status == Status::inactive);
    assert(miss.keep == 1 && miss.accept_mask() == 0 && miss.restore == Restore::after_anchor);
    assert(miss.next.position == 11 && miss.next.remaining == 4 && miss.next.pending == 4);
    assert(miss.next.status == Status::running && miss.output[0] == 4);
    assert(cancel.keep == 0 && cancel.restore == Restore::before_anchor && cancel.next.status == Status::cancelled);
    assert(cancel.next.position == 10 && cancel.next.remaining == 5 && cancel.next.pending == 7);
    assert(plan(cancel.next, 32, 100, 1).rows() == 0);
    assert(plan(hit.next, 32, 100).rows() == 1 && plan(miss.next, 32, 100, 100).rows() == 1);

    constexpr std::array<Id, 2> stops{35, 44};
    for (Id stop : {eos, stops[1]}) {
        const auto terminal = plan(live, 32, 100, stop);
        const auto first = resolve(terminal, {stop, 9}, eos, stops);
        assert(first.next.status == Status::stop && first.keep == 1 && first.output[0] == stop);
        assert(first.restore == Restore::after_anchor && first.next.position == 11 && !first.accept_mask());
        assert(plan(first.next, 32, 100, 1).rows() == 0);
        const auto bonus = resolve(pair, {0, stop}, eos, stops);
        assert(bonus.next.status == Status::stop && bonus.keep == 2 && bonus.output[1] == stop);
        assert(bonus.next.position == 12 && bonus.accept_mask() && bonus.restore == Restore::none);
        assert(resolve(terminal, {1, stop}, eos, stops).next.status == Status::running);
        assert(resolve(pair, {stop, 1}, eos, stops).next.status == Status::stop);
    }

    for (unsigned budget = 0; budget <= 3; ++budget) {
        for (unsigned room = 0; room <= 3; ++room) {
            Lane lane = live;
            lane.remaining = budget;
            const auto round = plan(lane, 10 + room, 100, 0);
            const auto result = resolve(round, {0, 8}, eos);
            const unsigned kept = std::min({budget, room, 2U});
            assert(round.rows() == kept && result.keep == kept && result.restore == Restore::none);
            assert(result.next.position == 10 + kept && result.next.remaining == budget - kept);
            assert(result.next.status == (budget == kept ? Status::length :
                                           room == kept ? Status::context : Status::running));
        }
    }

    strix::lookup::HistoryCopyRing history;
    const Id prompt[]{0,1,2,3,4,5,6,7,42,0,1,2,3,4,5,6};
    history.append(prompt);
    const Lane seeded{Status::running, history.size, 7, 5};
    const auto copy = plan(seeded, 32, 100, 9, &history);
    assert(copy.source == Source::copy && copy.draft == 42 && history.size == 16);
    commit_history(history, copy, resolve(copy, {42, 3}, eos, {}, true));
    assert(history.size == 16);
    auto rejected = history;
    commit_history(rejected, copy, resolve(copy, {9, 3}, eos));
    assert(rejected.size == 17 && rejected.at(16) == 7);
    const auto accepted = resolve(copy, {42, 3}, eos);
    commit_history(history, copy, accepted);
    assert(history.size == 18 && history.at(16) == 7 && history.at(17) == 42);
    assert(plan(accepted.next, 32, 100, 9, &history).source == Source::mtp);
    std::puts("Nano multislot K=1 passed");
}
