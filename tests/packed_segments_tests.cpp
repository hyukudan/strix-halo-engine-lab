#include "strix/serve/packed_segments.hpp"

#include <array>
#include <numeric>

namespace {
using namespace strix::serve;

void check(bool ok) {
    if (!ok) throw std::runtime_error("packed prefill check failed");
}

void rejects(auto fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("accepted invalid pack");
}

void burst() {
    constexpr std::array<unsigned, 16> lengths{
        153, 159, 155, 155, 155, 155, 155, 155, 164, 164, 164, 164, 164, 164, 164, 173};
    std::vector<std::uint32_t> ids(2563);
    std::iota(ids.begin(), ids.end(), 1U);
    std::vector<PackedPrompt> input;
    unsigned cursor = 0;
    for (auto n : lengths) {
        input.push_back({3000 - cursor, 0, std::span(ids).subspan(cursor, n)});
        cursor += n;
    }
    check(cursor == ids.size());
    for (auto budget : {2563U, 2048U, 512U, 17U, 1U}) {
        const auto passes = partition_packed_prefill(input, budget, 2048);
        check(passes.size() == (ids.size() + budget - 1) / budget);
        if (budget == 2563) check(passes.front().tiles.size() == 168);
        unsigned member = 0, pos = 0, total = 0;
        for (const auto& pass : passes) {
            pass.validate(budget, 2048);
            check(pass.tokens.size() == std::min(budget, 2563U - total));
            for (const auto& s : pass.segments) {
                check(s.lane == input.at(member).lane && s.start_pos == pos && s.first == (pos == 0));
                pos += s.rows;
                total += s.rows;
                check(pass.tokens.at(s.last_row()) == total && s.final == (pos == lengths.at(member)));
                if (s.final) {
                    ++member;
                    pos = 0;
                }
            }
        }
        check(member == input.size() && total == ids.size());
    }
}

void tails() {
    std::array<std::uint32_t, 17> ids{};
    std::vector<PackedPrompt> input;
    for (auto n : {1U, 2U, 3U, 4U, 5U, 15U, 16U, 17U})
        input.push_back({n, 0, std::span(ids).first(n)});
    input.push_back({0, 7, ids, false});
    auto pass = partition_packed_prefill(input, 100, 24).front();
    pass.validate(100, 24);
    check(pass.tiles.size() == 11 && pass.tiles[7] == TileEntry{7, 46, 16, 0} &&
          pass.tiles[8] == TileEntry{7, 62, 1, 16} && pass.tiles[9] == TileEntry{8, 63, 16, 0});
    check(!pass.segments.back().first && !pass.segments.back().final);

    auto invalid = [&](auto mutate) {
        auto copy = pass;
        mutate(copy);
        rejects([&] { copy.validate(100, 24); });
    };
    invalid([](auto& p) { p.segments[1].offset = 0; });
    invalid([](auto& p) { p.segments[1].lane = 1; });
    invalid([](auto& p) { p.segments[1].first_tile = 0; });
    invalid([](auto& p) { p.segments[0].rows = UINT32_MAX; });
    invalid([](auto& p) { p.tiles[8].local_row = 0; });
    invalid([](auto& p) { p.tiles[8].rows = 2; });
    invalid([](auto& p) { p.tiles.pop_back(); });
    invalid([](auto& p) { p.tokens.push_back(1); });
}

void boundaries() {
    std::array<std::uint32_t, 2> ids{7, 9};
    PackedPrompt input[]{{4, UINT32_MAX - 2, ids}};
    const auto passes = partition_packed_prefill(input, 1, UINT32_MAX);
    check(passes.at(1).segments.at(0).start_pos == UINT32_MAX - 1);
    ++input[0].start_pos;
    rejects([&] { (void)partition_packed_prefill(input, 1, UINT32_MAX); });
    PackedPrompt duplicate[]{{7, 0, ids}, {7, 0, ids}};
    rejects([&] { (void)partition_packed_prefill(duplicate, 2, 2); });
    input[0] = {4, 0, {}};
    rejects([&] { (void)partition_packed_prefill(input, 1, 2); });
    rejects([] { (void)partition_packed_prefill({}, 0, 1); });
    rejects([] { (void)partition_packed_prefill({}, 1, 0); });
    check(partition_packed_prefill({}, 1, 1).empty());
}
} // namespace

int main() {
    burst();
    tails();
    boundaries();
}
