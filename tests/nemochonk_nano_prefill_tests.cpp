#include "models/nemochonk/nano_cohort_prefill.hpp"

#include <array>
#include <source_location>
#include <string>
#include <stdexcept>
#include <vector>

int main() {
    using namespace strix::nemochonk::nano_serve;
    using strix::serve::CohortPrompt;
    using Ids = std::vector<std::uint32_t>;
    const auto check = [](bool ok, std::source_location where = std::source_location::current()) {
        if (!ok) throw std::runtime_error("Nano prefill check failed at line " + std::to_string(where.line()));
    };
    std::array<std::uint32_t, 4> pos{0, 1, 0, 0};
    std::array<Ids, 4> kv{};
    kv[1] = {99};
    std::array<unsigned, 4> state{0, 99, 0, 0};
    const auto run = [&](const NanoPrefillPack& pack) {
        for (const auto& s : pack.segments) {
            check(pos[s.lane] == s.start);
            if (s.first) {
                kv[s.lane].clear();
                state[s.lane] = 0;
            }
            for (auto id : std::span(pack.tokens).subspan(s.offset, s.rows)) {
                kv[s.lane].push_back(id);
                state[s.lane] = state[s.lane] * 10U + id;
                ++pos[s.lane];
            }
        }
        check(kv[1] == Ids{99} && state[1] == 99);
    };
    const Ids a{1, 2}, b{3, 4, 5, 6, 7}, c{8};
    const CohortPrompt burst[]{{3, a}, {0, b}, {2, c}};
    const auto group = plan_nano_group(burst, pos, 8, 5);
    check(group.segments.size() == 3 && group.tokens == Ids{1, 2, 3, 4, 5, 6, 7, 8});
    check(plan_nano_group(burst, pos, 7, 5).segments.empty());
    check(plan_nano_group(burst, pos, 8, 4).segments.empty());
    check(plan_nano_group(std::span(burst).first(1), pos, 8, 5).segments.empty());
    CohortPrompt pair[]{{3, a}, {1, a}};
    check(plan_nano_group(pair, pos, 8, 5).segments.empty());
    pair[1] = {0, a};
    check(plan_nano_group(pair, pos, 8, 5).segments.size() == 2);
    pair[1].final = false;
    check(plan_nano_group(pair, pos, 8, 5).segments.empty());
    pair[1].final = true;
    pair[1].reads_scores = true;
    check(plan_nano_group(pair, pos, 8, 5).segments.empty());
    const auto cold = pack_nano_prefill(burst, pos, 16, 16, false, 4);
    check(cold.tokens == Ids{1, 2, 3, 4, 5, 6, 7, 8} && cold.segments.size() == 3);
    check(cold.width == 4 && cold.height == 5 && cold.padding_rows() == 12);
    check(pack_nano_prefill(burst, pos, 16, 16, true, 4).tokens == a);
    const auto mixed = pack_nano_prefill(burst, pos, 16, 16, true, 4, {2, 0});
    check(mixed.tokens == Ids{1, 2, 3, 4} && mixed.segments[0].final && !mixed.segments[1].final);
    run(mixed);
    check(kv[3] == a && state[3] == 12 && state[0] == 34 && kv[2].empty());

    pos[3] = 0; // release, leaving stale storage
    const CohortPrompt rest[]{{0, std::span(b).subspan(2), false, 0, true, 5}, {2, c}};
    const auto tail = pack_nano_prefill(rest, pos, 16, 16, true, 4);
    check(tail.width == 3 && tail.padding_rows() == 5 && tail.segments[0].final);
    run(tail);
    check(kv[0] == b && state[0] == 34567 && kv[2] == c && state[3] == 12);
    const CohortPrompt reuse[]{{3, c}};
    run(pack_nano_prefill(reuse, pos, 16, 16, true));
    check(kv[3] == c && state[3] == 8 && state[0] == 34567);

    const auto reject = [&](std::span<const CohortPrompt> prompts) {
        try {
            (void)pack_nano_prefill(prompts, pos, 16, 16, false);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("invalid prompt admitted");
    };
    reject(reuse); // live lane
    pos[3] = 0;
    const CohortPrompt duplicate[]{{3, a}, {3, b}};
    reject(duplicate);
    const CohortPrompt released[]{{3, a, false}};
    reject(released);
    pos[0] = 15;
    reject(rest);
}
