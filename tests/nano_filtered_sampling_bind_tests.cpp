#include "strix/models/nemochonk/nano_filtered_sampling_bind.hpp"

#include <array>
#include <stdexcept>
#include <vector>

namespace {
using namespace strix;
using Nano = nemochonk::NanoFilteredSampling;
constexpr spec::FilteredStream stream{4711, 123, 7};
static_assert(Nano::vocab == 262144 && Nano::think_c8.temperature == 1.F &&
              Nano::think_c8.top_p == 0.95F && Nano::think_c8.top_k == 20);

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F>
void invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

void run(bool enabled) {
    std::vector<float> row(Nano::vocab, -2.F);
    row.back() = 3.F;
    const Nano greedy(0.F, stream);
    check(greedy.greedy() && greedy.sample(row, 0) == 262143, "last vocabulary id");
    row[17] = 3.F;
    check(greedy.sample(row, 1) == 17 && Nano(0.F, {0, 0}).sample(row, 99) == 17,
          "first maximum independent of seed and position");
    invalid([&] { greedy.sample(std::span(row).subspan(1), 0); });
    if (!enabled) {
        invalid([] { Nano(1.F, stream); });
        return;
    }

    invalid([] { Nano(0.9F, stream); });
    const Nano sampler(1.F, stream);
    invalid([&] { sampler.propose(std::span(row).subspan(1), 0); });
    // Equal weights keep ids [0,19) after top-k then nucleus filtering.
    row.assign(Nano::vocab, 0.F);
    const auto p = sampler.distribution(row);
    check(p.tokens().size() == 19 && p.probability(18) > 0 && p.probability(19) == 0,
          "Think/C=8 support");
    for (unsigned step = 0; step < 8; ++step) {
        const auto token = sampler.sample(row, step);
        check(token == Nano(1.F, stream).sample(row, step) && token == stream.sample(p, step),
              "seeded serial replay");
    }

    // Shift q to [1,20). Only 19 must reject and (p-q)+ is a point mass at 0.
    row[0] = -1.F;
    const auto q = sampler.distribution(row);
    const std::array targets{p, p};
    bool accepted = false, rejected = false;
    for (unsigned step = 0; step < 512 && !(accepted && rejected); ++step) {
        const auto token = stream.propose(q, step);
        if (accepted && token != 19) continue;
        const std::array drafts{sampler.propose(row, step)};
        check(drafts.front().token == token, "proposal replay");
        const auto result = sampler.verify(step, targets, drafts);
        if (token == 19) {
            check(result.size() == 1 && result.front().residual && !result.front().accepted &&
                  result.front().token == 0, "filtered residual replacement");
            rejected = true;
        } else {
            check(result.size() == 2 && result.front().accepted && result.front().token == token &&
                  result.back().token == stream.sample(p, step + 1), "accepted prefix and bonus");
            accepted = true;
        }
    }
    check(accepted && rejected, "exercise both verification outcomes");
}
} // namespace

int main(int argc, char**) {
    run(argc == 2);
}
