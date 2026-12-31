#include "strix/spec/filtered_sampling.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
using namespace strix;
using namespace strix::spec;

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

constexpr FilteredStream stream{4711, 123, 7};
constexpr std::array logits{1.2F, 0.9F, 0.6F, 0.3F, 0.0F, -0.5F};

void edges() {
    constexpr std::array tied{0.F, 2.F, 2.F};
    for (auto policy : {TokenSamplingPolicy{0.F}, TokenSamplingPolicy{1.F, 1}}) {
        const auto p = filtered_distribution(tied, policy);
        check(p.probability(1) == 1, "greedy tie");
    }
    const auto full = filtered_distribution(logits, {1.F, 0, 1.F});
    check(full.tokens().size() == logits.size(), "unfiltered support");
    for (float x : {NAN, INFINITY, -INFINITY}) {
        invalid([&] { filtered_distribution(std::array{1.F, x}, {0.F}); });
        invalid([&] { filtered_distribution(logits, {x}); });
        invalid([&] { filtered_distribution(logits, {1.F, 0, x}); });
    }
    invalid([] { filtered_distribution({}, {}); });
    invalid([] { filtered_distribution(logits, {1.F, 0, 0.F}); });
    invalid([] { filtered_distribution(logits, {-1.F}); });

    const auto a = filtered_distribution(logits, {});
    const auto b = filtered_distribution(tied, {});
    const std::array targets{a, b, full};
    std::array<TokenDraft, 2> drafts{};
    drafts[0].position = 8;
    drafts[0].distribution = a;
    drafts[1].position = 9;
    drafts[1].distribution = b;
    drafts[1].token = 1;
    const auto all = stream.verify(8, targets, drafts);
    check(all.size() == 3 && all[0].accepted && all[1].accepted && !all[2].drafted &&
          all[2].token == stream.sample(full, 10), "bonus position");
    check(stream.verify(10, std::span(targets).last(1), {}).front().token == all[2].token,
          "empty draft");
    drafts[1].distribution = a;
    invalid([&] { stream.verify(8, targets, drafts); }); // impossible q(1)=0
    drafts[1].token = 0;
    const auto partial = stream.verify(8, targets, drafts);
    check(partial.size() == 2 && partial[1].residual && partial[1].token == 1,
          "replacement without bonus");
    invalid([&] { stream.verify(9, targets, drafts); });
    invalid([&] { stream.verify(8, targets, {}); });

    // A one-ulp normalization excess makes rejection possible with no positive residual.
    TokenDraft rounded{};
    rounded.distribution = make_token_distribution_from_probabilities(
        std::array{0U}, std::array{std::nextafter(1.0, 2.0)});
    const auto fallback = decide_token(a, &rounded, 0, std::nextafter(1.0, 0.0), 0.5);
    check(fallback.residual && fallback.token == 0, "empty residual fallback");

    constexpr auto kind = SpeculationRandomDrawClass::serial_target;
    check(stream.uniform(8, kind) != FilteredStream{4711, 123, 8}.uniform(8, kind) &&
          stream.uniform(8, kind) != FilteredStream{4711, 124, 7}.uniform(8, kind),
          "independent lane and session keys");
}

void compare(bool good) {
    constexpr unsigned draws = 250000;
    const auto p = filtered_distribution(logits, {0.8F, 4, 0.85F});
    check(p.tokens().size() == 3 && std::abs(p.probability(1) / p.probability(0) -
          std::exp(-0.375)) < 1e-6, "temperature and nucleus after top-k");
    const std::array targets{p, p};
    std::array<TokenDraft, 1> drafts{};
    auto& d = drafts.front();
    d.distribution = good ? filtered_distribution(logits, {1.F, 4})
                          : filtered_distribution(std::array{0.F, 1.F, 2.F, 3.F, 4.F, 5.F}, {1.F});
    std::array<unsigned, logits.size()> direct{}, spec{};
    unsigned accepted = 0;
    for (unsigned i = 0; i < draws; ++i) {
        d.position = i;
        d.token = stream.propose(d.distribution, i);
        const auto result = stream.verify(i, targets, drafts);
        ++direct[stream.sample(p, i)];
        ++spec[result.front().token];
        accepted += result.front().accepted;
        if (i < 1024) {
            const auto replay = stream.verify(i, targets, drafts);
            check(replay.size() == result.size() && replay.front().token == result.front().token &&
                  replay.back().token == result.back().token, "window replay");
        }
    }
    double l1 = 0, error = 0, overlap = 0;
    for (unsigned j = 0; j < logits.size(); ++j) {
        l1 += std::abs(double(spec[j]) - direct[j]) / draws;
        error += std::abs(double(spec[j]) / draws - p.probability(j));
        overlap += std::min(p.probability(j), d.distribution.probability(j));
        if (!p.probability(j)) check(!spec[j] && !direct[j], "outside target support");
    }
    std::printf("%s draws=%u accepted=%u direct-L1=%.6f target-L1=%.6f\n",
                good ? "good" : "bad", draws, accepted, l1, error);
    check(std::abs(double(accepted) / draws - overlap) < 0.005, "acceptance mass");
    check(l1 < 0.015 && error < 0.012, "filtered distribution mismatch");
}
}  // namespace

int main() {
    edges();
    compare(false);
    compare(true);
}
