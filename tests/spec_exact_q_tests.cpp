#include "strix/spec/block/block_drafter.hpp"
#include "strix/spec/verify/predictable_depth.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <type_traits>

namespace {
using namespace strix::spec;
using Law = ExactDistribution;
using Id = std::uint32_t;
using Prefix = std::span<const Id>;
using Sequence = std::vector<Id>;
constexpr Id unit = Law::denominator;

static_assert(!std::is_default_constructible_v<PredictableFeatures>);
static_assert(std::is_same_v<decltype(&PredictableDepthPolicy::extend),
    bool (PredictableDepthPolicy::*)(std::size_t, const PredictableFeatures&) const noexcept>);

void check(bool ok) {
    if (!ok) throw std::runtime_error("exact proposal gate failed");
}

template<class F>
void invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    check(false);
}

Law sparse(Sequence masses, Id shift = 0) {
    std::vector<Law::Entry> entries;
    for (Id i = 0; i < masses.size(); ++i) {
        const auto m = masses[(i + shift) % masses.size()];
        if (m) entries.push_back({i, m});
    }
    return Law(std::move(entries));
}

enum class Mode { legal, trim, miss };

struct Model {
    Id vocab;
    Mode mode = Mode::legal;
    double temperature = 0;
    bool dense_support = false;

    Law row(Prefix prefix, bool draft) const {
        if (mode == Mode::trim) return sparse({unit * 3 / 4, unit / 4, 0});
        if (mode == Mode::miss) return sparse({unit / 2, unit / 2, 0});
        Id state = 0;
        for (auto id : prefix) state = state * 7 + id + 1;
        if (dense_support) {
            Sequence dense(vocab);
            Id left = unit;
            for (Id i = 0; i + 1 < vocab; ++i) {
                dense[i] = unit / (vocab + i + (draft ? 2 : 0));
                left -= dense[i];
            }
            dense.back() = left;
            return sparse(dense, state + (draft ? 1U : 0U));
        }
        if (temperature > 0) {
            const double a = std::exp((draft ? -0.7 : 0.4) / temperature);
            const double b = std::exp((draft ? 0.2 : -0.3) / temperature);
            const auto x = static_cast<Id>(unit * a / (1 + a + b));
            const auto y = static_cast<Id>(unit * b / (1 + a + b));
            return sparse({x, y, unit - x - y}, state);
        }
        Sequence weights(vocab);
        if (draft && state % 4 == 1) return Law(state % vocab);
        if (draft && state % 4 == 2) return Law((state + 1) % vocab);
        weights[0] = draft ? unit / 2 + 17 : unit / 3;
        weights[1] = draft ? (state ? unit / 4 : 1U) : unit / 5;
        weights[draft ? 2 : vocab - 1] = unit - weights[0] - weights[1];
        if (state % 4 == 3 && draft) weights = {unit / 3, unit / 3, unit - 2 * (unit / 3)};
        return sparse(weights, state + (draft ? 0U : 1U));
    }
};

template<class Choose>
Sequence round_tokens(const Model& model, Sequence history, std::size_t depth, Choose choose) {
    const auto first = history.size();
    const PredictableDepthPolicy policy(depth, model.dense_support ? 0 : unit / 2);
    auto block = policy.propose(first, [&](Prefix prefix) {
        history.resize(first);
        history.insert(history.end(), prefix.begin(), prefix.end());
        return model.row(history, true);
    }, choose);
    if (!block.tokens.empty()) {
        const auto last = block.tokens.back();
        const bool weak = block.q.back().mass(last) < unit / 2;
        const bool suffix_hit = last == 0;
        if ((model.mode == Mode::trim && weak) || (model.mode == Mode::miss && !suffix_hit)) {
            // Illegal one-row filter discards y and requests a fresh target
            // draw. Replaying the same virtual draft would undo the trim.
            check(block.tokens.size() == 1);
            history.resize(first);
            const auto fallback = model.row(history, false);
            return {choose(first, strix::SpeculationRandomDrawClass::serial_target,
                           fallback.support(), unit)};
        }
    }
    history.resize(first);
    std::vector<Law> target;
    for (auto id : block.tokens) {
        target.push_back(model.row(history, false));
        history.push_back(id);
    }
    target.push_back(model.row(history, false));
    return verify_round_exact(block.proposal(), target, model.row(history, true), first, choose);
}

// Replay the production round once per leaf. Each branch stands for all
// integer tickets producing that outcome, including discarded draft tails.
struct Tree {
    struct Branch { std::size_t index, count; };
    std::vector<Branch> path;
    std::size_t cursor = 0;
    double probability = 1;

    Id operator()(std::uint64_t, strix::SpeculationRandomDrawClass, std::span<const Law::Entry> weights, Id total) {
        if (cursor == path.size()) path.push_back({0, 0});
        auto& branch = path[cursor++];
        branch.count = 0;
        Id sum = 0, selected = 0;
        for (auto [id, mass] : weights) {
            sum += mass;
            if (mass && branch.count++ == branch.index) {
                probability *= double(mass) / total;
                selected = id;
            }
        }
        check(sum == total && branch.index < branch.count);
        return selected;
    }

    bool next() {
        check(cursor == path.size());
        cursor = 0;
        probability = 1;
        while (!path.empty()) {
            if (++path.back().index < path.back().count) return true;
            path.pop_back();
        }
        return false;
    }
};

std::size_t encode(Prefix seq, Id vocab) {
    std::size_t key = 0;
    for (auto id : seq) key = key * vocab + id;
    return key;
}

void complete(const Model& model, Sequence& seq, std::size_t horizon, double weight, std::vector<double>& out) {
    if (seq.size() == horizon) {
        out.at(encode(seq, model.vocab)) += weight;
        return;
    }
    const auto p = model.row(seq, false);
    for (auto [id, mass] : p.support()) {
        seq.push_back(id);
        complete(model, seq, horizon, weight * mass / unit, out);
        seq.pop_back();
    }
}

std::vector<double> reference(const Model& model, std::size_t horizon) {
    std::size_t count = 1;
    for (std::size_t i = 0; i < horizon; ++i) count *= model.vocab;
    std::vector<double> result(count);
    Sequence seq;
    complete(model, seq, horizon, 1, result);
    return result;
}

void enumerate(Model model, std::size_t depth) {
    // Compare fixed-length sequences. Conditioning on the emitted length
    // would select accepted prefixes and invalidate the target oracle.
    const auto horizon = model.mode == Mode::legal ? depth + 1 : 1;
    const auto expected = reference(model, horizon);
    std::vector<double> observed(expected.size());
    Tree tree;
    unsigned leaves = 0;
    do {
        auto seq = round_tokens(model, {}, depth, std::ref(tree));
        if (seq.size() > horizon) seq.resize(horizon);
        complete(model, seq, horizon, tree.probability, observed);
        ++leaves;
    } while (tree.next());
    double error = 0;
    for (std::size_t i = 0; i < expected.size(); ++i)
        error = std::max(error, std::abs(observed[i] - expected[i]));
    std::printf("mode=%d vocab=%u depth=%zu leaves=%u sequences=%zu max_err=%.12g P(0)=%.9g\n",
                int(model.mode), model.vocab, depth, leaves, expected.size(), error, observed.front());
    check(model.mode == Mode::legal ? error <= 1e-12 : error > 1e-3);
    if (model.mode == Mode::miss) check(observed[0] == 0.75);
}

Sequence generate(const Model& model, std::uint64_t seed, std::size_t width, std::size_t length) {
    Sequence history;
    const ExactCounter counter({seed, 123, 456});
    while (history.size() < length) {
        const auto next = round_tokens(model, history, std::min(width, length - history.size() - 1), counter);
        history.insert(history.end(), next.begin(), next.end());
    }
    return history;
}

void statistics(double temperature) {
    const Model model{3, Mode::legal, temperature};
    constexpr unsigned draws = 120000;
    const auto expected = reference(model, 3);
    std::vector<unsigned> counts(expected.size());
    for (unsigned i = 0; i < draws; ++i)
        ++counts.at(encode(generate(model, i, 2, 3), 3));
    double chi = 0;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        const auto mean = draws * expected[i];
        check(mean >= 5);
        chi += (counts[i] - mean) * (counts[i] - mean) / mean;
    }
    // Survival probability for 27 cells (26 degrees of freedom).
    double term = std::exp(-chi / 2), tail = term;
    for (int j = 1; j < 13; ++j) tail += term *= chi / (2 * j);
    std::printf("T=%g draws=%u chi2=%.8g df=26 p=%.8g\n", temperature, draws, chi, tail);
    check(tail > 0.001 && tail < 0.999);
}

void contracts() {
    invalid([] { (void)sparse({unit - 1}); });
    invalid([] { (void)sparse({unit, 1}); });
    invalid([] { (void)Law({{3, 1}, {3, unit - 1}}); });
    invalid([] { (void)decide_token(Law(1), Law(2), 1, 0, {}); });
    Block block;
    block.drafts = {8};
    check(block.proposal().distribution(0).mass(8) == unit);
    BlockProposal proposal{{8}, {1.0}};
    const std::vector<Law> p{Law(8), Law(7)};
    check(verify_round_exact(proposal.proposal(), p, Law(4), 0, ExactCounter({})) == Sequence{8, 7});
    proposal.q.emplace_back(8);
    proposal.clear();
    check(proposal.q.empty());
    const Model model{3, Mode::legal, 0.9};
    for (unsigned seed = 0; seed < 100; ++seed) {
        const auto baseline = generate(model, seed, 4, 64);
        for (auto width : {0U, 1U, 2U, 4U, 16U})
            check(generate(model, seed, width, 64) == baseline);
    }
    std::puts("replay passed: 100 seeds x 64 tokens, widths 0/1/2/4/16");
}
}  // namespace

int main() {
    contracts();
    for (Id vocab = 3; vocab <= 5; ++vocab)
        for (unsigned depth = 0; depth <= 4; ++depth) enumerate({vocab}, depth);
    enumerate({5, Mode::legal, 0, true}, 4);
    enumerate({3, Mode::trim}, 1);
    enumerate({3, Mode::miss}, 1);
    for (double t : {0.5, 1.0, 1.8}) statistics(t);
}
