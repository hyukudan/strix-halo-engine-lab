#include "strix/models/magi2/magi2_tier_policy.hpp"

#include <array>
#include <iomanip>
#include <iostream>
#include <string>
#include <source_location>

namespace {
using namespace strix::magi2;
using Key = TierPolicy::Key;
using Mode = TierPolicy::Mode;
using enum TierPolicy::Source;
constexpr Key steps = 16, top = 8, requests = steps * moe_layers * top;

void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) std::cerr << loc.line() << std::endl;
    if (!ok) throw std::runtime_error("tier policy invariant failed");
}

void unit_tests() {
    TierPolicy a(Mode::lru, 1, 4, 1, 1, {}, {0,1,2,3});
    check(a.access(2) == ram && a.source(3) == ram);
    check(a.access(0) == ssd && a.source(3) == ssd && a.access(2) == ram);
    const Key history[]{0,0,0,1};
    TierPolicy b(Mode::pinned, 1, 4, 1, 1, history, {0,1,2,3});
    check(b.access(2) == ssd && b.access(2) == ram && b.access(0) == device);
    TierPolicy c(Mode::decay, 1, 4, 1, 1, history, {0,1,2,3});
    check(c.access(2) == ssd && c.source(0) == device);
    for (int i = 0; i < 8; ++i) c.finish_step();
    check(c.access(2) == ram && c.source(2) == device);
    TierPolicy d(Mode::temporal, 1, 4, 1, 1, history, {0,1,2,3});
    d.access(1);
    d.finish_step();
    check(d.access(1) == device);
    d.access(0);
    check(d.source(1) == device);
    d.finish_step();
    d.finish_step();
    d.access(0);
    check(d.source(0) == device);
    const Key skew[]{0,0,0,0,4,5,6,7};
    TierPolicy e(Mode::entropy, 2, 4, 4, 1, skew, {0,1,2,3,4,5,6,7});
    check(e.device_budget(0) == 1 && e.device_budget(1) == 3);
    check(e.access(2) == ssd && e.source(0) == ssd && e.source(4) == ram);
    TierPolicy empty(Mode::lru, 1, 1, 0, 0, {}, {0});
    check(empty.access(0) == ssd && empty.access(0) == ssd);
}

std::vector<Key> trace(double exponent, bool correlated) {
    std::mt19937_64 rng(3107);
    std::vector<double> cdf;
    double sum = 0;
    for (Key i = 1; i <= experts_per_layer; ++i)
        cdf.push_back(sum += std::pow(static_cast<double>(i), -exponent));
    std::uniform_real_distribution<double> draw(0, sum);
    std::bernoulli_distribution reuse(0.7);
    std::vector<Key> out;
    for (Key step = 0; step < 8192 + steps; ++step) {
        for (Key layer = 0; layer < moe_layers; ++layer) {
            std::array<Key, top> keys{};
            Key count = 0;
            if (correlated && step) {
                const Key prev = out.size() - moe_layers * top;
                for (Key j = 0; j < top; ++j)
                    if (reuse(rng)) keys[count++] = out[prev + j];
            }
            while (count < top) {
                const auto it = std::lower_bound(cdf.begin(), cdf.end(), draw(rng));
                const Key k = layer * experts_per_layer + static_cast<Key>(it - cdf.begin());
                if (std::find(keys.begin(), keys.begin() + count, k) == keys.begin() + count)
                    keys[count++] = k;
            }
            out.insert(out.end(), keys.begin(), keys.end());
        }
    }
    return out;
}

void report(const char* name, Key v, Key r, Key misses, double cost) {
    check(v + r + misses == requests);
    const double per_step = static_cast<double>(misses) / steps;
    constexpr double pct = 100.0 / requests;
    std::cout << name << ' ' << v << ' ' << r << ' ' << misses << ' '
              << pct * static_cast<double>(v) << ' ' << pct * static_cast<double>(r)
              << ' ' << pct * static_cast<double>(v + r) << ' ' << per_step
              << ' ' << per_step * cost << '\n';
}
} // namespace

int main(int argc, char** argv) {
    unit_tests();
    if (argc == 1) return 0;
    if (argc != 4) return 2;
    const Key v = std::stoull(argv[1]), r = std::stoull(argv[2]);
    const double cost = std::stod(argv[3]);
    check(v >= requests && cost > 0);
    std::cout << std::fixed << std::setprecision(6)
              << "policy VRAM RAM SSD VRAM% RAM% combined% SSD/step predicted_serial_SSD_ms/step\n";
    for (double z : {0., 0.8, 1., 1.2, -1.}) {
        const auto all = trace(std::abs(z), z < 0);
        const std::span<const Key> input(all);
        const auto scored = input.last(requests);
        std::cout << "Zipf " << std::abs(z) << (z < 0 ? " reuse=70%" : "") << '\n';
        std::set<Key> distinct(scored.begin(), scored.end());
        report("cold-LRU", requests - distinct.size(), 0, distinct.size(), cost);
        for (auto [mode, name] : {std::pair{Mode::lru,"LRU"}, {Mode::decay,"decay"},
                                  {Mode::pinned,"pinned"}, {Mode::temporal,"temporal"},
                                  {Mode::entropy,"entropy"}}) {
            auto policy = tier_policy(mode, v, r, input.first(input.size() - requests), 101);
            Key a = 0, b = 0, m = 0, n = 0;
            for (Key k : scored) {
                switch (policy.access(k)) {
                case device: ++a; break;
                case ram: ++b; break;
                case ssd: ++m; break;
                }
                if (++n % (moe_layers * top) == 0) policy.finish_step();
            }
            report(name, a, b, m, cost);
        }
    }
}
