#include "strix/weight/rot_lut_h64_combined.hpp"

#include <cstdio>
#include <random>

namespace h = strix::weight::rot_lut::h64;
namespace c = h::combined;
namespace a = strix::weight::rot_lut::adaptive;

static void require(bool ok) {
    if (!ok) throw std::runtime_error("combined H64 check failed");
}

static double squared(std::span<const float> x, std::span<const float> y) {
    require(x.size() == y.size());
    double sum = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double d = double(x[i]) - y[i];
        sum += d * d;
    }
    return sum;
}

static void measure(unsigned kind, const char* name) {
    constexpr unsigned count = 256, weights = count * 64;
    // Logical lane bytes, excluding host struct padding. Reserve the full
    // four-bit ID plane for adaptive, without borrowing scale bits.
    constexpr std::size_t fixed = count * (a::lut::kCodes + 2);
    constexpr auto budget = fixed + count / 2;
    static_assert(budget == 5760 && c::layout(count, 64, true).bytes == 5504);
    static_assert(c::layout(count, 64, true).residual == 84);
    std::vector<float> input;
    std::mt19937 rng(103 + kind);
    const auto uniform = [&] { return (rng() + 0.5) / 4294967296.0; };
    const auto normal = [&] {
        return static_cast<float>(std::sqrt(-2 * std::log(uniform())) * std::cos(6.283185307179586 * uniform()));
    };
    double base = 0, adaptive = 0;
    for (unsigned n = 0; n < count; ++n) {
        a::Block x{};
        float prev = normal();
        for (auto& v : x) {
            v = kind == 0 ? 0.98F * prev + 0.199F * normal() : normal();
            prev = v;
        }
        if (kind == 2) x[n % 64] = static_cast<float>((n % 2 ? -10 : 10) / std::sqrt(0.01 + uniform()));
        input.insert(input.end(), x.begin(), x.end());
        a::Encoded q{};
        const auto rotated = a::rotate(x, 0);
        require(a::fit::search<a::Book>(rotated.data(), q.pairs) == a::fit::Status::ok);
        base += squared(x, a::decode(q));
        adaptive += squared(x, a::decode(a::encode(x)));
    }
    const auto tiers = h::encode(input, count, 64);
    const auto plain = c::encode(input, count, 64);
    const auto image = c::encode(input, count, 64, true);
    const double tiered = squared(input, h::decode(tiers, count, 64));
    const double joint = squared(input, c::decode(plain, count, 64));
    const double combined = squared(input, c::decode(image, count, 64, true));
    require(adaptive < base && joint < tiered && combined < joint);
    const auto report = [&](const char* arm, std::size_t bytes, double error) {
        require(bytes <= budget && std::isfinite(error));
        const double mse = error / weights;
        std::printf("%s %-26s bytes=%zu bpw=%.12g unused=%zu MSE=%.10g RMSE=%.10g MSE-win=%+.3f%%\n",
                    name, arm, bytes, 8.0 * bytes / weights, budget - bytes, mse, std::sqrt(mse),
                    100 * (1 - error / base));
    };
    std::printf("256 H64 blocks, common cap %zu bytes (%.12g bpw), win vs fixed\n",
                budget, 8.0 * budget / weights);
    report("fixed", fixed, base);
    report("tiered", tiers.size(), tiered);
    report("adaptive", budget, adaptive);
    report("tiered+adaptive+residual", image.size(), combined);
}

int main() {
    static_assert(c::layout(200, 64, true).residual == 64);
    h::Group zero{};
    auto data = c::encode(zero, 1, 64, true);
    require(squared(zero, c::decode(data, 1, 64, true)) == 0);
    for (const auto index : {c::layout(1, 64, true).base + 3, data.size() - 1}) {
        data[index] = 0x80;
        bool rejected = false;
        try { (void)c::decode(data, 1, 64, true); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected);
        data[index] = 0;
    }
    measure(0, "correlated");
    measure(1, "Gaussian");
    measure(2, "heavy-tail");
}
