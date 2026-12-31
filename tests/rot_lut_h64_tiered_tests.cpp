#include "strix/weight/rot_lut_h64_tiered.hpp"

#include <cstdio>
#include <random>

namespace h = strix::weight::rot_lut::h64;

void require(bool ok) {
    if (!ok) throw std::runtime_error("H64 assertion failed");
}

void rejects(auto f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid input accepted");
}

double compare(bool tails, bool extra) {
    constexpr std::size_t n = 51200;
    std::vector<float> x(n);
    std::mt19937 gen(103);
    std::normal_distribution<float> gaussian;
    for (auto& v : x) v = gaussian(gen);
    if (tails)
        for (std::size_t i = 0; i < n; i += 199) x[i] *= 24;
    const auto run = [&](bool adaptive, bool residual) {
        const auto bytes = h::encode(x, 100, 512, residual, adaptive);
        require(bytes.size() == (residual ? 16768 : 16512));
        const auto y = h::decode(bytes, 100, 512, residual);
        require(y.size() == n);
        double mse = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double d = double(x[i]) - y[i];
            mse += d * d;
        }
        mse /= n;
        std::printf("%s %s residual=%d bytes=%zu MSE=%.8f RMSE=%.8f\n",
                    tails ? "outliers" : "Gaussian", adaptive ? "tiered" : "fixed",
                    int(residual), bytes.size(), mse, std::sqrt(mse));
        return mse;
    };
    const double fixed = run(false, extra);
    const double tiered = run(true, extra);
    require(tiered > 0 && tiered < fixed);
    return tiered;
}

int main() {
    constexpr auto f = h::layout(7168, 1536);
    static_assert(f.bytes == 3543936 && h::layout(1536, 7168).bytes == f.bytes);
    static_assert(f.bpw() > 2.57505 && f.bpw() < 2.57515);
    static_assert(h::layout(1, 12800, true).residual == 64);
    std::printf("F422 %.9f bpw, projected savings %.6f GiB\n", f.bpw(),
                (2.75 - f.bpw()) * double(f.weights) * 512 * 2 * 36 / 8 / 1073741824);
    rejects([] { h::layout(0, 64); });
    rejects([] { h::layout(1, 65); });
    rejects([] { h::layout(SIZE_MAX, 64); });
    std::vector<float> x(201 * 64);
    const auto zero = h::encode(x, 201, 64, true);
    require(h::decode(zero, 201, 64, true) == x);
    rejects([&] { h::encode(x, 200, 64); });
    x.back() = -8.F;
    const auto spike = h::encode(x, 201, 64, true);
    const auto recovered = h::decode(spike, 201, 64, true);
    require(std::abs(recovered.back() + 8.F) < .01F);
    require(std::all_of(recovered.begin(), recovered.end() - 1, [](float v) { return v == 0; }));
    x.front() = std::numeric_limits<float>::infinity();
    rejects([&] { h::encode(x, 201, 64); });
    auto bad = zero;
    const auto invalid = [&] { rejects([&] { h::decode(bad, 201, 64, true); }); };
    bad.pop_back();
    invalid();
    bad = zero;
    bad.push_back(0);
    invalid();
    const auto base = h::layout(201, 64).base;
    for (auto i : std::array<std::size_t, 7>{3, 4, 24, base - 21, base + 1, base + 65, zero.size() - 1}) {
        bad = zero;
        bad[i] = 255;
        invalid();
    }
    bad = zero;
    bad[base + 4] = 0;
    invalid();
    for (bool tails : {false, true})
        require(compare(tails, true) < compare(tails, false));
}
