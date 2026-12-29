#include "models/nemochonk/nano_dflash_driver.hpp"
#include <iostream>

namespace {
namespace df = strix::models::nemochonk::nano_dflash;
using std::size_t;
using Ids = std::array<std::uint32_t, 4>;

void check(bool ok) {
    if (!ok) throw std::runtime_error("K4 parity failure");
}

void compare(df::DFlashView v, const df::DFlashRuntime* model = nullptr) {
    std::vector<float> taps(v.taps), a(df::k4_workspace(v)), b(a.size()+1, -999.f);
    for (size_t i = 0; i < taps.size(); ++i)
        taps[i] = (static_cast<float>(i % 71) - 35.f) / 32.f;
    Ids ref{}, got{};
    check(!df::draft_k4_fast(v, taps.data(), 0, b.data(), a.size()-1, got.data()));
    check(!df::draft_k4_fast(v, taps.data(), static_cast<std::uint32_t>(v.vocab),
                             b.data(), a.size(), got.data()));
    for (auto anchor : {0u, static_cast<std::uint32_t>(v.vocab-1)}) {
        check(df::draft_k4(v, taps.data(), anchor, a.data(), a.size(), ref.data()));
        check(df::draft_k4_fast(v, taps.data(), anchor, b.data(), a.size(), got.data()));
        check(got == ref && b.back() == -999.f);
        // Context, normalized rows, final slots, Q, K, V and attention.
        // FF and projection temporaries are repurposed by the tiled head.
        float error = 0;
        for (size_t i = 0; i < 30*v.d; ++i) {
            const float delta = std::abs(a[i]-b[i]);
            check(delta <= 1e-4f);
            error = std::max(error, delta);
        }
        if (model) {
            std::vector<float> storage(v.scratch_floats());
            df::DFlashRunner runner(*model, {storage});
            check(runner.draft_block(taps, anchor, ref) && got == ref);
        }
        std::cout << "anchor=" << anchor << " max_abs=" << error << " IDs matched 4/4\n";
        for (float& x : taps) x = -x;
    }
}

void synthetic(size_t rank) {
    constexpr size_t d = 24;
    std::vector<float> weights;
    auto take = [&](size_t n) {
        const auto start = weights.size();
        weights.resize(start+n);
        return start;
    };
    df::DFlashLayer layers[2]{};
    df::DFlashView v{nullptr, layers, 4, 37, d, rank, 2, 19, take(4*d), take(37),
                     take(37*d), take(d), take(19*(rank ? rank : d)), take(rank*d), take(d), take(d)};
    for (auto& layer : layers)
        layer = {take(d), take(3*d*d), take(d*d), take(d), take(4*d*d), take(4*d*d)};
    v.weights = weights.data();
    unsigned seed = 43;
    for (auto& x : weights) {
        seed = (seed*73+19)%997;
        x = static_cast<float>(seed)/2000.f - 0.25f;
    }
    compare(v);
    std::fill(weights.begin(), weights.end(), 0.f);
    std::vector<float> work(df::k4_workspace(v)), taps(v.taps);
    Ids ids{1,2,3,4};
    check(df::draft_k4_fast(v, taps.data(), 0, work.data(), work.size(), ids.data()) && ids == Ids{});
    weights[v.embedding+18*(rank ? rank : d)] = std::numeric_limits<float>::infinity();
    const Ids saved{5,6,7,8};
    ids = saved;
    check(!df::draft_k4_fast(v, taps.data(), 0, work.data(), work.size(), ids.data()) && ids == saved);
}
} // namespace

int main(int argc, char** argv) try {
    synthetic(0);
    synthetic(7);
    float x[]{1,2,3,4,5,6,7,8};
    const float c[]{0,1}, s[]{1,0};
    check(df::fast::rope(x, c, s));
    check(std::equal(x, x+8, std::array{-3,2,1,4,-7,6,5,8}.begin()));
    check(!df::fast::rope(x, c, {}));
    if (argc == 2 && *argv[1]) {
        for (auto name : {"dflash_k4.fp16.bin", "dflash_k4.mxfp4.bin"}) {
            std::cout << name << '\n';
            const auto model = df::DFlashRuntime::open(std::filesystem::path(argv[1])/name);
            compare(model.view(), &model);
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
