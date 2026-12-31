#include "strix/models/nemochonk/nano_dflash_gpu.cuh"
#include "strix/models/nemochonk/nano_dflash_runtime.hpp"

#include <iostream>

namespace {
namespace gpu = strix::models::nemochonk::nano_dflash::gpu;
namespace ref = strix::models::nemochonk::nano_dflash::detail;
using ref::Vec;
using std::size_t;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

Vec data_for(size_t n, size_t seed) {
    Vec x(n);
    for (auto& value : x) {
        seed = (seed * 73 + 19) % 997;
        value = static_cast<float>(seed) / 250.f - 2.f;
    }
    return x;
}

void compare(ref::Row actual, ref::Row expected, const char* op) {
    check(actual.size() == expected.size(), op);
    for (size_t i = 0; i < actual.size(); ++i)
        check(std::abs(actual[i] - expected[i]) <= 2e-6f * (1.f + std::abs(expected[i])), op);
}

template<class F>
void parallel(F stage) {
    for (size_t i = 0; i < 7; ++i) stage(gpu::Worker{i, 7});
}

void block(size_t k) {
    constexpr size_t d = 24;
    auto q = data_for(k*d, 5);
    const auto scale = data_for(d, 9);
    std::fill_n(q.begin(), d, 0.f);
    auto original = q;
    parallel([&](auto w) { gpu::rmsnorm(q.data(), scale.data(), q.data(), k, d, w); });
    for (size_t i = 0; i < k; ++i)
        compare(ref::Row(q).subspan(i*d,d), ref::norm(ref::Row(original).subspan(i*d,d), scale), "norm");

    auto keys = data_for((k+2)*d, 23);
    auto values = data_for(keys.size(), 97);
    for (auto& x : keys) x *= 500.f;
    std::vector<Vec> kr, vr;
    for (size_t i = 0; i < k+2; ++i) {
        kr.emplace_back(keys.data()+i*d, keys.data()+(i+1)*d);
        vr.emplace_back(values.data()+i*d, values.data()+(i+1)*d);
    }
    Vec y(k*d);
    parallel([&](auto w) {
        check(gpu::attention(q.data(), keys.data(), values.data(), y.data(), k, d, w), "shape");
    });
    for (size_t i = 0; i < k; ++i)
        compare(ref::Row(y).subspan(i*d,d), ref::attention(ref::Row(q).subspan(i*d,d), kr, vr), "attention");
    check(!gpu::attention(q.data(), keys.data(), values.data(), y.data(), 9, d), "oversized K");

    const auto matrix = data_for(5*d, 8);
    Vec result(k*5);
    gpu::linear(y.data(), matrix.data(), result.data(), 1, d, 5);
    compare(ref::Row(result).first(5), ref::linear(ref::Row(y).first(d), matrix), "gemv");
    std::fill(result.begin(), result.end(), 1.f);
    parallel([&](auto w) { gpu::linear(y.data(), matrix.data(), result.data(), k, d, 5, true, w); });
    parallel([&](auto w) { gpu::silu(result.data(), result.size(), w); });
    for (size_t i = 0; i < k; ++i) {
        auto expected = ref::linear(ref::Row(y).subspan(i*d,d), matrix);
        for (auto& x : expected) {
            x += 1.f;
            x /= 1.f + std::exp(-x);
        }
        compare(ref::Row(result).subspan(i*5,5), expected, "residual gemm + silu");
    }
}

void head(size_t rank) {
    constexpr size_t d = 11, vocab = 37;
    const auto r = rank ? rank : d;
    const auto up = data_for(d*rank, 12);
    auto embedding = data_for(vocab*r, 71);
    Vec tmp(rank);
    std::uint32_t id = 0;
    for (size_t seed = 1; seed <= 8; ++seed) {
        const auto x = data_for(d, seed);
        Vec projected = x;
        if (rank) {
            projected.assign(rank, 0.f);
            for (size_t i = 0; i < d; ++i)
                for (size_t j = 0; j < rank; ++j) projected[j] += x[i]*up[i*rank+j];
        }
        const auto scores = ref::linear(projected, embedding);
        const auto best = std::max_element(scores.begin(), scores.end()) - scores.begin();
        check(gpu::output_head(x.data(), up.data(), embedding.data(), d, rank, vocab, tmp.data(), id), "head");
        if (rank) compare(tmp, projected, "rank");
        check(id == static_cast<std::uint32_t>(best), "token");
        embedding.back() = std::numeric_limits<float>::quiet_NaN();
        check(!gpu::output_head(x.data(), up.data(), embedding.data(), d, rank, vocab, tmp.data(), id), "NaN");
        embedding.back() = 0.f;
    }
}
} // namespace

int main() try {
    block(4);
    block(8);
    head(3);
    head(0);
    std::uint32_t id = 99;
    float logits[] = {-4.f, -1.f, -1.f, -2.f};
    check(gpu::greedy_argmax(logits, 4, id) && id == 1, "tie");
    logits[3] = -std::numeric_limits<float>::infinity();
    check(!gpu::greedy_argmax(logits, 4, id), "infinity");
    std::cout << "Nano DFlash CPU parity passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
