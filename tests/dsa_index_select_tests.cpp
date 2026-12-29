#include "strix/hip/core/dsa_index_select.cuh"
#include "strix/models/nemochonk/nano_dsa_bind.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <numeric>
#include <random>
#include <vector>

namespace dsa = strix::hip::core::dsa;
namespace nano = strix::models::nemochonk::nano_dsa;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("DSA contract mismatch");
}

template<unsigned H>
static void scoring() {
    std::array<float, H * 128> q{};
    std::array<float, H> w{};
    std::array<std::uint8_t, 128> key{};
    key[0] = 0x40; // +2
    key[127] = 0xb8; // -1
    float expected = 0;
    for (unsigned h = 0; h < H; ++h) {
        q[h * 128] = float(h);
        q[h * 128 + 127] = 3;
        w[h] = h == H - 1 ? -5.f : 1.f;
        expected += std::max(0.f, 2.f * float(h) - 3.f) * w[h];
    }
    const float actual = dsa::score_cpu<H>(q.data(), w.data(), key.data(), 0.25f);
    check(std::abs(actual - expected * 0.25f / std::sqrt(float(H * 128))) < 1e-6f);
}

static void compare(const std::vector<float> &scores, unsigned n) {
    std::vector<unsigned> ref(n), ids(2048);
    std::iota(ref.begin(), ref.end(), 0U);
    std::stable_sort(ref.begin(), ref.end(), [&](unsigned a, unsigned b) { return scores[a] > scores[b]; });
    ref.resize(2048);
    std::sort(ref.begin(), ref.end());
    check(dsa::select_cpu(scores.data(), n, ids.data()) == 2048 && ids == ref);
    if (dsa::cached_select_rows(n - 1, 1, unsigned(scores.size()))) {
        std::fill(ids.begin(), ids.end(), ~0U);
        check(dsa::rows::select_cpu(scores.data(), n, ids.data()) == dsa::top && ids == ref);
    }
}

struct Store {
    struct Info { std::vector<std::uint64_t> dims; };
    struct Device { float value = 1; const float *p = &value; } device;
    struct Tensor { const Info *info; const Device *dev; };
    std::map<std::string, Info> map;
    Tensor req(const std::string &key) const { return {&map.at(key), &device}; }
    const float *f32(const std::string &) const { return device.p; }
};

int main() {
    using strix::weight::rank_at_most;
    check(rank_at_most({3072, 1536}, 2));
    check(rank_at_most({3072, 1536, 1, 1}, 2));
    check(!rank_at_most({3072, 1536, 2, 1}, 2));
    check(!rank_at_most({3072}, 2));
    check(!rank_at_most({3072, 1, 1, 2}, 1));

    static_assert(dsa::score_rows(8192, 100000) == 671);
    static_assert(dsa::score_rows(8192, 131072) == 512);
    static_assert(dsa::score_elements(8192, 131072) * sizeof(float) == 256U * 1024 * 1024);
    static_assert(dsa::score_elements(13, 100000) == 1300000);
    constexpr unsigned floats = dsa::score_budget / sizeof(float);
    static_assert(dsa::score_elements(~0U, floats) == floats);
    static_assert(dsa::score_elements(~0U, ~0U) == 0);
    static_assert(dsa::score_elements(0, 4096) == 0);
    static_assert(dsa::cached_select_rows(2047, 1, 4096) == 0);
    static_assert(dsa::cached_select_rows(2048, 14336, 16384) == 14336);
    static_assert(dsa::cached_select_rows(16383, 2, 16385) == 1);
    static_assert(dsa::cached_select_rows(16384, 1, 16385) == 0);
    static_assert(dsa::cached_select_rows(2048, ~0U, 4096) == 0);
    static_assert(dsa::cached_select_rows(2048, 1, 1024) == 0);
    static_assert(dsa::score_rows(1, 0) == 0 && dsa::score_rows(1, 67108865) == 0);
    scoring<4>();
    scoring<8>();
    check(dsa::dense_rows(2046, 5) == 2 && dsa::dense_rows(2048, 1) == 0);
    for (unsigned n : {0U, 1U, 2048U}) check(dsa::select_cpu(nullptr, n, nullptr) == 0);
    std::vector<float> scores(16385);
    for (unsigned i = 0; i < scores.size(); ++i) scores[i] = i % 2 ? -0.f : 0.f;
    scores.back() = 100; // future until the final row
    compare(scores, 2049);
    compare(scores, 16385);
    std::mt19937 rng(42);
    for (auto &v : scores) v = float(int(rng() % 101) - 50);
    for (unsigned n : {2049U, 3001U, 8192U, 16384U}) compare(scores, n);
    for (auto &v : scores) v = dsa::sf::u2f(0xbf800000U + unsigned(rng() % 1024));
    compare(scores, 16385);

    struct Config { unsigned hidden = 3072, idx_heads = 4, idx_dim = 128, idx_top_k = 2048; } cfg;
    check(nano::skip_indexer(cfg, 2048) && !nano::skip_indexer(cfg, 2049) && !nano::skip_indexer(cfg, 16, true));
    Store store;
    auto &m = store.map;
    m["indexer.attn_q_b.weight"] = {{3072, 512}};
    m["indexer.attn_k.weight"] = {{3072, 128}};
    m["indexer.proj.weight"] = {{3072, 4}};
    m["indexer.q_norm.weight"] = m["indexer.q_norm.bias"] = {{3072}};
    m["indexer.k_norm.weight"] = m["indexer.k_norm.bias"] = {{128}};
    check(nano::bind(store, "", cfg).attn_q == "indexer.attn_q_b.weight");
    for (auto &entry : m) entry.second.dims.resize(4, 1);
    m["indexer.attn_q.weight"] = {{3072, 512, 1, 1}};
    check(nano::bind(store, "", cfg).attn_q == "indexer.attn_q.weight");
    m["indexer.proj.weight"] = {{3072, 8}};
    try {
        (void)nano::bind(store, "", cfg);
        return 1;
    } catch (const std::invalid_argument &) {}
    cfg.idx_heads = 8;
    try {
        (void)nano::skip_indexer(cfg, 4096);
        return 1;
    } catch (const std::invalid_argument &) {}
}
