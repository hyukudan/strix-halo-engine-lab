#include "strix/attn/gdp_linear_attention.hpp"
#include "strix/attn/selected_mqa_reference.hpp"
#include "strix/exec/gpu_rows.cuh"
#include "strix/moe/planar_experts.hpp"
#include <iostream>
#include <random>
#ifdef STRIX_ROW_TIERSTREAM
#include "nemochonk/tiers.hpp"
#endif
using namespace strix;
using namespace strix::exec::gpu_rows;
Vec sample(unsigned n) {
    static std::mt19937 gen(37);
    Vec v(n);
    for (auto &x : v)
        x = float(int(gen() % 257) - 128) / 128;
    return v;
}
void compare(Row a, Row b) {
    if (a.size() != b.size())
        throw std::runtime_error("size");
    float err = 0;
    for (unsigned i = 0; i < a.size(); i++) {
        if (!std::isfinite(a[i] - b[i]))
            throw std::runtime_error("nonfinite");
        err = std::max(err, std::abs(a[i] - b[i]));
    }
    std::cout << "max_abs " << err << std::endl;
    if (err >= 1e-4f)
        throw std::runtime_error("error");
}
void gdp_test() {
    attn::gdp::State cpu({40, 128, 64, 4, 3, -20, 1e-5f, true});
    Recurrent<128, 64, 3, 4> gpu(40);
    auto taps = sample(40 * 704 * 4), a = sample(40), b = sample(40), gain = sample(2560);
    for (int t = 0; t < 8; t++) {
        auto x = sample(40 * 704), beta = sample(120), decay = sample(40), gate = sample(2560);
        compare(cpu.step(x, taps, beta, decay, a, b, gate, gain),
                gpu.step(x, taps, beta, decay, a, b, gate, gain));
        compare(cpu.recurrent(), gpu.memory.get());
    }
}
Vec round_cache(Vec x) {
    for (float &v : x)
        v = sf::e4m3(sf::e4m3_encode(v));
    return x;
}
void dsa_test() {
    Cache scaled(1, 256, 0, 1);
    Ids first{0};
    Vec extremes(256, 1024.f);
    std::fill_n(extremes.begin(), 128, 0.0001220703125f);
    compare(scaled.step(Vec(256), Vec(256), extremes, {}, {}, {}, first), extremes);
    attn::MqaHistory cpu;
    Cache cache(1048576, 256, 128, 3), reuse(131072, 256, 0, 3);
    Ids ids;
    for (int t = 0; t < 9; t++) {
        auto q = sample(8192), k = sample(256), v = sample(256), key = sample(128), iq = sample(1024),
             w = sample(8);
        auto ref = cpu.step({32, 1, 256, 8, 128, 3, true, true, true}, q,
                            {round_cache(k), round_cache(v), round_cache(key)}, iq, w);
        compare(ref, cache.step(q, k, v, key, iq, w, ids));
        compare(ref, reuse.step(q, k, v, {}, {}, {}, ids));
    }
}
void boundary_test() {
    // Exercise the final absolute address, a tied prefix and the 2048-row cutoff.
    Cache cache(1048576, 256, 128, 2048);
    cache.kv.zero();
    cache.index.zero();
    cache.kv_scales.zero();
    cache.index_scales.zero();
    cache.used = cache.capacity - 1;
    Ids ids;
    Vec q(8192), k(256), v(256, 2.f), key(128, 1.f), iq(1024, 1.f), weights(8, 1.f);
    auto result = cache.step(q, k, v, key, iq, weights, ids);
    if (ids.front() != cache.capacity - 1 || ids.back() != 2046)
        throw std::runtime_error("long prefix ordering");
    compare(result, Vec(q.size(), 2.f / 2048));
    try {
        cache.step(q, k, v, key, iq, weights, ids);
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("prefix overflow");
}
void moe_test() {
    // Bias ranks the second expert first, but its unbiased mass is smaller.
    Buffer<> scores(Vec{0.f, -std::log(3.f), 2.f}), offsets(Vec{0.f, 2.f, -4.f}), mass(2);
    Buffer<unsigned> ids(2);
    route<<<1, 1>>>(scores.p, offsets.p, 3, 2, ids.p, mass.p);
    if (ids.get() != Ids{1, 0})
        throw std::runtime_error("biased ranking");
    compare(mass.get(), Vec{1.f / 3, 2.f / 3});
    constexpr unsigned L = 1536, H = 7168, N = L * H / 32;
    std::vector<Byte> planar(N * 34), b17(N * 34);
    for (unsigned m = 0; m < 2; m++) {
        auto p = planar.data() + m * N * 17;
        for (unsigned i = 0; i < N; i++) {
            auto b = b17.data() + (m * N + i) * 17;
            b[0] = p[N * 16 + i] = 116 + i % 3;
            for (unsigned j = 0; j < 16; j++)
                p[i * 16 + j] = Byte((i * 37 + j * 19) % 256);
            for (unsigned j = 0; j < 16; j++) {
                auto a = p[i * 16 + j / 2], c = p[i * 16 + 8 + j / 2];
                b[j + 1] = ((a >> (4 * (j % 2))) & 15) | ((c >> (4 * (j % 2))) << 4);
            }
        }
    }
    moe::latent::Contract c{5632, L, H, 1, 1, 3.16f, 1e-5f, 16};
    auto e = moe::latent::planar_experts(c, planar)[0];
    auto z = sample(L);
    auto h = e.w1.apply(z, H);
    for (auto &a : h) {
        a = 16 * std::tanh(std::max(a, 0.f) / 16);
        a *= a;
    }
    auto ref = e.w2.apply(h, L);
    for (auto &a : ref)
        a *= c.scale;
    Vec logits(512), bias(512);
    for (unsigned i = 0; i < 512; i++)
        bias[i] = float(i) / 512;
    for (auto layout : {Layout::planar, Layout::b17}) {
        unsigned next = 512;
        auto y =
            mixture(logits, bias, 10, c.scale, z, H, 16, layout, [&](unsigned id) -> std::span<const Byte> {
                if (id != --next)
                    throw std::runtime_error("route");
                return layout == Layout::planar ? planar : b17;
            });
        compare(ref, y);
    }
}
void mtp_test() {
    // Compare the scheduler to target-only decoding across round boundaries.
    for (unsigned wrong = 0; wrong <= 3; wrong++) {
        unsigned committed = 0, cursor = 0;
        auto y = greedy(
            {1.f}, 12, 11, 3,
            [&](unsigned id) {
                if (id != ++committed)
                    throw std::runtime_error("target rollback");
                return Vec{float(id + 1)};
            },
            [&](const Vec &, unsigned id) {
                if (++cursor != id && id < 20)
                    throw std::runtime_error("cache rollback");
                return Vec{float(id + 1 + ((id % 4 == wrong && wrong != 0) ? 20 : 0))};
            },
            [](Row x) { return unsigned(x[0]); }, cursor);
        if (y != Ids{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11} || cursor != committed)
            throw std::runtime_error("greedy verification");
    }
    auto fusion = sample(32 * 64), head = sample(64 * 32);
    Vec hidden = sample(32), cpu = hidden;
    Ids draft, target;
    for (int t = 0; t < 3; t++) {
        auto e = sample(32);
        hidden.insert(hidden.end(), e.begin(), e.end());
        cpu.insert(cpu.end(), e.begin(), e.end());
        hidden = project(fusion, hidden, 32);
        cpu = moe::latent::project(fusion, cpu, 32);
        auto a = project(head, hidden, 64), b = moe::latent::project(head, cpu, 64);
        draft.push_back(std::max_element(a.begin(), a.end()) - a.begin());
        target.push_back(std::max_element(b.begin(), b.end()) - b.begin());
    }
    target.push_back(73);
    for (unsigned i = 0; i <= 3; i++) {
        auto v = target;
        v[i] = 73;
        auto s = verify(draft, v, 99);
        if (s.accepted != i || s.bonus != 73)
            throw std::runtime_error("accept");
    }
    if (verify(draft, target, draft[0]).accepted)
        throw std::runtime_error("stop");
}
#ifdef STRIX_ROW_TIERSTREAM
void tier_test(const std::string &path) {
    namespace nc = strix::nemochonk;
    constexpr size_t bytes = nc::recipe::unit_bytes;
    constexpr auto gib = nc::recipe::GiB;
    Vec logits(512), bias(512), z = sample(1536);
    for (unsigned j = 0; j < 10; ++j)
        logits[511 - 55 * j] = 2.f + j / 8.f;
    std::ifstream file(path + ".bin", std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<Byte> data(bytes);
    auto fetch = [&](unsigned id) -> std::span<const Byte> {
        file.seekg(id * bytes);
        file.read(reinterpret_cast<char *>(data.data()), bytes);
        return data;
    };
    auto ref = mixture(logits, bias, 10, 3.16f, z, 7168, 16, Layout::planar, fetch);
    // Independent Phase 3 CPU matrix decoder. The ten positive logits
    // outrank all other experts and are strictly increasing in j.
    Vec cpu(z.size());
    double sum = 0;
    for (unsigned j = 0; j < 10; ++j)
        sum += 1 / (1 + std::exp(-double(logits[511 - 55 * j])));
    for (int j = 9; j >= 0; --j) {
        auto id = 511 - 55 * j;
        auto expert = moe::latent::planar_experts({5632, 1536, 7168, 1, 1, 3.16f, 1e-5f, 16}, fetch(id))[0];
        auto h = expert.w1.apply(z, 7168);
        for (auto &v : h) {
            v = 16 * std::tanh(std::max(v, 0.f) / 16);
            v *= v;
        }
        auto y = expert.w2.apply(h, 1536);
        for (unsigned i = 0; i < cpu.size(); ++i)
            cpu[i] += float(3.16 / sum / (1 + std::exp(-double(logits[id]))) * y[i]);
    }
    if (std::none_of(ref.begin(), ref.end(), [](float x) { return x != 0; }))
        throw std::runtime_error("empty reference");
    float error = 0;
    for (unsigned i = 0; i < cpu.size(); ++i)
        error = std::max(error, std::abs(cpu[i] - ref[i]));
    std::cout << "CPU max absolute error " << error << "\n";
    if (!(error < 1e-6f))
        throw std::runtime_error("CPU oracle mismatch");
    TierOptions opts;
    opts.pinned = 2 * gib;
    opts.save = path + ".seed";
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<std::unique_ptr<GatedBank>> banks;
        banks.push_back(nc::open_bank(path, opts, 1, 3 * gib, 3 * gib));
        auto actual = mixture(logits, bias, 10, 3.16f, z, 7168, 16, Layout::planar,
                              GatedRow{banks, 0, Buffer<Byte>(bytes)});
        if (actual != ref || banks.front()->finish() != 0)
            throw std::runtime_error("DG parity or expert D2H");
        opts.seed = opts.save;
    }
#ifdef __HIPCC__
    std::vector<std::unique_ptr<GatedBank>> pair;
    for (unsigned rank = 0; rank < 2; ++rank)
        pair.push_back(nc::open_bank(path + std::to_string(rank), {}, 1, 3 * gib, 3 * gib, rank, 2));
    auto combined = mixture(logits, bias, 10, 3.16f, z, 7168, 16, Layout::planar,
                            GatedRow{pair, 0, Buffer<Byte>(bytes)});
    if (combined != ref || pair[0]->finish() || pair[1]->finish())
        throw std::runtime_error("EP2 parity or expert D2H");
    std::cout << "EP2 local ranks match\n";
#endif
    std::cout << "512 experts, cold and seeded parity, expert D2H 0 B\n";
}
#endif
int main(int argc, char **argv) {
#ifdef STRIX_ROW_TIERSTREAM
    if (argc == 3 && std::string(argv[1]) == "tiers") {
        try {
            tier_test(argv[2]);
            return 0;
        } catch (const std::exception &e) {
            std::cerr << e.what() << "\n";
            return 1;
        }
    }
#endif
    if (argc != 2)
        return 2;
    std::string mode = argv[1];
    if (mode == "gdp")
        gdp_test();
    else if (mode == "dsa") {
        dsa_test();
        boundary_test();
    } else if (mode == "moe")
        moe_test();
    else if (mode == "mtp")
        mtp_test();
    else
        return 2;
}
