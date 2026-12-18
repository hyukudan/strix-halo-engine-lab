// Host plan of the DSpark candidate Markov chain over a whole-vocabulary domain (strix/spec/dspark/markov_cand_plan.hpp),
// the ERNIE binding's readout contract (src/ernie/hip/dspark/ernie_dspark_device.hpp chain_lanes):
//   - switches and resolution (counts refused, never ignored; the full readout stays for every unmet precondition);
//   - H split, norm order, consecutive proposal rows, the lane reply words and their admission;
//   - a host model of the hinged readout scores(v) = hinges(z_v + B(w1[prev] . w2[v])) over a small vocabulary, read
//     row by row with prev = the previous pick: the candidate chain (each half's top-C of z, ties by lower position, plus
//     H) gives the full readout's pick whenever that pick is a candidate (exact candidate-set equivalence, every row of
//     every trial), and always when C covers the half; a refused row (nonfinite logit) is not admitted, and the full
//     readout then gives the draft; negative controls: a winner outside the candidates changes the pick, and a chain
//     that ignores prev differs.
#include "strix/spec/dspark/markov_cand_plan.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace plan = strix::spec::dspark::markov_cand_plan;
namespace gate = strix::spec::dspark::markov_gate;

int failures = 0;
#define EXPECT(c, ...) do { if (!(c)) { ++failures; std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void test_parse_count() {
    EXPECT(plan::parse_count(nullptr, "X", 7U, 10U) == 7U, "unset -> fallback");
    EXPECT(plan::parse_count("", "X", 7U, 10U) == 7U, "empty -> fallback");
    EXPECT(plan::parse_count("1", "X", 7U, 10U) == 1U && plan::parse_count("10", "X", 7U, 10U) == 10U, "bounds");
    for (const char* bad : {"0", "11", "-1", "abc", "4x", " 4", "99999999999999999999999"})
        EXPECT(throws([&] { (void)plan::parse_count(bad, "X", 7U, 10U); }), "'%s' refused", bad);
}

void test_resolve() {
    std::uint32_t vocab = 201216U;
    vocab += static_cast<std::uint32_t>(failures < 0 ? 1 : 0);  // a run-time value (no constant-condition warning)
    const std::uint32_t half = plan::half_of(vocab);
    EXPECT(half == 100608U, "half");
    struct Case {
        bool requested, markov, w1;
        std::uint32_t C;
        bool on;
        const char* reason;
    };
    const Case cases[] = {
        {false, true, true, 4096U, false, "off"},      {true, false, true, 4096U, false, "markov-format"},
        {true, true, false, 4096U, false, "w1-not-bf16"}, {true, true, true, 0U, false, "half-below-C"},
        {true, true, true, vocab - half + 1U, false, "half-below-C"}, {true, true, true, vocab - half, true, "cand"},
        {true, true, true, 4096U, true, "cand"},
    };
    for (const auto& c : cases) {
        const auto r = plan::resolve(c.requested, c.markov, c.w1, vocab, c.C);
        EXPECT(r.on == c.on && std::strcmp(r.reason, c.reason) == 0, "resolve(%d,%d,%d,%u) = %d %s", c.requested, c.markov,
               c.w1, c.C, r.on, r.reason);
    }
    // the switch is the shared gate parse: 0 / 1 / unset, anything else refused
    EXPECT(!gate::parse_switch(nullptr, "S") && !gate::parse_switch("", "S") && !gate::parse_switch("0", "S") &&
               gate::parse_switch("1", "S"), "switch values");
    for (const char* bad : {"2", "on", "true", "01", " 1"}) EXPECT(throws([&] { (void)gate::parse_switch(bad, "S"); }), "'%s'", bad);
}

void test_bf16_and_orders() {
    const std::vector<float> ok{0.0F, -0.0F, 1.0F, -2.5F, 0.15625F, 4294967296.0F};
    EXPECT(plan::bf16_exact(ok), "BF16 values");
    for (const float v : ok) {
        std::uint32_t b = 0;
        std::memcpy(&b, &v, 4);
        EXPECT(plan::bf16_bits(v) == (b >> 16U), "bits");
    }
    EXPECT(!plan::bf16_exact(std::vector<float>{1.0F, 1.0F + 1.0F / 1024.0F}), "a non-BF16 value");
    const std::vector<float> norms{3.0F, 5.0F, 3.0F, 9.0F, 0.0F, 5.0F};
    EXPECT((plan::norm_order(norms) == std::vector<std::uint32_t>{3, 1, 5, 0, 2, 4}), "norm desc, id asc");
    const auto h = plan::split_h(std::vector<std::uint32_t>{3, 1, 5, 0, 2, 4}, 4U, 6U);  // half = 3
    EXPECT((h.id[0] == std::vector<std::uint32_t>{1, 0}) && (h.pos[0] == std::vector<std::uint32_t>{1, 0}), "H half 0");
    EXPECT((h.id[1] == std::vector<std::uint32_t>{3, 5}) && (h.pos[1] == std::vector<std::uint32_t>{0, 2}), "H half 1");
    EXPECT(h.hmax == 2U, "hmax");
    const auto odd = plan::split_h(std::vector<std::uint32_t>{0, 1, 2, 3, 4}, 9U, 5U);  // half = 3, H > n
    EXPECT(odd.id[0].size() == 3U && odd.id[1].size() == 2U && odd.hmax == 3U, "H larger than the domain");
    const std::array<unsigned, 3> a{0, 1, 2}, b{1, 2, 3}, gap{0, 2, 3}, late{5, 6, 7};
    EXPECT(plan::chain_first_row(a, 7U) == 0 && plan::chain_first_row(b, 7U) == 1, "consecutive rows");
    EXPECT(plan::chain_first_row(gap, 7U) == -1 && plan::chain_first_row(late, 7U) == -1, "gap / past the rows");
    EXPECT(plan::chain_first_row(std::span<const unsigned>{}, 7U) == -1, "no rows");
    // reply words: counts own | counts peer | tokens
    std::vector<std::uint32_t> words(plan::LaneWords::words(7U), 0U);
    EXPECT(words.size() == 22U, "words");
    const plan::LaneWords lane{words.data(), 7U};
    for (unsigned k = 0; k < 7U; ++k) words[k] = words[7U + k] = 64U;
    EXPECT(lane.admitted(7U, 64U) && lane.admitted(1U, 64U), "all rows hold C");
    words[7U + 4U] = gate::kRefused;
    EXPECT(lane.admitted(4U, 64U) && !lane.admitted(5U, 64U), "a refused row 4 of the peer half refuses depth >= 5 only");
    words[2U * 7U] = 11U;
    EXPECT(lane.tokens()[0] == 11U && lane.own_counts() == words.data() && lane.peer_counts() == words.data() + 7U, "layout");
}

// ---- host model of the hinged Markov readout ----
constexpr unsigned kR = 16U;  // Markov rank of the model (the device kernels' 256; the arithmetic is the same shape)
struct Model {
    std::uint32_t n = 0;
    std::vector<float> w1, w2;  // [n][kR] each (w1: the transposed transition columns)
    std::array<float, 4> t{}, g{};
};
float bf16r(float x) {
    std::uint32_t b = 0;
    std::memcpy(&b, &x, 4);
    b = (b + 0x7FFFU + ((b >> 16U) & 1U)) & 0xFFFF0000U;
    float y = 0.0F;
    std::memcpy(&y, &b, 4);
    return y;
}
float relu(float v) { return v <= 0.0F ? 0.0F : v; }
// core::row_transforms::LogitHinges, one value
float hinge(const Model& m, float x) {
    const float lower = relu(m.t[0] - x), upper = relu(x - m.t[1]);
    const float ls = relu(m.t[2] - x), us = relu(x - m.t[3]);
    return (((x + m.g[0] * lower) + m.g[1] * upper) + m.g[2] * (ls * ls)) + m.g[3] * (us * us);
}
float bias(const Model& m, std::uint32_t prev, std::uint32_t v) {
    float acc = 0.0F;
    for (unsigned r = 0; r < kR; ++r) acc = acc + m.w1[std::size_t{prev} * kR + r] * m.w2[std::size_t{v} * kR + r];
    return bf16r(acc);
}
float score(const Model& m, const std::vector<float>& z, std::uint32_t prev, std::uint32_t v) {
    return hinge(m, z[v] + bias(m, prev, v));
}
bool better(float v, std::uint32_t i, float b, std::uint32_t bi) { return v > b || (v == b && i < bi); }
std::uint32_t okey(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if (u == 0x80000000U) u = 0U;
    return (u & 0x80000000U) ? ~u : (u | 0x80000000U);
}
// One half's top-C positions of row z (value desc, -0 == +0, ties by lower position); false: a nonfinite logit.
bool top_c(const std::vector<float>& z, std::uint32_t lo, std::uint32_t hi, std::uint32_t C, std::vector<std::uint32_t>& out) {
    std::vector<std::uint32_t> ids;
    for (std::uint32_t v = lo; v < hi; ++v) {
        if (!std::isfinite(z[v])) return false;
        ids.push_back(v);
    }
    if (C == 0U || C > ids.size()) return false;
    std::stable_sort(ids.begin(), ids.end(), [&](std::uint32_t a, std::uint32_t b) { return okey(z[a]) > okey(z[b]); });
    out.insert(out.end(), ids.begin(), ids.begin() + C);
    return true;
}
std::uint32_t full_pick(const Model& m, const std::vector<float>& z, std::uint32_t prev) {
    float best = -std::numeric_limits<float>::infinity();
    std::uint32_t id = 0xffffffffU;
    for (std::uint32_t v = 0; v < m.n; ++v)
        if (const float s = score(m, z, prev, v); better(s, v, best, id)) best = s, id = v;
    return id;
}
// The candidate step of one row: counts of both halves (C or kRefused) and, when admitted, the pick; `member` = the
// full pick is a candidate.
struct CandStep {
    std::uint32_t counts[2] = {0, 0};
    std::uint32_t pick = 0xffffffffU;
    bool member = false;
};
CandStep cand_step(const Model& m, const std::vector<float>& z, std::uint32_t prev, std::uint32_t C,
                   const plan::HSplit& h, std::uint32_t full) {
    CandStep out;
    std::vector<std::uint32_t> cand;
    const std::uint32_t half = plan::half_of(m.n);
    out.counts[0] = top_c(z, 0U, half, C, cand) ? C : gate::kRefused;
    out.counts[1] = top_c(z, half, m.n, C, cand) ? C : gate::kRefused;
    if (out.counts[0] != C || out.counts[1] != C) return out;
    for (unsigned s = 0; s < 2U; ++s) cand.insert(cand.end(), h.id[s].begin(), h.id[s].end());
    float best = -std::numeric_limits<float>::infinity();
    for (const auto v : cand) {
        out.member = out.member || v == full;
        if (const float s = score(m, z, prev, v); better(s, v, best, out.pick)) best = s, out.pick = v;
    }
    return out;
}

Model make_model(std::mt19937& rng, std::uint32_t n) {
    Model m;
    m.n = n;
    std::normal_distribution<float> d(0.0F, 1.0F);
    m.w1.resize(std::size_t{n} * kR);
    m.w2.resize(std::size_t{n} * kR);
    for (auto& x : m.w1) x = bf16r(d(rng));
    for (std::size_t v = 0; v < n; ++v) {
        const float scale = 0.2F + 1.8F * float(v % 7U) / 6.0F;  // uneven row norms: H means something
        for (unsigned r = 0; r < kR; ++r) m.w2[v * kR + r] = bf16r(scale * d(rng));
    }
    m.t = {-6.0F, 6.0F, -9.0F, 9.0F};
    m.g = {0.5F, -0.5F, 0.05F, -0.05F};
    return m;
}
std::vector<float> norms_of(const Model& m) {
    std::vector<float> out(m.n);
    for (std::uint32_t v = 0; v < m.n; ++v) {
        float acc = 0.0F;
        for (unsigned r = 0; r < kR; ++r) acc = acc + m.w2[std::size_t{v} * kR + r] * m.w2[std::size_t{v} * kR + r];
        out[v] = acc;
    }
    return out;
}

void test_chain_equivalence() {
    std::mt19937 rng(1234U);
    std::uint64_t rows = 0, members = 0, equal_members = 0, outside = 0, outside_differs = 0, whole = 0;
    for (unsigned trial = 0; trial < 300U; ++trial) {
        const std::uint32_t n = 97U + trial % 211U;
        const auto m = make_model(rng, n);
        const std::uint32_t half = plan::half_of(n);
        const std::uint32_t C = 1U + trial % 9U, H = trial % 13U;
        const auto h = plan::split_h(plan::norm_order(norms_of(m)), H, n);
        std::normal_distribution<float> d(0.0F, 2.0F);
        std::vector<std::vector<float>> z(7U, std::vector<float>(n));
        for (auto& row : z)
            for (auto& x : row) x = bf16r(d(rng));
        if (trial % 5U == 0U) z[2][n / 3U] = z[2][n / 3U + 1U];  // exact ties in the logits
        // the chain: prev = the previous pick (the anchor first); both readouts follow the FULL chain's picks so every row
        // is compared from the same prev (a candidate miss would otherwise fork the rest of the chain)
        std::uint32_t prev = static_cast<std::uint32_t>(rng() % n);
        for (unsigned row = 0; row < 7U; ++row) {
            const auto full = full_pick(m, z[row], prev);
            const auto c = cand_step(m, z[row], prev, C, h, full);
            EXPECT(c.counts[0] == C && c.counts[1] == C, "finite rows hold C");
            ++rows;
            if (c.member) {
                ++members;
                equal_members += c.pick == full ? 1U : 0U;
                EXPECT(c.pick == full, "trial %u row %u: the full pick %u is a candidate, the chain chose %u", trial, row, full, c.pick);
            } else {
                ++outside;
                outside_differs += c.pick != full ? 1U : 0U;
                EXPECT(c.pick != full, "a full pick outside the candidates cannot be chosen");
            }
            // C covering both halves (even n): every id is a candidate, so the chain IS the full readout
            if (n % 2U == 0U) {
                const auto all = cand_step(m, z[row], prev, n - half, plan::HSplit{}, full);
                const bool covered = all.counts[0] == n - half && all.counts[1] == n - half;
                if (covered) {
                    ++whole;
                    EXPECT(all.pick == full, "trial %u row %u: C = half size must equal the full readout", trial, row);
                }
            }
            prev = full;
        }
    }
    std::printf("candidate chain: %llu rows, full pick a candidate in %llu (equal %llu), outside %llu (all differ: %llu), "
                "whole-domain C rows %llu\n",
                static_cast<unsigned long long>(rows), static_cast<unsigned long long>(members),
                static_cast<unsigned long long>(equal_members), static_cast<unsigned long long>(outside),
                static_cast<unsigned long long>(outside_differs), static_cast<unsigned long long>(whole));
    EXPECT(members > 0U && outside > 0U, "both branches exercised (members %llu, outside %llu)",
           static_cast<unsigned long long>(members), static_cast<unsigned long long>(outside));
}

// A refused chain: a nonfinite logit in a chained row of either half refuses the lane (LaneWords::admitted); the binding
// then reads that lane with the full readout, whose picks are the draft. A row past the chain depth does not refuse.
void test_refusal_and_negative_controls() {
    std::mt19937 rng(99U);
    const auto m = make_model(rng, 200U);
    const auto h = plan::split_h(plan::norm_order(norms_of(m)), 6U, m.n);
    const std::uint32_t C = 4U;
    std::vector<std::vector<float>> z(7U, std::vector<float>(m.n));
    std::normal_distribution<float> d(0.0F, 2.0F);
    for (auto& row : z)
        for (auto& x : row) x = bf16r(d(rng));
    for (const unsigned bad_row : {0U, 3U, 6U}) {
        for (const std::uint32_t at : {5U, 150U}) {  // half 0 / half 1
            for (const float poison : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                                       -std::numeric_limits<float>::infinity()}) {
                auto zz = z;
                zz[bad_row][at] = poison;
                std::vector<std::uint32_t> words(plan::LaneWords::words(7U), 0U);
                for (unsigned row = 0; row < 7U; ++row) {
                    const auto c = cand_step(m, zz[row], 0U, C, h, 0U);
                    words[row] = c.counts[0];
                    words[7U + row] = c.counts[1];
                }
                const plan::LaneWords lane{words.data(), 7U};
                for (std::uint32_t depth = 1U; depth <= 7U; ++depth)
                    EXPECT(lane.admitted(depth, C) == (depth <= bad_row), "row %u poisoned at %u: depth %u admitted %d", bad_row,
                           at, depth, lane.admitted(depth, C));
            }
        }
    }
    // negative control 1: a token with a small logit whose Markov row is aligned with w1[prev] wins the full readout and is
    // not a candidate -> the chain differs (the candidate set is not the whole vocabulary)
    Model nm = m;
    const std::uint32_t prev = 7U, star = 123U;
    for (unsigned r = 0; r < kR; ++r) nm.w2[std::size_t{star} * kR + r] = bf16r(8.0F * nm.w1[std::size_t{prev} * kR + r]);
    nm.t = {-1.0e9F, 1.0e9F, -1.0e9F, 1.0e9F};  // hinges inactive: score = z + bias
    std::vector<float> zrow = z[0];
    zrow[star] = -20.0F;
    const auto hn = plan::split_h(std::vector<std::uint32_t>{0, 1, 2, 3}, 4U, nm.n);  // H without `star`
    const auto full = full_pick(nm, zrow, prev);
    const auto c = cand_step(nm, zrow, prev, C, hn, full);
    EXPECT(full == star && !c.member && c.pick != full, "negative control: the full winner %u outside the candidates (chain %u)",
           full, c.pick);
    // ... and with `star` in H the chain recovers it
    const auto hs = plan::split_h(std::vector<std::uint32_t>{star}, 1U, nm.n);
    EXPECT(cand_step(nm, zrow, prev, C, hs, full).pick == star, "H restores the winner");
    // negative control 2: a chain step that ignores prev (prev = 0) picks differently from the true chain on some row
    unsigned differs = 0;
    for (std::uint32_t p = 1; p < 60U; ++p) differs += full_pick(m, z[1], p) != full_pick(m, z[1], 0U) ? 1U : 0U;
    EXPECT(differs > 0U, "the Markov bias must depend on prev");
}
}  // namespace

int main() {
    test_parse_count();
    test_resolve();
    test_bf16_and_orders();
    test_chain_equivalence();
    test_refusal_and_negative_controls();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("dspark markov cand plan tests OK");
    return 0;
}
