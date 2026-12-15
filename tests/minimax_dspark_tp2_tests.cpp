// Host tests of the MiniMax DSpark pair levers (no device):
//   STRIX_MM_DSPARK_TP2         output-split drafter (strix/spec/dspark/output_split.hpp, hip_minimax_dspark.hip);
//   STRIX_MM_MARKOV_DEVICE_GATE device admission of the candidate Markov chain (markov_form.hpp, markov_cand.hip).
// Build with -ffp-contract=off -fno-fast-math (MSVC: /fp:precise): the replica below is the kernels' FP32 order.
#include "minimax/dspark/markov_form.hpp"
#include "minimax/dspark/minimax_dspark.hpp"
#include "strix/spec/dspark/markov_cand_gate.hpp"
#include "strix/spec/dspark/output_split.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ds = strix::minimax::dspark;
namespace osplit = strix::spec::dspark::output_split;
namespace gate = strix::spec::dspark::markov_gate;
constexpr std::uint32_t ds_split_world = 2;  // DeviceDrafter::kSplitWorld (the pair gather; the HIP header is not host-only)

namespace {

unsigned failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what);
    }
}

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// ---- deterministic data ----
struct Rng {
    std::uint64_t s;
    std::uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(s >> 33U);
    }
    float uniform() { return static_cast<float>(next() & 0xffffffU) / 16777216.0F * 2.0F - 1.0F; }
};

// ---- replica of the drafter's MXFP8 linear (hip_minimax_dspark.hip quantize_rows_to_mxfp8_kernel) ----
// One wave per output: lane l takes the 16-element chunks l, l + 32, ... ascending, acc = acc + w * x per element (no
// contraction), then the xor butterfly 16, 8, 4, 2, 1; lane 0 holds the result. Only the output's own weight row is read.
struct Mx {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    std::uint32_t outputs = 0, width = 0;
};
void linear(const Mx& w, const float* x, std::size_t rows, float* out) {
    for (std::uint32_t o = 0; o < w.outputs; ++o) {
        const std::uint8_t* wr = w.codes + static_cast<std::size_t>(o) * w.width;
        const std::uint8_t* sr = w.scales + static_cast<std::size_t>(o) * (w.width / 32U);
        for (std::size_t r = 0; r < rows; ++r) {
            std::array<float, 32> lane{};
            for (std::uint32_t l = 0; l < 32U; ++l) {
                float acc = 0.0F;
                for (std::uint32_t c = l; c < w.width / 16U; c += 32U) {
                    const float s = ds::e8m0_value(sr[c >> 1U]);
                    for (std::uint32_t e = 0; e < 16U; ++e) {
                        const float wv = ds::e4m3_value(wr[c * 16U + e]) * s;
                        const float p = wv * x[r * w.width + c * 16U + e];
                        acc = acc + p;
                    }
                }
                lane[l] = acc;
            }
            for (std::uint32_t d = 16; d != 0; d >>= 1U) {
                std::array<float, 32> next{};
                for (std::uint32_t l = 0; l < 32U; ++l) next[l] = lane[l] + lane[l ^ d];
                lane = next;
            }
            out[r * w.outputs + o] = lane[0];
        }
    }
}

struct Matrix {
    std::vector<std::uint8_t> codes, scales;
    std::uint32_t outputs = 0, width = 0;
    [[nodiscard]] Mx view() const { return {codes.data(), scales.data(), outputs, width}; }
};
Matrix random_matrix(Rng& g, std::uint32_t outputs, std::uint32_t width) {
    Matrix m;
    m.outputs = outputs;
    m.width = width;
    m.codes.resize(static_cast<std::size_t>(outputs) * width);
    m.scales.resize(static_cast<std::size_t>(outputs) * width / 32U);
    for (auto& c : m.codes) {
        c = static_cast<std::uint8_t>(g.next());
        if ((c & 0x7fU) == 0x7fU) c = static_cast<std::uint8_t>(c & 0xfeU);  // no E4M3 NaN code
    }
    for (auto& s : m.scales) s = static_cast<std::uint8_t>(118U + g.next() % 12U);  // 2^-9 .. 2^2
    return m;
}
// The device upload of a split kind (hip_minimax_dspark.hip upmx_kind): this rank's output rows only.
Mx slice(const Matrix& m, std::uint32_t rank) {
    const osplit::Range r = osplit::owned(m.outputs, rank, ds_split_world);
    const std::size_t w = m.width;
    return {m.codes.data() + r.first * w, m.scales.data() + r.first * (w / 32U), r.count, m.width};
}
// The exchange + two strided copies (DeviceDrafter::gather_halves): each half into its owner's columns.
void gather(const std::vector<float>& local, const std::vector<float>& remote, std::vector<float>& full, std::size_t rows, std::uint32_t n,
            std::uint32_t rank) {
    for (std::size_t r = 0; r < rows; ++r) {
        std::memcpy(full.data() + r * 2U * n + static_cast<std::size_t>(rank) * n, local.data() + r * n, n * sizeof(float));
        std::memcpy(full.data() + r * 2U * n + static_cast<std::size_t>(1U - rank) * n, remote.data() + r * n, n * sizeof(float));
    }
}

// A scaled block layer with the drafter's dataflow (forward_blocks): q, an elementwise stand-in for attention, o,
// residual, gate / up, SwiGLU (the model's swiglu_oai), down, residual. The norms and attention are replicated in both
// placements (same code on the same inputs), so the stand-ins keep the test about the split linears.
struct Layer {
    Matrix q, o, gate, up, down;
};
constexpr std::uint32_t kH = 512, kQ = 1024, kI = 1536;

void replicated(const Layer& L, std::vector<float>& r, std::size_t rows) {
    std::vector<float> q(rows * kQ), o(rows * kH), g(rows * kI), u(rows * kI);
    linear(L.q.view(), r.data(), rows, q.data());
    for (auto& v : q) v = v * 0.5F;  // attention stand-in
    linear(L.o.view(), q.data(), rows, o.data());
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = r[i] + o[i];
    linear(L.gate.view(), r.data(), rows, g.data());
    linear(L.up.view(), r.data(), rows, u.data());
    for (std::size_t i = 0; i < g.size(); ++i) g[i] = ds::swiglu_oai(g[i], u[i]);
    linear(L.down.view(), g.data(), rows, o.data());
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = r[i] + o[i];
}

// Both ranks of the split placement in lockstep; `exchange` swaps the two ranks' local halves (the pair exchange).
// swap_placement: a deliberately wrong placement (each half at the other rank's columns), to show the test can fail.
void split_pair(const Layer& L, std::array<std::vector<float>, 2>& r, std::size_t rows, osplit::Set set, bool swap_placement = false) {
    const auto step = [&](const Matrix& m, const std::array<const float*, 2>& x, std::array<std::vector<float>, 2>& full) {
        std::array<std::vector<float>, 2> half;
        const std::uint32_t n = m.outputs / 2U;
        for (std::uint32_t k = 0; k < 2U; ++k) {
            half[k].assign(rows * n, 0.0F);
            linear(slice(m, k), x[k], rows, half[k].data());
        }
        for (std::uint32_t k = 0; k < 2U; ++k) {
            full[k].assign(rows * m.outputs, 0.0F);
            gather(half[k], half[1U - k], full[k], rows, n, swap_placement ? 1U - k : k);
        }
    };
    const auto full_linear = [&](const Matrix& m, const std::array<const float*, 2>& x, std::array<std::vector<float>, 2>& out) {
        for (std::uint32_t k = 0; k < 2U; ++k) {
            out[k].assign(rows * m.outputs, 0.0F);
            linear(m.view(), x[k], rows, out[k].data());
        }
    };
    const bool sq = osplit::splits(set, osplit::q), smlp = osplit::splits(set, osplit::gate);
    std::array<std::vector<float>, 2> q, o, act;
    if (sq) step(L.q, {r[0].data(), r[1].data()}, q);
    else full_linear(L.q, {r[0].data(), r[1].data()}, q);
    for (auto& qk : q)
        for (auto& v : qk) v = v * 0.5F;
    if (sq) step(L.o, {q[0].data(), q[1].data()}, o);
    else full_linear(L.o, {q[0].data(), q[1].data()}, o);
    for (std::uint32_t k = 0; k < 2U; ++k)
        for (std::size_t i = 0; i < r[k].size(); ++i) r[k][i] = r[k][i] + o[k][i];
    if (smlp) {
        // gate / up halves, SwiGLU on the halves, gather the activation (forward_blocks split_mlp)
        const std::uint32_t n = kI / 2U;
        std::array<std::vector<float>, 2> gh, uh;
        for (std::uint32_t k = 0; k < 2U; ++k) {
            gh[k].assign(rows * n, 0.0F);
            uh[k].assign(rows * n, 0.0F);
            linear(slice(L.gate, k), r[k].data(), rows, gh[k].data());
            linear(slice(L.up, k), r[k].data(), rows, uh[k].data());
            for (std::size_t i = 0; i < gh[k].size(); ++i) gh[k][i] = ds::swiglu_oai(gh[k][i], uh[k][i]);
        }
        for (std::uint32_t k = 0; k < 2U; ++k) {
            act[k].assign(rows * kI, 0.0F);
            gather(gh[k], gh[1U - k], act[k], rows, n, swap_placement ? 1U - k : k);
        }
        step(L.down, {act[0].data(), act[1].data()}, o);
    } else {
        std::array<std::vector<float>, 2> u;
        full_linear(L.gate, {r[0].data(), r[1].data()}, act);
        full_linear(L.up, {r[0].data(), r[1].data()}, u);
        for (std::uint32_t k = 0; k < 2U; ++k)
            for (std::size_t i = 0; i < act[k].size(); ++i) act[k][i] = ds::swiglu_oai(act[k][i], u[k][i]);
        full_linear(L.down, {act[0].data(), act[1].data()}, o);
    }
    for (std::uint32_t k = 0; k < 2U; ++k)
        for (std::size_t i = 0; i < r[k].size(); ++i) r[k][i] = r[k][i] + o[k][i];
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void test_split_plan() {
    const char* name = "STRIX_MM_DSPARK_TP2";
    expect(osplit::parse(nullptr, name) == osplit::Set::none && osplit::parse("", name) == osplit::Set::none &&
               osplit::parse("0", name) == osplit::Set::none && osplit::parse("none", name) == osplit::Set::none,
           "tp2 parse: off spellings");
    expect(osplit::parse("1", name) == osplit::Set::all && osplit::parse("all", name) == osplit::Set::all &&
               osplit::parse("mlp", name) == osplit::Set::mlp,
           "tp2 parse: on spellings");
    for (const char* bad : {"2", "on", "true", "ALL", " 1", "1 ", "mlp,q", "-1"})
        expect(throws([&] { (void)osplit::parse(bad, name); }), "tp2 parse refuses other values");
    for (const auto s : {osplit::Set::none, osplit::Set::mlp, osplit::Set::all})
        expect(osplit::parse(osplit::name(s), name) == s, "tp2 name round trip");
    // kinds: k / v never split; mlp = gate, up, down; all adds q, o
    for (std::uint32_t kd = 0; kd < osplit::kinds; ++kd) {
        expect(!osplit::splits(osplit::Set::none, kd), "tp2 none splits nothing");
        const bool mlp = kd == osplit::gate || kd == osplit::up || kd == osplit::down;
        expect(osplit::splits(osplit::Set::mlp, kd) == mlp, "tp2 mlp kinds");
        expect(osplit::splits(osplit::Set::all, kd) == (kd != osplit::k && kd != osplit::v), "tp2 all kinds");
    }
    expect(osplit::exchanges_per_layer(osplit::Set::none) == 0U && osplit::exchanges_per_layer(osplit::Set::mlp) == 2U &&
               osplit::exchanges_per_layer(osplit::Set::all) == 4U,
           "tp2 exchanges per layer");
    // ownership covers every output exactly once
    for (const std::uint32_t outputs : {6144U, 8192U, 12288U, 2U}) {
        const auto a = osplit::owned(outputs, 0U, ds_split_world), b = osplit::owned(outputs, 1U, ds_split_world);
        expect(a.first == 0U && a.count == outputs / 2U && b.first == outputs / 2U && b.count == outputs / 2U, "tp2 halves");
        const auto one = osplit::owned(outputs, 0U, 1U);
        expect(one.first == 0U && one.count == outputs, "tp2 world 1 owns all");
        if (outputs % 4U == 0U) {
            std::uint32_t covered = 0;
            for (std::uint32_t r = 0; r < 4U; ++r) {
                const auto part = osplit::owned(outputs, r, 4U);
                expect(part.first == covered && part.count == outputs / 4U, "tp2 owned parts are contiguous");
                covered += part.count;
            }
            expect(covered == outputs, "tp2 owned parts cover every output");
        }
    }
    // resolution matrix: requested, baseline, world, builtin, lockstep (first refusal wins, in this order)
    using R = osplit::Resolution;
    const auto is = [](R r, osplit::Set s, std::string_view why) { return r.set == s && std::string_view(r.reason) == why; };
    expect(is(osplit::resolve(osplit::Set::none, 2U, 2U, true, true, false), osplit::Set::none, "off"), "tp2 resolve off");
    expect(is(osplit::resolve(osplit::Set::all, 2U, 2U, true, true, true), osplit::Set::none, "baseline"), "tp2 resolve baseline");
    expect(is(osplit::resolve(osplit::Set::all, 1U, 2U, true, true, false), osplit::Set::none, "world"), "tp2 resolve world");
    expect(is(osplit::resolve(osplit::Set::all, 4U, 2U, true, true, false), osplit::Set::none, "world"),
           "tp2 resolve: group size other than the drafter's gather width");
    expect(is(osplit::resolve(osplit::Set::all, 2U, 2U, true, false, false), osplit::Set::none, "linear-hook"), "tp2 resolve exl3");
    expect(is(osplit::resolve(osplit::Set::mlp, 2U, 2U, false, true, false), osplit::Set::none, "rank-local-drafts"),
           "tp2 resolve slot drafts");
    expect(is(osplit::resolve(osplit::Set::all, 2U, 2U, true, true, false), osplit::Set::all, "split") &&
               is(osplit::resolve(osplit::Set::mlp, 2U, 2U, true, true, false), osplit::Set::mlp, "split"),
           "tp2 resolve admitted");
    expect(osplit::agreement_word(osplit::Set::none) == 0U &&
               osplit::agreement_word(osplit::Set::mlp) != osplit::agreement_word(osplit::Set::all) &&
               osplit::agreement_word(osplit::Set::mlp) != 0U,
           "tp2 agreement words distinct");
}

// The byte model of the MiniMax drafter (5 layers, MXFP8 = 33 / 32 bytes per weight), per rank and block pass.
void test_split_bytes() {
    const osplit::LayerShape sh{ds::hidden, ds::q_width, ds::kv_width, ds::inter};
    const std::uint64_t full = osplit::rank_layer_weights(sh, osplit::Set::none, ds_split_world);
    expect(full == 333'447'168ULL, "drafter layer weights (q, k, v, o, gate, up, down)");
    expect(osplit::rank_layer_weights(sh, osplit::Set::all, ds_split_world) == 169'869'312ULL, "tp2 all: per-rank layer weights");
    expect(osplit::rank_layer_weights(sh, osplit::Set::mlp, ds_split_world) == 220'200'960ULL, "tp2 mlp: per-rank layer weights");
    const auto mx = [](std::uint64_t w) { return w * 33U / 32U * ds::layers; };
    expect(mx(full) == 1'719'336'960ULL, "replicated: 1.72 GB MXFP8 per rank and draft");
    expect(mx(full) - mx(osplit::rank_layer_weights(sh, osplit::Set::all, ds_split_world)) == 843'448'320ULL, "tp2 all saves 0.84 GB per rank");
    expect(mx(full) - mx(osplit::rank_layer_weights(sh, osplit::Set::mlp, ds_split_world)) == 583'925'760ULL, "tp2 mlp saves 0.58 GB per rank");
    expect(osplit::rank_layer_exchange_bytes(sh, osplit::Set::all, ds::block, ds_split_world) == 458'752ULL, "tp2 all: 448 KiB sent per layer");
    expect(osplit::rank_layer_exchange_bytes(sh, osplit::Set::mlp, ds::block, ds_split_world) == 258'048ULL, "tp2 mlp: 252 KiB sent per layer");
    expect(osplit::rank_layer_exchange_bytes(sh, osplit::Set::none, ds::block, ds_split_world) == 0U, "replicated: no exchange");
    // every split output count is even and a multiple of 32 (the multi-output kernel's 4 x 8 outputs per block)
    for (const std::uint32_t outputs : {ds::q_width, ds::hidden, ds::inter}) expect(outputs % 64U == 0U, "split halves stay aligned");
}

// The split block pass equals the replicated one bit for bit, on both ranks, for every set and row count.
void test_split_identity() {
    Rng g{0x5eed'7a2b'0001ULL};
    Layer L{random_matrix(g, kQ, kH), random_matrix(g, kH, kQ), random_matrix(g, kI, kH), random_matrix(g, kI, kH),
            random_matrix(g, kH, kI)};
    for (const std::size_t rows : {std::size_t{1}, std::size_t{7}, std::size_t{32}}) {
        std::vector<float> x(rows * kH);
        for (auto& v : x) v = g.uniform() * 4.0F;
        x[0] = 1.0e-39F;  // a denormal input
        if (rows > 1) x[kH + 3] = -0.0F;
        std::vector<float> ref = x;
        replicated(L, ref, rows);
        for (const auto set : {osplit::Set::none, osplit::Set::mlp, osplit::Set::all}) {
            std::array<std::vector<float>, 2> pr{x, x};
            split_pair(L, pr, rows, set);
            expect(same_bits(pr[0], ref) && same_bits(pr[1], ref), "tp2: split block pass == replicated, bitwise, both ranks");
        }
        std::array<std::vector<float>, 2> bad{x, x};
        split_pair(L, bad, rows, osplit::Set::all, true);
        expect(!same_bits(bad[0], ref), "tp2: a wrong half placement is detected");
    }
}

// ---- Markov device gate ----
// The incumbent MiniMax decision (markov_cand.hip draft(), both exchange forms): every row k < 7 of both counts == C.
bool incumbent_admits(const std::uint32_t* mine, const std::uint32_t* theirs, std::uint32_t C) {
    for (unsigned k = 0; k < ds::block; ++k)
        if (mine[k] != C || theirs[k] != C) return false;
    return true;
}

void test_gate_predicate() {
    // all 3^14 patterns of {C, refused, other} over the 2 x 7 count words, at three C values
    for (const std::uint32_t C : {1U, 4096U, ds::kMarkovSetLimit}) {
        const std::array<std::uint32_t, 3> vals{C, gate::kRefused, C == 1U ? 2U : C - 1U};
        std::uint64_t n = 0, mismatches = 0, admitted = 0;
        std::array<std::uint32_t, 14> w{};
        for (std::uint32_t code = 0; code < 4'782'969U; ++code) {  // 3^14
            std::uint32_t c = code;
            for (auto& x : w) {
                x = vals[c % 3U];
                c /= 3U;
            }
            const bool dev = gate::admitted(w.data(), w.data() + 7, ds::block, C);
            mismatches += dev != incumbent_admits(w.data(), w.data() + 7, C) ? 1U : 0U;
            admitted += dev ? 1U : 0U;
            ++n;
        }
        expect(mismatches == 0U && admitted == 1U && n == 4'782'969U, "gate predicate == incumbent decision on every pattern");
    }
    expect(gate::payload_counts_offset(4096U, ds::block) == std::uint64_t{ds::block} * 4096U * 4U,
           "gate counts offset == markov_cand.hip coff");
}

void test_gate_resolution() {
    std::map<std::string, std::string> env;
    const auto lookup = [&](const char* n) -> const char* {
        const auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    auto c = ds::resolve_markov(lookup, false, false);
    expect(c.device_gate && ds::markov_gate_form(c).form == gate::Form::device &&
               std::string_view(ds::markov_gate_form(c).reason) == "device",
           "gate default on (device form)");
    env["STRIX_MM_MARKOV_DEVICE_GATE"] = "0";
    c = ds::resolve_markov(lookup, false, false);
    expect(!c.device_gate && ds::markov_gate_form(c).form == gate::Form::host &&
               std::string_view(ds::markov_gate_form(c).reason) == "off",
           "gate explicit 0 (host form)");
    env["STRIX_MM_MARKOV_DEVICE_GATE"] = "1";
    c = ds::resolve_markov(lookup, false, false);
    expect(c.device_gate && ds::markov_gate_form(c).form == gate::Form::device, "gate on: cand + device exchange -> device");
    expect(ds::markov_block_waits(gate::Form::device, true) == 1U && ds::markov_block_waits(gate::Form::host, true) == 3U &&
               ds::markov_block_waits(gate::Form::host, false) == 2U,
           "host waits per block: 3 -> 1");
    env["STRIX_MM_MARKOV_XCHG"] = "host";
    c = ds::resolve_markov(lookup, false, false);
    expect(ds::markov_gate_form(c).form == gate::Form::host && std::string_view(ds::markov_gate_form(c).reason) == "host-exchange",
           "gate with the host exchange keeps the host form");
    env.erase("STRIX_MM_MARKOV_XCHG");
    env["STRIX_MM_MARKOV"] = "full";
    c = ds::resolve_markov(lookup, false, false);
    expect(std::string_view(ds::markov_gate_form(c).reason) == "full-chain", "gate with the full chain: nothing to gate");
    env.erase("STRIX_MM_MARKOV");
    c = ds::resolve_markov(lookup, true, false);  // baseline: full chain unless cand is explicit
    expect(ds::markov_gate_form(c).form == gate::Form::host, "gate under the baseline master: host form");
    env["STRIX_MM_MARKOV_DEVICE_GATE"] = "0";
    expect(!ds::resolve_markov(lookup, false, false).device_gate, "gate explicit 0");
    for (const char* bad : {"2", "on", "true", " 1", "yes"}) {
        env["STRIX_MM_MARKOV_DEVICE_GATE"] = bad;
        expect(throws([&] { (void)ds::resolve_markov(lookup, false, false); }), "gate refuses other values");
    }
    // the gate does not enter the pair agreement word (both forms issue the same exchanges)
    ds::MarkovConfig a, b;
    b.device_gate = true;
    expect(ds::markov_agreement_word(a) == ds::markov_agreement_word(b) && ds::markov_agreement_sets(a) == ds::markov_agreement_sets(b),
           "gate leaves the agreement word unchanged");
}

// Protocol model of one drafted block on both ranks: host form (counts tested between the exchange and the chain) vs
// device form (chain gated on device, counts tested after the single wait). Same exchanges, same tokens, same refusals.
void test_gate_protocol() {
    Rng g{0xa11ce'5eedULL};
    std::uint64_t refusals = 0;
    for (int trial = 0; trial < 20000; ++trial) {
        constexpr std::uint32_t C = 4096U;
        std::array<std::array<std::uint32_t, 7>, 2> counts{};
        for (auto& rank : counts)
            for (auto& x : rank) x = (g.next() % 64U) == 0U ? gate::kRefused : C;
        std::array<std::uint32_t, 7> chain{};  // the chain both forms compute when admitted (identical kernel bodies)
        for (auto& t : chain) t = g.next() % ds::vocab;
        struct Out {
            bool ok = false;
            std::array<std::uint32_t, 7> tokens{};
            unsigned exchanges = 0, waits = 0;
        };
        for (std::uint32_t r = 0; r < 2U; ++r) {
            const auto& mine = counts[r];
            const auto& theirs = counts[1U - r];
            Out host, dev;
            // host form: select, wait, exchange, counts D2H + wait, decide, chain, wait
            host.waits = 1U;
            host.exchanges = 1U;
            host.waits += 1U;
            host.ok = incumbent_admits(mine.data(), theirs.data(), C);
            if (host.ok) {
                host.tokens = chain;
                host.waits += 1U;
            }
            // device form: select, exchange, gated chain (writes nothing when refused), D2H, ONE wait, decide
            dev.exchanges = 1U;
            const bool admitted_on_device = gate::admitted(mine.data(), theirs.data(), 7U, C);
            std::array<std::uint32_t, 7> prev{};  // device words: untouched when refused
            if (admitted_on_device) prev = chain;
            dev.waits = 1U;
            dev.ok = gate::admitted(mine.data(), theirs.data(), 7U, C);
            if (dev.ok) dev.tokens = prev;
            expect(host.ok == dev.ok && host.exchanges == dev.exchanges && (!host.ok || host.tokens == dev.tokens),
                   "gate protocol: same decision, exchanges and tokens");
            expect(dev.waits == 1U && host.waits == (host.ok ? 3U : 2U), "gate protocol: host waits 3 (2 refused) -> 1");
            if (r == 0U && !dev.ok) ++refusals;
        }
        // both ranks decide alike (the counts are the same pair seen from either side)
        expect(gate::admitted(counts[0].data(), counts[1].data(), 7U, C) == gate::admitted(counts[1].data(), counts[0].data(), 7U, C),
               "gate protocol: both ranks agree");
    }
    expect(refusals > 0U, "gate protocol: the refused branch ran");
}

}  // namespace

int main() {
    test_split_plan();
    test_split_bytes();
    test_split_identity();
    test_gate_predicate();
    test_gate_resolution();
    test_gate_protocol();
    if (failures != 0U) {
        std::fprintf(stderr, "%u failure(s)\n", failures);
        return 1;
    }
    std::printf("minimax dspark tp2 / markov gate tests: ok\n");
    return 0;
}
