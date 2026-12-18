// Integer RotLUT-3.25 routed-expert kernels on one visible warp32 CUDA device: every device result is compared bit for
// bit with the host statement (strix::core::rot_lut325::stage_a8 / gemv_a8 / swiglu / declared_math::swiglu_clamped
// and the slot-ordered FMA fold).
//   strix-cuda-rot-lut325-moe-tests                 exactness, guards, refusals and the negative control
//   strix-cuda-rot-lut325-moe-tests --bench [INTER HIDDEN EXPERTS TOP_K SAMPLES]
//       no-model timing of one routed MoE block at a serving shape (default: a GLM-5.3 TP2 rank slice,
//       1024 x 4096 gate / up and 4096 x 1024 down over 288 experts, top 8), integer walk against the FP32 walk of
//       the same image, for a decode step, a verify window and grouped prompt rows. Synthetic codes; a number from
//       here is a kernel receipt, not a model speed.
// tests/cuda_core/rot_lut275_moe_tests.cpp includes this file with STRIX_PAIR_TEST_FORMAT rot_lut275: the same cases on
// the 2.75-bit format (its walks; the input stage and the combine are shared).
#include <cuda_runtime.h>

#include "strix/cuda/core/rot_lut225.hpp"
#include "strix/cuda/core/rot_lut275.hpp"
#include "strix/cuda/core/rot_lut325.hpp"
#include "strix/moe/declared_exp.hpp"

#ifndef STRIX_PAIR_TEST_FORMAT
#define STRIX_PAIR_TEST_FORMAT rot_lut325
#define STRIX_PAIR_TEST_CUDA rot_lut325
#define STRIX_PAIR_TEST_NAME "rot-lut325"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace rl = strix::core::STRIX_PAIR_TEST_FORMAT;
namespace gpu {
using strix::cuda::core::STRIX_PAIR_TEST_CUDA::launch;
using strix::cuda::core::STRIX_PAIR_TEST_CUDA::project_a8;
using strix::cuda::core::STRIX_PAIR_TEST_CUDA::swiglu_a8;
using strix::cuda::core::STRIX_PAIR_TEST_CUDA::swiglu_clamped_a8;
using strix::cuda::core::rot_lut325::combine_pairs;
using strix::cuda::core::rot_lut325::stage_a8;
}  // namespace gpu

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
void ok(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <class T>
class Buffer {
    T* data_ = nullptr;
    std::size_t size_{};

public:
    explicit Buffer(std::size_t n) : size_(n) {
        if (!n) return;
        void* p = nullptr;
        ok(cudaMalloc(&p, n * sizeof(T)));
        data_ = static_cast<T*>(p);
    }
    explicit Buffer(std::span<const T> host) : Buffer(host.size()) { write(host); }
    explicit Buffer(const std::vector<T>& host) : Buffer(std::span<const T>(host)) {}
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if (data_) (void)cudaFree(data_);
    }
    void write(std::span<const T> host, std::size_t at = 0) const {
        if (!host.empty()) ok(cudaMemcpy(data_ + at, host.data(), host.size_bytes(), cudaMemcpyHostToDevice));
    }
    [[nodiscard]] std::span<T> span() const { return {data_, size_}; }
    [[nodiscard]] T* data() const { return data_; }
    [[nodiscard]] std::vector<T> read() const {
        std::vector<T> out(size_);
        if (size_) ok(cudaMemcpy(out.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

std::vector<float> random_values(std::size_t n, unsigned seed, float scale = 0.000071F) {
    std::mt19937 rng(seed);
    std::vector<float> x(n);
    for (auto& f : x) f = static_cast<float>(static_cast<int>(rng() % 8191U) - 4095) * scale;
    return x;
}

struct Lists {
    std::vector<std::uint32_t> count, experts, begins, rows, inverse;
};
Lists lists(std::span<const std::uint32_t> ids, unsigned top_k, unsigned experts) {
    Lists out;
    out.inverse.resize(ids.size());
    out.begins.push_back(0);
    for (unsigned e = 0; e <= experts; ++e) {
        const auto before = out.rows.size();
        for (std::size_t slot = 0; slot < ids.size(); ++slot)
            if (ids[slot] == e) {
                out.inverse[slot] = static_cast<std::uint32_t>(out.rows.size());
                out.rows.push_back(static_cast<std::uint32_t>(slot / top_k));
            }
        if (out.rows.size() == before) continue;
        out.experts.push_back(e);
        out.begins.push_back(static_cast<std::uint32_t>(out.rows.size()));
    }
    out.count = {static_cast<std::uint32_t>(out.experts.size())};
    return out;
}

unsigned bits(float f) { return std::bit_cast<unsigned>(f); }
std::size_t mismatch(std::span<const float> a, std::span<const float> b) {
    check(a.size() == b.size(), "compare size");
    for (std::size_t i = 0; i < a.size(); ++i)
        if (bits(a[i]) != bits(b[i])) return i;
    return a.size();
}
void same(std::span<const float> actual, std::span<const float> expected, const std::string& what) {
    const auto at = mismatch(actual, expected);
    if (at == actual.size()) return;
    std::fprintf(stderr, "%s: element %zu actual=%a expected=%a\n", what.c_str(), at, static_cast<double>(actual[at]),
                 static_cast<double>(expected[at]));
    throw std::runtime_error("device and host bits differ: " + what);
}

constexpr float kGuard = -1234.5F;

struct Staged {
    std::vector<std::int8_t> codes;
    std::vector<float> steps;
};
Staged host_stage(std::span<const float> x, unsigned columns) {
    Staged s{std::vector<std::int8_t>(x.size()), std::vector<float>(x.size() / rl::kGroup)};
    rl::stage_a8(x, columns, s.codes, s.steps);
    return s;
}

struct DeviceStage {
    Buffer<std::int8_t> codes;
    Buffer<float> steps;
    unsigned rows, columns;
    DeviceStage(unsigned r, unsigned k)
        : codes(std::size_t{r} * k + 32), steps(std::size_t{r} * (k / rl::kGroup) + 2), rows(r), columns(k) {
        codes.write(std::vector<std::int8_t>(codes.span().size(), std::int8_t{-77}));
        steps.write(std::vector<float>(steps.span().size(), kGuard));
    }
    [[nodiscard]] std::span<std::int8_t> code_span() const { return codes.span().subspan(16, std::size_t{rows} * columns); }
    [[nodiscard]] std::span<float> step_span() const { return steps.span().subspan(1, std::size_t{rows} * (columns / rl::kGroup)); }
    void run(std::span<const float> device_x) const {
        ok(gpu::stage_a8({rows, columns, device_x, code_span(), step_span()}, nullptr));
    }
    void expect(const Staged& host, const std::string& what) const {
        const auto c = codes.read();
        const auto s = steps.read();
        check(c[15] == -77 && c[c.size() - 16] == -77 && s.front() == kGuard && s.back() == kGuard,
              "stage wrote outside its rows");
        check(std::memcmp(c.data() + 16, host.codes.data(), host.codes.size()) == 0, ("stage codes differ: " + what).c_str());
        for (std::size_t i = 0; i < host.steps.size(); ++i)
            if (bits(s[i + 1]) != bits(host.steps[i]) && !(std::isnan(s[i + 1]) && std::isnan(host.steps[i])))
                throw std::runtime_error("stage steps differ: " + what);
    }
};

void stage_cases() {
    for (const unsigned k : {64U, 448U, 1024U, 4096U}) {
        const unsigned rows = 5;
        auto x = random_values(std::size_t{rows} * k, k + 3U, 0.37F);
        std::fill_n(x.begin(), 64, 0.0F);
        if (k >= 448U) {
            x[64 + 9] = std::numeric_limits<float>::infinity();
            x[128 + 3] = std::numeric_limits<float>::quiet_NaN();
            for (unsigned i = 192; i < 256; ++i) x[i] *= 0x1p-140F;
            for (unsigned i = 256; i < 320; ++i) x[i] *= 0x1p+100F;
            x[320] = 7.0F;
            std::fill_n(x.begin() + 384, 64, -3.25F);
        }
        const Buffer<float> dx(x);
        const DeviceStage stage(rows, k);
        const Buffer<unsigned> count(std::vector<unsigned>{1}), begins(std::vector<unsigned>{0, 3});
        ok(strix::cuda::core::rot_lut325::stage_compact_a8(
            {rows, k, dx.span(), stage.code_span(), stage.step_span()}, count.span().data(), begins.span().data(), nullptr));
        auto prefix = host_stage(x, k);
        std::fill(prefix.codes.begin() + 3 * k, prefix.codes.end(), std::int8_t{-77});
        std::fill(prefix.steps.begin() + 3 * k / 64, prefix.steps.end(), kGuard);
        stage.expect(prefix, "compact prefix");
        stage.run(dx.span());
        stage.expect(host_stage(x, k), "K=" + std::to_string(k));
    }
}

void walk_case(rl::Shape s, unsigned inputs, unsigned top, bool grouped, unsigned chunk, bool gated, bool poison,
               bool clamped = false) {
    const std::string what = "N=" + std::to_string(s.rows) + " K=" + std::to_string(s.columns) +
                             " E=" + std::to_string(s.experts) + " R=" + std::to_string(inputs) +
                             " top=" + std::to_string(top) + (grouped ? " grouped" : " direct") +
                             " chunk=" + std::to_string(chunk) + (clamped ? " clamped" : gated ? " gated" : "");
    auto weights = random_values(s.weights(), s.columns + s.rows);
    std::fill_n(weights.begin(), 64, 0.F);
    for (unsigned i = 64; i < 128; ++i) weights[i] *= 0x1p-16F;
    const auto gate_image = rl::pack(s, weights);
    const auto up_image = rl::pack(s, random_values(s.weights(), s.columns + 77U));
    const auto gate = rl::View::open(rl::bytes(gate_image)), up = rl::View::open(rl::bytes(up_image));
    const auto x = random_values(std::size_t{inputs} * s.columns, inputs + 11U, clamped ? 3.1F : 0.0031F);
    const auto staged = host_stage(x, s.columns);
    const unsigned pairs = inputs * top;
    std::vector<std::uint32_t> ids(pairs);
    for (unsigned i = 0; i < pairs; ++i) ids[i] = (5U * i + i / top) % s.experts;
    if (grouped && pairs > 4) ids[3] = ids[1], ids[pairs - 1] = ids[1];
    if (poison) ids[pairs / 2] = s.experts;
    const Lists l = lists(ids, top, s.experts);
    std::vector<std::uint32_t> direct_rows(pairs);
    for (unsigned p = 0; p < pairs; ++p) direct_rows[p] = p / top;

    std::vector<float> expected(std::size_t{pairs} * s.rows), g(s.rows), u(s.rows);
    for (unsigned slot = 0; slot < pairs; ++slot) {
        const unsigned p = grouped ? l.inverse[slot] : slot, r = slot / top;
        auto y = std::span(expected).subspan(std::size_t{p} * s.rows, s.rows);
        if (ids[slot] >= s.experts) {
            std::fill(y.begin(), y.end(), std::numeric_limits<float>::quiet_NaN());
            continue;
        }
        const auto codes = std::span<const std::int8_t>(staged.codes).subspan(std::size_t{r} * s.columns, s.columns);
        const auto steps = std::span<const float>(staged.steps).subspan(std::size_t{r} * s.groups(), s.groups());
        rl::gemv_a8(gate, codes, steps, 1, gated ? std::span(g) : y, ids[slot]);
        if (gated) {
            rl::gemv_a8(up, codes, steps, 1, u, ids[slot]);
            for (unsigned n = 0; n < s.rows; ++n)
                y[n] = clamped
                           ? strix::moe::declared_math::swiglu_clamped(g[n], u[n], strix::core::rot_lut325::kSwigluClampLimit)
                           : rl::swiglu(g[n], u[n]);
        }
    }

    const Buffer<std::uint8_t> dgate(gate.bytes()), dup(up.bytes());
    const Buffer<float> dx(x);
    const DeviceStage stage(inputs, s.columns);
    stage.run(dx.span());
    stage.expect(staged, what);
    const Buffer<std::uint32_t> dcount(l.count), dexperts(grouped ? l.experts : ids), dbegins(l.begins),
        drows(grouped ? l.rows : direct_rows);
    const Buffer<float> dy(std::vector<float>(expected.size() + 2, kGuard));
    rl::WalkA8Launch a{s,
                       {dgate.span(), dup.span()},
                       inputs,
                       stage.code_span(),
                       stage.step_span(),
                       dy.span().subspan(1, expected.size()),
                       grouped ? rl::PairList{dcount.data(), dexperts.data(), dbegins.data(), drows.data(),
                                              static_cast<unsigned>(l.experts.size()) + 3U, pairs, false}
                               : rl::PairList{nullptr, dexperts.data(), nullptr, inputs == 1 ? nullptr : drows.data(), pairs,
                                              pairs, false},
                       chunk};
    {
        auto bad = a;
        bad.out = a.out.first(a.out.size() - 1);
        check(gpu::project_a8(bad, nullptr) == cudaErrorInvalidValue, "short output accepted");
        bad = a;
        bad.chunk = 3;
        check(gpu::project_a8(bad, nullptr) == cudaErrorInvalidValue, "chunk 3 accepted");
        bad = a;
        bad.tiles[0] = bad.tiles[0].first(bad.tiles[0].size() - rl::kTileBytes);
        check(gpu::project_a8(bad, nullptr) == cudaErrorInvalidValue, "short image accepted");
    }
    if (clamped) {
        check(gpu::swiglu_clamped_a8(a, 6.0F, nullptr) == cudaErrorInvalidValue, "a clamp limit without kernels accepted");
        check(gpu::swiglu_clamped_a8(a, std::numeric_limits<float>::quiet_NaN(), nullptr) == cudaErrorInvalidValue,
              "NaN clamp limit accepted");
    }
    ok(clamped ? gpu::swiglu_clamped_a8(a, strix::core::rot_lut325::kSwigluClampLimit, nullptr)
               : gated ? gpu::swiglu_a8(a, nullptr) : gpu::project_a8(a, nullptr));
    ok(cudaDeviceSynchronize());
    const auto y = dy.read();
    if (chunk == rl::kWmmaChunk) {
        a.allow_imma = false;
        ok(clamped ? gpu::swiglu_clamped_a8(a, strix::core::rot_lut325::kSwigluClampLimit, nullptr)
                   : gated ? gpu::swiglu_a8(a, nullptr) : gpu::project_a8(a, nullptr));
        const auto panel = dy.read();
        check(std::memcmp(y.data(), panel.data(), y.size() * sizeof(float)) == 0, "wide and panel differ");
        a.chunk = 4;
        ok(clamped ? gpu::swiglu_clamped_a8(a, strix::core::rot_lut325::kSwigluClampLimit, nullptr)
                   : gated ? gpu::swiglu_a8(a, nullptr) : gpu::project_a8(a, nullptr));
        const auto scalar = dy.read();
        check(std::memcmp(y.data(), scalar.data(), y.size() * sizeof(float)) == 0, "wide and dp4a differ");
    }
    check(y.front() == kGuard && y.back() == kGuard, "walk wrote outside its pairs");
    const auto actual = std::span<const float>(y).subspan(1, expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (std::isnan(expected[i])) {
            check(std::isnan(actual[i]), ("an expert outside the bank did not poison its pair: " + what).c_str());
        } else if (bits(actual[i]) != bits(expected[i])) {
            same(actual.subspan(i, 1), std::span<const float>(expected).subspan(i, 1), what + " at " + std::to_string(i));
        }
}

struct Block {
    rl::Shape wide, down;
    rl::Image gate, up, dn;
};
Block make_block(unsigned inter, unsigned hidden, unsigned experts, unsigned seed) {
    Block b{{inter, hidden, experts}, {hidden, inter, experts}, {}, {}, {}};
    b.gate = rl::pack(b.wide, random_values(b.wide.weights(), seed));
    b.up = rl::pack(b.wide, random_values(b.wide.weights(), seed + 1));
    b.dn = rl::pack(b.down, random_values(b.down.weights(), seed + 2));
    return b;
}
std::vector<float> host_block(const Block& b, std::span<const float> x, unsigned rows, std::span<const std::uint32_t> ids,
                              std::span<const float> coefficients, unsigned top, bool clamped) {
    const auto gate = rl::View::open(rl::bytes(b.gate)), up = rl::View::open(rl::bytes(b.up)),
               dn = rl::View::open(rl::bytes(b.dn));
    const unsigned inter = b.wide.rows, hidden = b.wide.columns;
    const auto staged = host_stage(x, hidden);
    std::vector<float> out(std::size_t{rows} * hidden, 0.0F), g(inter), u(inter), act(inter), y(hidden);
    for (unsigned slot = 0; slot < rows * top; ++slot) {
        const unsigned r = slot / top;
        const auto codes = std::span<const std::int8_t>(staged.codes).subspan(std::size_t{r} * hidden, hidden);
        const auto steps = std::span<const float>(staged.steps).subspan(std::size_t{r} * b.wide.groups(), b.wide.groups());
        rl::gemv_a8(gate, codes, steps, 1, g, ids[slot]);
        rl::gemv_a8(up, codes, steps, 1, u, ids[slot]);
        for (unsigned n = 0; n < inter; ++n)
            act[n] = clamped
                         ? strix::moe::declared_math::swiglu_clamped(g[n], u[n], strix::core::rot_lut325::kSwigluClampLimit)
                         : rl::swiglu(g[n], u[n]);
        const auto mid = host_stage(act, inter);
        rl::gemv_a8(dn, mid.codes, mid.steps, 1, y, ids[slot]);
        for (unsigned n = 0; n < hidden; ++n)
            out[std::size_t{r} * hidden + n] = std::fma(coefficients[slot], y[n], out[std::size_t{r} * hidden + n]);
    }
    return out;
}

struct DeviceBlock {
    rl::Shape wide, down;
    Buffer<std::uint8_t> gate, up, dn;
    explicit DeviceBlock(const Block& b)
        : wide(b.wide), down(b.down), gate(rl::bytes(b.gate)), up(rl::bytes(b.up)), dn(rl::bytes(b.dn)) {}
    DeviceBlock(rl::Shape w, rl::Shape d) : wide(w), down(d), gate(w.bytes()), up(w.bytes()), dn(d.bytes()) {}
};
struct Workspace {
    unsigned rows, top, inter, hidden;
    Buffer<std::int8_t> x_codes, a_codes;
    Buffer<float> x_steps, a_steps, act, pair_out, out;
    Workspace(unsigned r, unsigned t, unsigned i, unsigned h)
        : rows(r), top(t), inter(i), hidden(h), x_codes(std::size_t{r} * h), a_codes(std::size_t{r} * t * i),
          x_steps(std::size_t{r} * (h / 64)), a_steps(std::size_t{r} * t * (i / 64)), act(std::size_t{r} * t * i),
          pair_out(std::size_t{r} * t * h), out(std::size_t{r} * h) {}
};
void run_block(const DeviceBlock& d, const Workspace& w, std::span<const float> dx, const std::uint32_t* ids,
               const float* coefficients, const Buffer<std::uint32_t>* count, const Buffer<std::uint32_t>* experts,
               const Buffer<std::uint32_t>* begins, const Buffer<std::uint32_t>* rows, const Buffer<std::uint32_t>* inverse,
               unsigned groups, unsigned chunk, bool clamped, cudaStream_t stream) {
    const unsigned pairs = w.rows * w.top;
    const bool grouped = count != nullptr;
    ok(gpu::stage_a8({w.rows, w.hidden, dx, w.x_codes.span(), w.x_steps.span()}, stream));
    const rl::PairList wide_pairs =
        grouped ? rl::PairList{count->data(), experts->data(), begins->data(), rows->data(), groups, pairs, false}
                : rl::PairList{nullptr, ids, nullptr, nullptr, pairs, pairs, false};
    const rl::WalkA8Launch wide_launch{d.wide, {d.gate.span(), d.up.span()}, w.rows, w.x_codes.span(), w.x_steps.span(),
                                       w.act.span(), wide_pairs, chunk};
    ok(clamped ? gpu::swiglu_clamped_a8(wide_launch, strix::core::rot_lut325::kSwigluClampLimit, stream)
               : gpu::swiglu_a8(wide_launch, stream));
    ok(gpu::stage_a8({pairs, w.inter, w.act.span(), w.a_codes.span(), w.a_steps.span()}, stream));
    rl::PairList down_pairs = wide_pairs;
    down_pairs.rows = nullptr;
    down_pairs.pair_inputs = true;
    ok(gpu::project_a8({d.down, {d.dn.span(), {}}, pairs, w.a_codes.span(), w.a_steps.span(), w.pair_out.span(), down_pairs,
                        chunk},
                       stream));
    ok(gpu::combine_pairs({w.rows, w.top, w.hidden, w.pair_out.span(), {coefficients, pairs},
                           grouped ? inverse->data() : nullptr, w.out.span()},
                          stream));
}

void block_case(unsigned inter, unsigned hidden, unsigned experts, unsigned rows, unsigned top, bool grouped, unsigned chunk,
                bool negative, bool clamped = false) {
    const Block b = make_block(inter, hidden, experts, inter + hidden + rows);
    const auto x = random_values(std::size_t{rows} * hidden, rows + 5U, clamped ? 3.1F : 0.0027F);
    std::vector<std::uint32_t> ids(rows * top);
    std::vector<float> coefficients(ids.size());
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned k = 0; k < top; ++k) {
            ids[r * top + k] = (r * 3U + k * 2U + (r & 1U)) % experts;
            coefficients[r * top + k] = 0.031F * static_cast<float>(1U + (r + k) % 7U);
        }
    const auto expected = host_block(b, x, rows, ids, coefficients, top, clamped);
    const DeviceBlock d(b);
    const Workspace w(rows, top, inter, hidden);
    const Buffer<float> dx(x), dc(coefficients);
    const Buffer<std::uint32_t> di(ids);
    const Lists l = lists(ids, top, experts);
    const Buffer<std::uint32_t> count(l.count), le(l.experts), lb(l.begins), lr(l.rows), li(l.inverse);
    run_block(d, w, dx.span(), di.data(), dc.data(), grouped ? &count : nullptr, &le, &lb, &lr, &li,
              static_cast<unsigned>(l.experts.size()), chunk, clamped, nullptr);
    ok(cudaDeviceSynchronize());
    auto actual = w.out.read();
    const std::string what = "block inter=" + std::to_string(inter) + " hidden=" + std::to_string(hidden) +
                             " R=" + std::to_string(rows) + (grouped ? " grouped chunk=" : " direct chunk=") +
                             std::to_string(chunk) + (clamped ? " clamped" : "");
    same(actual, expected, what);
    if (!negative) return;
    auto codes = w.x_codes.read();
    codes[70] = static_cast<std::int8_t>(codes[70] == 127 ? 126 : codes[70] + 1);
    w.x_codes.write(codes);
    const rl::PairList pairs{nullptr, di.data(), nullptr, nullptr, rows * top, rows * top, false};
    check(rows == 1 && !grouped, "the negative control runs on the direct single-row block");
    ok(gpu::swiglu_a8({d.wide, {d.gate.span(), d.up.span()}, 1, w.x_codes.span(), w.x_steps.span(), w.act.span(), pairs, chunk},
                      nullptr));
    ok(gpu::stage_a8({top, inter, w.act.span(), w.a_codes.span(), w.a_steps.span()}, nullptr));
    auto down_pairs = pairs;
    down_pairs.pair_inputs = true;
    ok(gpu::project_a8({d.down, {d.dn.span(), {}}, top, w.a_codes.span(), w.a_steps.span(), w.pair_out.span(), down_pairs,
                        chunk},
                       nullptr));
    ok(gpu::combine_pairs({1, top, hidden, w.pair_out.span(), dc.span(), nullptr, w.out.span()}, nullptr));
    ok(cudaDeviceSynchronize());
    actual = w.out.read();
    check(mismatch(actual, expected) != expected.size(), "negative control: a changed input code went unnoticed");
}

void window_case() {
    const rl::Shape full{24, 2048, 3};
    const auto image = rl::pack(full, random_values(full.weights(), 99));
    const auto view = rl::View::open(rl::bytes(image));
    const unsigned rank = 1, half_groups = 16, first_group = rank * half_groups;
    const rl::Shape bank{full.rows, half_groups * rl::kGroup, full.experts};
    std::vector<std::uint8_t> bytes(bank.bytes());
    const std::size_t one = bank.bytes() / bank.experts;
    for (unsigned e = 0; e < full.experts; ++e)
        rl::window(view, e, 0, full.rows, first_group, half_groups, bank, std::span(bytes).subspan(e * one, one));
    const auto windowed = rl::View::open(bytes);
    const auto x = random_values(bank.columns, 5, 0.004F);
    const auto staged = host_stage(x, bank.columns);
    const unsigned expert = 2;
    std::vector<float> on_window(full.rows);
    rl::gemv_a8(windowed, staged.codes, staged.steps, 1, on_window, expert);
    for (unsigned r = 0; r < full.rows; ++r)
        for (unsigned g = 0; g < half_groups; ++g) {
            const auto a = view.group(expert, r, first_group + g), b = windowed.group(expert, r, g);
            check(a.words == b.words && a.scale == b.scale, "window changed a code or a scale");
        }
    const Buffer<std::uint8_t> db(windowed.bytes());
    const Buffer<float> dx(x), dy(full.rows);
    const DeviceStage stage(1, bank.columns);
    stage.run(dx.span());
    const std::vector<std::uint32_t> ids{expert};
    const Buffer<std::uint32_t> di(ids);
    ok(gpu::project_a8({bank, {db.span(), {}}, 1, stage.code_span(), stage.step_span(), dy.span(),
                        {nullptr, di.data(), nullptr, nullptr, 1, 1, false}, 1},
                       nullptr));
    ok(cudaDeviceSynchronize());
    same(dy.read(), on_window, "window");
}

void fill_bank(rl::Shape s, std::span<std::uint8_t> out, unsigned seed) {
    std::mt19937 rng(seed);
    const unsigned fields[]{rl::kMagic, s.rows, s.columns, s.experts};
    std::vector<std::uint8_t> tile(rl::kTileBytes);
    for (std::size_t t = 0; t < out.size(); t += rl::kTileBytes) {
        for (unsigned i = 0; i < rl::kScaleOffset; i += 4) {
            const unsigned v = static_cast<unsigned>(rng());
            std::memcpy(tile.data() + i, &v, 4);
        }
        for (unsigned l = 0; l < rl::kLanes; ++l) {
            const unsigned scale = 0x2c00U + ((static_cast<unsigned>(rng()) & 0x7fU) << 3U);
            const unsigned value = 2U * scale | ((fields[l / 8] >> (4 * (l % 8))) & 15U);
            tile[rl::kScaleOffset + 2 * l] = static_cast<std::uint8_t>(value);
            tile[rl::kScaleOffset + 2 * l + 1] = static_cast<std::uint8_t>(value >> 8U);
        }
        std::memcpy(out.data() + t, tile.data(), rl::kTileBytes);
    }
}

double median_us(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int bench(unsigned inter, unsigned hidden, unsigned experts, unsigned top, unsigned samples, unsigned chunk) {
    const rl::Shape wide{inter, hidden, experts}, down{hidden, inter, experts};
    check(wide.bytes() && down.bytes() && top && top <= experts && samples >= 3, "bench shape");
    check(chunk == 1U || chunk == 4U || chunk == rl::kWmmaChunk, "bench chunk");
    std::printf("grouped walk requested chunk=%u (rows > 8)\n", chunk);
    std::printf("bench shape: gate/up %u x %u, down %u x %u, %u experts, top %u; bank %.3f GiB (%.2f bit / weight)\n", inter,
                hidden, hidden, inter, experts, top, static_cast<double>(2 * wide.bytes() + down.bytes()) / double(1ULL << 30),
                rl::kBitsPerWeight);
    DeviceBlock d(wide, down);
    {
        std::vector<std::uint8_t> host(wide.bytes());
        fill_bank(wide, host, 1);
        d.gate.write(host);
        fill_bank(wide, host, 2);
        d.up.write(host);
        host.resize(down.bytes());
        fill_bank(down, host, 3);
        d.dn.write(host);
        const auto dn = rl::View::open(host);
        const auto act = random_values(inter, 4, 0.01F);
        const auto staged = host_stage(act, inter);
        std::vector<float> expected(hidden);
        rl::gemv_a8(dn, staged.codes, staged.steps, 1, expected, experts - 1);
        const Buffer<float> dx(act), dy(hidden);
        const Buffer<std::int8_t> dc(inter);
        const Buffer<float> ds(inter / 64);
        const std::vector<std::uint32_t> id{experts - 1};
        const Buffer<std::uint32_t> di(id);
        ok(gpu::stage_a8({1, inter, dx.span(), dc.span(), ds.span()}, nullptr));
        ok(gpu::project_a8({down, {d.dn.span(), {}}, 1, dc.span(), ds.span(), dy.span(),
                            {nullptr, di.data(), nullptr, nullptr, 1, 1, false}, 1},
                           nullptr));
        ok(cudaDeviceSynchronize());
        same(dy.read(), expected, "bench reference panel");
    }
    cudaEvent_t t0{}, t1{};
    ok(cudaEventCreate(&t0));
    ok(cudaEventCreate(&t1));
    const std::size_t expert_bytes = (2 * wide.bytes() + down.bytes()) / experts;
    for (const unsigned rows : {1U, 8U, 64U, 512U, 2048U}) {
        const unsigned pairs = rows * top;
        if (pairs > 65535U) continue;
        const Workspace w(rows, top, inter, hidden);
        const Buffer<float> dx(random_values(std::size_t{rows} * hidden, rows, 0.003F));
        const Buffer<float> dc(std::vector<float>(pairs, 0.125F));
        const unsigned fp_rows = rows <= rl::kMaxInputs ? rows : 0U;
        const Buffer<float> fp_out(std::size_t{pairs} * inter),
            fp_scratch(std::size_t{pairs} * (inter + hidden) + 16), fp_y(std::size_t{rows} * hidden);
        std::vector<double> a8, a8_clamped, fp;
        std::size_t touched = 0;
        for (unsigned s = 0; s < samples + 1; ++s) {
            std::vector<std::uint32_t> ids(pairs);
            std::mt19937 rng(1000U * rows + s);
            std::vector<std::uint32_t> pool(experts);
            for (unsigned r = 0; r < rows; ++r) {
                std::iota(pool.begin(), pool.end(), 0U);
                for (unsigned k = 0; k < top; ++k) std::swap(pool[k], pool[k + rng() % (experts - k)]);
                std::sort(pool.begin(), pool.begin() + top);
                for (unsigned k = 0; k < top; ++k) ids[r * top + k] = rows == 1 ? (s * top + k) % experts : pool[k];
            }
            const Lists l = lists(ids, top, experts);
            touched = l.experts.size();
            const Buffer<std::uint32_t> di(ids), count(l.count), le(l.experts), lb(l.begins), lr(l.rows), li(l.inverse);
            ok(cudaDeviceSynchronize());
            ok(cudaEventRecord(t0, nullptr));
            run_block(d, w, dx.span(), di.data(), dc.data(), rows == 1 ? nullptr : &count, &le, &lb, &lr, &li,
                      static_cast<unsigned>(l.experts.size()), rows <= 8 ? 1U : chunk, false, nullptr);
            ok(cudaEventRecord(t1, nullptr));
            ok(cudaEventSynchronize(t1));
            float ms = 0;
            ok(cudaEventElapsedTime(&ms, t0, t1));
            if (s) a8.push_back(1000.0 * static_cast<double>(ms));

            ok(cudaEventRecord(t0, nullptr));
            run_block(d, w, dx.span(), di.data(), dc.data(), rows == 1 ? nullptr : &count, &le, &lb, &lr, &li,
                      static_cast<unsigned>(l.experts.size()), rows <= 8 ? 1U : chunk, true, nullptr);
            ok(cudaEventRecord(t1, nullptr));
            ok(cudaEventSynchronize(t1));
            ok(cudaEventElapsedTime(&ms, t0, t1));
            if (s) a8_clamped.push_back(1000.0 * static_cast<double>(ms));

            if (fp_rows) {
                ok(cudaEventRecord(t0, nullptr));
                const rl::Routes routes{di.span(), {}, false};
                ok(gpu::launch({wide, rows, d.gate.span(), dx.span(), fp_out.span(), fp_scratch.span(), routes}, nullptr));
                ok(gpu::launch({wide, rows, d.up.span(), dx.span(), fp_out.span(), fp_scratch.span(), routes}, nullptr));
                const std::size_t slot_floats = std::size_t{pairs} * inter;
                if (pairs <= rl::kMaxInputs * top && rows <= rl::kMaxInputs)
                    ok(gpu::launch({down, rows, d.dn.span(), fp_out.span().first(slot_floats), fp_y.span(), fp_scratch.span(),
                                    rl::Routes{di.span(), dc.span(), true}},
                                   nullptr));
                ok(cudaEventRecord(t1, nullptr));
                ok(cudaEventSynchronize(t1));
                ok(cudaEventElapsedTime(&ms, t0, t1));
                if (s) fp.push_back(1000.0 * static_cast<double>(ms));
            }
        }
        const double us = median_us(a8), us_c = median_us(a8_clamped);
        const double bytes = static_cast<double>(touched) * static_cast<double>(expert_bytes);
        std::printf("rows %4u  touched experts %3zu  image bytes %8.2f MB  integer %9.1f us (%6.1f GB/s)  clamped %9.1f us",
                    rows, touched, bytes / 1e6, us, bytes / us / 1e3, us_c);
        if (!fp.empty()) std::printf("  fp32 walk %9.1f us (x%.2f)", median_us(fp), median_us(fp) / us);
        std::printf("\n");
    }
    (void)cudaEventDestroy(t0);
    (void)cudaEventDestroy(t1);
    std::puts(STRIX_PAIR_TEST_NAME
              " moe bench: synthetic codes, median of the samples after one discarded; state the power state and the "
              "kernel with any use of these numbers");
    return 0;
}

}  // namespace

int main(int argc, char** argv) try {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && devices == 0))
        return 77;
    ok(status);
    if (devices != 1) {
        std::puts("Select one visible device for " STRIX_PAIR_TEST_NAME " MoE parity");
        return 77;
    }
    cudaDeviceProp prop{};
    ok(cudaGetDeviceProperties(&prop, 0));
    if (prop.warpSize != 32) return 77;
    std::printf(STRIX_PAIR_TEST_NAME " moe device=%s wave=%d identity=%s\n", prop.name, prop.warpSize,
                std::string(rl::kIntegerIdentity).c_str());
    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        const auto arg = [&](int i, unsigned fallback) {
            return argc > i ? static_cast<unsigned>(std::strtoul(argv[i], nullptr, 10)) : fallback;
        };
        return bench(arg(2, 1024), arg(3, 4096), arg(4, 288), arg(5, 8), arg(6, 9), arg(7, 4));
    }
    stage_cases();
    // More than one register tile per expert, including a partial final tile.
    // Cross multiple N=16 tiles and a partial 16-pair tail in each lane layout.
    walk_case({32, 2304, 1}, 97, 1, true, rl::kWmmaChunk, false, false);
    walk_case({32, 1024, 1}, 97, 1, true, rl::kWmmaChunk, true, false, true);
    walk_case({32, 2048, 1}, 97, 1, true, rl::kWmmaChunk, false, false);
    // 4096 input rows, uneven expert lists with partial tiles, 32 lanes per row.
    walk_case({8, 2048, 11}, 4096, 1, true, rl::kWmmaChunk, false, false);
    walk_case({16, 2048, 7}, 151, 4, true, rl::kWmmaChunk, false, false);
    walk_case({16, 5120, 7}, 151, 4, true, rl::kWmmaChunk, true, false, true);
    walk_case({37, 2048, 7}, 83, 4, true, rl::kWmmaChunk, true, false, true);
    walk_case({38, 1024, 7}, 83, 4, true, rl::kWmmaChunk, false, false);
    walk_case({8, 5120, 7}, 83, 4, true, rl::kWmmaChunk, true, true, true);
    unsigned walks = 9;
    for (const unsigned l : {1U, 2U, 4U, 8U, 16U, 32U})
        for (const unsigned chunk : {1U, 4U}) {
            walk_case({5 * 32 / l, 64 * l * 3, 3}, 1, 2, false, chunk, false, false);
            walk_case({96 / l, 64 * l * 3, 5}, 7, 3, true, chunk, l == 8, false);
            walks += 2;
        }
    for (const unsigned chunk : {1U, 4U}) {
        walk_case({37, 2048, 7}, 9, 4, false, chunk, true, false);
        walk_case({37, 2048, 7}, 9, 4, true, chunk, true, false, true);
        walk_case({5, 4096, 9}, 1, 8, false, chunk, true, true, true);
        walk_case({38, 1024, 7}, 9, 4, true, chunk, false, true);
        walk_case({5, 4096, 9}, 1, 8, false, chunk, true, true);
        walks += 5;
    }
    block_case(128, 4096, 9, 1, 4, false, 1, true, false);
    block_case(128, 4096, 9, 6, 4, true, 1, false, false);
    block_case(128, 4096, 9, 6, 4, true, 4, false, false);
    block_case(128, 5120, 9, 4, 6, true, 4, false, true);
    block_case(64, 512, 7, 23, 3, true, 4, false, true);
    window_case();
    std::printf(STRIX_PAIR_TEST_NAME
                " moe PASS stage=4 walks=%u blocks=5 window=1 exact-bits guards refusals negative-control\n",
                walks);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, STRIX_PAIR_TEST_NAME " moe test: %s\n", e.what());
    return 1;
}
