// Integer RotLUT-3.25 routed-expert kernels on one visible wave32 device: every device result is compared bit for bit
// with the host statement (strix::core::rot_lut325::stage_a8 / gemv_a8 / swiglu and the slot-ordered FMA fold).
//   strix-hip-rot-lut325-moe-tests                 exactness, guards, refusals and the negative control
//   strix-hip-rot-lut325-moe-tests --bench [INTER HIDDEN EXPERTS TOP_K SAMPLES]
//       no-model timing of one routed MoE block at a serving shape (default: a GLM-5.3 TP2 rank slice,
//       1024 x 4096 gate / up and 4096 x 1024 down over 288 experts, top 8), integer walk against the FP32 walk of
//       the same image, for a decode step, a verify window and grouped prompt rows. Synthetic codes; a number from
//       here is a kernel receipt, not a model speed.
// tests/hip_rot_lut275_moe_tests.hip includes this file with STRIX_PAIR_TEST_FORMAT rot_lut275: the same cases on the
// 2.75-bit format (its walks; the input stage and the combine are shared).
#include <hip/hip_runtime.h>

#include "strix/moe/declared_exp.hpp"
#include "strix/hip_rot_lut225_launcher.hpp"
#include "strix/hip_rot_lut275_launcher.hpp"
#include "strix/hip_rot_lut325_launcher.hpp"

#ifndef STRIX_PAIR_TEST_FORMAT
#define STRIX_PAIR_TEST_FORMAT rot_lut325
#define STRIX_PAIR_TEST_HIP hip_rot_lut325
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
using strix::STRIX_PAIR_TEST_HIP::launch, strix::STRIX_PAIR_TEST_HIP::project_a8, strix::STRIX_PAIR_TEST_HIP::swiglu_a8;
using strix::STRIX_PAIR_TEST_HIP::swiglu_clamped_a8;
using strix::hip_rot_lut325::combine_pairs, strix::hip_rot_lut325::stage_a8;
}  // namespace gpu

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
void ok(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

template <class T>
class Buffer {
    T* data_ = nullptr;
    std::size_t size_{};

public:
    explicit Buffer(std::size_t n) : size_(n) {
        if (!n) return;
        void* p = nullptr;
        ok(hipMalloc(&p, n * sizeof(T)));
        data_ = static_cast<T*>(p);
    }
    explicit Buffer(std::span<const T> host) : Buffer(host.size()) { write(host); }
    explicit Buffer(const std::vector<T>& host) : Buffer(std::span<const T>(host)) {}
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if (data_) (void)hipFree(data_);
    }
    void write(std::span<const T> host, std::size_t at = 0) const {
        if (!host.empty()) ok(hipMemcpy(data_ + at, host.data(), host.size_bytes(), hipMemcpyHostToDevice));
    }
    [[nodiscard]] std::span<T> span() const { return {data_, size_}; }
    [[nodiscard]] T* data() const { return data_; }
    [[nodiscard]] std::vector<T> read() const {
        std::vector<T> out(size_);
        if (size_) ok(hipMemcpy(out.data(), data_, size_ * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }
};

std::vector<float> random_values(std::size_t n, unsigned seed, float scale = 0.000071F) {
    std::mt19937 rng(seed);
    std::vector<float> x(n);
    for (auto& f : x) f = static_cast<float>(static_cast<int>(rng() % 8191U) - 4095) * scale;
    return x;
}

// Expert-major pair lists of moe_core/compact_route_plan.hpp, built on the host: experts ascending, a pair per
// (row, slot) in row-major order inside an expert, and the inverse of every slot.
struct Lists {
    std::vector<std::uint32_t> count, experts, begins, rows, inverse;
};
Lists lists(std::span<const std::uint32_t> ids, unsigned top_k, unsigned experts) {
    Lists out;
    out.inverse.resize(ids.size());
    out.begins.push_back(0);
    for (unsigned e = 0; e <= experts; ++e) {  // an id past the bank keeps its group: the walk must poison it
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
// First index whose bits differ, or the size.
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

// Device stage of rows x columns against the host statement, with guards around both outputs.
struct DeviceStage {
    Buffer<std::int8_t> codes;
    Buffer<float> steps;
    unsigned rows, columns;
    DeviceStage(unsigned r, unsigned k) : codes(std::size_t{r} * k + 32), steps(std::size_t{r} * (k / rl::kGroup) + 2), rows(r), columns(k) {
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
        check(c[15] == -77 && c[c.size() - 16] == -77 && s.front() == kGuard && s.back() == kGuard, "stage wrote outside its rows");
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
        std::fill_n(x.begin(), 64, 0.0F);                                  // a zero group: step 0, codes 0
        if (k >= 448U) {
            x[64 + 9] = std::numeric_limits<float>::infinity();            // a nonfinite group: NaN step, codes 0
            x[128 + 3] = std::numeric_limits<float>::quiet_NaN();
            for (unsigned i = 192; i < 256; ++i) x[i] *= 0x1p-140F;        // subnormal peak: the direct quotient
            for (unsigned i = 256; i < 320; ++i) x[i] *= 0x1p+100F;        // large finite values
            x[320] = 7.0F;                                                 // one spike in an otherwise random group
            std::fill_n(x.begin() + 384, 64, -3.25F);                      // a constant group
        }
        const Buffer<float> dx(x);
        const DeviceStage stage(rows, k);
        stage.run(dx.span());
        stage.expect(host_stage(x, k), "K=" + std::to_string(k));
        for (unsigned live : {0U, 3U}) {
            const DeviceStage compact(rows, k);
            const Buffer<std::uint32_t> begins(std::vector<std::uint32_t>{0U, live});
            const Buffer<std::uint32_t> count(std::vector<std::uint32_t>{live ? 1U : 0U});
            ok(gpu::stage_a8({rows, k, dx.span(), compact.code_span(), compact.step_span(), begins.data(), count.data()}, nullptr));
            auto expected = host_stage(x, k);
            std::fill(expected.codes.begin() + live * k, expected.codes.end(), std::int8_t{-77});
            std::fill(expected.steps.begin() + live * k / rl::kGroup, expected.steps.end(), kGuard);
            compact.expect(expected, "compact stage");
        }
    }
}

// One walk against the host statement: every pair p of `ids` (row-major [inputs, top]) on expert ids[p].
// direct: pair p is group p. Otherwise the expert-major lists. chunk: 1 or 4.
// clamped: the gated walk with the clamped activation, on inputs large enough that both clamps act.
void walk_case(rl::Shape s, unsigned inputs, unsigned top, bool grouped, unsigned chunk, bool gated, bool poison, bool clamped = false, bool mixed = false) {
    const std::string what = "N=" + std::to_string(s.rows) + " K=" + std::to_string(s.columns) + " E=" + std::to_string(s.experts) +
                             " R=" + std::to_string(inputs) + " top=" + std::to_string(top) + (grouped ? " grouped" : " direct") +
                             " chunk=" + std::to_string(chunk) + (gated ? " gated" : "");
    auto weights = random_values(s.weights(), s.columns + s.rows);
    std::fill_n(weights.begin(), 64, 0.F);
    for (unsigned i = 64; i < 128; ++i) weights[i] *= 0x1p-16F;  // a subnormal binary16 scale
    const auto gate_image = rl::pack(s, weights);
    const auto up_image = rl::pack(s, random_values(s.weights(), s.columns + 77U));
    const auto gate = rl::View::open(rl::bytes(gate_image)), up = rl::View::open(rl::bytes(up_image));
    const auto x = random_values(std::size_t{inputs} * s.columns, inputs + 11U, clamped ? 3.1F : 0.0031F);
    const auto staged = host_stage(x, s.columns);
    const unsigned pairs = inputs * top;
    std::vector<std::uint32_t> ids(pairs);
    for (unsigned i = 0; i < pairs; ++i) ids[i] = (5U * i + i / top) % s.experts;
    if (grouped && pairs > 4) ids[3] = ids[1], ids[pairs - 1] = ids[1];  // an expert with several pairs
    if (mixed) {
        // Mean below 16, with adjacent groups on opposite sides of the cutoff.
        for (unsigned i = 0; i < pairs; ++i) ids[i] = i < 16U ? 0U : (i < 33U ? 1U : 2U);
    }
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
                y[n] = clamped ? strix::moe::declared_math::swiglu_clamped(g[n], u[n], strix::core::rot_lut325::kSwigluClampLimit)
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
    rl::WalkA8Launch a{s, {dgate.span(), dup.span()}, inputs, stage.code_span(), stage.step_span(),
                       dy.span().subspan(1, expected.size()),
                       grouped ? rl::PairList{dcount.data(), dexperts.data(), dbegins.data(), drows.data(),
                                              static_cast<unsigned>(l.experts.size()) + 3U, pairs, false}
                               : rl::PairList{nullptr, dexperts.data(), nullptr, inputs == 1 ? nullptr : drows.data(), pairs, pairs, false},
                       chunk};
    // Exercise the production device cuts, then compare both walks to the
    // original expert-major host statement independent of descriptor boundaries.
    const bool tiled = grouped && !poison && chunk == rl::kWmmaChunk &&
                       strix::hip_rot_lut325::wmma_tile_rows() == 64U;
    const unsigned cap = tiled ? std::min(pairs, s.experts + pairs / 64U) : 0U;
    const Buffer<unsigned> ge(cap), gb(cap + 1U), routes(ids), cold(s.experts + 1U);
    if (tiled) {
        ok(strix::hip_rot_lut325::compact_pairs({routes.data(), pairs, top, 0U, s.experts, 64U,
                                                 dcount.data(), ge.data(), gb.data(), drows.data(),
                                                 nullptr, nullptr, cold.data()}, nullptr));
        const auto shorts = cold.read();
        unsigned short_count = 0;
        const auto begins = gb.read();
        const auto experts = ge.read();
        unsigned group = 0;
        for (unsigned e = 0; e < s.experts; ++e) {
            const unsigned n = static_cast<unsigned>(std::count(ids.begin(), ids.end(), e));
            if (n && n <= 16U) check(shorts[++short_count] == group, "wrong M16 group");
            const unsigned tiles = (n + 63U) / 64U;
            for (unsigned t = 0; t < tiles; ++t, ++group) {
                check(group < cap && experts[group] == e, "wrong tiled expert");
                const unsigned size = begins[group + 1U] - begins[group];
                check(size == n / tiles + (t < n % tiles) && (size <= 16U) == (n <= 16U), "unbalanced pass");
            }
        }
        check(dcount.read()[0] == group && begins[group] == pairs, "wrong tiled coverage");
        check(shorts[0] == short_count, "wrong M16 count");
        // A reused CSR must reproduce all active descriptors, including
        // short indices shifted by cuts of earlier hot experts.
        const Buffer<unsigned> active(l.count), reused_count(1U), re(cap), rb(cap + 1U), rc(s.experts + 1U);
        ok(strix::hip_rot_lut325::tile_pairs({routes.data(), pairs, top, 0U, s.experts, 64U,
                                              reused_count.data(), re.data(), rb.data(), drows.data(),
                                              nullptr, nullptr, rc.data()},
                                             active.data(), dexperts.data(), dbegins.data(), nullptr));
        check(reused_count.read()[0] == group &&
              std::equal(experts.begin(), experts.begin() + group, re.read().begin()) &&
              std::equal(begins.begin(), begins.begin() + group + 1U, rb.read().begin()) &&
              std::equal(shorts.begin(), shorts.begin() + short_count + 1U, rc.read().begin()), "reused CSR cuts");
        a.pairs = {dcount.data(), ge.data(), gb.data(), drows.data(), cap, pairs, false, nullptr, 0U, cold.data()};
    }
    {
        auto bad = a;  // refusals: a short output, a misaligned image, a chunk the kernels do not have
        bad.out = a.out.first(a.out.size() - 1);
        check(gpu::project_a8(bad, nullptr) == hipErrorInvalidValue, "short output accepted");
        bad = a;
        bad.chunk = 3;
        check(gpu::project_a8(bad, nullptr) == hipErrorInvalidValue, "chunk 3 accepted");
        bad = a;
        bad.tiles[0] = bad.tiles[0].first(bad.tiles[0].size() - rl::kTileBytes);
        check(gpu::project_a8(bad, nullptr) == hipErrorInvalidValue, "short image accepted");
    }
    if (clamped)
        check(gpu::swiglu_clamped_a8(a, 6.0F, nullptr) == hipErrorInvalidValue, "a clamp limit without kernels accepted");
    ok(clamped ? gpu::swiglu_clamped_a8(a, strix::core::rot_lut325::kSwigluClampLimit, nullptr)
               : gated ? gpu::swiglu_a8(a, nullptr) : gpu::project_a8(a, nullptr));
    ok(hipDeviceSynchronize());
    const auto y = dy.read();
    check(y.front() == kGuard && y.back() == kGuard, "walk wrote outside its pairs");
    const auto actual = std::span<const float>(y).subspan(1, expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
        if (std::isnan(expected[i])) {
            check(std::isnan(actual[i]), ("an expert outside the bank did not poison its pair: " + what).c_str());
        } else if (bits(actual[i]) != bits(expected[i])) {
            same(actual.subspan(i, 1), std::span<const float>(expected).subspan(i, 1), what + " at " + std::to_string(i));
        }
}

// A whole routed block: stage, gate / up / activation, stage of the pairs' activations, down per pair, slot-ordered
// fold. Returns the device result and fills `expected` with the host statement.
struct Block {
    rl::Shape wide, down;  // gate / up [E, inter, hidden], down [E, hidden, inter]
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
                              std::span<const float> coefficients, unsigned top) {
    const auto gate = rl::View::open(rl::bytes(b.gate)), up = rl::View::open(rl::bytes(b.up)), dn = rl::View::open(rl::bytes(b.dn));
    const unsigned inter = b.wide.rows, hidden = b.wide.columns;
    const auto staged = host_stage(x, hidden);
    std::vector<float> out(std::size_t{rows} * hidden, 0.0F), g(inter), u(inter), act(inter), y(hidden);
    for (unsigned slot = 0; slot < rows * top; ++slot) {
        const unsigned r = slot / top;
        const auto codes = std::span<const std::int8_t>(staged.codes).subspan(std::size_t{r} * hidden, hidden);
        const auto steps = std::span<const float>(staged.steps).subspan(std::size_t{r} * b.wide.groups(), b.wide.groups());
        rl::gemv_a8(gate, codes, steps, 1, g, ids[slot]);
        rl::gemv_a8(up, codes, steps, 1, u, ids[slot]);
        for (unsigned n = 0; n < inter; ++n) act[n] = rl::swiglu(g[n], u[n]);
        const auto mid = host_stage(act, inter);
        rl::gemv_a8(dn, mid.codes, mid.steps, 1, y, ids[slot]);
        for (unsigned n = 0; n < hidden; ++n) out[std::size_t{r} * hidden + n] = std::fma(coefficients[slot], y[n], out[std::size_t{r} * hidden + n]);
    }
    return out;
}

struct DeviceBlock {
    rl::Shape wide, down;
    Buffer<std::uint8_t> gate, up, dn;
    explicit DeviceBlock(const Block& b) : wide(b.wide), down(b.down), gate(rl::bytes(b.gate)), up(rl::bytes(b.up)), dn(rl::bytes(b.dn)) {}
    DeviceBlock(rl::Shape w, rl::Shape d) : wide(w), down(d), gate(w.bytes()), up(w.bytes()), dn(d.bytes()) {}
};
struct Workspace {
    unsigned rows, top, inter, hidden;
    Buffer<std::int8_t> x_codes, a_codes;
    Buffer<float> x_steps, a_steps, act, pair_out, out;
    Workspace(unsigned r, unsigned t, unsigned i, unsigned h)
        : rows(r), top(t), inter(i), hidden(h), x_codes(std::size_t{r} * h), a_codes(std::size_t{r} * t * i), x_steps(std::size_t{r} * (h / 64)),
          a_steps(std::size_t{r} * t * (i / 64)), act(std::size_t{r} * t * i), pair_out(std::size_t{r} * t * h), out(std::size_t{r} * h) {}
};
// The four integer launches and the fold of one block. `l` null: direct pairs (one input row).
void run_block(const DeviceBlock& d, const Workspace& w, std::span<const float> dx, const std::uint32_t* ids, const float* coefficients,
               const Buffer<std::uint32_t>* count, const Buffer<std::uint32_t>* experts, const Buffer<std::uint32_t>* begins,
               const Buffer<std::uint32_t>* rows, const Buffer<std::uint32_t>* inverse, unsigned groups, unsigned chunk,
               hipStream_t stream, hipEvent_t* marks = nullptr) {
    const unsigned pairs = w.rows * w.top;
    const bool grouped = count != nullptr;
    ok(gpu::stage_a8({w.rows, w.hidden, dx, w.x_codes.span(), w.x_steps.span()}, stream));
    if (marks) ok(hipEventRecord(marks[0], stream));
    const rl::PairList wide_pairs = grouped ? rl::PairList{count->data(), experts->data(), begins->data(), rows->data(), groups, pairs, false}
                                            : rl::PairList{nullptr, ids, nullptr, nullptr, pairs, pairs, false};
    ok(gpu::swiglu_a8({d.wide, {d.gate.span(), d.up.span()}, w.rows, w.x_codes.span(), w.x_steps.span(), w.act.span(), wide_pairs, chunk}, stream));
    if (marks) ok(hipEventRecord(marks[1], stream));
    ok(gpu::stage_a8({pairs, w.inter, w.act.span(), w.a_codes.span(), w.a_steps.span()}, stream));
    if (marks) ok(hipEventRecord(marks[2], stream));
    rl::PairList down_pairs = wide_pairs;
    down_pairs.rows = nullptr;
    down_pairs.pair_inputs = true;
    ok(gpu::project_a8({d.down, {d.dn.span(), {}}, pairs, w.a_codes.span(), w.a_steps.span(), w.pair_out.span(), down_pairs, chunk}, stream));
    if (marks) ok(hipEventRecord(marks[3], stream));
    ok(gpu::combine_pairs({w.rows, w.top, w.hidden, w.pair_out.span(), {coefficients, pairs}, grouped ? inverse->data() : nullptr, w.out.span()}, stream));
}

void block_case(unsigned inter, unsigned hidden, unsigned experts, unsigned rows, unsigned top, bool grouped, unsigned chunk, bool negative) {
    const Block b = make_block(inter, hidden, experts, inter + hidden + rows);
    const auto x = random_values(std::size_t{rows} * hidden, rows + 5U, 0.0027F);
    std::vector<std::uint32_t> ids(rows * top);
    std::vector<float> coefficients(ids.size());
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned k = 0; k < top; ++k) {
            ids[r * top + k] = (r * 3U + k * 2U + (experts == 2U ? 0U : (r & 1U))) % experts;  // ascending inside a row for 2 top <= experts, shared across rows
            coefficients[r * top + k] = 0.031F * static_cast<float>(1U + (r + k) % 7U);
        }
    const auto expected = host_block(b, x, rows, ids, coefficients, top);
    const DeviceBlock d(b);
    const Workspace w(rows, top, inter, hidden);
    const Buffer<float> dx(x), dc(coefficients);
    const Buffer<std::uint32_t> di(ids);
    const Lists l = lists(ids, top, experts);
    const Buffer<std::uint32_t> count(l.count), le(l.experts), lb(l.begins), lr(l.rows), li(l.inverse);
    run_block(d, w, dx.span(), di.data(), dc.data(), grouped ? &count : nullptr, &le, &lb, &lr, &li,
              static_cast<unsigned>(l.experts.size()), chunk, nullptr);
    ok(hipDeviceSynchronize());
    auto actual = w.out.read();
    const std::string what = "block inter=" + std::to_string(inter) + " hidden=" + std::to_string(hidden) + " R=" + std::to_string(rows) +
                             (grouped ? " grouped chunk=" : " direct chunk=") + std::to_string(chunk);
    same(actual, expected, what);
    if (grouped && chunk == rl::kWmmaChunk && experts > 1U) {
        const auto paired = w.pair_out.read();
        ok(hipMemset(w.out.data(), 0xff, actual.size() * sizeof(float)));
        ok(hipMemset(w.pair_out.data(), 0xff, paired.size() * sizeof(float)));
        run_block(d, w, dx.span(), di.data(), dc.data(), &count, &le, &lb, &lr, &li,
                  static_cast<unsigned>(l.experts.size()), 4U, nullptr);
        ok(hipDeviceSynchronize());
        same(w.pair_out.read(), paired, what + " dot4 vs WMMA pairs");
        same(w.out.read(), actual, what + " dot4 vs WMMA combine");
    }
    if (grouped) {
        const unsigned pairs = rows * top;
        std::vector<std::uint32_t> slots(pairs);
        for (unsigned i = 0; i < pairs; ++i) slots[l.inverse[i]] = i;
        const Buffer<std::uint32_t> targets(slots);
        const Buffer<float> direct(std::size_t{pairs} * hidden);
        const rl::PairList mapped{count.data(), le.data(), lb.data(), nullptr,
                                  static_cast<unsigned>(l.experts.size()), pairs, true, targets.data()};
        ok(gpu::project_a8({d.down, {d.dn.span(), {}}, pairs, w.a_codes.span(), w.a_steps.span(), direct.span(), mapped, chunk}, nullptr));
        ok(hipDeviceSynchronize());
        const auto ordered = w.pair_out.read();
        std::vector<float> reference(ordered.size());
        for (unsigned i = 0; i < pairs; ++i)
            std::copy_n(ordered.data() + std::size_t{l.inverse[i]} * hidden, hidden, reference.data() + std::size_t{i} * hidden);
        same(direct.read(), reference, what + " mapped down");
    }
    if (grouped && chunk == rl::kWmmaChunk) {
        // Also verify combine_pairs with optional shared addition matches FMA-fold + shared bit for bit.
        const auto shared_host = random_values(std::size_t{rows} * hidden, rows + 91U, 0.013F);
        const Buffer<float> dshared(shared_host);
        std::vector<float> expected_shared(expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i) expected_shared[i] = expected[i] + shared_host[i];
        ok(gpu::combine_pairs({rows, top, hidden, w.pair_out.span(), dc.span(), li.data(), w.out.span(), dshared.data()}, nullptr));
        ok(hipDeviceSynchronize());
        same(w.out.read(), expected_shared, what + " +shared");
    }
    if (!negative) return;
    // Negative control: one staged input byte changed by one step must change the result, and the comparison must
    // report it. A comparison that cannot fail proves nothing.
    auto codes = w.x_codes.read();
    codes[70] = static_cast<std::int8_t>(codes[70] == 127 ? 126 : codes[70] + 1);
    w.x_codes.write(codes);
    const rl::PairList pairs{nullptr, di.data(), nullptr, nullptr, rows * top, rows * top, false};
    check(rows == 1 && !grouped, "the negative control runs on the direct single-row block");
    ok(gpu::swiglu_a8({d.wide, {d.gate.span(), d.up.span()}, 1, w.x_codes.span(), w.x_steps.span(), w.act.span(), pairs, chunk}, nullptr));
    ok(gpu::stage_a8({top, inter, w.act.span(), w.a_codes.span(), w.a_steps.span()}, nullptr));
    auto down_pairs = pairs;
    down_pairs.pair_inputs = true;
    ok(gpu::project_a8({d.down, {d.dn.span(), {}}, top, w.a_codes.span(), w.a_steps.span(), w.pair_out.span(), down_pairs, chunk}, nullptr));
    ok(gpu::combine_pairs({1, top, hidden, w.pair_out.span(), dc.span(), nullptr, w.out.span()}, nullptr));
    ok(hipDeviceSynchronize());
    actual = w.out.read();
    check(mismatch(actual, expected) != expected.size(), "negative control: a changed input code went unnoticed");
}

// A rank's window of a full expert (output rows of gate / up, input columns of down) evaluated on the device equals
// the host statement on the same rows and columns of the full image.
void window_case() {
    const rl::Shape full{24, 2048, 3};  // 32 groups, one row per tile
    const auto image = rl::pack(full, random_values(full.weights(), 99));
    const auto view = rl::View::open(rl::bytes(image));
    const unsigned rank = 1, half_groups = 16, first_group = rank * half_groups;
    const rl::Shape bank{full.rows, half_groups * rl::kGroup, full.experts};  // 16 groups: two rows per tile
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
    // The window keeps every code and scale of its source groups (checked here); its lane tree is that of its own
    // shape (16 lanes, two rows per tile), which is what the device must reproduce.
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
                        {nullptr, di.data(), nullptr, nullptr, 1, 1, false}, 1}, nullptr));
    ok(hipDeviceSynchronize());
    same(dy.read(), on_window, "window");
}

// ---- bench ---------------------------------------------------------------------------------------------------------------
// A valid synthetic bank without the host coder: random pair codes, a positive scale per group and the shape tags.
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
            const unsigned scale = 0x2c00U + ((static_cast<unsigned>(rng()) & 0x7fU) << 3U);  // about 2^-4 .. 2^-3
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

int bench(unsigned inter, unsigned hidden, unsigned experts, unsigned top, unsigned samples) {
    const rl::Shape wide{inter, hidden, experts}, down{hidden, inter, experts};
    check(wide.bytes() && down.bytes() && top && top <= experts && samples >= 3, "bench shape");
    std::printf("bench shape: gate/up %u x %u, down %u x %u, %u experts, top %u; bank %.3f GiB (%.2f bit / weight)\n", inter, hidden,
                hidden, inter, experts, top, static_cast<double>(2 * wide.bytes() + down.bytes()) / double(1ULL << 30), rl::kBitsPerWeight);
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
        // One expert through the host statement, so a timed kernel is also a checked kernel.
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
        ok(gpu::project_a8({down, {d.dn.span(), {}}, 1, dc.span(), ds.span(), dy.span(), {nullptr, di.data(), nullptr, nullptr, 1, 1, false}, 1}, nullptr));
        ok(hipDeviceSynchronize());
        same(dy.read(), expected, "bench reference panel");
    }
    hipEvent_t t0{}, t1{};
    ok(hipEventCreate(&t0));
    ok(hipEventCreate(&t1));
    hipEvent_t marks[5]{};
    for (auto& mark : marks) ok(hipEventCreate(&mark));
    const std::size_t expert_bytes = (2 * wide.bytes() + down.bytes()) / experts;
    for (const unsigned rows : {1U, 8U, 64U, 128U, 256U, 512U, 1024U, 2048U, 4096U}) {
        const unsigned pairs = rows * top;
        if (pairs > 65535U) continue;
        const Workspace w(rows, top, inter, hidden);
        const Buffer<float> dx(random_values(std::size_t{rows} * hidden, rows, 0.003F));
        const Buffer<float> dc(std::vector<float>(pairs, 0.125F));
        // FP32 walk of the same image (the v1 identity): gate, up, the fold of down; no activation between them.
        const unsigned fp_rows = rows <= rl::kMaxInputs ? rows : 0U;
        const Buffer<float> fp_out(std::size_t{pairs} * inter), fp_scratch(std::size_t{pairs} * (inter + hidden) + 16), fp_y(std::size_t{rows} * hidden);
        std::vector<double> a8, fp, stages[6];
        const bool detail = rows >= 1024U && experts <= 512U;
        const unsigned tile_rows = strix::hip_rot_lut325::wmma_tile_rows();
        const unsigned groups = detail ? std::min(pairs, experts + pairs / tile_rows) : 0U;
        const Buffer<std::uint32_t> group_count(1), ge(groups), gb(groups + 1U), gr(pairs), gi(pairs), gs(pairs);
        std::size_t touched = 0;
        for (unsigned s = 0; s < samples + 1; ++s) {
            // Distinct experts every sample: a repeated small set would be served by the last-level cache.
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
            ok(hipDeviceSynchronize());
            ok(hipEventRecord(t0, nullptr));
            run_block(d, w, dx.span(), di.data(), dc.data(), rows == 1 ? nullptr : &count, &le, &lb, &lr, &li,
                      static_cast<unsigned>(l.experts.size()), rows <= 8 ? 1U : rl::kWmmaChunk, nullptr);
            ok(hipEventRecord(t1, nullptr));
            ok(hipEventSynchronize(t1));
            float ms = 0;
            ok(hipEventElapsedTime(&ms, t0, t1));
            if (!s && rows >= 64U) {
                // Check the discarded sample before timing. A bad gate can be hidden by A8 rounding.
                const auto act = w.act.read(), down_values = w.pair_out.read(), combined = w.out.read();
                run_block(d, w, dx.span(), di.data(), dc.data(), &count, &le, &lb, &lr, &li,
                          static_cast<unsigned>(l.experts.size()), 4U, nullptr);
                same(act, w.act.read(), "WMMA gate/up vs dot4");
                same(down_values, w.pair_out.read(), "WMMA down vs dot4");
                same(combined, w.out.read(), "WMMA combine vs dot4");
            }
            // Separate replay with production-sized CSR tiles. Keep event
            // overhead and device compaction out of the historical total.
            if (detail) {
                const auto reference = s ? std::vector<float>{} : w.out.read();
                ok(hipEventRecord(t0, nullptr));
                ok(strix::hip_rot_lut325::compact_pairs({di.data(), pairs, top, 0U, experts, tile_rows,
                    group_count.data(), ge.data(), gb.data(), gr.data(), gs.data(), gi.data()}, nullptr));
                ok(hipEventRecord(t1, nullptr));
                run_block(d, w, dx.span(), di.data(), dc.data(), &group_count, &ge, &gb, &gr, &gi,
                          groups, rl::kWmmaChunk, nullptr, marks);
                const auto end = marks[4];
                ok(hipEventRecord(end, nullptr));
                ok(hipEventSynchronize(end));
                const hipEvent_t events[]{t0, t1, marks[0], marks[1], marks[2], marks[3], end};
                if (!s) same(w.out.read(), reference, "device compact WMMA vs host lists dot4");
                else for (unsigned i = 0; i < 6U; ++i) {
                    float elapsed{};
                    ok(hipEventElapsedTime(&elapsed, events[i], events[i + 1U]));
                    stages[i].push_back(1000.0 * elapsed);
                }
            }
            if (s) a8.push_back(1000.0 * static_cast<double>(ms));
            if (fp_rows) {
                ok(hipEventRecord(t0, nullptr));
                const rl::Routes routes{di.span(), {}, false};
                ok(gpu::launch({wide, rows, d.gate.span(), dx.span(), fp_out.span(), fp_scratch.span(), routes}, nullptr));
                ok(gpu::launch({wide, rows, d.up.span(), dx.span(), fp_out.span(), fp_scratch.span(), routes}, nullptr));
                const std::size_t slot_floats = std::size_t{pairs} * inter;
                if (pairs <= rl::kMaxInputs * top && rows <= rl::kMaxInputs)
                    ok(gpu::launch({down, rows, d.dn.span(), fp_out.span().first(slot_floats), fp_y.span(), fp_scratch.span(),
                                    rl::Routes{di.span(), dc.span(), true}}, nullptr));
                ok(hipEventRecord(t1, nullptr));
                ok(hipEventSynchronize(t1));
                ok(hipEventElapsedTime(&ms, t0, t1));
                if (s) fp.push_back(1000.0 * static_cast<double>(ms));
            }
        }
        const double us = median_us(a8), bytes = static_cast<double>(touched) * static_cast<double>(expert_bytes);
        std::printf("rows %4u  touched experts %3zu  image bytes %8.2f MB  integer %9.1f us (%6.1f GB/s image, %8.1f rows/s)", rows, touched,
                    bytes / 1e6, us, bytes / us / 1e3, 1e6 * rows / us);
        if (detail) std::printf("  tiled us compact %.1f stage_x %.1f gate_up %.1f stage_act %.1f down %.1f combine %.1f",
            median_us(stages[0]), median_us(stages[1]), median_us(stages[2]), median_us(stages[3]),
            median_us(stages[4]), median_us(stages[5]));
        if (!fp.empty()) std::printf("  fp32 walk %9.1f us (x%.2f)", median_us(fp), median_us(fp) / us);
        std::printf("\n");
    }
    for (auto mark : marks) ok(hipEventDestroy(mark));
    (void)hipEventDestroy(t0);
    (void)hipEventDestroy(t1);
    std::puts(STRIX_PAIR_TEST_NAME " moe bench: synthetic codes, median of the samples after one discarded; state the power state and the "
              "kernel with any use of these numbers");
    return 0;
}

}  // namespace

int main(int argc, char** argv) try {
    int devices = 0;
    const auto status = hipGetDeviceCount(&devices);
    if (status == hipErrorNoDevice || status == hipErrorInsufficientDriver || (status == hipSuccess && devices == 0)) return 77;
    ok(status);
    if (devices != 1) {
        std::puts("Select one visible device for " STRIX_PAIR_TEST_NAME " MoE parity");
        return 77;
    }
    hipDeviceProp_t prop{};
    ok(hipGetDeviceProperties(&prop, 0));
    if (prop.warpSize != 32) return 77;
    std::printf(STRIX_PAIR_TEST_NAME " moe device=%s wave=%d identity=%s\n", prop.name, prop.warpSize, std::string(rl::kIntegerIdentity).c_str());
    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        const auto arg = [&](int i, unsigned fallback) { return argc > i ? static_cast<unsigned>(std::strtoul(argv[i], nullptr, 10)) : fallback; };
        return bench(arg(2, 1024), arg(3, 4096), arg(4, 288), arg(5, 8), arg(6, 9));
    }
    stage_cases();
    unsigned walks = 0;
    for (const unsigned l : {1U, 2U, 4U, 8U, 16U, 32U})  // every lane count, three K steps, a partial last wave group
        for (const unsigned chunk : {1U, 4U, rl::kWmmaChunk}) {
            walk_case({5 * 32 / l, 64 * l * 3, 3}, 1, 2, false, chunk, false, false);
            walk_case({96 / l, 64 * l * 3, 5}, 7, 3, true, chunk, l == 8, false);
            walks += 2;
        }
    for (const unsigned chunk : {1U, 4U, rl::kWmmaChunk}) {
        walk_case({37, 2048, 7}, 9, 4, false, chunk, true, false);  // 37 panels: a burst that ends inside the matrix
        walk_case({37, 2048, 7}, 9, 4, true, chunk, true, false, true);   // the clamped activation, grouped
        walk_case({5, 4096, 9}, 1, 8, false, chunk, true, true, true);    // the same on a decode step with a poisoned pair
        walk_case({38, 1024, 7}, 9, 4, true, chunk, false, true);   // two rows per tile, a poisoned pair
        walk_case({5, 4096, 9}, 1, 8, false, chunk, true, true);    // a decode step with one expert outside the bank
        walks += 5;
    }
    // Cross the dispatch threshold with multi-expert CSR and compare both device paths.
    for (const unsigned rows : {17U, 33U, 48U})
        block_case(128, 512, 2, rows, 1, true, rl::kWmmaChunk, false);
    for (const unsigned rows : {16U, 17U, 33U, 48U, 63U, 64U, 65U, 1024U, 4096U})
        block_case(64, 512, 5, rows, 2, true, rl::kWmmaChunk, false);
    // The routed block at the rank widths of a 4096-wide model with a 1024-wide expert slice.
    block_case(128, 4096, 9, 1, 4, false, 1, true);
    block_case(128, 4096, 9, 6, 4, true, 1, false);
    block_case(128, 4096, 9, 6, 4, true, 4, false);
    block_case(64, 512, 7, 23, 3, true, 4, false);
    block_case(128, 4096, 5, 41, 4, true, rl::kWmmaChunk, false);  // > 32 pairs/expert: multi-tile WMMA prefill
    for (unsigned rows : {15U, 16U, 17U, 31U, 32U, 33U, 48U})
        block_case(128, 5120, 1, rows, 1, true, rl::kWmmaChunk, false);
    const bool bm64 = strix::hip_rot_lut325::bm64_mode(strix::hip_rot_lut325::wmma_tile_mode());
    if (strix::hip_rot_lut325::wmma_tile_mode() == strix::hip_rot_lut325::kBm64GateUpMode) {
        // One expert fixes the descriptor count for both pair formats.
        for (unsigned count : {16U, 17U, 32U, 33U, 48U, 49U, 64U, 65U, 96U, 97U}) {
            walk_case({64, 5120, 1}, count, 1, true, rl::kWmmaChunk, true, false);
            walk_case({64, 2304, 1}, count, 1, true, rl::kWmmaChunk, false, false);
            walks += 2;
        }
        // Compare raw gate/up outputs before requantization can hide a changed bit.
        // One expert receives 65 rows, exercising two balanced passes.
        for (unsigned columns : {384U, 768U, 5120U}) {
            for (bool clamped : {false, true}) {
                walk_case({128, columns, 1}, 65, 1, true, rl::kWmmaChunk, true, false, clamped);
                ++walks;
            }
        }
    }
    if (bm64) {
        // Carry both scans across a full wave and a partial wave.
        walk_case({64, 768, 37}, 111, 1, true, rl::kWmmaChunk, false, false);
        ++walks;
        for (bool gated : {false, true}) {
            walk_case({128, 768, 3}, 34, 1, true, rl::kWmmaChunk, gated, false, false, true);
            ++walks;
        }
        // Both down layouts, with multiple cooperative passes.
        for (unsigned inter : {384U, 768U})
            block_case(inter, 3072, 2, 129, 1, true, rl::kWmmaChunk, false);
    }
    window_case();
    std::printf(STRIX_PAIR_TEST_NAME " moe PASS stage=4 walks=%u blocks=%u window=1 exact-bits guards refusals negative-control\n",
                walks, bm64 ? 26U : 24U);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, STRIX_PAIR_TEST_NAME " moe test: %s\n", e.what());
    return 1;
}
