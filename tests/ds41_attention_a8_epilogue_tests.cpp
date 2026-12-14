// DS41 attention combine, A8 epilogue (src/hip_ds41_attention.hip, attention_combine_head): the codes, deltas and sums
// it writes for o are those of the separate enqueue_quantize_a8 pass over the o it stores. The exact attention and the
// flash attention (ds41-attn-bf16flash-v1: attention_flash_combine_kernel) run the same combine code, so the prefill may
// take o's A8 from either (STRIX_DS41_PREFILL_O_A8_FUSED) instead of launching the quantize pass.
//
// This is the host model of the two wave topologies over one 32-value group (the device fixture
// tests/hip_ds41_fast_attn_tests.hip compares the kernels themselves):
//   combine   lanes 2k and 2k + 1 hold 16 values each; a lane's maximum starts at |its first value| and takes the other
//             15 with fmaxf, then the partner lane's maximum; code = clamp(rint(v / delta)); the two lanes' code sums add;
//   quantize  one value per lane; the maximum and the sum over the xor butterfly 16, 8, 4, 2, 1.
// Both apply the a8g32-v1 scale rule to the group maximum. Checked on every group here:
//   1. codes and sums equal; deltas bitwise equal, or NaN in both (an all-NaN group keeps a NaN maximum in both);
//   2. with at least one value that is not NaN, both equal the ONE CPU reference strix::core::a8g32::quantize_group;
//   3. the addresses: the epilogue's (row, head, lane) -> code / delta index of a call whose view starts at any window
//      or run of the chunk == the row layout the quantize pass writes for a row width of heads x 512 (32 and 64 heads,
//      odd row counts), every code and group written exactly once.
// Negative control: a maximum seeded from +0 (the CPU reference's seed) differs on an all-NaN group.
#include "strix/core/a8g32.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
namespace a8 = strix::core::a8g32;

int failures = 0;
void expect(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}
std::uint32_t bits(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}

using Group = std::array<float, 32>;
struct Out {
    std::array<std::int8_t, 32> codes{};
    float delta = 0.0F;
    std::int32_t sum = 0;
};
struct Scale { float delta; bool tiny; };
// src/ops/a8/a8_group_device.hpp, group_scale
Scale group_scale(float amax) {
    const bool tiny = amax > 0.0F && amax < a8::tiny_below;
    return {amax == 0.0F || tiny ? 1.0F : amax / a8::code_max, tiny};
}
int code_of(float x, const Scale& s) {
    const float rounded = s.tiny ? 0.0F : std::nearbyint(x / s.delta);
    return static_cast<int>(std::fmin(a8::code_max, std::fmax(-a8::code_max, rounded)));
}

// attention_combine_head's epilogue: two lanes of 16 values
Out combine(const Group& x, bool seed_zero = false) {
    Out o;
    float amax[2];
    for (unsigned lane = 0; lane < 2; ++lane) {
        amax[lane] = seed_zero ? 0.0F : std::fabs(x[16U * lane]);
        for (unsigned i = seed_zero ? 0U : 1U; i < 16; ++i) amax[lane] = std::fmax(amax[lane], std::fabs(x[16U * lane + i]));
    }
    const float group_max[2] = {std::fmax(amax[0], amax[1]), std::fmax(amax[1], amax[0])};
    int sum[2] = {0, 0};
    for (unsigned lane = 0; lane < 2; ++lane) {
        const Scale s = group_scale(group_max[lane]);
        if (lane == 0U) o.delta = s.delta;  // the even lane stores the group's delta and sum
        for (unsigned i = 0; i < 16; ++i) {
            const int c = code_of(x[16U * lane + i], s);
            o.codes[16U * lane + i] = static_cast<std::int8_t>(c);
            sum[lane] += c;
        }
    }
    o.sum = sum[0] + sum[1];
    return o;
}
// quantize_a8_kernel (ops::a8::quantize_group): one value per lane, xor butterfly
Out quantize(const Group& x) {
    Out o;
    std::array<float, 32> amax{};
    for (unsigned l = 0; l < 32; ++l) amax[l] = std::fabs(x[l]);
    for (unsigned stride = 16; stride != 0U; stride /= 2U) {
        const auto before = amax;
        for (unsigned l = 0; l < 32; ++l) amax[l] = std::fmax(before[l], before[l ^ stride]);
    }
    std::array<int, 32> sum{};
    for (unsigned l = 0; l < 32; ++l) {
        const Scale s = group_scale(amax[l]);
        if (l == 0U) o.delta = s.delta;
        sum[l] = code_of(x[l], s);
        o.codes[l] = static_cast<std::int8_t>(sum[l]);
    }
    for (unsigned stride = 16; stride != 0U; stride /= 2U) {
        const auto before = sum;
        for (unsigned l = 0; l < 32; ++l) sum[l] = before[l] + before[l ^ stride];
    }
    o.sum = sum[0];
    return o;
}
bool same(const Out& a, const Out& b) {
    const bool delta = std::isnan(a.delta) ? std::isnan(b.delta) : bits(a.delta) == bits(b.delta);
    return a.codes == b.codes && a.sum == b.sum && delta;
}

void group_case(const Group& x, const char* what) {
    const Out c = combine(x), q = quantize(x);
    expect(same(c, q), what);
    bool any = false;
    for (const float v : x) any = any || !std::isnan(v);
    if (!any) {
        expect(std::isnan(c.delta) && std::isnan(q.delta), "an all-NaN group keeps a NaN delta in both kernels");
        return;
    }
    Out ref;
    const auto r = a8::quantize_group(x.data(), ref.codes.data());
    ref.delta = r.delta;
    ref.sum = r.sum;
    expect(same(c, ref), what);
}

// 3. addresses of one chunk of `rows` rows: calls over windows of `window` rows (the exact form) or one run (flash)
void layout_case(unsigned rows, unsigned heads, unsigned window) {
    const unsigned QL = heads * 512U, groups_per_row = QL / 32U;
    std::vector<unsigned> code_writes(std::size_t{rows} * QL, 0U), group_writes(std::size_t{rows} * groups_per_row, 0U);
    bool match = true;
    for (unsigned w0 = 0; w0 < rows; w0 += window) {
        const unsigned n = window < rows - w0 ? window : rows - w0;
        // the prefill's view of the call: v.codes = ocodes + w0 * QL, v.deltas = odeltas + w0 * QL / 32
        const std::size_t codes0 = std::size_t{w0} * QL, deltas0 = std::size_t{w0} * QL / 32U;
        for (unsigned r = 0; r < n; ++r)
            for (unsigned h = 0; h < heads; ++h)
                for (unsigned lane = 0; lane < 32; ++lane) {
                    const std::size_t at = (std::size_t{r} * heads + h) * 512U + 16U * lane;
                    for (unsigned i = 0; i < 16; ++i) ++code_writes[codes0 + at + i];
                    if ((lane & 1U) == 0U) {
                        const std::size_t g = deltas0 + at / 32U;
                        ++group_writes[g];
                        // quantize_a8_kernel(values, width = QL, pitch = QL): group `group` of row `row`
                        const unsigned row = w0 + r, group = (h * 512U + 16U * lane) / 32U;
                        match = match && g == std::size_t{row} * groups_per_row + group &&
                                codes0 + at == std::size_t{row} * QL + 32U * group;
                    }
                }
    }
    bool once = true;
    for (const auto n : code_writes) once = once && n == 1U;
    for (const auto n : group_writes) once = once && n == 1U;
    expect(match, "the epilogue's group index is the quantize pass's row layout");
    expect(once, "every code and every group written exactly once");
}

}  // namespace

int main() {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const float tiny = a8::tiny_below, denorm = std::numeric_limits<float>::denorm_min();
    Group g{};
    group_case(g, "zeros");
    g.fill(-0.0F);
    group_case(g, "negative zeros");
    g.fill(0.0F);
    g[7] = denorm;
    group_case(g, "one subnormal (tiny group: delta 1, codes 0)");
    g[7] = std::nextafter(tiny, 0.0F);
    group_case(g, "just below 2^-119");
    g[7] = tiny;
    group_case(g, "2^-119 (not tiny)");
    g[23] = -tiny;
    group_case(g, "2^-119 in both lanes");
    g.fill(0.0F);
    g[31] = 1.0F;
    group_case(g, "the maximum in the odd lane's last value");
    g.fill(0.0F);
    g[0] = -3.5F;
    g[16] = 3.5F / 127.0F * 0.5F;   // a tie at code 0.5
    g[17] = 3.5F / 127.0F * 1.5F;   // a tie at code 1.5
    g[18] = -3.5F / 127.0F * 2.5F;  // a tie at code -2.5
    group_case(g, "ties to even");
    g.fill(1.0F);
    g[3] = inf;
    group_case(g, "one infinity (delta inf: codes 0, the infinity NaN / inf -> clamp)");
    g[19] = -inf;
    group_case(g, "infinities in both lanes");
    g.fill(2.0F);
    g[0] = nan;
    group_case(g, "a NaN in the even lane's first value (its seed)");
    g.fill(2.0F);
    g[16] = nan;
    group_case(g, "a NaN in the odd lane's first value");
    g.fill(nan);
    g[31] = -4.0F;
    group_case(g, "one finite value among NaNs");
    for (unsigned i = 0; i < 16; ++i) g[i] = nan;
    for (unsigned i = 16; i < 32; ++i) g[i] = 0.25F * static_cast<float>(i);
    group_case(g, "an all-NaN lane beside a finite lane");
    g.fill(nan);
    group_case(g, "all NaN");
    g.fill(std::numeric_limits<float>::max());
    g[9] = -std::numeric_limits<float>::max();
    group_case(g, "largest finite values (clamp edges)");
    {  // negative control: the +0 seed of the CPU reference is not the kernels' rule on an all-NaN group
        Group all;
        all.fill(nan);
        expect(!same(combine(all, true), quantize(all)), "a +0 seed must differ from the quantize pass on an all-NaN group");
    }
    std::mt19937 rng(20261214);
    std::uniform_real_distribution<float> uni(-1.0F, 1.0F);
    std::uniform_int_distribution<int> expo(-140, 60), pick(0, 99);
    for (unsigned rep = 0; rep < 200000U; ++rep) {
        const float scale = std::ldexp(1.0F, expo(rng));
        for (auto& v : g) {
            const int p = pick(rng);
            v = p == 0 ? nan : p == 1 ? 0.0F : p == 2 ? (uni(rng) < 0.0F ? -inf : inf) * (pick(rng) < 5 ? 1.0F : 0.0F) : uni(rng) * scale;
            if (std::isnan(v) && p == 2) v = 0.0F;  // inf * 0
        }
        if (rep % 7U == 0U)  // quantized steps: many exact ties
            for (auto& v : g)
                if (std::isfinite(v)) v = scale * static_cast<float>(pick(rng) - 50) / 254.0F;
        group_case(g, "random group");
        if (failures != 0) break;
    }
    for (const unsigned heads : {32U, 64U})
        for (const unsigned rows : {1U, 5U, 8U, 13U, 24U}) {
            layout_case(rows, heads, 8U);      // per-window calls (exact attention)
            layout_case(rows, heads, rows);    // one run (flash)
        }
    if (failures == 0) std::printf("ds41 attention A8 epilogue: ok\n");
    return failures == 0 ? 0 : 1;
}
