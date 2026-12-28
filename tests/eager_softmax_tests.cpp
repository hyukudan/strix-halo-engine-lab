// Host rule and wave-local equivalence tests of the shared eager selected softmax (src/attn_core/eager_softmax.hpp):
// lane striding, exact halving-tree pairing across wave32 (gfx1151) / wave64 (gfx950) / LDS fallback, bounded expf
// caching, Publish writeback, failure checks and rounded probabilities.
#include "attn_core/eager_softmax_rule.hpp"
#include "strix/hip/arch.hpp"
#include "strix/hip_arch_caps.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace es = strix::attn_core::eager_softmax;
namespace arch = strix::hip::arch;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

std::uint32_t bits(float x) {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof u);
    return u;
}

float bf16_round(float x) {  // round to nearest even BF16, quiet NaN
    std::uint32_t u = bits(x);
    if ((u & 0x7fffffffU) > 0x7f800000U)
        u = (u | 0x00400000U) & 0xffff0000U;
    else
        u = (u + 0x7fffU + ((u >> 16U) & 1U)) & 0xffff0000U;
    float y = 0.0F;
    std::memcpy(&y, &u, sizeof y);
    return y;
}

float exp_f(float x) { return std::exp(x); }
float identity(float x) { return x; }

// Wave-local reduction model mirroring src/attn_core/eager_softmax.hpp::detail::block_halving_reduce.
constexpr bool uses_wave_local_tree(unsigned threads, unsigned wave_width) {
    return wave_width > 0U && (wave_width & (wave_width - 1U)) == 0U &&
           (threads <= wave_width || (threads % wave_width == 0U && threads / wave_width <= 32U));
}

template <unsigned Threads, unsigned WaveWidth, class Combine>
float wave_local_halving_reduce(const std::vector<float>& values, Combine combine, std::uint32_t& barriers) {
    if constexpr (!uses_wave_local_tree(Threads, WaveWidth)) {
        std::vector<float> scratch = values;
        ++barriers;
        for (std::uint32_t stride = Threads / 2U; stride > 0U; stride >>= 1U) {
            for (std::uint32_t lane = 0U; lane < stride; ++lane) {
                scratch[lane] = combine(scratch[lane], scratch[lane + stride]);
            }
            ++barriers;
        }
        return scratch[0];
    } else if constexpr (Threads <= WaveWidth) {
        std::vector<float> acc = values;
        for (std::uint32_t stride = Threads / 2U; stride > 0U; stride >>= 1U) {
            std::vector<float> peer(Threads);
            for (std::uint32_t lane = 0U; lane < Threads; ++lane) {
                peer[lane] = lane + stride < Threads ? acc[lane + stride] : acc[lane];
            }
            for (std::uint32_t lane = 0U; lane < stride; ++lane) {
                acc[lane] = combine(acc[lane], peer[lane]);
            }
        }
        return acc[0];
    } else {
        // Waves 1..Waves-1 stage to scratch[WaveWidth..Threads-1]; scratch[0] is disjoint.
        std::vector<float> scratch(Threads, std::numeric_limits<float>::quiet_NaN());
        for (std::uint32_t lane = WaveWidth; lane < Threads; ++lane) {
            scratch[lane] = values[lane];
        }
        ++barriers;
        constexpr std::uint32_t kHalfWaves = (Threads / WaveWidth) / 2U;
        std::vector<float> acc(WaveWidth);
        for (std::uint32_t lane = 0U; lane < WaveWidth; ++lane) {
            float tree[kHalfWaves];
            tree[0] = combine(values[lane], scratch[lane + kHalfWaves * WaveWidth]);
            for (std::uint32_t w = 1U; w < kHalfWaves; ++w) {
                tree[w] = combine(scratch[lane + w * WaveWidth], scratch[lane + (w + kHalfWaves) * WaveWidth]);
            }
            for (std::uint32_t s = kHalfWaves / 2U; s > 0U; s >>= 1U) {
                for (std::uint32_t w = 0U; w < s; ++w) {
                    tree[w] = combine(tree[w], tree[w + s]);
                }
            }
            acc[lane] = tree[0];
        }
        for (std::uint32_t stride = WaveWidth / 2U; stride > 0U; stride >>= 1U) {
            std::vector<float> peer(WaveWidth);
            for (std::uint32_t lane = 0U; lane < WaveWidth; ++lane) {
                peer[lane] = lane + stride < WaveWidth ? acc[lane + stride] : acc[lane];
            }
            for (std::uint32_t lane = 0U; lane < stride; ++lane) {
                acc[lane] = combine(acc[lane], peer[lane]);
            }
        }
        scratch[0] = acc[0];
        ++barriers;
        return scratch[0];
    }
}

// Deliberately different tree order (wave-first, then across waves) used as sensitivity control.
template <unsigned Threads, unsigned WaveWidth, class Combine>
float naive_wave_first_reduce(const std::vector<float>& values, Combine combine) {
    constexpr std::uint32_t kWaves = Threads / WaveWidth;
    std::vector<float> wave_sums(kWaves);
    for (std::uint32_t w = 0U; w < kWaves; ++w) {
        std::vector<float> lane_vals(values.begin() + w * WaveWidth, values.begin() + (w + 1U) * WaveWidth);
        wave_sums[w] = es::halving_tree(lane_vals, combine);
    }
    return es::halving_tree(wave_sums, combine);
}

struct EmulatedRun {
    bool failed = false;
    std::uint32_t fail_calls = 0U;
    std::uint32_t barriers = 0U;
    std::uint64_t exp_calls = 0ULL;
    float maximum = 0.0F;
    float denominator = 0.0F;
    std::vector<float> scores;
    std::vector<float> published;
};

template <unsigned Threads, unsigned WaveWidth, bool Publish, std::uint32_t MaxCachedExp = 16U, class Exp, class Round>
EmulatedRun run_wave_cached_softmax(const std::vector<float>& initial_scores, std::uint32_t head,
                                    std::uint32_t selected_count, std::uint32_t maximum_selected, bool allow_count,
                                    bool checks, bool with_published, Exp exp_fn, Round round_fn) {
    EmulatedRun out;
    out.scores = initial_scores;
    if (with_published) out.published.assign(selected_count, -999.0F);
    if (!allow_count) return out;

    const auto row_base = static_cast<std::uint64_t>(head) * maximum_selected;
    std::vector<float> lane_max(Threads, -INFINITY);
    for (std::uint32_t lane = 0U; lane < Threads; ++lane) {
        for (std::uint32_t index = lane; index < selected_count; index += Threads) {
            lane_max[lane] = std::fmax(lane_max[lane], out.scores[row_base + index]);
        }
    }
    out.maximum = wave_local_halving_reduce<Threads, WaveWidth>(
        lane_max, [](float a, float b) { return std::fmax(a, b); }, out.barriers);
    if (checks && !std::isfinite(out.maximum)) {
        out.failed = true;
        ++out.fail_calls;
        return out;
    }
    if constexpr (!uses_wave_local_tree(Threads, WaveWidth)) {
        ++out.barriers;
    }

    constexpr bool kCanCache =
        MaxCachedExp > 0U && static_cast<std::uint64_t>(MaxCachedExp) * Threads <= 0xffffffffULL;
    constexpr std::uint32_t kCacheLimit =
        kCanCache ? static_cast<std::uint32_t>(static_cast<std::uint64_t>(MaxCachedExp) * Threads) : 0U;
    const bool use_cache = kCanCache && selected_count <= kCacheLimit;

    std::vector<float> cached_exp(static_cast<std::size_t>(Threads) * (kCanCache ? MaxCachedExp : 1U), 0.0F);
    std::vector<float> lane_sum(Threads, 0.0F);
    for (std::uint32_t lane = 0U; lane < Threads; ++lane) {
        float local_sum = 0.0F;
        if (use_cache) {
            for (std::uint32_t step = 0U; step < MaxCachedExp; ++step) {
                const std::uint32_t index = lane + step * Threads;
                if (index >= selected_count) break;
                const float e = exp_fn(out.scores[row_base + index] - out.maximum);
                ++out.exp_calls;
                cached_exp[static_cast<std::size_t>(lane) * MaxCachedExp + step] = e;
                local_sum += e;
            }
        } else {
            for (std::uint32_t index = lane; index < selected_count; index += Threads) {
                local_sum += exp_fn(out.scores[row_base + index] - out.maximum);
                ++out.exp_calls;
            }
        }
        lane_sum[lane] = local_sum;
    }

    out.denominator = wave_local_halving_reduce<Threads, WaveWidth>(
        lane_sum, [](float a, float b) { return a + b; }, out.barriers);
    if (checks && (!std::isfinite(out.denominator) || out.denominator <= 0.0F)) {
        out.failed = true;
        ++out.fail_calls;
        return out;
    }

    for (std::uint32_t lane = 0U; lane < Threads; ++lane) {
        if (use_cache) {
            for (std::uint32_t step = 0U; step < MaxCachedExp; ++step) {
                const std::uint32_t index = lane + step * Threads;
                if (index >= selected_count) break;
                const float probability =
                    round_fn(cached_exp[static_cast<std::size_t>(lane) * MaxCachedExp + step] / out.denominator);
                out.scores[row_base + index] = probability;
                if constexpr (Publish) {
                    if (with_published) out.published[index] = probability;
                }
            }
        } else {
            for (std::uint32_t index = lane; index < selected_count; index += Threads) {
                const float e = exp_fn(out.scores[row_base + index] - out.maximum);
                ++out.exp_calls;
                const float probability = round_fn(e / out.denominator);
                out.scores[row_base + index] = probability;
                if constexpr (Publish) {
                    if (with_published) out.published[index] = probability;
                }
            }
        }
    }
    return out;
}

template <unsigned Threads, unsigned WaveWidth, bool Publish>
void verify_equivalence_case(const std::vector<float>& row, bool checks, bool with_published, float (*round_fn)(float),
                             const char* label) {
    const auto count = static_cast<std::uint32_t>(row.size());
    const std::uint32_t head = 2U;
    const std::uint32_t stride = count + 7U;
    const float canary = -1234.5F;
    std::vector<float> buf(static_cast<std::size_t>(head + 1U) * stride, canary);
    for (std::uint32_t i = 0U; i < count; ++i) buf[static_cast<std::size_t>(head) * stride + i] = row[i];

    const auto ref = es::softmax_row_rule<Threads>(row.data(), count, checks, exp_f, round_fn);
    const auto got = run_wave_cached_softmax<Threads, WaveWidth, Publish>(buf, head, count, stride, true, checks,
                                                                          with_published, exp_f, round_fn);

    check(got.failed == ref.failed, label);
    check(got.fail_calls == (ref.failed ? 1U : 0U), "fail called once on failure and never on success");
    check(bits(got.maximum) == bits(ref.maximum), "maximum bit-equal to original rule");
    if (!ref.failed) {
        check(bits(got.denominator) == bits(ref.denominator), "denominator bit-equal to original rule");
        for (std::uint32_t i = 0U; i < count; ++i) {
            const float written = got.scores[static_cast<std::size_t>(head) * stride + i];
            check(bits(written) == bits(ref.probabilities[i]), "written probability bit-equal to original rule");
            if constexpr (Publish) {
                if (with_published) {
                    check(bits(got.published[i]) == bits(ref.probabilities[i]),
                          "published probability bit-equal to original rule");
                }
            } else if (with_published) {
                check(bits(got.published[i]) == bits(-999.0F), "Publish=false leaves published buffer untouched");
            }
        }
        // Exp call count: bounded cache computes exp once per element; unbounded recomputes on writeback.
        const std::uint64_t cache_limit = 16ULL * Threads;
        const std::uint64_t expected_exps = count <= cache_limit ? count : 2ULL * count;
        check(got.exp_calls == expected_exps, "expf call count matches bounded cache contract");
    } else {
        // Failed rows must leave scores and published completely untouched.
        for (std::size_t i = 0U; i < buf.size(); ++i) {
            check(bits(got.scores[i]) == bits(buf[i]), "failed row leaves scores unwritten");
        }
        if (with_published) {
            for (std::uint32_t i = 0U; i < count; ++i) {
                check(bits(got.published[i]) == bits(-999.0F), "failed row leaves published unwritten");
            }
        }
    }
    // Check canary positions outside [row_base, row_base + count) were never modified.
    for (std::size_t i = 0U; i < buf.size(); ++i) {
        const auto row_base = static_cast<std::size_t>(head) * stride;
        if (i < row_base || i >= row_base + count) {
            check(bits(got.scores[i]) == bits(canary), "no out-of-bounds writes outside selected head row");
        }
    }
}

std::vector<float> make_order_sensitive_scores(std::uint32_t count, std::uint32_t seed) {
    std::vector<float> s(count);
    std::uint32_t x = seed ^ 0x9e3779b9U;
    for (std::uint32_t i = 0U; i < count; ++i) {
        x ^= x << 13U;
        x ^= x >> 17U;
        x ^= x << 5U;
        // Mix large peaks (exp ~ 1) with small tails (exp ~ 2^-24..2^-12) so FP32 summation order affects ULPs.
        const unsigned bucket = x & 7U;
        if (bucket == 0U) s[i] = -static_cast<float>(x % 16U) * 0.0625F;
        else if (bucket <= 3U) s[i] = -14.0F - static_cast<float>(x % 64U) * 0.05F;
        else s[i] = -6.0F - static_cast<float>(x % 128U) * 0.03F;
    }
    return s;
}

}  // namespace

int main() {
    // Architecture wave-width capability contract (gfx1151 wave32 vs gfx950 wave64).
    static_assert(arch::kGfx1151.wave_size == 32U, "gfx1151 is wave32");
    static_assert(arch::kGfx950.wave_size == 64U, "gfx950 is wave64");
    static_assert(arch::kUnknown.wave_size == 0U, "unknown arch fails closed");
    static_assert(uses_wave_local_tree(256U, arch::kGfx1151.wave_size), "256 threads uses wave32 tree");
    static_assert(uses_wave_local_tree(256U, arch::kGfx950.wave_size), "256 threads uses wave64 tree");
    static_assert(!uses_wave_local_tree(256U, arch::kUnknown.wave_size), "unknown wave falls back to LDS");

    // Pairing: 4 lanes a, b, c, d -> (a + c) + (b + d), not ((a + b) + c) + d.
    {
        const float a = 1.0e8F, b = 1.0F, c = -1.0e8F, d = 1.0F;
        const float tree = es::halving_tree({a, b, c, d}, [](float x, float y) { return x + y; });
        check(bits(tree) == bits((a + c) + (b + d)), "halving tree pairs lane l with l + L/2");
        check(bits(tree) != bits(((a + b) + c) + d), "halving tree differs from the serial order on this input");
    }
    // Sensitivity control: prove naive wave-first reduction changes FP32 bits on order-sensitive softmax sums,
    // while our wave-local halving reduction matches the original halving tree bit-for-bit on wave32 and wave64.
    {
        std::uint32_t wave32_naive_diffs = 0U;
        std::uint32_t wave64_naive_diffs = 0U;
        for (std::uint32_t trial = 0U; trial < 32U; ++trial) {
            const auto scores = make_order_sensitive_scores(2051U, 100U + trial);
            const auto ref = es::softmax_row_rule<256U>(scores.data(), 2051U, true, exp_f, identity);
            std::vector<float> lane_sums(256U, 0.0F);
            for (std::uint32_t lane = 0U; lane < 256U; ++lane) {
                for (std::uint32_t i = lane; i < 2051U; i += 256U) {
                    lane_sums[lane] += exp_f(scores[i] - ref.maximum);
                }
            }
            std::uint32_t b32 = 0U, b64 = 0U;
            const float exact32 = wave_local_halving_reduce<256U, 32U>(
                lane_sums, [](float x, float y) { return x + y; }, b32);
            const float exact64 = wave_local_halving_reduce<256U, 64U>(
                lane_sums, [](float x, float y) { return x + y; }, b64);
            check(bits(exact32) == bits(ref.denominator), "wave32 halving tree bit-equal to original denominator");
            check(bits(exact64) == bits(ref.denominator), "wave64 halving tree bit-equal to original denominator");
            check(b32 == 2U && b64 == 2U, "wave-local multi-wave reduction uses 2 barriers per tree");
            const float naive32 = naive_wave_first_reduce<256U, 32U>(lane_sums, [](float x, float y) { return x + y; });
            const float naive64 = naive_wave_first_reduce<256U, 64U>(lane_sums, [](float x, float y) { return x + y; });
            if (bits(naive32) != bits(ref.denominator)) ++wave32_naive_diffs;
            if (bits(naive64) != bits(ref.denominator)) ++wave64_naive_diffs;
        }
        check(wave32_naive_diffs > 0U, "sensitivity control: naive wave32-first order alters FP32 bits");
        check(wave64_naive_diffs > 0U, "sensitivity control: naive wave64-first order alters FP32 bits");
    }
    // Barrier reduction check: 256-thread block drops from 19 barriers (LDS fallback) to 4 barriers (wave32/wave64),
    // and single-wave blocks (Threads <= WaveWidth) drop to 0 barriers.
    {
        const auto s = make_order_sensitive_scores(512U, 7U);
        const auto r_lds = run_wave_cached_softmax<256U, 0U, false>(s, 0U, 512U, 512U, true, true, false, exp_f, bf16_round);
        const auto r_w32 = run_wave_cached_softmax<256U, 32U, false>(s, 0U, 512U, 512U, true, true, false, exp_f, bf16_round);
        const auto r_w64 = run_wave_cached_softmax<256U, 64U, false>(s, 0U, 512U, 512U, true, true, false, exp_f, bf16_round);
        check(r_lds.barriers == 19U, "original full-LDS 256-lane tree uses 19 barriers");
        check(r_w32.barriers == 4U, "wave32 256-lane tree uses 4 barriers");
        check(r_w64.barriers == 4U, "wave64 256-lane tree uses 4 barriers");
        const auto r_single32 = run_wave_cached_softmax<32U, 32U, false>(s, 0U, 64U, 512U, true, true, false, exp_f, bf16_round);
        const auto r_single64 = run_wave_cached_softmax<64U, 64U, false>(s, 0U, 128U, 512U, true, true, false, exp_f, bf16_round);
        check(r_single32.barriers == 0U && r_single64.barriers == 0U, "single-wave blocks use 0 barriers");
    }
    // Lane striding: with 2 lanes and 4 scores lane 0 sums s0, s2 and lane 1 sums s1, s3 before the tree.
    {
        const float s[4] = {0.0F, -30.0F, -0.5F, -30.0F};
        const auto r = es::softmax_row_rule<2U>(s, 4U, true, exp_f, identity);
        const float l0 = 0.0F + std::exp(0.0F) + std::exp(-0.5F), l1 = 0.0F + std::exp(-30.0F) + std::exp(-30.0F);
        check(!r.failed && bits(r.denominator) == bits(l0 + l1), "lane partials are strided and ascending");
        check(bits(r.probabilities[2]) == bits(std::exp(-0.5F) / (l0 + l1)), "probability = exp(s - max) / sum");
        const std::vector<float> sv(s, s + 4);
        verify_equivalence_case<2U, 32U, true>(sv, true, true, identity, "2-lane wave32 Publish=true");
        verify_equivalence_case<2U, 64U, false>(sv, true, false, identity, "2-lane wave64 Publish=false");
    }
    // Maximum by fmax: a NaN score is skipped by the maximum, poisons the sum, and the check fires.
    {
        const float s[3] = {1.0F, std::numeric_limits<float>::quiet_NaN(), 2.0F};
        const auto r = es::softmax_row_rule<256U>(s, 3U, true, exp_f, identity);
        check(r.maximum == 2.0F, "fmax maximum ignores NaN");
        check(r.failed, "NaN denominator fails the row");
        check(!es::softmax_row_rule<256U>(s, 3U, false, exp_f, identity).failed, "checks off never fail");
        const std::vector<float> sv(s, s + 3);
        verify_equivalence_case<256U, 32U, true>(sv, true, true, identity, "NaN score fails wave32 Publish=true");
        verify_equivalence_case<256U, 64U, true>(sv, true, true, identity, "NaN score fails wave64 Publish=true");
        verify_equivalence_case<256U, 32U, false>(sv, false, false, identity, "NaN score checks=false wave32");
    }
    // Empty row, all -inf row, +inf row, and signed zeros.
    {
        const float s[2] = {-INFINITY, -INFINITY};
        check(es::softmax_row_rule<256U>(s, 0U, true, exp_f, identity).failed, "empty row fails");
        check(es::softmax_row_rule<256U>(s, 2U, true, exp_f, identity).failed, "all -inf row fails");
        verify_equivalence_case<256U, 32U, true>({}, true, true, bf16_round, "empty row wave32");
        verify_equivalence_case<256U, 64U, true>({-INFINITY, -INFINITY}, true, true, bf16_round, "all -inf wave64");
        verify_equivalence_case<256U, 32U, true>({1.0F, INFINITY, -1.0F}, true, true, bf16_round, "+inf wave32");
        verify_equivalence_case<256U, 64U, false>({-0.0F, +0.0F, -0.0F}, true, false, identity, "signed zeros wave64");
    }
    // Rejected launch (control.count == false): leaves scores and published untouched, does not fail.
    {
        const std::vector<float> s = {1.0F, 2.0F, 3.0F, 4.0F};
        const auto got = run_wave_cached_softmax<256U, 32U, true>(s, 0U, 4U, 4U, false, true, true, exp_f, bf16_round);
        check(!got.failed && got.fail_calls == 0U && got.exp_calls == 0ULL && got.barriers == 0U,
              "rejected count returns immediately");
        for (std::size_t i = 0U; i < s.size(); ++i) {
            check(bits(got.scores[i]) == bits(s[i]) && bits(got.published[i]) == bits(-999.0F),
                  "rejected count leaves buffers untouched");
        }
    }
    // Full matrix across Threads, wave32/wave64/fallback, Publish false/true, and counts spanning cache boundaries
    // (including kDraftAttentionSlots = 2051, exact cache limit 16 * 256 = 4096, and uncached fallback 4097 / 5000).
    for (const std::uint32_t count :
         {1U, 2U, 3U, 31U, 32U, 33U, 63U, 64U, 65U, 255U, 256U, 257U, 1000U, 2048U, 2051U, 4095U, 4096U, 4097U, 5000U}) {
        const auto scores = make_order_sensitive_scores(count, 0x1234U + count);
        verify_equivalence_case<256U, 32U, false>(scores, true, false, bf16_round, "256T wave32 Publish=false bf16");
        verify_equivalence_case<256U, 32U, true>(scores, true, true, bf16_round, "256T wave32 Publish=true bf16");
        verify_equivalence_case<256U, 32U, true>(scores, true, false, identity, "256T wave32 Publish=true null");
        verify_equivalence_case<256U, 64U, false>(scores, true, false, bf16_round, "256T wave64 Publish=false bf16");
        verify_equivalence_case<256U, 64U, true>(scores, true, true, bf16_round, "256T wave64 Publish=true bf16");
        verify_equivalence_case<256U, 0U, true>(scores, true, true, identity, "256T LDS fallback Publish=true");
    }
    // Additional block sizes: Threads < WaveWidth, Threads == WaveWidth, Threads > WaveWidth.
    for (const std::uint32_t count : {1U, 17U, 64U, 129U, 513U}) {
        const auto scores = make_order_sensitive_scores(count, 0x5678U + count);
        verify_equivalence_case<1U, 32U, true>(scores, true, true, identity, "1T wave32");
        verify_equivalence_case<16U, 32U, true>(scores, true, true, bf16_round, "16T wave32");
        verify_equivalence_case<32U, 32U, true>(scores, true, true, bf16_round, "32T wave32");
        verify_equivalence_case<32U, 64U, true>(scores, true, true, bf16_round, "32T wave64");
        verify_equivalence_case<64U, 32U, true>(scores, true, true, bf16_round, "64T wave32");
        verify_equivalence_case<64U, 64U, true>(scores, true, true, bf16_round, "64T wave64");
        verify_equivalence_case<128U, 32U, false>(scores, true, false, bf16_round, "128T wave32");
        verify_equivalence_case<128U, 64U, false>(scores, true, false, bf16_round, "128T wave64");
        verify_equivalence_case<512U, 32U, true>(scores, true, true, identity, "512T wave32");
        verify_equivalence_case<512U, 64U, true>(scores, true, true, identity, "512T wave64");
    }
    // Wider than the block: 1000 scores over 256 lanes; BF16 probabilities, top score has the largest one and the
    // unrounded probabilities sum to 1 within FP32 accumulation error.
    {
        std::vector<float> s(1000);
        for (std::size_t i = 0; i < s.size(); ++i) s[i] = std::sin(static_cast<float>(i) * 0.37F) * 4.0F;
        s[517] = 9.0F;
        const auto r = es::softmax_row_rule<256U>(s.data(), 1000U, true, exp_f, bf16_round);
        const auto u = es::softmax_row_rule<256U>(s.data(), 1000U, true, exp_f, identity);
        check(!r.failed && r.maximum == 9.0F, "maximum over strided lanes");
        bool rounded = true, top = true;
        double total = 0.0;
        for (std::size_t i = 0; i < s.size(); ++i) {
            rounded = rounded && (bits(r.probabilities[i]) & 0xffffU) == 0U && r.probabilities[i] == bf16_round(u.probabilities[i]);
            top = top && r.probabilities[i] <= r.probabilities[517];
            total += static_cast<double>(u.probabilities[i]);
        }
        check(rounded, "stored probability = round(unrounded probability)");
        check(top, "largest score has the largest probability");
        check(std::fabs(total - 1.0) < 1.0e-5, "probabilities sum to one");
    }
    if (failures != 0) return 1;
    std::printf("eager softmax rule and wave-local equivalence tests passed\n");
    return 0;
}
