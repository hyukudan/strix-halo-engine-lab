// The weight step search of the streamed W4A4 image (grouped_iu4a4_csr stream_steps_kernel) against rot::weight_step,
// bit for bit, under amax, mse_clip (v2) and mse_s16 (v3):
//  1. every candidate's error: rot::candidate_error (one reciprocal per candidate, filtered codes, one thread's serial
//     sum on the device) == weight_step's own loop (a4_code_f per value, ascending sum) == the replaced lane form (a
//     16-hop chain, lane l adding its 8 terms), on random, rotated, adversarial (values on and next to the half steps
//     of a candidate, so the filter falls back), zero, tiny, subnormal, huge, Inf and NaN blocks;
//  2. rot::pick_step over those errors == rot::weight_step (the first least error, NaN rule);
//  3. the kernel's thread plan (q = thread + 256 k over 16 blocks x candidates) covers every pair once;
//  4. negative controls that must fail: a pairwise sum, a fused d * d + err, the last-least tie rule, a code without
//     the filter's fallback (plain reciprocal) -- each gives other bits on these inputs.
#include "core/iu4a4_rot.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace rot = strix::core::iu4a4_rot;
namespace im = strix::core::integer_math;

int failures = 0;
void check(bool ok, const char* why) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", why);
    ++failures;
}
std::uint32_t bits(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4U);
    return u;
}
using Block = std::vector<float>;
float block_amax(const float* v) {  // weight_step's maximum (ascending, a NaN never wins)
    float amax = 0.0f;
    for (unsigned i = 0; i < rot::kBlock; ++i) amax = std::fabs(v[i]) > amax ? std::fabs(v[i]) : amax;
    return amax;
}
// weight_step's inner loop, as written there
float reference_error(const float* v, float s, rot::WeightRule rule) {
    float err = 0.0f;
    for (unsigned i = 0; i < rot::kBlock; ++i) {
        const float d = v[i] - s * static_cast<float>(rot::weight_code(v[i], s, rule));
        err += d * d;
    }
    return err;
}
// the replaced device form: lane l holds inputs 8 l .. 8 l + 7, the running sum handed lane to lane
float lane_chain_error(const float* v, float s, rot::WeightRule rule) {
    float acc = 0.0f;
    for (unsigned l = 0; l < 16U; ++l) {
        float t = acc;
        for (unsigned j = 0; j < 8U; ++j) {
            const float d = v[8U * l + j] - s * static_cast<float>(rot::weight_code(v[8U * l + j], s, rule));
            t += d * d;
        }
        acc = t;
    }
    return acc;
}
// negative controls
float pairwise_error(const float* v, float s, rot::WeightRule rule) {
    float t[rot::kBlock];
    for (unsigned i = 0; i < rot::kBlock; ++i) {
        const float d = v[i] - s * static_cast<float>(rot::weight_code(v[i], s, rule));
        t[i] = d * d;
    }
    for (unsigned w = rot::kBlock / 2U; w; w /= 2U)
        for (unsigned i = 0; i < w; ++i) t[i] = t[i] + t[i + w];
    return t[0];
}
float fused_error(const float* v, float s, rot::WeightRule rule) {
    float err = 0.0f;
    for (unsigned i = 0; i < rot::kBlock; ++i) {
        const float d = v[i] - s * static_cast<float>(rot::weight_code(v[i], s, rule));
        err = std::fma(d, d, err);
    }
    return err;
}
float unfiltered_error(const float* v, float s, rot::WeightRule rule) {  // rint(v * (1 / s)) with no fallback
    const float r = 1.0f / s, lo = static_cast<float>(rot::weight_code_min(rule));
    float err = 0.0f;
    for (unsigned i = 0; i < rot::kBlock; ++i) {
        const float q = std::rint(v[i] * r);
        const float code = q != q ? 0.0f : std::fmin(std::fmax(q, lo), 7.0f);
        const float d = v[i] - s * code;
        err += d * d;
    }
    return err;
}
float last_least_step(float amax, const float* err, rot::WeightRule rule) {
    float step = im::a4_step_f(amax), best = 0.0f;
    for (unsigned c = 0; c < rot::weight_candidates(rule); ++c)
        if (c == 0U || err[c] <= best) {
            best = err[c];
            step = rot::weight_candidate(amax, c, rule);
        }
    return step;
}

std::vector<Block> make_blocks() {
    std::vector<Block> out;
    std::mt19937 rng(0x5eed41U);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    const float scales[] = {1e-3f, 0.02f, 1.0f, 37.5f, 1e-30f, 1e30f};
    for (float sc : scales)
        for (unsigned k = 0; k < 400U; ++k) {
            Block b(rot::kBlock);
            for (auto& x : b) x = gauss(rng) * sc;
            if (k % 3U == 0U) {  // a rotated block, as the kernel sees it (heavy-tailed source, fwht128)
                for (auto& x : b) x = uni(rng) * uni(rng) * uni(rng) * sc;
                float a[rot::kBlock];
                std::memcpy(a, b.data(), sizeof(a));
                strix::core::a4_tiles::fwht128(a);
                std::memcpy(b.data(), a, sizeof(a));
            }
            if (k % 5U == 0U) b[k % rot::kBlock] *= 9.0f;  // an outlier: the clip candidates matter
            out.push_back(b);
        }
    // adversarial: values exactly on, and one ulp around, the half steps of candidate c (the filter's fallback)
    for (const auto rule : {rot::WeightRule::mse_clip, rot::WeightRule::mse_s16})
        for (unsigned c = 0; c < rot::weight_candidates(rule); c += 2U)
            for (unsigned k = 0; k < 6U; ++k) {
                Block b(rot::kBlock);
                for (auto& x : b) x = gauss(rng);
                b[0] = 3.0f + gauss(rng) * 0.01f;
                const float amax = block_amax(b.data());
                const float s = rot::weight_candidate(amax, c, rule);
                for (unsigned i = 1; i < rot::kBlock; i += 3U) {
                    const float h = s * (static_cast<float>(static_cast<int>(i % 13U) - 6) + 0.5f);
                    b[i] = k % 3U == 0U ? h : (k % 3U == 1U ? std::nextafter(h, 1e30f) : std::nextafter(h, -1e30f));
                    if (std::fabs(b[i]) > amax) b[i] = 0.5f * s;
                }
                out.push_back(b);
            }
    Block zero(rot::kBlock, 0.0f), negzero(rot::kBlock, -0.0f), one(rot::kBlock, 0.0f), subn(rot::kBlock), nan_b(rot::kBlock),
        inf_b(rot::kBlock), huge(rot::kBlock), flat(rot::kBlock, -2.5f);
    one[17] = -1.0f;
    for (unsigned i = 0; i < rot::kBlock; ++i) {
        subn[i] = static_cast<float>(static_cast<int>(i % 7U) - 3) * 1e-40f;
        nan_b[i] = gauss(rng);
        inf_b[i] = gauss(rng);
        huge[i] = gauss(rng) * 3e38f;
    }
    nan_b[40] = std::nanf("");
    inf_b[3] = INFINITY;
    for (auto* b : {&zero, &negzero, &one, &subn, &nan_b, &inf_b, &huge, &flat}) out.push_back(*b);
    return out;
}

}  // namespace

int main() {
    const auto blocks = make_blocks();
    const rot::WeightRule rules[] = {rot::WeightRule::amax, rot::WeightRule::mse_clip, rot::WeightRule::mse_s16};
    unsigned fallbacks = 0, steps_checked = 0, errors_checked = 0;
    bool pairwise_differs = false, fused_differs = false, unfiltered_differs = false, last_least_differs = false;
    for (const auto rule : rules) {
        const unsigned cands = rule == rot::WeightRule::amax ? 0U : rot::weight_candidates(rule);
        for (const auto& b : blocks) {
            const float* v = b.data();
            const float amax = block_amax(v);
            float err[3U * im::kA4ClipSteps] = {};
            for (unsigned c = 0; c < cands; ++c) {
                const float s = rot::weight_candidate(amax, c, rule);
                err[c] = rot::candidate_error(v, s, rule);
                const float ref = reference_error(v, s, rule);
                check(bits(err[c]) == bits(ref) || (err[c] != err[c] && ref != ref), "1: candidate_error == weight_step's sum");
                check(bits(lane_chain_error(v, s, rule)) == bits(ref) || ref != ref, "1: the replaced lane chain == weight_step's sum");
                ++errors_checked;
                // coverage of the fallback: a value next to a half step (or an unsafe step)
                bool fb = !im::a4_reciprocal_safe(s);
                const float r = 1.0f / (fb ? 1.0f : s);
                for (unsigned i = 0; i < rot::kBlock && !fb; ++i) {
                    const float y = v[i] * r, f = y - std::rint(y);
                    fb = !(f < im::kA4NearHalf && f > -im::kA4NearHalf);
                }
                fallbacks += fb ? 1U : 0U;
                if (ref == ref) {
                    pairwise_differs = pairwise_differs || bits(pairwise_error(v, s, rule)) != bits(ref);
                    fused_differs = fused_differs || bits(fused_error(v, s, rule)) != bits(ref);
                    if (im::a4_reciprocal_safe(s)) unfiltered_differs = unfiltered_differs || bits(unfiltered_error(v, s, rule)) != bits(ref);
                }
            }
            float host[rot::kBlock];
            std::memcpy(host, v, sizeof(host));
            const float want = rot::weight_step(host, rule);
            const float got = rot::pick_step(amax, err, rule);
            check(bits(got) == bits(want), "2: pick_step(candidate_error) == weight_step");
            ++steps_checked;
            if (cands != 0U) last_least_differs = last_least_differs || bits(last_least_step(amax, err, rule)) != bits(want);
        }
    }
    // 3. the kernel's plan: q = thread + 256 k < 16 x candidates, block q / candidates, candidate q % candidates
    for (const auto rule : {rot::WeightRule::mse_clip, rot::WeightRule::mse_s16}) {
        const unsigned cands = rot::weight_candidates(rule);
        std::vector<unsigned> seen(16U * cands, 0U);
        for (unsigned t = 0; t < 256U; ++t)
            for (unsigned q = t; q < 16U * cands; q += 256U) {
                const unsigned blk = q / cands, c = q - blk * cands;
                check(blk < 16U && c < cands, "3: pair in range");
                ++seen[blk * cands + c];
            }
        bool once = true;
        for (unsigned x : seen) once = once && x == 1U;
        check(once, "3: every (block, candidate) pair has exactly one thread");
        check(16U * cands <= 16U * rot::weight_candidates(rot::WeightRule::mse_s16), "3: the error table holds the rule's pairs");
    }
    // 4. negative controls must fail
    check(pairwise_differs, "4: a pairwise error sum gives other bits (control)");
    check(fused_differs, "4: a fused d * d + err gives other bits (control)");
    check(unfiltered_differs, "4: codes without the filter's fallback give other bits (control)");
    check(last_least_differs, "4: the last-least tie rule picks another step (control)");
    check(fallbacks > 0U, "1: the adversarial blocks reach the fallback sum");
    std::printf("iu4a4 rot step search: %u blocks, %u steps, %u candidate errors (%u through the fallback), controls %d%d%d%d\n",
                static_cast<unsigned>(blocks.size()), steps_checked, errors_checked, fallbacks, pairwise_differs ? 1 : 0,
                fused_differs ? 1 : 0, unfiltered_differs ? 1 : 0, last_least_differs ? 1 : 0);
    if (failures != 0) {
        std::fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
