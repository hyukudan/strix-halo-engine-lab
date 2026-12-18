// The load-time step search of moe_core/exl3_rot_source.hpp exl3_rot_kernel<Build = true> (mse_clip) on the host:
//  1. bits: per rotated block, the replaced form (each candidate's error a 16-hop lane chain, lane l adding its 8 terms
//     of a4_code_f codes; strict least, first wins) == rot::weight_step == the new form (rot::candidate_error of
//     candidate c by lane c % 16 in round c / 16, the errors at the head of the block's dead LDS row in candidate order,
//     rot::pick_step), on random, rotated, outlier, adversarial (values on and one ulp around candidate half steps, so the
//     filtered division falls back), zero, subnormal, huge, Inf and NaN blocks; amax rule: a4_step_f(amax) in all forms;
//  2. the kernel's plan: the 21 candidates have one (lane, round) each inside 16 lanes x 2 rounds; the errors fit the
//     row; pass 2's rows nl = half + 16 i are owned by one half-wave each (the in-place row is read and written only by
//     its owner, so the barriers between its read, its write, the candidate sums and the error write order everything);
//     the swizzled reads of a row cover its 128 inputs once;
//     every candidate's error: rot::candidate_error == the replaced chain's sum, bit for bit (NaN for NaN);
//  3. negative controls that must fail: a pairwise error sum and a fused d * d + err (other error bits), the last-least
//     tie rule (another step), and a lane plan of candidates sub + 8 r (overlapping writes) - each is caught here.
#include "core/iu4a4_rot.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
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
constexpr unsigned kCand = rot::weight_candidates(rot::WeightRule::mse_clip);
static_assert(kCand == im::kA4ClipSteps && kCand <= 32U && kCand <= rot::kBlock, "the kernel's plan assumes 21 <= 32 candidates");

float block_amax(const float* v) {  // the lane maximum + xor shuffles: order-free, a NaN never wins
    float amax = 0.0f;
    for (unsigned i = 0; i < rot::kBlock; ++i) amax = std::fabs(v[i]) > amax ? std::fabs(v[i]) : amax;
    return amax;
}
// The replaced exl3_rot_kernel form, as written there (lane `sub` holds v[8 sub .. 8 sub + 7]).
float old_lane_step(const float* v, float amax, rot::WeightRule rule) {
    float step = im::a4_step_f(amax);
    if (rule != rot::WeightRule::mse_clip) return step;
    float best = 0.0f;
    for (unsigned c = 0; c < im::kA4ClipSteps; ++c) {
        const float s = im::a4_step_f(amax * im::a4_clip_ratio(c));
        float acc = 0.0f;
        for (unsigned l = 0; l < 16U; ++l) {  // lane l extends the running sum by its 8 terms
            float t = acc;
            for (unsigned j = 0; j < 8U; ++j) {
                const float x = v[8U * l + j];
                const float d = x - s * static_cast<float>(im::a4_code_f(x, s));
                const float dd = d * d;
                t += dd;
            }
            acc = t;
        }
        if (c == 0U || acc < best) {
            best = acc;
            step = s;
        }
    }
    return step;
}
// The new form: lane plan (lane, round) -> candidate, errors written to the head of the row, pick_step on it.
struct Plan {
    unsigned stride;  // candidate = lane + stride * round (16 in the kernel)
};
float new_lds_step(const float* v, float amax, rot::WeightRule rule, Plan plan, int* written_twice) {
    float step = im::a4_step_f(amax);
    if (rule != rot::WeightRule::mse_clip) return step;
    float row[rot::kBlock];
    std::memcpy(row, v, sizeof(row));  // the in-place staged row
    float err[16][2] = {};
    for (unsigned sub = 0; sub < 16U; ++sub)
        for (unsigned r = 0; r < 2U; ++r) {
            const unsigned c = sub + plan.stride * r;
            if (c < kCand) err[sub][r] = rot::candidate_error(row, rot::weight_candidate(amax, c, rule), rule);
        }
    // barrier: the row is dead; its head takes the errors
    unsigned seen[rot::kBlock] = {};
    for (unsigned sub = 0; sub < 16U; ++sub)
        for (unsigned r = 0; r < 2U; ++r) {
            const unsigned c = sub + plan.stride * r;
            if (c < kCand) {
                row[c] = err[sub][r];
                ++seen[c];
            }
        }
    for (unsigned c = 0; c < kCand; ++c)
        if (seen[c] != 1U && written_twice) ++*written_twice;
    return rot::pick_step(amax, row, rule);
}
// One candidate's error in the replaced lane chain (lane l adds its 8 terms in order), and two controls.
float old_lane_error(const float* v, float s) {
    float acc = 0.0f;
    for (unsigned l = 0; l < 16U; ++l) {
        float t = acc;
        for (unsigned j = 0; j < 8U; ++j) {
            const float x = v[8U * l + j];
            const float d = x - s * static_cast<float>(im::a4_code_f(x, s));
            const float dd = d * d;
            t += dd;
        }
        acc = t;
    }
    return acc;
}
float pairwise_error(const float* v, float s) {
    float t[rot::kBlock];
    for (unsigned i = 0; i < rot::kBlock; ++i) {
        const float d = v[i] - s * static_cast<float>(im::a4_code_f(v[i], s));
        t[i] = d * d;
    }
    for (unsigned w = rot::kBlock / 2U; w; w /= 2U)
        for (unsigned i = 0; i < w; ++i) t[i] = t[i] + t[i + w];
    return t[0];
}
float fused_error(const float* v, float s) {
    float e = 0.0f;
    for (unsigned i = 0; i < rot::kBlock; ++i) {
        const float d = v[i] - s * static_cast<float>(im::a4_code_f(v[i], s));
        e = std::fma(d, d, e);
    }
    return e;
}
float last_least_step(const float* v, float amax) {
    float step = im::a4_step_f(amax), best = 0.0f;
    for (unsigned c = 0; c < kCand; ++c) {
        const float s = rot::weight_candidate(amax, c, rot::WeightRule::mse_clip);
        const float e = rot::candidate_error(v, s, rot::WeightRule::mse_clip);
        if (c == 0U || e <= best) best = e, step = s;
    }
    return step;
}

std::vector<std::vector<float>> make_blocks() {
    std::vector<std::vector<float>> out;
    std::mt19937 rng(0xe13105U);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    for (float sc : {1e-3f, 0.02f, 1.0f, 37.5f, 1e-30f, 1e30f})
        for (unsigned k = 0; k < 300U; ++k) {
            std::vector<float> b(rot::kBlock);
            for (auto& x : b) x = gauss(rng) * sc;
            if (k % 3U == 0U) {  // a rotated heavy-tailed block, as pass 2 produces
                float a[rot::kBlock];
                for (auto& x : a) x = uni(rng) * uni(rng) * uni(rng) * sc;
                strix::core::a4_tiles::fwht128(a);
                std::memcpy(b.data(), a, sizeof(a));
            }
            if (k % 5U == 0U) b[k % rot::kBlock] *= 9.0f;  // an outlier: the clip candidates matter
            if (k % 7U == 0U) {                            // two candidates of equal error are likely: a flat block
                for (auto& x : b) x = (x < 0.0f ? -1.0f : 1.0f) * sc;
            }
            out.push_back(b);
        }
    for (unsigned c = 0; c < kCand; ++c)  // values on and one ulp around the half steps of candidate c
        for (unsigned k = 0; k < 6U; ++k) {
            std::vector<float> b(rot::kBlock);
            for (auto& x : b) x = gauss(rng);
            b[0] = 3.0f + gauss(rng) * 0.01f;
            const float amax = block_amax(b.data());
            const float s = rot::weight_candidate(amax, c, rot::WeightRule::mse_clip);
            for (unsigned i = 1; i < rot::kBlock; i += 3U) {
                const float h = s * (static_cast<float>(static_cast<int>(i % 13U) - 6) + 0.5f);
                b[i] = k % 3U == 0U ? h : (k % 3U == 1U ? std::nextafter(h, 1e30f) : std::nextafter(h, -1e30f));
                if (std::fabs(b[i]) > amax) b[i] = 0.5f * s;
            }
            out.push_back(b);
        }
    std::vector<float> zero(rot::kBlock, 0.0f), negzero(rot::kBlock, -0.0f), subn(rot::kBlock), nan_b(rot::kBlock),
        inf_b(rot::kBlock), huge(rot::kBlock), flat(rot::kBlock, -2.5f);
    for (unsigned i = 0; i < rot::kBlock; ++i) {
        subn[i] = static_cast<float>(static_cast<int>(i % 7U) - 3) * 1e-40f;
        nan_b[i] = gauss(rng);
        inf_b[i] = gauss(rng);
        huge[i] = gauss(rng) * 3e38f;
    }
    nan_b[40] = std::nanf("");
    inf_b[3] = INFINITY;
    for (auto* b : {&zero, &negzero, &subn, &nan_b, &inf_b, &huge, &flat}) out.push_back(*b);
    return out;
}

}  // namespace

int main() {
    const auto blocks = make_blocks();
    unsigned steps = 0, errors = 0;
    bool same_err = true;
    bool pairwise_differs = false, fused_differs = false, last_differs = false, overlap_caught = false;
    for (const auto rule : {rot::WeightRule::amax, rot::WeightRule::mse_clip}) {
        bool same_old = true, same_ref = true;
        for (const auto& b : blocks) {
            const float* v = b.data();
            const float amax = block_amax(v);
            float host[rot::kBlock];
            std::memcpy(host, v, sizeof(host));
            const float ref = rot::weight_step(host, rule);
            const float olds = old_lane_step(v, amax, rule);
            int twice = 0;
            const float news = new_lds_step(v, amax, rule, Plan{16U}, &twice);
            same_old = same_old && bits(olds) == bits(ref);
            same_ref = same_ref && bits(news) == bits(ref) && twice == 0;
            ++steps;
            if (rule == rot::WeightRule::mse_clip) {
                for (unsigned c = 0; c < kCand; ++c) {  // every candidate's error, bit for bit
                    const float sc = rot::weight_candidate(amax, c, rule);
                    const float want = old_lane_error(v, sc), got = rot::candidate_error(v, sc, rule);
                    same_err = same_err && (bits(got) == bits(want) || (got != got && want != want));
                    ++errors;
                    if (want == want) {
                        pairwise_differs = pairwise_differs || bits(pairwise_error(v, sc)) != bits(want);
                        fused_differs = fused_differs || bits(fused_error(v, sc)) != bits(want);
                    }
                }
                last_differs = last_differs || bits(last_least_step(v, amax)) != bits(ref);
                int t8 = 0;
                const float s8 = new_lds_step(v, amax, rule, Plan{8U}, &t8);
                overlap_caught = overlap_caught || t8 != 0 || bits(s8) != bits(ref);
            }
        }
        check(same_old, "1: the replaced lane chain == rot::weight_step");
        check(same_ref, "1: candidate_error by (lane, round) + pick_step on the dead row == rot::weight_step");
    }
    {  // 2. the plan
        unsigned seen[32] = {};
        for (unsigned sub = 0; sub < 16U; ++sub)
            for (unsigned r = 0; r < 2U; ++r)
                if (sub + 16U * r < kCand) ++seen[sub + 16U * r];
        bool once = true;
        for (unsigned c = 0; c < kCand; ++c) once = once && seen[c] == 1U;
        check(once, "2: every candidate has exactly one (lane, round)");
        unsigned owner[128] = {};
        for (unsigned half = 0; half < 16U; ++half)
            for (unsigned i = 0; i < 8U; ++i) ++owner[half + 16U * i];
        bool own = true;
        for (unsigned nl = 0; nl < 128U; ++nl) own = own && owner[nl] == 1U;
        check(own, "2: pass 2 rows have one owning half-wave each");
        bool cover = true;
        for (unsigned nl = 0; nl < 128U; ++nl) {
            unsigned hit[128] = {};
            for (unsigned sub = 0; sub < 16U; ++sub)
                for (unsigned j = 0; j < 8U; ++j) ++hit[(sub * 8U + j) ^ (nl & 31U)];
            for (unsigned k = 0; k < 128U; ++k) cover = cover && hit[k] == 1U;
        }
        check(cover, "2: the swizzled reads of a row cover its inputs once (the in-place row overwrites only them)");
    }
    check(same_err, "1: rot::candidate_error == the replaced lane chain's error, every candidate");
    check(pairwise_differs, "3: a pairwise error sum gives other bits (control)");
    check(fused_differs, "3: a fused d * d + err gives other bits (control)");
    check(last_differs, "3: the last-least tie rule picks other steps (control)");
    check(overlap_caught, "3: an overlapping lane plan (sub + 8 r) is caught (control)");
    std::printf("exl3 rot step search: %u blocks, %u steps, %u candidate errors; controls %d%d%d%d\n",
                static_cast<unsigned>(blocks.size()), steps, errors,
                pairwise_differs ? 1 : 0, fused_differs ? 1 : 0, last_differs ? 1 : 0, overlap_caught ? 1 : 0);
    if (failures != 0) {
        std::fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
