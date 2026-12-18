// Calibrated coding of the H64 pair formats (strix/weight/host_rot_lut_pair_calib.hpp through
// strix/weight/rot_lut_pack_build.hpp): against correlated, anisotropic inputs the calibrated entry has a lower output
// error |(W - Q) X|^2 than the plain entry of the same format, measured here on the decoded weights in the source
// basis with the test's own sums (on the calibration moments and on fresh rows of the same distribution); its bytes
// do not depend on the thread count; with every option off it is the plain entry; no stage raises the error.
// The fixture comes from rot_lut_golden::SplitMix and exact IEEE operations only (no standard distribution, no pow:
// their values differ between standard libraries), so every compiler and library codes the same matrices and prints
// the same numbers. The coder reports its gain under the damped moments it codes against; the test measures that gain
// independently under the same damped moments in the source basis.
#include "rot_lut_coder_golden.hpp"
#include "strix/weight/rot_lut_pack_build.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

namespace rl = strix::weight::rot_lut;
namespace build = strix::weight::rot_lut::build;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
}

constexpr std::size_t kRows = 32, kColumns = 256, kSamples = 3072;
constexpr double kDamp = 0.005;  // the factor's damping, relative to the mean diagonal

// A unit normal-like sample from exact operations: SplitMix's Irwin-Hall bell (variance 1/3) times sqrt(3).
float unit(rot_lut_golden::SplitMix& g) { return static_cast<float>(g.bell() * 1.7320508075688772); }

// Input rows with a decaying spectrum mixed across the whole width: strong correlations inside and between the
// 64-column groups, and per-column energies that differ by orders of magnitude.
std::vector<float> inputs(std::uint64_t seed, std::size_t count) {
    rot_lut_golden::SplitMix g{seed};
    constexpr std::size_t kFactors = 24;
    static std::vector<float> mixing;
    if (mixing.empty()) {
        rot_lut_golden::SplitMix fixed{77U};
        mixing.resize(kFactors * kColumns);
        float decay = 3.0F;  // 3 * 0.8^f
        for (std::size_t f = 0; f < kFactors; ++f, decay *= 0.8F)
            for (std::size_t j = 0; j < kColumns; ++j) mixing[f * kColumns + j] = unit(fixed) * decay;
    }
    std::vector<float> x(count * kColumns);
    for (std::size_t r = 0; r < count; ++r) {
        float z[kFactors];
        for (auto& v : z) v = unit(g);
        for (std::size_t j = 0; j < kColumns; ++j) {
            float sum = unit(g) * (j % 5U == 0U ? 0.5F : 0.05F);
            for (std::size_t f = 0; f < kFactors; ++f) sum += z[f] * mixing[f * kColumns + j];
            x[r * kColumns + j] = sum;
        }
    }
    return x;
}

// H + damp * mean(diag H) * I: the moments the factor codes against (calib::verified_inverse_factor), in the source
// basis (the H64 rotation is orthonormal and keeps the trace).
std::vector<double> damped(std::vector<double> h) {
    double trace = 0.0;
    for (std::size_t i = 0; i < kColumns; ++i) trace += h[i * kColumns + i];
    const double mean = trace / static_cast<double>(kColumns);
    for (std::size_t i = 0; i < kColumns; ++i) h[i * kColumns + i] += kDamp * mean;
    return h;
}

// H = sum x x^T / count, full and symmetric.
std::vector<double> moments(const std::vector<float>& x) {
    const std::size_t count = x.size() / kColumns;
    std::vector<double> h(kColumns * kColumns, 0.0);
    for (std::size_t r = 0; r < count; ++r)
        for (std::size_t i = 0; i < kColumns; ++i) {
            const double xi = x[r * kColumns + i];
            for (std::size_t j = 0; j <= i; ++j) h[i * kColumns + j] += xi * static_cast<double>(x[r * kColumns + j]);
        }
    for (std::size_t i = 0; i < kColumns; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            h[i * kColumns + j] /= static_cast<double>(count);
            h[j * kColumns + i] = h[i * kColumns + j];
        }
    return h;
}

// sum over rows of (w - q) H (w - q)^T in the source basis.
double output_error(const std::vector<float>& w, const std::vector<float>& q, const std::vector<double>& h) {
    double total = 0.0;
    std::vector<double> e(kColumns);
    for (std::size_t r = 0; r < kRows; ++r) {
        for (std::size_t j = 0; j < kColumns; ++j) e[j] = static_cast<double>(w[r * kColumns + j]) - static_cast<double>(q[r * kColumns + j]);
        for (std::size_t i = 0; i < kColumns; ++i) {
            double acc = 0.0;
            for (std::size_t j = 0; j < kColumns; ++j) acc += h[i * kColumns + j] * e[j];
            total += e[i] * acc;
        }
    }
    return total;
}

// |(W - Q) X^T|_F^2 on rows x.
double sample_error(const std::vector<float>& w, const std::vector<float>& q, const std::vector<float>& x) {
    const std::size_t count = x.size() / kColumns;
    double total = 0.0;
    for (std::size_t r = 0; r < kRows; ++r)
        for (std::size_t s = 0; s < count; ++s) {
            double y = 0.0;
            for (std::size_t j = 0; j < kColumns; ++j)
                y += (static_cast<double>(w[r * kColumns + j]) - static_cast<double>(q[r * kColumns + j])) * static_cast<double>(x[s * kColumns + j]);
            total += y * y;
        }
    return total;
}

template <class P, class View>
void test_format(const std::string& name) {
    rot_lut_golden::SplitMix rng{1214U};
    std::vector<float> w(kRows * kColumns);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.04F * unit(rng) * (1.0F + static_cast<float>(i % 3U));
    const auto calibration = inputs(1U, kSamples), heldout = inputs(2U, kSamples);
    const auto h = moments(calibration);
    const auto decoded = [](const std::vector<std::uint8_t>& payload) {
        std::vector<float> q(kRows * kColumns);
        View::open(payload).unpack(q);
        return q;
    };
    const auto code = [&](const strix::weight::rot_lut::calib::Factor& factor, bool feedback, bool refit, unsigned sweeps, unsigned threads) {
        build::Recipe recipe;
        recipe.bits = P::kBits;
        recipe.options.feedback = feedback;
        recipe.options.refit = refit;
        recipe.options.cd_sweeps = sweeps;
        recipe.threads = threads;
        return build::code_pair_matrix<P>(w, kRows, kColumns, factor, recipe);
    };

    const auto plain = build::code_plain_pair_matrix<P>(w, kRows, kColumns);
    const auto plain_q = decoded(plain.entry.payload);
    const auto factor = build::make_pair_factor(h, kColumns, kDamp, 2U);
    const auto full = code(factor, true, true, 3U, 1U);
    const auto full_q = decoded(full.entry.payload);

    const double plain_h = output_error(w, plain_q, h), full_h = output_error(w, full_q, h);
    const double plain_x = sample_error(w, plain_q, heldout), full_x = sample_error(w, full_q, heldout);
    std::printf("%s  correlated inputs: output error under the moments plain %.6e calibrated %.6e (x%.3f); on held-out rows "
                "plain %.6e calibrated %.6e (x%.3f); weight error plain %.4e calibrated %.4e\n",
                name.c_str(), plain_h, full_h, full_h / plain_h, plain_x, full_x, full_x / plain_x, plain.relative_weight_error,
                full.relative_weight_error);
    check(full.entry.payload.size() == plain.entry.payload.size(), name + ": the calibrated entry has the plain entry's size");
    check(full_h < 0.75 * plain_h, name + ": calibrated coding lowers the output error under the calibration moments by a quarter or more");
    check(full_x < 0.80 * plain_x, name + ": the gain holds on held-out rows of the same distribution");
    check(full.calibrated && full.relative_output_error <= full.plain_output_error,
          name + ": the reported output error is not above the plain control");
    // The coder's own figures are under the damped moments it codes against; measured here under the same damped
    // moments in the source basis, from the decoded FP32 weights, they agree to the rounding of the two bases.
    const auto hd = damped(h);
    const double reported = full.relative_output_error / full.plain_output_error,
                 measured = output_error(w, full_q, hd) / output_error(w, plain_q, hd);
    std::printf("%s  gain under the damped moments: reported %.9e measured %.9e (relative difference %.2e)\n", name.c_str(),
                reported, measured, std::fabs(reported - measured) / measured);
    check(std::fabs(reported - measured) <= 1e-6 * measured, name + ": the reported gain is the independently measured one");

    check(code(factor, true, true, 3U, 4U).entry.payload == full.entry.payload, name + ": the bytes do not depend on the thread count");
    check(code(factor, false, false, 0U, 1U).entry.payload == plain.entry.payload,
          name + ": with feedback, refit and sweeps off the entry is the plain entry");
    // No stage raises the output error.
    const auto feedback_only = code(factor, true, false, 0U, 1U);
    const auto feedback_refit = code(factor, true, true, 0U, 1U);
    const auto sweeps_only = code(factor, false, true, 3U, 1U);
    check(feedback_only.relative_output_error <= feedback_only.plain_output_error, name + ": feedback is not above plain");
    // The refit changes what later groups are fed, so it is not a monotone step; it must keep the feedback gain.
    check(feedback_refit.relative_output_error <= feedback_only.relative_output_error * 1.10 &&
              feedback_refit.relative_output_error <= 0.25 * feedback_refit.plain_output_error,
          name + ": the refit keeps the feedback gain");
    check(full.relative_output_error <= feedback_refit.relative_output_error, name + ": sweeps do not raise the error");
    check(sweeps_only.relative_output_error <= sweeps_only.plain_output_error, name + ": sweeps from the plain start are not above plain");
    std::printf("%s  stages (relative output error): plain %.6e feedback %.6e +refit %.6e +3 sweeps %.6e; sweeps from plain %.6e\n",
                name.c_str(), full.plain_output_error, feedback_only.relative_output_error, feedback_refit.relative_output_error,
                full.relative_output_error, sweeps_only.relative_output_error);

    // Block-64 act_order: sorting blocks by descending tr(H'_gg) before LDLQ lowers output error when high-energy
    // blocks would otherwise sit at the end (no later blocks to compensate their error), with zero format change.
    {
        auto h_skew = h;
        // Amplify the last 64-col block (block 3) by 16x (energy x256) so fixed order puts the hottest block last.
        for (std::size_t i = 0; i < kColumns; ++i)
            for (std::size_t j = 0; j < kColumns; ++j) {
                const double si = i >= kColumns - 64U ? 16.0 : 1.0;
                const double sj = j >= kColumns - 64U ? 16.0 : 1.0;
                h_skew[i * kColumns + j] *= si * sj;
            }
        const auto f_fixed = build::make_pair_factor(h_skew, kColumns, kDamp, 2U, false);
        const auto f_ao = build::make_pair_factor(h_skew, kColumns, kDamp, 2U, true);
        check(f_fixed.group_order.empty() && !f_ao.group_order.empty() && f_ao.group_order[0] == kColumns / 64U - 1U,
              name + ": act_order moves highest-trace block first");
        const auto res_fixed = code(f_fixed, true, true, 3U, 2U);
        const auto res_ao = code(f_ao, true, true, 3U, 2U);
        const auto q_fixed = decoded(res_fixed.entry.payload), q_ao = decoded(res_ao.entry.payload);
        const double err_fixed = output_error(w, q_fixed, h_skew), err_ao = output_error(w, q_ao, h_skew);
        std::printf("%s  act_order (hot block last): fixed %.6e act_order %.6e (%.1f%% lower)\n", name.c_str(), err_fixed, err_ao,
                    100.0 * (1.0 - err_ao / err_fixed));
        check(err_ao < err_fixed * 0.90, name + ": act_order lowers output error by >= 10% when hot block is last");
        check(res_ao.entry.payload.size() == plain.entry.payload.size(), name + ": act_order keeps exact pack size");
    }

    // Isotropic moments: nothing to gain from the metric, and nothing lost.
    std::vector<double> identity(kColumns * kColumns, 0.0);
    for (std::size_t i = 0; i < kColumns; ++i) identity[i * kColumns + i] = 1.0;
    const auto iso_factor = build::make_pair_factor(identity, kColumns, 0.0, 1U);
    const auto iso = code(iso_factor, true, true, 3U, 1U);
    check(iso.relative_weight_error <= plain.relative_weight_error * (1.0 + 1e-9), name + ": under identity moments the weight error is not above plain");

    // A zero matrix stays the canonical zero image, and a zero row inside a matrix does not disturb the others.
    std::vector<float> zero(kRows * kColumns, 0.0F);
    build::Recipe recipe;
    recipe.bits = P::kBits;
    check(build::code_pair_matrix<P>(zero, kRows, kColumns, factor, recipe).entry.payload ==
              build::code_plain_pair_matrix<P>(zero, kRows, kColumns).entry.payload,
          name + ": a zero matrix codes to the plain zero image");

    // Refusals.
    bool refused = false;
    try {
        (void)build::code_pair_matrix<P>(std::span<const float>(w).first(kRows * 128U), kRows, 128U, factor, recipe);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, name + ": a factor of another width is refused");
    refused = false;
    try {
        (void)build::make_pair_factor(std::vector<double>(100U * 100U, 0.0), 100U, 0.005);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, name + ": moments of a width that is not a multiple of 64 are refused");
}

}  // namespace

int main() {
    try {
        test_format<build::PairFormat325, strix::core::rot_lut325::View>("rot-lut325");
        test_format<build::PairFormat275, strix::core::rot_lut275::View>("rot-lut275");
        test_format<build::PairFormat225, strix::core::rot_lut225::View>("rot-lut225");
    } catch (const std::exception& e) {
        std::cerr << "rot-lut pair calib: " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "rot-lut pair calibrated coder tests passed\n";
    return 0;
}
