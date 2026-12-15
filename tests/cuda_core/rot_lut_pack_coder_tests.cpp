// The CUDA coders of the H64 pair formats, rot-lut325 and rot-lut275 (strix/weight/rot_lut_pack_cuda.hpp), against the
// CPU coders of each (rot_lut_pack_build.hpp):
//   plain        byte-identical payloads, the same relative weight error from the device's own error sums (bit for
//                bit), the same exceptions (type and text) for the same first failing group in [row, group] order, the
//                same bytes for every streamed slab size;
//   calibrated   code_pair_matrix<P>(device, ...) against code_pair_matrix<P>(..., factor, recipe) for P =
//                PairFormat325 and PairFormat275: byte-identical payloads and every CodedMatrix number equal bit for
//                bit, over the option combinations (feedback, refit, sweeps), several widths and lane layouts, multi-slab
//                runs, a resident factor reused and replaced, zero rows, inputs that never fired, and the same
//                exceptions in the host's order of refusals.
// Exit 77 (skip) without a CUDA build or device.
//
//   strix-cuda-rot-lut-pack-coder-tests [--device N] [--bench [ROWSxCOLUMNS]...] [--bench-calib [ROWSxCOLUMNS]...]
//
// --bench times, for each width, the CPU plain coder (one thread, and one matrix per hardware thread) against the device coder end to
// end (host->device, kernel, device->host) and the host finishing of each (decode + error vs the device sums) on
// MoE-sized matrices; default shapes 2304x5120 and 5120x2304.
// --bench-calib times, for each width, the calibrated coder (feedback, refit, 3 sweeps) on synthetic correlated moments: the factor
// (host), the CPU coder on every hardware thread, and the device coder with the factor upload and resident; default
// 2304x5120. The bytes and numbers are compared there too.
#include "strix/weight/rot_lut_pack_build.hpp"
#include "strix/weight/rot_lut_pack_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <tuple>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace rl = strix::weight::rot_lut;

namespace {

int g_device = 0;
int g_failures = 0;
unsigned g_bits = rl::kPairBits;  // the plain format under test, by its width word

// The CPU side of the plain format under test.
rl::build::CodedMatrix cpu_code(std::span<const float> w, std::size_t rows, std::size_t columns) {
    return g_bits == rl::kPair225Bits ? rl::build::code_plain_pair_matrix<rl::build::PairFormat225>(w, rows, columns)
         : g_bits == rl::kPair275Bits ? rl::build::code_plain_pair_matrix<rl::build::PairFormat275>(w, rows, columns)
                                      : rl::build::code_plain_pair_matrix<rl::build::PairFormat325>(w, rows, columns);
}
rl::build::CodedMatrix cpu_finish(std::span<const float> w, std::size_t rows, std::size_t columns, std::vector<std::uint8_t> payload) {
    return g_bits == rl::kPair225Bits ? rl::build::pair_coded_matrix_of<rl::build::PairFormat225>(w, rows, columns, std::move(payload))
         : g_bits == rl::kPair275Bits ? rl::build::pair_coded_matrix_of<rl::build::PairFormat275>(w, rows, columns, std::move(payload))
                                      : rl::build::pair_coded_matrix_of<rl::build::PairFormat325>(w, rows, columns, std::move(payload));
}
std::vector<std::uint8_t> cpu_pack(std::span<const float> w, std::size_t rows, std::size_t columns) {
    const auto r = static_cast<std::uint32_t>(rows), k = static_cast<std::uint32_t>(columns);
    return g_bits == rl::kPair225Bits ? rl::build::PairFormat225::plain({r, k, 1U}, w)
         : g_bits == rl::kPair275Bits ? rl::build::PairFormat275::plain({r, k, 1U}, w)
                                      : rl::build::PairFormat325::plain({r, k, 1U}, w);
}
std::string format_name() {
    return g_bits == rl::kPair225Bits ? "rot-lut225" : g_bits == rl::kPair275Bits ? "rot-lut275" : "rot-lut325";
}

void fail(const std::string& what) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_failures;
}

std::vector<float> matrix(std::size_t rows, std::size_t columns, unsigned seed) {
    std::vector<float> w(rows * columns);
    std::mt19937 rng(seed);
    std::normal_distribution<float> n(0.0F, 0.02F);
    for (auto& v : w) v = n(rng);
    if (w.size() >= 4U) {
        w[0] = 0.0F;
        w[1] = -0.0F;
        w[2] = 1024.0F;  // an outlier group
        w[3] = -2048.0F;
    }
    // One all-zero group (the canonical zero code) and one isolated spike (the flat-magnitude seed).
    if (columns >= 192U) {
        std::fill_n(w.begin() + 64, 64, 0.0F);
        std::fill_n(w.begin() + 128, 64, 0.0F);
        w[130] = 3.0F;
    }
    return w;
}

rl::cuda_pack::PairCoderResult gpu_code(std::span<const float> w, std::size_t rows, std::size_t columns,
                                        std::size_t chunk_bytes = std::size_t{256} << 20U) {
    rl::cuda_pack::PairCoderOptions options;
    options.device = g_device;
    options.max_chunk_bytes = chunk_bytes;
    rl::cuda_pack::PairCoderResult out;
    rl::cuda_pack::code_pair_matrix(w, rows, columns, options, out, g_bits);
    return out;
}

void check_case(std::size_t rows, std::size_t columns, unsigned seed, std::size_t chunk_bytes = std::size_t{256} << 20U) {
    const auto w = matrix(rows, columns, seed);
    const auto cpu = cpu_code(w, rows, columns);
    auto gpu = gpu_code(w, rows, columns, chunk_bytes);
    const std::string name = format_name() + " " + std::to_string(rows) + "x" + std::to_string(columns) + " chunk=" + std::to_string(chunk_bytes);
    if (gpu.payload != cpu.entry.payload) {
        std::size_t first = 0;
        while (first < cpu.entry.payload.size() && first < gpu.payload.size() && cpu.entry.payload[first] == gpu.payload[first])
            ++first;
        fail(name + ": payload differs (first byte " + std::to_string(first) + " of " + std::to_string(cpu.entry.payload.size()) + ")");
        return;
    }
    // The device's own error sums (no host decode) give the CPU coder's number bit for bit.
    if (!gpu.has_error_sums) fail(name + ": no device error sums");
    const std::size_t chunks = gpu.chunks;
    const auto coded = rl::build::pair_coded_matrix_of_result(g_bits, w, rows, columns, std::move(gpu));
    if (coded.relative_weight_error != cpu.relative_weight_error)
        fail(name + ": relative weight error differs (" + std::to_string(coded.relative_weight_error) + " vs " +
             std::to_string(cpu.relative_weight_error) + ")");
    std::printf("ok   %-39s bytes=%zu slabs=%zu rel_err=%.6e\n", name.c_str(), cpu.entry.payload.size(), chunks,
                cpu.relative_weight_error);
}

// `text`, when given, is the exact message the CPU coder throws.
template <class E>
void check_throws(const std::string& name, const std::function<void()>& f, const std::string& text = {}) {
    try {
        f();
    } catch (const E& e) {
        if (!text.empty() && text != e.what()) {
            fail(name + ": message \"" + e.what() + "\", expected \"" + text + "\"");
            return;
        }
        std::printf("ok   %s throws the CPU exception%s\n", name.c_str(), text.empty() ? " type" : "");
        return;
    } catch (const std::exception& e) {
        fail(name + ": wrong exception type: " + e.what());
        return;
    }
    fail(name + ": no exception");
}

void check_errors() {
    const std::string overflow = format_name() + ": scale outside finite range";
    const std::string nonfinite = format_name() + ": nonfinite input or rotation";
    // A scale beyond the finite binary16 range: every seed fails, the CPU throws overflow_error.
    std::vector<float> big(32U * 64U, 1.0e7F);
    check_throws<std::overflow_error>("cpu scale overflow", [&] { (void)cpu_code(big, 32, 64); }, overflow);
    check_throws<std::overflow_error>("gpu scale overflow", [&] { (void)gpu_code(big, 32, 64); }, overflow);
    // Finite weights whose rotation overflows FP32.
    std::vector<float> huge(32U * 64U, 3.0e38F);
    check_throws<std::invalid_argument>("cpu rotation overflow", [&] { (void)cpu_code(huge, 32, 64); }, nonfinite);
    check_throws<std::invalid_argument>("gpu rotation overflow", [&] { (void)gpu_code(huge, 32, 64); }, nonfinite);
    // A non-finite weight.
    std::vector<float> nan(32U * 64U, 0.5F);
    nan[700] = std::numeric_limits<float>::quiet_NaN();
    check_throws<std::invalid_argument>("cpu nan weight", [&] { (void)cpu_code(nan, 32, 64); }, nonfinite);
    check_throws<std::invalid_argument>("gpu nan weight", [&] { (void)gpu_code(nan, 32, 64); }, nonfinite);
    // Both failures in one matrix: the first failing group in [row, group] order decides, on both coders and for any
    // slab size (chunk 1: one tile row per slab, so the later failure sits in a later slab; otherwise the same slab).
    // The non-finite group holds an infinite source weight, a non-finite rotation the other.
    for (const bool overflow_first : {true, false})
        for (const bool infinite_weight : {true, false}) {
            std::vector<float> both(64U * 64U, 0.01F);
            const std::size_t early = 5U * 64U, late = 50U * 64U, bad = overflow_first ? late : early;
            std::fill_n(both.begin() + static_cast<std::ptrdiff_t>(overflow_first ? early : late), 64, 1.0e7F);
            if (infinite_weight) both[bad + 3U] = std::numeric_limits<float>::infinity();
            else std::fill_n(both.begin() + static_cast<std::ptrdiff_t>(bad), 64, 3.0e38F);
            const std::string tag = std::string(overflow_first ? "overflow before nonfinite" : "nonfinite before overflow") +
                                    (infinite_weight ? ", inf weight" : ", inf rotation");
            for (const std::size_t chunk : {std::size_t{1}, std::size_t{256} << 20U}) {
                const std::string name = "first failure (" + tag + ", chunk=" + std::to_string(chunk) + ")";
                if (overflow_first) {
                    check_throws<std::overflow_error>("cpu " + name, [&] { (void)cpu_code(both, 64, 64); }, overflow);
                    check_throws<std::overflow_error>("gpu " + name, [&] { (void)gpu_code(both, 64, 64, chunk); }, overflow);
                } else {
                    check_throws<std::invalid_argument>("cpu " + name, [&] { (void)cpu_code(both, 64, 64); }, nonfinite);
                    check_throws<std::invalid_argument>("gpu " + name, [&] { (void)gpu_code(both, 64, 64, chunk); }, nonfinite);
                }
            }
        }
    std::vector<float> odd(32U * 96U, 1.0F);
    check_throws<std::invalid_argument>("gpu bad shape", [&] { (void)gpu_code(odd, 32, 96); });
    rl::cuda_pack::PairCoderOptions options;
    options.device = 1 << 20;
    rl::cuda_pack::PairCoderResult out;
    std::vector<float> w(32U * 64U, 1.0F);
    check_throws<std::runtime_error>("gpu bad device", [&] { rl::cuda_pack::code_pair_matrix(w, 32, 64, options, out, g_bits); });
    check_throws<std::invalid_argument>("gpu unknown width word", [&] { rl::cuda_pack::code_pair_matrix(w, 32, 64, {}, out, 300U); });
    // The coder still works after every failure above.
    check_case(64, 256, 21U, 1U);
}

double seconds(const std::function<void()>& f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2U];
}

void bench(std::size_t rows, std::size_t columns) {
    const auto w = matrix(rows, columns, 99U);
    const double weights = static_cast<double>(rows * columns);
    std::vector<std::uint8_t> cpu_payload;
    const double cpu1 = seconds([&] { cpu_payload = cpu_pack(w, rows, columns); });
    // Throughput of the CPU tool path: one matrix per hardware thread (what --jobs does), the time of one batch.
    const unsigned threads = std::max(1U, std::thread::hardware_concurrency());
    const double cpu_all = seconds([&] {
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < threads; ++t)
            pool.emplace_back([&] { (void)cpu_pack(w, rows, columns); });
        for (auto& t : pool) t.join();
    });
    const double cpu_all_per_matrix = cpu_all / threads;
    (void)gpu_code(w, rows, columns);  // warm-up (context, module load)
    std::vector<double> runs;
    bool same = true;
    for (int i = 0; i < 7; ++i) {
        rl::cuda_pack::PairCoderResult r;
        runs.push_back(seconds([&] { r = gpu_code(w, rows, columns); }));
        same = same && r.payload == cpu_payload;
    }
    const double gpu = median(runs);
    // Host-side finishing per matrix: the decode + error pass the CPU coder's entry needs, and the device-sum entry the
    // CUDA path uses now (no decode).
    std::vector<double> decode_runs, sums_runs;
    double device_error = 0.0, host_error = 0.0;
    for (int i = 0; i < 5; ++i) {
        decode_runs.push_back(seconds([&] { host_error = cpu_finish(w, rows, columns, cpu_payload).relative_weight_error; }));
        rl::cuda_pack::PairCoderResult r = gpu_code(w, rows, columns);
        sums_runs.push_back(seconds(
            [&] { device_error = rl::build::pair_coded_matrix_of_result(g_bits, w, rows, columns, std::move(r)).relative_weight_error; }));
    }
    const double finish = median(decode_runs), finish_sums = median(sums_runs);
    std::printf("bench %s %zux%zu: cpu 1 thread %.3f s (%.2f Mw/s) | cpu %u threads %.3f s/matrix (%.2f Mw/s) | "
                "gpu %.4f s (%.1f Mw/s, min %.4f) | speedup vs 1 thread %.1fx, vs %u threads %.1fx | payload %s\n",
                format_name().c_str(), rows, columns, cpu1, weights / cpu1 / 1e6, threads, cpu_all_per_matrix, weights / cpu_all_per_matrix / 1e6, gpu,
                weights / gpu / 1e6, *std::min_element(runs.begin(), runs.end()), cpu1 / gpu, threads, cpu_all_per_matrix / gpu,
                same ? "bitwise equal" : "DIFFERENT");
    std::printf("bench %s %zux%zu: host finish: decode + error %.4f s | device error sums %.6f s | coder + finish: before %.4f s, now %.4f s "
                "| rel_err %s (%.9e)\n",
                format_name().c_str(), rows, columns, finish, finish_sums, gpu + finish, gpu + finish_sums, device_error == host_error ? "bitwise equal" : "DIFFERENT",
                device_error);
    if (!same) fail("bench payload differs");
    if (device_error != host_error) fail("bench relative weight error differs");
}

// ---------------------------------------------------------------------------------------------------------------------
// Calibrated coder.

// Moments of input rows with a decaying spectrum mixed across the whole width (strong correlations inside and between
// groups, per-column energies over orders of magnitude), full and symmetric. `dead` columns never fire.
std::vector<double> sampled_moments(std::size_t k, unsigned seed, std::size_t dead = 0) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    constexpr std::size_t kFactors = 24;
    const std::size_t count = 4U * k;
    std::vector<double> mixing(kFactors * k);
    for (std::size_t f = 0; f < kFactors; ++f)
        for (std::size_t j = 0; j < k; ++j) mixing[f * k + j] = normal(rng) * std::pow(0.8, static_cast<double>(f)) * 3.0;
    std::vector<double> h(k * k, 0.0), x(k);
    for (std::size_t r = 0; r < count; ++r) {
        double z[kFactors];
        for (auto& v : z) v = normal(rng);
        for (std::size_t j = 0; j < k; ++j) {
            double sum = normal(rng) * (j % 5U == 0U ? 0.5 : 0.05);
            for (std::size_t f = 0; f < kFactors; ++f) sum += z[f] * mixing[f * k + j];
            x[j] = j < dead ? 0.0 : sum;
        }
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j <= i; ++j) h[i * k + j] += x[i] * x[j];
    }
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            h[i * k + j] /= static_cast<double>(count);
            h[j * k + i] = h[i * k + j];
        }
    return h;
}

// Synthetic moments for wide matrices in O(k^2 r): an anisotropic AR(1) correlation plus a low-rank part.
std::vector<double> structured_moments(std::size_t k, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    constexpr std::size_t kRank = 16;
    std::vector<double> scale(k), low(kRank * k), h(k * k);
    for (auto& d : scale) d = std::exp(0.8 * normal(rng));
    for (std::size_t f = 0; f < kRank; ++f)
        for (std::size_t j = 0; j < k; ++j) low[f * k + j] = normal(rng) * std::pow(0.85, static_cast<double>(f));
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            double v = scale[i] * scale[j] * std::pow(0.9, static_cast<double>(i - j));
            for (std::size_t f = 0; f < kRank; ++f) v += low[f * k + i] * low[f * k + j];
            h[i * k + j] = v;
            h[j * k + i] = v;
        }
    return h;
}

std::vector<float> weights(std::size_t rows, std::size_t columns, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 0.04F);
    std::vector<float> w(rows * columns);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = normal(rng) * (1.0F + static_cast<float>(i % 3U));
    return w;
}

template <class P>
rl::build::Recipe recipe_of(bool feedback, bool refit, unsigned sweeps, unsigned threads) {
    rl::build::Recipe recipe;
    recipe.bits = P::kBits;
    recipe.options.feedback = feedback;
    recipe.options.refit = refit;
    recipe.options.cd_sweeps = sweeps;
    recipe.threads = threads;
    return recipe;
}

unsigned hardware_threads() { return std::max(1U, std::thread::hardware_concurrency()); }

bool same_entry(const rl::build::CodedMatrix& cpu, const rl::build::CodedMatrix& gpu, const std::string& name) {
    bool same = true;
    if (gpu.entry.payload != cpu.entry.payload) {
        std::size_t first = 0;
        while (first < cpu.entry.payload.size() && first < gpu.entry.payload.size() && cpu.entry.payload[first] == gpu.entry.payload[first])
            ++first;
        fail(name + ": payload differs (first byte " + std::to_string(first) + " of " + std::to_string(cpu.entry.payload.size()) + ")");
        same = false;
    }
    const auto number = [&](const char* what, double a, double b) {
        if (a == b || (std::isnan(a) && std::isnan(b))) return;
        char text[160];
        std::snprintf(text, sizeof(text), ": %s differs (cpu %.17g, gpu %.17g)", what, a, b);
        fail(name + text);
        same = false;
    };
    number("relative_weight_error", cpu.relative_weight_error, gpu.relative_weight_error);
    number("relative_output_error", cpu.relative_output_error, gpu.relative_output_error);
    number("plain_output_error", cpu.plain_output_error, gpu.plain_output_error);
    number("factor_identity_error", cpu.factor_identity_error, gpu.factor_identity_error);
    if (cpu.calibrated != gpu.calibrated || cpu.bits != gpu.bits || cpu.rows != gpu.rows || cpu.columns != gpu.columns) {
        fail(name + ": entry header differs");
        same = false;
    }
    return same;
}

template <class P>
void check_calibrated(rl::cuda_pack::PairCalibDevice& device, std::size_t rows, std::size_t columns,
                      const std::shared_ptr<const rl::calib::Factor>& factor, const std::vector<float>& w, bool feedback, bool refit,
                      unsigned sweeps, const std::string& label) {
    const auto cpu = rl::build::code_pair_matrix<P>(w, rows, columns, *factor, recipe_of<P>(feedback, refit, sweeps, hardware_threads()));
    const auto gpu = rl::build::code_pair_matrix<P>(device, w, rows, columns, factor, recipe_of<P>(feedback, refit, sweeps, 1U));
    char name[192];
    std::snprintf(name, sizeof(name), "%s calib %zux%zu fb=%d refit=%d sweeps=%u %s", std::string(P::kName).c_str(), rows, columns, feedback ? 1 : 0, refit ? 1 : 0, sweeps,
                  label.c_str());
    if (same_entry(cpu, gpu, name))
        std::printf("ok   %-69s out_err %.6e (plain %.6e) w_err %.6e\n", name, gpu.relative_output_error, gpu.plain_output_error,
                    gpu.relative_weight_error);
}

template <class P>
void check_calibrated_cases() {
    rl::cuda_pack::PairCalibOptions options;
    options.device = g_device;
    rl::cuda_pack::PairCalibDevice device(options);
    struct Shape {
        std::size_t rows, columns;
    };
    // L = 4 (G = 4), L = 1 (G = 5), L = 2 (G = 6), L = 8 (G = 8).
    for (const Shape shape : {Shape{32, 256}, Shape{64, 320}, Shape{48, 384}, Shape{40, 512}}) {
        const auto factor = std::make_shared<const rl::calib::Factor>(
            rl::build::make_pair_factor(sampled_moments(shape.columns, 7U + static_cast<unsigned>(shape.columns)), shape.columns, 0.005, 4U));
        const auto w = weights(shape.rows, shape.columns, 11U + static_cast<unsigned>(shape.rows));
        for (const auto [feedback, refit, sweeps] : {std::tuple{true, true, 3U}, std::tuple{true, false, 0U}, std::tuple{true, true, 0U},
                                                     std::tuple{false, true, 3U}, std::tuple{false, false, 0U}, std::tuple{false, false, 2U},
                                                     std::tuple{true, true, 8U}})
            check_calibrated<P>(device, shape.rows, shape.columns, factor, w, feedback, refit, sweeps, "");
    }
    // Rows in several slabs (each row is its own problem: the bytes do not depend on the slab size).
    {
        const std::size_t rows = 96, columns = 512;
        const auto factor =
            std::make_shared<const rl::calib::Factor>(rl::build::make_pair_factor(sampled_moments(columns, 5U), columns, 0.005, 4U));
        const auto w = weights(rows, columns, 3U);
        rl::cuda_pack::PairCalibOptions small = options;
        small.max_slab_bytes = 7U * 36U * columns;  // 7 rows per slab: 14 slabs, the last one short
        rl::cuda_pack::PairCalibDevice sliced(small);
        check_calibrated<P>(sliced, rows, columns, factor, w, true, true, 3U, "7-row slabs");
        rl::cuda_pack::PairCalibOptions one = options;
        one.max_slab_bytes = 1U;  // one row per slab
        rl::cuda_pack::PairCalibDevice single(one);
        check_calibrated<P>(single, 32, columns, factor, std::vector<float>(w.begin(), w.begin() + 32 * columns), true, true, 2U, "1-row slabs");
    }
    // The resident factor: reused by a second matrix of the same input, replaced by another factor, and taken back.
    {
        const std::size_t columns = 256;
        const auto a = std::make_shared<const rl::calib::Factor>(rl::build::make_pair_factor(sampled_moments(columns, 21U), columns, 0.005, 2U));
        const auto b = std::make_shared<const rl::calib::Factor>(rl::build::make_pair_factor(sampled_moments(columns, 22U), columns, 0.005, 2U));
        rl::cuda_pack::PairCalibRows rows_out;
        const auto w = weights(64, columns, 23U);
        device.code_rows(P::kDevice, w, 64, a, true, true, 1U, rows_out);
        const bool first = rows_out.factor_uploaded;
        device.code_rows(P::kDevice, w, 64, a, true, true, 1U, rows_out);
        const bool reused = !rows_out.factor_uploaded;
        if (!first || !reused) fail("calib: the factor is uploaded once and reused");
        check_calibrated<P>(device, 64, columns, a, weights(64, columns, 24U), true, true, 3U, "factor A resident");
        check_calibrated<P>(device, 64, columns, b, w, true, true, 3U, "factor B replaces A");
        check_calibrated<P>(device, 64, columns, a, w, true, true, 3U, "factor A again");
    }
    // Zero rows and a zero matrix, outlier groups, inputs that never fired (their diagonal takes the live mean).
    {
        const std::size_t rows = 64, columns = 384;
        const auto factor = std::make_shared<const rl::calib::Factor>(
            rl::build::make_pair_factor(sampled_moments(columns, 31U, 70U), columns, 0.005, 4U));
        auto w = weights(rows, columns, 32U);
        std::fill_n(w.begin() + 5 * columns, columns, 0.0F);  // a zero row
        std::fill_n(w.begin() + 9 * columns + 64, 64, 0.0F);  // a zero group
        w[17 * columns + 3] = 40.0F;                          // outliers
        w[18 * columns + 200] = -55.0F;
        w[19 * columns + 130] = 3.0F;
        std::fill_n(w.begin() + 19 * columns + 128, 2, 0.0F);
        check_calibrated<P>(device, rows, columns, factor, w, true, true, 3U, "zero row, outliers, dead inputs");
        check_calibrated<P>(device, rows, columns, factor, std::vector<float>(rows * columns, 0.0F), true, true, 3U, "zero matrix");
    }
    // Isotropic moments.
    {
        const std::size_t rows = 32, columns = 256;
        std::vector<double> identity(columns * columns, 0.0);
        for (std::size_t i = 0; i < columns; ++i) identity[i * columns + i] = 1.0;
        const auto factor = std::make_shared<const rl::calib::Factor>(rl::build::make_pair_factor(identity, columns, 0.0, 1U));
        check_calibrated<P>(device, rows, columns, factor, weights(rows, columns, 41U), true, true, 3U, "identity moments");
    }
    // Refusals: the CPU's exception types.
    {
        const std::size_t columns = 64;
        std::vector<double> identity(columns * columns, 0.0);
        for (std::size_t i = 0; i < columns; ++i) identity[i * columns + i] = 1.0;
        const auto factor = std::make_shared<const rl::calib::Factor>(rl::build::make_pair_factor(identity, columns, 0.0, 1U));
        const auto recipe = recipe_of<P>(true, true, 1U, 1U);
        const std::string name = std::string(P::kName);
        std::vector<float> big(32U * columns, 1.0e7F);
        check_throws<std::overflow_error>(name + " cpu calib scale overflow", [&] {
            (void)rl::build::code_pair_matrix<P>(big, 32, columns, *factor, recipe);
        }, name + ": scale outside finite range");
        check_throws<std::overflow_error>(name + " gpu calib scale overflow", [&] {
            (void)rl::build::code_pair_matrix<P>(device, big, 32, columns, factor, recipe);
        }, name + ": scale outside finite range");
        std::vector<float> huge(32U * columns, 3.0e38F);
        check_throws<std::invalid_argument>(name + " cpu calib rotation overflow", [&] {
            (void)rl::build::code_pair_matrix<P>(huge, 32, columns, *factor, recipe);
        }, "rot-lut pair calib: non-finite weight");
        check_throws<std::invalid_argument>(name + " gpu calib rotation overflow", [&] {
            (void)rl::build::code_pair_matrix<P>(device, huge, 32, columns, factor, recipe);
        }, "rot-lut pair calib: non-finite weight");
        std::vector<float> wide(32U * 128U, 1.0F);
        check_throws<std::invalid_argument>(name + " gpu calib factor width", [&] {
            (void)rl::build::code_pair_matrix<P>(device, wide, 32, 128, factor, recipe);
        });
        // A non-finite source weight: the host overload's first refusal.
        std::vector<float> nan(32U * columns, 0.5F);
        nan[700] = std::numeric_limits<float>::quiet_NaN();
        check_throws<std::invalid_argument>(name + " cpu calib nan weight", [&] {
            (void)rl::build::code_pair_matrix<P>(nan, 32, columns, *factor, recipe);
        }, name + " pack: non-finite source weight");
        check_throws<std::invalid_argument>(name + " gpu calib nan weight", [&] {
            (void)rl::build::code_pair_matrix<P>(device, nan, 32, columns, factor, recipe);
        }, name + " pack: non-finite source weight");
        // An overflowing group in an early row and a non-finite rotation in a later one: the host refuses every
        // non-finite rotation before it codes a group, also when the device runs them in different slabs.
        std::vector<float> mixed(64U * columns, 0.01F);
        std::fill_n(mixed.begin() + 2 * static_cast<std::ptrdiff_t>(columns), columns, 1.0e7F);
        std::fill_n(mixed.begin() + 60 * static_cast<std::ptrdiff_t>(columns), columns, 3.0e38F);
        rl::cuda_pack::PairCalibOptions one = {};
        one.device = g_device;
        one.max_slab_bytes = 1U;  // one row per slab
        rl::cuda_pack::PairCalibDevice single(one);
        check_throws<std::invalid_argument>(name + " cpu calib overflow then nonfinite rotation", [&] {
            (void)rl::build::code_pair_matrix<P>(mixed, 64, columns, *factor, recipe);
        }, "rot-lut pair calib: non-finite weight");
        check_throws<std::invalid_argument>(name + " gpu calib overflow then nonfinite rotation (1-row slabs)", [&] {
            (void)rl::build::code_pair_matrix<P>(single, mixed, 64, columns, factor, recipe);
        }, "rot-lut pair calib: non-finite weight");
        check_throws<std::invalid_argument>(name + " gpu calib overflow then nonfinite rotation (one slab)", [&] {
            (void)rl::build::code_pair_matrix<P>(device, mixed, 64, columns, factor, recipe);
        }, "rot-lut pair calib: non-finite weight");
        // After a refusal the session still codes.
        check_calibrated<P>(device, 32, columns, factor, weights(32, columns, 51U), true, true, 3U, "after refusals");
    }
}

template <class P>
void check_cuda_fast_cases() {
    rl::cuda_pack::PairCalibOptions options;
    options.device = g_device;
    options.fast = true;
    rl::cuda_pack::PairCalibDevice fast_dev(options);
    const std::string name = std::string(P::kName);
    for (const bool act_order : {true, false}) {
        const std::size_t rows = 64, columns = 384;
        const auto moments = sampled_moments(columns, 31U, 32U);
        const auto w = weights(rows, columns, 32U);
        const auto factor =
            std::make_shared<const rl::calib::Factor>(rl::build::make_pair_factor(moments, columns, 0.005, 4U, act_order));
        const auto exact = rl::build::code_pair_matrix<P>(w, rows, columns, *factor, recipe_of<P>(true, true, 3U, 4U));
        bool rebuilt = false;
        const double id_err = fast_dev.bind_moments_gpu(act_order ? 101U : 102U, moments, columns, 0.005, act_order, rebuilt);
        if (!rebuilt || !(id_err < rl::calib::kIdentityBound)) fail(name + " cuda-fast: gpu factor build / identity check");
        bool rebuilt_again = true;
        (void)fast_dev.bind_moments_gpu(act_order ? 101U : 102U, moments, columns, 0.005, act_order, rebuilt_again);
        if (rebuilt_again) fail(name + " cuda-fast: gpu factor token reuse");
        auto recipe = recipe_of<P>(true, true, 3U, 1U);
        recipe.act_order = act_order;
        recipe.cuda_fast = true;
        const auto fast = rl::build::code_pair_matrix_resident<P>(fast_dev, w, rows, columns, id_err, recipe);
        if (fast.entry.payload.size() != exact.entry.payload.size()) fail(name + " cuda-fast: payload size mismatch");
        const double rel_delta =
            std::fabs(fast.relative_output_error - exact.relative_output_error) / std::max(exact.relative_output_error, 1e-12);
        if (!(fast.relative_output_error <= fast.plain_output_error) || rel_delta > 0.02)
            fail(name + " cuda-fast: output error diverged from exact FP64 (delta=" + std::to_string(rel_delta) + ")");
        std::printf("ok   %s cuda-fast %zux%zu ao=%d id_err=%.2e exact=%.6e fast=%.6e (delta=%.3f%%)\n", name.c_str(), rows, columns,
                    act_order ? 1 : 0, id_err, exact.relative_output_error, fast.relative_output_error, 100.0 * rel_delta);
    }
    // Singular moments refused by GPU cuSOLVER Cholesky.
    std::vector<double> singular(64U * 64U, 1.0);
    bool rebuilt = false;
    check_throws<std::runtime_error>(name + " cuda-fast singular moments",
                                     [&] { (void)fast_dev.bind_moments_gpu(0U, singular, 64U, 0.0, true, rebuilt); });
}

template <class P>
void bench_calibrated(std::size_t rows, std::size_t columns) {
    std::printf("bench-calib %s %zux%zu: building moments and factor...\n", std::string(P::kName).c_str(), rows, columns);
    std::fflush(stdout);
    const auto moments = structured_moments(columns, 1214U);
    const unsigned threads = hardware_threads();
    std::shared_ptr<const rl::calib::Factor> factor, factor_no_ao;
    const double factor_seconds = seconds(
        [&] { factor = std::make_shared<const rl::calib::Factor>(rl::build::make_pair_factor(moments, columns, 0.005, threads, true)); });
    factor_no_ao = std::make_shared<const rl::calib::Factor>(rl::build::make_pair_factor(moments, columns, 0.005, threads, false));
    const auto w = weights(rows, columns, 99U);
    const auto recipe = recipe_of<P>(true, true, 3U, threads);
    rl::build::CodedMatrix cpu;
    const double cpu_seconds =
        seconds([&] { cpu = rl::build::code_pair_matrix<P>(w, rows, columns, *factor, recipe); });
    rl::cuda_pack::PairCalibOptions options;
    options.device = g_device;
    rl::cuda_pack::PairCalibDevice device(options);
    rl::build::CodedMatrix gpu, gpu_no_ao;
    const double cold = seconds([&] { gpu = rl::build::code_pair_matrix<P>(device, w, rows, columns, factor, recipe); });
    const bool same = same_entry(cpu, gpu, "bench-calib");
    std::vector<double> runs;
    for (int i = 0; i < 3; ++i) {
        rl::build::CodedMatrix again;
        runs.push_back(seconds([&] { again = rl::build::code_pair_matrix<P>(device, w, rows, columns, factor, recipe); }));
        if (again.entry.payload != gpu.entry.payload) fail("bench-calib: device repeat differs");
    }
    const double warm = median(runs);
    gpu_no_ao = rl::build::code_pair_matrix<P>(device, w, rows, columns, factor_no_ao, recipe);
    // --cuda-fast: GPU FP64 Reverse-Cholesky factor + GPU FP32 FFMA row coder.
    rl::cuda_pack::PairCalibOptions fast_opts = options;
    fast_opts.fast = true;
    rl::cuda_pack::PairCalibDevice fast_dev(fast_opts);
    bool rebuilt = false;
    double gpu_id_err = 0.0;
    // Warm up cuSOLVER/cuBLAS handles once before timing.
    gpu_id_err = fast_dev.bind_moments_gpu(0U, moments, columns, 0.005, true, rebuilt);
    auto fast_recipe = recipe;
    fast_recipe.cuda_fast = true;
    (void)rl::build::code_pair_matrix_resident<P>(fast_dev, w, rows, columns, gpu_id_err, fast_recipe);
    std::vector<double> fast_factor_runs, fast_code_runs;
    rl::build::CodedMatrix gpu_fast;
    for (int i = 0; i < 3; ++i) {
        fast_factor_runs.push_back(seconds([&] { gpu_id_err = fast_dev.bind_moments_gpu(0U, moments, columns, 0.005, true, rebuilt); }));
        fast_code_runs.push_back(
            seconds([&] { gpu_fast = rl::build::code_pair_matrix_resident<P>(fast_dev, w, rows, columns, gpu_id_err, fast_recipe); }));
    }
    const double fast_factor_s = median(fast_factor_runs), fast_code_s = median(fast_code_runs);
    const double fast_delta_pct = 100.0 * (gpu_fast.relative_output_error - gpu.relative_output_error) / gpu.relative_output_error;
    const double ao_gain_pct = 100.0 * (1.0 - gpu.relative_output_error / gpu_no_ao.relative_output_error);
    std::printf("bench-calib %s %zux%zu (feedback, refit, 3 sweeps): factor (host, %u threads) %.2f s | cpu coder %u threads %.2f s | "
                "gpu exact cold %.3f s | gpu exact resident %.3f s | speedup vs cpu %.1fx | bytes+numbers %s\n",
                std::string(P::kName).c_str(), rows, columns, threads, factor_seconds, threads, cpu_seconds, cold, warm, cpu_seconds / warm,
                same ? "bitwise equal" : "DIFFERENT");
    std::printf("bench-calib %s %zux%zu --cuda-fast: gpu factor %.3f s (%.1fx vs host) | gpu fast coder %.3f s (%.1fx vs gpu exact, %.1fx vs cpu) | "
                "total (factor+2*coder) %.3f s vs %.3f s exact (%.1fx)\n",
                std::string(P::kName).c_str(), rows, columns, fast_factor_s, factor_seconds / fast_factor_s, fast_code_s, warm / fast_code_s,
                cpu_seconds / fast_code_s, fast_factor_s + 2.0 * fast_code_s, factor_seconds + 2.0 * warm,
                (factor_seconds + 2.0 * warm) / (fast_factor_s + 2.0 * fast_code_s));
    std::printf("bench-calib %s %zux%zu quality: plain %.6e | no-act-order %.6e | exact+act-order %.6e (ao %+.2f%%) | "
                "cuda-fast %.6e (delta %+.3f%%, id_err %.2e)\n",
                std::string(P::kName).c_str(), rows, columns, gpu.plain_output_error, gpu_no_ao.relative_output_error,
                gpu.relative_output_error, -ao_gain_pct, gpu_fast.relative_output_error, fast_delta_pct, gpu_id_err);
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = false, run_calib = false;
    std::vector<std::pair<std::size_t, std::size_t>> shapes, calib_shapes;
    std::vector<std::pair<std::size_t, std::size_t>>* target = nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) g_device = std::atoi(argv[++i]);
        else if (a == "--bench") run_bench = true, target = &shapes;
        else if (a == "--bench-calib") run_calib = true, target = &calib_shapes;
        else if (target) {
            std::size_t r = 0, c = 0;
            if (std::sscanf(a.c_str(), "%zux%zu", &r, &c) != 2) return std::fprintf(stderr, "bad shape %s\n", a.c_str()), 2;
            target->emplace_back(r, c);
        } else return std::fprintf(stderr, "unknown argument %s\n", a.c_str()), 2;
    }
    if (!rl::cuda_pack::compiled()) return 77;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= g_device) return 77;
    cudaDeviceProp prop{};
    (void)cudaGetDeviceProperties(&prop, g_device);
    std::printf("device %d: %s (sm_%d%d)\n", g_device, prop.name, prop.major, prop.minor);

    try {
        for (const unsigned bits : {rl::kPairBits, rl::kPair275Bits, rl::kPair225Bits}) {
            g_bits = bits;
            check_case(32, 64, 1U);      // one group per row: L=1, 32 rows per tile
            check_case(32, 256, 2U);     // L=4
            check_case(64, 320, 3U);     // G=5, L=1
            check_case(128, 512, 4U);    // L=8
            check_case(16, 2048, 5U);    // L=32, one row per tile
            check_case(96, 384, 6U);     // G=6, L=2
            check_case(256, 2048, 7U);
            check_case(512, 1536, 8U);
            // Streamed slabs: one tile row per slab (the minimum), an uneven slab count, and an odd budget.
            check_case(256, 2048, 7U, 1U);
            check_case(512, 1536, 8U, 37U * 1536U * 4U);
            check_case(2304, 512, 9U, 1000003U);
            check_errors();
        }
        g_bits = rl::kPairBits;
        check_calibrated_cases<rl::build::PairFormat325>();
        check_calibrated_cases<rl::build::PairFormat275>();
        check_calibrated_cases<rl::build::PairFormat225>();
        check_cuda_fast_cases<rl::build::PairFormat325>();
        check_cuda_fast_cases<rl::build::PairFormat275>();
        check_cuda_fast_cases<rl::build::PairFormat225>();
        for (const unsigned bits : {rl::kPairBits, rl::kPair275Bits, rl::kPair225Bits}) {
            g_bits = bits;
            if (run_bench) {
                if (shapes.empty()) shapes = {{2304, 5120}, {5120, 2304}};
                for (const auto& [r, c] : shapes) bench(r, c);
            }
        }
        if (run_calib) {
            if (calib_shapes.empty()) calib_shapes = {{2304, 5120}};
            for (const auto& [r, c] : calib_shapes) {
                bench_calibrated<rl::build::PairFormat325>(r, c);
                bench_calibrated<rl::build::PairFormat275>(r, c);
                bench_calibrated<rl::build::PairFormat225>(r, c);
            }
        }
    } catch (const std::exception& e) {
        fail(std::string("unexpected exception: ") + e.what());
    }
    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("rot-lut325 / rot-lut275 / rot-lut225 CUDA coders (plain and calibrated): all checks passed\n");
    return 0;
}
