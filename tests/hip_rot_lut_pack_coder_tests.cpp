// The HIP rot-lut325 / rot-lut275 plain coders (strix/weight/rot_lut_pack_hip.hpp) against the CPU coder
// (rot_lut_pack_build.hpp code_pair_matrix): byte-identical payloads, the same relative weight error bits from the
// device error sums, the same exception type for the same first failing group, and the same bytes for every
// streamed slab size. Exit 77 (skip) without a HIP build or device.
//
//   strix-hip-rot-lut-pack-coder-tests [--device N] [--bench [ROWSxCOLUMNS]...]
//
// --bench also times the CPU coder (one thread, and one matrix per hardware thread) against the device coder end to
// end (host->device, kernels, device->host, error sums) on MoE-sized matrices; default shapes 2304x5120 and 5120x2304.
#include "strix/weight/rot_lut_pack_build.hpp"
#include "strix/weight/rot_lut_pack_hip.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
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
unsigned g_bits = 325U;  // the pair width under test (rl::kPairBits or rl::kPair275Bits)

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
    // One all-zero group (the canonical zero code), one isolated spike (the flat-magnitude seed), one group of
    // subnormal weights (IEEE denormals on both sides) and one heavy-tailed group.
    if (columns >= 320U) {
        std::fill_n(w.begin() + 64, 64, 0.0F);
        std::fill_n(w.begin() + 128, 64, 0.0F);
        w[130] = 3.0F;
        for (std::size_t i = 192; i < 256; ++i) w[i] = static_cast<float>(i % 7) * 1.0e-41F * ((i & 1U) ? -1.0F : 1.0F);
        for (std::size_t i = 256; i < 320; ++i) w[i] = (i % 9 == 0) ? 50.0F : 1.0e-3F;
    }
    return w;
}

// The CPU plain coder of the width under test.
rl::build::CodedMatrix cpu_code(std::span<const float> w, std::size_t rows, std::size_t columns) {
    return g_bits == rl::kPair225Bits ? rl::build::code_plain_pair_matrix<rl::build::PairFormat225>(w, rows, columns)
         : g_bits == rl::kPair275Bits ? rl::build::code_plain_pair_matrix<rl::build::PairFormat275>(w, rows, columns)
                                      : rl::build::code_plain_pair_matrix<rl::build::PairFormat325>(w, rows, columns);
}
std::string format_name() {
    return g_bits == rl::kPair225Bits ? "rot-lut225" : g_bits == rl::kPair275Bits ? "rot-lut275" : "rot-lut325";
}

rl::hip_pack::PairCoderResult gpu_code(std::span<const float> w, std::size_t rows, std::size_t columns,
                                       std::size_t chunk_bytes = std::size_t{256} << 20U) {
    rl::hip_pack::PairCoderOptions options;
    options.device = g_device;
    options.max_chunk_bytes = chunk_bytes;
    rl::hip_pack::PairCoderResult out;
    rl::hip_pack::code_pair_matrix(w, rows, columns, options, out, g_bits);
    return out;
}

void check_matrix(const std::string& name, const std::vector<float>& w, std::size_t rows, std::size_t columns,
                  std::size_t chunk_bytes) {
    const auto cpu = cpu_code(w, rows, columns);
    auto gpu = gpu_code(w, rows, columns, chunk_bytes);
    if (gpu.payload != cpu.entry.payload) {
        std::size_t first = 0;
        while (first < cpu.entry.payload.size() && first < gpu.payload.size() && cpu.entry.payload[first] == gpu.payload[first])
            ++first;
        fail(name + ": payload differs (first byte " + std::to_string(first) + " of " + std::to_string(cpu.entry.payload.size()) + ")");
        return;
    }
    if (!gpu.has_error_sums) {
        fail(name + ": no error sums");
        return;
    }
    const std::size_t chunks = gpu.chunks;
    const auto coded = rl::build::pair_coded_matrix_of_sums(g_bits, rows, columns, std::move(gpu.payload), gpu.weight_error,
                                                            gpu.weight_energy);
    if (coded.relative_weight_error != cpu.relative_weight_error) {
        fail(name + ": relative weight error differs (" + std::to_string(coded.relative_weight_error) + " vs " +
             std::to_string(cpu.relative_weight_error) + ")");
        return;
    }
    std::printf("ok   %s %-34s bytes=%zu slabs=%zu rel_err=%.17g\n", format_name().c_str(), name.c_str(), cpu.entry.payload.size(), chunks,
                cpu.relative_weight_error);
}

void check_case(std::size_t rows, std::size_t columns, unsigned seed, std::size_t chunk_bytes = std::size_t{256} << 20U) {
    check_matrix(std::to_string(rows) + "x" + std::to_string(columns) + " chunk=" + std::to_string(chunk_bytes),
                 matrix(rows, columns, seed), rows, columns, chunk_bytes);
}

void check_special() {
    // Every group zero: the canonical zero image, error and energy 0.
    check_matrix("all-zero 64x512", std::vector<float>(64U * 512U, 0.0F), 64, 512, std::size_t{256} << 20U);
    // A single spike in an otherwise zero matrix.
    std::vector<float> spike(32U * 256U, 0.0F);
    spike[1000] = -7.5F;
    check_matrix("single-spike 32x256", spike, 32, 256, std::size_t{256} << 20U);
    // Constant rows (a constant spreads evenly under the signed H64).
    check_matrix("constant 32x128", std::vector<float>(32U * 128U, 0.25F), 32, 128, std::size_t{256} << 20U);
    // Large finite weights whose scales still fit binary16, and the largest scale grid point.
    std::vector<float> large(32U * 64U);
    for (std::size_t i = 0; i < large.size(); ++i) large[i] = (i % 3 == 0 ? 1.0F : -0.5F) * 1.0e3F;
    check_matrix("large 32x64", large, 32, 64, std::size_t{256} << 20U);
}

template <class E>
void check_throws(const char* name, const std::function<void()>& f, const char* text = nullptr) {
    try {
        f();
    } catch (const E& e) {
        if (text && std::string(e.what()) != text) {
            fail(std::string(name) + ": message \"" + e.what() + "\", expected \"" + text + "\"");
            return;
        }
        std::printf("ok   %s throws the CPU exception type\n", name);
        return;
    } catch (const std::exception& e) {
        fail(std::string(name) + ": wrong exception type: " + e.what());
        return;
    }
    fail(std::string(name) + ": no exception");
}

void check_errors() {
    const std::string overflow_text = format_name() + ": scale outside finite range";
    const std::string nonfinite_text = format_name() + ": nonfinite input or rotation";
    const char* overflow = overflow_text.c_str();
    const char* nonfinite = nonfinite_text.c_str();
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
    check_throws<std::invalid_argument>("gpu nan weight", [&] { (void)gpu_code(nan, 32, 64); }, nonfinite);
    // Both failures in one matrix: the first failing group in [row, group] order decides, on both coders and for
    // any slab size (the later failure sits in a later slab, then in the same one).
    for (const bool overflow_first : {true, false}) {
        std::vector<float> both(64U * 64U, 0.01F);
        const std::size_t early = 5U * 64U, late = 50U * 64U;
        std::fill_n(both.begin() + static_cast<std::ptrdiff_t>(overflow_first ? early : late), 64, 1.0e7F);
        both[(overflow_first ? late : early) + 3U] = std::numeric_limits<float>::infinity();
        const std::string tag = overflow_first ? "overflow before nonfinite" : "nonfinite before overflow";
        for (const std::size_t chunk : {std::size_t{1}, std::size_t{256} << 20U}) {
            const std::string name = "first failure (" + tag + ", chunk=" + std::to_string(chunk) + ")";
            if (overflow_first) {
                check_throws<std::overflow_error>(("cpu " + name).c_str(), [&] { (void)cpu_code(both, 64, 64); }, overflow);
                check_throws<std::overflow_error>(("gpu " + name).c_str(), [&] { (void)gpu_code(both, 64, 64, chunk); }, overflow);
            } else {
                check_throws<std::invalid_argument>(("cpu " + name).c_str(), [&] { (void)cpu_code(both, 64, 64); }, nonfinite);
                check_throws<std::invalid_argument>(("gpu " + name).c_str(), [&] { (void)gpu_code(both, 64, 64, chunk); }, nonfinite);
            }
        }
    }
    std::vector<float> odd(32U * 96U, 1.0F);
    check_throws<std::invalid_argument>("gpu bad shape", [&] { (void)gpu_code(odd, 32, 96); });
    std::vector<float> short_rows(16U * 64U, 1.0F);  // L = 1 needs 32 rows per tile
    check_throws<std::invalid_argument>("gpu incomplete tile", [&] { (void)gpu_code(short_rows, 16, 64); });
    check_throws<std::invalid_argument>("gpu size mismatch", [&] { (void)gpu_code(short_rows, 32, 64); });
    rl::hip_pack::PairCoderOptions options;
    options.device = 1 << 20;
    rl::hip_pack::PairCoderResult out;
    std::vector<float> w(32U * 64U, 1.0F);
    check_throws<std::runtime_error>("gpu bad device", [&] { rl::hip_pack::code_pair_matrix(w, 32, 64, options, out, g_bits); });
    // The coder still works after every failure above (no leaked state, the caller's device restored).
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess) fail("hipGetDevice after failures");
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
    const auto shape = strix::core::rot_lut325::Shape{static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(columns), 1U};
    std::vector<std::uint8_t> cpu_payload;
    const double cpu1 = seconds([&] {
        const auto image = strix::core::rot_lut325::pack(shape, w);
        const auto bytes = strix::core::rot_lut325::bytes(image);
        cpu_payload.assign(bytes.begin(), bytes.end());
    });
    // Throughput of the CPU tool path: one matrix per hardware thread (what --jobs does), the time of one batch.
    const unsigned threads = std::max(1U, std::thread::hardware_concurrency());
    const double cpu_all = seconds([&] {
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < threads; ++t) pool.emplace_back([&] { (void)strix::core::rot_lut325::pack(shape, w); });
        for (auto& t : pool) t.join();
    });
    const double cpu_all_per_matrix = cpu_all / threads;
    (void)gpu_code(w, rows, columns);  // warm-up (context, code object load)
    std::vector<double> runs;
    bool same = true;
    for (int i = 0; i < 7; ++i) {
        rl::hip_pack::PairCoderResult r;
        runs.push_back(seconds([&] { r = gpu_code(w, rows, columns); }));
        same = same && r.payload == cpu_payload;
    }
    const double gpu = median(runs);
    // The host decode + relative weight error the CPU and CUDA paths add per matrix (the HIP path skips it).
    const double finish = seconds([&] { (void)rl::build::pair_coded_matrix(w, rows, columns, cpu_payload); });
    std::printf("bench %zux%zu: cpu 1 thread %.3f s (%.2f Mw/s) | cpu %u threads %.3f s/matrix (%.2f Mw/s) | "
                "hip %.4f s incl. error sums (%.1f Mw/s, min %.4f) | speedup vs 1 thread %.1fx, vs %u threads %.1fx | "
                "host decode skipped %.3f s | payload %s\n",
                rows, columns, cpu1, weights / cpu1 / 1e6, threads, cpu_all_per_matrix, weights / cpu_all_per_matrix / 1e6, gpu,
                weights / gpu / 1e6, *std::min_element(runs.begin(), runs.end()), cpu1 / gpu, threads, cpu_all_per_matrix / gpu,
                finish, same ? "bitwise equal" : "DIFFERENT");
    if (!same) fail("bench payload differs");
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    std::vector<std::pair<std::size_t, std::size_t>> shapes;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) g_device = std::atoi(argv[++i]);
        else if (a == "--bench") run_bench = true;
        else if (run_bench) {
            std::size_t r = 0, c = 0;
            if (std::sscanf(a.c_str(), "%zux%zu", &r, &c) != 2) return std::fprintf(stderr, "bad shape %s\n", a.c_str()), 2;
            shapes.emplace_back(r, c);
        } else return std::fprintf(stderr, "unknown argument %s\n", a.c_str()), 2;
    }
    if (!rl::hip_pack::compiled()) return std::printf("SKIP no HIP coder in this build\n"), 77;
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices <= g_device) return std::printf("SKIP no HIP device\n"), 77;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, g_device) == hipSuccess) std::printf("device %d: %s (%s)\n", g_device, prop.name, prop.gcnArchName);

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
            check_case(64, 4096, 10U);   // L=32 with outliers spread over many tiles
            // Streamed slabs: one tile row per slab (the minimum), an uneven slab count, an odd budget, and many slabs.
            check_case(256, 2048, 7U, 1U);
            check_case(512, 1536, 8U, 37U * 1536U * 4U);
            check_case(2304, 512, 9U, 1000003U);
            check_case(1024, 1024, 11U, 64U * 1024U * 4U);
            check_special();
            check_errors();
        }
        g_bits = rl::kPairBits;
        if (run_bench) {
            if (shapes.empty()) shapes = {{2304, 5120}, {5120, 2304}};
            for (const auto& [r, c] : shapes) bench(r, c);
        }
    } catch (const std::exception& e) {
        fail(std::string("unexpected exception: ") + e.what());
    }
    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("rot-lut325 / rot-lut275 / rot-lut225 HIP coders: all checks passed\n");
    return 0;
}
