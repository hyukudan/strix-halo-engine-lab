// The CUDA plain coder of the H64 pair formats, rot-lut325 and rot-lut275 (strix/weight/rot_lut_pack_cuda.hpp), against
// the CPU coder of each (rot_lut_pack_build.hpp code_plain_pair_matrix): byte-identical payloads, the same relative weight error, the same
// exception types, and the same bytes for every streamed slab size. Exit 77 (skip) without a CUDA build or device.
//
//   strix-cuda-rot-lut-pack-coder-tests [--device N] [--bench [ROWSxCOLUMNS]...]
//
// --bench also times the CPU coder (one thread, and one matrix per hardware thread) against the device coder
// end to end (host->device, kernel, device->host) on MoE-sized matrices; default shapes 2304x5120 and 5120x2304.
#include "strix/weight/rot_lut_pack_build.hpp"
#include "strix/weight/rot_lut_pack_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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
unsigned g_bits = rl::kPairBits;  // the format under test, by its width word

// The CPU side of the format under test.
rl::build::CodedMatrix cpu_code(std::span<const float> w, std::size_t rows, std::size_t columns) {
    return g_bits == rl::kPair275Bits ? rl::build::code_plain_pair_matrix<rl::build::PairFormat275>(w, rows, columns)
                                      : rl::build::code_plain_pair_matrix<rl::build::PairFormat325>(w, rows, columns);
}
rl::build::CodedMatrix cpu_finish(std::span<const float> w, std::size_t rows, std::size_t columns, std::vector<std::uint8_t> payload) {
    return g_bits == rl::kPair275Bits ? rl::build::pair_coded_matrix_of<rl::build::PairFormat275>(w, rows, columns, std::move(payload))
                                      : rl::build::pair_coded_matrix_of<rl::build::PairFormat325>(w, rows, columns, std::move(payload));
}
std::vector<std::uint8_t> cpu_pack(std::span<const float> w, std::size_t rows, std::size_t columns) {
    const auto r = static_cast<std::uint32_t>(rows), k = static_cast<std::uint32_t>(columns);
    return g_bits == rl::kPair275Bits ? rl::build::PairFormat275::plain({r, k, 1U}, w) : rl::build::PairFormat325::plain({r, k, 1U}, w);
}
std::string format_name() { return std::string(rl::pair_name(g_bits)); }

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
    const auto coded = cpu_finish(w, rows, columns, std::move(gpu.payload));
    if (coded.relative_weight_error != cpu.relative_weight_error) fail(name + ": relative weight error differs");
    std::printf("ok   %-39s bytes=%zu slabs=%zu rel_err=%.6e\n", name.c_str(), cpu.entry.payload.size(), gpu.chunks,
                cpu.relative_weight_error);
}

template <class E>
void check_throws(const char* name, const std::function<void()>& f) {
    try {
        f();
    } catch (const E&) {
        std::printf("ok   %s throws the CPU exception type\n", name);
        return;
    } catch (const std::exception& e) {
        fail(std::string(name) + ": wrong exception type: " + e.what());
        return;
    }
    fail(std::string(name) + ": no exception");
}

void check_errors() {
    // A scale beyond the finite binary16 range: every seed fails, the CPU throws overflow_error.
    std::vector<float> big(32U * 64U, 1.0e7F);
    check_throws<std::overflow_error>("cpu scale overflow", [&] { (void)cpu_code(big, 32, 64); });
    check_throws<std::overflow_error>("gpu scale overflow", [&] { (void)gpu_code(big, 32, 64); });
    // Finite weights whose rotation overflows FP32.
    std::vector<float> huge(32U * 64U, 3.0e38F);
    check_throws<std::invalid_argument>("cpu rotation overflow", [&] { (void)cpu_code(huge, 32, 64); });
    check_throws<std::invalid_argument>("gpu rotation overflow", [&] { (void)gpu_code(huge, 32, 64); });
    std::vector<float> odd(32U * 96U, 1.0F);
    check_throws<std::invalid_argument>("gpu bad shape", [&] { (void)gpu_code(odd, 32, 96); });
    rl::cuda_pack::PairCoderOptions options;
    options.device = 1 << 20;
    rl::cuda_pack::PairCoderResult out;
    std::vector<float> w(32U * 64U, 1.0F);
    check_throws<std::runtime_error>("gpu bad device", [&] { rl::cuda_pack::code_pair_matrix(w, 32, 64, options, out, g_bits); });
    check_throws<std::invalid_argument>("gpu unknown width word", [&] { rl::cuda_pack::code_pair_matrix(w, 32, 64, {}, out, 300U); });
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
    // Host-side finishing the tool adds per matrix (decode + relative weight error), on either coder.
    const double finish = seconds([&] { (void)cpu_finish(w, rows, columns, cpu_payload); });
    std::printf("bench %s %zux%zu: cpu 1 thread %.3f s (%.2f Mw/s) | cpu %u threads %.3f s/matrix (%.2f Mw/s) | "
                "gpu %.4f s (%.1f Mw/s, min %.4f) | speedup vs 1 thread %.1fx, vs %u threads %.1fx | host finish %.3f s | payload %s\n",
                format_name().c_str(), rows, columns, cpu1, weights / cpu1 / 1e6, threads, cpu_all_per_matrix, weights / cpu_all_per_matrix / 1e6, gpu,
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
    if (!rl::cuda_pack::compiled()) return 77;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= g_device) return 77;
    cudaDeviceProp prop{};
    (void)cudaGetDeviceProperties(&prop, g_device);
    std::printf("device %d: %s (sm_%d%d)\n", g_device, prop.name, prop.major, prop.minor);

    try {
        for (const unsigned bits : {rl::kPairBits, rl::kPair275Bits}) {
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
            if (run_bench) {
                if (shapes.empty()) shapes = {{2304, 5120}, {5120, 2304}};
                for (const auto& [r, c] : shapes) bench(r, c);
            }
        }
    } catch (const std::exception& e) {
        fail(std::string("unexpected exception: ") + e.what());
    }
    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("rot-lut325 / rot-lut275 CUDA coder: all checks passed\n");
    return 0;
}
