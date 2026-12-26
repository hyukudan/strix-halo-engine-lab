// cmake -S tools/bench/kv_virtual_runtime -B build-vkv
// cmake --build build-vkv --config Release
// kv_virtual_runtime_bench --kv-ram-gib 1 --kv-disk-dir <existing-directory>
#include "strix/serve/kv_virtual_runtime.hpp"
#include <cuda_runtime_api.h>
#include <chrono>
#include <cstdio>
#include <random>

namespace {
using Runtime = strix::serve::KvVirtualRuntime;
using Id = Runtime::Id;
using namespace strix::session;
constexpr Id winners = 8;
void cuda_check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
struct Device {
    std::byte* ptr{};
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    explicit Device(std::size_t n) { cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr), n)); }
    ~Device() { cudaFree(ptr); }
};
void check_partial(KvVirtualOptions opts) {
    opts.uma = true;
    opts.super_extent_bytes = 36864;
    auto pool = Runtime::bind(opts, {9, 4608, 2, 2, 3, false, false, 0, {}, {}});
    std::array<std::byte, 1152> row{};
    for (Id i = 0; i < 36; ++i) {
        row.fill(std::byte(i + 1));
        pool->append_provisional(row);
        pool->commit(i + 1);
        if (i % 4 != 3) continue;
        pool->evict_all();
        std::array<Id, 3> ids{i / 4, 0, i / 4};
        auto slots = pool->gather(ids);
        for (Id j = 0; j < ids.size(); ++j) {
            auto bytes = pool->resident(slots[j]);
            for (std::size_t k = 0; k < bytes.size(); ++k)
                if (bytes[k] != std::byte(ids[j] * 4 + k / row.size() + 1))
                    throw std::runtime_error("partial archive mismatch");
        }
    }
    if (pool->stats().l2 || !pool->stats().disk.read_bytes)
        throw std::runtime_error("UMA tier violation");
}
void pattern(std::span<std::byte> bytes, Id id) {
    for (auto& b : bytes) {
        id = id * 1664525u + 1013904223u;
        b = std::byte(id >> 24);
    }
}
enum class Mode { vram, exact, spill };
void run(KvVirtualOptions opts, Id tokens, Id width, Mode mode, Id steps) {
    const Id blocks = tokens / 4;
    const bool full = mode == Mode::vram;
    const bool spill = mode == Mode::spill;
    Device hot(std::size_t(full ? blocks : 64) * width), result(winners * width);
    auto upload = [&](Id slot, std::span<const std::byte> src) {
        cuda_check(cudaMemcpy(hot.ptr + std::size_t(slot) * width, src.data(), width, cudaMemcpyHostToDevice));
    };
    opts.super_extent_bytes = width * 8;
    // Force the zero-L2 policy for disk-only control, independent of GPU topology.
    opts.uma = spill;
    KvVirtualConfig config{blocks, width, 2, 64, winners, false, false, blocks / 4, {}, {}};
    auto runtime = full ? nullptr : Runtime::bind(opts, config, upload);
    if (!full && (!runtime || !runtime->stats().disk.direct))
        throw std::runtime_error("direct file I/O required");
    std::vector<std::byte> block(width), output(winners * width);
    if (runtime) {
        for (int i = 0; i < 4; ++i) runtime->append_provisional(std::span(block).first(width / 4));
        runtime->truncate(0);
        const Id zero = 0;
        bool refused = false;
        try { runtime->gather({&zero, 1}); }
        catch (const std::out_of_range&) { refused = true; }
        if (!refused) throw std::runtime_error("uncommitted winner");
    }
    for (Id id = 0; id < blocks; ++id) {
        pattern(block, id);
        if (full) upload(id, block);
        else {
            for (Id i = 0; i < 4; ++i)
                runtime->append_provisional(std::span(block).subspan(i * width / 4, width / 4));
            runtime->commit((id + 1) * 4);
        }
    }
    if (runtime) {
        runtime->flush();
        std::array<Id, 3> ids{blocks - 1, 0, blocks - 1};
        auto slots = runtime->gather(ids);
        if (slots[0] != slots[2]) throw std::runtime_error("duplicate winner");
    }
    cuda_check(cudaDeviceSynchronize());
    std::mt19937 rng(42);
    std::vector<double> times;
    Runtime::Stats start{};
    for (Id step = 0; step <= steps; ++step) {
        // Two repeated winners and six random IDs from disjoint stripes.
        std::array<Id, winners> ids{0, blocks - 1};
        for (Id i = 0; i < 6; ++i) {
            const Id stripe = (blocks - 2) / 6;
            ids[i + 2] = 1 + i * stripe + static_cast<Id>(rng() % stripe);
        }
        using Clock = std::chrono::steady_clock;
        auto t = Clock::now();
        if (spill) runtime->evict_all();
        std::span<const Id> slots = full ? std::span<const Id>(ids) : runtime->gather(ids);
        for (Id i = 0; i < winners; ++i)
            cuda_check(cudaMemcpy(result.ptr + i * width, hot.ptr + std::size_t(slots[i]) * width,
                                  width, cudaMemcpyDeviceToDevice));
        cuda_check(cudaDeviceSynchronize());
        double us = std::chrono::duration<double, std::micro>(Clock::now() - t).count();
        if (step) times.push_back(us);
        else if (runtime) start = runtime->stats();
        cuda_check(cudaMemcpy(output.data(), result.ptr, output.size(), cudaMemcpyDeviceToHost));
        for (Id i = 0; i < winners; ++i) {
            pattern(block, ids[i]);
            if (!std::equal(block.begin(), block.end(), output.begin() + i * width))
                throw std::runtime_error("GPU gather mismatch");
        }
    }
    std::ranges::sort(times);
    auto s = runtime ? runtime->stats() : Runtime::Stats{};
    const double scale = 100.0 / (steps * winners);
    std::printf("%u %u %s %.2f %.2f %.2f %.1f %.1f %.2f %.2f %llu\n", tokens, width * 8,
        full ? "VRAM" : spill ? "spill" : "EXACT", full ? 100.0 : scale * double(s.l1 - start.l1),
        scale * double(s.l2 - start.l2), scale * double(s.l3 - start.l3),
        double(s.published_bytes - start.published_bytes) / steps,
        double(s.disk.read_bytes - start.disk.read_bytes) / steps,
        times[(steps - 1) / 2], times[(steps * 99 - 1) / 100],
        static_cast<unsigned long long>(s.disk.written_bytes));
    std::fflush(stdout);
}
} // namespace

int main(int argc, char** argv) try {
    KvVirtualCli cli;
    bool smoke = false;
    for (int i = 1; i < argc; ++i) {
        if (cli.consume(argc, argv, i)) continue;
        if (std::string_view(argv[i]) == "--smoke") smoke = true;
        else throw std::invalid_argument("unknown option");
    }
    auto opts = parse_virtual_kv_options({}, cli);
    if (!opts.kv_ram_gib || opts.kv_disk_dir.empty())
        throw std::invalid_argument("supply --kv-ram-gib and --kv-disk-dir");
    if (Runtime::bind({}, {})) throw std::runtime_error("default enabled");
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, 0));
    check_partial(opts);
    std::printf("%s direct=1 steps=%u\ntokens extent mode L1%% L2%% L3%% H2D_B/step read_B/step p50_us p99_us setup_write_B\n",
                prop.name, smoke ? 4u : 256u);
    for (Id width : {4608u, 8192u})
        for (Id tokens = smoke ? 1024u : 131072u; tokens <= (smoke ? 1024u : 1048576u); tokens *= 2)
            for (auto mode : {Mode::vram, Mode::exact, Mode::spill})
                run(opts, tokens, width, mode, smoke ? 4u : 256u);
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
