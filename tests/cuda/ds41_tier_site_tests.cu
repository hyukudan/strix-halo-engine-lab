// No model required. Two native-shape layers, distinct finite packed data,
// repeated IDs across rows, and fewer spare slots than cold demand.
#include "strix/cuda/ds41_hot_residency.hpp"
#include "strix/cuda/ds41_tier_site.hpp"

#include <strix_stream/ss.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <stdexcept>

namespace dc = strix::ds41::cuda;
namespace fs = std::filesystem;
namespace {
constexpr unsigned layers = 2, experts = 16, k = 6, max_rows = 6;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Fixture {
    fs::path path = fs::temp_directory_path() / ("tier-site-" + std::to_string(Clock::now().time_since_epoch().count()) + ".gguf");
    ~Fixture() { std::error_code ec; fs::remove(path, ec); }
    void write() const {
        std::ofstream out(path, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        const auto put = [&](auto value) { out.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
        out.write("GGUF", 4);
        put(3U);
        put(std::uint64_t{3 * layers});
        put(std::uint64_t{0});
        dc::MoeShape shape;
        std::uint64_t offset = 0;
        for (unsigned l = 0; l < layers; ++l) {
            for (const std::string part : {"gate", "up", "down"}) {
                const auto name = "blk." + std::to_string(l) + ".ffn_" + part + "_exps.weight";
                const bool down = part == "down";
                put(std::uint64_t{name.size()});
                out << name;
                put(3U);
                put(std::uint64_t{down ? shape.inter : shape.hidden});
                put(std::uint64_t{down ? shape.hidden : shape.inter});
                put(std::uint64_t{experts});
                put(down ? 10U : 16U);
                put(offset);
                offset += experts * (down ? shape.down_expert_bytes() : shape.gate_expert_bytes());
            }
        }
        while (static_cast<std::streamoff>(out.tellp()) % 32) out.put(0);
        std::minstd_rand rng(173);
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned p = 0; p < 3; ++p) {
                std::vector<std::uint8_t> unit(p == 2 ? shape.down_expert_bytes() : shape.gate_expert_bytes());
                for (unsigned e = 0; e < experts; ++e) {
                    for (auto& byte : unit) byte = static_cast<std::uint8_t>(rng());
                    for (std::size_t i = 0; i < unit.size(); i += p == 2 ? 84 : 66) {
                        if (p == 2) {
                            unit[i + 81] = 0x18;
                            unit[i + 83] = 0x18;
                        } else unit[i + 1] = 0x10;
                    }
                    out.write(reinterpret_cast<const char*>(unit.data()), static_cast<std::streamsize>(unit.size()));
                }
            }
        }
        out.close();
    }
};

struct Output {
    std::vector<float> raw, combined;
    void compare(const Output& other) const {
        const auto same = [](const auto& a, const auto& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        require(same(raw, other.raw), "raw contribution mismatch");
        require(same(combined, other.combined), "combined output mismatch");
    }
};

struct Window {
    dc::Stream stream;
    dc::A8Buffer input;
    dc::DeviceBuffer<std::uint32_t> ids;
    dc::DeviceBuffer<float> weights, shared, raw, combined;
    dc::DeviceBuffer<std::uint8_t> scratch;  // the caller-owned MoE layer workspace TierSite::enqueue borrows
    std::size_t scratch_bytes;
    unsigned hidden;
    explicit Window(const dc::MoeShape& shape)
        : scratch_bytes(dc::moe_layer_workspace_bytes(max_rows, shape)), hidden(shape.hidden) {
        const unsigned width = hidden;
        scratch.resize(scratch_bytes);
        input.resize(max_rows, width);
        std::vector<std::int8_t> codes(max_rows * width);
        for (std::size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<std::int8_t>(int(i % 23) - 11);
        input.codes.upload(codes);
        input.deltas.upload(std::vector<float>(codes.size() / 32, 0.03125F));
        input.sums.zero();
        std::vector<float> w(max_rows * k);
        for (unsigned i = 0; i < w.size(); ++i) w[i] = float(i + 1) / 37;
        weights.upload(w);
        shared.upload(std::vector<float>(codes.size(), 0.125F));
        raw.resize(layers * k * codes.size());
        combined.resize(layers * codes.size());
        ids.resize(max_rows * k);
    }

    void route(unsigned rows, unsigned hits) {
        std::vector<std::uint32_t> h;
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned i = 0; i < k; ++i) {
                const auto j = (i * 5 + r) % k;
                h.push_back((j < hits ? 0 : 8) + (j + r) % 8);
            }
        ids.upload(h);
    }

    void enqueue(dc::TierSite& site, unsigned rows, unsigned count = layers) {
        auto predict = [&](unsigned, unsigned, float*, std::uint32_t* pred, float*, cudaStream_t side) {
            STRIX_CUDA_CHECK(cudaMemcpyAsync(pred, ids.get(), rows * k * sizeof(unsigned), cudaMemcpyDeviceToDevice, side));
        };
        for (unsigned l = 0; l < count; ++l)
            site.enqueue(l, rows, std::span<std::uint8_t>(scratch.get(), scratch_bytes), input.view(), ids.get(), weights.get(), shared.get(), raw.get() + l * k * rows * hidden,
                         combined.get() + l * rows * hidden, {}, predict, stream.get());
    }
};

struct Graph {
    cudaGraphExec_t exec = nullptr;
    Graph(Window& w, dc::TierSite& site, unsigned rows) {
        STRIX_CUDA_CHECK(cudaStreamBeginCapture(w.stream.get(), cudaStreamCaptureModeThreadLocal));
        cudaGraph_t graph = nullptr;
        try { w.enqueue(site, rows); }
        catch (...) {
            (void)cudaStreamEndCapture(w.stream.get(), &graph);
            if (graph) (void)cudaGraphDestroy(graph);
            throw;
        }
        STRIX_CUDA_CHECK(cudaStreamEndCapture(w.stream.get(), &graph));
        const auto status = cudaGraphInstantiate(&exec, graph, 0);
        (void)cudaGraphDestroy(graph);
        STRIX_CUDA_CHECK(status);
    }
    ~Graph() { (void)cudaGraphExecDestroy(exec); }
};

Output run(Window& w, dc::TierSite& site, unsigned rows, unsigned hits, const Graph* graph, int timed = -1) {
    site.reset_cache();
    w.route(rows, hits);
    auto st = w.stream.get();
    STRIX_CUDA_CHECK(cudaMemsetAsync(w.raw.get(), 0xff, w.raw.size() * sizeof(float), st));
    w.stream.sync();
    const auto start = Clock::now();
    site.begin_token(st);
    try {
        if (graph) STRIX_CUDA_CHECK(cudaGraphLaunch(graph->exec, st));
        else w.enqueue(site, rows);
        site.finish_segments(st);
        w.stream.sync();
        site.end_token(rows);
    } catch (...) {
        site.abort_token();
        throw;
    }
    const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    const auto timeline = site.collect();
    const auto& stats = site.stats();
    require(!stats.device_timeouts, "device timeout");
    if (!hits) require(stats.misses && stats.ring, "missing bank pressure");
    if (hits == k) require(!stats.misses, "expected all hits");
    if (timed >= 0) {
        double wait = 0, ready = 0;
        for (const auto& l : timeline) {
            require(l.gpu_demand_wait_us >= 0 && l.export_to_ready_us >= 0, "missing wait timeline");
            wait += l.gpu_demand_wait_us;
            ready += l.export_to_ready_us;
        }
        std::printf("sample arm=%d rows=%u misses=%u disk=%llu step_us=%.3f wait_us=%.3f export_ready_us=%.3f\n",
                    timed, rows, stats.misses, static_cast<unsigned long long>(stats.disk_reads), us, wait, ready);
    }
    Output result{w.raw.download(layers * k * rows * w.hidden), w.combined.download(layers * rows * w.hidden)};
    require(std::all_of(result.raw.begin(), result.raw.end(), [](float f) { return std::isfinite(f); }), "unwritten raw slot");
    require(std::any_of(result.raw.begin(), result.raw.end(), [](float f) { return f != 0; }), "empty output");
    return result;
}

void exercise(Window& w, const dc::GgufExpertReader& reader, dc::TierSiteOptions opts, bool bench) {
    dc::TierSite base(reader, opts);
    opts.hits_first = true;
    dc::TierSite split(reader, opts);
    for (unsigned rows = 1; rows <= max_rows; ++rows) {
        const bool predict = rows % 2 == 0 && !bench;
        for (auto* site : {&base, &split}) site->set_predict(predict ? k : 0);
        w.route(rows, 3);
        // Warm both JIT/table paths before capture.
        const auto reference = run(w, base, rows, 3, nullptr);
        reference.compare(run(w, split, rows, 3, nullptr));
        Graph a(w, base, rows), b(w, split, rows);
        for (unsigned hits : {0U, 1U, 3U, 5U, 6U}) {
            const auto off = run(w, base, rows, hits, &a);
            off.compare(run(w, split, rows, hits, &b));
            if (!hits && opts.pinned_units < experts) {
                require(split.stats().disk_reads > 0, "FILE tier was not exercised");
                if (!bench && rows == max_rows) std::printf("%s\n", split.tier3_json().c_str());
            }
        }
        if (bench && (rows == 1 || rows == max_rows)) {
            for (int repeat = 0; repeat < 4; ++repeat)
                for (int arm : {0, 1, 1, 0})
                    reference.compare(run(w, arm ? split : base, rows, 3, arm ? &b : &a, arm));
        }
    }
    std::printf("EXACT pinned=%u v1b3=%d R=1..6 eager+replay, all/mixed, raw and combined\n", opts.pinned_units, opts.moe_v1b3);
    // Simulate a failure after the first export, without a final segment.
    split.begin_token(w.stream.get());
    w.enqueue(split, 1, 1);
    split.abort_token();
    try { split.begin_token(w.stream.get()); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("aborted site reused");
}
}  // namespace

int main(int argc, char** argv) try {
    const auto device = dc::select_device(0);
    std::printf("device %s sm_%d%d\n", device.name.c_str(), device.major, device.minor);
    Fixture fixture;
    fixture.write();
    dc::GgufExpertReader reader(fixture.path.string());
    Window w(reader.shape());
    dc::TierSiteOptions o;
    o.model = fixture.path.string();
    o.layers = layers;
    o.max_rows = max_rows;
    o.split = 5;
    o.slots = 18;
    o.spare_slots = o.spare_target = o.host_spares = 2;
    o.device_bytes = o.host_bytes = 2ULL << 30;
    o.disk_queue = dc::kDiskQueueAuto;
    o.disk_staging = 4;
    o.verify_hash = true;
    for (unsigned id = 0; id < 8; ++id)
        for (unsigned l = 0; l < layers; ++l) o.seed.push_back(l * experts + id);
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (!bench) {
        // A same-size replacement must fail even with unit verification off.
        Fixture replacement;
        std::ofstream(replacement.path, std::ios::binary).close();
        fs::resize_file(replacement.path, fs::file_size(fixture.path));
        auto wrong = o;
        wrong.verify_hash = false;
        wrong.model = replacement.path.string();
        if (auto status = strix::weight::open_source(o.model, wrong.source); !status)
            throw std::runtime_error(status.detail);
        bool refused = false;
        try { dc::TierSite site(reader, wrong); }
        catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("file identity") != std::string::npos;
            if (!refused) throw;
        }
        require(refused, "changed primary accepted");
    }
    o.moe_v1b3 = bench;
    exercise(w, reader, o, bench);
    o.pinned_units = 2;
    o.moe_v1b3 = true;
#ifdef SS_DG_DISK_QUEUE_ADAPT
    o.disk_queue_adapt = !bench;
#endif
#ifdef SS_DG_CLEAN_EVICT
    o.clean_evict = !bench;
#endif
#ifdef SS_DG_PF_REVERT
    o.revert_unused = !bench;
#endif
#ifdef SS_DG_BANK_KEEP
    o.bank_keep = bench ? 0 : 1;
#endif
    exercise(w, reader, o, bench);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "tier site test: %s\n", e.what());
    return 1;
}
