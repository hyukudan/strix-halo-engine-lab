#pragma once
#include "strix/exec/gpu_rows.cuh"
#include "core/sha256.hpp"
#include <tierstream/recipes/moe_tiers.hpp>
#include <tierstream/residency_seed.hpp>
#include <fstream>
#ifdef _WIN32
#include <windows.h>
#endif

namespace strix::exec::gpu_rows {
inline void checked(ts_status status) {
    if (status != TS_OK)
        throw std::runtime_error("TierStream " + std::to_string(status) + " " + ts_last_error());
}

inline uint64_t available_host() {
#ifdef _WIN32
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (!GlobalMemoryStatusEx(&m))
        throw std::runtime_error("physical memory query");
    return m.ullAvailPhys;
#else
    std::ifstream in("/proc/meminfo");
    std::string key, rest;
    uint64_t kb;
    while (in >> key >> kb) {
        if (key == "MemAvailable:")
            return kb * 1024;
        std::getline(in, rest);
    }
    throw std::runtime_error("physical memory query");
#endif
}

inline uint64_t available_device() {
    size_t bytes, total;
#ifdef __HIPCC__
    check(hipMemGetInfo(&bytes, &total));
#else
    check(cudaMemGetInfo(&bytes, &total));
#endif
    return bytes;
}

// Resolve only after the DG wait. Stage one device unit for the existing
// contiguous MXFP4 kernels, preserving the original top-k reduction order.
static __global__ void stage_unit(ts_dg_device_view view, unsigned g, const unsigned *id,
                                  unsigned first, unsigned count, uint4 *dst) {
    if (*id - first >= count)
        return;
    auto slot = ts_dg_slot(&view, g, *id - first);
    auto part = view.parts[0];
    auto src = reinterpret_cast<const uint4 *>(static_cast<const Byte *>(part.base) + slot * part.stride);
    for (size_t j = blockIdx.x * blockDim.x + threadIdx.x; j < part.bytes / sizeof(uint4);
         j += gridDim.x * blockDim.x)
        dst[j] = src[j];
}

struct TierOptions {
    std::string dirs, seed, save;
    uint64_t pinned = TS_BUDGET_AUTO;
    bool explicit_ram = false;
};

struct TierSplit {
    size_t projection_cache, device_per_rank, host_per_rank;
};

// Reserve the trunk and the streaming workspace before planning the expert
// arena. UMA uses one physical pool for both device and host allocations.
inline TierSplit split_tiers(size_t vram, size_t ram, size_t state, size_t host_state,
                             size_t trunk, unsigned ranks, TierOptions &options) {
    auto device = std::min<uint64_t>(vram ? vram : SIZE_MAX, available_device());
    auto host = std::min<uint64_t>(ram ? ram : SIZE_MAX, available_host());
    if (!ranks || device <= state || host <= host_state)
        throw std::invalid_argument("insufficient memory for streaming");
    device -= state;
    host -= host_state;
#ifdef __HIPCC__
    if (host <= state)
        throw std::invalid_argument("insufficient UMA");
    device = std::min(device, host - state);
#endif
    options.explicit_ram = ram != 0;
    if (options.pinned != TS_BUDGET_AUTO)
        options.pinned /= ranks;
    auto cache = std::min<uint64_t>(trunk, device / 2);
    return {cache, (device - cache) / ranks, host / ranks};
}

// DG requires an explicit stream. Row kernels use the default stream.
// Join at the producer/consumer boundaries, including per-thread default streams.
struct GateStream {
#ifdef __HIPCC__
    hipStream_t stream{};
    GateStream() { check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking)); }
    ~GateStream() { (void)hipStreamDestroy(stream); }
    void join() { check(hipStreamSynchronize(stream)); }
    void join_rows() { check(hipStreamSynchronize(nullptr)); }
#else
    cudaStream_t stream{};
    GateStream() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~GateStream() { (void)cudaStreamDestroy(stream); }
    void join() { check(cudaStreamSynchronize(stream)); }
    void join_rows() { check(cudaStreamSynchronize(nullptr)); }
#endif
};

class GatedBank {
    GateStream gate;
    std::unique_ptr<ts_desc, decltype(&ts_desc_free)> desc{nullptr, ts_desc_free};
    std::unique_ptr<ts_plan, decltype(&ts_plan_free)> plan{nullptr, ts_plan_free};
    std::unique_ptr<ts_ctx, decltype(&ts_close)> ctx{nullptr, ts_close};
    ts_dg_device_view view{};
    tierstream::ResidencySeed seed;
    std::string save, dirs;
    unsigned first, units;
    std::vector<uint32_t> rows;
    std::unique_ptr<Buffer<unsigned>> local;
    int g = -1;

  public:
    template<class Planner>
    GatedBank(const std::string &path, const TierOptions &options, unsigned start, unsigned count,
              size_t bytes, Planner planner)
        : save(options.save), dirs(options.dirs), first(start), units(count) {
        ts_desc *d = nullptr;
        checked(ts_desc_from_file(path.c_str(), &d));
        desc.reset(d);
        rows.resize(ts_desc_n_layers(d));
        seed.sha256 = core::sha256_file_hex(path);
        seed.units.assign(rows.size(), units);
        if (!options.seed.empty()) {
            std::ifstream in(options.seed);
            seed = tierstream::read_residency_seed(in, seed.sha256, seed.units);
        }
        ts_budget budget{};
        ts_options opt{};
        ts_plan *p = nullptr;
        checked(planner(d, seed, budget, opt, &p));
        plan.reset(p);
        if (!dirs.empty())
            opt.weight_dirs = dirs.c_str();
        ts_ctx *c = nullptr;
        checked(ts_open(d, &budget, p, &opt, &c));
        ctx.reset(c);
        checked(ts_dg_get_device_view(c, &view));
        if (view.n_parts != 1 || view.parts[0].bytes != bytes || bytes % sizeof(uint4))
            throw std::runtime_error("invalid DG unit");
    }
    void begin(unsigned layer, const Buffer<unsigned> &ids, std::span<const unsigned> global) {
        auto c = ctx.get();
        g = ts_dg_gated_index(c, layer);
        if (g < 0 || layer >= rows.size())
            throw std::out_of_range("DG layer");
        auto routes = &ids;
        if (!global.empty()) {
            std::vector<unsigned> selected;
            for (auto id : global)
                if (id - first < units)
                    selected.push_back(id - first);
            if (selected.empty()) {
                g = -1;
                return;
            }
            local = std::make_unique<Buffer<unsigned>>(selected);
            routes = local.get();
        }
        gate.join_rows();
        rows[layer] = 1;
        checked(ts_begin(c, rows.data(), int(rows.size())));
        rows[layer] = 0;
        checked(ts_dg_enqueue_begin(c, gate.stream));
        checked(ts_dg_enqueue_export(c, g, reinterpret_cast<const int32_t *>(routes->p), routes->n, 0, gate.stream));
        checked(ts_dg_enqueue_wait(c, g, gate.stream));
        gate.join();
    }
    void stage(const unsigned *id, Byte *dst) {
        if (g >= 0)
            stage_unit<<<512, 256>>>(view, g, id, first, units, reinterpret_cast<uint4 *>(dst));
    }
    void end() {
        if (g < 0)
            return;
        gate.join_rows();
        checked(ts_dg_enqueue_end(ctx.get(), gate.stream));
        checked(ts_end(ctx.get()));
        local.reset();
    }
    uint64_t finish() {
        ts_dg_stats stats{};
        checked(ts_stats_dg(ctx.get(), &stats));
        if (!save.empty()) {
            std::vector<ts_dg_unit> keys(rows.size() * units);
            uint32_t n = 0;
            checked(ts_dg_seed_order(ctx.get(), keys.data(), keys.size(), &n));
            seed.hot.clear();
            seed.counts.clear();
            for (unsigned i = 0; i < n; ++i)
                seed.hot.push_back(keys.at(i).gated * units + keys[i].unit);
            std::ofstream out;
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out.open(save);
            tierstream::write_residency_seed(out, seed);
            out.close();
        }
        return stats.expert_d2h_bytes;
    }
};

struct GatedRow {
    std::vector<std::unique_ptr<GatedBank>> &banks;
    unsigned layer;
    Buffer<Byte> scratch;
    const unsigned *ids = nullptr;
    void begin(const Buffer<unsigned> &routes) {
        ids = routes.p;
        auto global = banks.size() > 1 ? routes.get() : std::vector<unsigned>{};
        for (auto &bank : banks)
            bank->begin(layer, routes, global);
    }
    std::span<const Byte> device(unsigned i) {
        for (auto &bank : banks)
            bank->stage(ids + i, scratch.p);
        return {scratch.p, scratch.n};
    }
    void end() {
        for (auto &bank : banks)
            bank->end();
    }
};
} // namespace strix::exec::gpu_rows
