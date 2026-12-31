#include "flash_fast.cuh"
#include "flash_fast_cuda.cuh"
#include "flash_limits.hpp"
#include "gguf_nano_adapter.cuh"
#include "nemochonk/reference.hpp"
#include "ragged_bank.cuh"
#include "strix/core/profile_name.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/gpu_rows.cuh"
#include "strix/pair/int8_g256_wire.hpp"
#ifndef __HIPCC__
#include "strix/exec/gpu_rows_screen.cuh"
#endif
#include "strix/serve/json.hpp"
#include "strix/spec/draft_budget.hpp"
#include "strix/tokenizer/tekken.hpp"
#ifdef STRIX_NEMOCHONK_VISION
#include "core/sha256.hpp"
#include "nemochonk/vision_adapter.hpp"
#include "strix/vision/encoder.hpp"
#ifdef STRIX_NEMOCHONK_VISION_CUDA
#include "strix/vision/encoder_cuda.hpp"
#endif
#include "strix/vision/image.hpp"
#include "strix/vision/lookup_weights.hpp"
#endif
#ifdef STRIX_ROW_TIERSTREAM
#include "nemochonk/tiers.hpp"
#endif
#ifdef STRIX_ROW_EP2
#include "core/sha256.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/dist/split_allreduce_hip.hpp"
#include "strix/exec/ep_rows.hpp"
#include "strix/pair/handshake_hip.hpp"
#endif
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#if !defined(_WIN32) && defined(STRIX_ROW_TIERSTREAM) && defined(STRIX_NANO_USE_CUBLAS)
#include <dlfcn.h>
#endif

namespace strix::nemochonk {
#if defined(STRIX_ROW_TIERSTREAM) && defined(STRIX_NANO_USE_CUBLAS)
namespace {
struct NvmlMemInfo {
    std::uint64_t total = 0;
    std::uint64_t free = 0;
    std::uint64_t used = 0;
};

// Best-effort runtime NVML physical VRAM query (by PCI bus ID), zero link dependency.
// Mirrors src/cuda/models/hy4/hy4_cuda_loader.cu for Windows WDDM where cudaMemGetInfo
// clamps its soft budget near ~80% of physical GDDR.
bool query_nvml_mem_info(int device_index, NvmlMemInfo &out) noexcept {
    char bus_id[64] = {};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device_index) != cudaSuccess || bus_id[0] == '\0')
        return false;
#if defined(_WIN32)
    HMODULE lib = ::LoadLibraryA("nvml.dll");
    if (!lib) return false;
    auto sym = [&](const char *name) -> void * { return reinterpret_cast<void *>(::GetProcAddress(lib, name)); };
    auto close_lib = [&]() noexcept { ::FreeLibrary(lib); };
#else
    void *lib = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return false;
    auto sym = [&](const char *name) -> void * { return ::dlsym(lib, name); };
    auto close_lib = [&]() noexcept { ::dlclose(lib); };
#endif
    using InitFn = int (*)();
    using ShutdownFn = int (*)();
    using HandleByPciFn = int (*)(const char *, void **);
    using MemInfoFn = int (*)(void *, NvmlMemInfo *);

    const auto init_fn = reinterpret_cast<InitFn>(sym("nvmlInit_v2"));
    const auto shutdown_fn = reinterpret_cast<ShutdownFn>(sym("nvmlShutdown"));
    const auto by_pci_fn = reinterpret_cast<HandleByPciFn>(sym("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto mem_info_fn = reinterpret_cast<MemInfoFn>(sym("nvmlDeviceGetMemoryInfo"));
    if (!init_fn || !shutdown_fn || !by_pci_fn || !mem_info_fn) {
        close_lib();
        return false;
    }
    if (init_fn() != 0) {
        close_lib();
        return false;
    }
    void *device = nullptr;
    const bool ok = (by_pci_fn(bus_id, &device) == 0 && device != nullptr && mem_info_fn(device, &out) == 0);
    (void)shutdown_fn();
    close_lib();
    return ok;
}
} // namespace
#endif
namespace gpu = exec::gpu_rows;
using Bytes = std::vector<std::uint8_t>;
using serve::Json;
const Json &field(const Json &j, const char *name) {
    auto p = j.find(name);
    if (!p)
        throw std::runtime_error(name);
    return *p;
}
Json load(const std::string &path) {
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error(path);
    return serve::parse_json_unique(std::string(std::istreambuf_iterator<char>(f), {}));
}
struct Runner : Reference {
    std::string pattern;
#ifdef STRIX_ROW_TIERSTREAM
#if __has_include(<tierstream/dg_matrix.h>)
    // Declared before `site` so dispatchers outlive ts_close().
    std::vector<std::unique_ptr<EarlyExpert::Dispatcher>> early_dispatchers;
#endif
    std::unique_ptr<gpu::GatedSite> site;
    std::vector<SpecDeferredAdmit> deferred_admits;
    // The banks this process holds. Empty without a site.
    std::span<const std::unique_ptr<gpu::GatedBank>> tiers() const {
        return site ? std::span<const std::unique_ptr<gpu::GatedBank>>(site->banks)
                    : std::span<const std::unique_ptr<gpu::GatedBank>>{};
    }
#else
    std::string dir;
#endif
    std::unique_ptr<ragged_bank::RaggedExpertBank> ragged;
    unsigned ts_slot_offset = 0;
    mutable gpu::NormWork norm_work;
    gpu::RouteWork work{contract.experts, contract.top_k, contract.latent, contract.hidden};
    attn::IndexerSharing ledger;
    std::map<unsigned, gpu::Recurrent<128, 64, 3, 4>> recurrent;
    std::map<unsigned, gpu::Cache> caches;
    gpu::Ids selected;
    std::ofstream trace;
    void record(Row row) {
        if (trace.is_open())
            trace.write(reinterpret_cast<const char *>(row.data()), row.size_bytes());
    }
    unsigned capacity;
    gpu::ProjectionStore projections{0, 0};
    gpu::Layout layout = gpu::Layout::planar;
    // Layer of each routed slot of the target.
    std::vector<unsigned> routed;
    // A held window keeps each expert of a layer's union on the device once,
    // without an export. Otherwise one export carries the rows of the window.
    bool hold = false, count_cold = false, stats = false;
    unsigned lookahead = 0;
    std::vector<unsigned> cold;
    std::vector<std::vector<std::uint8_t>> flags;
    std::uint64_t digest = 14695981039346656037ULL;
    void mark(Row hidden) {
        for (auto byte : std::as_bytes(hidden))
            digest = (digest ^ std::uint64_t(byte)) * 1099511628211ULL;
    }
#ifndef __HIPCC__
    std::unique_ptr<gpu::ScreenedHead> screen;
#endif
    // Every matrix the projection cache can admit. Embedding rows are read singly.
    size_t trunk() const {
        return w.matrix_bytes([](const std::string &name) { return name != "tok_embeddings.weight"; });
    }
    Runner(const std::string &root, unsigned cap)
        : Reference(root + "/consolidated.safetensors.index.json"), capacity(cap) {
        auto params = load(root + "/params.json");
        pattern = field(params, "hybrid_layer_pattern").as_string();
        if (pattern.size() != 92 || field(params, "dim").as_int() != D ||
            field(params, "vocab_size").as_int() != 262144)
            throw std::runtime_error("model geometry");
        std::string consumers(92, '-');
        for (unsigned i = 1; i < 92; i++)
            if (pattern[i] == 'E')
                consumers[i - 1] = 'E';
        ledger = attn::IndexerSharing::parse(field(field(params, "dsa"), "sharing").as_string(), consumers);
        if (ledger.full != 12 || ledger.shared != 24)
            throw std::runtime_error("sharing");
        for (unsigned i = 0; i + 1 < 92; i++)
            if (pattern[i] != 'E' && pattern[i + 1] == 'E')
                routed.push_back(i);
    }
    void validate(const std::string &path, unsigned units) {
        banks = 0;
        auto desc = load(path);
        if (field(desc, "engine").as_string() != "nemochonk")
            throw std::runtime_error("TierStream engine");
        const auto &layers = field(desc, "layers").as_array();
        if (layers.empty() || layers.size() > 37)
            throw std::runtime_error("TierStream slots");
        for (const auto &l : layers) {
            const auto &parts = field(l, "parts").as_array();
            // A rank takes its own descriptor or its slice of the complete one.
            auto held = field(l, "n_units").as_int();
            if (field(l, "index").as_int() != banks || (held != units && held != contract.experts) ||
                field(l, "top_k").as_int() != 10 || parts.size() != 1)
                throw std::runtime_error("TierStream layer");
            auto &part = parts[0];
            auto &fmt = field(part, "format").as_string();
            if (!banks && fmt == "x-nemochonk-mxfp4-b17")
                layout = gpu::Layout::b17;
            if (fmt !=
                    (layout == gpu::Layout::b17 ? "x-nemochonk-mxfp4-b17" : "x-nemochonk-mxfp4-e8m0") ||
                field(part, "stride").as_int() != block_bytes / 512 ||
                field(part, "bytes").as_int() != block_bytes / 512 ||
                field(part, "offset").as_int() != 0 || field(part, "source").as_int() != banks)
                throw std::runtime_error("TierStream expert layout");
            ++banks;
        }
    }
    unsigned banks = 0;
    void finish() {
#ifdef STRIX_ROW_TIERSTREAM
        {
            auto ts_banks = tiers();
            for (size_t b = 0; b < ts_banks.size() && b < deferred_admits.size(); ++b) {
                deferred_admits[b].discard(ts_banks[b]->context());
                deferred_admits[b].disable(ts_banks[b]->context());
                if (stats) {
                    const auto &ds = deferred_admits[b].stats();
                    if (ds.passes_committed || ds.passes_discarded)
                        std::cerr << "TierStream deferred admit bank " << b
                                  << " committed_passes " << ds.passes_committed
                                  << " discarded_passes " << ds.passes_discarded
                                  << " committed_units " << ds.units_committed
                                  << " rejected_only_units " << ds.units_rejected_only << "\n";
                }
            }
        }
        for (auto &bank : tiers()) {
            if (stats) {
                auto c = bank->counts();
                std::cerr << "TierStream tiers device " << c.device << " host " << c.host << " file " << c.file
                          << " overlap " << c.overlap << " disk-reads " << c.disk_reads << " held "
                          << c.held_units << " held-evicted " << c.held_evicted << " held-file-reads "
                          << c.held_file_reads << " held-writeback " << c.held_writeback_bytes
                          << " B landings " << c.landing_issued << " promoted " << c.landing_promoted << "\n";
            }
            std::cerr << "TierStream expert D2H " << bank->finish() << " B\n";
        }
        if (site && site->captured)
            std::cerr << "HIP hit graphs captured " << site->captured << " replayed " << site->replayed << "\n";
#endif
#ifndef __HIPCC__
        if (stats && screen)
            std::cerr << "screened head picks " << screen->picks << " fallbacks " << screen->fallbacks
                      << " candidates " << screen->candidates << " rows " << screen->row_count() << "\n";
#endif
    }
    Vec norm(const std::string &key, Row x, bool centered = false) const {
        auto gain = w.dense(key + ".weight", {x.size()});
        auto bias = centered ? w.dense(key + ".bias", {x.size()}) : Vec{};
        return gpu::norm(x, gain, bias, centered ? 1e-6f : 1e-5f, norm_work);
    }
    Vec mat(const std::string &key, Row x, unsigned n, float clamp = -1) {
        auto &t = w.require(key + ".weight", {n, x.size()});
        return projections.apply(key, t.payload, x, n, clamp);
    }
    Vec embed(unsigned id) { return w.embedding("tok_embeddings.weight", 262144, D, id); }
    Vec initial(unsigned id) {
        auto e = embed(id);
        Vec lanes;
        for (int i = 0; i < 3; i++)
            lanes.insert(lanes.end(), e.begin(), e.end());
        return lanes;
    }
    // keep >= 0 snapshots the state after this row of a speculative window.
    void gdp(unsigned layer, Vec &lanes, int keep = -1) {
        auto &state = recurrent.try_emplace(layer, 40).first->second;
        gdp_layer("layers." + std::to_string(layer) + ".", lanes, state,
                  [this](const std::string &k, Row x, unsigned n) { return mat(k, x, n); });
        if (keep >= 0)
            state.save(unsigned(keep));
    }
    void dense(unsigned layer, Vec &lanes) {
        auto p = "layers." + std::to_string(layer) + ".";
        auto x = norm(p + "ffn_norm", read(p + "ffn_connection.reader", lanes));
        write(p + "ffn_connection", lanes, mat(p + "ffn.ffn.w2", mat(p + "ffn.ffn.w1", x, 22528, 16), D));
    }
    // A raw checkpoint can serve cold routes when no packed bank was requested.
    Bytes raw(const std::string &p, unsigned id) {
        Bytes data(block_bytes / 512);
        size_t pos = 0;
        auto plane = [&](std::string name, unsigned rows, unsigned cols) {
            auto &t = w.require(p + "experts." + std::to_string(id) + "." + name, {rows, cols}, "U8");
            size_t n = rows * cols;
            weight::check_read(
                weight::read_slice(t.payload, std::as_writable_bytes(std::span(data).subspan(pos, n))));
            pos += n;
        };
        plane("w1.weight", 7168, 768);
        plane("w1.weight_scale", 7168, 48);
        plane("w2.weight", 1536, 3584);
        plane("w2.weight_scale", 1536, 224);
        return data;
    }
    Vec moe_row(const std::string &p, unsigned slot, Row x, Row shortcut) {
        Row routed = shortcut.empty() ? x : shortcut;
        auto z = mat(p + "routed_expert_down_proj", routed, 1536);
        if (ragged && ragged->is_compacted(slot)) {
            auto mixed = ragged->mixture_row(slot, mat(p + "gate", routed, 512),
                                             w.dense(p + "router_biases", {512}, "F32"), contract.top_k,
                                             contract.scale, z, contract.hidden, contract.clamp, layout, work);
            return combine(p, x, mixed);
        }
        auto mix = [&](auto &&fetch) {
            return gpu::mixture(mat(p + "gate", routed, 512), w.dense(p + "router_biases", {512}, "F32"),
                                contract.top_k, contract.scale, z, contract.hidden, contract.clamp, layout,
                                std::move(fetch), &work);
        };
        Vec mixed;
#ifdef STRIX_ROW_TIERSTREAM
        if (site && slot >= ts_slot_offset)
            mixed = mix(gpu::GatedRow{*site, slot - ts_slot_offset});
        else if (ragged) {
            std::vector<std::uint8_t> raw_e;
            mixed = mix([&](unsigned id) -> moe::latent::Bytes {
                ragged->read_raw_expert(slot, id, raw_e);
                return raw_e;
            });
        }
#else
        if (!dir.empty()) {
            if (slot >= banks)
                throw std::runtime_error("missing expert slot");
            weight::PlanarFile packed(dir + "/moe-" + (slot < 10 ? "0" : "") + std::to_string(slot) + ".bin",
                                      block_bytes);
            mixed = mix([&](unsigned id) {
                return packed.bytes().subspan(id * (block_bytes / 512), block_bytes / 512);
            });
        }
#endif
        else {
            Bytes cold;
            mixed = mix([&](unsigned id) -> moe::latent::Bytes {
                cold = raw(p, id);
                return cold;
            });
        }
        return combine(p, x, mixed);
    }
    Vec combine(const std::string &p, Row x, Row mixed) {
        auto out = mat(p + "routed_expert_up_proj", norm(p + "routed_expert_norm", mixed), D);
        auto shared = mat(p + "shared_experts.w2", mat(p + "shared_experts.w1", x, 7168, 16), D);
        for (unsigned i = 0; i < D; i++)
            out[i] += shared[i];
        return out;
    }
    static std::string prefix(unsigned layer) {
        return layer == 92 ? "mtp_layers.0." : "layers." + std::to_string(layer) + ".";
    }
    void add(unsigned layer, const std::string &name, Vec &lanes, const Vec &v) {
        if (layer != 92)
            write(prefix(layer) + name + "_connection", lanes, v);
        else
            for (unsigned i = 0; i < D; i++)
                lanes[i] += v[i];
    }
    Vec shortcut_of(unsigned layer, const Vec &lanes) {
        auto p = prefix(layer);
        return norm(p + "shortcut_moe_pre_norm", read(p + "shortcut_moe_reader", lanes));
    }
    // Attention half of a routed block. Returns the router's input.
    Vec attend(unsigned layer, Vec &lanes, int keep = -1) {
        bool draft = layer == 92;
        std::string p = prefix(layer);
        auto a = p + "attention.", idx = a + "indexer.";
        Vec shortcut;
        if (!draft)
            shortcut = shortcut_of(layer, lanes);
        // M+E slots have GDP projection shapes even though the next slot is routed.
        if (!draft && pattern[layer] == 'M')
            gdp(layer, lanes, keep);
        else {
            auto &cache = caches.try_emplace(layer, capacity, 256, 128, 2048, !draft).first->second;
            auto x =
                norm(p + "attention_norm", draft ? lanes : read(p + "attention_connection.reader", lanes));
            Vec key, iq, weights;
            {
                key = norm(idx + "k_norm", mat(idx + "wk", x, 128), true);
                iq = mat(idx + "wq_b", norm(idx + "q_input_norm", x, true), 1024);
                weights = mat(idx + "weights_proj", x, 8);
            }
            auto y = cache.step(mat(a + "wq", x, 8192), mat(a + "wk", x, 256), mat(a + "wv", x, 256), key, iq,
                                weights, selected);
            add(layer, "attention", lanes, mat(a + "wo", y, D));
        }
        if (!draft)
            record(lanes);
        return shortcut;
    }
    Vec ffn_input(unsigned layer, const Vec &lanes) {
        auto p = prefix(layer);
        return norm(p + "ffn_norm", layer == 92 ? lanes : read(p + "ffn_connection.reader", lanes));
    }
    void block(unsigned layer, unsigned slot, Vec &lanes) {
        auto shortcut = attend(layer, lanes);
        add(layer, "ffn", lanes, moe_row(prefix(layer), slot, ffn_input(layer, lanes), shortcut));
    }
    bool present(unsigned slot, unsigned id) const {
#ifdef STRIX_ROW_TIERSTREAM
        if (slot < ts_slot_offset)
            return true;
        const unsigned ts_slot = slot - ts_slot_offset;
        for (size_t b = 0; b < tiers().size() && b < flags.size(); ++b)
            if (tiers()[b]->present(flags[b], ts_slot, id))
                return true;
        return tiers().empty();
#else
        (void)slot, (void)id;
        return true;
#endif
    }
    double waited() const {
        double seconds = 0;
#ifdef STRIX_ROW_TIERSTREAM
        for (auto &bank : tiers())
            seconds += bank->wait_seconds();
#endif
        return seconds;
    }
#ifdef STRIX_ROW_TIERSTREAM
    // Route later slots on the lanes entering this one and start their file reads.
    void foresee(unsigned slot, std::span<const Vec> lanes) {
        const unsigned total_slots = ts_slot_offset + banks;
        for (unsigned ahead = 1; ahead <= lookahead && slot + ahead < routed.size() && slot + ahead < total_slots;
             ++ahead) {
            const unsigned target_slot = slot + ahead;
            if (target_slot < ts_slot_offset)
                continue;
            const unsigned ts_slot = target_slot - ts_slot_offset;
            auto p = prefix(routed[target_slot]);
            auto bias = w.dense(p + "router_biases", {512}, "F32");
            gpu::Ids ids;
            for (auto &row : lanes) {
                auto next = gpu::routes(mat(p + "gate", shortcut_of(routed[target_slot], row), 512), bias,
                                        contract.top_k)
                                .ids;
                ids.insert(ids.end(), next.begin(), next.end());
            }
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            for (auto &bank : tiers())
                bank->predict(ts_slot, ids);
        }
    }
#endif
    // Expert mixtures of several rows of one slot: one visit of the sorted union.
    std::vector<Vec> sweep(const std::string &p, unsigned slot, std::span<const gpu::Routing> routing,
                           std::span<const Vec> z) {
        if (count_cold)
            gpu::first_use_cold(routing, [&](unsigned id) { return present(slot, id); }, std::span(cold));
        if (ragged && ragged->is_compacted(slot)) {
            return ragged->mixture_sweep(slot, routing, z, contract.scale, contract.hidden, contract.clamp,
                                         layout);
        }
        auto run = [&](auto &&bank) {
            return gpu::mixture_sweep(routing, z, contract.scale, contract.hidden, contract.clamp, layout,
                                      bank);
        };
#ifdef STRIX_ROW_TIERSTREAM
        if (site && slot >= ts_slot_offset) {
            const unsigned ts_slot = slot - ts_slot_offset;
            gpu::GatedUnion bank{*site, ts_slot};
            gpu::Ids ids;
            if (!hold) {
                ids.reserve(routing.size() * contract.top_k);
                for (auto &row : routing)
                    ids.insert(ids.end(), row.ids.begin(), row.ids.end());
                bank.begin(ids, unsigned(routing.size()));
            }
            auto mixed = run(bank);
            if (bank.exported)
                bank.end();
            if (!hold) {
                auto ts_banks = tiers();
                for (size_t b = 0; b < ts_banks.size() && b < deferred_admits.size(); ++b) {
                    if (deferred_admits[b].active())
                        deferred_admits[b].record_layer(ts_banks[b]->gated_layer(ts_slot), ts_slot, ids.data(),
                                                        unsigned(routing.size()), contract.top_k);
                }
            }
            return mixed;
        }
#else
        if (!dir.empty()) {
            if (slot >= banks)
                throw std::runtime_error("missing expert slot");
            weight::PlanarFile packed(dir + "/moe-" + (slot < 10 ? "0" : "") + std::to_string(slot) + ".bin",
                                      block_bytes);
            return run([&](unsigned id) {
                return packed.bytes().subspan(id * (block_bytes / 512), block_bytes / 512);
            });
        }
#endif
        Bytes bytes;
        return run([&](unsigned id) -> std::span<const std::uint8_t> {
            bytes = raw(p, id);
            return bytes;
        });
    }
    void block_rows(unsigned layer, unsigned slot, std::vector<Vec> &lanes, bool speculative) {
        const auto p = prefix(layer);
        const size_t n = lanes.size();
#ifdef STRIX_ROW_TIERSTREAM
        if (lookahead && site)
            foresee(slot, lanes);
#endif
        std::vector<Vec> x(n), z(n);
        std::vector<gpu::Routing> routing(n);
        auto bias = w.dense(p + "router_biases", {512}, "F32");
        for (size_t r = 0; r < n; r++) {
            auto shortcut = attend(layer, lanes[r], speculative && r + 1 < n ? int(r) : -1);
            x[r] = ffn_input(layer, lanes[r]);
            z[r] = mat(p + "routed_expert_down_proj", shortcut, 1536);
            routing[r] = gpu::routes(mat(p + "gate", shortcut, 512), bias, contract.top_k);
        }
        auto mixed = sweep(p, slot, routing, z);
        for (size_t r = 0; r < n; r++)
            add(layer, "ffn", lanes[r], combine(p, x[r], mixed[r]));
    }
    // Layer-major rows. Each layer sees the rows in order, so every row equals
    // target() on the same inputs. A speculative window can be rolled back.
    std::vector<Vec> window(std::span<const unsigned> inputs, bool speculative) {
        std::vector<Vec> lanes;
        for (auto id : inputs)
            lanes.push_back(initial(id));
        const size_t n = lanes.size();
        cold.assign(n, 0);
#ifdef STRIX_ROW_TIERSTREAM
        if (site && !hold) {
            auto ts_banks = tiers();
            for (size_t b = 0; b < ts_banks.size() && b < deferred_admits.size(); ++b) {
                if (!deferred_admits[b].enabled())
                    continue;
                if (speculative && n > 1) {
                    if (count_cold && b < flags.size())
                        deferred_admits[b].begin(ts_banks[b]->context(), unsigned(n), flags[b]);
                    else
                        deferred_admits[b].begin(ts_banks[b]->context(), unsigned(n), ts_banks[b]->on_device());
                } else {
                    deferred_admits[b].disable(ts_banks[b]->context());
                }
            }
        }
#endif
        unsigned slot = 0;
        for (unsigned l = 0; l < 92; l++) {
            if (pattern[l] == 'E')
                continue;
            if (l + 1 < 92 && pattern[l + 1] == 'E')
                block_rows(l, slot++, lanes, speculative);
            else if (pattern[l] == 'M')
                for (size_t r = 0; r < n; r++)
                    gdp(l, lanes[r], speculative && r + 1 < n ? int(r) : -1);
            else if (pattern[l] == '-')
                for (auto &row : lanes)
                    dense(l, row);
            else
                throw std::runtime_error("slot");
        }
        for (auto &row : lanes)
            row = norm("norm", read("wide_residual_readout", row));
        return lanes;
    }
    // Keep the first rows of the last speculative window.
    void rollback(unsigned kept, unsigned total) {
#ifdef STRIX_ROW_TIERSTREAM
        if (site) {
            auto ts_banks = tiers();
            for (size_t b = 0; b < ts_banks.size() && b < deferred_admits.size(); ++b) {
                if (deferred_admits[b].active())
                    deferred_admits[b].commit(ts_banks[b]->context(), kept);
            }
        }
#endif
        if (!kept || kept >= total)
            return;
        for (auto &entry : recurrent)
            entry.second.restore(kept - 1);
        for (auto &entry : caches)
            if (entry.first != 92)
                entry.second.used -= total - kept;
    }
    Vec target(unsigned id) {
        auto lanes = initial(id);
        unsigned slot = 0;
        for (unsigned l = 0; l < 92; l++) {
            if (pattern[l] == 'E')
                continue;
            if (l + 1 < 92 && pattern[l + 1] == 'E')
                block(l, slot++, lanes);
            else if (pattern[l] == 'M')
                gdp(l, lanes);
            else if (pattern[l] == '-')
                dense(l, lanes);
            else
                throw std::runtime_error("slot");
            record(lanes);
        }
        auto hidden = norm("norm", read("wide_residual_readout", lanes));
        record(hidden);
        return hidden;
    }
    Vec draft(const Vec &h, unsigned id) {
        auto x = norm("mtp_norm_e", embed(id)), u = norm("mtp_norm_h", h);
        x.insert(x.end(), u.begin(), u.end());
        auto fused = mat("mtp_linear", x, D);
        block(92, 36, fused);
        return norm("mtp_norm", fused);
    }
    bool first_selection = false;
    unsigned select(Row x) { return pick(x).id; }
    // First maximum of the full head. The screened head returns the same row.
    gpu::Picked pick(Row x, bool confidence = false) {
#ifndef __HIPCC__
        if (screen && !first_selection && !trace.is_open()) {
            auto picked = screen->pick(x, confidence);
            if (picked.screened)
                return {picked.id, picked.confidence};
        }
#endif
        const bool weigh = first_selection || confidence;
        auto &tensor = w.require("output.weight", {262144, D});
        float peak = -std::numeric_limits<float>::infinity();
        unsigned best = 0;
        double mass = 0;
        constexpr unsigned tile = 4096;

        for (unsigned r = 0; r < 262144; r += tile) {
            auto logits = projections.apply("output", tensor.payload, x, tile, -1, r);
            record(logits);
            for (unsigned j = 0; j < tile; j++) {
                if (!std::isfinite(logits[j]))
                    throw std::runtime_error("nonfinite logits");
                if (logits[j] > peak) {
                    if (weigh)
                        mass *= std::exp(double(peak) - logits[j]);
                    peak = logits[j];
                    best = r + j;
                }
                if (weigh)
                    mass += std::exp(double(logits[j]) - peak);
            }
        }
        if (first_selection) {
            std::cerr << "first probability " << 1 / mass << "\n";
            first_selection = false;
        }
        return {best, weigh ? 1 / mass : 0};
    }
};
#ifdef STRIX_ROW_EP2
// A bare HOST:PORT is the TCP pair: rank 0 listens on PORT, rank 1 connects.
std::string pair_spec(const std::string &peer, unsigned rank) {
    try {
        (void)dist::parse_transport(peer, dist::pair_transport);
        return peer;
    } catch (const std::invalid_argument &) {
    }
    auto colon = peer.rfind(':');
    if (colon == std::string::npos || colon + 1 == peer.size())
        throw std::invalid_argument("--ep2-peer takes HOST:PORT or a pair transport");
    std::cerr << "WARNING: --ep2-peer " << peer
              << " is bare HOST:PORT and falls back to TCP (prefer usb4auto or an explicit transport spec)\n";
    return rank ? "tcp-connect:" + peer : "tcp-listen:" + peer.substr(colon + 1);
}
// Both ranks replay the same rows, so they must hold the same build, model,
// expert layout and request before the first routed row.
void agree(dist::Transport &link, unsigned rank, const Runner &model, const std::string &root,
           std::span<const unsigned> ids, std::array<std::uint64_t, 4> request) {
    try {
        auto hello = pair::native_hello(0x3243454eU, rank); // "NEC2"
        auto digest = core::sha256_file_hex(root + "/consolidated.safetensors.index.json");
        for (size_t i = 0; i < hello.model_sha256.size(); ++i)
            hello.model_sha256[i] = std::uint8_t(std::stoul(digest.substr(2 * i, 2), nullptr, 16));
        hello.context = model.capacity;
        hello.slots = hello.max_rows = 1;
        hello.contract = {dist::frame_checksum({reinterpret_cast<const std::uint8_t *>(ids.data()), ids.size_bytes()}),
                          ids.size(), request[0], request[1], request[2], request[3], model.banks,
                          std::uint64_t(model.layout), contract.experts, contract.top_k};
        constexpr std::array<std::string_view, 10> fields{
            "prompt IDs",     "prompt length",  "token count",  "draft depth",   "probe mode",
            "context reserve", "expert layers", "expert layout", "expert count", "routes per row"};
        (void)pair::exchange_hello(
            hello, [&](auto out, auto in) { link.exchange(out, in); }, fields);
    } catch (const std::exception &e) {
        link.abort_pair({rank, pair::FailureReason::protocol}, e.what());
        throw;
    }
}
#endif
} // namespace strix::nemochonk
int main(int argc, char **argv) try {
    using namespace strix;
    using namespace strix::nemochonk;
    if (gguf_nano::is_gguf_invocation(argc, argv)) {
#if defined(__HIPCC__) && defined(STRIX_ROW_EP2)
        struct NanoEp2State {
            dist::OpenedTransport opened;
            std::unique_ptr<flash_fast::PartialLink> plink;
            std::unique_ptr<dist::PairAbortOnUnwind> abort_guard;
            std::uint64_t direct_req = 1ULL;
        };
        auto ep_state = std::make_shared<NanoEp2State>();
        gguf_nano::Ep2Factory factory = [ep_state](unsigned rank, unsigned world, const std::string &peer,
                                                    unsigned timeout_s, std::size_t width) -> gguf_nano::Ep2Hooks {
            (void)world;
            dist::PairOptions wait;
            wait.timeout = std::chrono::seconds(timeout_s);
            wait.print_receipt = true;
            ep_state->opened = dist::open_pair(pair_spec(peer, rank), std::uint32_t(rank), wait);
            ep_state->plink = std::make_unique<flash_fast::PartialLink>(*ep_state->opened.host, rank, width);
            ep_state->abort_guard = std::make_unique<dist::PairAbortOnUnwind>(
                ep_state->opened.host.get(), std::uint32_t(rank));
            std::cerr << "Nano EP2 rank " << rank << " of 2 over " << ep_state->opened.host->name();
            if (ep_state->opened.direct)
                std::cerr << " + direct=" << ep_state->opened.direct->name()
                          << " (" << ep_state->opened.direct->rings() << " rings, cap "
                          << (ep_state->opened.direct->capacity() / 1024U) << " KiB)";
            std::cerr << "\n";
            gguf_nano::Ep2Hooks hooks;
            // Compact joins already pack on device. Keep the staged fallback FP32.
            ep_state->plink->set_batch_wire(pair::int8_g256_wire::WireFormat::fp32);
            hooks.agree = [ep_state, rank](const gguf_nano::EpPolicy& local) {
                gguf_nano::EpPolicy remote{};
                ep_state->opened.host->exchange(std::as_bytes(std::span(local)),
                                                std::as_writable_bytes(std::span(remote)));
                remote[1] ^= 1U; // The peer must have the complementary rank.
                if (local != remote) {
                    constexpr auto reason = "EP2 peers disagree on rank, layout, wire, transport, overlap or batch policy";
                    ep_state->opened.host->abort_pair({rank, pair::FailureReason::protocol}, reason);
                    throw pair::ProtocolError(reason);
                }
            };
            hooks.has_direct = (ep_state->opened.direct != nullptr && ep_state->opened.direct->capacity() > 0U);
            hooks.exchange_sum_f32 = [ep_state, width](std::span<const unsigned> r_ids, float *partial,
                                                       std::size_t n_floats) {
                if (n_floats == width) ep_state->plink->exchange_and_add(r_ids, partial);
                else ep_state->plink->exchange_and_add_batch(r_ids, partial, n_floats);
            };
            hooks.exchange_raw_u16 = [ep_state](std::span<const unsigned> r_ids, const std::uint16_t *tx_u16,
                                                std::uint16_t *rx_u16, std::size_t n_elems) {
                ep_state->plink->exchange_bf16_raw(r_ids, tx_u16, rx_u16, n_elems);
            };
            hooks.exchange_argmax = [ep_state](unsigned *ids, float *vals, unsigned n) {
                ep_state->plink->exchange_argmax_batch(ids, vals, n);
            };
            hooks.direct_exchange = [ep_state](hipStream_t stream, const std::byte *tx_bytes, std::byte *rx_bytes,
                                               std::size_t payload_bytes, unsigned layer,
                                               std::size_t next_payload_bytes, bool decode) -> bool {
                auto *direct = ep_state->opened.direct.get();
                if (!direct || direct->capacity() == 0U ||
                    (!decode && payload_bytes < gguf_nano::kDirectMinBytes)) return false;
                const std::size_t hint_next =
                    (next_payload_bytes >= gguf_nano::kDirectMinBytes) ? next_payload_bytes : 0U;
                const std::size_t cap = direct->capacity();
                const std::size_t max_chunk = (cap >= 4096U) ? (cap & ~std::size_t(4095U)) : cap;
                static const bool pipeline_pieces = [] {
                    const char *v = strix::envcfg::lookup_unrecorded("STRIX_NANO_PIPELINE_PIECES");
                    return v != nullptr && v[0] == '1' && v[1] == '\0';
                }();
                // Only backends that permit concurrent in-flight exchanges (e.g., RdmaGpuDirect) can
                // issue start(k+1) before finish(k). RDMA FIFO pipelining overlaps producer work and
                // send of piece k+1 with RX copy of piece k (the progress thread holds one job on the
                // wire). GpuDirectExchange enforces single-in-flight via started_
                // (src/dist_gpu_direct.cpp:419) and preposts piece k+1 via expect_next().
                const bool can_pipeline = pipeline_pieces && payload_bytes > max_chunk &&
                                          direct->name() == "rdma-gpu-direct";
                if (can_pipeline) {
                    std::size_t prev_off = 0;
                    bool have_prev = false;
                    for (std::size_t off = 0; off < payload_bytes; off += max_chunk) {
                        const std::size_t len = std::min(max_chunk, payload_bytes - off);
                        const std::size_t next_off = off + max_chunk;
                        if (next_off < payload_bytes)
                            direct->expect_next(std::min(max_chunk, payload_bytes - next_off), 0U);
                        else if (hint_next > 0U)
                            direct->expect_next(std::min(max_chunk, hint_next), 0U);
                        const dist::ExchangeIdentity eid{1ULL, ep_state->direct_req++, 0x4E393542U, layer};
                        direct->start(stream, tx_bytes + off, len, eid);
                        if (have_prev) direct->finish(stream, rx_bytes + prev_off);
                        prev_off = off;
                        have_prev = true;
                    }
                    if (have_prev) direct->finish(stream, rx_bytes + prev_off);
                } else {
                    for (std::size_t off = 0; off < payload_bytes; off += max_chunk) {
                        const std::size_t len = std::min(max_chunk, payload_bytes - off);
                        const std::size_t next_off = off + max_chunk;
                        if (next_off < payload_bytes)
                            direct->expect_next(std::min(max_chunk, payload_bytes - next_off), 0U);
                        else if (hint_next > 0U)
                            direct->expect_next(std::min(max_chunk, hint_next), 0U);
                        const dist::ExchangeIdentity eid{1ULL, ep_state->direct_req++, 0x4E393542U, layer};
                        direct->start(stream, tx_bytes + off, len, eid);
                        direct->finish(stream, rx_bytes + off);
                    }
                }
                return true;
            };
            hooks.direct_split_start = [ep_state](hipStream_t stream, const std::byte *tx_bytes, std::byte *rx_bytes,
                                                  std::size_t payload_bytes, unsigned layer,
                                                  std::size_t next_payload_bytes) -> gguf_nano::Ep2Hooks::SplitExchange {
                auto *direct = ep_state->opened.direct.get();
                if (!direct || direct->capacity() == 0U || payload_bytes < gguf_nano::kDirectMinBytes) return {};
                const std::size_t hint_next =
                    (next_payload_bytes >= gguf_nano::kDirectMinBytes) ? next_payload_bytes : 0U;
                const std::size_t max_chunk = dist::ring_max_chunk_bytes(direct->capacity());
                if (max_chunk == 0U) return {};
                auto make_id = [ep_state, layer]() {
                    return dist::ExchangeIdentity{1ULL, ep_state->direct_req++, 0x4E393542U, layer};
                };
                auto split = std::make_shared<decltype(dist::make_split_allreduce(
                    direct, stream, tx_bytes, rx_bytes, payload_bytes, max_chunk, hint_next, make_id))>(
                    dist::make_split_allreduce(
                        direct, stream, tx_bytes, rx_bytes, payload_bytes, max_chunk, hint_next, make_id));
                split->start();
                return gguf_nano::Ep2Hooks::SplitExchange{
                    [split]() { return split->has_more(); },
                    [split]() { return split->is_done(); },
                    [split]() { return split->advance(); },
                    [split]() { split->finish(); },
                };
            };
            hooks.split_first_chunk_bytes = [ep_state](std::size_t payload_bytes) -> std::size_t {
                auto *direct = ep_state->opened.direct.get();
                if (!direct || direct->capacity() == 0U || payload_bytes == 0U) return payload_bytes;
                const std::size_t max_chunk = dist::ring_max_chunk_bytes(direct->capacity());
                return dist::validate_next_ep_hint(payload_bytes, max_chunk, /*next_is_equal_split=*/true, 4U);
            };
            hooks.direct_quiesce = [ep_state](hipStream_t stream) {
                if (ep_state->opened.direct && ep_state->opened.direct->capacity() > 0U)
                    ep_state->opened.direct->quiesce(stream);
            };
            hooks.host_send = [ep_state](std::span<const std::byte> data) {
                ep_state->opened.host->send(data);
            };
            hooks.host_receive = [ep_state](std::span<std::byte> data) {
                ep_state->opened.host->receive(data);
            };
            hooks.host_abort = [ep_state](const std::string &why) {
                ep_state->opened.host->abort(why);
            };
            hooks.print_stats = [ep_state](std::ostream &os) {
                if (ep_state->plink)
                    os << "EP2 partial rounds " << ep_state->plink->rounds()
                       << " wire " << ep_state->plink->bytes() << " B\n";
                if (ep_state->opened.direct) {
                    const auto ds = ep_state->opened.direct->stats();
                    if (ds.exchanges > 0) {
                        std::ostringstream oss;
                        oss << std::fixed << std::setprecision(6)
                            << "usb4-gpu-direct: exchanges=" << ds.exchanges
                            << " tx=" << ds.bytes_tx << " B rx=" << ds.bytes_rx << " B"
                            << " producer_wait=" << ds.producer_wait << " s"
                            << " submit=" << ds.submit << " s"
                            << " rx_wait=" << ds.rx_wait << " s"
                            << " tx_tail=" << ds.tx_tail << " s"
                            << " completion_wait=" << ds.completion_wait << " s"
                            << " preposted=" << ds.preposted
                            << " prepost_misses=" << ds.prepost_misses
                            << " eagain_retries=" << std::uint64_t(ds.eagain_retries) << "\n";
                        os << oss.str();
                    }
                }
            };
            return hooks;
        };
        return gguf_nano::run_main(argc, argv, factory);
#else
        return gguf_nano::run_main(argc, argv);
#endif
    }
#ifdef STRIX_ROW_TIERSTREAM
    gpu::TierOptions options;
    strix::tier::Overrides policy_overrides;
    std::string capture_hint_prior_path;
#endif
    [[maybe_unused]] bool hit_graphs = false;
    int pair_rank = -1;
    std::string pair_peer;
    [[maybe_unused]] unsigned pair_wait = 180;
    std::string root, experts, prompt, probe, reasoning_effort = "high";
    std::vector<std::string> image_paths;
    std::string stream_out_path;
    bool stream_tokens = false;
    bool mtp_probe = false, chat = false, probability = false;
    bool use_ragged = false, no_ragged = false;
    unsigned ragged_layers = 16;
    bool use_fast = false, force_reference = false;
    std::string dense_fmt_str = "q8_0";
    std::string head_fmt_str = "auto";
    std::string rot_lut_dir;
    unsigned prefill_chunk = 512;
    bool prefill_chunk_set = false;
    unsigned prompt_tokens_repeat = 0;
    unsigned concurrency = 1;
    bool fast_hip_graphs = true;
    [[maybe_unused]] bool fast_hip_graphs_set = false;
    bool distinct_prompts = false;
    unsigned count = 1, depth = 3;
    bool depth_set = false;
    // Every schedule below keeps the tokens of the serial full-head path, so
    // each tier admits all of them. The tier only chooses the defaults.
    auto tier = profile::Name::turbo;
    bool serial = false, digest = false, stats = false, target_only = false;
    int screened = -1, dynamic = -1, ahead = -1;
    auto number = [](const std::string &value, unsigned long long low, unsigned long long high) {
        size_t used = 0;
        auto n = std::stoull(value, &used);
        if (used != value.size() || n < low || n > high)
            throw std::invalid_argument("invalid number " + value);
        return unsigned(n);
    };
    double ram = 0, vram = 0;
    auto budget = [](const std::string &value) {
        size_t used = 0;
        double gib = std::stod(value, &used);
        if (used != value.size() || !std::isfinite(gib) || gib <= 0 || gib >= double(SIZE_MAX) / (1ULL << 30))
            throw std::invalid_argument("invalid budget");
        return gib;
    };
    std::string trace_path;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--probability") {
            probability = true;
            continue;
        }
        if (arg == "--chat") {
            chat = true;
            continue;
        }
        if (arg == "--reasoning-effort") {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for --reasoning-effort");
            reasoning_effort = argv[++i];
            if (reasoning_effort != "low" && reasoning_effort != "medium" &&
                reasoning_effort != "high" && reasoning_effort != "max")
                throw std::invalid_argument("--reasoning-effort must be low, medium, high, or max");
            continue;
        }
        if (arg == "--stream") {
            stream_tokens = true;
            continue;
        }
        if (arg == "--stream-out") {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for --stream-out");
            stream_out_path = argv[++i];
            stream_tokens = true;
            continue;
        }
        if (arg == "--target-only") {
            target_only = true;
            continue;
        }
        if (arg == "--serial-rows" || arg == "--digest" || arg == "--stats") {
            (arg == "--serial-rows" ? serial : arg == "--digest" ? digest : stats) = true;
            continue;
        }
        if (arg == "--ragged-compact") {
            use_ragged = true;
            no_ragged = false;
            continue;
        }
        if (arg == "--no-ragged-compact") {
            use_ragged = false;
            no_ragged = true;
            continue;
        }
        if (arg == "--fast") {
            use_fast = true;
            continue;
        }
        if (arg == "--hip-graphs") {
            fast_hip_graphs = true;
            fast_hip_graphs_set = true;
            continue;
        }
        if (arg == "--no-hip-graphs") {
            fast_hip_graphs = false;
            fast_hip_graphs_set = true;
            continue;
        }
        if (arg == "--distinct-prompts") {
            distinct_prompts = true;
            continue;
        }
        if (arg == "--reference") {
            force_reference = true;
            continue;
        }
        if (arg == "--screened-lm-head" || arg == "--full-lm-head") {
            screened = arg == "--screened-lm-head";
            continue;
        }
        if (arg == "--mtp-dynamic" || arg == "--mtp-fixed") {
            dynamic = arg == "--mtp-dynamic";
            continue;
        }
#if defined(STRIX_ROW_TIERSTREAM)
        if (arg == "--winpf-enable") {
            policy_overrides.winpf.enable = true;
            continue;
        }
#ifdef __HIPCC__
        if (arg == "--hip-hit-graphs") {
            hit_graphs = true;
            continue;
        }
#endif
#endif
        if (++i == argc)
            throw std::runtime_error("missing value");
        std::string value = argv[i];
        if (arg == "--model")
            root = value;
        else if (arg == "--profile")
            tier = profile::parse(value);
        else if (arg == "--lookahead")
            ahead = int(number(value, 0, 2));
        else if (arg == "--mtp-max-drafts") {
            depth = number(value, 1, spec::DraftBudget::Cutter::max_rows - 1);
            depth_set = true;
        }
        else if (arg == "--experts-dir")
            experts = value;
        else if (arg == "--ragged-layers") {
            ragged_layers = number(value, 1, 37);
            use_ragged = true;
        } else if (arg == "--dense-fmt") {
            dense_fmt_str = value;
            use_fast = true;
        } else if (arg == "--head-fmt") {
            head_fmt_str = value;
            use_fast = true;
        } else if (arg == "--rot-lut-dir") {
            rot_lut_dir = value;
            use_fast = true;
        } else if (arg == "--prefill-chunk") {
            prefill_chunk = number(value, 1, flash_fast::max_prefill_chunk);
            prefill_chunk_set = true;
        } else if (arg == "--prompt-tokens") {
            prompt_tokens_repeat = number(value, 1, 65536);
        } else if (arg == "--concurrency") {
            concurrency = number(value, 1, 64);
            if (concurrency != 1U && concurrency != 2U && concurrency != 4U &&
                concurrency != 8U && concurrency != 16U && concurrency != 32U && concurrency != 64U)
                throw std::invalid_argument("--concurrency must be 1, 2, 4, 8, 16, 32, or 64");
        }
#ifdef STRIX_ROW_TIERSTREAM
        else if (arg == "--weight-dirs")
            options.dirs = value;
        else if (arg == "--max-pinned-gib")
            options.pinned = uint64_t(budget(value) * recipe::GiB);
        else if (arg == "--residency-seed") {
            options.seed = value;
            if (value == "auto") policy_overrides.seed = strix::tier::SeedMode::auto_;
            else if (value == "none") policy_overrides.seed = strix::tier::SeedMode::none;
        } else if (arg == "--residency-save")
            options.save = value;
        else if (arg == "--winpf-prior") {
            options.prior_path = value;
            policy_overrides.winpf.prior = value;
        } else if (arg == "--capture-hint-prior")
            capture_hint_prior_path = value;
        else if (arg == "--tier-clean-copies") {
            // Device experts that may keep a clean host copy. 0 keeps the tiers disjoint.
            options.clean_copies = int(number(value, 0, 4096));
            policy_overrides.clean_copies = unsigned(options.clean_copies);
        }
#endif
#ifdef STRIX_ROW_EP2
        else if (arg == "--ep2-rank") {
            if (value != "0" && value != "1")
                throw std::invalid_argument("--ep2-rank is 0 or 1");
            pair_rank = value[0] - '0';
        } else if (arg == "--ep2-peer")
            pair_peer = value;
        else if (arg == "--ep2-timeout") {
            size_t used = 0;
            auto n = std::stoull(value, &used);
            if (!n || n > 86400 || used != value.size())
                throw std::invalid_argument("invalid --ep2-timeout seconds");
            pair_wait = unsigned(n);
        }
#endif
        else if (arg == "--trace")
            trace_path = value;
        else if (arg == "--prompt")
            prompt = value;
        else if (arg == "--image")
            image_paths.push_back(value);
        else if (arg == "--probe" || arg == "--mtp-probe") {
            mtp_probe = arg == "--mtp-probe";
            probe = value;
        } else if (arg == "--tokens") {
            size_t used = 0;
            auto n = std::stoull(value, &used);
            if (!n || n > 1048576 || used != value.size())
                throw std::invalid_argument("invalid tokens");
            count = n;
        } else if (arg == "--vram-total-gib")
            vram = budget(value);
        else if (arg == "--ram-total-gib")
            ram = budget(value);
        else
            throw std::runtime_error(arg);
    }
    if (root.empty())
        throw std::runtime_error("required --model DIRECTORY");
    if (tier == profile::Name::quality)
        throw std::invalid_argument("--profile quality needs a loop section, which this model does not declare");
    if (target_only)
        depth = 0;
    const bool paired = pair_rank >= 0;
    if (paired != !pair_peer.empty())
        throw std::invalid_argument("--ep2-rank and --ep2-peer go together");
    // A trace or a probe records rows in token order. A rank of a pair launches
    // its own routes of a row and joins the peer's slots, and hit graphs replay
    // those row launches, so both keep token-major rows as well.
    serial = serial || !trace_path.empty() || !probe.empty() || paired || hit_graphs;
    const bool quick = tier != profile::Name::standard;
#ifdef __HIPCC__
    const bool allow_iu4_screen = quick && screened != 0 && trace_path.empty() && probe.empty();
    if (screened > 0)
        throw std::invalid_argument("--screened-lm-head is bound on CUDA only");
    screened = 0;
#else
    if (screened < 0)
        screened = quick;
#endif
    // Flash CUDA requires explicit --mtp-dynamic even under a quick profile.
    [[maybe_unused]] const bool flash_adaptive = dynamic > 0 && !serial;
    if (dynamic < 0)
        dynamic = quick;
    if (ahead < 0)
        ahead = tier == profile::Name::turbo ? 2 : quick;
    if (serial)
        dynamic = ahead = 0;
    // A trace records every logit, and a probe selects nothing.
    if (!trace_path.empty() || !probe.empty())
        screened = 0;
    tokenizer::Tekken tok(root + "/tekken.json");
    static const std::array<std::string, 8> kDistinctPool = {
        "The capital of France is",
        "def fib(n):\n    if n <= 1:\n        return n\n    return",
        "Explain quantum entanglement in one concise paragraph:",
        "SELECT department, COUNT(*) FROM employees GROUP BY",
        "The difference between TCP and UDP is that",
        "Write a haiku about a mountain stream in winter:",
        "The Roman Empire fell in 476 AD primarily because",
        "Photosynthesis converts sunlight, water, and carbon dioxide into",
    };
    auto ids = chat ? tok.chat(prompt, reasoning_effort) : tok.encode(prompt);
    if (!chat)
        ids.insert(ids.begin(), tok.special("<s>"));
    if (prompt_tokens_repeat > 0) {
        std::vector<unsigned> base = ids.size() > 1 ? std::vector<unsigned>(ids.begin() + 1, ids.end()) : ids;
        if (base.empty()) base.push_back(1U);
        ids.resize(1);
        while (ids.size() < prompt_tokens_repeat) {
            for (unsigned t : base) {
                if (ids.size() >= prompt_tokens_repeat) break;
                ids.push_back(t);
            }
        }
    }
    size_t max_prompt_len = ids.size();
#ifdef STRIX_NEMOCHONK_VISION
    if (!image_paths.empty()) {
        std::ifstream pf(root + "/params.json");
        if (!pf) throw std::runtime_error("vision: cannot open params.json");
        const VisionConfig vcfg = parse_vision_config(std::string(std::istreambuf_iterator<char>(pf), {}));
        const size_t max_side_cells = std::size_t{vcfg.max_image_size / vcfg.cell()};
        // Reserve room for every merged image token plus one break/end token per row.
        max_prompt_len += image_paths.size() * (vcfg.max_grid_tokens() + max_side_cells);
    }
#endif
    if (distinct_prompts && concurrency > 1U) {
        for (unsigned c = 1U; c < concurrency; ++c) {
            const std::string &dp = kDistinctPool[c % kDistinctPool.size()];
            auto dids = chat ? tok.chat(dp, reasoning_effort) : tok.encode(dp);
            if (!chat) dids.insert(dids.begin(), tok.special("<s>"));
            if (dids.size() > max_prompt_len) max_prompt_len = dids.size();
        }
    }
    const unsigned requested_mtp_k = (!target_only && depth_set) ? depth : 0U;
    unsigned mtp_kv_spare = std::min(requested_mtp_k, 3U);
    bool budget_mtp = depth != 0U;
#ifdef __HIPCC__
    const bool use_multislot = concurrency > 1U;
    const unsigned max_k = concurrency == 1U ? 3U : concurrency == 2U ? 2U : concurrency == 4U ? 1U : 0U;
    const unsigned eff_mtp_k = std::min(requested_mtp_k, max_k);
    if (use_fast && !force_reference) {
        mtp_kv_spare = eff_mtp_k;
        budget_mtp = eff_mtp_k != 0U;
    }
#endif
    size_t cap = max_prompt_len + size_t(count) + mtp_kv_spare;
    if (!probe.empty())
        cap = mtp_probe ? 3 : 2;
    constexpr size_t gib = 1ULL << 30;
    // Leave space for streamed matrices, recurrent state, workspaces and metadata.
    size_t state = gib + cap * (12 * 660 + (budget_mtp ? 2180 : 0));
#ifndef __HIPCC__
    if (screened && probe.empty())
        state += gpu::ScreenedHead::device_bytes(262144, D, core::screened_head_plan::plane_bits());
#endif
    if (cap > 1048576 || (ram && ram < 2) || (vram && vram * gib < state))
        throw std::runtime_error("context or streaming budget");
    size_t device = vram ? size_t(vram * gib) - state : 0;
    size_t host = ram ? size_t(ram * gib) - 2 * gib : 0;
    auto descriptor = [](std::string path) {
        return std::filesystem::is_directory(path) ? path + "/desc.json" : path;
    };
#ifdef STRIX_ROW_TIERSTREAM
    if (!capture_hint_prior_path.empty()) {
#if !defined(__HIPCC__) && defined(STRIX_NANO_USE_CUBLAS)
        if (!use_fast || force_reference) {
            throw std::invalid_argument(
                "--capture-hint-prior requires --fast CUDA execution (unsupported in --reference or non-fast Runner)");
        }
#else
        throw std::invalid_argument(
            "--capture-hint-prior is only supported on CUDA --fast execution (unsupported on this build)");
#endif
    }
#endif
#ifdef __HIPCC__
    if (use_fast && !force_reference) {
        if (!prefill_chunk_set) prefill_chunk = 2048;
        if (experts.empty())
            throw std::invalid_argument("--fast requires --experts-dir");
        if (!probe.empty() || !trace_path.empty())
            throw std::invalid_argument("--fast does not support --probe or --trace (use --reference)");
        const auto desc_path = descriptor(experts);
        auto desc_doc = load(desc_path);
        const auto &sources = field(desc_doc, "sources").as_array();
        std::vector<std::string> layer_paths;
        layer_paths.reserve(sources.size());
        for (const auto &src : sources)
            layer_paths.push_back(field(src, "path").as_string());
        auto params = load(root + "/params.json");
        const std::string pat = field(params, "hybrid_layer_pattern").as_string();
        if (pat.size() != 92)
            throw std::runtime_error("flash_fast: invalid hybrid_layer_pattern");
        const unsigned world = paired ? 2U : 1U;
        const unsigned rank = paired ? unsigned(pair_rank) : 0U;
        if (!use_ragged && !no_ragged && (world == 1U || (vram > 0.0 && vram < 100.0))) {
            std::cerr << "flash_fast: note: memory budget may benefit from --ragged-compact"
                      << " (layers=" << ragged_layers
                      << "); keeping opt-in because compact W2 changes reduction order\n";
        }
        const unsigned rl = use_ragged ? ragged_layers : 0U;
        const auto dfmt = flash_fast::parse_dense_format(dense_fmt_str);
        const auto hfmt = flash_fast::parse_head_format(head_fmt_str, dfmt);

        if (eff_mtp_k != requested_mtp_k) {
            std::cerr << "flash_fast: clamping MTP K from requested " << requested_mtp_k
                      << " to effective " << eff_mtp_k
                      << " for concurrency=" << concurrency << "\n";
        }
        if (concurrency > flash_fast::FlashFastRunner::max_supported_bm()) {
            throw std::invalid_argument(
                "--concurrency " + std::to_string(concurrency) +
                " exceeds current FlashFastRunner kernel BM limit (" +
                std::to_string(flash_fast::FlashFastRunner::max_supported_bm()) +
                "); merge the WMMA/BM>8 kernel branch to raise it");
        }
        const bool replace_rot_lut = strix::envcfg::flag("STRIX_F422_ROTLUT_REPLACE", false, strix::EnvFlagMatch::exact);
        if (replace_rot_lut && rot_lut_dir.empty())
            throw std::invalid_argument("STRIX_F422_ROTLUT_REPLACE=1 requires --rot-lut-dir");
        if (replace_rot_lut && (use_multislot || eff_mtp_k))
            throw std::invalid_argument("STRIX_F422_ROTLUT_REPLACE=1 requires --target-only --concurrency 1 "
                                        "for single-token execution. Disable replacement for batched verify/decode.");
        using FastClock = std::chrono::steady_clock;
        const auto load_t0 = FastClock::now();
        flash_fast::FlashFastRunner fast_model(root, layer_paths, rl, dfmt, hfmt, fast_hip_graphs,
                                               unsigned(cap), rank, world, pat, eff_mtp_k, allow_iu4_screen);
        if (!rot_lut_dir.empty()) {
            std::vector<std::string> rot_lut_paths;
            rot_lut_paths.reserve(36U);
            for (unsigned s = 0U; s < 36U; ++s) {
                char name[32];
                std::snprintf(name, sizeof(name), "moe-%02u.rotlut", s);
                rot_lut_paths.push_back((std::filesystem::path(rot_lut_dir) / name).string());
            }
            fast_model.load_rot_lut_experts(rot_lut_paths, flash_fast::kTopK, replace_rot_lut);
        }

#ifdef STRIX_ROW_EP2
        dist::OpenedTransport opened;
        std::unique_ptr<dist::PairAbortOnUnwind> abort_on_failure;
        std::unique_ptr<flash_fast::PartialLink> plink;
        if (paired) {
            dist::PairOptions wait;
            wait.timeout = std::chrono::seconds(pair_wait);
            wait.print_receipt = true;
            opened = dist::open_pair(pair_spec(pair_peer, rank), std::uint32_t(rank), wait);
            abort_on_failure = std::make_unique<dist::PairAbortOnUnwind>(opened.host.get(), std::uint32_t(rank));

            // Symmetric startup capability & decode-wire negotiation (min(mine, peer) so ranks never mismatch).
            const auto req_decode_wire = fast_model.decode_wire_format();
            // Bits 0-1 encode the decode wire. Q8 batching changes winner frame row counts.
            constexpr std::uint32_t q8_head_batch_bit = 1U << 2;
            std::array<std::uint32_t, 4> my_caps{
                // Replacement uses token exchanges even for long prompts. Reject mixed peers.
                replace_rot_lut ? 0x52323446U : 0x32323446U, // "F42R" or "F422"
                rank,
                pair::int8_g256_wire::encode_decode_compact_wire(req_decode_wire) |
                    (fast_model.q8_head_batch_enabled() ? q8_head_batch_bit : 0U),
                fast_model.has_shard_screen() ? 1U : 0U,
            };
            std::array<std::uint32_t, 4> peer_caps{};
            opened.host->exchange(std::as_bytes(std::span(my_caps)),
                                  std::as_writable_bytes(std::span(peer_caps)));
            if (peer_caps[0] != my_caps[0] || peer_caps[1] > 1U || peer_caps[1] == rank) {
                opened.host->abort_pair({rank, pair::FailureReason::protocol},
                                        "flash_fast pair capability handshake mismatch");
                throw pair::ProtocolError("flash_fast pair capability mismatch. Check ranks and match STRIX_F422_ROTLUT_REPLACE on both peers.");
            }
            if ((my_caps[2] ^ peer_caps[2]) & q8_head_batch_bit) {
                const std::string msg =
                    "flash_fast: Q8 head batching mismatch; check that STRIX_F422_Q8_HEAD_BATCH, --head-fmt and build version match on both ranks";
                opened.host->abort_pair({rank, pair::FailureReason::protocol}, msg);
                throw pair::ProtocolError(msg);
            }
            std::uint64_t prompt_hash = 14695981039346656037ULL;
            for (const auto id : ids) prompt_hash = (prompt_hash ^ id) * 1099511628211ULL;
            const std::array<std::uint64_t, 8> config{
                eff_mtp_k, fast_model.has_mtp(), concurrency, prompt_hash, ids.size(), count,
                prefill_chunk, use_multislot && distinct_prompts};
            std::array<std::uint64_t, 8> peer_config{};
            opened.host->exchange(std::as_bytes(std::span(config)),
                                  std::as_writable_bytes(std::span(peer_config)));
            if (config != peer_config)
                throw pair::ProtocolError("flash_fast pair mismatch in MTP, concurrency, prompt, max tokens or prefill chunk");

            const auto peer_decode_wire = pair::int8_g256_wire::decode_decode_compact_wire(peer_caps[2] & 3U);
            const auto agreed_decode_wire =
                pair::int8_g256_wire::negotiate_decode_compact_wire(req_decode_wire, peer_decode_wire);
            fast_model.set_decode_wire_format(agreed_decode_wire);

            plink = std::make_unique<flash_fast::PartialLink>(*opened.host, rank, flash_fast::kLatent);
            plink->set_batch_wire(agreed_decode_wire);
            fast_model.set_direct_exchange(opened.direct.get());
            // Both peers must agree on binary64 winner frames before either screens.
            if (my_caps[3] == 1U && peer_caps[3] == 1U)
                fast_model.set_screen_reduce([&](core::screen_head_iu4::ShardWinner *winners, unsigned n) {
                    plink->exchange_screen_batch(winners, n);
                });
            fast_model.set_argmax_reduce([&](unsigned *ids, float *vals, unsigned n) {
                if (plink) plink->exchange_argmax_batch(ids, vals, n);
            });
            fast_model.set_tp_reduce([&](float *buf, std::size_t n_floats) {
                if (plink) plink->exchange_and_add_batch(std::span<const unsigned>{}, buf, n_floats);
            });
            fast_model.set_tp_moe_sh_reduce([&](std::span<const unsigned> r_ids, float *buf, std::size_t n_floats) {
                if (plink) plink->exchange_and_add_batch(r_ids, buf, n_floats);
            });
            fast_model.set_bf16_exchange(
                [&](std::span<const unsigned> r_ids, const std::uint16_t *tx_bf16,
                    std::uint16_t *rx_bf16, std::size_t n_elems, const unsigned* route_tag) {
                    if (plink) plink->exchange_bf16_raw(r_ids, tx_bf16, rx_bf16, n_elems, route_tag);
                });
            std::cerr << "TP2+EP2 fast rank " << rank << " of 2 over " << opened.host->name();
            if (opened.direct)
                std::cerr << " + direct=" << opened.direct->name()
                          << " (" << opened.direct->rings() << " rings, cap "
                          << (opened.direct->capacity() / (1024U * 1024U)) << " MiB)";
            std::cerr << ", decode_wire=" << pair::int8_g256_wire::wire_format_name(agreed_decode_wire);
            if (agreed_decode_wire != req_decode_wire) {
                std::cerr << " (downgraded from "
                          << pair::int8_g256_wire::wire_format_name(req_decode_wire)
                          << " to match peer)";
            }
            std::cerr << ", experts " << rank * 256U << ".." << rank * 256U + 255U << "\n";
        }
        if (plink) {
            const std::uint64_t local_sh_cfg = fast_model.shared_expert_config_word();
            const std::uint64_t peer_sh_cfg = plink->exchange_config_word(local_sh_cfg);
            if (!strix::moe::shared_expert_config_matches(local_sh_cfg, peer_sh_cfg)) {
                const std::string msg =
                    std::string("flash_fast: rank peer config mismatch (shared_expert placement: local=") +
                    strix::moe::shared_expert_placement_name(
                        strix::moe::shared_expert_placement_from_config_word(local_sh_cfg)) +
                    ", peer=" +
                    strix::moe::shared_expert_placement_name(
                        strix::moe::shared_expert_placement_from_config_word(peer_sh_cfg)) +
                    "; ensure STRIX_F422_REPLICATE_SHARED matches on both ranks)";
                opened.host->abort_pair({rank, pair::FailureReason::protocol}, msg);
                throw pair::ProtocolError(msg);
            }
        }
        auto exchange_fn = [&](std::span<const unsigned> r_ids, float *partial) {
            if (plink) plink->exchange_and_add(r_ids, partial);
        };
        auto exchange_batch_fn = [&](std::span<const unsigned> r_ids, float *partial, std::size_t n_floats) {
            if (!plink) return;
            constexpr std::size_t kBf16Tag = std::size_t(1) << 63;
            if (n_floats & kBf16Tag) {
                plink->exchange_bf16_raw(r_ids,
                                         reinterpret_cast<const std::uint16_t *>(partial),
                                         fast_model.pf_ep_rx_bf16_ptr(),
                                         n_floats & ~kBf16Tag);
            } else {
                plink->exchange_and_add_batch(r_ids, partial, n_floats);
            }
        };
#else
        auto exchange_fn = [&](std::span<const unsigned>, float *) {};
        auto exchange_batch_fn = [&](std::span<const unsigned>, float *, std::size_t) {};
#endif
        const double load_sec = std::chrono::duration<double>(FastClock::now() - load_t0).count();
        const unsigned stop = tok.special("</s>");

        // Optional multimodal image input: rank 0 runs the shared vision encoder + projector and
        // broadcasts the projected BF16 rows + merged grid to rank 1 so both ranks splice identical
        // tokens and rows without rank mismatch.
        std::vector<std::uint16_t> vision_rows_bf16;
        if (!image_paths.empty()) {
            if (image_paths.size() > 1U)
                throw std::invalid_argument("HIP path currently supports 1 --image (multi-image is wired on CUDA)");
            const std::string &image_path = image_paths.front();
#ifdef STRIX_NEMOCHONK_VISION
            std::array<std::uint32_t, 4> vis_hdr{};  // {rows, width, grid_h, grid_w}
            VisionConfig vcfg;
            {
                std::ifstream pf(root + "/params.json");
                if (!pf) throw std::runtime_error("vision: cannot open params.json");
                vcfg = parse_vision_config(std::string(std::istreambuf_iterator<char>(pf), {}));
            }
            if (rank == 0U) {
                std::ifstream imf(image_path, std::ios::binary);
                if (!imf) throw std::runtime_error("vision: cannot open --image " + image_path);
                std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(imf)), {});
                const auto img = vision::decode(bytes);

                weight::TensorLookup lookup;
                const auto st = open_vision_lookup(root, vcfg, lookup);
                if (!st) throw std::runtime_error("vision: " + st.detail);
                vision::LookupWeights wsrc(lookup);

                const std::string digest = core::sha256_hex(bytes.data(), bytes.size());
                VisionAdapter adapter(vcfg, digest);
                vision::EncoderWeights ew;
                adapter.bind(wsrc, ew);
                const vision::PatchGrid grid = adapter.patches(img);
                const vision::EncoderConfig ecfg = adapter.config();
                const vision::PositionInputs pos = adapter.positions(ecfg, ew, grid);
#ifdef STRIX_NEMOCHONK_VISION_HIP
                std::string why;
                if (!vision::hip_supported(ecfg, &why))
                    throw std::runtime_error("vision: HIP encoder does not support tower config: " + why);
                const auto vis_t0 = FastClock::now();
                vision::Encoder enc(ecfg);
                enc.load(ew);
                const auto vis_t1 = FastClock::now();
                vision::EncoderOutput hidden = enc.encode(grid, pos);
                const auto vis_t2 = FastClock::now();
                vision::ProjectedRows proj;
                adapter.project(hidden, grid, enc, proj);
                const auto vis_t3 = FastClock::now();
                const double vis_load_ms = std::chrono::duration<double, std::milli>(vis_t1 - vis_t0).count();
                const double vis_enc_ms = std::chrono::duration<double, std::milli>(vis_t2 - vis_t1).count();
                const double vis_proj_ms = std::chrono::duration<double, std::milli>(vis_t3 - vis_t2).count();
                std::cerr << "vision: HIP load " << vis_load_ms << " ms, encode " << vis_enc_ms
                          << " ms, project " << vis_proj_ms << " ms (total "
                          << (vis_load_ms + vis_enc_ms + vis_proj_ms) << " ms)\n";
#else
                throw std::runtime_error("vision: HIP vision encoder required (build with -DSTRIX_NEMOCHONK_HIP=ON -DSTRIX_NEMOCHONK_VISION=ON)");
#endif
                const vision::SpanLayout lay = adapter.layout(grid);
                vision_rows_bf16 = std::move(proj.bf16);
                vis_hdr = {proj.rows, proj.width, lay.grid_h, lay.grid_w};
                std::cerr << "vision: encoded " << image_path << " -> grid " << lay.grid_h << "x" << lay.grid_w
                          << " (" << proj.rows << " rows x " << proj.width << " BF16, identity="
                          << adapter.identity() << ")\n";
            }
#ifdef STRIX_ROW_EP2
            if (paired) {
                if (rank == 0U) {
                    opened.host->send(std::as_bytes(std::span(vis_hdr)));
                    opened.host->send(std::as_bytes(std::span(vision_rows_bf16)));
                } else {
                    opened.host->receive(std::as_writable_bytes(std::span(vis_hdr)));
                    vision_rows_bf16.resize(std::size_t{vis_hdr[0]} * vis_hdr[1]);
                    opened.host->receive(std::as_writable_bytes(std::span(vision_rows_bf16)));
                }
            }
#endif
            if (vis_hdr[1] != flash_fast::kD)
                throw std::runtime_error("vision: projected row width mismatch");
            const auto img_tokens = build_image_prompt_tokens(vis_hdr[2], vis_hdr[3], vcfg);
            std::size_t insert_at = (!ids.empty() && ids[0] == tok.special("<s>")) ? 1U : 0U;
            if (chat) {
                const unsigned inst_tok = tok.special("[INST]");
                const auto it = std::find(ids.begin(), ids.end(), inst_tok);
                if (it != ids.end())
                    insert_at = static_cast<std::size_t>(it - ids.begin()) + 1U;
            }
            ids.insert(ids.begin() + static_cast<std::ptrdiff_t>(insert_at), img_tokens.begin(), img_tokens.end());

            // Build contiguous override spans for each grid row of image_token_id entries.
            std::vector<flash_fast::FlashFastRunner::EmbedOverride> ovs;
            std::size_t row_cursor = 0;
            for (unsigned y = 0; y < vis_hdr[2]; ++y) {
                const std::size_t pos = insert_at + std::size_t{y} * (std::size_t{vis_hdr[3]} + 1U);
                ovs.push_back({pos, vis_hdr[3], vision_rows_bf16.data() + row_cursor * flash_fast::kD});
                row_cursor += vis_hdr[3];
            }
            fast_model.set_embed_override(std::move(ovs));
            fast_model.reset_embed_cursor();
#else
            throw std::invalid_argument("--image requires building with -DSTRIX_NEMOCHONK_VISION=ON");
#endif
        }

        // Keep batched scratch setup and teardown outside the prefill timing.
        const bool chunked_prefill = !replace_rot_lut && ids.size() > 8;
        if (chunked_prefill)
            fast_model.ensure_prefill_scratch(static_cast<unsigned>(std::min<std::size_t>(prefill_chunk, ids.size())));
        const auto pf_t0 = FastClock::now();
        double pf_free_sec = 0.0;
        if (chunked_prefill) {
            for (std::size_t off = 0; off < ids.size(); off += prefill_chunk) {
                const std::size_t cnt = std::min<std::size_t>(prefill_chunk, ids.size() - off);
                fast_model.forward_prefill_chunk(std::span<const unsigned>(ids.data() + off, cnt), exchange_batch_fn);
            }
            const auto pf_free_t0 = FastClock::now();
            fast_model.free_prefill_scratch();
            pf_free_sec = std::chrono::duration<double>(FastClock::now() - pf_free_t0).count();
        } else {
            for (std::size_t ti = 0; ti < ids.size(); ++ti) {
                fast_model.forward_token(ids[ti], exchange_fn);
                if (eff_mtp_k > 0 && fast_model.has_mtp() && ti + 1U < ids.size()) {
                    fast_model.warm_mtp_kv_single(fast_model.hidden_ptr(), ids[ti + 1U]);
                }
            }
        }
        const double pf_sec = std::chrono::duration<double>(FastClock::now() - pf_t0).count() - pf_free_sec;
#ifdef STRIX_ROW_EP2
        if (opened.direct) {
            const auto ds = opened.direct->stats();
            if (ds.exchanges > 0) {
                std::cerr << "usb4-gpu-direct prefill: exchanges=" << ds.exchanges
                          << " tx=" << ds.bytes_tx << " B rx=" << ds.bytes_rx << " B"
                          << " prepost_misses=" << ds.prepost_misses
                          << " prod_wait=" << ds.producer_wait << "s comp_wait=" << ds.completion_wait << "s"
                          << " submit=" << ds.submit << "s rx_wait=" << ds.rx_wait << "s\n";
            }
        }
#endif
        const std::uint64_t hdig = digest ? fast_model.hidden_digest() : 0ULL;

        // Decode (pure AR when eff_mtp_k == 0, speculative MTP K=1..3 verify when eff_mtp_k > 0)
        // Multi-slot batched decode when concurrency > 1 (C=2 K=0..2, C=4 K=0..1, C=8/16 K=0)
        fast_model.reset_prof();
        gpu::Ids output;
        output.reserve(count);
        unsigned mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0;
        bool slot_parity_ok = true;
        std::size_t multislot_total_gen = 0;
        if (use_multislot) {
            fast_model.init_multislot(concurrency, 1U + eff_mtp_k, eff_mtp_k > 0 && fast_model.has_mtp());
        }
        std::vector<unsigned> slot_tok(use_multislot ? concurrency : 1U, 0U);
        std::vector<std::vector<unsigned>> slot_gen(use_multislot ? concurrency : 1U);
        if (use_multislot && distinct_prompts) {
            unsigned first_next = fast_model.select_next();
            slot_tok[0] = first_next;
            slot_gen[0].push_back(first_next);
            fast_model.copy_single_state_to_slot(0U);
            for (unsigned c = 1U; c < concurrency; ++c) {
                fast_model.reset_single_state();
                const std::string &dp = kDistinctPool[c % kDistinctPool.size()];
                auto dids = chat ? tok.chat(dp, reasoning_effort) : tok.encode(dp);
                if (!chat) dids.insert(dids.begin(), tok.special("<s>"));
                if (dids.size() > 8) {
                    for (std::size_t off = 0; off < dids.size(); off += prefill_chunk) {
                        const std::size_t cnt = std::min<std::size_t>(prefill_chunk, dids.size() - off);
                        fast_model.forward_prefill_chunk(std::span<const unsigned>(dids.data() + off, cnt), exchange_batch_fn);
                    }
                    fast_model.free_prefill_scratch();
                } else {
                    for (std::size_t ti = 0; ti < dids.size(); ++ti) {
                        fast_model.forward_token(dids[ti], exchange_fn);
                        if (eff_mtp_k > 0 && fast_model.has_mtp() && ti + 1U < dids.size()) {
                            fast_model.warm_mtp_kv_single(fast_model.hidden_ptr(), dids[ti + 1U]);
                        }
                    }
                }
                const unsigned snext = fast_model.select_next();
                slot_tok[c] = snext;
                slot_gen[c].push_back(snext);
                fast_model.copy_single_state_to_slot(c);
            }
        }
        const auto dec_t0 = FastClock::now();
        auto dec_steady_t0 = dec_t0;
        bool dec_steady_started = false;
        unsigned dec_steady_gen = 0;
        unsigned next = (use_multislot && distinct_prompts) ? slot_tok[0] : fast_model.select_next();
        output.push_back(next);
        std::ofstream stream_file;
        if (!stream_out_path.empty()) {
            stream_file.open(stream_out_path, std::ios::binary | std::ios::trunc);
            if (!stream_file) throw std::runtime_error("cannot open --stream-out " + stream_out_path);
        }
        auto emit_tok = [&](unsigned tid) {
            if (!stream_tokens) return;
            const std::string piece = tok.decode(std::span<const unsigned>(&tid, 1));
            if (!stream_out_path.empty()) {
                stream_file.write(piece.data(), static_cast<std::streamsize>(piece.size()));
                stream_file.flush();
            }
            std::cout.write(piece.data(), static_cast<std::streamsize>(piece.size()));
            std::cout.flush();
        };
        if (stream_tokens) {
            std::cout << "--- STREAM BEGIN ---\n" << std::flush;
            emit_tok(next);
        }
        auto last_progress_tp = FastClock::now();
        std::size_t last_progress_gen = 1U;
        auto maybe_progress = [&]() {
            if (!stream_tokens) return;
            const auto now = FastClock::now();
            if (output.size() - last_progress_gen >= 128U ||
                std::chrono::duration<double>(now - last_progress_tp).count() >= 5.0) {
                const double el = std::chrono::duration<double>(now - dec_t0).count();
                const double rate = double(output.size() > 1 ? output.size() - 1 : 0) / std::max(el, 1e-9);
                std::cerr << "[progress] tok=" << output.size() << "/" << count
                          << " rate=" << rate << " tok/s";
                if (mtp_drafted > 0)
                    std::cerr << " mtp_acc=" << (100.0 * double(mtp_accepted) / double(mtp_drafted)) << "%";
                std::cerr << "\n" << std::flush;
                last_progress_tp = now;
                last_progress_gen = output.size();
            }
        };
        if (use_multislot) {
            if (!distinct_prompts) {
                fast_model.copy_single_state_to_slots(concurrency);
                slot_gen.assign(concurrency, std::vector<unsigned>(1, next));
                slot_tok.assign(concurrency, next);
            }
            if (eff_mtp_k == 0 || !fast_model.has_mtp()) {
                for (unsigned step = 1; step < count; ++step) {
                    const auto truth = fast_model.forward_slots_batch(
                        concurrency, 1U, std::span<const unsigned>(slot_tok.data(), concurrency), exchange_batch_fn);
                    if (!dec_steady_started) { dec_steady_t0 = FastClock::now(); dec_steady_started = true; }
                    else { dec_steady_gen += concurrency; }
                    for (unsigned c = 0; c < concurrency; ++c) {
                        slot_tok[c] = truth[c];
                        slot_gen[c].push_back(truth[c]);
                    }
                    output.push_back(truth[0]);
                    emit_tok(truth[0]);
                    maybe_progress();
                    if (!distinct_prompts && truth[0] == stop) break;
                }
            } else {
                const unsigned per_slot_bm = 1U + eff_mtp_k;
                std::vector<unsigned> mtp_start(concurrency, 0U);
                std::vector<unsigned> v_ids(std::size_t(concurrency) * per_slot_bm, 0U);
                std::vector<unsigned> draft_in(concurrency, 0U);
                std::vector<unsigned> draft_out(concurrency, 0U);
                std::vector<std::array<unsigned, 2>> guesses(concurrency);
                std::vector<unsigned> kept(concurrency, 1U);
                std::vector<unsigned> acc_arr(concurrency, 0U);
                std::vector<bool> slot_done(concurrency, false);
                for (unsigned c = 0; c < concurrency; ++c) {
                    if (slot_gen[c].size() >= count || slot_tok[c] == stop)
                        slot_done[c] = true;
                }
                while (true) {
                    bool any_active = false;
                    bool any_stop = false;
                    for (unsigned c = 0; c < concurrency; ++c) {
                        if (slot_done[c]) {
                            kept[c] = 0U;
                            acc_arr[c] = 0U;
                            continue;
                        }
                        mtp_start[c] = fast_model.slot_mtp_used(c);
                        draft_in[c] = slot_tok[c];
                        any_active = true;
                        if (slot_tok[c] == stop) any_stop = true;
                    }
                    if (!any_active || (!distinct_prompts && any_stop)) break;
                    const float *h_prev = fast_model.slot_hidden_ptr();
                    for (unsigned k = 0; k < eff_mtp_k; ++k) {
                        fast_model.draft_slots_batch(
                            concurrency, h_prev, std::span<const unsigned>(draft_in.data(), concurrency),
                            fast_model.slot_mtp_h_ptr(k), draft_out.data(), exchange_batch_fn);
                        for (unsigned c = 0; c < concurrency; ++c) {
                            guesses[c][k] = draft_out[c];
                            draft_in[c] = draft_out[c];
                        }
                        h_prev = fast_model.slot_mtp_h_ptr(k);
                    }
                    for (unsigned c = 0; c < concurrency; ++c) {
                        v_ids[std::size_t(c) * per_slot_bm] = slot_tok[c];
                        for (unsigned k = 0; k < eff_mtp_k; ++k)
                            v_ids[std::size_t(c) * per_slot_bm + 1U + k] = guesses[c][k];
                    }
                    const auto truth = fast_model.forward_slots_batch(
                        concurrency, per_slot_bm, std::span<const unsigned>(v_ids.data(), v_ids.size()),
                        exchange_batch_fn);
                    for (unsigned c = 0; c < concurrency; ++c) {
                        if (slot_done[c]) {
                            kept[c] = 0U;
                            acc_arr[c] = 0U;
                            fast_model.set_slot_mtp_used(c, mtp_start[c]);
                            continue;
                        }
                        const unsigned base = c * per_slot_bm;
                        unsigned acc = 0;
                        while (acc < eff_mtp_k && truth[base + acc] == guesses[c][acc] && truth[base + acc] != stop)
                            ++acc;
                        const unsigned bonus = truth[base + acc];
                        const unsigned rem = count > slot_gen[c].size() ? (count - unsigned(slot_gen[c].size())) : 0U;
                        kept[c] = std::min<unsigned>(acc + 1U, rem);
                        acc_arr[c] = acc;
                        if (acc == eff_mtp_k && bonus != stop && slot_gen[c].size() + acc + 1U < count) {
                            fast_model.warm_mtp_kv_slot_from_ver_hidden(
                                c, base + eff_mtp_k - 1U, v_ids[base + eff_mtp_k], mtp_start[c] + eff_mtp_k);
                            fast_model.set_slot_mtp_used(c, mtp_start[c] + eff_mtp_k + 1U);
                        } else {
                            fast_model.set_slot_mtp_used(c, mtp_start[c] + std::min<unsigned>(eff_mtp_k, acc + 1U));
                        }
                        for (unsigned k = 0; k < acc && slot_gen[c].size() < count; ++k)
                            slot_gen[c].push_back(guesses[c][k]);
                        if (slot_gen[c].size() < count)
                            slot_gen[c].push_back(bonus);
                        slot_tok[c] = bonus;
                        if (slot_gen[c].size() >= count || bonus == stop)
                            slot_done[c] = true;
                        mtp_drafted += eff_mtp_k;
                        mtp_accepted += acc;
                    }
                    fast_model.rollback_verify_slots(concurrency, per_slot_bm, kept.data(), acc_arr.data());
                    if (!dec_steady_started) { dec_steady_t0 = FastClock::now(); dec_steady_started = true; }
                    else { for (unsigned c = 0; c < concurrency; ++c) dec_steady_gen += kept[c]; }
                    mtp_rounds++;
                    const std::size_t prev_slot0_size = output.size();
                    output = slot_gen[0];
                    for (std::size_t si = prev_slot0_size; si < output.size(); ++si)
                        emit_tok(output[si]);
                    if (output.size() > prev_slot0_size)
                        maybe_progress();
                }
                output = slot_gen[0];
            }
            for (unsigned c = 0; c < concurrency; ++c) {
                if (slot_gen[c].size() > 1U) multislot_total_gen += slot_gen[c].size() - 1U;
                if (!distinct_prompts && slot_gen[c] != slot_gen[0]) slot_parity_ok = false;
            }
        } else if (eff_mtp_k == 0 || !fast_model.has_mtp()) {
            for (unsigned step = 1; step < count; ++step) {
                if (next == stop) break;
                fast_model.forward_token(next, exchange_fn);
                next = fast_model.select_next();
                output.push_back(next);
                emit_tok(next);
                maybe_progress();
                if (!dec_steady_started) { dec_steady_t0 = FastClock::now(); dec_steady_started = true; }
                else { ++dec_steady_gen; }
            }
        } else {
            while (output.size() < count && next != stop) {
                const unsigned k_draft = std::min<unsigned>(eff_mtp_k, unsigned(count - output.size()));
                const unsigned mtp_start = fast_model.mtp_used();
                std::array<unsigned, 4> guesses{};
                unsigned n_guess = 0;
                const float *h_prev = fast_model.hidden_ptr();
                unsigned tok_in = next;
                for (unsigned i = 0; i < k_draft; ++i) {
                    const unsigned g = fast_model.draft_next(h_prev, tok_in, fast_model.mtp_h_ptr(i), exchange_fn);
                    guesses[n_guess++] = g;
                    h_prev = fast_model.mtp_h_ptr(i);
                    tok_in = g;
                    if (g == stop) break;
                }
                std::array<unsigned, 4> v_ids{};
                v_ids[0] = next;
                for (unsigned i = 0; i < n_guess; ++i) v_ids[i + 1U] = guesses[i];
                const unsigned BM = 1U + n_guess;
                const auto truth = fast_model.verify_batch(std::span<const unsigned>(v_ids.data(), BM),
                                                           exchange_batch_fn);
                unsigned accepted = 0;
                while (accepted < n_guess && truth[accepted] == guesses[accepted] && truth[accepted] != stop)
                    ++accepted;
                const unsigned bonus = truth[accepted];
                fast_model.rollback_verify(accepted + 1U, BM, accepted);
                if (n_guess > 0U && accepted == n_guess && bonus != stop && output.size() + accepted + 1U < count) {
                    fast_model.warm_mtp_kv_from_ver_hidden(n_guess - 1U, v_ids[n_guess], mtp_start + n_guess);
                    fast_model.set_mtp_used(mtp_start + n_guess + 1U);
                } else {
                    fast_model.set_mtp_used(mtp_start + std::min<unsigned>(n_guess, accepted + 1U));
                }

                mtp_rounds++;
                mtp_drafted += n_guess;
                mtp_accepted += accepted;
                unsigned emitted = 0;
                for (unsigned i = 0; i < accepted && output.size() < count; ++i) {
                    output.push_back(guesses[i]);
                    emit_tok(guesses[i]);
                    ++emitted;
                }
                if (output.size() < count) {
                    output.push_back(bonus);
                    emit_tok(bonus);
                    ++emitted;
                }
                maybe_progress();
                if (!dec_steady_started) { dec_steady_t0 = FastClock::now(); dec_steady_started = true; }
                else { dec_steady_gen += emitted; }
                next = bonus;
            }
        }
        const auto dec_t1 = FastClock::now();
        const double dec_sec = std::chrono::duration<double>(dec_t1 - dec_t0).count();
        const double dec_steady_sec = dec_steady_started
            ? std::chrono::duration<double>(dec_t1 - dec_steady_t0).count()
            : dec_sec;
        fast_model.print_prof("decode");
        fast_model.print_mtp_prof();
        const unsigned gen_n = output.size() > 1 ? unsigned(output.size() - 1) : 0U;

        if (stats) {
            std::cerr << "load time " << load_sec << " s (dense " << fast_model.dense_gib()
                      << " GiB, head " << fast_model.head_gib() << " GiB, experts " << fast_model.expert_gib() << " GiB)\n";
            std::cerr << "timing load " << load_sec << " s prefill " << pf_sec << " s ("
                      << (pf_sec > 0 ? double(ids.size()) / pf_sec : 0.0) << " tok/s, " << ids.size()
                      << " tok) decode " << dec_sec
                      << " s (" << (dec_sec > 0 && gen_n ? double(gen_n) / dec_sec : 0.0) << " tok/s, " << gen_n
                      << " steps after 1st)\n";
            if (pf_free_sec > 0.0 || dec_steady_started) {
                std::cerr << "timing_setup prefill_free " << pf_free_sec << " s";
                if (dec_steady_started && dec_steady_sec > 0.0) {
                    std::cerr << " decode_steady " << dec_steady_sec << " s ("
                              << (double(dec_steady_gen) / dec_steady_sec) << " tok/s, "
                              << dec_steady_gen << " tok after warmup/capture)";
                }
                std::cerr << "\n";
            }
            std::cerr << "path gpu-resident dense_fmt " << flash_fast::dense_format_name(dfmt)
                      << " head_fmt " << flash_fast::dense_format_name(hfmt)
                      << " hip_graphs " << fast_model.graphs_captured() << "/" << fast_model.graphs_replayed()
                      << " prefill_chunk " << prefill_chunk
                      << " ragged_layers " << rl << " ep_world " << world << " mtp_k " << eff_mtp_k
                      << " concurrency " << concurrency
                      << " decode_wire " << pair::int8_g256_wire::wire_format_name(fast_model.decode_wire_format()) << "\n";
            if (use_multislot) {
                std::cerr << "Decode (C=" << concurrency << (distinct_prompts ? " distinct" : " cloned") << "): "
                          << multislot_total_gen << " tok ("
                          << (dec_t0 < FastClock::now() && dec_sec > 0 ? double(multislot_total_gen) / dec_sec : 0.0)
                          << " tok/s, " << dec_sec << " s) | slot_parity="
                          << (distinct_prompts ? "DISTINCT" : (slot_parity_ok ? "EXACT" : "MISMATCH")) << "\n";
            }
            if (eff_mtp_k > 0) {
                std::cerr << "MTP rounds " << mtp_rounds << " drafted " << mtp_drafted
                          << " accepted " << mtp_accepted
                          << " accept_rate " << (mtp_drafted ? double(mtp_accepted) / double(mtp_drafted) : 0.0)
                          << " tok_per_round " << (mtp_rounds ? double(use_multislot ? multislot_total_gen : gen_n) / double(mtp_rounds) : 0.0) << "\n";
            }
            if (const auto env_desc = strix::envcfg::describe(); !env_desc.empty())
                std::cerr << env_desc;
        }
#ifdef STRIX_ROW_EP2
        if (plink)
            std::cerr << "EP2 partial rounds " << plink->rounds() << " wire " << plink->bytes() << " B\n";
#endif
        if (digest)
            std::cerr << "hidden digest " << hdig << "\n";
        for (auto id : output)
            std::cerr << id << " ";
        std::cerr << "\n";
        if (stream_tokens)
            std::cout << "\n--- STREAM END ---\n" << std::flush;
        else
            std::cout << tok.decode(output) << "\n";
        return 0;
    }
#elif defined(STRIX_ROW_TIERSTREAM) && defined(STRIX_NANO_USE_CUBLAS)
    if (use_fast && !force_reference) {
        if (!prefill_chunk_set) prefill_chunk = 2048;
        if (experts.empty())
            throw std::invalid_argument("--fast requires --experts-dir");
        if (!probe.empty() || !trace_path.empty())
            throw std::invalid_argument("--fast does not support --probe or --trace (use --reference)");
        if (paired)
            throw std::invalid_argument("--fast CUDA path does not support --ep2-rank yet");
        if (concurrency > 1U) {
            std::cerr << "flash_fast_cuda: warning: --concurrency " << concurrency
                      << " is ignored on the CUDA --fast path (single-slot decode only)\n";
        }
        if (distinct_prompts) {
            std::cerr << "flash_fast_cuda: warning: --distinct-prompts is ignored on the CUDA --fast path\n";
        }
        if (fast_hip_graphs_set) {
            std::cerr << "flash_fast_cuda: warning: " << (fast_hip_graphs ? "--hip-graphs" : "--no-hip-graphs")
                      << " is ignored on the CUDA --fast path (use STRIX_F422_CUDA_GRAPHS=0|1)\n";
        }
        const auto desc_path = descriptor(experts);
        auto desc_doc = load(desc_path);
        const auto &orig_sources = field(desc_doc, "sources").as_array();
        const auto &orig_layers = field(desc_doc, "layers").as_array();
        std::vector<std::string> layer_paths;
        layer_paths.reserve(orig_sources.size());
        for (const auto &src : orig_sources)
            layer_paths.push_back(field(src, "path").as_string());
        auto params = load(root + "/params.json");
        const std::string pat = field(params, "hybrid_layer_pattern").as_string();
        if (pat.size() != 92)
            throw std::runtime_error("flash_fast_cuda: invalid hybrid_layer_pattern");

        const unsigned mtp_k = (!target_only && depth_set) ? std::min<unsigned>(depth, 3U) : 0U;
        using FastClock = std::chrono::steady_clock;
        const auto load_t0 = FastClock::now();

        std::unique_ptr<ragged_bank::RaggedExpertBank> fast_ragged;
        unsigned ts_slot_offset = 0;
        if (use_ragged) {
            moe::ragged::Geometry geom;
            geom.hidden = contract.hidden;
            geom.latent = contract.latent;
            geom.n_experts = contract.experts;
            geom.group_size = 32;
            geom.align_pad = 32;
            fast_ragged = std::make_unique<ragged_bank::RaggedExpertBank>();
            fast_ragged->load(geom, layer_paths, ragged_layers, true);
            ts_slot_offset = ragged_layers;
        }

        flash_fast_cuda::FlashFastCudaRunner fast_model(root, pat, unsigned(cap), mtp_k,
                                                        fast_ragged.get(), ts_slot_offset,
                                                        dense_fmt_str, head_fmt_str);

        fast_model.set_adaptive_mtp(flash_adaptive && mtp_k > 0 && fast_model.has_mtp());

        // Open TierStream for remaining uncompacted layers [ts_slot_offset, total_layers)
        std::unique_ptr<gpu::GatedBank> ts_bank;
        std::string temp_desc_path;
        const size_t orig_layer_count = orig_layers.size();
        if (ts_slot_offset < orig_layer_count) {
            const size_t remaining_ts_layers = orig_layer_count - ts_slot_offset;
            std::string ts_desc_path = desc_path;
            if (ts_slot_offset > 0) {
                serve::Json::Array new_sources, new_layers;
                for (size_t i = ts_slot_offset; i < orig_sources.size(); ++i)
                    new_sources.push_back(orig_sources[i]);
                for (size_t i = ts_slot_offset; i < orig_layer_count; ++i) {
                    serve::Json layer_copy = orig_layers[i];
                    layer_copy.set("index", int(i - ts_slot_offset));
                    if (auto *parts_p = layer_copy.find("parts")) {
                        auto parts_copy = parts_p->as_array();
                        for (auto &part : parts_copy)
                            part.set("source", int(i - ts_slot_offset));
                        layer_copy.set("parts", std::move(parts_copy));
                    }
                    new_layers.push_back(std::move(layer_copy));
                }
                desc_doc.set("sources", std::move(new_sources));
                desc_doc.set("layers", std::move(new_layers));
                temp_desc_path = (std::filesystem::temp_directory_path() /
                                  ("strix_ts_fast_ragged_" +
                                   std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json"))
                                     .string();
                std::ofstream tf(temp_desc_path);
                tf.exceptions(std::ios::failbit | std::ios::badbit);
                tf << desc_doc.dump();
                ts_desc_path = temp_desc_path;
            }
            const bool use_nvml_vram = strix::envcfg::strict_flag("STRIX_F422_VRAM_NVML", false);
            const size_t cuda_free_bytes = gpu::available_device();
            NvmlMemInfo nvml_mem{};
            int dev_idx = 0;
            bool is_tcc = false;
            if (cudaGetDevice(&dev_idx) == cudaSuccess) {
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, dev_idx) == cudaSuccess)
                    is_tcc = (prop.tccDriver != 0);
            }
            const bool nvml_ok = query_nvml_mem_info(dev_idx, nvml_mem) &&
                                 nvml_mem.total > 0 && nvml_mem.free <= nvml_mem.total;
#if defined(_WIN32)
            const bool nvml_eligible = !is_tcc && nvml_ok;
#else
            const bool nvml_eligible = false;
#endif
            const size_t auto_vram_budget = (use_nvml_vram && nvml_eligible)
                ? size_t(nvml_mem.free)
                : cuda_free_bytes;
            const char *vram_source = vram ? "explicit" : ((use_nvml_vram && nvml_eligible) ? "nvml" : "cuda");
            const size_t total_vram_budget = vram ? size_t(vram * gib) : auto_vram_budget;
            const size_t total_ram_budget = ram ? size_t(ram * gib) : gpu::available_host();
            const size_t already_loaded_vram = vram
                ? (fast_model.total_dense_bytes() + (fast_ragged ? fast_ragged->total_compact_bytes : 0ULL))
                : 0ULL;
            // Reserve only excess prefill scratch beyond the default 2048-row workspace slack
            // (1 GiB inside `state` + TierStream margin) so default 2048 residency is unchanged.
            const size_t pf_scratch_vram = prefill_chunk > 2048U
                ? fast_model.prefill_scratch_bytes(unsigned(prefill_chunk), !rot_lut_dir.empty())
                : 0ULL;
            const size_t pf_scratch_slack = size_t(1) * gib;
            const size_t pf_scratch_extra = pf_scratch_vram > pf_scratch_slack
                ? (pf_scratch_vram - pf_scratch_slack)
                : 0ULL;
            const size_t fixed_vram = already_loaded_vram + state + pf_scratch_extra;
            const size_t ts_vram = total_vram_budget > fixed_vram ? (total_vram_budget - fixed_vram) : 0;
            {
                char vram_diag[256];
                if (nvml_ok) {
                    std::snprintf(vram_diag, sizeof(vram_diag),
                                  "flash_fast_cuda vram: cuda_free_gib=%.2f nvml_free_gib=%.2f ts_vram_gib=%.2f source=%s flag=%d\n",
                                  double(cuda_free_bytes) / double(gib),
                                  double(nvml_mem.free) / double(gib),
                                  double(ts_vram) / double(gib),
                                  vram_source,
                                  use_nvml_vram ? 1 : 0);
                } else {
                    std::snprintf(vram_diag, sizeof(vram_diag),
                                  "flash_fast_cuda vram: cuda_free_gib=%.2f nvml_free_gib=n/a ts_vram_gib=%.2f source=%s flag=%d\n",
                                  double(cuda_free_bytes) / double(gib),
                                  double(ts_vram) / double(gib),
                                  vram_source,
                                  use_nvml_vram ? 1 : 0);
                }
                std::cerr << vram_diag;
            }
            const size_t ts_ram = ram
                ? (total_ram_budget > 2 * gib ? (total_ram_budget - 2 * gib) : 0)
                : total_ram_budget;
            const auto tier_policy = strix::nemochonk::tier_policy(policy_overrides);
            options.policy = tier_policy;
            if (options.layer_weights.empty())
                options.layer_weights = strix::nemochonk::tier_profile().layer_weights;
            if (mtp_k == 0U && options.layer_weights.size() == 37U)
                options.layer_weights[36] = 1U; // min non-zero weight; frees ~3.1 GiB VRAM + ~160 RAM slots
            const bool no_mtp_single_row =
                (mtp_k == 0U) &&
                strix::envcfg::flag("STRIX_F422_NO_MTP_SINGLE_ROW", false, strix::EnvFlagMatch::exact);
            options.rows = (serial || no_mtp_single_row) ? 1U : (1U + depth);
            options.landings = tier_policy.landings_per_lookahead * unsigned(ahead);
            options.explicit_ram = (ram != 0);
            options.single_pass_tokens = fast_model.ts_1pass_enabled();
            std::vector<unsigned> rot_lut_widths;
            if (!rot_lut_dir.empty()) {
                rot_lut_widths.reserve(remaining_ts_layers);
                for (size_t i = ts_slot_offset; i < orig_layer_count; ++i) {
                    char name[32];
                    std::snprintf(name, sizeof(name), "moe-%02zu.rotlut", i);
                    const auto hdr_path = std::filesystem::path(rot_lut_dir) / name;
                    std::ifstream hf(hdr_path, std::ios::binary);
                    if (!hf) throw std::runtime_error("nemochonk rot-lut: cannot open " + hdr_path.string());
                    const auto hdr = strix::nemochonk::rot_lut::read_layer_header(hf);
                    if (hdr.hidden != flash_fast_cuda::kHidden || hdr.latent != flash_fast_cuda::kLatent ||
                        hdr.first_expert != 0U || hdr.expert_count != flash_fast_cuda::kExperts)
                        throw std::runtime_error("nemochonk rot-lut: incompatible shape in " + hdr_path.string());
                    rot_lut_widths.push_back(hdr.bits);
                    const auto unit = (hdr.w1_bytes + hdr.w2_bytes) / hdr.expert_count;
                    options.unit_bytes = std::max(options.unit_bytes, unit);
                }
            }
            if (options.auto_seed_path.empty())
                options.auto_seed_path = strix::nemochonk::auto_seed_file(desc_path, ts_slot_offset);
            if (stats) {
                std::cerr << "flash_fast_cuda budgets: dense=" << fast_model.dense_gib()
                          << " GiB head=" << fast_model.head_gib()
                          << " GiB ragged=" << double(fast_ragged ? fast_ragged->total_compact_bytes : 0ULL) / double(gib)
                          << " GiB pf_scratch=" << double(pf_scratch_vram) / double(gib)
                          << " GiB prefill_chunk=" << prefill_chunk
                          << " ts_vram=" << double(ts_vram) / double(gib)
                          << " GiB ts_ram=" << double(ts_ram) / double(gib)
                          << " GiB ts_layers=" << remaining_ts_layers
                          << " policy=(" << strix::tier::describe(tier_policy) << ")\n";
            }
            ts_bank = open_bank(ts_desc_path, options, unsigned(remaining_ts_layers),
                                ts_vram, ts_ram, 0, 1, 1, ts_slot_offset);
            if (!temp_desc_path.empty()) {
                std::error_code ec;
                std::filesystem::remove(temp_desc_path, ec);
            }
            fast_model.set_tierstream_bank(ts_bank.get(), options.rows);
            if (!rot_lut_widths.empty())
                fast_model.set_rot_lut_ts_widths(rot_lut_widths);
        }
        fast_model.configure_pf_mxf8();

        std::unique_ptr<strix::tier::HintPriorRecorder> hint_recorder;
        if (!capture_hint_prior_path.empty() && !ts_bank) {
            throw std::invalid_argument(
                "--capture-hint-prior requires at least one TierStream-gated layer (all layers were compacted)");
        }
        if (ts_bank && !capture_hint_prior_path.empty()) {
            const auto &hp_desc = ts_bank->hint_prior_descriptor();
            const uint32_t cap_layers = std::min<uint32_t>(
                options.policy ? std::max<uint32_t>(1U, options.policy->winpf.prior_layers) : 4U,
                uint32_t(hp_desc.gated_layers.size()));
            std::vector<uint32_t> layer_units;
            layer_units.reserve(hp_desc.gated_layers.size());
            for (const auto &gl : hp_desc.gated_layers)
                layer_units.push_back(gl.n_units);
            if (cap_layers > 0U) {
                hint_recorder = std::make_unique<strix::tier::HintPriorRecorder>(cap_layers, std::move(layer_units));
                fast_model.set_hint_prior_recorder(hint_recorder.get());
            }
        }

        const double load_sec = std::chrono::duration<double>(FastClock::now() - load_t0).count();
        const unsigned stop = tok.special("</s>");

        // Optional multimodal image input: encode and project with the shared CUDA vision encoder
        // and splice BF16 projected rows into the prompt at the image token positions (supports
        // full HD max_image_size=1540 -> up to 55x55=3025 tokens across prefill_chunk boundaries).
        std::vector<std::uint16_t> vision_rows_bf16;
        if (!image_paths.empty()) {
#ifdef STRIX_NEMOCHONK_VISION
#ifdef STRIX_NEMOCHONK_VISION_CUDA
            VisionConfig vcfg;
            {
                std::ifstream pf(root + "/params.json");
                if (!pf) throw std::runtime_error("vision: cannot open params.json");
                vcfg = parse_vision_config(std::string(std::istreambuf_iterator<char>(pf), {}));
            }
            weight::TensorLookup lookup;
            const auto st = open_vision_lookup(root, vcfg, lookup);
            if (!st) throw std::runtime_error("vision: " + st.detail);
            vision::LookupWeights wsrc(lookup);

            std::unique_ptr<vision::CudaEncoder> enc;
            double vis_load_ms = 0.0, vis_enc_ms = 0.0, vis_proj_ms = 0.0;
            std::size_t insert_at = (!ids.empty() && ids[0] == tok.special("<s>")) ? 1U : 0U;
            if (chat) {
                const unsigned inst_tok = tok.special("[INST]");
                const auto it = std::find(ids.begin(), ids.end(), inst_tok);
                if (it != ids.end())
                    insert_at = static_cast<std::size_t>(it - ids.begin()) + 1U;
            }
            std::vector<flash_fast_cuda::FlashFastCudaRunner::EmbedOverride> ovs;
            std::size_t total_img_rows = 0;

            for (std::size_t idx = 0; idx < image_paths.size(); ++idx) {
                const std::string &image_path = image_paths[idx];
                std::ifstream imf(image_path, std::ios::binary);
                if (!imf) throw std::runtime_error("vision: cannot open --image " + image_path);
                std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(imf)), {});
                const auto img = vision::decode(bytes);

                const std::string digest = core::sha256_hex(bytes.data(), bytes.size());
                VisionAdapter adapter(vcfg, digest);
                vision::EncoderWeights ew;
                adapter.bind(wsrc, ew);
                const vision::PatchGrid grid = adapter.patches(img);
                const vision::EncoderConfig ecfg = adapter.config();
                const vision::PositionInputs pos = adapter.positions(ecfg, ew, grid);

                if (!enc) {
                    std::string why;
                    if (!vision::cuda_supported(ecfg, &why))
                        throw std::runtime_error("vision: CUDA encoder does not support tower config: " + why);
                    const auto vis_t0 = FastClock::now();
                    vision::CudaEncoderOptions cuda_opt;
                    cuda_opt.tensor_cores = true;
                    enc = std::make_unique<vision::CudaEncoder>(ecfg, cuda_opt);
                    enc->load(ew);
                    vis_load_ms = std::chrono::duration<double, std::milli>(FastClock::now() - vis_t0).count();
                }
                const auto vis_t1 = FastClock::now();
                vision::EncoderOutput hidden = enc->encode(grid, pos);
                const auto vis_t2 = FastClock::now();
                vision::ProjectedRows proj;
                adapter.project(hidden, grid, *enc, proj);
                const auto vis_t3 = FastClock::now();
                vis_enc_ms += std::chrono::duration<double, std::milli>(vis_t2 - vis_t1).count();
                vis_proj_ms += std::chrono::duration<double, std::milli>(vis_t3 - vis_t2).count();

                const vision::SpanLayout lay = adapter.layout(grid);
                if (proj.width != flash_fast_cuda::kD)
                    throw std::runtime_error("vision: projected row width mismatch");
                const std::size_t base_row = vision_rows_bf16.size() / flash_fast_cuda::kD;
                vision_rows_bf16.insert(vision_rows_bf16.end(), proj.bf16.begin(), proj.bf16.end());

                const auto img_tokens = build_image_prompt_tokens(lay.grid_h, lay.grid_w, vcfg);
                ids.insert(ids.begin() + static_cast<std::ptrdiff_t>(insert_at), img_tokens.begin(), img_tokens.end());

                std::size_t row_cursor = 0;
                for (unsigned y = 0; y < lay.grid_h; ++y) {
                    const std::size_t pos_tok = insert_at + std::size_t{y} * (std::size_t{lay.grid_w} + 1U);
                    ovs.push_back({pos_tok, lay.grid_w, reinterpret_cast<const std::uint16_t *>(base_row + row_cursor)});
                    row_cursor += lay.grid_w;
                }
                insert_at += img_tokens.size();
                total_img_rows += proj.rows;
                std::cerr << "vision [" << idx << "]: encoded " << image_path << " (" << img.width << "x" << img.height
                          << ") -> grid " << lay.grid_h << "x" << lay.grid_w
                          << " (" << proj.rows << " rows, " << img_tokens.size() << " tokens)\n";
            }
            // Release CUDA vision tower VRAM before prefill!
            enc.reset();
            // Fix up pointers after vector reallocations.
            for (auto &ov : ovs) {
                const std::size_t row_off = reinterpret_cast<std::size_t>(ov.bf16);
                ov.bf16 = vision_rows_bf16.data() + row_off * flash_fast_cuda::kD;
            }
            std::cerr << "vision: CUDA total " << image_paths.size() << " image(s), " << total_img_rows
                      << " rows, max_image_size=" << vcfg.max_image_size
                      << ", load " << vis_load_ms << " ms, encode " << vis_enc_ms
                      << " ms, project " << vis_proj_ms << " ms\n";
            fast_model.set_embed_override(std::move(ovs));
            fast_model.reset_embed_cursor();
#else
            throw std::runtime_error("vision: CUDA vision encoder required (build with -DSTRIX_NEMOCHONK_VISION=ON)");
#endif
#else
            throw std::invalid_argument("--image requires building with -DSTRIX_NEMOCHONK_VISION=ON");
#endif
        }

        // Prefill: batched cublasGemmEx BF16 TC when T > 1
        const auto pf_t0 = FastClock::now();
        fast_model.reset_prof();
        for (std::size_t off = 0; off < ids.size(); off += prefill_chunk) {
            const std::size_t cnt = std::min<std::size_t>(prefill_chunk, ids.size() - off);
            fast_model.forward_prefill_chunk(std::span<const unsigned>(ids.data() + off, cnt));
        }
        fast_model.sync();
        const double pf_sec = std::chrono::duration<double>(FastClock::now() - pf_t0).count();
        if (stats) fast_model.print_prof("prefill");
        const std::uint64_t hdig = digest ? fast_model.hidden_digest() : 0ULL;

        // Decode: pure AR (mtp_k == 0) or speculative MTP K=1..3 verify
        gpu::Ids output;
        output.reserve(count);
        unsigned mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0;
        const auto dec_t0 = FastClock::now();
        unsigned next = fast_model.select_next();
        output.push_back(next);
        std::ofstream stream_file;
        if (!stream_out_path.empty()) {
            stream_file.open(stream_out_path, std::ios::binary | std::ios::trunc);
            if (!stream_file) throw std::runtime_error("cannot open --stream-out " + stream_out_path);
        }
        auto emit_tok = [&](unsigned tid) {
            if (!stream_tokens) return;
            const std::string piece = tok.decode(std::span<const unsigned>(&tid, 1));
            if (!stream_out_path.empty()) {
                stream_file.write(piece.data(), static_cast<std::streamsize>(piece.size()));
                stream_file.flush();
            }
            std::cout.write(piece.data(), static_cast<std::streamsize>(piece.size()));
            std::cout.flush();
        };
        if (stream_tokens) {
            std::cout << "--- STREAM BEGIN ---\n" << std::flush;
            emit_tok(next);
        }
        auto last_progress_tp = FastClock::now();
        std::size_t last_progress_gen = 1U;
        auto maybe_progress = [&]() {
            if (!stream_tokens) return;
            const auto now = FastClock::now();
            if (output.size() - last_progress_gen >= 128U ||
                std::chrono::duration<double>(now - last_progress_tp).count() >= 5.0) {
                const double el = std::chrono::duration<double>(now - dec_t0).count();
                const double rate = double(output.size() > 1 ? output.size() - 1 : 0) / std::max(el, 1e-9);
                std::cerr << "[progress] tok=" << output.size() << "/" << count
                          << " rate=" << rate << " tok/s";
                if (mtp_drafted > 0)
                    std::cerr << " mtp_acc=" << (100.0 * double(mtp_accepted) / double(mtp_drafted)) << "%";
                std::cerr << "\n" << std::flush;
                last_progress_tp = now;
                last_progress_gen = output.size();
            }
        };
        if (mtp_k == 0 || !fast_model.has_mtp()) {
            for (unsigned step = 1; step < count; ++step) {
                if (next == stop) break;
                if (fast_model.cuda_graphs_enabled()) {
                    next = fast_model.forward_token_and_select(next);
                } else {
                    fast_model.forward_token(next);
                    next = fast_model.select_next();
                }
                output.push_back(next);
                emit_tok(next);
                maybe_progress();
            }
        } else {
            while (output.size() < count && next != stop) {
                // Reserve the bonus in both modes. K=0 uses verify_batch's
                // single-token AR path and leaves the draft cursor unchanged.
                const unsigned k_draft = fast_model.suggest_mtp_k(unsigned(count - output.size()), 3U);
                const bool adaptive = fast_model.adaptive_mtp_enabled();
                const auto draft_start = adaptive ? FastClock::now() : FastClock::time_point{};
                const unsigned mtp_start = fast_model.mtp_used();
                std::array<unsigned, 4> guesses{};
                unsigned n_guess = 0;
                const float *h_prev = fast_model.hidden_ptr();
                unsigned tok_in = next;
                for (unsigned i = 0; i < k_draft; ++i) {
                    const unsigned g = fast_model.draft_next(h_prev, tok_in, fast_model.mtp_h_ptr(i));
                    guesses[n_guess++] = g;
                    h_prev = fast_model.mtp_h_ptr(i);
                    tok_in = g;
                    if (g == stop) break;
                }
                std::array<unsigned, 4> v_ids{};
                v_ids[0] = next;
                for (unsigned i = 0; i < n_guess; ++i) v_ids[i + 1U] = guesses[i];
                const unsigned BM = 1U + n_guess;
                const auto verify_start = adaptive ? FastClock::now() : FastClock::time_point{};
                const auto truth = fast_model.verify_batch(std::span<const unsigned>(v_ids.data(), BM));
                const auto verify_end = adaptive ? FastClock::now() : FastClock::time_point{};
                unsigned accepted = 0;
                while (accepted < n_guess && truth[accepted] == guesses[accepted] && truth[accepted] != stop)
                    ++accepted;
                const unsigned bonus = truth[accepted];
                if (adaptive) {
                    using Millis = std::chrono::duration<double, std::milli>;
                    fast_model.observe_mtp_round(n_guess, accepted, Millis(verify_start - draft_start).count(),
                                                 Millis(verify_end - verify_start).count());
                }
                fast_model.rollback_verify(accepted + 1U, BM);
                if (n_guess > 0U && accepted == n_guess && bonus != stop && output.size() + accepted + 1U < count) {
                    fast_model.warm_mtp_kv_from_ver_hidden(n_guess - 1U, mtp_start + n_guess);
                    fast_model.set_mtp_used(mtp_start + n_guess + 1U);
                } else {
                    fast_model.set_mtp_used(mtp_start + std::min<unsigned>(n_guess, accepted + 1U));
                }

                mtp_rounds++;
                mtp_drafted += n_guess;
                mtp_accepted += accepted;
                for (unsigned i = 0; i < accepted && output.size() < count; ++i) {
                    output.push_back(guesses[i]);
                    emit_tok(guesses[i]);
                }
                if (output.size() < count) {
                    output.push_back(bonus);
                    emit_tok(bonus);
                }
                maybe_progress();
                next = bonus;
            }
        }
        const double dec_sec = std::chrono::duration<double>(FastClock::now() - dec_t0).count();
        const unsigned gen_n = output.size() > 1 ? unsigned(output.size() - 1) : 0U;

        if (ts_bank) {
            if (hint_recorder && !capture_hint_prior_path.empty()) {
                hint_recorder->write_atomic(capture_hint_prior_path, ts_bank->hint_prior_descriptor(),
                                            recipe::top_k, "strix/nemochonk-hint-prior-v1");
                if (stats) {
                    std::cerr << "hint-prior captured: path=" << capture_hint_prior_path
                              << " symbols=" << hint_recorder->symbol_count()
                              << " observations=" << hint_recorder->observation_count() << "\n";
                }
            }
            if (stats) {
                auto c = ts_bank->counts();
                std::cerr << "TierStream tiers device " << c.device << " host " << c.host << " file " << c.file
                          << " overlap " << c.overlap << " disk-reads " << c.disk_reads << " held "
                          << c.held_units << " held-evicted " << c.held_evicted << " held-file-reads "
                          << c.held_file_reads << " held-writeback " << c.held_writeback_bytes
                          << " B landings " << c.landing_issued << " promoted " << c.landing_promoted << "\n";
            }
            std::cerr << "TierStream expert D2H " << ts_bank->finish() << " B\n";
        }
        if (stats) {
            std::cerr << "load time " << load_sec << " s (dense " << fast_model.dense_gib()
                      << " GiB, head " << fast_model.head_gib() << " GiB)\n";
            std::cerr << "timing load " << load_sec << " s prefill " << pf_sec << " s ("
                      << (pf_sec > 0 ? double(ids.size()) / pf_sec : 0.0) << " tok/s, " << ids.size()
                      << " tok) decode " << dec_sec
                      << " s (" << (dec_sec > 0 && gen_n ? double(gen_n) / dec_sec : 0.0) << " tok/s, " << gen_n
                      << " steps after 1st)\n";
            std::cerr << "path cuda-fast-bf16-ts prefill_chunk " << prefill_chunk
                      << " cuda_graphs " << fast_model.graphs_captured() << "/" << fast_model.graphs_replayed()
                      << " ragged_layers " << ts_slot_offset << " mtp_k " << mtp_k << "\n";
            if (mtp_k > 0) {
                std::cerr << "MTP rounds " << mtp_rounds << " drafted " << mtp_drafted
                          << " accepted " << mtp_accepted
                          << " accept_rate " << (mtp_drafted ? double(mtp_accepted) / double(mtp_drafted) : 0.0)
                          << " tok_per_round " << (mtp_rounds ? double(gen_n) / double(mtp_rounds) : 0.0) << "\n";
            }
            if (const auto env_desc = strix::envcfg::describe(); !env_desc.empty())
                std::cerr << env_desc;
        }
        if (digest)
            std::cerr << "hidden digest " << hdig << "\n";
        for (auto id : output)
            std::cerr << id << " ";
        std::cerr << "\n";
        if (stream_tokens)
            std::cout << "\n--- STREAM END ---\n" << std::flush;
        else
            std::cout << tok.decode(output) << "\n";
        return 0;
    }
#endif
    using LoadClock = std::chrono::steady_clock;
    const auto load_t0 = LoadClock::now();
    Runner model(root, cap);
    if (use_ragged) {
        if (experts.empty())
            throw std::invalid_argument("--ragged-compact requires --experts-dir");
        if (paired)
            throw std::invalid_argument("--ragged-compact does not support --ep2-rank yet");
        const auto desc_path = descriptor(experts);
        model.validate(desc_path, contract.experts);
        if (model.layout != gpu::Layout::planar)
            throw std::invalid_argument("--ragged-compact requires planar x-nemochonk-mxfp4-e8m0 experts");
        auto desc_doc = load(desc_path);
        const auto &sources = field(desc_doc, "sources").as_array();
        std::vector<std::string> layer_paths;
        layer_paths.reserve(sources.size());
        for (const auto &src : sources)
            layer_paths.push_back(field(src, "path").as_string());
        moe::ragged::Geometry geom;
        geom.hidden = contract.hidden;
        geom.latent = contract.latent;
        geom.n_experts = contract.experts;
        geom.group_size = 32;
        geom.align_pad = 32;
        model.ragged = std::make_unique<ragged_bank::RaggedExpertBank>();
        model.ragged->load(geom, layer_paths, ragged_layers, true);
        // Reserve enough projection cache for the dense trunk without squeezing UMA.
        const size_t trunk_bytes = model.trunk();
#ifdef STRIX_ROW_TIERSTREAM
        const size_t avail = gpu::available_host();
        device = std::min<size_t>(vram ? size_t(vram * gib) - state : trunk_bytes,
                                  avail > 4 * gib ? std::min(trunk_bytes, avail - 4 * gib) : trunk_bytes);
#else
        device = vram ? std::min(size_t(vram * gib) - state, trunk_bytes) : trunk_bytes;
#endif
        host = 0;
    }
#ifdef STRIX_ROW_TIERSTREAM
    if (experts.empty() && (!options.seed.empty() || !options.save.empty() || !options.dirs.empty() ||
                            options.pinned != TS_BUDGET_AUTO || hit_graphs || paired))
        throw std::invalid_argument("TierStream options require --experts-dir");
    std::vector<std::string> paths;
    std::string temp_desc_path;
    gpu::TierSplit split{};
    if (!experts.empty()) {
        const auto full_desc_path = descriptor(experts);
        if (use_ragged) {
            // Unblock --ragged-compact with TierStream: compact layers [0, ragged_layers)
            // stay resident in RaggedExpertBank, and only the remaining layers
            // [ragged_layers, total_layers) are opened in TierStream.
            const auto full_banks = model.banks;
            const auto compact_bytes = model.ragged ? model.ragged->total_compact_bytes : 0ULL;
            if (ragged_layers < full_banks) {
                auto desc_doc = load(full_desc_path);
                const auto &orig_sources = field(desc_doc, "sources").as_array();
                const auto &orig_layers = field(desc_doc, "layers").as_array();
                serve::Json::Array new_sources, new_layers;
                for (size_t i = ragged_layers; i < orig_sources.size(); ++i)
                    new_sources.push_back(orig_sources[i]);
                for (size_t i = ragged_layers; i < orig_layers.size(); ++i) {
                    serve::Json layer_copy = orig_layers[i];
                    layer_copy.set("index", int(i - ragged_layers));
                    if (auto *parts_p = layer_copy.find("parts")) {
                        auto parts_copy = parts_p->as_array();
                        for (auto &part : parts_copy)
                            part.set("source", int(i - ragged_layers));
                        layer_copy.set("parts", std::move(parts_copy));
                    }
                    new_layers.push_back(std::move(layer_copy));
                }
                desc_doc.set("sources", std::move(new_sources));
                desc_doc.set("layers", std::move(new_layers));
                temp_desc_path = (std::filesystem::temp_directory_path() /
                                  ("strix_ts_ragged_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json"))
                                     .string();
                {
                    std::ofstream tf(temp_desc_path);
                    tf.exceptions(std::ios::failbit | std::ios::badbit);
                    tf << desc_doc.dump();
                }
                paths.push_back(temp_desc_path);
                model.ts_slot_offset = ragged_layers;
                const size_t effective_vram =
                    vram ? (size_t(vram * gib) > compact_bytes ? size_t(vram * gib) - compact_bytes : state + 1) : 0;
                strix::tier::Overrides platform_defaults{};
#ifdef __HIPCC__
                platform_defaults.bank_keep = 0U;
                platform_defaults.disk_queue = std::optional<unsigned>(8U);
#endif
                const auto tier_policy = strix::nemochonk::tier_policy(policy_overrides, {}, platform_defaults);
                options.policy = tier_policy;
                options.rows = serial ? 1 : 1 + depth;
                options.landings = tier_policy.landings_per_lookahead * unsigned(ahead);
                if (options.auto_seed_path.empty())
                    options.auto_seed_path = strix::nemochonk::auto_seed_file(full_desc_path, ragged_layers);
                split = gpu::split_tiers(effective_vram, size_t(ram * gib), state, 2 * gib, model.trunk(),
                                         unsigned(paths.size()), options);
                device = split.projection_cache;
                host = 0;
                if (stats)
                    std::cerr << "ragged-compact + TierStream: compacted=" << ragged_layers
                              << " (" << double(compact_bytes) / double(gib) << " GiB) tierstream_layers="
                              << (full_banks - ragged_layers) << " proj_cache="
                              << double(split.projection_cache) / double(gib) << " GiB ts_vram="
                              << double(split.device_per_rank) / double(gib) << " GiB ts_ram="
                              << double(split.host_per_rank) / double(gib) << " GiB\n";
            }
        } else {
#ifdef __HIPCC__
            // Two rank-local descriptors can share one UMA device for EP2 validation.
            if (auto separator = experts.find(';'); separator != std::string::npos) {
                if (paired)
                    throw std::invalid_argument("--ep2-rank takes this rank's descriptor only");
                paths.push_back(descriptor(experts.substr(0, separator)));
                experts.erase(0, separator + 1);
            }
#endif
            paths.push_back(descriptor(experts));
            strix::tier::Overrides platform_defaults{};
#ifdef __HIPCC__
            platform_defaults.bank_keep = 0U;
            platform_defaults.disk_queue = std::optional<unsigned>(8U);
#endif
            const auto tier_policy = strix::nemochonk::tier_policy(policy_overrides, {}, platform_defaults);
            options.policy = tier_policy;
            options.rows = serial ? 1 : 1 + depth;
            options.landings = tier_policy.landings_per_lookahead * unsigned(ahead);
            // The projection cache is sized from the checkpoint. A trunk smaller
            // than its share leaves the difference to the expert arena.
            split = gpu::split_tiers(size_t(vram * gib), size_t(ram * gib), state, 2 * gib, model.trunk(),
                                     unsigned(paths.size()), options);
            device = split.projection_cache;
            host = 0;
        }
    }
#endif
    model.projections = gpu::ProjectionStore(device, host);
    model.first_selection = probability;
    model.stats = stats;
#ifdef STRIX_ROW_TIERSTREAM
    // A paired process holds one rank of two. Otherwise every descriptor is local.
    const unsigned world = paired ? 2 : unsigned(paths.size());
    if (!paths.empty())
        model.site = std::make_unique<gpu::GatedSite>(block_bytes / 512, contract.experts);
    for (unsigned i = 0; i < paths.size(); ++i) {
        auto layout = model.layout;
        auto layers = model.banks;
        model.validate(paths[i], contract.experts / world);
        if (i && (layout != model.layout || layers != model.banks))
            throw std::runtime_error("inconsistent EP2 descriptors");
        model.site->banks.push_back(open_bank(paths[i], options, model.banks, split.device_per_rank,
                                              split.host_per_rank, paired ? unsigned(pair_rank) : i, world,
                                              unsigned(paths.size()), model.ts_slot_offset));
    }
    if (model.site) {
        model.deferred_admits.clear();
        for (auto &bank : model.site->banks) {
            auto lease = bank->lease();
            model.deferred_admits.emplace_back(lease.first, lease.units);
        }
#if __has_include(<tierstream/dg_matrix.h>)
        model.early_dispatchers.clear();
        bool any_early = false;
        for (auto &bank : model.site->banks) {
            auto d = EarlyExpert::open(bank->context());
            any_early = any_early || (d != nullptr);
            model.early_dispatchers.push_back(std::move(d));
        }
        if (any_early) {
            if (hit_graphs)
                std::cerr << "warning: STRIX_EARLY_GATE_UP=1 bypasses HIP hit graphs for early-dispatched rows\n";
            auto *dispatchers = &model.early_dispatchers;
            model.site->early = std::make_unique<gpu::GatedSite::EarlyHooks>(gpu::GatedSite::EarlyHooks{
                [dispatchers](size_t b, int gated_layer, const gpu::ExpertCall &call) -> bool {
                    if (b >= dispatchers->size() || !(*dispatchers)[b])
                        return false;
                    if (call.width != contract.latent || call.hidden != contract.hidden)
                        return false;
                    EarlyExpert::begin(*(*dispatchers)[b], gated_layer, call);
                    return true;
                },
                [dispatchers](size_t b, int local_unit, const gpu::ExpertCall &call,
                              std::span<const gpu::Byte> resident, gpu::Queue queue) -> bool {
                    if (b >= dispatchers->size() || !(*dispatchers)[b])
                        return false;
                    return EarlyExpert::down(*(*dispatchers)[b], local_unit, call, resident.data(), queue);
                },
                [dispatchers](size_t b) {
                    if (b < dispatchers->size() && (*dispatchers)[b])
                        (*dispatchers)[b]->finish();
                }});
        }
#endif
    }
#ifdef __HIPCC__
    if (hit_graphs)
        model.site->capture(model.banks);
#endif
#ifdef STRIX_ROW_EP2
    // Opened after the load: the peer may load slower and the opener waits.
    dist::OpenedTransport opened;
    std::unique_ptr<exec::ep_rows::SlotLink> link;
    if (paired) {
        dist::PairOptions wait;
        wait.timeout = std::chrono::seconds(pair_wait);
        wait.print_receipt = true;
        opened = dist::open_pair(pair_spec(pair_peer, unsigned(pair_rank)), std::uint32_t(pair_rank), wait);
        agree(*opened.host, unsigned(pair_rank), model, root, ids,
              {count, depth, probe.empty() ? 0U : mtp_probe ? 2U : 1U, cap});
        link = std::make_unique<exec::ep_rows::SlotLink>(*opened.host, unsigned(pair_rank), contract.experts,
                                                         contract.top_k, contract.latent);
        model.site->join = [&](std::span<const unsigned> routed, std::span<float> slots) {
            link->join(routed, slots);
        };
        std::cerr << "EP2 rank " << pair_rank << " of 2 over " << opened.host->name() << ", experts "
                  << link->slice().first << ".." << link->slice().first + link->slice().count - 1 << "\n";
    }
    const dist::PairAbortOnUnwind abort_on_failure(opened.host.get(), std::uint32_t(paired ? pair_rank : 0));
    auto finish = [&] {
        model.finish();
        if (link)
            std::cerr << "EP2 slot rounds " << link->rounds() << " wire " << link->bytes() << " B\n";
    };
#else
    auto finish = [&] { model.finish(); };
#endif
#else
    auto finish = [&] { model.finish(); };
    if (!experts.empty() && !use_ragged) {
        auto path = descriptor(experts);
        model.validate(path, 512);
        model.dir = std::filesystem::path(path).parent_path().string();
        if (model.dir.empty())
            model.dir = ".";
    }
#endif
    if (!probe.empty()) {
        std::ofstream f(probe, std::ios::binary);
        f.exceptions(std::ios::failbit | std::ios::badbit);
        if (mtp_probe) {
            Vec h = model.embed(1), lm(64 * D);
            weight::check_read(weight::read_float_slice(model.w.require("output.weight", {262144, D}), lm));
            unsigned id = 35909;
            for (unsigned step = 0; step < 3; step++) {
                h = model.draft(h, id);
                auto logits = gpu::project(lm, h, 64);
                id = std::max_element(logits.begin(), logits.end()) - logits.begin();
                float token = float(id);
                f.write(reinterpret_cast<const char *>(h.data()), h.size() * sizeof(float));
                f.write(reinterpret_cast<const char *>(&token), sizeof(token));
            }
            finish();
            return 0;
        }
        for (auto id : {1U, 35909U}) {
            auto lanes = model.initial(id);
            model.gdp(0, lanes);
            f.write((char *)lanes.data(), lanes.size() * 4);
            model.block(5, 0, lanes);
            f.write((char *)lanes.data(), lanes.size() * 4);
        }
        finish();
        return 0;
    }
    if (!trace_path.empty()) {
        model.trace.exceptions(std::ios::failbit | std::ios::badbit);
        model.trace.open(trace_path, std::ios::binary);
    }
#ifndef __HIPCC__
    if (screened)
        model.screen = std::make_unique<gpu::ScreenedHead>(
            model.w.require("output.weight", {262144, D}).payload, 262144, D, core::screened_head_plan::plane_bits());
#endif
    const unsigned stop = tok.special("</s>");
    unsigned unused = 0;
    auto &cursor = depth ? model.caches.try_emplace(92, cap, 256, 128, 2048, false).first->second.used : unused;
    spec::DraftBudget drafts;
    drafts.limit = depth;
    drafts.dynamic = dynamic && depth;
    const double load_sec = std::chrono::duration<double>(LoadClock::now() - load_t0).count();
    if (stats)
        std::cerr << "load time " << load_sec << " s\n";
    gpu::Ids output;
    Vec h;
    const auto pf_t0 = LoadClock::now();
    double pf_sec = 0.0, dec_sec = 0.0;
    if (serial) {
        for (auto id : ids)
            h = model.target(id);
        pf_sec = std::chrono::duration<double>(LoadClock::now() - pf_t0).count();
        model.mark(h);
        const auto dec_t0 = LoadClock::now();
        output = gpu::greedy(
            h, count, stop, depth,
            [&](unsigned id) {
                auto hidden = model.target(id);
                model.mark(hidden);
                return hidden;
            },
            [&](const Vec &x, unsigned id) { return model.draft(x, id); },
            [&](Row x) { return model.select(x); }, cursor);
        dec_sec = std::chrono::duration<double>(LoadClock::now() - dec_t0).count();
    } else {
        // Prompt rows run layer-major. With DG_PREFILL_TRANSIENT=1 each layer
        // holds its sorted expert union once, in borrowed slots. Otherwise a
        // tile is the rows one export carries.
        size_t tile = 256;
#ifdef STRIX_ROW_TIERSTREAM
        if (model.site) {
            model.lookahead = unsigned(ahead);
            model.hold = envcfg::flag("DG_PREFILL_TRANSIENT", false);
            if (!model.hold)
                tile = options.rows;
        }
#endif
        const std::span<const unsigned> prompt_rows(ids);
        for (size_t at = 0; at < ids.size(); at += tile)
            h = std::move(model.window(prompt_rows.subspan(at, std::min(tile, ids.size() - at)), false).back());
        pf_sec = std::chrono::duration<double>(LoadClock::now() - pf_t0).count();
        model.hold = false;
        model.mark(h);
        model.count_cold = drafts.dynamic;
        using Clock = std::chrono::steady_clock;
        auto seconds = [](Clock::duration d) { return std::chrono::duration<double>(d).count(); };
        std::vector<Vec> pending;
        double pass = 0, wait = 0, drafting = 0;
        unsigned steps = 0;
        const auto dec_t0 = Clock::now();
        output = gpu::greedy_window(
            h, count, stop,
            [&](std::span<const unsigned> inputs) {
#ifdef STRIX_ROW_TIERSTREAM
                if (model.count_cold) {
                    model.flags.clear();
                    for (auto &bank : model.tiers())
                        model.flags.push_back(bank->on_device());
                }
#endif
                const auto before = model.waited();
                const auto start = Clock::now();
                pending = model.window(inputs, inputs.size() > 1);
                pass = seconds(Clock::now() - start);
                wait = model.waited() - before;
                return pending;
            },
            [&](unsigned kept, unsigned total) {
                model.rollback(kept, total);
                for (unsigned i = 0; i < kept; i++)
                    model.mark(pending[i]);
                drafts.observe(total, kept - 1, std::max(0., pass - wait), wait, model.cold,
                               steps ? drafting / steps : -1);
                drafting = 0;
                steps = 0;
            },
            [&](const Vec &x, unsigned id) {
                const auto start = Clock::now();
                auto hidden = model.draft(x, id);
                drafting += seconds(Clock::now() - start);
                ++steps;
                return hidden;
            },
            [&](Row x) { return model.pick(x, drafts.dynamic); }, drafts, cursor);
        dec_sec = seconds(Clock::now() - dec_t0);
    }
    finish();
    if (stats) {
        const unsigned gen_n = output.size() > 1 ? unsigned(output.size() - 1) : 0U;
        std::cerr << "timing load " << load_sec << " s prefill " << pf_sec << " s ("
                  << (pf_sec > 0 ? double(ids.size()) / pf_sec : 0.0) << " tok/s) decode " << dec_sec
                  << " s (" << (dec_sec > 0 && gen_n ? double(gen_n) / dec_sec : 0.0) << " tok/s, " << gen_n
                  << " steps after 1st)\n";
        std::cerr << "profile " << (quick ? profile::name(tier) : "exact") << " rows "
                  << (serial ? "serial" : "sweep") << " prompt " << ids.size() << " head "
                  << (screened ? "screened" : "full") << " lookahead " << ahead << " drafts " << depth
                  << (drafts.dynamic ? " dynamic" : " fixed") << " windows " << drafts.windows << " drafted "
                  << drafts.drafted << " accepted " << drafts.accepted << " refused " << drafts.refused
                  << " dropped " << drafts.dropped << "\n";
        if (const auto env_desc = strix::envcfg::describe(); !env_desc.empty())
            std::cerr << env_desc;
    }
    if (digest)
        std::cerr << "hidden digest " << model.digest << "\n";
    for (auto id : output)
        std::cerr << id << " ";
    std::cerr << "\n";
    std::cout << tok.decode(output) << "\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
