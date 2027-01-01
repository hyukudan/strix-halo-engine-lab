#pragma once
#include "strix/exec/tierstream_policy.hpp"
#include "strix/exec/gated_layer_map.hpp"
#include "strix/exec/prefill_lookahead_policy.hpp"
#include "strix/exec/gpu_rows.cuh"
#ifdef __HIPCC__
#include "strix/exec/hip_graph_cache.hpp"
#endif
#include "core/sha256.hpp"
#include "strix/serve/json.hpp"
#include "strix/tier/hint_prior.hpp"
#include "strix/tier/runtime_tier_plan.hpp"
#include <tierstream/recipes/moe_tiers.hpp>
#include <tierstream/residency_seed.hpp>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <utility>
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

namespace detail {
template<class Context>
constexpr bool has_ts_dg_set_epoch_scale() noexcept {
    return requires(Context *ctx, uint32_t layers) {
        ts_dg_set_epoch_scale(ctx, layers);
    };
}

template<class Context>
constexpr bool has_ts_dg_window_hint() noexcept {
    return requires(Context *ctx, const int32_t *symbols, const float *weights, uint32_t rows) {
        ts_dg_window_hint(ctx, symbols, weights, rows);
    };
}

template<class Context>
constexpr bool has_ts_dg_winpf_set() noexcept {
    return requires(Context *ctx, ts_dg_winpf_params *params) {
        ts_dg_winpf_defaults(params);
        ts_dg_winpf_set(ctx, params);
    };
}

template<class Context>
constexpr bool has_ts_dg_make_resident_weighted() noexcept {
    return requires(Context *ctx, int g, const int32_t *ids, const uint32_t *weights, int n) {
        ts_dg_make_resident_weighted(ctx, g, ids, weights, n);
    };
}

template<class Context>
inline ss_status call_ts_dg_make_resident_weighted(
    Context *ctx, int g, const int32_t *ids, const uint32_t *weights, int n) {
    if constexpr (has_ts_dg_make_resident_weighted<Context>()) {
        return ts_dg_make_resident_weighted(ctx, g, ids, weights, n);
    } else {
        (void)weights;
        return ts_dg_make_resident(ctx, g, ids, n);
    }
}

inline uint64_t parse_hex_u64(const std::string &hex) {
    if (hex.size() != 16U)
        throw std::invalid_argument("descriptor hash entry must be 16 hex chars");
    uint64_t value = 0;
    for (char c : hex) {
        value <<= 4U;
        if (c >= '0' && c <= '9') value |= uint64_t(c - '0');
        else if (c >= 'a' && c <= 'f') value |= uint64_t(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') value |= uint64_t(c - 'A' + 10);
        else throw std::invalid_argument("descriptor hash entry contains non-hex character");
    }
    return value;
}

// Automatically configures TierStream decode heat epoch scaling when linked
// against a TierStream ABI exposing ts_dg_set_epoch_scale(ctx, layers),
// preventing per-layer heat over-decay (e.g. 36x on a 36-layer model).
// Safe no-op on older TierStream headers via C++20 requires.
template<class Context>
inline bool try_set_epoch_scale(Context *ctx, uint32_t layers) {
    if (!ctx || !layers)
        return false;
    if constexpr (!has_ts_dg_set_epoch_scale<Context>()) {
        (void)layers;
        return false;
    } else {
        return static_cast<int>(ts_dg_set_epoch_scale(ctx, layers)) == 0;
    }
}

inline std::string read_binary_file(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot read " + path);
    return std::string{std::istreambuf_iterator<char>(in), {}};
}
} // namespace detail

// Decode heat epoch scale: 1 when the caller opens one TierStream token per
// full forward pass (begin_pass / end_pass), or gated_layers for legacy
// one-token-per-layer callers (begin / end). Returns 0 when there are no gated
// layers.
inline constexpr uint32_t resolve_epoch_scale(uint32_t gated_layers, bool single_pass_tokens) noexcept {
    if (!gated_layers)
        return 0;
    return single_pass_tokens ? 1U : gated_layers;
}

// Build HintPriorDescriptor from a parsed strix-stream/desc-v1 JSON document.
// Matches TierStream's gated-layer selection and identity fields.
inline tier::HintPriorDescriptor hint_prior_descriptor_from_json(const serve::Json &doc) {
    tier::HintPriorDescriptor out;
    const auto *layers_val = doc.find("layers");
    if (!layers_val)
        return out;
    for (const auto &lj : layers_val->as_array()) {
        const auto *kind = lj.find("kind");
        const auto *n_units = lj.find("n_units");
        const auto *parts_val = lj.find("parts");
        if (!kind || kind->as_string() != "moe" || !n_units || n_units->as_int() <= 0 || !parts_val ||
            parts_val->as_array().empty())
            continue;
        tier::HintPriorLayer layer;
        if (const auto *idx = lj.find("index"))
            layer.index = uint32_t(idx->as_int());
        layer.n_units = uint32_t(n_units->as_int());
        if (const auto *ub = lj.find("unit_bytes"))
            layer.unit_bytes = uint64_t(ub->as_int());
        uint64_t sum = 0;
        for (const auto &pj : parts_val->as_array()) {
            tier::HintPriorPart part;
            if (const auto *off = pj.find("offset")) part.offset = uint64_t(off->as_int());
            if (const auto *b = pj.find("bytes")) part.bytes = uint64_t(b->as_int());
            if (const auto *st = pj.find("stride")) part.stride = uint64_t(st->as_int());
            else part.stride = part.bytes;
            sum += part.bytes;
            layer.parts.push_back(part);
        }
        if (layer.unit_bytes == 0)
            layer.unit_bytes = sum;
        if (const auto *hashes = lj.find("hash")) {
            for (const auto &hj : hashes->as_array())
                layer.hash.push_back(detail::parse_hex_u64(hj.as_string()));
        }
        out.gated_layers.push_back(std::move(layer));
    }
    return out;
}

// Load and validate an auto-seed file against the descriptor SHA-256 and
// per-layer unit geometry. Returns true when a valid seed was loaded; returns
// false (leaving `out` with its expected sha256/units and empty rankings) when
// the file does not exist or fails SHA/geometry/format validation.
inline bool load_auto_residency_seed(const std::string &path, const std::string &sha256,
                                     const std::vector<uint32_t> &units, tierstream::ResidencySeed &out,
                                     std::string *reason = nullptr) {
    out.sha256 = sha256;
    out.units = units;
    out.pinned.clear();
    out.hot.clear();
    out.counts.clear();
    if (path.empty())
        return false;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec)
        return false;
    try {
        std::ifstream in(path);
        if (!in) {
            if (reason) *reason = "cannot open auto seed " + path;
            return false;
        }
        out = tierstream::read_residency_seed(in, sha256, units);
        return true;
    } catch (const std::exception &e) {
        out.sha256 = sha256;
        out.units = units;
        out.pinned.clear();
        out.hot.clear();
        out.counts.clear();
        if (reason) *reason = e.what();
        return false;
    }
}

// Atomically write a tierstream::ResidencySeed via temp file + atomic replace.
inline void write_residency_seed_atomic(const std::string &path, const tierstream::ResidencySeed &seed) {
    std::ostringstream oss;
    tierstream::write_residency_seed(oss, seed);
    tier::atomic_write_file(path, oss.str());
}

struct TierOptions {
    std::string dirs, seed, save;
    // Optional explicit auto-seed file path (e.g. persistent path when opening a
    // temporary compacted descriptor). Empty defaults to `<desc_path>.residency`.
    std::string auto_seed_path;
    // Optional tierstream/hint-prior-v1 and scored-eviction profile files.
    // Empty defaults preserve exact legacy behavior for existing callers.
    std::string prior_path, score_profile_path;
    uint64_t pinned = TS_BUDGET_AUTO;
    bool explicit_ram = false;
    // Rows one export may carry, and landing blocks for between-layer predictions.
    unsigned rows = 1, landings = 0;
    // Device units that may keep a clean host copy. Negative keeps the recipe's value.
    int clean_copies = -1;
    // True for 1-token-per-pass callers (epoch_scale = 1); false for legacy
    // 1-token-per-layer callers (epoch_scale = gated_layers).
    bool single_pass_tokens = false;
    // Model top_k per row for ts_dg_winpf_set when policy->winpf.enable is true.
    // Strictly unused while winpf.enable == false (default).
    uint32_t winpf_top_k = 0;
    // Optional resolved TierPolicy and per-layer weights from TOML.
    // Empty defaults preserve exact legacy behavior for existing callers.
    std::optional<tier::TierPolicy> policy;
    std::vector<uint32_t> layer_weights;
    // Optional explicit unit byte size override (e.g. rot-lut225/275/325).
    // Zero preserves exact recipe::unit_bytes default for MXFP4.
    uint64_t unit_bytes = 0;
};

// Gauges and counters of one bank, read between tokens.
struct TierCounts {
    uint64_t device, host, file, overlap, d2h_bytes, disk_reads, held_units, held_evicted, held_file_reads,
        held_writeback_bytes, landing_issued, landing_promoted;
};

struct TierSplit {
    size_t projection_cache, device_per_rank, host_per_rank;
};

// Free memory and fixed commitments of one node. trunk is the size of every
// matrix the projection cache can admit, as read from the checkpoint.
struct TierMemory {
    uint64_t device, host, state, host_state, trunk;
    unsigned ranks = 1;
    bool unified = false;
};

// Reserve the trunk and the streaming workspace before planning the expert
// arena. Unified memory is one physical pool for device and host allocations.
// The cache takes no more than the trunk needs and at most half the pool, so
// every byte the trunk cannot use reaches the expert planner.
inline TierSplit split_memory(TierMemory m) {
    if (!m.ranks || m.device <= m.state || m.host <= m.host_state)
        throw std::invalid_argument("insufficient memory for streaming");
    auto device = m.device - m.state, host = m.host - m.host_state;
    if (m.unified) {
        if (host <= m.state)
            throw std::invalid_argument("insufficient UMA");
        device = std::min(device, host - m.state);
    }
    auto cache = std::min<uint64_t>(m.trunk, device / 2);
    return {size_t(cache), size_t((device - cache) / m.ranks), size_t(host / m.ranks)};
}

inline TierSplit split_tiers(size_t vram, size_t ram, size_t state, size_t host_state,
                             size_t trunk, unsigned ranks, TierOptions &options) {
    TierMemory m{std::min<uint64_t>(vram ? vram : SIZE_MAX, available_device()),
                 std::min<uint64_t>(ram ? ram : SIZE_MAX, available_host()), state, host_state, trunk, ranks};
#ifdef __HIPCC__
    m.unified = true;
#endif
    auto split = split_memory(m);
    options.explicit_ram = ram != 0;
    if (options.pinned != TS_BUDGET_AUTO)
        options.pinned /= ranks;
    return split;
}

// A descriptor that lists every unit of a layer serves one rank through that
// rank's slice of each bank: the same sources and strides, a unit range and a
// file offset. Returns false for a descriptor that is already rank-local.
inline bool slice_units(serve::Json &doc, unsigned first, unsigned count) {
    bool sliced = false;
    for (auto &[name, layers] : doc.as_object()) {
        if (name != "layers")
            continue;
        for (auto &bank : layers.as_array()) {
            auto units = bank.find("n_units");
            if (!units || units->as_int() < 0)
                throw std::invalid_argument("descriptor layer has no unit count");
            auto total = uint64_t(units->as_int());
            if (total == count && !sliced)
                continue;
            if (total < uint64_t(first) + count)
                throw std::invalid_argument("descriptor does not hold this rank's units");
            bank.set("n_units", int(count));
            for (auto &[key, value] : bank.as_object()) {
                if (key == "parts") {
                    for (auto &part : value.as_array()) {
                        auto offset = part.find("offset"), stride = part.find("stride");
                        if (!offset || !stride || offset->as_int() < 0 || stride->as_int() <= 0)
                            throw std::invalid_argument("descriptor part has no offset and stride");
                        part.set("offset", offset->as_int() + int64_t(first) * stride->as_int());
                    }
                } else if ((key == "hash" || key == "benefit") && value.size()) {
                    auto &entries = value.as_array();
                    if (entries.size() != total)
                        throw std::invalid_argument("descriptor unit metadata");
                    value = serve::Json::Array(entries.begin() + first, entries.begin() + first + count);
                }
            }
            sliced = true;
        }
    }
    return sliced;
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
    tier::HintPriorDescriptor prior_desc_;
    std::string save, dirs;
    unsigned first, units;
    uint32_t gated_layers_ = 0, epoch_scale_ = 0;
    bool auto_seed_loaded_ = false;
    bool winpf_enabled_ = false;
    std::vector<uint32_t> rows;
    std::unique_ptr<Buffer<unsigned>> local;
    int g = -1;
    bool open = false;
    std::vector<int32_t> held;
    std::vector<uint32_t> held_weights;
    std::chrono::steady_clock::duration waited{};
    struct Wait {
        GatedBank &bank;
        std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        ~Wait() { bank.waited += std::chrono::steady_clock::now() - start; }
    };
    struct ResetRows {
        std::vector<uint32_t> &rows;
        ~ResetRows() noexcept { std::fill(rows.begin(), rows.end(), 0U); }
    };
    int gated(unsigned layer) const {
        int index = layer < rows.size() ? ts_dg_gated_index(ctx.get(), int(layer)) : -1;
        if (index < 0)
            throw std::out_of_range("DG layer");
        return index;
    }
    std::vector<int> gated_to_layer() const {
        return ::strix::exec::build_gated_to_layer_map(
            rows.size(), [&](unsigned layer) { return ts_dg_gated_index(ctx.get(), int(layer)); });
    }

  public:
    template<class Planner>
    GatedBank(const std::string &path, const TierOptions &options, unsigned start, unsigned count,
              size_t bytes, Planner planner)
        : save(options.save), dirs(options.dirs), first(start), units(count) {
        ts_desc *d = nullptr;
        std::ifstream file(path);
        std::string text{std::istreambuf_iterator<char>(file), {}};
        if (!file)
            throw std::runtime_error("cannot read " + path);
        auto doc = serve::parse_json(text);
        const bool sliced = slice_units(doc, start, count);
        prior_desc_ = hint_prior_descriptor_from_json(doc);
        if (sliced) {
            text = doc.dump();
            checked(ts_desc_from_json(text.data(), text.size(), &d));
        } else
            checked(ts_desc_from_file(path.c_str(), &d));
        desc.reset(d);
        rows.resize(ts_desc_n_layers(d));
        seed.sha256 = sliced ? core::sha256_hex(text.data(), text.size()) : core::sha256_file_hex(path);
        seed.units.assign(rows.size(), units);

        const bool want_auto_seed =
            options.seed == "auto" ||
            (options.seed.empty() && options.policy && options.policy->seed == tier::SeedMode::auto_);
        const bool want_auto_save =
            options.save == "auto" || (options.save.empty() && want_auto_seed);
        const std::string auto_path =
            !options.auto_seed_path.empty() ? options.auto_seed_path : (path + ".residency");

        if (want_auto_seed) {
            std::string reason;
            auto_seed_loaded_ = load_auto_residency_seed(auto_path, seed.sha256, seed.units, seed, &reason);
            if (!auto_seed_loaded_ && !reason.empty())
                std::fprintf(stderr, "residency: auto seed %s rejected (%s); cold start\n",
                             auto_path.c_str(), reason.c_str());
        } else if (!options.seed.empty() && options.seed != "none") {
            std::ifstream in(options.seed);
            seed = tierstream::read_residency_seed(in, seed.sha256, seed.units);
        }

        if (want_auto_save) {
            save = auto_path;
        } else if (options.save == "none") {
            save.clear();
        }
        ts_budget budget{};
        ts_options opt{};
        ts_plan *p = nullptr;
        checked(planner(d, seed, budget, opt, &p));
        plan.reset(p);
        if (options.policy)
            tier::apply(*options.policy, opt);
        if (!dirs.empty())
            opt.weight_dirs = dirs.c_str();
        if (options.clean_copies >= 0)
            opt.dg_inclusive_blocks = uint32_t(options.clean_copies);
        if (opt.dg_landing_blocks) {
            // A landing outlives the layers between its prediction and its demand.
            opt.dg_landing_ttl = options.policy ? options.policy->landing_ttl : 4U;
            opt.dg_landing_max_queued = ::strix::exec::available_prefetch(opt.dg_landing_blocks, 0, 24);
            // Probe the final descriptor and options, including the primary-only
            // and pinned cases. Never substitute a guessed depth for AUTO.
            if (opt.dg_disk_queue == TS_DG_DISK_QUEUE_AUTO && opt.dg_disk_tier) {
                constexpr uint64_t kGiB = 1ull << 30;
                ts_budget_in in{};
                ts_budget_in_defaults(&in);
                in.keys = uint32_t(ts_desc_total_units(d));
                in.slot_bytes = in.unit_bytes = (uint64_t(bytes) + 4095ULL) / 4096ULL * 4096ULL;
                in.arena_spares = uint32_t(ts_desc_n_layers(d)) * budget.dynamic_slots_per_layer +
                                  budget.ring_slots;
                in.host_spares = budget.host_spare_units;
                in.vram_total_bytes = budget.device_bytes;
                in.vram_margin_bytes = uint64_t(budget.margin_gib * double(kGiB)) + (1ull << 20);
                in.ram_total_bytes = budget.host_pinned_bytes;
                in.max_pinned_bytes = budget.host_pinned_bytes;
                in.load_staging_bytes = std::max(kGiB / 4, 4 * in.unit_bytes);
                checked(ts_budget_in_dg_library(&in, d, &opt));
                opt.dg_disk_queue = in.dg_disk_queue;
                if (!opt.dg_disk_staging)
                    opt.dg_disk_staging = in.staging;
            }
            if (opt.dg_disk_tier)
                ::strix::exec::ts_policy::checked_depth(opt.dg_disk_queue, opt.dg_disk_staging, 64, true);
        }
        std::string prior_bytes, score_profile_bytes;
        std::string effective_prior_path = options.prior_path;
        if (effective_prior_path.empty() && options.policy && options.policy->winpf.enable &&
            !options.policy->winpf.prior.empty() && options.policy->winpf.prior != "none") {
            effective_prior_path = options.policy->winpf.prior;
        }
        if (!effective_prior_path.empty() && effective_prior_path != "none") {
            prior_bytes = detail::read_binary_file(effective_prior_path);
            (void)tier::validate_hint_prior(
                std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t *>(prior_bytes.data()),
                                              prior_bytes.size()),
                prior_desc_);
            opt.dg_prior = prior_bytes.data();
            opt.dg_prior_len = uint64_t(prior_bytes.size());
        }
        if (!options.score_profile_path.empty()) {
            score_profile_bytes = detail::read_binary_file(options.score_profile_path);
            opt.dg_score_profile = score_profile_bytes.data();
            opt.dg_score_profile_len = uint64_t(score_profile_bytes.size());
        }
        ts_ctx *c = nullptr;
        checked(ts_open(d, &budget, p, &opt, &c));
        ctx.reset(c);
        gated_layers_ = 0;
        for (unsigned layer = 0; layer < rows.size(); ++layer)
            if (ts_dg_gated_index(c, int(layer)) >= 0)
                ++gated_layers_;
        (void)set_epoch_scale(resolve_epoch_scale(gated_layers_, options.single_pass_tokens));
        // Window prefetch (winpf) is strictly OFF by default; only enabled when
        // explicitly opted into via TierPolicy::winpf.enable == true.
        if (options.policy && options.policy->winpf.enable)
            (void)set_winpf(options.policy->winpf, options.winpf_top_k);
        checked(ts_dg_get_device_view(c, &view));
        uint64_t sum_parts = 0;
        for (uint32_t pi = 0; pi < view.n_parts; ++pi) {
            if (view.parts[pi].bytes % sizeof(uint4))
                throw std::runtime_error("invalid DG unit");
            sum_parts += view.parts[pi].bytes;
        }
        if (view.n_parts == 0 || view.n_parts > 2 || sum_parts != bytes)
            throw std::runtime_error("invalid DG unit");
    }
    // The slot table, arena and unit range a staging launch reads.
    struct Lease {
        const void *table, *base;
        uint64_t stride;
        int gated;
        unsigned first, units;
        bool operator==(const Lease &) const = default;
    };
    Lease lease() const { return {view.slot_of, view.parts[0].base, view.parts[0].stride, g, first, units}; }
    ts_ctx *context() const noexcept { return ctx.get(); }
    unsigned first_unit() const noexcept { return first; }
    unsigned unit_count() const noexcept { return units; }
    uint32_t gated_layer_count() const noexcept { return gated_layers_; }
    uint32_t epoch_scale() const noexcept { return epoch_scale_; }
    bool auto_seed_loaded() const noexcept { return auto_seed_loaded_; }
    bool winpf_enabled() const noexcept { return winpf_enabled_; }
    const tier::HintPriorDescriptor &hint_prior_descriptor() const noexcept { return prior_desc_; }
    // Between tokens. Configure TierStream window prefetch (strictly OFF by default).
    bool set_winpf(const tier::WinpfPolicy &policy, uint32_t top_k) {
        if (!ctx)
            return false;
        if (open)
            throw std::logic_error("GatedBank::set_winpf called inside an open token");
        if (policy.enable && (top_k < 1U || top_k > 64U))
            throw std::invalid_argument("GatedBank::set_winpf requires top_k in [1, 64] when enabled");
        if constexpr (!detail::has_ts_dg_winpf_set<ts_ctx>()) {
            (void)policy;
            (void)top_k;
            winpf_enabled_ = false;
            return false;
        } else {
            ts_dg_winpf_params params{};
            ts_dg_winpf_defaults(&params);
            params.enable = policy.enable ? 1U : 0U;
            params.prior_layers = policy.prior_layers;
            params.prior_pmin = policy.prior_pmin;
            if (policy.enable)
                params.top_k = top_k;
            checked(ts_dg_winpf_set(ctx.get(), &params));
            winpf_enabled_ = policy.enable;
            return true;
        }
    }
    bool set_epoch_scale(uint32_t scale) {
        if (!ctx || !scale)
            return false;
        const bool ok = detail::try_set_epoch_scale(ctx.get(), scale);
        if (ok)
            epoch_scale_ = scale;
        return ok;
    }
    bool set_single_pass_tokens(bool single_pass) {
        return set_epoch_scale(resolve_epoch_scale(gated_layers_, single_pass));
    }
    int gated_layer(unsigned layer) const { return gated(layer); }
    void sync_rows() { gate.join_rows(); }
    bool owns(unsigned id) const { return id - first < units; }
    // ids holds count rows of routes. One export serves their union.
    void begin(unsigned layer, const Buffer<unsigned> &ids, std::span<const unsigned> global,
               unsigned count = 1) {
        Wait wait{*this};
        auto c = ctx.get();
        g = gated(layer);
        auto routes = &ids;
        if (!global.empty()) {
            std::vector<unsigned> selected;
            for (auto id : global)
                if (owns(id))
                    selected.push_back(id - first);
            // No lease is taken. The staging launch returns before the table.
            if (selected.empty())
                return;
            local = std::make_unique<Buffer<unsigned>>(selected);
            routes = local.get();
        }
        gate.join_rows();
        {
            ResetRows reset_rows{rows};
            rows[layer] = count;
            checked(ts_begin(c, rows.data(), int(rows.size())));
        }
        open = true;
        try {
            checked(ts_dg_enqueue_begin(c, gate.stream));
            checked(ts_dg_enqueue_export(c, g, reinterpret_cast<const int32_t *>(routes->p), routes->n, 0, gate.stream));
            checked(ts_dg_enqueue_wait(c, g, gate.stream));
            gate.join();
        } catch (...) {
            open = false;
            (void)ts_end(c);
            local.reset();
            throw;
        }
    }
    void stage(const unsigned *id, Byte *dst, Queue queue) {
        stage_unit<<<512, 256, 0, queue>>>(view, g, id, first, units, reinterpret_cast<uint4 *>(dst));
    }
    void end() {
        if (!std::exchange(open, false))
            return;
        gate.join_rows();
        checked(ts_dg_enqueue_end(ctx.get(), gate.stream));
        checked(ts_end(ctx.get()));
        local.reset();
    }
    // Single-token multi-layer pass (DS41 pattern): open one TierStream token
    // on `stream` before the layer loop, export/wait each gated layer on the
    // same stream, and close once at the end of the forward pass.
    void begin_pass(Queue stream, unsigned active_layers = 0, unsigned row_count = 1) {
        Wait wait{*this};
        auto c = ctx.get();
        const unsigned n = static_cast<unsigned>(rows.size());
        {
            ResetRows reset_rows{rows};
            std::fill(rows.begin(), rows.end(), 0U);
            const unsigned lim = (active_layers == 0 || active_layers >= n) ? n : active_layers;
            for (unsigned i = 0; i < lim; ++i)
                rows[i] = row_count ? row_count : 1U;
            gate.join_rows();
            checked(ts_begin(c, rows.data(), int(rows.size())));
        }
        open = true;
        try {
            checked(ts_dg_enqueue_begin(c, stream));
        } catch (...) {
            open = false;
            (void)ts_end(c);
            throw;
        }
    }
    void begin_layer_pass(Queue stream, unsigned layer, unsigned row_count = 1) {
        Wait wait{*this};
        auto c = ctx.get();
        {
            ResetRows reset_rows{rows};
            std::fill(rows.begin(), rows.end(), 0U);
            rows[layer] = row_count ? row_count : 1U;
            gate.join_rows();
            checked(ts_begin(c, rows.data(), int(rows.size())));
        }
        open = true;
        try {
            checked(ts_dg_enqueue_begin(c, stream));
        } catch (...) {
            open = false;
            (void)ts_end(c);
            throw;
        }
    }
    void export_layer(unsigned layer, const int32_t *d_ids, int count, Queue stream) {
        Wait wait{*this};
        auto c = ctx.get();
        g = gated(layer);
        checked(ts_dg_enqueue_export(c, g, d_ids, count, 0, stream));
    }
    void wait_layer(unsigned layer, Queue stream) {
        Wait wait{*this};
        auto c = ctx.get();
        g = gated(layer);
        checked(ts_dg_enqueue_wait(c, g, stream));
    }
    void export_wait_layer(unsigned layer, const int32_t *d_ids, int count, Queue stream) {
        export_layer(layer, d_ids, count, stream);
        wait_layer(layer, stream);
    }
    void end_pass(Queue stream) {
        if (!std::exchange(open, false))
            return;
        gate.join_rows();
        const auto s_enq = ts_dg_enqueue_end(ctx.get(), stream);
        const auto s_end = ts_end(ctx.get());
        local.reset();
        g = -1;
        checked(s_enq);
        checked(s_end);
    }
    void begin_pass_host(unsigned active_layers = 0, unsigned row_count = 1) {
        Wait wait{*this};
        auto c = ctx.get();
        const unsigned n = static_cast<unsigned>(rows.size());
        {
            ResetRows reset_rows{rows};
            std::fill(rows.begin(), rows.end(), 0U);
            const unsigned lim = (active_layers == 0 || active_layers >= n) ? n : active_layers;
            for (unsigned i = 0; i < lim; ++i)
                rows[i] = row_count ? row_count : 1U;
            gate.join_rows();
            checked(ts_begin(c, rows.data(), int(rows.size())));
        }
        open = true;
    }
    void enqueue_begin_pass(Queue stream) {
        checked(ts_dg_enqueue_begin(ctx.get(), stream));
    }
    void enqueue_end_pass(Queue stream) {
        checked(ts_dg_enqueue_end(ctx.get(), stream));
    }
    void end_pass_host() {
        if (!std::exchange(open, false))
            return;
        gate.join_rows();
        const auto s_end = ts_end(ctx.get());
        local.reset();
        g = -1;
        checked(s_end);
    }
    void abort_pass_host() noexcept {
        if (!std::exchange(open, false))
            return;
        if (auto c = ctx.get())
            (void)ts_end(c);
        local.reset();
        g = -1;
    }
    void abort_pass(Queue stream) noexcept {
        if (!std::exchange(open, false))
            return;
        if (auto c = ctx.get()) {
            (void)ts_dg_enqueue_end(c, stream);
            (void)ts_end(c);
        }
        local.reset();
        g = -1;
    }
    // Between tokens. Keep the leading ids of a sorted global list on the
    // device without an export, at most limit of them. Returns how many
    // leading ids fit, or zero when the cache refuses the group. Every
    // refusal precedes any placement change, so the caller may retry a
    // shorter group. With DG_PREFILL_TRANSIENT=1 the copies borrow free slots
    // and leave host homes alone. TierStream may then trade a reused copy for
    // a clean resident outside its protected hot share, without a copy back.
    size_t hold(unsigned layer, std::span<const unsigned> ids, size_t limit) {
        Wait wait{*this};
        g = gated(layer);
        held.clear();
        size_t taken = std::min(limit, ids.size());
        for (size_t i = 0; i < taken; ++i)
            if (ids[i] - first < units)
                held.push_back(int32_t(ids[i] - first));
        if (held.empty()) {
            g = -1;
            return taken;
        }
        gate.join_rows();
        auto status = ts_dg_make_resident(ctx.get(), g, held.data(), int(held.size()));
        if (status == TS_E_CAPACITY) {
            g = -1;
            return 0;
        }
        checked(status);
        return taken;
    }
    // Between tokens. Like hold(), but forwards per-id prompt hit weights to
    // ts_dg_make_resident_weighted when available at compile time; otherwise
    // falls back to unweighted hold().
    size_t hold_weighted(unsigned layer, std::span<const unsigned> ids,
                         std::span<const uint32_t> weights, size_t limit) {
        if (weights.empty())
            return hold(layer, ids, limit);
        if (weights.size() != ids.size())
            throw std::invalid_argument("GatedBank::hold_weighted weights/ids size mismatch");
        if constexpr (!detail::has_ts_dg_make_resident_weighted<ts_ctx>()) {
            return hold(layer, ids, limit);
        } else {
            Wait wait{*this};
            g = gated(layer);
            held.clear();
            held_weights.clear();
            size_t taken = std::min(limit, ids.size());
            for (size_t i = 0; i < taken; ++i) {
                if (ids[i] - first < units) {
                    held.push_back(int32_t(ids[i] - first));
                    held_weights.push_back(weights[i]);
                }
            }
            if (held.empty()) {
                g = -1;
                return taken;
            }
            gate.join_rows();
            auto status = detail::call_ts_dg_make_resident_weighted(
                ctx.get(), g, held.data(), held_weights.data(), int(held.size()));
            if (status == TS_E_CAPACITY) {
                g = -1;
                return 0;
            }
            checked(status);
            return taken;
        }
    }
    void release() {
        if (g < 0)
            return;
        gate.join_rows();
        checked(ts_dg_keep(ctx.get(), g, nullptr, 0));
        g = -1;
    }
    // Between tokens. Start file reads of a later layer's predicted units
    // into landing blocks. Advice only: no slot, no eviction, no wait.
    void predict(unsigned layer, std::span<const unsigned> ids) {
        std::vector<int32_t> local_ids;
        for (auto id : ids)
            if (id - first < units)
                local_ids.push_back(int32_t(id - first));
        if (!local_ids.empty())
            checked(ts_dg_prefetch_landings(ctx.get(), gated(layer), local_ids.data(), int(local_ids.size())));
    }
    // Between tokens (after ts_end, before ts_begin). Forward next-window
    // symbol hints and optional per-row weights [0, 1] to TierStream's window
    // prefetcher when winpf is explicitly enabled and supported by the linked
    // ABI. Strictly a no-op returning false while winpf is disabled (default).
    bool hint_window(const int32_t *symbols, const float *weights, uint32_t count) {
        if (!ctx || !winpf_enabled_ || !symbols || !count)
            return false;
        if (open)
            throw std::logic_error("GatedBank::hint_window called inside an open token");
        if constexpr (!detail::has_ts_dg_window_hint<ts_ctx>()) {
            (void)weights;
            return false;
        } else {
            checked(ts_dg_window_hint(ctx.get(), symbols, weights, count));
            return true;
        }
    }
    bool hint_window(std::span<const int32_t> symbols, std::span<const float> weights = {}) {
        if (!weights.empty() && weights.size() != symbols.size())
            throw std::invalid_argument("hint_window weights/symbols size mismatch");
        return hint_window(symbols.data(), weights.empty() ? nullptr : weights.data(), uint32_t(symbols.size()));
    }
    // Between tokens. Device units as layer * units + local unit, most recent first.
    std::vector<size_t> residents() {
        const auto layer_of = gated_to_layer();
        std::vector<ts_dg_unit> keys(rows.size() * units);
        uint32_t n = 0;
        checked(ts_dg_residency(ctx.get(), keys.data(), uint32_t(keys.size()), &n));
        const uint32_t count = std::min<uint32_t>(n, uint32_t(keys.size()));
        return ::strix::exec::map_gated_units_to_layers<size_t>(
            std::span<const ts_dg_unit>(keys.data(), count), layer_of, units);
    }
    // Between tokens. One flag per (layer, local unit) that is on the device.
    std::vector<uint8_t> on_device() {
        std::vector<uint8_t> flags(rows.size() * units);
        for (auto key : residents())
            flags[key] = 1;
        return flags;
    }
    bool present(const std::vector<uint8_t> &flags, unsigned layer, unsigned id) const {
        return owns(id) && flags.at(size_t(layer) * units + (id - first));
    }
    double wait_seconds() const { return std::chrono::duration<double>(waited).count(); }
    TierCounts counts() {
        ts_dg_stats stats{};
        checked(ts_stats_dg(ctx.get(), &stats));
        auto flags = on_device();
        uint64_t device = uint64_t(std::count(flags.begin(), flags.end(), uint8_t(1)));
        uint64_t off = flags.size() - device;
        uint64_t file = std::min<uint64_t>(stats.disk_units, off);
        return {device, off - file, file, stats.backed_units, stats.expert_d2h_bytes,
                stats.disk_reads, stats.resident_units, stats.resident_evicted, stats.mkres_file_reads,
                stats.mkres_wb_bytes, stats.landing_issued, stats.landing_promoted};
    }
    uint64_t finish() {
        ts_dg_stats stats{};
        checked(ts_stats_dg(ctx.get(), &stats));
        if (!save.empty()) {
            const auto layer_of = gated_to_layer();
            std::vector<ts_dg_unit> keys(rows.size() * units);
            uint32_t n = 0;
            checked(ts_dg_seed_order(ctx.get(), keys.data(), keys.size(), &n));
            const uint32_t count = std::min<uint32_t>(n, uint32_t(keys.size()));
            using HotId = decltype(seed.hot)::value_type;
            seed.hot = ::strix::exec::map_gated_units_to_layers<HotId>(
                std::span<const ts_dg_unit>(keys.data(), count), layer_of, units);
            seed.counts.clear();
            if (!seed.hot.empty() || !seed.pinned.empty())
                write_residency_seed_atomic(save, seed);
        }
        return stats.expert_d2h_bytes;
    }
};

// The banks one process holds and the staging unit their routes share. A site
// whose banks cover fewer units than the layer is one rank of a split: it
// launches only its own routes and needs a join for the remaining slots.
struct GatedSite {
    static constexpr unsigned max_banks = 2;
    // Fills the slots of routes this site does not own, in route order.
    using Join = std::function<void(std::span<const unsigned> ids, std::span<float> slots)>;
    // Optional early gate-up dispatch hooks (e.g. EarlyExpert). Null when off.
    struct EarlyHooks {
        std::function<bool(size_t bank, int gated_layer, const ExpertCall &call)> begin;
        std::function<bool(size_t bank, int local_unit, const ExpertCall &call,
                           std::span<const Byte> resident, Queue queue)> down;
        std::function<void(size_t bank)> finish;
    };
    std::vector<std::unique_ptr<GatedBank>> banks;
    Buffer<Byte> scratch;
    unsigned experts;
    Join join;
    std::unique_ptr<EarlyHooks> early;
    uint64_t captured = 0, replayed = 0;
    GatedSite(size_t unit_bytes, unsigned total) : scratch(unit_bytes), experts(total) {}
    unsigned held() const {
        unsigned n = 0;
        for (auto &bank : banks)
            n += bank->lease().units;
        return n;
    }
#ifdef __HIPCC__
    struct Segment {
        ExpertCall call;
        std::array<GatedBank::Lease, max_banks> leases;
        const unsigned *id;
        const Byte *unit;
        bool operator==(const Segment &) const = default;
    };
    // One slot per route of a row. Launches of a layer are serialized on replay.
    using Graphs = GraphCache<Segment, TS_DG_MAX_IDS>;
    std::vector<std::unique_ptr<Graphs>> graphs;
    std::unique_ptr<GateStream> replay;
    // Replay the staging and both projections of a route as one captured
    // segment. Only the slot table contents change between equal calls.
    void capture(unsigned layers) {
        if (banks.empty() || banks.size() > max_banks)
            throw std::invalid_argument("hit graphs need one or two banks");
        replay = std::make_unique<GateStream>();
        for (unsigned l = 0; l < layers; ++l)
            graphs.push_back(std::make_unique<Graphs>());
    }
#endif
};

struct GatedRow {
    GatedSite &site;
    unsigned layer;
    const unsigned *ids = nullptr;
    std::vector<unsigned> global;
    ExpertCall early_call{};
    bool has_call = false;
    unsigned early_mask = 0;
    GatedRow(GatedSite &s, unsigned l) : site(s), layer(l) {}
    GatedRow(const GatedRow &) = delete;
    GatedRow &operator=(const GatedRow &) = delete;
    GatedRow(GatedRow &&o) noexcept
        : site(o.site), layer(o.layer), ids(o.ids), global(std::move(o.global)),
          early_call(o.early_call), has_call(o.has_call), early_mask(std::exchange(o.early_mask, 0)) {}
    ~GatedRow() {
        if (early_mask) {
            try {
                finish_early();
            } catch (...) {
            }
        }
    }
    void prepare(const ExpertCall &call) {
        early_call = call;
        has_call = true;
    }
    void finish_early() {
        if (!early_mask)
            return;
        if (!site.banks.empty())
            site.banks[0]->sync_rows();
        for (size_t b = 0; b < site.banks.size(); ++b)
            if (early_mask & (1U << b))
                site.early->finish(b);
        early_mask = 0;
    }
    void begin(const Buffer<unsigned> &routes) {
        ids = routes.p;
        bool split = site.held() != site.experts;
        if (split && !site.join)
            throw std::logic_error("a rank-local expert site needs its peer");
        const bool want_early = site.early && has_call;
        global = site.banks.size() > 1 || split || want_early ? routes.get() : std::vector<unsigned>{};
        if (want_early && !site.banks.empty()) {
            site.banks[0]->sync_rows();
            for (size_t b = 0; b < site.banks.size(); ++b)
                if (site.early->begin(b, site.banks[b]->gated_layer(layer), early_call))
                    early_mask |= (1U << b);
        }
        for (auto &bank : site.banks)
            bank->begin(layer, routes, global);
    }
    bool owned(unsigned i) const {
        return global.empty() ||
               std::any_of(site.banks.begin(), site.banks.end(), [&](auto &bank) { return bank->owns(global[i]); });
    }
    std::span<const Byte> device(unsigned i, Queue queue) {
        for (auto &bank : site.banks)
            bank->stage(ids + i, site.scratch.p, queue);
        return {site.scratch.p, site.scratch.n};
    }
    template<class Submit> void launch(unsigned i, const ExpertCall &call, Submit submit) {
        if (early_mask && i < global.size()) {
            for (size_t b = 0; b < site.banks.size(); ++b) {
                if (!(early_mask & (1U << b)) || !site.banks[b]->owns(global[i]))
                    continue;
                auto bytes = device(i, Queue{});
                if (!site.early->down(b, int(global[i] - site.banks[b]->first_unit()), call, bytes, Queue{}))
                    device_expert(bytes, call, Queue{});
                return;
            }
        }
#ifdef __HIPCC__
        if (site.replay) {
            GatedSite::Segment key{call, {}, ids + i, site.scratch.p};
            for (size_t b = 0; b < site.banks.size(); ++b)
                key.leases[b] = site.banks[b]->lease();
            auto queue = site.replay->stream;
            bool hit = site.graphs.at(layer)->launch(i, key, queue, [&] { submit(queue); });
            ++(hit ? site.replayed : site.captured);
            return;
        }
#endif
        submit(Queue{});
    }
    void end() {
#ifdef __HIPCC__
        if (site.replay)
            site.replay->join();
#endif
        finish_early();
        for (auto &bank : site.banks)
            bank->end();
    }
    // The leases are released. Every local slot is complete on the device.
    void join(Buffer<> &slots) {
        if (!site.join)
            return;
        auto host = slots.get();
        site.join(global, host);
        slots.put(host);
    }
};

// Adapter for mixture_sweep. A transient union is kept in groups that the
// cache accepts, each expert copied in once. An exported union was routed by
// one multi-row export and is already waited for. Every expert of the union
// is staged here, so the site must hold the whole layer.
struct GatedUnion {
    GatedSite &site;
    unsigned layer;
    bool exported = false;
    size_t group = 64;
    Buffer<unsigned> id{1};
    void begin(std::span<const unsigned> routes, unsigned count) {
        whole();
        Buffer<unsigned> ids(routes);
        for (auto &bank : site.banks)
            bank->begin(layer, ids, site.banks.size() > 1 ? routes : std::span<const unsigned>{}, count);
        exported = true;
    }
    size_t hold(std::span<const unsigned> ids) {
        if (exported)
            return ids.size();
        whole();
        for (;; group /= 2) {
            if (!group)
                throw std::runtime_error("TierStream cannot hold one prefill expert");
            size_t taken = SIZE_MAX;
            for (auto &bank : site.banks)
                taken = std::min(taken, bank->hold(layer, ids, group));
            if (taken)
                return taken;
            for (auto &bank : site.banks)
                bank->release();
        }
    }
    std::span<const Byte> device(unsigned unit) {
        id.put(std::span<const unsigned>(&unit, 1));
        for (auto &bank : site.banks)
            bank->stage(id.p, site.scratch.p, Queue{});
        return {site.scratch.p, site.scratch.n};
    }
    void release() {
        if (!exported)
            for (auto &bank : site.banks)
                bank->release();
    }
    void end() {
        for (auto &bank : site.banks)
            bank->end();
        exported = false;
    }

  private:
    void whole() const {
        if (site.held() != site.experts)
            throw std::logic_error("a rank-local expert site cannot sweep a union");
    }
};
} // namespace strix::exec::gpu_rows
