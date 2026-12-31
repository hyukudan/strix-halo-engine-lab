#pragma once
#include "strix/env_flags.hpp"
#include "strix/exec/tierstream_rows.cuh"
#include "strix/nemochonk_tier_order.hpp"
#include "strix/tier/deferred_admit.hpp"
#ifdef __HIPCC__
#include <recipes/nemochonk_strix.hpp>
#include <recipes/nemochonk_strix_ep2.hpp>
#else
#include <recipes/nemochonk_rtx6000.hpp>
#endif

#if __has_include(<tierstream/dg_matrix.h>)
#ifdef __HIPCC__
#include "../hip/core/early_gate_up.hpp"
#else
#include "../cuda/core/early_gate_up.hpp"
#endif
#endif

namespace strix::nemochonk {
namespace gpu = exec::gpu_rows;
namespace recipe = ::nemochonk;

#if __has_include(<tierstream/dg_matrix.h>)
#ifdef __HIPCC__
using EarlySlot = tier::HipEarlySlot;
#else
using EarlySlot = tier::CudaEarlySlot;
#endif
// Native and planar banks both contain W1 then W2. There is no third
// matrix. W1 includes the clamped squared-ReLU epilogue.
struct EarlyExpert {
    using Dispatcher = tier::EarlyGateUpDispatcher<EarlySlot>;
    static constexpr size_t matrix = 1536ULL*7168/32*17;
    static_assert(recipe::unit_bytes == 2*matrix);
    static auto open(ts_ctx* ctx) {
        return Dispatcher::open(ctx, {0, matrix, 0, 0, matrix, matrix}, 10, 7168*sizeof(float));
    }

    static void project(const gpu::ExpertCall& call, const gpu::Byte* base, float* act,
                        gpu::Queue queue, bool first) {
#ifndef __HIPCC__
        if (call.layout == gpu::Layout::planar) {
            cuda::core::Mxfp4Routes v{};
            v.arena = base;
            v.input = call.input;
            v.act = act;
            v.raw = first ? nullptr : call.out;
            v.hidden = call.width;
            v.inter = call.hidden;
            v.limit = call.clamp;
            gpu::check(cuda::core::enqueue_mxfp4_squared_stage(v, queue, first));
            return;
        }
#endif
        auto run = [&]<gpu::Layout L>() {
            if (first)
                gpu::matvec<L><<<call.hidden, 256, 0, queue>>>(base, call.input, act, call.width, call.hidden, call.clamp);
            else
                gpu::matvec<L><<<call.width, 256, 0, queue>>>(base + matrix, act, call.out, call.hidden, call.width, -1);
        };
        if (call.layout == gpu::Layout::b17) run.template operator()<gpu::Layout::b17>();
        else run.template operator()<gpu::Layout::planar>();
    }
    static void begin(Dispatcher& d, int layer, gpu::ExpertCall call) {
        d.begin(layer, [call](EarlySlot& s, int) {
            project(call, static_cast<const gpu::Byte*>(s.weights), static_cast<float*>(s.scratch), s.stream, true);
            return true;
        });
    }
    static bool down(Dispatcher& d, int unit, const gpu::ExpertCall& call,
                     const gpu::Byte* resident, gpu::Queue queue) {
        auto* slot = d.verified(unit);
        if (!slot) return false;
        project(call, resident, static_cast<float*>(slot->scratch), queue, false);
        return true;
    }
};
#endif

// Accepted-only speculative admission adapter for NemoChonk-422B (top-k routed
// experts across rank-local GatedBank slices).
//
// Disabled by default because NemoChonk's GatedBank executes one TierStream
// token (ts_begin/ts_end) per gated MoE layer (37 tokens per speculative
// window), whereas TierStream's ts_dg_set_deferred_admit / ts_dg_commit_admit
// contract requires a single token per speculative pass (DgCore::begin_token
// calls discard_candidates() on every subsequent layer token, dropping layers
// 0..35 before rollback() commits and triggering kDgAbsent on CUDA RTX PRO
// 6000 under --mtp-fixed). Single-token-per-pass engines (e.g. deepseek41)
// continue to follow STRIX_SPEC_DEFERRED_ADMIT=1 unchanged.
struct SpecDeferredAdmit {
    tier::DeferredAdmitTracker tracker;
    unsigned first_expert = 0;
    unsigned local_count = recipe::experts;
    std::vector<std::uint8_t> resident;

    explicit SpecDeferredAdmit(unsigned first = 0, unsigned count = recipe::experts,
                               bool enable = false)
        : tracker(enable), first_expert(first), local_count(count) {}

    [[nodiscard]] bool enabled() const noexcept { return tracker.enabled(); }
    [[nodiscard]] bool active() const noexcept { return tracker.active(); }
    [[nodiscard]] const tier::DeferredAdmitTracker::Stats& stats() const noexcept { return tracker.stats(); }

    template <class Context>
    bool begin(Context* ctx, unsigned rows, const std::vector<std::uint8_t>& on_device_flags) {
        if (!tracker.begin_pass(ctx, rows)) return false;
        resident = on_device_flags;
        return true;
    }

    void record_layer(int gated_layer, unsigned layer, const std::uint32_t* global_ids,
                      unsigned rows, unsigned top_k) {
        if (!tracker.active()) return;
        const std::size_t base = std::size_t{layer} * local_count;
        tracker.record_layer_routes(
            gated_layer, global_ids, rows, top_k, first_expert, local_count,
            [&](std::uint32_t local_u) {
                const std::size_t idx = base + local_u;
                return idx < resident.size() && resident[idx] != 0U;
            });
    }

    template <class Context>
    bool commit(Context* ctx, unsigned accepted_rows) {
        return tracker.commit_accepted(ctx, accepted_rows);
    }

    template <class Context>
    void discard(Context* ctx) {
        tracker.discard(ctx);
    }

    template <class Context>
    void disable(Context* ctx) {
        tracker.disable(ctx);
    }
};

// A split keeps one residency file per rank, named as on the pair engines.
// Sentinel values "auto" and "none" are preserved without a rank suffix.
inline std::string rank_file(const std::string &path, unsigned rank, unsigned world) {
    if (path.empty() || path == "auto" || path == "none" || world == 1)
        return path;
    return path + ".rank" + std::to_string(rank);
}

// Resolve the persistent auto-seed file path for NemoChonk.
// Honors STRIX_NEMOCHONK_RESIDENCY (via strix::envcfg) when set; otherwise
// derives `<desc_path>.residency` (or `<desc_path>.ragged<offset>.residency`
// when leading layers were compacted out of the descriptor).
inline std::string auto_seed_file(const std::string &desc_path, unsigned layer_offset = 0) {
    if (const char *env = strix::envcfg::text("STRIX_NEMOCHONK_RESIDENCY"); env && env[0] != '\0')
        return std::string(env);
    if (layer_offset > 0)
        return desc_path + ".ragged" + std::to_string(layer_offset) + ".residency";
    return desc_path + ".residency";
}

// Slice static recipe weights for a descriptor whose leading `layer_offset`
// layers were omitted (e.g. compacted into RaggedExpertBank by --ragged).
inline std::vector<uint32_t> slice_layer_weights(const std::vector<uint32_t> &full_weights,
                                                 unsigned layer_offset, unsigned layers) {
    if (size_t(layer_offset) + layers > full_weights.size())
        throw std::out_of_range("layer_offset + layers exceeds recipe weights");
    return std::vector<uint32_t>(full_weights.begin() + layer_offset,
                                 full_weights.begin() + layer_offset + layers);
}

// Place the units of one rank in the memory that rank was given. Host
// planning only: the same call sizes a bank before it opens and in tests.
// local counts the ranks this process keeps on one device.
inline ts_status plan_bank(const ts_desc *d, const tierstream::ResidencySeed &seed,
                           const gpu::TierOptions &options, unsigned layers, uint64_t device, uint64_t host,
                           unsigned rank, unsigned world, unsigned local, ts_budget &b, ts_options &o,
                           ts_plan **p, unsigned layer_offset = 0) {
    recipe::Limits limits;
    const auto &full_weights = !options.layer_weights.empty()
                                   ? options.layer_weights
                                   : tier_profile().layer_weights;
    if (size_t(layer_offset) + layers > full_weights.size())
        return TS_E_INVALID;
    limits.layers = layers;
    if (options.unit_bytes != 0)
        limits.unit_bytes = options.unit_bytes;
    limits.weights = slice_layer_weights(full_weights, layer_offset, layers);
    limits.max_pinned_bytes = options.pinned;
    limits.vram_total_bytes = device;
    limits.ram_total_bytes = options.explicit_ram ? host : 0;
    limits.landings = options.landings;
    limits.skew_aware = !seed.hot.empty();
    limits.fixed_ids = seed.pinned;
    auto hot = seed.order();
    // TierStream's moe_tiers.hpp ignores limits.weights whenever skew_aware is
    // true, allowing a residency seed captured during an MTP run to keep the
    // demoted MTP-off layer (weight == 1U) resident ahead of trunk layers.
    // Preserve global skew-aware ordering across trunk layers while demoting
    // explicit min-weight (1U) layers to the tail and dropping them from fixed_ids.
    const bool has_demoted = std::find(limits.weights.begin(), limits.weights.end(), 1U) != limits.weights.end() &&
                             std::any_of(limits.weights.begin(), limits.weights.end(),
                                         [](uint32_t w) { return w > 1U; });
    if (has_demoted && d && ts_desc_n_layers(d) == int(layers)) {
        std::vector<uint8_t> is_demoted(hot.size(), 0U);
        uint32_t base = 0;
        for (unsigned l = 0; l < layers; ++l) {
            const uint32_t n = uint32_t(ts_desc_layer_units(d, int(l)));
            if (limits.weights[l] == 1U) {
                const uint32_t end = std::min<uint32_t>(base + n, uint32_t(is_demoted.size()));
                std::fill(is_demoted.begin() + base, is_demoted.begin() + end, 1U);
            }
            base += n;
        }
        auto demoted_id = [&](uint32_t k) { return k < is_demoted.size() && is_demoted[k] != 0U; };
        if (limits.skew_aware) {
            std::stable_partition(hot.begin(), hot.end(), [&](uint32_t k) { return !demoted_id(k); });
        }
        limits.fixed_ids.erase(
            std::remove_if(limits.fixed_ids.begin(), limits.fixed_ids.end(), demoted_id),
            limits.fixed_ids.end());
    }
    ts_status status = TS_OK;
#ifdef __HIPCC__
    auto pool = std::min(device, host);
    if (world == 1) {
        status = recipe::plan_strix(d, pool, hot, b, o, p, options.rows, limits);
    } else {
        // The EP2 recipe geometry on its shared planner, which also takes a pinned
        // cap, fixed units and a partial descriptor. The pool is the measured share
        // of this rank, so no node size bounds it, and ranks that share a device
        // split one safety margin between them.
        if (!local || local > world)
            return TS_E_INVALID;
        tierstream::moe::Rank r{};
        limits.weights.clear();
        limits.world = recipe::strix_ep2::world;
        limits.rank = rank;
        limits.reserve_only = true;
        limits.vram_margin_bytes /= local;
        status = tierstream::moe::plan_uma_ep(d, options.rows, pool, hot, r, p, limits);
        b = r.budget;
        o = r.options;
    }
#else
    (void)rank;
    (void)world;
    (void)local;
    // P0 #2: In auto RAM mode, reserve ~12 GiB total for Windows headroom instead
    // of letting nemochonk_rtx6000.hpp's TS_BUDGET_AUTO subtract 18-20 GiB.
    // Explicit --ram-total-gib (options.explicit_ram == true) bypasses this.
    if (limits.host_reserve == TS_BUDGET_AUTO && !options.explicit_ram && options.pinned == TS_BUDGET_AUTO) {
        constexpr uint64_t kAutoHostReserveBytes = 12ULL * recipe::GiB;
        limits.host_reserve = host > kAutoHostReserveBytes ? kAutoHostReserveBytes : 0ULL;
    }
    status = recipe::plan(d, device, host, hot, b, o, p, options.rows, nullptr, limits);
#endif
    // NCRTLT01 payloads start at byte 64, not a sector-aligned offset as required
    // by Windows FILE_FLAG_NO_BUFFERING. Keep buffered I/O for compatibility
    // with existing files. Padding the 64-byte header would shift every payload.
    if (status == TS_OK && options.unit_bytes != 0)
        o.direct_io = 0;
#if !defined(__HIPCC__)
    if (status == TS_OK) {
        o.dg_flush_ready = 1; // zero-wait cuStreamQuery after WriteValue32 for WDDM (fixes TS_1PASS=1 token 1 timeout)
        o.dg_clean_evict = 1; // expert weights are read-only (kills 490 GB needless PCIe D2H writeback)
    }
#endif
    if (status == TS_OK && options.policy) {
        tier::apply(*options.policy, o);
        if (options.policy->evict == tier::Evict::lru)
            o.score_hysteresis = 0;
    }
    return status;
}

inline std::unique_ptr<gpu::GatedBank> open_bank(const std::string &path, gpu::TierOptions options,
                                                unsigned layers, uint64_t device, uint64_t host,
                                                unsigned rank = 0, unsigned world = 1, unsigned local = 1,
                                                unsigned layer_offset = 0) {
    options.seed = rank_file(options.seed, rank, world);
    options.save = rank_file(options.save, rank, world);
    if (options.auto_seed_path.empty())
        options.auto_seed_path = auto_seed_file(path, layer_offset);
    options.auto_seed_path = rank_file(options.auto_seed_path, rank, world);
    if (options.winpf_top_k == 0)
        options.winpf_top_k = recipe::top_k;
    unsigned units = recipe::experts / world;
    const uint64_t unit_bytes = options.unit_bytes ? options.unit_bytes : recipe::unit_bytes;
    return std::make_unique<gpu::GatedBank>(
        path, options, rank * units, units, unit_bytes,
        [&](const ts_desc *d, const tierstream::ResidencySeed &seed, ts_budget &b, ts_options &o, ts_plan **p) {
            return plan_bank(d, seed, options, layers, device, host, rank, world, local, b, o, p, layer_offset);
        });
}
} // namespace strix::nemochonk
