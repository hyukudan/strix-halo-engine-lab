#pragma once
#include "strix/exec/tierstream_rows.cuh"
#ifdef __HIPCC__
#include <recipes/nemochonk_strix.hpp>
#include <recipes/nemochonk_strix_ep2.hpp>
#else
#include <recipes/nemochonk_rtx6000.hpp>
#endif

namespace strix::nemochonk {
namespace gpu = exec::gpu_rows;
namespace recipe = ::nemochonk;

inline std::unique_ptr<gpu::GatedBank> open_bank(const std::string &path, gpu::TierOptions options,
                                                unsigned layers, uint64_t device, uint64_t host,
                                                unsigned rank = 0, unsigned world = 1) {
    recipe::Limits limits;
    limits.layers = layers;
    limits.weights.resize(layers);
    limits.max_pinned_bytes = options.pinned;
    limits.vram_total_bytes = device;
    limits.ram_total_bytes = options.explicit_ram ? host : 0;
    limits.landings = options.landings;
    if (world > 1) {
        if (!options.seed.empty())
            options.seed += "." + std::to_string(rank);
        if (!options.save.empty())
            options.save += "." + std::to_string(rank);
    }
    unsigned units = recipe::experts / world;
    return std::make_unique<gpu::GatedBank>(path, options, rank * units, units, recipe::unit_bytes,
        [&](const ts_desc *d, const tierstream::ResidencySeed &seed, ts_budget &b, ts_options &o, ts_plan **p) {
            limits.skew_aware = !seed.hot.empty();
            limits.fixed_ids = seed.pinned;
            auto hot = seed.order();
#ifdef __HIPCC__
            auto pool = std::min(device, host);
            if (world == 1)
                return recipe::plan_strix(d, pool, hot, b, o, p, options.rows, limits);
            tierstream::moe::Rank r{};
            if (layers == recipe::layers && options.pinned == TS_BUDGET_AUTO && seed.pinned.empty() &&
                !options.landings) {
                auto status = recipe::strix_ep2::plan(d, rank, options.rows, pool, hot, r, p);
                b = r.budget;
                o = r.options;
                return status;
            }
            // The recipe has no pinned cap or partial-descriptor parameters.
            // Apply the same geometry to its shared planner for these overrides.
            limits.weights.clear();
            limits.world = recipe::strix_ep2::world;
            limits.rank = rank;
            limits.uma_cap = 112 * recipe::GiB;
            limits.reserve_only = true;
            auto status = tierstream::moe::plan_uma_ep(d, options.rows, pool, hot, r, p, limits);
            b = r.budget;
            o = r.options;
            return status;
#else
            return recipe::plan(d, device, host, hot, b, o, p, options.rows, nullptr, limits);
#endif
        });
}
} // namespace strix::nemochonk
