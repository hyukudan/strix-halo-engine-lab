#pragma once

#include "strix/env_flags.hpp"
#include "strix/lever_cache.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace strix::ds41 {

// Exact decode options that are default ON (gain-audit, 29-oct: "every exact gain that is not slower is the default"):
// each is on unless its variable is set to 0, and set_*(0 / 1) overrides the environment for in-process A/Bs (the rank and
// batch apps' --aba-flags); -1 restores it. All of them change only launches, loads or staging, never the arithmetic.
//   STRIX_DS41_R1FUSE_ROUTES   the router's top-k writes the expert routes directly (r1fuse), no separate build-routes launch
//   STRIX_DS41_NORM_ILP        norm_kernel with the row's loads gathered before the first add / store
//   STRIX_DS41_TRELLIS_ROW_VIEWS strided rows go straight to the dense-r1 plan instead of a staging copy
inline std::atomic<int>& r1fuse_routes_override() {
    static std::atomic<int> mode{-1};
    return mode;
}
inline void set_r1fuse_routes(int mode) { r1fuse_routes_override().store(mode, std::memory_order_relaxed); }
inline bool r1fuse_routes() {
    const int mode = r1fuse_routes_override().load(std::memory_order_relaxed);
    if (mode >= 0) return mode != 0;
    static ::strix::lever_cache<bool> env{[] { return env_flag_default_on("STRIX_DS41_R1FUSE_ROUTES", EnvFlagMatch::first_character); }};
    return env.get();
}

inline std::atomic<int>& norm_ilp_override() {
    static std::atomic<int> mode{-1};
    return mode;
}
inline void set_norm_ilp(int mode) { norm_ilp_override().store(mode, std::memory_order_relaxed); }
inline bool norm_ilp() {
    const int mode = norm_ilp_override().load(std::memory_order_relaxed);
    if (mode >= 0) return mode != 0;
    static ::strix::lever_cache<bool> env{[] { return env_flag_default_on("STRIX_DS41_NORM_ILP", EnvFlagMatch::first_character); }};
    return env.get();
}

inline std::atomic<int>& trellis_row_views_override() {
    static std::atomic<int> mode{-1};
    return mode;
}
inline void set_trellis_row_views(int mode) { trellis_row_views_override().store(mode, std::memory_order_relaxed); }
inline bool trellis_row_views() {
    const int mode = trellis_row_views_override().load(std::memory_order_relaxed);
    if (mode >= 0) return mode != 0;
    static ::strix::lever_cache<bool> env{[] { return env_flag_default_on("STRIX_DS41_TRELLIS_ROW_VIEWS", EnvFlagMatch::first_character); }};
    return env.get();
}

// Launch defaults are also read in host regression tests. The device callers
// keep the original startup or per-run cache lifetime.
inline bool compress_fast_default() {
    return strix::envcfg::flag("STRIX_DS41_COMPRESS_FAST", true);
}
inline bool idx_cand_filter_default() {
    return strix::env_flag_default_on("STRIX_DS41_IDX_CAND_FILTER");
}
inline bool idx_direct_default() {
    return strix::env_flag_default_on("STRIX_DS41_IDX_DIRECT");
}
// Opt-in EXACT schedule (unmeasured on device): the cache-aware index-score tile, see hip_ds41_attention.hpp.
inline bool idx_scan_tile_default() {
    return strix::envcfg::flag("STRIX_DS41_IDX_SCAN_TILE", false);
}
inline bool attn_seg_hpw_default() {
    return strix::env_flag_default_on("STRIX_DS41_ATTN_SEG_HPW");
}
inline bool attn_lds_swizzle_default() {
    return strix::envcfg::flag("STRIX_DS41_ATTN_LDS_SWIZZLE", true, strix::EnvFlagMatch::exact);
}
inline bool f16_pair_default() {
    return strix::envcfg::flag("STRIX_DS41_F16_PAIR", true);
}
inline bool routes_fast_default() {
    return strix::envcfg::flag("STRIX_DS41_ROUTES_FAST", true);
}
inline bool engram_from_lead_default() {
    return strix::envcfg::flag("STRIX_DS41_ENGRAM_FROM_LEAD", true);
}
inline bool engram_ready_default() {
    return strix::envcfg::flag("STRIX_DS41_ENGRAM_READY", true);
}
inline bool batch_segments_default() {
    return strix::envcfg::flag("STRIX_DS41_BATCH_SEGMENTS", true);
}

inline bool prefill_o_a8_fused_default() {
    return strix::env_flag_default_on("STRIX_DS41_PREFILL_O_A8_FUSED", strix::EnvFlagMatch::first_character);
}

inline bool prefill_hc_collapse_default() {
    return strix::env_flag_default_on("STRIX_DS41_PREFILL_HC_COLLAPSE", strix::EnvFlagMatch::first_character);
}

inline bool defer_decoder_default() {
    return strix::env_flag_default_on("STRIX_DS41_DEFER_DECODER");
}

inline bool engram_split_read_default() {
    return strix::env_flag_default_on("STRIX_DS41_ENGRAM_SPLIT_READ");
}

inline bool engram_lookahead_default() {
    return strix::env_flag_default_on("STRIX_DS41_ENGRAM_LOOKAHEAD");
}

inline bool fast_moe_order_default() {
    return strix::env_flag_default_on("STRIX_DS41_FAST_MOE_ORDER", strix::EnvFlagMatch::first_character);
}

inline bool trellis_qakv_pair_default() {
    return strix::env_flag_default_on("STRIX_DS41_TRELLIS_QAKV_PAIR", strix::EnvFlagMatch::first_character);
}

inline bool engram_payload_cache_default() {
    return strix::env_flag_default_on("STRIX_DS41_ENGRAM_PAYLOAD_CACHE");
}

enum class PrefetchPath { decode, batch };
inline std::uint64_t prefetch_bytes(const char* setting, PrefetchPath path) {
    const unsigned default_mib = path == PrefetchPath::decode ? 2U : 24U;
    return (setting && *setting ? std::strtoull(setting, nullptr, 10) : default_mib) << 20U;
}

inline unsigned decode_attention_lean(const char* setting) {
    return setting && setting[0] >= '0' && setting[0] <= '3' ? static_cast<unsigned>(setting[0] - '0') : 3U;
}

// The late mHC and final KV readers share the same layer-mask syntax.
inline std::vector<bool> exact_layer_switch(const char* key, const char* value) {
    constexpr std::size_t max_layers = 1024;
    if (!value || !*value || std::string_view(value) == "all") return std::vector<bool>(max_layers, true);
    std::vector<bool> enabled(max_layers, false);
    const std::string layers(value);
    if (layers == "none" || layers == "off") return enabled;
    for (std::size_t begin = 0; begin < layers.size();) {
        const auto end = layers.find(',', begin);
        const auto layer = std::stoul(layers.substr(begin, end == std::string::npos ? end : end - begin));
        if (layer >= enabled.size()) throw std::invalid_argument(std::string(key) + ": layer out of range");
        enabled[layer] = true;
        if (end == std::string::npos) break;
        begin = end + 1U;
    }
    return enabled;
}
}  // namespace strix::ds41
