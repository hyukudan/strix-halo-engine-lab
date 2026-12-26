#pragma once
// DS41 prefill W4A4 resident codes (STRIX_DS41_W4A4_CACHE_LAYERS): the host arithmetic of the memory budget and of the
// layer count that fits it (host only, no device headers; the device side is w4a4::Routed in
// src/hip_deepseek41_prefill_w4a4.inc). Code buffers are a cache: they never decline W4A4 and never take host memory below
// the shared admission floor (strix::host_memory::floor_bytes).
#include "strix/ds41_prefill.hpp"
#include "strix/env_flags.hpp"
#include "strix/host_memory.hpp"
#include "strix/lowprec/a4_policy.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strix::ds41::w4a4_cache {

namespace model = ::strix::model_data::deepseek_v4_1_flash;
inline constexpr auto kPolicy = STRIX_A4_POLICY(::strix::model_data::deepseek_v4_1_flash::moe);
static_assert(model::dims::layers <= 64);

// Alternating whole windows. The last window may be partial, and a short
// prompt can run unsplit. Both the local and the peer exchange views may
// extend by a window at a rounded suffix boundary. Position-indexed storage
// (KV, candidates, global RoPE) always uses the original full bounds.
struct RowStorage {
    std::size_t split, local, exchange;
    [[nodiscard]] constexpr std::uint64_t saved_bytes(std::size_t total) const noexcept {
        // Conservative credit against the server's whole-prompt estimate.
        // Count only guaranteed row savings. Exclude lifetime reuse, the
        // per-index results and any read-ahead or optional buffers.
        constexpr std::uint64_t h = model::dims::hidden;
        constexpr auto words = 3U * h + model::attention::index_head_dim * model::attention::index_n_heads +
            12U * model::dims::head_dim + model::moe::n_routed_experts; // x/y/shared, index, KV, pack, router
        constexpr auto bytes = words * sizeof(float) + 2U * h + 3U * h / 8U + // local and peer x A8
            5U * model::attention::q_lora_rank + model::dims::intermediate; // query and shared codes
        return total > exchange ? (total - exchange) * bytes : 0U;
    }
};
[[nodiscard]] constexpr RowStorage row_storage(std::size_t total, std::size_t w, std::size_t split_min,
                                               bool row_split, bool compact) noexcept {
    const auto split = (total + 2U * w - 1U) / (2U * w) * w;
    const auto local = row_split ? std::max(split, std::min(total, split_min)) : total;
    return {split, local, compact ? std::min(total, local + 2U * w) : total};
}

// STRIX_DS41_W4A4_A8_LAYERS: extra A8 fallbacks in the model policy's inclusive, zero-based range syntax. A bare
// "L" / "L-M" (or ":all") keeps the whole layer at A8; ":down" keeps only the down projection at A8 (the layer's gate /
// up stays on the W4A4 body and its SwiGLU rows feed the incumbent A8 down: moe-a4-policy-v1 per-projection fallback).
// ":gate_up" alone is not a DS41 route (no W4A4 down after an A8 gate / up) and fails closed, as does any malformed
// word; a malformed list declines the entire override, including any valid leading ranges.
struct A8Override {
    std::uint64_t all = 0;   // whole layer at A8
    std::uint64_t down = 0;  // down at A8, gate / up on W4A4
    constexpr bool operator==(const A8Override&) const = default;
};
[[nodiscard]] inline std::optional<A8Override> a8_layers(std::string_view list) {
    A8Override out;
    if (list.empty() || list == "none") return out;
    for (;;) {
        const auto comma = list.find(',');
        const auto word = list.substr(0, comma);
        lowprec::a4::LayerFallback range;
        const bool suffixed = word.find(':') != std::string_view::npos;
        if (!lowprec::a4::parse_fallback(suffixed ? std::string(word) : std::string(word) + ":all", range) ||
            range.last >= model::dims::layers || (range.gate_up && !range.down))
            return std::nullopt;
        for (auto l = range.first; l <= range.last; ++l) (range.gate_up ? out.all : out.down) |= std::uint64_t{1} << l;
        if (comma == std::string_view::npos) {
            out.down &= ~out.all;  // a whole-layer fallback wins over a down-only one
            return out;
        }
        list.remove_prefix(comma + 1U);
    }
}

// The model policy's class is the one the DS41 binding implements (rotation 128, group 32, no smoothing on either
// projection). A policy outside it keeps every layer at A8 and names the reason (policy_reason) instead of silently
// running a different recipe.
[[nodiscard]] constexpr bool policy_class_ok() noexcept {
    namespace a4 = ::strix::lowprec::a4;
    return kPolicy.gate_up.smooth == a4::Smooth::off && kPolicy.down.smooth == a4::Smooth::off && kPolicy.gate_up.rotation == 128U &&
           kPolicy.down.rotation == 128U && kPolicy.gate_up.group == 32U && kPolicy.down.group == 32U;
}
[[nodiscard]] constexpr const char* policy_reason() noexcept {
    return policy_class_ok() ? nullptr
                             : "the model's [moe.a4_policy] asks for smoothing, a rotation or a group outside the DS41 W4A4 class "
                               "(h128.g32, smooth off)";
}

// Per-layer route of the model policy: 0 = A8 (incumbent), 1 = W4A4 gate / up and down, 2 = W4A4 gate / up with the
// incumbent A8 down (an a8_layers ":down" word). A ":gate_up"-only policy word keeps the layer at A8.
inline constexpr std::uint8_t kRouteA8 = 0U, kRouteFull = 1U, kRouteGateUp = 2U;
[[nodiscard]] constexpr std::uint8_t policy_route(std::uint32_t layer) noexcept {
    namespace a4 = ::strix::lowprec::a4;
    if (layer >= model::dims::layers || !policy_class_ok() || kPolicy.act_class(layer, a4::Projection::gate_up) != a4::ActClass::a4)
        return kRouteA8;
    return kPolicy.act_class(layer, a4::Projection::down) == a4::ActClass::a4 ? kRouteFull : kRouteGateUp;
}
[[nodiscard]] constexpr bool policy_layer(std::uint32_t layer) noexcept { return policy_route(layer) != kRouteA8; }

// STRIX_DS41_W4A4_WEIGHT: the weight image rule of the W4A4 layers (gate / up and down). `policy` (default; unset or
// empty) keeps the model's [moe.a4_policy] weight rule; `mse_s16` takes the 16-level rule of core/iu4a4_rot.hpp (contract
// dense-iu4a4-rot-v3: weight codes in [-8, 7] with a signed block step, every block error at most the mse_clip one; the
// kernels and the activation side are unchanged). Read once per process: the step tables are searched once per layer.
// Two ranks vote it with the D1 fingerprint, so a pair never mixes rules.
[[nodiscard]] inline bool weight_s16() {
    static const bool value = ::strix::env_choice("STRIX_DS41_W4A4_WEIGHT", 0U, {"policy", "mse_s16"}) == 1U;
    return value;
}

// Vote and execute the same set: mask[l] is the layer's route (kRoute*). An override can remove an A4 layer or move
// its down to A8, never add A4 work.
[[nodiscard]] inline std::vector<std::uint8_t> layer_mask(const std::vector<std::uint32_t>& rows, std::uint32_t min_rows,
                                                          const A8Override& a8) {
    std::vector<std::uint8_t> mask(rows.size(), kRouteA8);
    for (std::size_t l = 0; l < rows.size() && l < model::dims::layers; ++l) {
        const std::uint64_t bit = std::uint64_t{1} << l;
        const std::uint8_t route = policy_route(static_cast<std::uint32_t>(l));
        if (route == kRouteA8 || rows[l] == 0U || rows[l] < min_rows || (a8.all & bit) != 0U) continue;
        mask[l] = (a8.down & bit) != 0U ? kRouteGateUp : route;
    }
    return mask;
}

// Layers whose down stays at A8 (route kRouteGateUp): the second word of the pair vote.
[[nodiscard]] inline std::uint64_t down_a8_bits(const std::vector<std::uint8_t>& mask) noexcept {
    std::uint64_t bits = 0;
    for (std::size_t l = 0; l < mask.size() && l < model::dims::layers; ++l)
        if (mask[l] == kRouteGateUp) bits |= std::uint64_t{1} << l;
    return bits;
}

[[nodiscard]] inline std::uint64_t layer_bits(const std::vector<std::uint8_t>& mask) noexcept {
    std::uint64_t bits = 0;
    for (std::size_t l = 0; l < mask.size() && l < model::dims::layers; ++l)
        if (mask[l] != 0U) bits |= std::uint64_t{1} << l;
    return bits;
}

// Step tables (STRIX_DS41_W4A4_STEPS_AT_LOAD): one FP32 weight step per output and 128 inputs of each held expert, gate /
// up (2 inter outputs of `hidden` inputs) then down (`hidden` outputs of `inter` inputs); the order of
// grouped_iu4a4_csr::step_table_floats. DS41 (hidden 5120, inter 2304): 276,480 floats = 1,105,920 bytes per expert,
// 212,336,640 bytes per layer on an expert-parallel rank (192 experts), 424,673,280 bytes at world 1 (384); one sixteenth
// of the layer's 4-bit codes.
[[nodiscard]] constexpr std::uint64_t step_table_bytes(std::uint32_t experts, std::uint32_t hidden, std::uint32_t inter) noexcept {
    return std::uint64_t{experts} * (std::uint64_t{2U * inter} * (hidden / 128U) + std::uint64_t{hidden} * (inter / 128U)) * 4U;
}
// The most rows each layer runs in a fresh prompt of at most `max_positions` rows; plan(T) gives the rows of a fresh
// prompt of T rows (Impl::planned_layer_rows). Encoder layers run T rows, the longest prompt being the widest. A decoder
// layer runs only the cone of its trailing rows, of the same length at every T past it, and planned_layer_rows rounds the
// cone's start down to `window`, so its rows repeat with period `window`: the widest of the last `window` prompt lengths
// bounds every shorter prompt (ds41::plan_suffix_replay; window <= attn::kMaxCallRows, so at most 256 plans).
template <class Plan>
[[nodiscard]] std::vector<std::uint32_t> widest_layer_rows(std::uint32_t layers, std::uint32_t max_positions, std::uint32_t window,
                                                           Plan&& plan) {
    std::vector<std::uint32_t> widest(layers, 0U);
    const std::uint32_t span = std::min(std::max(window, 1U), max_positions);
    for (std::uint64_t T = std::uint64_t{max_positions} - span + 1U; T <= max_positions; ++T) {
        const std::vector<std::uint32_t> rows = plan(static_cast<std::uint32_t>(T));
        for (std::size_t l = 0; l < std::min<std::size_t>(layers, rows.size()); ++l) widest[l] = std::max(widest[l], rows[l]);
    }
    return widest;
}
// The layers whose step tables are built at load: layer_mask itself, the run's rule, at the widest rows any fresh prompt
// gives each layer (widest_layer_rows) and the run's row threshold (STRIX_DS41_W4A4_MIN_ROWS). A fresh run's layer_mask at
// that threshold is a subset of it; a layer whose cone never reaches the threshold (the decoder layers of a long prompt:
// a few thousand rows against 8192) never holds a table it would not read. A run outside it (another threshold, a
// continuation) searches the missing tables on its first pass: the same bytes.
[[nodiscard]] inline std::vector<std::uint8_t> load_mask(const std::vector<std::uint32_t>& widest_rows, std::uint32_t min_rows,
                                                         const A8Override& a8) {
    return layer_mask(widest_rows, min_rows, a8);
}
// The admission's decline reasons. Only the two memory reasons free the step tables (Routed::release, keep_steps =
// false); any other decline (no layer reaches the row threshold, a bad override, a pair outside the vote) keeps them, so a
// short prompt between two long ones does not make the next long one search them again (the same bits either way).
inline constexpr const char* kNoLayers = "no eligible layers at this row threshold and A8 policy";
inline constexpr const char* kMemoryQuery = "device memory query failed";
inline constexpr const char* kShortMemory = "insufficient device/host memory for the minimum W4A4 and MoE window plus reserve";
[[nodiscard]] inline bool memory_short(std::string_view why) noexcept {
    return why == kMemoryQuery || why == kShortMemory || why.starts_with("allocation failed");
}

// On a confirmed UMA device with a live host reading there is one pool. Charge
// the actual outstanding allocations and leave the shared host floor in both
// counters. Keep the larger device guard on discrete or unknown configurations.
[[nodiscard]] inline std::uint64_t reserve_bytes(std::uint64_t device_total, const host_memory::Reading& host,
                                                  bool integrated = false) noexcept {
    if (integrated && host.ok && host.total != 0U) return host_memory::floor_bytes(host.total);
    const std::uint64_t device = std::max<std::uint64_t>(6U * host_memory::kGiB, device_total / 16U);
    return host.ok ? std::max(device, host_memory::floor_bytes(host.total)) : device;
}

// Bytes new buffers may take: min(device free, MemAvailable) less `held_back` (what the run still allocates) and the
// reserve, saturating at 0. An unreadable meminfo leaves the device reading alone.
[[nodiscard]] inline std::uint64_t budget(std::uint64_t device_free, std::uint64_t device_total, std::uint64_t held_back,
                                          const host_memory::Reading& host, bool integrated = false) noexcept {
    const std::uint64_t room = host.ok ? std::min(device_free, host.available) : device_free;
    const std::uint64_t keep = reserve_bytes(device_total, host, integrated);
    if (room <= keep || room - keep <= held_back) return 0U;
    return room - keep - held_back;
}

// A sum of exact hipMalloc requests can fit even when their individual
// backing pages do not. Budget up to large-page rounding per pending
// allocation. This is a conservative planning allowance. Existing buffers
// are already reflected in the two free counters, at their actual cost.
[[nodiscard]] constexpr std::uint64_t allocation_charge(std::uint64_t bytes) noexcept {
    constexpr auto mask = 2U * host_memory::kMiB - 1U;
    return bytes > UINT64_MAX - mask ? UINT64_MAX : (bytes + mask) & ~mask;
}

// A warm request that needs zero new bytes must still protect the floor.
struct Memory {
    std::uint64_t device_free, device_total;
    host_memory::Reading host;
    bool integrated;
    [[nodiscard]] std::uint64_t reserve() const { return reserve_bytes(device_total, host, integrated); }
    [[nodiscard]] bool above_floor() const {
        return device_free >= reserve() && (!host.ok || host.available >= reserve());
    }
    [[nodiscard]] std::uint64_t available() const { return budget(device_free, device_total, 0U, host, integrated); }
};

// How many of the first `want` layers of `mask` can hold codes when `budget` bytes may still be allocated, at
// the cost of the selected projections only. A retained image is already in both memory readings.
[[nodiscard]] inline unsigned fit(const std::vector<std::uint8_t>& mask, const std::vector<std::uint8_t>& held, unsigned want,
                                  std::uint64_t per_layer, std::uint64_t budget, std::uint64_t gate_up_bytes = 0U) noexcept {
    unsigned n = 0;
    std::uint64_t need = 0;
    for (std::size_t l = 0; l < std::min(mask.size(), held.size()) && n < want; ++l) {
        if (mask[l] == 0U) continue;
        if (held[l] == 0U) {
            const auto bytes = mask[l] == kRouteGateUp && gate_up_bytes ? gate_up_bytes : per_layer;
            if (bytes > budget - need) break;
            need += bytes;
        }
        ++n;
    }
    return n;
}

// check_w4a4: the admission's new memory fits (need + headroom <= free, without wrapping).
[[nodiscard]] constexpr bool fits(std::uint64_t need, std::uint64_t headroom, std::uint64_t free_bytes) noexcept {
    return headroom <= free_bytes && need <= free_bytes - headroom;
}

// One MoE allocation for both routes. A cold admission allocates the agreed
// window directly. A replacement must fit while the old allocation is live.
struct MoeStorage {
    unsigned rows = 0;
    std::uint64_t workspace = 0;
    bool joint = false;

    [[nodiscard]] bool covers(unsigned n, std::uint64_t prefix) const noexcept {
        return rows >= n && workspace >= prefix;
    }
    [[nodiscard]] static constexpr std::uint64_t joint_charge(unsigned n, unsigned top_k, unsigned hidden) noexcept {
        return allocation_charge(prefill_joint_layout(n, top_k, hidden).bytes);
    }
    [[nodiscard]] std::uint64_t pending(unsigned n, std::uint64_t prefix, unsigned owned, unsigned top_k,
                                        unsigned hidden, unsigned inter, bool need_joint,
                                        unsigned down_width = 0U) const {
        const bool reuse = covers(n, prefix);
        const auto scratch = reuse ? 0U : prefill_moe_layout(n, top_k, owned, hidden, inter, down_width, prefix).bytes;
        const auto packed = need_joint && !(reuse && joint) ? joint_charge(reuse ? rows : n, top_k, hidden) : 0U;
        return allocation_charge(scratch) + packed;
    }
};

// Full tables precede gate/up-only tables. Thus the last table is always
// large enough to serve any remaining layers, even with interleaved routes.
// Order within each class is by layer. The execution order is unchanged.
[[nodiscard]] constexpr unsigned step_index(std::uint64_t layers, std::uint64_t down_a8, unsigned layer) noexcept {
    const auto bit = std::uint64_t{1} << layer;
    const auto full = layers & ~down_a8;
    const auto before = down_a8 & bit ? full | (down_a8 & (bit - 1U)) : full & (bit - 1U);
    return static_cast<unsigned>(std::popcount(before));
}

struct StepTables {
    unsigned selected = 0, held = 0;
    std::uint64_t bytes = 0;
    unsigned gate_only = 0;
    std::uint64_t gate_bytes = 0;
    [[nodiscard]] constexpr bool full(unsigned i) const noexcept { return i < selected - gate_only; }
    [[nodiscard]] constexpr std::uint64_t cost(unsigned i) const noexcept { return full(i) ? bytes : gate_bytes; }
};

struct Window {
    unsigned rows = 0;
    std::uint64_t cache_budget = 0;
    unsigned tables = 0;  // physical tables, including the shared last one if fewer than selected
    std::uint64_t new_steps = 0;  // charged backing of the new physical tables
    std::uint64_t staging = 0;  // Engram host work still outstanding after the vote
    unsigned stripe = 0;  // experts in the borrowed image, zero for the dedicated full image
    bool keep_tail = false;  // a separate image for the remaining experts avoids repeated encodes
};

// Keep the expensive step searches warm up to the base window. When all
// tables cannot fit, share the last table across the remaining layers. Below
// the base, prefer the widest viable chunk. Only surplus can cache codes.
template<class Pending>
[[nodiscard]] Window plan_window(unsigned base, unsigned chunk, unsigned widest, std::uint64_t available,
                                 std::uint64_t fixed, StepTables steps, Pending pending) {
    if (!base || !chunk || !widest || !steps.selected || steps.selected > model::dims::layers || !steps.bytes ||
        steps.held > steps.selected || steps.gate_only > steps.selected ||
        (steps.gate_only && (!steps.gate_bytes || steps.gate_bytes > steps.bytes)) || fixed > available)
        return {};
    Window best;
    for (unsigned rows = widest; rows != 0U; rows = (rows - 1U) / chunk * chunk) {
        const auto later = pending(rows);
        if (!fits(fixed, later, available)) continue;
        const auto room = available - fixed - later;
        auto left = room;
        auto tables = steps.held;
        while (tables < steps.selected && steps.cost(tables) <= left) {
            left -= steps.cost(tables);
            ++tables;
        }
        if (tables > best.tables) best = {rows, left, tables, room - left};
        if (best.tables == steps.selected || (rows <= base && best.rows != 0U)) break;
    }
    return best;
}

// The D1 vote carries the exact layer bits separately. A zero word declines the
// optional body. The two capacities are physical limits, never numerical selectors.
struct Vote {
    std::uint32_t threshold = 0, rows = 0, codes = 0;
    [[nodiscard]] constexpr std::uint64_t word() const noexcept {
        if (!rows || rows > 65535U || codes > 255U) return 0U;
        return threshold | (std::uint64_t{codes} << 32U) | (std::uint64_t{rows} << 48U);
    }
    [[nodiscard]] static constexpr Vote unpack(std::uint64_t v) noexcept {
        return {static_cast<std::uint32_t>(v), static_cast<std::uint32_t>((v >> 48U) & 65535U),
                static_cast<std::uint32_t>((v >> 32U) & 255U)};
    }
};
// a_down / b_down: each rank's down_a8_bits (the layers whose down stays A8); both ranks must run the same route per layer.
[[nodiscard]] constexpr Vote agree(Vote a, Vote b, std::uint64_t a_mask, std::uint64_t b_mask, std::uint64_t a_down = 0U,
                                   std::uint64_t b_down = 0U) noexcept {
    if (!a.word() || !b.word() || !a_mask || a_mask != b_mask || a_down != b_down || (a_down & ~a_mask) != 0U ||
        a.threshold != b.threshold)
        return {};
    return {a.threshold, std::min(a.rows, b.rows), std::min(a.codes, b.codes)};
}

}  // namespace strix::ds41::w4a4_cache
