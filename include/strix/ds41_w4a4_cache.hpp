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

// Extra whole-layer A8 fallbacks use the model policy's inclusive, zero-based range syntax.
// A malformed list declines the entire override, including any valid leading ranges.
[[nodiscard]] inline std::optional<std::uint64_t> a8_layers(std::string_view list) {
    std::uint64_t mask = 0;
    if (list.empty() || list == "none") return mask;
    for (;;) {
        const auto comma = list.find(',');
        lowprec::a4::LayerFallback range;
        if (!lowprec::a4::parse_fallback(std::string(list.substr(0, comma)) + ":all", range) ||
            range.last >= model::dims::layers) return std::nullopt;
        for (auto l = range.first; l <= range.last; ++l) mask |= std::uint64_t{1} << l;
        if (comma == std::string_view::npos) return mask;
        list.remove_prefix(comma + 1U);
    }
}

[[nodiscard]] constexpr bool policy_layer(std::uint32_t layer) noexcept {
    namespace a4 = ::strix::lowprec::a4;
    return layer < model::dims::layers &&
           kPolicy.act_class(layer, a4::Projection::gate_up) == a4::ActClass::a4 &&
           kPolicy.act_class(layer, a4::Projection::down) == a4::ActClass::a4 && kPolicy.gate_up.smooth == a4::Smooth::off &&
           kPolicy.down.smooth == a4::Smooth::off && kPolicy.gate_up.rotation == 128U && kPolicy.down.rotation == 128U &&
           kPolicy.gate_up.group == 32U && kPolicy.down.group == 32U;
}

// STRIX_DS41_W4A4_WEIGHT: the weight image rule of the W4A4 layers (gate / up and down). `policy` (default; unset or
// empty) keeps the model's [moe.a4_policy] weight rule; `mse_s16` takes the 16-level rule of core/iu4a4_rot.hpp (contract
// dense-iu4a4-rot-v3: weight codes in [-8, 7] with a signed block step, every block error at most the mse_clip one; the
// kernels and the activation side are unchanged). Read once per process: the step tables are searched once per layer.
// Two ranks vote it with the D1 fingerprint, so a pair never mixes rules.
[[nodiscard]] inline bool weight_s16() {
    static const bool value = ::strix::env_choice("STRIX_DS41_W4A4_WEIGHT", 0U, {"policy", "mse_s16"}) == 1U;
    return value;
}

// Vote and execute the same set. An override can remove an A4 layer, never add one.
[[nodiscard]] inline std::vector<std::uint8_t> layer_mask(const std::vector<std::uint32_t>& rows, std::uint32_t min_rows,
                                                          std::uint64_t a8) {
    std::vector<std::uint8_t> mask(rows.size(), 0U);
    for (std::size_t l = 0; l < rows.size() && l < model::dims::layers; ++l)
        mask[l] = policy_layer(static_cast<std::uint32_t>(l)) && rows[l] != 0U && rows[l] >= min_rows &&
                  (a8 & (std::uint64_t{1} << l)) == 0U ? 1U : 0U;
    return mask;
}

[[nodiscard]] inline std::uint64_t layer_bits(const std::vector<std::uint8_t>& mask) noexcept {
    std::uint64_t bits = 0;
    for (std::size_t l = 0; l < mask.size() && l < model::dims::layers; ++l)
        if (mask[l] != 0U) bits |= std::uint64_t{1} << l;
    return bits;
}

// Kept free for the run's other allocations after the buffers: max(6 GiB, device total / 16) and, when /proc/meminfo is
// readable, at least the host floor (on a unified-memory node the buffers are host RAM).
[[nodiscard]] inline std::uint64_t reserve_bytes(std::uint64_t device_total, const host_memory::Reading& host) noexcept {
    const std::uint64_t device = std::max<std::uint64_t>(6U * host_memory::kGiB, device_total / 16U);
    return host.ok ? std::max(device, host_memory::floor_bytes(host.total)) : device;
}

// Bytes new buffers may take: min(device free, MemAvailable) less `held_back` (what the run still allocates) and the
// reserve, saturating at 0. An unreadable meminfo leaves the device reading alone.
[[nodiscard]] inline std::uint64_t budget(std::uint64_t device_free, std::uint64_t device_total, std::uint64_t held_back,
                                          const host_memory::Reading& host) noexcept {
    const std::uint64_t room = host.ok ? std::min(device_free, host.available) : device_free;
    const std::uint64_t keep = reserve_bytes(device_total, host);
    if (room <= keep || room - keep <= held_back) return 0U;
    return room - keep - held_back;
}

// How many of the first `want` layers of `mask` can hold codes when `budget` bytes may still be allocated, at
// `per_layer` bytes per new buffer (`held[l]` != 0: the layer already holds one, free).
[[nodiscard]] inline unsigned fit(const std::vector<std::uint8_t>& mask, const std::vector<std::uint8_t>& held, unsigned want,
                                  std::uint64_t per_layer, std::uint64_t budget) noexcept {
    unsigned n = 0;
    std::uint64_t need = 0;
    for (std::size_t l = 0; l < std::min(mask.size(), held.size()) && n < want; ++l) {
        if (mask[l] == 0U) continue;
        if (held[l] == 0U) {
            if (per_layer > budget - need) break;
            need += per_layer;
        }
        ++n;
    }
    return n;
}

// check_w4a4: the admission's new memory fits (need + headroom <= free, without wrapping).
[[nodiscard]] constexpr bool fits(std::uint64_t need, std::uint64_t headroom, std::uint64_t free_bytes) noexcept {
    return headroom <= free_bytes && need <= free_bytes - headroom;
}

// The common raw slots are live even for W4A4. On first use the base allocation
// precedes optional growth. Growth holds the old scratch until the replacement
// succeeds, and the joint pass can allocate its packed inputs on a later layer.
[[nodiscard]] inline std::uint64_t pending_moe_bytes(unsigned held, unsigned base, unsigned rows, unsigned owned,
                                                     unsigned top_k, unsigned hidden, unsigned inter) {
    const auto bytes = [&](unsigned n) { return prefill_moe_layout(n, top_k, owned, hidden, inter, 0U).bytes; };
    const unsigned live = held == 0U ? base : held;
    return (held == 0U ? bytes(base) : 0U) + (rows > live ? bytes(rows) : 0U) +
           prefill_joint_layout(std::max(rows, live), top_k, hidden).bytes;
}

struct Window {
    unsigned rows = 0;
    std::uint64_t cache_budget = 0;
};

// The routed window may be smaller than the base A8 scratch. Prefer whole chunks up
// to the widest pass, then give only the remainder to optional resident code images.
template<class Missing, class Pending>
[[nodiscard]] Window plan_window(unsigned base, unsigned chunk, unsigned widest, std::uint64_t available,
                                 Missing missing, Pending pending) {
    if (base == 0U || chunk == 0U || base > widest) return {};
    for (unsigned rows = widest;; rows = std::max(base, (rows - 1U) / chunk * chunk)) {
        const auto required = missing(rows);
        const auto later = pending(rows);
        if (fits(required, later, available)) return {rows, available - required - later};
        if (rows == base) return {};
    }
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
[[nodiscard]] constexpr Vote agree(Vote a, Vote b, std::uint64_t a_mask, std::uint64_t b_mask) noexcept {
    if (!a.word() || !b.word() || !a_mask || a_mask != b_mask || a.threshold != b.threshold) return {};
    return {a.threshold, std::min(a.rows, b.rows), std::min(a.codes, b.codes)};
}

}  // namespace strix::ds41::w4a4_cache
