#pragma once
// Qwen full-attention decode through the shared prepared BF16 core (FAST / TURBO, opt-in; host part, no HIP).
//
// The engine keeps its prep (attn_core::dense_decode::prep<256>: q/k RMSNorm, NeoX partial RoPE, BF16 cache write); the
// shared core (attn_core/prepared_bf16_attention.hpp, PreparedBf16Policy<256, heads / kv_heads, false, false>) attends
// over the same [position][kv_head][256] BF16 cache (paged slot caches through attn_core/prepared_bf16_pointer_pages.hpp),
// and the shared sigmoid gate (attn_core/output_gate_hip.hpp) applies the output gate after.
// The core's split-K partition and
// merge differ from dense_decode's 8-wave stride merge, so the route changes bits: EXACT never takes it (the resolver
// refuses the switch there), and the engine keeps dense_decode whenever the option is off (the default).
// Opt-in until its GPU gate v2 receipt (wave ticket attnshare-qwen) exists; then it becomes the FAST / TURBO default.

#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"

#include <cstddef>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace strix::qwen35::decode_attn_core {
namespace sp = ::strix::profile;

inline constexpr auto kIdentity = "attn.qwen35.decode-prepared-bf16@1";
inline constexpr auto kEnv = "STRIX_QWEN35_DECODE_ATTN_CORE";
inline constexpr unsigned kDim = 256U;

inline constexpr sp::Lever kLever{
    .name = kIdentity, .env = kEnv, .option = "",
    .value = {}, .builtin = "0", .kind = sp::Kind::bit_changing,
    .runnable = {false, true, false, true}, .target = "1", .off = "0",
    .source = "Qwen full-attention decode (C1 window and packed slot groups) on the shared prepared BF16 core; "
              "gate v2 receipt pending (opt-in)",
    .omit_builtin_fingerprint = true,
    .identity = {{{"0", "v1"}, {"1", kIdentity}}}, .env_flag_match = EnvFlagMatch::exact,
    .omit_builtin_ladder = true,
};

// The query groups the adapter instantiates (heads / kv_heads of the Dim-256 Qwen full-attention layers).
inline constexpr unsigned kGroups[] = {6U, 8U, 12U};

[[nodiscard]] constexpr bool group_instantiated(unsigned group) noexcept {
    for (const unsigned g : kGroups)
        if (g == group) return true;
    return false;
}

// Query group of the core route for this layer geometry, 0 = the route does not serve it (the engine keeps dense_decode).
// Tensor parallel decode keeps dense_decode (its per-rank head split is not gated here).
[[nodiscard]] constexpr unsigned route_group(bool enabled, unsigned head_dim, unsigned heads, unsigned kv_heads,
                                             bool tensor_parallel) noexcept {
    if (!enabled || tensor_parallel || head_dim != kDim || kv_heads == 0U || heads % kv_heads != 0U) return 0U;
    const unsigned group = heads / kv_heads;
    return group_instantiated(group) ? group : 0U;
}

// Which attend a full-attention decode window takes. Order is the engine's: cache-only, slots, wide flash and the
// split-K walk keep their routes; the core replaces only the dense_decode attend of decode windows (rows <= 16: one
// session, or one packed slot group each). One slot group above kMaxWindowRows sends the whole step to dense_decode.
inline constexpr unsigned kMaxWindowRows = 16U;
enum class Attend { dense_decode, core };
[[nodiscard]] constexpr Attend single_session(unsigned group, unsigned rows, bool cache_only, bool flash,
                                              bool split) noexcept {
    return group != 0U && rows != 0U && rows <= kMaxWindowRows && !cache_only && !flash && !split ? Attend::core
                                                                                                   : Attend::dense_decode;
}
[[nodiscard]] constexpr Attend slot_group(unsigned group, unsigned rows) noexcept {
    return group != 0U && rows != 0U && rows <= kMaxWindowRows ? Attend::core : Attend::dense_decode;
}

// Element offsets of attention layer `attn_layer`'s K and V planes inside one slot page (kv_rows = the page rows) or one
// linear slot plane (kv_rows = the slot capacity): every layer stores K then V, kv_rows x kv_width halfs each.
struct Planes {
    std::size_t key, value;
};
[[nodiscard]] constexpr Planes slot_planes(unsigned attn_layer, unsigned kv_rows, unsigned kv_width) noexcept {
    const std::size_t stride = std::size_t(kv_rows) * kv_width;
    return {2U * attn_layer * stride, 2U * attn_layer * stride + stride};
}

// The output gate of the Qwen query projection: per head [q (kDim) | gate (kDim)], so the gate row of (row, head) starts
// at q_in + (row * heads + head) * stride + offset (dense_decode Params q_stride = 2 * Dim, gate at +Dim).
struct Gate {
    std::size_t stride, offset;
};
inline constexpr Gate kGate{2U * kDim, kDim};

// Profile admission: the switch runs only in FAST / TURBO. `tier` empty = an app without a profile (the cohort
// benchmark): the explicit switch is then itself the FAST-class opt-in. EXACT (standard) and quality refuse it.
struct Admission {
    bool on = false;
    bool requested = false;
    const char* refused = nullptr;
};
[[nodiscard]] constexpr Admission admit(bool requested, std::optional<sp::Name> tier) noexcept {
    if (!requested) return {};
    if (tier && *tier != sp::Name::fast && *tier != sp::Name::turbo)
        return {false, true, "exact-profile"};
    return {true, true, nullptr};
}

// The one resolution of the switch for every entry point (decode / spec / cohort CLI and the HTTP server): kLever goes
// through the shared lever resolver (profile::resolve_switches), so the explicit setting, its status and the off value
// come from the same table logic as every other lever; `admit` then applies the tier refusal. `env` empty = the process
// environment. No profile (`tier` empty: cohort benchmark, server) resolves the row in the FAST column.
struct Resolved {
    Admission admission{};
    sp::Status status = sp::Status::builtin;
    std::string value;
};
[[nodiscard]] inline Resolved resolve_entry(std::optional<sp::Name> tier, const sp::Lookup& env = {}) {
    const auto entries = sp::resolve_switches(
        std::span<const sp::Lever>(&kLever, 1U), tier.value_or(sp::Name::fast), sp::Regime{}, false, {}, {},
        [](const sp::Lever& lever, unsigned c) {
            return sp::admit_column(lever.ready[c], lever.runnable[c], false);
        },
        [&](const sp::Lever& lever) -> std::optional<sp::SwitchSetting> {
            const char* raw = sp::environment(env, lever.env);
            if (!raw) return std::nullopt;
            // EnvFlagMatch::exact: only the target spelling turns it on; anything else is the off value.
            const std::string_view v = ::strix::envcfg::parse_flag(raw, false, EnvFlagMatch::exact) ? lever.target : lever.off;
            return sp::SwitchSetting{v, raw};
        });
    Resolved out;
    if (entries.empty()) return out;
    const auto& entry = entries.front();
    out.status = entry.status;
    out.value = entry.value;
    const bool requested = (entry.status == sp::Status::explicit_env || entry.status == sp::Status::explicit_cli)
                           && entry.value == kLever.target;
    out.admission = admit(requested, tier);
    return out;
}

// Resolves once and prints one receipt line when the switch is set.
inline bool resolve(std::optional<sp::Name> tier, const sp::Lookup& env = {}) {
    const auto r = resolve_entry(tier, env);
    const auto& a = r.admission;
    if (!env) ::strix::envcfg::record(kEnv, sp::environment(env, kEnv), a.on ? "1" : "0");
    if (a.requested)
        std::fprintf(stderr, "%s enabled=%u tier=%s status=%s%s%s\n", kIdentity, a.on ? 1U : 0U,
                     tier ? sp::name(*tier) : "unprofiled", sp::status_name(r.status),
                     a.refused ? " refused=" : "", a.refused ? a.refused : "");
    return a.on;
}

}  // namespace strix::qwen35::decode_attn_core
