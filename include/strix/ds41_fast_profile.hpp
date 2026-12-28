#pragma once
// ONE resolver of the DeepSeek V4.1 FAST prefill levers, read by the device prefill (server and CLI alike) and by the
// prefix-cache identity, so both always agree.
//   STRIX_DS41_FAST_PREFILL=1 (default off) = profile ds41-fast-pf-v1:
//     attention  STRIX_DS41_FAST_ATTN=2   ds41-attn-bf16flash-v1 (BF16 one-pass sparse attention, shared flash core)
//     MoE        STRIX_DS41_FAST_MOE=1    ds41-moe-relaxed-v1
//     dense      STRIX_DS41_FAST_DENSE=1  ds41-dense-f16-v1 (shared policy dense-q8a8-f16-v1)
// A lever variable that is set (any value, "0" = off) wins over the profile. Changes logits; see docs/toggles.md.
// Bundle rules (explicit member wins, explicit OFF beats the bundle) are the shared ones: strix/fast_profile.hpp.
#include "strix/fast_profile.hpp"

#include <cstdlib>
#include <string>

namespace strix::ds41::fast_profile {
// Resolve INT8 wire compression preference: explicit STRIX_DS41_WIRE_INT8 wins over
// STRIX_TP2_WIRE_INT8, which wins over the tier default (true only for turbo).
inline bool parse_wire_int8_override(const char* raw) noexcept {
    return strix::envcfg::parse_flag(raw, false, strix::EnvFlagMatch::exact);
}
inline bool resolve_wire_int8(const char* ds41_env, const char* tp2_env, bool turbo_default = false) noexcept {
    if (ds41_env && *ds41_env) return parse_wire_int8_override(ds41_env);
    if (tp2_env && *tp2_env) return parse_wire_int8_override(tp2_env);
    return turbo_default;
}
inline bool wire_int8_from_env(bool turbo_default = false) {
    return resolve_wire_int8(strix::envcfg::text("STRIX_DS41_WIRE_INT8"),
                             strix::envcfg::text("STRIX_TP2_WIRE_INT8"),
                             turbo_default);
}

// The device, rank vote and cache namespace must observe the same startup intent.
struct DraftArms {
    bool want_single_ob = strix::envcfg::flag("STRIX_DS41_FAST_SINGLE_OB", false);
    bool want_dense_a8 = strix::envcfg::flag("STRIX_DS41_FAST_DENSE_A8", false);
    bool want_shared_a8 = strix::envcfg::flag("STRIX_DS41_FAST_SHARED_A8", false);
    bool want_hc_bf16 = strix::envcfg::flag("STRIX_DS41_FAST_HC_BF16", false);
    bool want_full_peer_lead = strix::envcfg::flag("STRIX_DS41_FAST_FULL_PEER_LEAD", false);
    bool want_half_bf16 = strix::envcfg::flag("STRIX_DS41_FAST_HALF_BF16", false);
    bool want_wire_int8 = wire_int8_from_env(false);
    bool want_proj_wmma = strix::envcfg::flag("STRIX_DS41_FAST_PROJECTION_WMMA", false);
    bool want_router_wmma = strix::envcfg::flag("STRIX_DS41_FAST_ROUTER_WMMA", false);

    [[nodiscard]] std::string identity() const {
        std::string id;
        if (want_single_ob) id += "+single_ob";
        if (want_dense_a8) id += "+dense_a8";
        if (want_shared_a8) id += "+shared_a8";
        if (want_hc_bf16) id += "+hc_bf16";
        if (want_proj_wmma) id += "+proj_wmma";
        if (want_router_wmma) id += "+router_wmma";
        if (want_half_bf16) id += "+half_bf16";
        if (want_wire_int8) id += "+wire_int8";
        if (want_full_peer_lead) id += "+full_peer_lead";
        return id.empty() ? id : "d1-draft-v1" + id;
    }
};
inline const DraftArms& draft_arms() {
    static const DraftArms arms;
    return arms;
}

inline constexpr strix::fast_profile::Member kMembers[] = {
    {"STRIX_DS41_FAST_ATTN", "2", "ds41-attn-bf16flash-v1", "1 2"},
    {"STRIX_DS41_FAST_MOE", "1", "ds41-moe-relaxed-v1"},
    {"STRIX_DS41_FAST_DENSE", "1", "ds41-dense-f16-v1"},
};
inline constexpr strix::fast_profile::Bundle kBundle{"STRIX_DS41_FAST_PREFILL", "ds41-fast-pf-v1", kMembers};
inline const char* attention() { return strix::fast_profile::lever(kBundle, kMembers[0]); }  // "1" f16wmma-v1, "2" bf16flash-v1
inline bool attention_on() { const char* v = attention(); return (v[0] == '1' || v[0] == '2') && v[1] == 0; }
inline bool attention_flash() { const char* v = attention(); return v[0] == '2' && v[1] == 0; }
inline bool moe_on() { const char* v = strix::fast_profile::lever(kBundle, kMembers[1]); return v[0] == '1' && v[1] == 0; }
inline bool dense_on() { const char* v = strix::fast_profile::lever(kBundle, kMembers[2]); return v[0] == '1' && v[1] == 0; }
// Explicit FAST lever, not a bundle member until its qualification receipt: the Engram KV projection on the shared
// FP16 WMMA core (STRIX_DS41_FAST_ENGRAM=1, policy ds41-engram-f16wmma-v1; src/hip_ds41_layer.hip). Changes logits.
inline constexpr strix::fast_profile::Member kEngram{"STRIX_DS41_FAST_ENGRAM", "1", "ds41-engram-f16wmma-v1"};
inline bool engram_on() { return strix::fast_profile::switch_on(strix::envcfg::text(kEngram.env)); }
// Schedule only. Never select FAST arithmetic or join a profile bundle implicitly.
inline bool overlap_engram(bool fast_engram) {
    return fast_engram && strix::envcfg::flag("STRIX_DS41_PREFILL_OVERLAP_ENGRAM", false, strix::EnvFlagMatch::exact);
}

// Explicit FAST lever, not a bundle member until its qualification receipt: the prefill shared expert on the FAST dense
// core (STRIX_DS41_FAST_SHARED=1, policy ds41-shared-f16-v1; src/hip_deepseek41_prefill.hip Op::shared_expert). Changes logits.
inline constexpr strix::fast_profile::Member kShared{"STRIX_DS41_FAST_SHARED", "1", "ds41-shared-f16-v1"};
inline bool shared_on() { return strix::fast_profile::switch_on(strix::envcfg::text(kShared.env)); }
// Explicit FAST lever (with the FAST MoE lever): the relaxed routed-expert kernels in their FP16-operand form
// (STRIX_DS41_FAST_MOE_F16=1, policy ds41-moe-f16wmma-v1; src/hip_ds41_prefill.hip). Changes logits.
inline constexpr strix::fast_profile::Member kMoeF16{"STRIX_DS41_FAST_MOE_F16", "1", "ds41-moe-f16wmma-v1"};
inline bool moe_f16_on() { return strix::fast_profile::switch_on(strix::envcfg::text(kMoeF16.env)); }
inline bool moe_i4_on() {
    const char* value = strix::envcfg::text("STRIX_DS41_FAST_I4");
    return value && std::string_view(value) == "1";
}
enum class MoeI4Scope : unsigned char { all, gate_up, invalid };
inline MoeI4Scope moe_i4_scope(const char* raw = strix::envcfg::text("STRIX_DS41_FAST_I4_SCOPE")) noexcept {
    if (!raw || std::string_view(raw) == "all") return MoeI4Scope::all;
    if (std::string_view(raw) == "gu") return MoeI4Scope::gate_up;
    return MoeI4Scope::invalid;
}
// Preserve decimal-prefix parsing and unsigned wrap, including zero and negative values.
// Also accepts the canonical unsigned value exported by the pair resolver.
inline unsigned dense_min_rows_value(const char* raw) {
    return raw ? static_cast<unsigned>(std::strtoull(raw, nullptr, 10)) : 128U;
}
inline unsigned dense_min_rows() {
    return dense_min_rows_value(strix::envcfg::text("STRIX_DS41_FAST_DENSE_MIN_ROWS"));
}
}  // namespace strix::ds41::fast_profile
