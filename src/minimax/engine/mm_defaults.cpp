#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
// MiniMax M3.1 defaults-on resolver: the table of default-ON items, the baseline master switch and the canonical
// effective configuration (see mm_defaults.hpp).
#include "minimax/engine/mm_defaults.hpp"
#include "strix/profiles/minimax_pair_defaults.hpp"
#include "strix/dist/transport_caps.hpp"
#include "strix/dist/transport_spec.hpp"
#include "strix/env_flags.hpp"
#include "strix/host_memory.hpp"
#include "minimax/engine/mm_fast_i4.hpp"
#include "minimax/engine/mm_profile_table.hpp"
#include "minimax/engine/mm_sp4_attn.hpp"
#include "minimax/engine/mm_hybrid_rot_lut.hpp"
#include "strix/family_unbound_levers.hpp"
#include "strix/moe/expert_gemm_override.hpp"
#include "minimax/engine/route_identity.hpp"
#include "core/layer_set.hpp"
#include "moe_core/grouped_policy.hpp"
#include "minimax/serve/minimax_sched.hpp"
#include "minimax/dspark/minimax_auto.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "minimax/serve/minimax_dspark_policy.hpp"

#include <array>
#include <cstdio>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <set>
#include <sstream>
#include <stdexcept>

#ifndef STRIX_MM_GU4_SCALAR
#define STRIX_MM_GU4_SCALAR 1
#endif

namespace strix::minimax::defaults {
namespace {

// Measurement evidence for the adopted production defaults.
using profile::minimax_pair::kItems;

// Route switches whose code default is the production route; printed as set or "default".
constexpr const char* kRoute[] = {"STRIX_MM_XFER", "STRIX_MM_PFX", "STRIX_MM_PF_INTERLEAVE"};

std::mutex g_mutex;
bool g_applied = false;
std::set<std::string> g_exported;

int export_env(const char* name, const char* value, int overwrite) {
#ifdef _WIN32
    if (!overwrite && envcfg::lookup_unrecorded(name)) return 0;
    return ::_putenv_s(name, value);
#else
    return ::setenv(name, value, overwrite);
#endif
}
const char* process_env(const char* name) { return envcfg::lookup_unrecorded(name); }

}  // namespace

std::span<const Item> items() { return kItems; }

std::size_t pf_async_min_rows(const char* value) {
    if (value == nullptr) return 2048;
    std::size_t rows = 0;
    const char* end = value + std::strlen(value);
    const auto parsed = std::from_chars(value, end, rows);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("STRIX_MM_PF_ASYNC_MIN_ROWS: nonnegative row count required");
    return rows;
}

DecodeExchange decode_exchange(const Lookup& env, bool direct_available) {
    const char* value = env("STRIX_MM_XFER");
    if (!value) return direct_available ? DecodeExchange::off : DecodeExchange::active;
    if (std::string_view(value) == "on") return DecodeExchange::active;
    if (std::string_view(value) == "off") return DecodeExchange::off;
    return DecodeExchange::loaded;
}

std::string_view decode_exchange_name(DecodeExchange mode) {
    switch (mode) {
    case DecodeExchange::off: return "off";
    case DecodeExchange::loaded: return "load";
    case DecodeExchange::active: return "on";
    }
    return {};
}

bool baseline(const Lookup& env) {
    const char* v = env(kBaselineEnv);
    return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
}

std::vector<Resolved> resolve(const Lookup& env) {
    const bool base = baseline(env);
    std::vector<Resolved> out;
    out.reserve(std::size(kItems));
    profile::for_each_default(kItems, base, env, [&](const Item& item, profile::DefaultValue value) {
        out.push_back({&item, std::move(value.value), value.source});
    });
    return out;
}

strix::xport::PairWire decode_wire(const Lookup& env, bool direct_available) {
    const char* const raw = env(kDecodeWire.env.data());
    const bool set = raw != nullptr && *raw != '\0';
    if (set && std::string_view(raw) != "0" && std::string_view(raw) != "1")
        throw std::invalid_argument(std::string(kDecodeWire.env) + " must be 0 or 1");
    const char* const raw_i8 = env(strix::xport::kInt8WireEnv);
    const bool i8_set = raw_i8 != nullptr && *raw_i8 != '\0';
    if (i8_set && std::string_view(raw_i8) != "0" && std::string_view(raw_i8) != "1")
        throw std::invalid_argument(std::string(strix::xport::kInt8WireEnv) + " must be 0 or 1");
    const bool i8_on = i8_set && std::string_view(raw_i8) == "1";
    const bool i8_off = i8_set && std::string_view(raw_i8) == "0";
    const char* const word = env(kProductProfileEnv);
    const auto tier = word != nullptr && *word != '\0' && profile::is_name(word) ? profile::parse(word) : profile::Name::standard;
    const bool base = baseline(env) || strix::envcfg::parse_flag(env("STRIX_BASELINE"), false, strix::EnvFlagMatch::exact);
    // Precedence: explicit STRIX_MM_DECODE_WIRE_BF16 -> explicit STRIX_TP2_WIRE_INT8 -> tier default
    // (turbo: i8b64, fast: bf16, exact/quality/standard/baseline: f32).
    // When direct_available is true and the decode exchanger is not active, decline profile-selected packed wires to
    // f32 so direct DeviceExchange starts cleanly; keep explicitly requested wires armed so the engine refuses them.
    const bool direct_declined = direct_available && decode_exchange(env, true) != DecodeExchange::active;
    const bool turbo_i8_candidate = !set && !i8_off && !base && tier == profile::Name::turbo;
    const bool fast_bf16_candidate = !set && !i8_on && !base && (tier == profile::Name::fast || (i8_off && tier == profile::Name::turbo));
    const bool turbo_i8_default = turbo_i8_candidate && !direct_declined;
    const bool fast_bf16_default = fast_bf16_candidate && !direct_declined;
    const char* const request = set ? (std::string_view(raw) == "1" ? "bf16" : "f32")
                                    : (i8_on || turbo_i8_default) ? "i8b64"
                                    : fast_bf16_default ? "bf16"
                                    : nullptr;
    auto wire = strix::xport::resolve_pair_wire(kDecodeWire, request, tier, base);
    if (!set && i8_on)
        wire.reason = "explicit STRIX_TP2_WIRE_INT8=1 under " + std::string(profile::name(tier)) + " (bit-changing)";
    else if (turbo_i8_default)
        wire.reason = "profile turbo default (i8b64; STRIX_TP2_WIRE_INT8=0 drops to bf16, STRIX_MM_DECODE_WIRE_BF16=0 restores FP32)";
    else if (fast_bf16_default)
        wire.reason = std::string("profile ") + profile::name(tier) + " default (bit-changing, gate v2 FAST PASS)";
    else if (direct_declined && (turbo_i8_candidate || fast_bf16_candidate))
        wire.reason = "declined: direct DeviceExchange routes decode without STRIX_MM_XFER=on (f32)";
    if (wire.packed()) {
        const auto expected = wire.format == xport::ExchangeFormat::i8b64 ? kDecodeWireInt8Identity : kDecodeWireIdentity;
        if (wire.identity != expected)
            throw std::logic_error("MiniMax decode wire identity differs from its profile row");
    }
    return wire;
}

xport::ExchangeFormat decode_wire_format(const Lookup& env, bool direct_available) { return decode_wire(env, direct_available).format; }

namespace {
bool prefill_wire_default_eligible(const Lookup& env, bool direct_available = false) {
    const char* pfx = env("STRIX_MM_PFX");
    if (pfx != nullptr && *pfx != '\0' && std::string_view(pfx) != "on") return false;
    const char* serve_pfx = env("STRIX_MM_SERVE_PFX");
    if (serve_pfx != nullptr && *serve_pfx != '\0' && std::string_view(serve_pfx) != "1" && std::string_view(serve_pfx) != "on") return false;
    const char* interleave = env("STRIX_MM_PF_INTERLEAVE");
    if (interleave != nullptr && std::string_view(interleave) == "comm") return false;
    if (direct_available) {
        const bool pfx_explicit_on = pfx != nullptr && std::string_view(pfx) == "on";
        const bool serve_pfx_explicit_on = serve_pfx != nullptr &&
            (std::string_view(serve_pfx) == "1" || std::string_view(serve_pfx) == "on");
        if (!pfx_explicit_on && !serve_pfx_explicit_on) return false;
    }
    return true;
}
}  // namespace

const char* prefill_wire_request(const Lookup& env, bool direct_available) {
    const char* const shared = env(strix::xport::kExchangeFormatEnv);
    const char* const own = env(kPrefillWire.env.data());
    const char* const word = env(kProductProfileEnv);
    const auto tier = word != nullptr && *word != '\0' && profile::is_name(word) ? profile::parse(word) : profile::Name::standard;
    const bool base = baseline(env) || strix::envcfg::parse_flag(env("STRIX_BASELINE"), false, strix::EnvFlagMatch::exact);
    if (own != nullptr && *own != '\0') {
        const auto wire = strix::xport::resolve_pair_wire(kPrefillWire, own, tier, base);
        if (shared != nullptr && *shared != '\0' && std::string_view(shared) != wire.name())
            throw std::invalid_argument(std::string(kPrefillWire.env) + "=" + wire.name() + " and " + strix::xport::kExchangeFormatEnv +
                                        "=" + shared + " name different wire formats for the same prefill joins");
        return wire.name();  // static storage
    }
    if (shared != nullptr && *shared != '\0') return shared;
    const char* const raw_i8 = env(strix::xport::kInt8WireEnv);
    const bool i8_set = raw_i8 != nullptr && *raw_i8 != '\0';
    if (i8_set && std::string_view(raw_i8) != "0" && std::string_view(raw_i8) != "1")
        throw std::invalid_argument(std::string(strix::xport::kInt8WireEnv) + " must be 0 or 1");
    if (i8_set && std::string_view(raw_i8) == "1") return "i8b64";
    if (!base && prefill_wire_default_eligible(env, direct_available)) {
        if (tier == profile::Name::turbo && !i8_set) return "i8b64";
        if (tier == profile::Name::fast || tier == profile::Name::turbo) return "bf16";
    }
    return nullptr;
}

namespace {
// The product profile word's resolution for the startup-scoped switches (strict: an unknown word throws; else it is
// ignored, as prefill_policy() always did). The tp2_exchange_fmt row reads the one prefill wire request, so a format
// selected by STRIX_MINIMAX_XPORT_FMT enters the fingerprint exactly as the same value of STRIX_TP2_EXCHANGE_FMT.
profile::Resolution resolve_startup_profile(const Lookup& env, const Lookup& settings, bool strict, bool direct_available = false) {
    profile::Inputs in;
    if (const char* name = env(kProductProfileEnv); name != nullptr && *name != 0 && (strict || profile::is_name(name)))
        in.profile = profile::parse(name);
    (void)decode_wire(env, direct_available);  // the shared pair adapter admits the decode wire (throws before any resolution)
    // Startup scope of decode_wire_bf16 (kDecodeWireStartupLadder): the pair engine runs on HIP, and the startup device
    // is the measured pair architecture (inspection runs without a device).
    in.backend = std::string(kDecodeWireStartupBackend);
    in.startup_device = std::string(kDecodeWireStartupDevice);
    const char* const wire = prefill_wire_request(env, direct_available);
    if (wire == nullptr || *wire == '\0') {
        in.env = settings;
    } else {
        in.env = [settings, wire](const char* key) {
            return std::strcmp(key, strix::xport::kExchangeFormatEnv) == 0 ? wire : settings(key);
        };
    }
    return profile::resolve(profile_engine(), in);
}
}  // namespace

const char* msa_flash_decline_reason(bool rework, bool fused, unsigned layers) {
    if (!rework) return "STRIX_MM_PF_MSA_REWORK=0";
    if (!fused) return "STRIX_MM_ATTN_PREFILL=off";
    if (layers == 0) return "STRIX_MM_PF_MSA_FLASH_LAYERS selects no layers";
    return nullptr;
}

PrefillPolicy prefill_policy(const Lookup& env, bool direct_available) {
    namespace fp = strix::fast_profile;
    const fp::Member& flash = kFastMembers[0];
    const char* raw = env(flash.env);
    if (fp::set(raw) && std::strcmp(raw, "0") != 0 && !fp::accepted(flash, raw))
        throw std::invalid_argument("STRIX_MM_PF_MSA_FLASH must be 0, 1, 2 or 3");
    PrefillPolicy p;
    const auto profile = resolve_startup_profile(env, env, false, direct_available);
    const auto setting = [&](const char* key, std::string_view row) -> const char* {
        if (const char* value = env(key)) return value;
        const auto* entry = profile.find(row);
        return entry && strix::profile::applied(entry->status) ? entry->value.c_str() : nullptr;
    };
    const char* format = setting("STRIX_MMX_MODEL_FORMAT", "model_format");
    const bool legacy_i4 = fp::set(format) && std::strcmp(format, "fast_i4") == 0;
    if (fp::set(format) && !legacy_i4 && std::strcmp(format, "exl3") != 0)
        throw std::invalid_argument("STRIX_MMX_MODEL_FORMAT must be exl3 or fast_i4");
    if (const char* layers = setting("STRIX_MM_IU4_LAYERS", "iu4_layers"); fp::set(layers) && (legacy_i4 || !fp::set(format))) {
        p.iu4_layers = strix::core::parse_layer_set(layers, kFirstIu4Layer, kMsaLayers, "STRIX_MM_IU4_LAYERS");
        p.fast_i4 = p.iu4_layers.count() != 0;
    } else if (legacy_i4) {
        const char* keep = env("STRIX_MMX_FAST_I4_EXL3_LAYERS");
        const auto exl3 = strix::core::parse_layer_set(fp::set(keep) ? keep : engine::fast_i4::kQualityExl3Layers,
                                                     kFirstIu4Layer, kMsaLayers, "STRIX_MMX_FAST_I4_EXL3_LAYERS");
        for (unsigned l = kFirstIu4Layer; l < kMsaLayers; ++l) if (!exl3.test(l)) p.iu4_layers.set(l);
        p.fast_i4 = true;
    }
    // The legacy environment-only format remains available for existing measurement scripts.
    if (p.fast_i4) {
        const char* tier = env(kProductProfileEnv);
        if (tier != nullptr && profile::is_name(tier)) {
            const auto name = profile::parse(tier);
            if (name != profile::Name::fast && name != profile::Name::turbo)
                throw std::invalid_argument("MiniMax IU4 expert prefill requires --profile fast or --profile turbo");
        }
    }
    namespace eg = strix::moe_core::expert_gemm;
    const auto request = [&](std::string_view key) {
        const char* v = env(key.data());
        return std::string_view(v ? v : "");
    };
    const auto body = request(eg::kOverrideEnv);
    if (!body.empty() && body != "table" && body != "incumbent" && body != "fused" && body != "w4a4")
        throw std::invalid_argument("STRIX_MOE_EXPERT_GEMM must be table, incumbent, fused or w4a4");
    p.rotated_w4a4 = body == "w4a4";
    if (p.rotated_w4a4) {
        if ((profile.profile != profile::Name::fast && profile.profile != profile::Name::turbo) ||
            baseline(env) || strix::envcfg::parse_flag(env("STRIX_BASELINE"), false, strix::EnvFlagMatch::exact))
            throw std::invalid_argument("STRIX_MOE_EXPERT_GEMM=w4a4 requires --profile fast or turbo without baseline");
        const auto fakeq = request("STRIX_MMX_FAKEQ_A4");
        if (p.fast_i4 || route::fp32_profile(env("STRIX_MM_PREFILL_IDENTITY")) || request("STRIX_MM_MOE") == "off" ||
            (!fakeq.empty() && fakeq != "0"))
            throw std::invalid_argument("STRIX_MOE_EXPERT_GEMM=w4a4 conflicts with fast_i4, fp32 prefill, MoE off or fake quantization");
        bool act_ok = false, given = false, arm_ok = false, image_ok = false;
        const auto act = eg::parse_w4a4_activation(request(eg::kW4a4ActivationEnv), act_ok, given);
        const auto arm = eg::parse_w4a4_arm(request(eg::kW4a4ArmEnv), arm_ok);
        const bool stream = eg::parse_w4a4_image_stream(request(eg::kW4a4ImageEnv), image_ok);
        if (!act_ok || (given && act != eg::W4a4Activation::rot) || !arm_ok || arm != eg::W4a4Arm::p1 ||
            !image_ok || !stream || !request(eg::kW4a4SmoothEnv).empty())
            throw std::invalid_argument("MiniMax STRIX_MOE_EXPERT_GEMM=w4a4 supports only rot g32, p1, stream, no smoothing");
    }
    // Under FAST the MSA flash member runs on the exact EXL3 MoE base and rotated W4A4 (its FAST gate fails on FAST_I4);
    // an explicit value still wins. Under TURBO the bundle stays on the IU4 base (TURBO nests FAST, fp::nest_admit): the
    // quality of the combination is the pending iu4_layers TURBO gate (mm_profile_table.hpp turbo_gates).
    const bool i4 = p.fast_i4;
    const char* tier_word = env(kProductProfileEnv);
    const bool turbo_tier = tier_word != nullptr && profile::is_name(tier_word) && profile::parse(tier_word) == profile::Name::turbo;
    // The bundle switch as the product profile selects it (fp::profile_switch): '--profile fast' expands the same
    // members, admission and canonical values as STRIX_MM_FAST_PREFILL=1; a set switch ("0" included) wins.
    p.bundle_column = profile_column_selects_bundle(env);
    p.bundle_from_profile = p.bundle_column && !fp::set(env(kFastBundle.env));
    if (p.bundle_from_profile && baseline(env))
        throw std::invalid_argument(std::string("--profile ") + env(kProductProfileEnv) + " selects the FAST bundle " + kFastBundle.profile + "; " +
                                    kBaselineEnv + "=1 (--baseline) is the exact baseline: drop one of the two");
    const fp::Getenv bundle_env = fp::profile_switch(kFastBundle, p.bundle_from_profile ? "1" : "", env);
    // An explicit STRIX_MM_PF_MSA_FLASH_LAYERS (environment, not a profile row) names the flash member's layers: on an I4
    // base it is an explicit request for that member as STRIX_MM_PF_MSA_FLASH is ("an explicit value still wins"), so
    // the bundle admits it there; the other members keep the EXL3-only admission. Exact / no bundle: no effect.
    const bool flash_layers_explicit = fp::set(env("STRIX_MM_PF_MSA_FLASH_LAYERS"));
    p.canonical = fp::expand(kFastBundle, bundle_env, fp::nest_admit(turbo_tier, [i4, flash_layers_explicit, &flash](const fp::Member& m) {
        return !i4 || (flash_layers_explicit && std::strcmp(m.env, flash.env) == 0);
    }));
    if (p.bundle_from_profile) p.canonical.erase(kFastBundle.env);  // requested by the word, not by the switch
    const auto it = p.canonical.find(flash.env);
    const std::string mode = it != p.canonical.end() ? it->second : "0";
    p.msa_flash = mode == "0" ? 0U : static_cast<unsigned>(mode[0] - '0');
    p.msa_flash_requested = p.msa_flash;
    p.msa_flash_asked = fp::set(raw) ? raw : it != p.canonical.end() ? "fast_prefill" : "default";
    const char* layers = setting("STRIX_MM_PF_MSA_FLASH_LAYERS", "msa_flash_layers");
    p.msa_flash_layers_requested = fp::set(layers) ? layers : kMsaFlashLayers;
    const auto mask = strix::core::parse_layer_set(p.msa_flash_layers_requested.c_str(), 0, kMsaLayers, "STRIX_MM_PF_MSA_FLASH_LAYERS");
    p.msa_flash_layers = fp::layer_ranges(kMsaLayers, [&](unsigned l) { return mask.test(l); });
    if (p.msa_flash != 0) {
        bool rework = true;
        // Only the rework item and the baseline switch decide it: forwarding every item through a recording lookup
        // (the engine passes envcfg::text) put the whole defaults set into the FAST arm's receipt, which the floor
        // gate then refused against an exact reference ("differs beyond its FAST layer set").
        const Lookup rework_env = [&](const char* k) -> const char* {
            return std::strcmp(k, "STRIX_MM_PF_MSA_REWORK") == 0 || std::strcmp(k, kBaselineEnv) == 0 ? env(k) : nullptr;
        };
        for (const auto& r : resolve(rework_env))
            if (std::strcmp(r.item->env, "STRIX_MM_PF_MSA_REWORK") == 0) rework = r.value != "0";
        const char* fused = env("STRIX_MM_ATTN_PREFILL");
        if (const char* reason = msa_flash_decline_reason(rework, fused == nullptr || std::strcmp(fused, "off") != 0, mask.count())) {
            p.declines.push_back({"msa_flash", mode, "0", profile::DeclineOrigin::conflict, {}, reason});
            p.msa_flash = 0;
            p.note = reason;
        }
    }
    if (p.msa_flash != 0)
        p.policies = p.msa_flash == 1 && msa_flash_policy(p.msa_flash_layers) != nullptr
                         ? std::string(msa_flash_policy(p.msa_flash_layers))
                         : std::string("msa-flash-bf16") + (p.msa_flash == 2 ? "-2term" : p.msa_flash == 3 ? "-rg4" : "") + "-l" + p.msa_flash_layers;
    const bool incompatible_bundle = i4 && !turbo_tier && fp::switch_on(bundle_env(kFastBundle.env));
    if (incompatible_bundle && !fp::set(raw) && !flash_layers_explicit) {
        p.note = std::string(flash.policy) + " not selected by " + (p.bundle_from_profile ? std::string("--profile ") + env(kProductProfileEnv) : std::string(kFastBundle.env)) +
                 (p.rotated_w4a4 ? " on STRIX_MOE_EXPERT_GEMM=w4a4" : " on STRIX_MMX_MODEL_FORMAT=fast_i4");
        p.declines.push_back({"msa_flash", flash.value, "0", profile::DeclineOrigin::conflict, {}, p.note});
    }
    // Index projections on the shared WMMA core (opt-in member, mm_profile_table.hpp kIdxWmmaPolicy).
    const char* iw = setting("STRIX_MM_PF_IDX_WMMA", "idx_wmma");
    if (fp::set(iw) && std::strcmp(iw, "0") != 0 && std::strcmp(iw, "1") != 0)
        throw std::invalid_argument("STRIX_MM_PF_IDX_WMMA must be 0 or 1");
    p.idx_wmma_asked = fp::set(iw) ? iw : "default";
    p.idx_wmma = fp::set(iw) && std::strcmp(iw, "1") == 0;
    const char* dsp = setting("STRIX_MM_DECODE_SP4", "decode_sp4");
    if (fp::set(dsp)) {
        (void)sp4attn::parse_request(dsp);  // throws on an unknown value
        p.decode_sp4 = dsp;
        p.decode_sp4_asked = dsp;
    }
    const char* il = setting("STRIX_MM_PF_IDX_WMMA_LAYERS", "idx_wmma_layers");
    const auto imask = strix::core::parse_layer_set(fp::set(il) ? il : kIdxWmmaLayers, 0, kMsaLayers, "STRIX_MM_PF_IDX_WMMA_LAYERS");
    p.idx_wmma_layers = fp::layer_ranges(kMsaLayers, [&](unsigned l) { return imask.test(l); });
    if (p.idx_wmma && imask.count() == 0) {
        p.idx_wmma = false;
        p.declines.push_back({"idx_wmma", "1", "0", profile::DeclineOrigin::conflict, {},
                              "STRIX_MM_PF_IDX_WMMA_LAYERS selects no layers"});
        p.note += std::string(p.note.empty() ? "" : "; ") + "STRIX_MM_PF_IDX_WMMA_LAYERS selects no layers";
    }
    // Resolve the same prefill layout as dispatch; decode's <=8-row policy is irrelevant here.
    const auto index = route::resolve_index_projection(env("STRIX_MM_INDEX_PROJ"), true);
    const bool packed = route::index_projection_route(index, 9) == route::IndexLayout::packed;
    const bool fp32 = route::fp32_profile(env("STRIX_MM_PREFILL_IDENTITY"));
    if (p.idx_wmma && (!packed || fp32)) {
        p.idx_wmma = false;
        const char* reason = !packed ? "index WMMA requires STRIX_MM_INDEX_PROJ=attn" :
                                       "index WMMA requires the default prefill identity";
        p.declines.push_back({"idx_wmma", "1", "0", profile::DeclineOrigin::conflict, {}, reason});
        p.note += std::string(p.note.empty() ? "" : "; ") + reason;
    }
    // Shared TP2 exchange format: an explicit f16 is its own named FAST policy (tp2-xchg-f16-v0), like an explicit
    // FAST member; the exact baseline (STRIX_MM_BASELINE=1) refuses it (fail closed) and no profile selects it.
    const char* const format_env = prefill_wire_request(env, direct_available);  // STRIX_MINIMAX_XPORT_FMT, else STRIX_TP2_EXCHANGE_FMT
    const auto requested_format = strix::xport::parse_exchange_format(format_env);
    const bool block_format = xport::exchange_block_bits(requested_format) != 0;
    const std::string policy_name = block_format
        ? std::string("tp2-xchg-") + xport::exchange_format_name(requested_format) + "-maxabs-v1"
        : requested_format == xport::ExchangeFormat::bf16 ? "tp2-xchg-bf16-rne-v1" : "tp2-xchg-f16-v0";
    const bool allow_packed = !baseline(env) &&
        (requested_format != strix::xport::ExchangeFormat::bf16 || profile_column_selects_bundle(env));
    const auto tier = block_format ? resolve_startup_profile(env, env, true, direct_available).profile : profile::Name::standard;
    const bool block_baseline = block_format && strix::envcfg::parse_flag(env("STRIX_BASELINE"), false, strix::EnvFlagMatch::exact);
    const auto xf = strix::xport::resolve_exchange_format(format_env, allow_packed,
        policy_name + ", not under STRIX_MM_BASELINE=1", kBlockPrefillFormats, tier, baseline(env) || block_baseline);
    if (block_format) {
        const char* interleave = env("STRIX_MM_PF_INTERLEAVE");
        if (interleave != nullptr && std::string_view(interleave) == "comm")
            throw std::invalid_argument("block-scaled TP2 exchange requires the PFX route instead of STRIX_MM_PF_INTERLEAVE=comm");
        const char* pfx = env("STRIX_MM_PFX");
        if (pfx != nullptr && std::string_view(pfx) != "on")
            throw std::invalid_argument("block-scaled TP2 exchange requires STRIX_MM_PFX=on");
    }
    p.exchange_fmt = xf.format;
    const char* const raw_shared = env(strix::xport::kExchangeFormatEnv);
    const char* const raw_own = env(kPrefillWire.env.data());
    const char* const raw_i8 = env(strix::xport::kInt8WireEnv);
    const bool pf_explicit = (raw_shared != nullptr && *raw_shared != '\0') || (raw_own != nullptr && *raw_own != '\0');
    const bool i8_explicit_on = raw_i8 != nullptr && std::string_view(raw_i8) == "1";
    const char* const host_format_env = direct_available && !pf_explicit && !i8_explicit_on ? prefill_wire_request(env, false) : nullptr;
    if (!pf_explicit && i8_explicit_on)
        p.exchange_fmt_reason = "explicit STRIX_TP2_WIRE_INT8=1 under " + std::string(profile::name(tier)) + " (bit-changing)";
    else if (!pf_explicit && xf.format != strix::xport::ExchangeFormat::f32)
        p.exchange_fmt_reason = std::string("profile ") + profile::name(resolve_startup_profile(env, env, true, direct_available).profile) +
                                " default (" + xport::exchange_format_name(xf.format) + "; STRIX_TP2_EXCHANGE_FMT=f32 restores FP32)";
    else if (direct_available && xf.format == strix::xport::ExchangeFormat::f32 && host_format_env != nullptr &&
             strix::xport::parse_exchange_format(host_format_env) != strix::xport::ExchangeFormat::f32) {
        const std::string reason = "direct DeviceExchange routes prefill without PFX";
        p.exchange_fmt_reason = "declined: " + reason + " (f32)";
        p.declines.push_back({"tp2_exchange_fmt", host_format_env, "f32", profile::DeclineOrigin::conflict, {}, reason});
    } else
        p.exchange_fmt_reason = xf.reason;
    if (raw_own != nullptr && *raw_own != '\0')
        p.exchange_fmt_reason += std::string("; ") + std::string(kPrefillWire.env);
    if (xf.format != strix::xport::ExchangeFormat::f32) {
        if (!p.policies.empty()) p.policies += '+';
        p.policies += policy_name;
    }
    if (p.idx_wmma) p.policies += (p.policies.empty() ? "" : "+") + idx_wmma_policy(p.idx_wmma_layers);
    // FAST router product (bundle member or its own switch): the layers it runs on; layers without a router (dense)
    // are ignored. Admitted like the flash member (EXL3 MoE base only); an explicit value wins.
    const char* router = env("STRIX_MM_PF_ROUTER_WMMA");
    if (fp::set(router) && std::strcmp(router, "0") != 0 && std::strcmp(router, "1") != 0)
        throw std::invalid_argument("STRIX_MM_PF_ROUTER_WMMA must be 0 or 1");
    const auto rit = p.canonical.find("STRIX_MM_PF_ROUTER_WMMA");
    const char* rlayers = setting("STRIX_MM_PF_ROUTER_WMMA_LAYERS", "router_wmma_layers");
    const auto rmask = strix::core::parse_layer_set(fp::set(rlayers) ? rlayers : kRouterWmmaLayers, 0, kMsaLayers,
                                                    "STRIX_MM_PF_ROUTER_WMMA_LAYERS");
    p.router_wmma_layers = fp::layer_ranges(kMsaLayers, [&](unsigned l) { return rmask.test(l); });
    p.router_wmma = rit != p.canonical.end() && rit->second == "1" && rmask.count() != 0;
    if (!p.router_wmma && rit != p.canonical.end() && rit->second == "1")
        p.declines.push_back({"router_wmma", "1", "0", profile::DeclineOrigin::conflict, {},
                              "STRIX_MM_PF_ROUTER_WMMA_LAYERS selects no layers"});
    else if (incompatible_bundle && !fp::set(router))
        p.declines.push_back({"router_wmma", "1", "0", profile::DeclineOrigin::conflict, {},
                              "the prefill bundle requires the native model format"});
    return p;
}

std::string idx_wmma_policy(const std::string& layers) { return std::string(kIdxWmmaPolicy) + "-l" + layers; }

strix::pair::PipelineChoice pair_pipeline_choice(std::uint64_t rows) {
    // Hypothetical reference only: memory is assumed, not measured. This choice cannot enable execution.
    // MMPIPE-PLAN section 1 (8K FAST stack): P(u) = 580 + 1.9946 u ms per chunk over both ranks (W 8.75 s at 4,096
    // rows, 9.33 s at 2,048), FP32 seam 22 ms per 4,096 rows at 4.58 GB/s, TP2 resident 9,810 ms at 8K.
    strix::pair::PipelineCost cost{580.0, 1.9946, 0.0, 0.0, 0.0, 0.0};
    cost.hop_ms_per_row = 22.0 / 4096.0;
    cost.tp_ms_per_row = 9810.0 / 8192.0;
    static constexpr std::array<std::uint32_t, 4> chunks{1024U, 2048U, 4096U, 8192U};
    static constexpr std::array<std::uint32_t, 6> virtual_stages{1U, 2U, 3U, 5U, 6U, 10U};
    const strix::pair::LayoutDecl reference_layout{strix::pair::Residency::tensor_split, 31.0e9, 41.6e9,
        "src/minimax/engine/engine.hip:89-91,1120-1131"};
    return strix::pair::choose_pipeline(rows, cost, chunks, [](std::uint32_t) { return true; }, virtual_stages,
        [](std::uint32_t v) { return 2U * v <= 60U; }, reference_layout);
}

const profile::Engine& profile_engine() {
    static const profile::Engine engine{"minimax-pair", "", profile_table, false, "minimax-turbo-v1", {}, {}, ladder};
    return engine;
}

namespace {
// STRIX_MM_PF_DENSE_TAIL_FIXED as profile_resolution reads it: unset / 0 / 1, and 1 only inside the invariant
// EXL3 order outside the FP32 prefill identity. A combination that would print and stamp v2 while another route
// runs throws (rank and serve resolve it at startup, before the pair connects).
void validate_dense_tail_request(const Lookup& env) {
    const char* v = env("STRIX_MM_PF_DENSE_TAIL_FIXED");
    if (v == nullptr || std::strcmp(v, "0") == 0) return;
    if (std::strcmp(v, "1") != 0)
        throw std::invalid_argument("STRIX_MM_PF_DENSE_TAIL_FIXED: 0 (library dense MLP tails, default) or 1 (fixed order)");
    if (linear_order(env) != "invariant")
        throw std::invalid_argument("STRIX_MM_PF_DENSE_TAIL_FIXED=1 needs STRIX_MMX_PF_ORDER=invariant (the adaptive order, "
                                    "also selected by the baseline, keeps the library dense tails)");
    if (route::fp32_profile(env("STRIX_MM_PREFILL_IDENTITY")))
        throw std::invalid_argument("STRIX_MM_PF_DENSE_TAIL_FIXED=1 conflicts with STRIX_MM_PREFILL_IDENTITY=fp32 (the FP32 "
                                    "prefill linears do not run the fixed-order dense tails)");
}
}  // namespace

profile::Resolution profile_resolution(const Lookup& env, std::optional<unsigned> rank, bool direct_available) {
    validate_dense_tail_request(env);  // the dense tail row is resolved and validated here, once, for every reader
    const auto p = prefill_policy(env, direct_available);
    const auto base = strix::fast_profile::lookup(p.canonical, env);
    const std::string effective_mode = std::to_string(p.msa_flash);
    const char* format = env("STRIX_MMX_MODEL_FORMAT");
    const char* iu4 = env("STRIX_MM_IU4_LAYERS");
    const std::string iu4_ranges = strix::fast_profile::layer_ranges(kMsaLayers, [&](unsigned l) { return p.iu4_layers.test(l); });
    const auto dwire = decode_wire(env, direct_available);
    const auto settings = [&](const char* key) -> const char* {
        if (std::strcmp(key, "STRIX_MOE_EXPERT_GEMM") == 0) return p.rotated_w4a4 ? "w4a4" : nullptr;
        if (std::strcmp(key, "STRIX_MMX_MODEL_FORMAT") == 0) {
            if (p.fast_i4) return "fast_i4";
            return strix::fast_profile::set(format) ? "exl3" : nullptr;
        }
        if (std::strcmp(key, "STRIX_MM_IU4_LAYERS") == 0)
            return strix::fast_profile::set(iu4) ? iu4_ranges.c_str() : nullptr;
        if (std::strcmp(key, "STRIX_MMX_FAST_I4_A8") == 0) return p.fast_i4 ? env(key) : nullptr;
        // The layer set is read only while the flash attention runs: an unused setting is not part of the identity.
        // Bundle members (msa_flash, router_wmma): where the product profile's column applies the bundle, a member
        // that does not run reads "0" (switch 0, member 0, fast_i4 admission, static guard), and a member the word
        // itself selected reads unset, so the row keeps the profile's status (receipt: word, not a user switch).
        if (std::strcmp(key, "STRIX_MM_PF_MSA_FLASH") == 0) {
            if (p.msa_flash == 0 && p.msa_flash_asked == "default" && !p.bundle_column) return nullptr;
            if (p.bundle_from_profile && p.msa_flash_asked == "fast_prefill" && p.msa_flash == 1) return nullptr;
            return effective_mode.c_str();
        }
        if (std::strcmp(key, "STRIX_MM_PF_MSA_FLASH_LAYERS") == 0)
            return p.msa_flash == 0 ? nullptr : p.msa_flash_layers.c_str();
        if (std::strcmp(key, "STRIX_MM_PF_IDX_WMMA") == 0)
            return !p.idx_wmma && p.idx_wmma_asked == "default" ? nullptr : p.idx_wmma ? "1" : "0";
        if (std::strcmp(key, "STRIX_MM_DECODE_SP4") == 0) return p.decode_sp4_asked == "default" ? nullptr : p.decode_sp4.c_str();
        if (std::strcmp(key, "STRIX_MM_PF_IDX_WMMA_LAYERS") == 0)
            return p.idx_wmma ? p.idx_wmma_layers.c_str() : nullptr;
        // The same for the FAST router product: unset or 0 is the builtin, its layer set counts only while it runs.
        if (std::strcmp(key, "STRIX_MM_PF_ROUTER_WMMA") == 0) {
            if (!p.router_wmma) return p.bundle_column ? "0" : nullptr;
            return p.bundle_from_profile && !strix::fast_profile::set(env(key)) ? nullptr : "1";
        }
        if (std::strcmp(key, "STRIX_MM_PF_ROUTER_WMMA_LAYERS") == 0) return p.router_wmma ? p.router_wmma_layers.c_str() : nullptr;
        // The decode wire as decode_wire() runs it: an explicit switch as given, the profile's cell while it runs
        // (unset keeps the word's status), else the FP32 builtin (a baseline under a FAST / TURBO word, or direct).
        if (std::strcmp(key, kDecodeWire.env.data()) == 0) {
            if (const char* raw = env(key); raw != nullptr && *raw != '\0') return raw;
            if (dwire.packed()) return nullptr;
            const char* const word = env(kProductProfileEnv);
            const bool column = word != nullptr && *word != 0 && profile::is_name(word) &&
                (profile::parse(word) == profile::Name::fast || profile::parse(word) == profile::Name::turbo);
            return column ? "0" : nullptr;
        }
        return base(key);
    };
    // Product profile: '--profile NAME' of rank and serve, exported by print_or_apply() (one value for both apps).
    auto resolution = resolve_startup_profile(env, settings, true, direct_available);
    if (dwire.format == xport::ExchangeFormat::i8b64) {
        const char* raw = env(kDecodeWire.env.data());
        if (raw == nullptr || *raw == '\0') {
            for (auto& e : resolution.entries)
                // Display/profile label only; STRIX_MM_DECODE_WIRE_BF16 itself only accepts 0 or 1.
                if (e.lever != nullptr && e.lever->env == kDecodeWire.env) e.value = "i8b64";
        }
    }
    resolution.decision_regime = profile::decline_regime("prefill", 0, 0, {}, rank);
    for (const auto& row : p.declines) resolution.add_decline(row);
    if (direct_available && !dwire.packed()) {
        if (const auto host_wire = decode_wire(env, false); host_wire.packed())
            resolution.add_decline({"decode_wire_bf16", host_wire.name(), "f32", profile::DeclineOrigin::conflict, {},
                                    "direct DeviceExchange routes decode without STRIX_MM_XFER=on"});
    }
    return resolution;
}

void decline_direct_profile_wires(bool direct_available, bool decode_xfer_active, bool prefill_pfx_active) {
    if (!direct_available) return;
    const Lookup env = process_env;
    const char* const raw_i8 = env(strix::xport::kInt8WireEnv);
    const bool i8_explicit_on = raw_i8 != nullptr && std::string_view(raw_i8) == "1";
    if (!decode_xfer_active) {
        const char* const raw_dw = env(kDecodeWire.env.data());
        const bool dw_set = raw_dw != nullptr && *raw_dw != '\0';
        if (!dw_set && !i8_explicit_on) {
            if (const auto prof = decode_wire(env, false); prof.packed()) {
                if (export_env(kDecodeWire.env.data(), "0", 1) == 0)
                    strix::envcfg::note_default_export(kDecodeWire.env.data(), "0");
                (void)profile::record_decline({"decode_wire_bf16", prof.name(), "f32", profile::DeclineOrigin::conflict, {},
                                               "direct DeviceExchange routes decode without STRIX_MM_XFER=on"},
                                              std::cerr);
            }
        }
    }
    if (!prefill_pfx_active) {
        const char* const raw_shared = env(strix::xport::kExchangeFormatEnv);
        const char* const raw_own = env(kPrefillWire.env.data());
        const bool pf_set = (raw_shared != nullptr && *raw_shared != '\0') || (raw_own != nullptr && *raw_own != '\0');
        if (!pf_set && !i8_explicit_on) {
            if (const char* const prof = prefill_wire_request(env, false);
                prof != nullptr && xport::parse_exchange_format(prof) != xport::ExchangeFormat::f32) {
                if (export_env(strix::xport::kExchangeFormatEnv, "f32", 1) == 0)
                    strix::envcfg::note_default_export(strix::xport::kExchangeFormatEnv, "f32");
                (void)profile::record_decline({"tp2_exchange_fmt", prof, "f32", profile::DeclineOrigin::conflict, {},
                                               "direct DeviceExchange routes prefill without PFX"},
                                              std::cerr);
            }
        }
    }
}

::strix::session::kv_precision::Resolution rank_kv_resolution(const ::strix::session::kv_precision::Request& request, const Lookup& env) {
    return ::strix::session::kv_precision::resolve(profile_resolution(env).profile, request, kKvCaps);
}

bool profile_column_selects_bundle(const Lookup& env) {
    const char* name = env(kProductProfileEnv);
    if (name == nullptr || *name == 0 || !profile::is_name(name)) return false;
    // The word's column alone (no environment): it selects the bundle when it applies every member's bundle value.
    profile::Inputs in;
    in.profile = profile::parse(name);
    in.env = [](const char*) -> const char* { return nullptr; };
    const auto r = profile::resolve(profile_engine(), in);
    for (const auto& m : kFastBundle.members) {
        bool applied = false;
        for (const auto& e : r.entries)
            if (e.lever->env == m.env) applied = profile::applied(e.status) && e.value == m.value;
        if (!applied) return false;
    }
    return true;
}

bool fast_profile_selects_bundle(const Lookup& env) {
    const bool column = profile_column_selects_bundle(env);  // reads the word first: the same reads with or without the switch
    return column && !strix::fast_profile::set(env(kFastBundle.env));
}

bool product_option(const std::string& a, const std::function<std::string()>& next, std::string* timing) {
    if (a == profile::turbo::kWeightsOption || a == profile::turbo::kBitsOption || a == profile::turbo::kPackOption) {
        (void)next();  // exported by print_or_apply()
        return true;
    }
    if (a == "--timing-profile") {
        if (timing == nullptr) throw std::invalid_argument("--timing-profile is a strix-minimax-rank option");
        *timing = next();
        return true;
    }
    const bool attached = a.starts_with("--profile=");
    if (a != "--profile" && !attached) return false;
    const std::string value = attached ? a.substr(10) : next();
    if (profile::is_name(value)) return true;  // the product profile, exported by print_or_apply()
    // Explicit compatibility: the old timing spelling NAME:PROMPT.u32:STEPS keeps working on rank, with one notice.
    if (attached || timing == nullptr || value.find(':') == std::string::npos)
        throw std::invalid_argument("--profile must be exact (default), fast, quality or turbo (got '" + value +
                                    "'); the per-phase timing session is --timing-profile NAME:PROMPT.u32:STEPS");
    std::fprintf(stderr, "strix-minimax-rank: '--profile %s' is the old spelling of '--timing-profile %s'; "
                         "--profile now names the product profile\n", value.c_str(), value.c_str());
    *timing = value;
    return true;
}

void check_peer(const profile::Resolution& mine, const std::function<void(const void*, void*, std::size_t)>& exchange) {
    profile::check_peer(mine, [&](std::span<const std::byte> out, std::span<std::byte> in) {
        exchange(out.data(), in.data(), out.size());
    });
}
void check_peer(const std::function<void(const void*, void*, std::size_t)>& exchange) {
    check_peer(profile_resolution(process_env), exchange);
}

bool dense_tail_fixed(const Lookup& env) {
    // One authority: the row of the shared profile resolution, validated inside it (the same answer the
    // fingerprint, the effective config and the rank agreement carry). A conflicting request throws there.
    const auto pr = profile_resolution(env);
    const auto* row = pr.find("pf_dense_tail_fixed");
    return row != nullptr && row->value == "1";
}
std::string invariant_order_id(const Lookup& env) {
    return dense_tail_fixed(env) ? kInvariantDenseTailOrderId : kInvariantOrderId;
}
std::string linear_order(const Lookup& env) {
    for (const auto& r : resolve(env))  // a table default counts exactly like an explicit value
        if (std::strcmp(r.item->env, "STRIX_MMX_PF_ORDER") == 0) return r.value;
    const char* v = env("STRIX_MMX_PF_ORDER");
    return v != nullptr && *v != '\0' ? std::string(v) : std::string("adaptive");
}

std::string prefill_identity(const Lookup& env) {
    (void)dense_tail_fixed(env);  // a conflicting dense tail request never yields a cache identity
    const auto p = prefill_policy(env);
    // MSA attention policies under prefill_msa (unchanged form), the index projection member under prefill_idxproj.
    std::string msa, idx;
    for (std::size_t a = 0; a < p.policies.size();) {
        const std::size_t b = std::min(p.policies.find('+', a), p.policies.size());
        const std::string one = p.policies.substr(a, b - a);
        if (one == "tp2-xchg-f16-v0" || one == "tp2-xchg-bf16-rne-v1") { a = b + 1; continue; }
        std::string& dst = one.rfind(kIdxWmmaPolicy, 0) == 0 ? idx : msa;
        dst += (dst.empty() ? "" : "+") + one;
        a = b + 1;
    }
    std::string out = msa.empty() ? std::string() : "prefill_msa=" + msa;
    if (!idx.empty()) out += std::string(out.empty() ? "" : ";") + "prefill_idxproj=" + idx;
    if (p.exchange_fmt != strix::xport::ExchangeFormat::f32)
        out += std::string(out.empty() ? "" : ";") + "tp2_exchange_fmt=" + strix::xport::exchange_format_name(p.exchange_fmt);
    if (p.router_wmma) out += std::string(out.empty() ? "" : ";") + "prefill_router=mm-pf-router-wmma-v1-l" + p.router_wmma_layers;
    if (p.rotated_w4a4) out += std::string(out.empty() ? "" : ";") + "moe_prefill_format=" + kRotatedW4a4Identity;
    if (p.fast_i4) {
        out += std::string(out.empty() ? "" : ";") + "moe_prefill_format=fast_i4";
        if (strix::fast_profile::set(env("STRIX_MM_IU4_LAYERS")))
            out += ":layers=" + strix::fast_profile::layer_ranges(kMsaLayers, [&](unsigned l) { return p.iu4_layers.test(l); });
    }
    // v2 adds the dense MLP tails (STRIX_MM_PF_DENSE_TAIL_FIXED=1), whose K chain differs from the library route.
    if (linear_order(env) == "invariant") out += std::string(out.empty() ? "" : ";") + "prefill_order=" + invariant_order_id(env);
    // TURBO: versioned name + effective levers + weight identity, even with every lever off (empty outside turbo).
    if (const auto pr = profile_resolution(env); pr.is_turbo())
        out += std::string(out.empty() ? "" : ";") + pr.cache_namespace();
    return out;
}

std::map<std::string, std::string> session_cache_identity_fields(const Lookup& env) {
    std::map<std::string, std::string> fields;
    if (auto policy = prefill_identity(env); !policy.empty()) fields["prefill-policies"] = std::move(policy);
    // The profile word is not part of the hashed environment, so the decode wire it selects must be named here.
    if (const auto wire = decode_wire(env); wire.packed()) fields["decode-wire"] = wire.identity;
    return fields;
}

profile::ExecutionReceipt host_receipt(const Lookup& env) {
    profile::ExecutionReceipt receipt;
    receipt.engine = "minimax-m3.1";
    receipt.implementation = "minimax-pair";
    receipt.build = STRIX_MM_GU4_SCALAR ? "gu4_scalar=on" : "gu4_scalar=off";
    // Declared in include/strix/minimax/engine.hpp: FP32 partials, then a
    // fixed rank-order sum. This is distinct from any other engine's contract
    // and does not identify the assets or a complete reduction/kernel plan.
    receipt.identity.arithmetic_contract = "MiniMax M3.1 FP32 partials with fixed rank-order sum";
    const char* prefill = env("STRIX_MM_PREFILL_IDENTITY");
    receipt.identity.prefill_lineage = route::fp32_profile(prefill) ? "fp32" : "production";
    // Kernel, device, topology, asset hashes, state format and the complete
    // reduction plan are unknown at this host-only policy boundary.
    return receipt;
}

const lever::Decl& split_frame_row() {
    static constexpr lever::Decl row = xport::split_frame_decl("mm_split_frame", 4, "LNKS2 prediction, ABAB pending");
    return row;
}

xport::SplitFramePolicy split_frame_policy() {
    static const xport::SplitFramePolicy policy = xport::split_frame_policy(split_frame_row());  // once: CLI, serve and engine agree
    return policy;
}

namespace {
profile::Name product_tier(const Lookup& env) {
    const char* const word = env(kProductProfileEnv);
    return word != nullptr && *word != '\0' && profile::is_name(word) ? profile::parse(word) : profile::Name::standard;
}
// This engine binds none of the shared family multipliers: its rot-lut matrices come from the hybrid overlay.
constexpr strix::family_unbound::Route kUnboundLevers{"minimax", "pair rank engine", false, false, false, false,
                                                      strix::weight::hybrid_rot_lut::kPackEnv};
strix::family_unbound::Resolution unbound_levers(const Lookup& env) {
    return strix::family_unbound::resolve(kUnboundLevers, env, product_tier(env), baseline(env));
}
}  // namespace

strix::weight::hybrid_rot_lut::Resolution hybrid_rot_lut(const Lookup& env) {
    return strix::weight::hybrid_rot_lut::resolve(strix::minimax::hybrid_rot_lut::kFamily, env, product_tier(env), baseline(env));
}

std::string unbound_levers_text(const Lookup& env) { return strix::family_unbound::describe(unbound_levers(env)); }

void apply() {
    std::lock_guard<std::mutex> g(g_mutex);
    if (g_applied) return;
    const Lookup env = process_env;
    (void)route::moe_grid_mode(env("STRIX_MMX_MOE_TIGHT_GRID"));
    for (const Resolved& r : resolve(env)) {
        if (r.source == Source::env) continue;
        if (export_env(r.item->env, r.value.c_str(), 0) == 0) strix::envcfg::note_default_export(r.item->env, r.value.c_str());
        g_exported.insert(r.item->env);
    }
    {   // The engine reads the overlay switches at load; the tier it gates them with is the one resolved here.
        const auto hybrid = hybrid_rot_lut(env);
        if (!hybrid.tier_export.empty())
            (void)export_env(strix::weight::hybrid_rot_lut::kTierEnv, hybrid.tier_export.c_str(), 0);
        if (hybrid.decline) (void)profile::record_decline(*hybrid.decline, std::cerr);
    }
    // The shared multipliers this engine does not bind: refused by name or recorded, never ignored.
    strix::family_unbound::record(unbound_levers(env), std::cerr);
    // Applied only once nothing above refused: a caller that catches a refusal and calls again is refused again.
    g_applied = true;
    if (baseline(env))
        std::printf("minimax defaults: %s=1, the %zu optimization items are off (an explicit item value wins)\n", kBaselineEnv,
                    std::size(kItems));
}

bool from_defaults(const char* env) {
    std::lock_guard<std::mutex> g(g_mutex);
    return g_exported.count(env) != 0;
}

void decline_default(const char* env, const char* value, const std::string& reason) {
    std::lock_guard<std::mutex> g(g_mutex);
    if (g_exported.count(env) == 0) throw std::logic_error(std::string("decline_default: ") + env + " was not exported by the defaults");
    (void)export_env(env, value, 1);
    for (const auto& item : kItems) {
        if (std::strcmp(item.env, env) != 0) continue;
        profile::record_decline({item.name, item.on, value, profile::DeclineOrigin::load, {}, reason}, std::cerr);
        return;
    }
    throw std::logic_error(std::string("decline_default: unknown item ") + env);
}

Cli parse_cli(const std::string& app, const std::vector<std::string>& args) {
    if (app != "rank" && app != "serve") throw std::invalid_argument("parse_cli: app must be rank or serve");
    Cli c;
    c.app = app;
    if (!args.empty()) c.model_dir = args.front();
    // Serve and rank default to the host route (Cli::transport). Every MiniMax pair receipt ran on it: on USB4 layout 1
    // a usb4gpu request fell back to it, and on layout 2bq (gpu_direct streams present) the negotiated direct route
    // measured 8K served TTFT 17.3 s vs 12.0 s on the host route with identical output (receipt M3D). GPU-direct stays
    // an explicit --transport usb4gpu.
    std::size_t i = 0;
    if (app == "rank") {  // MODEL_DIR RANK TRANSPORT OUT_DIR [options]
        if (args.size() > 1 && (args[1] == "0" || args[1] == "1")) c.rank = args[1] == "0" ? 0U : 1U;
        if (args.size() > 2 && args[2].rfind("--", 0) != 0) c.transport = args[2];
        i = 4;
    } else {
        i = 1;  // MODEL_DIR [options]
    }
    bool no_mtp = false;
    for (; i < args.size(); ++i) {
        const std::string& a = args[i];
        const bool has = i + 1 < args.size();
        if (a == "--dspark-prior") {
            if (!has) throw std::invalid_argument("--dspark-prior requires a version");
            c.dspark_prior = dspark::prior_name(dspark::parse_prior(args[++i].c_str()));
        } else if (strix::session::speculation_opt_out_argument(a) && app == "serve") {
            no_mtp = true;
        } else if (a == "--dspark-mode" && app == "serve") {
            if (!has) throw std::invalid_argument("--dspark-mode requires off | auto | on");
            c.dspark_mode = dspark::mode_name(dspark::parse_mode(args[++i]));
        } else if (a == "--dspark" && has && app == "serve") c.dspark_dir = args[++i];
        else if (a == "--dspark-exl3" && has && app == "serve") c.dspark_exl3 = !args[++i].empty();
        else if (a == "--slots" && has) c.slots = static_cast<std::uint32_t>(std::stoul(args[++i]));
        else if (a == "--capacity" && has) c.capacity = std::stoull(args[++i]);
        else if (a == "--max-rows" && has) c.max_rows = static_cast<std::uint32_t>(std::stoul(args[++i]));
        else if (a == "--transport" && has && app == "serve") c.transport = args[++i];
        else if (a == "--rank" && has && app == "serve" && (args[i + 1] == "0" || args[i + 1] == "1"))
            c.rank = args[++i] == "0" ? 0U : 1U;
    }
    if (no_mtp) c.dspark_mode = "off";
    return c;
}

std::uint16_t transport_capabilities(const std::string& transport, const Lookup& env) {
    const char* setting = env("STRIX_MM_USB4_CAPS");
    const auto negotiated = [&] {
        const auto kind = dist::parse_transport(transport, dist::pair_transport).kind;
        return kind == dist::TransportKind::usb4_auto || kind == dist::TransportKind::usb4_gpu;
    };
    // Unset on a negotiated USB4 transport: every capability, the pairing the other pair engines open (transport
    // organization only: stream table, joint calibration, staged readiness, deferred CRC, host chunks, CRC overlap, GPU
    // queue lean; no arithmetic). An explicit list selects exactly its names; `none`, an empty value or baseline mode
    // keep the capability-free pairing. Both ranks resolve the same mask or the pairing is refused.
    if (setting == nullptr)
        return !baseline(env) && !strix::envcfg::parse_flag(env("STRIX_BASELINE"), false, strix::EnvFlagMatch::exact) &&
                       !transport.empty() && negotiated()
                   ? dist::all_transport_capabilities : std::uint16_t{0};
    if (std::string_view(setting) == "none" || std::string_view(setting) == "0") return 0;
    const auto bits = dist::parse_transport_capabilities(setting);
    if (bits != 0 && !negotiated())
        throw std::invalid_argument("STRIX_MM_USB4_CAPS requires negotiated usb4-auto or usb4gpu transport");
    return bits;
}

namespace {
bool pfx_baseline(const Lookup& env) {
    return baseline(env) || envcfg::parse_flag(env("STRIX_BASELINE"), false, EnvFlagMatch::exact);
}
} // namespace

bool rank_pfx_default(std::string_view transport, const Lookup& inspection) {
    const Lookup env = inspection ? inspection : process_env;
    return transport.starts_with("usb4") && !pfx_baseline(env);
}

bool serve_pfx_default(const Cli& cli, const Lookup& inspection) {
    const Lookup env = inspection ? inspection : process_env;
    if (pfx_baseline(env)) return false;
    // The single-slot USB4 HTTP schedule interleaves FP32 partials through the communicator.
    // Explicit packed wires still need the module. Keep the multi-slot USB4 default.
    const bool usb = std::string_view(cli.transport).starts_with("usb4");
    const bool packed = xport::parse_exchange_format(prefill_wire_request(env)) != xport::ExchangeFormat::f32;
    const bool fallback = usb && (cli.slots > 1 || packed);
    return inspection ? envcfg::parse_flag(env("STRIX_MM_SERVE_PFX"), fallback, EnvFlagMatch::exact)
                      : envcfg::flag("STRIX_MM_SERVE_PFX", fallback, EnvFlagMatch::exact);
}

namespace {
struct ServePolicy {
    serve::Sched sched;
    double service;
    double gap;
    bool short_first;
    bool nest;
};

// Pure host preflight, including defaults/baseline before apply() exports them.
ServePolicy serve_policy(const Lookup& env) {
    const auto resolved = resolve(env);
    const auto value = [&](const char* name) -> const char* {
        for (const auto& r : resolved)
            if (std::strcmp(r.item->env, name) == 0) return r.value.c_str();
        return env(name);
    };
    const auto flag = [&](const char* name) {
        const std::string v = value(name);
        if (v != "0" && v != "1") throw std::invalid_argument(std::string(name) + ": 0 | 1");
        return v == "1";
    };
    return {serve::sched_mode(value("STRIX_MM_SERVE_SCHED")),
            serve::service_ms(value("STRIX_MM_SERVE_SERVICE_MS")),
            serve::gap_ms(value("STRIX_MM_SERVE_GAP_MS")),
            flag("STRIX_MM_SERVE_SHORT_FIRST"), flag("STRIX_MM_SERVE_NEST")};
}
} // namespace
// Pure policy only: inspection must not query memory, storage or home paths.
SessionConfig session_policy(const Cli& cli, const Lookup& env, bool explicit_cli) {
    SessionConfig c;
    const auto value = [&](const char* key) { const char* v = env(key); return std::string(v ? v : ""); };
    const auto mode = value("STRIX_SESSION_CACHE");
    c.route = cli.app + "/" + cli.transport + "/fixed-width-one-session-v1";
    // Add routes only after native execution, fidelity and complete-workload qualification.
    // serve/usb4-auto: tools/minimax/session_cache_gate.sh on both ranks (A == L == B, OFF == baseline, unnamed
    // explicit and automatic ON == OFF with DSpark off/on and both scheduler arms).
    static constexpr std::array<const char*, 1> gpu_qualified_session_routes{"serve/usb4-auto/fixed-width-one-session-v1"};
    const bool qualified = std::find(gpu_qualified_session_routes.begin(),
                                    gpu_qualified_session_routes.end(), c.route) != gpu_qualified_session_routes.end();
    if (env("STRIX_SESSION_MAX_PARKED")) c.max_parked = std::stoull(value("STRIX_SESSION_MAX_PARKED"));
    if (!explicit_cli && (baseline(env) || (env("STRIX_BASELINE") && value("STRIX_BASELINE") != "0" && value("STRIX_BASELINE") != "off"))) c.reason = "baseline";
    else if (!explicit_cli && (mode == "0" || mode == "off")) c.reason = "switch";
    else if (cli.slots < 2) c.reason = "at least two slots required";
    else if (c.max_parked == 0) c.reason = "max parked is zero";
    // Live direct serving is unqualified even with an explicit cache opt-in.
    // Runtime callers supply the negotiated transport, not the request spelling.
    else if (cli.app == "serve" && cli.transport == kRouteGpu)
        c.reason = "route not yet GPU-qualified: " + c.route;
    else if (!explicit_cli && !qualified && mode != "1" && mode != "on")
        c.reason = "route not yet GPU-qualified: " + c.route;
    c.enabled = c.reason.empty();
    return c;
}
std::map<std::string, std::string> cohort_cache_fields(const Cli& cli, const Lookup& env, std::string pack_digest,
                                                       std::uint64_t route, std::uint64_t alignment, std::uint32_t step_rows) {
    const auto resolution = profile_resolution(env, cli.rank);
    auto fields = session_cache_identity_fields(env);
    fields["producer"] = "minimax-cohort-kv-v2";
    fields["pack"] = std::move(pack_digest);
    fields["world"] = "2";
    fields["template"] = "minimax-chat";
    fields["capacity"] = std::to_string(cli.capacity);
    fields["max_rows"] = std::to_string(cli.max_rows);
    fields["slots"] = std::to_string(cli.slots);
    fields["step_rows"] = std::to_string(step_rows);
    fields["alignment"] = std::to_string(alignment);
    fields["profile"] = profile::name(resolution.profile);
    fields["profile-fingerprint"] = std::to_string(resolution.fingerprint());
    fields["numeric-route"] = std::to_string(route);
    fields["linear-order"] = linear_order(env);
    return fields;
}

namespace {
host_memory::Reading session_memory(std::uint64_t available) {
    if (available != UINT64_MAX) return {0U, 0U, available, true};
#ifdef _WIN32
    MEMORYSTATUSEX m{}; m.dwLength = sizeof(m);
    if (!GlobalMemoryStatusEx(&m)) return {};
    return {m.ullTotalPhys, 0U, m.ullAvailPhys, true};
#else
    return host_memory::read_meminfo();
#endif
}
} // namespace

std::uint64_t cohort_state_budget(const Lookup& env, std::uint64_t cli_budget, std::uint64_t available) {
    std::uint64_t limit = cli_budget ? cli_budget : 4ULL << 30U;
    if (const char* text = env("STRIX_SESSION_RAM_BYTES")) {
        std::uint64_t bytes = 0;
        const auto* end = text + std::strlen(text);
        const auto parsed = std::from_chars(text, end, bytes);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw std::invalid_argument("STRIX_SESSION_RAM_BYTES must be an unsigned byte count");
        limit = cli_budget ? std::min(cli_budget, bytes) : bytes;
    }
    const auto memory = session_memory(available);
    // Keep headroom for an incoming image alongside the retained shares.
    return std::min({limit, memory.available / 4U, host_memory::usable_above_floor(memory) / 2U});
}

SessionConfig session_config(const Cli& cli, const Lookup& env, std::uint64_t available,
                             bool explicit_cli, const std::string& explicit_directory) {
    auto c = session_policy(cli, env, explicit_cli);
    auto value = [&](const char* key, const char* fallback) { const char* v = env(key); return std::string(v ? v : fallback); };
    const auto memory = session_memory(available);
    available = memory.available;
    // MemAvailable is read after the model load, so it is what remains for the host; a quarter admits the six-peak
    // capture guard at the default 8256-token context on the two-node serve route (~31 GB available -> ~7.7 GB).
    // The pool never takes the shared host floor (unchanged while MemAvailable >= 4/3 of the floor).
    const auto host_floor = ::strix::host_memory::floor_bytes(memory.total);
    c.ram_bytes = std::min<std::uint64_t>({8ULL << 30, available / 4, available > host_floor ? available - host_floor : 0});
    if (env("STRIX_SESSION_RAM_BYTES")) c.ram_bytes = std::stoull(value("STRIX_SESSION_RAM_BYTES", "0"));
    auto xdg = value("XDG_CACHE_HOME", "");
    auto home = value("HOME", "");
    if (home.empty()) home = value("USERPROFILE", "");
    const auto default_dir = (xdg.empty() ? home + "/.cache" : xdg) + "/strix-engine/sessions";
    c.directory = value("STRIX_SESSION_DIR", default_dir.c_str());
    if (explicit_cli && !explicit_directory.empty()) c.directory = explicit_directory;
    if (c.reason.empty()) {
        const auto limit = (std::numeric_limits<std::uint64_t>::max() - (64ULL << 20)) / 76804;
        const auto payload = cli.capacity > limit ? std::numeric_limits<std::uint64_t>::max() : cli.capacity * 76804 + (64ULL << 20);
        if (payload > c.ram_bytes / 6 || available < (256ULL << 20) || payload > (available - (256ULL << 20)) / 6)
            c.reason = "budget/MemAvailable below one session capture peak";
    }
    c.enabled = c.reason.empty();
    // Automatic serving parks in host RAM only; the shared disk tier is opt-in (no per-server ownership of a directory).
    const auto disk = value("STRIX_SESSION_DISK", "0");
    c.disk = c.enabled && (explicit_cli || disk == "1" || disk == "on");
    if (c.disk && explicit_directory.empty() && xdg.empty() && home.empty() && !env("STRIX_SESSION_DIR")) { c.disk = false; c.disk_reason = "home directory unavailable"; }
    if (c.disk) {
        std::error_code ec;
        auto ancestor = std::filesystem::absolute(c.directory, ec);
        while (!ancestor.empty() && !std::filesystem::exists(ancestor, ec)) ancestor = ancestor.parent_path();
        const auto space = std::filesystem::space(ancestor, ec);
        c.disk_bytes = ec ? 0 : std::min<std::uint64_t>(64ULL << 30, space.available / 4);
        if (env("STRIX_SESSION_DISK_BYTES")) c.disk_bytes = std::stoull(value("STRIX_SESSION_DISK_BYTES", "0"));
        const auto payload = cli.capacity <= (1ULL << 40) ? cli.capacity * 76804 + (64ULL << 20) : UINT64_MAX;
        if (ec || payload > c.disk_bytes / 2 || payload > space.available / 2) { c.disk = false; c.disk_reason = "disk space below two checkpoints"; }
        if (c.disk) {
            const auto probe = std::filesystem::path(c.directory) / (".probe-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            std::filesystem::create_directories(c.directory, ec);
            bool writable = !ec;
            if (writable) { std::ofstream file(probe); file << "probe"; file.flush(); writable = bool(file); }
            std::filesystem::remove(probe, ec);
            if (!writable || ec) { c.disk = false; c.disk_reason = "directory not creatable/writable"; }
        }
    }
    return c;
}

namespace {
constexpr const char* kPeerGone =
    "a request must fail within a minute when the peer is gone; the CLI waits out an uneven two-rank load";
constexpr HostDefault kHostDefaults[] = {
    // The CRC organisation and the 1 MiB host chunks are items of the table above (apply() exports them for both
    // entry points), so they are not repeated here.
    // The ranks load at different speeds (44 s vs 166 s under page-cache pressure): the first collective after the
    // load must not hit the dist layer's 120 s default.
    {"STRIX_DIST_USB4_TIMEOUT_MS", "600000", "60000", kPeerGone, false},
    {"STRIX_DIST_WAIT_TIMEOUT_MS", "600000", "60000", kPeerGone, false},
    // Prefill MoE table ring: exact, 1K -0.5 %, 8K not slower; qualified with one engine owner only.
    {"STRIX_MM_PF_TABLE_RING", "1", nullptr,
     "qualified with a single engine owner; not qualified with several sessions sharing the engine", true},
};
}  // namespace

std::span<const HostDefault> host_defaults() { return kHostDefaults; }

const char* host_default_value(const HostDefault& row, const std::string& app, const Lookup& env) {
    if (const char* set = env(row.name)) return set;
    if (row.optimization) {
        const char* base = env(kBaselineEnv);
        if (base != nullptr && std::string(base) == "1") return nullptr;
    }
    return app == "serve" ? row.serve : row.rank;
}

void apply_host_defaults(const std::string& app) {
    const Lookup lookup = [](const char* key) { return process_env(key); };
    for (const auto& row : kHostDefaults)
        if (const char* value = host_default_value(row, app, lookup)) (void)export_env(row.name, value, 0);
}

std::string effective_config(const Cli& cli, const Lookup& env) {
    (void)route::moe_grid_mode(env("STRIX_MMX_MOE_TIGHT_GRID"));
    std::ostringstream o;
    o << "app=" << cli.app << "\n"
      << "decode_exchange=" << decode_exchange_name(decode_exchange(env)) << "\n"
      << "transport=" << cli.transport << "\n"
      << "transport_capabilities=" << transport_capabilities(cli.transport, env) << "\n"
      << "slots=" << cli.slots << "\n"
      << "capacity=" << cli.capacity << "\n"
      << "max_rows=" << cli.max_rows << "\n";
    for (const char* r : kRoute) {
        const char* v = env(r);
        o << r << "=" << (v != nullptr ? v : "default") << "\n";
    }
    const char* order_asked = env("STRIX_MMX_PF_ORDER");
    // requested = how the order was asked (unset = "default"); effective resolves the pf_order table item like apply().
    const auto& order = strix::moe_core::resolve_grouped_order(linear_order(env).c_str());
    o << "STRIX_MMX_PF_ORDER.requested=" << (order_asked ? order_asked : "default") << "\n"
      << "STRIX_MMX_PF_ORDER.effective=" << (order.invariant() ? "invariant" : "adaptive") << "\n"
      // The adaptive lever picks S from expert occupancy / chunk rows: not batch-invariant (explicit opt-in only).
      << "STRIX_MMX_PF_ORDER.batch_invariant=" << (order.invariant() ? "yes" : "no") << "\n"
      << "STRIX_MMX_PF_ORDER.scope=exl3-prefill-k-order:q/k/v/o,routed/shared"
      << (dense_tail_fixed(env) ? "/dense-gate/up/down" : "") << "\n";
    o << "build.gu4_scalar=" << (STRIX_MM_GU4_SCALAR ? "on" : "off") << "\n";
    for (const Resolved& r : resolve(env)) o << r.item->env << "=" << r.value << "\n";
    if (const auto hybrid = hybrid_rot_lut(env); hybrid.request.on() || hybrid.decline)  // unset: the text is unchanged
        o << strix::weight::hybrid_rot_lut::describe(strix::minimax::hybrid_rot_lut::kFamily, hybrid) << "\n";
    o << unbound_levers_text(env);  // unset: nothing
    {   // FAST prefill profile rows (default OFF): the same resolution the engine, the cache identity and the ranks use.
        const auto pf = prefill_policy(env);
        const auto pr = profile_resolution(env, cli.rank);
        if (!pr.declines().empty()) o << "declined_levers=" << pr.declined_levers_json() << "\n";
        for (const auto& e : pr.entries) o << e.lever->env << "=" << e.value << "\n";
        if (pr.profile != profile::Name::standard) {  // default prints nothing new (legacy text unchanged)
            o << "profile.name=" << profile::name(pr.profile) << "\n" << "profile.version=" << pr.versioned() << "\n"
              << "profile.qualification=" << pr.qualification() << "\n";
            if (pr.is_turbo())
                o << "profile.weights_requested=" << pr.weights.requested_text() << "\n"
                  << "profile.weights=" << pr.weights.identity() << "\n"
                  << "profile.weights_origin=" << pr.weights.origin << "\n"
                  << "profile.weights_reason=" << (pr.weights.reason.empty() ? "-" : pr.weights.reason) << "\n"
                  << "profile.cache_namespace=" << pr.cache_namespace() << "\n";
        }
        const auto dwire = decode_wire(env);
        const bool decode_packed = dwire.packed();
        const bool decode_i8 = dwire.format == xport::ExchangeFormat::i8b64;
        o << "decode.wire_format=" << dwire.name() << "\n"
          << "decode.wire_identity=" << (decode_packed ? dwire.identity : std::string("f32")) << "\n"
          << "decode.wire_reason=" << dwire.reason << "\n"
          << "decode.wire_qualification="
          << (!decode_packed ? "incumbent" : decode_i8 ? "turbo-default-int8" : "gate-v2-fast-pass") << "\n";
        const auto id = prefill_identity(env);
        const bool bundle_requested = pf.bundle_from_profile || strix::fast_profile::switch_on(env(kFastBundle.env));
        const auto pipeline_reference = pair_pipeline_choice(8192U);
        o << "prefill.fast_profile=" << (bundle_requested && (pf.msa_flash != 0 || pf.router_wmma) ? kFastBundle.profile : "off") << "\n"
          << "prefill.fast_profile_requested=" << (bundle_requested ? kFastBundle.profile : "off") << "\n"
          << "prefill.msa_flash_requested=" << pf.msa_flash_requested << "\n"
          << "prefill.msa_flash_source=" << pf.msa_flash_asked << "\n"
          << "prefill.msa_flash_layers_requested=" << pf.msa_flash_layers_requested << "\n"
          << "prefill.idx_wmma=" << (pf.idx_wmma ? "1" : "0") << "\n"
          << "prefill.idx_wmma_source=" << pf.idx_wmma_asked << "\n"
          << "prefill.idx_wmma_layers=" << (pf.idx_wmma ? pf.idx_wmma_layers : std::string("none")) << "\n"
          << "decode.sp4=" << pf.decode_sp4 << " source=" << pf.decode_sp4_asked << "\n"
          << "prefill.fast_policies=" << (pf.policies.empty() ? "none" : pf.policies) << "\n"
          << "prefill.fast_note=" << (pf.note.empty() ? "none" : pf.note) << "\n"
          << "prefill.tp2_exchange_fmt=" << strix::xport::exchange_format_name(pf.exchange_fmt) << " (" << pf.exchange_fmt_reason << ")\n"
          << "prefill.pair_pipeline=off mode=tensor residency=tensor_split free_memory=pending "
             "reason=layout: tensor-split weights; pipeline execution unimplemented\n"
          << "prefill.pair_pipeline_reference=estimate profile=FAST rows=8192 assumed_free_gb=31.0 assumed_extra_gb=41.6 "
          << strix::pair::effective_line(pipeline_reference) << "\n"
          << "prefill.identity=" << (id.empty() ? "default" : id) << "\n"
          << "profile_fingerprint=" << profile::hex_identity(pr.fingerprint()) << "\n";
    }
    o << "STRIX_MM_PF_ASYNC_MIN_ROWS=" << pf_async_min_rows(env("STRIX_MM_PF_ASYNC_MIN_ROWS")) << "\n";
    o << "STRIX_MM_PF_DENSE_TAIL_FIXED=" << (dense_tail_fixed(env) ? 1 : 0) << "\n";
    const char* const prior_value = cli.dspark_prior.empty() ? env("STRIX_MM_DSPARK_PRIOR") : cli.dspark_prior.c_str();
    const auto prior = dspark::serve_prior(prior_value, serve::serve_baseline(env));
    o << "dspark.prior=" << dspark::prior_name(prior) << "\n";
    if (cli.app == "serve") {
        const auto policy = serve_policy(env);
        std::string mode = strix::session::speculation_environment_off(env(strix::session::speculation_environment))
            ? "off" : cli.dspark_mode;
        if (mode.empty()) for (const auto& r : resolve(env))
            if (std::strcmp(r.item->env, "STRIX_MM_SERVE_DSPARK") == 0) mode = r.value;
        const auto requested = dspark::parse_mode(mode);
        namespace sv = ::strix::serve;
        const auto draft = serve::pair_draft_policy(env, cli.slots, requested, prior,
            !serve::serve_draft_dir(cli.model_dir, cli.dspark_dir, cli.dspark_exl3, requested).empty());
        const auto lane_spec = draft.lanes.mode;
        const bool plain_lane_spec = lane_spec == sv::PairLaneSpec::plain;
        const bool legacy_lane_spec = lane_spec == sv::PairLaneSpec::legacy;
        o << "serve.dspark_mode=" << dspark::mode_name(requested) << "\n"
          << "serve.dspark_effective=" << (plain_lane_spec ? "plain" : requested == dspark::Mode::on ? "on_if_assets" : requested == dspark::Mode::automatic && prior != dspark::Prior::unqualified_v1 ? "per_request_if_assets" : "plain") << "\n"
          << "serve.dspark_reason=" << (plain_lane_spec ? "pair_plain" : requested == dspark::Mode::automatic ? (prior == dspark::Prior::unqualified_v1 ? "plain:prior_unqualified" : "auto:per_request") :
                                        requested == dspark::Mode::off ? "plain:off" : "legacy") << "\n"
          << "serve.dspark_inflight=" << (plain_lane_spec ? 0U : draft.inflight) << "\n"
          << "serve.dspark_prior=" << dspark::prior_name(prior) << "\n"
          << "serve.dspark_long=" << serve::serve_long_prompt_contexts(env("STRIX_MM_SERVE_DSPARK_LONG"), serve::serve_baseline(env), cli.slots) << "\n"
          << "serve.pfx_default=" << serve_pfx_default(cli, env) << "\n"
          << "serve.append_sync=" << serve::serve_append_sync(env("STRIX_MM_SERVE_APPEND_SYNC"), serve::serve_baseline(env)) << "\n";
        if (!legacy_lane_spec) o << "serve.lane_spec=" << sv::pair_lane_spec_name(lane_spec) << "\n";
        if (draft.lanes.regime) o << "serve.lane_spec_policy=regime\n";
        if (lane_spec == sv::PairLaneSpec::speculate)
            o << "serve.dspark_grouped=" << serve::serve_grouped_draft(env("STRIX_MM_SERVE_DSPARK_GROUPED"), serve::serve_baseline(env)) << "\n";
        if (draft.lanes.refusal) o << "serve.lane_spec_reason=" << draft.lanes.refusal << "\n";
        if (draft.cap != 0U)
            o << "serve.drafter_inflight_cap=" << draft.cap << "\n"
              << "serve.drafter_inflight_cap_reason=" << (draft.cap_refusal ? draft.cap_refusal : "applied") << "\n";
        o << std::setprecision(std::numeric_limits<double>::max_digits10)
          << "serve.sched=" << (policy.sched == serve::Sched::off ? "off" : "interleave") << "\n"
          << "serve.service_ms=" << policy.service << "\n"
          << "serve.gap_ms=" << policy.gap << "\n"
          << "serve.short_first=" << (policy.short_first ? 1 : 0) << "\n"
          << "serve.nest=" << (policy.nest ? 1 : 0) << "\n";
    }
    const auto session = session_policy(cli, env, false);
    const char* requested = env("STRIX_SESSION_CACHE");
    o << "session_requested=" << (requested ? requested : "auto") << "\n"
      << "session_cache=" << (session.enabled ? "pending" : "off") << "\n"
      << "session_reason=" << (session.enabled ? "runtime admission required" : session.reason) << "\n";
    for (const auto& row : kHostDefaults) {
        const char* value = host_default_value(row, cli.app, env);
        o << "host." << row.name << "=" << (value ? value : "unset") << "\n";
        if (cli.app == "serve" && row.serving_reason != nullptr && env(row.name) == nullptr)
            o << "host." << row.name << ".serving_reason=" << row.serving_reason << "\n";
    }
    o << strix::weight::family_plan_notice(cli.weight_plans);
    return o.str();
}

bool apply_implicit_profile(const std::string& app, int argc, char** argv) {
    if (const char* word = process_env(kProductProfileEnv); word != nullptr && *word != '\0') return false;
    if (baseline(process_env) ||
        strix::envcfg::parse_flag(process_env("STRIX_BASELINE"), false, strix::EnvFlagMatch::exact) ||
        route::fp32_profile(process_env("STRIX_MM_PREFILL_IDENTITY")))
        return false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        // any '--profile' token is the user's (a product word, or the old timing-session spelling)
        if (a == "--baseline" || a == "--profile" || a.starts_with("--profile=")) return false;
    }
    if (export_env(kProductProfileEnv, kImplicitProductProfile, 1) != 0)
        throw std::runtime_error("cannot export the MiniMax default profile");
    std::fprintf(stderr, "strix-minimax-%s: no --profile: the %s preset (--profile exact or --baseline keeps the exact tier)\n",
                 app.c_str(), kImplicitProductProfile);
    return true;
}

bool export_cli_words(int argc, char** argv) {
    bool word = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--baseline") { (void)export_env(kBaselineEnv, "1", 1); (void)export_env("STRIX_SESSION_CACHE", "0", 1); }
        // Product profile: the CLI value wins over an inherited variable (CLI > environment).
        if (a == "--profile" && i + 1 < argc && profile::is_name(argv[i + 1])) {
            (void)export_env(kProductProfileEnv, argv[++i], 1);
            word = true;
        } else if (a.starts_with("--profile=")) {
            const auto value = a.substr(10);
            (void)product_option(a, {}, nullptr);  // validate the attached product word before exporting it
            (void)export_env(kProductProfileEnv, value.c_str(), 1);
            word = true;
        }
    }
    return word;
}

bool print_or_apply(const std::string& app, int argc, char** argv) {
    std::vector<std::string> args;
    bool print = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], kPrintFlag) == 0) print = true;
        else args.emplace_back(argv[i]);
    }
    (void)export_cli_words(argc, argv);  // also called at app entry, before any resolver reads (idempotent)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        // Product profile words: exported by export_cli_words() above (the value is skipped here).
        if (a == "--profile" && i + 1 < argc && profile::is_name(argv[i + 1])) {
            ++i;
            continue;
        }
        if (a.starts_with("--profile=")) continue;
        // TURBO weight toggle: the CLI value wins over an inherited variable (CLI > environment).
        if (a == profile::turbo::kWeightsOption || a == profile::turbo::kBitsOption || a == profile::turbo::kPackOption) {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            const auto key = a == profile::turbo::kWeightsOption ? profile::turbo::kWeightsEnv :
                a == profile::turbo::kBitsOption ? profile::turbo::kBitsEnv : profile::turbo::kPackEnv;
            (void)export_env(std::string(key).c_str(), argv[++i], 1);
            continue;
        }
        const std::pair<const char*, const char*> flags[] = {
            {"--session-host-budget", "STRIX_SESSION_RAM_BYTES"}, {"--session-cache-dir", "STRIX_SESSION_DIR"},
            {"--session-cache", "STRIX_SESSION_CACHE"}, {"--session-disk", "STRIX_SESSION_DISK"},
            {"--session-ram-bytes", "STRIX_SESSION_RAM_BYTES"}, {"--session-max-parked", "STRIX_SESSION_MAX_PARKED"},
            {"--session-dir", "STRIX_SESSION_DIR"}, {"--session-disk-bytes", "STRIX_SESSION_DISK_BYTES"}};
        for (const auto& flag : flags) if (a == flag.first) {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            (void)export_env(flag.second, argv[++i], 1); break;
        }
    }
    // Product profile 'fast' = the qualified FAST bundle mm-fast-pf-v2: nothing is exported here; every reader (the
    // engine, the cache identity, the rank agreement, this printing) resolves it from STRIX_MM_PRODUCT_PROFILE through
    // prefill_policy() (fast_profile_selects_bundle + fast_profile::profile_switch).
    apply();
    (void)split_frame_policy();  // validate and record the lever on both entry points (rank CLI and serve)
    (void)pf_async_min_rows(process_env("STRIX_MM_PF_ASYNC_MIN_ROWS"));
    (void)dense_tail_fixed(process_env);  // validate the opt-in and its order / FP32 conflicts on both entry points
    const auto cli = parse_cli(app, args);
    const auto config = effective_config(cli, process_env);
    if (!print) {  // a weight request this build cannot honour refuses the run (printed, not refused, above)
        const auto resolved = profile_resolution(process_env, cli.rank);
        resolved.weights.require_honoured();
        resolved.publish_declines(std::cerr);
        return false;
    }
    std::fputs(config.c_str(), stdout);
    if (app == "serve") {
        const bool off = serve_policy(process_env).sched == serve::Sched::off;
        const char* profile = process_env("STRIX_MM_PROFILE");
        const char* identity = process_env("STRIX_MM_PREFILL_IDENTITY");
        const char* reason = off ? "sched_off" : profile != nullptr && std::atoi(profile) != 0 ? "profiling" :
                             identity != nullptr && std::strcmp(identity, "fp32") == 0 ? "fp32_prefill" : "";
        std::printf("serve.effective_sched=%s\nserve.fallback_reason=%s\nserve.max_unit_layers=dynamic\nserve.qualification=pending\n",
                    off ? "off" : *reason == 0 ? "interleave" : "unlimited", reason);
    }
    std::fflush(stdout);
    return true;
}

}  // namespace strix::minimax::defaults
