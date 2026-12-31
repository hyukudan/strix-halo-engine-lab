#pragma once
#include "strix/engine_profile.hpp"
#include "strix/lowprec/iu4_route.hpp"
#include "strix/profile/gate_records.hpp"
#include "strix/profile/moe_expansion.hpp"
#include "strix/onfly_i4.hpp"
#include "strix/prefill_identity.hpp"
#include "strix/q8_weight_projection_organization.hpp"
#include "strix/qwen/model_geometry.hpp"
#include "strix/session/kv_form_matrix.hpp"
#include "strix/session/kv_precision.hpp"
#include <deque>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "strix/serve/json.hpp"

namespace strix::qwen::profile {
using ::strix::profile::Name;
using ::strix::profile::Kind;
using ::strix::profile::Status;
using ::strix::profile::Lever;
using ::strix::profile::Entry;
using ::strix::profile::name;
using ::strix::profile::kind_name;
using ::strix::profile::status_name;
using ::strix::profile::promotion_band;  // sealed promotion rows of ladder_rows[]
#include "strix/qwen_profile_table.hpp"
inline std::span<const Lever> levers() { return table; }
// The IU4 contract of decode_iu4 (strix/lowprec/iu4_route.hpp): resident copies of the Q8_0 dense projections, 0.50x
// the stored bytes per decode step (plain step and verify windows; prompt rows keep Q8_0).
inline constexpr ::strix::lowprec::iu4::Row kIu4DecodeIu4{
    .lever = "decode_iu4", .on_value = "1", .decode = ::strix::lowprec::iu4::Kernel::dense_w4a16_rows,
    .residency = ::strix::lowprec::iu4::Residency::copy, .source = {::strix::weight::DecoderFormat::q8_0, 0U, 0.0},
    .decode_receipt = true, .evidence = "C1 decode TURBO receipt: plain -11 %, MTP -2.2 % decode time"};
static_assert(::strix::lowprec::iu4::audit(kIu4DecodeIu4, table).empty());
using ::strix::profile::parse;  // shared tier words: exact|fast|quality|turbo
// The implicit preset of this engine (the model data: models/qwen3.8-flash-next.toml presets.default; the host test
// strix-qwen-profile-resolution-tests holds the two equal). A run that names no --profile resolves this tier with the
// model preset's admission, the cells `strix run` resolves without --profile: qualified cells apply, provisional cells
// wait for --allow-pending. `--profile exact` names the bit-exact reference.
inline constexpr Name kImplicit = Name::turbo;
static_assert(model_data::qwen3_8_flash_next::presets::default_ == "turbo");

// Direct HIP invocation has no launcher descriptor. Reuse the GGUF geometry
// selector and the same generated preset as the launcher, including MTP packs.
inline Name implicit_tier(std::string_view architecture, std::uint64_t hidden, std::uint64_t blocks) {
    const auto* target = select_geometry(architecture, hidden, blocks);
    if (target && target->name == kQwen4_35b.name)
        return parse(model_data::qwen4_35b_a3b::presets::default_);
    return kImplicit;
}
inline constexpr std::string_view kTurboVersion = "qwen-turbo-v1";
// Served cohort speculation floor (serve::CohortConfig::speculation_floor, strix/serve/speculation_grant.hpp): bound
// when the model data declares [drafter.policy] served_speculation_floor, in FAST and TURBO, never on the baseline
// route; EXACT keeps the incumbent schedule. Scheduling only: the served FAST/TURBO ids do not depend on the draft
// depth. Without it the wall-clock round-arm selector can hold "off" for a whole run although each lane's verify
// owner already pays the draft row. STRIX_SERVE_SPEC_FLOOR=0/1 overrides the binding.
[[nodiscard]] constexpr bool served_speculation_floor(bool model_declares, bool baseline, Name tier) noexcept {
    return model_declares && !baseline && (tier == Name::fast || tier == Name::turbo);
}
// Served fixed depth band (serve::CohortConfig::fixed_depth_rows, serve::FixedServeDepth): the model data's
// [drafter.policy.fixed_depth_rows] rows in FAST and TURBO, 0 on the baseline route, in EXACT and quality (the incumbent
// priced schedule). Scheduling only: the served ids do not depend on the draft depth. STRIX_SERVE_FIXED_DEPTH overrides.
[[nodiscard]] constexpr std::uint32_t served_fixed_depth_rows(std::int64_t model_rows, bool baseline, Name tier) noexcept {
    return model_rows > 0 && !baseline && (tier == Name::fast || tier == Name::turbo)
        ? static_cast<std::uint32_t>(model_rows) : 0U;
}
// KV precision (--kv, strix/session/kv_precision.hpp): native BF16; the HIP 8-bit form is int8 (kv-int8-tok-v1, admitted
// routes in validate_resolved_attention_kv_storage). gfx1151 has no FP8, so --kv fp8 is refused. The TURBO default is
// data in the shared KV form table (kv_forms qwen-hip row): once its turbo_default names int8 (the table admits that only
// with a TURBO gate receipt on the int8 cell), kTurboKv is the shared 8-bit tier policy and TURBO reads kv-int8-tok-v1;
// a route without the int8 readers then keeps BF16 with the reason in the receipt (kv_precision::decline_tier_default).
// Until then TURBO keeps BF16 with a note. EXACT and FAST stay BF16 unless --kv asks.
inline constexpr ::strix::session::kv_precision::Caps kKvCaps{
    "qwen-hip", ::strix::session::kv_precision::Precision::bf16,
    ::strix::session::kv_precision::bit(::strix::session::kv_precision::Precision::int8), {}, {},
    "the HIP 8-bit KV form is --kv int8 (kv-int8-tok-v1)"};
inline constexpr ::strix::session::kv_precision::TierDefault kTurboKv =
    ::strix::session::kv_forms::row(::strix::session::kv_forms::Engine::qwen_flash,
        ::strix::session::kv_forms::Backend::hip).turbo_default == ::strix::session::kv_precision::Precision::int8
    ? ::strix::session::kv_precision::TierDefault::eight_bit_if_supported
    : ::strix::session::kv_precision::TierDefault::fp8_if_supported;
// Weight sources this build loads under turbo (onfly / converted flip to runnable with their loaders).
inline constexpr ::strix::profile::turbo::WeightCaps kWeightCaps{
    {true, true, true}, {false, false, false, false, true, false, false, false, false}, "rtn-g64",
    "onfly INT4 g64 is built for decode dense projections only (qwen)",
    "converted packs hold strix.q4_g64 decode dense projections only (qwen)"};
struct Resolution {
    Name profile = Name::standard;
    std::vector<Entry> entries;
    ::strix::profile::turbo::Weights weights{};  // weight toggle (native outside turbo)
    ::strix::onfly_i4::Resolved onfly{};
    std::string decode_q4_pack_identity{};
    // Content identity of the calibrated decode_iu4 pack (STRIX_QWEN_DECODE_IU4_PACK; empty = load-time rounding).
    std::string decode_iu4_pack_identity{};
    // Content identity of a bound rot-lut pack (STRIX_ROT_LUT_PACK; empty = none).
    std::string rot_lut_pack_identity{};
    // Identity of the pack evaluation of prompt rows (STRIX_ROT_LUT_PREFILL with a bound pack:
    // strix::moe_rot_lut_prompt::kIdentity; empty = prompt rows read the stored experts).
    std::string rot_lut_prompt_identity{};
    bool projected_quality = false;
    ::strix::profile::moe_expansion::Decision moe_expansion{};
    bool is_turbo() const { return profile == Name::turbo; }
    std::string versioned() const { return is_turbo() ? std::string(kTurboVersion) : std::string(name(profile)); }
    // Effective lever values (not how they were set), as in the shared strix::profile::Resolution::fingerprint().
    std::uint64_t fingerprint() const {
        auto h = ::strix::host_fnv::field(::strix::host_fnv::offset64, versioned());
        h = ::strix::host_fnv::field(h, qualification());
        h = ::strix::host_fnv::field(h, weights.identity());
        if (moe_expansion.active()) h = ::strix::host_fnv::field(h, moe::expansion_kernel_tag(moe_expansion.plan));
        if (!decode_q4_pack_identity.empty()) h = ::strix::host_fnv::field(h, decode_q4_pack_identity);
        if (!decode_iu4_pack_identity.empty()) h = ::strix::host_fnv::field(h, "decode_iu4_pack:" + decode_iu4_pack_identity);
        if (!rot_lut_pack_identity.empty()) h = ::strix::host_fnv::field(h, "rot_lut_pack:" + rot_lut_pack_identity);
        if (!rot_lut_prompt_identity.empty()) h = ::strix::host_fnv::field(h, "rot_lut_prompt:" + rot_lut_prompt_identity);
        if (onfly.rotated_a8) h = ::strix::host_fnv::field(h, ::strix::core::iu4r_a8::kIdentity);
        for (const auto& entry : entries) {
            if (entry.lever->omit_builtin_ladder && entry.value == entry.lever->builtin) continue;
            h = ::strix::host_fnv::field(h, entry.lever->name);
            h = ::strix::host_fnv::field(h, entry.value);
        }
        return h;
    }
    // TURBO cache namespace: the profile, not only its switches, names the cache space (every lever off included).
    std::string cache_namespace() const {
        return is_turbo() ? ::strix::profile::turbo::cache_namespace(kTurboVersion, fingerprint(), weights.identity()) : std::string();
    }
    const Entry* find(std::string_view key) const & {
        for (const auto& entry : entries) if (entry.lever->name == key) return &entry;
        return nullptr;
    }
    // A temporary resolution can return an owned entry, never a borrowed pointer.
    std::optional<Entry> find(std::string_view key) const && {
        if (const auto* entry = find(key)) return *entry;
        return std::nullopt;
    }
    std::string qualification() const {
        if (moe_expansion.active()) return "experimental-unqualified";
        return ::strix::profile::qualification_summary(entries);
    }
    std::vector<std::string> notices() const {
        std::vector<std::string> out;
        if (moe_expansion.active())
            out.emplace_back("experimental MoE target " + moe::expansion_kernel_tag(moe_expansion.plan).substr(1) +
                             (moe_expansion.mtp.value_or(false) ? " (unqualified, native-width MTP draft)" : " (unqualified)"));
        else if (profile == Name::quality) out.emplace_back("quality: no quality rows for this model, using default");
        if (!weights.honoured()) out.push_back("profile turbo: " + weights.describe().substr(0, weights.describe().size() - 1U));
        for (const auto& entry : entries) if (entry.ladder_lowered) out.push_back(entry.ladder);
        for (const auto& entry : entries) if (entry.status == Status::provisional)
            out.push_back(std::string("profile ") + name(profile) + ": " + std::string(entry.lever->name) +
                " is bit-changing; qualification in progress");
        for (const auto& entry : entries) if (entry.status == Status::pending)
            out.push_back(std::string("profile ") + name(profile) + ": " + std::string(entry.lever->name) +
                " pending " + entry.target + " (" + entry.value + " runs)" +
                (entry.reason.empty() ? "" : ": " + entry.reason));
        return out;
    }
    std::string json() const {
        auto out = serve::Json::object(), rows = serve::Json::object();
        auto pending = serve::Json::array(), provisional = serve::Json::array(), unqualified = serve::Json::array();
        out.set("profile", serve::Json(name(profile)));
        using Contract = ::strix::profile::ProfileContract;
        const Contract contract{projected_quality ? Name::quality : profile, ::strix::profile::arithmetic_base(profile),
                                projected_quality ? Contract::Depth::native : Contract::Depth::none, moe_expansion.active()};
        out.set("profile_requested", contract.requested_word());
        out.set("arithmetic_base", contract.base_word());
        if (contract.reports_quality()) out.set("quality", serve::parse_json(contract.quality_json()));
        moe_expansion.report(out);
        out.set("qualification", serve::Json(qualification()));
        if (profile == Name::quality && !moe_expansion.active()) out.set("note", serve::Json("quality: no quality rows for this model, using default"));
        for (const auto& entry : entries) {
            const auto& lever = *entry.lever;
            auto row = serve::Json::object();
            row.set("value", serve::Json(entry.value));
            row.set("status", serve::Json(status_name(entry.status)));
            row.set("switch", serve::Json(std::string(lever.env.empty() ? lever.option : lever.env)));
            row.set("kind", serve::Json(kind_name(lever.kind)));
            row.set("source", serve::Json(std::string(lever.source)));
            if (!entry.ladder.empty()) row.set("ladder", serve::Json(entry.ladder));
            if (!entry.promotion_reference.empty())
                row.set("promotion_reference", serve::Json(entry.promotion_reference));
            if (!entry.reason.empty()) row.set("reason", serve::Json(entry.reason));
            if (lever.name == "decode_iu4" && !decode_iu4_pack_identity.empty()) {
                row.set("weights", serve::parse_json(onfly.json()));
                row.set("pack_identity", serve::Json(decode_iu4_pack_identity));
            }
            rows.set(std::string(lever.name), std::move(row));
            if (entry.status == Status::pending) {
                auto item = serve::Json::object();
                item.set("lever", serve::Json(std::string(lever.name)));
                item.set("target", serve::Json(entry.target));
                item.set("runs", serve::Json(entry.value));
                if (!entry.reason.empty()) item.set("reason", serve::Json(entry.reason));
                pending.push(std::move(item));
            }
            if (entry.status == Status::provisional) provisional.push(serve::Json(std::string(lever.name)));
            if (::strix::profile::qualification_status(entry) == Status::unqualified)
                unqualified.push(serve::Json(std::string(lever.name)));
        }
        out.set("levers", std::move(rows));
        if (is_turbo()) {
            auto t = serve::Json::object();
            t.set("version", serve::Json(std::string(kTurboVersion)));
            t.set("weights_requested", serve::Json(weights.requested_text()));
            t.set("weights", serve::Json(onfly.active() ? onfly.identity() : weights.identity()));
            if (onfly.active()) t.set("onfly", serve::parse_json(onfly.json()));
            t.set("weights_origin", serve::Json(weights.origin));
            t.set("weights_reason", serve::Json(weights.reason));
            // Record the route fallback without changing ordinary TURBO receipts.
            if (weights.origin == "profile" && weights.requested != weights.effective && weights.honoured()) {
                t.set("weights_note", serve::Json(weights.note));
                t.set("weights_downgraded", serve::Json(true));
            }
            t.set("cache_namespace", serve::Json(cache_namespace()));
            out.set("turbo", std::move(t));
        }
        out.set("pending", std::move(pending));
        out.set("provisional", std::move(provisional));
        out.set("unqualified", std::move(unqualified));
        return out.dump();
    }
};
using ::strix::profile::Lookup;
using ::strix::profile::Pairs;
struct Inputs {
    Pairs cli;
    Lookup env;
    bool allow_pending = false;
    ::strix::profile::turbo::WeightsRequest weights{};  // --turbo-weights / --turbo-weight-bits / --turbo-weights-pack
    // What the calling backend loads (nullptr: kWeightCaps of the HIP engine). The CUDA engine passes kCudaWeightCaps.
    const ::strix::profile::turbo::WeightCaps* caps = nullptr;
    // Regime: the longest prompt this process prefills (CLI: the prompt; serving: the context bound), 0 = unknown, and
    // the rows that qualify fast cells per regime (the HIP engine passes fast_regimes; empty: table flags only).
    std::uint64_t max_prompt_tokens = 0;
    std::span<const ::strix::profile::RegimeGate> regimes{};
    ::strix::profile::Regime regime{};
    std::span<const ::strix::profile::LadderRow> ladder{};
    // Model preset admission (as under `strix run`): set for a run that names no --profile (resolve_requested).
    bool preset = false;
    // Load-time decode copies are selected against the plain decode workload.
    std::optional<::strix::profile::Regime> decode_regime{};
    std::optional<::strix::profile::Regime> decode_q4_regime{};
};
// CUDA engine (sm_120): onfly 4-bit = NVFP4 images of the dense Q8_0 roles (src/cuda/qwen_prefill_driver.cu
// convert_onfly, shared core strix/cuda/core/nvfp4_a8.hpp); converted = the same images read from a pack written by
// strix-cuda-qwen-logits --turbo-save-pack (strix/weight/formats/nvfp4_a8_pack.hpp).
// The converted (nvfp4-a8 pack) column is runnable only in a described-shape build (Qwen4-35B-A3B); the Flash Next
// build keeps its main-line capabilities (no converted pack).
#if defined(STRIX_QWEN_EXP_SHAPE) && STRIX_QWEN_EXP_SHAPE != 0
inline constexpr bool kCudaConvertedPack = true;
#else
inline constexpr bool kCudaConvertedPack = false;
#endif
inline constexpr ::strix::profile::turbo::WeightCaps kCudaWeightCaps{
    {true, true, kCudaConvertedPack},
    {false, false, false, false, true, false, false, false, false},
    "rtn-g16",
    "nvfp",
    "onfly low-bit load is not implemented in this build",
    "converted low-bit pack loader is not implemented in this build",
    false,   // the preset pack is the HIP INT4 pack: CUDA reads only an explicit --turbo-weights-pack (nvfp4-a8)
    "nvfp"};
using ::strix::profile::environment;
// Export provenance survives a future re-exec. A changed inherited value
// is explicit again; matching profile exports retain their original status.
inline std::string marker_key(const Lever& lever) { return "STRIX_QWEN_PROFILE_OWNED_" + std::string(lever.name); }
inline std::string marker(Name profile, Status status, std::string_view value) {
    return std::string(name(profile)) + ":" + status_name(status) + ":" + std::string(value);
}
inline constexpr std::string_view kPendingHint = "--allow-pending (STRIX_QWEN_PROFILE_ALLOW_PENDING=1)";
// Whether the column `tier` reads admits its own cell without pending admission: ready, regime-qualified (FAST) or
// provisional. resolve() reaches the same verdict through its column admission (column_admits_cell).
inline bool cell_admitted(const Lever& lever, Name tier, const Inputs& inputs) {
    const auto c = ::strix::profile::value_column(lever, tier);
    return lever.ready[c] || lever.provisional[c] || (c == static_cast<unsigned>(Name::fast) &&
        ::strix::profile::regime_gate(inputs.regimes, lever.name, lever.value[c], inputs.max_prompt_tokens));
}
// The shared explicit admission (strix::profile::explicit_admission) of a final value of the row `row_name`, for
// readers after resolve(): the final numerical recipe and the prefill candidate mask. resolve() applies the same check
// to every explicit CLI / environment value of the table.
inline void require_explicit_admission(Name tier, std::string_view row_name, std::string_view value, bool allow_pending,
                                       const Inputs& inputs = {}, std::span<const Lever> rows = levers()) {
    for (const auto& lever : rows) if (lever.name == row_name) {
        ::strix::profile::refuse_explicit_admission(lever, tier, value, cell_admitted(lever, tier, inputs),
                                                    allow_pending, kPendingHint);
        return;
    }
    throw std::logic_error("no profile row " + std::string(row_name));
}
// `registered`: the ladder rows of `rows` (timing receipts and incumbent grants), always read; inputs.ladder adds rows.
inline Resolution resolve(Name profile, const Inputs& inputs = {}, std::span<const Lever> rows = levers(),
                          std::span<const ::strix::profile::LadderRow> registered = ladder_rows) {
    Resolution out{profile, {}, {}, {}};
    out.projected_quality = ::strix::profile::projected_quality_preset();
    const char* allow = environment(inputs.env, "STRIX_QWEN_PROFILE_ALLOW_PENDING");
    const bool allow_pending = inputs.allow_pending || (allow && std::string_view(allow) == "1");
    const bool preset = inputs.preset || ::strix::profile::model_preset();
    out.weights = ::strix::profile::turbo::resolve_weights(out.is_turbo(), inputs.weights,
        [&inputs](const char* key) { return environment(inputs.env, key); }, inputs.caps ? *inputs.caps : kWeightCaps);
    const auto admit_of = [&](const Lever& lever, unsigned c) {
        const bool qualified = c == static_cast<unsigned>(Name::fast) &&
            ::strix::profile::regime_gate(inputs.regimes, lever.name, lever.value[c], inputs.max_prompt_tokens);
        return ::strix::profile::admit_profile_column(
            lever.ready[c] || qualified, lever.runnable[c], allow_pending,
            lever.provisional[c] && !qualified, preset);
    };
    // An env value this profile exported itself (marker) is inherited, not explicit.
    const auto inherited_env = [&](const Lever& lever, const char* env) {
        bool inherited = false;
        const char* owned = environment(inputs.env, marker_key(lever));
        for (const auto status : {Status::set, Status::unqualified, Status::provisional})
            inherited |= owned && std::string_view(owned) == marker(profile, status, env);
        return inherited;
    };
    const auto regime = ::strix::profile::measured_receipt_regime(inputs.regime, inputs.env);
    namespace shared = ::strix::profile;
    const auto decode = inputs.decode_regime ? shared::measured_receipt_regime(*inputs.decode_regime, inputs.env)
                                            : shared::Regime{};
    const auto decode_q4 = inputs.decode_q4_regime ? shared::measured_receipt_regime(*inputs.decode_q4_regime, inputs.env)
                                                  : shared::Regime{};
    const shared::Regime* const decode_q4_ptr = &decode_q4;
    out.entries = shared::resolve_switches(rows, shared::arithmetic_base(profile), regime, allow_pending, inputs.ladder, registered,
        admit_of, [&](const Lever& lever) -> std::optional<shared::SwitchSetting> {
            if (const auto* cli = shared::last_setting(inputs.cli, lever.name))
                return shared::SwitchSetting{*cli, *cli, true};
            const char* env = lever.env.empty() ? nullptr : environment(inputs.env, std::string(lever.env));
            if (env && !inherited_env(lever, env)) return shared::SwitchSetting{env, env};
            return std::nullopt;
        }, {.omit_unselected = true, .keep_cli_provenance = true, .refuse_unrunnable_explicit = true,
            .admit_builtin_column = true, .admit_explicit = true, .pending_hint = kPendingHint},
        [&](const Lever& lever, const shared::Regime& fallback) -> const shared::Regime& {
            if (inputs.decode_q4_regime && lever.name == "decode_q4") return *decode_q4_ptr;   // outer local (nvcc 836)
            return inputs.decode_regime && lever.name == "decode_q6p" ? decode : fallback;
        });
    return out;
}
// The one reading of the requested tier (the CLI prompt route, the HTTP server and the YaRN route): a named --profile
// resolves as named; no --profile resolves the implicit preset (kImplicit) with the model preset's admission.
inline Resolution resolve_requested(const std::optional<Name>& requested, Inputs inputs) {
    if (!requested) inputs.preset = true;
    return resolve(requested.value_or(kImplicit), inputs);
}
inline q8_decode::Layout q8_layout(const Resolution& profile) {
    const auto* row = profile.find("q8_decode_layout");
    return q8_weight_projection_organization::resolve_decode_layout(row ? std::string_view(row->value) : std::string_view{});
}
using ::strix::profile::Export;
using ::strix::profile::export_environment;
using Erase = std::function<bool(const char*)>;
inline bool erase_environment(const char* key) {
#ifdef _WIN32
    return _putenv_s(key, "") == 0;
#else
    return ::unsetenv(key) == 0;
#endif
}
// A re-exec can inherit a proposal that its new route declines. Remove only
// switches whose matching marker proves profile ownership; explicit env wins.
inline void withdraw_declined(const Resolution& resolution, const Lookup& get = {}, const Erase& erase = erase_environment) {
    for (const auto& entry : resolution.entries) {
        if (::strix::profile::applied(entry.status) || entry.cli_override || entry.lever->env.empty() ||
            (entry.status != Status::pending && entry.status != Status::builtin)) continue;
        const auto key = std::string(entry.lever->env), owned_key = marker_key(*entry.lever);
        const char* value = environment(get, key);
        const char* owned = environment(get, owned_key);
        if (!value || !owned) continue;
        bool inherited = false;
        for (const auto status : {Status::set, Status::unqualified, Status::provisional})
            inherited |= std::string_view(owned) == marker(resolution.profile, status, value);
        if (inherited && (!erase(key.c_str()) || !erase(owned_key.c_str())))
            throw std::runtime_error("cannot withdraw profile switch " + key);
    }
}
// Pure proposal for a local map, including pending weights during inspection.
inline void propose_exports(const Resolution& resolution, const Export& put) {
    if (resolution.is_turbo() && !put(std::string(::strix::profile::turbo::kCacheNamespaceEnv).c_str(),
                                      resolution.cache_namespace().c_str()))
        throw std::runtime_error("cannot export " + std::string(::strix::profile::turbo::kCacheNamespaceEnv));
    for (const auto& entry : resolution.entries) {
        const auto& lever = *entry.lever;
        // Native CLI overrides already live in Options; exporting them would
        // change the historical environment receipt even with profile=default.
        if (lever.env.empty() || (entry.status != Status::set && entry.status != Status::unqualified && entry.status != Status::provisional &&
            !(entry.cli_override && !lever.native_option))) continue;
        if (!put(std::string(lever.env).c_str(), entry.value.c_str()) ||
            !put(marker_key(lever).c_str(), marker(resolution.profile, entry.status, entry.value).c_str()))
            throw std::runtime_error("cannot export profile switch " + std::string(lever.env));
    }
}
// Admit execution after route resolution and before device switch readers.
inline void apply(const Resolution& resolution, const Export& put = export_environment) {
    resolution.weights.require_honoured();
    propose_exports(resolution, put);
}
// Profile policy has no numerical identity bytes of its own. Only applied
// arithmetic switches belong in session/prefix identities.
inline bool metadata_environment(std::string_view key) {
    return key == "STRIX_QWEN_PROFILE_ALLOW_PENDING" || key.starts_with("STRIX_QWEN_PROFILE_OWNED_");
}
inline bool policy_option(std::string_view key) {
    return key == "--profile" || key == "--allow-pending";
}
inline bool take_option(int argc, char** argv, int& i, std::optional<Name>& profile, Inputs& inputs,
        std::span<const Lever> rows = levers()) {
    const std::string_view arg = argv[i];
    const auto equal = arg.find('=');
    const auto key = arg.substr(0, equal);
    if (arg == "--allow-pending") { inputs.allow_pending = true; return true; }
    namespace tb = ::strix::profile::turbo;
    if (key == tb::kWeightsOption || key == tb::kBitsOption || key == tb::kPackOption || key == tb::kProfilePackOption) {
        const auto value = equal != std::string_view::npos ? arg.substr(equal + 1U) :
            (i + 1 < argc ? std::string_view(argv[++i]) : std::string_view{});
        if (value.empty() || value.starts_with("--")) throw std::invalid_argument(std::string(key) + " requires a value");
        (key == tb::kWeightsOption ? inputs.weights.source : key == tb::kBitsOption ? inputs.weights.bits :
            key == tb::kPackOption ? inputs.weights.pack : inputs.weights.profile_pack) = std::string(value);
        return true;
    }
    const Lever* lever = nullptr;
    for (const auto& row : rows) if (!row.native_option && key == row.option) lever = &row;
    if (key != "--profile" && !lever) return false;
    const auto value = equal != std::string_view::npos ? arg.substr(equal + 1U) :
        (i + 1 < argc ? std::string_view(argv[++i]) : std::string_view{});
    if (value.empty() || value.starts_with("--")) throw std::invalid_argument(std::string(key) + " requires a value");
    if (key == "--profile") {
        if (profile) throw std::invalid_argument("duplicate --profile");
        profile = parse(value);
    } else inputs.cli.emplace_back(lever->name, value);
    return true;
}
// Host metadata only: callers attach verified assets, execution provenance and
// observed digests later. A compiled/native lineage must be supplied by its owner;
// the product profile and the prefill option name are not a compiled lineage.
inline ::strix::profile::ExecutionReceipt host_receipt(const NumericalProfilePair& pair,
        unsigned prefill_mask, bool gsq, std::string_view prefill_lineage = {}) {
    ::strix::profile::ExecutionReceipt receipt;
    receipt.engine = "qwen";
    receipt.identity.arithmetic_contract = "qwen;decode=" + std::string(numerical_profile_name(pair.decode)) +
        ";prefill=" + std::string(numerical_profile_name(pair.prefill)) +
        ";fast_components=" + std::to_string(pair.fast_components) +
        ";prefill_options=" + prefill_identity_name(prefill_mask) +
        ";arithmetic_identity=" + ::strix::profile::hex_identity(prefill_arithmetic_identity(pair, prefill_mask, gsq));
    receipt.identity.prefill_lineage = prefill_lineage;
    return receipt;
}
} // namespace strix::qwen::profile
