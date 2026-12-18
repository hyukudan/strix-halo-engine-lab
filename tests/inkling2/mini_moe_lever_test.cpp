#include "strix/serve/resident_arithmetic.hpp"
#include "strix/serve/resident_dense_policy.hpp"
#include "strix/serve/resident_expert_route.hpp"
#include "moe_core/expert_batch_decode_plan.hpp"
#include "inkling2/inkling2_mini_resident_route.hpp"
#include "inkling2/inkling2_mini_schedule.hpp"
#include "inkling2/inkling2_mini_weight_options.hpp"
#include "strix/env_arms.hpp"
#include "strix/exec/cohort_limits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <utility>
#include <string>

namespace {

namespace mini = strix::inkling2;
namespace profile = strix::profile;

void require(bool passed, const char* detail) {
    if (!passed) throw std::runtime_error(detail);
}

// The legacy run identity: no governed row except the served CLI route, an enabled bit-changing builtin that the
// fingerprint always mixes (an enabled builtin cannot opt out of fingerprinting).
profile::Engine legacy_engine() {
    const profile::Lever* route = nullptr;
    for (const auto& row : mini::kMiniProfile.table)
        if (row.name == mini::kMiniServedCliRoute) route = &row;
    require(route != nullptr, "served route row");
    return {"inkling2-mini", "", std::span<const profile::Lever>(route, 1), false, "inkling2-mini-turbo-v1"};
}

// The process-wide model preset switch strix-serve exports around its engine (restored on scope exit).
struct PresetEnv {
    PresetEnv() { set("1"); }
    ~PresetEnv() { set(nullptr); }
    PresetEnv(const PresetEnv&) = delete;
    PresetEnv& operator=(const PresetEnv&) = delete;
    static void set(const char* value) {
#ifdef _MSC_VER
        (void)_putenv_s(profile::kPresetEnv, value ? value : "");
#else
        if (value) (void)::setenv(profile::kPresetEnv, value, 1);
        else (void)::unsetenv(profile::kPresetEnv);
#endif
    }
};

// Hermetic environment: only the Inkling switches under test, when given.
profile::Inputs inputs(profile::Name tier, const char* value = nullptr, const char* image = nullptr,
                       const char* fold = nullptr, const char* narrow = nullptr,
                       const char* controller = nullptr, const char* dense = nullptr) {
    profile::Inputs in;
    in.profile = tier;
    in.env = [value, image, fold, narrow, controller, dense](const char* key) -> const char* {
        if (std::strcmp(key, "STRIX_INK_MOE_W4A4") == 0) return value;
        if (std::strcmp(key, "STRIX_INK_COMBINE_IMAGE") == 0) return image;
        if (std::strcmp(key, "STRIX_INK_DENSE_A4W4") == 0) return dense;
        if (std::strcmp(key, "STRIX_INK_PREPARED_ROUND_FOLD") == 0) return fold;
        if (std::strcmp(key, "STRIX_MOE_EXPERTS_NVFP4") == 0) return narrow;
        return std::strcmp(key, "STRIX_INK_CONTROLLER_PLANES") == 0 ? controller : nullptr;
    };
    return in;
}

void test_exact_decode_launch_switches() {
    const auto check = [](const char* key, bool (*enabled)()) {
        const char* raw = std::getenv(key);
        const auto saved = raw ? std::optional<std::string>(raw) : std::nullopt;
        strix::env_arms::set_env(key, std::nullopt);
        const bool on = enabled();
        strix::env_arms::set_env(key, "0");
        const bool off = !enabled();
        strix::env_arms::set_env(key, saved);
        require(on && off, key);
    };
    static_assert(mini::kMiniMoeTailDefault, "the MoE tail is on by default on every backend");
    check("STRIX_MOE_TAIL", [] { return mini::mini_moe_tail_switch(); });
    check("STRIX_RESIDUAL_BANK_BATCH", mini::mini_residual_bank_batch_switch);
}

void test_exact_expert_batch_decode_widths() {
    namespace grouped = strix::moe_core::expert_batch_decode;
    using enum grouped::PackedRowsMode;
    for (const unsigned rows : {0U, 1U, 2U, 4U, 7U, 8U, 31U, 32U, 64U, strix::exec::kCohortTableMaxRows,
                                strix::exec::kCohortTableMaxRows + 1U}) {
        const bool supported = rows >= 8U && rows <= strix::exec::kCohortTableMaxRows;
        require(grouped::admit_packed_rows(rows, on) == supported, "explicit grouped decode width");
        require(!grouped::admit_packed_rows(rows, off), "grouped decode off at every width");
        require(grouped::admit_packed_rows(rows, automatic) == supported, "automatic CUDA/HIP grouped decode width");
        require(grouped::admit_packed_rows(rows, automatic, true) ==
                    (rows >= 2U && rows <= strix::exec::kCohortTableMaxRows), "small verify windows share packed experts");
        require(!grouped::admit_packed_rows(rows, off, true), "grouped decode off also disables small verify");
    }
}

void test_controller_planes() {
    constexpr std::string_view id = "inkling2-mini-controller-planes@1";
    mini::MiniWeightOptions options;
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        options.tier = inputs(tier);
        const auto incumbent = mini::resolve_mini_profile(options, true);
        const auto* entry = incumbent.find(id);
        require(entry && entry->value == "3", "controller must keep three planes by default");
        options.tier = inputs(tier, nullptr, nullptr, nullptr, nullptr, "3");
        require(mini::resolve_mini_profile(options, true).fingerprint() == incumbent.fingerprint(),
                "explicit three planes preserves the incumbent identity");
        options.tier = inputs(tier, nullptr, nullptr, nullptr, nullptr, "1");
        bool refused = false;
        try {
            const auto candidate = mini::resolve_mini_profile(options, true);
            require(candidate.find(id)->value == "1" && candidate.fingerprint() != incumbent.fingerprint(),
                    "one plane carries its own candidate identity");
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        require(refused == (tier == profile::Name::standard), "EXACT refuses the unqualified one-plane route");
    }
}

void test_hip_grouped_fp16() {
    namespace lp = strix::lowprec;
    using enum lp::HipGroupedFp16;
    for (const auto name : {profile::Name::standard, profile::Name::fast, profile::Name::quality, profile::Name::turbo}) {
        auto args = inputs(name);
        args.env = [](const char* key) -> const char* {
            return std::string_view(key) == lp::kHipGroupedFp16Lever.env ? "0" : nullptr;
        };
        auto disabled = profile::resolve(mini::kMiniProfile, args);
        std::ostringstream receipt;
        require(lp::request_hip_grouped_fp16(disabled, "hip", receipt) == off && receipt.str().empty(), "FP16 off is silent");
        auto previous = disabled.fingerprint();
        for (const auto mode : {preweighted, postweighted}) {
            args.env = [mode](const char* key) -> const char* {
                return std::string_view(key) == lp::kHipGroupedFp16Lever.env ? lp::hip_grouped_fp16_value(mode).data() : nullptr;
            };
            auto candidate = profile::resolve(mini::kMiniProfile, args);
            const auto active = lp::request_hip_grouped_fp16(candidate, "hip", receipt);
            require(active == (name == profile::Name::turbo ? mode : off), "only TURBO can request FP16 grouped MoE");
            if (active != off) {
                require(candidate.fingerprint() != previous, "each FP16 policy has a distinct versioned identity");
                previous = candidate.fingerprint();
                require(lp::bind_hip_grouped_fp16({}, active, "gfx1151:xnack-", receipt).hip_fp16 == mode,
                        "gfx1151 accepts the requested FP16 policy");
                require(!lp::bind_hip_grouped_fp16({}, active, "gfx1150", receipt).uses_hip_fp16() &&
                        receipt.str().find("requires HIP gfx1151") != std::string::npos, "other architectures decline");
                require(lp::request_hip_grouped_fp16(candidate, "cuda", receipt) == off, "CUDA declines the HIP request");
            } else {
                require(candidate.fingerprint() == disabled.fingerprint(), "tier refusal preserves the numerical fingerprint");
                const auto declines = candidate.declines();
                require(std::ranges::any_of(declines, [](const auto& row) {
                    return row.lever == lp::kHipGroupedFp16DecodeIdentity && row.effective == "0" &&
                           row.reason == "requires --profile turbo";
                }), "tier refusal appears in the structured receipt");
            }
        }
    }
}

// STRIX_CUDA_FAST_GROUPED_MOE: the one CUDA grouped rule of strix-serve and the command line. FAST with the
// switch binds a single width-independent image; the bound program never changes with the live row count.
void test_cuda_fixed_grouped_switch() {
    namespace lp = strix::lowprec;
    using Policy = strix::serve::ResidentArithmeticPolicy;
    using enum strix::weight::microscaled::MatrixFormat;
    const auto sm120 = lp::capabilities(lp::Device::sm_120);
    const auto fast_on = Policy::served(profile::Name::fast, false, false, true);
    const auto fast_off = Policy::served(profile::Name::fast, false);
    const auto trials_on = Policy::served(profile::Name::fast, false, true, true);
    const auto turbo_on = Policy::served(profile::Name::turbo, false, false, true);
    const auto hip_on = Policy::served(profile::Name::fast, true, false, true);
    require(fast_on.cuda_fixed_grouped && turbo_on.cuda_fixed_grouped && !hip_on.cuda_fixed_grouped &&
            !Policy::served(profile::Name::standard, false, false, true).cuda_fixed_grouped,
            "the switch binds CUDA FAST and TURBO (TURBO nests FAST), never EXACT or HIP");
    require(fast_on.cuda_fixed_family() && turbo_on.cuda_fixed_family() && !hip_on.cuda_fixed_family() &&
            !Policy::served(profile::Name::turbo, true).cuda_fixed_family() &&
            !Policy::served(profile::Name::standard, false).cuda_fixed_family() && !turbo_on.cuda_fast(),
            "CUDA fixed family = FAST + TURBO; cuda_fast stays FAST only");
    require(fast_on.binds_cuda_fixed_grouped("") && fast_on.binds_cuda_fixed_grouped("1") &&
            fast_on.binds_cuda_fixed_grouped("all") && !fast_on.binds_cuda_fixed_grouped("0") &&
            !fast_off.binds_cuda_fixed_grouped("") && !fast_off.binds_cuda_fixed_grouped("1") &&
            fast_off.binds_cuda_fixed_grouped("all") && !trials_on.binds_cuda_fixed_grouped("1") &&
            trials_on.binds_cuda_fixed_grouped("") && !turbo_on.binds_cuda_fixed_grouped("1") &&
            turbo_on.binds_cuda_fixed_grouped("") && turbo_on.binds_cuda_fixed_grouped("all") &&
            !Policy::served(profile::Name::turbo, false).binds_cuda_fixed_grouped(""),
            "fixed image: all always; the default under CUDA FAST and TURBO with the switch, 1 only under FAST "
            "(trials keep 1 on v1, TURBO keeps an explicit 1 on its incumbent form)");

    std::ostringstream out;
    // Raw texts never select the fixed image; only the resolved entry (`all`) does. Switch off or on, an unbound entry
    // (the step plan's STEP_MOE=0 control, an explicit 0) keeps packed R1; the FAST default declines on CUDA.
    require(fast_off.bind_cuda_grouped_switch(false, false, nullptr, true, sm120, mini::kMiniWideGroupedMoe, out)
                .min_rows == 0U && out.str().empty(), "switch off keeps packed R1 silently");
    require(fast_on.bind_cuda_grouped_switch(false, false, nullptr, true, sm120, mini::kMiniWideGroupedMoe, out)
                .min_rows == 0U && fast_on.bind_cuda_grouped_switch(false, false, "0", true, sm120,
                mini::kMiniWideGroupedMoe, out).min_rows == 0U, "an unbound entry never takes the fixed image");
    std::ostringstream declined;
    require(fast_on.bind_cuda_grouped_switch(true, false, nullptr, true, sm120, mini::kMiniWideGroupedMoe, declined)
                .min_rows == 0U && declined.str().find("strix-hip-moe-default") != std::string::npos,
            "the CUDA FAST column without the rewrite declines with its receipt");
    // `all` in the resolution (explicit, the step plan, or the switch's rewrite): the fixed image, whatever the switch.
    const auto bound = fast_on.bind_cuda_grouped_switch(true, true, nullptr, true, sm120, mini::kMiniWideGroupedMoe, out);
    require(bound.cuda_fixed && bound.includes_verify && bound.min_rows == 1U &&
            bound.identity() == lp::kCudaFixedGroupedBf16DecodeIdentity, "all binds the fixed image");
    require(fast_off.bind_cuda_grouped_switch(true, true, nullptr, true, sm120, mini::kMiniWideGroupedMoe, out).cuda_fixed,
            "the step plan's all binds whatever the switch");
    require(fast_on.bind_expert_batch_decode(bound, mini::kMiniWideGroupedMoe, out).min_rows == 1U,
            "fixed FAST admission keeps the fixed image");
    bool refused = false;
    try {
        (void)fast_on.bind_cuda_grouped_switch(true, true, nullptr, true, lp::capabilities(lp::Device::sm_90),
                                               mini::kMiniWideGroupedMoe, out);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "all on a device without the target is refused");
    // The invariant: one program for decode and verify at every live width; prefill never takes it.
    for (unsigned rows = 1U; rows <= strix::exec::kCohortTableMaxRows; ++rows)
        require(bound.admits_target(rows, nvfp4, true, false) && bound.admits_target(rows, mxfp8, false, false) &&
                !bound.admits_target(rows, nvfp4, true, true), "fixed image: program independent of live width");
    // An explicit 1 the rewrite did not take (width trials, TURBO, switch off) keeps its 33-row form.
    require(trials_on.bind_cuda_grouped_switch(true, false, "1", true, sm120, mini::kMiniWideGroupedMoe, out).min_rows == 33U &&
            turbo_on.bind_cuda_grouped_switch(true, false, "1", true, sm120, mini::kMiniWideGroupedMoe, out).min_rows == 33U &&
            fast_off.bind_expert_batch_decode(fast_off.bind_cuda_grouped_switch(true, false, "1", true, sm120,
                mini::kMiniWideGroupedMoe, out), mini::kMiniWideGroupedMoe, out).min_rows == 0U,
            "1 outside the rewrite keeps its incumbent form");
}

// STRIX_CUDA_FAST_GROUPED_MOE=1 rewrites the resolution once (mini_bind_cuda_fixed_grouped, strix-serve and
// the command line): the entry holds `all`, so receipts and the fingerprint name the image, and the command line keeps it.
struct FixedGroupedRun {
    bool bound = false;
    profile::Resolution resolution;
    std::uint64_t before = 0;
    std::string receipt;
};

// `on`: the switch text ("1" forced on, "0" forced off, nullptr unset: the regime decides the FAST default).
FixedGroupedRun fixed_grouped_run(profile::Name tier, const char* grouped, const char* on, bool trials, bool cuda,
                                  bool grouped_flag,
                                  strix::serve::ResidentArithmeticPolicy::ServedMoeRegime regime = {}) {
    using Policy = strix::serve::ResidentArithmeticPolicy;
    strix::env_arms::set_env(Policy::cuda_fixed_grouped_control, on ? std::optional<std::string>(on) : std::nullopt);
    strix::env_arms::set_env(Policy::width_trials_control, trials ? std::optional<std::string>("1") : std::nullopt);
    auto args = inputs(tier);
    args.env = [grouped](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_INK_WIDE_GROUPED_MOE" ? grouped : nullptr;
    };
    FixedGroupedRun out;
    out.resolution = profile::resolve(mini::kMiniProfile, args);
    out.before = out.resolution.fingerprint();
    std::ostringstream receipt;
    // The process decline ledger prints a row once per process: each run starts from an empty ledger so its own
    // receipt is checked (test_cuda_fixed_grouped_regime records the same route-override row first).
    profile::process_declines().clear();
    out.bound = mini::mini_bind_cuda_fixed_grouped(out.resolution, cuda, grouped_flag, regime, receipt);
    out.receipt = receipt.str();
    return out;
}

void test_cuda_fixed_grouped_resolution() {
    namespace lp = strix::lowprec;
    using Policy = strix::serve::ResidentArithmeticPolicy;
    const auto saved = [](const char* key) {
        const char* raw = std::getenv(key);
        return raw ? std::optional<std::string>(raw) : std::nullopt;
    };
    const auto switch_saved = saved(Policy::cuda_fixed_grouped_control);
    const auto trials_saved = saved(Policy::width_trials_control);
    const auto entry = [](const profile::Resolution& r) { return r.find(mini::kMiniWideGroupedMoe); };

    auto def = fixed_grouped_run(profile::Name::fast, nullptr, "1", false, true, false);
    require(def.bound && mini::mini_cuda_fixed_grouped_moe(def.resolution) && mini::mini_wide_grouped_moe(def.resolution) &&
            def.resolution.fingerprint() != def.before && !profile::entry_declined(*entry(def.resolution)) &&
            def.receipt.find(lp::kCudaFixedGroupedBf16DecodeIdentity) != std::string::npos,
            "FAST default + switch: the entry holds all, the fingerprint and a receipt name it");
    auto one = fixed_grouped_run(profile::Name::fast, "1", "1", false, true, false);
    require(one.bound && mini::mini_cuda_fixed_grouped_moe(one.resolution) &&
            entry(one.resolution)->status == profile::Status::explicit_env, "explicit 1 + switch: all, still explicit");
    auto all = fixed_grouped_run(profile::Name::fast, "all", "1", false, true, false);
    require(all.bound && all.resolution.fingerprint() == all.before && all.receipt.empty(), "explicit all is unchanged");
    // TURBO nests FAST: its profile default (the FAST cell) binds the same fixed image with a TURBO receipt.
    auto turbo = fixed_grouped_run(profile::Name::turbo, nullptr, "1", false, true, false);
    require(turbo.bound && mini::mini_cuda_fixed_grouped_moe(turbo.resolution) &&
                turbo.resolution.fingerprint() != turbo.before &&
                turbo.receipt.find(lp::kCudaFixedGroupedBf16DecodeIdentity) != std::string::npos &&
                turbo.receipt.find("CUDA TURBO") != std::string::npos,
            "TURBO default + switch: the entry holds all (the FAST image), the receipt names TURBO");
    require(Policy::bound(profile::Name::turbo, false, turbo.bound).cuda_fixed_grouped,
            "the TURBO bound fact is the policy's fixed-image fact");
    // The controls: STEP_MOE=0 (the plan binds "0") / explicit 0, width trials with 1, an explicit 1 in TURBO, TURBO 0,
    // EXACT, HIP and switch off keep their entry and fingerprint.
    const std::array controls{fixed_grouped_run(profile::Name::fast, "0", "1", false, true, false),
                              fixed_grouped_run(profile::Name::fast, "1", "1", true, true, false),
                              fixed_grouped_run(profile::Name::turbo, "1", "1", false, true, false),
                              fixed_grouped_run(profile::Name::turbo, "0", "1", false, true, false),
                              fixed_grouped_run(profile::Name::standard, nullptr, "1", false, true, false),
                              fixed_grouped_run(profile::Name::turbo, nullptr, "1", false, false, false),
                              fixed_grouped_run(profile::Name::fast, nullptr, "1", false, false, false),
                              fixed_grouped_run(profile::Name::fast, nullptr, "0", false, true, false),
                              fixed_grouped_run(profile::Name::turbo, nullptr, "0", false, true, false)};
    for (const auto& r : controls)
        require(!r.bound && !mini::mini_cuda_fixed_grouped_moe(r.resolution) && r.resolution.fingerprint() == r.before,
                "controls keep their entry");
    // A MoE route override (grouped decode flag) declines with a receipt.
    auto routed = fixed_grouped_run(profile::Name::fast, nullptr, "1", false, true, true);
    require(!routed.bound && routed.resolution.fingerprint() == routed.before &&
            routed.receipt.find("MoE override") != std::string::npos, "a route override declines with a receipt");
    // The command line keeps the rewritten entry (and only then): the same image as strix-serve.
    mini::mini_cli_decline_served_route(def.resolution, false, false, false, true);
    require(mini::mini_cuda_fixed_grouped_moe(def.resolution), "the command line keeps the switch's all");
    mini::mini_cli_decline_served_route(all.resolution, false, false, false, false);
    require(!mini::mini_cuda_fixed_grouped_moe(all.resolution), "without the switch the command line still declines all");
    strix::env_arms::set_env(Policy::cuda_fixed_grouped_control, switch_saved);
    strix::env_arms::set_env(Policy::width_trials_control, trials_saved);
}

// STRIX_CUDA_FAST_GROUPED_MOE unset: the FAST default is chosen once at startup from the served regime (admitted
// speculation, configured lanes), never from the live width; explicit settings keep their switch-off meaning, a set
// switch wins either way, and every rejected regime leaves the resolution and its fingerprint untouched.
void test_cuda_fixed_grouped_regime() {
    namespace lp = strix::lowprec;
    using Policy = strix::serve::ResidentArithmeticPolicy;
    using Mode = Policy::CudaFixedGroupedMode;
    const auto saved = [](const char* key) {
        const char* raw = std::getenv(key);
        return raw ? std::optional<std::string>(raw) : std::nullopt;
    };
    const auto switch_saved = saved(Policy::cuda_fixed_grouped_control);
    const auto trials_saved = saved(Policy::width_trials_control);
    strix::env_arms::set_env(Policy::width_trials_control, std::nullopt);
    // The pure rule and the switch text.
    static_assert(Policy::cuda_fixed_grouped_mode(nullptr) == Mode::regime);
    static_assert(Policy::cuda_fixed_grouped_mode("") == Mode::regime);
    static_assert(Policy::cuda_fixed_grouped_mode("1") == Mode::on);
    static_assert(Policy::cuda_fixed_grouped_mode("0") == Mode::off);
    static_assert(Policy::cuda_fixed_grouped_mode("yes") == Mode::off);
    // Measured crossovers by configured lanes: speculation on grouped at 1 lane and from 32 (C8 -10.6 % AB+BA keeps
    // 2..31 packed), speculation off from 32.
    static_assert(Policy::cuda_fixed_grouped_wins({.speculation = true, .lanes = 1U}));
    for (unsigned lanes : {2U, 4U, 8U, 16U, Policy::kCudaFixedGroupedSpeculation.min_lanes - 1U})
        require(!Policy::cuda_fixed_grouped_wins({.speculation = true, .lanes = lanes}) &&
                    Policy::cuda_fixed_grouped_reason({.speculation = true, .lanes = lanes}) == "spec-narrow",
                "speculation on, 2..31 configured lanes: packed R1 (the measured C8 loss)");
    static_assert(Policy::cuda_fixed_grouped_wins({.speculation = true, .lanes = 32U}));
    static_assert(Policy::cuda_fixed_grouped_wins({.speculation = true, .lanes = 64U}));
    static_assert(Policy::cuda_fixed_grouped_wins({.speculation = true, .lanes = 128U}));
    static_assert(Policy::cuda_fixed_grouped_reason({.speculation = true, .lanes = 1U}) == "spec-one-lane");
    static_assert(Policy::cuda_fixed_grouped_reason({.speculation = true, .lanes = 64U}) == "spec-wide");
    static_assert(!Policy::cuda_fixed_grouped_wins({.speculation = false, .lanes = 1U}));
    static_assert(!Policy::cuda_fixed_grouped_wins({.speculation = false, .lanes = 4U}));
    static_assert(!Policy::cuda_fixed_grouped_wins({.speculation = false, .lanes = 8U}));
    static_assert(!Policy::cuda_fixed_grouped_wins(
        {.speculation = false, .lanes = Policy::kCudaFixedGroupedPlain.min_lanes - 1U}));
    static_assert(Policy::cuda_fixed_grouped_wins({.speculation = false, .lanes = Policy::kCudaFixedGroupedPlain.min_lanes}));
    static_assert(Policy::cuda_fixed_grouped_wins({.speculation = false, .lanes = 128U}));
    static_assert(Policy::cuda_fixed_grouped_reason({.speculation = false, .lanes = 1U}) == "plain-narrow");
    static_assert(Policy::cuda_fixed_grouped_reason({.speculation = false, .lanes = 32U}) == "plain-wide");
    static_assert(Policy::cuda_fixed_grouped_requested(Mode::on, {.speculation = false, .lanes = 1U}));
    static_assert(!Policy::cuda_fixed_grouped_requested(Mode::off, {.speculation = true, .lanes = 128U}));

    const Policy::ServedMoeRegime spec_c1{.speculation = true, .lanes = 1U};
    const Policy::ServedMoeRegime plain_c4{.speculation = false, .lanes = 4U};
    const Policy::ServedMoeRegime plain_c64{.speculation = false, .lanes = 64U};
    // Unset + winning regime: the FAST default binds the fixed image, a receipt names the regime and the image.
    for (const auto& regime : {spec_c1, plain_c64}) {
        auto r = fixed_grouped_run(profile::Name::fast, nullptr, nullptr, false, true, false, regime);
        require(r.bound && mini::mini_cuda_fixed_grouped_moe(r.resolution) && r.resolution.fingerprint() != r.before &&
                    r.receipt.find("strix-cuda-grouped-moe/v1 mode=regime") != std::string::npos &&
                    r.receipt.find(lp::kCudaFixedGroupedBf16DecodeIdentity) != std::string::npos &&
                    (r.receipt.find("reason=spec-one-lane") != std::string::npos ||
                     r.receipt.find("reason=plain-wide") != std::string::npos),
                "unset switch, winning regime: the FAST default binds the fixed image with a receipt");
        require(Policy::bound(profile::Name::fast, false, r.bound).cuda_fixed_grouped,
                "the bound fact is the policy's fixed-image fact (dense bands then decline)");
    }
    // TURBO nests FAST: the zero-flag TURBO default takes the same regime rule and the same fixed image (it served
    // packed R1 with EXACT ids before: RTX receipts 12-04, TURBO 164/288/317 vs FAST 232/403/465 at C8/C32/C64).
    for (const auto& regime : {spec_c1, plain_c64}) {
        auto r = fixed_grouped_run(profile::Name::turbo, nullptr, nullptr, false, true, false, regime);
        require(r.bound && mini::mini_cuda_fixed_grouped_moe(r.resolution) && r.resolution.fingerprint() != r.before &&
                    r.receipt.find("strix-cuda-grouped-moe/v1 mode=regime") != std::string::npos &&
                    r.receipt.find(lp::kCudaFixedGroupedBf16DecodeIdentity) != std::string::npos,
                "unset switch, winning regime: the TURBO default binds the FAST fixed image with a receipt");
        const auto policy = Policy::bound(profile::Name::turbo, false, r.bound);
        require(policy.cuda_fixed_grouped && policy.cuda_fixed_family() && !policy.width_dependent_mixed_kind() &&
                    policy.mixed_kind(strix::serve::ResidentAppendKind::decode) ==
                        strix::serve::ResidentAppendKind::verify,
                "TURBO binds the FAST fixed mixed-pass kind with the fixed image (ids independent of live width)");
    }
    auto turbo_lose = fixed_grouped_run(profile::Name::turbo, nullptr, nullptr, false, true, false, plain_c4);
    require(!turbo_lose.bound && turbo_lose.resolution.fingerprint() == turbo_lose.before &&
                turbo_lose.receipt.find("choice=packed-r1") != std::string::npos,
            "TURBO losing regime: packed R1 as FAST, fingerprint unchanged");
    // Unset + losing regime: packed R1, the resolution and fingerprint unchanged, the receipt says packed-r1 and why.
    const Policy::ServedMoeRegime spec_c8{.speculation = true, .lanes = 8U};
    for (const auto& [regime, reason] : {std::pair{plain_c4, "reason=plain-narrow"}, std::pair{spec_c8, "reason=spec-narrow"}}) {
        auto lose = fixed_grouped_run(profile::Name::fast, nullptr, nullptr, false, true, false, regime);
        require(!lose.bound && !mini::mini_cuda_fixed_grouped_moe(lose.resolution) &&
                    lose.resolution.fingerprint() == lose.before &&
                    lose.receipt.find("choice=packed-r1") != std::string::npos &&
                    lose.receipt.find(reason) != std::string::npos &&
                    lose.receipt.find("rule=speculation:1|>=32,plain:>=32") != std::string::npos,
                "unset switch, losing regime: packed R1, fingerprint unchanged, receipt names the reason");
        require(!Policy::bound(profile::Name::fast, false, lose.bound).cuda_fixed_grouped, "losing regime: no fixed fact");
    }
    // A set switch wins over the regime in both directions.
    auto forced_on = fixed_grouped_run(profile::Name::fast, nullptr, "1", false, true, false, plain_c4);
    require(forced_on.bound && mini::mini_cuda_fixed_grouped_moe(forced_on.resolution) &&
                forced_on.receipt.find("mode=forced-on") != std::string::npos &&
                forced_on.receipt.find("reason=switch") != std::string::npos,
            "switch 1 binds in a losing regime");
    auto forced_off = fixed_grouped_run(profile::Name::fast, nullptr, "0", false, true, false, spec_c1);
    require(!forced_off.bound && forced_off.resolution.fingerprint() == forced_off.before &&
                forced_off.receipt.find("mode=forced-off") != std::string::npos,
            "switch 0 keeps packed in a winning regime");
    // Explicit settings keep their switch-off meaning under the regime: 1 (33-row form) and 0 unchanged, all stays all
    // without the policy fact (the command line still declines it).
    for (const char* text : {"1", "0"}) {
        auto r = fixed_grouped_run(profile::Name::fast, text, nullptr, false, true, false, spec_c1);
        require(!r.bound && r.resolution.fingerprint() == r.before && r.receipt.empty(),
                "explicit settings are not rebound by the regime");
    }
    auto all = fixed_grouped_run(profile::Name::fast, "all", nullptr, false, true, false, spec_c1);
    require(!all.bound && all.resolution.fingerprint() == all.before && all.receipt.empty(),
            "explicit all under the regime: unchanged, no policy fact");
    // EXACT and HIP (FAST or TURBO) never bind, whatever the regime; no receipt. TURBO on CUDA binds as FAST (above).
    const std::array others{fixed_grouped_run(profile::Name::standard, nullptr, nullptr, false, true, false, spec_c1),
                            fixed_grouped_run(profile::Name::turbo, nullptr, nullptr, false, false, false, plain_c64),
                            fixed_grouped_run(profile::Name::fast, nullptr, nullptr, false, false, false, spec_c1)};
    for (const auto& r : others)
        require(!r.bound && r.resolution.fingerprint() == r.before && r.receipt.empty(),
                "EXACT / HIP: the regime binds nothing");
    // A MoE route override still declines with its receipt.
    auto routed = fixed_grouped_run(profile::Name::fast, nullptr, nullptr, false, true, true, spec_c1);
    require(!routed.bound && routed.resolution.fingerprint() == routed.before &&
                routed.receipt.find("MoE override") != std::string::npos,
            "route override declines under the regime");
    strix::env_arms::set_env(Policy::cuda_fixed_grouped_control, switch_saved);
    strix::env_arms::set_env(Policy::width_trials_control, trials_saved);
}

// The row-width fixture (host half; the device bit half is grouped_tall_cuda plus the ticket's lone-vs-batched
// cells): at 1/8/16/17/32/33/64 live rows, NVFP4 and MXFP8, padded to the graph width, the fixed image binds the same
// MoE program for decode and verify, a prompt chunk (one row included) never takes packed R1 once grouped prefill is
// kept, and the dense tensor band declines (no 32/33 switch).
void test_fixed_grouped_row_widths() {
    namespace lp = strix::lowprec;
    using Policy = strix::serve::ResidentArithmeticPolicy;
    using enum strix::weight::microscaled::MatrixFormat;
    const auto fast_on = Policy::served(profile::Name::fast, false, false, true);
    const auto bound = lp::expert_batch_decode_capability(lp::capabilities(lp::Device::sm_120), true);
    constexpr std::array widths{1U, 8U, 16U, 17U, 32U, 33U, 64U};
    for (const unsigned rows : widths) {
        for (const unsigned padded : {rows, (rows + 7U) / 8U * 8U, (rows + 15U) / 16U * 16U, 64U}) {
            for (const auto format : {nvfp4, mxfp8}) {
                require(bound.admits_target(rows, format, true, false) && bound.admits_target(padded, format, true, false) &&
                        bound.admits_target(rows, format, false, false) && bound.admits_target(padded, format, false, false),
                        "fixed image: live and padded widths bind the same program");
            }
        }
        // Prompt rows with grouped prefill kept: the tile at every chunk width (the one-row tail included).
        require(!mini::mini_resident_chunk_route(mini::MiniAppendKind::prefill, rows, true, false, false, true).packed_moe,
                "kept grouped prefill: no packed R1 prompt row");
    }
    require(mini::mini_resident_chunk_route(mini::MiniAppendKind::prefill, 1U, true, false, false, false).packed_moe,
            "the incumbent one-row prefill tail stays packed R1 without the fixed image");
    std::ostringstream out;
    for (const auto band : {strix::serve::ResidentCudaDenseBand::all, strix::serve::ResidentCudaDenseBand::wide,
                            strix::serve::ResidentCudaDenseBand::rows33_to64}) {
        strix::serve::ResidentDensePolicy dense{};
        dense.cuda_band = band;
        dense.bind_arithmetic(fast_on, out);
        for (const unsigned rows : widths) require(!dense.prefers_cuda_tensor(rows), "fixed FAST: the dense band declines");
        strix::serve::ResidentDensePolicy incumbent{};
        incumbent.cuda_band = band;
        incumbent.bind_arithmetic(Policy::served(profile::Name::fast, false), out);
        require(incumbent.prefers_cuda_tensor(33U), "switch off: the explicit band is unchanged");
    }
}

// Check the shared width policy and the serving profile that exposes it.
void test_wide_expert_batch_decode() {
    namespace lp = strix::lowprec;
    using enum strix::weight::microscaled::MatrixFormat;
    const auto capability = lp::expert_batch_decode_capability(lp::capabilities(lp::Device::sm_120));
    require(!capability.admits(32U, nvfp4) && capability.admits(33U, nvfp4) &&
            capability.admits(strix::exec::kCohortTableMaxRows, mxfp8) &&
            !capability.admits(strix::exec::kCohortTableMaxRows + 1U, mxfp8) && !capability.admits(64U, sp3),
            "grouped BF16 decode only admits the implemented widths and weight storage");
    for (const auto device : {lp::Device::rdna3, lp::Device::gfx1151}) {
        const auto hip = lp::expert_batch_decode_capability(lp::capabilities(device));
        require(!hip.shares_prefill_program() && hip.identity() == lp::kHipGroupedBf16DecodeIdentity,
                "HIP selects grouped BF16 v2 for the separate target program");
        for (const unsigned rows : {0U, 1U, 2U, 7U, 8U, 9U, 16U, 32U, 64U, strix::exec::kCohortTableMaxRows,
                                    strix::exec::kCohortTableMaxRows + 1U}) {
            const bool grouped = rows > 0U && rows <= strix::exec::kCohortTableMaxRows;
            require(hip.admits(rows, nvfp4) == grouped && hip.admits(rows, mxfp8) == grouped &&
                    !hip.admits(rows, affine4), "HIP selects grouped BF16 at all supported physical widths");
            require(hip.admits_target(rows, true, false) == grouped &&
                    hip.admits_target(rows, false, false) == grouped && !hip.admits_target(rows, false, true),
                    "HIP binds decode, verify and commit to the same target program");
        }
    }
    const lp::ExpertBatchDecodeCapability off{};
    require(!off.admits_target(1U, true, false) && !off.admits_target(8U, false, false) &&
            off.shares_prefill_program(), "off leaves the packed target available");
    require(capability.uses_target_phase(true, false) && !capability.uses_target_phase(false, false) &&
            capability.shares_prefill_program() && capability.identity() == lp::kGroupedBf16DecodeIdentity,
            "CUDA retains its existing candidate phase and identity");
    const auto cuda = lp::capabilities(lp::Device::sm_120);
    const auto fixed = lp::expert_batch_decode_capability(cuda, true);
    for (const auto rows : {1U, 17U, 32U, 33U, 64U, 65U, strix::exec::kCohortTableMaxRows})
        require(fixed.admits(rows, nvfp4) && fixed.admits(rows, mxfp8), "fixed grouped MoE covers decode and verify widths");
    require(fixed.identity() == lp::kCudaFixedGroupedBf16DecodeIdentity && !fixed.shares_prefill_program() &&
            fixed.admits_target(1U, nvfp4, true, false) && fixed.admits_target(64U, mxfp8, false, false) &&
            !fixed.admits_target(32U, nvfp4, true, true) && !fixed.admits(0U, nvfp4) && !fixed.admits(64U, sp3) &&
            !lp::expert_batch_decode_capability(lp::capabilities(lp::Device::gfx1151), true).admits(64U, mxfp8),
            "fixed grouped MoE never selects prompt or a foreign backend");
    std::ostringstream diagnostics;
    const auto fast = strix::serve::ResidentArithmeticPolicy::served(profile::Name::fast, false);
    require(fast.bind_expert_batch_decode(capability, mini::kMiniWideGroupedMoe, diagnostics).min_rows == 0U &&
            fast.bind_expert_batch_decode(fixed, mini::kMiniWideGroupedMoe, diagnostics).min_rows == 1U,
            "CUDA FAST admits the all-target policy and still declines the width-dependent trial");
    require(!lp::expert_batch_decode_capability(lp::capabilities(lp::Device::sm_90)).admits(64U, nvfp4),
            "unbound grouped decode devices decline the candidate");
    const auto reg = lp::hip_register_decode_capability("gfx1151:xnack-");
    require(reg.register_wmma && !reg.shares_prefill_program() && reg.identity() == lp::kHipGroupedBf16DecodeIdentity &&
            reg.admits_target(1U, true, false) &&
            reg.admits(1U, nvfp4) && reg.admits(2U, mxfp8) &&
            reg.admits(17U, nvfp4) && reg.admits(64U, mxfp8) && !reg.admits(0U, nvfp4) &&
            !reg.admits(64U, sp3) && !lp::hip_register_decode_capability("gfx1150").register_wmma,
            "register WMMA admits supported formats at target and verify widths on gfx1151");
    // Decode WMMA window mode: FAST default through its startup row (HIP gfx1151), plain TURBO inherits it, EXACT and
    // every other device keep the lane flash ("0"); an explicit switch value is what the resolution reports.
    for (const auto name : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        auto args = inputs(name);
        require(mini::mini_hip_decode_wmma_unset(profile::resolve(mini::kMiniProfile, args)) == "0",
                "decode WMMA: before the device is bound the cell stays at the lane flash");
        args.backend = "hip";
        args.startup_device = "gfx1151";
        const auto hip = profile::resolve(mini::kMiniProfile, args);
        const std::string_view want = name == profile::Name::standard ? "0" : "window";
        require(mini::mini_hip_decode_wmma_unset(hip) == want,
                "decode WMMA: FAST window on gfx1151 (gate v2 + startup row), TURBO inherits, EXACT off");
        args.startup_device = "gfx1150";
        require(mini::mini_hip_decode_wmma_unset(profile::resolve(mini::kMiniProfile, args)) == "0",
                "decode WMMA: another HIP device keeps the lane flash");
        args.startup_device = "gfx1151";
        args.env = [](const char* key) -> const char* {
            return std::strcmp(key, "STRIX_HIP_DECODE_WMMA") == 0 ? "1" : nullptr;
        };
        if (name == profile::Name::turbo)
            require(mini::mini_hip_decode_wmma_unset(profile::resolve(mini::kMiniProfile, args)) == "1",
                    "decode WMMA: an explicit legacy 1 (turbo-wide preset member) wins over the inherited window");
    }
    for (const auto name : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        auto args = inputs(name);
        auto baseline = profile::resolve(mini::kMiniProfile, args);
        require(!mini::mini_wide_grouped_moe(baseline),
                "wide grouped MoE: outside the measured startup scope (no HIP gfx1151) the column stays pending");
        args.backend = "hip";
        args.startup_device = "gfx1151";
        const auto hip = profile::resolve(mini::kMiniProfile, args);
        const auto* entry = hip.find(mini::kMiniWideGroupedMoe);
        require(entry != nullptr && mini::mini_wide_grouped_moe(hip) == (name != profile::Name::standard),
                "wide grouped MoE: FAST default on (gate v2 WM + startup row, HIP gfx1151), TURBO inherits, EXACT off");
        std::printf("strix-profile-receipt %s %s=%s effective=%d\n", profile::name(name),
                    std::string(mini::kMiniWideGroupedMoe).c_str(), entry->value.c_str(),
                    mini::mini_wide_grouped_moe(hip) ? 1 : 0);
        args.startup_device = "gfx1150";
        require(!mini::mini_wide_grouped_moe(profile::resolve(mini::kMiniProfile, args)),
                "wide grouped MoE: another HIP device keeps the tier below");
        {
            // CLI = server: a native HIP command line keeps the FAST default; any other command line declines it.
            auto hip_cli = hip;
            mini::mini_cli_decline_served_route(hip_cli, false, false, true);
            require(mini::mini_wide_grouped_moe(hip_cli) == (name != profile::Name::standard),
                    "HIP command line keeps the grouped MoE FAST default");
            auto other_cli = baseline;
            mini::mini_cli_decline_served_route(other_cli);
            require(!mini::mini_wide_grouped_moe(other_cli), "non-HIP command line declines grouped MoE");
        }
        args.env = [](const char* key) -> const char* {
            return std::strcmp(key, "STRIX_INK_WIDE_GROUPED_MOE") == 0 ? "1" : nullptr;
        };
        bool admitted = false;
        try {
            admitted = mini::mini_wide_grouped_moe(profile::resolve(mini::kMiniProfile, args));
        } catch (const std::invalid_argument&) {
            require(name == profile::Name::standard, "FAST and TURBO expose the candidate for qualification");
        }
        require(admitted == (name != profile::Name::standard), "EXACT cannot select grouped MoE by the candidate switch");
        args.env = [](const char* key) -> const char* {
            return std::strcmp(key, "STRIX_INK_WIDE_GROUPED_MOE") == 0 ? "wmma" : nullptr;
        };
        bool register_admitted = false;
        try {
            const auto register_arm = profile::resolve(mini::kMiniProfile, args);
            register_admitted = mini::mini_hip_register_grouped_moe(register_arm);
            require(register_arm.fingerprint() != baseline.fingerprint(),
                    "register WMMA has a distinct decode fingerprint");
        } catch (const std::invalid_argument&) {
            require(name == profile::Name::standard, "FAST and TURBO expose register WMMA for qualification");
        }
        require(register_admitted == (name != profile::Name::standard), "EXACT excludes register WMMA");
        args.env = [](const char* key) -> const char* {
            return std::strcmp(key, "STRIX_INK_WIDE_GROUPED_MOE") == 0 ? "all" : nullptr;
        };
        bool fixed_admitted = false;
        try {
            fixed_admitted = mini::mini_cuda_fixed_grouped_moe(profile::resolve(mini::kMiniProfile, args));
        } catch (const std::invalid_argument&) {
            require(name == profile::Name::standard, "FAST and TURBO expose fixed grouped CUDA MoE");
        }
        require(fixed_admitted == (name != profile::Name::standard), "EXACT excludes fixed grouped CUDA MoE");
    }
}

void test_row() {
    require(mini::kMiniProfile.table.size() == mini::kMiniLevers.size(), "Inkling lever table bound to the engine");
    require(mini::kMiniProfile.table.size() == 50U, "Inkling profile rows (50, incl. the K-split router and the prefill MoE wide tile)");
    require(mini::kMiniLevers[10].name == mini::kMiniVisionRecipe, "image recipe sits before the block-candidate row");
    require(mini::kMiniLevers[11].name == strix::spec::kBlockDraftLever.name &&
                mini::kMiniLevers[12].name == strix::weight::kAttentionHeadSP4Lever.name &&
                mini::kMiniLevers[13].name == strix::weight::kAttentionHeadSP3Lever.name &&
                mini::kMiniLevers[14].name == strix::weight::kAttentionHeadSP2Lever.name &&
                mini::kMiniLevers[15].name == strix::weight::kLowBitFoldedScaleLever.name &&
                mini::kMiniLevers[16].name == strix::weight::kLowBitRowsSelectLever.name,
            "existing block row retains its slot and StrixPack and both low-bit candidates are bound");
    require(mini::kMiniLevers[17].name == strix::weight::kCudaW6PostScaleLever.name &&
                mini::kMiniLevers[18].name == mini::kMiniLowBitHead,
            "the CUDA W6 post-scale row follows rows-select, then the SP4 fixed-table head row");
    const auto split_row = std::ranges::find_if(mini::kMiniLevers, [](const profile::Lever& lever) {
        return lever.name == mini::kMiniDecodeSplit;
    });
    require(split_row != mini::kMiniLevers.end(), "the CUDA decode split row is bound");
    const auto& split = *split_row;
    require(split.kind == profile::Kind::bit_changing &&
                !split.ready[0] && split.ready[1] && !split.ready[2] && split.ready[3] && split.builtin == "0",
            "the CUDA decode split row: bit-changing, ready in FAST and TURBO only, builtin off");
    const auto sp4 = std::ranges::find_if(mini::kMiniLevers, [](const profile::Lever& lever) {
        return lever.name == mini::kMiniCudaSp4;
    });
    const bool receipted = !mini::kMiniCudaSp4Bands.empty();
    require(sp4 != mini::kMiniLevers.end() && sp4->kind == profile::Kind::bit_changing &&
                sp4->builtin == "0" && sp4->off == "0" && !sp4->ready[0] && !sp4->ready[2] &&
                sp4->ready[1] == receipted && sp4->ready[3] == receipted,
            "CUDA SP4 is off by default and requires a receipt for FAST and TURBO readiness");
    require(std::ranges::any_of(mini::kMiniLevers, [](const auto& lever) { return lever.name == mini::kMiniRoutePrune; }),
            "the route-prune candidate is bound to the engine");
    // The speculation row: exact, builtin auto (the default of every tier, legacy identity), off explicit.
    const auto speculation = std::ranges::find_if(mini::kMiniLevers, [](const profile::Lever& lever) {
        return lever.name == mini::kMiniSpeculation;
    });
    require(speculation != mini::kMiniLevers.end() && speculation->kind == profile::Kind::exact &&
                speculation->builtin == "auto" && speculation->off == "off" &&
                std::ranges::all_of(speculation->value, [](std::string_view v) { return v.empty(); }),
            "speculation row: exact, auto by default (builtin), off explicit");
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        mini::MiniWeightOptions options;
        options.tier = inputs(tier);
        const auto incumbent = mini::resolve_mini_profile(options, true);
        require(mini::mini_speculation(incumbent), "speculation resolves auto (the builtin)");
        options.tier = inputs(tier);
        options.tier.env = [](const char* key) -> const char* {
            return std::strcmp(key, "STRIX_INK_SPECULATION") == 0 ? "off" : nullptr;
        };
        const auto selected = mini::resolve_mini_profile(options, true);
        require(!mini::mini_speculation(selected) && selected.fingerprint() != incumbent.fingerprint(),
                "STRIX_INK_SPECULATION=off switches speculation off under its own identity, in every tier");
    }
    const auto& lever = mini::kMiniProfile.table.front();
    require(lever.name == mini::kMiniMoeW4a4 && lever.name == "inkling2-mini-moe-w4a4@1", "w4a4 identity");
    require(lever.env == "STRIX_INK_MOE_W4A4" && lever.off == "0" && lever.builtin == "0", "w4a4 off switch");
    require(lever.kind == profile::Kind::bit_changing, "bit-changing lever");
    require(lever.value[0].empty() && lever.value[1] == "r2" && lever.value[3].empty(),
            "exact off, fast r2, turbo inherits r2 (iu4 failed the TURBO gate v2 bar)");
    for (std::size_t column = 0; column < profile::kProfileColumns; ++column)
        require(lever.ready[column] == (column == 1U || column == 3U) && !lever.provisional[column],
                "fast r2 is ready in its promotion band; turbo reads the fast cell");
    require(profile::declared_identity(lever.identity, "r2") == strix::moe_core::grouped_w4a4::identity(
                strix::moe_core::grouped_w4a4::Activations::nvfp4_r2),
            "the FAST cell is identified by its activation class");
    require(profile::ladder_defect(mini::kMiniProfile).empty(), "Inkling ladder rows are well formed");
    require(lever.runnable[1] && lever.runnable[3] && !lever.runnable[0], "fast/turbo columns runnable");
}

void test_prompt_fp8_resolution() {
    using A = strix::moe_core::grouped_w4a4::Activations;
    const auto& lever = *std::ranges::find(mini::kMiniLevers, mini::kMiniPromptFp8, &profile::Lever::name);
    require(lever.name == mini::kMiniPromptFp8 && lever.builtin == "0" &&
                std::ranges::none_of(lever.ready, [](bool ready) { return ready; }),
            "FP8 prompt candidate defaults off until a gate and receipt qualify it");
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        auto in = inputs(tier);
        const auto incumbent = profile::resolve(mini::kMiniProfile, in);
        in.env = [](const char* key) -> const char* {
            return std::strcmp(key, "STRIX_INK_PREFILL_FP8") == 0 ? "0" : nullptr;
        };
        require(profile::resolve(mini::kMiniProfile, in).fingerprint() == incumbent.fingerprint(),
                "explicit off preserves the incumbent profile fingerprint");
        in.env = [](const char* key) -> const char* {
            return std::strcmp(key, "STRIX_INK_PREFILL_FP8") == 0 ? "1" : nullptr;
        };
        bool refused = false;
        try {
            const auto candidate = profile::resolve(mini::kMiniProfile, in);
            require(mini::admit_mini_moe_w4a4(candidate, "cuda") == A::mxfp8, "FP8 selects the grouped W8A8 trait");
            require(candidate.qualification() == "unqualified: " + std::string(mini::kMiniPromptFp8) &&
                        candidate.fingerprint() != incumbent.fingerprint(),
                    "explicit FP8 selection carries an unqualified numerical identity");
            bool hip_refused = false;
            try {
                static_cast<void>(mini::admit_mini_moe_w4a4(candidate, "hip"));
            } catch (const std::invalid_argument&) {
                hip_refused = true;
            }
            require(hip_refused, "HIP declines the sm120 prompt FP8 candidate");
            in.env = [](const char* key) -> const char* {
                if (std::strcmp(key, "STRIX_INK_PREFILL_FP8") == 0) return "1";
                return std::strcmp(key, "STRIX_INK_MOE_W4A4") == 0 ? "r2" : nullptr;
            };
            require(mini::mini_moe_w4a4_class(profile::resolve(mini::kMiniProfile, in)) == A::mxfp8_r2,
                    "FP8 preserves the r2 class on NVFP4 layers");
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        require(refused == (tier == profile::Name::standard), "EXACT refuses the FP8 prompt candidate");
    }
}

// Exact and default fast/turbo keep the BF16 tile; an explicit STRIX_INK_MOE_W4A4=1 opts in (receipt unqualified);
// 0 is the off switch; malformed values are refused by the engine resolver.
void test_resolution() {
    const auto exact = profile::resolve(mini::kMiniProfile, inputs(profile::Name::standard));
    require(!mini::mini_moe_w4a4(exact), "exact keeps the BF16 expert tile");
    require(exact.find(mini::kMiniMoeW4a4) != nullptr, "exact resolution carries the row");
    require(exact.qualification() == "qualified", "exact receipt");
    const profile::Engine legacy = legacy_engine();
    // The EXACT defaults (projected bias, screened head, prepared round fold, verify rows) are non-builtin effective values, so the
    // default fingerprint mixes them; with all explicitly 0 (their builtins, which the fingerprint omits) it is the legacy one.
    auto incumbent_inputs = inputs(profile::Name::standard);
    incumbent_inputs.env = [](const char* key) -> const char* {
        return std::strcmp(key, "STRIX_INK_ATTN_PROJECTED_BIAS") == 0 || std::strcmp(key, "STRIX_INK_SCREENED_HEAD") == 0 ||
                       std::strcmp(key, "STRIX_INK_PREPARED_ROUND_FOLD") == 0 || std::strcmp(key, "STRIX_INK_VERIFY_ROWS") == 0
                   ? "0" : nullptr;
    };
    require(profile::resolve(mini::kMiniProfile, incumbent_inputs).fingerprint() ==
                profile::resolve(legacy, inputs(profile::Name::standard)).fingerprint(),
            "exact identity unchanged by the additive rows with the EXACT defaults switched off");
    require(exact.fingerprint() != profile::resolve(legacy, inputs(profile::Name::standard)).fingerprint(),
            "the EXACT defaults are a distinct run identity from the legacy one");
    const auto exact_image = profile::resolve(mini::kMiniProfile, inputs(profile::Name::standard, nullptr, "1"));
    const auto exact_fold = profile::resolve(mini::kMiniProfile, inputs(profile::Name::standard, nullptr, nullptr, "0"));
    require(exact.fingerprint() != exact_image.fingerprint(), "the selected down image is part of the run identity");
    require(exact.fingerprint() != exact_fold.fingerprint(), "the switched-off round fold is part of the run identity");
    require(exact_image.fingerprint() != exact_fold.fingerprint(), "the two levers are distinct identities");

    mini::MiniWeightOptions options;
    for (const auto tier : {profile::Name::fast, profile::Name::turbo}) {
        const auto pending = profile::resolve(mini::kMiniProfile, inputs(tier));
        require(pending.find(mini::kMiniMoeW4a4) != nullptr, "fast/turbo resolution carries the row");
        require(!mini::mini_moe_w4a4(pending), "outside a measured band the BF16 expert tile runs by default");
        options.tier = inputs(tier, "1");
        const auto opted = mini::resolve_mini_profile(options, true);
        require(mini::mini_moe_w4a4(opted), "explicit opt-in runs W4A4");
        require(opted.find(mini::kMiniMoeW4a4)->status == profile::Status::explicit_env, "explicit status");
        require(opted.qualification() == "unqualified: " + std::string(mini::kMiniMoeW4a4),
                "explicit opt-in is unqualified");
        options.tier = inputs(tier, "0");
        require(!mini::mini_moe_w4a4(mini::resolve_mini_profile(options, true)), "off switch");
        using A = strix::moe_core::grouped_w4a4::Activations;
        for (const auto& [value, expected] : {std::pair<const char*, A>{"1", A::nvfp4},
                                              {"mse", A::nvfp4_mse},
                                              {"mse-gate-up", A::nvfp4_mse_gate_up},
                                              {"mse-r2-gate-up", A::nvfp4_mse_r2_gate_up},
                                              {"mse-r2", A::nvfp4_mse_r2},
                                              {"r2", A::nvfp4_r2},
                                              {"iu4", A::iu4_rot}}) {
            options.tier = inputs(tier, value);
            require(mini::mini_moe_w4a4_class(mini::resolve_mini_profile(options, true)) == expected,
                    "lever value selects the shared activation class");
            require(mini::mini_moe_w4a4(mini::resolve_mini_profile(options, true)), "candidate values select a class");
            // Backend admission (CLI, gate, step program, server): CUDA runs the class; HIP refuses it instead of
            // running the BF16 tile under the class's name.
            const auto resolved = mini::resolve_mini_profile(options, true);
            // The rotated integer class is the HIP class, the NVFP4 classes are CUDA classes.
            const bool rotated = expected == A::iu4_rot;
            const char* runs = rotated ? "hip" : "cuda";
            const char* refuses = rotated ? "cuda" : "hip";
            require(mini::admit_mini_moe_w4a4(resolved, runs) == expected, "the class's backend admits it");
            bool refused_here = false;
            try {
                static_cast<void>(mini::admit_mini_moe_w4a4(resolved, refuses));
            } catch (const std::invalid_argument& error) {
                refused_here = std::string(error.what()).find(strix::moe_core::grouped_w4a4::identity(expected)) !=
                               std::string::npos;
            }
            require(refused_here, "the other backend refuses a selected class and names it");
        }
        options.tier = inputs(tier, "0");
        require(mini::admit_mini_moe_w4a4(mini::resolve_mini_profile(options, true), "hip") == A::bf16,
                "HIP admits the off switch");
        options.tier = inputs(tier);
        require(mini::admit_mini_moe_w4a4(mini::resolve_mini_profile(options, true), "hip") == A::bf16,
                "HIP admits the pending default (BF16 tile)");
    }
    bool refused = false;
    try {
        options.tier = inputs(profile::Name::fast, "yes");
        static_cast<void>(mini::resolve_mini_profile(options, true));
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "malformed W4A4 switch must be refused");
}

// TURBO carries no iu4 cell (it failed the TURBO gate v2 bar on held-out decode, ink_gate2): every tier keeps the BF16
// tile on gfx1151 at every prompt size; explicit switches run as set.
void test_ladder() {
    using A = strix::moe_core::grouped_w4a4::Activations;
    mini::MiniWeightOptions options;
    // The execution every entry point spells for the timing rows (mini_ladder_execution): device product, resident
    // context capacity, prefill chunk. The band receipts bind to it per run (LadderRow::band_bound).
    // The host test names the HIP backend: the class is admitted per backend (the build's own backend is CUDA here).
    const mini::MiniPromptExecution known{"gfx1151|product|cu40|mem", 65536U, 128U, "hip"};
    const auto prompt = [&](profile::Name tier, const char* device, std::uint64_t tokens, const char* value = nullptr,
                            const mini::MiniPromptExecution& run = {"gfx1151|product|cu40|mem", 65536U, 128U, "hip"}) {
        options.tier = inputs(tier, value);
        return mini::mini_prompt_moe(options, device, tokens, false, nullptr, run);
    };
    for (const std::uint64_t tokens : {1143ULL, 1148ULL, 2048ULL, 4096ULL, 4306ULL, 4307ULL, 4309ULL,
                                      8192ULL, 8236ULL, 8237ULL, 32758ULL, 32760ULL, 35170ULL})
        require(prompt(profile::Name::turbo, "gfx1151", tokens) == A::bf16, "TURBO prefill keeps the BF16 tile (no iu4 cell)");
    for (const std::uint64_t tokens : {0ULL, 1ULL, 128ULL, 512ULL, 1024ULL, 1142ULL, 35171ULL, 59258ULL, 131072ULL})
        require(prompt(profile::Name::turbo, "gfx1151", tokens) == A::bf16, "unmeasured prompt sizes keep the BF16 tile");
    const mini::MiniPromptExecution cuda{"sm_120|product|cu188|mem", 65536U, 8192U, "cuda"};
    for (const std::uint64_t tokens : {128ULL, 512ULL, 1024ULL, 2048ULL, 4096ULL}) {
        require(prompt(profile::Name::fast, "gfx1151", tokens) == A::bf16, "HIP FAST short prefill keeps BF16 experts");
        require(prompt(profile::Name::fast, "sm_120", tokens, nullptr, cuda) == A::bf16,
                "CUDA short prefill is below the W4A4 promotion band");
    }
    require(prompt(profile::Name::turbo, "sm_120", 8236U) == A::bf16, "other devices keep the BF16 tile");
    require(prompt(profile::Name::turbo, "", 8236U) == A::bf16, "an unknown device keeps the BF16 tile");
    require(prompt(profile::Name::fast, "gfx1151", 8236U) == A::bf16, "FAST keeps the BF16 tile");
    require(prompt(profile::Name::standard, "gfx1151", 8236U) == A::bf16, "EXACT keeps the BF16 tile");
    require(prompt(profile::Name::turbo, "gfx1151", 8236U, "0") == A::bf16, "off switch wins in TURBO");
    require(prompt(profile::Name::fast, "gfx1151", 2048U, "iu4") == A::iu4_rot, "explicit iu4 runs as set");
    // The rows are band receipts bound to the run's own execution: an execution that is not known decides nothing.
    for (const auto& unknown : {mini::MiniPromptExecution{"", 0U, 0U, "hip"},
                                mini::MiniPromptExecution{"gfx1151|product", 65536U, 0U, "hip"},
                                mini::MiniPromptExecution{"", 65536U, 128U, "hip"}})
        require(prompt(profile::Name::turbo, "gfx1151", 8236U, nullptr, unknown) == A::bf16,
                "an unknown execution keeps the BF16 tile");
    require(!mini::mini_ladder_execution(known, 8236U).empty() && mini::mini_ladder_execution({"", 0U, 0U, "hip"}, 8236U).empty(),
            "the execution spelling needs the device product and the chunk");
    require(mini::mini_ladder_execution(known, 8236U) != mini::mini_ladder_execution(known, 8237U),
            "the execution spells the prompt");
    for (const auto& row : mini::kMiniProfile.ladder)
        require((!row.startup_backends.empty() || (row.band_bound && (row.over.empty() || !row.promotion.empty()))) &&
                    !row.incumbent && row.joint.empty(),
                "Inkling timing rows bind a request band or a startup scope");

    profile::Resolution receipt;
    options.tier = inputs(profile::Name::turbo);
    static_cast<void>(mini::mini_prompt_moe(options, "gfx1151", 8236U, false, &receipt, known));
    const auto* entry = receipt.find(mini::kMiniMoeW4a4);
    require(entry != nullptr && entry->value != "iu4", "TURBO resolves no iu4 cell");
    auto decode = inputs(profile::Name::turbo);
    decode.regime = {profile::Phase::decode, 8236U, 1, "gfx1151"};
    require(mini::mini_moe_w4a4_class(profile::resolve(mini::kMiniProfile, decode)) == A::bf16, "decode keeps the BF16 tile");

    options.tier = inputs(profile::Name::turbo);
    require(!mini::mini_prompt_moe_may_select(options, "gfx1151", A::iu4_rot, known), "a TURBO gfx1151 load builds no iu4 images");
    require(!mini::mini_prompt_moe_may_select(options, "gfx1151", A::iu4_rot), "an unknown execution builds none");
    require(!mini::mini_prompt_moe_may_select(options, "sm_120", A::iu4_rot, known), "a TURBO load elsewhere builds none");
    options.tier = inputs(profile::Name::fast);
    require(!mini::mini_prompt_moe_may_select(options, "gfx1151", A::iu4_rot, known), "a FAST load builds none");
    options.tier = inputs(profile::Name::fast, "iu4");
    require(mini::mini_prompt_moe_may_select(options, "sm_120", A::iu4_rot, known), "an explicit iu4 load builds them");

    // FAST r2 on CUDA runs in the prefill regimes of its sealed promotion row only (sm_120, one lane, the request-sized
    // command-line key on the sealed device product and pack, 8,192-row chunks, 8,217..32,793 prompt tokens); TURBO
    // inherits it there; the tier below elsewhere and without the key; EXACT never; the off switch stands in the band.
    {
        const auto row = std::find_if(mini::kMiniLadder.begin(), mini::kMiniLadder.end(),
                                      [](const profile::LadderRow& r) { return r.promotion == "inkling2-mini-cuda-w4a4-r2-prefill-fast"; });
        require(row != mini::kMiniLadder.end() && row->lever == mini::kMiniMoeW4a4 && row->value == "r2" &&
                    row->tier == profile::Name::fast && row->phase == profile::Phase::prefill && row->device == "sm_120" &&
                    !row->over.empty(),
                "the r2 prefill band is a sealed promotion row");
        const std::string_view over = row->over;
        const auto device_at = over.find(" device=") + 8U;
        const std::string sealed_product(over.substr(device_at, over.find(" prompt=") - device_at));
        const strix::profile::PromotionScope sealed{sealed_product, std::string(over.substr(over.find("pack=") + 5U, 64U)),
                                                    "cli", 1U};
        const auto lo = row->min_context, hi = row->max_context;
        const auto sealed_run = [&](std::uint64_t tokens, std::uint32_t chunk = 8192U) {
            return mini::MiniPromptExecution{sealed_product, static_cast<std::uint32_t>(tokens + 8U), chunk, "cuda", &sealed};
        };
        for (const auto tokens : {lo, hi, (lo + hi) / 2U})
            for (const auto tier : {profile::Name::fast, profile::Name::turbo})
                require(prompt(tier, "sm_120", tokens, nullptr, sealed_run(tokens)) == A::nvfp4_r2,
                        "FAST r2 runs in its sealed band (TURBO inherits it)");
        require(prompt(profile::Name::standard, "sm_120", lo, nullptr, sealed_run(lo)) == A::bf16, "EXACT never runs r2");
        for (const auto tokens : {lo - 1U, hi + 1U})
            require(prompt(profile::Name::fast, "sm_120", tokens, nullptr, sealed_run(tokens)) == A::bf16,
                    "outside the band the tier below runs");
        require(prompt(profile::Name::fast, "sm_120", 4096U, nullptr, sealed_run(4096U, 4096U)) == A::bf16,
                "a shorter chunk is another execution");
        require(prompt(profile::Name::fast, "gfx1151", lo, nullptr, sealed_run(lo)) == A::bf16, "other devices keep BF16");
        require(prompt(profile::Name::fast, "sm_120", lo, nullptr,
                       mini::MiniPromptExecution{sealed_product, static_cast<std::uint32_t>(lo + 8U), 8192U, "cuda"}) == A::bf16,
                "a run that spells no promotion key keeps the tier below");
        require(prompt(profile::Name::fast, "sm_120", lo, "0", sealed_run(lo)) == A::bf16, "the off switch stands in the band");
    }

    // strix-serve resolves under a model preset, which admits only ready cells (and a provisional column its
    // startup-scope row admits): the server selects what the CLI selects for the same prompt (BF16 tile on gfx1151 in every tier since TURBO carries no iu4 cell).
    {
        const PresetEnv preset;
        for (const std::uint64_t tokens : {1148ULL, 2048ULL, 4307ULL, 8234ULL, 32758ULL})
            require(prompt(profile::Name::turbo, "gfx1151", tokens) == A::bf16, "served TURBO selects the CLI cell (BF16)");
        require(prompt(profile::Name::turbo, "gfx1151", 1024U) == A::bf16, "served TURBO keeps BF16 outside the rows");
        require(prompt(profile::Name::fast, "gfx1151", 8234U) == A::bf16, "served FAST keeps the BF16 tile");
        options.tier = inputs(profile::Name::turbo);
        require(!mini::mini_prompt_moe_may_select(options, "gfx1151", A::iu4_rot, known), "a served TURBO load builds no iu4 images");
    }
    require(!profile::model_preset(), "preset scope restored");
}

// The down-image lever: off in every profile unless selected explicitly (STRIX_INK_COMBINE_IMAGE=1), one value for every
// entry point (the CLI, the gate and the server resolve through resolve_mini_profile), a malformed value is refused, and
// only gfx1151 admits the image route.
// The low-bit timing rows' promotion key: the ordinary execution keeps its spelling (pack token included); the promotion
// execution leaves the pack token out and spells the scope (pack content identity, route, ranks) once.
void test_promotion_key() {
    const std::string product = "gfx1151|Radeon 8060S|cu40|mem131072|clk2900|hip7|drv70000";
    const std::string sha(64, 'a');
    const mini::MiniLowBitTiming timing{{}, "gfx1151", product, "weights=q4 head=sp4t scope" + mini::mini_lowbit_pack_token({}),
                                        16384U, "weights=q4 head=sp4t scope" + mini::mini_lowbit_pack_token({}, "lowbit"),
                                        {product, sha, "serve", 1U}};
    const auto phase = profile::Phase::decode;
    const auto ordinary = timing.execution(phase, 2000U, 1U, 1U, 128U, " packed=1");
    require(ordinary.find("settings=weights=q4 head=sp4t scope pack=" + std::string(64, '0') + " packed=1") != std::string::npos,
            "the ordinary timing execution keeps its spelling, pack token included");
    const auto promoted = timing.promotion_execution(phase, 2000U, 1U, 1U, 128U, " packed=1");
    require(promoted.find("settings=pack=" + sha + "|route=serve|ranks=1|weights=q4 head=sp4t scope lowbit=" +
                          std::string(64, '0') + " packed=1") != std::string::npos,
            "the promotion key spells pack, route and ranks once, then the settings with the admitted pack as lowbit=");
    require(promoted.find(" pack=" + std::string(64, '0')) == std::string::npos, "the promotion key leaves the ordinary pack token out");
    mini::MiniLowBitTiming unknown = timing;
    unknown.promotion = {};
    require(unknown.promotion_execution(phase, 2000U, 1U, 1U, 128U, " packed=1").empty(),
            "an unknown scope spells no promotion key");
    require(unknown.execution(phase, 2000U, 1U, 1U, 128U, " packed=1") == ordinary,
            "the ordinary execution does not depend on the scope");

    // Served prompt execution preserves the promotion scope for prompt MoE selection (P0-3).
    {
        const std::string cuda_product = "sm_120|RTX PRO 6000|cu188|mem97887|clk2617|cuda13000|drv13000";
        const strix::profile::PromotionScope serve_scope{cuda_product, sha, "serve", 1U};
        const mini::MiniPromptExecution served = mini::mini_request_prompt_execution(
            {cuda_product, 16384U, 8192U, "cuda", &serve_scope}, 12288U, 16384U);
        require(served.promotion == &serve_scope && served.backend == "cuda" && served.context == 16384U &&
                    served.chunk == 8192U,
                "served prompt execution preserves backend and promotion scope");
        const auto exec = mini::mini_promotion_execution(served, mini::mini_prompt_workload(served, 12288U));
        require(exec.find("pack=" + sha + "|route=serve|ranks=1") != std::string::npos,
                "served prompt execution spells the serve promotion key");
    }

    // Explicit STRIX_INKLING_DECODE_SPLIT=1 stays admitted with drafters and outside the automatic band (P1-1).
    {
        require(mini::mini_plain_decode_split_admitted(true, false, false), "automatic decode split runs without drafter");
        require(!mini::mini_plain_decode_split_admitted(true, false, true), "automatic decode split declines with drafter");
        require(mini::mini_plain_decode_split_admitted(true, true, true), "explicit decode split stays admitted with drafter");
        require(!mini::mini_plain_decode_split_admitted(false, true, false), "disabled decode split stays off");

        mini::MiniWeightOptions opts;
        opts.tier = inputs(profile::Name::fast);
        opts.tier.env = [](const char* key) -> const char* {
            return std::strcmp(key, "STRIX_INKLING_DECODE_SPLIT") == 0 ? "1" : nullptr;
        };
        const mini::MiniPromptExecution cuda_run{"sm_120|product|cu188|mem", 16384U, 8192U, "cuda"};
        bool is_explicit = false;
        const bool on = mini::mini_decode_split_in_regime(
            opts, "sm_120", strix::weight::WeightLoadExtent{16384U, 1U}, cuda_run, true, &is_explicit);
        require(on && is_explicit, "explicit STRIX_INKLING_DECODE_SPLIT=1 runs above 8473 and sets explicit_out");

        opts.tier.env = nullptr;
        is_explicit = true;
        const bool auto_above = mini::mini_decode_split_in_regime(
            opts, "sm_120", strix::weight::WeightLoadExtent{16384U, 1U}, cuda_run, true, &is_explicit);
        require(!auto_above && !is_explicit, "automatic decode split stays off above 8473 with explicit_out=false");
    }
}

void test_combine_image() {
    const auto* lever = &mini::kMiniProfile.table[1];
    require(lever->name == mini::kMiniCombineImage && lever->name == "inkling2-mini-combine-down-image@1", "image identity");
    require(lever->env == "STRIX_INK_COMBINE_IMAGE" && lever->off == "0" && lever->builtin == "0", "image off switch");
    require(lever->kind == profile::Kind::exact, "image lever is exact");
    for (const auto& cell : lever->value) require(cell.empty(), "no profile column selects the image");
    const profile::Engine bare{"inkling2-mini", "", {}, false, "inkling2-mini-turbo-v1"};
    require(profile::resolve(bare, inputs(profile::Name::standard)).find(mini::kMiniCombineImage) == nullptr &&
                !mini::mini_combine_image(profile::resolve(bare, inputs(profile::Name::standard))),
            "a table without the row keeps the FP32 down rows");
    mini::MiniWeightOptions options;
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        options.tier = inputs(tier);
        const auto resolved = mini::resolve_mini_profile(options, true);
        require(!mini::mini_combine_image(resolved), "no profile selects the image by default");
        require(resolved.find(mini::kMiniCombineImage)->value == "0", "default value is the builtin 0");
        if (tier == profile::Name::standard) require(resolved.qualification() == "qualified", "exact stays qualified");
        options.tier = inputs(tier, nullptr, "0");
        require(!mini::mini_combine_image(mini::resolve_mini_profile(options, true)), "explicit 0 switches the image off");
        options.tier = inputs(tier, nullptr, "1");
        require(mini::mini_combine_image(mini::resolve_mini_profile(options, true)), "explicit 1 selects the image");
    }
    bool refused = false;
    try {
        options.tier = inputs(profile::Name::standard, nullptr, "yes");
        static_cast<void>(mini::resolve_mini_profile(options, true));
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "malformed image switch must be refused");
    require(mini::mini_combine_image_arch("gfx1151"), "gfx1151 is the qualified target");
    for (const char* arch : {"gfx1150", "gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx115", "gfx11510", ""})
        require(!mini::mini_combine_image_arch(arch), "the image is declined outside gfx1151");
}

// A decoder that records what it was configured with: every entry point configures through configure_mini_decoder.
// `runs` / `folds` are what the target's backend admits of each selected lever; `builds` whether the screened plane can
// be built (the decoder's head decision is the shared mini_select_head, as in MiniResidentDecoder::set_screened_head).
struct FakeDecoder {
    strix::moe_core::grouped_w4a4::Activations w4a4 = strix::moe_core::grouped_w4a4::Activations::bf16;
    int image_calls = 0, screen_builds = 0;
    bool image = false, runs = true, fold = false, folds = true, projected = false, builds = true;
    unsigned verify = 0U, verifies = 2U;  // selected verify rows level; highest level this backend admits (0: declines)
    bool prune = false, block_scaled_decode = false, expert_turbo = false, refuses_block_scaled = false;
    void set_expert_gemm_turbo(bool turbo) { expert_turbo = turbo; }
    void enable_block_scaled_moe_decode() {
        if (refuses_block_scaled) throw std::invalid_argument("STRIX_INK_MOE_BLOCK_SCALED_DECODE: no SM120 image");
        block_scaled_decode = true;
    }
    void set_route_prune(bool selected) { prune = selected; }
    bool ksplit = false;
    void set_route_ksplit(bool selected) { ksplit = selected; }
    void set_attention_projected_bias(bool enabled) { projected = enabled; }
    bool set_prepared_round_fold(bool selected) { fold = selected; return selected && folds; }
    bool fp8_attention = false;
    void set_prompt_fp8_attention(bool selected) { fp8_attention = selected; }
    void set_moe_w4a4(strix::moe_core::grouped_w4a4::Activations a) { w4a4 = a; }
    bool set_combine_image(bool selected) { ++image_calls; image = selected; return selected && runs; }
    mini::MiniHead set_screened_head(bool selected) {
        return mini::mini_select_head(selected, [this] { ++screen_builds; return builds; });
    }
    unsigned set_verify_rows(unsigned selected) { verify = selected; return selected < verifies ? selected : verifies; }
    unsigned dense = 0xFFU;
    bool set_dense_a4w4(unsigned roles) { dense = roles; return roles != 0U && runs; }
};

void test_prefill_measurement_options() {
    using A = strix::moe_core::grouped_w4a4::Activations;
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        auto in = inputs(tier);
        const auto off = profile::resolve(mini::kMiniProfile, in);
        require(!mini::mini_prompt_fp8_attention(off) && !mini::mini_prompt_batch(off), "new prompt arms default off");
        in.env = [](const char* key) -> const char* {
            if (std::strcmp(key, "STRIX_INK_PREFILL_FP8") == 0) return "attn";
            if (std::strcmp(key, "STRIX_INK_PREFILL_BATCH") == 0) return "1";
            return nullptr;
        };
        bool rejected = false;
        try {
            const auto candidate = profile::resolve(mini::kMiniProfile, in);
            FakeDecoder decoder;
            static_cast<void>(mini::configure_mini_decoder(decoder, candidate));
            require(decoder.fp8_attention && decoder.w4a4 == A::bf16, "FP8 attention can be measured with BF16 experts");
            require(mini::mini_prompt_batch(candidate) && candidate.fingerprint() != off.fingerprint(),
                    "batch and attention carry an experimental profile identity");
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected == (tier == profile::Name::standard), "EXACT refuses bit-changing prefill candidates");
    }
    auto in = inputs(profile::Name::fast);
    in.env = [](const char* key) -> const char* {
        if (std::strcmp(key, "STRIX_INK_PREFILL_FP8") == 0) return "attn";
        return std::strcmp(key, "STRIX_INK_MOE_W4A4") == 0 ? "r2" : nullptr;
    };
    FakeDecoder decoder;
    static_cast<void>(mini::configure_mini_decoder(decoder, profile::resolve(mini::kMiniProfile, in)));
    require(decoder.fp8_attention && decoder.w4a4 == A::nvfp4_r2, "FP8 attention preserves selected W4A4 experts");
}

// The dense A4W4 measurement is explicit and can select a subset of the projections.
void test_dense_a4w4() {
    require(mini::mini_dense_a4w4_roles("") == 0U && mini::mini_dense_a4w4_roles("0") == 0U, "dense off");
    require(mini::mini_dense_a4w4_roles("all") == mini::kMiniDenseAll, "dense all");
    require(mini::mini_dense_a4w4_roles("qo") == (mini::kMiniDenseQuery | mini::kMiniDenseOutput), "dense q + o");
    require(mini::mini_dense_a4w4_roles("kvgr") ==
                (mini::kMiniDenseKey | mini::kMiniDenseValue | mini::kMiniDenseGate | mini::kMiniDenseRelative),
            "dense k v g r");
    for (const char* bad : {"qq", "x", "1", "q,o", "ALL"}) {
        bool refused = false;
        try {
            static_cast<void>(mini::mini_dense_a4w4_roles(bad));
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        require(refused, "malformed dense value refused");
    }
    mini::MiniWeightOptions options;
    // A known HIP execution (as the iu4 rows' test): an unknown one has no ladder row deciding.
    const mini::MiniPromptExecution known{"gfx1151|product|cu40|mem", 65536U, 128U, "hip"};
    const auto prompt = [&](profile::Name tier, const char* device, std::uint64_t tokens, const char* dense = nullptr) {
        options.tier = inputs(tier, nullptr, nullptr, nullptr, nullptr, nullptr, dense);
        FakeDecoder decoder;
        static_cast<void>(mini::mini_prompt_select(decoder, options, device, tokens, false, known));
        return decoder.dense;
    };
    for (const std::uint64_t tokens : {0ULL, 4309ULL, 8236ULL, 8237ULL, 32760ULL, 131072ULL})
        require(prompt(profile::Name::turbo, "gfx1151", tokens) == 0U, "TURBO defaults to BF16 at every prompt size");
    require(prompt(profile::Name::fast, "gfx1151", 8236U) == 0U, "FAST defaults to BF16");
    require(prompt(profile::Name::standard, "gfx1151", 8236U) == 0U, "EXACT keeps BF16 projections");
    require(prompt(profile::Name::turbo, "gfx1151", 8236U, "0") == 0U, "explicit off keeps BF16");
    require(prompt(profile::Name::turbo, "gfx1151", 8236U, "all") == mini::kMiniDenseAll, "TURBO explicit all");
    require(prompt(profile::Name::fast, "gfx1151", 2048U, "kq") == (mini::kMiniDenseKey | mini::kMiniDenseQuery),
            "FAST explicit roles run as set");
    bool exact_refused = false;
    try {
        static_cast<void>(prompt(profile::Name::standard, "gfx1151", 8236U, "all"));
    } catch (const std::invalid_argument&) {
        exact_refused = true;
    }
    require(exact_refused, "EXACT refuses the bit-changing measurement");
    options.tier = inputs(profile::Name::turbo, nullptr, nullptr, nullptr, nullptr, nullptr, "qgo");
    FakeDecoder decoder;
    const auto resolved = mini::resolve_mini_profile(options, true);
    require(resolved.qualification().find(mini::kMiniDenseA4w4) != std::string::npos,
            "explicit dense roles are unqualified");
    static_cast<void>(mini::configure_mini_decoder(decoder, resolved));
    require(decoder.dense == (mini::kMiniDenseQuery | mini::kMiniDenseGate | mini::kMiniDenseOutput),
            "the explicit dense value reaches the decoder");
}

// STRIX_HIP_MOE_ROUTE_KSPLIT (kMiniRouteKsplit): EXACT and FAST keep it off (default and =0, one identity) and refuse
// =1; the TURBO column carries it (held by the ladder until a timing band; =1 selects it on HIP, =0 is off); CUDA
// declines it (no fused router).
void test_route_ksplit() {
    const auto resolve = [](profile::Name tier, const char* value) {
        mini::MiniWeightOptions options;
        options.tier = inputs(tier);
        options.tier.env = [value](const char* key) -> const char* {
            return std::strcmp(key, "STRIX_HIP_MOE_ROUTE_KSPLIT") == 0 ? value : nullptr;
        };
        return mini::resolve_mini_profile(options, true);
    };
    for (const auto tier : {profile::Name::standard, profile::Name::fast}) {
        const auto incumbent = resolve(tier, nullptr);
        const auto disabled = resolve(tier, "0");
        require(!mini::mini_route_ksplit(incumbent, "hip") && !mini::mini_route_ksplit(disabled, "hip") &&
                    incumbent.fingerprint() == disabled.fingerprint(),
                "K-split router is off by default under EXACT / FAST and explicit off retains the identity");
        bool refused = false;
        try {
            (void)mini::mini_route_ksplit(resolve(tier, "1"), "hip");
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        require(refused, "EXACT and FAST refuse the K-split router");
    }
    // TURBO: the column value is 1, but the ladder holds an unmeasured lossy row at its default until a decode timing
    // band is recorded (golden status s4), so the default stays off; =1 selects it on HIP, =0 is off.
    const auto held = resolve(profile::Name::turbo, nullptr);
    const auto explicit_on = resolve(profile::Name::turbo, "1");
    const auto off = resolve(profile::Name::turbo, "0");
    require(!mini::mini_route_ksplit(held, "hip") && mini::mini_route_ksplit(explicit_on, "hip") &&
                !mini::mini_route_ksplit(off, "hip"),
            "TURBO holds the K-split router until its timing band; =1 selects it and =0 keeps it off");
    require(explicit_on.fingerprint() != off.fingerprint(), "the K-split candidate has a distinct identity");
    require(!mini::mini_route_ksplit(explicit_on, "cuda"), "CUDA declines the K-split router");
    FakeDecoder decoder;
    (void)mini::configure_mini_decoder(decoder, explicit_on);
    require(decoder.ksplit == (mini::kMiniBuildBackend == "hip"), "the selected K-split router reaches the decoder only on HIP");
    std::puts("route ksplit PASS");
}

void test_route_prune() {
    namespace moe = strix::moe_core;
    constexpr std::array<unsigned, 8> ids{26, 112, 3, 18, 91, 77, 8, 12};
    constexpr std::array<float, 8> weights{0.03125F, 0.25F, 0.0625F, 0.125F, 0.03125F, 0.25F, 0.125F, 0.125F};
    constexpr unsigned top_k = static_cast<unsigned>(ids.size());
    float sum = 0.0F, kept = 0.0F;
    require(moe::route_prune_keep(weights.data(), top_k, moe::parse_route_prune("topp0.625n"), sum, kept) == 0x2aU &&
                sum == 1.0F && kept == 0.625F,
            "top-p keeps the crossing slot and breaks ties by original slot");
    require(moe::route_prune_keep(weights.data(), top_k, moe::parse_route_prune("cap6n"), sum, kept) == 0xeeU &&
                sum == 1.0F && kept == 0.9375F,
            "cap keeps the six largest weights");
    require(moe::route_prune_keep(weights.data(), top_k, {}, sum, kept) == 0xffU && sum == kept,
            "off keeps every original slot");
    const auto resolve = [](profile::Name tier, const char* value, bool native = true) {
        mini::MiniWeightOptions options;
        options.tier = inputs(tier);
        options.tier.env = [value](const char* key) -> const char* {
            return std::strcmp(key, "STRIX_INK_ROUTE_PRUNE") == 0 ? value : nullptr;
        };
        return mini::resolve_mini_profile(options, native);
    };
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        using Kind = mini::MiniAppendKind;
        const auto incumbent = resolve(tier, nullptr);
        const auto disabled = resolve(tier, "0");
        require(!mini::mini_route_prune(incumbent) && !mini::mini_route_prune(disabled) &&
                    incumbent.fingerprint() == disabled.fingerprint(),
                "route prune is off by default and explicit off retains the identity");
        bool selected = false;
        try {
            const auto candidate = resolve(tier, "1");
            FakeDecoder decoder;
            (void)mini::configure_mini_decoder(decoder, candidate);
            selected = decoder.prune;
            require(selected && candidate.fingerprint() != incumbent.fingerprint(),
                    "an explicit route-prune candidate reaches the decoder with a distinct identity");
        } catch (const std::invalid_argument&) {
            require(tier != profile::Name::turbo, "TURBO admits the explicit route-prune candidate");
        }
        require(selected == (tier == profile::Name::turbo), "EXACT and FAST cannot enable route pruning");
        for (const auto kind : {Kind::prefill, Kind::decode, Kind::verify}) {
            unsigned pruned_visits = 0U;
            for (const auto visit : mini::mini_schedule()) {
                auto actual_ids = ids;
                auto actual_weights = weights;
                const auto prune = mini::mini_route_prune_for_visit(selected, kind, visit.logical_layer);
                const bool expect_prune = selected && kind != Kind::prefill && mini::is_core(visit.physical_layer) &&
                                          visit.pass + 1U == mini::kCorePasses;
                require(prune.active() == expect_prune, "only decode and verify visits of the final core pass prune");
                if (!prune.active()) {
                    require(std::memcmp(actual_weights.data(), weights.data(), sizeof(weights)) == 0 &&
                                std::memcmp(actual_ids.data(), ids.data(), sizeof(ids)) == 0,
                            "unpruned visits keep IDs and weights bitwise");
                    continue;
                }
                ++pruned_visits;
                const auto cap = mini::kMiniRoutePruneKeep;
                require(moe::route_prune_pack_cap(ids.data(), weights.data(), top_k, cap, prune,
                                                 actual_ids.data(), actual_weights.data()),
                        "pack the cap into disjoint arrays");
                constexpr std::array<unsigned, 6> expected{112, 3, 18, 77, 8, 12};
                require(cap == expected.size() && std::equal(expected.begin(), expected.end(), actual_ids.begin()),
                        "packed IDs preserve original slot order");
                require(std::abs(std::accumulate(actual_weights.begin(), actual_weights.begin() + cap, 0.0F) - sum) <
                            1.0e-6F && actual_weights[0] == weights[1] * (sum / 0.9375F),
                        "renorm restores the pre-prune weight mass");
            }
            require(pruned_visits == (selected && kind != Kind::prefill ? mini::MiniLayers::core_width : 0U),
                    "visit-range coverage");
        }
    }
    bool host_refused = false;
    try { (void)resolve(profile::Name::turbo, "1", false); } catch (const std::invalid_argument&) { host_refused = true; }
    require(host_refused, "the host model cannot advertise the device route-prune identity");

    auto invalid = weights;
    invalid.back() = std::numeric_limits<float>::infinity();
    auto packed_ids = ids;
    auto packed_weights = weights;
    require(!moe::route_prune_pack_cap(ids.data(), invalid.data(), top_k, mini::kMiniRoutePruneKeep,
                                      moe::parse_route_prune("cap6n"), packed_ids.data(), packed_weights.data()),
            "packing fails for an invalid weight sum");
}

void test_configure() {
    mini::MiniWeightOptions options;
    options.tier = inputs(profile::Name::standard, nullptr, "1");
    const auto resolved = mini::resolve_mini_profile(options, true);
    FakeDecoder decoder;
    require(mini::configure_mini_decoder(decoder, resolved).down_image && decoder.image_calls == 1 && decoder.image,
            "the resolved image lever reaches the decoder");
    require(decoder.fold, "the round fold keeps its default (on) when the image is selected");
    // The projected-bias lever reaches every decoder through the same helper the CLI, the gate and the server call; an
    // explicit 0 keeps the incumbent image route.
    for (const char* value : {"1", "0"}) {
        profile::Inputs sel = inputs(profile::Name::standard);
        sel.env = [value](const char* key) -> const char* {
            return std::strcmp(key, "STRIX_INK_ATTN_PROJECTED_BIAS") == 0 ? value : nullptr;
        };
        options.tier = sel;
        FakeDecoder projected;
        mini::configure_mini_decoder(projected, mini::resolve_mini_profile(options, true));
        require(projected.projected == (value[0] == '1'),
                "the resolved projected-bias lever reaches the decoder through configure_mini_decoder");
    }
    options.tier = inputs(profile::Name::standard);
    FakeDecoder by_default;
    {
        const auto levers = mini::configure_mini_decoder(by_default, mini::resolve_mini_profile(options, true));
        require(!levers.down_image && !by_default.image, "the down image is not applied by default");
        require(levers.prepared_round_fold && by_default.fold, "the round fold (same bits) is applied by default");
        require(by_default.projected, "the projected-bias route is the default (RTX identity receipts)");
        require(by_default.verify == mini::kMiniVerifyLanesPick && levers.verify_rows == mini::kMiniVerifyLanesPick,
                "the verify rows lever runs its lanes pick level by default (gfx1151 identity receipt)");
    }
    options.tier = inputs(profile::Name::standard, nullptr, nullptr, "1");
    FakeDecoder fold_on;
    {
        const auto levers = mini::configure_mini_decoder(fold_on, mini::resolve_mini_profile(options, true));
        require(fold_on.fold && !fold_on.image && levers.prepared_round_fold && !levers.down_image,
                "an explicit round fold reaches the decoder through the same helper and is reported as admitted");
    }
    // A target whose backend does not run the fold (CUDA, any HIP target but the qualified one): the request reaches the
    // decoder, the effective state reported by every entry point is off, and the startup name is "declined".
    FakeDecoder fold_declined;
    fold_declined.folds = false;
    {
        const auto levers = mini::configure_mini_decoder(fold_declined, mini::resolve_mini_profile(options, true));
        require(fold_declined.fold && !levers.prepared_round_fold, "a declined round fold is reported off, not on");
        const auto requested = mini::mini_prepared_round_fold(mini::resolve_mini_profile(options, true));
        require(requested && std::string(mini::mini_round_fold_name(levers.prepared_round_fold, requested)) == "declined",
                "the startup line names a declined round fold");
    }
    FakeDecoder declined;
    declined.runs = false;
    require(!mini::configure_mini_decoder(declined, resolved).down_image && declined.image,
            "a target that does not run the image declines");
    require(std::string(mini::mini_down_image_name(true, true)) == "on" &&
                std::string(mini::mini_down_image_name(false, true)) == "declined" &&
                std::string(mini::mini_down_image_name(false, false)) == "off", "startup field names");
    require(std::string(mini::mini_round_fold_name(true, true)) == "on" &&
                std::string(mini::mini_round_fold_name(false, true)) == "declined" &&
                std::string(mini::mini_round_fold_name(false, false)) == "off", "round fold startup field names");
    options.tier = inputs(profile::Name::standard, nullptr, "0");
    FakeDecoder off;
    require(!mini::configure_mini_decoder(off, mini::resolve_mini_profile(options, true)).down_image && !off.image &&
                off.image_calls == 1, "an off switch is passed through");
    options.tier = inputs(profile::Name::standard, nullptr, nullptr, "0");
    FakeDecoder fold_off;
    require(!mini::configure_mini_decoder(fold_off, mini::resolve_mini_profile(options, true)).prepared_round_fold &&
                !fold_off.fold, "a round fold off switch is passed through");
}

// Where the round fold runs: the qualified HIP target only. The CUDA preparation has no fold, so a selection is declined
// for every architecture string the CUDA backend could see.
void test_round_fold_admission() {
    require(mini::mini_prepared_round_fold_admitted(true, "gfx1151"), "gfx1151 is the qualified target");
    for (const char* arch : {"gfx1100", "gfx1200", "gfx942", "gfx90a", ""})
        require(!mini::mini_prepared_round_fold_admitted(true, arch), "the fold is declined outside gfx1151");
    for (const char* arch : {"gfx1151", "sm_89", "sm_120", ""})
        require(!mini::mini_prepared_round_fold_admitted(false, arch), "the CUDA backend declines the fold");
}

// The projected-bias row: an exact lever, opt-in (off by default in every tier, builtin the image route), bound to the
// engine, switchable by STRIX_INK_ATTN_PROJECTED_BIAS, and refused on a malformed value. Native execution does not
// change the resolution.
void test_projected_bias() {
    const auto& row = mini::kMiniLevers[5];
    require(row.name == mini::kMiniAttnProjectedBias && row.name == "inkling2-mini-attn-projected-bias@1", "row identity");
    require(row.env == "STRIX_INK_ATTN_PROJECTED_BIAS" && row.off == "0" && row.builtin == "0" &&
                row.kind == profile::Kind::exact, "row is an exact lever, builtin the image route, off switch 0");
    for (std::size_t column = 0; column < profile::kProfileColumns; ++column) {
        // Default, fast and quality select the projected route (RTX identity receipts); the empty turbo cell inherits fast.
        require(row.value[column] == (column == 3U ? "" : "1") && row.ready[column] && !row.provisional[column] &&
                    row.runnable[column],
                "every profile column selects the projected route after its RTX identity receipts");
    }
    const auto in = [](profile::Name tier, const char* value) {
        profile::Inputs inputs;
        inputs.profile = tier;
        inputs.env = [value](const char* key) -> const char* {
            return value != nullptr && std::strcmp(key, "STRIX_INK_ATTN_PROJECTED_BIAS") == 0 ? value : nullptr;
        };
        return inputs;
    };
    mini::MiniWeightOptions options;
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        for (const auto& [value, expected] : {std::pair<const char*, bool>{nullptr, true}, {"0", false}, {"1", true}}) {
            options.tier = in(tier, value);
            for (const bool native : {false, true})
                require(mini::mini_attn_projected_bias(mini::resolve_mini_profile(options, native)) == expected,
                        "projected-bias lever resolves one value per tier for every entry point");
        }
    }
    // The default is the lever ON (a non-builtin effective value, so the fingerprint mixes it); the row declares no
    // engine identity variant, so the resolution stays the incumbent identity. An explicit 0 is the builtin, which the
    // fingerprint omits: the legacy run identity.
    const profile::Engine legacy = legacy_engine();
    const auto legacy_print = profile::resolve(legacy, in(profile::Name::standard, nullptr)).fingerprint();
    // The other EXACT defaults (the screened head, the round fold) are switched off too: non-builtin values as well.
    profile::Inputs both_off = in(profile::Name::standard, nullptr);
    both_off.env = [](const char* key) -> const char* {
        return std::strcmp(key, "STRIX_INK_ATTN_PROJECTED_BIAS") == 0 || std::strcmp(key, "STRIX_INK_SCREENED_HEAD") == 0 ||
                       std::strcmp(key, "STRIX_INK_PREPARED_ROUND_FOLD") == 0 ||
                       std::strcmp(key, "STRIX_INK_VERIFY_ROWS") == 0
                   ? "0" : nullptr;
    };
    require(profile::resolve(mini::kMiniProfile, both_off).fingerprint() == legacy_print,
            "an explicit 0 keeps the legacy identity: the builtin, which the fingerprint omits");
    require(profile::resolve(mini::kMiniProfile, in(profile::Name::standard, nullptr)).fingerprint() != legacy_print,
            "the default is the lever on, a distinct run identity from the image route");
    require(profile::resolve(mini::kMiniProfile, in(profile::Name::standard, nullptr)).fingerprint() ==
                profile::resolve(mini::kMiniProfile, in(profile::Name::standard, "1")).fingerprint(),
            "an explicit 1 is the default's own run (the fingerprint holds effective values)");
    require(profile::resolve(mini::kMiniProfile, in(profile::Name::standard, nullptr)).incumbent_identity(),
            "the lever is a row, not an identity variant");
    options.tier = in(profile::Name::fast, "yes");
    bool refused = false;
    try {
        static_cast<void>(mini::resolve_mini_profile(options, true));
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "malformed projected-bias switch must be refused");
}

// The all-on record (all_on_engaged.hpp) of the verify rows and SP4 head levers: a lever the engine declines says so once.
void test_all_on_records() {
    const auto set_levers = [](const char* value) {
#ifdef _MSC_VER
        (void)_putenv_s("STRIX_ALL_ON_LEVERS", value ? value : "");
#else
        if (value) (void)::setenv("STRIX_ALL_ON_LEVERS", value, 1);
        else (void)::unsetenv("STRIX_ALL_ON_LEVERS");
#endif
    };
    set_levers("ink_verify_rows:STRIX_INK_VERIFY_ROWS,ink_lowbit_head_sp4t:STRIX_INK_LOWBIT_HEAD");
    require(mini::mini_verify_rows_decline(1U, 0U) != nullptr && mini::mini_verify_rows_decline(0U, 0U) == nullptr &&
                mini::mini_verify_rows_decline(1U, 1U) == nullptr && mini::mini_verify_rows_decline(2U, 1U) == nullptr,
            "verify rows decline: selected and not admitted only");
    std::ostringstream idle;
    mini::mini_record_verify_rows_idle(1U, false, idle);
    require(idle.str() == "all-on: lever ink_verify_rows source=all-on applied=no reason=the run does not speculate: "
                          "no verify window runs\n", "verify rows without speculation prints the exact line");
    std::ostringstream quiet;
    mini::mini_record_verify_rows_idle(1U, true, quiet);
    mini::mini_record_verify_rows_idle(0U, false, quiet);
    mini::mini_record_verify_rows_idle(2U, false, quiet);
    require(quiet.str().empty(), "verify rows with speculation, off, or the lanes pick prints nothing");
    set_levers("ink_lowbit_head_sp4t:STRIX_INK_LOWBIT_HEAD");
    std::ostringstream unlisted;
    mini::mini_record_verify_rows_idle(1U, false, unlisted);
    require(unlisted.str().empty(), "a switch not exported by all-on stays silent");
    set_levers("ink_lowbit_head_sp4t:STRIX_INK_LOWBIT_HEAD");
    mini::MiniWeightOptions options;
    profile::Inputs inputs;
    inputs.profile = profile::Name::standard;
    inputs.env = [](const char* key) -> const char* {
        return std::strcmp(key, "STRIX_INK_LOWBIT_HEAD") == 0 ? "sp4t" : nullptr;
    };
    options.tier = inputs;
    const auto resolved = mini::resolve_mini_profile(options, true);
    std::ostringstream head;
    auto* saved = std::cerr.rdbuf(head.rdbuf());
    mini::apply_mini_lowbit_head(options, resolved);
    std::cerr.rdbuf(saved);
    require(head.str() == "all-on: lever ink_lowbit_head_sp4t source=all-on applied=no reason=FAST and TURBO only\n" &&
                options.qualify == nullptr, "the SP4 head lever in EXACT prints the exact line and loads nothing");
    set_levers(nullptr);
}

// The narrow expert image row: bit-changing, off in EXACT, pending (off) in FAST and TURBO until its gate and served
// receipt; an explicit STRIX_MOE_EXPERTS_NVFP4=1 opts in (unqualified), 0 is the off switch, other values are refused.
// The verify rows row: exact, default level 2 on HIP in EXACT/FAST/TURBO; CUDA keeps its sealed FAST/TURBO values.
// switchable by STRIX_INK_VERIFY_ROWS, refused on a malformed value, and reaching the decoder through the one helper.
// The block-candidate row follows the image recipe.
void test_verify_rows() {
    for (const auto* original : {&mini::kMiniProfile, &mini::kMiniProfileWithoutSerialGate}) {
        const auto copy = *original;
        const auto& hip = mini::mini_backend_profile(copy, "hip");
        require(hip.table.data() == mini::kMiniHipLevers.data() && hip.ladder.data() == original->ladder.data(),
                "copied model profiles keep HIP defaults and their serial-gate scope");
        require(&mini::mini_backend_profile(copy, "cuda") == &copy,
                "CUDA keeps the caller's profile");
    }
    const auto& row = *std::find_if(mini::kMiniLevers.begin(), mini::kMiniLevers.end(),
                                    [](const auto& lever) { return lever.name == mini::kMiniVerifyRows; });
    require(row.name == mini::kMiniVerifyRows && row.name == "inkling2-mini-verify-rows@1", "verify rows row identity");
    require(mini::kMiniLevers[11].name == strix::spec::kBlockDraftLever.name, "the block-candidate row follows the image recipe");
    require(row.env == "STRIX_INK_VERIFY_ROWS" && row.off == "0" && row.builtin == "0" &&
                row.kind == profile::Kind::exact, "verify rows row is an exact lever with an off switch");
    for (std::size_t column = 0; column < profile::kProfileColumns; ++column)
        require(row.value[column] == (column == 0U ? "2" : "") && row.ready[column] == (column == 0U) &&
                    !row.provisional[column] && row.runnable[column],
                "the EXACT column selects the lanes pick level (gfx1151 identity receipt); FAST / TURBO wait for the "
                "re-sealed CUDA promotion keys (HIP binds its own table below)");
    const auto in = [](profile::Name tier, const char* value) {
        profile::Inputs inputs;
        inputs.profile = tier;
        inputs.env = [value](const char* key) -> const char* {
            return value != nullptr && std::strcmp(key, "STRIX_INK_VERIFY_ROWS") == 0 ? value : nullptr;
        };
        return inputs;
    };
    mini::MiniWeightOptions options;
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        for (const auto& [value, expected] :
             {std::pair<const char*, unsigned>{nullptr, tier == profile::Name::standard ? mini::kMiniVerifyLanesPick : 0U},
              {"0", 0U}, {"1", 1U}, {"2", mini::kMiniVerifyLanesPick}}) {
            options.tier = in(tier, value);
            for (const bool native : {false, true}) {
                const auto resolved = mini::resolve_mini_profile(options, native);
                require(mini::mini_verify_rows(resolved) == expected,
                        "verify rows lever resolves one value per tier for every entry point");
                FakeDecoder decoder;
                require(mini::configure_mini_decoder(decoder, resolved).verify_rows == expected &&
                            decoder.verify == expected, "the resolved verify rows lever reaches the decoder");
            }
        }
    }
    for (const auto* backend : {"hip", "cuda"}) {
        for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
            for (const auto* value : {static_cast<const char*>(nullptr), "0", "1", "2"}) {
                options.tier = in(tier, value);
                options.tier.backend = backend;
                const unsigned expected = value ? static_cast<unsigned>(value[0] - '0')
                    : std::string_view(backend) == "hip" || tier == profile::Name::standard ? 2U : 0U;
                for (const bool native : {false, true}) {
                    const auto resolved = mini::resolve_mini_profile(options, native);
                    require(mini::mini_verify_rows(resolved) == expected,
                            "HIP defaults level 2 in EXACT/FAST/TURBO; CUDA promotion values and explicit opt-outs stay intact");
                    FakeDecoder decoder;
                    require(mini::configure_mini_decoder(decoder, resolved).verify_rows == expected && decoder.verify == expected,
                            "backend default reaches the shared decoder binder");
                }
            }
        }
    }
    const profile::Engine legacy = legacy_engine();
    profile::Inputs exact_off = in(profile::Name::standard, nullptr);  // the EXACT defaults off (their builtins)
    exact_off.env = [](const char* key) -> const char* {
        return std::strcmp(key, "STRIX_INK_ATTN_PROJECTED_BIAS") == 0 || std::strcmp(key, "STRIX_INK_SCREENED_HEAD") == 0 ||
                       std::strcmp(key, "STRIX_INK_PREPARED_ROUND_FOLD") == 0 ||
                       std::strcmp(key, "STRIX_INK_VERIFY_ROWS") == 0
                   ? "0" : nullptr;
    };
    require(profile::resolve(mini::kMiniProfile, exact_off).fingerprint() ==
                profile::resolve(legacy, in(profile::Name::standard, nullptr)).fingerprint(),
            "identity unchanged by the verify rows row (builtin omitted from the fingerprint)");
    require(profile::resolve(mini::kMiniProfile, in(profile::Name::standard, "1")).fingerprint() !=
                profile::resolve(mini::kMiniProfile, in(profile::Name::standard, nullptr)).fingerprint(),
            "an explicit verify rows selection is a distinct identity");
    require(profile::resolve(mini::kMiniProfile, in(profile::Name::standard, "2")).fingerprint() !=
                profile::resolve(mini::kMiniProfile, in(profile::Name::standard, "1")).fingerprint(),
            "the lanes pick level is a distinct identity from level 1");
    // A backend that does not run it (CUDA): the request reaches the decoder, the reported state is declined.
    options.tier = in(profile::Name::standard, "1");
    FakeDecoder cuda;
    cuda.verifies = 0U;
    const auto levers = mini::configure_mini_decoder(cuda, mini::resolve_mini_profile(options, true));
    require(cuda.verify == 1U && levers.verify_rows == 0U &&
                std::string(mini::mini_verify_rows_name(levers.verify_rows, 1U)) == "declined",
            "a declined verify rows lever is reported declined, not on");
    // A decoder without the BF16 screened head runs level 1 of a level-2 selection and says so.
    options.tier = in(profile::Name::standard, "2");
    FakeDecoder rows_only;
    rows_only.verifies = 1U;
    const auto partial = mini::configure_mini_decoder(rows_only, mini::resolve_mini_profile(options, true));
    require(rows_only.verify == 2U && partial.verify_rows == 1U &&
                std::string(mini::mini_verify_rows_name(partial.verify_rows, 2U)) == "on+lanes-pick-declined" &&
                std::string(mini::mini_verify_rows_name(2U, 2U)) == "on+lanes-pick" &&
                std::string(mini::mini_verify_rows_name(1U, 1U)) == "on" &&
                std::string(mini::mini_verify_rows_name(0U, 0U)) == "off",
            "the admitted verify rows level is reported against the selected one");
    // A server reports the lanes pick only where a cohort can run it: two or more admitted slots (either served
    // route); a one-slot server runs level 1, lower levels pass through.
    require(mini::mini_served_verify_rows(2U, 4U) == 2U && mini::mini_served_verify_rows(2U, 2U) == 2U &&
                mini::mini_served_verify_rows(2U, 1U) == 1U && mini::mini_served_verify_rows(1U, 1U) == 1U &&
                mini::mini_served_verify_rows(0U, 1U) == 0U &&
                std::string(mini::mini_verify_rows_name(mini::mini_served_verify_rows(2U, 4U), 2U)) == "on+lanes-pick" &&
                std::string(mini::mini_verify_rows_name(mini::mini_served_verify_rows(2U, 1U), 2U)) ==
                    "on+lanes-pick-declined",
            "a server with one admitted slot does not report the lanes pick");
    options.tier = in(profile::Name::standard, "3");
    bool refused = false;
    try {
        static_cast<void>(mini::resolve_mini_profile(options, true));
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a malformed verify rows value is refused before any load");
}

void test_narrow_experts() {
    const auto& lever = mini::kMiniProfile.table[3];
    require(lever.name == mini::kMiniExpertsNvfp4 && lever.name == "moe.experts.mxfp8-nvfp4@1", "narrow identity");
    require(lever.env == "STRIX_MOE_EXPERTS_NVFP4" && lever.off == "0" && lever.builtin == "0", "narrow off switch");
    require(lever.kind == profile::Kind::bit_changing && lever.value[0].empty() &&
            lever.value[1] == "optimal21" && lever.value[3].empty() && lever.ready[1],
            "narrow: EXACT keeps MXFP8, TURBO inherits the scoped FAST target");
    require(!mini::mini_experts_nvfp4(profile::resolve(mini::kMiniProfile, inputs(profile::Name::standard))),
            "exact keeps the checkpoint expert image");
    mini::MiniWeightOptions options;
    options.tier = inputs(profile::Name::standard, nullptr, nullptr, nullptr, "1");
    bool exact_refused = false;
    try {
        static_cast<void>(mini::resolve_mini_profile(options, true));
    } catch (const std::invalid_argument& error) {
        exact_refused = std::string_view(error.what()).find("forbidden under --profile exact") != std::string_view::npos;
    }
    require(exact_refused, "EXACT must refuse the explicit narrow image");
    options.tier = inputs(profile::Name::standard, nullptr, nullptr, nullptr, "0");
    require(!mini::mini_experts_nvfp4(mini::resolve_mini_profile(options, true)), "EXACT admits explicit off");
    for (const auto tier : {profile::Name::fast, profile::Name::turbo}) {
        require(!mini::mini_experts_nvfp4(profile::resolve(mini::kMiniProfile, inputs(tier))),
                "unknown backend keeps the checkpoint expert image");
        options.tier = inputs(tier, nullptr, nullptr, nullptr, "1");
        const auto opted = mini::resolve_mini_profile(options, true);
        require(mini::mini_experts_nvfp4(opted), "explicit opt-in loads the narrow image");
        require(opted.qualification() == "unqualified: " + std::string(mini::kMiniExpertsNvfp4),
                "explicit narrow opt-in is unqualified");
        require(!mini::mini_moe_w4a4(opted), "the narrow switch leaves the W4A4 lever alone");
        using Search = strix::weight::microscaled::Nvfp4ScaleSearch;
        require(mini::mini_expert_nvfp4_policy(opted) == Search::mse_radius2, "legacy switch keeps its search policy");
        options.tier = inputs(tier, nullptr, nullptr, nullptr, "optimal21");
        const auto optimal = mini::resolve_mini_profile(options, true);
        require(mini::mini_expert_nvfp4_policy(optimal) == Search::mse_optimal21 &&
                optimal.qualification() == opted.qualification(), "optimal21 is unqualified outside its startup scope");
        options.tier = inputs(tier, nullptr, nullptr, nullptr, "optimal21-width");
        const auto live = mini::resolve_mini_profile(options, true);
        require(mini::mini_expert_width_trial(live) && mini::mini_expert_nvfp4_policy(live) == Search::mse_optimal21 &&
                live.qualification() == opted.qualification(), "the dual bank uses the same pack and has its own identity");
        require(live.fingerprint() != optimal.fingerprint(), "fixed and width-scoped images have different identities");
        require(!mini::kMiniCodaWidthBand.admits(tier, "gfx1151", 1U) &&
                mini::kMiniCodaWidthBand.admits(tier, "gfx1151", 1U, true), "C1 width trial is opt-in");
        for (const auto width : {0U, 2U, 8U, 32U, 64U})
            require(!mini::kMiniCodaWidthBand.admits(tier, "gfx1151", width, true), "unqualified widths use checkpoint");
        require(!mini::kMiniCodaWidthBand.admits(tier, "sm_120", 1U, true), "the HIP trial does not qualify CUDA");
        options.tier = inputs(tier, nullptr, nullptr, nullptr, "0");
        require(!mini::mini_experts_nvfp4(mini::resolve_mini_profile(options, true)), "narrow off switch");
    }
    bool refused = false;
    try {
        options.tier = inputs(profile::Name::turbo, nullptr, nullptr, nullptr, "yes");
        static_cast<void>(mini::resolve_mini_profile(options, true));
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "malformed narrow switch must be refused");

    using Kind = strix::serve::ResidentAppendKind;
    strix::serve::ResidentExpertRoute route(true);
    require(route.select(true) && route.alternate(Kind::decode) && route.alternate(Kind::verify) &&
            !route.alternate(Kind::prefill), "decode and verify select the same bank, prefill uses checkpoint");
    require(!route.select(true) && route.select(false) && !route.alternate(Kind::decode),
            "an incumbent round changes the bank once");
    strix::serve::ResidentExpertRoute checkpoint;
    require(!checkpoint.select(true) && !checkpoint.alternate(Kind::decode), "absent optional bank is never selected");


    options.tier = inputs(profile::Name::fast, nullptr, nullptr, nullptr, nullptr);
    options.tier.env = [](const char* key) { return std::strcmp(key, "STRIX_MOE_EXPERTS_C1") == 0 ? "1" : nullptr; };
    const auto affine = mini::resolve_mini_profile(options, true);
    require(mini::mini_experts_affine4(affine) && !mini::mini_experts_nvfp4(affine),
            "affine banks have a separate explicit selection");
    bool refused_cuda = false;
    try {
        mini::require_mini_expert_consumer(affine, true, false);
    } catch (const std::invalid_argument&) {
        refused_cuda = true;
    }
    require(refused_cuda, "CUDA must refuse HIP affine expert banks");
}
// r65 #1162.1 and the text-only property: with the image recipe unset, every profile resolves to exactly what the
// table without the row resolves (receipt, notice, qualification, fingerprint), so a text run's identity is unchanged,
// and so does any explicit setting of the row (r72 #1162 P2-1); an image request re-admits it: axial@1 is refused
// there under exact and runs, named and stamped unqualified, under fast and turbo.
void test_vision_recipe_row() {
    std::vector<profile::Lever> before;
    for (const auto& lever : mini::kMiniLevers)
        if (lever.name != mini::kMiniVisionRecipe) before.push_back(lever);
    require(before.size() + 1U == mini::kMiniLevers.size(), "one image recipe row");
    profile::Engine without_row = mini::kMiniProfile;
    without_row.table = before;
    mini::MiniWeightOptions options;
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        options.tier = inputs(tier);
        const auto with = mini::resolve_mini_profile(options, true);
        auto old = profile::resolve(without_row, inputs(tier));
        // Compare after the same weight admission step: unavailable StrixPack rows
        // are filtered from the effective receipt, independently of the vision row.
        static_cast<void>(mini::admit_mini_strixpack_receipt(old));
        require(with.summary() == old.summary() && with.tier_notice() == old.tier_notice() &&
                    with.qualification() == old.qualification() && with.fingerprint() == old.fingerprint(),
                "unset image recipe: the text-only resolution is the table's without the row");
        for (const char* recipe : {"axial@1", "legacy", "axial"}) {
            options.tier = inputs(tier);
            options.tier.env = [recipe](const char* key) -> const char* {
                return std::strcmp(key, "STRIX_INKLING2_VISION_RECIPE") == 0 ? recipe : nullptr;
            };
            // The image-only row never reaches a text-only run: startup is not refused and the summary, notice,
            // qualification and fingerprint are those of the unset row, under every profile and for any value.
            const auto resolved = mini::resolve_mini_profile(options, true);
            require(resolved.summary() == with.summary() && resolved.tier_notice() == with.tier_notice() &&
                        resolved.qualification() == with.qualification() &&
                        resolved.fingerprint() == with.fingerprint() && !mini::mini_vision_axial(resolved),
                    "an image recipe setting leaves the text-only resolution unchanged");
            // An image request re-admits the setting: axial@1 runs (stamped unqualified) only under fast / turbo.
            bool refused = false;
            try {
                const auto media = mini::mini_vision_media_tier(resolved);
                require(mini::mini_vision_axial(media) == (std::string_view(recipe) == "axial@1"), "recipe value");
                if (std::string_view(recipe) == "legacy")
                    require(media.fingerprint() == with.fingerprint(), "explicit legacy keeps the identity");
                else
                    require(media.qualification().find("unqualified: inkling2-vision-recipe") != std::string::npos,
                            "axial is stamped unqualified");
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            require(refused == (std::string_view(recipe) == "axial" ||
                                (tier == profile::Name::standard && std::string_view(recipe) == "axial@1")),
                    "an image request under EXACT refuses only the unqualified axial recipe; a malformed value is refused");
        }
    }
}
// The screened-head row: an exact lever, the default in every tier after its RTX identity receipts (builtin the full
// head, which an explicit 0 keeps), bound to the engine after main's rows (the block-candidate row retains its original
// slot), switchable by STRIX_INK_SCREENED_HEAD, refused on a malformed value; the default and the explicit 1 are one
// run identity, the explicit 0 keeps the legacy one.
void test_screened_head_row() {
    const profile::Lever* lever = nullptr;
    std::size_t index = 0;
    for (std::size_t i = 0; i < mini::kMiniProfile.table.size(); ++i)
        if (mini::kMiniProfile.table[i].name == mini::kMiniScreenedHead) {
            lever = &mini::kMiniProfile.table[i];
            index = i;
        }
    require(lever != nullptr && lever->name == "inkling2-mini-screened-head@1" && index == 7U &&
                mini::kMiniProfile.table[6].name == mini::kMiniServedCliRoute &&
                mini::kMiniProfile.table[11].name == strix::spec::kBlockDraftLever.name,
            "screened head row identity and position (the block-candidate row follows the image recipe)");
    require(lever->env == "STRIX_INK_SCREENED_HEAD" && lever->off == "0" && lever->builtin == "0" &&
                lever->kind == profile::Kind::exact && lever->omit_builtin_fingerprint && lever->option.empty(),
            "screened head row is an exact lever, builtin the full head, off switch 0");
    for (std::size_t column = 0; column < profile::kProfileColumns; ++column)
        require(lever->value[column] == (column == 3U ? "" : "1") && lever->ready[column] &&
                    !lever->provisional[column] && lever->runnable[column],
                "every profile column selects the screened head after its RTX identity receipts (turbo inherits fast)");
    const auto in = [](profile::Name tier, const char* value) {
        profile::Inputs inputs;
        inputs.profile = tier;
        inputs.env = [value](const char* key) -> const char* {
            return value != nullptr && std::strcmp(key, "STRIX_INK_SCREENED_HEAD") == 0 ? value : nullptr;
        };
        return inputs;
    };
    mini::MiniWeightOptions options;
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        for (const auto& [value, expected] : {std::pair<const char*, bool>{nullptr, true}, {"0", false}, {"1", true}}) {
            options.tier = in(tier, value);
            for (const bool native : {false, true}) {
                const auto resolution = mini::resolve_mini_profile(options, native);
                require(mini::mini_screened_head(resolution) == expected,
                        "screened head lever resolves one value per tier for every entry point");
                require(resolution.incumbent_identity(), "the lever is a row, not an identity variant");
            }
        }
        // The default is on: it shares the explicit 1's identity and differs from the explicit 0 (the builtin, which the
        // fingerprint omits).
        const auto unset = profile::resolve(mini::kMiniProfile, in(tier, nullptr)).fingerprint();
        require(profile::resolve(mini::kMiniProfile, in(tier, "1")).fingerprint() == unset,
                "an explicit 1 is the default's own run identity");
        require(profile::resolve(mini::kMiniProfile, in(tier, "0")).fingerprint() != unset,
                "an explicit 0 keeps the incumbent full head, a distinct run identity from the default");
    }
    const profile::Engine legacy = legacy_engine();
    profile::Inputs both_off = in(profile::Name::standard, nullptr);  // the other CUDA EXACT default off too
    both_off.env = [](const char* key) -> const char* {
        return std::strcmp(key, "STRIX_INK_ATTN_PROJECTED_BIAS") == 0 || std::strcmp(key, "STRIX_INK_SCREENED_HEAD") == 0 ||
                       std::strcmp(key, "STRIX_INK_PREPARED_ROUND_FOLD") == 0 ||
                       std::strcmp(key, "STRIX_INK_VERIFY_ROWS") == 0
                   ? "0" : nullptr;
    };
    require(profile::resolve(mini::kMiniProfile, both_off).fingerprint() ==
                profile::resolve(legacy, in(profile::Name::standard, nullptr)).fingerprint(),
            "an explicit 0 keeps the legacy identity: the builtin, which the fingerprint omits");
    for (const char* bad : {"yes", "2"}) {
        options.tier = in(profile::Name::fast, bad);
        bool refused = false;
        try {
            static_cast<void>(mini::resolve_mini_profile(options, true));
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        require(refused, "malformed screened head switch must be refused");
    }
}

// The head decision (MiniResidentDecoder::set_screened_head through configure_mini_decoder): lever off (explicit 0) -> the full head
// without building the plane, even where it could be built; on -> screened; a plane that cannot be built -> the full
// head with the reason; the startup field names each state.
void test_screened_head_decision() {
    int builds = 0;
    const auto buildable = [&] { ++builds; return true; };
    require(mini::mini_select_head(false, buildable) == mini::MiniHead{} && builds == 0,
            "lever off: full head, the plane is never built");
    require(mini::mini_select_head(true, buildable) == mini::MiniHead{true, mini::MiniHeadReason::lever} && builds == 1,
            "lever on: screened head");
    require(mini::mini_select_head(true, [] { return false; }) ==
                mini::MiniHead{false, mini::MiniHeadReason::build_refused},
            "lever on, plane refused: full head and why");
    require(mini::mini_head_field({true, mini::MiniHeadReason::lever}) == "screened lever" &&
                mini::mini_head_field({}) == "full lever-off" &&
                mini::mini_head_field({false, mini::MiniHeadReason::build_refused}) == "full build-refused" &&
                mini::mini_head_field({false, mini::MiniHeadReason::kv_slot}) == "full kv-slot" &&
                mini::mini_head_field({true, mini::MiniHeadReason::hip_binding}) == "screened hip-binding" &&
                mini::mini_head_field({false, mini::MiniHeadReason::hip_binding}) == "full hip-binding",
            "head startup field names");
    using strix::serve::resident_screened_pick;
    using strix::serve::resident_screened_rows;
    require(resident_screened_pick(true, true, false, false),
            "a built plane serves a single greedy pick, including verify and partial commit");
    require(!resident_screened_pick(false, true, false, false) &&
                !resident_screened_pick(true, false, false, false) &&
                !resident_screened_pick(true, true, true, false) &&
                !resident_screened_pick(true, true, false, true),
            "single picks need a plane, a pick request and no score reader");
    require(resident_screened_rows(true, false, 8U, 8U) &&
                !resident_screened_rows(true, true, 8U, 8U) &&
                !resident_screened_rows(false, false, 8U, 8U) &&
                !resident_screened_rows(true, false, 9U, 8U) &&
                !resident_screened_rows(true, false, 0U, 8U),
            "verify and cohort windows screen within capacity only on the pick-only head");
    require(mini::mini_screen_lanes(8U, 16U) == 16U && mini::mini_screen_lanes(8U, 4U) == 8U &&
                mini::mini_screen_lanes(0U, 0U) == 1U,
            "screen scratch serves a whole verify window and a whole cohort pass");
    const auto with = [](const char* value) {
        mini::MiniWeightOptions options;
        options.tier = inputs(profile::Name::standard);
        options.tier.env = [value](const char* key) -> const char* {
            return value != nullptr && std::strcmp(key, "STRIX_INK_SCREENED_HEAD") == 0 ? value : nullptr;
        };
        return mini::resolve_mini_profile(options, true);
    };
    {
        FakeDecoder decoder;
        const auto levers = mini::configure_mini_decoder(decoder, with("0"));
        require(levers.head == mini::MiniHead{} && decoder.screen_builds == 0,
                "0: every entry point keeps the full head and builds no plane");
    }
    for (const char* value : {static_cast<const char*>(nullptr), "1"}) {
        FakeDecoder on;
        require(mini::configure_mini_decoder(on, with(value)).head ==
                        mini::MiniHead{true, mini::MiniHeadReason::lever} &&
                    on.screen_builds == 1,
                "unset or 1: the resolved lever reaches the decoder through configure_mini_decoder");
    }
    for (const char* value : {static_cast<const char*>(nullptr), "1"}) {
        FakeDecoder refused;
        refused.builds = false;
        require(mini::configure_mini_decoder(refused, with(value)).head ==
                    mini::MiniHead{false, mini::MiniHeadReason::build_refused},
                "unset or 1 with a plane that cannot be built: the full head, reported build-refused");
    }
}
}  // namespace

// The served route row: the build's behaviour (builtin 1, no profile column sets it) after the RTX receipts q44 / q45; an
// explicit 0 keeps the held-back route. A HIP server takes it only when set explicitly.
void test_served_route() {
    const profile::Lever* lever = nullptr;
    for (const auto& row : mini::kMiniProfile.table)
        if (row.name == mini::kMiniServedCliRoute) lever = &row;
    require(lever != nullptr && lever->name == "inkling2-mini-served-cli-route@1" &&
                lever->env == "STRIX_INK_SERVED_CLI_ROUTE" && lever->builtin == "1" && lever->off == "0" &&
                lever->kind == profile::Kind::bit_changing && !lever->omit_builtin_fingerprint,
            "served route row identity");
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        require(lever->value[static_cast<unsigned>(tier)].empty() && !lever->ready[static_cast<unsigned>(tier)],
                "served route: no profile column sets it (the builtin runs it)");
        for (const char* value : {static_cast<const char*>(nullptr), "0", "1"}) {
            mini::MiniWeightOptions options;
            options.tier.profile = tier;
            options.tier.env = [value](const char* key) -> const char* {
                return std::strcmp(key, "STRIX_INK_SERVED_CLI_ROUTE") == 0 ? value : nullptr;
            };
            const auto resolution = mini::resolve_mini_profile(options, true);
            const bool explicit_on = value != nullptr && std::strcmp(value, "1") == 0;
            const bool on = explicit_on || value == nullptr;
            require(mini::mini_served_cli_route(resolution) == on, "served route: the column, an explicit 1 or 0");
            require(resolution.qualification() == "qualified", "served route: every setting is qualified");
            // The backend's request: every backend runs the resolved value (an explicit 0 keeps the held-back route).
            require(mini::mini_served_route_request(resolution) == on,
                    "served route: every backend takes the resolved value");
            // The command line's resolution: the request stays visible on its own line, never as an effective lever.
            auto cli = resolution;
            mini::mini_cli_decline_served_route(cli);
            const auto* declined = cli.find(mini::kMiniServedCliRoute);
            require(declined != nullptr && declined->value == lever->builtin &&
                        (declined->status == profile::Status::builtin || declined->status == profile::Status::off) &&
                        cli.qualification() == "qualified" && cli.summary().find("served-cli-route") == std::string::npos,
                    "served route: the command line's summary and qualification carry no server-only setting");
            require(mini::mini_served_route_cli_line(cli) ==
                        std::string("strix-served-route/v1 requested ") + (on ? "1" : "0") +
                            " effective n/a (strix-serve only; the command line runs its own route)",
                    "served route: the command line reports the lever as not applicable to its route");
        }
        // A malformed setting is the server's refusal only: the shared resolution (the command line's) does not abort.
        mini::MiniWeightOptions options;
        options.tier.profile = tier;
        options.tier.env = [](const char* key) -> const char* {
            return std::strcmp(key, "STRIX_INK_SERVED_CLI_ROUTE") == 0 ? "2" : nullptr;
        };
        const auto resolution = mini::resolve_mini_profile(options, true);
        bool refused = false;
        try {
            (void)mini::mini_served_cli_route(resolution);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        auto cli = resolution;
        mini::mini_cli_decline_served_route(cli);
        require(refused && mini::mini_served_route_cli_line(cli).find("requested 2 effective n/a") != std::string::npos,
                "served route: a malformed setting is refused by the server and reported by the command line");
    }
}

void test_block_scaled_moe_decode() {
    namespace lp = strix::lowprec;
    using Format = strix::weight::microscaled::MatrixFormat;
    const auto blackwell = lp::block_scaled_decode_capability(lp::capabilities(lp::Device::sm_120));
    require(blackwell.admits(Format::nvfp4) && blackwell.admits(Format::mxfp8) &&
                !blackwell.admits(Format::affine4), "SM120 admits the two native expert formats");
    for (const auto device : {lp::Device::rdna35, lp::Device::sm_89, lp::Device::sm_100})
        require(!lp::block_scaled_decode_capability(lp::capabilities(device)).available(),
                "no SM120 decode image on this device");
    for (const auto name : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        auto request = inputs(name);
        const bool turbo = name == profile::Name::turbo;
        // No backend named (the generic resolution): no startup scope matches, every column keeps its tier below.
        const auto generic = profile::resolve(mini::kMiniProfile, request);
        require(!mini::mini_block_scaled_moe_decode(generic, "cuda"), "no backend: the candidate stays off");
        auto incumbent = mini::kMiniProfile;
        incumbent.table = incumbent.table.first(incumbent.table.size() - 1U);
        require(generic.fingerprint() == profile::resolve(incumbent, request).fingerprint(),
                "the generic resolution keeps the existing profile fingerprint");
        // CUDA (startup-scope row, main decision 2026-12-03): the TURBO column binds the block-scaled image; EXACT and
        // FAST keep their fingerprint; HIP never matches the row (TURBO = FAST there).
        auto cuda = request;
        cuda.backend = "cuda";
        const auto on_cuda = profile::resolve(mini::kMiniProfile, cuda);
        require(mini::mini_block_scaled_moe_decode(on_cuda, "cuda") == turbo &&
                    mini::mini_block_scaled_moe_from_column(on_cuda) == turbo,
                "CUDA: block-scaled decode is the TURBO column default only");
        if (!turbo)
            require(on_cuda.fingerprint() == profile::resolve(mini::kMiniProfile, request).fingerprint() ||
                        on_cuda.find(mini::kMiniBlockScaledMoeDecode)->value == "0",
                    "CUDA EXACT and FAST keep the candidate off");
        auto hip = request;
        hip.backend = "hip";
        const auto on_hip = profile::resolve(mini::kMiniProfile, hip);
        require(!mini::mini_block_scaled_moe_decode(on_hip, "hip") && !mini::mini_block_scaled_moe_from_column(on_hip),
                "HIP: the TURBO column stays FAST's (no row matches, no refusal)");
        if (turbo) {
            auto off = cuda;
            off.env = [](const char* key) -> const char* {
                return std::string_view(key) == "STRIX_INK_MOE_BLOCK_SCALED_DECODE" ? "0" : nullptr;
            };
            const auto disabled = profile::resolve(mini::kMiniProfile, off);
            require(!mini::mini_block_scaled_moe_decode(disabled, "cuda") &&
                        !mini::mini_block_scaled_moe_from_column(disabled),
                    "STRIX_INK_MOE_BLOCK_SCALED_DECODE=0 turns the TURBO default off");
            auto grouped = cuda;
            grouped.env = [](const char* key) -> const char* {
                return std::string_view(key) == "STRIX_INK_WIDE_GROUPED_MOE" ? "1" : nullptr;
            };
            require(!mini::mini_block_scaled_moe_decode(profile::resolve(mini::kMiniProfile, grouped), "cuda"),
                    "an explicit grouped decode image wins over the TURBO column (decline, no refusal)");
            // A resolution that carries the column on a HIP build declines with a receipt instead of refusing.
            require(!mini::mini_block_scaled_moe_decode(on_cuda, "hip"), "HIP declines the TURBO column");
            FakeDecoder decoder;
            static_cast<void>(mini::configure_mini_decoder(decoder, on_cuda));
            require(decoder.block_scaled_decode == (std::string_view(mini::kMiniBuildBackend) == "cuda"),
                    "the TURBO column binds the decoder on the CUDA build only");
            require(decoder.expert_turbo == decoder.block_scaled_decode,
                    "the shared expert GEMM table sees the TURBO tier only where the column binds the image");
            // A CUDA device or build without the SM120 image: the column default declines (the load continues with
            // FAST's MoE and the table's FAST tier); an explicit request still refuses.
            FakeDecoder refusing;
            refusing.refuses_block_scaled = true;
            static_cast<void>(mini::configure_mini_decoder(refusing, strix::moe_core::grouped_w4a4::Activations::bf16,
                false, false, false, false, 0U, false, 0U, false, true, true, false, true));
            require(!refusing.block_scaled_decode && !refusing.expert_turbo,
                    "the TURBO column default declines on a device without the block-scaled image");
            bool refused = false;
            try {
                static_cast<void>(mini::configure_mini_decoder(refusing, strix::moe_core::grouped_w4a4::Activations::bf16,
                    false, false, false, false, 0U, false, 0U, false, true, true));
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            require(refused, "an explicit block-scaled request still refuses on a device without the image");
        }
        request.env = [](const char* key) -> const char* {
            return std::string_view(key) == "STRIX_INK_MOE_BLOCK_SCALED_DECODE" ? "1" : nullptr;
        };
        bool cuda_admitted = false;
        try {
            const auto candidate = profile::resolve(mini::kMiniProfile, request);
            cuda_admitted = mini::mini_block_scaled_moe_decode(candidate, "cuda");
            FakeDecoder decoder;
            static_cast<void>(mini::configure_mini_decoder(decoder, candidate));
            require(decoder.block_scaled_decode &&
                        decoder.w4a4 == strix::moe_core::grouped_w4a4::Activations::bf16 &&
                        decoder.expert_turbo == (name == profile::Name::turbo) &&
                        candidate.qualification().find(std::string(mini::kMiniBlockScaledMoeDecode)) != std::string::npos,
                    "explicit decode image follows the expert tier and has pending qualification");
            bool hip_refused = false;
            try { (void)mini::mini_block_scaled_moe_decode(candidate, "hip"); }
            catch (const std::invalid_argument&) { hip_refused = true; }
            require(hip_refused, "HIP refuses the CUDA candidate");
        } catch (const std::invalid_argument&) {
            require(name == profile::Name::standard, "FAST and TURBO expose the candidate for qualification");
        }
        require(cuda_admitted == (name != profile::Name::standard), "EXACT refuses the bit-changing candidate");
    }
}

void test_startup_profile() {
    using profile::Name;
    using strix::lowprec::TensorWeight;
    using Search = strix::weight::microscaled::Nvfp4ScaleSearch;
    for (const auto name : {Name::standard, Name::fast, Name::turbo}) {
        for (const auto backend : {"cuda", "hip", ""}) {
            for (const auto arch : {"gfx1151", "gfx1150", "sm_120", ""}) {
                mini::MiniWeightOptions options;
                options.tier = inputs(name);
                options.tier.backend = backend;
                options.tier.startup_device = arch;
                const bool hip = options.tier.backend == "hip";
                const bool lossy = name != Name::standard;
                const bool coda = hip && options.tier.startup_device == "gfx1151" && lossy;
                const bool int8_draft = *backend && lossy;
                const auto resolved = mini::resolve_mini_profile(options, *backend != '\0');
                require(mini::mini_expert_nvfp4_policy(resolved) ==
                            (coda ? std::optional{Search::mse_optimal21} : std::nullopt),
                        "coda is scoped to the qualified HIP architecture and tier");
                const auto formats = mini::mini_tensor_weights(resolved, hip);
                require(formats.drafter == (int8_draft ? TensorWeight::int8_row : TensorWeight::bf16) &&
                            !formats.target() && !formats.activation8,
                        "native FAST/TURBO promote only the INT8 draft role");
                if (!lossy) continue;

                options.tier.env = [](const char* key) -> const char* {
                    const std::string_view flag(key);
                    if (flag == "STRIX_MOE_EXPERTS_NVFP4" || flag == "STRIX_INK_TENSOR_DRAFT") return "0";
                    return nullptr;
                };
                const auto off = mini::resolve_mini_profile(options, *backend != '\0');
                require(!mini::mini_experts_nvfp4(off) && mini::mini_tensor_weights(off, hip).drafter == TensorWeight::bf16,
                        "startup A/B switches restore the original storage");
            }
        }
    }
    mini::MiniWeightOptions options;
    options.tier = inputs(Name::fast);
    options.tier.backend = "hip";
    options.tier.startup_device = "gfx1151";
    options.tier.env = [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_MOE_EXPERTS_SP3" ? "1" : nullptr;
    };
    const auto sp3 = mini::resolve_mini_profile(options, true);
    require(!mini::mini_experts_nvfp4(sp3) && mini::mini_experts_sp3(sp3),
            "an explicit expert image takes precedence over automatic coda");
}

void test_cuda_wide_head() {
    using strix::serve::resident_cuda_mma_head_outputs;
    using strix::serve::resident_logit_pitch;
    require(resident_cuda_mma_head_outputs(2304U, 200058U, 201024U) == 200064U &&
                resident_cuda_mma_head_outputs(2304U, 200064U, 200064U) == 200064U &&
                resident_cuda_mma_head_outputs(2304U, 200058U, 200063U) == 0U &&
                resident_cuda_mma_head_outputs(2308U, 200058U, 201024U) == 0U &&
                resident_cuda_mma_head_outputs(0U, 0U, 0U) == 0U &&
                resident_cuda_mma_head_outputs(32U, UINT32_MAX, UINT32_MAX) == 0U,
            "CUDA tiles the physical vocabulary only when resident rows and K allow it");
    require(resident_logit_pitch(false, 2304U, 200058U, 201024U) == 200064U &&
                resident_logit_pitch(true, 2304U, 200058U, 201024U) == 200060U &&
                resident_logit_pitch(false, 2304U, 200058U, 200063U) == 200060U,
            "only CUDA uses the physical MMA pitch");
    for (const auto name : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        auto args = inputs(name);
        const auto baseline = profile::resolve(mini::kMiniProfile, args);
        require(!mini::mini_tensor_weights(baseline, false).wide_bf16_head,
                "padded MMA3 is off before qualification");
        args.env = [](const char* key) -> const char* {
            return std::string_view(key) == "STRIX_RESIDENT_CUDA_HEAD_MMA3" ? "1" : nullptr;
        };
        bool refused = false;
        try {
            const auto candidate = profile::resolve(mini::kMiniProfile, args);
            const auto cuda = mini::mini_tensor_weights(candidate, false);
            require(name != profile::Name::standard && cuda.wide_bf16_head &&
                        !mini::mini_tensor_weights(candidate, true).wide_bf16_head &&
                        candidate.fingerprint() != baseline.fingerprint(),
                    "explicit padded MMA3 is CUDA FAST/TURBO with a distinct identity");
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        require(refused == (name == profile::Name::standard), "EXACT refuses the padded MMA3 head");
    }
}

void test_w6_draft_head() {
    using profile::Name;
    using strix::lowprec::TensorWeight;
    auto defaults = inputs(Name::fast);
    defaults.backend = "hip";
    defaults.startup_device = "gfx1151";
    const auto baseline = mini::mini_tensor_weights(profile::resolve(mini::kMiniProfile, defaults), true);
    require(baseline.drafter == TensorWeight::int8_row && !baseline.w6_draft_head,
            "HIP FAST binds the incumbent INT8 draft backbone");

    auto request = defaults;
    request.env = [](const char* key) -> const char* {
        return std::string_view(key) == "STRIX_INK_W6_DRAFT_HEAD" ? "1" : nullptr;
    };
    const auto candidate = profile::resolve(mini::kMiniProfile, request);
    const auto formats = mini::mini_tensor_weights(candidate, true);
    require(formats.w6_draft_head && formats.drafter == baseline.drafter && !formats.target(),
            "the W6 candidate head changes the draft role only");
    const auto* entry = candidate.find(mini::kMiniW6DraftHead);
    require(entry && profile::declared_identity(entry->lever->identity, entry->value) == strix::lowprec::w6::kSelectorIdentity,
            "the draft head records the existing W6 projection identity");

    auto both = request;
    both.env = [](const char* key) -> const char* {
        const std::string_view flag(key);
        return flag == "STRIX_INK_W6_DRAFT_HEAD" || flag == "STRIX_INK_W6_DRAFT" ? "1" : nullptr;
    };
    const auto combined = mini::mini_tensor_weights(profile::resolve(mini::kMiniProfile, both), true);
    require(combined.w6_draft_head && combined.drafter == TensorWeight::w6_group32 &&
                combined.draft_schedule == strix::lowprec::TensorSchedule::incumbent && !combined.target(),
            "HIP FAST can qualify the W6 backbone and W6 head together through the draft roles");

    const auto refused = [&](const profile::Inputs& options, bool hip) {
        try {
            return !mini::mini_tensor_weights(profile::resolve(mini::kMiniProfile, options), hip).w6_draft_head;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    request.backend = "cuda";
    require(refused(request, false), "CUDA has no HIP draft-head projection");
    request.backend = "hip";
    request.profile = Name::standard;
    require(refused(request, true), "EXACT excludes draft-head quantization");
}

void test_fixed_head_resolver_parity() {
    using strix::serve::ResidentHeadChoice;
    using enum strix::lowprec::TensorActivationPolicy;
    constexpr std::array arms{
        std::pair{"0", ResidentHeadChoice::incumbent}, std::pair{"1", ResidentHeadChoice::w8a16},
        std::pair{"w8a8", ResidentHeadChoice::w8a8}};
    for (const auto& [value, choice] : arms) {
        mini::MiniWeightOptions options;
        options.tier = inputs(profile::Name::fast);
        options.tier.backend = "cuda";
        options.tier.env = [value](const char* name) -> const char* {
            const std::string_view flag(name);
            if (flag == "STRIX_INK_TENSOR_HEAD") return value;
            return flag == "STRIX_INK_TENSOR_ATTENTION" ? "1" : nullptr;
        };
        const auto cli = mini::mini_tensor_weights(mini::resolve_mini_profile(options, true), false);
        for (const auto lanes : {1U, 64U}) {
            const auto server = mini::mini_tensor_weights(options, false, "sm_120", {.context = 4096U, .lanes = lanes});
            require(cli.head_policy().choose(lanes) == choice && server.head_policy().choose(lanes) == choice &&
                    cli.head_policy().fixed_identity() == server.head_policy().fixed_identity() &&
                    cli.attention_activation_policy() == fixed_bf16 &&
                    server.attention_activation_policy() == fixed_bf16,
                    "CLI and server resolve all three FAST head arms with fixed A16 attention");
        }
    }
}

void test_tensor_formats() {
    using strix::lowprec::TensorWeight;
    for (const auto name : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        auto fixed = inputs(name);
        fixed.backend = "cuda";
        fixed.env = [](const char* key) -> const char* {
            const std::string_view flag(key);
            if (flag == "STRIX_INK_TENSOR_HEAD") return "w8a8";
            return flag == "STRIX_INK_TENSOR_ATTENTION" ? "1" : nullptr;
        };
        bool fixed_refused = false;
        try {
            const auto resolved = profile::resolve(mini::kMiniProfile, fixed);
            const auto formats = mini::mini_tensor_weights(resolved, false);
            mini::MiniWeightOptions options;
            options.tier = fixed;
            const auto startup = mini::mini_tensor_weights(options, false, "sm_120", {.context = 4096U, .lanes = 32U});
            using enum strix::lowprec::TensorActivationPolicy;
            require(formats.head == TensorWeight::int8_row && formats.head_activation8() &&
                    formats.head_activation_policy() == fixed_int8 &&
                    formats.attention_activation_policy() == fixed_bf16 &&
                    startup.head_policy().fixed_identity() == formats.head_policy().fixed_identity() &&
                    startup.head_activation_policy() == formats.head_activation_policy() &&
                    startup.attention_activation_policy() == formats.attention_activation_policy(),
                    "CLI and server weight resolution agree with an explicit W8A8 head and A16 attention");
        } catch (const std::invalid_argument&) {
            fixed_refused = true;
        }
        require(fixed_refused == (name == profile::Name::standard), "fixed W8A8 preserves EXACT");
        bool hip_refused = false;
        try {
            (void)mini::mini_tensor_weights(profile::resolve(mini::kMiniProfile, fixed), true);
        } catch (const std::invalid_argument&) {
            hip_refused = true;
        }
        require(hip_refused, "fixed W8A8 head is CUDA-only");

        auto alone = inputs(name);
        alone.env = [](const char* key) -> const char* {
            return std::string_view(key) == "STRIX_INK_TENSOR_W8A8" ? "1" : nullptr;
        };
        bool refused_without_image = false;
        try {
            (void)mini::mini_tensor_weights(profile::resolve(mini::kMiniProfile, alone), false);
        } catch (const std::invalid_argument&) {
            refused_without_image = true;
        }
        require(refused_without_image == (name != profile::Name::fast),
                "CUDA FAST records a decline for general W8A8; TURBO requires an image");
        const auto defaults = profile::resolve(mini::kMiniProfile, inputs(name));
        const auto inactive = mini::mini_tensor_weights(defaults, false);
        require(!inactive.target() && !inactive.activation8 && inactive.drafter == TensorWeight::bf16,
                "formats await scoped qualification");
        auto pending = inputs(name);
        pending.allow_pending = true;
        // Keep the pending W6 candidates off so the W8 cells are isolated.
        pending.env = [](const char* key) -> const char* {
            const std::string_view k = key;
            return k == "STRIX_INK_TENSOR_W8A8" || k == "STRIX_INK_W6_TILED_ATTENTION" ||
                    k == "STRIX_INK_W6_DRAFT" || k == "STRIX_INK_W6_DRAFT_SPLIT_K4" ||
                    k == "STRIX_INK_W6_DRAFT_HEAD" ? "0" : nullptr;
        };
        const auto offered = profile::resolve(mini::kMiniProfile, pending);
        const auto trial = mini::mini_tensor_weights(offered, true);
        const bool lossy = name != profile::Name::standard;
        require((trial.head == TensorWeight::int8_row) == lossy &&
                (trial.qkvr == TensorWeight::e4m3_row) == lossy && (trial.wo == TensorWeight::e4m3_row) == lossy &&
                (trial.drafter == TensorWeight::int8_row) == lossy && !trial.activation8,
                "pending cells run in FAST and TURBO qualification only");
        auto request = inputs(name);
        request.env = [](const char* key) -> const char* {
            const std::string_view flag(key);
            return flag.starts_with("STRIX_INK_TENSOR_") && flag != "STRIX_INK_TENSOR_W8A8" ? "1" : nullptr;
        };
        const auto candidate = profile::resolve(mini::kMiniProfile, request);
        if (name == profile::Name::standard) {
            bool refused = false;
            try { (void)mini::mini_tensor_weights(candidate, false); }
            catch (const std::invalid_argument&) { refused = true; }
            require(refused, "EXACT refuses packed projection weights");
            continue;
        }
        const auto cuda = mini::mini_tensor_weights(candidate, false);
        const auto hip = mini::mini_tensor_weights(candidate, true);
        require(cuda.head == TensorWeight::int8_row && cuda.drafter == TensorWeight::int8_row &&
                cuda.qkvr == TensorWeight::e4m3_row && cuda.wo == TensorWeight::e4m3_row &&
                hip.head == TensorWeight::int8_row && hip.drafter == TensorWeight::int8_row &&
                hip.qkvr == TensorWeight::e4m3_row && hip.wo == TensorWeight::e4m3_row,
                "FAST and TURBO use the backend's TOML formats");
        require(!cuda.activation8 && !hip.activation8 && cuda.head_activation8() == (name == profile::Name::turbo) &&
                    !hip.head_activation8(),
                "the explicit CUDA INT8 head uses A8 only at wide M without changing other roles");
        require(!cuda.attention_candidate && !hip.attention_candidate, "attention schedule is pending by default");

        auto optimized = inputs(name);
        optimized.env = [](const char* key) -> const char* {
            const std::string_view flag(key);
            if (flag == "STRIX_ROW_WEIGHT_ATTENTION") return "1";
            if (flag == "STRIX_INK_TENSOR_ATTENTION") return "1";
            return nullptr;
        };
        const auto on = profile::resolve(mini::kMiniProfile, optimized);
        optimized.env = [](const char* key) -> const char* {
            return std::string_view(key) == "STRIX_INK_TENSOR_ATTENTION" ? "1" : nullptr;
        };
        const auto off = profile::resolve(mini::kMiniProfile, optimized);
        require(mini::mini_tensor_weights(on, false).attention_candidate &&
                mini::mini_tensor_weights(on, true).attention_candidate &&
                !mini::mini_tensor_weights(off, false).attention_candidate &&
                on.fingerprint() != off.fingerprint(), "separate identity for the pending attention schedule");

        for (const std::string_view flag : {"STRIX_INK_TENSOR_HEAD", "STRIX_INK_TENSOR_ATTENTION",
                                           "STRIX_INK_TENSOR_DRAFT"}) {
            auto isolated = inputs(name);
            isolated.env = [flag](const char* key) -> const char* {
                const std::string_view other(key);
                if (other == flag) return "1";
                return other.starts_with("STRIX_INK_TENSOR_") ? "0" : nullptr;
            };
            const auto one = profile::resolve(mini::kMiniProfile, isolated);
            for (const bool hip_backend : {false, true}) {
                const auto formats = mini::mini_tensor_weights(one, hip_backend);
                require((formats.head == TensorWeight::int8_row) == (flag == "STRIX_INK_TENSOR_HEAD") &&
                        formats.head_activation8() == (!hip_backend && name == profile::Name::turbo &&
                                                       flag == "STRIX_INK_TENSOR_HEAD") &&
                        formats.attention() == (flag == "STRIX_INK_TENSOR_ATTENTION") &&
                        (formats.drafter == TensorWeight::int8_row) == (flag == "STRIX_INK_TENSOR_DRAFT"),
                        "one switch controls one weight role");
            }
        }

        request.env = [](const char* key) -> const char* {
            return std::string_view(key).starts_with("STRIX_INK_TENSOR_") ? "1" : nullptr;
        };
        const auto wide = profile::resolve(mini::kMiniProfile, request);
        const auto cuda_wide = mini::mini_tensor_weights(wide, false);
        const auto hip_wide = mini::mini_tensor_weights(wide, true);
        require(cuda_wide.activation8 == (name == profile::Name::turbo) && cuda_wide.head == cuda.head && cuda_wide.qkvr == cuda.qkvr &&
                cuda_wide.wo == cuda.wo && hip_wide.activation8 && hip_wide.head == TensorWeight::int8_row &&
                hip_wide.qkvr == TensorWeight::int8_row && hip_wide.wo == TensorWeight::int8_row,
                "CUDA FAST declines the general W8A8 switch and HIP retains its existing operand selection");
        if (name == profile::Name::fast) {
            require(std::ranges::any_of(profile::process_declines().snapshot(), [](const auto& decline) {
                return decline.lever == mini::kMiniTensorW8A8 && decline.requested == "1" &&
                       decline.effective == "0" && decline.regime == "CUDA FAST";
            }), "CUDA FAST records the incompatible general W8A8 selection");
        }
    }
}

int main() {
    try {
        test_row();
        test_wide_expert_batch_decode();
        test_cuda_fixed_grouped_switch();
        test_cuda_fixed_grouped_regime();
        test_cuda_fixed_grouped_resolution();
        test_fixed_grouped_row_widths();
    test_hip_grouped_fp16();
        test_block_scaled_moe_decode();
        test_tensor_formats();
        test_fixed_head_resolver_parity();
        test_w6_draft_head();
        test_cuda_wide_head();
        test_startup_profile();
        test_prompt_fp8_resolution();
        test_prefill_measurement_options();
        test_exact_decode_launch_switches();
        test_exact_expert_batch_decode_widths();
        test_vision_recipe_row();
        test_served_route();
        test_resolution();
        test_ladder();
        test_promotion_key();
        test_combine_image();
        test_controller_planes();
        test_configure();
        test_route_prune();
        test_route_ksplit();
        test_round_fold_admission();
        test_projected_bias();
        test_verify_rows();
        test_all_on_records();
        test_narrow_experts();
        test_screened_head_row();
        test_screened_head_decision();
        test_dense_a4w4();
    } catch (const std::exception& error) {
        std::cerr << "inkling2-mini-moe-lever: " << error.what() << '\n';
        return 1;
    }
    std::cout << "inkling2-mini-moe-lever: ok\n";
    return 0;
}
