#include "strix/serve/resident_expert_route.hpp"
#include "moe_core/grouped_decode_plan.hpp"
#include "inkling2/inkling2_mini_resident_route.hpp"
#include "inkling2/inkling2_mini_schedule.hpp"
#include "inkling2/inkling2_mini_weight_options.hpp"
#include "strix/env_arms.hpp"
#include "strix/exec/cohort_limits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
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

void test_exact_grouped_decode_widths() {
    namespace grouped = strix::moe_core::grouped_decode;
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

// The engine resolves the W4A4 row: an unbound table would ignore STRIX_INK_MOE_W4A4 at every prompt length.
void test_wide_grouped_decode() {
    namespace lp = strix::lowprec;
    using enum strix::weight::microscaled::MatrixFormat;
    const auto capability = lp::grouped_decode_capability(lp::capabilities(lp::Device::sm_120));
    require(!capability.admits(32U, nvfp4) && capability.admits(33U, nvfp4) &&
            capability.admits(strix::exec::kCohortTableMaxRows, mxfp8) &&
            !capability.admits(strix::exec::kCohortTableMaxRows + 1U, mxfp8) && !capability.admits(64U, sp3),
            "grouped BF16 decode only admits the implemented widths and weight storage");
    const auto hip = lp::grouped_decode_capability(lp::capabilities(lp::Device::gfx1151));
    require(!hip.admits(7U, nvfp4) && hip.admits(8U, nvfp4) && hip.admits(64U, mxfp8) &&
            !hip.admits(64U, affine4), "HIP WMMA candidate covers the declared packed formats");
    require(!lp::grouped_decode_capability(lp::capabilities(lp::Device::sm_90)).admits(64U, nvfp4),
            "unbound grouped decode devices decline the candidate");
    const auto reg = lp::hip_register_decode_capability("gfx1151:xnack-");
    require(reg.register_wmma && !reg.shares_prefill_program() && hip.shares_prefill_program() &&
            reg.admits(1U, nvfp4) && reg.admits(2U, mxfp8) &&
            reg.admits(17U, nvfp4) && reg.admits(64U, mxfp8) && !reg.admits(0U, nvfp4) &&
            !reg.admits(64U, sp3) && !lp::hip_register_decode_capability("gfx1150").register_wmma,
            "register WMMA admits supported formats at target and verify widths on gfx1151");
    for (const auto name : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        auto args = inputs(name);
        auto baseline = profile::resolve(mini::kMiniProfile, args);
        require(!mini::mini_wide_grouped_moe(baseline), "wide grouped MoE defaults to off before qualification");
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
    }
}

void test_row() {
    require(mini::kMiniProfile.table.size() == mini::kMiniLevers.size(), "Inkling lever table bound to the engine");
    require(mini::kMiniProfile.table.size() == 46U, "Inkling profile includes the pending padded CUDA head and the integ34 levers");
    require(mini::kMiniLevers[11].name == mini::kMiniVisionRecipe, "image recipe sits before the block-candidate row");
    require(mini::kMiniLevers[12].name == strix::spec::kBlockDraftLever.name &&
                mini::kMiniLevers[13].name == strix::weight::kAttentionHeadSP4Lever.name &&
                mini::kMiniLevers[14].name == strix::weight::kAttentionHeadSP3Lever.name &&
                mini::kMiniLevers[15].name == strix::weight::kAttentionHeadSP2Lever.name &&
                mini::kMiniLevers[16].name == strix::weight::kLowBitFoldedScaleLever.name &&
                mini::kMiniLevers[17].name == strix::weight::kLowBitRowsSelectLever.name,
            "existing block row retains its slot and StrixPack and both low-bit candidates are bound");
    require(mini::kMiniLevers[18].name == mini::kMiniLowBitHead, "the SP4 fixed-table head row follows rows-select");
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

    // strix-serve resolves under a model preset, which admits only ready cells: the server selects what the CLI
    // selects for the same prompt (BF16 tile on gfx1151 in every tier since TURBO carries no iu4 cell).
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
    bool prune = false, block_scaled_decode = false;
    void enable_block_scaled_moe_decode() { block_scaled_decode = true; }
    void set_route_prune(bool selected) { prune = selected; }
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
// The verify rows row: an exact lever, opt-in (off in every tier, builtin the per-row incumbent), bound to the engine,
// switchable by STRIX_INK_VERIFY_ROWS, refused on a malformed value, and reaching the decoder through the one helper.
// The block-candidate row follows the image recipe.
void test_verify_rows() {
    const auto& row = *std::find_if(mini::kMiniLevers.begin(), mini::kMiniLevers.end(),
                                    [](const auto& lever) { return lever.name == mini::kMiniVerifyRows; });
    require(row.name == mini::kMiniVerifyRows && row.name == "inkling2-mini-verify-rows@1", "verify rows row identity");
    require(mini::kMiniLevers[12].name == strix::spec::kBlockDraftLever.name, "the block-candidate row follows the image recipe");
    require(row.env == "STRIX_INK_VERIFY_ROWS" && row.off == "0" && row.builtin == "0" &&
                row.kind == profile::Kind::exact, "verify rows row is an exact lever with an off switch");
    for (std::size_t column = 0; column < profile::kProfileColumns; ++column)
        require(row.value[column] == (column == 0U ? "2" : "") && row.ready[column] == (column == 0U) &&
                    !row.provisional[column] && row.runnable[column],
                "the EXACT column selects the lanes pick level (gfx1151 identity receipt); FAST / TURBO wait for the "
                "re-sealed CUDA promotion keys");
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
                mini::kMiniProfile.table[12].name == strix::spec::kBlockDraftLever.name,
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
        const auto defaults = profile::resolve(mini::kMiniProfile, request);
        require(!mini::mini_block_scaled_moe_decode(defaults, "cuda"), "candidate defaults off in every profile");
        auto incumbent = mini::kMiniProfile;
        incumbent.table = incumbent.table.first(incumbent.table.size() - 1U);
        require(defaults.fingerprint() == profile::resolve(incumbent, request).fingerprint(),
                "the disabled candidate preserves the existing profile fingerprint");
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
                        candidate.qualification().find(std::string(mini::kMiniBlockScaledMoeDecode)) != std::string::npos,
                    "decode binding leaves prefill alone and has pending qualification");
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

void test_tensor_formats() {
    using strix::lowprec::TensorWeight;
    for (const auto name : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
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
        require(refused_without_image, "W8A8 requires FAST/TURBO and a resident row-weight image");
        const auto defaults = profile::resolve(mini::kMiniProfile, inputs(name));
        const auto inactive = mini::mini_tensor_weights(defaults, false);
        require(!inactive.target() && !inactive.activation8 && inactive.drafter == TensorWeight::bf16,
                "formats await scoped qualification");
        auto pending = inputs(name);
        pending.allow_pending = true;
        // The HIP W6 trial schedules are pending in the same bands; keep them off so the W8 cells are isolated.
        pending.env = [](const char* key) -> const char* {
            const std::string_view k = key;
            return k == "STRIX_INK_TENSOR_W8A8" || k == "STRIX_INK_W6_TILED_ATTENTION" ||
                    k == "STRIX_INK_W6_DRAFT_SPLIT_K4" ? "0" : nullptr;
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
        require(!cuda.activation8 && !hip.activation8 && cuda.head_activation8() && !hip.head_activation8(),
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
                        formats.head_activation8() == (!hip_backend && flag == "STRIX_INK_TENSOR_HEAD") &&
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
        require(cuda_wide.activation8 && cuda_wide.head == cuda.head && cuda_wide.qkvr == cuda.qkvr &&
                cuda_wide.wo == cuda.wo && hip_wide.activation8 && hip_wide.head == TensorWeight::int8_row &&
                hip_wide.qkvr == TensorWeight::int8_row && hip_wide.wo == TensorWeight::int8_row,
                "only explicit FAST and TURBO use native W8A8 by backend");
    }
}

int main() {
    try {
        test_row();
        test_wide_grouped_decode();
        test_block_scaled_moe_decode();
        test_tensor_formats();
        test_cuda_wide_head();
        test_startup_profile();
        test_prompt_fp8_resolution();
        test_prefill_measurement_options();
        test_exact_decode_launch_switches();
        test_exact_grouped_decode_widths();
        test_vision_recipe_row();
        test_served_route();
        test_resolution();
        test_ladder();
        test_promotion_key();
        test_combine_image();
        test_controller_planes();
        test_configure();
        test_route_prune();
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
