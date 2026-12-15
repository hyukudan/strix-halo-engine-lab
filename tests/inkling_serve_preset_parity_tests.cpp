// CLI values = server values for STRIX_SERVE_PRESET: the command line (apps/inkling2_mini_cli.hpp) and the server
// (src/inkling2/inkling2_mini_serve.cpp) both bind the set through bind_mini_serve_preset and page K/V through
// mini_preset_kv_paged (the set's K/V default follows the resolved paging), then bind the process K/V writer. This test drives both call sequences over the env combinations
// (set on/off, explicit member overrides, --kv given/absent, STRIX_INK_KV_PAGED explicit, profile exact/fast/turbo,
// CUDA/HIP) and checks identical members, K/V request, paged flag, K/V resolution and refusal; and that both sources
// call the shared binder (no private copy of the set binding).
#include "inkling2/inkling2_mini_serve_preset.hpp"
#include "inkling2/inkling2_mini_weight_options.hpp"
#include "strix/env_arms.hpp"
#include "strix/profiles/inkling2_mini.hpp"
#include "strix/profile/drafter.hpp"
#include "strix/serve/resident_kv.hpp"
#include "strix/spec/draft/fixed_depth.hpp"

#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>

using namespace strix;
using namespace strix::inkling2;
namespace kvp = session::kv_precision;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL " << what << '\n';
    }
}

struct Outcome {
    bool refused = false;
    bool baseline = false;
    std::map<std::string, std::string> members;
    std::optional<kvp::Precision> kv_value;
    bool kv_native = false;
    std::string kv_spelling;
    bool paged = false;
    std::string kv_word;
    std::string receipt;
    unsigned writer = 0U;
    bool kv_declined = false;  // the resident decoder's startup admission (serve::resident_kv_backend_decline)
    std::string drafter;  // shared drafter lever draft.split-kv-window through the bound lookup
    bool operator==(const Outcome&) const = default;
};

using Env = std::map<std::string, std::string>;

// The CUDA TURBO pipeline members (draft/verify overlap, lagged reply, window append, prologue PDL).
constexpr std::array<const char*, 4> kTurboPipelineSwitches{
    "STRIX_SERVE_ROUND_CHAIN", "STRIX_SPEC_LAGGED_COMMIT", "STRIX_SERVE_PREPARED_GQA_WINDOW_APPEND",
    "STRIX_SERVE_PREPARED_GQA_PROLOGUE_PDL"};

profile::Lookup lookup_of(const Env& env) {
    // Each case is one process start: the CUDA TURBO program exports its fixed depth band, so drop a value a
    // previous case exported (an explicit value in `env` is still read through the lookup).
    env_arms::set_env("STRIX_SERVE_FIXED_DEPTH", std::nullopt);
    env_arms::set_env("STRIX_SERVE_DECODING_GROUP_ROWS", std::nullopt);
    env_arms::set_env("STRIX_MOE_EXPERT_GEMM", std::nullopt);
    for (const char* pipeline : kTurboPipelineSwitches) env_arms::set_env(pipeline, std::nullopt);
    return [&env](const char* key) -> const char* {
        const auto it = env.find(key);
        return it == env.end() ? nullptr : it->second.c_str();
    };
}

Outcome finish(bool on, const profile::Lookup& bound, const kvp::Request& request, std::string_view backend,
               profile::Name tier, std::ostringstream& receipt) {
    Outcome o;
    o.baseline = on;
    for (const auto& m : kMiniServePresetMembers)
        if (const char* v = profile::environment(bound, m.env)) o.members[std::string(m.env)] = v;
    // The drafter reads its lever through the same bound lookup (dflash Resident's env argument).
    try {
        o.drafter = profile::drafter::split_kv_window(tier, backend == "hip", bound) ? "1" : "0";
    } catch (const std::invalid_argument& e) {
        o.drafter = std::string("refused: ") + e.what();
    }
    for (const auto& m : kMiniServePresetCudaMembers)
        if (const char* v = profile::environment(bound, m.env)) o.members[std::string(m.env)] = v;
    kvp::Request kv = request;
    o.paged = mini_preset_kv_paged(on, backend, tier, 0U, kv, false);
    o.kv_value = kv.value;
    o.kv_native = kv.native;
    o.kv_spelling = kv.spelling;
    try {
        const auto res = resolve_mini_kv(tier, kv, backend, o.paged);
        o.kv_word = std::string(kvp::word(res.precision)) + "@" + res.form;
        o.writer = static_cast<unsigned>(serve::resident_kv_writer(res));
        o.kv_declined = serve::resident_kv_backend_decline(mini_kv_form(res), o.paged, backend == "cuda",
                                                           serve::cuda_paged_quantized_kv_probe()) !=
                        serve::ResidentKvDecline::none;
    } catch (const std::exception& e) {
        o.kv_word = std::string("error: ") + e.what();
    }
    o.receipt = receipt.str();
    return o;
}

// The server sequence (inkling2_mini_serve.cpp): requested tier from --profile, bind, then K/V.
Outcome server(const Env& env, std::optional<std::string> kv, std::string_view backend, profile::Name tier) {
    profile::Lookup lookup = lookup_of(env);
    kvp::Request request;
    if (kv) kvp::set(request, *kv);
    std::ostringstream receipt;
    try {
        const bool on = bind_mini_serve_preset(tier, backend, lookup, &receipt);
        return finish(on, lookup, request, backend, tier, receipt);
    } catch (const std::invalid_argument&) {
        Outcome o;
        o.refused = true;
        return o;
    }
}

// The command-line sequence (apps/inkling2_mini_cli.hpp): optional --profile (unset = default), bind, then K/V.
Outcome cli(const Env& env, std::optional<std::string> kv, std::string_view backend, std::optional<profile::Name> tier) {
    profile::Lookup lookup = lookup_of(env);
    kvp::Request request;
    if (kv) kvp::set(request, *kv);
    std::ostringstream receipt;
    const auto requested = tier.value_or(profile::Name::standard);
    try {
        const bool on = bind_mini_serve_preset(requested, backend, lookup, &receipt);
        return finish(on, lookup, request, backend, requested, receipt);
    } catch (const std::invalid_argument&) {
        Outcome o;
        o.refused = true;
        return o;
    }
}

// Both STRIX_SERVE_PRESET stages of the one dispatcher, in the order the command line and the server call them: the
// option stage (turbo-wide binds, unknown refused) with the explicit --profile, the model default when none was given
// or bound, then the tier stage (wide binds). Process exports are discarded (the test lookup carries every value).
struct Dispatch {
    bool refused = false;
    std::string error;
    std::optional<profile::Name> tier;
    bool wide = false;
    std::string receipt;
    bool operator==(const Dispatch&) const = default;
};
Dispatch dispatch(const Env& env, std::string_view backend, std::optional<profile::Name> tier) {
    Dispatch d;
    profile::Lookup lookup = lookup_of(env);
    std::ostringstream receipt;
    try {
        const auto opt = bind_mini_serve_preset_options(backend, tier, false, false, &receipt, lookup,
                                                        [](const char*, const char*) { return true; });
        if (!tier) {
            tier = profile::parse(model_data::inkling2_mini::presets::default_);
            if (opt.kind == MiniServePreset::none && profile::serve_preset::requested(lookup).empty())
                (void)bind_mini_serve_preset_options(backend, tier, false, false, &receipt, lookup,
                                                     [](const char*, const char*) { return true; });
        }
        d.wide = bind_mini_serve_preset(*tier, backend, lookup, &receipt);
        d.tier = tier;
    } catch (const std::invalid_argument& e) {
        d.refused = true;
        d.error = e.what();
    }
    d.receipt = receipt.str();
    return d;
}

std::string source(const char* rel) {
    std::ifstream in(std::string(STRIX_SOURCE_DIR) + "/" + rel);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

}  // namespace

int main() {
    // One dispatcher: {wide, turbo-wide, junk} x {command line, server} x {cuda, hip}. Neither sub-binder refuses the
    // other's value; an unknown value is refused once (by the dispatcher); CLI = server for every cell.
    for (const char* value : {"wide", "turbo-wide", "junk"})
        for (const char* backend : {"cuda", "hip"})
            for (const auto tier : std::array<std::optional<profile::Name>, 3>{std::nullopt, profile::Name::fast,
                                                                               profile::Name::turbo}) {
                const Env env{{"STRIX_SERVE_PRESET", value}};
                const auto c = dispatch(env, backend, tier), s = dispatch(env, backend, tier);
                const std::string cell = std::string(value) + "/" + backend + "/" +
                                         (tier ? profile::name(*tier) : std::string("default"));
                check(c == s, "dispatcher CLI = server " + cell);
                const std::string_view v(value), b(backend);
                if (v == "junk") {
                    check(c.refused && c.error.find("is not a preset") != std::string::npos, "unknown refused " + cell);
                } else if (v == "turbo-wide") {
                    const bool ok = b == "hip" && (!tier || *tier == profile::Name::turbo);
                    check(c.refused != ok, "turbo-wide admission " + cell);
                    check(c.error.find("expects wide") == std::string::npos, "wide binder ignores turbo-wide " + cell);
                    if (ok)
                        check(c.tier == profile::Name::turbo && !c.wide &&
                                  c.receipt.find("strix-serve-preset/v1 preset=turbo-wide") != std::string::npos &&
                                  c.receipt.find("[serve-preset") == std::string::npos,
                              "turbo-wide binds only its table " + cell);
                } else {
                    check(c.error.find("is not a preset") == std::string::npos, "turbo-wide table ignores wide " + cell);
                    if (tier) {
                        check(!c.refused && c.wide && c.receipt.find("strix-serve-preset/v1") == std::string::npos,
                              "wide binds only its set " + cell);
                        check((c.receipt.find("[serve-preset-cuda]") != std::string::npos) == (b == "cuda"),
                              "wide CUDA members only on cuda " + cell);
                    }
                }
            }
    // Unset preset: HIP binds turbo-wide on TURBO and fast-wide on FAST (incl. omitted --profile default);
    // CUDA TURBO binds the pure-schedule round pipeline (kMiniServeTurboPipeline) by default; CLI = server.
    for (const char* backend : {"cuda", "hip"})
        for (const auto tier : std::array<std::optional<profile::Name>, 3>{std::nullopt, profile::Name::fast,
                                                                           profile::Name::turbo}) {
            const Env unset{};
            const auto c = dispatch(unset, backend, tier), s = dispatch(unset, backend, tier);
            const bool hip = std::string_view(backend) == "hip";
            const bool turbo_hip = hip && tier == profile::Name::turbo;
            const bool fast_hip = hip && (!tier || *tier == profile::Name::fast);
            const bool turbo_cuda = !hip && tier == profile::Name::turbo;
            check(c == s && !c.refused && !c.wide, "unset dispatch CLI = server, no refusal");
            check((c.receipt.find("strix-serve-preset/v1 preset=turbo-wide(tier-default)") != std::string::npos) ==
                      turbo_hip,
                  "unset preset binds turbo-wide only as the HIP TURBO default");
            check((c.receipt.find("strix-serve-preset/v1 preset=fast-wide(tier-default)") != std::string::npos) ==
                      fast_hip,
                  "unset preset binds fast-wide as the HIP FAST default");
            check((c.receipt.find("[serve-turbo-wide-pipeline] 1(tier-default)") != std::string::npos) == turbo_cuda,
                  "unset preset binds the CUDA TURBO round pipeline by default");
        }
    const Env base_off{};
    const Env base_on{{"STRIX_SERVE_PRESET", "wide"}};
    // TURBO on HIP adds the W6 register-B member (with the tiled W6 attention it requires); FAST does not, CUDA skips
    // it (HIP-only body); an explicit value wins.
    for (const auto tier : {profile::Name::fast, profile::Name::turbo}) {
        Env explicit_off = base_on;
        explicit_off["STRIX_INK_W6_REGISTER_B"] = "0";
        for (const Env* env : std::array<const Env*, 2>{&base_on, &explicit_off}) {
            profile::Lookup lookup = lookup_of(*env);
            std::ostringstream receipt;
            static_cast<void>(bind_mini_serve_preset(tier, "hip", lookup, &receipt));
            const char* v = profile::environment(lookup, "STRIX_INK_W6_REGISTER_B");
            const bool want_on = tier == profile::Name::turbo && env == &base_on;
            const char* tiled = profile::environment(lookup, "STRIX_INK_W6_TILED_ATTENTION");
            check(tier != profile::Name::turbo || (tiled && std::string_view(tiled) == "1"),
                  "preset binds the tiled W6 attention register-B requires");
            profile::Lookup cuda_lookup = lookup_of(*env);
            std::ostringstream cuda_receipt;
            static_cast<void>(bind_mini_serve_preset(tier, "cuda", cuda_lookup, &cuda_receipt));
            const char* cv = profile::environment(cuda_lookup, "STRIX_INK_W6_REGISTER_B");
            check(env == &base_on ? cv == nullptr : cv != nullptr, "CUDA skips the HIP-only register-B member");
            check(want_on ? (v && std::string_view(v) == "1") : (!v || std::string_view(v) != "1"),
                  "preset W6 register-B member follows the tier");
            // The CUDA TURBO decode program: the W8A8 row band and the fixed depth 512-row band bind only under
            // TURBO on CUDA; HIP never binds them.
            const bool cuda_turbo = tier == profile::Name::turbo;
            const char* w8 = profile::environment(cuda_lookup, "STRIX_INK_TENSOR_W8A8");
            const char* depth = profile::environment(cuda_lookup, "STRIX_SERVE_FIXED_DEPTH");
            check(cuda_turbo ? (w8 && std::string_view(w8) == "band") : (!w8 || std::string_view(w8) != "band"),
                  "CUDA TURBO program binds the W8A8 row band");
            check(cuda_turbo ? (depth && std::string_view(depth) == "512") : (!depth || std::string_view(depth) != "512"),
                  "CUDA TURBO program binds the 512-row fixed depth band");
            const char* group_rows = profile::environment(cuda_lookup, "STRIX_SERVE_DECODING_GROUP_ROWS");
            check(cuda_turbo ? (group_rows && std::string_view(group_rows) == "8192") : group_rows == nullptr,
                  "CUDA TURBO program binds the 8192-row decoding prompt groups");
            // The round pipeline is the CUDA TURBO wide default (switch_set::Set::tier_default); FAST never binds it.
            for (const char* pipeline : kTurboPipelineSwitches) {
                const char* bound = profile::environment(cuda_lookup, pipeline);
                check(cuda_turbo ? (bound && std::string_view(bound) == "1") : bound == nullptr,
                      std::string("CUDA TURBO wide binds by default (FAST never) ") + pipeline);
                check(profile::environment(lookup, pipeline) == nullptr, std::string("HIP skips ") + pipeline);
            }
            check((cuda_receipt.str().find("[serve-turbo-wide-pipeline] 1(tier-default) members:") !=
                   std::string::npos) == cuda_turbo,
                  "CUDA TURBO wide receipt lists the pipeline members as the tier default");
            check(receipt.str().find("serve-turbo-wide-pipeline") == std::string::npos,
                  "HIP receipt carries no pipeline line");
            const char* hip_w8 = profile::environment(lookup, "STRIX_INK_TENSOR_W8A8");
            check(!hip_w8 || std::string_view(hip_w8) != "band", "HIP skips the CUDA W8A8 row band member");
        }
    }
    {
        Env env = base_on;
        env["STRIX_SERVE_TURBO_WIDE_PIPELINE"] = "1";
        env[kTurboPipelineSwitches[0]] = "0";
        const auto s = server(env, std::nullopt, "cuda", profile::Name::turbo);
        const auto c = cli(env, std::nullopt, "cuda", profile::Name::turbo);
        check(s == c && !s.refused, "explicit CUDA TURBO wide pipeline: CLI = server");
        auto lookup = lookup_of(env);
        static_cast<void>(bind_mini_serve_preset(profile::Name::turbo, "cuda", lookup));
        for (const char* pipeline : kTurboPipelineSwitches) {
            const char* bound = profile::environment(lookup, pipeline);
            check(bound && std::string_view(bound) == (pipeline == kTurboPipelineSwitches[0] ? "0" : "1"),
                  std::string("explicit CUDA pipeline member ") + pipeline);
        }
    }
    // OFF controls: STRIX_SERVE_TURBO_WIDE_PIPELINE=0 or STRIX_SERVE_PRESET=off drops the whole pipeline, a member's
    // own =0 drops that member only; unset preset on CUDA TURBO binds the pipeline by default; CLI = server in each.
    {
        Env set_off = base_on;
        set_off["STRIX_SERVE_TURBO_WIDE_PIPELINE"] = "0";
        Env member_off = base_on;
        member_off[kTurboPipelineSwitches[1]] = "0";
        Env preset_off{{"STRIX_SERVE_PRESET", "off"}};
        Env unset_pipe_off{{"STRIX_SERVE_TURBO_WIDE_PIPELINE", "0"}};
        for (const Env* env : std::array<const Env*, 5>{&set_off, &member_off, &base_off, &preset_off, &unset_pipe_off}) {
            const auto s = server(*env, std::nullopt, "cuda", profile::Name::turbo);
            const auto c = cli(*env, std::nullopt, "cuda", profile::Name::turbo);
            check(s == c && !s.refused, "CUDA TURBO pipeline OFF control: CLI = server");
            auto lookup = lookup_of(*env);
            std::ostringstream receipt;
            static_cast<void>(bind_mini_serve_preset(profile::Name::turbo, "cuda", lookup, &receipt));
            const bool pipe_active = env == &member_off || env == &base_off;
            for (const char* pipeline : kTurboPipelineSwitches) {
                const char* bound = profile::environment(lookup, pipeline);
                const bool want_on = (env == &base_off) || (env == &member_off && pipeline != kTurboPipelineSwitches[1]);
                const bool want_zero = env == &member_off && pipeline == kTurboPipelineSwitches[1];
                check(want_on    ? (bound && std::string_view(bound) == "1")
                      : want_zero ? (bound && std::string_view(bound) == "0")
                                  : bound == nullptr,
                      std::string("CUDA TURBO pipeline OFF control ") + pipeline);
            }
            check((receipt.str().find("serve-turbo-wide-pipeline") != std::string::npos) == pipe_active,
                  "pipeline receipt only when the set is on");
            if (env == &member_off)
                check(receipt.str().find(std::string(kTurboPipelineSwitches[1]) + "=0(explicit)") != std::string::npos,
                      "pipeline receipt names the explicit member OFF");
        }
    }
    // C1 depth 7 on the CUDA TURBO program is an explicit rehearsal, never a preset member: the 512-row band
    // (STRIX_SERVE_FIXED_DEPTH) applies from two lanes, so C1 names the chain depth itself (STRIX_SPEC_FIXED_DEPTH=7).
    // The resolver passes the explicit value through on both paths; without it the preset binds no chain depth.
    {
        Env c1 = base_on;
        c1["STRIX_SPEC_FIXED_DEPTH"] = "7";
        for (const Env* env : std::array<const Env*, 2>{&base_on, &c1}) {
            const auto s = server(*env, std::nullopt, "cuda", profile::Name::turbo);
            const auto c = cli(*env, std::nullopt, "cuda", profile::Name::turbo);
            check(s == c && !s.refused, "C1 depth rehearsal: CLI = server");
            profile::Lookup lookup = lookup_of(*env);
            std::ostringstream receipt;
            static_cast<void>(bind_mini_serve_preset(profile::Name::turbo, "cuda", lookup, &receipt));
            const char* chain = profile::environment(lookup, "STRIX_SPEC_FIXED_DEPTH");
            check(env == &c1 ? (chain && std::string_view(chain) == "7") : chain == nullptr,
                  "C1 chain depth 7 is explicit only (the CUDA TURBO preset binds none)");
        }
        static_assert(spec::draft::fixed_depth_k(7U, {.max_block = 8U, .max_rows = 8U, .remaining = 64U}) == 7U,
                      "C1: an explicit K = 7 drafts 7 rows in an 8-row block");
    }
    Env base_override = base_on;
    base_override["STRIX_INK_TENSOR_HEAD"] = "0";
    base_override["STRIX_INK_TENSOR_DRAFT"] = "0";
    const Env envs[] = {base_off, base_on, base_override, Env{{"STRIX_SERVE_PRESET", "0"}}};
    const std::optional<std::string> kvs[] = {std::nullopt, std::string("bf16"), std::string("nvfp4"),
                                              std::string("nvfp4-recip"), std::string("nvfp4-mae-v1"),
                                              std::string("fp8-e4m3")};
    const profile::Name tiers[] = {profile::Name::standard, profile::Name::fast, profile::Name::turbo};
    const char* paged_env[] = {nullptr, "0", "1"};
    const std::string_view backends[] = {"cuda", "hip"};
    unsigned cases = 0;
    for (const char* pe : paged_env) {
        env_arms::set_env("STRIX_INK_KV_PAGED", pe ? std::optional<std::string>{pe} : std::nullopt);
        for (const auto& env : envs)
            for (const auto& kv : kvs)
                for (const auto tier : tiers)
                    for (const auto backend : backends) {
                        const auto s = server(env, kv, backend, tier);
                        const auto c = cli(env, kv, backend, tier);
                        ++cases;
                        const std::string tag = std::string(backend) + " tier=" +
                                                std::to_string(static_cast<unsigned>(tier)) + " kv=" +
                                                kv.value_or("-") + " paged=" + (pe ? pe : "-") +
                                                " set=" + (env.count("STRIX_SERVE_PRESET") ? env.at("STRIX_SERVE_PRESET") : "-");
                        check(s == c, "cli != server " + tag);
                        const bool on = env.count("STRIX_SERVE_PRESET") && env.at("STRIX_SERVE_PRESET") == "wide";
                        if (on && tier == profile::Name::standard) check(s.refused, "EXACT must refuse " + tag);
                        if (!on) {
                            const bool cuda_turbo_unset =
                                backend == "cuda" && tier == profile::Name::turbo && !env.count("STRIX_SERVE_PRESET");
                            check(!s.refused && !s.baseline &&
                                      (cuda_turbo_unset
                                           ? s.receipt.find("[serve-turbo-wide-pipeline] 1(tier-default)") == 0
                                           : s.receipt.empty()),
                                  "off binds nothing (except CUDA TURBO pipeline default) " + tag);
                            check(s.members.size() == static_cast<std::size_t>(env.count("STRIX_INK_TENSOR_HEAD")),
                                  "off members " + tag);
                        }
                        if (on && tier != profile::Name::standard) {
                            check(s.baseline && !s.refused, "on " + tag);
                            check(s.members.at("STRIX_INK_TENSOR_ATTENTION") == "1", "member bound " + tag);
                            check(s.members.at("STRIX_INK_TENSOR_HEAD") == (env.count("STRIX_INK_TENSOR_HEAD") ? "0" : "1"),
                                  "explicit member wins " + tag);
                            const bool paged = pe ? std::string(pe) == "1" : true;
                            check(s.paged == paged, "paged " + tag);
                            // Explicit --kv wins; otherwise the preset word only when K/V is paged (STRIX_INK_KV_PAGED=0
                            // keeps the backend default): NVFP4 on HIP under TURBO (its gate v2 verdict), no word on
                            // HIP under FAST (the shared resolver keeps native BF16), paged BF16 on CUDA while the
                            // backend declines paged quantised K/V (ticket i30-e3_kvgate).
                            const bool hip_fast = backend == "hip" && tier != profile::Name::turbo;
                            check(kv ? s.kv_spelling == "--kv"
                                     : paged && !hip_fast
                                         ? (s.kv_spelling == "STRIX_SERVE_PRESET" &&
                                            (backend == "hip" ? s.kv_value == kvp::Precision::nvfp4
                                                              : s.kv_value == kvp::Precision::bf16 &&
                                                                    s.kv_word.rfind("bf16@", 0) == 0))
                                         : !s.kv_value.has_value(),
                                  "kv request " + tag + ": " + s.kv_word);
                            // Startup: the preset's own K/V choice is never declined by the backend admission.
                            if (!kv) check(!s.kv_declined, "preset K/V admitted at startup " + tag + ": " + s.kv_word);
                            check(s.receipt.find("[serve-preset] wide members:") == 0, "receipt " + tag);
                            const bool program = tier == profile::Name::turbo && backend == "cuda";
                            check((s.receipt.find("STRIX_SERVE_FIXED_DEPTH=512(bound)") != std::string::npos) ==
                                          program &&
                                      (s.receipt.find("STRIX_CUDA_DECODE_LANE_ROWS8=1(bound)") != std::string::npos) ==
                                          program &&
                                      (s.receipt.find("STRIX_SERVE_DECODING_GROUP_ROWS=8192(bound)") !=
                                       std::string::npos) == program &&
                                      s.receipt.find("STRIX_SERVE_WIDE_MIXED_GRAPHS=1(bound)") != std::string::npos,
                                  "serve switches bound " + tag);
                            check(s.receipt.find("(absent)") == std::string::npos, "every member present " + tag);
                            const bool cuda_set = s.receipt.find("[serve-preset-cuda] wide members:") != std::string::npos;
                            check(backend == "cuda" ? cuda_set &&
                                          s.receipt.find("STRIX_INK_MOE_BLOCK_SCALED_DECODE=1(bound)") != std::string::npos &&
                                          s.receipt.find(program ? "STRIX_MOE_EXPERT_GEMM=table(bound)"
                                                                 : "STRIX_MOE_EXPERT_GEMM=w4a4(bound)") != std::string::npos
                                                    : !cuda_set,
                                  "CUDA tensor-core MoE members " + tag);
                        }
                    }
    }
    // The preset binds the drafter's split-KV window attention on HIP TURBO only (CUDA never; FAST never); an explicit
    // member value wins; CLI == server through the bound lookup.
    for (const auto backend : backends)
        for (const auto tier : {profile::Name::fast, profile::Name::turbo})
            for (const char* member : {static_cast<const char*>(nullptr), "0"}) {
                Env env = base_on;
                if (member) env[std::string(profile::drafter::kSplitKvWindowEnv)] = member;
                const auto s = server(env, std::nullopt, backend, tier);
                const auto c = cli(env, std::nullopt, backend, tier);
                const std::string tag = std::string(backend) + " tier=" + profile::name(tier) +
                                        " member=" + (member ? member : "-");
                check(s.drafter == c.drafter, "drafter cli != server " + tag);
                const bool want = backend == "hip" && tier == profile::Name::turbo && !member;
                check(s.drafter == (want ? "1" : "0"), "preset binds the drafter split-KV window " + tag + ": " + s.drafter);
            }
    // An unset CLI --profile is the default (EXACT) column: the set refuses the same way the server's exact does.
    check(cli(base_on, std::nullopt, "cuda", std::nullopt).refused, "cli unset profile refuses");
    // Both entry points call the shared binder; neither binds the set privately.
    for (const char* rel : {"apps/inkling2_mini_cli.hpp", "src/inkling2/inkling2_mini_serve.cpp"}) {
        const auto text = source(rel);
        check(!text.empty(), std::string("read ") + rel);
        check(text.find("bind_mini_serve_preset(") != std::string::npos, std::string("shared binder in ") + rel);
        check(text.find("switch_set::bind(") == std::string::npos, std::string("no private set binding in ") + rel);
        check(text.find("mini_preset_kv_paged(serve_preset") != std::string::npos, std::string("paged default in ") + rel);
        check(text.find("bind_mini_kv_writer(") != std::string::npos, std::string("kv writer in ") + rel);
        // Same order on both paths: decode-step settings, then the preset, then the profile resolution.
        const auto step = text.find("kMiniDecodeStepSettings"), preset = text.find("bind_mini_serve_preset("),
                   profile_at = text.find("resolve_mini_profile(");
        check(step != std::string::npos && step < preset && preset < profile_at, std::string("bind order in ") + rel);
    }
    env_arms::set_env("STRIX_INK_KV_PAGED", std::nullopt);
    // turbo-wide all-low-bit members through the option stage, the command line's and the server's call shape (the
    // launcher's --kv request and the dispatcher's preset_gate): SP4 head (one format per role: W6 tiled attention keeps
    // the attention roles) + NVFP4 experts bound, no preset K/V word (the shared resolver keeps native BF16: compact KV is
    // a capacity lever on this row); an explicit --kv wins;
    // preset_gate stays false (the preset binds no gate arm; an explicit gate arm keeps its own admission).
    {
        struct LowBit {
            bool refused = false;
            std::string receipt;
            std::optional<kvp::Precision> kv;
            std::string kv_spelling;
            bool preset_gate = false;
            bool operator==(const LowBit&) const = default;
        };
        const auto run = [](const Env& env, std::optional<std::string> kv_word) {
            LowBit out;
            profile::Lookup lookup = lookup_of(env);
            std::optional<profile::Name> tier;
            kvp::Request kv;
            if (kv_word) kvp::set(kv, *kv_word, "--kv");
            std::ostringstream receipt;
            try {
                out.preset_gate = bind_mini_serve_preset_options("hip", tier, false, false, &receipt, lookup,
                    [](const char*, const char*) { return true; }, &kv).preset_gate;
            } catch (const std::invalid_argument&) {
                out.refused = true;
            }
            out.receipt = receipt.str();
            out.kv = kv.value;
            out.kv_spelling = kv.spelling;
            return out;
        };
        const Env lowbit{{"STRIX_SERVE_PRESET", "turbo-wide"}};
        const auto c = run(lowbit, std::nullopt), s = run(lowbit, std::nullopt);
        check(c == s, "turbo-wide low-bit CLI = server");
        check(!c.refused && !c.preset_gate && !c.kv.has_value() && c.kv_spelling.empty() &&
                  c.receipt.find(" STRIX_INK_LOWBIT_HEAD=sp4t(preset)") != std::string::npos &&
                  c.receipt.find(" STRIX_MOE_EXPERTS_NVFP4=optimal21(preset)") != std::string::npos &&
                  c.receipt.find(" kv=") == std::string::npos,
              "turbo-wide binds SP4 head and NVFP4 experts, no K/V word: " + c.receipt);
        const auto ce = run(lowbit, std::string("bf16")), se = run(lowbit, std::string("bf16"));
        check(ce == se && ce.kv == kvp::Precision::bf16 && ce.kv_spelling == "--kv" &&
                  ce.receipt.find(" kv=") == std::string::npos,
              "explicit --kv is the request (the preset line names no K/V word)");
        Env own = lowbit;
        own["STRIX_INK_LOWBIT_HEAD"] = "sp4t-attn-gate";
        const auto co = run(own, std::nullopt), so = run(own, std::nullopt);
        check(co == so && !co.preset_gate &&
                  co.receipt.find(" STRIX_INK_LOWBIT_HEAD=sp4t-attn-gate(explicit)") != std::string::npos,
              "an explicit gate arm keeps its own admission (no preset band)");
        const auto cw = run(Env{{"STRIX_SERVE_PRESET", "wide"}}, std::nullopt);
        check(!cw.preset_gate && !cw.kv.has_value() && cw.receipt.empty(), "wide is untouched by the option stage");
        for (const char* rel : {"apps/inkling2_mini_cli.hpp", "src/inkling2/inkling2_mini_serve.cpp"}) {
            const auto text = source(rel);
            // The option stage passes --kv and the parsed weight arm (the tier default yields to it) and keeps
            // preset_gate.
            check(text.find("&kv_request,") != std::string::npos &&
                      text.find("mini_explicit_weight_arm(") != std::string::npos &&
                      text.find(")).preset_gate;") != std::string::npos,
                  std::string("option stage passes --kv and the weight arm and keeps preset_gate in ") + rel);
        }
        const auto weights = source("src/inkling2/inkling2_mini_weight_options.hpp");
        const auto served = source("src/inkling2/inkling2_mini_serve_options.hpp");
        check(weights.find("mini_preset_gate_admission(options, cell, device, {positions, 1U})") != std::string::npos &&
                  served.find("mini_preset_gate_admission(options, cell, device, configured)") != std::string::npos,
              "command line and server check the preset gate band through one rule");
    }
    // A value other than the preset's is refused on both paths; "0" is off.
    check(server(Env{{"STRIX_SERVE_PRESET", "1"}}, std::nullopt, "cuda", profile::Name::fast).refused, "value 1 refused");
    // The serve-core members reach the process environment the serve core reads (both paths call the one binder).
    (void)server(base_on, std::nullopt, "cuda", profile::Name::fast);
    check(envcfg::lookup_unrecorded("STRIX_SERVE_FIXED_DEPTH") == nullptr &&
              envcfg::lookup_unrecorded("STRIX_SERVE_DECODING_GROUP_ROWS") == nullptr &&
              envcfg::lookup_unrecorded("STRIX_SERVE_WIDE_MIXED_GRAPHS") != nullptr &&
              std::string_view(envcfg::lookup_unrecorded("STRIX_SERVE_WIDE_MIXED_GRAPHS")) == "1" &&
              envcfg::lookup_unrecorded("STRIX_MOE_EXPERT_GEMM") != nullptr &&
              std::string_view(envcfg::lookup_unrecorded("STRIX_MOE_EXPERT_GEMM")) == "w4a4",
          "serve switches exported");
    const auto turbo_moe = server(base_on, std::nullopt, "cuda", profile::Name::turbo);
    const char* gemm_policy = envcfg::lookup_unrecorded("STRIX_MOE_EXPERT_GEMM");
    check(turbo_moe.members.at("STRIX_MOE_EXPERT_GEMM") == "table" &&
              gemm_policy && std::string_view(gemm_policy) == "table",
          "TURBO wide exports the regime policy");
    for (const char* body : {"fused", "w4a4", "incumbent"}) {
        Env own = base_on;
        own["STRIX_MOE_EXPERT_GEMM"] = body;
        const auto bound = server(own, std::nullopt, "cuda", profile::Name::turbo);
        check(bound == cli(own, std::nullopt, "cuda", profile::Name::turbo) &&
                  bound.members.at("STRIX_MOE_EXPERT_GEMM") == body,
              std::string("explicit TURBO MoE body wins: ") + body);
    }
    // Startup admission of every preset on every backend it claims, each tier it accepts, no explicit --kv: the
    // command-line / server sequence (option stage, tier stage, paging + K/V, resolve) ends in the same admission
    // the resident decoder calls before allocating (serve::admit_resident_kv_form), which must not decline.
    {
        unsigned startup = 0;
        struct Claim {
            const char* preset;
            const char* backend;
            profile::Name tier;
        };
        const Claim claims[] = {
            {"wide", "cuda", profile::Name::fast}, {"wide", "cuda", profile::Name::turbo},
            {"wide", "hip", profile::Name::fast},  {"wide", "hip", profile::Name::turbo},
            {"turbo-wide", "hip", profile::Name::turbo},
        };
        for (const auto& claim : claims)
            for (const bool explicit_tier : {true, false}) {
                if (!explicit_tier && std::string_view(claim.preset) != "turbo-wide") continue;
                const std::string tag = std::string(claim.preset) + "/" + claim.backend + "/" +
                                        profile::name(claim.tier) + (explicit_tier ? "" : "/tier-from-preset");
                const Env claim_env{{"STRIX_SERVE_PRESET", claim.preset}};
                profile::Lookup lookup = lookup_of(claim_env);
                std::optional<profile::Name> tier;
                if (explicit_tier) tier = claim.tier;
                kvp::Request kv;
                std::ostringstream receipt;
                try {
                    (void)bind_mini_serve_preset_options(claim.backend, tier, false, false, &receipt, lookup,
                                                         [](const char*, const char*) { return true; }, &kv);
                    if (!tier) tier = profile::parse(model_data::inkling2_mini::presets::default_);
                    const bool wide = bind_mini_serve_preset(*tier, claim.backend, lookup, &receipt);
                    check(*tier == claim.tier, "startup tier " + tag);
                    const bool paged = mini_preset_kv_paged(wide, claim.backend, *tier, 0U, kv, false);
                    const auto res = resolve_mini_kv(*tier, kv, claim.backend, paged);
                    const auto form = mini_kv_form(res);
                    // The bound members must pass the weight resolution the backend runs at startup (a member of
                    // another backend, e.g. a HIP-only W6 body on CUDA, must be skipped by the binder, not bound).
                    profile::Inputs inputs;
                    inputs.profile = *tier;
                    inputs.env = lookup;
                    inputs.backend = claim.backend;
                    const auto resolution = profile::resolve(kMiniProfile, inputs);
                    const bool hip = std::string_view(claim.backend) == "hip";
                    (void)mini_tensor_weights(resolution, hip);
                    // The low-bit arm against the tensor roles: one format per role (the startup path that refuses
                    // an explicit SP4 attention arm beside W6 tiled attention, profile::resolve_resident_weight_roles).
                    MiniWeightOptions weight_options;
                    weight_options.tier = inputs;
                    apply_mini_lowbit_head(weight_options, resolution, hip);
                    check(serve::admit_resident_kv_form(form, paged, std::string_view(claim.backend) == "cuda") == form,
                          "startup admits " + tag);
                    ++startup;
                } catch (const std::exception& e) {
                    check(false, "startup refused " + tag + ": " + e.what());
                }
            }
        check(startup == 6U, "every preset claim started");
        std::cout << "inkling serve preset startup: " << startup << " claims admitted\n";
    }
    std::cout << "inkling serve preset parity: " << cases << " cases, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
