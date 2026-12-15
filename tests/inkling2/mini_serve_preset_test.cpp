// STRIX_SERVE_PRESET binder (strix/profile/serve_preset.hpp) through the one Inkling entry point used by the command
// line and the server (bind_mini_turbo_wide_preset, through the dispatcher): CLI = server parity, explicit switches win, every member on one
// receipt line, refusal outside the preset backend or under another explicit tier, process-environment export.
#include "inkling2/inkling2_mini_serve_preset.hpp"
#include "strix/levers.hpp"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

namespace mini = strix::inkling2;
namespace prof = strix::profile;
namespace sp = strix::profile::serve_preset;

int g_failures = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_failures;
    std::cerr << "FAIL: " << what << '\n';
}

struct FakeEnv {
    std::map<std::string, std::string> values;
    std::map<std::string, std::string> exported;
    prof::Lookup lookup() {
        return [this](const char* key) -> const char* {
            const auto it = values.find(key);
            return it == values.end() ? nullptr : it->second.c_str();
        };
    }
    prof::Export put() {
        return [this](const char* key, const char* value) {
            exported[key] = value;
            return true;
        };
    }
};

struct Outcome {
    std::optional<prof::Name> tier;
    std::string receipt;
    std::map<std::string, std::string> exported;
    bool active = false;
};

// The command line's call shape (apps/inkling2_mini_cli.hpp): explicit `--speculation off` and `--dflash off`.
Outcome cli_shape(FakeEnv env, std::string_view backend, std::optional<prof::Name> tier, bool dflash_off,
                  bool speculation_off) {
    std::ostringstream log;
    auto lookup = env.lookup();
    const auto binding = mini::bind_mini_turbo_wide_preset(backend, tier, dflash_off, speculation_off, &log, lookup,
                                                           env.put());
    return {tier, log.str(), env.exported, binding.active()};
}

// The server's call shape (src/inkling2/inkling2_mini_serve.cpp): --no-mtp, --speculation off or the speculation
// environment off switch (env_off: session::speculation_environment_requested_off), --dflash off.
Outcome server_shape(FakeEnv env, std::string_view backend, std::optional<prof::Name> tier, bool dflash_off,
                     bool no_mtp, std::optional<bool> explicit_speculation, bool env_off = false) {
    std::ostringstream log;
    auto lookup = env.lookup();
    const auto binding = mini::bind_mini_turbo_wide_preset(backend, tier, dflash_off,
        no_mtp || explicit_speculation == std::optional<bool>(false) || env_off, &log, lookup, env.put());
    return {tier, log.str(), env.exported, binding.active()};
}

bool throws(const std::function<void()>& run, std::string_view needle) {
    try {
        run();
    } catch (const std::invalid_argument& error) {
        return std::string_view(error.what()).find(needle) != std::string_view::npos;
    }
    return false;
}

}  // namespace

int main() {
    const auto& members = mini::mini_serve_preset::kTurboWideMembers;

    // Inactive: nothing exported, no receipt, tier untouched.
    {
        FakeEnv env;
        const auto out = cli_shape(env, "hip", std::nullopt, false, false);
        check(!out.active && out.exported.empty() && out.receipt.empty() && !out.tier, "unset preset is inert");
        env.values[sp::kEnv] = "off";
        check(!cli_shape(env, "hip", std::nullopt, false, false).active, "preset=off is inert");
        check(!cli_shape(env, "hip", prof::Name::turbo, false, false).active, "preset=off opts --profile turbo out");
    }

    // TURBO default on HIP (Preset::tier_default): unset preset + explicit --profile turbo + drafter admitted binds
    // the speculative member set; any other tier, backend, or drafter/speculation off leaves the tier column alone.
    {
        FakeEnv env;
        for (const bool server : {false, true}) {
            const auto out = server ? server_shape(env, "hip", prof::Name::turbo, false, false, std::nullopt)
                                    : cli_shape(env, "hip", prof::Name::turbo, false, false);
            check(out.active && out.tier == prof::Name::turbo, "unset preset: --profile turbo on HIP binds turbo-wide");
            check(out.exported.size() == members.size(), "tier default exports every speculative member");
            for (const auto& member : members)
                check(out.exported.contains(std::string(member.env)) &&
                          out.exported.at(std::string(member.env)) == member.value,
                      "tier default member: " + std::string(member.env));
            check(out.receipt.rfind("strix-serve-preset/v1 preset=turbo-wide(tier-default) backend=hip tier=turbo(explicit) ",
                                    0) == 0,
                  "tier default receipt names its source");
        }
        const auto by_name = [&] {
            FakeEnv named;
            named.values[sp::kEnv] = "turbo-wide";
            return cli_shape(named, "hip", prof::Name::turbo, false, false);
        }();
        check(by_name.exported == cli_shape(env, "hip", prof::Name::turbo, false, false).exported,
              "tier default = turbo-wide by name (same switches)");
        const auto fast_out = cli_shape(env, "hip", prof::Name::fast, false, false);
        check(fast_out.active && fast_out.tier == prof::Name::fast &&
                  fast_out.exported.size() == mini::mini_serve_preset::kFastWideMembers.size() &&
                  fast_out.receipt.rfind("strix-serve-preset/v1 preset=fast-wide(tier-default) backend=hip "
                                         "tier=fast(explicit) ",
                                         0) == 0,
              "FAST on HIP binds fast-wide by default");
        check(server_shape(env, "hip", prof::Name::fast, false, false, std::nullopt).exported == fast_out.exported,
              "fast-wide tier default CLI = server");
        // TURBO nests FAST: every fast-wide member is in turbo-wide with the same value.
        for (const auto& fast_member : mini::mini_serve_preset::kFastWideMembers) {
            bool in_turbo = false;
            for (const auto& turbo_member : members)
                if (turbo_member.env == fast_member.env && turbo_member.value == fast_member.value) in_turbo = true;
            check(in_turbo, "TURBO nests FAST member: " + std::string(fast_member.env));
        }
        check(!cli_shape(env, "hip", prof::Name::fast, true, false).active &&
                  !cli_shape(env, "hip", prof::Name::fast, false, true).active &&
                  !cli_shape(env, "cuda", prof::Name::fast, false, false).active,
              "fast-wide tier default skips plain decode and CUDA");
        {
            FakeEnv named_fast;
            named_fast.values[sp::kEnv] = "fast-wide";
            const auto nf = cli_shape(named_fast, "hip", std::nullopt, false, false);
            check(nf.active && nf.tier == prof::Name::fast && nf.exported == fast_out.exported,
                  "STRIX_SERVE_PRESET=fast-wide binds FAST with the same switches");
            check(throws([&] { (void)cli_shape(named_fast, "cuda", std::nullopt, false, false); },
                         "applies only to backend hip"),
                  "fast-wide refuses CUDA");
            check(throws([&] { (void)cli_shape(named_fast, "hip", prof::Name::turbo, false, false); },
                         "binds --profile fast"),
                  "fast-wide refuses explicit TURBO");
        }
        check(!cli_shape(env, "hip", prof::Name::standard, false, false).active, "EXACT is untouched");
        check(!cli_shape(env, "hip", std::nullopt, false, false).active, "no --profile: untouched (FAST default)");
        check(!cli_shape(env, "cuda", prof::Name::turbo, false, false).active, "CUDA TURBO is untouched (no refusal)");
        check(!cli_shape(env, "", prof::Name::turbo, false, false).active, "host is untouched (no refusal)");
        check(!cli_shape(env, "hip", prof::Name::turbo, true, false).active, "--dflash off keeps the TURBO column");
        check(!cli_shape(env, "hip", prof::Name::turbo, false, true).active, "--speculation off keeps the TURBO column");
        check(!server_shape(env, "hip", prof::Name::turbo, false, true, std::nullopt).active, "--no-mtp keeps the column");
        {
            std::optional<prof::Name> tier = prof::Name::turbo;
            auto lookup = env.lookup();
            const auto o = mini::bind_mini_serve_preset_options("hip", tier, false, false, nullptr, lookup, env.put());
            check(o.kind == mini::MiniServePreset::turbo_wide && !o.preset_gate,
                  "option stage: tier default binds turbo-wide, never the plain gate arm");
            const char* head = prof::environment(lookup, "STRIX_INK_LOWBIT_HEAD");
            check(head != nullptr && std::string_view(head) == mini::mini_serve_preset::kTurboWideLowBitHead,
                  "the bound lookup carries the preset values");
        }
        FakeEnv explicit_member;
        explicit_member.values["STRIX_SPEC_FIXED_DEPTH"] = "5";
        const auto kept = cli_shape(explicit_member, "hip", prof::Name::turbo, false, false);
        check(kept.active && !kept.exported.contains("STRIX_SPEC_FIXED_DEPTH") &&
                  kept.receipt.find("STRIX_SPEC_FIXED_DEPTH=5(explicit)") != std::string::npos,
              "an explicit member still wins under the tier default");
        // The tier default refuses nothing: an explicit weight qualification arm, or an explicit SP4 arm with attention
        // roles (turbo-wide's attention roles are its W6 images), leaves it unbound and the TURBO column runs; an
        // explicit 0 / sp4t agrees with the preset member and keeps it. The named preset is not affected.
        {
            const auto option_stage = [](FakeEnv& from, bool weight_arm) {
                std::optional<prof::Name> tier = prof::Name::turbo;
                auto lookup = from.lookup();
                std::ostringstream log;
                const auto o = mini::bind_mini_serve_preset_options("hip", tier, false, false, &log, lookup,
                                                                    from.put(), nullptr, weight_arm);
                return std::pair{o.kind, log.str()};
            };
            FakeEnv plain;
            const auto [q8_kind, q8_log] = option_stage(plain, true);
            check(q8_kind == mini::MiniServePreset::none && plain.exported.empty() &&
                      q8_log.find("strix-decline/v1 lever=STRIX_SERVE_PRESET requested=turbo-wide(tier-default) "
                                  "effective=off origin=conflict") != std::string::npos,
                  "an explicit weight arm leaves the tier default unbound, with a decline line");
            for (const char* head : {"sp4t-attn", "sp4t-attn-gate", "sp4t-attn-vo", "sp4t-attn-local"}) {
                FakeEnv roles;
                roles.values["STRIX_INK_LOWBIT_HEAD"] = head;
                const auto [kind, log] = option_stage(roles, false);
                check(kind == mini::MiniServePreset::none && roles.exported.empty() &&
                          log.find("takes the attention roles") != std::string::npos,
                      std::string("explicit STRIX_INK_LOWBIT_HEAD=") + head + " leaves the tier default unbound");
            }
            for (const char* head : {"0", "sp4t"}) {
                FakeEnv agrees;
                agrees.values["STRIX_INK_LOWBIT_HEAD"] = head;
                const auto [kind, log] = option_stage(agrees, false);
                check(kind == mini::MiniServePreset::turbo_wide && log.find("strix-decline") == std::string::npos,
                      std::string("explicit STRIX_INK_LOWBIT_HEAD=") + head + " keeps the tier default");
            }
            FakeEnv named;
            named.values[sp::kEnv] = "turbo-wide";
            check(option_stage(named, false).first == mini::MiniServePreset::turbo_wide,
                  "the named preset is bound by its name");
            check(cli_shape(plain, "hip", prof::Name::turbo, false, false).active,
                  "without a weight arm the tier default still binds");
        }
    }

    // Active on HIP: every member exported with its preset value, TURBO bound, one receipt line naming all of them.
    {
        FakeEnv env;
        env.values[sp::kEnv] = "turbo-wide";
        const auto out = cli_shape(env, "hip", std::nullopt, false, false);
        check(out.active, "turbo-wide binds on HIP");
        check(out.tier == prof::Name::turbo, "turbo-wide binds the TURBO tier");
        check(out.exported.size() == members.size(), "every member exported");
        for (const auto& member : members) {
            const auto it = out.exported.find(std::string(member.env));
            check(it != out.exported.end() && it->second == member.value, "member exported: " + std::string(member.env));
            check(out.receipt.find(" " + std::string(member.env) + "=" + std::string(member.value) + "(preset)") !=
                      std::string::npos, "receipt names " + std::string(member.env));
        }
        for (const auto pending : mini::mini_serve_preset::kTurboWidePending) {
            check(out.receipt.find(std::string(pending)) != std::string::npos, "receipt names pending " + std::string(pending));
            check(!out.exported.contains(std::string(pending)), "pending switch never exported");
        }
        check(out.receipt.rfind("strix-serve-preset/v1 preset=turbo-wide backend=hip tier=turbo(preset) "
                                "drafter=block(preset)", 0) == 0, "receipt head: " + out.receipt);
        check(std::count(out.receipt.begin(), out.receipt.end(), '\n') == 1, "receipt is one line");
        check(env.exported.empty(), "the caller's copy is untouched (fixture sanity)");
        check(out.exported.at("STRIX_SPEC_FIXED_DEPTH") == "0" && out.exported.at("STRIX_SERVE_FIXED_DEPTH") == "1" &&
                  out.exported.at("STRIX_HIP_TURBO_PREFILL_ATTN") == "0",
              "adaptive chain depth, fixed cohort depth, fast prefill attention");
    }

    // Plain decode (speculation or drafter off): the plain set replaces the attention format (SP4 gate arm, no W6
    // attention images) in the command line and the server alike; an explicit switch still wins.
    {
        const auto& plain = mini::mini_serve_preset::kTurboWidePlainMembers;
        FakeEnv env;
        env.values[sp::kEnv] = "turbo-wide";
        const auto c = cli_shape(env, "hip", std::nullopt, false, true);
        const auto d = cli_shape(env, "hip", std::nullopt, true, false);
        const auto s = server_shape(env, "hip", std::nullopt, false, false, false);
        const auto e = server_shape(env, "hip", std::nullopt, false, false, std::nullopt, true);
        check(c.exported == d.exported && c.exported == s.exported && c.receipt == s.receipt && e.exported == s.exported,
              "plain set: CLI --speculation off = --dflash off = server (flag or environment off)");
        std::size_t plain_only = 0;
        for (const auto& member : plain) {
            bool listed = false;
            for (const auto& base : members) listed = listed || base.env == member.env;
            plain_only += listed ? 0U : 1U;
        }
        check(c.exported.size() == members.size() + plain_only, "plain set replaces members, adds its own levers");
        for (const auto& member : plain)
            check(c.exported.at(std::string(member.env)) == member.value &&
                      c.receipt.find(" " + std::string(member.env) + "=" + std::string(member.value) + "(preset)") !=
                          std::string::npos, "plain member bound: " + std::string(member.env));
        check(c.exported.at("STRIX_INK_LOWBIT_HEAD") == mini::mini_serve_preset::kPresetGateArm &&
                  c.exported.at("STRIX_HIP_MOE_ROUTE_KSPLIT") == "0", "plain decode: SP4 gate arm, K-split router off");
        const auto spec = cli_shape(env, "hip", std::nullopt, false, false);
        check(spec.exported.at("STRIX_INK_LOWBIT_HEAD") == mini::mini_serve_preset::kTurboWideLowBitHead &&
                  spec.exported.at("STRIX_INK_W6_REGISTER_B") == "1" &&
                  spec.exported.at("STRIX_HIP_MOE_ROUTE_KSPLIT") == "0",
              "speculative rounds keep W6 attention + SP4 head, K-split router off");
        {
            FakeEnv fresh = env;
            auto lookup = fresh.lookup();
            std::optional<prof::Name> tier;
            check(mini::bind_mini_serve_preset_options("hip", tier, false, true, nullptr, lookup, fresh.put()).preset_gate,
                  "plain set: the preset gate arm keeps its band check (preset_gate)");
        }
        {
            FakeEnv fresh = env;
            auto lookup = fresh.lookup();
            std::optional<prof::Name> tier;
            check(!mini::bind_mini_serve_preset_options("hip", tier, false, false, nullptr, lookup, fresh.put()).preset_gate,
                  "speculative set binds no gate arm");
        }
        FakeEnv own = env;
        own.values["STRIX_INK_LOWBIT_HEAD"] = "sp4t-attn";
        const auto o = cli_shape(own, "hip", std::nullopt, false, true);
        check(!o.exported.contains("STRIX_INK_LOWBIT_HEAD") &&
                  o.receipt.find(" STRIX_INK_LOWBIT_HEAD=sp4t-attn(explicit)") != std::string::npos,
              "an explicit low-bit arm wins over the plain set");
    }

    // Explicit switches win and are not re-exported; explicit --profile turbo is kept.
    {
        FakeEnv env;
        env.values[sp::kEnv] = "turbo-wide";
        env.values["STRIX_DRAFT_W6"] = "0";
        env.values["STRIX_SPEC_FIXED_DEPTH"] = "4";
        const auto out = cli_shape(env, "hip", prof::Name::turbo, false, false);
        check(!out.exported.contains("STRIX_DRAFT_W6") && !out.exported.contains("STRIX_SPEC_FIXED_DEPTH"),
              "explicit switches are not overwritten");
        check(out.exported.size() == members.size() - 2U, "the other members still export");
        check(out.receipt.find(" STRIX_DRAFT_W6=0(explicit)") != std::string::npos &&
              out.receipt.find(" STRIX_SPEC_FIXED_DEPTH=4(explicit)") != std::string::npos, "receipt marks explicit");
        check(out.receipt.find("tier=turbo(explicit)") != std::string::npos, "explicit turbo kept");
    }

    // Refusals: another backend, host execution, another explicit tier, an unknown preset.
    {
        FakeEnv env;
        env.values[sp::kEnv] = "turbo-wide";
        check(throws([&] { (void)cli_shape(env, "cuda", std::nullopt, false, false); }, "applies only to backend hip"),
              "CUDA refused");
        check(throws([&] { (void)cli_shape(env, "", std::nullopt, false, false); }, "(got host)"), "host refused");
        check(throws([&] { (void)server_shape(env, "cuda", std::nullopt, false, false, std::nullopt); },
                     "applies only to backend hip"), "server CUDA refused");
        check(throws([&] { (void)cli_shape(env, "hip", prof::Name::fast, false, false); }, "binds --profile turbo"),
              "explicit FAST refused");
        check(throws([&] { (void)server_shape(env, "hip", prof::Name::standard, false, false, std::nullopt); },
                     "binds --profile turbo"), "explicit EXACT refused");
        env.values[sp::kEnv] = "turbo-narrow";
        check(throws([&] { (void)cli_shape(env, "hip", std::nullopt, false, false); }, "is not a preset"),
              "unknown preset refused");
    }

    // CLI = server: the same request resolves to the same tier, exports and receipt through both call shapes.
    {
        FakeEnv env;
        env.values[sp::kEnv] = "turbo-wide";
        env.values["STRIX_HIP_MOE_FP16"] = "0";
        struct Case { std::optional<prof::Name> tier; bool dflash_off, cli_spec_off, no_mtp; std::optional<bool> spec; };
        const Case cases[] = {
            {std::nullopt, false, false, false, std::nullopt},
            {prof::Name::turbo, false, false, false, true},
            {std::nullopt, true, false, false, std::nullopt},
            {std::nullopt, false, true, false, false},
            {std::nullopt, false, true, true, std::nullopt},
        };
        for (const auto& c : cases) {
            const auto cli = cli_shape(env, "hip", c.tier, c.dflash_off, c.cli_spec_off);
            const auto server = server_shape(env, "hip", c.tier, c.dflash_off, c.no_mtp, c.spec);
            check(cli.tier == server.tier && cli.exported == server.exported && cli.receipt == server.receipt,
                  "CLI = server: " + cli.receipt + " vs " + server.receipt);
        }
        check(cli_shape(env, "hip", std::nullopt, true, false).receipt.find("drafter=off(explicit)") != std::string::npos,
              "explicit drafter off is stated");
    }

    // Process environment: the default lookup and export (what both launchers use).
    {
#if defined(_WIN32)
        _putenv_s(sp::kEnv, "turbo-wide");
#else
        ::setenv(sp::kEnv, "turbo-wide", 1);
        ::setenv("STRIX_DECODE_STEP_REPLAY", "0", 1);
#endif
        std::optional<prof::Name> tier;
        std::ostringstream log;
        prof::Lookup process;
        const auto binding = mini::bind_mini_turbo_wide_preset("hip", tier, false, false, &log, process);
        check(binding.active() && tier == prof::Name::turbo, "process binder active");
        const char* w6 = ::strix::levers::raw("STRIX_DRAFT_W6");
        check(w6 && std::string_view(w6) == "1", "process environment carries the preset value");
#if !defined(_WIN32)
        const char* replay = ::strix::levers::raw("STRIX_DECODE_STEP_REPLAY");
        check(replay && std::string_view(replay) == "0", "process explicit value survives");
#endif
    }

    if (g_failures != 0) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "PASS inkling2-mini-serve-preset: " << members.size() << " members, "
              << mini::mini_serve_preset::kTurboWidePending.size() << " pending, CLI = server\n";
    return 0;
}
