// Host contract of the looped depth of the Qwen dense HIP engine (strix/qwen35/hip_loop_cli.hpp) for its two entry
// points, strix-hip-qwen35-decode and strix-hip-qwen35-serve: the one arithmetic resolver (both admit and refuse the
// same tier, prompt-window and KV combinations before an engine is built) and the server's route admission. The
// shared command line (options, tier reader, thinking ids, warnings) is covered by strix-loop-cli-tests.
//   strix-qwen35-hip-loop-cli-tests SOURCE_DIR
#include "strix/qwen35/hip_loop_cli.hpp"

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace q = strix::qwen35;
namespace sv = strix::serve;
using strix::profile::Name;

int failures = 0;

void check(bool condition, std::string_view what) {
    if (!condition) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    (void)_putenv_s(name, value ? value : "");
#else
    if (value) (void)setenv(name, value, 1);
    else (void)unsetenv(name);
#endif
}

template <class Call>
std::string refusal(Call&& call) {
    try {
        call();
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return {};
}

std::uint32_t lookup(std::string_view text) { return text == "<think>" ? 10U : text == "</think>" ? 11U : UINT32_MAX; }

sv::LoopCliArgs fixture(const std::string& root, std::string depth) {
    sv::LoopCliArgs args;
    args.loop = std::move(depth);
    args.spec = root + "/models/qwen3.8-27b.toml";
    return args;
}

// What one entry point resolved, or the refusal it printed.
struct Outcome {
    std::string refused;
    Name base = Name::standard;
    bool split = false, shadow = false, tail = false;
    std::string kv{};
    bool operator==(const Outcome&) const = default;
};
Outcome outcome(const q::HipLoopArithmetic& arithmetic) {
    Outcome out;
    out.base = arithmetic.prefill.base_profile();
    out.split = arithmetic.decode_kv.split;
    out.shadow = arithmetic.decode_kv.shadow();
    out.tail = arithmetic.decode_kv.bf16_tail.has_value();
    out.kv = arithmetic.decode_kv.kv.json();
    return out;
}

// The decode command line (apps/hip_qwen35_decode_main.hip): its --profile through the shared tier reader, its own
// prompt-window and KV flags, the whole-model scope.
struct DecodeFlags {
    q::PrefillFlags prefill{};
    q::hip_profile::KvFlags kv{};
};
Outcome decode_entry(bool looped, std::optional<Name> option, const DecodeFlags& flags = {}) {
    try {
        strix::profile::Inputs inputs;
        inputs.profile = sv::loop_cli_tier(option);
        return outcome(q::resolve_hip_loop_arithmetic(looped, inputs, flags.prefill, flags.kv, {true, false}));
    } catch (const std::invalid_argument& error) {
        return {.refused = error.what()};
    }
}
// The server (apps/hip_qwen35_serve_main.cpp): its --profile through the same reader; it has no window or KV flags.
Outcome serve_entry(std::optional<Name> option) {
    try {
        strix::profile::Inputs inputs;
        inputs.profile = sv::loop_cli_tier(option);
        return outcome(q::resolve_hip_loop_arithmetic(true, inputs, q::PrefillFlags{}, q::hip_profile::KvFlags{}));
    } catch (const std::invalid_argument& error) {
        return {.refused = error.what()};
    }
}

// Both entry points admit and refuse the same tier and environment for a looped depth, and an admitted one resolves
// the same arithmetic (regression: --profile fast --loop was accepted by the command line and refused by the server,
// STRIX_PROFILE=fast --loop launched the server's EXACT lane, and STRIX_QWEN35_DECODE_ATTN_CORE=1 was refused by the
// command line and dropped by the server).
void arithmetic_parity() {
    struct Case {
        const char* what;
        std::optional<Name> option;
        const char* profile_env;
        const char* attn_core_env;
        bool admitted;
        const char* names;  // a word the refusal must name
    };
    const Case cases[] = {
        {"no tier", std::nullopt, nullptr, nullptr, true, ""},
        {"--profile exact", Name::standard, nullptr, nullptr, true, ""},
        {"--profile quality", Name::quality, nullptr, nullptr, true, ""},
        {"STRIX_PROFILE=quality", std::nullopt, "quality", nullptr, true, ""},
        {"STRIX_PROFILE=exact", std::nullopt, "exact", nullptr, true, ""},
        {"--profile fast", Name::fast, nullptr, nullptr, false, "profile fast"},
        {"STRIX_PROFILE=fast", std::nullopt, "fast", nullptr, false, "profile fast"},
        {"--profile turbo", Name::turbo, nullptr, nullptr, false, "profile turbo"},
        {"STRIX_PROFILE=turbo", std::nullopt, "turbo", nullptr, false, "profile turbo"},
        {"--profile quality over STRIX_PROFILE=fast", Name::quality, "fast", nullptr, true, ""},
        {"--profile fast over STRIX_PROFILE=quality", Name::fast, "quality", nullptr, false, "profile fast"},
        {"STRIX_QWEN35_DECODE_ATTN_CORE=1", std::nullopt, nullptr, "1", false, "STRIX_QWEN35_DECODE_ATTN_CORE"},
        {"quality + STRIX_QWEN35_DECODE_ATTN_CORE=1", Name::quality, nullptr, "1", false, "STRIX_QWEN35_DECODE_ATTN_CORE"},
        {"STRIX_QWEN35_DECODE_ATTN_CORE=0", std::nullopt, nullptr, "0", true, ""},
    };
    for (const auto& c : cases) {
        set_env("STRIX_PROFILE", c.profile_env);
        set_env(q::decode_attn_core::kEnv, c.attn_core_env);
        const auto decode = decode_entry(true, c.option), serve = serve_entry(c.option);
        const std::string label = std::string("looped depth, ") + c.what;
        check(decode == serve, label + ": the command line and the server resolved differently (" +
                                   (decode.refused.empty() ? "admitted" : decode.refused) + " / " +
                                   (serve.refused.empty() ? "admitted" : serve.refused) + ")");
        check(decode.refused.empty() == c.admitted, label + (c.admitted ? ": refused" : ": admitted"));
        if (c.admitted)
            check(decode.base == Name::standard && !decode.split && !decode.shadow && !decode.tail,
                  label + ": the admitted arithmetic is not the exact class");
        else
            check(decode.refused.find(c.names) != std::string::npos, label + ": the refusal does not name its cause");
    }
    set_env("STRIX_PROFILE", nullptr);
    set_env(q::decode_attn_core::kEnv, nullptr);

    // The command line's own flags: what would change the exact arithmetic of a looped depth is refused by name; the
    // exact spellings are admitted and resolve what the server runs.
    const auto server = serve_entry(std::nullopt);
    const auto with = [](auto&& edit) {
        DecodeFlags flags;
        edit(flags);
        return decode_entry(true, std::nullopt, flags);
    };
    check(with([](DecodeFlags& f) { f.prefill.width = 16U; }) == server,
          "--wide 16 is an exact-width window and must be admitted with a looped depth");
    check(with([](DecodeFlags& f) { f.prefill.width = 512U; }).refused.find("512-row window") != std::string::npos,
          "--wide 512 was accepted with a looped depth");
    check(with([](DecodeFlags& f) { f.prefill.width = 512U; f.prefill.exact = true; }) == server,
          "--wide-exact 512 is not the server's arithmetic");
    check(with([](DecodeFlags& f) { f.prefill.rows = 4U; }) == server, "the row-path diagnostic is not exact arithmetic");
    check(with([](DecodeFlags& f) { f.kv.walk = q::hip_profile::DecodeWalk::split; }).refused.find("--decode-attn split") !=
              std::string::npos,
          "--decode-attn split was accepted with a looped depth");
    check(with([](DecodeFlags& f) { f.kv.walk = q::hip_profile::DecodeWalk::exact; }) == server,
          "--decode-attn exact is not the server's arithmetic");
    check(with([](DecodeFlags& f) { q::hip_profile::kvp::set(f.kv.kv, "int8"); }).refused.find("--kv int8") != std::string::npos,
          "--kv int8 was accepted with a looped depth");
    check(with([](DecodeFlags& f) { f.kv.bf16_tail = 64U; }).refused.find("--kv-bf16-tail") != std::string::npos,
          "--kv-bf16-tail was accepted with a looped depth");

    // The native depth keeps the incumbent resolution of the command line: every tier, its own KV defaults.
    set_env("STRIX_PROFILE", nullptr);
    const auto fast = decode_entry(false, Name::fast), exact = decode_entry(false, std::nullopt),
               turbo = decode_entry(false, Name::turbo);
    check(fast.refused.empty() && fast.base == Name::fast && fast.split && fast.shadow, "native depth: the FAST decode changed");
    check(exact.refused.empty() && exact.base == Name::standard && !exact.split && !exact.shadow,
          "native depth: the EXACT decode changed");
    check(turbo.refused.empty() && turbo.base == Name::turbo && turbo.split && turbo.shadow, "native depth: the TURBO decode changed");
    const auto direct = q::hip_profile::resolve_decode_kv(Name::fast, q::hip_profile::KvFlags{}, false);
    check(fast.kv == direct.kv.json(), "native depth: the resolver changed the FAST KV receipt");
}

// A looped depth serves one serial lane without drafts: every setting that lane would drop is refused by name.
void serve_admission(const std::string& root) {
    set_env("STRIX_PROFILE", nullptr);
    const auto looped = sv::resolve_loop_cli(fixture(root, "4"), std::nullopt, lookup);
    check(looped.looped(), "--loop 4 must change the schedule");

    const auto refused = [&](const q::HipLoopServeAsk& ask) { return refusal([&] { q::admit_hip_loop_serve(looped, ask); }); };
    check(refused({}).empty(), "a looped depth with no other setting was refused");
    check(refused({.mtp = "off"}).empty() && refused({.mtp = "auto"}).empty() && refused({.mtp = "none"}).empty(),
          "--no-mtp / --mtp auto|off|none are what the lane runs");
    check(refused({.mtp = "drafter.gguf"}).find("--mtp FILE") != std::string::npos, "an explicit MTP asset was accepted and dropped");
    // The decode command line refuses the same asset through the same rule.
    check(refused({.mtp = "drafter.gguf"}) == refusal([&] { sv::require_loop_cli_no_drafter(looped, "drafter.gguf"); }),
          "the server and the command line refuse an MTP asset differently");
    check(refused({.packed_rows = true}).find("--packed-rows") != std::string::npos, "--packed-rows was accepted and dropped");
    check(refused({.group_rows = true}).find("--group-rows") != std::string::npos, "--group-rows was accepted and dropped");
    check(refused({.slots = true}).find("--slots") != std::string::npos, "--slots was accepted");
    check(refused({.pair = true}).find("pair") != std::string::npos, "a pair route was accepted");
    check(refused({.prefix_cache = true}).find("--prefix-cache-mb") != std::string::npos, "the prefix cache was accepted");
    check(refused({.sessions = true}).find("--sessions") != std::string::npos, "sessions were accepted");

    // The native depth keeps the packed cohort route: nothing is refused there.
    const auto native = sv::resolve_loop_cli(sv::LoopCliArgs{}, std::nullopt, lookup);
    check(!native.looped(), "no --loop must be the native depth");
    q::admit_hip_loop_serve(native, {.pair = true, .slots = true, .packed_rows = true, .group_rows = true,
                                     .prefix_cache = true, .sessions = true, .mtp = "drafter.gguf"});
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: strix-qwen35-hip-loop-cli-tests SOURCE_DIR\n";
        return 2;
    }
    try {
        const std::string root = argv[1];
        arithmetic_parity();
        serve_admission(root);
    } catch (const std::exception& error) {
        std::cerr << "FAIL unexpected: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " hip loop cli test failure(s)\n";
        return 1;
    }
    std::cout << "hip loop cli tests passed\n";
    return 0;
}
