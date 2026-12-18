// Host contract of the shared looped-depth command line (strix/serve/loop_cli.hpp): one tier reader for every entry
// point (--profile, then STRIX_PROFILE), explicit thinking ids, the drafter rule of a looped depth and the zero-row
// warning. The [loop] section of a shipped model specification is the fixture.
//   strix-loop-cli-tests SOURCE_DIR
#include "strix/serve/loop_cli.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace sv = strix::serve;
using strix::profile::Name;

int failures = 0;

void check(bool condition, std::string_view what) {
    if (!condition) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

void set_profile_env(const char* value) {
#ifdef _WIN32
    (void)_putenv_s("STRIX_PROFILE", value ? value : "");
#else
    if (value) (void)setenv("STRIX_PROFILE", value, 1);
    else (void)unsetenv("STRIX_PROFILE");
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

// Every entry point calls the same resolver with its --profile (or none): the tier is read in one place, so
// STRIX_PROFILE=quality with --loop auto selects the recorded depth on a command line and on a server alike.
void tier_parity(const std::string& root) {
    const auto args = fixture(root, "auto");

    set_profile_env(nullptr);
    check(!sv::loop_cli_tier(std::nullopt).has_value(), "no --profile and no STRIX_PROFILE must leave the tier unset");
    const auto native = sv::resolve_loop_cli(args, std::nullopt, lookup);
    check(!native.looped(), "--loop auto outside the quality tier must keep the native depth");

    const auto by_option = sv::resolve_loop_cli(args, Name::quality, lookup);
    check(by_option.looped() && by_option.decision.passes == by_option.spec.passes_default,
          "--profile quality --loop auto must select the recorded depth");

    set_profile_env("quality");
    check(sv::loop_cli_tier(std::nullopt) == Name::quality, "STRIX_PROFILE was not read as the tier");
    const auto by_env = sv::resolve_loop_cli(args, std::nullopt, lookup);  // what an entry point without --profile passes
    check(by_env.looped() && by_env.decision.passes == by_option.decision.passes &&
              by_env.decision.plan.order() == by_option.decision.plan.order() && by_env.omega == by_option.omega &&
              by_env.think.open == by_option.think.open && by_env.think.close == by_option.think.close,
          "STRIX_PROFILE=quality must resolve the depth --profile quality resolves");

    // --profile wins over the environment.
    set_profile_env("fast");
    check(sv::loop_cli_tier(Name::quality) == Name::quality, "--profile must override STRIX_PROFILE");
    check(sv::loop_cli_tier(std::nullopt) == Name::fast, "STRIX_PROFILE=fast was not read as the tier");
    check(sv::resolve_loop_cli(args, Name::quality, lookup).looped(), "--profile quality lost to STRIX_PROFILE=fast");
    check(!sv::resolve_loop_cli(args, std::nullopt, lookup).looped(), "STRIX_PROFILE=fast selected a looped depth");

    set_profile_env("no-such-tier");
    check(!refusal([&] { (void)sv::resolve_loop_cli(args, std::nullopt, lookup); }).empty(),
          "an unknown STRIX_PROFILE word was accepted");
    set_profile_env(nullptr);
}

// Explicit thinking ids bind the rows or are refused: the unbound sentinel (4294967295) is never a token id.
void thinking_ids(const std::string& root) {
    set_profile_env(nullptr);
    auto args = fixture(root, "4");
    const auto resolve = [&](std::string think) {
        args.think = std::move(think);
        return sv::resolve_loop_cli(args, std::nullopt, lookup);
    };
    const auto refused = [&](std::string think) { return refusal([&] { (void)resolve(std::move(think)); }); };

    const auto bound = resolve("20,21");
    check(bound.think.enabled() && bound.think.open == 20U && bound.think.close == 21U && bound.think_source == "option" &&
              bound.extrapolates() && bound.startup_warning().empty(),
          "explicit thinking ids were not bound");
    const auto off = resolve("off");
    check(!off.think.enabled() && off.think_source == "off" && off.startup_warning().find("--loop-think off") != std::string::npos,
          "--loop-think off must leave the rows unbound and say so");
    const auto found = resolve("");
    check(found.think.open == 10U && found.think.close == 11U && found.think_source == "vocabulary",
          "the vocabulary's thinking markers were not bound");

    // Regression: two sentinels parsed as ids, passed validation as "disabled" and were reported as an option that
    // bound nothing, with the warning of a vocabulary that lacks the markers.
    const auto both = refused("4294967295,4294967295");
    check(both.find("4294967295 is not a token id") != std::string::npos, "the unbound sentinel passed as two thinking ids");
    check(!refused("4294967295,11").empty() && !refused("10,4294967295").empty(), "one sentinel passed as a thinking id");
    check(!refused("10,10").empty(), "one id for both thinking markers was accepted");
    check(!refused("10").empty() && !refused("10,").empty() && !refused(",11").empty() && !refused("10,x").empty() &&
              !refused("10,11,12").empty() && !refused("4294967296,11").empty(),
          "a malformed --loop-think was accepted");
    check(!refused("10,2147483647").empty(), "a thinking id outside the model's vocabulary was accepted");
}

// A sidecar is eligible only for a depth it declares. Explicit asset paths may relocate it.
void drafter_rule(const std::string& root) {
    set_profile_env(nullptr);
    const auto looped = sv::resolve_loop_cli(fixture(root, "4"), std::nullopt, lookup);
    const auto found = [](const std::filesystem::path& path) {
        return path == std::filesystem::path("weights") / "model-mtp.safetensors";
    };
    const auto run = [&](std::string_view word) {
        return sv::resolve_loop_drafter(looped, "weights/model.gguf", word, found);
    };
    check(run("off").path.empty() && run("none").path.empty(), "target-only overrides a matching sidecar");
    check(run("auto").reason == "loop-sidecar" && found(run("").path), "auto resolves the sidecar beside the model");
    check(run("alt/model-mtp.safetensors").reason == "loop-file", "explicitly relocated sidecar");
    check(sv::resolve_loop_drafter(looped, "missing/model.gguf", "auto", found).reason == "loop-sidecar-absent",
          "auto must never use the stock GGUF at changed depth");
    for (const auto* asset : {"drafter.gguf", "OFF", "model.gguf"})
        check(refusal([&] { (void)run(asset); }).find("--mtp FILE") != std::string::npos, "non-declared drafter accepted");
    for (const auto* depth : {"2", "3", "5", "8"}) {
        const auto other = sv::resolve_loop_cli(fixture(root, depth), std::nullopt, lookup);
        check(sv::resolve_loop_drafter(other, "weights/model.gguf", "auto", found).reason == "loop-depth-uncovered",
              "auto must not extrapolate drafter calibration");
        check(refusal([&] { (void)sv::resolve_loop_drafter(other, "model.gguf", looped.spec.drafter, found); })
                  .find("calibration") != std::string::npos, "explicit path cannot override depth calibration");
    }
}

// The zero-row warning names a cause only when the run shows it: with no generated id fed back, nothing is known
// about how the reply treats its thinking block, and a request without any token is not a one-token reply.
void zero_row_warning(const std::string& root) {
    const auto setup = sv::resolve_loop_cli(fixture(root, "4"), std::nullopt, lookup);
    check(setup.extrapolates() && setup.think.open == 10U && setup.think.close == 11U, "the fixture must extrapolate");
    const auto warning = [&](const std::vector<std::uint32_t>& prompt, const std::vector<std::uint32_t>& reply) {
        const auto account = setup.account(prompt, reply);
        return std::pair{account, setup.account_warning(account)};
    };
    const std::vector<std::uint32_t> open_prompt{1U, 10U}, closed_prompt{1U, 10U, 2U, 11U}, plain_prompt{1U, 2U};

    // --gen 1: one selected token, none fed back.
    auto [one, one_text] = warning(open_prompt, {5U});
    check(one.fed == 0U && one.emitted == 1U && one.generated == 0U && one.inside_after_prompt,
          "a one-token reply feeds nothing back");
    check(one_text.find("no generated token was fed back") != std::string::npos &&
              one_text.find("the reply ended at its first token") != std::string::npos &&
              one_text.find("closed the thinking block with its first token") == std::string::npos,
          "a one-token reply was not reported as ending at its first token");
    // No token at all (cancelled or failed before the first selection): not a reply that ended at its first token.
    auto [none, none_text] = warning(open_prompt, {});
    check(none.fed == 0U && none.emitted == 0U && none_text.find("no generated token was fed back") != std::string::npos &&
              none_text.find("the request produced no token") != std::string::npos &&
              none_text.find("ended at its first token") == std::string::npos,
          "a request without a token was reported as a one-token reply");

    // The reply really closes the block with its first token (and that token was fed back).
    auto [closes, closes_text] = warning(open_prompt, {11U, 5U});
    check(closes.fed == 1U && closes.generated == 0U &&
              closes_text.find("the reply closed the thinking block with its first token") != std::string::npos,
          "a reply that closes at once was not named");
    auto [closed, closed_text] = warning(closed_prompt, {5U, 6U});
    check(closed.fed == 1U && closed_text.find("the prompt closed its thinking block before decode") != std::string::npos,
          "a prompt that closes its block was not named");
    auto [plain, plain_text] = warning(plain_prompt, {5U, 6U});
    check(plain_text.find("no thinking block was open during decode") != std::string::npos,
          "a prompt without a thinking block was not named");

    // Rows ran: no warning, and the fed count is every generated id but the last.
    auto [ran, ran_text] = warning(open_prompt, {5U, 6U, 7U});
    check(ran.fed == 2U && ran.generated == 2U && ran.emitted == 3U && ran_text.empty(),
          "thinking rows that ran produced a warning");
    const auto receipt = setup.account_json(ran);
    check(receipt.find("fed_rows") != nullptr && receipt.find("emitted_tokens") != nullptr,
          "the request receipt lacks fed_rows or emitted_tokens");

    // A request cancelled inside its prompt passes the executed prefix: the thinking rows of the rest are not counted.
    const std::vector<std::uint32_t> long_prompt{1U, 2U, 10U, 3U, 4U};
    const auto cut = setup.account(std::span(long_prompt).first(2U), {});
    const auto whole = setup.account(long_prompt, {});
    check(cut.prompt == 0U && !cut.inside_after_prompt && whole.prompt == 3U && whole.inside_after_prompt,
          "unexecuted prompt rows entered the thinking-row account");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: strix-loop-cli-tests SOURCE_DIR\n";
        return 2;
    }
    try {
        const std::string root = argv[1];
        tier_parity(root);
        thinking_ids(root);
        drafter_rule(root);
        zero_row_warning(root);
    } catch (const std::exception& error) {
        std::cerr << "FAIL unexpected: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " loop cli test failure(s)\n";
        return 1;
    }
    std::cout << "loop cli tests passed\n";
    return 0;
}
