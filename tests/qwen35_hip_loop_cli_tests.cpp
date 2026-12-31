// Host contract of the looped depth of the Qwen dense HIP engine (strix/qwen35/hip_loop_cli.hpp) for its two entry
// points, strix-hip-qwen35-decode and strix-hip-qwen35-serve: the one arithmetic resolver (both admit and refuse the
// same tier, prompt-window and KV combinations before an engine is built) and the server's route admission. The
// shared command line (options, tier reader, thinking ids, warnings) is covered by strix-loop-cli-tests.
//   strix-qwen35-hip-loop-cli-tests SOURCE_DIR
#include "strix/qwen35/hip_loop_cli.hpp"
#include "strix/qwen35/hip_loop_pair.hpp"
#include "strix/qwen35/mtp/dense_weights.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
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
sv::LoopCliSetup schedule(bool looped) {
    sv::LoopCliSetup setup;
    if (looped) {
        setup.decision.passes = 4;
        setup.decision.plan = {64, 24, 40, 4};
    }
    return setup;
}
Outcome decode_entry(bool looped, std::optional<Name> option, const DecodeFlags& flags = {}) {
    try {
        strix::profile::Inputs inputs;
        inputs.profile = sv::loop_cli_tier(option);
        return outcome(q::resolve_hip_loop_arithmetic(schedule(looped), inputs, flags.prefill, flags.kv, {true, false}));
    } catch (const std::invalid_argument& error) {
        return {.refused = error.what()};
    }
}
// The server uses the same reader. Leave its optional window and KV flags at their defaults here.
Outcome serve_entry(std::optional<Name> option) {
    try {
        strix::profile::Inputs inputs;
        inputs.profile = sv::loop_cli_tier(option);
        return outcome(q::resolve_hip_loop_arithmetic(schedule(true), inputs, q::PrefillFlags{}, q::hip_profile::KvFlags{}));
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
        {"--profile fast", Name::fast, nullptr, nullptr, true, ""},
        {"STRIX_PROFILE=fast", std::nullopt, "fast", nullptr, true, ""},
        {"--profile turbo", Name::turbo, nullptr, nullptr, false, "turbo"},
        {"STRIX_PROFILE=turbo", std::nullopt, "turbo", nullptr, false, "turbo"},
        {"--profile quality over STRIX_PROFILE=fast", Name::quality, "fast", nullptr, true, ""},
        {"--profile fast over STRIX_PROFILE=quality", Name::fast, "quality", nullptr, true, ""},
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
            check(decode.base == (sv::loop_cli_tier(c.option) == Name::fast ? Name::fast : Name::standard) &&
                      !decode.split && !decode.shadow && !decode.tail,
                  label + ": wrong arithmetic or per-pass KV");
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

    DecodeFlags fast_flags;
    fast_flags.prefill.width = 512U;
    const auto wide = decode_entry(true, Name::fast, fast_flags);
    check(wide.refused.empty() && wide.base == Name::fast && !wide.shadow && !wide.split,
          "FAST admits explicit wide windows on native BF16 state");
    for (const char* key : {"STRIX_DENSE_A4W4", "STRIX_DENSE_A4W4_LAYERS"}) {
        set_env(key, "1");
        check(decode_entry(true, Name::fast, fast_flags).refused.find("STRIX_DENSE_A4W4") != std::string::npos,
              "a physical layer override cannot arm a changed-depth schedule");
        set_env(key, nullptr);
    }
    set_env("STRIX_DENSE_FAST4_EMU", "g32");
    check(decode_entry(true, Name::fast, fast_flags).refused.find("STRIX_DENSE_FAST4_EMU") != std::string::npos,
          "FAST emulation cannot change looped prompt arithmetic");
    fast_flags.prefill.exact = true;
    check(decode_entry(true, Name::fast, fast_flags).refused.empty(), "emulation is inactive on exact prompt windows");
    fast_flags.prefill.exact = false;
    set_env("STRIX_DENSE_FAST4_EMU", nullptr);
    for (const auto* precision : {"int8", "int4"}) {
        fast_flags.kv = {};
        q::hip_profile::kvp::set(fast_flags.kv.kv, precision);
        fast_flags.kv.bf16_tail = 64U;
        const auto mirrored = decode_entry(true, Name::fast, fast_flags);
        check(mirrored.refused.empty() && mirrored.split && mirrored.shadow && mirrored.tail,
              "explicit FAST integer shadow with per-pass split walk");
        fast_flags.kv.walk = q::hip_profile::DecodeWalk::exact;
        check(!decode_entry(true, Name::fast, fast_flags).refused.empty(), "exact walk rejects mirrors");
    }
    fast_flags.kv = {};
    fast_flags.kv.walk = q::hip_profile::DecodeWalk::split;
    const auto split = decode_entry(true, Name::fast, fast_flags);
    check(split.refused.empty() && split.split && !split.shadow, "explicit FAST split keeps BF16 by default");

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

// A looped depth serves one serial lane: every setting that lane would drop is refused by name.
void serve_admission(const std::string& root) {
    set_env("STRIX_PROFILE", nullptr);
    const auto looped = sv::resolve_loop_cli(fixture(root, "4"), std::nullopt, lookup);
    check(looped.looped(), "--loop 4 must change the schedule");

    const auto refused = [&](const q::HipLoopServeAsk& ask) { return refusal([&] { q::admit_hip_loop_serve(looped, ask); }); };
    check(refused({}).empty(), "a looped depth with no other setting was refused");
    check(refused({.tensor_pair = true, .slots = 1U}).empty(), "a tensor pair must admit one logical lane");
    check(refused({.tensor_pair = true, .slots = 2U}).find("--slots") != std::string::npos, "a pair accepted packed lanes");
    check(refused({.packed_rows = true}).find("--packed-rows") != std::string::npos, "--packed-rows was accepted and dropped");
    check(refused({.group_rows = true}).find("--group-rows") != std::string::npos, "--group-rows was accepted and dropped");
    check(refused({.slots = 2U}).find("--slots") != std::string::npos, "--slots was accepted");
    check(refused({.layer_pair = true}).find("pair") != std::string::npos, "a pair route was accepted");
    check(refused({.prefix_cache = true}).find("--prefix-cache-mb") != std::string::npos, "the prefix cache was accepted");
    check(refused({.sessions = true}).find("--sessions") != std::string::npos, "sessions were accepted");

    // The native depth keeps the packed cohort route: nothing is refused there.
    const auto native = sv::resolve_loop_cli(sv::LoopCliArgs{}, std::nullopt, lookup);
    check(!native.looped(), "no --loop must be the native depth");
    q::admit_hip_loop_serve(native, {.tier = Name::standard});
    q::admit_hip_loop_serve(native, {.tier = Name::fast});
    q::admit_hip_loop_serve(native, {.tier = Name::turbo});
    check(refusal([&] { q::admit_hip_loop_serve(native, {.tier = Name::quality}); }).find("--loop-spec") !=
              std::string::npos, "quality without a spec must not fall through to FAST");
    const auto off = sv::resolve_loop_cli(fixture(root, "off"), Name::quality, lookup);
    check(!refusal([&] { q::admit_hip_loop_serve(off, {.tier = Name::quality}); }).empty(),
          "quality serving cannot silently run at native depth");
    q::admit_hip_loop_serve(looped, {.tier = Name::quality});
    q::admit_hip_loop_serve(native, {.layer_pair = true, .slots = 2U, .packed_rows = true, .group_rows = true,
                                     .prefix_cache = true, .sessions = true});
}

void quality_and_drafts(const std::string& root) {
    auto setup = sv::resolve_loop_cli(fixture(root, "auto"), Name::quality, lookup);
    strix::profile::Inputs in;
    in.profile = Name::quality;
    const auto arithmetic = [&] { return q::resolve_hip_loop_arithmetic(setup, in, {}, {}, {true, true}); };
    check(arithmetic().prefill.base_profile() == Name::standard, "quality without a preset must stay exact");
    const auto preset = [&](const std::string& fields) {
        setup.description = strix::model_description::parse(
            "schema = \"strix-model/v1\"\nname = \"fixture\"\n[dims]\nlayers = 64\n"
            "[loop]\nfirst = 24\nlast = 39\npasses_max = 8\n[presets]\ndefault = \"fast\"\n[presets.quality]\n" + fields);
    };
    preset("levers = \"fast\"\n");
    const auto fast = arithmetic();
    const auto contract = fast.prefill.contract();
    check(contract.base == Name::fast && contract.requested == Name::quality &&
          contract.depth == strix::profile::ProfileContract::Depth::adapter, "quality must report its actual FAST base");
    check(!fast.decode_kv.shadow() && !fast.decode_kv.split, "quality FAST keeps per-pass BF16 KV");
    preset("levers = \"fast\"\n[presets.quality.hip]\nlevers = \"exact\"\n");
    check(arithmetic().prefill.base_profile() == Name::standard, "HIP quality override");
    preset("levers = \"turbo\"\n");
    check(refusal([&] { (void)arithmetic(); }).find("levers") != std::string::npos, "unsafe quality tier");
    q::HipDenseSpecArgs args;
    const auto resolve = [&](bool plain, bool iu4, const char* env = nullptr) {
        return q::resolve_hip_loop_spec(setup, "model.gguf", args, plain, iu4, [](const auto&) { return true; }, env);
    };
    const auto auto_plan = resolve(false, true);
    check(!auto_plan.speculation_off && auto_plan.draft_rows && auto_plan.mtp_source == "model-mtp.safetensors",
          "auto must bind the calibrated sidecar and subset head");
    const auto json = q::hip_loop_receipt(setup, fast, auto_plan, true).dump();
    check(json.find("\"state_slots\":112") != std::string::npos && json.find("tp-pair") != std::string::npos &&
          json.find("mtp+context") != std::string::npos, "receipt must describe real visits, placement and drafting");
    check(!resolve(false, false).draft_rows, "a full draft head is required without IU4");
    check(resolve(true, true).speculation_off && resolve(false, true, "0").speculation_off, "diagnostic and environment OFF");
    args.no_mtp = true;
    check(resolve(false, true).speculation_off, "CLI OFF");
    args.no_mtp = false;
    args.mtp = "stock.gguf";
    check(refusal([&] { (void)resolve(false, true); }).find("--mtp FILE") != std::string::npos, "stock drafter leaked");
    args.mtp = "elsewhere/model-mtp.safetensors";
    check(resolve(false, true).mtp_source == args.mtp, "explicit sidecar");
    setup.decision.passes = 3;
    check(!refusal([&] { (void)resolve(false, true); }).empty(), "uncalibrated depth");
    args.mtp = "auto";
    check(resolve(false, true).speculation_off, "uncalibrated automatic request must run target-only");
}

void pair_agreement(const std::string& root) {
    namespace pair = strix::pair;
    auto setup = sv::resolve_loop_cli(fixture(root, "4"), Name::fast, lookup);
    strix::profile::Inputs in;
    in.profile = Name::fast;
    std::array rates{125.0, 100.0};
    q::HipLoopPair binding{rates, 16, false, true, true, true};
    std::array<std::uint32_t, 4> prompt{1, 10, 4, 5};
    std::array<std::uint32_t, 2> stops{7, 42};
    strix::TokenSamplingPolicy sampling;
    strix::TokenPenalties penalties;
    q::PrefillFlags pf;
    q::HipLoopRequest request{prompt, stops, sampling, penalties, pf, 8, 1, false, 0, 0, q::HipDenseCostMode::calibrated};
    const auto hello = [&](unsigned rank) {
        pair::PairHello out;
        out.protocol = 1U;
        out.rank = rank;
        q::bind_hip_loop_pair(out, setup, q::resolve_hip_loop_arithmetic(setup, in, pf, {}), binding);
        q::bind_hip_loop_request(out, request);
        return out;
    };
    set_env("STRIX_Q35_GDN_ROLLBACK", nullptr);
    const auto leader = hello(0);
    const auto agrees = [&] { return pair::hello_mismatch(leader, hello(1)).empty(); };
    check(agrees() && leader.slots == 1U && leader.max_rows == q::HipEngine::max_rows(), "complementary loop TP ranks");
    const auto mismatch = [&](auto& field, auto value, std::string_view what) {
        const auto initial = std::exchange(field, value);
        check(!agrees(), what);
        field = initial;
    };
    for (const char* mode : {"replay", "tape"}) {
        set_env("STRIX_Q35_GDN_ROLLBACK", mode);
        check(!agrees(), "inconsistent GDN rollback scheme");
    }
    set_env("STRIX_Q35_GDN_ROLLBACK", "legacy");
    check(agrees(), "an explicit default GDN rollback scheme is compatible");
    set_env("STRIX_Q35_GDN_ROLLBACK", nullptr);
    mismatch(setup.think.open, 20U, "opening token mismatch");
    mismatch(setup.think.close, 21U, "closing token mismatch");
    mismatch(setup.omega, 0.125, "extrapolation mismatch");
    mismatch(setup.decision.plan.first, 23U, "loop interval mismatch");
    mismatch(setup.spec.adapter_lora_alpha, 17U, "adapter scale mismatch");
    mismatch(in.profile, Name::standard, "base tier mismatch");
    mismatch(rates[1], 110.0, "uneven split mismatch");
    mismatch(binding.channel, false, "channel mismatch");
    mismatch(binding.full_logits, false, "head gather mismatch");
    mismatch(binding.drafts, false, "speculation mismatch");
    mismatch(binding.wide_exact, true, "prompt precision mismatch");
    mismatch(binding.prompt_rows, 32U, "prompt width mismatch");
    mismatch(prompt[1], 11U, "different prompt delimiter");
    mismatch(stops[1], 43U, "different early stop");
    mismatch(sampling.seed, 7U, "different sampling seed");
    mismatch(penalties.repetition, 1.1, "different penalties");
    mismatch(pf.tf_rows, 1U, "different prompt tail");
    mismatch(request.generate, 9U, "different generation budget");
    mismatch(request.force, true, "different placement override");
    mismatch(request.costs, q::HipDenseCostMode::table, "asymmetric collective calibration");
    ++setup.decision.passes;
    check(!refusal([&] { (void)hello(1); }).empty(), "stale depth/plan must fail locally");
    ++setup.decision.plan.passes;
    check(!agrees(), "different valid depths");
    setup.decision.plan.exit_threshold = 0.5;
    check(!refusal([&] { (void)hello(1); }).empty(), "selective pass unsupported");
}

void dense_predictor(const std::string& root) {
    namespace fs = std::filesystem;
    const auto roles = q::dense_mtp_weights(4, 8, 6, 2, 2);
    std::string header = "{";
    std::vector<std::uint16_t> data;
    for (const auto& role : roles) {
        if (!data.empty()) header += ',';
        const auto offset = data.size() * sizeof(data[0]);
        data.resize(data.size() + role.inputs * (role.outputs ? role.outputs : 1U), 0x3e80U);  // BF16 0.25
        header += "\"" + std::string(role.checkpoint) + "\":{\"dtype\":\"BF16\",\"shape\":[";
        if (role.outputs) header += std::to_string(role.outputs) + ',';
        header += std::to_string(role.inputs) + "],\"data_offsets\":[" + std::to_string(offset) + ',' +
                  std::to_string(data.size() * sizeof(data[0])) + "]}";
    }
    header += '}';
    while (header.size() % 8U) header += ' ';
    const auto path = fs::temp_directory_path() /
        ("strix-loop-mtp-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".safetensors");
    struct Cleanup {
        fs::path file;
        ~Cleanup() { std::error_code ec; fs::remove(file, ec); }
    } cleanup{path};
    {
        std::ofstream out(path, std::ios::binary);
        const std::uint64_t size = header.size();
        out.write(reinterpret_cast<const char*>(&size), sizeof(size));
        out << header;
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(data[0])));
    }
    auto tensors = strix::weights::load_safetensors(path);
    q::validate_dense_mtp(roles, tensors);
    check(q::dense_mtp_gain(tensors.at("mtp.norm.weight")) == std::vector<float>(4, 1.25F), "FP32 norm gains");
    const auto invalid = [&] { return !refusal([&] { q::validate_dense_mtp(roles, tensors); }).empty(); };
    auto& query = tensors.at("mtp.layers.0.self_attn.q_proj.weight");
    check(query.shape == std::vector<std::uint64_t>({12, 4}), "gated Q width");
    query.shape[0] = 6;
    check(invalid(), "ungated Q");
    query.shape[0] = 12;
    query.dtype = "F32";
    check(invalid(), "unsupported matrix format");
    query.dtype = "BF16";
    tensors.erase("mtp.fc.weight");
    check(invalid(), "missing join");
    q::HipLoopLoad loaded;
    loaded.adapter = root + "/models/qwen3.8-27b.toml";
    q::HipDenseSpecPlan spec;
    const auto model = root + "/models/registry.toml";
    const auto target = q::hip_loop_assets(model, loaded, spec);
    spec.mtp_source = path.string();
    const auto with_mtp = q::hip_loop_assets(model, loaded, spec);
    check(with_mtp != target, "pair identity must cover the selected sidecar");
    loaded.adapter = model;
    check(q::hip_loop_assets(model, loaded, spec) != with_mtp, "pair identity must cover the adapter");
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
        quality_and_drafts(root);
        pair_agreement(root);
        dense_predictor(root);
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
