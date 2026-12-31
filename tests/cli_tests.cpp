#include "strix/cli/cli.hpp"
#include "strix/device/gate.hpp"
#include "strix/cli/registry_root.hpp"
#include "strix/pair/mode.hpp"
#include "strix/profile/pair_mode.hpp"
#include "strix/profile/rot_lut.hpp"
#include "strix/deploy/route.hpp"
#include "strix/serve/json.hpp"
#include "../src/cli/detail.hpp"
#include "strix/spec/draft/speculation_default.hpp"
#include "strix/turbo.hpp"
#include "../src/hy4/hy4_speculation.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

namespace {
using namespace strix::cli;
using strix::serve::parse_json;
namespace fs = std::filesystem;
namespace support = strix::support;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class F>
void refuses(F&& fn, std::string_view reason) {
    try {
        fn();
    } catch (const std::invalid_argument& error) {
        require(std::string_view(error.what()).find(reason) != std::string_view::npos, error.what());
        return;
    }
    throw std::runtime_error("expected refusal");
}

class Probes final : public DoctorProbes {
public:
    Platform host = Platform::linux_host;
    bool nodes_open = false, hip_loaded = true, cuda_loaded = false;
    bool kfd_skip = false, has_devices_file = false;
    std::vector<std::string> hip_archs{"gfx1151"};

private:
    Platform platform() const override { return host; }
    Check os() const override { return {"os", Status::ok, "test Linux"}; }
    Check cpu() const override { return {"cpu", Status::ok, "test \"CPU\""}; }
    Check ram() const override { return {"ram", Status::warn, "unavailable"}; }
    Check runtime(std::string_view name) const override {
        return {std::string(name), (name == "hip" && hip_loaded) || (name == "cuda" && cuda_loaded) ?
                Status::ok : Status::warn, "load probe"};
    }
    std::vector<std::string> architectures(std::string_view backend) const override {
        if (backend == "hip") return hip_archs;
        if (backend == "cuda") return {"120"};
        return {"x86_64"};
    }
    Check node(std::string_view name) const override {
        if (name == "/dev/kfd" && kfd_skip) return {std::string(name), Status::skip, "absent"};
        return {std::string(name), nodes_open ? Status::ok : Status::fail, nodes_open ? "open" : "access denied"};
    }
    Check component(std::string_view name) const override {
        return {std::string(name), Status::skip, "no receipt\nfound"};
    }
    bool devices_declared() const override { return has_devices_file; }
};

void model_catalog(const fs::path& data) {
    const auto entries = strix::model_registry::load((data / "models/registry.toml").string());
    const auto matrix = support::load(data / "support/matrix.toml");
    const auto catalog = strix::model::bindings();
    const auto routes = strix::model::launch_routes();
    require(catalog.size() == entries.size(), "one binding per registry description");
    for (const auto& entry : entries) {
        const auto bound = [&](const auto& row) { return row.describes(entry); };
        require(std::ranges::count_if(catalog, bound) == 1, "model binding and registry disagree");
        const auto& binding = *std::ranges::find_if(catalog, bound);
        auto wrong = entry;
        wrong.family += "_other";
        require(!binding.describes(wrong), "description ID alone cannot admit a different family");
        if (entry.family == "qwen35" || entry.id == "inkling2_small")
            require(binding.engine_key.empty(), "no implicit dense or inspection-only service");
        if (entry.id == "inkling2_mini")
            require(binding.engine_key == entry.family, "Mini keeps the family installer key");  // factories.install("inkling2")
    }
    for (const auto& route : routes) {
        const bool serving = route.function == "serve";
        const auto accepts = [&](const auto& entry) { return route.matches(entry, serving, route.backend); };
        const auto entry = std::ranges::find_if(entries, accepts);
        require(entry != entries.end(), "launcher source absent from registry");
        auto missing_app = *entry;
        missing_app.apps.clear();
        require(!accepts(missing_app) && !route.matches(*entry, !serving, {}) &&
                !route.matches(*entry, serving, "absent"), "launcher requires source, function and backend");
        require(std::ranges::any_of(matrix.rows, [&](const auto& row) {
            return row.family == route.family && row.backend == route.backend && row.function == route.function;
        }), "launcher has no matching support contract");
    }
    // Sharing a source or changing a known ID's family cannot confer admission.
    for (auto entry : entries) {
        if (entry.id != "inkling2_small") continue;
        for (const auto& route : routes) {
            entry.apps = {std::string(route.source)};
            require(!route.matches(entry, false, {}), "inspection-only shape inherited a Mini route");
            entry.id = "qwen3_8_27b";
            require(!route.matches(entry, false, {}), "known ID changed family");
            entry.id = "inkling2_small";
        }
    }
}

void parsing() {
    require(parse({"--version"}).verb == Verb::version, "version alias");
    require(parse({"version"}).verb == Verb::version, "version command");
    const auto request = parse({"serve", "fixture-qwen", "--host", "::1", "--port", "9000", "--",
                                "model path.gguf", "--json"});
    require(request.host == "::1" && request.port == "9000" && !request.json &&
            request.args == std::vector<std::string>{"model path.gguf", "--json"}, "passthrough boundary");
    require(parse({"run", "fixture-qwen", "--rot-lut", "auto"}).rot_lut == "auto" &&
            parse({"serve", "fixture-qwen", "--rot-lut=off"}).rot_lut == "off" &&
            parse({"run", "fixture-qwen", "--rot-lut-pack", "my pack"}).rot_lut == "my pack", "rot-lut aliases");
    refuses([] { (void)parse({"run", "fixture-qwen", "--rot-lut="}); }, "requires");
    refuses([] { (void)parse({"run", "fixture-qwen", "--rot-lut=auto", "--rot-lut-pack", "p"}); }, "duplicate");
    namespace regular = strix::weight::rot_lut::family;
    namespace hybrid = strix::weight::hybrid_rot_lut;
    const auto read = [](const char* key) {
        const auto* v = strix::levers::raw(key);
        return std::string(v ? v : "");
    };
    const auto old = read(regular::kPackEnv), old_hybrid = read(hybrid::kPackEnv);
    std::ostringstream log;
    {
        strix::profile::rot_lut::Scope outer;
        outer.apply("test.pack", "qwen", "", {}, nullptr, {}, log);
        require(read(regular::kPackEnv) == "test.pack" && read(hybrid::kPackEnv).empty(), "manifest pack");
        for (auto family : {"glm5", "deepseek41", "minimax"}) {
            strix::profile::rot_lut::Scope inner;
            inner.apply("overlay.pack", family, "", {}, nullptr, {}, log);
            require(read(regular::kPackEnv).empty() && read(hybrid::kPackEnv) == "overlay.pack", "hybrid pack");
            strix::profile::rot_lut::Scope disabled;
            disabled.apply("off", family, "", {}, nullptr, {}, log);
            require(read(hybrid::kPackEnv).empty(), "off overrides environment");
        }
        strix::profile::rot_lut::Scope discovery;
        discovery.apply("auto", "qwen", "", {}, nullptr, {}, log);
        require(read(regular::kPackEnv) == "off", "auto without sibling");
    }
    require(read(regular::kPackEnv) == old && read(hybrid::kPackEnv) == old_hybrid, "restore pack environment");
    const auto init = parse({"devices", "init", "--output", "cards.toml"});
    require(init.devices_init && init.devices == "cards.toml", "devices init output");
    refuses([] { (void)parse({"devices", "--output", "cards.toml"}); }, "unexpected");
    strix::device::Visible gpu;
    gpu.pci = "0000:03:00.0";
    gpu.arch = "gfx1151";
    gpu.name = "GPU \"A\"";
    const auto cards = strix::device::parse_declaration(devices_toml({gpu}));
    require(cards.devices.size() == 1 && cards.devices.front().pci == gpu.pci &&
            cards.devices.front().name == gpu.name && !cards.devices.front().planned, "round-trip detected GPU");
    refuses([] { (void)devices_toml({}); }, "no GPUs");
    const auto pair = parse({"serve", "fixture-qwen", "--pair", "--replica", "first:8080",
                             "--replica", "second:8080", "--profile", "exact", "--print-effective-config"});
    require(pair.pair && pair.pair_replicas == std::vector<std::string>{"first:8080", "second:8080"} &&
            pair.profile == strix::profile::Name::standard && pair.print_effective_config, "pair serving arguments");
    refuses([] { (void)parse({"run", "fixture-qwen", "--pair"}); }, "unexpected");
    require(parse({"serve", "fixture-qwen", "--vision", "mmproj.gguf"}).vision == "mmproj.gguf" &&
            parse({"run", "fixture-qwen", "--vision", "mmproj.gguf"}).vision == "mmproj.gguf" &&
            parse({"serve", "fixture-qwen"}).vision.empty(), "--vision is a launch option");
    refuses([] { (void)parse({"serve", "fixture-qwen", "--vision"}); }, "requires a value");
    refuses([] { (void)parse({"serve", "fixture-qwen", "--vision", "a.gguf", "--vision", "b.gguf"}); }, "unexpected");
    refuses([] { (void)parse({"inspect", "fixture-qwen", "--vision", "a.gguf"}); }, "unexpected");
    refuses([] { (void)parse({"serve", "fixture-qwen", "--pair", "--pair"}); }, "unexpected");
    require(parse({"plan", "fixture-qwen", "--context", "2048", "--json"}).context == 2048, "context");
    refuses([] { (void)parse({"plan", "fixture-qwen", "--context", "2048"}); }, "--json");
    refuses([] { (void)parse({"plan", "fixture-qwen", "--context", "4096extra", "--json"}); }, "integer");
    refuses([] { (void)parse({"serve", "fixture-qwen", "--port", "65536"}); }, "--port");
    refuses([] { (void)parse({"run", "fixture-qwen", "--generate", "1"}); }, "unexpected");
    refuses([] { (void)parse({"run", "fixture-qwen", "--kv"}); }, "requires a value");
    refuses([] { (void)parse({"run", "fixture-qwen", "--kv=fp5"}); }, "expects native|");
    refuses([] { (void)parse({"run", "fixture-qwen", "--kv=native", "--kv", "fp8"}); }, "already set");
    refuses([] { (void)parse({"inspect", "--json"}); }, "requires MODEL");
    refuses([] { (void)parse({"support", "--state", "unknown"}); }, "unknown support state");
    refuses([] { (void)parse({"support", "--backend"}); }, "requires a value");
    refuses([] { (void)parse({"support", "--family", "qwen", "--family", "glm5"}); }, "unexpected");
}

void inspection(const fs::path& data, const Probes& probes, const ExecutableExists& exists) {
    std::ostringstream out;
    const auto invoke = [&](const std::vector<std::string>& args, int status = 0) {
        out.str("");
        require(dispatch(parse(args), "test bin", data, probes, exists, out) == status, "dispatch status");
        return out.str();
    };
    const auto result = parse_json(invoke({"models", "list", "--json"}));
    require(result.size() == 2 && result.as_array()[0].find("name")->as_string() == "fixture-pair", "registry fixture");
    const auto inspected = parse_json(invoke({"inspect", "fixture_qwen", "--json"}));
    require(inspected.find("metadata")->find("dims")->find("layers")->as_int() == 2, "describe fixture");
#ifdef STRIX_CLI_QWEN_DESCRIPTION
    strix::model_registry::Entry canonical;
    canonical.name = "qwen3.8-flash-next";
    canonical.family = "qwen";
    const auto incomplete = strix::model_description::parse("name = \"qwen3.8-flash-next\"");
    refuses([&] { validate_description(canonical, incomplete); }, "Qwen model description refused");
#endif
    const auto planned = parse_json(invoke({"plan", "fixture-qwen", "--context", "2048", "--devices",
        (data / "devices.toml").string(), "--json"}, 2));
    require(planned.find("kind")->as_string() == "plan" && !planned.find("measurement")->as_bool() &&
            planned.find("status")->as_string() == "refused" && planned.find("device_budgets")->size() == 1,
            "plan reports budgets and preserves unknown admission");
    const auto& ceiling = planned.find("device_budgets")->as_array().front();
    require(ceiling.find("planned")->as_bool() && ceiling.find("arch")->as_string() == "gfx1151" &&
            ceiling.find("unified")->as_bool(), "profile-only CLI shape retains planning status and UMA facts");
    refuses([&] { (void)parse({"update"}); }, "unknown command");
    refuses([&] { (void)parse({"rollback"}); }, "unknown command");
    require(invoke({"--help"}).find("update") == std::string::npos, "help omits update");
    require(invoke({"--help"}).find("rollback") == std::string::npos, "help omits rollback");
    require(parse({"run", "fixture-qwen", "--print-config"}).print_effective_config, "--print-config alias");

    const auto doctor_result = parse_json(invoke({"doctor", "--json"}));
    const auto& checks = doctor_result.find("checks")->as_array();
    require(checks.size() == 15 && checks[1].find("detail")->as_string() == "test \"CPU\"", "doctor schema");
    for (const auto& check : checks)
        require(check.size() == 3 && check.find("name")->is_string() && check.find("status")->is_string() &&
                check.find("detail")->is_string(), "doctor check schema");
    require(checks[3].find("status")->as_string() == "fail" &&
            checks.back().find("detail")->as_string().find("requires /dev/kfd and /dev/dri") != std::string::npos &&
            checks.back().find("detail")->as_string().find("recommended package component") == std::string::npos,
            "doctor reports blocked recommendation");

    const auto dry = invoke({"serve", "fixture-qwen", "--host", "::1", "--port", "9000", "--dry-run",
        "--", "model path.gguf", "--http-batch", "0"});
#if defined(_WIN32)
    const std::string expected = "\"model path.gguf\" \"--http-serve\" \"--http-bind\" \"::1\" \"--http-port\" \"9000\" \"--http-batch\" \"0\"";
#else
    const std::string expected = "'model path.gguf' '--http-serve' '--http-bind' '::1' '--http-port' '9000' '--http-batch' '0'";
#endif
    require(dry.find("strix-hip-decode-token") != std::string::npos && dry.ends_with(expected + "\n"), "serve dry run");
}

void support_policy(const fs::path& data, const ExecutableExists& exists) {
    const auto matrix = support::load(data / "support/matrix.toml");
    Probes probes;
    probes.nodes_open = true;
    std::ostringstream out;
    const auto invoke = [&](const std::vector<std::string>& args) {
        out.str("");
        require(dispatch(parse(args), "test bin", data, probes, exists, out) == 0, "support dispatch");
        return out.str();
    };
    const auto rows = support::query(matrix, {"qwen", "hip", support::State::implemented});
    require(rows.size() == 1 && rows[0]->arch == "gfx1200", "fixture query");
    const std::vector<std::string> args{"support", "--family", "qwen", "--backend", "hip", "--state", "implemented"};
    require(invoke(args) == support::markdown(rows, matrix.consumers), "shared Markdown rendering");
    auto json_args = args;
    json_args.push_back("--json");
    require(invoke(json_args) == support::json(rows, matrix.consumers), "shared JSON rendering");

    const auto linux_report = invoke({"doctor"});
    require(linux_report.find("[packaged]; recommended package component hip") != std::string::npos &&
            linux_report.find("[connected]") != std::string::npos &&
            linux_report.find("gfx1200") == std::string::npos && linux_report.find("/windows/") == std::string::npos,
            "only matching packaged rows recommended");
    probes.hip_archs = {"gfx1200", "gfx9999"};
    const auto lower_report = invoke({"doctor"});
    require(lower_report.find("gfx1200/linux/cli-generate (fixture-gguf) [implemented]") != std::string::npos &&
            lower_report.find("gfx9999/linux: no support matrix row") != std::string::npos &&
            lower_report.find("recommended package component") == std::string::npos, "low and unknown architectures");
    probes.hip_archs.clear();
    require(invoke({"doctor"}).find("hip: architecture unavailable") != std::string::npos, "unknown architecture");
    probes.host = Platform::windows_host;
    probes.cuda_loaded = true;
    require(invoke({"doctor"}).find("cuda/120/windows/serve (fixture-gguf) [implemented]") != std::string::npos,
            "Windows backend matched by architecture");
    {
        Probes next_probes;
        const auto run_doctor = [&]() {
            out.str("");
            require(dispatch(parse({"doctor"}), "test bin", data, next_probes, exists, out) == 0, "doctor next");
            return out.str();
        };
        next_probes.nodes_open = false;
        require(run_doctor().ends_with("next: check /dev/kfd and /dev/dri permissions (groups render, video), then re-run strix doctor\n"),
                "doctor suggests /dev/kfd and /dev/dri permissions on Linux HIP failure");
        next_probes.hip_loaded = false;
        next_probes.cuda_loaded = true;
        next_probes.kfd_skip = true;
        const auto nv_only = run_doctor();
        require(nv_only.find("/dev/kfd permissions") == std::string::npos &&
                nv_only.ends_with("next: strix devices init\n"),
                "doctor avoids /dev/kfd hint on Linux NVIDIA-only host and suggests init");
        next_probes.has_devices_file = true;
        require(run_doctor().ends_with("next: strix devices\n"),
                "doctor suggests strix devices when declaration already exists");
        next_probes.cuda_loaded = false;
        next_probes.kfd_skip = false;
        next_probes.nodes_open = true;
        require(run_doctor().ends_with("next: strix support\n"),
                "doctor suggests strix support when no backend loaded");
    }
    refuses([&] { (void)invoke({"serve", "fixture-qwen"}); },
            "qwen/cuda/120/windows/serve (fixture-gguf) [implemented] is below connected; Fixture server is pending.");
    refuses([&] { (void)invoke({"run", "fixture-qwen", "--dry-run"}); },
            "no support matrix row for qwen/hip/windows/cli-generate");
}

void launch(const fs::path& data, const ExecutableExists& exists) {
    auto entries = strix::model_registry::load((data / "models/registry.toml").string());
    auto matrix = support::load(data / "support/matrix.toml");
    const fs::path bin = "test bin";
    Probes probes;
    const auto resolve_args = [&](const std::vector<std::string>& args) {
        return resolve(parse(args), entries, matrix, probes, bin, exists);
    };
    const auto qwen = resolve_args({"run", "assets/fixture-qwen.gguf", "--dry-run", "--", "1", "--generate", "256"});
    require(qwen.executable.parent_path() == bin && qwen.executable.stem() == "strix-hip-decode-token", "Qwen run route");
    require(qwen.args == std::vector<std::string>{"assets/fixture-qwen.gguf", "1", "--generate", "256"}, "run passthrough");
    // strix and strix-serve forward the startup selection through one spelling (pair::mode_argument), which the family
    // parser and its server config read into the same resolver input.
    const auto paired = resolve_args({"run", "assets/fixture-qwen.gguf", "--pair-mode", "auto", "--dry-run", "--", "1"});
    require(std::count(paired.args.begin(), paired.args.end(), strix::pair::mode_argument(strix::pair::StartupMode::automatic)) == 1,
            "pair mode forwarded in the shared spelling");
    // A row for a different GPU must not authorize launch even when it is packaged.
    auto cross_arch = matrix;
    for (auto& row : cross_arch.rows) {
        if (row.family == "qwen" && row.backend == "hip" && row.function == "cli-generate")
            row.state = row.arch == "gfx1200" ? support::State::packaged : support::State::declared;
    }
    const auto request = parse({"run", "fixture-qwen", "--dry-run", "--", "model.gguf"});
    refuses([&] { (void)resolve(request, entries, cross_arch, probes, bin, exists); },
            "gfx1151/linux/cli-generate");
    Probes gfx1200;
    gfx1200.hip_archs = {"gfx1200"};
    require(resolve(request, entries, cross_arch, gfx1200, bin, exists).executable.stem() ==
            "strix-hip-decode-token", "matching gfx1200 can launch");
    Probes unknown;
    unknown.hip_archs.clear();
    refuses([&] { (void)resolve(request, entries, cross_arch, unknown, bin, exists); },
            "no support matrix row for qwen/hip/linux/cli-generate");
    // --vision FILE reaches the engine as its own option, once, after the engine operands, for run and serve.
    const auto vision_run = resolve_args({"run", "assets/fixture-qwen.gguf", "--vision", "mmproj.gguf", "--dry-run", "--", "1"});
    require(vision_run.args == std::vector<std::string>{"assets/fixture-qwen.gguf", "1", "--vision", "mmproj.gguf"},
            "--vision reaches the run engine");
    const auto vision_serve = resolve_args({"serve", "assets/fixture-qwen.gguf", "--vision", "mmproj.gguf", "--dry-run"});
    require(std::count(vision_serve.args.begin(), vision_serve.args.end(), "--vision") == 1 &&
            std::find(vision_serve.args.begin(), vision_serve.args.end(), "mmproj.gguf") ==
                std::find(vision_serve.args.begin(), vision_serve.args.end(), "--vision") + 1,
            "--vision reaches the serve engine");
    refuses([&] { (void)resolve_args({"serve", "assets/fixture-qwen.gguf", "--vision", "a.gguf", "--dry-run", "--", "--vision", "b.gguf"}); },
            "duplicate --vision");
    const auto pair = resolve_args({"run", "fixture_pair", "--", "pair.gguf", "--rank", "1", "--transport", "usb4auto"});
    require(pair.executable.stem() == "strix-deepseek41-serve" && pair.args[0] == "pair.gguf", "pair production route");
    const auto follower = resolve_args({"serve", "fixture_pair", "--", "pair.gguf", "--rank", "1", "--transport", "usb4auto"});
    require(follower.args == pair.args, "follower uses the pair command");
    const auto run_kv = resolve_args({"run", "fixture_pair", "--kv=native", "--", "pair.gguf",
                                      "--rank", "1", "--transport", "usb4auto"});
    const auto serve_kv = resolve_args({"serve", "fixture_pair", "--kv", "native", "--", "pair.gguf",
                                        "--rank", "1", "--transport", "usb4auto"});
    auto expected_kv = pair.args;
    expected_kv.insert(expected_kv.end(), {"--kv", "native"});
    require(run_kv.args == expected_kv && serve_kv.args == expected_kv, "same KV request reaches both native parsers");
    const auto leader = resolve_args({"serve", "fixture_pair", "--", "pair.gguf", "--rank", "0", "--transport", "usb4auto"});
    require(leader.args[1] == "--http-port", "leader starts HTTP");
    refuses([&] { (void)resolve_args({"run", "fixture-pair", "--", "pair.gguf"}); }, "--rank");
    refuses([&] { (void)resolve_args({"run", "fixture-pair", "--", "pair.gguf", "--rank", "1"}); }, "--transport");
    refuses([&] { (void)resolve_args({"run", "fixture-pair", "--", "pair.gguf", "--rank", "2"}); }, "--rank");
    refuses([&] { (void)resolve_args({"run", "fixture-qwen"}); }, "asset path");
    refuses([&] { (void)resolve_args({"run", "unknown.gguf"}); }, "unknown model");
    refuses([&] { (void)resolve(parse({"run", "fixture-qwen"}), entries, matrix, probes, bin,
                                [](const auto&) { return false; }); }, "no matching executable");
    matrix.rows[0].state = support::State::declared;
    refuses([&] { (void)resolve_args({"run", "fixture-qwen"}); },
            "qwen/hip/gfx1151/linux/cli-generate (fixture-gguf) [declared] is below connected");
    matrix.rows[0].state = support::State::packaged;
    entries.back().apps.clear();
    refuses([&] { (void)resolve_args({"run", "fixture-qwen"}); }, "no registered run route");
}

void model_presets(const fs::path& data, const ExecutableExists& exists) {
    namespace profile = strix::profile;
    using profile::Name;
    const auto entries = strix::model_registry::load((data / "models/registry.toml").string());
    const auto matrix = support::load(data / "support/matrix.toml");
    Probes probes;
    for (const auto& entry : entries) {
        const auto description = strix::model_description::load((data / entry.description).string());
        require(description.find("presets") != nullptr, "every registered model declares presets");
        for (const auto* backend : {"hip", "cuda"}) {
            const auto exact = profile::resolve_model_preset(description, Name::standard, backend);
            const auto implicit = profile::resolve_model_preset(description, {}, backend);
            const auto* declared_default = description.find("presets.default");
            require(declared_default != nullptr, "every model declares an implicit preset");
            const auto* declared_name = std::get_if<std::string>(&declared_default->data);
            require(declared_name != nullptr, "implicit preset must be a string");
            require(implicit.requested == profile::parse_tier(*declared_name),
                    "implicit preset must agree with its declared tier");
            if (entry.family == "ernie") {
                require(exact.levers == Name::standard && implicit.levers == Name::fast,
                        "ERNIE inventory resolves EXACT on request and FAST by default");
                // 3c0eef1101 binds ERNIE to the shared resolver: FAST and TURBO are declared presets; FAST is the default.
                require(profile::resolve_model_preset(description, Name::fast, backend).levers == Name::fast &&
                            profile::resolve_model_preset(description, Name::turbo, backend).levers == Name::turbo,
                        "ERNIE declares FAST and TURBO presets");
                continue;
            }
            const auto fast = profile::resolve_model_preset(description, Name::fast, backend);
            const auto turbo = profile::resolve_model_preset(description, Name::turbo, backend);
            if (entry.family == "glm5") {
                const auto column = std::string_view(backend) == "hip" ? Name::turbo : Name::fast;
                require(turbo.levers == column, "GLM chooses the native column for the selected backend");
                std::vector<std::string> args;
                turbo.append_options(args);
                require(args == std::vector<std::string>{"--profile", std::string(profile::tier_word(column))},
                        "GLM passes the backend's product profile to the native engine");
            }
            if (entry.family == "hy4_flash")
                require(turbo.levers == Name::turbo, "Hy4 TURBO reaches the native TURBO resolver");
            if (entry.family == "inkling2")
                // d3e2da6fd6: production Inkling launches use the FAST preset (presets.default = "fast").
                require(implicit.requested == Name::fast && implicit.levers == Name::fast,
                        "Inkling Mini implicit profile is FAST");
            require(exact.levers == Name::standard && fast.levers == Name::fast && fast.requested == Name::fast,
                    "explicit exact and FAST select their native columns");
            if (entry.family == "inkling2" && std::string_view(backend) == "hip") {
                std::vector<std::string> forwarded;
                turbo.append_options(forwarded);
                require(forwarded == std::vector<std::string>{"--profile", "turbo"},
                        "served Inkling TURBO reaches the engine with the CLI's --profile turbo");
            }
            const auto* turbo_levers = description.find(std::string("presets.turbo.") + backend + ".levers");
            if (turbo_levers == nullptr) turbo_levers = description.find("presets.turbo.levers");
            const auto* declared_levers = turbo_levers ? std::get_if<std::string>(&turbo_levers->data) : nullptr;
            const auto expected_levers = declared_levers ? profile::parse_tier(*declared_levers) : fast.levers;
            require(turbo.requested == Name::turbo && turbo.levers == expected_levers,
                    "TURBO selects its backend override or the model's declared levers");
            if (entry.family == "deepseek41") {
                const auto column = std::string_view(backend) == "hip" ? Name::turbo : Name::fast;
                std::vector<std::string> args;
                turbo.append_options(args);
                require(turbo.requested == Name::turbo && turbo.levers == column &&
                            args == std::vector<std::string>{"--profile", std::string(profile::tier_word(column))},
                        "DeepSeek TURBO forwards a native profile supported by the selected backend");
                require(implicit.requested == Name::turbo && implicit.levers == column,
                        "DeepSeek implicit preset is the TURBO product default (FAST on CUDA)");
            }
            require(exact.kv != "fp8" && fast.kv != "fp8", "FP8 KV shadow is TURBO only");
            require((turbo.kv == "fp8") == (entry.family == "qwen35" && std::string_view(backend) == "cuda"),
                    "only the CUDA dense route has an FP8 KV shadow");
            require(fast.config.find("weights")->find("role")->is_object() && fast.config.find("drafter"),
                    "host configuration reports weight roles and drafter");
        }
    }

    const auto qwen = strix::model_description::load((data / "models/qwen3.8-flash-next.toml").string());
    const auto qwen_turbo = profile::resolve_model_preset(qwen, Name::turbo, "hip");
    std::vector<std::string> qwen_args;
    qwen_turbo.append_options(qwen_args);
    require(!qwen_turbo.weights_pack.empty() && qwen_turbo.weights_groups == "gdn_in" &&
                qwen_turbo.weights_keep_layers == "0-15,32-39" &&
                qwen_args == std::vector<std::string>{"--profile", "turbo", "--turbo-weights-profile-pack", qwen_turbo.weights_pack,
                                                      "--turbo-onfly-groups", "gdn_in", "--turbo-onfly-keep-layers", "0-15,32-39"},
            "Qwen HIP TURBO projects its resident calibrated pack and the pack's qualified selection as a default");
    require(qwen_turbo.config.find("weights_keep_layers") && qwen_turbo.config.find("weights_groups"),
            "the receipt configuration states the pack selection");
    std::vector<std::string> qwen_own_groups{"--turbo-onfly-groups=all"};
    qwen_turbo.append_options(qwen_own_groups);
    require(std::ranges::count(qwen_own_groups, std::string("--turbo-onfly-groups")) == 0 &&
                std::ranges::count(qwen_own_groups, std::string("--turbo-onfly-keep-layers")) == 1,
            "a selection switch the request sets wins over the preset's");
    std::vector<std::string> qwen_explicit{"--turbo-weights", "native"};
    qwen_turbo.append_options(qwen_explicit);
    require(std::ranges::count(qwen_explicit, std::string("--turbo-weights-profile-pack")) == 0 &&
                std::ranges::count(qwen_explicit, std::string("--turbo-onfly-keep-layers")) == 0,
            "an explicit weight source keeps the preset pack and its selection out");
    for (const auto& [tier, backend] : {std::pair{Name::fast, "hip"}, std::pair{Name::turbo, "cuda"}}) {
        std::vector<std::string> args;
        profile::resolve_model_preset(qwen, tier, backend).append_options(args);
        require(std::ranges::count(args, std::string("--turbo-weights-profile-pack")) == 0,
                "the resident pack is the HIP TURBO preset only");
    }
    const auto minimax = strix::model_description::load((data / "models/minimax-m3.1-flash.toml").string());
    std::vector<std::string> minimax_args;
    profile::resolve_model_preset(minimax, Name::turbo, "hip").append_options(minimax_args);
    require(minimax_args == std::vector<std::string>{"--profile", "turbo"},
            "MiniMax passes --profile turbo to the pair engine");

    {
        // Qwen4: the HIP TURBO preset projects its TURBO model file (G5) and the pack id the engine must admit.
        const auto qwen4 = strix::model_description::load((data / "models/qwen4-35b-a3b.toml").string());
        const auto q4turbo = profile::resolve_model_preset(qwen4, Name::turbo, "hip");
        std::vector<std::string> args;
        q4turbo.append_options(args);
        require(q4turbo.model_file == "qwen4fix4-g5.gguf" && q4turbo.model_pack == "qwen4-udplus-g5-q5ple-v1" &&
                    args == std::vector<std::string>{"--profile", "turbo", std::string(profile::turbo::kProfileModelOption),
                                                     "qwen4fix4-g5.gguf", std::string(profile::turbo::kProfileModelPackOption),
                                                     "qwen4-udplus-g5-q5ple-v1"},
                "Qwen4 HIP TURBO projects the G5 model file and its pack id as a default");
        require(q4turbo.config.find("model_file") != nullptr, "the receipt configuration states the TURBO model file");
        for (const auto* backend : {"hip", "cuda"}) {
            std::vector<std::string> fast_args, implicit_args;
            profile::resolve_model_preset(qwen4, Name::fast, backend).append_options(fast_args);
            profile::resolve_model_preset(qwen4, std::nullopt, backend).append_options(implicit_args);
            require(fast_args == std::vector<std::string>{"--profile", "fast"} &&
                    implicit_args == std::vector<std::string>{"--profile", "exact"},
                    "Qwen4 keeps its FAST and implicit EXACT presets");
        }
        for (const auto* option : {"--turbo-weights-pack", "--turbo-weights-profile-pack", "--turbo-weights"}) {
            std::vector<std::string> explicit_weights{option, "x"};
            q4turbo.append_options(explicit_weights);
            require(std::ranges::count(explicit_weights, std::string(profile::turbo::kProfileModelOption)) == 0,
                    "an explicit weight request keeps the given model");
        }
        for (const auto& [tier, backend] : {std::pair{Name::fast, "hip"}, std::pair{Name::standard, "hip"},
                                            std::pair{Name::turbo, "cuda"}}) {
            std::vector<std::string> other;
            profile::resolve_model_preset(qwen4, tier, backend).append_options(other);
            require(std::ranges::count(other, std::string(profile::turbo::kProfileModelOption)) == 0,
                    "the TURBO model file is the HIP TURBO preset only");
        }
        // The engine side: a file name beside the given model; absent keeps the given model with a note.
        const auto dir = std::filesystem::temp_directory_path() / "strix-cli-tests-profile-model";
        std::filesystem::create_directories(dir);
        const auto given = (dir / "base.gguf").string();
        std::filesystem::remove(dir / "q4turbo.gguf");
        const auto absent = profile::turbo::resolve_profile_model(given, "q4turbo.gguf");
        require(!absent.applied && absent.path == given && absent.note.find("absent") != std::string::npos,
                "an absent TURBO model file keeps the given model and says so");
        { std::ofstream(dir / "q4turbo.gguf") << "x"; }
        const auto present = profile::turbo::resolve_profile_model(given, "q4turbo.gguf");
        require(present.applied && present.path == (dir / "q4turbo.gguf").string() && present.note.empty(),
                "a present TURBO model file replaces the given model");
        const auto same = profile::turbo::resolve_profile_model((dir / "q4turbo.gguf").string(), "q4turbo.gguf");
        require(!same.applied && same.note.empty(), "the TURBO model file itself is kept as given");
        bool refused = false;
        try { (void)profile::turbo::resolve_profile_model(given, "../q4turbo.gguf"); } catch (const std::invalid_argument&) { refused = true; }
        require(refused, "the TURBO model file is a bare file name");
        std::filesystem::remove_all(dir);
    }

    {
        // The Qwen3.8 Flash-Next HIP preset serves the native TURBO column (the route-prune receipt applies through the
        // preset front alone); other backends keep FAST.
        const auto flash = strix::model_description::load((data / "models/qwen3.8-flash-next.toml").string());
        const auto hip = profile::resolve_model_preset(flash, Name::turbo, "hip");
        const auto cuda = profile::resolve_model_preset(flash, Name::turbo, "cuda");
        std::vector<std::string> args;
        hip.append_options(args);
        require(hip.levers == Name::turbo && args.size() >= 2U && args[0] == "--profile" && args[1] == "turbo",
                "the Flash-Next HIP turbo preset emits --profile turbo");
        require(cuda.levers == Name::fast, "the Flash-Next turbo preset keeps FAST on other backends");
    }
    const auto e4b = strix::model_description::load((data / "models/nemotron-3.5-bolt-e4b.toml").string());
    const auto e4b_turbo = profile::resolve_model_preset(e4b, Name::turbo, "hip");
    require(e4b_turbo.levers == Name::turbo, "E4B TURBO reaches the native TURBO resolver");

    const auto dense = strix::model_description::load((data / "models/qwen3.8-27b.toml").string());
    for (const std::string backend : {"hip", "cuda"}) {
        probes.host = backend == "hip" ? Platform::linux_host : Platform::windows_host;
        const auto server = resolve(parse({"serve", "qwen3.8-27b", "--backend", backend, "--asset", "model.gguf"}),
                                    entries, matrix, probes, "bin", exists, &dense);
        require(server.executable.stem() == "strix-" + backend + "-qwen35-serve" &&
                server.args == std::vector<std::string>{"--model", "model.gguf"}, "dense server native defaults");
    }
    probes.host = Platform::windows_host;
    auto req = parse({"run", "--model", "qwen3.8-27b", "--backend", "cuda", "--profile=turbo",
                      "--asset", "model.gguf", "--print-effective-config", "--", "--n-gen", "32"});
    auto command = resolve(req, entries, matrix, probes, "bin", exists, &dense);
    require(command.executable.stem() == "strix-cuda-qwen35-decode", "launches the qualified backend route");
    require(command.args == std::vector<std::string>{"--model", "model.gguf", "--n-gen", "32", "--profile",
        "fast", "--preset-kv", "fp8", "--print-effective-config"}, "TURBO preset KV provenance");
    {
        // --device-count / --placement are resolver inputs: the engine arguments do not change, and the effective config
        // is the shared resolver's for the same query (strix-serve builds the same query from the same options).
        auto placed = parse({"run", "--model", "qwen3.8-27b", "--backend", "cuda", "--asset", "model.gguf",
                             "--device-count", "2", "--placement", "single", "--print-effective-config", "--", "--n-gen", "32"});
        require(placed.device_count == 2 && placed.placement == "single", "run parses --device-count and --placement");
        const auto placed_command = resolve(placed, entries, matrix, probes, "bin", exists, &dense);
        require(placed_command.args == std::vector<std::string>{"--model", "model.gguf", "--n-gen", "32", "--profile",
            "fast", "--preset-kv", "native", "--print-effective-config"}, "placement options never reach the engine");
        strix::profile::multi_device::Query query;
        query.devices = 2;
        query.placement = strix::profile::multi_device::Form::single;
        require(placed_command.preset->config.dump() ==
                profile::resolve_model_preset(dense, {}, "cuda", query).config.dump(),
                "CLI effective config is the shared resolver's");
        require(placed_command.preset->config.find("multi_device")->find("rule")->as_string() == "explicit",
                "explicit placement is reported");
        // Build a copy of qwen3.8-27b.toml with no [multi_device] section for negative placement assertions
        // (the shipped models/qwen3.8-27b.toml now declares DP2 replica placement).
        std::string raw_dense;
        {
            std::ifstream in(data / "models/qwen3.8-27b.toml");
            std::stringstream buf;
            buf << in.rdbuf();
            raw_dense = buf.str();
        }
        const auto md_pos = raw_dense.find("\n[multi_device]");
        const auto legacy_pos = raw_dense.find("\n[multi_device.legacy_env]", md_pos == std::string::npos ? 0 : md_pos + 1);
        const std::string no_md_dense = (md_pos != std::string::npos && legacy_pos != std::string::npos)
            ? raw_dense.substr(0, md_pos) + raw_dense.substr(legacy_pos)
            : raw_dense;
        const auto dense_no_md = strix::model_description::parse(no_md_dense);
        placed.placement = "replica";
        refuses([&] { (void)resolve(placed, entries, matrix, probes, "bin", exists, &dense_no_md); }, "replica is not declared");
        refuses([] { (void)parse({"run", "qwen3.8-27b", "--placement", "mirror"}); }, "--placement requires");
        refuses([] { (void)parse({"run", "qwen3.8-27b", "--device-count", "0"}); }, "--device-count");
        // --concurrency is the resolver's ready-request count (G21): parsed and bounded like --device-count.
        auto concurrent = parse({"run", "--model", "qwen3.8-27b", "--backend", "cuda", "--asset", "model.gguf",
                                 "--device-count", "2", "--concurrency", "4", "--", "--n-gen", "32"});
        require(concurrent.concurrency == 4 && concurrent.device_count == 2, "run parses --concurrency");
        refuses([] { (void)parse({"run", "qwen3.8-27b", "--concurrency", "0"}); }, "--concurrency");
        // Inspection vs execution: with a model whose two-device default is replica, --dry-run reports the command,
        // while a real launch is refused before anything executes (one engine process cannot run replicas).
        const std::string replicated_text = no_md_dense +
            "\n[multi_device]\nversion = 1\ndefault = \"replica\"\n[multi_device.forms.replica]\nranks = 2\n";
        const auto replicated = strix::model_description::parse(replicated_text);
        auto replica_run = parse({"run", "--model", "qwen3.8-27b", "--backend", "cuda", "--asset", "model.gguf",
                                  "--device-count", "2", "--dry-run"});
        std::ostringstream shown;
        require(strix::cli::launch(replica_run, entries, &replicated, "bin", data, probes, exists, shown) == 0 &&
                shown.str().find("strix-cuda-qwen35-decode") != std::string::npos, "--dry-run reports a replica launch");
        replica_run.dry_run = false;
        refuses([&] { std::ostringstream sink;
                      (void)strix::cli::launch(replica_run, entries, &replicated, "bin", data, probes, exists, sink); },
                "runs behind strix-router");

        // Review r5: the description reaches placement validation through dispatch even when the engine arguments carry
        // a native --profile (no preset injection), and a dry-run states the placement and its executor.
        const auto through_dispatch = [&](const fs::path& root, std::vector<std::string> args) {
            std::ostringstream sink;
            const auto status = strix::cli::dispatch(parse(args), "bin", root, probes, exists, sink);
            return std::pair{status, sink.str()};
        };
        const std::vector<std::string> native{"run", "qwen3.8-27b", "--backend", "cuda", "--asset", "model.gguf"};
        const auto with = [&](std::vector<std::string> extra, std::vector<std::string> tail) {
            auto args = native;
            args.insert(args.end(), extra.begin(), extra.end());
            args.emplace_back("--");
            args.insert(args.end(), tail.begin(), tail.end());
            return args;
        };
        const auto count = [](const std::string& haystack, std::string_view needle) {
            std::size_t n = 0;
            for (auto at = haystack.find(needle); at != std::string::npos; at = haystack.find(needle, at + 1)) ++n;
            return n;
        };
        const auto no_md_root = fs::temp_directory_path() / "strix-cli-tests-no-replica-data";
        fs::remove_all(no_md_root);
        fs::create_directories(no_md_root / "models");
        fs::create_directories(no_md_root / "support");
        fs::copy_file(data / "support/matrix.toml", no_md_root / "support/matrix.toml");
        for (const auto& item : fs::directory_iterator(data / "models"))
            if (item.path().filename() != "qwen3.8-27b.toml") fs::copy_file(item.path(), no_md_root / "models" / item.path().filename());
        std::ofstream(no_md_root / "models/qwen3.8-27b.toml") << no_md_dense;
        refuses([&] { (void)through_dispatch(no_md_root, with({"--device-count", "2", "--placement", "replica"},
                                                              {"--profile", "fast", "--n-gen", "32"})); },
                "replica is not declared");
        refuses([&] { (void)through_dispatch(no_md_root, with({"--device-count", "2", "--placement", "replica", "--dry-run"},
                                                              {"--profile=fast"})); }, "replica is not declared");
        fs::remove_all(no_md_root);
        const auto passthrough = through_dispatch(data, with({"--dry-run"}, {"--profile", "fast", "--n-gen", "32"}));
        require(passthrough.first == 0 && count(passthrough.second, "--profile") == 1 &&
                passthrough.second.find("# placement: single") != std::string::npos &&
                passthrough.second.find("executor=engine") != std::string::npos,
                "a native --profile keeps its passthrough and the dry-run states the placement");
        const auto root = fs::temp_directory_path() / "strix-cli-tests-replica-data";
        fs::remove_all(root);
        fs::create_directories(root / "models");
        fs::create_directories(root / "support");
        fs::copy_file(data / "support/matrix.toml", root / "support/matrix.toml");
        for (const auto& item : fs::directory_iterator(data / "models"))
            if (item.path().filename() != "qwen3.8-27b.toml") fs::copy_file(item.path(), root / "models" / item.path().filename());
        std::ofstream(root / "models/qwen3.8-27b.toml") << replicated_text;
        refuses([&] { (void)through_dispatch(root, with({"--device-count", "2"}, {"--profile", "fast", "--n-gen", "32"})); },
                "runs behind strix-router");
        const auto shown_replica = through_dispatch(root, with({"--device-count", "2", "--dry-run"},
                                                               {"--profile", "fast", "--n-gen", "32"}));
        require(shown_replica.first == 0 && shown_replica.second.find("# placement: replica") == 0 &&
                shown_replica.second.find("executor=router") != std::string::npos &&
                shown_replica.second.find("worker command") != std::string::npos &&
                shown_replica.second.find("strix-cuda-qwen35-decode") != std::string::npos,
                "a replica dry-run names the placement, its executor and labels the worker command");
        fs::remove_all(root);
    }
    const auto native_qwen = [&](std::vector<std::string> args) {
        return resolve(parse(args), entries, matrix, probes, "bin", exists, &dense);
    };
    const auto implicit_native = native_qwen({"run", "qwen3.8-27b", "--backend", "cuda", "--asset", "model.gguf",
                                              "--native-profile", "--print-effective-config"});
    require(!implicit_native.preset && implicit_native.args == std::vector<std::string>{"--model", "model.gguf",
                "--print-effective-config"}, "native policy preserves the engine's omitted tier and KV choices");
    const auto explicit_native = native_qwen({"run", "qwen3.8-27b", "--backend", "cuda", "--asset", "model.gguf",
                                              "--native-profile", "--profile", "turbo"});
    require(!explicit_native.preset && explicit_native.args == std::vector<std::string>{"--model", "model.gguf",
                "--profile", "turbo"}, "native policy forwards an explicit tier without the TOML override");
    refuses([&] { (void)native_qwen({"run", "qwen3.8-27b", "--backend", "cuda", "--asset", "model.gguf",
                "--native-profile", "--profile", "turbo", "--", "--profile=exact"}); }, "specify --profile once");

    req.profile = Name::fast;
    req.args = {"--kv=fp8"};
    const auto fast_kv = resolve(req, entries, matrix, probes, "bin", exists, &dense);
    require(std::ranges::count(fast_kv.args, "--kv=fp8") == 1, "FAST forwards KV for native admission");
    const auto native_kv = native_qwen({"run", "qwen3.8-27b", "--backend", "cuda", "--asset", "model.gguf",
                                        "--profile", "turbo", "--kv", "native"});
    require(std::ranges::count(native_kv.args, "--kv") == 1 &&
            std::ranges::find(native_kv.args, "native") != native_kv.args.end(), "explicit KV overrides the TURBO preset");
    req.profile = Name::standard;
    req.print_effective_config = false;
    const auto exact_preset = resolve(req, entries, matrix, probes, "bin", exists, &dense);
    require(exact_preset.args == std::vector<std::string>{"--model", "model.gguf", "--kv=fp8", "--profile", "exact"},
            "launcher forwards EXACT and the KV selector for refusal with the engine's effective receipt");
    req.args = {"--decode-attn8", "off"};
    const auto exact_off = resolve(req, entries, matrix, probes, "bin", exists, &dense);
    require(exact_off.args == std::vector<std::string>{"--model", "model.gguf", "--decode-attn8", "off", "--profile", "exact"},
            "launcher forwards an explicit native attention selection under EXACT");
    req.args = {"--profile", "exact"};
    refuses([&] { (void)resolve(req, entries, matrix, probes, "bin", exists, &dense); }, "before engine arguments");
    refuses([] { (void)parse({"run", "qwen3.8-27b", "--profile", "best"}); }, "requires exact, fast, quality or turbo");
    // The dense HIP quality preset uses exact arithmetic and the declared depth.
    require(parse({"run", "qwen3.8-27b", "--profile", "quality"}).profile == profile::Name::quality, "quality tier parses");
    require(profile::resolve_model_preset(dense, Name::quality, "hip").levers == Name::standard, "quality base");
    probes.host = Platform::linux_host;
    for (const std::string verb : {"run", "serve"}) {
        const auto quality = parse({verb, "qwen3.8-27b", "--backend", "hip", "--asset", "model.gguf",
                                    "--profile", "quality", "--dry-run"});
        std::ostringstream line;
        Command expected;
        expected.executable = "--loop";
        expected.args = {"4", "--loop-spec"};
        require(strix::cli::launch(quality, entries, &dense, "bin", data, probes, exists, line) == 0 &&
                line.str().find(command_line(expected)) != std::string::npos &&
                line.str().find("qwen3.8-27b.toml") != std::string::npos, "quality forwards the declared depth");
    }
    probes.host = Platform::windows_host;
    refuses([&] {
        const auto unsupported = parse({"serve", "qwen3.8-27b", "--backend", "cuda", "--asset", "model.gguf",
                                        "--loop", "2", "--dry-run"});
        std::ostringstream line;
        (void)strix::cli::launch(unsupported, entries, &dense, "bin", data, probes, exists, line);
    }, "cannot change depth");
    refuses([] { (void)parse({"run", "qwen3.8-27b", "--loop", "fast"}); }, "--loop=fast: expected off|auto|1..64");

    const auto invalid = strix::model_description::parse(
        "[presets]\ndefault = 'fast'\n[presets.fast]\nkv = 'fp8'\n");
    refuses([&] { (void)profile::resolve_model_preset(invalid, {}, "cuda"); }, "higher tier");

    // Optional root default_context in models/*.toml: omitted keeps incumbent config unchanged,
    // valid positive integer populates ModelPreset::default_context & config["default_context"],
    // zero/negative/non-integer values are rejected.
    {
        const auto omitted = profile::resolve_model_preset(
            strix::model_description::parse("[presets]\ndefault = 'fast'\n[presets.fast]\nlevers = 'fast'\n"),
            {}, "hip");
        require(!omitted.default_context.has_value() && omitted.config.find("default_context") == nullptr,
                "omitted default_context keeps incumbent ModelPreset unchanged");
        const auto with_dc = profile::resolve_model_preset(
            strix::model_description::parse(
                "default_context = 32768\n[presets]\ndefault = 'fast'\n[presets.fast]\nlevers = 'fast'\n"),
            {}, "hip");
        require(with_dc.default_context == 32768ULL && with_dc.config.find("default_context") != nullptr &&
                with_dc.config.find("default_context")->as_int() == 32768,
                "valid default_context populates ModelPreset and config");
        for (const auto* bad : {"default_context = 0\n", "default_context = -1\n",
                                "default_context = '32768'\n", "default_context = 32768.5\n",
                                "default_context = true\n"}) {
            const auto desc = strix::model_description::parse(
                std::string(bad) + "[presets]\ndefault = 'fast'\n[presets.fast]\nlevers = 'fast'\n");
            refuses([&] { (void)profile::resolve_model_preset(desc, {}, "hip"); },
                    "default_context must be a positive integer");
        }
    }

    const auto base = fs::current_path() / "model-preset-test";
    fs::create_directories(base / "launch");
    {
        std::ofstream config(base / "launch/qwen3.8-27b.toml");
        config << "[run]\nasset = 'model path.gguf'\nbackend = 'cuda'\nargs = ['--n-gen', '32']\n";
    }
    const auto local = profile::load_model_launch(base, "qwen3.8-27b", "run");
    require(local.asset == "model path.gguf" && local.backend == "cuda" &&
            local.args == std::vector<std::string>{"--n-gen", "32"}, "local asset and arguments");
    require(profile::load_model_launch(base, "qwen3.8-27b", "serve").asset.empty(),
            "CLI settings are separate from serve");
    {
        struct EnvGuard {
            std::string name;
            std::optional<std::string> previous;
            EnvGuard(std::string key, const std::string& value) : name(std::move(key)) {
                if (const char* old = std::getenv(name.c_str())) previous = old;
#ifdef _WIN32
                _putenv_s(name.c_str(), value.c_str());
#else
                setenv(name.c_str(), value.c_str(), 1);
#endif
            }
            ~EnvGuard() {
#ifdef _WIN32
                _putenv_s(name.c_str(), previous ? previous->c_str() : "");
#else
                if (previous) setenv(name.c_str(), previous->c_str(), 1);
                else unsetenv(name.c_str());
#endif
            }
        };
        const auto cfg_root = fs::current_path() / "launch-defaults-test";
        const auto write_launch = [](const fs::path& dir, std::string_view asset) {
            fs::create_directories(dir / "launch");
            std::ofstream cfg(dir / "launch/qwen3.8-27b.toml");
            cfg << "[serve]\nasset = '" << asset << "'\n";
        };
#ifdef _WIN32
        const auto user_root = cfg_root / "appdata";
        const auto sys_root = cfg_root / "programdata";
        const auto user_cfg = user_root / "strix";
        const auto sys_cfg = sys_root / "Strix";
        write_launch(sys_cfg, "system.gguf");
        {
            EnvGuard g_appdata("APPDATA", user_root.string());
            EnvGuard g_prog("ProgramData", sys_root.string());
            // System devices.toml exists, user devices.toml does not: APPDATA launch config must still win over ProgramData.
            std::ofstream dev(sys_cfg / "devices.toml");
            dev << "schema = \"strix-devices-v1\"\n";
            require(profile::load_model_launch_defaults("qwen3.8-27b", "serve").asset == "system.gguf",
                    "system launch fallback used when user launch absent");
            write_launch(user_cfg, "user.gguf");
            require(profile::load_model_launch_defaults("qwen3.8-27b", "serve").asset == "user.gguf",
                    "user APPDATA launch config takes precedence over system ProgramData");
        }
#else
        const auto xdg_root = cfg_root / "xdg";
        const auto home_root = cfg_root / "home";
        write_launch(home_root / ".config/strix", "home.gguf");
        {
            EnvGuard g_home("HOME", home_root.string());
            EnvGuard g_xdg("XDG_CONFIG_HOME", "");
            require(profile::load_model_launch_defaults("qwen3.8-27b", "serve").asset == "home.gguf",
                    "HOME/.config/strix launch fallback used when XDG_CONFIG_HOME unset");
            write_launch(xdg_root / "strix", "xdg.gguf");
            EnvGuard g_xdg_set("XDG_CONFIG_HOME", xdg_root.string());
            require(profile::load_model_launch_defaults("qwen3.8-27b", "serve").asset == "xdg.gguf",
                    "XDG_CONFIG_HOME/strix launch config takes precedence over HOME");
        }
#endif
        fs::remove_all(cfg_root);
    }
    fs::remove(base / "launch/qwen3.8-27b.toml");
    fs::remove(base / "launch");
    fs::remove(base);

    profile::Lever candidate{.name = "candidate", .env = {}, .option = {}, .value = {"", "1", "", ""}, .builtin = "0",
        .kind = profile::Kind::bit_changing, .ready = {true, false, true, false},
        .runnable = {true, true, true, false}, .target = {}, .off = "0", .source = {},
        .provisional = {false, true, false, false}, .identity = {{{"0", "v1"}, {"1", "v1"}}}};
    profile::Inputs inputs;
    inputs.profile = Name::fast;
    const profile::LadderRow timing{candidate.name, candidate.value[1], Name::fast, profile::Phase::prefill,
                                    "fixture", 8, 8, 1, 1, 1.02, 0.001, "fixture timing", false, {}, {},
                                    "ladder-arm/v4;fixture-exec;candidate=0{v1};candidate=candidate=1{v1};tier=fast"};  // measured over the builtin (LadderArms::over)
    const profile::Engine engine{"preset-test", "", std::span(&candidate, 1), false, {}, {}, {}, std::span(&timing, 1)};
    inputs.regime = {profile::Phase::prefill, 8, 1, "fixture", "fixture-exec"};
    require(profile::resolve(engine, inputs).find("candidate")->status == profile::Status::provisional,
            "legacy native profiles retain experimental admission");
    const bool preset_before_scope = profile::model_preset();
    {
        profile::PresetScope scope;
        require(profile::model_preset(), "preset scope enables shared preset environment");
        require(profile::resolve(engine, inputs).find("candidate")->status == profile::Status::pending,
                "model preset waits for the FAST gate");
        {
            profile::PresetScope native(false);
            require(!profile::model_preset() &&
                    profile::resolve(engine, inputs).find("candidate")->status == profile::Status::provisional,
                    "native policy inherits the native resolver even inside a preset environment");
        }
        require(profile::model_preset(), "native scope restores its preset parent");
        candidate.ready[1] = true;
        candidate.provisional[1] = false;
        require(profile::resolve(engine, inputs).find("candidate")->status == profile::Status::set,
                "model preset admits the qualified FAST row");
    }
    require(profile::model_preset() == preset_before_scope,
            "preset scope restores the original process environment");
}
void deployment(const fs::path& fixture, const Probes& probes, const ExecutableExists& exists) {
    const auto asset = fs::current_path() / "cli-fixture" / "minimax-m3.1-flash";
    const auto file = asset / "model.safetensors";
    fs::create_directories(asset);
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(path, ec);
            fs::remove(path.parent_path(), ec);
            fs::remove(path.parent_path().parent_path(), ec);
        }
    } cleanup{file};
    const std::string header = R"({"embed_tokens.weight":{"dtype":"BF16","shape":[1,6144],"data_offsets":[0,12288]},"lm_head.trellis":{"dtype":"I16","shape":[1,1,16],"data_offsets":[12288,12320]}})";
    {
        std::ofstream stream(file, std::ios::binary);
        const auto size = static_cast<std::uint64_t>(header.size());
        for (unsigned i = 0; i < 8; ++i) stream.put(static_cast<char>((size >> (8U * i)) & 255U));
        stream << header;
        stream.seekp(static_cast<std::streamoff>(8U + size + 12319U));
        stream.put('\0');
        require(static_cast<bool>(stream), "write plan fixture");
    }
    const auto plan = parse({"plan", asset.string(), "--context", "2048", "--devices",
                             (fixture / "devices.toml").string(), "--json"});
    std::ostringstream out;
    require(dispatch(plan, "test bin", STRIX_CLI_BUILD_DATA, probes, exists, out) == 0, "MiniMax asset plan");
    const auto result = parse_json(out.str());
    require(result.find("status")->as_string() == "planned" && !result.find("measurement")->as_bool() &&
            result.find("route")->find("chosen")->as_string().starts_with("pair:") &&
            result.find("deployment")->find("ranks")->size() == 2 &&
            result.find("route")->find("route_id")->as_string() ==
                result.find("deployment")->find("route")->find("route_id")->as_string(),
            "CLI plan and native pair admission report the same selected route");

    const auto* binding = deployment_binding("minimax");
    const auto footprint = binding->footprints(asset);
    const auto provider = binding->route(*footprint);
    strix::deploy::Spec spec;
    spec.link = "usb4auto";
    spec.context = 2048;
    std::vector<strix::deploy::DeviceFacts> observations;
    for (const auto& rank : result.find("deployment")->find("ranks")->as_array()) {
        strix::deploy::DeviceFacts fact;
        fact.mem_total_bytes = static_cast<std::uint64_t>(rank.find("total_bytes")->as_int());
        fact.mem_free_bytes = static_cast<std::uint64_t>(rank.find("free_bytes")->as_int());
        fact.source = "fixture observation";
        observations.push_back(fact);
    }
    const auto native = strix::deploy::resolve_native_route(spec, observations, *provider);
    require(!native.refused && parse_json(native.route_json).find("route_id")->as_string() ==
        result.find("route")->find("route_id")->as_string(), "CLI route equals provider resolution with the same budgets");

    const auto dual_file = file.parent_path().parent_path() / "two-ports.toml";
    {
        std::ofstream ports(dual_file);
        ports << R"(schema = "strix-devices-v1"
[devices.a]
profile = "strix-halo-128"
[devices.b]
profile = "gorgon-halo-192"
memory_gib = 160
[links.first]
between = ["a", "b"]
class = "usb4"
gbps_measured = 16
rtt_us_measured = 20
[links.second]
between = ["b", "a"]
class = "usb4"
gbps_measured = 24
rtt_us_measured = 60
)";
    }
    const auto dual = parse({"plan", asset.string(), "--context", "2048", "--devices", dual_file.string(), "--json"});
    std::ostringstream dual_out;
    const auto status = dispatch(dual, "test bin", STRIX_CLI_BUILD_DATA, probes, exists, dual_out);
    fs::remove(dual_file);
    require(status == 0, "CLI plan for heterogeneous pair");
    const auto heterogeneous = parse_json(dual_out.str());
    const auto& nodes = heterogeneous.find("deployment")->find("devices")->as_array();
    const auto& transfers = heterogeneous.find("route")->find("options")->as_array().at(0).find("transfers")->as_array();
    require(nodes.size() == 2 && nodes[0].find("mem_total_bytes")->as_int() == 125829120000LL &&
            nodes[1].find("mem_total_bytes")->as_int() == (160LL << 30) &&
            nodes[0].find("unified")->as_bool() && nodes[1].find("unified")->as_bool() &&
            transfers.size() == 2 && transfers[0].find("edges")->size() == 2 && transfers[1].find("edges")->size() == 2,
            "CLI carries both planning budgets and both ports into each direction of the route");
}

// Collect launcher examples from inline code spans and fenced blocks in each quick-start guide.
void readme_quick_starts(const fs::path& readme, std::vector<std::vector<std::string>>& commands) {
    std::ifstream in(readme);
    if (!in) throw std::runtime_error("cannot read quick-start guide: " + readme.string());
    std::vector<std::string> units;
    std::string line, fenced;
    bool fence = false;
    while (std::getline(in, line)) {
        if (line.starts_with("```")) { fence = !fence; if (!fence && !fenced.empty()) { units.push_back(fenced); fenced.clear(); } continue; }
        if (fence) {
            const bool more = line.ends_with("\\");
            if (more) line.pop_back();
            fenced += line + " ";
            if (!more) { units.push_back(fenced); fenced.clear(); }
            continue;
        }
        std::size_t open = line.find('`');
        while (open != std::string::npos) {
            const auto close = line.find('`', open + 1);
            if (close == std::string::npos) break;
            units.push_back(line.substr(open + 1, close - open - 1));
            open = line.find('`', close + 1);
        }
    }
    for (const auto& unit : units) {
        std::istringstream words(unit);
        std::vector<std::string> tokens;
        for (std::string word; words >> word;) tokens.push_back(word);
        if (tokens.size() < 3) continue;
        const auto executable = fs::path(tokens[0]).filename();
        if (executable == "strix" && (tokens[1] == "run" || tokens[1] == "serve")) tokens.erase(tokens.begin());
        else if (executable == "strix-serve") tokens[0] = "serve";
        else continue;
        // The launcher accepts --asset PATH or a positional asset immediately after --.
        // Standalone server examples with only engine flags after -- use a different parser.
        const auto split = std::find(tokens.begin(), tokens.end(), "--");
        if (std::find(tokens.begin(), split, "NAME") != split) continue;
        const bool named_asset = std::find(tokens.begin(), split, "--asset") != split;
        const bool positional_asset = split != tokens.end() && split + 1 != tokens.end() && !split[1].starts_with('-');
        if (!named_asset && !positional_asset) continue;
        for (auto& token : tokens) if (token == "R") token = "0";
        commands.push_back(std::move(tokens));
    }
}

void readme_commands_resolve(const fs::path& readme, const fs::path& data) {
    std::vector<std::vector<std::string>> commands;
    readme_quick_starts(readme, commands);
    require(!commands.empty(), "the root README contains a launcher quick start");
    const auto docs = readme.parent_path() / "docs";
    readme_quick_starts(docs / "getting-started/README.md", commands);
    readme_quick_starts(docs / "getting-started/strix-cli.md", commands);
    readme_quick_starts(docs / "serving.md", commands);
    readme_quick_starts(docs / "models/qwen4-35b-a3b.md", commands);
    for (const auto& model : fs::directory_iterator(docs / "models")) {
        const auto guide = model.path() / "README.md";
        if (model.is_directory() && fs::is_regular_file(guide)) readme_quick_starts(guide, commands);
    }
    require(commands.size() >= 10, "README quick starts were found");
    std::string failures;
    std::size_t resolved = 0;
    for (auto command : commands) {
        // Preserve the documented arguments and ensure the launcher never starts an engine.
        const auto split = std::find(command.begin(), command.end(), "--");
        if (std::find(command.begin(), split, "--dry-run") == split) command.insert(split, "--dry-run");
        std::string joined;
        for (const auto& word : command) joined += word + " ";
        Probes probes;
        const bool cuda = std::find(command.begin(), command.end(), "cuda") != command.end();
        probes.host = cuda ? Platform::windows_host : Platform::linux_host;
        probes.cuda_loaded = true;
        probes.nodes_open = true;
        std::ostringstream out;
        try {
            const auto status = dispatch(parse(command), "test bin", data, probes, [](const auto&) { return true; }, out);
            if (status != 0 || out.str().empty()) failures += "status " + std::to_string(status) + ": " + joined + "\n";
            else ++resolved;
        } catch (const std::exception& error) {
            failures += std::string(error.what()) + ": " + joined + "\n";
        }
    }
    require(failures.empty(), failures.c_str());
    require(resolved == commands.size(), "every README command resolved");
}

// The strix run command of the Qwen flash-next entry resolves, in every tier, to engine arguments that carry only
// route-neutral options after the asset and the prompt, so the engine's shared default (MTP drafter) is not owned away.
void qwen_launcher_keeps_speculation_default(const fs::path& data) {
    namespace profile = strix::profile;
    const auto flash = strix::model_description::load((data / "models/qwen3.8-flash-next.toml").string());
    const auto registry = strix::model_registry::load((data / "models/registry.toml").string());
    const auto matrix = strix::support::load(data / "support/matrix.toml");
    Probes route_probes;
    route_probes.nodes_open = true;
    const auto check_route = [&](std::vector<std::string> args, std::optional<profile::Name> tier) {
        const auto command = resolve(parse(args), registry, matrix, route_probes, "test bin",
                                     [](const auto&) { return true; }, &flash);
        const auto word = profile::native_profile_option(command.args);
        require(command.native_resolution && !command.preset &&
                    (tier ? word == profile::tier_word(*tier) : !word),
                "HIP launcher forwards EXACT and preserves the native omitted tier");
    };
    check_route({"run", "qwen3.8-flash-next", "--asset", "MODEL.gguf", "--backend", "hip"}, {});
    check_route({"run", "qwen3.8-flash-next", "--asset", "MODEL.gguf", "--backend", "hip", "--profile", "exact"},
                profile::Name::standard);
    require(profile::model_default_tier(flash) == profile::Name::turbo &&
            !profile::uses_native_resolution(flash, "cuda", {}) &&
            !profile::uses_native_resolution(flash, "hip", profile::Name::fast),
            "the migration is scoped to the verified HIP entry points");
    for (const std::string tier : {"exact", "fast", "turbo"}) {
        Probes probes;
        probes.nodes_open = true;
        std::ostringstream out;
        const std::vector<std::string> command{"run", "qwen3.8-flash-next", "--profile", tier, "--asset", "MODEL.gguf",
                                               "--dry-run", "--", "--prompt-ids", "prompt.ids", "--generate", "128"};
        require(dispatch(parse(command), "test bin", data, probes, [](const auto&) { return true; }, out) == 0, "qwen dry run");
        std::istringstream words(out.str());
        std::vector<std::string> args;
        for (std::string word; words >> word;) {
            // The dry run quotes words for the host shell (single quotes on POSIX, double quotes on Windows).
            if (word.size() >= 2 && (word.front() == '\'' || word.front() == '"') && word.back() == word.front())
                word = word.substr(1, word.size() - 2);
            if (!word.empty() && word.front() != '#') args.push_back(word);
        }
        const auto model_at = std::find_if(args.begin(), args.end(), [](const std::string& word) {
            return word == "MODEL.gguf" || word.ends_with("/MODEL.gguf") || word.ends_with("\\MODEL.gguf");
        });
        if (model_at == args.end()) std::cerr << "dry run printed:\n" << out.str() << '\n';
        require(model_at != args.end(), "dry run carries the asset");
        bool profile_seen = false;
        for (auto it = model_at + 1; it != args.end(); ++it) {
            const std::string_view arg = *it;
            if (strix::session::speculation_neutral_value_option(arg)) {
                profile_seen |= arg == "--profile";
                ++it;
                continue;
            }
            require(arg == "--generate" ? (++it != args.end()) : false, "launcher engine arguments stay route-neutral");
        }
        require(profile_seen, "the tier reaches the engine as --profile");
        require(std::find(args.begin(), args.end(), "--no-mtp") == args.end() &&
                std::find(args.begin(), args.end(), "--mtp") == args.end(), "the launcher neither disables nor spells MTP");
    }
}
// Engine arguments of a dry run: the words after the asset, unquoted. The first words are the executable path.
std::vector<std::string> dry_run_after_asset(const fs::path& data, const std::vector<std::string>& command, std::string_view asset) {
    Probes probes;
    probes.nodes_open = true;
    std::ostringstream out;
    require(dispatch(parse(command), "test bin", data, probes, [](const auto&) { return true; }, out) == 0, "dry run");
    std::istringstream words(out.str());
    std::vector<std::string> args;
    for (std::string word; words >> word;) {
        if (word.size() >= 2 && (word.front() == '\'' || word.front() == '"') && word.back() == word.front())
            word = word.substr(1, word.size() - 2);
        if (!word.empty() && word.front() != '#') args.push_back(word);
    }
    const auto at = std::find_if(args.begin(), args.end(), [asset](const std::string& word) {
        return word == asset || word.ends_with("/" + std::string(asset)) || word.ends_with("\\" + std::string(asset));
    });
    require(at != args.end(), "dry run carries the asset");
    return {at + 1, args.end()};
}

// Qwen4-35B-A3B on CUDA: the registry row selects the shared Qwen serve app built for its shape (suffixed binary);
// Flash Next keeps the unsuffixed build. One resolver serves strix run/serve and strix-serve's CUDA handoff.
void qwen4_cuda_route(const fs::path& data) {
    const auto registry = strix::model_registry::load((data / "models/registry.toml").string());
    const auto matrix = strix::support::load(data / "support/matrix.toml");
    Probes probes;
    probes.host = Platform::windows_host;
    const auto stem = [&](std::string model) {
        return resolve(parse({"serve", model, "--backend", "cuda", "--asset", "MODEL.gguf"}), registry, matrix, probes,
                       "test bin", [](const auto&) { return true; }).executable.stem().string();
    };
    require(stem("qwen4-35b-a3b") == "strix-cuda-qwen-serve-qwen4-35b", "qwen4 CUDA serve uses its shape build");
    require(stem("qwen3.8-flash-next") == "strix-cuda-qwen-serve", "Flash Next CUDA serve keeps the default build");
}

void qwen4_hip_route_parity(const fs::path& data) {
    const auto description = strix::model_description::load((data / "models/qwen4-35b-a3b.toml").string());
    const auto registry = strix::model_registry::load((data / "models/registry.toml").string());
    const auto matrix = strix::support::load(data / "support/matrix.toml");
    Probes probes;
    probes.nodes_open = true;
    const auto launch = [&](std::string verb) {
        const auto request = parse({std::move(verb), "qwen4-35b-a3b", "--backend", "hip", "--profile", "exact",
                                    "--asset", "MODEL.gguf", "--", "--context", "4096", "--kv", "bf16"});
        return resolve(request, registry, matrix, probes, "test bin", [](const auto&) { return true; }, &description);
    };
    for (const auto* verb : {"run", "serve"}) {
        const auto implicit = resolve(parse({verb, "qwen4-35b-a3b", "--backend", "hip", "--asset", "MODEL.gguf"}),
                                      registry, matrix, probes, "test bin", [](const auto&) { return true; }, &description);
        require(implicit.preset && implicit.preset->levers == strix::profile::Name::standard &&
                    strix::profile::native_profile_option(implicit.args) == "exact",
                "Qwen4 projects its EXACT default to HIP even though the unidentified target defaults to FAST");
    }
    for (const auto* verb : {"run", "serve"}) {
        const auto batched = resolve(parse({verb, "qwen4-35b-a3b", "--backend", "hip", "--asset", "MODEL.gguf",
            "--concurrency", "4", "--moe-topk", "12", "--moe-norm-scale=eq4"}),
            registry, matrix, probes, "test bin", [](const auto&) { return true; }, &description);
        require(std::ranges::count(batched.args, "--moe-topk") == 1 &&
                std::ranges::count(batched.args, "--no-mtp") == 0,
                "Qwen4 launch retains default drafting with an expanded multi-request target");
        for (const auto* tier : {"exact", "fast", "turbo", "quality"}) {
            const auto request = parse({verb, "qwen4-35b-a3b", "--backend", "hip", "--profile", tier,
                "--asset", "MODEL.gguf", "--moe-topk=12", "--", "--no-mtp", "--moe-norm-scale", "eq4"});
            auto cmd = resolve(request, registry, matrix, probes, "test bin", [](const auto&) { return true; }, &description);
            strix::profile::moe_expansion::Request forwarded;
            forwarded.extract(cmd.args);
            require(forwarded.width == 12 && forwarded.scale == strix::moe::NormScale::eq4 &&
                    std::ranges::count(cmd.args, "--no-mtp") == 1, "Qwen4 launch forwards one MoE policy and target-only");
        }
    }
    refuses([] { (void)parse({"run", "qwen4-35b-a3b", "--moe-topk", "10", "--", "--moe-topk", "16"}); },
            "duplicate --moe-topk");
    const auto run = launch("run");
    auto serve = launch("serve");
    require(run.executable == serve.executable && run.native_resolution && serve.native_resolution,
            "Qwen4 EXACT uses the same native HIP resolver in CLI and server");
    require(std::erase(serve.args, "--http-serve") == 1U && serve.args == run.args,
            "Qwen4 EXACT shares the model, profile and lever arguments with each server worker");
}

// strix serve --pair starts strix-router: every router option (one table, strix/serve/router_options.hpp) reaches it
// from before or after `--`, the launcher keeps the endpoints and admission, and router options without --pair or
// engine options with it are refused by name.
void pair_router_options(const fs::path& data) {
    const auto registry = strix::model_registry::load((data / "models/registry.toml").string());
    const auto description = strix::model_description::load((data / "models/qwen4-35b-a3b.toml").string());
    Probes probes;
    const auto dry = [&](std::vector<std::string> args) {
        std::ostringstream out;
        const int status = strix::cli::launch(parse(args), registry, &description, "bin", data, probes,
                                              [](const auto&) { return true; }, out);
        require(status == 0, "pair dry run");
        auto line = out.str();   // the printed command quotes every argument
        std::erase(line, '\'');
        std::erase(line, '"');
        return line;
    };
    const std::vector<std::string> pair{"serve", "qwen4-35b-a3b", "--pair", "--replica", "http://a:8080",
                                        "--replica", "http://b:8080", "--port", "9000", "--dry-run"};
    auto with = [&](std::vector<std::string> extra) { auto args = pair; args.insert(args.end(), extra.begin(), extra.end()); return args; };
    for (const auto* mode : {"--cluster", "--replicas", "--pair"}) {
        auto cluster = with({"--replica", "http://c:8080", "--replica", "http://d:8080"});
        cluster[2] = mode;
        const auto line = dry(cluster);
        require(line.find("http://c:8080") < line.find("http://d:8080") &&
                line.find("http://d:8080") != std::string::npos, "four ordered replicas");
        for (int i = 4; i < 64; ++i)
            cluster.insert(cluster.end(), {"--replica", "host" + std::to_string(i) + ":8080"});
        require(dry(cluster).find("host63:8080") != std::string::npos, "64 replicas");
        cluster.insert(cluster.end(), {"--replica", "overflow:8080"});
        refuses([&] { (void)dry(cluster); }, "2..64");
    }
    const auto plain = dry(pair);
    require(plain.find("strix-router") != std::string::npos && plain.find("--preset optimal") != std::string::npos,
            "a pair launch without --preset explicitly passes --preset optimal");
    // 1-node direct serve has zero proxy overhead (no strix-router).
    {
        Probes direct_probes;
        direct_probes.host = Platform::linux_host;
        direct_probes.nodes_open = true;
        std::ostringstream out;
        const int status = strix::cli::launch(
            parse({"serve", "qwen4-35b-a3b", "--asset", "m.gguf", "--dry-run"}),
            registry, &description, "bin", data, direct_probes, [](const auto&) { return true; }, out);
        require(status == 0 && out.str().find("strix-router") == std::string::npos,
                "single-node serve stays direct without strix-router");
    }
    // 2+ --replica without --pair auto-launches strix-router with --preset optimal.
    const auto auto_router = dry({"serve", "qwen4-35b-a3b", "--replica", "http://a:8080",
                                  "--replica", "http://b:8080", "--port", "9000", "--dry-run"});
    require(auto_router.find("strix-router") != std::string::npos &&
            auto_router.find("--preset optimal") != std::string::npos &&
            auto_router.find("http://a:8080") < auto_router.find("http://b:8080"),
            "2+ --replica without --pair auto-launches strix-router --preset optimal");
    // A single --replica without --pair is refused with a clear message.
    refuses([&] { (void)dry({"serve", "qwen4-35b-a3b", "--replica", "http://a:8080", "--dry-run"}); },
            "single --replica is not supported");
    // Explicit --preset incumbent is preserved without injecting --preset optimal.
    const auto incumbent = dry({"serve", "qwen4-35b-a3b", "--replica", "http://a:8080",
                                "--replica", "http://b:8080", "--preset", "incumbent", "--dry-run"});
    require(incumbent.find("--preset incumbent") != std::string::npos &&
            incumbent.find("--preset optimal") == std::string::npos,
            "explicit --preset incumbent is preserved");
    const auto before = dry(with({"--preset", "optimal", "--no-slot-cap", "--max-queued=8"}));
    require(before.find("--preset optimal --no-slot-cap --max-queued=8") != std::string::npos,
            "router options before -- reach strix-router in order");
    const auto after = dry(with({"--", "--preset", "optimal", "--poll-ms", "40"}));
    require(after.find("--preset optimal --poll-ms 40") != std::string::npos, "router options after -- reach strix-router");
    const auto replica = dry(with({"--placement", "replica"}));
    require(replica.find("--placement replica") != std::string::npos, "--placement replica reaches the router admission");
    refuses([&] { (void)dry(with({"--", "--context", "8192"})); }, "not a strix-router option");
    refuses([&] { (void)dry(with({"--", "--listen", "0.0.0.0:1"})); }, "set by the launcher itself");
    refuses([&] { (void)dry(with({"--placement", "layers"})); }, "--pair routes to running workers");
    refuses([&] { (void)dry({"serve", "qwen4-35b-a3b", "--preset", "optimal", "--asset", "m.gguf", "--dry-run"}); },
            "strix-router option");
    refuses([] { (void)parse({"run", "qwen4-35b-a3b", "--preset", "optimal"}); }, "unexpected");
}

// strix run inkling2-mini reaches the native HIP CLI in every tier with the tier word and the caller's arguments.
void inkling_launcher_routes_native_cli(const fs::path& data) {
    for (const std::string tier : {"exact", "fast", "turbo"}) {
        const std::vector<std::string> command{"run", "inkling2-mini", "--backend", "hip", "--profile", tier, "--asset",
                                               "MODEL.safetensors", "--dry-run", "--", "--prompt", "hi", "--generate", "8"};
        const auto args = dry_run_after_asset(data, command, "MODEL.safetensors");
        const auto at = std::find(args.begin(), args.end(), "--profile");
        require(tier == "exact" ? at == args.end() || (at + 1 != args.end() && *(at + 1) == tier)
                                : at != args.end() && at + 1 != args.end() && *(at + 1) == tier,
                "the tier reaches the Inkling CLI");
        require(std::find(args.begin(), args.end(), "--generate") != args.end(), "the engine arguments follow the asset");
    }
}

// strix run hy4-flash resolves the documented drafter: the launcher adds only route-neutral options to the production
// command, so the engine's own argument classification and the shared speculation rule enable the next-token drafter.
void hy4_launcher_resolves_documented_drafter(const fs::path& data) {
    using strix::hy4::SpeculationRun;
    for (const std::string tier : {"exact", "fast", "turbo"}) {
        const std::vector<std::string> command{"run", "hy4-flash", "--profile", tier, "--asset", "PART1.gguf", "--dry-run",
                                               "--", "PART2.gguf", "--ids-file", "prompt.ids", "--gen", "256"};
        const auto args = dry_run_after_asset(data, command, "PART1.gguf");
        require(std::find(args.begin(), args.end(), "--profile") != args.end(), "the tier reaches the rank");
        for (std::size_t i = 0; i < args.size(); ++i)
            require(args[i] != "--top" && args[i] != "--teacher" && args[i] != "--dump-logits" && args[i] != "--timing" &&
                    args[i] != "--gate-ref" && args[i] != "--mtp" && args[i] != "--no-mtp", "the launcher adds no route option");
        auto run = strix::hy4::speculation_run_from_arguments(args, nullptr);  // the caller's environment is not the launcher's
        run.block_in_pack = true;   // the Hy4 pack ships its next-token block (GGUF nextn_predict_layers)
        const auto decision = strix::hy4::speculation(run);
        require(decision.enabled && decision.source == "default", "hy4 strix run resolves the MTP drafter");
    }
    // The rank's own spelling of a per-step or opted-out route still wins.
    auto classify = [](std::vector<std::string> args, strix::hy4::SpeculationRouteFiles files = {}) {
        auto run = strix::hy4::speculation_run_from_arguments(args, nullptr, files);
        run.block_in_pack = true;
        return std::string(strix::hy4::speculation(run).source);
    };
    require(classify({"--top", "0", "--profile", "fast", "--kv", "bf16"}) == "default", "--top 0 is the production form");
    require(classify({"--top", "00"}) == "default", "--top 00 is the number zero");
    require(classify({"--top", "5"}) == "explicit-route", "--top 5 keeps the per-step logits");
    require(classify({"--top", "10"}) == "explicit-route", "--top 10 keeps the per-step logits");
    require(classify({"--teacher", "t.ids"}) == "explicit-route", "--teacher keeps the per-step logits");
    require(strix::hy4::speculation_run_from_arguments({"--no-mtp"}, "0").environment != nullptr, "the caller's environment is kept");
    require(classify({"--top", "5", "--top", "0"}) == "default", "the last top option wins");
    require(classify({"--top", "0", "--top", "5"}) == "explicit-route", "the final nonzero top requests logits");
    require(classify({"--ids-file", "--no-mtp"}) == "default", "an option value is not an MTP opt-out");
    require(classify({"--ids-file", "--timing", "--no-mtp"}) == "cli-opt-out", "real flags after values are read");
    require(classify({"--dump-logits", "--no-mtp"}) == "explicit-route", "output filename is not an opt-out");
    require(classify({"--teacher", "empty.ids"}, {false, false}) == "default", "empty teacher IDs preserve the production route");
    require(classify({"--dump-logits", ""}, {false, false}) == "default", "empty dump path preserves the production route");
    require(classify({"--dump-logits", "trace", "--dump-logits", ""}, {false, false}) == "default", "final empty dump path wins");
    require(classify({"--teacher", "ids", "--teacher", "empty.ids"}, {false, false}) == "default", "final empty teacher wins");
    require(classify({"--teacher", "ids"}, {true, false}) == "explicit-route", "nonempty teacher IDs keep forced steps");
    require(classify({"--dump-logits", "trace"}, {false, true}) == "explicit-route", "nonempty dump path keeps plain steps");
    require(classify({"--teacher", "empty.ids", "--timing"}, {false, false}) == "explicit-route", "independent timing route still wins");
    require(classify({"--timing"}) == "explicit-route", "--timing keeps the plain steps");
    require(classify({"--no-mtp"}) == "cli-opt-out", "--no-mtp opts out");
    require(classify({"--mtp", "--timing"}) == "explicit", "--mtp wins over the per-step route");
    // A weight-format switch chooses which bytes the same projections read, not a route: speculation composes with it.
    namespace tb = strix::profile::turbo;
    for (const std::string_view option : {tb::kWeightsOption, tb::kBitsOption, tb::kPackOption}) {
        require(strix::session::speculation_neutral_value_option(option), "turbo weight switches are speculation neutral");
        require(strix::session::speculation_neutral_inline_option(std::string(option) + "=x"), "inline form is neutral too");
    }
    require(!strix::session::speculation_neutral_value_option("--turbo-weightsx") &&
            !strix::session::speculation_neutral_value_option("--timing"), "only the named switches are neutral");
}
} // namespace

// The serving registry root (strix-serve, the MiniMax legacy server): the preferred root when it holds the registry,
// else the shipped data directory, else the preferred root.
// --pair-mode in the strix launcher over every registered family: the launcher asks the resolver strix-serve uses
// (strix/profile/pair_mode.hpp), so the outcome of a family is the resolver's outcome and no family list lives in
// the launcher. The earlier launcher admitted Qwen and DeepSeek V4.1 only.
void pair_mode_every_family(const fs::path& data) {
    namespace md = strix::profile::multi_device;
    namespace pair = strix::pair;
    const auto entries = strix::model_registry::load((data / "models/registry.toml").string());
    const auto matrix = support::load(data / "support/matrix.toml");
    const Probes probes;
    const ExecutableExists exists = [](const auto&) { return true; };
    const fs::path bin = "test bin";
    std::set<std::string> engine_forwarded, launcher_replica, shell_forwarded, refused, planned, launched;
    for (const auto& entry : entries) {
        const auto description = strix::model_description::load((data / entry.description).string());
        // The family's launch without the option; inspection skips the operands a pair route needs.
        std::string verb;
        Command plain;
        for (const char* candidate : {"serve", "run"}) {
            try {
                plain = resolve(parse({candidate, entry.name, "--backend", "hip", "--print-effective-config", "--", "asset.bin"}),
                                entries, matrix, probes, bin, exists, &description);
                verb = candidate;
                break;
            } catch (const std::invalid_argument&) {}
        }
        if (verb.empty()) continue;   // no HIP route in this launcher for the family on this host
        launched.insert(entry.family);
        const bool through_shell = plain.executable.stem() == "strix-serve";
        for (const auto mode : {pair::StartupMode::automatic, pair::StartupMode::replica, pair::StartupMode::split,
                                pair::StartupMode::disaggregate}) {
            const std::string word(pair::mode_name(mode));
            const std::string label = entry.name + " --pair-mode " + word;
            const std::vector<std::string> args{verb, entry.name, "--backend", "hip", "--pair-mode", word,
                                                "--print-effective-config", "--", "asset.bin"};
            const auto launch_it = [&] { return resolve(parse(args), entries, matrix, probes, bin, exists, &description); };
            const auto forwarded = [&](const Command& cmd) {
                return std::count(cmd.args.begin(), cmd.args.end(), pair::mode_argument(mode));
            };
            if (strix::profile::engine_reads_pair_mode(entry.family)) {
                const auto cmd = launch_it();
                require(forwarded(cmd) == 1 && !cmd.pair_mode && cmd.args.size() == plain.args.size() + 1U,
                        (label + ": forwarded to the engine, nothing else changes").c_str());
                engine_forwarded.insert(entry.family);
                continue;
            }
            // What the shared resolver answers for this request.
            md::Query query;
            query.asset = "asset.bin";
            std::optional<strix::serve::Json> receipt;
            std::string refusal;
            try {
                receipt = strix::profile::resolve_launcher_pair_mode(mode, {entry.family, entry.name}, description,
                                                                     std::nullopt, query, "strix");
            } catch (const std::invalid_argument& e) { refusal = e.what(); }
            if (!refusal.empty()) {
                require(refusal.find("family '" + entry.family + "'") != std::string::npos, (label + ": refusal names the family").c_str());
                refuses([&] { (void)launch_it(); }, refusal);
                refused.insert(entry.family);
                continue;
            }
            const auto cmd = launch_it();
            if (through_shell) {
                // strix-serve is the worker binary: it receives the option in front of the family arguments and
                // resolves it itself, with the same resolver.
                const auto separator = std::find(cmd.args.begin(), cmd.args.end(), "--");
                const auto option = std::find(cmd.args.begin(), cmd.args.end(), pair::mode_argument(mode));
                require(forwarded(cmd) == 1 && option < separator && !cmd.pair_mode,
                        (label + ": handed to strix-serve as a shell option").c_str());
                shell_forwarded.insert(entry.family);
                continue;
            }
            require(forwarded(cmd) == 0 && std::none_of(cmd.args.begin(), cmd.args.end(), [](const std::string& arg) {
                        return pair::is_mode_option(arg); }),
                    (label + ": an engine that does not read the option never receives it").c_str());
            if (receipt) {
                require(cmd.pair_mode && cmd.pair_mode->dump() == receipt->dump(), (label + ": the resolver's receipt").c_str());
                require(cmd.pair_mode->find("effective")->as_string() == "replica" &&
                        cmd.pair_mode->find("requested")->as_string() == word &&
                        cmd.pair_mode->find("resolved_by")->as_string() == "strix" &&
                        cmd.pair_mode->find("family")->as_string() == entry.family, (label + ": receipt fields").c_str());
                require(cmd.args == plain.args, (label + ": the worker launch is the plain whole-model launch").c_str());
                launcher_replica.insert(entry.family);
            } else {
                // split / disaggregate: the declared form reaches the planner through the placement query.
                require(!cmd.pair_mode && query.placement && cmd.placement && cmd.placement->form == *query.placement,
                        (label + ": the declared form is the launch's placement").c_str());
                planned.insert(entry.family);
            }
        }
        // The shared option rules, for every family.
        refuses([&] { (void)resolve(parse({verb, entry.name, "--backend", "hip", "--pair-mode", "replica", "--placement", "single",
                                           "--print-effective-config", "--", "asset.bin"}), entries, matrix, probes, bin, exists, &description); },
                "--pair-mode selects placement");
        refuses([&] { (void)parse({verb, entry.name, "--pair-mode", "replica", "--pair-mode", "auto"}); }, "duplicate --pair-mode");
        if (!strix::profile::engine_reads_pair_mode(entry.family)) {
            refuses([&] { (void)resolve(parse({verb, entry.name, "--backend", "hip", "--pair-mode", "replica", "--print-effective-config",
                                               "--", "asset.bin", "--pair-mode=split"}), entries, matrix, probes, bin, exists, &description); },
                    "duplicate --pair-mode");
            refuses([&] { (void)resolve(parse({verb, entry.name, "--backend", "hip", "--pair-mode", "replica", "--print-effective-config",
                                               "--", "asset.bin"}), entries, matrix, probes, bin, exists); },
                    "is resolved from its model description");
        }
    }
    require(engine_forwarded == std::set<std::string>{"deepseek41", "qwen"}, "the two families whose engine reads the option");
    std::set<std::string> lifted = launcher_replica;
    lifted.insert(shell_forwarded.begin(), shell_forwarded.end());
    require(!launcher_replica.empty() && lifted.size() >= 2U,
            "families outside the earlier Qwen / DeepSeek list start their replica worker through the launcher");
    for (const auto& family : lifted)
        require(family != "qwen" && family != "deepseek41", "launcher-resolved families are the other ones");
    std::set<std::string> covered = engine_forwarded;
    for (const auto* part : {&launcher_replica, &shell_forwarded, &refused, &planned}) covered.insert(part->begin(), part->end());
    require(covered == launched, "every family this launcher starts has a defined --pair-mode outcome");

    // The receipt is written wherever the launch goes on: a comment line of --dry-run, a member of the printed
    // effective configuration, a `pair-mode {...}` line in front of an engine that prints its own.
    const auto& family = *launcher_replica.begin();
    const auto entry = std::find_if(entries.begin(), entries.end(), [&](const auto& e) { return e.family == family; });
    std::string verb = "serve";
    std::ostringstream out;
    const auto run_cli = [&](std::vector<std::string> args) {
        out.str("");
        return dispatch(parse(args), bin, data, probes, exists, out);
    };
    try { (void)run_cli({verb, entry->name, "--backend", "hip", "--dry-run", "--", "asset.bin"}); }
    catch (const std::invalid_argument&) { verb = "run"; }
    require(run_cli({verb, entry->name, "--backend", "hip", "--pair-mode", "replica", "--dry-run", "--", "asset.bin"}) == 0 &&
            out.str().find("# pair-mode {\"schema\":\"strix-pair-mode/v1\"") != std::string::npos &&
            out.str().find("\"resolved_by\":\"strix\"") != std::string::npos, "dry run writes the receipt");
    const auto with_mode = out.str();
    require(run_cli({verb, entry->name, "--backend", "hip", "--dry-run", "--", "asset.bin"}) == 0 &&
            out.str().find("pair-mode") == std::string::npos, "no receipt without the option");
    require(with_mode.substr(with_mode.find('\n') + 1U) == out.str(), "nothing but the receipt distinguishes the launch");
    refuses([&] { (void)run_cli({verb, entry->name, "--pair-mode", "replica", "--dry-run"}); }, "--pair-mode requires an engine asset");
    refuses([&] { (void)run_cli({verb, entry->name, "--backend", "cuda", "--pair-mode", "replica", "--dry-run", "--", "asset.bin"}); }, "");
}

void serve_routes_for_inkling_ernie_qwen35(const fs::path& data) {
    const auto entries = strix::model_registry::load((data / "models/registry.toml").string());
    const auto matrix = support::load(data / "support/matrix.toml");
    const ExecutableExists exists = [](const auto&) { return true; };
    Probes hip;
    hip.host = Platform::linux_host;
    hip.nodes_open = true;
    Probes cuda;
    cuda.host = Platform::windows_host;
    cuda.cuda_loaded = true;

    const auto ink_hip = resolve(parse({"serve", "inkling2-mini", "--backend", "hip", "--asset", "MODEL_DIR",
                                        "--host", "127.0.0.1", "--port", "8080"}), entries, matrix, hip, "bin", exists);
    require(ink_hip.executable.stem() == "strix-serve" && ink_hip.launch_kind == strix::model::LaunchKind::service_shell,
            "inkling2-mini HIP serve uses strix-serve shell");
    const auto ink_cuda = resolve(parse({"serve", "inkling2-mini", "--backend", "cuda", "--asset", "MODEL_DIR",
                                         "--host", "127.0.0.1", "--port", "8080"}), entries, matrix, cuda, "bin", exists);
    require(ink_cuda.executable.stem() == "strix-serve" && ink_cuda.launch_kind == strix::model::LaunchKind::service_shell,
            "inkling2-mini CUDA serve uses strix-serve shell");
    const auto ernie_hip = resolve(parse({"serve", "ernie-5.5-flash-preview", "--backend", "hip", "--asset", "RANK_DIR",
                                          "--host", "127.0.0.1", "--port", "8080"}), entries, matrix, hip, "bin", exists);
    require(ernie_hip.executable.stem() == "strix-serve" && ernie_hip.launch_kind == strix::model::LaunchKind::service_shell,
            "ernie HIP serve uses strix-serve shell");
    const auto q35_hip = resolve(parse({"serve", "qwen3.8-27b", "--backend", "hip", "--asset", "MODEL.gguf",
                                        "--host", "127.0.0.1", "--port", "8080"}), entries, matrix, hip, "bin", exists);
    require(q35_hip.executable.stem() == "strix-hip-qwen35-serve", "qwen35 HIP serve uses dedicated dense server");
    const auto q35_cuda = resolve(parse({"serve", "qwen3.8-27b", "--backend", "cuda", "--asset", "MODEL.gguf",
                                         "--host", "127.0.0.1", "--port", "8080"}), entries, matrix, cuda, "bin", exists);
    require(q35_cuda.executable.stem() == "strix-cuda-qwen35-serve", "qwen35 CUDA serve uses dedicated dense server");
}

void serve_config_and_run_prompt(const fs::path& data, const fs::path& build_data, const ExecutableExists& exists) {
    const auto dir = fs::temp_directory_path() / "strix-cli-tests-serve-config-prompt";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const auto cfg_path = dir / "serve.toml";
    {
        std::ofstream out(cfg_path);
        out << "model = \"fixture-qwen\"\n"
            << "bind = \"0.0.0.0\"\n"
            << "port = 9100\n"
            << "profile = \"fast\"\n"
            << "asset = \"weights/model.gguf\"\n"
            << "kv = \"fp8\"\n"
            << "device_count = 1\n"
            << "concurrency = 4\n"
            << "placement = \"single\"\n"
            << "prefix_cache_intermediate_limit = 64\n"
            << "all_on = true\n"
            << "vision = \"weights/mmproj.gguf\"\n";
    }
    const auto expected_asset = (dir / "weights/model.gguf").lexically_normal().generic_string();
    const auto expected_vision = (dir / "weights/mmproj.gguf").lexically_normal().generic_string();

    // --serve-config FILE and --config FILE (space-separated and =FILE)
    for (const auto& args : std::vector<std::vector<std::string>>{
             {"serve", "--serve-config", cfg_path.string()},
             {"serve", "--serve-config=" + cfg_path.string()},
             {"serve", "--config", cfg_path.string()},
             {"serve", "--config=" + cfg_path.string()}}) {
        const auto req = parse(args);
        require(req.verb == Verb::serve && req.model == "fixture-qwen" && req.host == "0.0.0.0" &&
                req.port == "9100" && req.profile == strix::profile::Name::fast &&
                req.asset == expected_asset && req.vision == expected_vision &&
                req.kv.given() && !req.kv.native && req.device_count == 1U && req.concurrency == 4U &&
                req.placement == "single" && req.prefix_intermediate_limit == 64U &&
                req.all_on,
                "serve --serve-config/--config expands flat serve.toml");
    }

    // CLI options (positional MODEL, --model, --host, --bind, --port, -- passthrough) win over serve.toml
    const auto override_pos = parse({"serve", "fixture-pair", "--config", cfg_path.string(),
                                     "--host", "127.0.0.1", "--port", "9200", "--", "--http-batch", "0"});
    require(override_pos.model == "fixture-pair" && override_pos.host == "127.0.0.1" &&
            override_pos.port == "9200" &&
            override_pos.args == std::vector<std::string>{"--http-batch", "0"},
            "CLI positional MODEL, --host, --port, and -- override serve.toml");

    const auto override_flag = parse({"serve", "--model", "fixture-pair", "--serve-config", cfg_path.string(),
                                      "--bind", "::1"});
    require(override_flag.model == "fixture-pair" && override_flag.host == "::1" && override_flag.port == "9100",
            "CLI --model and --bind override serve.toml");

    // --print-serve-config prints effective options and exits 0 via dispatch()
    {
        Probes probes;
        probes.nodes_open = true;
        std::ostringstream out;
        const int rc = dispatch(parse({"serve", "--config", cfg_path.string(), "--port", "9300",
                                       "--print-serve-config"}),
                                "bin", data, probes, exists, out);
        require(rc == 0 && out.str().find("port = \"9300\"  # command line") != std::string::npos &&
                out.str().find("bind = \"0.0.0.0\"  # ") != std::string::npos,
                "serve --print-serve-config prints effective options with origins");
    }

    // Dry-run dispatch with --config resolves the engine command cleanly
    {
        Probes probes;
        probes.nodes_open = true;
        std::ostringstream out;
        const int rc = dispatch(parse({"serve", "--config", cfg_path.string(), "--dry-run"}),
                                "bin", data, probes, exists, out);
        require(rc == 0 && out.str().find("strix-hip-decode-token") != std::string::npos &&
                out.str().find("--http-bind") != std::string::npos &&
                out.str().find("0.0.0.0") != std::string::npos &&
                out.str().find("--http-port") != std::string::npos &&
                out.str().find("9100") != std::string::npos &&
                out.str().find("--vision") != std::string::npos,
                "serve --config --dry-run resolves engine command");
    }

    // Refusals for serve config
    const auto no_model_cfg = dir / "no_model.toml";
    { std::ofstream(no_model_cfg) << "bind = \"127.0.0.1\"\nport = 8080\n"; }
    refuses([&] { (void)parse({"serve", "--config", no_model_cfg.string()}); }, "serve requires MODEL");
    require(parse({"serve", "fixture-qwen", "--config", no_model_cfg.string()}).port == "8080",
            "CLI model satisfies serve.toml without model key");

    const auto nested_cfg = dir / "nested.toml";
    { std::ofstream(nested_cfg) << "[http]\nport = 8080\n"; }
    refuses([&] { (void)parse({"serve", "fixture-qwen", "--config", nested_cfg.string()}); }, "unknown serve-config key");

    const auto secret_cfg = dir / "secret.toml";
    { std::ofstream(secret_cfg) << "api_key = \"sk-secret\"\n"; }
    refuses([&] { (void)parse({"serve", "fixture-qwen", "--config", secret_cfg.string()}); }, "inline credentials");

    refuses([&] { (void)parse({"serve", "--config", cfg_path.string(), "--serve-config", cfg_path.string()}); },
            "--serve-config given twice");
    refuses([&] { (void)parse({"serve", "--config"}); }, "--serve-config requires a file");
    refuses([&] { (void)parse({"serve", "--config="}); }, "--serve-config requires a file");
    refuses([&] { (void)parse({"serve", "--config", (dir / "missing.toml").string()}); }, "cannot open serve config");
    refuses([&] { (void)parse({"run", "fixture-qwen", "--config", cfg_path.string()}); }, "unexpected argument");

    // strix run -p / --prompt convenience flag
    const auto run_short = parse({"run", "fixture-qwen", "-p", "Hello world"});
    require(run_short.verb == Verb::run && run_short.prompt == "Hello world" && run_short.args.empty(),
            "run -p stores prompt without polluting passthrough args");
    const auto run_long = parse({"run", "fixture-qwen", "--prompt", "Summarize this"});
    require(run_long.prompt == "Summarize this" && run_long.args.empty(), "run --prompt stores prompt");
    const auto run_eq = parse({"run", "fixture-qwen", "--prompt=Explain Strix"});
    require(run_eq.prompt == "Explain Strix" && run_eq.args.empty(), "run --prompt= stores prompt");

    // Refusals for -p / --prompt
    refuses([] { (void)parse({"run", "fixture-qwen", "-p"}); }, "requires a value");
    refuses([] { (void)parse({"run", "fixture-qwen", "--prompt"}); }, "requires a value");
    refuses([] { (void)parse({"run", "fixture-qwen", "--prompt="}); }, "requires a value");
    refuses([] { (void)parse({"run", "fixture-qwen", "-p", "a", "--prompt", "b"}); }, "duplicate --prompt");
    refuses([] { (void)parse({"serve", "fixture-qwen", "-p", "hi"}); }, "unexpected argument");
    refuses([] { (void)parse({"serve", "fixture-qwen", "--prompt", "hi"}); }, "unexpected argument");
    refuses([] { (void)parse({"inspect", "fixture-qwen", "-p", "hi"}); }, "unexpected argument");

    // Route-aware -p / --prompt: refused on routes without text-prompt support (e.g., qwen, glm5),
    // forwarded as --prompt TEXT on routes declaring TEXT_PROMPT (e.g., inkling2, gemma4).
    {
        Probes probes;
        probes.nodes_open = true;
        const auto fixture_entries = strix::model_registry::load((data / "models/registry.toml").string());
        const auto fixture_matrix = support::load(data / "support/matrix.toml");
        refuses([&] {
            (void)resolve(parse({"run", "fixture-qwen", "--asset", "model.gguf", "-p", "Hello world"}),
                          fixture_entries, fixture_matrix, probes, "bin", exists);
        }, "does not accept text -p/--prompt");

        const auto entries = strix::model_registry::load((build_data / "models/registry.toml").string());
        const auto matrix = support::load(build_data / "support/matrix.toml");

        // glm5 uses --prompt as a token-ID file path, never text; must refuse -p/--prompt.
        refuses([&] {
            (void)resolve(parse({"run", "glm-5.3-flash", "--backend", "hip", "--asset", "model.gguf",
                                 "-p", "Hello world", "--", "--world", "2", "--rank", "0", "--transport", "tcp"}),
                          entries, matrix, probes, "bin", exists);
        }, "does not accept text -p/--prompt");

        // inkling2-mini (HIP) declares TEXT_PROMPT: forwards --prompt TEXT and refuses duplicates.
        const auto cmd = resolve(parse({"run", "inkling2-mini", "--backend", "hip", "--asset", "MODEL_DIR",
                                        "-p", "Hello world"}),
                                 entries, matrix, probes, "bin", exists);
        const auto it = std::ranges::find(cmd.args, "--prompt");
        require(it != cmd.args.end() && it + 1 != cmd.args.end() && *(it + 1) == "Hello world",
                "run -p forwards --prompt TEXT to TEXT_PROMPT route");
        refuses([&] {
            (void)resolve(parse({"run", "inkling2-mini", "--backend", "hip", "-p", "one",
                                 "--", "MODEL_DIR", "--prompt", "two"}),
                          entries, matrix, probes, "bin", exists);
        }, "duplicate --prompt");

        std::ostringstream out;
        const int rc = dispatch(parse({"run", "inkling2-mini", "--backend", "hip", "--asset", "MODEL_DIR",
                                       "--prompt", "Hi", "--dry-run"}),
                                "bin", build_data, probes, exists, out);
        require(rc == 0 && out.str().find("--prompt") != std::string::npos &&
                out.str().find("Hi") != std::string::npos,
                "run --prompt --dry-run prints forwarded --prompt on TEXT_PROMPT route");
    }

    fs::remove_all(dir);
}

void registry_root_fallback() {
    const auto base = fs::temp_directory_path() / "strix-cli-registry-root";
    fs::remove_all(base);
    fs::create_directories(base / "build/models");
    fs::create_directories(base / "shipped/models");
    { std::ofstream(base / "build/models/registry.toml") << "# registry" << char(10); }
    require(strix::cli::registry_root(base / "build", base / "shipped") == base / "build", "the build tree holds the registry");
    require(strix::cli::registry_root(base / "gone", base / "shipped") == base / "shipped", "the shipped data directory");
    require(strix::cli::registry_root(base / "gone", {}) == base / "gone", "no shipped directory: the preferred root");
    fs::remove_all(base);
}
int main() {
    try {
        const Probes probes;
        const ExecutableExists exists = [](const auto&) { return true; };
        parsing();
        model_catalog(STRIX_CLI_BUILD_DATA);
        inspection(STRIX_CLI_FIXTURE, probes, exists);
        support_policy(STRIX_CLI_FIXTURE, exists);
        launch(STRIX_CLI_FIXTURE, exists);
        deployment(STRIX_CLI_FIXTURE, probes, exists);
        model_presets(STRIX_CLI_BUILD_DATA, [](const auto&) { return true; });
        qwen_launcher_keeps_speculation_default(STRIX_CLI_BUILD_DATA);
        hy4_launcher_resolves_documented_drafter(STRIX_CLI_BUILD_DATA);
        inkling_launcher_routes_native_cli(STRIX_CLI_BUILD_DATA);
        qwen4_cuda_route(STRIX_CLI_BUILD_DATA);
        qwen4_hip_route_parity(STRIX_CLI_BUILD_DATA);
        pair_mode_every_family(STRIX_CLI_BUILD_DATA);
        pair_router_options(STRIX_CLI_BUILD_DATA);
        serve_routes_for_inkling_ernie_qwen35(STRIX_CLI_BUILD_DATA);
        serve_config_and_run_prompt(STRIX_CLI_FIXTURE, STRIX_CLI_BUILD_DATA, exists);
        registry_root_fallback();
        readme_commands_resolve(STRIX_CLI_README, STRIX_CLI_BUILD_DATA);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
