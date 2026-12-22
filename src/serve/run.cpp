#include "strix/token_sampling.hpp"
#include "strix/pair/mode.hpp"
#include "strix/profile/all_on.hpp"
#include "strix/profile/decline.hpp"
#include "strix/profile/loop.hpp"
#include "strix/profile/pair_mode.hpp"
#include "strix/profile/rot_lut.hpp"
#include "strix/serve/run.hpp"
#include "strix/serve/prefix_mark_options.hpp"
#include "strix/serve/serve_config.hpp"
#include "strix/session/kv_precision.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <set>

// Engine rows come from the generated table (cmake: strix_serve_register_engine); this file names no model.
#define STRIX_SERVE_ENGINE(key, ns) namespace ns { void install_session_service(strix::serve::ServiceFactories&); }
#include "serve_engines.inc"
#undef STRIX_SERVE_ENGINE

namespace strix::serve {
namespace {
constexpr ServeEngine kEngines[] = {
#define STRIX_SERVE_ENGINE(key, ns) {#key, &ns::install_session_service},
#include "serve_engines.inc"
#undef STRIX_SERVE_ENGINE
    {nullptr, nullptr}};  // terminator: keeps the array non-empty in a build without engines
}
std::span<const ServeEngine> built_serve_engines() noexcept { return {kEngines, std::size(kEngines) - 1U}; }
bool install_serve_engine(std::string_view key, ServiceFactories& factories) {
    for (const auto& engine : built_serve_engines())
        if (key == engine.key) { engine.install(factories); return true; }
    return false;
}
void install_service_factories(ServiceFactories& factories) {
    for (const auto& engine : built_serve_engines()) engine.install(factories);
}
namespace {
std::string text(const model_description::ModelDescription& d, const char* key) {
    const auto* value = d.find(key);
    const auto* s = value ? std::get_if<std::string>(&value->data) : nullptr;
    if (!s) throw std::invalid_argument(std::string("description missing string: ") + key);
    return *s;
}

}
int run(int argc, char** argv, const ServiceFactories& factories, std::ostream& out,
        std::ostream& error, const ServeShell& shell) {
    std::string startup_family;
    std::string startup_backend;
    std::string_view startup_stage;
    const auto report_failure = [&](std::string_view reason, bool configuration_error) {
        if (!startup_stage.empty()) {
            const auto origin = configuration_error || startup_stage == "validate"
                ? profile::DeclineOrigin::resolver : profile::DeclineOrigin::load;
            profile::record_decline({"serve-startup", "serve", "failed", origin,
                "stage=" + std::string(startup_stage) + " family=" + startup_family + " backend=" + startup_backend,
                reason.empty() ? "service startup failed" : std::string(reason)}, error);
        }
        error << "strix-serve: " << reason << '\n';
        return 2;
    };
    try {
        // --serve-config FILE: the shell options below, validated and expanded in front of the command line
        using config_file::Kind;
        static constexpr config_file::Option shell_options[] = {
            {"model", "--model", Kind::value}, {"registry_root", "--registry-root", Kind::path}, {"registry", "--registry", Kind::path},
            {"description", "--description", Kind::value}, {"bind", "--bind", Kind::value}, {"port", "--port", Kind::value},
            {"profile", "--profile", Kind::value}, {"backend", "--backend", Kind::value}, {"asset", "--asset", Kind::path},
            {"device_count", "--device-count", Kind::value}, {"concurrency", "--concurrency", Kind::value},
            {"placement", "--placement", Kind::value},
            {"prefix_cache_intermediate_limit", "--prefix-cache-intermediate-limit", Kind::value},
            {"all_on", "--all-on", Kind::flag}, {"all_on_band", "--all-on-band", Kind::value},
            {"moe_topk", "--moe-topk", Kind::value}, {"moe_norm_scale", "--moe-norm-scale", Kind::value, 0, {}, "--moe-topk"},
            {"loop", "--loop", Kind::value}, {"loop_exit", "--loop-exit", Kind::value},
            {"vision", "--vision", Kind::path},
            session::kv_precision::kServeConfigOption};
        auto file = config_file::expand(argc, argv, shell_options);
        if (file.print) { out << file.effective; return 0; }
        std::vector<char*> expanded;
        for (auto& arg : file.argv) expanded.push_back(arg.data());
        argc = static_cast<int>(expanded.size());
        argv = expanded.data();
        std::string root = shell.registry_root, registry = "models/registry.toml", model, description;
        std::vector<std::string> family_args;
        HttpServerConfig config;
        ServeShell::NativeRequest request;
        bool list = false, inspect = false, family_inspect = false;
        std::string rot_lut_request;
        std::optional<pair::StartupMode> pair_mode;
        std::optional<Json> pair_receipt;   // a mode the shell resolved for a family whose engine does not read it
        std::optional<std::uint32_t> device_count;
        const auto value = [&](int& i) {
            if (++i >= argc) throw std::invalid_argument("missing option value");
            return std::string(argv[i]);
        };
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--") { while (++i < argc) family_args.emplace_back(argv[i]); break; }
            if (arg == "--help" || arg == "-h") {
                out << "strix-serve --model FAMILY|ID|NAME [--profile exact|fast|quality|turbo] [--rot-lut auto|off|PATH] [--loop off|N|auto] [--loop-exit off|on] [--asset PATH]\n"
                    "  --backend hip|cuda --native-profile --print-effective-config [-- ENGINE_ARGS]\n"
                    "  --topology FILE --rank R --device-count N --concurrency N --placement FORM --placement-prompt-rows N\n"
                    "  (placement: single, replica, layers, tensor, speculation, hybrid_ep_tp, prefill_decode)\n"
                    "  --pair-mode auto|replica|split|disaggregate (native HIP route of every family: the engine's own\n"
                    "              ledger where it reads the option, the model's [multi_device] declaration otherwise)\n"
                    "  (--pair|--cluster|--replicas) --replica URL ... (2..64) [--placement replica] [-- ROUTER_OPTIONS]\n"
                    "              (route to two running workers through strix-router, e.g. -- --preset optimal)\n"
                    "  Family options: --pair-form --pair-cut --pair-placement --pair-split-tail\n"
                    "                  --pair-receipt --pair-timing --pair-port --pair-mbps --pair-decode-batch\n"
                    "  --moe-topk off|N --moe-norm-scale none|eq4 (server-wide, default native, none)\n"
                    "  Qwen4 HIP can use 10, 12 or 16 experts with MTP and HTTP batching\n"
                    "  --prefix-cache-intermediate-limit N\n"
                    "  --vision FILE (image input: the model's projector file, passed to the engine as --vision FILE)\n"
                    "  --registry-root DIR --registry PATH --description PATH\n"
                    "  --serve-config FILE --print-serve-config (flat TOML keys for shell options)\n"
                    "  --list-models --inspect --family-inspect --bind ADDRESS --port N\n"
                    "Use -- before family arguments that overlap shell options.\n"
                    "Registry metadata does not imply a built execution adapter.\n";
                return 0;
            }
            if (arg == "--registry-root") root = value(i);
            else if (arg == "--registry") registry = value(i);
            else if (arg == "--model") model = value(i);
            else if (arg == "--description") description = value(i);
            else if (profile::rot_lut::option(arg))
                profile::rot_lut::take(rot_lut_request, arg, [&] { return value(i); });
            else if (pair::is_mode_option(arg))
                pair::take_mode(pair_mode, arg, [&] { return value(i); });
            else if ((arg == "--pair" || arg == "--cluster" || arg == "--replicas")) {
                if (request.pair) throw std::invalid_argument("duplicate --pair");
                request.pair = true;
            } else if (arg == "--replica") request.pair_replicas.push_back(value(i));
            else if (arg == "--profile" || arg.starts_with("--profile=")) {
                if (request.tier) throw std::invalid_argument("duplicate --profile");
                request.tier = profile::parse_tier(arg == "--profile" ? value(i) : arg.substr(10));
            } else if (arg == "--all-on") {
                if (request.all_on) throw std::invalid_argument("duplicate --all-on");
                request.all_on = true;
            } else if (arg == "--all-on-band") {
                request.all_on_band = value(i);
            } else if (request.moe_expansion.take(arg, [&] { return value(i); })) {
                continue;
            } else if (arg == "--loop") {
                if (!request.loop.empty()) throw std::invalid_argument("duplicate --loop");
                request.loop = value(i);
                (void)profile::loop::parse_value_text(request.loop);
            } else if (arg == "--loop-exit") {
                if (!request.loop_exit.empty()) throw std::invalid_argument("duplicate --loop-exit");
                request.loop_exit = value(i);
                (void)profile::loop::parse_exit_text(request.loop_exit);
            } else if (arg == "--native-profile") {
                if (request.native_profile) throw std::invalid_argument("duplicate --native-profile");
                request.native_profile = true;
            } else if (arg == "--asset") request.asset = value(i);
            else if (arg == kPrefixIntermediateOption) {
                if (request.prefix_intermediate_limit)
                    throw std::invalid_argument("duplicate --prefix-cache-intermediate-limit");
                request.prefix_intermediate_limit = parse_prefix_intermediate_limit(value(i));
            }
            else if (arg == "--backend") {
                const auto previous = std::move(request.backend);
                request.backend = value(i);
                if (!previous.empty() && previous != request.backend)
                    throw std::invalid_argument("--backend " + previous + " contradicts --backend " + request.backend);
                if (request.backend == "intel")
                    throw std::invalid_argument("--backend intel is a family reference option. Pass it after -- for a family that supports it "
                                                "or use a dedicated model reference executable. strix-serve supports hip or cuda at the shell level.");
                if (request.backend == "vulkan" || request.backend == "metal")
                    throw std::invalid_argument("--backend " + request.backend + " only exposes the RMSNorm operator reference. "
                                                "strix-serve supports hip or cuda at the shell level.");
                if (request.backend != "hip" && request.backend != "cuda")
                    throw std::invalid_argument("--backend requires hip or cuda");
            }
            else if (arg == "--topology") {
                if (!request.topology.empty()) throw std::invalid_argument("duplicate --topology");
                request.topology = value(i);
            } else if (arg == "--rank") {
                if (!request.rank.empty()) throw std::invalid_argument("duplicate --rank");
                request.rank = value(i);
                family_args.insert(family_args.end(), {"--rank", request.rank});
            } else if (arg == "--device-count") {
                const auto number = value(i);
                unsigned devices = 0;
                const auto parsed = std::from_chars(number.data(), number.data() + number.size(), devices);
                if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size() || devices < 1 || devices > 64)
                    throw std::invalid_argument("--device-count requires an integer in 1..64");
                request.placement.devices = devices;
                device_count = devices;
            } else if (arg == "--concurrency") {  // requests expected in flight (default 1): the model's regimes may pick replicas
                const auto number = value(i);
                std::uint64_t ready = 0;
                const auto parsed = std::from_chars(number.data(), number.data() + number.size(), ready);
                if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size() || ready < 1 || ready > 4096)
                    throw std::invalid_argument("--concurrency requires an integer in 1..4096");
                request.placement.ready_requests = ready;
            } else if (arg == "--placement-prompt-rows") {
                if (request.placement.prompt_rows) throw std::invalid_argument("duplicate --placement-prompt-rows");
                const auto number = value(i);
                std::uint32_t rows = 0;
                const auto parsed = std::from_chars(number.data(), number.data() + number.size(), rows);
                if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size() || rows == 0 || rows == UINT32_MAX)
                    throw std::invalid_argument("--placement-prompt-rows requires a positive row count below UINT32_MAX");
                request.placement.prompt_rows = rows;
            } else if (arg == "--placement") {
                const auto form = value(i);
                request.placement.placement = profile::multi_device::parse_form(form);
                if (!request.placement.placement)
                    throw std::invalid_argument("--placement requires single, replica, layers, tensor, speculation, hybrid_ep_tp or prefill_decode");
            }
            else if (arg == "--vision") {
                if (!request.vision.empty()) throw std::invalid_argument("duplicate --vision");
                request.vision = value(i);
                if (request.vision.empty() || request.vision.starts_with('-'))
                    throw std::invalid_argument("--vision requires the projector file");
            }
            else if (arg == "--print-effective-config") request.print = true;
            else if (arg == "--list-models") list = true;
            else if (arg == "--inspect") inspect = true;
            else if (arg == "--family-inspect") family_inspect = true;
            else if (arg == "--bind") config.bind_address = request.bind = value(i);
            else if (arg == "--port") {
                const auto& number = request.port = value(i);
                unsigned port = 0;
                const auto parsed = std::from_chars(number.data(), number.data() + number.size(), port);
                if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size() || port > 65535)
                    throw std::invalid_argument("invalid port");
                config.port = static_cast<std::uint16_t>(port);
            } else family_args.push_back(arg);
        }
        request.moe_expansion.extract(family_args);
        // The shell consumed its own --backend; the same option after `--` is the family's. Both may be given only
        // when they agree: a silent winner would start the other backend than one of them names.
        if (!request.backend.empty())
            for (std::size_t i = 0; i + 1 < family_args.size(); ++i)
                if (family_args[i] == "--backend" && family_args[i + 1] != request.backend)
                    throw std::invalid_argument("--backend " + request.backend + " contradicts the family argument "
                                                "--backend " + family_args[i + 1] + " after --");
        namespace fs = std::filesystem;
        const auto entries = model_registry::load((fs::path(root) / registry).string());
        std::set<std::string> names;
        for (const auto& e : entries) {
            if (e.id.empty() || e.name.empty() || e.family.empty() || e.description.empty() || !names.insert(e.name).second)
                throw std::invalid_argument("invalid or duplicate registry model");
            const fs::path path(e.description);
            if (path.is_absolute()) throw std::invalid_argument("registry description must be relative");
            for (const auto& part : path) if (part == "..") throw std::invalid_argument("registry description escapes root");
        }
        const auto load = [&](const model_registry::Entry& e) {
            auto d = model_description::load((fs::path(root) / e.description).string());
            if (text(d, "schema") != "strix-model/v1" || text(d, "name") != e.name)
                throw std::invalid_argument("description schema/name differs from registry");
            return d;
        };
        if (list) {
            for (const auto& e : entries) {
                (void)load(e);
                out << e.id << '\t' << e.name << '\t' << e.family << '\t'
                    << (factories.find(e.family) ? "built" : "unbuilt") << '\n';
            }
            return 0;
        }
        if (model.empty() && description.empty()) throw std::invalid_argument("--model is required");
        std::vector<const model_registry::Entry*> selected;
        // An explicit registry ID/name takes precedence over a family alias.
        bool exact = false;
        for (const auto& e : entries) if (e.id == model || e.name == model) exact = true;
        for (const auto& e : entries) {
            // A row marked select = "exact" (a second described contract of a family) never answers the family alias.
            if (!model.empty() && !(exact ? e.id == model || e.name == model : e.family == model && e.select != "exact"))
                continue;
            if (!description.empty() && fs::path(e.description).lexically_normal() != fs::path(description).lexically_normal()) continue;
            selected.push_back(&e);
        }
        if (selected.empty()) throw std::invalid_argument("unknown model family or description: " + model);
        if (selected.size() != 1) throw std::invalid_argument("ambiguous model family; choose --description or a registry ID");
        ServiceSelection selection{*selected[0], load(*selected[0]), root, std::move(family_args), {}};
        // --vision is a shell option: it does not count as a family argument (the model's local launch defaults
        // still apply) and reaches the engine once, on either exit below.
        if (!request.vision.empty() && std::ranges::find(selection.arguments, "--vision") != selection.arguments.end())
            throw std::invalid_argument("duplicate --vision");
        const auto* factory = factories.find(selection.model.family);
        if (factory && factory->serves_tensor_pair) request.placement.rank_executor = true;
        if (inspect) {
            out << selection.model.id << '\t' << selection.model.name << '\t' << selection.model.family
                << '\t' << selection.model.description << '\t' << (factory ? "built" : "unbuilt") << '\n';
            return 0;
        }
        if (request.pair || !request.pair_replicas.empty()) {
            if (!rot_lut_request.empty()) throw std::invalid_argument("--rot-lut is a worker option");
            if (!request.pair) throw std::invalid_argument("--replica requires --pair");
            if (request.moe_expansion.given()) throw std::invalid_argument("set MoE width when launching each worker");
            if (!request.vision.empty())
                throw std::invalid_argument("--vision is a worker option: start each replica with it, not the pair router");
            if (!shell.launch) throw std::invalid_argument("this server shell has no pair router launcher");
            if (pair_mode || std::ranges::any_of(selection.arguments, pair::is_mode_option))
                throw std::invalid_argument("set --pair-mode when starting workers before launching their router");
            // --placement replica is forwarded to the router's admission (strix/serve/router_options.hpp).
            if (family_inspect || device_count.value_or(1U) > 1U ||
                (request.placement.placement && request.placement.placement != profile::multi_device::Form::replica) ||
                request.placement.prompt_rows || request.placement.ready_requests > 1)
                throw std::invalid_argument("--pair has its own placement and cannot be combined with worker inspection");
            return shell.launch(selection, request, out);
        }
        if (request.asset.empty() && selection.arguments.empty() && selection.description.find("presets")) {
            auto local = profile::load_model_launch_defaults(selection.model.name, "serve");
            request.asset = std::move(local.asset);
            selection.arguments = std::move(local.args);
            request.moe_expansion.inherit(selection.arguments);
            if (request.backend.empty()) request.backend = std::move(local.backend);
        }
        profile::rot_lut::Scope rot_lut;
        const auto& rot_asset = request.asset.empty() && !selection.arguments.empty()
            ? selection.arguments.front() : request.asset;
        rot_lut.apply(rot_lut_request, selection.model.family, rot_asset, request.tier,
                      &selection.description, selection.arguments, out);
        if (pair_mode) {
            if (request.asset.empty() && selection.arguments.empty())
                throw std::invalid_argument("--pair-mode requires an engine asset");
            if (!request.backend.empty() && request.backend != "hip")
                throw std::invalid_argument("--pair-mode requires the native HIP route");
            if (request.placement.placement || device_count.value_or(1U) > 1)
                throw std::invalid_argument("--pair-mode selects placement; omit --placement and --device-count");
            // One resolver with the strix launcher (strix/profile/pair_mode.hpp): an engine that reads the option
            // receives it; every other family is resolved from its [multi_device] declaration.
            if (profile::engine_reads_pair_mode(selection.model.family))
                selection.arguments.emplace_back(pair::mode_argument(*pair_mode));
            else if (std::ranges::any_of(selection.arguments, pair::is_mode_option))
                throw std::invalid_argument("duplicate --pair-mode");
            else {
                request.placement.asset = request.asset;
                pair_receipt = profile::resolve_launcher_pair_mode(*pair_mode,
                    {selection.model.family, selection.model.name}, selection.description, request.tier,
                    request.placement, "strix-serve");
            }
        }
        profile::multi_device::configure_topology(request.placement, request.topology, device_count, request.rank, selection.arguments);
        request.placement.asset = request.asset;
        const bool n_rank_inspection = request.placement.devices > 2;
        if (n_rank_inspection && request.placement.asset.empty() && !selection.arguments.empty() &&
            !std::string_view(selection.arguments.front()).starts_with('-'))
            request.placement.asset = selection.arguments.front();
        const std::string_view backend = request.backend.empty() ? "hip" : std::string_view(request.backend);
        const auto width = profile::moe_expansion::launch(request.moe_expansion, &selection.description, backend);
        if (width.active() && (request.placement.devices != 1U ||
            pair_mode || !request.rank.empty() || (request.placement.placement &&
            *request.placement.placement != profile::multi_device::Form::single)))
            throw std::invalid_argument("--moe-topk expansion requires a single local target");
        const bool start_service = !request.print && !family_inspect;
        if (start_service) {
            startup_family = selection.model.family;
            startup_backend = request.backend.empty() ? "auto" : request.backend;
            startup_stage = "validate";
        }
        const auto native_option = profile::native_profile_option(selection.arguments);
        const auto native_word = native_option ? std::optional<std::string>(*native_option) : std::nullopt;
        const bool migrated = profile::uses_native_resolution(selection.description, backend, request.tier);
        const bool native = request.native_profile || migrated ||
            (!request.tier && !request.print && native_word.has_value());
        const bool preset_requested = native || request.tier || request.print ||
            !request.asset.empty() || !request.backend.empty();
        const bool placement_requested = request.placement.placement || request.placement.devices != 1;
        const auto placement_for = [&](std::string_view backend_name) {
            if (native) {
                auto query = request.placement;
                if (request.tier) query.tier = *request.tier;
                else if (native_word) {
                    try { query.tier = profile::parse_tier(*native_word); } catch (const std::invalid_argument&) {}   // the engine rejects it
                } else if (migrated) query.tier = profile::model_default_tier(selection.description);
                return profile::multi_device::resolve(selection.description, query);
            }
            return profile::resolve_model_preset(selection.description, request.tier, backend_name, request.placement, width).placement;
        };
        // --loop / STRIX_LOOP: the decision shared with the strix launcher.
        const auto loop = profile::loop::launch(&selection.description, request.tier, request.loop, request.loop_exit);
        // An external launcher rechecks admission against the installed route and supplies --loop-spec.
        const bool external_depth = !factory && shell.launch &&
            profile::loop::binds_depth(selection.model.family, backend);
        if (!request.print) profile::loop::admit(loop, external_depth);
        if (request.print && (n_rank_inspection || (request.asset.empty() && selection.arguments.empty()))) {
            if (request.native_profile) throw std::invalid_argument("--native-profile inspection requires an engine asset");
            auto effective = profile::resolve_model_preset(selection.description, request.tier, backend, request.placement, width).config;
            loop.report(effective);
            if (pair_receipt) effective.set("pair_mode", *pair_receipt);
            out << effective.dump() << '\n';
            return 0;
        }
        // A pair mode the shell resolved leaves its receipt on every path that goes on from here: as a member of
        // the effective configuration the shell prints, and as a `pair-mode {...}` line wherever another component
        // (a backend launcher, an engine's own inspection) writes the rest.
        const auto pair_receipt_line = [&] {
            if (pair_receipt) out << "pair-mode " << pair_receipt->dump() << '\n' << std::flush;
        };
        // --all-on / STRIX_ALL_ON=1: the resolver shared with the strix launcher; one line per lever, then the exports.
        std::optional<profile::all_on::Scope> all_on;
        if (request.all_on || profile::all_on::env_requested())
            all_on.emplace(profile::all_on::begin(&selection.description, request.tier, backend, request.all_on_band, out,
                                                  !request.print, selection.arguments));
        width.forward(selection.arguments);
        const bool external_cuda = backend == "cuda" && !(factory && factory->serves_cuda);
        if ((preset_requested || placement_requested || (external_depth && loop.reported())) && (!factory || external_cuda) && shell.launch) {
            // The native handoff carries the whole query (device count, placement) to the backend launcher, which
            // resolves it again; refuse here first so no launch starts for a form one engine does not execute.
            if (!request.print) profile::multi_device::admit(placement_for(backend), profile::multi_device::Executor::engine);
            startup_stage = {};
            // The launcher starts the plain worker (no --pair-mode reaches it): the receipt is written first.
            pair_receipt_line();
            return shell.launch(selection, request, out);
        }
        if (!factory) {
            error << "known family '" << selection.model.family << "' has no built shared serve adapter; legacy entry points remain separate\n";
            return 3;
        }
        if (external_cuda) throw std::invalid_argument("no CUDA launcher in this build");
        if (!request.vision.empty()) {
            if (std::ranges::find(selection.arguments, "--vision") != selection.arguments.end())
                throw std::invalid_argument("duplicate --vision");   // the model's local launch defaults already name one
            selection.arguments.insert(selection.arguments.end(), {"--vision", request.vision});
        }
        if (!request.topology.empty() && !request.print)
            selection.arguments.insert(selection.arguments.end(), {"--topology", request.topology});
        const auto engine_executor = (factory && factory->serves_tensor_pair)
            ? profile::multi_device::Executor::rank_engine
            : profile::multi_device::Executor::engine;
        std::optional<profile::PresetScope> scope;
        if (placement_requested && !preset_requested)
            profile::multi_device::admit(placement_for(backend), engine_executor);
        if (preset_requested) {
            if (!request.asset.empty()) {
                selection.arguments.insert(selection.arguments.begin(), request.asset);
                if (!factory->asset_option.empty())
                    selection.arguments.emplace(selection.arguments.begin(), factory->asset_option);
            }
            if (native) {
                if (!request.print) profile::multi_device::admit(placement_for(backend), engine_executor);
                profile::append_native_profile(selection.arguments, request.tier);
                if (request.print) {
                    pair_receipt_line();   // the engine prints its own configuration
                    selection.arguments.emplace_back("--print-effective-config");
                }
                scope.emplace(false);
            } else {
                const auto preset = profile::resolve_model_preset(selection.description, request.tier, backend, request.placement, width);
                // This process serves one worker: only `single` executes here (or a two-rank tensor/layer pair on a rank engine).
                if (!request.print) profile::multi_device::admit(preset.placement, engine_executor);
                preset.append_options(selection.arguments);
                if (request.print) {
                    auto effective = preset.config;
                    loop.report(effective);
                    if (pair_receipt) effective.set("pair_mode", *pair_receipt);
                    out << effective.dump() << '\n' << std::flush;
                    selection.arguments.emplace_back("--print-effective-config");
                }
                scope.emplace(true, preset.requested == profile::Name::quality);
            }
        }
        selection.sampler_options = validate_sampling_startup_environment(factory->sampling_default);
        // Typed, not re-spelled into the family arguments: an adapter with one backend ignores it, one that serves
        // several in process (serves_cuda) selects with it and refuses a backend it was not built with.
        selection.backend = request.backend;
        const PrefixIntermediateScope prefix_scope(request.prefix_intermediate_limit);
        factory->validate(selection);
        if(factory->early_exit) if(auto result=factory->early_exit(selection,out)) return *result;
        if (family_inspect) { factory->inspect(selection, out); return 0; }
        if (start_service) pair_receipt_line();
        if (start_service) startup_stage = "load";
        const auto serve_leader = [&](SessionService& service, bool owner_on_caller) {
            service.configure_listener(config);
            startup_stage = {};
            if (!shell.serve) { serve_session(config, service, owner_on_caller); return; }
            auto& runtime = service.runtime();
            const HttpHandler handler = [&](const HttpRequest& http_request, HttpResponseWriter& writer) {
                service.handle(http_request, writer);
            };
            try { shell.serve(config, handler, runtime); }
            catch (...) { service.failed(); runtime.shutdown(); service.shutdown(); throw; }
            runtime.shutdown(); service.shutdown(); service.stopped();
        };
        if (factory->create_scoped)
            return factory->create_scoped(selection, [&](SessionService& service) { serve_leader(service, true); });
        auto service = factory->create(selection);
        if (!service) throw std::runtime_error("factory returned no service");
        if (auto result=service->startup()) return *result;
        if (service->role() == ServiceRole::follower) {
            startup_stage = {};
            try { const int result=service->follow(); service->shutdown(); return result; }
            catch (...) { service->failed(); service->shutdown(); throw; }
        }
        serve_leader(*service, false);
        return 0;
    } catch (const std::invalid_argument& e) { return report_failure(e.what(), true); }
    catch (const std::exception& e) { return report_failure(e.what(), false); }
    catch (...) { return report_failure("service failure", false); }
}
int run(int argc, char** argv) {
    ServiceFactories factories;
    install_service_factories(factories);
    return run(argc, argv, factories, std::cout, std::cerr);
}
} // namespace strix::serve
