#include "strix/cli/cli.hpp"
#include "strix/cli/model_store.hpp"
#include "strix/core/parse_number.hpp"
#include "strix/build_info.hpp"
#include "strix/serve/replica_router.hpp"
#include "strix/pair/link_flags.hpp"
#include "strix/pair/mode.hpp"
#include "strix/profile/all_on.hpp"
#include "strix/serve/prefix_mark_options.hpp"
#include "strix/serve/router_options.hpp"
#include "strix/serve/serve_config.hpp"
#include "strix/serve/serve_config_options.hpp"
#include "strix/profile/loop.hpp"
#include "strix/profile/pair_mode.hpp"
#include "strix/profile/rot_lut.hpp"
#include "detail.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace strix::model {

std::span<const ModelBinding> bindings() noexcept {
    static constexpr ModelBinding catalog[] = {
#include "strix/model_bindings.inc"
    };
    return catalog;
}

std::span<const LaunchRoute> launch_routes() noexcept {
    static constexpr LaunchRoute routes[] = {
#include "strix/model_routes.inc"
    };
    return routes;
}

} // namespace strix::model

namespace strix::cli {
namespace {
constexpr std::string_view usage =
    "Usage: strix --version | version | doctor [--json] | devices [--json]\n"
    "       strix devices init [--output PATH]\n"
    "       strix support [--family F] [--backend B] [--state S] [--json]\n"
    "       strix models list [--installed] [--store-dir DIR] [--catalog FILE] [--json]\n"
    "       strix models verify MODEL [--profile NAME] [--store-dir DIR] [--catalog FILE] [--json]\n"
    "       strix models rm MODEL [--store-dir DIR] [--catalog FILE] [--json]\n"
    "       strix inspect MODEL [--json]\n"
    "       strix pull MODEL [--profile NAME] [--store-dir DIR] [--catalog FILE] [--dry-run|--plan] [--json]\n"
    "       strix plan MODEL --context N [--devices FILE] --json\n"
    "       strix run|serve [--model] MODEL [--profile exact|fast|quality|turbo] [--rot-lut auto|off|PATH] [--loop off|N|auto] [--loop-exit off|on] [--backend hip|cuda]\n"
    "             [--moe-topk off|N] [--moe-norm-scale none|eq4] (default native, none)\n"
    "             Qwen4 HIP can use 10, 12 or 16 routed experts with native MTP or -- --no-mtp\n"
    "             [--asset PATH] [--store-dir DIR] [--catalog FILE] [--store-profile NAME] [--device-count N] [--concurrency N] [--placement FORM]\n"
    "             (placement: single, replica, layers, tensor, speculation, hybrid_ep_tp, prefill_decode, ring)\n"
    "             [--topology FILE] [--rank R] [--placement-prompt-rows N] [--kv PRECISION] [--native-profile]\n"
    "             [--pair-mode auto|replica|split|disaggregate] (native HIP route of every family: the engine's\n"
    "              own ledger where it reads the option, the model's [multi_device] declaration otherwise)\n"
    "             Family pair options: --pair-form --pair-cut --pair-placement --pair-split-tail\n"
    "                                  --pair-receipt --pair-timing --pair-port --pair-mbps --pair-decode-batch\n"
    "             [--vision FILE] (image input: the model's projector file, passed to the engine as --vision FILE)\n"
    "             [--print-effective-config] [--dry-run] [-- ENGINE_ARGS]\n"
    "             (run also takes -p/--prompt TEXT)\n"
    "             (serve also takes --serve-config/--config FILE, --print-serve-config, --host/--bind H, --port P and --prefix-cache-intermediate-limit N)\n"
    "       strix serve MODEL [--replica URL ...] (2..64; auto-launches strix-router) [--pair|--cluster|--replicas] [--profile exact|fast|turbo] [--bind ADDRESS] [--port N]\n";

using Route = model::LaunchRoute;

[[noreturn]] void invalid(std::string reason) { throw std::invalid_argument(std::move(reason)); }

bool value_token(std::string_view value) { return !value.empty() && value.front() != '-'; }

bool has_serve_config_flag(const std::vector<std::string>& args) {
    for (std::size_t idx = 1; idx < args.size(); ++idx) {
        const std::string_view a = args[idx];
        if (a == "--") break;
        if (a == "--serve-config" || a.starts_with("--serve-config=") ||
            a == "--config" || a.starts_with("--config=") ||
            a == "--print-serve-config")
            return true;
    }
    return false;
}

std::vector<std::string> expand_serve_config(const std::vector<std::string>& args, Request& r) {
    // Normalize --config[=FILE] -> --serve-config[=FILE], --host -> --bind, and a leading positional
    // MODEL -> --model MODEL so CLI arguments always override keys from serve.toml.
    std::vector<std::string> normalized;
    normalized.reserve(args.size() + 1U);
    normalized.push_back(args.front());
    std::size_t idx = 1;
    if (idx < args.size() && value_token(args[idx])) {
        normalized.emplace_back("--model");
        normalized.push_back(args[idx++]);
    }
    for (; idx < args.size(); ++idx) {
        const std::string_view a = args[idx];
        if (a == "--") {
            normalized.insert(normalized.end(), args.begin() + static_cast<std::ptrdiff_t>(idx), args.end());
            break;
        }
        if (a == "--config") {
            normalized.emplace_back("--serve-config");
        } else if (a.starts_with("--config=")) {
            normalized.push_back("--serve-config=" + std::string(a.substr(9)));
        } else if (a == "--host") {
            normalized.emplace_back("--bind");
        } else {
            normalized.emplace_back(a);
        }
    }
    std::vector<const char*> argv;
    argv.reserve(normalized.size());
    for (const auto& s : normalized) argv.push_back(s.c_str());
    auto expanded = serve::config_file::expand(
        static_cast<int>(argv.size()), argv.data(), serve::config_file::kCliServeConfigOptions);
    r.print_serve_config = expanded.print;
    if (expanded.print) r.serve_config_effective = std::move(expanded.effective);
    return expanded.argv;
}

// --device-count / --placement as the shared multi-device query (CLI and server build the same one).
profile::multi_device::Query placement_query(const Request& req) {
    profile::multi_device::Query query;
    if (req.device_count) query.devices = req.device_count;
    if (req.concurrency) query.ready_requests = req.concurrency;
    query.prompt_rows = req.placement_prompt_rows;
    if (!req.placement.empty()) query.placement = profile::multi_device::parse_form(req.placement);
    profile::multi_device::configure_topology(query, req.topology,
        req.device_count ? std::optional(req.device_count) : std::nullopt, req.rank, req.args);
    query.asset = req.asset;
    return query;
}

std::uint32_t number(std::string_view value, std::string_view name, std::uint32_t lo, std::uint32_t hi) {
    const auto result = core::parse_number<std::uint32_t>(value);
    if (!result || *result < lo || *result > hi)
        invalid(std::string(name) + " requires an integer in " + std::to_string(lo) + ".." + std::to_string(hi));
    return *result;
}

bool alias(const model_registry::Entry& entry, std::string_view name) {
    return entry.id == name || entry.name == name;
}

const model_registry::Entry* find_model(const std::vector<model_registry::Entry>& entries, const std::string& name) {
    auto found = std::ranges::find_if(entries, [&](const auto& entry) { return alias(entry, name); });
    if (found == entries.end()) {
        const auto path = std::filesystem::path(name).lexically_normal();
        const auto filename = path.filename().empty() ? path.parent_path().filename() : path.filename();
        const auto base = filename.extension() == ".gguf" ? filename.stem().string() : filename.string();
        found = std::ranges::find_if(entries, [&](const auto& entry) { return alias(entry, base); });
    }
    return found == entries.end() ? nullptr : &*found;
}

const model_registry::Entry& model(const std::vector<model_registry::Entry>& entries, const std::string& name) {
    if (const auto* found = find_model(entries, name)) return *found;
    invalid("unknown model '" + name + "'; see strix models list");
}

std::string_view option(const std::vector<std::string>& args, std::string_view flag) {
    const auto it = std::ranges::find(args, flag);
    if (it == args.end() || it + 1 == args.end() || !value_token(*(it + 1)))
        invalid(std::string(flag) + " requires a value in engine arguments");
    if (std::find(it + 1, args.end(), flag) != args.end())
        invalid(std::string(flag) + " was given more than once");
    return *(it + 1);
}

void check_route(const Route& route, const std::vector<std::string>& args, std::uint32_t world) {
    if (route.pair == Route::positional) {
        if (args.size() < 3 || !pair::parse_rank(args[0]) || static_cast<unsigned>(*pair::parse_rank(args[0])) >= world ||
            !value_token(args[1]) || !value_token(args[2]))
            invalid("this route requires RANK (0 or 1), TRANSPORT and OUTPUT_DIR after the model asset");
    } else if (route.pair != Route::none) {
        if (route.pair == Route::world && option(args, "--world") != std::to_string(world))
            invalid("this pair route requires --world " + std::to_string(world));
        const auto rank = option(args, "--rank");
        const auto parsed = pair::parse_rank(rank);
        if (!parsed || static_cast<unsigned>(*parsed) >= world)
            invalid(world == 2 ? "--rank must be 0 or 1" : "--rank outside the declared topology");
        (void)option(args, "--transport");
    }
    if (route.rtx_assets) {
        (void)option(args, "--receipt");
        (void)option(args, "--import-state");
        if (std::ranges::find(args, "--serve") == args.end()) (void)option(args, "--ref");
    }
}

serve::Json entry_json(const model_registry::Entry& entry) {
    return serve::Json::Object{{"id", entry.id}, {"name", entry.name}, {"family", entry.family},
                               {"description", entry.description}};
}

std::string_view pull_action_name(model_store::PullAction action) noexcept {
    switch (action) {
    case model_store::PullAction::skip_verified: return "skip_verified";
    case model_store::PullAction::download: return "download";
    case model_store::PullAction::redownload_corrupt: return "redownload_corrupt";
    case model_store::PullAction::verify_manifest: return "verify_manifest";
    }
    return "download";
}

serve::Json pull_plan_json(const model_store::PullPlan& plan, bool dry_run,
                           std::string_view status, std::string_view message) {
    serve::Json steps = serve::Json::array();
    for (const auto& step : plan.steps) {
        steps.push(serve::Json::Object{
            {"order", static_cast<std::uint64_t>(step.order)},
            {"action", std::string(pull_action_name(step.action))},
            {"key", step.key},
            {"role", step.role},
            {"url", step.url},
            {"dest_path", step.dest_path.string()},
            {"part_path", step.part_path.string()},
            {"existing_part_bytes", step.existing_part_bytes},
            {"expected_size", step.expected_size},
            {"expected_sha256", step.expected_sha256},
            {"reason", step.reason},
        });
    }
    serve::Json result(serve::Json::Object{
        {"schema", "strix-pull-plan/v1"},
        {"status", std::string(status)},
        {"dry_run", dry_run},
        {"model_id", plan.model_id},
        {"model_name", plan.model_name},
        {"profile", plan.profile},
        {"model_dir", plan.model_dir.string()},
        {"already_complete", plan.already_complete},
        {"total_expected_bytes", plan.total_expected_bytes},
        {"download_bytes", plan.download_bytes},
        {"steps", std::move(steps)},
    });
    if (!message.empty()) result.set("message", std::string(message));
    return result;
}

std::string_view verify_state_name(model_store::VerifyState state) noexcept {
    switch (state) {
    case model_store::VerifyState::ok: return "ok";
    case model_store::VerifyState::missing: return "missing";
    case model_store::VerifyState::size_mismatch: return "size_mismatch";
    case model_store::VerifyState::hash_mismatch: return "hash_mismatch";
    case model_store::VerifyState::unverified: return "unverified";
    case model_store::VerifyState::io_error: return "io_error";
    }
    return "io_error";
}

std::filesystem::path effective_store_dir(const Request& req) {
    return req.store_dir.empty() ? model_store::default_store_dir() : std::filesystem::path(req.store_dir);
}

std::filesystem::path effective_catalog_path(const Request& req, const std::filesystem::path& data) {
    return req.catalog.empty() ? (data / "models/catalog.toml") : std::filesystem::path(req.catalog);
}

std::optional<model_store::Catalog> load_optional_catalog(const Request& req, const std::filesystem::path& data) {
    const auto path = effective_catalog_path(req, data);
    if (!req.catalog.empty()) return model_store::load_catalog(path);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return std::nullopt;
    return model_store::load_catalog(path);
}

const model_registry::Entry& resolve_launch_model(
    Request& req, const std::vector<model_registry::Entry>& entries, const std::filesystem::path& data,
    std::optional<model_store::Catalog>& cached_catalog, bool& catalog_loaded) {
    if (const auto* found = find_model(entries, req.model)) return *found;
    if (!catalog_loaded) {
        cached_catalog = load_optional_catalog(req, data);
        catalog_loaded = true;
    }
    if (cached_catalog) {
        if (const auto* cat_entry = cached_catalog->find(req.model)) {
            const auto found = std::ranges::find_if(entries, [&](const auto& entry) {
                return alias(entry, cat_entry->name) || alias(entry, cat_entry->id);
            });
            if (found != entries.end()) {
                req.model = found->name;
                return *found;
            }
        }
    }
    invalid("unknown model '" + req.model + "'; see strix models list");
}

int dispatch_models_store(const Request& req, const std::filesystem::path& data, std::ostream& out) {
    const auto store_dir = effective_store_dir(req);
    if (req.models_action == ModelsAction::list) {
        const auto catalog = load_optional_catalog(req, data);
        const auto installed = model_store::list_installed(store_dir, catalog ? &*catalog : nullptr);
        if (req.json) {
            serve::Json arr = serve::Json::array();
            for (const auto& item : installed) {
                arr.push(serve::Json::Object{
                    {"model_id", item.model_id},
                    {"model_name", item.model_name},
                    {"in_catalog", item.in_catalog},
                    {"file_count", static_cast<std::uint64_t>(item.file_count)},
                    {"total_bytes", item.total_bytes},
                    {"path", item.path.string()},
                });
            }
            out << arr.dump() << '\n';
            return 0;
        }
        if (installed.empty()) {
            out << "no models installed in " << store_dir.string() << '\n';
            return 0;
        }
        for (const auto& item : installed) {
            out << item.model_id << '\t'
                << (item.model_name.empty() ? "-" : item.model_name) << '\t'
                << item.file_count << " file(s)\t"
                << item.total_bytes << " bytes\t"
                << item.path.string() << '\n';
        }
        return 0;
    }
    if (req.models_action == ModelsAction::verify) {
        const auto catalog_path = effective_catalog_path(req, data);
        const auto catalog = model_store::load_catalog(catalog_path);
        const auto* entry = catalog.find(req.model);
        if (!entry) invalid("unknown model '" + req.model + "' in catalog " + catalog_path.string());
        const auto mv = model_store::verify_model(*entry, store_dir, req.pull_profile);
        if (!mv.error.empty()) invalid(mv.error);
        if (req.json) {
            serve::Json files = serve::Json::array();
            for (const auto& f : mv.files) {
                files.push(serve::Json::Object{
                    {"key", f.key},
                    {"relative_path", f.relative_path},
                    {"full_path", f.full_path.string()},
                    {"state", std::string(verify_state_name(f.state))},
                    {"expected_size", f.expected_size},
                    {"actual_size", f.actual_size},
                    {"expected_sha256", f.expected_sha256},
                    {"actual_sha256", f.actual_sha256},
                    {"message", f.message},
                });
            }
            serve::Json doc(serve::Json::Object{
                {"schema", "strix-model-verify/v1"},
                {"ok", mv.ok},
                {"model_id", mv.model_id},
                {"model_name", mv.model_name},
                {"model_dir", mv.model_dir.string()},
                {"files", std::move(files)},
            });
            out << doc.dump() << '\n';
            return mv.ok ? 0 : 1;
        }
        out << "model: " << mv.model_name << " (" << mv.model_id << ")\n"
            << "store: " << mv.model_dir.string() << '\n'
            << "status: " << (mv.ok ? "ok" : "failed") << '\n';
        for (const auto& f : mv.files) {
            out << "  [" << verify_state_name(f.state) << "] " << f.key << " (" << f.relative_path << ')';
            if (!f.message.empty()) out << ": " << f.message;
            out << '\n';
        }
        return mv.ok ? 0 : 1;
    }
    const auto catalog = load_optional_catalog(req, data);
    const bool removed = model_store::remove_model(req.model, store_dir, catalog ? &*catalog : nullptr);
    if (req.json) {
        serve::Json doc(serve::Json::Object{
            {"schema", "strix-model-rm/v1"},
            {"removed", removed},
            {"model", req.model},
            {"store_dir", store_dir.string()},
        });
        out << doc.dump() << '\n';
        return removed ? 0 : 1;
    }
    if (removed) out << "removed " << req.model << " from " << store_dir.string() << '\n';
    else out << "model '" << req.model << "' is not installed in " << store_dir.string() << '\n';
    return removed ? 0 : 1;
}

} // namespace

int dispatch_pull(const Request& req, const std::filesystem::path& data, std::ostream& out,
                  const model_store::DownloadFn& downloader) {
    const auto catalog_path = req.catalog.empty() ? (data / "models/catalog.toml") : std::filesystem::path(req.catalog);
    const auto catalog = model_store::load_catalog(catalog_path);
    const auto* entry = catalog.find(req.model);
    if (!entry) invalid("unknown model '" + req.model + "' in catalog " + catalog_path.string());
    const auto store_dir = req.store_dir.empty() ? model_store::default_store_dir() : std::filesystem::path(req.store_dir);
    const auto plan = model_store::build_pull_plan(*entry, store_dir, req.pull_profile);
    if (!plan.error.empty()) invalid(plan.error);

    std::string_view status = "planned";
    std::string message;
    int exit_code = 0;
    if (!req.dry_run) {
        if (plan.already_complete) {
            status = "already_complete";
        } else {
            const auto exec = model_store::execute_pull_plan(plan, downloader);
            if (exec.ok) {
                status = exec.already_complete ? "already_complete" : "completed";
                exit_code = 0;
            } else if (exec.backend_unavailable) {
                status = "download_backend_unavailable";
                message = exec.error;
                exit_code = 2;
            } else {
                status = "failed";
                message = exec.error;
                exit_code = 1;
            }
        }
    }

    if (req.json) {
        out << pull_plan_json(plan, req.dry_run, status, message).dump() << '\n';
        return exit_code;
    }

    out << "model: " << plan.model_name << " (" << plan.model_id << ")\n"
        << "profile: " << plan.profile << '\n'
        << "store: " << plan.model_dir.string() << '\n'
        << "status: " << (plan.already_complete ? "already_complete" : status) << '\n';
    for (const auto& step : plan.steps) {
        out << "  [" << step.order << "] " << pull_action_name(step.action) << ' ' << step.key
            << " (" << step.role << "): " << step.reason << '\n'
            << "      url:  " << (step.url.empty() ? "(none)" : step.url) << '\n'
            << "      dest: " << step.dest_path.string() << '\n';
        if (step.existing_part_bytes > 0) {
            out << "      part: " << step.part_path.string() << " (" << step.existing_part_bytes << " bytes)\n";
        }
        out << "      sha256: " << (step.expected_sha256.empty() ? "(unpinned; verify against SHA256SUMS)" : step.expected_sha256) << '\n';
        if (step.expected_size > 0) out << "      size: " << step.expected_size << " bytes\n";
    }
    if (!message.empty()) out << "note: " << message << '\n';
    return exit_code;
}

std::string_view platform_name(Platform platform) {
    switch (platform) {
    case Platform::linux_host: return "linux";
    case Platform::windows_host: return "windows";
    case Platform::macos_host: return "macos";
    case Platform::other: return "other";
    }
    return "other";
}

std::string support_row(const support::Row& row) {
    return row.family + '/' + row.backend + '/' + row.arch + '/' + row.os + '/' + row.function +
        " (" + row.format + ") [" + std::string(support::state_name(row.state)) + ']';
}

Request parse(const std::vector<std::string>& args) {
    Request r;
    if (args.empty()) return r;
    const auto& verb = args.front();
    std::size_t i = 1;
    if (verb == "--help" || verb == "-h" || verb == "help") r.verb = Verb::help;
    else if (verb == "--version" || verb == "version") r.verb = Verb::version;
    else if (verb == "doctor") r.verb = Verb::doctor;
    else if (verb == "support") r.verb = Verb::support;
    else if (verb == "devices") r.verb = Verb::devices;
    else if (verb == "models" && i < args.size()) {
        const auto& sub = args[i++];
        if (sub == "list") {
            r.verb = Verb::models;
            r.models_action = ModelsAction::list;
        } else if (sub == "verify") {
            r.verb = Verb::models;
            r.models_action = ModelsAction::verify;
        } else if (sub == "rm") {
            r.verb = Verb::models;
            r.models_action = ModelsAction::rm;
        } else {
            invalid("unknown command; see strix --help");
        }
    }
    else if (verb == "inspect") r.verb = Verb::inspect;
    else if (verb == "plan") r.verb = Verb::plan;
    else if (verb == "pull") r.verb = Verb::pull;
    else if (verb == "run") r.verb = Verb::run;
    else if (verb == "serve") r.verb = Verb::serve;
    else invalid("unknown command; see strix --help");

    const std::vector<std::string> expanded_serve_args =
        (r.verb == Verb::serve && has_serve_config_flag(args)) ? expand_serve_config(args, r) : std::vector<std::string>{};
    const auto& active_args = expanded_serve_args.empty() ? args : expanded_serve_args;

    const bool launch = r.verb == Verb::run || r.verb == Verb::serve;
    if (r.verb == Verb::devices && i < active_args.size() && active_args[i] == "init") {
        r.devices_init = true;
        ++i;
    }
    const bool allows_json = r.verb == Verb::doctor || r.verb == Verb::devices ||
        r.verb == Verb::models || r.verb == Verb::inspect || r.verb == Verb::plan ||
        r.verb == Verb::pull || r.verb == Verb::support;
    if (r.verb == Verb::serve) {
        if (i < active_args.size() && active_args[i] == "--model") {
            ++i;
            if (i == active_args.size() || !value_token(active_args[i])) invalid("serve requires MODEL");
            r.model = active_args[i++];
        } else if (i < active_args.size() && value_token(active_args[i])) {
            r.model = active_args[i++];
        }
    } else if (r.verb == Verb::run || r.verb == Verb::inspect || r.verb == Verb::plan || r.verb == Verb::pull ||
               (r.verb == Verb::models && r.models_action != ModelsAction::list)) {
        if (launch && i < active_args.size() && active_args[i] == "--model") ++i;
        if (i == active_args.size() || !value_token(active_args[i]))
            invalid((r.verb == Verb::models ? std::string("models ") + (r.models_action == ModelsAction::verify ? "verify" : "rm")
                                            : verb) + " requires MODEL");
        r.model = active_args[i++];
    }
    while (i < active_args.size()) {
        const auto& arg = active_args[i++];
        const auto value = [&]() -> const std::string& {
            if (i == active_args.size() || !value_token(active_args[i])) invalid(arg + " requires a value");
            return active_args[i++];
        };
        if (launch && arg == "--") {
            r.args.assign(active_args.begin() + static_cast<std::ptrdiff_t>(i), active_args.end());
            break;
        }
        if (r.verb == Verb::serve && arg == "--model" && r.model.empty()) r.model = value();
        else if (r.devices_init && arg == "--output" && r.devices.empty()) r.devices = value();
        else if (allows_json && !r.devices_init && arg == "--json" && !r.json) r.json = true;
        else if (r.verb == Verb::support && arg == "--family" && r.support_filter.family.empty())
            r.support_filter.family = value();
        else if (r.verb == Verb::support && arg == "--backend" && r.support_filter.backend.empty())
            r.support_filter.backend = value();
        else if (r.verb == Verb::support && arg == "--state" && !r.support_filter.state) {
            r.support_filter.state = support::parse_state(value());
            if (!r.support_filter.state) invalid("unknown support state");
        }
        else if (launch && arg == "--dry-run" && !r.dry_run) r.dry_run = true;
        else if (launch && (arg == "--print-effective-config" || arg == "--print-config") && !r.print_effective_config)
            r.print_effective_config = true;
        else if (launch && arg == "--native-profile" && !r.native_profile) r.native_profile = true;
        else if (launch && arg == "--all-on" && !r.all_on) r.all_on = true;
        else if (launch && arg == "--all-on-band" && r.all_on_band.empty()) r.all_on_band = value();
        else if (launch && r.moe_expansion.take(arg, value)) continue;
        else if (launch && arg == "--loop" && r.loop.empty()) {
            r.loop = value();
            (void)profile::loop::parse_value_text(r.loop);
        }
        else if (launch && arg == "--loop-exit" && r.loop_exit.empty()) {
            r.loop_exit = value();
            (void)profile::loop::parse_exit_text(r.loop_exit);
        }
        else if (launch && (arg == "--profile" || arg.starts_with("--profile=")) && !r.profile)
            r.profile = profile::parse_tier(arg == "--profile" ? std::string_view(value()) : std::string_view(arg).substr(10));
        else if (launch && session::kv_precision::take(arg, value, r.kv)) {}
        else if (launch && arg == "--asset" && r.asset.empty()) r.asset = value();
        else if (launch && arg == "--vision" && r.vision.empty()) r.vision = value();
        else if (r.verb == Verb::run && (arg == "-p" || arg == "--prompt" || arg.starts_with("--prompt="))) {
            if (!r.prompt.empty()) invalid("duplicate --prompt");
            if (arg.starts_with("--prompt=")) {
                const auto text = std::string_view(arg).substr(9);
                if (text.empty()) invalid("--prompt requires a value");
                r.prompt = std::string(text);
            } else {
                r.prompt = value();
            }
        }
        else if (launch && profile::rot_lut::option(arg)) profile::rot_lut::take(r.rot_lut, arg, value);
        else if (launch && pair::is_mode_option(arg)) {
            std::optional<pair::StartupMode> mode;
            if (!r.pair_mode.empty()) invalid("duplicate --pair-mode");
            pair::take_mode(mode, arg, value);
            r.pair_mode = pair::mode_name(*mode);
        }
        else if (launch && arg == "--topology" && r.topology.empty()) r.topology = value();
        else if (launch && arg == "--rank" && r.rank.empty()) {
            r.rank = value();
            if (!pair::parse_rank(r.rank)) invalid("--rank requires a nonnegative integer");
        }
        else if (launch && arg == "--backend" && r.backend.empty()) {
            r.backend = value();
            if (r.backend != "hip" && r.backend != "cuda") invalid("--backend requires hip or cuda");
        }
        else if (r.verb == Verb::serve && (arg == "--pair" || arg == "--cluster" || arg == "--replicas") && !r.pair) r.pair = true;
        else if (r.verb == Verb::serve && arg == "--replica") r.pair_replicas.push_back(value());
        else if (r.verb == Verb::serve && (arg == "--host" || arg == "--bind") && r.host.empty()) r.host = value();
        else if (r.verb == Verb::serve && arg == serve::kPrefixIntermediateOption && !r.prefix_intermediate_limit)
            r.prefix_intermediate_limit = serve::parse_prefix_intermediate_limit(value());
        else if (r.verb == Verb::serve && arg == "--port" && r.port.empty()) {
            r.port = value();
            (void)number(r.port, "--port", 1, 65535);
        } else if (launch && arg == "--device-count" && !r.device_count)
            r.device_count = number(value(), "--device-count", 1, 64);
        else if (launch && arg == "--concurrency" && !r.concurrency)
            r.concurrency = number(value(), "--concurrency", 1, 4096);
        else if (launch && arg == "--placement-prompt-rows" && !r.placement_prompt_rows)
            r.placement_prompt_rows = number(value(), "--placement-prompt-rows", 1, UINT32_MAX - 1U);
        else if (launch && arg == "--placement" && r.placement.empty()) {
            r.placement = value();
            if (!profile::multi_device::parse_form(r.placement))
                invalid("--placement requires single, replica, layers, tensor, speculation, hybrid_ep_tp, prefill_decode or ring");
        } else if (r.verb == Verb::serve && arg != "--placement" && serve::router_options::find(arg) &&
                   serve::router_options::find(arg)->forwarded) {
            // A strix-router option (strix/serve/router_options.hpp): only a replica-routed launch (--pair or 2+ --replica) accepts it.
            std::optional<std::string_view> inline_value;
            const auto* option = serve::router_options::find(arg, &inline_value);
            r.router_args.push_back(arg);
            if (option->takes_value && !inline_value) r.router_args.push_back(value());
        } else if (r.verb == Verb::plan && arg == "--devices" && r.devices.empty())
            r.devices = value();
        else if (r.verb == Verb::plan && arg == "--context" && !r.context)
            r.context = number(value(), "--context", 1, UINT32_MAX);
        else if (r.verb == Verb::pull && (arg == "--dry-run" || arg == "--plan") && !r.dry_run)
            r.dry_run = true;
        else if ((r.verb == Verb::pull || (r.verb == Verb::models && r.models_action == ModelsAction::verify)) &&
                 (arg == "--profile" || arg.starts_with("--profile=")) && r.pull_profile.empty()) {
            const std::string_view p = arg == "--profile" ? std::string_view(value()) : std::string_view(arg).substr(10);
            if (!value_token(p)) invalid("--profile requires a value");
            r.pull_profile = std::string(p);
        }
        else if (r.verb == Verb::models && r.models_action == ModelsAction::list && arg == "--installed" && !r.models_installed)
            r.models_installed = true;
        else if ((r.verb == Verb::pull || r.verb == Verb::models || launch) && arg == "--store-dir" && r.store_dir.empty())
            r.store_dir = value();
        else if ((r.verb == Verb::pull || r.verb == Verb::models || launch) && arg == "--catalog" && r.catalog.empty())
            r.catalog = value();
        else if (launch && (arg == "--store-profile" || arg.starts_with("--store-profile=")) && r.store_profile.empty()) {
            const std::string_view p = arg == "--store-profile" ? std::string_view(value()) : std::string_view(arg).substr(16);
            if (!value_token(p)) invalid("--store-profile requires a value");
            r.store_profile = std::string(p);
        }
        else invalid("unexpected argument '" + arg + "'; see strix --help");
    }
    if (r.verb == Verb::models && r.models_action == ModelsAction::list && !r.models_installed &&
        (!r.store_dir.empty() || !r.catalog.empty()))
        invalid("--store-dir and --catalog with 'models list' require --installed");
    if (launch) r.moe_expansion.extract(r.args);
    if (r.verb == Verb::serve && !r.print_serve_config && r.model.empty()) invalid("serve requires MODEL");
    if (r.verb == Verb::plan && (!r.context || !r.json)) invalid("plan requires --context N and --json");
    return r;
}

Command resolve(const Request& req, const std::vector<model_registry::Entry>& entries,
                const support::Matrix& matrix, const DoctorProbes& probes, const std::filesystem::path& bin,
                const ExecutableExists& exists, const model_description::ModelDescription* description) {
    const auto& entry = model(entries, req.model);
    const bool serving = req.verb == Verb::serve;
    const auto placement = placement_query(req);
    bool registered = false;
    bool supported = false, installed_refusal = false, refusal_has_row = false;
    std::string refusal;
    const auto os = platform_name(probes.platform());
    for (const auto& route : model::launch_routes()) {
        if (!route.matches(entry, serving, req.backend)) continue;
        registered = true;
        // A packaged binary alone does not qualify a GPU architecture.
        // Unknown architecture must fail closed, just as doctor() does.
        const auto architectures = probes.architectures(route.backend);
        // A row of a non-default compiled shape names its CUDA build by suffix (models/registry.toml cuda_binary_suffix).
        auto executable = bin / (std::string(route.binary) + (route.backend == "cuda" ? entry.cuda_binary_suffix : std::string()));
#if defined(_WIN32)
        executable += ".exe";
#endif
        const bool installed = exists(executable);
        const support::Row* best = nullptr;
        for (const auto& row : matrix.rows) {
            if (row.family == entry.family && row.backend == route.backend && row.os == os &&
                row.function == route.function &&
                std::ranges::find(architectures, row.arch) != architectures.end() &&
                (!best || row.state > best->state))
                best = &row;
        }
        if (!best || best->state < support::State::connected) {
            if (refusal.empty() || (installed && !installed_refusal) ||
                (installed == installed_refusal && best && !refusal_has_row)) {
                refusal = best ? "support matrix row " + support_row(*best) +
                    " is below connected" + (best->note.empty() ? "" : "; " + best->note) :
                    "no support matrix row for " + entry.family + '/' + std::string(route.backend) +
                    '/' + std::string(os) + '/' + std::string(route.function);
                installed_refusal = installed;
                refusal_has_row = best != nullptr;
            }
            continue;
        }
        supported = true;
        if (!installed) continue;
        const auto width = profile::moe_expansion::launch(req.moe_expansion, description, route.backend);
        auto rest = req.args;
        auto asset = req.asset.empty() ? req.model : req.asset;
        if (req.asset.empty() && alias(entry, asset)) {
            if (rest.empty() || !value_token(rest.front()))
                invalid("model '" + entry.name + "' requires an asset path as the first argument after -- (or run 'strix pull " +
                        entry.name + "')");
            asset = rest.front();
            rest.erase(rest.begin());
        }
        // Insert after the model asset and engine operands: positional pair
        // arguments keep their layout. The selected engine admits the format.
        if (req.kv.given()) {
            rest.emplace_back(session::kv_precision::kOption);
            rest.emplace_back(req.kv.native ? "native" : session::kv_precision::word(*req.kv.value));
        }
        const bool shell = route.kind == model::LaunchKind::service_shell;
        // --vision FILE: the engine's own option, once. strix-serve takes it as its shell option (below).
        if (!req.vision.empty()) {
            if (std::ranges::find(rest, "--vision") != rest.end()) invalid("duplicate --vision");
            if (!shell) rest.insert(rest.end(), {"--vision", req.vision});
        }
        // -p / --prompt TEXT: convenience run option forwarded as --prompt TEXT only on routes that
        // declare text-prompt support (TEXT_PROMPT in cmake/families/*.cmake).
        if (!req.prompt.empty()) {
            if (!route.text_prompt)
                invalid("route " + std::string(route.binary) + " (" + entry.family + "/" + std::string(route.backend) +
                        ") does not accept text -p/--prompt; pass token IDs via engine arguments after --");
            if (std::ranges::any_of(rest, [](std::string_view a) {
                    return a == "--prompt" || a == "-p" || a.starts_with("--prompt=");
                }))
                invalid("duplicate --prompt");
            rest.insert(rest.end(), {"--prompt", req.prompt});
        }
        // --pair-mode through the resolver strix-serve uses (strix/profile/pair_mode.hpp), so both launchers give
        // one outcome for every family: forwarded to an engine that reads the option, resolved from the model's
        // [multi_device] declaration otherwise (replica: the plain worker and a receipt; split and disaggregate:
        // the declared form in the placement query, admitted by the planner), or refused by name.
        std::optional<serve::Json> pair_receipt;
        std::optional<profile::multi_device::Query> pair_query;
        if (!req.pair_mode.empty()) {
            if (route.backend != "hip") invalid("--pair-mode requires the native HIP route");
            if (!req.placement.empty() || req.device_count > 1)
                invalid("--pair-mode selects placement; omit --placement and --device-count");
            const auto mode = pair::parse_mode(req.pair_mode);
            if (profile::engine_reads_pair_mode(entry.family)) rest.emplace_back(pair::mode_argument(mode));
            else if (std::ranges::any_of(rest, pair::is_mode_option)) invalid("duplicate --pair-mode");
            else {
                if (!description)
                    invalid("--pair-mode for family '" + entry.family + "' is resolved from its model description");
                pair_query = placement;
                pair_query->asset = asset;
                pair_receipt = profile::resolve_launcher_pair_mode(mode, {entry.family, entry.name}, *description,
                                                                   req.profile, *pair_query, "strix");
            }
        }
        if (!req.rank.empty()) {
            if (route.pair == Route::positional) rest.insert(rest.begin(), req.rank);
            else rest.insert(rest.end(), {"--rank", req.rank});
        }
        const auto world = placement.topology ? placement.topology->size() : 2U;
        if (!req.print_effective_config) {
            check_route(route, rest, world);
            if (world > 2 && route.pair != Route::none && !req.dry_run)
                invalid("this native route executes two ranks");
        }
        auto query = pair_query ? *pair_query : placement;
        query.asset = asset;
        // The rank's own pair launch is asked for with --device-count / --placement; a form --pair-mode wrote into
        // the query goes to the planner's admission like on strix-serve.
        const bool native_pair = !pair_query && route.kind == model::LaunchKind::pair_rank && query.devices == 2 &&
            (!query.placement || query.placement == profile::multi_device::Form::layers ||
             query.placement == profile::multi_device::Form::tensor ||
             query.placement == profile::multi_device::Form::ring);
        Command cmd{executable, {}};
        cmd.backend = std::string(route.backend);
        cmd.launch_kind = route.kind;
        // strix-serve resolves the option itself (same resolver) and writes the receipt; every other worker binary
        // starts unchanged and the launcher writes it.
        if (!shell) cmd.pair_mode = std::move(pair_receipt);
        if (shell) cmd.args.insert(cmd.args.end(), {"--model", entry.id});
        if (!route.model_flag.empty()) cmd.args.emplace_back(route.model_flag);
        cmd.args.push_back(std::move(asset));
        if (!route.serve_flag.empty()) cmd.args.emplace_back(route.serve_flag);
        if (!req.host.empty()) {
            cmd.args.emplace_back(route.host_flag);
            cmd.args.push_back(req.host);
        }
        if (!req.port.empty()) {
            cmd.args.emplace_back(route.port_flag);
            cmd.args.push_back(req.port);
        } else if (!route.leader_port.empty() && !req.print_effective_config && option(rest, "--rank") == "0" &&
                   std::ranges::find(rest, route.port_flag) == rest.end()) {
            cmd.args.emplace_back(route.port_flag);
            cmd.args.emplace_back(route.leader_port);
        }
        if (!req.topology.empty()) cmd.args.insert(cmd.args.end(), {"--topology", req.topology});
        if (!shell) cmd.args.insert(cmd.args.end(), rest.begin(), rest.end());
        width.forward(cmd.args);
        if (native_pair) {
            cmd.args.emplace_back("--pair-expected");
            if (query.placement) cmd.args.insert(cmd.args.end(), {"--pair-placement", req.placement});
            // Request facts become available in the rank; no shell decision can grant this form.
            query.placement.reset();
        }
        if (shell) {
            if (req.profile) cmd.args.insert(cmd.args.end(), {"--profile", std::string(profile::tier_word(*req.profile))});
            if (req.native_profile) cmd.args.emplace_back("--native-profile");
            if (req.device_count) cmd.args.insert(cmd.args.end(), {"--device-count", std::to_string(req.device_count)});
            if (req.concurrency) cmd.args.insert(cmd.args.end(), {"--concurrency", std::to_string(req.concurrency)});
            if (req.placement_prompt_rows)
                cmd.args.insert(cmd.args.end(), {"--placement-prompt-rows", std::to_string(*req.placement_prompt_rows)});
            if (!req.placement.empty()) cmd.args.insert(cmd.args.end(), {"--placement", req.placement});
            if (!req.pair_mode.empty()) cmd.args.emplace_back(pair::mode_argument(pair::parse_mode(req.pair_mode)));
            // strix-serve runs the same --loop resolver (strix/profile/loop.hpp) and states it in its own
            // effective configuration, so the shell receives the request unchanged.
            if (!req.loop.empty()) cmd.args.insert(cmd.args.end(), {"--loop", req.loop});
            if (!req.loop_exit.empty()) cmd.args.insert(cmd.args.end(), {"--loop-exit", req.loop_exit});
            if (!req.rot_lut.empty()) cmd.args.insert(cmd.args.end(), {"--rot-lut", req.rot_lut});
            if (!req.vision.empty()) cmd.args.insert(cmd.args.end(), {"--vision", req.vision});
            if (req.print_effective_config) cmd.args.emplace_back("--print-effective-config");
            cmd.args.emplace_back("--");
            cmd.args.insert(cmd.args.end(), rest.begin(), rest.end());
            return cmd;
        }
        const auto native_word = profile::native_profile_option(rest);
        const bool migrated = description && profile::uses_native_resolution(*description, route.backend, req.profile);
        cmd.native_resolution = req.native_profile || migrated ||
            (!req.profile && !req.print_effective_config && native_word.has_value());
        if (cmd.native_resolution) profile::append_native_profile(cmd.args, req.profile);
        if (description) {
            if (cmd.native_resolution || (!req.profile && !req.print_effective_config && !description->find("presets"))) {
                if (req.profile) query.tier = *req.profile;
                else if (native_word) {
                    try { query.tier = profile::parse_tier(*native_word); } catch (const std::invalid_argument&) {}   // the engine rejects it
                } else if (migrated) query.tier = profile::model_default_tier(*description);
                cmd.placement = profile::multi_device::resolve(*description, query);
            } else {
                cmd.preset = profile::resolve_model_preset(*description, req.profile, route.backend, query, width);
                const bool dense_cuda = entry.family == "qwen35" && route.backend == "cuda";
                // Dense cohort servers already use FAST and native KV. Keep decode defaults out of their argv.
                if (!serving || entry.family != "qwen35" || req.profile)
                    cmd.preset->append_options(cmd.args, dense_cuda ? "--preset-kv" : "--kv");
                cmd.placement = cmd.preset->placement;
            }
            if (native_pair) cmd.placement.reset();
        }
        if (req.print_effective_config) cmd.args.emplace_back("--print-effective-config");
        return cmd;
    }
    if (!registered) invalid("no registered " + std::string(serving ? "serve" : "run") + " route for family " + entry.family);
    if (installed_refusal || !supported) invalid(std::move(refusal));
    invalid("family " + entry.family + " has no matching executable next to strix in this package");
}

int launch(const Request& request, const std::vector<model_registry::Entry>& entries,
           const model_description::ModelDescription* description, const std::filesystem::path& bin,
           const std::filesystem::path& data, const DoctorProbes& probes, const ExecutableExists& exists,
           std::ostream& out) {
    auto req = request;
    std::optional<model_store::Catalog> catalog;
    bool catalog_loaded = false;
    const auto& entry = resolve_launch_model(req, entries, data, catalog, catalog_loaded);
    if (req.pair || !req.pair_replicas.empty()) {
        if (req.verb != Verb::serve) invalid("--replica requires serve");
        if (req.pair_replicas.size() < 2U || req.pair_replicas.size() > serve::ReplicaRouter::kMaxReplicas) {
            if (!req.pair && req.pair_replicas.size() == 1U)
                invalid("a single --replica is not supported; pass 2..64 --replica endpoints to launch strix-router, or omit --replica for direct single-node serving");
            invalid("--pair requires 2..64 --replica endpoints");
        }
        if (!req.rot_lut.empty() || !req.asset.empty() || !req.store_dir.empty() || !req.catalog.empty() ||
            !req.store_profile.empty() || !req.backend.empty() || !req.topology.empty() || !req.pair_mode.empty() ||
            !req.rank.empty() || req.native_profile || req.kv.given() || req.all_on ||
            !req.all_on_band.empty() || !req.loop.empty() || !req.loop_exit.empty() || req.moe_expansion.given() ||
            req.device_count > 1U || req.concurrency > 1U || req.placement_prompt_rows ||
            (!req.placement.empty() && req.placement != "replica") || req.prefix_intermediate_limit || !req.vision.empty())
            invalid("--pair routes to running workers. Specify engine options when launching the workers");
        // Router options (before or after `--`): one table with strix-router, which checks their values. An explicit
        // --placement replica is the router's admission of a model that declares the form without defaulting to it.
        auto router_args = req.router_args;
        if (!req.placement.empty()) router_args.insert(router_args.begin(), {"--placement", req.placement});
        const auto forwarded = serve::router_options::launcher_arguments(req.args);
        router_args.insert(router_args.end(), forwarded.begin(), forwarded.end());
        auto executable = bin / "strix-router";
#if defined(_WIN32)
        executable += ".exe";
#endif
        if (!exists(executable)) invalid("strix-router is required next to the serve executable");
        const auto host = req.host.empty() ? std::string("127.0.0.1") : req.host;
        const auto listen = host.find(':') != std::string::npos && !host.starts_with('[')
            ? "[" + host + "]" : host;
        // The router owns model/placement admission for both launchers and the direct router entry.
        Command command{std::move(executable), {"--pair", "--description", (data / entry.description).string(),
            "--listen", listen + ":" + (req.port.empty() ? "8090" : req.port)}};
        for (const auto& endpoint : req.pair_replicas)
            command.args.insert(command.args.end(), {"--replica", endpoint});
        if (req.profile) command.args.insert(command.args.end(), {"--profile", std::string(profile::tier_word(*req.profile))});
        const bool has_preset = std::ranges::any_of(router_args, [](const std::string& arg) {
            return arg == "--preset" || arg.starts_with("--preset=");
        });
        if (!has_preset)
            command.args.insert(command.args.end(), {"--preset", "optimal"});
        command.args.insert(command.args.end(), router_args.begin(), router_args.end());
        if (req.print_effective_config) command.args.emplace_back("--print-effective-config");
        if (!req.dry_run) return execute(command);
        out << command_line(command) << '\n';
        return 0;
    }
    if (!req.router_args.empty())
        invalid(req.router_args.front() + " is a strix-router option: it requires serve --replica URL --replica URL (or --pair)");
    const bool explicit_store = !req.store_dir.empty() || !req.catalog.empty() || !req.store_profile.empty();
    if (description && !explicit_store && req.asset.empty() && req.args.empty() && alias(entry, req.model)) {
        auto local = profile::load_model_launch_defaults(entry.name, req.verb == Verb::serve ? "serve" : "run");
        req.asset = std::move(local.asset);
        req.args = std::move(local.args);
        req.moe_expansion.inherit(req.args);
        if (req.backend.empty()) req.backend = std::move(local.backend);
    }
    const bool asset_from_args = !req.args.empty() && value_token(req.args.front());
    const bool skip_default_store_for_inspection =
        req.print_effective_config && !req.dry_run && !explicit_store;
    if (req.asset.empty() && alias(entry, req.model) && !asset_from_args && !skip_default_store_for_inspection) {
        const auto catalog_path = effective_catalog_path(req, data);
        if (!catalog_loaded) {
            catalog = load_optional_catalog(req, data);
            catalog_loaded = true;
        }
        if (!catalog) {
            if (explicit_store)
                invalid("model catalog not found at " + catalog_path.string() + "; pass --catalog FILE");
        } else {
            const auto* cat_entry = catalog->find(entry.name);
            if (!cat_entry) cat_entry = catalog->find(entry.id);
            if (cat_entry) {
                const auto store_dir = effective_store_dir(req);
                const auto resolved = model_store::resolve_alias(*catalog, cat_entry->name, store_dir, req.store_profile);
                if (resolved.ok) {
                    if (const auto* model_path = resolved.path_for_role("model"))
                        req.asset = model_path->string();
                } else if (explicit_store) {
                    invalid(resolved.error + "; run 'strix pull " + cat_entry->name + "' or pass --asset PATH");
                }
            } else if (explicit_store) {
                invalid("model '" + entry.name + "' is not in catalog " + catalog_path.string() + "; pass --asset PATH");
            }
        }
    }
    if (!req.pair_mode.empty() && req.asset.empty() && req.args.empty() && alias(entry, req.model))
        invalid("--pair-mode requires an engine asset");
    const auto width = profile::moe_expansion::launch(req.moe_expansion, description,
        req.backend.empty() ? "hip" : req.backend);
    auto query = placement_query(req);
    if (width.active() && (query.devices != 1U || !req.pair_mode.empty() ||
        !req.rank.empty() || (query.placement && *query.placement != profile::multi_device::Form::single)))
        invalid("--moe-topk expansion requires a single local target");
    if (query.topology && query.asset.empty()) {
        if (!alias(entry, req.model)) query.asset = req.model;
        else if (!req.args.empty() && value_token(req.args.front())) query.asset = req.args.front();
    }
    const bool n_rank_inspection = query.devices > 2;
    if (req.print_effective_config && !req.dry_run && description &&
        (n_rank_inspection || (req.asset.empty() && req.args.empty() && alias(entry, req.model)))) {
        if (req.native_profile) invalid("--native-profile inspection requires an engine asset");
        if (req.kv.given()) invalid("--kv inspection requires an engine asset");
        auto config = profile::resolve_model_preset(*description, req.profile, req.backend.empty() ? "hip" : req.backend,
                                                    query, width).config;
        profile::loop::launch(description, req.profile, req.loop, req.loop_exit).report(config);
        out << config.dump() << '\n';
        return 0;
    }
    // --loop / STRIX_LOOP: one decision with strix-serve (strix/profile/loop.hpp); printed with the effective config.
    const auto loop = profile::loop::launch(description, req.profile, req.loop, req.loop_exit);
    auto command = resolve(req, entries, support::load(data / "support/matrix.toml"), probes, bin, exists, description);
    const bool depth = profile::loop::binds_depth(entry.family, command.backend);
    profile::loop::admit(loop, depth);
    if (depth && loop.reported()) {
        if (req.verb == Verb::serve && req.profile == profile::Name::quality && !loop.changes_schedule())
            invalid("--profile quality requires a non-native --loop depth for HIP serving");
        if (std::ranges::find(command.args, "--loop") != command.args.end() ||
            std::ranges::find(command.args, "--loop-spec") != command.args.end())
            invalid("specify --loop before engine arguments; the launcher supplies --loop-spec");
        command.args.insert(command.args.end(), {"--loop", std::to_string(loop.passes),
                                                 "--loop-spec", (data / entry.description).string()});
    }
    profile::rot_lut::Scope rot_lut;
    if (!req.rot_lut.empty() && command.launch_kind != model::LaunchKind::service_shell) {
        if (req.dry_run) out << "# --rot-lut " << req.rot_lut << '\n';
        else {
            const auto& asset = !req.asset.empty() ? req.asset :
                alias(entry, req.model) && !req.args.empty() ? req.args.front() : req.model;
            rot_lut.apply(req.rot_lut, entry.family, asset, req.profile, description, req.args, out);
        }
    }
    if (command.preset) loop.report(command.preset->config);
    // A pair mode the launcher resolved leaves its receipt on every path, as strix-serve does: a member of the
    // effective configuration this launcher prints, else a `pair-mode {...}` line in front of what follows.
    const bool pair_member = command.pair_mode && command.preset && req.print_effective_config;
    if (pair_member) command.preset->config.set("pair_mode", *command.pair_mode);
    if (command.launch_kind == model::LaunchKind::service_shell)
        command.args.insert(command.args.begin(), {"--registry-root", data.string()});
    else if (command.launch_kind == model::LaunchKind::pair_rank)
        command.args.insert(command.args.end(), {"--pair-model", (data / entry.description).string()});
    // --all-on / STRIX_ALL_ON=1: the shared resolver prints one line per lever and, on a real launch, exports the levers.
    std::optional<profile::all_on::Scope> all_on;
    if (req.all_on || profile::all_on::env_requested())
        all_on.emplace(profile::all_on::begin(description, req.profile, command.backend.empty() ? req.backend : command.backend,
                                              req.all_on_band, out, !req.dry_run, command.args));
    if (command.preset && req.print_effective_config)
        out << command.preset->config.dump() << '\n' << std::flush;
    if (command.pair_mode && !pair_member)
        out << (req.dry_run ? "# pair-mode " : "pair-mode ") << command.pair_mode->dump() << '\n' << std::flush;
    if (req.dry_run) {
        if (req.prefix_intermediate_limit)
            out << "# " << serve::kPrefixIntermediateEnv << '=' << *req.prefix_intermediate_limit << '\n';
        // Inspection reports the placement and its executor; a command that cannot implement it is the worker command.
        if (command.placement) {
            const auto form = command.placement->form;
            out << "# placement: " << profile::multi_device::form_name(form) << " (" << command.placement->rule
                << ") ranks=" << command.placement->ranks << " executor="
                << profile::multi_device::executed_by(form) << '\n';
            if (profile::multi_device::executed_by(form) != "engine")
                out << "# worker command (this entry point cannot execute the placement):\n";
        }
        out << command_line(command) << '\n';
        return 0;
    }
    // Inspection (--print-effective-config: the engine prints and exits, --dry-run) reports any placement; a launch
    // executes one engine, so it is admitted only for the form one engine executes.
    if (command.placement && !req.print_effective_config)
        profile::multi_device::admit(*command.placement, profile::multi_device::Executor::engine);
    std::optional<profile::PresetScope> scope;
    if (command.native_resolution || command.preset) scope.emplace(!command.native_resolution, req.profile == profile::Name::quality);
    const serve::PrefixIntermediateScope prefix_scope(req.prefix_intermediate_limit);
    return execute(command);
}

int dispatch(const Request& req, const std::filesystem::path& bin, const std::filesystem::path& data,
             const DoctorProbes& probes, const ExecutableExists& exists, std::ostream& out) {
    switch (req.verb) {
    case Verb::help: out << usage; return 0;
    case Verb::version: out << build_info_json() << '\n'; return 0;
    case Verb::doctor: out << doctor(probes, support::load(data / "support/matrix.toml"), req.json); return 0;
    case Verb::support: {
        const auto matrix = support::load(data / "support/matrix.toml");
        const auto rows = support::query(matrix, req.support_filter);
        out << (req.json ? support::json(rows, matrix.consumers) : support::markdown(rows, matrix.consumers));
        return 0;
    }
    case Verb::devices: {
        if (req.devices_init) {
            out << init_devices(req.devices) << '\n';
            return 0;
        }
        const auto result = devices();
        out << (req.json ? result.dump() : result.dump_spaced()) << '\n';
        return 0;
    }
    case Verb::pull: return dispatch_pull(req, data, out);
    case Verb::models:
        if (req.models_installed || req.models_action != ModelsAction::list)
            return dispatch_models_store(req, data, out);
        break;
    case Verb::serve:
        if (req.print_serve_config) {
            out << req.serve_config_effective;
            return 0;
        }
        break;
    default: break;
    }
    const auto entries = model_registry::load((data / "models/registry.toml").string());
    if (req.verb == Verb::models) {
        serve::Json models = serve::Json::array();
        for (const auto& entry : entries) {
            if (req.json) models.push(entry_json(entry));
            else out << entry.name << "\t" << entry.family << '\n';
        }
        if (req.json) out << models.dump() << '\n';
        return 0;
    }
    if (req.verb == Verb::inspect || req.verb == Verb::plan) {
        const auto& entry = model(entries, req.model);
        if (req.verb == Verb::plan) {
            const auto result = plan(entry, req);
            out << result.dump() << '\n';
            return result.find("status")->as_string() == "planned" ? 0 : 2;
        }
        const auto description = (data / entry.description).lexically_normal();
        if (description.parent_path() != (data / "models").lexically_normal())
            invalid("registry description must be a file under models/");
        auto result = entry_json(entry);
        result.set("metadata", describe(entry, description));
        out << (req.json ? result.dump() : result.dump_spaced()) << '\n';
        return 0;
    }
    auto launch_req = req;
    std::optional<model_store::Catalog> catalog;
    bool catalog_loaded = false;
    const auto& entry = resolve_launch_model(launch_req, entries, data, catalog, catalog_loaded);
    const auto path = (data / entry.description).lexically_normal();
    if (path.parent_path() != (data / "models").lexically_normal())
        invalid("registry description must be a file under models/");
    const auto description = model_description::load(path.string());
    const auto* name = description.find("name");
    if (!name || std::get_if<std::string>(&name->data) == nullptr || std::get<std::string>(name->data) != entry.name)
        invalid("description name disagrees with the registry for " + entry.name);
    // The description always reaches launch: placement validation does not depend on preset argument injection.
    return launch(launch_req, entries, &description, bin, data, probes, exists, out);
}

} // namespace strix::cli
