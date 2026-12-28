#include "strix/profile/model_preset.hpp"
#include "strix/env_flags.hpp"
#include "strix/turbo.hpp"

#include <algorithm>
#include <cstdlib>
#include <tuple>
#include <type_traits>
#include <utility>

namespace strix::profile {
namespace {
using model_description::Value;
using serve::Json;

const Value::Table& table(const Value& v, std::string_view path) {
    if (const auto* result = std::get_if<Value::Table>(&v.data)) return *result;
    throw std::invalid_argument(std::string(path) + " must be a table");
}

std::string_view setting(const Value& v, std::string_view path) {
    if (const auto* result = std::get_if<std::string>(&v.data); result && !result->empty()) return *result;
    throw std::invalid_argument(std::string(path) + " must be a nonempty string");
}

void restore(const char* value) {
#ifdef _WIN32
    (void)_putenv_s(kPresetEnv, value ? value : "");
#else
    if (value) (void)::setenv(kPresetEnv, value, 1);
    else (void)::unsetenv(kPresetEnv);
#endif
}
} // namespace

Json description_json(const Value& value) {
    return std::visit([](const auto& field) -> Json {
        using T = std::decay_t<decltype(field)>;
        if constexpr (std::is_same_v<T, Value::Table>) {
            Json object = Json::object();
            for (const auto& [key, child] : field) object.set(key, description_json(child));
            return object;
        } else if constexpr (std::is_same_v<T, Value::Array>) {
            Json array = Json::array();
            for (const auto& child : field) array.push(description_json(child));
            return array;
        } else {
            return Json(field);
        }
    }, value.data);
}

std::string_view tier_word(Name tier) { return tier == Name::standard ? "exact" : name(tier); }

Name parse_tier(std::string_view tier) {
    if (tier == "exact" || tier == "fast" || tier == "turbo") return parse(tier);
    // quality: a base tier (presets.quality.levers, exact or fast) plus the model's loop depth (strix/profile/loop.hpp).
    if (tier == "quality") return Name::quality;
    throw std::invalid_argument("--profile requires exact, fast, quality or turbo (got '" + std::string(tier) + "')");
}

Name model_default_tier(const model_description::ModelDescription& description) {
    const auto* presets = description.find("presets");
    if (!presets) return Name::standard;
    (void)table(*presets, "presets");
    const auto* fallback = description.find("presets.default");
    if (!fallback) throw std::invalid_argument("missing presets.default");
    const auto tier = parse_tier(setting(*fallback, "presets.default"));
    if (tier == Name::turbo) throw std::invalid_argument("presets.default cannot select turbo");
    if (tier == Name::quality) throw std::invalid_argument("presets.default cannot select quality");
    return tier;
}

bool uses_native_resolution(const model_description::ModelDescription& description,
                            std::string_view backend, std::optional<Name> requested) {
    const auto key = "presets.native_resolution." + std::string(backend);
    const auto* migration = description.find(key);
    if (!migration) return false;
    const auto* choices = std::get_if<Value::Array>(&migration->data);
    if (!choices) throw std::invalid_argument(key + " must be an array of tiers");
    const auto selection = requested ? tier_word(*requested) : "implicit";
    bool selected = false;
    for (const auto& item : *choices) {
        const auto word = setting(item, key);
        if (word != "implicit") (void)parse_tier(word);
        selected |= word == selection;
    }
    return selected;
}

std::optional<std::string_view> native_profile_option(const std::vector<std::string>& args) {
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i].starts_with("--profile=")) return std::string_view(args[i]).substr(10);
        if (args[i] == "--profile") return i + 1 < args.size() ? std::string_view(args[i + 1]) : std::string_view{};
    }
    return std::nullopt;
}

ModelPreset resolve_model_preset(const model_description::ModelDescription& description, std::optional<Name> request,
                                 std::string_view backend, const multi_device::Query& placement,
                                 const moe_expansion::Decision& width) {
    const auto* presets = description.find("presets");
    const auto default_context = model_description::default_context(description);
    const auto requested = request.value_or(model_default_tier(description));
    // Resolve the expanded arm and its explicit native-width control on
    // the same base. A bare quality request still needs a declared preset.
    const bool width_only = requested == Name::quality && width.bound && width.request.numeric() &&
                            !description.find("presets.quality");
    auto column = width_only ? Name::standard : requested;
    const std::string path = "presets." + std::string(tier_word(column));
    std::string kv = "resolver";
    std::string weights_pack;  // a calibrated pack resident beside the model (TURBO only)
    std::string weights_groups, weights_keep_layers;  // the qualified selection inside that pack
    std::string model_file, model_pack;  // a whole TURBO model file beside the model and its declared pack id
    std::string loop;          // presets.quality.loop: the depth cell of the quality profile
    if (requested == Name::quality && (!presets || !description.find(path)))
        throw std::invalid_argument("the model declares no quality profile (" + path + ")");
    if (requested == Name::quality && !width_only && !description.find("loop"))
        throw std::invalid_argument("the quality profile requires a [loop] section");
    if (presets) {
        const auto* selected = description.find(path);
        if (!selected) throw std::invalid_argument("missing " + path);
        const auto read = [&](const Value& value, std::string_view field, bool base) {
            for (const auto& [key, item] : table(value, field)) {
                if (key == "levers") column = parse_tier(setting(item, std::string(field) + ".levers"));
                else if (key == "kv") kv = setting(item, std::string(field) + ".kv");
                else if (key == "weights_pack") weights_pack = setting(item, std::string(field) + ".weights_pack");
                else if (key == "weights_groups") weights_groups = setting(item, std::string(field) + ".weights_groups");
                else if (key == "weights_keep_layers")
                    weights_keep_layers = setting(item, std::string(field) + ".weights_keep_layers");
                // A whole model file is per backend: only the engine of that backend reads the projected option.
                else if (!base && key == "model_file") model_file = setting(item, std::string(field) + ".model_file");
                else if (!base && key == "model_pack") model_pack = setting(item, std::string(field) + ".model_pack");
                else if (key == "loop" && requested == Name::quality) loop = setting(item, std::string(field) + ".loop");
                else if (base && (key == "hip" || key == "cuda")) (void)table(item, key);
                else throw std::invalid_argument("unknown preset field: " + std::string(field) + "." + key);
            }
        };
        read(*selected, path, true);
        if (!backend.empty()) {
            const auto field = path + "." + std::string(backend);
            if (const auto* over = description.find(field)) read(*over, field, false);
        }
    }
    if (requested == Name::quality && column != Name::standard && column != Name::fast)
        throw std::invalid_argument(path + ".levers must be exact or fast");
    if (requested != Name::quality && column == Name::quality)
        throw std::invalid_argument(path + ".levers cannot select quality");
    if ((requested == Name::standard && column != Name::standard) ||
        (requested != Name::turbo && column == Name::turbo) ||
        (requested != Name::turbo && kv == "fp8"))
        throw std::invalid_argument(path + " selects a higher tier");
    if (kv != "resolver" && kv != "native" && kv != "fp8")
        throw std::invalid_argument(path + ".kv must be resolver, native or fp8");
    if (!weights_pack.empty() && (requested != Name::turbo || weights_pack.find_first_of("/\\") != std::string::npos))
        throw std::invalid_argument(path + ".weights_pack is a file name beside the model, in the turbo preset only");
    if (!model_file.empty() && (requested != Name::turbo || model_file.find_first_of("/\\") != std::string::npos))
        throw std::invalid_argument(path + ".model_file is a file name beside the model, in a turbo backend table only");
    if (model_file.empty() != model_pack.empty())
        throw std::invalid_argument(path + ".model_file and .model_pack go together");
    if (!model_file.empty() && !weights_pack.empty())
        throw std::invalid_argument(path + ".model_file and .weights_pack are exclusive");
    for (const auto& [name, value] : {std::pair<std::string_view, const std::string&>{"weights_groups", weights_groups},
                                      {"weights_keep_layers", weights_keep_layers}}) {
        if (value.empty()) continue;
        if (weights_pack.empty())
            throw std::invalid_argument(path + "." + std::string(name) + " selects inside weights_pack and needs one");
        if (value.find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789,-") != std::string::npos)
            throw std::invalid_argument(path + "." + std::string(name) + " must be a comma list (got '" + value + "')");
    }

    Json storage_policy = Json::Object{{"policy", kv}};
    if (const auto* storage = description.find("presets.native_kv"))
        storage_policy.set("native", setting(*storage, "presets.native_kv"));
    Json config = Json::Object{{"profile", tier_word(requested)}, {"backend", backend},
        {"levers", Json::Object{{"column", tier_word(column)}, {"admission", "qualified-by-engine"}}},
        {"kv", std::move(storage_policy)}};
    const ProfileContract contract{requested, column, ProfileContract::Depth::native, width.active()};
    config.set("profile_requested", contract.requested_word());
    config.set("arithmetic_base", contract.base_word());
    if (requested == Name::quality || width.active()) config.set("quality", serve::parse_json(contract.quality_json()));
    if (const auto* name = description.find("name")) config.set("model", description_json(*name));
    if (const auto* reference = description.find("presets.reference"))
        config.set("reference", setting(*reference, "presets.reference"));
    config.set("drafter", Json());
    for (const auto* field : {"weights", "drafter", "fusion", "schedule"}) {
        if (const auto* value = description.find(field)) config.set(field, description_json(*value));
    }
    auto query = placement;
    query.tier = requested == Name::quality ? column : requested;   // quality places like its base tier
    const auto policy = multi_device::parse_policy(description);
    auto decision = multi_device::resolve(description, policy, query);
    config.set("multi_device", decision.json(policy, query));
    if (!weights_pack.empty()) config.set("weights_pack", weights_pack);
    if (!weights_groups.empty()) config.set("weights_groups", weights_groups);
    if (!model_file.empty()) config.set("model_file", Json::Object{{"file", model_file}, {"pack", model_pack}});
    if (!weights_keep_layers.empty()) config.set("weights_keep_layers", weights_keep_layers);
    if (requested == Name::quality && !width_only) config.set("loop", loop.empty() ? "auto" : loop);
    if (default_context) config.set("default_context", Json(*default_context));
    width.report(config);
    return {requested, column, std::move(kv), std::move(config), std::move(decision), std::move(weights_pack),
            std::move(loop), std::move(weights_groups), std::move(weights_keep_layers), std::move(model_file),
            std::move(model_pack), default_context};
}

ModelPreset resolve_replica_router(const model_description::ModelDescription& description, std::optional<Name> tier,
                                   std::uint32_t replicas, bool explicit_replica) {
    multi_device::Query query;
    query.devices = replicas;
    query.ready_requests = replicas;  // a router in front of N endpoints exists to keep N requests in flight
    if (explicit_replica) query.placement = multi_device::Form::replica;
    auto preset = resolve_model_preset(description, tier, {}, query);
    if (preset.placement.form != multi_device::Form::replica)
        throw std::invalid_argument("model does not resolve the replica form for " + std::to_string(replicas) +
                                    " replicas (" + std::string(multi_device::form_name(preset.placement.form)) + ", " +
                                    preset.placement.rule + ": " + preset.placement.reason + ")");
    multi_device::admit(preset.placement, multi_device::Executor::router);
    return preset;
}

ModelLaunch load_model_launch(const std::filesystem::path& directory, std::string_view model, std::string_view verb) {
    if (model.empty() || model == "." || model == ".." ||
        model.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") != std::string_view::npos)
        throw std::invalid_argument("invalid model name for launch configuration");
    const auto path = directory / "launch" / (std::string(model) + ".toml");
    if (!std::filesystem::exists(path)) return {};
    const auto config = model_description::load(path.string());
    const auto* section = config.find(verb);
    if (!section) return {};
    ModelLaunch result;
    for (const auto& [key, item] : table(*section, verb)) {
        if (key == "asset") result.asset = setting(item, "asset");
        else if (key == "backend") {
            result.backend = setting(item, "backend");
            if (result.backend != "hip" && result.backend != "cuda")
                throw std::invalid_argument("launch backend requires hip or cuda");
        } else if (key == "args") {
            const auto* list = std::get_if<Value::Array>(&item.data);
            if (!list) throw std::invalid_argument("launch args must be an array of strings");
            for (const auto& arg : *list) {
                const auto* s = std::get_if<std::string>(&arg.data);
                if (!s) throw std::invalid_argument("launch args must be an array of strings");
                result.args.push_back(*s);
            }
        } else throw std::invalid_argument("unknown launch field: " + key);
    }
    if (result.asset.empty()) throw std::invalid_argument(path.string() + " requires an asset");
    return result;
}

namespace {
std::vector<std::filesystem::path> launch_config_directories() {
    std::vector<std::filesystem::path> dirs;
    dirs.emplace_back(".");
    const auto nonempty_env = [](const char* name) -> std::string {
        const char* value = strix::envcfg::lookup_unrecorded(name);
        return value && value[0] != '\0' ? std::string(value) : std::string();
    };
#ifdef _WIN32
    if (const auto appdata = nonempty_env("APPDATA"); !appdata.empty())
        dirs.push_back(std::filesystem::path(appdata) / "strix");
    if (const auto program_data = nonempty_env("ProgramData"); !program_data.empty())
        dirs.push_back(std::filesystem::path(program_data) / "Strix");
#else
    if (const auto xdg = nonempty_env("XDG_CONFIG_HOME"); !xdg.empty())
        dirs.push_back(std::filesystem::path(xdg) / "strix");
    else if (const auto home = nonempty_env("HOME"); !home.empty())
        dirs.push_back(std::filesystem::path(home) / ".config" / "strix");
#endif
    return dirs;
}
} // namespace

ModelLaunch load_model_launch_defaults(std::string_view model, std::string_view verb) {
    for (const auto& dir : launch_config_directories()) {
        if (auto found = load_model_launch(dir, model, verb); !found.asset.empty()) return found;
    }
    return {};
}

void ModelPreset::append_options(std::vector<std::string>& args, std::string_view kv_option) const {
    const auto has = [&args](std::string_view option) {
        return std::ranges::any_of(args, [option](std::string_view arg) {
            return arg == option || (arg.starts_with(option) && arg.substr(option.size()).starts_with('='));
        });
    };
    if (has("--profile")) throw std::invalid_argument("specify --profile before engine arguments");
    // Legacy attention switches still select the TURBO preset. The engine's
    // KV resolver admits --kv for its native format and the effective tier.
    if (requested != Name::turbo && levers != Name::standard &&
        (has("--prefill-attn8") || has("--decode-attn8")))
        throw std::invalid_argument("KV attention overrides require the turbo preset");
    args.emplace_back("--profile");
    args.emplace_back(tier_word(levers));
    if (kv != "resolver" && !has("--kv") && !has("--prefill-attn8") && !has("--decode-attn8")) {
        args.emplace_back(kv_option);
        args.push_back(kv);
    }
    // The preset's resident pack is a default, not a request: any explicit weight source, width or pack wins, and the
    // engine keeps native weights (with a note) when the file is absent.
    if (requested == Name::turbo && !weights_pack.empty() && !has(turbo::kWeightsOption) &&
        !has(turbo::kBitsOption) && !has(turbo::kPackOption) && !has(turbo::kProfilePackOption)) {
        args.emplace_back(turbo::kProfilePackOption);
        args.push_back(weights_pack);
        // The pack's qualified selection travels with it (the engine's onfly sub-switches, strix/onfly_i4.hpp); a
        // switch the request already sets (option or environment) wins, as for the pack itself.
        for (const auto& [option, env, value] :
             {std::tuple<std::string_view, const char*, const std::string&>{"--turbo-onfly-groups",
                                                                             "STRIX_TURBO_ONFLY_GROUPS", weights_groups},
              {"--turbo-onfly-keep-layers", "STRIX_TURBO_ONFLY_KEEP_LAYERS", weights_keep_layers}}) {
            const char* set = strix::envcfg::lookup_unrecorded(env);
            if (value.empty() || has(option) || (set && *set)) continue;
            args.emplace_back(option);
            args.push_back(value);
        }
    }
    // The preset's TURBO model file is a default in the same way: an explicit weight request keeps the given model.
    if (requested == Name::turbo && !model_file.empty() && envcfg::flag(turbo::kPresetModelSwitch, true) &&
        !has(turbo::kWeightsOption) && !has(turbo::kBitsOption) &&
        !has(turbo::kPackOption) && !has(turbo::kProfilePackOption) && !has(turbo::kProfileModelOption) &&
        !has(turbo::kProfileModelPackOption)) {
        args.emplace_back(turbo::kProfileModelOption);
        args.push_back(model_file);
        args.emplace_back(turbo::kProfileModelPackOption);
        args.push_back(model_pack);
    }
}

void append_native_profile(std::vector<std::string>& args, std::optional<Name> requested) {
    if (!requested) return;
    // The launcher's quality tier is a base tier plus the loop depth; it never reaches a native resolver, whose own
    // columns may carry other meanings under the same word.
    if (*requested == Name::quality)
        throw std::invalid_argument("--profile quality is resolved by the model preset; this route resolves natively");
    if (std::ranges::any_of(args, [](std::string_view arg) { return arg == "--profile" || arg.starts_with("--profile="); }))
        throw std::invalid_argument("specify --profile once");
    args.emplace_back("--profile");
    args.emplace_back(tier_word(*requested));
}

PresetScope::PresetScope(bool enabled, bool quality) {
    if (const char* value = environment({}, kPresetEnv)) previous_ = value;
    if (!export_environment(kPresetEnv, enabled ? (quality ? "quality" : "1") : "0"))
        throw std::runtime_error("cannot set model preset admission");
}

PresetScope::~PresetScope() { restore(previous_ ? previous_->c_str() : nullptr); }
} // namespace strix::profile
