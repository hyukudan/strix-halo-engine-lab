#include "detail.hpp"

#include <cstdio>

#include "strix/deploy/memory_plan.hpp"
#include "strix/deploy/route.hpp"
#include "strix/device/intel_enumerator.hpp"

namespace strix::cli {
namespace {
using serve::Json;
using model_description::Value;

Json strings_json(const std::vector<std::string>& values) {
    Json result = Json::array();
    for (const auto& value : values) result.push(value);
    return result;
}

Json planning_budget(const device::Descriptor& descriptor, const deploy::PlannedDevice& plan) {
    auto budget = serve::parse_json(plan.budget.json());
    budget.set("planned", descriptor.planned);
    budget.set("arch", plan.facts.gfx_target);
    budget.set("unified", plan.facts.unified);
    budget.set("installed_bytes", plan.budget.installed_bytes);
    budget.set("operator_device_bytes", plan.budget.operator_device_bytes);
    return budget;
}
} // namespace

Json describe(const model_registry::Entry& entry, const std::filesystem::path& path) {
    auto description = model_description::load(path.string());
    const auto* name = description.find("name");
    const auto* parsed_name = name ? std::get_if<std::string>(&name->data) : nullptr;
    if (!parsed_name || *parsed_name != entry.name)
        throw std::invalid_argument("description name disagrees with the registry for " + entry.name);
    validate_description(entry, description);
    return profile::description_json(Value{std::move(description.fields)});
}

std::string devices_toml(const std::vector<device::Visible>& detected) {
    if (detected.empty()) throw std::invalid_argument("devices init: no GPUs detected");
    std::string text = "schema = \"strix-devices-v1\"\n";
    std::size_t index = 0;
    for (const auto& gpu : detected) {
        text += "\n[devices.gpu" + std::to_string(index++) + "]\nkind = \"gpu\"\n";
        const auto field = [&](const char* key, std::string_view value) {
            if (!value.empty()) text += std::string(key) + " = " + Json(std::string(value)).dump() + "\n";
        };
        field("vendor", device::vendor_name(gpu.vendor));
        field("uuid", gpu.uuid);
        field("pci", gpu.pci);
        field("name", gpu.name);
        field("arch", gpu.arch);
        if (gpu.memory_bytes) text += "memory_bytes = " + std::to_string(gpu.memory_bytes) + "\n";
        text += "roles = [\"decode\", \"prefill\", \"replica\"]\n";
    }
    (void)device::parse_declaration(text);
    return text;
}

std::string init_devices(std::string path) {
    if (path.empty()) path = device::read_environment().devices_path;
    if (path.empty()) path = device::default_devices_path();
    if (path.empty()) throw std::invalid_argument("devices init: specify --output PATH");
    std::vector<device::Visible> detected;
    for (const auto& fact : deploy::probe_devices()) {
        auto& gpu = detected.emplace_back();
        gpu.pci = std::filesystem::canonical(fact.drm_device).filename().string();
        gpu.arch = fact.gfx_target;
        gpu.memory_bytes = fact.mem_total_bytes;
    }
    for (const auto& listing : {device::query_nvidia_smi(), device::query_xpu_smi()})
        if (listing) detected.insert(detected.end(), listing->begin(), listing->end());
    const auto text = devices_toml(detected);
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    auto* file = std::fopen(path.c_str(), "wbx");
    if (!file) throw std::runtime_error("devices init: cannot create " + path + " (existing files are preserved)");
    const auto written = std::fwrite(text.data(), 1, text.size(), file);
    if (std::fclose(file) != 0 || written != text.size())
        throw std::runtime_error("devices init: write failed for " + path);
    return path;
}

Json devices() {
    const auto path = device::read_environment().devices_path;
    Json declared = Json::array();
    if (!path.empty()) {
        const auto declaration = device::load_declaration(path);
        const auto* host = device::host_unit(declaration);
        for (const auto& entry : declaration.devices) {
            Json row = Json::Object{{"id", entry.id}, {"kind", device::kind_name(entry.kind)},
                {"vendor", entry.kind == device::Kind::cpu ? Json() : Json(device::vendor_name(entry.vendor))},
                {"name", entry.name}, {"arch", entry.arch}, {"pci", entry.pci}, {"uuid", entry.uuid},
                {"memory_bytes", entry.memory_bytes}, {"roles", strings_json(entry.roles)}, {"profile", entry.profile},
                {"excluded", entry.excluded}, {"reason", entry.reason}, {"planned", entry.planned},
                {"count", static_cast<std::uint64_t>(entry.count)}};
            if (entry.kind == device::Kind::gpu && !entry.excluded)
                row.set("budget", planning_budget(entry, deploy::plan_device(entry, host)));
            declared.push(std::move(row));
        }
    }

    Json discovered = Json::array();
    for (const auto& fact : deploy::probe_devices()) {
        discovered.push(Json::Object{{"vendor", "amd"}, {"arch", fact.gfx_target},
            {"memory_bytes", fact.mem_total_bytes}, {"source", fact.source}});
    }
    for (const auto& listing : {device::query_nvidia_smi(), device::query_xpu_smi()}) {
        if (!listing) continue;
        for (const auto& visible : *listing) {
            discovered.push(Json::Object{{"vendor", device::vendor_name(visible.vendor)}, {"name", visible.name},
                {"arch", visible.arch}, {"pci", visible.pci}, {"uuid", visible.uuid},
                {"memory_bytes", visible.memory_bytes}});
        }
    }
    return Json::Object{{"schema", "strix-cli-devices-v1"}, {"declaration", path},
        {"declared", declared}, {"discovered", discovered}};
}

Json plan(const model_registry::Entry& entry, const Request& request) {
    Json budgets = Json::array();
    device::Declaration declaration;
    if (!request.devices.empty()) declaration = device::load_declaration(request.devices);
    const auto* host = device::host_unit(declaration);
    std::vector<deploy::DeviceFacts> facts;
    std::vector<const device::Descriptor*> active;
    for (const auto& descriptor : declaration.devices) {
        if (descriptor.kind != device::Kind::gpu || descriptor.excluded) continue;
        active.push_back(&descriptor);
        const auto planned = deploy::plan_device(descriptor, host);
        budgets.push(planning_budget(descriptor, planned));
        if (descriptor.count > 256U - facts.size())
            throw std::invalid_argument("declared inventory exceeds 256 devices");
        facts.insert(facts.end(), descriptor.count, planned.facts);
    }
    Json output = Json::Object{{"schema", "strix-cli-plan-v1"}, {"kind", "plan"}, {"measurement", false},
        {"model", entry.name}, {"context", static_cast<std::uint64_t>(request.context)},
        {"status", "refused"}, {"device_budgets", budgets}};
    deploy::Spec spec;
    spec.context = request.context;
    const auto* binding = deployment_binding(entry.family, entry.name);
    const bool specification_only = binding && binding->specification_only;
    if (specification_only) {
        output.set("planning_source", "model-specification");
        output.set("execution", false);
    }
    const auto* fits_reason = specification_only ? "fits the declared planning ceilings; execution is pending"
        : "fits the declared planning ceilings; runtime admission still required";
    const auto record = [&](const deploy::Plan& planned) {
        output.set("deployment", serve::parse_json(planned.to_json()));
        output.set("status", planned.refused ? "refused" : "planned");
        output.set("reason", planned.refused ? planned.refusal : fits_reason);
    };
    if (!binding) {
        output.set("reason", "no asset-only deployment provider is bound for family " + entry.family);
    } else if (!specification_only && (request.model == entry.id || request.model == entry.name)) {
        output.set("reason", "supply the registered model asset path to read its weight headers");
    } else if (facts.empty()) {
        output.set("reason", "supply a --devices declaration with device memory budgets");
    } else {
        const auto provider = binding->footprints(request.model);
        std::vector<device::Link> pair_links;
        if (binding->route || specification_only) {
            if (active.size() == 1 && active[0]->count == 2 && !active[0]->interconnect.empty()) {
                spec.link = active[0]->interconnect;
            } else if (active.size() == 2 && facts.size() == 2) {
                pair_links = deploy::planning_links(spec, declaration, active[0]->id, active[1]->id);
            }
        }
        if (binding->route) {
            const auto route_provider = binding->route(*provider);
            const auto native = deploy::resolve_native_route(spec, facts, *route_provider, pair_links);
            output.set("route", serve::parse_json(native.route_json));
            record(native);
        } else {
            record(deploy::resolve(spec, facts, *provider));
        }
    }
    return output;
}

} // namespace strix::cli
