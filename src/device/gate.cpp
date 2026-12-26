#include "strix/device/gate.hpp"
#include "strix/device/process_budget.hpp"
#include "strix/device/profiles.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip/arch.hpp"
#include "strix/r1_rows_tiles.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <utility>

namespace strix::device {
namespace {
std::string env(const char* name) {
    const char* value = ::strix::envcfg::lookup_unrecorded(name);
    return value ? std::string(value) : std::string();
}

std::string lower(std::string_view text) {
    std::string out(text);
    for (auto& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string shown_uuid(Vendor vendor, const std::string& uuid) {
    if (uuid.empty()) return "-";
    return vendor == Vendor::nvidia ? "GPU-" + uuid : uuid;
}

std::string describe(const Visible& v) {
    return "[" + std::to_string(v.ordinal) + "] \"" + v.name + "\" uuid=" + shown_uuid(v.vendor, v.uuid) +
           " pci=" + (v.pci.empty() ? std::string("-") : v.pci);
}

std::string attach_text(const Attach& a) {
    if (a.kind.empty()) return "unstated";
    std::string out = a.kind;
    if (a.pcie_gen) out += " gen" + std::to_string(a.pcie_gen);
    if (a.pcie_width) out += " x" + std::to_string(a.pcie_width);
    return out;
}

std::string roles_text(const Descriptor& d) {
    std::string out;
    for (const auto& role : d.roles) out += (out.empty() ? "" : ",") + role;
    return out.empty() ? "-" : out;
}

std::string rate_text(double value) {
    char text[32];
    std::snprintf(text, sizeof text, "%g", value);
    return text;
}

std::vector<Descriptor> other_units(const Declaration& declaration) {
    std::vector<Descriptor> out;
    for (const auto& d : declaration.devices)
        if (d.kind != Kind::gpu && !d.excluded) out.push_back(d);
    return out;
}

[[noreturn]] void refuse(const std::string& why) { throw Refusal("device gate: refusing to start: " + why); }

// Absent when nothing is declared, so a receipt without a profile keeps its bytes.
bool budget_declared(const MemoryBudget& b) { return !b.profile.empty() || b.device_capped() || b.host_capped(); }
std::string budget_text(const MemoryBudget& b) {
    if (!budget_declared(b)) return {};
    char text[160];
    std::snprintf(text, sizeof text, " profile=%s budget_gib=%.2f/%.2f", b.profile.empty() ? "-" : b.profile.c_str(),
                  b.device_capped() ? b.device_gib() : 0.0, b.host_capped() ? b.host_gib() : 0.0);
    return text;
}

// Identity comparison of one declared entry against one enumerated device.
enum class Match { none, yes, conflict };
Match match(const Descriptor& d, const Visible& v) {
    // The enumerators list GPUs only. An entry of another kind that carries this GPU's address is a wrong file.
    if (d.kind == Kind::cpu) return Match::none;
    const bool uuid_known = !d.uuid.empty() && !v.uuid.empty();
    const bool pci_known = !d.pci.empty() && !v.pci.empty();
    const bool uuid_hit = uuid_known && d.uuid == v.uuid;
    const bool pci_hit = pci_known && d.pci == v.pci;
    if (!uuid_hit && !pci_hit) return Match::none;
    // One identity agrees and the other does not (a card moved slots, or a copied entry): never guess.
    if ((uuid_known && !uuid_hit) || (pci_known && !pci_hit)) return Match::conflict;
    if (d.vendor != v.vendor) return Match::conflict;
    return Match::yes;
}

std::string policy_denial(const Declaration& declaration, const Visible& v, const Descriptor* declared) {
    const auto name = lower(v.name);
    const auto declared_name = declared ? lower(declared->name) : std::string();
    for (const auto& p : declaration.policies) {
        if (!p.vendor.empty() && p.vendor != vendor_name(v.vendor)) continue;
        if (name.find(p.name_contains) == std::string::npos && declared_name.find(p.name_contains) == std::string::npos) continue;
        return "denied by policy " + p.name + (p.reason.empty() ? std::string() : " (" + p.reason + ")");
    }
    return {};
}

Descriptor implicit_device(const Visible& v) {
    Descriptor d;
    d.id = v.integrated ? "integrated" : "generic";
    d.vendor = v.vendor;
    d.arch = v.arch;
    d.uuid = v.uuid;
    d.pci = v.pci;
    d.name = v.name;
    d.memory_bytes = v.memory_bytes;
    d.attach.kind = v.integrated ? "integrated" : "pcie";
    d.roles = v.integrated ? std::vector<std::string>{"pair", "decode", "prefill"}
                           : std::vector<std::string>{"decode", "replica"};
    return d;
}

std::string json_string(std::string_view text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char buffer[8];
            std::snprintf(buffer, sizeof buffer, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            out += buffer;
        } else {
            out.push_back(c);
        }
    }
    return out + "\"";
}
} // namespace

std::string uuid_from_bytes(const unsigned char* bytes16) {
    std::string digits;
    char buffer[4];
    bool zero = true;
    for (int i = 0; i < 16; ++i) {
        std::snprintf(buffer, sizeof buffer, "%02x", static_cast<unsigned>(bytes16[i]));
        digits += buffer;
        zero = zero && bytes16[i] == 0;
    }
    return zero ? std::string() : normalise_uuid(digits);
}

std::string pci_from_parts(unsigned domain, unsigned bus, unsigned device, unsigned function) {
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%04x:%02x:%02x.%x", domain & 0xffffU, bus & 0xffU, device & 0xffU, function & 0x7U);
    return buffer;
}

bool qualified_hip_uma(const Bound* bound, std::string_view observed_arch, int ordinal) noexcept {
    if (!bound || bound->device.planned || ordinal < 0) return false;
    const auto& gpu = bound->visible;
    const auto& caps = hip::arch::caps(hip::arch::target_from_name(observed_arch));
    return gpu.vendor == Vendor::amd && gpu.integrated && gpu.ordinal == ordinal &&
           hip::arch::base_name(gpu.arch) == hip::arch::base_name(observed_arch) &&
           caps.qualified && caps.rdna3_wmma_wave32() && caps.wave_size == gpu.wave_size;
}

Verdict classify(const Declaration& declaration, const Visible& visible) {
    Verdict out;
    std::size_t hits = 0;
    bool conflict = false;
    for (const auto& d : declaration.devices) {
        const auto m = match(d, visible);
        if (m == Match::none) continue;
        ++hits;
        conflict = conflict || m == Match::conflict;
        out.declared = &d;
    }
    // Deny wins, in this order: policy, ambiguity, explicit exclusion, then the conditions for doing work.
    if (auto denied = policy_denial(declaration, visible, hits == 1 ? out.declared : nullptr); !denied.empty()) {
        out.reason = std::move(denied);
        return out;
    }
    if (hits == 0) {
        out.reason = "undeclared";
        return out;
    }
    if (hits > 1 || conflict) {
        out.reason = hits > 1 ? "ambiguous identity: matches more than one declared device"
                              : "ambiguous identity: uuid, pci or vendor disagree with declared device " + out.declared->id;
        return out;
    }
    const auto& d = *out.declared;
    if (d.kind != Kind::gpu) out.reason = "declared as " + d.id + " with kind " + std::string(kind_name(d.kind)) + ", the device is a GPU";
    else if (d.excluded) out.reason = "excluded" + (d.reason.empty() ? std::string() : " (" + d.reason + ")");
    else if (d.roles.empty()) out.reason = "declared as " + d.id + " without a role";
    else if (!d.arch.empty() && !visible.arch.empty() && d.arch != lower(visible.arch))
        out.reason = "declared as " + d.id + " with arch " + d.arch + ", the device reports " + visible.arch;
    else out.eligible = true;
    return out;
}

namespace {
const Descriptor* cpu_unit(const std::vector<Descriptor>& units) {
    for (const auto& u : units)
        if (u.kind == Kind::cpu) return &u;
    return nullptr;
}

// The profile named on the command line replaces the entry's, and the memory every route plans for is resolved once.
Bound finish(Bound bound, const Request& request) {
    if (!request.profile.empty()) {
        if (!find_profile(request.profile))
            refuse("unknown device profile " + request.profile + "; known: " + profile_names());
        if (request.profile == "custom" && !bound.device.budget_bytes)
            refuse("device profile custom needs memory_gib in the declaration entry");
        bound.device.profile = request.profile;
    }
    if (bound.device.lowbit_rows.small_rows == 0U && !bound.device.profile.empty()) {
        const auto* profile = find_profile(bound.device.profile);
        // Memory emulation may name another architecture. Schedule data belongs to the physical device.
        if (profile && profile->lowbit_rows.small_rows != 0U && profile->arch == bound.visible.arch &&
            profile->unified == bound.visible.integrated &&
            (!bound.visible.compute_units || !profile->units || profile->units == bound.visible.compute_units)) {
            bound.device.lowbit_rows = profile->lowbit_rows;
            bound.device.lowbit_rows.from_profile = true;
        }
    }
    try {
        bound.budget = resolve_budget(bound.device, cpu_unit(bound.units), bound.visible.memory_bytes);
    } catch (const std::invalid_argument& e) {
        refuse(e.what());
    }
    return bound;
}
} // namespace

Bound resolve(const Declaration* declaration, const std::vector<Visible>& all, const Request& request) {
    const std::string vendor(vendor_name(request.vendor));
    std::vector<Visible> visible;
    for (const auto& v : all)
        if (v.vendor == request.vendor) visible.push_back(v);
    if (visible.empty()) refuse("no " + vendor + " device is visible");

    if (!declaration) {
        if (request.profile == "generic-hip" && request.vendor == Vendor::amd && visible.size() == 1 &&
            request.select.empty() && (request.ordinal < 0 || request.ordinal == visible.front().ordinal)) {
            const auto& gpu = visible.front();
            const auto why = hip::arch::launch_refusal(gpu.arch, gpu.wave_size, hip::arch::LaunchRequirement::Wave32);
            if (!why.empty()) refuse("generic HIP admission on " + gpu.arch + ": " + std::string(why));
            auto device = implicit_device(gpu);
            if (!request.role.empty())
                if (auto denied = role_refusal(device, request.role); !denied.empty()) refuse(denied);
            return finish(Bound{std::move(device), gpu, "implicit", {}, {}, {}}, request);
        }
        if (visible.size() == 1 && request.select.empty() &&
            (request.ordinal < 0 || request.ordinal == visible.front().ordinal) &&
            request.profile != "generic-hip") {
            auto device = implicit_device(visible.front());
            if (!request.role.empty())
                if (auto denied = role_refusal(device, request.role); !denied.empty()) refuse(denied);
            return finish(Bound{std::move(device), visible.front(), "implicit", {}, {}, {}}, request);
        }
        std::string list;
        for (const auto& v : visible) list += (list.empty() ? "" : "; ") + describe(v);
        refuse("no device declaration was found, so every " + vendor +
               " device is undeclared and excluded. Declare the device to use in a strix-devices-v1 file and pass --devices FILE "
               "or set STRIX_DEVICES. Visible: " + list);
    }

    std::vector<Verdict> verdicts;
    for (const auto& v : visible) verdicts.push_back(classify(*declaration, v));
    // Two enumerated devices claiming one declared entry: neither is trusted.
    for (std::size_t i = 0; i < visible.size(); ++i)
        for (std::size_t j = i + 1; j < visible.size(); ++j)
            if (verdicts[i].declared && verdicts[i].declared == verdicts[j].declared) {
                for (const auto k : {i, j}) {
                    if (verdicts[k].eligible) verdicts[k].reason = "ambiguous identity: two devices match declared device " + verdicts[k].declared->id;
                    verdicts[k].eligible = false;
                }
            }
    const auto listing = [&] {
        std::string out;
        for (std::size_t i = 0; i < visible.size(); ++i)
            out += (out.empty() ? "" : "; ") + describe(visible[i]) + ": " +
                   (verdicts[i].eligible ? "eligible as " + verdicts[i].declared->id : verdicts[i].reason);
        return " Visible: " + out + ". Declaration: " + declaration->source;
    };
    const auto bind = [&](std::size_t i) {
        if (!verdicts[i].eligible) refuse("device " + describe(visible[i]) + " is " + verdicts[i].reason + "." + listing());
        Bound bound{*verdicts[i].declared, visible[i], declaration->source, other_units(*declaration), {}, {}};
        if (!request.role.empty())
            if (auto why = role_refusal(bound.device, request.role); !why.empty()) refuse(why + "." + listing());
        return finish(std::move(bound), request);
    };

    if (!request.select.empty()) {
        const Descriptor* wanted = nullptr;
        for (const auto& d : declaration->devices)
            if (d.id == request.select) wanted = &d;
        if (!wanted) refuse("device id " + request.select + " is not declared." + listing());
        if (wanted->planned)
            refuse("device id " + request.select + " is a planned shape (profile " + wanted->profile +
                   (wanted->count > 1 ? ", count " + std::to_string(wanted->count) : std::string()) +
                   ", no identity): it is sized by the planners and never bound." + listing());
        if (wanted->kind != Kind::gpu)
            refuse("device id " + request.select + " is a " + std::string(kind_name(wanted->kind)) + " unit, not a GPU." + listing());
        if (wanted->vendor != request.vendor) refuse("device id " + request.select + " is not a " + vendor + " device." + listing());
        for (std::size_t i = 0; i < visible.size(); ++i)
            if (verdicts[i].declared == wanted) return bind(i);
        refuse("declared device " + request.select + " is not visible." + listing());
    }
    if (request.ordinal >= 0) {
        for (std::size_t i = 0; i < visible.size(); ++i)
            if (visible[i].ordinal == request.ordinal) return bind(i);
        refuse("no " + vendor + " device at index " + std::to_string(request.ordinal) + "." + listing());
    }
    std::vector<std::size_t> eligible;
    for (std::size_t i = 0; i < visible.size(); ++i)
        if (verdicts[i].eligible) eligible.push_back(i);
    if (eligible.empty()) refuse("no visible " + vendor + " device is declared, included and given a role." + listing());
    if (eligible.size() > 1) {
        std::string ids;
        for (const auto i : eligible) ids += (ids.empty() ? "" : ", ") + verdicts[i].declared->id;
        refuse(std::to_string(eligible.size()) + " eligible " + vendor + " devices (" + ids +
               ") and none was selected: pass --device-id ID or set STRIX_DEVICE." + listing());
    }
    return bind(eligible.front());
}

std::string default_devices_path() {
#ifdef _WIN32
    const auto base = env("APPDATA");
    const auto user = base.empty() ? std::string() : base + "\\strix\\devices.toml";
    std::error_code ec;
    if (!user.empty() && (std::filesystem::exists(user, ec) || ec)) return user;
    const auto common = env("ProgramData");
    if (common.empty()) return user;
    const auto system = common + "\\Strix\\devices.toml";
    return user.empty() || std::filesystem::exists(system, ec) ? system : user;
#else
    if (const auto xdg = env("XDG_CONFIG_HOME"); !xdg.empty()) return xdg + "/strix/devices.toml";
    const auto home = env("HOME");
    return home.empty() ? std::string() : home + "/.config/strix/devices.toml";
#endif
}

Environment read_environment() {
    Environment out;
    out.devices_path = env("STRIX_DEVICES");
    out.select = env("STRIX_DEVICE");
    out.profile = env("STRIX_DEVICE_PROFILE");
    if (out.devices_path.empty()) {
        std::error_code ignored;
        if (const auto fallback = default_devices_path(); !fallback.empty() && std::filesystem::exists(fallback, ignored))
            out.devices_path = fallback;
    }
    return out;
}

Bound start_gate(Enumerator& enumerator, Request request, const std::string& devices_path) {
    const auto environment = read_environment();
    const auto path = devices_path.empty() ? environment.devices_path : devices_path;
    if (request.select.empty()) request.select = environment.select;
    if (request.profile.empty()) request.profile = environment.profile;
    request.vendor = enumerator.vendor();
    Declaration declaration;
    if (!path.empty()) {
        try {
            declaration = load_declaration(path);
        } catch (const std::exception& e) {
            refuse(std::string("the device declaration is not usable: ") + e.what());
        }
    }
    auto bound = resolve(path.empty() ? nullptr : &declaration, enumerator.enumerate(), request);
    // The budget and measured plan data stay on the binding (empty without a declaration); the backend binder publishes it once it
    // owns the device, so a refused bind publishes nothing.
    bound.r1_rows_tiles = std::move(declaration.r1_rows_tiles);
    return bound;
}

void confirm_runtime_device(Bound& bound, const Visible& runtime) {
    if (runtime.vendor != bound.visible.vendor || runtime.ordinal != 0 ||
        (!bound.visible.uuid.empty() && runtime.uuid != bound.visible.uuid) ||
        (!bound.device.pci.empty() && runtime.pci != bound.device.pci) ||
        (bound.visible.uuid.empty() && (runtime.pci.empty() || runtime.pci != bound.visible.pci)))
        refuse("runtime identity or ordinal disagrees with selected device " + bound.device.id);
    if (!bound.device.arch.empty() && bound.device.arch != runtime.arch)
        refuse("device " + bound.device.id + " is declared with arch " + bound.device.arch +
               ", the device reports " + runtime.arch);
    Bound confirmed = bound;
    confirmed.visible = runtime;
    if (confirmed.device.lowbit_rows.from_profile) confirmed.device.lowbit_rows = {};
    bound = finish(std::move(confirmed), {});
}

void publish_bound_plans(const Bound& bound, r1_rows_tiles::Runtime runtime, int runtime_ordinal) {
    // Every bind publishes for its own device, empty without a declaration, so no table of an earlier start on this
    // device survives into this one and no other device's tables change.
    if (!r1_rows_tiles::publish({runtime, runtime_ordinal}, bound.r1_rows_tiles))
        refuse("device index " + std::to_string(runtime_ordinal) + " has no R1 plan slot (0 .. " +
               std::to_string(r1_rows_tiles::ordinals - 1) + ")");
    process_device_budget_bytes().store(bound.budget.device_bytes);
}

std::string units_text(const std::vector<Descriptor>& units) {
    std::string out;
    for (const auto& d : units) {
        out += (out.empty() ? "" : ",") + std::string(kind_name(d.kind)) + ":" + d.id + "[";
        std::string roles;
        for (const auto& role : d.roles) roles += (roles.empty() ? "" : ",") + role + (role_refusal(d, role).empty() ? "" : "(refused)");
        out += roles.empty() ? "-" : roles;
        if (!d.cores_text.empty()) out += " cores=" + d.cores_text;
        if (d.byte_cap_gbytes_ps > 0.0) out += " byte_cap=" + rate_text(d.byte_cap_gbytes_ps) + "GB/s";
        if (!d.corun_qualification.empty()) out += " qualified=" + d.corun_qualification;
        out += "]";
    }
    return out.empty() ? "-" : out;
}

std::string receipt_line(const Bound& bound) {
    const auto& d = bound.device;
    const auto& v = bound.visible;
    std::string profile_note;
    if (v.vendor == Vendor::amd && v.wave_size != 0) {
        const auto& hardware = describe_hip_profile(v.arch, v.compute_units, v.integrated);
        if (hardware.unmeasured)
            profile_note = " hardware_profile=" + std::string(hardware.name) +
                           " (unmeasured; no hardware tuning inferred)";
    }
    return "device: id=" + d.id + " vendor=" + std::string(vendor_name(v.vendor)) + " uuid=" + shown_uuid(v.vendor, v.uuid) +
           " pci=" + (v.pci.empty() ? std::string("-") : v.pci) + " name=\"" + v.name + "\" arch=" + (v.arch.empty() ? std::string("-") : v.arch) +
           " ordinal=" + std::to_string(v.ordinal) + " attach=" + attach_text(d.attach) + " roles=" + roles_text(d) +
           " declared=" + bound.source + (bound.units.empty() ? std::string() : " units=" + units_text(bound.units)) +
           budget_text(bound.budget) + profile_note;
}

namespace {
// Absent without units, so a receipt from a GPU-only declaration keeps its bytes.
std::string units_json(const std::vector<Descriptor>& units) {
    if (units.empty()) return {};
    std::string out = ",\"units\":[";
    for (std::size_t i = 0; i < units.size(); ++i) {
        const auto& d = units[i];
        std::string granted, refused;
        for (const auto& role : d.roles) {
            auto& list = role_refusal(d, role).empty() ? granted : refused;
            list += (list.empty() ? "" : ",") + role;
        }
        out += std::string(i ? "," : "") + "{\"id\":" + json_string(d.id) + ",\"kind\":" + json_string(kind_name(d.kind)) +
               ",\"roles\":" + json_string(granted) + ",\"roles_refused\":" + json_string(refused);
        if (d.kind == Kind::cpu)
            out += ",\"cores\":" + json_string(d.cores_text) + ",\"byte_cap_gbytes_ps\":" + rate_text(d.byte_cap_gbytes_ps);
        if (d.kind == Kind::npu)
            out += ",\"pci\":" + json_string(d.pci) + ",\"driver\":" + json_string(d.driver) + ",\"firmware\":" + json_string(d.firmware) +
                   ",\"corun_qualification\":" + json_string(d.corun_qualification);
        out += "}";
    }
    return out + "]";
}
} // namespace

std::string receipt_json(const Bound& bound) {
    const auto& d = bound.device;
    const auto& v = bound.visible;
    return "{\"id\":" + json_string(d.id) + ",\"vendor\":" + json_string(vendor_name(v.vendor)) +
           ",\"uuid\":" + json_string(v.uuid.empty() ? std::string() : shown_uuid(v.vendor, v.uuid)) + ",\"pci\":" + json_string(v.pci) +
           ",\"name\":" + json_string(v.name) + ",\"arch\":" + json_string(v.arch) + ",\"attach\":" + json_string(attach_text(d.attach)) +
           ",\"roles\":" + json_string(roles_text(d)) + ",\"declared\":" + json_string(bound.source) + units_json(bound.units) +
           (budget_declared(bound.budget) ? ",\"memory_budget\":" + bound.budget.json() : std::string()) + "}";
}

MemoryBudget route_budget(const Bound& bound, const BudgetOverrides& overrides) {
    return resolve_budget(bound.device, cpu_unit(bound.units), bound.visible.memory_bytes, overrides);
}

CommandLine take_command_line(int& argc, char** argv) {
    CommandLine out;
    int kept = 1;
    for (int i = 1; i < argc; ++i) {
        std::string* target = nullptr;
        if (std::strcmp(argv[i], "--devices") == 0) target = &out.devices_path;
        else if (std::strcmp(argv[i], "--device-id") == 0) target = &out.select;
        else if (std::strcmp(argv[i], "--device-profile") == 0) target = &out.profile;
        if (!target) {
            argv[kept++] = argv[i];
            continue;
        }
        if (i + 1 >= argc) throw std::invalid_argument(std::string(argv[i]) + " needs a value");
        *target = argv[++i];
    }
    for (int i = kept; i < argc; ++i) argv[i] = nullptr;
    argc = kept;
    return out;
}

} // namespace strix::device
