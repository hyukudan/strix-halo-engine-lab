#include "strix/device/declaration.hpp"

#include "strix/device/budget.hpp"
#include "strix/device/profiles.hpp"
#include "strix/model_description.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace strix::device {
namespace {
using Value = model_description::Value;
using Table = Value::Table;

constexpr std::array<std::string_view, 9> roles_known{"pair", "decode", "prefill", "draft", "replica", "front", "experts", "aux", "host"};
constexpr std::array<std::string_view, 3> roles_rated{"prefill", "front", "experts"};

[[noreturn]] void bad(const std::string& key, const std::string& what) { throw std::invalid_argument(key + ": " + what); }

std::string lower(std::string_view text) {
    std::string out(text);
    for (auto& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}
bool hex(char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; }

// The key is taken by value: a reference parameter bound to a temporary makes GCC flag the returned reference.
const Table& table(const Value& v, std::string_view key) {
    if (const auto* t = std::get_if<Table>(&v.data)) return *t;
    bad(std::string(key), "expected a table");
}
std::string string(const Value& v, const std::string& key) {
    if (const auto* s = std::get_if<std::string>(&v.data)) return *s;
    bad(key, "expected a string");
}
bool boolean(const Value& v, const std::string& key) {
    if (const auto* b = std::get_if<bool>(&v.data)) return *b;
    bad(key, "expected true or false");
}
std::uint64_t integer(const Value& v, const std::string& key) {
    if (const auto* n = std::get_if<std::int64_t>(&v.data); n && *n >= 0) return static_cast<std::uint64_t>(*n);
    bad(key, "expected a nonnegative integer");
}
double rate(const Value& v, const std::string& key) {
    double out = -1.0;
    if (const auto* d = std::get_if<double>(&v.data)) out = *d;
    else if (const auto* n = std::get_if<std::int64_t>(&v.data)) out = static_cast<double>(*n);
    if (!std::isfinite(out) || out < 0.0) bad(key, "expected a nonnegative number");
    return out;
}
void only(const Table& t, const std::set<std::string_view>& allowed, const std::string& prefix) {
    for (const auto& entry : t)
        if (!allowed.contains(entry.first)) bad(prefix + entry.first, "unknown key");
}
const Value* find(const Table& t, std::string_view key) {
    const auto it = t.find(key);
    return it == t.end() ? nullptr : &it->second;
}

Attach parse_attach(const Value& v, const std::string& key) {
    const auto& t = table(v, key);
    only(t, {"kind", "pcie_gen", "pcie_width", "h2d_gbytes_ps", "gbps_measured", "rtt_us_measured", "link", "port"}, key + ".");
    Attach a;
    const auto* kind = find(t, "kind");
    if (!kind) bad(key + ".kind", "required");
    a.kind = string(*kind, key + ".kind");
    if (a.kind != "integrated" && a.kind != "pcie" && a.kind != "oculink" && a.kind != "remote")
        bad(key + ".kind", "expected integrated, pcie, oculink or remote");
    if (const auto* x = find(t, "pcie_gen")) a.pcie_gen = static_cast<std::uint32_t>(integer(*x, key + ".pcie_gen"));
    if (const auto* x = find(t, "pcie_width")) a.pcie_width = static_cast<std::uint32_t>(integer(*x, key + ".pcie_width"));
    if (a.pcie_gen > 7 || a.pcie_width > 32) bad(key, "pcie_gen or pcie_width out of range");
    if (const auto* x = find(t, "h2d_gbytes_ps")) a.h2d_gbytes_ps = rate(*x, key + ".h2d_gbytes_ps");
    if (const auto* x = find(t, "gbps_measured")) a.gbps_measured = rate(*x, key + ".gbps_measured");
    if (const auto* x = find(t, "rtt_us_measured")) a.rtt_us_measured = integer(*x, key + ".rtt_us_measured");
    if (const auto* x = find(t, "link")) {
        a.link = lower(string(*x, key + ".link"));
        if (!known_link_class(a.link)) bad(key + ".link", "unknown link class " + a.link);
        if (a.kind == "integrated") bad(key + ".link", "an integrated device has no link");
    }
    if (const auto* x = find(t, "port")) a.port = string(*x, key + ".port");
    return a;
}

Link parse_link(const std::string& name, const Value& v) {
    const std::string key = "links." + name;
    const auto& t = table(v, key);
    only(t, {"between", "class", "gbps_measured", "rtt_us_measured", "port"}, key + ".");
    Link l;
    l.name = name;
    const auto* between = find(t, "between");
    const auto* list = between ? std::get_if<Value::Array>(&between->data) : nullptr;
    if (!list || list->size() != 2) bad(key + ".between", "expected two device ids");
    l.a = string((*list)[0], key + ".between");
    l.b = string((*list)[1], key + ".between");
    if (l.a == l.b) bad(key + ".between", "a link joins two different devices");
    const auto* cls = find(t, "class");
    if (!cls) bad(key + ".class", "required");
    l.link = lower(string(*cls, key + ".class"));
    if (!known_link_class(l.link)) bad(key + ".class", "unknown link class " + l.link);
    if (const auto* x = find(t, "gbps_measured")) l.gbps_measured = rate(*x, key + ".gbps_measured");
    if (const auto* x = find(t, "rtt_us_measured")) l.rtt_us_measured = integer(*x, key + ".rtt_us_measured");
    if (const auto* x = find(t, "port")) l.port = string(*x, key + ".port");
    if (l.port.empty()) l.port = "link-" + name;
    return l;
}

// A measured R1 rows tile plan (strix/r1_rows_tiles.hpp): every key of the measured workload is required, so an entry
// never covers more than was measured.
r1_rows_tiles::DeviceTable parse_r1_rows_tiles(const std::string& name, const Value& v) {
    const std::string key = "r1_rows_tiles." + name;
    const auto& t = table(v, key);
    only(t, {"arch", "multiprocessors", "experts", "hidden", "intermediate", "top_k", "formats", "cache_mib"}, key + ".");
    const auto required = [&](std::string_view field) -> const Value& {
        const auto* x = find(t, field);
        if (!x) bad(key + "." + std::string(field), "required");
        return *x;
    };
    const auto count = [&](std::string_view field) {
        const auto n = integer(required(field), key + "." + std::string(field));
        if (n == 0 || n > 0xFFFFFFFFULL) bad(key + "." + std::string(field), "expected 1 .. 4294967295");
        return static_cast<unsigned>(n);
    };
    r1_rows_tiles::DeviceTable out;
    out.name = name;
    out.arch = string(required("arch"), key + ".arch");
    if (out.arch.empty() || out.arch.find(':') != std::string::npos)
        bad(key + ".arch", "expected the architecture name without feature suffix (e.g. gfx1151)");
    out.multiprocessors = count("multiprocessors");
    out.experts = count("experts");
    out.hidden = count("hidden");
    out.intermediate = count("intermediate");
    out.top_k = count("top_k");
    const auto* formats = std::get_if<Value::Array>(&required("formats").data);
    if (!formats || formats->empty()) bad(key + ".formats", "expected a list of measured formats (nvfp4, mxfp8)");
    for (const auto& f : *formats) {
        const auto bit = r1_rows_tiles::format_bit(std::string_view(string(f, key + ".formats")));
        if (bit == 0U) bad(key + ".formats", "unknown format (expected nvfp4 or mxfp8)");
        out.formats |= bit;
    }
    const auto* mib = std::get_if<Value::Array>(&required("cache_mib").data);
    if (!mib || mib->empty() || mib->size() > r1_rows_tiles::table_rows)
        bad(key + ".cache_mib", "expected one budget per row count 0 .. 16 (at most 17 values)");
    for (std::size_t rows = 0; rows < mib->size(); ++rows) {
        const auto n = integer((*mib)[rows], key + ".cache_mib");
        if (n > (std::uint64_t{1} << 20U)) bad(key + ".cache_mib", "budget above 1 TiB");
        out.cache_bytes[rows] = n << 20U;
    }
    return out;
}

Descriptor parse_device(const std::string& id, const Value& v) {
    const std::string key = "devices." + id;
    const auto& t = table(v, key);
    only(t, {"kind", "vendor", "arch", "uuid", "pci", "name", "memory_bytes", "attach", "roles", "excluded", "reason", "cores",
             "byte_cap_gbytes_ps", "driver", "firmware", "corun_qualification", "profile", "memory_gib",
             "bandwidth_gbytes_ps", "units", "count", "interconnect", "lowbit_rows"}, key + ".");
    Descriptor d;
    d.id = id;
    try {
        if (const auto* x = find(t, "kind")) d.kind = parse_kind(string(*x, key + ".kind"));
    } catch (const std::invalid_argument& e) {
        bad(key, e.what());
    }
    const bool cpu = d.kind == Kind::cpu;
    const std::string kind(kind_name(d.kind));
    // Keys that describe one kind of unit are refused on the others: a typo must not silently drop a limit.
    for (const std::string_view name : {"cores", "byte_cap_gbytes_ps"})
        if (!cpu && find(t, name)) bad(key + "." + std::string(name), "only a kind = \"cpu\" unit takes this key");
    for (const std::string_view name : {"driver", "firmware", "corun_qualification"})
        if (d.kind != Kind::npu && find(t, name)) bad(key + "." + std::string(name), "only a kind = \"npu\" unit takes this key");
    for (const std::string_view name : {"uuid", "pci", "attach", "memory_bytes"})
        if (cpu && find(t, name)) bad(key + "." + std::string(name), "a cpu unit takes no " + std::string(name));
    for (const std::string_view name : {"profile", "bandwidth_gbytes_ps", "units", "count", "interconnect", "lowbit_rows"})
        if (d.kind != Kind::gpu && find(t, name)) bad(key + "." + std::string(name), "only a GPU entry takes this key");
    if (d.kind == Kind::npu && find(t, "memory_gib")) bad(key + ".memory_gib", "only a GPU or the cpu unit takes this key");
    const Profile* profile = nullptr;
    if (const auto* x = find(t, "profile")) {
        d.profile = string(*x, key + ".profile");
        profile = find_profile(d.profile);
        if (!profile) bad(key + ".profile", "unknown profile " + d.profile + "; known: " + profile_names());
    }
    const auto* vendor = find(t, "vendor");
    if (vendor) d.vendor = parse_vendor(string(*vendor, key + ".vendor"));
    if (profile && !profile->vendor.empty()) {
        const Vendor implied = parse_vendor(profile->vendor);
        if (vendor && d.vendor != implied)
            bad(key + ".vendor", std::string(vendor_name(d.vendor)) + " contradicts profile " + d.profile);
        d.vendor = implied;
    } else if (!vendor && !cpu) {
        bad(key + ".vendor", "required");
    }
    if (const auto* x = find(t, "memory_gib")) {
        const double gib = rate(*x, key + ".memory_gib");
        if (gib <= 0.0) bad(key + ".memory_gib", "must be positive (omit the key for no declared budget)");
        d.budget_bytes = gib_bytes(gib, key + ".memory_gib");
    }
    if (profile && profile->name == "custom" && d.budget_bytes == 0) bad(key + ".memory_gib", "required with profile custom");
    if (const auto* x = find(t, "bandwidth_gbytes_ps")) d.bandwidth_gbytes_ps = rate(*x, key + ".bandwidth_gbytes_ps");
    if (const auto* x = find(t, "units")) d.units = static_cast<std::uint32_t>(integer(*x, key + ".units"));
    if (const auto* x = find(t, "lowbit_rows")) {
        const auto& rows = table(*x, key + ".lowbit_rows");
        only(rows, {"small_rows", "wide_panels"}, key + ".lowbit_rows.");
        for (const std::string_view name : {"small_rows", "wide_panels"}) {
            const auto* value = find(rows, name);
            if (!value) bad(key + ".lowbit_rows." + std::string(name), "required (omit lowbit_rows for one route)");
            const auto n = integer(*value, key + ".lowbit_rows." + std::string(name));
            if (n < 1 || n > 65535) bad(key + ".lowbit_rows." + std::string(name), "expected 1 to 65535");
            (name == "small_rows" ? d.lowbit_rows.small_rows : d.lowbit_rows.wide_panels) = static_cast<std::uint32_t>(n);
        }
    }
    if (const auto* x = find(t, "count")) {
        const auto n = integer(*x, key + ".count");
        if (n < 1 || n > 64) bad(key + ".count", "expected 1 to 64");
        d.count = static_cast<std::uint32_t>(n);
    }
    if (const auto* x = find(t, "interconnect")) {
        d.interconnect = lower(string(*x, key + ".interconnect"));
        if (!find_interconnect(d.interconnect)) {
            std::string known;
            for (const auto& i : interconnects()) known += (known.empty() ? "" : ", ") + std::string(i.name);
            bad(key + ".interconnect", "unknown class " + d.interconnect + " (no catalogue device has NVLink); known: " + known);
        }
    }
    if (d.count > 1 && d.interconnect.empty()) bad(key + ".interconnect", "required with count > 1");
    if (d.count > 1 && (find(t, "uuid") || find(t, "pci")))
        bad(key + ".count", "a shape of several devices takes no identity: declare each bound card as its own entry");
    if (const auto* x = find(t, "arch")) d.arch = lower(string(*x, key + ".arch"));
    try {
        if (const auto* x = find(t, "uuid")) d.uuid = normalise_uuid(string(*x, key + ".uuid"));
        if (const auto* x = find(t, "pci")) d.pci = normalise_pci(string(*x, key + ".pci"));
    } catch (const std::invalid_argument& e) {
        bad(key, e.what());
    }
    if (!cpu && d.uuid.empty() && d.pci.empty()) {
        if (!profile) bad(key, "needs an identity: uuid or pci (an index is not an identity), or a profile for a planned shape");
        d.planned = true;
    }
    if (d.count > 1) d.planned = true;
    if (const auto* x = find(t, "name")) d.name = string(*x, key + ".name");
    if (const auto* x = find(t, "memory_bytes")) d.memory_bytes = integer(*x, key + ".memory_bytes");
    if (const auto* x = find(t, "attach")) {
        d.attach = parse_attach(*x, key + ".attach");
        // Remote devices of one machine share its network port unless stated; a PCIe slot is its own resource.
        if (d.attach.port.empty()) d.attach.port = d.attach.kind == "remote" ? "attach-remote" : "attach-" + id;
    }
    if (d.planned) {
        const auto view = planning_view(d);
        d.arch = view.arch;
        d.attach = view.attach;
    }
    if (const auto* x = find(t, "roles")) {
        const auto* list = std::get_if<Value::Array>(&x->data);
        if (!list) bad(key + ".roles", "expected an array of strings");
        for (const auto& item : *list) {
            auto role = string(item, key + ".roles");
            if (!known_role(role)) bad(key + ".roles", "unknown role " + role);
            if (!role_allowed(d.kind, role)) bad(key + ".roles", "role " + role + " is not available to a " + kind + " unit");
            for (const auto& seen : d.roles)
                if (seen == role) bad(key + ".roles", "duplicate role " + role);
            d.roles.push_back(std::move(role));
        }
    }
    if (const auto* x = find(t, "excluded")) d.excluded = boolean(*x, key + ".excluded");
    if (const auto* x = find(t, "reason")) d.reason = string(*x, key + ".reason");
    if (const auto* x = find(t, "cores")) {
        d.cores_text = string(*x, key + ".cores");
        try {
            d.cores = parse_cores(d.cores_text);
        } catch (const std::invalid_argument& e) {
            bad(key, e.what());
        }
    }
    if (const auto* x = find(t, "byte_cap_gbytes_ps")) {
        d.byte_cap_gbytes_ps = rate(*x, key + ".byte_cap_gbytes_ps");
        if (d.byte_cap_gbytes_ps <= 0.0) bad(key + ".byte_cap_gbytes_ps", "must be positive (omit the key for no declared cap)");
    }
    if (const auto* x = find(t, "driver")) d.driver = string(*x, key + ".driver");
    if (const auto* x = find(t, "firmware")) d.firmware = string(*x, key + ".firmware");
    if (const auto* x = find(t, "corun_qualification")) d.corun_qualification = string(*x, key + ".corun_qualification");
    return d;
}

Policy parse_policy(const std::string& name, const Value& v) {
    const std::string key = "device_policies." + name;
    const auto& t = table(v, key);
    only(t, {"name_contains", "vendor", "excluded", "reason"}, key + ".");
    Policy p;
    p.name = name;
    const auto* needle = find(t, "name_contains");
    if (!needle) bad(key + ".name_contains", "required");
    p.name_contains = lower(string(*needle, key + ".name_contains"));
    if (p.name_contains.empty()) bad(key + ".name_contains", "must not be empty");
    if (const auto* x = find(t, "vendor")) p.vendor = std::string(vendor_name(parse_vendor(string(*x, key + ".vendor"))));
    if (const auto* x = find(t, "excluded")) p.excluded = boolean(*x, key + ".excluded");
    // A policy can only deny: an "include" rule would let a name pattern override a declared exclusion.
    if (!p.excluded) bad(key + ".excluded", "a policy can only exclude");
    if (const auto* x = find(t, "reason")) p.reason = string(*x, key + ".reason");
    return p;
}
} // namespace

PlanningView planning_view(const Descriptor& gpu) {
    PlanningView view{gpu.arch, gpu.attach, false, {}};
    const auto* profile = find_profile(gpu.profile);
    if (profile) {
        if (view.arch.empty()) view.arch = profile->arch;
        if (view.attach.kind.empty()) {
            if (profile->unified) view.attach.kind = "integrated";
            else if (profile->pcie_gen) {
                view.attach.kind = "pcie";
                view.attach.pcie_gen = profile->pcie_gen;
                view.attach.pcie_width = profile->pcie_width;
                if (known_link_class(profile->host_link)) view.attach.link = profile->host_link;
                view.attach.port = "attach-" + gpu.id;
            }
        }
        view.host_link = profile->host_link;
    }
    view.unified = view.attach.kind == "integrated" ||
                   (view.attach.kind == "remote" && profile && profile->unified);
    if (view.attach.kind != "remote" && !view.attach.link.empty()) view.host_link = view.attach.link;
    return view;
}

std::string_view vendor_name(Vendor vendor) noexcept {
    switch (vendor) {
    case Vendor::amd: return "amd";
    case Vendor::nvidia: return "nvidia";
    case Vendor::intel: return "intel";
    case Vendor::apple: return "apple";
    }
    return "unknown";
}

std::string_view kind_name(Kind kind) noexcept {
    switch (kind) {
    case Kind::gpu: return "gpu";
    case Kind::npu: return "npu";
    case Kind::cpu: return "cpu";
    }
    return "unknown";
}

Kind parse_kind(std::string_view text) {
    const auto v = lower(text);
    if (v == "gpu") return Kind::gpu;
    if (v == "npu") return Kind::npu;
    if (v == "cpu") return Kind::cpu;
    throw std::invalid_argument("kind: expected gpu, npu or cpu, got " + std::string(text));
}

std::vector<std::uint32_t> parse_cores(std::string_view text) {
    const auto fail = [&](const char* why) {
        throw std::invalid_argument("cores: " + std::string(why) + " in \"" + std::string(text) + "\"");
    };
    std::set<std::uint32_t> seen;
    std::size_t at = 0;
    const auto number = [&] {
        std::uint32_t value = 0;
        const auto start = at;
        while (at < text.size() && text[at] >= '0' && text[at] <= '9') {
            value = value * 10 + static_cast<std::uint32_t>(text[at++] - '0');
            if (value > 4095) fail("core index above 4095");
        }
        if (at == start) fail("expected a core index");
        return value;
    };
    while (true) {
        const auto first = number();
        auto last = first;
        if (at < text.size() && text[at] == '-') {
            ++at;
            last = number();
            if (last < first) fail("reversed range");
        }
        for (auto core = first; core <= last; ++core)
            if (!seen.insert(core).second) fail("core listed twice");
        if (at == text.size()) break;
        if (text[at++] != ',') fail("expected , or -");
    }
    return {seen.begin(), seen.end()};
}

Vendor parse_vendor(std::string_view text) {
    const auto v = lower(text);
    if (v == "amd") return Vendor::amd;
    if (v == "nvidia") return Vendor::nvidia;
    if (v == "intel") return Vendor::intel;
    if (v == "apple") return Vendor::apple;
    throw std::invalid_argument("vendor: expected amd, nvidia, intel or apple, got " + std::string(text));
}

std::string normalise_uuid(std::string_view text) {
    auto v = lower(text);
    if (v.rfind("gpu-", 0) == 0) v.erase(0, 4);
    std::string digits;
    for (const char c : v) {
        if (c == '-') continue;
        if (!hex(c)) throw std::invalid_argument("uuid: unexpected character in " + std::string(text));
        digits.push_back(c);
    }
    if (digits.size() != 32) throw std::invalid_argument("uuid: expected 32 hex digits in " + std::string(text));
    if (digits.find_first_not_of('0') == std::string::npos) throw std::invalid_argument("uuid: all zero is not an identity");
    return digits.substr(0, 8) + "-" + digits.substr(8, 4) + "-" + digits.substr(12, 4) + "-" + digits.substr(16, 4) + "-" +
           digits.substr(20, 12);
}

std::string normalise_pci(std::string_view text) {
    auto v = lower(text);
    const auto fail = [&] { throw std::invalid_argument("pci: expected [dddd:]bb:dd.f, got " + std::string(text)); };
    if (v.size() == 7) v.insert(0, "0000:");
    // Some tools print an 8-digit domain.
    if (v.size() == 16 && v.rfind("0000", 0) == 0) v.erase(0, 4);
    if (v.size() != 12 || v[4] != ':' || v[7] != ':' || v[10] != '.') fail();
    for (const std::size_t i : {0U, 1U, 2U, 3U, 5U, 6U, 8U, 9U})
        if (!hex(v[i])) fail();
    if (v[11] < '0' || v[11] > '7') fail();
    return v;
}

bool known_role(std::string_view role) noexcept {
    for (const auto known : roles_known)
        if (known == role) return true;
    return false;
}

bool role_allowed(Kind kind, std::string_view role) noexcept {
    if (role == "aux") return true;
    if (role == "host") return kind == Kind::cpu;
    return kind == Kind::gpu && known_role(role);
}

std::vector<const Descriptor*> units_for_role(const Declaration& declaration, std::string_view role) {
    std::vector<const Descriptor*> out;
    for (const auto& d : declaration.devices)
        if (!d.excluded && role_refusal(d, role).empty()) out.push_back(&d);
    return out;
}

const Descriptor* host_unit(const Declaration& declaration) noexcept {
    for (const auto& d : declaration.devices) {
        if (d.kind != Kind::cpu || d.excluded) continue;
        for (const auto& role : d.roles)
            if (role == "host") return &d;
    }
    return nullptr;
}

std::string role_refusal(const Descriptor& device, std::string_view role) {
    bool has = false;
    for (const auto& r : device.roles) has = has || r == role;
    if (!has) return "role " + std::string(role) + " is not declared for device " + device.id;
    if (device.kind == Kind::npu) {
        // An NPU shares DRAM and clocks with the GPU: it works only in a configuration someone measured next to it.
        const char* missing = device.driver.empty() ? "driver"
                              : device.firmware.empty() ? "firmware"
                              : device.corun_qualification.empty() ? "corun_qualification" : nullptr;
        return missing ? "role " + std::string(role) + " on npu " + device.id + " needs " + missing + " to be declared" : std::string{};
    }
    bool rated = false;
    for (const auto r : roles_rated) rated = rated || r == role;
    if (!rated || device.attach.kind == "integrated") return {};
    const auto unprobed = [&](const char* field) {
        return "role " + std::string(role) + " needs a measured rate: attach." + field + " of device " + device.id + " is not probed";
    };
    if (device.attach.kind.empty()) return "role " + std::string(role) + " needs a measured rate: device " + device.id + " declares no attach";
    if (device.attach.kind == "remote") return device.attach.gbps_measured > 0.0 ? std::string{} : unprobed("gbps_measured");
    return device.attach.h2d_gbytes_ps > 0.0 ? std::string{} : unprobed("h2d_gbytes_ps");
}

Declaration parse_declaration(std::string_view toml, std::string source) {
    const auto parsed = model_description::parse(toml);
    const auto& root = parsed.fields;
    only(root, {"schema", "machine", "devices", "device_policies", "links", "r1_rows_tiles"}, "");
    const auto* schema = find(root, "schema");
    if (!schema) bad("schema", "required (strix-devices-v1)");
    if (string(*schema, "schema") != "strix-devices-v1") bad("schema", "expected strix-devices-v1");
    Declaration out;
    out.source = std::move(source);
    if (const auto* x = find(root, "machine")) out.machine = string(*x, "machine");
    if (const auto* x = find(root, "devices"))
        for (const auto& [id, value] : table(*x, "devices")) out.devices.push_back(parse_device(id, value));
    if (const auto* x = find(root, "device_policies"))
        for (const auto& [name, value] : table(*x, "device_policies")) out.policies.push_back(parse_policy(name, value));
    // Two entries with one identity would make "which entry wins" depend on file order: refuse the file.
    for (std::size_t i = 0; i < out.devices.size(); ++i)
        for (std::size_t j = i + 1; j < out.devices.size(); ++j) {
            const auto& a = out.devices[i];
            const auto& b = out.devices[j];
            if (!a.uuid.empty() && a.uuid == b.uuid) bad("devices." + b.id + ".uuid", "same identity as device " + a.id);
            if (!a.pci.empty() && a.pci == b.pci) bad("devices." + b.id + ".pci", "same identity as device " + a.id);
            if (a.kind == Kind::cpu && b.kind == Kind::cpu) bad("devices." + b.id + ".kind", "second cpu unit (the first is " + a.id + ")");
        }
    if (const auto* x = find(root, "links"))
        for (const auto& [name, value] : table(*x, "links")) {
            auto link = parse_link(name, value);
            for (const auto* end : {&link.a, &link.b}) {
                const auto it = std::find_if(out.devices.begin(), out.devices.end(), [&](const Descriptor& d) { return d.id == *end; });
                if (it == out.devices.end()) bad("links." + name + ".between", "unknown device " + *end);
                if (it->kind == Kind::cpu) bad("links." + name + ".between", "a cpu unit takes no link");
            }
            out.links.push_back(std::move(link));
        }
    if (const auto* x = find(root, "r1_rows_tiles"))
        for (const auto& [name, value] : table(*x, "r1_rows_tiles")) out.r1_rows_tiles.push_back(parse_r1_rows_tiles(name, value));
    // Two entries covering one workload (same device and bank, a shared format) would make the budget depend on which
    // entry comes first: refuse the file.
    for (std::size_t i = 0; i < out.r1_rows_tiles.size(); ++i)
        for (std::size_t j = i + 1; j < out.r1_rows_tiles.size(); ++j) {
            const auto& a = out.r1_rows_tiles[i];
            const auto& b = out.r1_rows_tiles[j];
            if (a.arch == b.arch && a.multiprocessors == b.multiprocessors && a.experts == b.experts &&
                a.hidden == b.hidden && a.intermediate == b.intermediate && a.top_k == b.top_k &&
                (a.formats & b.formats) != 0U)
                bad("r1_rows_tiles." + b.name, "covers the same device, bank and format as r1_rows_tiles." + a.name);
        }
    return out;
}

Declaration load_declaration(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read device declaration " + path);
    std::ostringstream text;
    text << in.rdbuf();
    try {
        return parse_declaration(text.str(), path);
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(path + ": " + e.what());
    }
}

} // namespace strix::device
