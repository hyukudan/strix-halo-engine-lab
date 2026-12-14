#include "strix/device/intel_enumerator.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#ifdef _WIN32
#define STRIX_POPEN _popen
#define STRIX_PCLOSE _pclose
#define STRIX_NULL_DEVICE "NUL"
#else
#define STRIX_POPEN popen
#define STRIX_PCLOSE pclose
#define STRIX_NULL_DEVICE "/dev/null"
#endif

namespace strix::device {
namespace {
std::string_view trim(std::string_view text) {
    constexpr std::string_view space = " \t\r";
    const auto first = text.find_first_not_of(space);
    return first == std::string_view::npos ? std::string_view{} :
        text.substr(first, text.find_last_not_of(space) - first + 1);
}

std::vector<std::string> split(std::string_view line) {
    std::vector<std::string> out;
    for (;;) {
        line = trim(line);
        std::string field;
        if (line.starts_with('"')) {
            line.remove_prefix(1);
            for (;;) {
                const auto end = line.find('"');
                if (end == std::string_view::npos) throw std::invalid_argument("xpu-smi: unclosed quote");
                field.append(line.substr(0, end));
                line.remove_prefix(end + 1);
                if (!line.starts_with('"')) break;
                field.push_back('"');
                line.remove_prefix(1);
            }
            line = trim(line);
            if (!line.empty() && line.front() != ',') throw std::invalid_argument("xpu-smi: trailing quoted data");
        } else {
            const auto part = line.substr(0, line.find(','));
            if (part.find('"') != std::string_view::npos) throw std::invalid_argument("xpu-smi: unexpected quote");
            field = part;
            line.remove_prefix(part.size());
        }
        out.emplace_back(trim(field));
        if (line.empty()) return out;
        line.remove_prefix(1);
    }
}

std::string lower(std::string_view text) {
    std::string result(text);
    for (auto& c : result)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return result;
}

template<class T>
T number(std::string_view text, int base, const char* field) {
    if (text.empty()) throw std::invalid_argument(field);
    T value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value, base);
    if (result.ec != std::errc{} || result.ptr != end) throw std::invalid_argument(field);
    return value;
}

std::uint64_t parse_memory(std::string_view text) {
    if (text.empty()) throw std::invalid_argument("missing memory");
    double value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || !std::isfinite(value) || value < 0.0) throw std::invalid_argument("memory");
    const auto unit = lower(trim(text.substr(static_cast<std::size_t>(result.ptr - text.data()))));
    double scale = 1.0;
    if (unit.empty() || unit == "mib") scale = 0x1p20;
    else if (unit == "gib") scale = 0x1p30;
    else if (unit == "kib") scale = 0x1p10;
    else if (unit == "mb") scale = 1e6;
    else if (unit == "gb") scale = 1e9;
    else if (unit == "kb") scale = 1e3;
    else if (unit != "b") throw std::invalid_argument("memory unit");
    const double rounded = std::floor(value * scale + 0.5);
    // 2^64 is an exact exclusive bound. double(UINT64_MAX) rounds up to it.
    if (!std::isfinite(rounded) || rounded >= 0x1p64) throw std::invalid_argument("memory range");
    return static_cast<std::uint64_t>(rounded);
}

struct Columns {
    static constexpr auto absent = std::string_view::npos;
    std::size_t count = 0, index = absent, name = absent, uuid = absent, pci = absent, id = absent, memory = absent;

    void read(const std::vector<std::string>& fields) {
        count = fields.size();
        for (std::size_t i = 0; i < count; ++i) {
            const auto set = [i](std::size_t& column) {
                if (column != absent) throw std::invalid_argument("xpu-smi: duplicate inventory column");
                column = i;
            };
            const auto label = lower(fields[i]);
            if (label == "device id") set(index);
            else if (label == "device name") set(name);
            else if (label == "uuid" || label == "soc uuid" || label == "device uuid") set(uuid);
            else if (label == "pci bdf address" || label == "pci bdf") set(pci);
            else if (label == "pci device id") set(id);
            else if (label == "memory physical size" || label == "memory physical size (mib)") set(memory);
        }
        if (index == absent || name == absent || id == absent || memory == absent || (pci == absent && uuid == absent))
            throw std::invalid_argument("xpu-smi: incomplete inventory, need device ID, name, UUID or PCI BDF, PCI device ID and physical memory");
    }
};
} // namespace

std::string intel_arch_from_device_id(std::uint32_t id) {
    // Family by the high byte of the PCI device id (Linux i915/xe and Windows driver tables).
    if (id > 0xffffU) return {};
    switch (id & 0xff00U) {
        case 0xe200U: return "xe2-bmg"; // Arc B-series discrete (Battlemage)
        case 0x6400U: return "xe2-lnl"; // Lunar Lake integrated (Arc 130V/140V)
        case 0xb000U: return "xe3-ptl"; // Panther Lake integrated (Arc B370/B390)
        default: return {};
    }
}

bool intel_arch_integrated(std::string_view arch) noexcept { return arch == "xe2-lnl" || arch == "xe3-ptl"; }

std::vector<Visible> parse_xpu_smi(std::string_view csv) {
    std::vector<Visible> out;
    Columns cols;
    while (!csv.empty()) {
        const auto end = csv.find('\n');
        const auto line = csv.substr(0, end);
        csv.remove_prefix(end == std::string_view::npos ? csv.size() : end + 1);
        if (trim(line).empty()) continue;
        const auto fields = split(line);
        if (!cols.count) {
            cols.read(fields);
            continue;
        }
        if (fields.size() != cols.count) throw std::invalid_argument("xpu-smi: incomplete inventory row");
        Visible v;
        v.vendor = Vendor::intel;
        try {
            v.ordinal = number<int>(fields[cols.index], 10, "index");
            if (v.ordinal < 0) throw std::invalid_argument("index");
            v.name = fields[cols.name];
            if (v.name.empty()) throw std::invalid_argument("missing name");
            if (cols.uuid != Columns::absent && !fields[cols.uuid].empty()) v.uuid = normalise_uuid(fields[cols.uuid]);
            if (cols.pci != Columns::absent && !fields[cols.pci].empty()) v.pci = normalise_pci(fields[cols.pci]);
            if (v.uuid.empty() && v.pci.empty()) throw std::invalid_argument("missing UUID and PCI BDF");
            v.memory_bytes = parse_memory(fields[cols.memory]);
            std::string_view id = fields[cols.id];
            if (id.starts_with("0x") || id.starts_with("0X")) id.remove_prefix(2);
            v.arch = intel_arch_from_device_id(number<std::uint16_t>(id, 16, "PCI device ID"));
            v.integrated = intel_arch_integrated(v.arch);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument("xpu-smi: unexpected line (" + std::string(e.what()) + ")");
        }
        for (const auto& seen : out)
            if (seen.ordinal == v.ordinal || (!v.uuid.empty() && seen.uuid == v.uuid) || (!v.pci.empty() && seen.pci == v.pci))
                throw std::invalid_argument("xpu-smi: duplicate ordinal, UUID or PCI BDF");
        out.push_back(std::move(v));
    }
    return out;
}

std::optional<std::vector<Visible>> query_xpu_smi(std::string* diagnostic) {
    if (diagnostic) diagnostic->clear();
    const auto failed = [diagnostic](const char* reason) {
        if (diagnostic) *diagnostic = reason;
        return std::nullopt;
    };
    const auto command = std::string(xpu_smi_discovery_command) + " 2>" STRIX_NULL_DEVICE;
    std::FILE* pipe = STRIX_POPEN(command.c_str(), "r");
    if (!pipe) return failed("xpu-smi: cannot start discovery");
    std::string text;
    char buffer[512];
    while (std::fgets(buffer, sizeof buffer, pipe)) text += buffer;
    const bool read_failed = std::ferror(pipe) != 0;
    if (STRIX_PCLOSE(pipe) != 0 || read_failed) return failed("xpu-smi: utility unavailable or discovery failed");
    try {
        auto devices = parse_xpu_smi(text);
        if (devices.empty()) return failed("xpu-smi: empty inventory");
        return devices;
    } catch (const std::invalid_argument& e) {
        return failed(e.what());
    }
}

std::string level_zero_selector(int ordinal) { return "level_zero:" + std::to_string(ordinal); }

} // namespace strix::device
