#include "strix/device/budget.hpp"

#include "strix/device/profiles.hpp"
#include "strix/hip/arch.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace strix::device {
namespace {

std::string gib_text(std::uint64_t bytes) {
    std::ostringstream os;
    os.precision(4);
    os << static_cast<double>(bytes) / 1073741824.0;
    return os.str();
}

std::string json_text(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}

} // namespace

std::uint64_t gib_bytes(double gib, const std::string& field) {
    const double bytes = std::round(gib * 1073741824.0);
    if (!std::isfinite(bytes) || bytes < 1.0 || bytes >= 0x1p64)
        throw std::invalid_argument(field + ": expected a positive GiB value representable in bytes");
    return static_cast<std::uint64_t>(bytes);
}

double parse_total_gib(const std::string& flag, const std::string& text) {
    if (text == "none") return -1.0;
    std::size_t used = 0;
    double v = 0;
    try {
        v = std::stod(text, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used != text.size() || !std::isfinite(v) || v <= 0.0)
        throw std::invalid_argument(flag + ": expected a positive GiB value or none, got '" + text + "'");
    (void)gib_bytes(v, flag);
    return v;
}

MemoryBudget resolve_budget(const Descriptor& gpu, const Descriptor* host, std::uint64_t physical,
                            const BudgetOverrides& overrides) {
    MemoryBudget b;
    b.device_id = gpu.id;
    b.profile = gpu.profile;
    const auto& snapshot = gpu.observation;
    const bool projected = gpu.planned && snapshot.visible_bytes && !physical;
    if (projected) physical = snapshot.visible_bytes;
    b.physical_device_bytes = physical;
    const Profile* p = gpu.profile.empty() ? nullptr : find_profile(gpu.profile);
    if (p) {
        b.installed_bytes = p->installed_bytes;
        b.bandwidth_gbytes_ps = p->memory_gbytes_ps;
        b.units = p->units;
    }
    if (gpu.bandwidth_gbytes_ps > 0) b.bandwidth_gbytes_ps = gpu.bandwidth_gbytes_ps;
    if (gpu.units > 0) b.units = gpu.units;

    if (overrides.vram_total_gib) {
        b.device_bytes = *overrides.vram_total_gib > 0 ? gib_bytes(*overrides.vram_total_gib, overrides.vram_from) : 0;
        b.device_source = *overrides.vram_total_gib > 0 ? overrides.vram_from : overrides.vram_from + " none";
    } else if (gpu.budget_bytes) {
        b.device_bytes = gpu.budget_bytes;
        b.device_source = "devices." + gpu.id + ".memory_gib";
    } else if (projected) {
        b.device_bytes = gpu.memory_bytes;
        b.device_source = "observed device";
    } else if (p && p->memory_bytes) {
        b.device_bytes = p->memory_bytes;
        b.device_source = "profile " + gpu.profile;
        if (p->unified && p->memory_source == "specified" && physical && physical < b.device_bytes) {
            b.device_bytes = physical;
            b.device_source = "visible device";
        }
    }
    if (overrides.vram_total_gib || gpu.budget_bytes) b.operator_device_bytes = b.device_bytes;
    if (!overrides.vram_total_gib && b.device_bytes && physical && b.device_bytes > physical)
        throw std::invalid_argument("device " + gpu.id + ": " + b.device_source + " is " + gib_text(b.device_bytes) +
                                    " GiB but the card reports " + gib_text(physical) +
                                    " GiB; a declared budget cannot exceed the card");

    if (projected && snapshot.free_bytes) {
        const auto pool = b.device_pool(snapshot.free_bytes);
        if (!pool) throw std::invalid_argument("device " + gpu.id + ": inconsistent free memory");
        b.available_device_bytes = pool->free_bytes;
    }
    if (overrides.ram_total_gib) {
        b.host_bytes = *overrides.ram_total_gib > 0 ? gib_bytes(*overrides.ram_total_gib, overrides.ram_from) : 0;
        b.host_source = *overrides.ram_total_gib > 0 ? overrides.ram_from : overrides.ram_from + " none";
    } else if (host && host->budget_bytes) {
        b.host_bytes = host->budget_bytes;
        b.host_source = "devices." + host->id + ".memory_gib";
    }
    return b;
}

UmaBudget resolve_uma(const MemoryBudget& budget, std::optional<std::uint64_t> host_total,
                      std::optional<std::uint64_t> host_available, std::optional<std::uint64_t> aperture) {
    constexpr auto target = hip::arch::Tuning::value;
    static const auto& reference = describe_hip_profile(target.name, target.compute_units, true);
    if (reference.prefill_uma_bytes < (1U << 20))
        throw std::logic_error("missing reference UMA prefill policy");

    if (budget.host_capped() || (host_total && host_available)) {
        const auto host = capped_pool(host_total, host_available, budget.host_bytes);
        host_total = host ? std::optional(host->total_bytes) : std::nullopt;
        host_available = host ? std::optional(host->free_bytes) : std::nullopt;
    }
    // The reference profile's historical visible size is a planning value. Keep
    // the live GTT reading in its receipt unless an operator actually set a quota.
    if (aperture && budget.device_capped() && (budget.operator_device_bytes || budget.profile != reference.name))
        aperture = std::min(*aperture, budget.device_limit());

    auto limit = reference.prefill_uma_bytes;
    // Keep the incumbent host envelope and the independent GTT fit. A larger declared profile
    // needs corroborating host, runtime and aperture observations before it can enlarge that envelope.
    if (budget.installed_bytes > reference.installed_bytes && host_total.value_or(0) > reference.installed_bytes &&
        budget.physical_device_bytes > reference.installed_bytes && aperture.value_or(0) > reference.installed_bytes)
        limit = std::min({budget.installed_bytes, budget.device_limit(), *host_total, *aperture});
    if (budget.operator_device_bytes) limit = std::min(limit, budget.operator_device_bytes);
    if (budget.host_bytes) limit = std::min(limit, budget.host_bytes);
    return {host_total, host_available, aperture, {limit, reference.prefill_uma_bytes}};
}

std::string MemoryBudget::json() const {
    std::ostringstream os;
    os << "{\"schema\":\"strix-memory-budget-v1\",\"device\":" << json_text(device_id) << ",\"profile\":" << json_text(profile)
       << ",\"device_bytes\":" << device_bytes << ",\"device_source\":" << json_text(device_source)
       << ",\"host_bytes\":" << host_bytes << ",\"host_source\":" << json_text(host_source)
       << ",\"physical_device_bytes\":" << physical_device_bytes << ",\"emulated\":" << (emulated() ? "true" : "false")
       << ",\"bandwidth_gbytes_ps\":" << bandwidth_gbytes_ps << ",\"units\":" << units;
    if (available_device_bytes) os << ",\"available_device_bytes\":" << *available_device_bytes;
    os << "}";
    return os.str();
}

} // namespace strix::device
