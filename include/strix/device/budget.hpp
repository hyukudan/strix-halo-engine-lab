#pragma once

#include "strix/device/declaration.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

// strix-memory-budget-v1: the ONE place a route learns how much device memory and host RAM it may plan for.
// Every GPU binary binds its card through the start gate (gate.hpp); the bound entry's `profile` / `memory_gib` and
// the cpu unit's `memory_gib` resolve here, once, and the same record reaches the CLI and the server of a family.
//
// Precedence, per side: an operator override (the routes' --vram-total-gib / --ram-total-gib and their env twins) >
// the entry's memory_gib > the profile's memory > no cap (today's path: the route uses what the card has free).
// An explicit declaration above visible memory is refused. Specified installed UMA is a planning ceiling:
// the actual aperture can be smaller. Legacy total overrides keep their spelling and emulation semantics.
namespace strix::device {

struct BudgetOverrides {
    // nullopt = not given; <= 0 = given as "none" (no cap); > 0 = the cap in GiB.
    std::optional<double> vram_total_gib, ram_total_gib;
    std::string vram_from = "--vram-total-gib", ram_from = "--ram-total-gib";
};

// A snapshot is separate from the durable binding. Missing readings stay unknown, including when a
// ceiling is given. A known zero free count is exhaustion. Never add overlapping host and GPU views.
struct MemoryPool {
    std::uint64_t total_bytes, free_bytes;
    [[nodiscard]] std::uint64_t remaining(std::uint64_t reserve) const noexcept {
        return free_bytes - std::min(free_bytes, reserve);
    }
};

[[nodiscard]] inline std::optional<MemoryPool> capped_pool(std::optional<std::uint64_t> total,
                                                          std::optional<std::uint64_t> available,
                                                          std::uint64_t cap = 0) noexcept {
    if (!total || !*total || !available || *available > *total) return std::nullopt;
    const auto used = *total - *available;
    const auto upper = cap ? std::min(*total, cap) : *total;
    return MemoryPool{upper, upper - std::min(upper, used)};
}

struct MemoryBudget {
    std::uint64_t device_bytes = 0; // 0 = no cap
    std::uint64_t host_bytes = 0;   // 0 = no cap
    std::uint64_t physical_device_bytes = 0; // runtime-visible total (v1 receipt name), never installed DRAM
    std::string device_source = "none", host_source = "none";
    std::string device_id, profile;
    double bandwidth_gbytes_ps = 0; // the profile's (or the entry's override); 0 = unknown
    std::uint32_t units = 0;

    // A profile may describe installed capacity or measured visibility. Neither is an operator quota.
    std::uint64_t installed_bytes = 0;
    std::uint64_t operator_device_bytes = 0;
    // Only set for a plan with a supplied snapshot. Zero is an exhausted device.
    std::optional<std::uint64_t> available_device_bytes{};
    [[nodiscard]] std::uint64_t device_limit() const noexcept {
        if (!physical_device_bytes) return device_bytes;
        return device_bytes ? std::min(device_bytes, physical_device_bytes) : physical_device_bytes;
    }
    [[nodiscard]] std::optional<MemoryPool> device_pool(std::optional<std::uint64_t> available) const noexcept {
        return capped_pool(physical_device_bytes, available, device_bytes);
    }

    [[nodiscard]] bool device_capped() const noexcept { return device_bytes != 0; }
    [[nodiscard]] bool host_capped() const noexcept { return host_bytes != 0; }
    [[nodiscard]] bool emulated() const noexcept {
        return device_capped() && physical_device_bytes != 0 && device_bytes < physical_device_bytes;
    }
    // GiB values in the routes' flag convention: < 0 = no cap.
    [[nodiscard]] double device_gib() const noexcept { return device_capped() ? static_cast<double>(device_bytes) / 1073741824.0 : -1.0; }
    [[nodiscard]] double host_gib() const noexcept { return host_capped() ? static_cast<double>(host_bytes) / 1073741824.0 : -1.0; }
    [[nodiscard]] std::string json() const; // {"schema":"strix-memory-budget-v1",...}
};

// Host backing policy for automatic UMA prefill. The aperture and current host availability
// are checked independently by the workload. The reference keeps incumbent workspace fractions.
struct UmaPrefillPolicy {
    std::uint64_t ceiling_bytes;
    std::uint64_t reference_bytes;
};
struct UmaBudget {
    std::optional<std::uint64_t> host_total, host_available, aperture;
    UmaPrefillPolicy prefill;
};
// The caller retains the original aperture usage. A host cap needs both readings to preserve current use.
[[nodiscard]] UmaBudget resolve_uma(const MemoryBudget& budget = {},
                                    std::optional<std::uint64_t> host_total = {},
                                    std::optional<std::uint64_t> host_available = {},
                                    std::optional<std::uint64_t> aperture = {});

// gpu: the bound (or planned) GPU entry; host: the declared cpu unit or nullptr; physical: the card's reported memory
// (0 = unknown, e.g. planning). An observed topology can supply the visible total and free bytes.
// An explicit memory_gib above visibility is refused. Specified unified capacity is bounded by visibility.
[[nodiscard]] MemoryBudget resolve_budget(const Descriptor& gpu, const Descriptor* host, std::uint64_t physical,
                                          const BudgetOverrides& overrides = {});

// Shared by declarations, topology and total overrides. A positive cap must round to at least one byte.
[[nodiscard]] std::uint64_t gib_bytes(double gib, const std::string& field);

// The flag form every route shares: "none" -> <= 0, a positive number -> GiB; throws std::invalid_argument otherwise.
[[nodiscard]] double parse_total_gib(const std::string& flag, const std::string& text);

} // namespace strix::device
