#pragma once

#include "strix/env_flags.hpp"
#include "strix/session/kv_virtual_pool.hpp"

#include <algorithm>
#include <charconv>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::session {

// One pool budget. The binding supplies memory topology and extent geometry.
struct KvVirtualOptions {
    bool enabled = false;
    std::uint64_t kv_ram_gib = 0;
    bool uma = false;
    std::string kv_disk_dir;
    std::uint32_t super_extent_bytes = 8192; // Qwen4. Hy4.1 packs eight records in 36864.
};

inline std::uint64_t kv_ram_bytes(std::uint64_t gib) {
    if (gib > (UINT64_MAX >> 30))
        throw std::invalid_argument("--kv-ram-gib exceeds byte range");
    return gib << 30;
}

// Borrow argv until resolution. Leave unrelated flags for the enclosing parser.
struct KvVirtualCli {
    std::optional<std::string_view> ram, disk;

    bool consume(int argc, const char* const* argv, int& index) {
        const std::string_view flag = argv[index];
        if (flag != "--kv-ram-gib" && flag != "--kv-disk-dir") return false;
        if (index + 1 >= argc || std::string_view(argv[index + 1]).starts_with("--"))
            throw std::invalid_argument(std::string(flag) + " requires a value");
        (flag == "--kv-ram-gib" ? ram : disk) = argv[++index];
        return true;
    }
};

// Explicit CLI values take precedence over the environment.
// A positive budget opts in. Zero restores the binding's enable policy.
inline KvVirtualOptions parse_virtual_kv_options(
    KvVirtualOptions defaults, KvVirtualCli cli = {}) {
    auto [ram, disk] = cli;
    if (!ram) {
        if (const char* value = envcfg::text("STRIX_KV_RAM_GIB"); value && *value) ram = value;
    }
    if (!disk) {
        if (const char* value = envcfg::text("STRIX_KV_DISK_DIR"); value && *value) disk = value;
    }
    if (ram) {
        if (ram->empty()) throw std::invalid_argument("--kv-ram-gib requires a value");
        const auto end = ram->data() + ram->size();
        const auto result = std::from_chars(ram->data(), end, defaults.kv_ram_gib);
        if (result.ec != std::errc{} || result.ptr != end)
            throw std::invalid_argument("--kv-ram-gib requires an unsigned integer");
    }
    kv_ram_bytes(defaults.kv_ram_gib);
    defaults.enabled = defaults.enabled || defaults.kv_ram_gib != 0;
    if (disk) {
        if (disk->empty() || disk->find('\0') != std::string_view::npos)
            throw std::invalid_argument("--kv-disk-dir requires a directory");
        defaults.kv_disk_dir = *disk;
    }
    return defaults;
}

struct KvVirtualPlan {
    KvVirtualConfig pool;
    KvVirtualAccounting accounting;
    std::string disk_dir;
};

// L2 holds logical records. Only disk I/O groups them into super-extents.
// DMA staging remains separate from the L2 cap, including on UMA.
inline std::optional<KvVirtualPlan> resolve_virtual_kv(
    const KvVirtualOptions& options, KvVirtualConfig pool) {
    const auto bytes = kv_ram_bytes(options.kv_ram_gib);
    if (!options.enabled) return std::nullopt;
    if (!((pool.block_bytes == 8192 &&
           (options.super_extent_bytes == 8192 || options.super_extent_bytes == 65536)) ||
          (pool.block_bytes == 4608 && options.super_extent_bytes == 36864)))
        throw std::invalid_argument("unsupported virtual KV block and super-extent sizes");
    pool.uma = options.uma;
    pool.host_slots = pool.uma ? 0 : static_cast<std::uint32_t>(
        std::min<std::uint64_t>(pool.blocks, bytes / pool.block_bytes));
    pool.enable_host_l2 = pool.host_slots != 0;
    if (!pool.uma && !pool.enable_host_l2)
        throw std::invalid_argument("discrete virtual KV requires a positive host budget");
    return KvVirtualPlan{pool, plan_virtual_kv(pool), options.kv_disk_dir};
}

// Single-session decode estimate. Share one host budget across layers, with
// one provisional block and one selected working set per layer. Multi-row
// admission still needs the actual verify/prefill union and buffer bindings.
inline std::optional<KvVirtualPlan> plan_sparse_decode_kv(
    KvVirtualOptions options, bool integrated, std::uint64_t context,
    std::uint64_t layers, std::uint64_t group, std::uint64_t token_budget,
    std::uint64_t bytes_per_token) {
    if (!options.enabled) return std::nullopt;
    if (group != 4 || bytes_per_token != 2048 || !context || !layers || token_budget < group)
        throw std::invalid_argument("unsupported virtual KV decode geometry");
    const auto blocks = 1 + (context - 1) / group;
    if (blocks > UINT32_MAX / layers)
        throw std::invalid_argument("virtual KV directory exceeds block range");
    const auto selected = std::min(blocks, token_budget / group);
    options.uma = integrated;
    return resolve_virtual_kv(options, {
        static_cast<std::uint32_t>(blocks * layers), 8192, static_cast<std::uint32_t>(layers),
        static_cast<std::uint32_t>(selected * layers), static_cast<std::uint32_t>(selected),
        false, false, 0, {}, {}});
}

} // namespace strix::session
