#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strix::cli {

enum class StorageKind { unknown, hdd, sata_ssd, nvme, virtual_fs };

[[nodiscard]] std::string_view storage_kind_name(StorageKind kind) noexcept;

struct StorageVolume {
    std::string mount_point;
    std::string physical_device_id;
    std::string model;
    StorageKind kind = StorageKind::unknown;
    std::uint64_t total_bytes = 0;
    std::uint64_t free_bytes = 0;
    double estimated_seq_read_gb_ps = 0.0;
};

struct StripingPolicy {
    std::uint64_t min_free_bytes = 10ULL * 1024ULL * 1024ULL * 1024ULL; // 10 GiB
    std::uint64_t required_total_bytes = 0;
    bool require_nvme = true;
    bool allow_sata_ssd = false;
    std::size_t max_dirs = 8;
};

struct StripingDeviceChoice {
    std::string physical_device_id;
    std::string mount_point;
    StorageKind kind = StorageKind::unknown;
    std::uint64_t free_bytes = 0;
    double estimated_seq_read_gb_ps = 0.0;
};

struct StripingAdvice {
    std::vector<StripingDeviceChoice> selected;
    std::vector<std::string> weight_dirs;
    double estimated_throughput_factor = 0.0;
    double estimated_aggregate_gb_ps = 0.0;
    std::uint64_t total_free_bytes = 0;
    bool should_stripe = false;
    std::string reason;
    std::vector<std::string> skipped;
};

// Normalizes OS-specific device/partition paths to a canonical physical device key so two
// partitions on the same SSD/NVMe (e.g. /dev/nvme0n1p1 and /dev/nvme0n1p2) map to the same ID.
[[nodiscard]] std::string normalize_physical_device_id(std::string_view raw);

// Groups candidate volumes by distinct physical device, excludes low-space and ineligible
// devices, and recommends at most one mount point per physical device for --weight-dirs.
[[nodiscard]] StripingAdvice advise_weight_striping(const std::vector<StorageVolume>& volumes,
                                                    const StripingPolicy& policy = {});

// Formats a CLI flag snippet (e.g. "--weight-dirs /mnt/a,/mnt/b") from striping advice.
[[nodiscard]] std::string format_weight_dirs_flag(const StripingAdvice& advice);

// Best-effort cross-platform storage probe for local NVMe/SSD mounts.
// Returns an empty vector on unsupported platforms or when enumeration is unavailable.
[[nodiscard]] std::vector<StorageVolume> probe_storage_volumes();

} // namespace strix::cli
