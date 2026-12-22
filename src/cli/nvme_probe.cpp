#include "strix/cli/nvme_probe.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winioctl.h>
#endif

namespace strix::cli {
namespace {

bool is_digit(char ch) noexcept {
    return ch >= '0' && ch <= '9';
}

bool is_alpha(char ch) noexcept {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    return out;
}

double default_seq_read_gb_ps(StorageKind kind) noexcept {
    switch (kind) {
    case StorageKind::nvme: return 3.5;
    case StorageKind::sata_ssd: return 0.55;
    case StorageKind::hdd: return 0.18;
    case StorageKind::virtual_fs:
    case StorageKind::unknown: return 0.0;
    }
    return 0.0;
}

double effective_rate(const StorageVolume& vol) noexcept {
    return vol.estimated_seq_read_gb_ps > 0.0 ? vol.estimated_seq_read_gb_ps : default_seq_read_gb_ps(vol.kind);
}

std::string format_gib(std::uint64_t bytes) {
    const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(1);
    oss << gib << " GiB";
    return oss.str();
}

std::string format_factor(double factor) {
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(2);
    oss << factor << "x";
    return oss.str();
}

} // namespace

std::string_view storage_kind_name(StorageKind kind) noexcept {
    switch (kind) {
    case StorageKind::unknown: return "unknown";
    case StorageKind::hdd: return "hdd";
    case StorageKind::sata_ssd: return "sata_ssd";
    case StorageKind::nvme: return "nvme";
    case StorageKind::virtual_fs: return "virtual_fs";
    }
    return "unknown";
}

std::string normalize_physical_device_id(std::string_view raw) {
    while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.front()))) raw.remove_prefix(1);
    while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back()))) raw.remove_suffix(1);
    if (raw.empty()) return {};

    std::string out(raw);
    for (char& ch : out) {
        if (ch == '\\') ch = '/';
    }
    const std::string lower = to_lower_ascii(out);

    // Windows PhysicalDriveN (e.g. \\.\PhysicalDrive0, //./physicaldrive0, or PhysicalDrive0)
    constexpr std::string_view win_dev_prefix = "//./physicaldrive";
    constexpr std::string_view win_short_prefix = "physicaldrive";
    if (lower.starts_with(win_dev_prefix) || lower.starts_with(win_short_prefix)) {
        const std::size_t prefix_len =
            lower.starts_with(win_dev_prefix) ? win_dev_prefix.size() : win_short_prefix.size();
        std::size_t idx = prefix_len;
        while (idx < lower.size() && is_digit(lower[idx])) ++idx;
        if (idx > prefix_len) {
            return "physicaldrive" + lower.substr(prefix_len, idx - prefix_len);
        }
    }

    // Linux NVMe namespace/partition -> controller: /dev/nvme0n1p1, /dev/nvme0n2 -> /dev/nvme0
    constexpr std::string_view nvme_prefix = "/dev/nvme";
    if (lower.starts_with(nvme_prefix)) {
        std::size_t idx = nvme_prefix.size();
        while (idx < lower.size() && is_digit(lower[idx])) ++idx;
        if (idx > nvme_prefix.size() &&
            (idx == lower.size() || lower[idx] == 'n')) {
            return lower.substr(0, idx);
        }
        return lower;
    }

    // Linux SATA/SCSI/virtio partition: /dev/sda1 -> /dev/sda, /dev/vdb2 -> /dev/vdb
    if (lower.starts_with("/dev/sd") || lower.starts_with("/dev/vd") || lower.starts_with("/dev/hd")) {
        std::size_t end = lower.size();
        while (end > 7 && is_digit(lower[end - 1])) --end;
        if (end > 7 && is_alpha(lower[end - 1])) {
            return lower.substr(0, end);
        }
    }

    // Linux mmcblk partition: /dev/mmcblk0p1 -> /dev/mmcblk0
    if (lower.starts_with("/dev/mmcblk")) {
        const std::size_t p_pos = lower.rfind('p');
        if (p_pos != std::string::npos && p_pos + 1 < lower.size()) {
            bool all_digits = true;
            for (std::size_t i = p_pos + 1; i < lower.size(); ++i) {
                if (!is_digit(lower[i])) {
                    all_digits = false;
                    break;
                }
            }
            if (all_digits) return lower.substr(0, p_pos);
        }
    }

    return lower;
}

StripingAdvice advise_weight_striping(const std::vector<StorageVolume>& volumes,
                                      const StripingPolicy& policy) {
    StripingAdvice advice;
    if (volumes.empty()) {
        advice.reason = "no storage volumes detected";
        return advice;
    }

    auto consider = [&](bool nvme_only) {
        std::map<std::string, const StorageVolume*> best_by_device;
        std::vector<std::string> skipped;

        for (const auto& vol : volumes) {
            if (vol.mount_point.empty()) {
                skipped.push_back("empty mount point skipped");
                continue;
            }
            if (vol.kind == StorageKind::virtual_fs || vol.kind == StorageKind::hdd ||
                vol.kind == StorageKind::unknown) {
                skipped.push_back(vol.mount_point + ": ineligible storage kind (" +
                                  std::string(storage_kind_name(vol.kind)) + ")");
                continue;
            }
            if (nvme_only && vol.kind != StorageKind::nvme) {
                skipped.push_back(vol.mount_point + ": skipped because NVMe is preferred (" +
                                  std::string(storage_kind_name(vol.kind)) + ")");
                continue;
            }
            if (!nvme_only && vol.kind == StorageKind::sata_ssd && !policy.allow_sata_ssd) {
                skipped.push_back(vol.mount_point + ": skipped because allow_sata_ssd is false");
                continue;
            }
            if (!nvme_only && vol.kind != StorageKind::nvme && vol.kind != StorageKind::sata_ssd) {
                skipped.push_back(vol.mount_point + ": ineligible storage kind");
                continue;
            }
            if (vol.free_bytes < policy.min_free_bytes) {
                skipped.push_back(vol.mount_point + ": low free space (" + format_gib(vol.free_bytes) +
                                  " < " + format_gib(policy.min_free_bytes) + ")");
                continue;
            }
            const std::string dev_id = normalize_physical_device_id(vol.physical_device_id);
            if (dev_id.empty()) {
                skipped.push_back(vol.mount_point + ": unknown physical device id (refusing to guess)");
                continue;
            }

            auto it = best_by_device.find(dev_id);
            if (it == best_by_device.end()) {
                best_by_device.emplace(dev_id, &vol);
            } else {
                const StorageVolume* prev = it->second;
                const bool take_new = vol.free_bytes > prev->free_bytes ||
                                      (vol.free_bytes == prev->free_bytes &&
                                       vol.mount_point.size() < prev->mount_point.size()) ||
                                      (vol.free_bytes == prev->free_bytes &&
                                       vol.mount_point.size() == prev->mount_point.size() &&
                                       vol.mount_point < prev->mount_point);
                if (take_new) {
                    skipped.push_back(prev->mount_point + ": same physical device as " + vol.mount_point +
                                      " (" + dev_id + ")");
                    it->second = &vol;
                } else {
                    skipped.push_back(vol.mount_point + ": same physical device as " + prev->mount_point +
                                      " (" + dev_id + ")");
                }
            }
        }
        return std::pair{std::move(best_by_device), std::move(skipped)};
    };

    auto [chosen_map, skipped] = consider(policy.require_nvme);
    if (chosen_map.empty() && policy.require_nvme && policy.allow_sata_ssd) {
        auto fallback = consider(false);
        chosen_map = std::move(fallback.first);
        skipped = std::move(fallback.second);
    }

    advice.skipped = std::move(skipped);
    if (chosen_map.empty()) {
        advice.reason = "no eligible distinct physical devices meet free-space and class requirements";
        return advice;
    }

    std::vector<StripingDeviceChoice> candidates;
    candidates.reserve(chosen_map.size());
    for (const auto& [dev_id, vol] : chosen_map) {
        StripingDeviceChoice choice;
        choice.physical_device_id = dev_id;
        choice.mount_point = vol->mount_point;
        choice.kind = vol->kind;
        choice.free_bytes = vol->free_bytes;
        choice.estimated_seq_read_gb_ps = effective_rate(*vol);
        candidates.push_back(std::move(choice));
    }

    std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        if (a.estimated_seq_read_gb_ps != b.estimated_seq_read_gb_ps)
            return a.estimated_seq_read_gb_ps > b.estimated_seq_read_gb_ps;
        if (a.free_bytes != b.free_bytes) return a.free_bytes > b.free_bytes;
        return a.mount_point < b.mount_point;
    });

    if (policy.max_dirs > 0 && candidates.size() > policy.max_dirs) {
        for (std::size_t i = policy.max_dirs; i < candidates.size(); ++i) {
            advice.skipped.push_back(candidates[i].mount_point + ": exceeds max_dirs cap");
        }
        candidates.resize(policy.max_dirs);
    }

    double best_single = 0.0;
    double min_rate = 0.0;
    std::uint64_t total_free = 0;
    advice.weight_dirs.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto& c = candidates[i];
        advice.weight_dirs.push_back(c.mount_point);
        best_single = std::max(best_single, c.estimated_seq_read_gb_ps);
        min_rate = (i == 0) ? c.estimated_seq_read_gb_ps
                            : std::min(min_rate, c.estimated_seq_read_gb_ps);
        total_free += c.free_bytes;
    }

    // Conservative equal-stripe estimate: limited by the slowest participating device (n * min_rate).
    const double aggregate = min_rate * static_cast<double>(candidates.size());
    advice.estimated_aggregate_gb_ps = aggregate;
    advice.estimated_throughput_factor = best_single > 0.0 ? (aggregate / best_single) : 0.0;
    advice.total_free_bytes = total_free;
    const bool meets_required_total =
        policy.required_total_bytes == 0 || advice.total_free_bytes >= policy.required_total_bytes;
    advice.should_stripe = candidates.size() >= 2 && meets_required_total;
    advice.selected = std::move(candidates);

    std::ostringstream reason;
    if (advice.should_stripe) {
        reason << "stripe across " << advice.selected.size() << " distinct physical devices ("
               << format_factor(advice.estimated_throughput_factor) << " conservative equal-stripe estimate, "
               << format_gib(advice.total_free_bytes) << " free)";
    } else if (!meets_required_total) {
        reason << "combined free space (" << format_gib(advice.total_free_bytes)
               << ") below required " << format_gib(policy.required_total_bytes)
               << "; striping not recommended";
    } else {
        reason << "single eligible physical device (" << advice.selected.front().mount_point
               << ", " << format_gib(advice.total_free_bytes) << " free); striping not recommended";
    }
    advice.reason = reason.str();
    return advice;
}

std::string format_weight_dirs_flag(const StripingAdvice& advice) {
    if (advice.weight_dirs.empty()) return {};
    std::string out = "--weight-dirs ";
    for (std::size_t i = 0; i < advice.weight_dirs.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += advice.weight_dirs[i];
    }
    return out;
}

std::vector<StorageVolume> probe_storage_volumes() {
    std::vector<StorageVolume> volumes;
#if defined(__linux__)
    std::ifstream mounts("/proc/mounts");
    if (!mounts) return volumes;
    std::string dev, mount_point, fs_type;
    std::string rest;
    while (mounts >> dev >> mount_point >> fs_type) {
        std::getline(mounts, rest);
        if (!dev.starts_with("/dev/")) continue;
        if (fs_type == "tmpfs" || fs_type == "devtmpfs" || fs_type == "squashfs" || fs_type == "overlay") continue;

        StorageVolume vol;
        vol.mount_point = mount_point;
        vol.physical_device_id = normalize_physical_device_id(dev);

        std::string sys_name = vol.physical_device_id;
        if (sys_name.starts_with("/dev/")) sys_name = sys_name.substr(5);
        if (sys_name.starts_with("nvme")) {
            vol.kind = StorageKind::nvme;
        } else {
            std::ifstream rot("/sys/class/block/" + sys_name + "/queue/rotational");
            int rotational = -1;
            if (rot >> rotational) {
                vol.kind = rotational == 0 ? StorageKind::sata_ssd : StorageKind::hdd;
            }
        }
        std::error_code ec;
        const auto sp = std::filesystem::space(mount_point, ec);
        if (!ec) {
            vol.total_bytes = sp.capacity;
            vol.free_bytes = sp.available;
        }
        vol.estimated_seq_read_gb_ps = default_seq_read_gb_ps(vol.kind);
        volumes.push_back(std::move(vol));
    }
#elif defined(_WIN32)
    const DWORD mask = GetLogicalDrives();
    for (int i = 0; i < 26; ++i) {
        if ((mask & (1U << i)) == 0) continue;
        const char letter = static_cast<char>('A' + i);
        std::string root;
        root.push_back(letter);
        root += ":\\";
        if (GetDriveTypeA(root.c_str()) != DRIVE_FIXED) continue;

        StorageVolume vol;
        vol.mount_point = root;
        ULARGE_INTEGER free_avail{}, total_bytes{}, total_free{};
        if (GetDiskFreeSpaceExA(root.c_str(), &free_avail, &total_bytes, &total_free)) {
            vol.free_bytes = free_avail.QuadPart;
            vol.total_bytes = total_bytes.QuadPart;
        }

        std::string vol_path = "\\\\.\\";
        vol_path.push_back(letter);
        vol_path.push_back(':');
        HANDLE handle = CreateFileA(vol_path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                    nullptr, OPEN_EXISTING, 0, nullptr);
        if (handle != INVALID_HANDLE_VALUE) {
            STORAGE_DEVICE_NUMBER sdn{};
            DWORD bytes = 0;
            if (DeviceIoControl(handle, IOCTL_STORAGE_GET_DEVICE_NUMBER, nullptr, 0,
                                &sdn, sizeof(sdn), &bytes, nullptr)) {
                vol.physical_device_id =
                    normalize_physical_device_id("PhysicalDrive" + std::to_string(sdn.DeviceNumber));
            }
            STORAGE_PROPERTY_QUERY query{};
            query.PropertyId = StorageDeviceProperty;
            query.QueryType = PropertyStandardQuery;
            alignas(STORAGE_DEVICE_DESCRIPTOR) char buf[1024]{};
            if (DeviceIoControl(handle, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query),
                                buf, sizeof(buf), &bytes, nullptr)) {
                const auto* desc = reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR*>(buf);
                if (desc->BusType == BusTypeNvme) vol.kind = StorageKind::nvme;
                else if (desc->BusType == BusTypeSata || desc->BusType == BusTypeSas) {
                    DEVICE_SEEK_PENALTY_DESCRIPTOR seek{};
                    STORAGE_PROPERTY_QUERY sq{};
                    sq.PropertyId = StorageDeviceSeekPenaltyProperty;
                    sq.QueryType = PropertyStandardQuery;
                    if (DeviceIoControl(handle, IOCTL_STORAGE_QUERY_PROPERTY, &sq, sizeof(sq),
                                        &seek, sizeof(seek), &bytes, nullptr)) {
                        vol.kind = seek.IncursSeekPenalty ? StorageKind::hdd : StorageKind::sata_ssd;
                    } else {
                        vol.kind = StorageKind::unknown;
                    }
                }
            }
            CloseHandle(handle);
        }
        vol.estimated_seq_read_gb_ps = default_seq_read_gb_ps(vol.kind);
        volumes.push_back(std::move(vol));
    }
#endif
    return volumes;
}

} // namespace strix::cli
