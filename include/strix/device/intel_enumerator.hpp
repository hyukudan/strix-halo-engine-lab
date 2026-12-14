#pragma once
// Intel GPU side of the device gate (vendor intel): Arc B-series (Xe2, BMG), Lunar Lake (Xe2, LNL) and Panther Lake
// (Xe3, PTL) GPUs. Two sources, as for NVIDIA (nvidia_smi.cpp + cuda_enumerator.hpp):
//   1. xpu-smi (host only, src/device/xpu_smi.cpp) lists inventory without loading the SYCL runtime.
//   2. SyclEnumerator (STRIX_HAVE_SYCL only) binds an actual Level Zero device under the caller's visibility rules.
//      Discovery indices and runtime ordinals are independent.
// The arch string is derived from the PCI device id ("xe2-bmg", "xe2-lnl", "xe3-ptl"); the backend selects its
// specialisation by that capability, never by model.
#include "strix/device/gate.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::device {

// Arch family for an Intel GPU PCI device id; empty when the id is not a known Xe2/Xe3 part.
[[nodiscard]] std::string intel_arch_from_device_id(std::uint32_t pci_device_id);
// True for the integrated families (memory is host LPDDR5X, as on Strix Halo).
[[nodiscard]] bool intel_arch_integrated(std::string_view arch) noexcept;

// Device ID, name, SOC UUID, PCI BDF, physical memory and PCI device ID.
inline constexpr char xpu_smi_discovery_command[] = "xpu-smi discovery --dump 1,2,4,11,16,24";
// Header driven. The physical memory column defaults to MiB. Explicit IEC
// suffixes are binary and SI suffixes decimal. Malformed inventory throws.
[[nodiscard]] std::vector<Visible> parse_xpu_smi(std::string_view csv);
[[nodiscard]] std::optional<std::vector<Visible>> query_xpu_smi(std::string* diagnostic = nullptr);

// ONEAPI_DEVICE_SELECTOR value that exposes only one Level Zero device to the SYCL runtime.
[[nodiscard]] std::string level_zero_selector(int ordinal);

} // namespace strix::device

#if defined(STRIX_HAVE_SYCL) && STRIX_HAVE_SYCL
#include <sycl/sycl.hpp>

namespace strix::device {

[[nodiscard]] inline bool intel_level_zero(const sycl::device& d) {
    return d.get_backend() == sycl::backend::ext_oneapi_level_zero &&
           d.get_info<sycl::info::device::vendor_id>() == 0x8086U;
}

class SyclEnumerator final : public Enumerator {
public:
    [[nodiscard]] Vendor vendor() const noexcept override { return Vendor::intel; }
    [[nodiscard]] std::vector<Visible> enumerate() override {
        std::vector<Visible> out;
        devices_.clear();
        for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
            if (d.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
            devices_.push_back(d);
            if (!intel_level_zero(d)) continue;
            Visible v;
            v.ordinal = static_cast<int>(devices_.size() - 1);
            v.vendor = Vendor::intel;
            v.name = d.get_info<sycl::info::device::name>();
            v.memory_bytes = d.get_info<sycl::info::device::global_mem_size>();
            if (d.has(sycl::aspect::ext_intel_device_info_uuid)) {
                const auto id = d.get_info<sycl::ext::intel::info::device::uuid>();
                v.uuid = uuid_from_bytes(id.data());
            }
            if (d.has(sycl::aspect::ext_intel_pci_address))
                v.pci = normalise_pci(d.get_info<sycl::ext::intel::info::device::pci_address>());
            if (d.has(sycl::aspect::ext_intel_device_id))
                v.arch = intel_arch_from_device_id(d.get_info<sycl::ext::intel::info::device::device_id>());
            v.integrated = intel_arch_integrated(v.arch);
            out.push_back(std::move(v));
        }
        return out;
    }

    // Use this same snapshot for queue construction, even if a subsequent
    // driver enumeration would return the devices in a different order.
    [[nodiscard]] const sycl::device& selected(int ordinal) const {
        return devices_.at(static_cast<std::size_t>(ordinal));
    }

private:
    std::vector<sycl::device> devices_;
};

} // namespace strix::device
#endif
