#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strix::cli {

enum class LinkHealth { ok, warn, fail, skip };

enum class ClxState { unknown, enabled, disabled, unsupported };

enum class GpuPollState { unknown, on, off, unsupported };

struct Usb4LinkObservation {
    std::string name;
    std::string peer;
    std::optional<double> rx_gbps_per_lane;
    std::optional<double> tx_gbps_per_lane;
    std::uint32_t rx_lanes = 0;
    std::uint32_t tx_lanes = 0;
};

struct NetdevErrorSample {
    std::string name;
    bool carrier_up = false;
    std::uint64_t rx_packets = 0;
    std::uint64_t rx_errors = 0;
    std::uint64_t rx_dropped = 0;
    std::uint64_t rx_length_errors = 0;
    std::uint64_t tx_packets = 0;
    std::uint64_t tx_errors = 0;
};

struct RdmaLinkObservation {
    std::string device;
    std::string port;
    bool link_up = false;
    std::optional<double> speed_gbps;
    std::uint32_t pcie_gen = 0;
    std::uint32_t pcie_width = 0;
};

struct LinkSnapshot {
    std::vector<Usb4LinkObservation> usb4_links;
    std::vector<NetdevErrorSample> netdevs;
    // Optional earlier sample for delta-based RX error evaluation.
    std::vector<NetdevErrorSample> prev_netdevs;
    std::uint32_t stream_device_count = 0;
    std::uint32_t gpu_direct_exposed = 0;
    std::uint32_t gpu_direct_enabled = 0;
    std::uint32_t gpu_direct_total = 0;
    // Raw value from /sys/module/thunderbolt/parameters/clx (e.g. "0", "1", "Y", "N").
    std::string clx_policy;
    GpuPollState gpu_poll = GpuPollState::unknown;
    std::vector<RdmaLinkObservation> rdma_links;
    std::string pcie_summary;
};

struct LinkCheck {
    std::string name;
    LinkHealth status = LinkHealth::skip;
    std::string detail;
    // Advisory-only root command; never executed automatically and never disables IOMMU.
    std::string advisory_command;
};

struct LinkReport {
    LinkHealth overall = LinkHealth::skip;
    std::string summary_line;
    std::vector<LinkCheck> checks;
    std::vector<std::string> advisories;
    std::string next_command;
};

inline constexpr double kUsb4Gen3GbpsPerLane = 20.0;
inline constexpr std::uint32_t kUsb4DualLanes = 2U;
// Matches NETDEV_ERROR_WARN in scripts/pair/ds41-pair.
inline constexpr double kNetdevErrorWarnRate = 1e-3;

[[nodiscard]] std::string_view link_health_name(LinkHealth health) noexcept;
[[nodiscard]] ClxState parse_clx_policy(std::string_view raw) noexcept;
[[nodiscard]] std::string_view clx_state_name(ClxState state) noexcept;
[[nodiscard]] std::string_view gpu_poll_state_name(GpuPollState state) noexcept;

// Guard rail: returns true if text recommends disabling IOMMU in any form.
[[nodiscard]] bool suggests_disabling_iommu(std::string_view text) noexcept;

[[nodiscard]] LinkCheck evaluate_usb4_link(const Usb4LinkObservation& link);
[[nodiscard]] LinkCheck evaluate_netdev_errors(const NetdevErrorSample& current,
                                               const NetdevErrorSample* previous = nullptr);
[[nodiscard]] LinkCheck evaluate_clx(std::string_view raw_policy);
[[nodiscard]] LinkCheck evaluate_gpu_poll(GpuPollState state);
[[nodiscard]] LinkCheck evaluate_pcie_rdma(const std::vector<RdmaLinkObservation>& rdma_links,
                                           std::string_view pcie_summary);

// Evaluates all link observations into a structured report. Never executes commands.
[[nodiscard]] LinkReport evaluate_links(const LinkSnapshot& snapshot);

// Read-only sysfs/devfs probe. Safe on non-Linux hosts (returns empty/unknown snapshot).
[[nodiscard]] LinkSnapshot probe_local_links(const std::filesystem::path& sysfs_root = "/sys",
                                             const std::filesystem::path& dev_root = "/dev");

[[nodiscard]] std::string format_link_status_line(const LinkReport& report);
[[nodiscard]] std::string format_link_report_text(const LinkReport& report);
[[nodiscard]] std::string format_link_report_json(const LinkReport& report);

} // namespace strix::cli
