#include "strix/cli/link_doctor.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>

namespace strix::cli {
namespace {
namespace fs = std::filesystem;

std::string to_lower(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (unsigned char c : input) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string trim(std::string_view input) {
    const auto first = input.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    const auto last = input.find_last_not_of(" \t\r\n");
    return std::string(input.substr(first, last - first + 1));
}

std::string format_double(double value, int precision = 2) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", precision, value);
    return buf;
}

std::string format_gbps(const std::optional<double>& value) {
    if (!value) return "?";
    double rounded = std::round(*value);
    if (std::fabs(*value - rounded) < 1e-6) {
        return std::to_string(static_cast<std::int64_t>(rounded));
    }
    return format_double(*value, 1);
}

void append_json_escaped(std::string& out, std::string_view value) {
    constexpr std::string_view hex = "0123456789abcdef";
    out.push_back('"');
    for (const char ch : value) {
        const auto byte = static_cast<unsigned char>(ch);
        switch (ch) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (byte < 0x20U) {
                out += "\\u00";
                out.push_back(hex[byte >> 4U]);
                out.push_back(hex[byte & 0x0fU]);
            } else {
                out.push_back(ch);
            }
            break;
        }
    }
    out.push_back('"');
}

std::string sanitize_terminal_text(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (unsigned char c : input) {
        if (c < 0x20U || c == 0x7fU) continue;
        out.push_back(static_cast<char>(c));
    }
    return out;
}

std::string scrub_iommu_suggestion(std::string_view text) {
    if (suggests_disabling_iommu(text)) {
        return "[redacted: IOMMU-disabling advice is never permitted]";
    }
    return std::string(text);
}

std::string read_trimmed_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return trim(data);
}

std::optional<double> parse_gb_per_lane(std::string_view text) {
    const auto trimmed = trim(text);
    if (trimmed.empty()) return std::nullopt;
    std::size_t pos = 0;
    try {
        const double value = std::stod(trimmed, &pos);
        if (!std::isfinite(value) || value < 0.0) return std::nullopt;
        const auto rest = to_lower(trim(std::string_view(trimmed).substr(pos)));
        if (rest.starts_with("gb/s")) return value;
    } catch (...) {
        return std::nullopt;
    }
    return std::nullopt;
}

std::uint64_t parse_u64(std::string_view text) {
    const auto trimmed = trim(text);
    if (trimmed.empty()) return 0;
    try {
        return std::stoull(trimmed);
    } catch (...) {
        return 0;
    }
}

std::uint32_t parse_u32(std::string_view text) {
    const auto v = parse_u64(text);
    return v > UINT32_MAX ? UINT32_MAX : static_cast<std::uint32_t>(v);
}

bool is_usb4_link_name(std::string_view name) {
    const auto dash = name.find('-');
    if (dash == std::string_view::npos || dash == 0 || dash + 1 >= name.size()) return false;
    const auto domain = name.substr(0, dash);
    const auto route = name.substr(dash + 1);
    if (route == "0") return false;
    const auto is_digit = [](char c) { return c >= '0' && c <= '9'; };
    const auto is_hex = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    };
    return std::all_of(domain.begin(), domain.end(), is_digit) &&
           std::all_of(route.begin(), route.end(), is_hex);
}

LinkHealth worst_health(LinkHealth a, LinkHealth b) noexcept {
    const auto rank = [](LinkHealth h) noexcept {
        switch (h) {
        case LinkHealth::fail: return 3;
        case LinkHealth::warn: return 2;
        case LinkHealth::ok: return 1;
        case LinkHealth::skip: return 0;
        }
        return 0;
    };
    return rank(b) > rank(a) ? b : a;
}

void push_advisory(std::vector<std::string>& advisories, const std::string& command) {
    if (command.empty() || suggests_disabling_iommu(command)) return;
    if (std::find(advisories.begin(), advisories.end(), command) == advisories.end()) {
        advisories.push_back(command);
    }
}

const NetdevErrorSample* find_sample(const std::vector<NetdevErrorSample>& samples, std::string_view name) {
    for (const auto& s : samples) {
        if (s.name == name) return &s;
    }
    return nullptr;
}

} // namespace

std::string_view link_health_name(LinkHealth health) noexcept {
    switch (health) {
    case LinkHealth::ok: return "ok";
    case LinkHealth::warn: return "warn";
    case LinkHealth::fail: return "fail";
    case LinkHealth::skip: return "skip";
    }
    return "skip";
}

ClxState parse_clx_policy(std::string_view raw) noexcept {
    const auto lower = to_lower(trim(raw));
    if (lower.empty()) return ClxState::unknown;
    if (lower == "0" || lower == "n" || lower == "no" || lower == "off" ||
        lower == "false" || lower == "disabled") {
        return ClxState::disabled;
    }
    if (lower == "1" || lower == "y" || lower == "yes" || lower == "on" ||
        lower == "true" || lower == "enabled") {
        return ClxState::enabled;
    }
    if (lower == "unsupported" || lower == "none" || lower == "n/a") {
        return ClxState::unsupported;
    }
    return ClxState::unknown;
}

std::string_view clx_state_name(ClxState state) noexcept {
    switch (state) {
    case ClxState::unknown: return "unknown";
    case ClxState::enabled: return "enabled";
    case ClxState::disabled: return "disabled";
    case ClxState::unsupported: return "unsupported";
    }
    return "unknown";
}

std::string_view gpu_poll_state_name(GpuPollState state) noexcept {
    switch (state) {
    case GpuPollState::unknown: return "unknown";
    case GpuPollState::on: return "on";
    case GpuPollState::off: return "off";
    case GpuPollState::unsupported: return "unsupported";
    }
    return "unknown";
}

bool suggests_disabling_iommu(std::string_view text) noexcept {
    const auto lower = to_lower(text);
    static constexpr std::string_view kForbidden[] = {
        "iommu=off",
        "iommu=pt",
        "amd_iommu=off",
        "intel_iommu=off",
        "iommu.passthrough=1",
        "iommu.passthrough=on",
        "iommu.passthrough=y",
        "iommu.passthrough=yes",
        "iommu.strict=0",
        "passthrough=on",
        "passthrough=y",
        "disable iommu",
        "disable the iommu",
        "disable amd iommu",
        "disable intel iommu",
        "disable vt-d",
        "disable amd-vi",
        "turn off iommu",
        "turn the iommu off",
        "vt-d off",
    };
    for (const auto pattern : kForbidden) {
        if (lower.find(pattern) != std::string_view::npos) return true;
    }
    return false;
}

LinkCheck evaluate_usb4_link(const Usb4LinkObservation& link) {
    const std::string clean_peer = sanitize_terminal_text(link.peer);
    const std::string peer = clean_peer.empty() ? "?" : clean_peer;
    const std::string desc = sanitize_terminal_text(link.name) + " to " + peer + ": rx " +
        format_gbps(link.rx_gbps_per_lane) +
        " Gb/s x" + std::to_string(link.rx_lanes) + ", tx " + format_gbps(link.tx_gbps_per_lane) +
        " Gb/s x" + std::to_string(link.tx_lanes);

    const bool has_rx = link.rx_gbps_per_lane.has_value();
    const bool has_tx = link.tx_gbps_per_lane.has_value();
    if (!has_rx && !has_tx) {
        return {"usb4-" + link.name, LinkHealth::skip, desc + " (speed unavailable)", {}};
    }

    double min_speed = 0.0;
    if (has_rx && has_tx) min_speed = std::min(*link.rx_gbps_per_lane, *link.tx_gbps_per_lane);
    else min_speed = has_rx ? *link.rx_gbps_per_lane : *link.tx_gbps_per_lane;

    const std::uint32_t min_lanes = std::min(link.rx_lanes, link.tx_lanes);
    if (min_speed >= kUsb4Gen3GbpsPerLane && min_lanes >= kUsb4DualLanes) {
        return {"usb4-" + link.name, LinkHealth::ok,
                desc + " (Gen3 x2, 40 Gb/s per direction)", {}};
    }
    if (min_speed < kUsb4Gen3GbpsPerLane) {
        return {"usb4-" + link.name, LinkHealth::warn,
                desc + " - trained below Gen3 (re-seat cable with both nodes on)", {}};
    }
    return {"usb4-" + link.name, LinkHealth::warn,
            desc + " - single lane detected (re-seat cable with both nodes on)", {}};
}

LinkCheck evaluate_netdev_errors(const NetdevErrorSample& current, const NetdevErrorSample* previous) {
    const std::string name = "netdev-" + current.name;
    if (!current.carrier_up) {
        return {name, LinkHealth::warn, current.name + ": no carrier", {}};
    }

    bool using_delta = false;
    std::uint64_t rx_packets = current.rx_packets;
    std::uint64_t rx_errors = current.rx_errors;
    std::uint64_t rx_dropped = current.rx_dropped;
    std::uint64_t rx_length_errors = current.rx_length_errors;

    if (previous &&
        current.rx_packets >= previous->rx_packets &&
        current.rx_errors >= previous->rx_errors &&
        current.rx_dropped >= previous->rx_dropped &&
        current.rx_length_errors >= previous->rx_length_errors) {
        using_delta = true;
        rx_packets = current.rx_packets - previous->rx_packets;
        rx_errors = current.rx_errors - previous->rx_errors;
        rx_dropped = current.rx_dropped - previous->rx_dropped;
        rx_length_errors = current.rx_length_errors - previous->rx_length_errors;
    }

    if (rx_packets == 0) {
        if (rx_errors > 0) {
            return {name, LinkHealth::warn,
                    current.name + ": " + std::to_string(rx_errors) +
                        (using_delta ? " new rx_errors" : " rx_errors since boot") +
                        " with 0 frames received",
                    "sudo ethtool -S " + current.name};
        }
        return {name, LinkHealth::ok,
                current.name + ": carrier up, no " + (using_delta ? "new " : "") + "frames received", {}};
    }

    const double rate = static_cast<double>(rx_errors) / static_cast<double>(rx_packets);
    const std::string detail = current.name + ": " + std::to_string(rx_errors) +
        (using_delta ? " new rx_errors in " : " rx_errors since boot in ") + std::to_string(rx_packets) +
        " frames (" + format_double(rate * 100.0, 2) + "%), rx_dropped " + std::to_string(rx_dropped) +
        ", rx_length_errors " + std::to_string(rx_length_errors);

    if (rate > kNetdevErrorWarnRate) {
        return {name, LinkHealth::warn,
                detail + " - receive errors indicate a marginal cable or retimer; swap or re-seat it",
                "sudo ethtool -S " + current.name};
    }
    return {name, LinkHealth::ok, detail, {}};
}

LinkCheck evaluate_clx(std::string_view raw_policy) {
    const ClxState state = parse_clx_policy(raw_policy);
    switch (state) {
    case ClxState::disabled:
        return {"usb4-clx", LinkHealth::ok, "CLX disabled (low-latency policy active)", {}};
    case ClxState::enabled:
        return {"usb4-clx", LinkHealth::warn,
                "CLX enabled (may add USB4 wake latency; advisory only)",
                "echo 0 | sudo tee /sys/module/thunderbolt/parameters/clx"};
    case ClxState::unsupported:
        return {"usb4-clx", LinkHealth::skip, "CLX policy unsupported by this kernel", {}};
    case ClxState::unknown:
        return {"usb4-clx", LinkHealth::skip, "CLX policy unavailable", {}};
    }
    return {"usb4-clx", LinkHealth::skip, "CLX policy unavailable", {}};
}

LinkCheck evaluate_gpu_poll(GpuPollState state) {
    switch (state) {
    case GpuPollState::on:
        return {"gpu-poll", LinkHealth::ok, "gpu_poll on", {}};
    case GpuPollState::off:
        return {"gpu-poll", LinkHealth::warn,
                "gpu_poll off (advisory: enable for lower GPU-direct tail latency)",
                "echo 1 | sudo tee /sys/kernel/config/thunderbolt/stream/SERVICE/STREAM/gpu_poll"};
    case GpuPollState::unsupported:
        return {"gpu-poll", LinkHealth::skip, "gpu_poll unsupported on this driver", {}};
    case GpuPollState::unknown:
        return {"gpu-poll", LinkHealth::skip, "gpu_poll state unavailable", {}};
    }
    return {"gpu-poll", LinkHealth::skip, "gpu_poll state unavailable", {}};
}

LinkCheck evaluate_pcie_rdma(const std::vector<RdmaLinkObservation>& rdma_links,
                             std::string_view pcie_summary) {
    if (rdma_links.empty() && pcie_summary.empty()) {
        return {"pcie-rdma", LinkHealth::skip, "no RDMA devices reported", {}};
    }
    std::size_t up_count = 0;
    std::ostringstream detail;
    for (std::size_t i = 0; i < rdma_links.size(); ++i) {
        const auto& r = rdma_links[i];
        if (i > 0) detail << "; ";
        detail << r.device;
        if (!r.port.empty()) detail << ':' << r.port;
        detail << (r.link_up ? " up" : " down");
        if (r.speed_gbps) detail << " " << format_gbps(r.speed_gbps) << " Gb/s";
        if (r.pcie_gen > 0 && r.pcie_width > 0) {
            detail << " (PCIe Gen" << r.pcie_gen << " x" << r.pcie_width << ')';
        }
        if (r.link_up) ++up_count;
    }
    if (!pcie_summary.empty()) {
        if (!rdma_links.empty()) detail << "; ";
        detail << pcie_summary;
    }
    const LinkHealth status = (!rdma_links.empty() && up_count == 0) ? LinkHealth::warn : LinkHealth::ok;
    return {"pcie-rdma", status, detail.str(), {}};
}

LinkReport evaluate_links(const LinkSnapshot& snapshot) {
    LinkReport report;
    report.overall = LinkHealth::skip;

    const auto record = [&](LinkCheck check) {
        check.detail = scrub_iommu_suggestion(check.detail);
        if (suggests_disabling_iommu(check.advisory_command)) {
            check.advisory_command.clear();
        }
        if (!check.advisory_command.empty()) {
            push_advisory(report.advisories, check.advisory_command);
        }
        report.overall = worst_health(report.overall, check.status);
        report.checks.push_back(std::move(check));
    };

    for (const auto& link : snapshot.usb4_links) {
        record(evaluate_usb4_link(link));
    }

    if (snapshot.stream_device_count > 0) {
        record({"usb4-streams", LinkHealth::ok,
                std::to_string(snapshot.stream_device_count) + " /dev/tbstream device(s) present", {}});
    }

    if (snapshot.gpu_direct_total > 0) {
        const bool all_exposed = snapshot.gpu_direct_exposed == snapshot.gpu_direct_total;
        record({"gpu-direct", all_exposed ? LinkHealth::ok : LinkHealth::warn,
                "attribute on " + std::to_string(snapshot.gpu_direct_exposed) + "/" +
                    std::to_string(snapshot.gpu_direct_total) + " configfs channels, " +
                    std::to_string(snapshot.gpu_direct_enabled) + " enabled",
                {}});
    }

    for (const auto& dev : snapshot.netdevs) {
        record(evaluate_netdev_errors(dev, find_sample(snapshot.prev_netdevs, dev.name)));
    }

    if (!snapshot.clx_policy.empty()) {
        record(evaluate_clx(snapshot.clx_policy));
    }

    if (snapshot.gpu_poll != GpuPollState::unknown) {
        record(evaluate_gpu_poll(snapshot.gpu_poll));
    }

    if (!snapshot.rdma_links.empty() || !snapshot.pcie_summary.empty()) {
        record(evaluate_pcie_rdma(snapshot.rdma_links, snapshot.pcie_summary));
    }

    // Build concise summary line.
    if (report.checks.empty()) {
        report.summary_line = "none detected (single-node or no USB4/RDMA links)";
        report.next_command = "strix doctor";
    } else {
        std::vector<std::string> parts;
        if (!snapshot.usb4_links.empty()) {
            const bool any_warn = std::any_of(report.checks.begin(), report.checks.end(), [](const LinkCheck& c) {
                return c.name.starts_with("usb4-") && c.name != "usb4-clx" && c.name != "usb4-streams" &&
                       c.status != LinkHealth::ok;
            });
            parts.push_back(std::string("usb4 ") + std::to_string(snapshot.usb4_links.size()) + " link(s)" +
                            (any_warn ? " degraded" : " OK"));
        }
        if (snapshot.stream_device_count > 0) {
            parts.push_back(std::to_string(snapshot.stream_device_count) + " stream(s)");
        }
        if (!snapshot.netdevs.empty()) {
            const bool no_carrier = std::any_of(report.checks.begin(), report.checks.end(), [](const LinkCheck& c) {
                return c.name.starts_with("netdev-") && c.status != LinkHealth::ok &&
                       c.detail.find("no carrier") != std::string::npos;
            });
            const bool rx_warn = std::any_of(report.checks.begin(), report.checks.end(), [](const LinkCheck& c) {
                return c.name.starts_with("netdev-") && c.status != LinkHealth::ok &&
                       c.detail.find("no carrier") == std::string::npos;
            });
            if (no_carrier && rx_warn) parts.push_back("no carrier / RX errors WARN");
            else if (no_carrier) parts.push_back("no carrier");
            else if (rx_warn) parts.push_back("RX errors WARN");
            else parts.push_back("RX errors OK");
        }
        if (snapshot.gpu_poll == GpuPollState::off) {
            parts.push_back("gpu_poll off (advisory)");
        } else if (snapshot.gpu_poll == GpuPollState::on) {
            parts.push_back("gpu_poll on");
        }
        if (!snapshot.clx_policy.empty()) {
            const auto state = parse_clx_policy(snapshot.clx_policy);
            if (state == ClxState::enabled) parts.push_back("clx enabled (advisory)");
            else if (state == ClxState::disabled) parts.push_back("clx off");
        }
        if (!snapshot.rdma_links.empty()) {
            std::size_t up = 0;
            for (const auto& r : snapshot.rdma_links) {
                if (r.link_up) ++up;
            }
            parts.push_back("rdma " + std::to_string(up) + "/" + std::to_string(snapshot.rdma_links.size()) + " up");
        }
        std::ostringstream line;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (i > 0) line << "; ";
            line << parts[i];
        }
        report.summary_line = line.str();
        report.next_command = report.overall == LinkHealth::warn || report.overall == LinkHealth::fail
            ? "strix doctor --links"
            : "strix devices";
    }

    return report;
}

LinkSnapshot probe_local_links(const fs::path& sysfs_root, const fs::path& dev_root) {
    LinkSnapshot snapshot;
    std::error_code ec;

    // 1. Thunderbolt / USB4 links
    const fs::path tb_devices = sysfs_root / "bus/thunderbolt/devices";
    if (fs::is_directory(tb_devices, ec)) {
        std::vector<fs::path> entries;
        for (fs::directory_iterator it(tb_devices, ec), end; !ec && it != end; it.increment(ec)) {
            entries.push_back(it->path());
        }
        std::sort(entries.begin(), entries.end());
        for (const auto& dir : entries) {
            const auto name = dir.filename().string();
            if (!is_usb4_link_name(name)) continue;
            const auto rx = parse_gb_per_lane(read_trimmed_file(dir / "rx_speed"));
            const auto tx = parse_gb_per_lane(read_trimmed_file(dir / "tx_speed"));
            if (!rx && !tx) continue;
            Usb4LinkObservation obs;
            obs.name = name;
            obs.peer = sanitize_terminal_text(read_trimmed_file(dir / "device_name"));
            if (obs.peer.empty()) obs.peer = "?";
            obs.rx_gbps_per_lane = rx;
            obs.tx_gbps_per_lane = tx;
            obs.rx_lanes = parse_u32(read_trimmed_file(dir / "rx_lanes"));
            obs.tx_lanes = parse_u32(read_trimmed_file(dir / "tx_lanes"));
            snapshot.usb4_links.push_back(std::move(obs));
        }
    }

    // 2. CLX policy
    const fs::path clx_path = sysfs_root / "module/thunderbolt/parameters/clx";
    if (fs::is_regular_file(clx_path, ec)) {
        snapshot.clx_policy = read_trimmed_file(clx_path);
    }

    // 3. /dev/tbstream* devices
    if (fs::is_directory(dev_root, ec)) {
        for (fs::directory_iterator it(dev_root, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->path().filename().string().starts_with("tbstream")) {
                ++snapshot.stream_device_count;
            }
        }
    }

    // 4. configfs streams (gpu_direct / gpu_poll)
    const fs::path stream_root = sysfs_root / "kernel/config/thunderbolt/stream";
    if (fs::is_directory(stream_root, ec)) {
        std::uint32_t poll_on = 0, poll_off = 0;
        for (fs::directory_iterator svc(stream_root, ec), end; !ec && svc != end; svc.increment(ec)) {
            std::error_code sub_ec;
            if (!svc->is_directory(sub_ec)) continue;
            for (fs::directory_iterator st(svc->path(), sub_ec), sub_end; !sub_ec && st != sub_end; st.increment(sub_ec)) {
                const auto index_file = st->path() / "index";
                std::error_code f_ec;
                if (!fs::is_regular_file(index_file, f_ec)) continue;
                ++snapshot.gpu_direct_total;
                const auto gd_path = st->path() / "gpu_direct";
                bool gd_enabled = false;
                if (fs::is_regular_file(gd_path, f_ec)) {
                    ++snapshot.gpu_direct_exposed;
                    if (read_trimmed_file(gd_path) == "1") {
                        ++snapshot.gpu_direct_enabled;
                        gd_enabled = true;
                    }
                }
                const auto gp_path = st->path() / "gpu_poll";
                if (gd_enabled && fs::is_regular_file(gp_path, f_ec)) {
                    const auto v = read_trimmed_file(gp_path);
                    if (v == "1") ++poll_on;
                    else if (v == "0") ++poll_off;
                }
            }
        }
        if (poll_off > 0) snapshot.gpu_poll = GpuPollState::off;
        else if (poll_on > 0) snapshot.gpu_poll = GpuPollState::on;
    }

    // 5. thunderbolt* netdevs
    const fs::path net_root = sysfs_root / "class/net";
    if (fs::is_directory(net_root, ec)) {
        std::vector<fs::path> entries;
        for (fs::directory_iterator it(net_root, ec), end; !ec && it != end; it.increment(ec)) {
            if (it->path().filename().string().starts_with("thunderbolt")) {
                entries.push_back(it->path());
            }
        }
        std::sort(entries.begin(), entries.end());
        for (const auto& dir : entries) {
            NetdevErrorSample dev;
            dev.name = dir.filename().string();
            dev.carrier_up = read_trimmed_file(dir / "carrier") == "1";
            dev.rx_packets = parse_u64(read_trimmed_file(dir / "statistics/rx_packets"));
            dev.rx_errors = parse_u64(read_trimmed_file(dir / "statistics/rx_errors"));
            dev.rx_dropped = parse_u64(read_trimmed_file(dir / "statistics/rx_dropped"));
            dev.rx_length_errors = parse_u64(read_trimmed_file(dir / "statistics/rx_length_errors"));
            dev.tx_packets = parse_u64(read_trimmed_file(dir / "statistics/tx_packets"));
            dev.tx_errors = parse_u64(read_trimmed_file(dir / "statistics/tx_errors"));
            snapshot.netdevs.push_back(std::move(dev));
        }
    }

    // 6. RDMA / InfiniBand summary
    const fs::path ib_root = sysfs_root / "class/infiniband";
    if (fs::is_directory(ib_root, ec)) {
        std::vector<fs::path> entries;
        for (fs::directory_iterator it(ib_root, ec), end; !ec && it != end; it.increment(ec)) {
            entries.push_back(it->path());
        }
        std::sort(entries.begin(), entries.end());
        for (const auto& dev_dir : entries) {
            const fs::path ports_dir = dev_dir / "ports";
            std::error_code p_ec;
            if (!fs::is_directory(ports_dir, p_ec)) continue;
            for (fs::directory_iterator p(ports_dir, p_ec), pend; !p_ec && p != pend; p.increment(p_ec)) {
                RdmaLinkObservation r;
                r.device = dev_dir.filename().string();
                r.port = p->path().filename().string();
                const auto state = to_lower(read_trimmed_file(p->path() / "state"));
                r.link_up = state.find("active") != std::string::npos;
                const auto rate_str = read_trimmed_file(p->path() / "rate");
                std::size_t pos = 0;
                try {
                    const double v = std::stod(rate_str, &pos);
                    if (std::isfinite(v) && v > 0.0) r.speed_gbps = v;
                } catch (...) {}
                snapshot.rdma_links.push_back(std::move(r));
            }
        }
    }

    return snapshot;
}

std::string format_link_status_line(const LinkReport& report) {
    return "Link [" + std::string(link_health_name(report.overall)) + "] " +
        scrub_iommu_suggestion(report.summary_line);
}

std::string format_link_report_text(const LinkReport& report) {
    std::ostringstream out;
    out << format_link_status_line(report) << '\n';
    for (const auto& check : report.checks) {
        out << check.name << " [" << link_health_name(check.status) << "] "
            << scrub_iommu_suggestion(check.detail) << '\n';
    }
    if (!report.advisories.empty()) {
        out << "advisory (run manually as root if desired; never applied automatically):\n";
        for (const auto& cmd : report.advisories) {
            if (suggests_disabling_iommu(cmd)) continue;
            out << "  " << cmd << '\n';
        }
    }
    if (!report.next_command.empty()) {
        out << "next: " << scrub_iommu_suggestion(report.next_command) << '\n';
    }
    return out.str();
}

std::string format_link_report_json(const LinkReport& report) {
    std::string out;
    out.reserve(512);
    out += "{\"overall\":";
    append_json_escaped(out, link_health_name(report.overall));
    out += ",\"summary\":";
    append_json_escaped(out, scrub_iommu_suggestion(report.summary_line));
    out += ",\"checks\":[";
    for (std::size_t i = 0; i < report.checks.size(); ++i) {
        if (i > 0) out.push_back(',');
        const auto& c = report.checks[i];
        out += "{\"name\":";
        append_json_escaped(out, c.name);
        out += ",\"status\":";
        append_json_escaped(out, link_health_name(c.status));
        out += ",\"detail\":";
        append_json_escaped(out, scrub_iommu_suggestion(c.detail));
        if (!c.advisory_command.empty() && !suggests_disabling_iommu(c.advisory_command)) {
            out += ",\"advisory_command\":";
            append_json_escaped(out, c.advisory_command);
        }
        out.push_back('}');
    }
    out += "],\"advisories\":[";
    bool first = true;
    for (const auto& cmd : report.advisories) {
        if (suggests_disabling_iommu(cmd)) continue;
        if (!first) out.push_back(',');
        first = false;
        append_json_escaped(out, cmd);
    }
    out += "],\"next_command\":";
    append_json_escaped(out, scrub_iommu_suggestion(report.next_command));
    out.push_back('}');
    return out;
}

} // namespace strix::cli
