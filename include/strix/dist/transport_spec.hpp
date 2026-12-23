#pragma once
// Host-only parsing shared by the transport opener and its tests. Every pair binary accepts the same spellings:
// usb4auto / usb4-auto (host path), usb4gpu / usb4-gpu (GPU-direct streams), usb4:dev,... , tcp-listen/tcp-connect
// and rdma-listen/rdma-connect (the RoCEv2 host transport).
#include "strix/env_flags.hpp"

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::dist {
inline constexpr std::size_t kDefaultRouteHostMaxBytes = 65536U;
inline constexpr std::size_t kDefaultRouteGpuMidMaxBytes = 1048576U;

struct DefaultRouteTableOptions {
    // Upper bound (inclusive) of the small-message host band when host streams exist (0..1048576; 0 routes decode
    // <=64 KiB straight to GPU-direct). Override via STRIX_DIST_ROUTE_HOST_MAX_BYTES for 2x Strix A/B.
    std::size_t host_max_bytes = kDefaultRouteHostMaxBytes;
    // Large-message (>1 MiB) path when host streams exist: "host" (incumbent measured default: host up to max_bytes,
    // mix beyond), "gpu" (all rings GPU-direct, closing the 16 MiB prefill host hole), or "mix" (35% host + all rings).
    // Override via STRIX_DIST_ROUTE_LARGE for 2x Strix A/B.
    std::string_view large_path = "host";
};

[[nodiscard]] constexpr std::string_view resolve_device_route(std::string_view value) noexcept {
    return value.empty() ? "table" : value;
}

[[nodiscard]] inline std::string_view configured_device_route() noexcept {
    const char* value = envcfg::lookup_unrecorded("STRIX_DIST_ROUTE");
    return resolve_device_route(value ? std::string_view(value) : std::string_view{});
}

[[nodiscard]] inline std::string_view parse_default_route_large_path(const char* raw) {
    if (!raw || !*raw) return "host";
    const std::string_view value(raw);
    if (value == "host" || value == "gpu" || value == "mix") return value;
    throw std::invalid_argument("STRIX_DIST_ROUTE_LARGE: expected host, gpu or mix; got \"" + std::string(value) + "\"");
}

[[nodiscard]] inline DefaultRouteTableOptions configured_default_route_table_options() {
    DefaultRouteTableOptions options;
    options.host_max_bytes = envcfg::number<std::size_t>("STRIX_DIST_ROUTE_HOST_MAX_BYTES",
                                                         kDefaultRouteHostMaxBytes, 0U, kDefaultRouteGpuMidMaxBytes);
    options.large_path = parse_default_route_large_path(envcfg::text("STRIX_DIST_ROUTE_LARGE"));
    return options;
}

// Builds the default ("table") size-router specification for the given host capability, host capacity and ring count.
// Default options (host_max_bytes=65536, large_path="host") preserve the exact measured incumbent table:
//   host_allowed && max_bytes > 1 MiB  -> "65536:host,1048576:gpu:2,<max_bytes>:host,inf:mix:<rings>:35"
//   host_allowed && max_bytes >= 64KiB -> "65536:host,1048576:gpu:2,inf:mix:<rings>:35"
//   otherwise                          -> "32768:gpu:1,262144:gpu:2,inf:gpu:<rings>"
[[nodiscard]] inline std::string build_default_route_table(bool host_allowed, std::size_t max_bytes, unsigned rings,
                                                           DefaultRouteTableOptions options = {}) {
    const auto all = std::to_string(rings);
    const std::string all_gpu = "32768:gpu:1,262144:gpu:2,inf:gpu:" + all;
    if (!host_allowed) return all_gpu;
    if (options.host_max_bytes > kDefaultRouteGpuMidMaxBytes)
        throw std::invalid_argument("STRIX_DIST_ROUTE_HOST_MAX_BYTES: must be at most 1048576");
    if (options.large_path != "host" && options.large_path != "gpu" && options.large_path != "mix")
        throw std::invalid_argument("STRIX_DIST_ROUTE_LARGE: expected host, gpu or mix");
    if (options.host_max_bytes > 0U && max_bytes < options.host_max_bytes) return all_gpu;
    if (options.host_max_bytes == 0U && options.large_path == "gpu") return all_gpu;

    std::string table;
    if (options.host_max_bytes == 0U) {
        table = "32768:gpu:1,1048576:gpu:2";
    } else if (options.host_max_bytes < kDefaultRouteGpuMidMaxBytes) {
        table = std::to_string(options.host_max_bytes) + ":host,1048576:gpu:2";
    } else {
        if (options.large_path == "host" && max_bytes > kDefaultRouteGpuMidMaxBytes)
            return std::to_string(max_bytes) + ":host,inf:mix:" + all + ":35";
        table = "1048576:host";
    }

    if (options.large_path == "gpu")
        table += ",inf:gpu:" + all;
    else if (options.large_path == "mix")
        table += ",inf:mix:" + all + ":35";
    else if (max_bytes > kDefaultRouteGpuMidMaxBytes)
        table += "," + std::to_string(max_bytes) + ":host,inf:mix:" + all + ":35";
    else
        table += ",inf:mix:" + all + ":35";
    return table;
}

[[nodiscard]] constexpr std::uint64_t device_route_identity(std::string_view value) noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const char byte : resolve_device_route(value))
        hash = (hash ^ static_cast<unsigned char>(byte)) * 1099511628211ULL;
    return hash;
}

// Route identity exchanged in setup handshakes: identical to device_route_identity(configured_device_route()) for
// default settings, and folds non-default STRIX_DIST_ROUTE_HOST_MAX_BYTES / STRIX_DIST_ROUTE_LARGE overrides so
// ranks with mismatched A/B settings fail closed before any exchange.
[[nodiscard]] inline std::uint64_t configured_device_route_identity() {
    const auto mode = configured_device_route();
    std::uint64_t hash = device_route_identity(mode);
    if (mode == "table") {
        const auto options = configured_default_route_table_options();
        if (options.host_max_bytes != kDefaultRouteHostMaxBytes || options.large_path != "host") {
            const std::string extra = ";" + std::to_string(options.host_max_bytes) + ";" + std::string(options.large_path);
            for (const char byte : extra)
                hash = (hash ^ static_cast<unsigned char>(byte)) * 1099511628211ULL;
        }
    }
    return hash;
}

enum class TransportKind { tcp_listen, tcp_connect, usb4_host, usb4_auto, usb4_gpu, rdma_listen, rdma_connect };
struct TransportSpellings {
    std::string_view host = "usb4auto", gpu = "usb4gpu", host_alias = "usb4-auto";
    bool tcp = true, devices = true;
    bool usb_suffix = true; // kind:rest ignores the USB4 rest
    std::string_view gpu_alias = "usb4-gpu";
    bool rdma = true; // rdma-listen:P / rdma-connect:H:P (RoCEv2 host transport)
};
inline constexpr TransportSpellings pair_transport{};
struct TransportSpec {
    TransportKind kind;
    std::string host;
    std::uint16_t port = 0;
    std::vector<std::string> devices;
};
inline TransportSpec parse_transport(const std::string& spec, TransportSpellings spellings) {
    const auto colon = spec.find(':');
    const auto kind = spec.substr(0, colon);
    const auto rest = colon == std::string::npos ? "" : spec.substr(colon + 1);
    if (spellings.tcp && kind == "tcp-listen")
        return {TransportKind::tcp_listen, {}, static_cast<std::uint16_t>(std::stoul(rest)), {}};
    if (spellings.tcp && kind == "tcp-connect") {
        const auto c2 = rest.rfind(':');
        return {TransportKind::tcp_connect, rest.substr(0, c2), static_cast<std::uint16_t>(std::stoul(rest.substr(c2 + 1))), {}};
    }
    if (spellings.rdma && kind == "rdma-listen")
        return {TransportKind::rdma_listen, {}, static_cast<std::uint16_t>(std::stoul(rest)), {}};
    if (spellings.rdma && kind == "rdma-connect") {
        const auto c2 = rest.rfind(':');
        return {TransportKind::rdma_connect, rest.substr(0, c2), static_cast<std::uint16_t>(std::stoul(rest.substr(c2 + 1))), {}};
    }
    if (!spellings.usb_suffix && colon != std::string::npos)
        throw std::invalid_argument("unknown transport " + spec);
    if ((!spellings.host.empty() && kind == spellings.host) || (!spellings.host_alias.empty() && kind == spellings.host_alias))
        return {TransportKind::usb4_auto, {}, 0, {}};
    if ((!spellings.gpu.empty() && kind == spellings.gpu) || (!spellings.gpu_alias.empty() && kind == spellings.gpu_alias))
        return {TransportKind::usb4_gpu, {}, 0, {}};
    if (spellings.devices && kind == "usb4") {
        TransportSpec result{TransportKind::usb4_host, {}, 0, {}};
        for (std::size_t begin = 0; begin < rest.size();) {
            const auto end = rest.find(',', begin);
            result.devices.push_back(rest.substr(begin, end == std::string::npos ? end : end - begin));
            if (end == std::string::npos) break;
            begin = end + 1;
        }
        return result;
    }
    throw std::invalid_argument("unknown transport " + spec);
}
// Route identity after opening: a requested GPU transport is still the ordinary
// host route unless a live device exchange was negotiated. Never infer this from
// the request or the human-readable transport receipt. A USB4 route is named by the caller's canonical names
// whichever accepted spelling was requested, so a route key never depends on the spelling.
inline std::string negotiated_transport(const std::string& requested, bool direct_live,
                                        std::string_view host_name = pair_transport.host,
                                        std::string_view gpu_name = pair_transport.gpu) {
    switch (parse_transport(requested, pair_transport).kind) {
    case TransportKind::usb4_gpu: return std::string(direct_live ? gpu_name : host_name);
    case TransportKind::usb4_auto: return std::string(host_name);
    default: return requested;
    }
}
} // namespace strix::dist
