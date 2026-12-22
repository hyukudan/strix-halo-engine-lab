#pragma once
// The negotiated pair link layout as data (backend-neutral, host-only): for USB4, how many cables carry host streams,
// how many host streams each cable carries, their common raw link rate, and whether a GPU-direct device exchange is
// open; for RoCE v2 RDMA, the negotiated port rate in integer Gb/s and GPU-direct state. A pair speed receipt is valid
// only on the layout it was timed on (link rate and stream count set the exposed exchange time), so an engine admits a
// measured pair execution only on a layout listed with a receipt and spells key() into its execution key. Examples:
// USB4 layout 1 through usb4-auto = "usb4-host-2x2x40"; layout 2bq through usb4-auto = "usb4-host-2x1x40", through
// usb4gpu = "usb4-host-2x1x40+direct"; 25 Gb/s RoCE v2 RDMA = "rdma-host-25" or "rdma-host-25+direct".
#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

namespace strix::dist {

enum class LinkKind { none, usb4_host, rdma };

struct LinkLayout {
    unsigned cables = 0;          // distinct links (USB4 XDomains, or 1 for RDMA) carrying host streams
    unsigned host_per_cable = 0;  // host streams on every cable; 0 when the cables differ
    unsigned link_gbps = 0;       // common raw link rate in Gb/s; 0 when the streams differ or a rate is unknown
    bool direct = false;          // a GPU-direct device exchange is open beside the host streams
    LinkKind kind = LinkKind::none;
    std::vector<unsigned> cable_gbps{};  // per-cable raw link rates (populated when mixed rates are observed)
    // Every field determined: a uniform layout a receipt can name.
    [[nodiscard]] bool known() const noexcept {
        switch (kind) {
        case LinkKind::none: return false;
        case LinkKind::usb4_host: return cables != 0 && host_per_cable != 0 && link_gbps != 0;
        case LinkKind::rdma: return link_gbps != 0;
        }
        return false;
    }
    // "usb4-host-<cables>x<per cable>x<Gb/s>[+direct]" or "rdma-host-<Gb/s>[+direct]"; "unknown" otherwise.
    [[nodiscard]] std::string key() const {
        if (!known()) return "unknown";
        std::string k;
        switch (kind) {
        case LinkKind::none: return "unknown";
        case LinkKind::usb4_host:
            k = "usb4-host-" + std::to_string(cables) + "x" + std::to_string(host_per_cable) + "x" +
                std::to_string(link_gbps);
            break;
        case LinkKind::rdma:
            k = "rdma-host-" + std::to_string(link_gbps);
            break;
        }
        if (direct) k += "+direct";
        return k;
    }
    // Diagnostic spelling: equals key() when known(); for mixed-rate USB4 cables lists the sorted per-cable Gb/s
    // rates so fallback warnings explain why the layout is unmeasured without qualifying it.
    [[nodiscard]] std::string describe() const {
        if (known()) return key();
        if (!cable_gbps.empty()) {
            std::string d = "unknown (mixed-rate";
            for (std::size_t i = 0; i < cable_gbps.size(); ++i)
                d += (i == 0 ? " " : "+") + std::to_string(cable_gbps[i]);
            d += " Gb/s";
            if (host_per_cable != 0U) d += ", " + std::to_string(host_per_cable) + " stream/cable";
            if (direct) d += ", +direct";
            d += ")";
            return d;
        }
        return direct ? "unknown (+direct)" : "unknown";
    }
};

// Classifies the negotiated host streams (any range of records with .xdomain and .link_gbps, e.g.
// Usb4Topology::streams). A stream without an XDomain or with a fractional rate makes the layout unknown.
// Mixed-rate cables stay unknown (unqualified: link_gbps=0, kind=none) while recording sorted per-cable rates
// in cable_gbps for diagnostics.
template <class Streams>
[[nodiscard]] LinkLayout classify_link(const Streams& streams, bool direct) {
    LinkLayout layout;
    layout.direct = direct;
    std::vector<std::string> domains;
    std::vector<unsigned> per_domain;
    std::vector<unsigned> stream_gbps;
    double rate = -1.0;
    bool mixed_rate = false;
    bool mixed_within_cable = false;
    for (const auto& stream : streams) {
        const double gbps = stream.link_gbps;
        if (std::string_view(stream.xdomain).empty() || !(gbps > 0.0) || gbps != std::floor(gbps)) return {0, 0, 0, direct};
        const auto ugbps = static_cast<unsigned>(gbps);
        if (rate < 0.0) rate = gbps;
        else if (gbps != rate) mixed_rate = true;
        const auto at = std::find(domains.begin(), domains.end(), std::string(stream.xdomain));
        if (at == domains.end()) {
            domains.emplace_back(stream.xdomain);
            per_domain.push_back(1U);
            stream_gbps.push_back(ugbps);
        } else {
            const auto idx = static_cast<std::size_t>(at - domains.begin());
            ++per_domain[idx];
            if (stream_gbps[idx] != ugbps) mixed_within_cable = true;
        }
    }
    if (domains.empty()) return layout;
    const bool even = std::all_of(per_domain.begin(), per_domain.end(), [&](unsigned n) { return n == per_domain.front(); });
    layout.cables = static_cast<unsigned>(domains.size());
    layout.host_per_cable = even ? per_domain.front() : 0U;
    if (mixed_rate || mixed_within_cable) {
        std::vector<unsigned> rates;
        if (mixed_within_cable) {
            for (const auto& stream : streams) rates.push_back(static_cast<unsigned>(stream.link_gbps));
        } else {
            rates = std::move(stream_gbps);
        }
        std::sort(rates.begin(), rates.end());
        layout.cable_gbps = std::move(rates);
        layout.link_gbps = 0U;
        layout.kind = LinkKind::none;
        return layout;
    }
    layout.link_gbps = static_cast<unsigned>(rate);
    layout.kind = layout.host_per_cable != 0U && layout.link_gbps != 0U ? LinkKind::usb4_host : LinkKind::none;
    return layout;
}

// Classifies a negotiated RoCE v2 RDMA pair link by its port rate in integer Gb/s and GPU-direct state.
[[nodiscard]] inline LinkLayout classify_rdma_link(unsigned link_gbps, bool direct) noexcept {
    if (link_gbps == 0U) return {0U, 0U, 0U, direct, LinkKind::none};
    return {1U, 1U, link_gbps, direct, LinkKind::rdma};
}

// Whether `layout` is one of the measured layouts (keys as spelled by LinkLayout::key()).
template <class Keys>
[[nodiscard]] bool measured_layout(const LinkLayout& layout, const Keys& keys) {
    if (!layout.known()) return false;
    const auto key = layout.key();
    return std::any_of(std::begin(keys), std::end(keys), [&](std::string_view k) { return k == key; });
}

}  // namespace strix::dist
