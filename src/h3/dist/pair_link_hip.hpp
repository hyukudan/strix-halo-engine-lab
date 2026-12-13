#pragma once
#include "strix/dist/communicator_hip.hpp"
#include "strix/dist/gpu_direct.hpp"
#include "h3/dist/pair_link.hpp"
#include "h3/dist/pair_options.hpp"

#include <array>
#include <span>

namespace strix::h3::dist {

// Both runners agree on the control transport before opening device rings.
// A host-only peer must never start sending application data while the other
// endpoint is still in the direct discovery protocol.
template <std::size_t N>
inline std::unique_ptr<strix::dist::Communicator> open_pair(PairLink& link, const strix::dist::Usb4AutoOptions& opt,
    strix::dist::Group group, std::size_t capacity, bool prefer_gpu, const PairOptions& policy,
    const std::array<std::uint64_t, N>& setup, std::string& receipt) {
    namespace sd = strix::dist;
    auto& transport = link.transport;
    std::unique_ptr<sd::DeviceExchange> direct;
    try {
        const auto* staging = strix::envcfg::text("STRIX_DIST_STAGING");
        const auto* crc = strix::envcfg::text("STRIX_DIST_CRC_DEFER");
        const bool coherent = policy.coherent && !(staging && std::string_view(staging) == "copy");
        const bool defer = coherent && policy.defer_crc && transport->verifies_delivery() &&
            !(crc && std::string_view(crc) == "0") && !strix::envcfg::flag("STRIX_DIST_CHECK_ON_CALLER", false);
        if (!defer) group.transport_capabilities &= static_cast<std::uint16_t>(~sd::deferred_crc);
        const auto agree = [&](const auto& words) {
            auto peer = words;
            transport->exchange(std::as_bytes(std::span(words)), std::as_writable_bytes(std::span(peer)));
            if (peer != words) throw std::runtime_error("h3 pair input or transport policy mismatch");
        };
        const auto chunk = host_chunk_bytes(false);
        agree(std::array<std::uint64_t, 10>{0x4833504149520001ULL, group.plan, N, capacity, prefer_gpu, chunk,
            policy.coherent, policy.defer_crc, coherent, defer});
        agree(setup);
        receipt = link.topology.receipt();
        if (prefer_gpu) {
            std::string why, gpu_receipt;
            if (sd::usb4_gpu_direct_streams(opt, *transport, &why)) {
                direct = sd::usb4_gpu_direct(opt, link.topology, *transport, {}, &gpu_receipt);
                receipt += "; " + gpu_receipt;
            } else receipt += "; host fallback (" + why + ")";
        } else receipt += "; host requested";
        receipt += "; host chunk " + std::to_string(chunk) + (coherent ? ", coherent eligible" : ", copy") +
            (defer ? ", deferred CRC eligible" : ", inline CRC");
    } catch (...) {
        transport->abort("h3 pair setup failed");
        throw;
    }
    return std::make_unique<sd::Communicator>(group, std::move(transport), std::move(direct), capacity);
}

}  // namespace strix::h3::dist
