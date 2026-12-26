#pragma once

#include "xport/pair_exchange_adapter.hpp"

namespace strix::deepseek41::batch_forward_detail {

inline constexpr xport::PairWireCapability kDs41DecodeWireCaps[] = {
    {xport::ExchangeFormat::bf16, profile::Name::fast, "bf16-rne-v1"},
    {xport::ExchangeFormat::i8b64, profile::Name::turbo, "i8b64-maxabs-v1"},
};
inline constexpr xport::PairWireBinding kDs41DecodeWire{"ds41", "STRIX_DS41_DECODE_WIRE", kDs41DecodeWireCaps};

inline xport::ExchangeFormat parse_ds41_decode_wire(const char* raw, profile::Name tier, bool baseline) {
    if (raw == nullptr || *raw == '\0') return xport::ExchangeFormat::f32;
    const std::string_view v(raw);
    const char* normalized = (v == "fp32") ? "f32" : raw;
    return xport::resolve_pair_wire(kDs41DecodeWire, normalized, tier, baseline).format;
}

// Even a rejected setting must participate in the fixed-size control exchange.
// Otherwise the peer could wait for a format word that never arrives.
template<class Exchange>
inline xport::ExchangeFormat agree_decode_wire(const char* raw, profile::Name tier, bool baseline, Exchange exchange) {
    xport::ExchangeFormat local;
    try {
        local = parse_ds41_decode_wire(raw, tier, baseline);
    } catch (const std::invalid_argument&) {
        exchange(UINT32_MAX);
        throw;
    }
    const auto peer = static_cast<xport::ExchangeFormat>(exchange(static_cast<std::uint32_t>(local)));
    if (peer != local)
        throw std::runtime_error("deepseek41 batch forward: rank mismatch in STRIX_DS41_DECODE_WIRE (" +
                                 std::string(xport::exchange_format_name(local)) + " vs " +
                                 xport::exchange_format_name(peer) + ")");
    return local;
}

} // namespace strix::deepseek41::batch_forward_detail
