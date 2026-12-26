#pragma once

#include "xport/pair_exchange_adapter.hpp"

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>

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

// Block-scaled formats (e.g. i8b64) substitute non-finite lanes with 0 on the wire, so the peer's hidden
// state and logits can stay finite when only one rank hits NaN/Inf. Those formats must exchange the step
// verdict symmetrically between ranks; f32 and 16-bit formats (bf16 propagates Inf) need no peer round trip.
inline constexpr bool decode_wire_needs_peer_settle(xport::ExchangeFormat format) noexcept {
    return xport::exchange_block_bits(format) != 0U;
}

inline constexpr std::uint32_t kDecodeWireInvalidTagLayer = 0x64776976U;  // "dwiv"

// Symmetrically settles a packed decode step. For block-scaled formats (decode_wire_needs_peer_settle),
// exchanges a 4-byte local verdict flag (0/1) with the peer before throwing so both ranks discard a bad
// step together before sampling or committing tokens. Non-block formats incur zero wire overhead.
template<class SettleLocal, class Exchange>
inline void settle_decode_wire_pair(xport::ExchangeFormat format, std::uint64_t step,
                                    SettleLocal&& settle_local, Exchange&& exchange) {
    if (format == xport::ExchangeFormat::f32) return;
    if (!decode_wire_needs_peer_settle(format)) {
        settle_local();
        return;
    }
    std::exception_ptr local_error;
    try {
        settle_local();
    } catch (...) {
        local_error = std::current_exception();
    }
    const std::uint32_t local_invalid = local_error ? 1U : 0U;
    const std::uint32_t peer_invalid = static_cast<std::uint32_t>(exchange(local_invalid));
    if (local_error) std::rethrow_exception(local_error);
    if (peer_invalid != 0U)
        throw std::runtime_error("ds41 exchange " + std::string(xport::exchange_format_name(format)) +
                                 ": peer discarded step " + std::to_string(step) +
                                 " due to invalid pack lane(s) (rerun with the f32 wire)");
}

} // namespace strix::deepseek41::batch_forward_detail
