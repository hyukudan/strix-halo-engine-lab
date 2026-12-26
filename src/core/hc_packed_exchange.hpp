#pragma once

#if defined(__HIPCC__)
#include "core/hc_core.hpp"
#include "xport/exchange_format_hip.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::core::hc {

// Single-element widen matching dist::block_partials::unpack_packet<Bits> / xport::hip::widen_packet<Format> verbatim.
// For i8b64, every 32-lane wave reads one uniform 4-byte scale and eight 4-byte code dwords (4 lanes share each dword).
template <unsigned Bits>
__device__ __forceinline__ float widen_block_elem(const void* seg, std::size_t elem) {
    using namespace strix::dist::block_partials;
    const auto* blk = static_cast<const std::byte*>(seg) + (elem / kValues) * kBlockBytes<Bits>;
    const unsigned idx = static_cast<unsigned>(elem % kValues);
    const unsigned pkt = idx / kPacketValues;
    const unsigned lane = idx % kPacketValues;
    std::uint32_t scale = 0, packed = 0;
    if constexpr (Bits == 8) {
        static_assert(kScaleBytes == 4 && kPacketBytes<8> == 4 && kBlockBytes<8> == 68);
        static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
        __builtin_memcpy(&scale, blk, sizeof(scale));
        __builtin_memcpy(&packed, blk + kScaleBytes + pkt * kPacketBytes<8>, sizeof(packed));
    } else {
        scale = read_word<kScaleBytes>(blk);
        packed = read_word<kPacketBytes<Bits>>(blk + kScaleBytes + pkt * kPacketBytes<Bits>);
    }
    return decode<Bits>((packed >> (Bits * lane)) & ((1U << Bits) - 1U), scale);
}

template <strix::xport::ExchangeFormat Format>
__device__ __forceinline__ float widen_wire_elem(const void* seg, std::size_t elem) {
    constexpr unsigned bits = strix::xport::exchange_block_bits(Format);
    if constexpr (bits != 0) {
        return widen_block_elem<bits>(seg, elem);
    } else if constexpr (Format == strix::xport::ExchangeFormat::bf16) {
        std::uint16_t word;
        __builtin_memcpy(&word, static_cast<const std::byte*>(seg) + elem * sizeof(word), sizeof(word));
        return strix::xport::hip::widen_bf16(word);
    } else {
        static_assert(Format == strix::xport::ExchangeFormat::f16);
        return strix::xport::hip::widen_f16(seg, elem);
    }
}

template <class Consume, strix::xport::ExchangeFormat Format, bool Bracket, bool Wait>
static __global__ __launch_bounds__(256) void expand_packed_kernel(const float* input, const float* mix,
                                                                   const void* rank0, const void* rank1,
                                                                   typename Consume::View view, float* out,
                                                                   unsigned* flag, unsigned flag_stride) {
    constexpr unsigned hidden = Consume::hidden;
    static_assert(hidden % 256 == 0);
    static_assert(hidden % strix::dist::block_partials::kValues == 0);
    if constexpr (Wait) Consume::wait(view);
    const unsigned r = blockIdx.y, i = blockIdx.x * 256U + threadIdx.x;
    if (i >= hidden) return;
    const float* m = mix + static_cast<std::size_t>(r) * 24U;
    const auto row = static_cast<std::size_t>(r) * 4U * hidden;
    const std::size_t elem = static_cast<std::size_t>(r) * hidden + i;
    const float sub = strix::xport::rank_order_sum(widen_wire_elem<Format>(rank0, elem),
                                                    widen_wire_elem<Format>(rank1, elem));
    for (unsigned k = 0; k < 4U; ++k) {
        const auto offset = row + static_cast<std::size_t>(k) * hidden + i;
        float value;
        if constexpr (Bracket) value = m[4U + k] * sub + input[offset];
        else value = packed_expand(m, input + row, sub, k, i, hidden);
        Consume::flag(flag ? flag + static_cast<std::size_t>(r) * flag_stride : nullptr, value);
        out[offset] = value;
    }
}

}  // namespace strix::core::hc
#endif
