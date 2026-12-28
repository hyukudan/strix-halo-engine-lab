#pragma once
// Device side of the TP2 exchange format (xport/exchange_format.hpp), HIP backend core: the pack body a producer /
// copy kernel runs and the widening loads the consumer uses.
#include <hip/hip_runtime.h>
#include "exchange_format.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::xport::hip {

// 8 binary32 -> 8 binary16 (RNE: v_cvt_f16_f32 in the default rounding mode). `overflow` is set when a finite input
// rounds to an infinity (|x| >= 65520): the exchange must then fail closed (the caller counts it).
__device__ inline uint4 pack_f16x8(const float4 a, const float4 b, bool& overflow) {
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    _Float16 h[8];
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int i = 0; i < 8; ++i) {
        h[i] = static_cast<_Float16>(v[i]);
        overflow |= __builtin_isinf(static_cast<float>(h[i])) && !__builtin_isinf(v[i]) && v[i] == v[i];
    }
    uint4 out;
    __builtin_memcpy(&out, h, sizeof(out));
    return out;
}

// Eight BF16 values use the same vector transaction as binary16.
__device__ inline uint4 pack_bf16x8(const float4 a, const float4 b, bool& overflow) {
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    std::uint16_t h[8];
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int i = 0; i < 8; ++i) {
        const auto word = __float_as_uint(v[i]);
        h[i] = round_exchange_bf16(word);
        overflow |= exchange_bf16_overflow(word);
    }
    uint4 out;
    __builtin_memcpy(&out, h, sizeof(out));
    return out;
}

__device__ inline float widen_bf16(std::uint16_t word) {
    return numeric::bf16_bits::bf16_to_float(word);
}

__device__ inline void widen_bf16x8(const uint4 q, float* out) {
    std::uint16_t h[8];
    __builtin_memcpy(h, &q, sizeof(q));
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int i = 0; i < 8; ++i) out[i] = widen_bf16(h[i]);
}

// 8 binary16 (one 16-byte load) -> 8 binary32, exact.
__device__ inline void widen_f16x8(const uint4 q, float* out) {
    _Float16 h[8];
    __builtin_memcpy(h, &q, sizeof(q));
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (int i = 0; i < 8; ++i) out[i] = static_cast<float>(h[i]);
}

__device__ inline float widen_f16(const void* base, std::size_t i) {
    return static_cast<float>(static_cast<const _Float16*>(base)[i]);
}

// Grid-stride pack of `elems` binary32 values (a multiple of 8, 16-byte aligned src / dst) into binary16; returns
// whether this thread saw an overflow (the caller reduces / counts).
template<ExchangeFormat Format>
__device__ inline bool pack_half_grid(void* dst, const float* src, std::size_t elems) {
    const std::size_t n8 = elems / 8, stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* s = reinterpret_cast<const float4*>(src);
    auto* d = static_cast<uint4*>(dst);
    bool overflow = false;
    static_assert(Format == ExchangeFormat::f16 || Format == ExchangeFormat::bf16);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += stride) {
        if constexpr (Format == ExchangeFormat::bf16) d[i] = pack_bf16x8(s[2 * i], s[2 * i + 1], overflow);
        else d[i] = pack_f16x8(s[2 * i], s[2 * i + 1], overflow);
    }
    return overflow;
}

// Sixteen adjacent lanes cover one scale group. Each lane owns an integral
// packet of bytes, so packs at every width need no overlapping stores.
template<unsigned Bits>
__device__ inline bool pack_block_grid(void* dst, const float* src, std::size_t elems) {
    using namespace dist::block_partials;
    const auto thread = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto stride = static_cast<std::size_t>(gridDim.x) * blockDim.x / kPackets;
    const unsigned packet = threadIdx.x % kPackets;
    const auto count = blocks(elems);
    bool invalid = false;
    for (std::size_t b = thread / kPackets; b < count; b += stride) {
        std::uint32_t words[kPacketValues], scale = 0;
        const auto first = b * kValues + packet * kPacketValues;
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (unsigned i = 0; i < kPacketValues; ++i) {
            words[i] = first + i < elems ? float_word(src[first + i]) : 0U;
            const auto mag = magnitude(words[i]);
            invalid |= mag >= kInfinity;
            if (mag < kInfinity && mag > scale) scale = mag;
        }
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (int step = static_cast<int>(kPackets) / 2; step != 0; step >>= 1) {
            const auto peer = __shfl_xor(scale, step, static_cast<int>(kPackets));
            if (peer > scale) scale = peer;
        }
        auto* block = static_cast<std::byte*>(dst) + b * kBlockBytes<Bits>;
        if (packet == 0) write_word<kScaleBytes>(block, scale);
        pack_packet<Bits>(block + kScaleBytes + packet * kPacketBytes<Bits>, words, scale);
    }
    return invalid;
}

template<unsigned Bits>
__device__ inline void widen_block_packet(const void* src, std::size_t packet, float* dst) {
    using namespace dist::block_partials;
    const auto* block = static_cast<const std::byte*>(src) + (packet / kPackets) * kBlockBytes<Bits>;
    unpack_packet<Bits>(block, static_cast<unsigned>(packet % kPackets), dst);
}

// ---- Fused wire formats: the producer packs in registers, the consumer widens and sums in registers. ----
//
// A wire segment is addressed in packets of dist::block_partials::kPacketValues (4) values in every format, so one
// producer / consumer body serves f32 (EXACT: the FP32 words, untouched), the 16-bit formats and the block-scaled
// integers. A message is one segment, or two when it is a split-producer chunk frame (head part, tail part).

inline constexpr unsigned kExchangePacket = dist::block_partials::kPacketValues;

// True for formats whose producer epilogue can write each element independently
// directly into the TX slot without cross-lane scale-group staging.
inline constexpr bool exchange_scalar_pack_supported(ExchangeFormat f) noexcept {
    return f == ExchangeFormat::f32 || f == ExchangeFormat::f16 || f == ExchangeFormat::bf16;
}

// Scalar producer epilogue: converts and stores one element at `idx` into `dst`.
// Bitwise identical to ProducerPackWriter<Format>::store for f32, f16, and bf16.
// Returns true if the format cannot carry this value (finite overflow for f16/bf16).
template<ExchangeFormat Format>
__device__ inline bool store_exchange_scalar(void* dst, std::size_t idx, float value) {
    if constexpr (Format == ExchangeFormat::f32) {
        static_cast<float*>(dst)[idx] = value;
        return false;
    } else if constexpr (Format == ExchangeFormat::bf16) {
        const auto word = __float_as_uint(value);
        static_cast<std::uint16_t*>(dst)[idx] = round_exchange_bf16(word);
        return exchange_bf16_overflow(word);
    } else {
        static_assert(Format == ExchangeFormat::f16);
        const auto half = static_cast<_Float16>(value);
        const bool overflow = __builtin_isinf(static_cast<float>(half)) && !__builtin_isinf(value) && value == value;
        std::uint16_t bits;
        __builtin_memcpy(&bits, &half, sizeof(bits));
        static_cast<std::uint16_t*>(dst)[idx] = bits;
        return overflow;
    }
}

// Trait describing direct producer-side pack-and-publish support for an ExchangeFormat.
template<ExchangeFormat Format>
struct ProducerPackPublishTrait {
    static constexpr bool scalar = exchange_scalar_pack_supported(Format);
    static constexpr unsigned element_bytes = Format == ExchangeFormat::f32 ? 4U
                                            : (exchange_block_bits(Format) == 0 ? 2U : 0U);
    __device__ static inline bool store_scalar(void* dst, std::size_t idx, float value) {
        return store_exchange_scalar<Format>(dst, idx, value);
    }
};

// Producer epilogue: stores packet `packet` (4 FP32 values held by this lane) of the segment at `segment`.
//   f32:   the four words as they are (one 16-byte store). Never changes a bit.
//   16-bit: four rounded halves (one 8-byte store).
//   block: lanes [16 g, 16 g + 16) of a wave hold the 16 packets of one scale group (lane mod 16 == packet mod 16) and
//          all of them call store() in the same control flow: the group maximum is four lane exchanges, no shared
//          memory; lane 0 of the group also stores the scale word.
// Returns whether this lane held a value the format cannot carry (nonfinite for a block format, a finite value that
// rounds to an infinity for a 16-bit one); the caller counts it and the exchange is discarded.
template<ExchangeFormat Format>
struct ProducerPackWriter {
    static constexpr unsigned kBits = exchange_block_bits(Format);
    static constexpr unsigned kGroupLanes = kBits != 0 ? dist::block_partials::kPackets : 1U;

    __device__ static inline bool store(void* segment, std::size_t packet, const float* values) {
        using namespace dist::block_partials;
        if constexpr (Format == ExchangeFormat::f32) {
            static_cast<float4*>(segment)[packet] = make_float4(values[0], values[1], values[2], values[3]);
            return false;
        } else if constexpr (kBits == 0) {
            std::uint16_t halves[kExchangePacket];
            bool overflow = false;
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
            for (unsigned i = 0; i < kExchangePacket; ++i) {
                if constexpr (Format == ExchangeFormat::bf16) {
                    const auto word = __float_as_uint(values[i]);
                    halves[i] = round_exchange_bf16(word);
                    overflow |= exchange_bf16_overflow(word);
                } else {
                    const auto half = static_cast<_Float16>(values[i]);
                    overflow |= __builtin_isinf(static_cast<float>(half)) && !__builtin_isinf(values[i]) && values[i] == values[i];
                    __builtin_memcpy(&halves[i], &half, sizeof(half));
                }
            }
            std::uint64_t out;
            __builtin_memcpy(&out, halves, sizeof(out));
            static_cast<std::uint64_t*>(segment)[packet] = out;
            return overflow;
        } else {
            std::uint32_t words[kPacketValues], scale = 0;
            bool invalid = false;
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
            for (unsigned i = 0; i < kPacketValues; ++i) {
                words[i] = float_word(values[i]);
                const auto mag = magnitude(words[i]);
                invalid |= mag >= kInfinity;
                if (mag < kInfinity && mag > scale) scale = mag;
            }
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
            for (int step = static_cast<int>(kPackets) / 2; step != 0; step >>= 1) {
                const auto peer = __shfl_xor(scale, step, static_cast<int>(kPackets));
                if (peer > scale) scale = peer;
            }
            const auto lane = static_cast<unsigned>(packet % kPackets);
            auto* block = static_cast<std::byte*>(segment) + (packet / kPackets) * kBlockBytes<kBits>;
            if (lane == 0) write_word<kScaleBytes>(block, scale);
            pack_packet<kBits>(block + kScaleBytes + lane * kPacketBytes<kBits>, words, scale);
            return invalid;
        }
    }
};

// Consumer load: packet `packet` of one wire segment, widened to FP32.
template<ExchangeFormat Format>
__device__ inline void widen_packet(const void* segment, std::size_t packet, float* out) {
    constexpr unsigned bits = exchange_block_bits(Format);
    if constexpr (Format == ExchangeFormat::f32) {
        const float4 v = static_cast<const float4*>(segment)[packet];
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    } else if constexpr (bits == 0) {
        const std::uint64_t q = static_cast<const std::uint64_t*>(segment)[packet];
        std::uint16_t halves[kExchangePacket];
        __builtin_memcpy(halves, &q, sizeof(q));
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
        for (unsigned i = 0; i < kExchangePacket; ++i) {
            if constexpr (Format == ExchangeFormat::bf16) {
                out[i] = widen_bf16(halves[i]);
            } else {
                _Float16 half;
                __builtin_memcpy(&half, &halves[i], sizeof(half));
                out[i] = static_cast<float>(half);
            }
        }
    } else {
        widen_block_packet<bits>(segment, packet, out);
    }
}

// The join of one packet: out[i] = widen(rank 0)[i] + widen(rank 1)[i] (rank_order_sum: one FP32 addition, never
// contracted with the widening multiply). Both ranks run this on the same two payloads in the same order, so their
// sums, and every state built from them, agree bit for bit in every format. f32 is `p0[i] + p1[i]`: the EXACT sum.
template<ExchangeFormat Format>
__device__ inline void load_peer_sum(const void* rank0, const void* rank1, std::size_t packet, float* out) {
    float a[kExchangePacket], b[kExchangePacket];
    widen_packet<Format>(rank0, packet, a);
    widen_packet<Format>(rank1, packet, b);
#if defined(__clang__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (unsigned i = 0; i < kExchangePacket; ++i) out[i] = rank_order_sum(a[i], b[i]);
}
template<ExchangeFormat Format>
__device__ inline void load_peer_sum(const void* local, const void* peer, unsigned rank, std::size_t packet, float* out) {
    const PeerOrder<const void*> order = peer_order(local, peer, rank);
    load_peer_sum<Format>(order.rank0, order.rank1, packet, out);
}

}  // namespace strix::xport::hip
