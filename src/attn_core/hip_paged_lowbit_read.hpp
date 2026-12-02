#pragma once

#include "paged_kv_policy.hpp"
#include "strix/attn/kv_grouped_rows.hpp"

#include <cstdio>
#include <type_traits>

namespace strix::attn_core::dense {

inline bool hip_paged_int8_read_enabled() {
    static const bool enabled = envcfg::flag("STRIX_HIP_PAGED_INT8_READ", true, EnvFlagMatch::exact);
    return enabled;
}

inline bool hip_paged_4bit_read_enabled() {
    static const bool enabled = envcfg::flag("STRIX_HIP_PAGED_4BIT_READ", true, EnvFlagMatch::exact);
    return enabled;
}

template <kv::Form Form, bool Packed, bool Paired>
inline void note_hip_paged_read() {
    static const int receipt = std::fprintf(stderr,
        "%s op=read attention=%s loader=%s%s event=enqueue\n", paged_kv::hip_paged_receipt<Form>,
        Packed ? "packed" : "dense", Paired ? "paired-bf16" : "generic",
        Form == kv::Form::int8_token && Paired ? " addressing=cached-page" : "");
    static_cast<void>(receipt);
}

__device__ __forceinline__ std::uint32_t round_bf16_high(float x) {
    const auto u = __builtin_bit_cast(std::uint32_t, x);
    const auto rounded = u + 0x7fffU + ((u >> 16U) & 1U);
    return __builtin_amdgcn_class(x, 3U) ? u | 0x00400000U : rounded; // signaling or quiet NaN
}

// The dense loop keeps these three words in flight until it stages the tile.
struct HipPagedInt8Packet {
    std::uint32_t low, high;
    float scale;
};

// Bind one head's code base and scale per token and plane. Round to the same
// BF16 bits as the generic reader, including nonfinite inputs.
struct HipPagedInt8Head {
    using Layout = attn::kv_grouped_rows::Row<kv::Form::int8_token>;
    using Pair = std::uint32_t;
    const std::uint8_t* codes{};
    float scale{};

    __device__ __forceinline__ static HipPagedInt8Head bind(Layout layout, const std::uint8_t* row, unsigned head) {
        return row ? HipPagedInt8Head{layout.codes(row, head), *reinterpret_cast<const float*>(layout.scales(row, head))}
                   : HipPagedInt8Head{};
    }

    template <unsigned Byte>
    __device__ __forceinline__ float scaled(Pair codes4) const {
        // Keep the sign extension in i32 so the compiler can fold it into
        // one signed byte extract before the FP32 conversion.
        const auto code = __builtin_bit_cast(std::int32_t, codes4 << (24U - 8U * Byte)) >> 24U;
        return static_cast<float>(code) * scale;
    }

    template <unsigned Byte>
    __device__ __forceinline__ Pair pair(Pair codes4) const {
        const auto low = scaled<Byte>(codes4);
        const auto high = scaled<Byte + 1U>(codes4);
        return __builtin_amdgcn_perm(round_bf16_high(high), round_bf16_high(low), 0x07060302U);
    }

    // A signed byte converts exactly to BF16. The caller applies scale to
    // QK or P when using the scaled-dot numerical route.
    template <class Vector>
    __device__ __forceinline__ Vector load_unscaled(unsigned column) const {
        if (!codes) return Vector{};
        const auto packet = *reinterpret_cast<const std::uint64_t*>(codes + column);
        Vector result;
#pragma unroll
        for (unsigned i = 0U; i < 4U; ++i) {
            const auto lo = static_cast<std::int8_t>(packet >> (16U * i));
            const auto hi = static_cast<std::int8_t>(packet >> (16U * i + 8U));
            result[i] = __builtin_amdgcn_perm(__builtin_bit_cast(Pair, static_cast<float>(hi)),
                                              __builtin_bit_cast(Pair, static_cast<float>(lo)), 0x07060302U);
        }
        return result;
    }

    template <class Vector>
    __device__ __forceinline__ Vector load(unsigned column) const {
        if (!codes) return Vector{};
        return expand<Vector>(prefetch(column));
    }

    __device__ __forceinline__ HipPagedInt8Packet prefetch(unsigned column) const {
        if (!codes) return {};
        const auto packet = *reinterpret_cast<const std::uint64_t*>(codes + column);
        return {static_cast<Pair>(packet), static_cast<Pair>(packet >> 32U), scale};
    }

    template <class Vector>
    __device__ __forceinline__ static Vector expand(HipPagedInt8Packet p) {
        const HipPagedInt8Head head{nullptr, p.scale};
        return Vector{head.pair<0U>(p.low), head.pair<2U>(p.low), head.pair<0U>(p.high), head.pair<2U>(p.high)};
    }
};

struct HipPaged4BitPacket {
    std::uint32_t codes, scale;
};

template <kv::Form Form>
struct HipPaged4BitHead {
    static_assert(paged_kv::hip_paged_4bit(Form));
    using Layout = attn::kv_grouped_rows::Row<Form>;
    using Word = std::uint32_t;

    const std::uint8_t* codes{};
    const std::uint8_t* scales{};

    __device__ __forceinline__ static HipPaged4BitHead bind(Layout layout, const std::uint8_t* row, unsigned head) {
        return row ? HipPaged4BitHead{layout.codes(row, head), layout.scales(row, head)} : HipPaged4BitHead{};
    }

    template <unsigned Nibble>
    __device__ __forceinline__ static Word scaled_bf16_high(Word packet, float scale) {
        if constexpr (Form == kv::Form::int4_g16) {
            // Sign extending the 4-bit field lowers to a signed bit extract.
            const auto code = __builtin_bit_cast(std::int32_t, packet << (28U - 4U * Nibble)) >> 28U;
            return round_bf16_high(scale * static_cast<float>(code));
        } else {
            using namespace weight::scalar_float;
            const auto code = static_cast<std::uint8_t>((packet >> (4U * Nibble)) & 15U);
            // E2M1 × E4M3 fits exactly in BF16 (including signed zero).
            // A nonfinite scale decodes as a quiet NaN in e4m3().
            return f2u(e2m1(code) * scale);
        }
    }

    template <unsigned Nibble>
    __device__ __forceinline__ static Word pair(Word packet, float scale) {
        return __builtin_amdgcn_perm(scaled_bf16_high<Nibble + 1U>(packet, scale),
                                     scaled_bf16_high<Nibble>(packet, scale), 0x07060302U);
    }

    __device__ __forceinline__ HipPaged4BitPacket prefetch(unsigned column) const {
        if (!codes) return {};
        const unsigned group = column / Layout::group;
        const auto packet = *reinterpret_cast<const Word*>(codes + column / 2U);
        if constexpr (Form == kv::Form::int4_g16)
            return {packet, reinterpret_cast<const std::uint16_t*>(scales)[group]};
        else
            return {packet, scales[group]};
    }

    template <class Vector>
    __device__ __forceinline__ static Vector expand(HipPaged4BitPacket packet) {
        const float scale = [&] {
            if constexpr (Form == kv::Form::int4_g16)
                return attn::cache_shadow::f16_decode(static_cast<std::uint16_t>(packet.scale));
            else
                return weight::scalar_float::e4m3(static_cast<std::uint8_t>(packet.scale));
        }();
        return Vector{pair<0U>(packet.codes, scale), pair<2U>(packet.codes, scale),
                      pair<4U>(packet.codes, scale), pair<6U>(packet.codes, scale)};
    }

    template <class Vector>
    __device__ __forceinline__ Vector load(unsigned column) const {
        return expand<Vector>(prefetch(column));
    }
};

template <kv::Form Form>
using HipPagedHead = std::conditional_t<Form == kv::Form::int8_token, HipPagedInt8Head, HipPaged4BitHead<Form>>;

} // namespace strix::attn_core::dense
