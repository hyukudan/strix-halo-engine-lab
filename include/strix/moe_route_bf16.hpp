#pragma once
#include "strix/env_flags.hpp"
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace strix {
// Integer RNE also preserves infinities and never turns a NaN into an infinity.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr std::uint16_t moe_route_bf16_bits(std::uint32_t bits) {
    if ((bits & 0x7fffffffU) > 0x7f800000U)
        return static_cast<std::uint16_t>((bits >> 16U) | 0x40U);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}
// The same slot image is used by the DA16, K-quant and CUDA down/merge pairs.
inline constexpr std::uint64_t moe_route_row_bytes(unsigned width, unsigned top_k, bool bf16) {
    return std::uint64_t{width} * top_k * (bf16 ? sizeof(std::uint16_t) : sizeof(float));
}
// Packed slot writes of the WMMA down epilogues (f16x down, GSQ, rot-lut). Lane l (l16 = l % 16) of a half-wave holds
// the dots of columns l16 and l16 + 16 of a 32-column group for one row. Two 16-bit stores per lane leave each store
// instruction 32 bytes per row (half the FP32 image's 64), so BF16 slots issued as many store instructions as FP32 for
// half the bytes. The pair rule packs one 32-bit word per lane instead: an even lane 2m stores columns 2m, 2m + 1 (its
// low dot and its odd neighbour's low dot); the odd lane 2m + 1 stores columns 16 + 2m, 17 + 2m (its even neighbour's
// high dot and its own high dot). One exchange with lane l ^ 1, one dword store: 64 contiguous bytes per row per
// instruction, the same BF16 bits at the same slot columns as the 16-bit stores.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr unsigned moe_route_bf16_pair_column(unsigned lane16) {
    return (lane16 & 1U) != 0U ? lane16 + 15U : lane16;
}
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr std::uint16_t moe_route_bf16_pair_send(unsigned lane16, std::uint16_t low, std::uint16_t high) {
    return (lane16 & 1U) != 0U ? low : high;
}
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr std::uint32_t moe_route_bf16_pair_word(unsigned lane16, std::uint16_t low, std::uint16_t high,
    std::uint16_t partner) {
    return (lane16 & 1U) != 0U ? (std::uint32_t{partner} | (std::uint32_t{high} << 16U)) :
        (std::uint32_t{low} | (std::uint32_t{partner} << 16U));
}
// Element c of an even slot column pair is the low half of the little-endian word.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr std::uint16_t moe_route_bf16_pair_half(std::uint32_t word, unsigned element) {
    return static_cast<std::uint16_t>(element != 0U ? word >> 16U : word & 0xffffU);
}
#if defined(__HIPCC__) || defined(__CUDACC__)
__device__ __forceinline__ float moe_route_bf16_load(const std::uint16_t* base, std::uint64_t slot_column) {
    return __uint_as_float(static_cast<std::uint32_t>(base[slot_column]) << 16U);
}

__device__ __forceinline__ float moe_route_bf16_store(std::uint16_t* base, std::uint64_t slot_column, float dot) {
    const auto bits = moe_route_bf16_bits(__float_as_uint(dot));
    base[slot_column] = bits;
    return __uint_as_float(static_cast<std::uint32_t>(bits) << 16U);
}
// Both elements of an even slot column pair with one 32-bit load (the two 16-bit loads of moe_route_bf16_load, same
// values). Requires slot_column even and a 4-byte aligned base, as every merge's 2p column is.
__device__ __forceinline__ float2 moe_route_bf16_load_pair(const std::uint16_t* base, std::uint64_t slot_column) {
    const std::uint32_t word = *reinterpret_cast<const std::uint32_t*>(base + slot_column);
    return make_float2(__uint_as_float(word << 16U), __uint_as_float(word & 0xffff0000U));
}
#endif
#if defined(__HIPCC__)
// The pair rule above on a wave32 half: low / high are the dots of columns group + lane16 and group + lane16 + 16 of one
// row. Lane lane16 ^ 1 must be active with the same row and group (every caller's row index depends only on the
// half-wave), and group must be even. quad_perm [1,0,3,2] is the l ^ 1 exchange.
__device__ __forceinline__ void moe_route_bf16_store_pair(std::uint16_t* base, std::uint64_t group, unsigned lane16,
    float low, float high) {
    const std::uint16_t lo = moe_route_bf16_bits(__float_as_uint(low)), hi = moe_route_bf16_bits(__float_as_uint(high));
    const auto send = static_cast<int>(moe_route_bf16_pair_send(lane16, lo, hi));
    const auto partner = static_cast<std::uint16_t>(static_cast<unsigned>(__builtin_amdgcn_update_dpp(0, send, 0xb1, 0xf, 0xf, false)));
    *reinterpret_cast<std::uint32_t*>(base + group + moe_route_bf16_pair_column(lane16)) =
        moe_route_bf16_pair_word(lane16, lo, hi, partner);
}
#endif
inline bool moe_route_bf16_environment_requested(const char* request, const char* baseline, const char* defaults) {
    return request && request[0] && request[0] != '0' &&
        !(baseline && std::string_view(baseline) == "1") && !(defaults && defaults[0] == '0');
}
inline bool moe_route_i8_enabled() {
    static const bool enabled=strix::envcfg::flag("STRIX_PREFILL_MOE_ROUTE_I8", false, strix::EnvFlagMatch::exact);
    return enabled;
}
// Codes and exponents are hot; the cold, fixed BF16 fallback plane fits the reserved FP32 row.
struct MoeRouteI8Layout { std::uint64_t values, groups_per_slot, exponents, fallback, bytes; };
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr MoeRouteI8Layout moe_route_i8_layout(unsigned hidden,unsigned top_k) {
    const std::uint64_t n=static_cast<std::uint64_t>(hidden)*top_k,g=(static_cast<std::uint64_t>(hidden)+31U)/32U;
    const auto exponents=(n+1U)&~std::uint64_t{1},fallback=exponents+2U*g*top_k;
    return {n,g,exponents,fallback,fallback+2U*n};
}
// Only the DA16 certificate down kernel (and its matching ordered merge) writes/reads the one-byte plane. Every other down
// organisation of the certificate path stores BF16 words into the same rows: the tier split, the LDS vector epilogue and
// the TILE64 down (bit 1 of STRIX_QPF2K_MOE_TILE64). With I8 the merge would decode BF16 bits as codes and exponents
// (non-finite accumulation), so I8 declines all three; BF16 keeps them. The TILE64 gate/up writes no route words.
struct MoeRouteOrganizations { bool tiers, lds_epilogue, tile64_down, declined; };
inline constexpr MoeRouteOrganizations moe_route_organizations(bool i8,bool tiers,bool lds_epilogue,bool tile64_down) {
    return {tiers&&!i8,lds_epilogue&&!i8,tile64_down&&!i8,i8&&(tiers||lds_epilogue||tile64_down)};
}
inline constexpr std::int16_t moe_route_i8_fallback=-32768;
// RNE(127.5) is 128: the upper endpoint is strict. Zero groups canonically use E=0.
// Keeping 2^E and its reciprocal normal avoids overflow/denormal scale intermediates.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr std::int16_t moe_route_i8_exponent(std::uint32_t magnitude) {
    if(!magnitude)return 0;
    if(magnitude>=0x7f800000U)return moe_route_i8_fallback;
    const int e=static_cast<int>(magnitude>>23U)-133+((magnitude&0x7fffffU)>=0x7f0000U?1:0);
    return e < -126 || e > 120 ? moe_route_i8_fallback : static_cast<std::int16_t>(e);
}
// Storage identity is separate from the prefill/decode profile-pair identity. The shared
// entry binds the env-only draft for receipts without a CLI/profile-table change.
inline constexpr std::string_view moe_prefill_storage_name(bool bf16,bool i8=moe_route_i8_enabled()) {
    return bf16 ? (i8 ? "fp16-v1+moeroute16+moeroutei8" : "fp16-v1+moeroute16") : "fp16-v1";
}
inline constexpr std::uint64_t moe_prefill_storage_identity(bool bf16,bool i8=moe_route_i8_enabled()) {
    std::uint64_t h=0xcbf29ce484222325ULL;
    for(const char c:moe_prefill_storage_name(bf16,i8)) {h^=static_cast<unsigned char>(c);h*=0x100000001b3ULL;}
    return h;
}
} // namespace strix
