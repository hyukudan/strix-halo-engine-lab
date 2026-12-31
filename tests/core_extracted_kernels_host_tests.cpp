#include "strix/core/batch_norm_kernels.cuh"
#include "strix/core/bf16_cast_kernels.cuh"
#include "strix/core/hc_write_kernels.cuh"
#include "strix/core/warp_reduce_inline.cuh"
#include "strix/hip/core/rms_norm_rows.cuh"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

void check(bool ok) {
    if (!ok) std::abort();
}

std::uint32_t f32_bits(float v) {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

float bits_f32(std::uint32_t bits) {
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

}  // namespace

int main() {
    using strix::core::bf16_to_f32;
    using strix::core::f32_to_bf16_rne;
    using strix::core::hc_write_blocks;

    // Exact BF16 -> FP32 bit widening.
    check(f32_bits(bf16_to_f32(0x0000U)) == 0x00000000U);
    check(f32_bits(bf16_to_f32(0x8000U)) == 0x80000000U);
    check(f32_bits(bf16_to_f32(0x3f80U)) == 0x3f800000U);
    check(f32_bits(bf16_to_f32(0xbf80U)) == 0xbf800000U);
    check(f32_bits(bf16_to_f32(0x4049U)) == 0x40490000U);

    // Exhaustive round-trip across all finite and infinite BF16 encodings.
    for (std::uint32_t b = 0U; b <= 0xffffU; ++b) {
        const auto bf = static_cast<std::uint16_t>(b);
        if ((bf & 0x7f80U) == 0x7f80U && (bf & 0x007fU) != 0U) continue;  // skip NaNs
        check(f32_to_bf16_rne(bf16_to_f32(bf)) == bf);
    }

    // Round-to-nearest-even tie breaking (identical to gguf_nano_adapter.cuh).
    check(f32_to_bf16_rne(bits_f32(0x3f808000U)) == 0x3f80U);  // even LSB, exact half -> stay even
    check(f32_to_bf16_rne(bits_f32(0x3f818000U)) == 0x3f82U);  // odd LSB, exact half -> round up to even
    check(f32_to_bf16_rne(bits_f32(0x3f808001U)) == 0x3f81U);  // above half -> round up
    check(f32_to_bf16_rne(bits_f32(0x3f807fffU)) == 0x3f80U);  // below half -> round down
    check(f32_to_bf16_rne(bits_f32(0xbf818000U)) == 0xbf82U);  // negative odd tie -> away from zero to even

    // Hyper-Connections write grid sizing (float4 fast path for n_lanes == 3 && H % 4 == 0)
    // and lane-count validation (old[kHcWriteMaxLanes] requires 1 <= n_lanes <= 8).
    static_assert(strix::core::kHcWriteMaxLanes == 8U);
    static_assert(!strix::core::hc_write_lanes_supported(0U));
    static_assert(strix::core::hc_write_lanes_supported(1U));
    static_assert(strix::core::hc_write_lanes_supported(3U));
    static_assert(strix::core::hc_write_lanes_supported(8U));
    static_assert(!strix::core::hc_write_lanes_supported(9U));
    static_assert(hc_write_blocks(3072U, 0U) == 0U);
    static_assert(hc_write_blocks(3072U, 3U) == 3U);
    static_assert(hc_write_blocks(1024U, 3U) == 1U);
    static_assert(hc_write_blocks(1028U, 3U) == 2U);
    static_assert(hc_write_blocks(3070U, 3U) == 12U);
    static_assert(hc_write_blocks(3072U, 4U) == 12U);
    static_assert(hc_write_blocks(3072U, 2U) == 12U);
    static_assert(hc_write_blocks(3072U, 8U) == 12U);
    static_assert(hc_write_blocks(3072U, 9U) == 0U);
    check(hc_write_blocks(3072U, 3U) == 3U);
    check(hc_write_blocks(3072U, 4U) == 12U);
    check(hc_write_blocks(3072U, 0U) == 0U);
    check(hc_write_blocks(3072U, 9U) == 0U);

    // GDP output RMSNorm only supports V == 64 (2 warps of 32 lanes).
    static_assert(strix::core::kGdpOutRmsNormV == 64);
    static_assert(strix::core::gdp_out_rmsnorm_v_supported(64));
    static_assert(!strix::core::gdp_out_rmsnorm_v_supported(32));
    static_assert(!strix::core::gdp_out_rmsnorm_v_supported(128));
    check(strix::core::gdp_out_rmsnorm_v_supported(64));
    check(!strix::core::gdp_out_rmsnorm_v_supported(128));
    return 0;
}
