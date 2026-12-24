#pragma once

#include <cstdint>

namespace strix::weight {

// An in-memory format key. Container tags and versioned identity hashes encode
// formats explicitly at their boundaries.
enum class DecoderFormat : std::uint8_t {
    f32, f16, bf16,
    q8_0, q4_0, q5_0, q5_1, q3_k, q4_k, q5_k, q6_k,
    iq2_s, iq3_xxs, iq3_s, iq4_nl, iq4_xs, q2_0, iq2_xxs, q2_k, mxfp4,
    fp8_block, nvfp4, mxfp8, exl3, exl3_transport,
    iu4_g64, q6p32, cb4, u5, u6, int8_channel, w4a8_grouped,
    kv_e4m3, kv_int8, count,  // Size of the decoder protocol catalogue.
    // Other in-memory keys used by backend bindings.
    q4_g64, q6_g64, e4m3_b128, mxfp4_b32, sp2, sp3, sp4, e4m3_row, int8_row,
    w8_group32, q8_0_tiled_16x32_a8, nvfp4_tile, affine4,
    bf16_band128,  // lossless exponent-banded BF16 rows (src/core/weight_decode.hpp)
    h32_iq4_nl,    // IQ4_NL with the H32 lane layout (src/hip_moe_experts_launcher.hip)
    int4_g128,     // compressed-tensors symmetric INT4 group-128 row blocks (68 B/128 weights, FP32 scale + 64B nibbles)
    none, unsupported, key_count,
    // Source aliases for the same storage layouts.
    exl3_mul1 = exl3_transport, iu4 = iu4_g64, q8 = q8_0, w6_group32 = q6p32,
    sp2_b32 = sp2,
};

} // namespace strix::weight
