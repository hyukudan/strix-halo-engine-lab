#pragma once
// Shared slow FP32 BASE reference path for native 68-byte/group symmetric INT4 g128 routed MoE experts.
//
// Uses strix::core::weight_decode::Chunk<Format::int4_g128> directly on device in ascending column order
// (without FMA contraction) and strix::moe::declared_math::swiglu_clamped, matching host
// strix::moe_core::int4_g128::project_routed_experts(..., DotMode::exact_dequant) bit-for-bit.
#include "strix/moe/activation_policy.hpp"
#include "strix/moe_q4k_a8_contract.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <string_view>

namespace strix::moe_q4k_a8 {

inline constexpr std::string_view int4_g128_fp32_reference_identity =
    "strix-moe-int4-g128-fp32-ref-v1:chunk16-ascending-no-fma:declared-swiglu-clamped:slot-ascending";

struct Int4G128Fp32RefShape {
    std::uint32_t hidden = 0;        // latent dimension (positive multiple of 128)
    std::uint32_t intermediate = 0;  // expert_ff dimension (positive multiple of 128)
    std::uint32_t experts = 0;       // number of routed experts
    std::uint32_t top_k = 0;         // active experts per row
    std::uint32_t rows = 1;          // number of token rows
};

struct Int4G128Fp32RefBindings {
    const void* input = nullptr;            // [rows, hidden] fp32 or bf16 (per input_kind)
    const std::uint8_t* gate = nullptr;     // [experts, intermediate, row_block_bytes(hidden)]
    const std::uint8_t* up = nullptr;       // [experts, intermediate, row_block_bytes(hidden)]
    const std::uint8_t* down = nullptr;     // [experts, hidden, row_block_bytes(intermediate)]
    const std::uint32_t* routes = nullptr;  // [rows, top_k]
    const float* route_weights = nullptr;   // [rows, top_k]; required when combined != nullptr
    float* act_scratch = nullptr;           // [rows, top_k, intermediate] fp32 SwiGLU activation scratch
    float* rawdots = nullptr;               // [rows, top_k, hidden] fp32 per-slot down outputs
    float* combined = nullptr;              // optional [rows, hidden] fp32 weighted slot sum
    std::uint32_t* status = nullptr;        // optional sticky status word (sets invalid_route on bad expert id)
};

// Enqueues gate/up + SwiGLU (Chunk<int4_g128>), down (Chunk<int4_g128>), and optional weighted combine.
// No allocation, synchronization, or host readback. Caller owns all buffers until stream quiescence.
void enqueue_int4_g128_fp32_reference(const Int4G128Fp32RefShape& shape,
                                      InputKind input_kind,
                                      float swiglu_limit,
                                      const Int4G128Fp32RefBindings& bindings,
                                      hipStream_t stream = nullptr);

}  // namespace strix::moe_q4k_a8
