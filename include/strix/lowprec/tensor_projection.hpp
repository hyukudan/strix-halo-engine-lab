#pragma once

#include "strix/lowprec/row_weight_plan.hpp"
#include "strix/lowprec/resolver.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <string_view>
#include <stdexcept>

namespace strix::lowprec {

// The images contain weights only. Activation conversion and the FP32
// accumulator are shared across the head, attention and draft projections.
enum class TensorWeight : std::uint8_t { bf16, int8_row, e4m3_row, w6_group32, w8_group32 };
enum class TensorEpilogue : std::uint8_t { raw, bf16, bf16_softcap };
enum class TensorSchedule : std::uint8_t {
    incumbent, w6_decode, w6_attention_output, attention, w6_tiled_attention, w6_draft_split_k4,
};
inline constexpr std::string_view kW6TiledAttentionIdentity = "q6p32-hip-tiled-attention@1";
inline constexpr std::string_view kW6DraftSplitK4Identity = "q6p32-hip-draft-split-k4@1";

[[nodiscard]] constexpr bool tensor_hip_tiled_w6(TensorSchedule schedule) noexcept {
    return schedule == TensorSchedule::w6_tiled_attention || schedule == TensorSchedule::w6_draft_split_k4;
}
inline constexpr unsigned kTensorW6SmallRows = 16U;
inline constexpr unsigned kTensorW6HipTile = 64U;
inline constexpr unsigned kTensorAttentionGroupMax = 8U;
inline constexpr unsigned kTensorAttentionMaxSplits = 8U;
inline constexpr std::string_view kTensorAttentionIdentity = "tensor-attention-projection@2";

[[nodiscard]] constexpr bool tensor_attention_schedule(TensorSchedule schedule) noexcept {
    return schedule == TensorSchedule::attention || schedule == TensorSchedule::w6_attention_output;
}

[[nodiscard]] constexpr unsigned tensor_projection_live_splits(TensorSchedule schedule, unsigned rows,
    unsigned inputs, unsigned incumbent, bool attention_candidate = false) noexcept {
    if (schedule == TensorSchedule::w6_tiled_attention) return 1U;
    const bool split = inputs != 0U && inputs % (4U * 32U) == 0U;
    if (schedule == TensorSchedule::w6_draft_split_k4) return split ? 4U : 1U;
    if (schedule != TensorSchedule::w6_attention_output) return incumbent;
    return split && (attention_candidate || (rows != 0U && rows <= kTensorW6SmallRows)) ? 4U : 1U;
}


[[nodiscard]]
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr bool tensor_weight_row_scaled(TensorWeight weight) noexcept {
    return weight == TensorWeight::int8_row || weight == TensorWeight::e4m3_row;
}

enum class TensorActivation : std::uint8_t { bf16, int8_row, e4m3_row };
inline constexpr std::string_view kTensorW8A8Identity = "tensor-row-w8a8@1";
inline constexpr unsigned kTensorW8A16MaxRows = 16U;

// A single full-K INT32 dot also has to fit with the full signed byte range
// of an already staged image, irrespective of how its codes were produced.
inline constexpr unsigned kTensorInt8DotMaxK =
    static_cast<unsigned>(std::numeric_limits<std::int32_t>::max()) / (128U * 128U);

[[nodiscard]] constexpr TensorActivation tensor_w8a8_activation(
    TensorWeight weight, DeviceCaps device, unsigned k) noexcept {
    const bool cuda = device.family == InstructionFamily::nv_blackwell;
    const bool hip = device.device == Device::rdna3 || device.device == Device::rdna35;
    if (k == 0U) return TensorActivation::bf16;
    if (weight == TensorWeight::int8_row && k <= kTensorInt8DotMaxK &&
        ((cuda && device.supports(MatrixClass::int8)) ||
         (hip && k % 32U == 0U && device.supports(MatrixClass::iu8))))
        return TensorActivation::int8_row;
    if (weight == TensorWeight::e4m3_row && cuda && device.supports(MatrixClass::fp8_e4m3))
        return TensorActivation::e4m3_row;
    return TensorActivation::bf16;
}

// Row-scaled attention on CUDA uses A16 in decode and native A8 for the
// wide pass. The independent experimental narrow FP8 route still opts in.
[[nodiscard]] constexpr bool tensor_cuda_fp8_attention(TensorWeight weight, TensorSchedule schedule,
    DeviceCaps device, unsigned k) noexcept {
    return schedule == TensorSchedule::attention && k % 32U == 0U &&
        tensor_w8a8_activation(weight, device, k) == TensorActivation::e4m3_row;
}

[[nodiscard]] constexpr TensorActivation tensor_projection_activation(
    TensorActivation wide, unsigned rows, bool native_fp8_attention = false) noexcept {
    return rows > kTensorW8A16MaxRows || (rows != 0U && native_fp8_attention) ? wide : TensorActivation::bf16;
}

struct TensorProjectionCapability {
    std::string_view identity;
    TensorWeight weight;
    InstructionFamily family;
    unsigned k_alignment;
    bool split_k;
    bool pdl;
};

inline constexpr std::array kTensorProjectionCapabilities{
    TensorProjectionCapability{"int8-row-bf16-mma@1", TensorWeight::int8_row, InstructionFamily::nv_blackwell, 0, true, true},
    TensorProjectionCapability{"e4m3-row-bf16-mma@1", TensorWeight::e4m3_row, InstructionFamily::nv_blackwell, 0, true, true},
    TensorProjectionCapability{"int8-row-bf16-wmma@1", TensorWeight::int8_row, InstructionFamily::rdna_wmma, 32, true, false},
    TensorProjectionCapability{"e4m3-row-bf16-wmma@1", TensorWeight::e4m3_row, InstructionFamily::rdna_wmma, 32, true, false},
    TensorProjectionCapability{"q6p32-bf16-mma@1", TensorWeight::w6_group32, InstructionFamily::nv_blackwell, 32, true, true},
    TensorProjectionCapability{"q6p32-bf16-wmma@1", TensorWeight::w6_group32, InstructionFamily::rdna_wmma, 32, true, false},
    TensorProjectionCapability{"q8-0-bf16-wmma@1", TensorWeight::w8_group32, InstructionFamily::rdna_wmma, 32, true, false},
};

[[nodiscard]] constexpr const TensorProjectionCapability* tensor_projection_capability(
    TensorWeight weight, DeviceCaps device, unsigned k) noexcept {
    for (const auto& entry : kTensorProjectionCapabilities)
        if (entry.weight == weight && entry.family == device.family && device.supports(MatrixClass::bf16) &&
            k != 0U && (entry.k_alignment == 0U || k % entry.k_alignment == 0U))
            return &entry;
    return nullptr;
}

[[nodiscard]] constexpr TensorWeight tensor_weight(std::string_view name) {
    if (name == "int8-row") return TensorWeight::int8_row;
    if (name == "e4m3-row") return TensorWeight::e4m3_row;
    if (name == "w6-group32") return TensorWeight::w6_group32;
    if (name == "w8-group32") return TensorWeight::w8_group32;
    if (name == "bf16") return TensorWeight::bf16;
    throw std::invalid_argument("unknown tensor-projection format");
}

// The split geometry is a versioned part of the arithmetic. Keep K
// partitions independent of live M so a row can move between verify widths.
inline constexpr unsigned kTensorProjectionMaxRows = 64U;

// W8A8 needs only one byte and a row scale for the activation, without
// the large output-sized split-K plane. Keep a wide physical pass intact.
inline constexpr unsigned kTensorW8A8MaxRows = 512U;

[[nodiscard]] constexpr unsigned tensor_projection_chunk_rows(TensorActivation activation) noexcept {
    return activation == TensorActivation::bf16 ? kTensorProjectionMaxRows : kTensorW8A8MaxRows;
}
[[nodiscard]] constexpr unsigned tensor_projection_splits(
    unsigned n, unsigned k, unsigned units, unsigned output_tile) noexcept {
    if (output_tile == 0U || n == 0U || k < 1024U || units == 0U) return 1U;
    const auto groups = 1U + (n - 1U) / output_tile;
    if (groups >= units) return 1U;
    const auto target = 2U * std::uint64_t{units};
    for (unsigned splits : {2U, 4U, 8U})
        if (k % (splits * 32U) == 0U &&
            (std::uint64_t{groups} * splits >= target || splits == 8U)) return splits;
    return k % 128U == 0U ? 4U : k % 64U == 0U ? 2U : 1U;
}

} // namespace strix::lowprec
