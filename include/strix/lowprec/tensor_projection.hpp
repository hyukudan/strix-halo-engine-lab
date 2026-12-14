#pragma once

#include "strix/weight/decoder_format.hpp"
#include "strix/exec/cuda_width_band.hpp"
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
using TensorWeight = ::strix::weight::DecoderFormat;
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
enum class TensorActivationPolicy : std::uint8_t { by_rows, fixed_bf16, fixed_int8 };
inline constexpr std::string_view kTensorW8A8Identity = "tensor-row-w8a8@1";
inline constexpr std::string_view kTensorCudaW8AttentionIdentity = "tensor-attention-e4m3-row@5";
using exec::CudaRowWeightRole;
using exec::CudaRowWeightRoute;
using exec::kTensorCudaHeadW8A8MaxRows;
using exec::kTensorW8A16MaxRows;

// Wide native FP8 can share a launch only while each member keeps its own
// split plan. A bound row-band body has a different accumulation schedule.
[[nodiscard]] constexpr bool tensor_fp8_split_group_admits(unsigned rows, bool band_bound,
                                                            unsigned splits) noexcept {
    return rows != 0U && !(band_bound && rows > kTensorW8A16MaxRows) &&
           splits != 0U && splits <= kTensorAttentionMaxSplits;
}
using exec::tensor_cuda_row_weight_route;

// A single full-K INT32 dot also has to fit with the full signed byte range
// of an already staged image, irrespective of how its codes were produced.
inline constexpr unsigned kTensorInt8DotMaxK =
    static_cast<unsigned>(std::numeric_limits<std::int32_t>::max()) / (128U * 128U);

[[nodiscard]] constexpr TensorActivation tensor_w8a8_activation(
    TensorWeight weight, DeviceCaps device, unsigned k) noexcept {
    const bool cuda = device.family == InstructionFamily::nv_blackwell;
    const bool hip = device.device == Device::rdna3 || is_rdna35(device.device);
    if (k == 0U) return TensorActivation::bf16;
    if (weight == TensorWeight::int8_row && k <= kTensorInt8DotMaxK &&
        ((cuda && device.supports(MatrixClass::int8)) ||
         (hip && k % 32U == 0U && device.supports(MatrixClass::iu8))))
        return TensorActivation::int8_row;
    if (weight == TensorWeight::e4m3_row && cuda && device.supports(MatrixClass::fp8_e4m3))
        return TensorActivation::e4m3_row;
    return TensorActivation::bf16;
}

// The row-scaled CUDA image can bind native A8. The resident attention
// band normally reaches only A16; the explicit narrow FP8 schedule opts in.
[[nodiscard]] constexpr bool tensor_cuda_fp8_attention(TensorWeight weight, TensorSchedule schedule,
    DeviceCaps device, unsigned k) noexcept {
    return schedule == TensorSchedule::attention && k % 32U == 0U &&
        tensor_w8a8_activation(weight, device, k) == TensorActivation::e4m3_row;
}

[[nodiscard]] constexpr TensorActivation tensor_projection_activation(
    TensorActivation wide, unsigned rows, bool native_fp8_attention = false,
    TensorActivationPolicy policy = TensorActivationPolicy::by_rows) noexcept {
    if (policy == TensorActivationPolicy::fixed_bf16) return TensorActivation::bf16;
    if (policy == TensorActivationPolicy::fixed_int8) return TensorActivation::int8_row;
    return tensor_cuda_row_weight_route(CudaRowWeightRole::dense, rows) == CudaRowWeightRoute::w8a8 ||
        (rows != 0U && native_fp8_attention) ? wide : TensorActivation::bf16;
}

// Grouped prefill runs its members' rows as one call, so a by_rows class is selected from the group's height, not
// each member's own. The class is group-safe only when every height up to max_rows selects the same class.
[[nodiscard]] constexpr bool tensor_projection_activation_rows_invariant(
    TensorActivation wide, unsigned max_rows, bool native_fp8_attention = false,
    TensorActivationPolicy policy = TensorActivationPolicy::by_rows) noexcept {
    const auto first = tensor_projection_activation(wide, 1U, native_fp8_attention, policy);
    for (unsigned rows = 2U; rows <= max_rows; ++rows)
        if (tensor_projection_activation(wide, rows, native_fp8_attention, policy) != first) return false;
    return true;
}

struct TensorProjectionCapability {
    std::string_view identity;
    TensorWeight weight = TensorWeight::bf16;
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

// Row-band W8A8 tensor-core body (TURBO value of the W8A8 lever): rows above kTensorW8A16MaxRows of a row-scaled
// e4m3 or INT8 image run one BM x 64 output tile per CTA. BM follows the live row band (32 / 64 / 128) and halves
// while the grid would leave compute units idle, so a weight panel serves as many rows as the device can still fill.
inline constexpr std::string_view kTensorW8A8BandValue = "band";
inline constexpr std::string_view kTensorW8A8BandIdentity = "tensor-row-w8a8-band-mma@1";
inline constexpr unsigned kTensorW8A8BandCols = 64U;

[[nodiscard]] constexpr std::size_t tensor_w8a8_band_pick_chunks(std::size_t outputs) noexcept {
    return outputs == 0U ? 0U : 1U + (outputs - 1U) / kTensorW8A8BandCols;
}
inline constexpr unsigned kTensorW8A8BandMinRows = 32U;
inline constexpr unsigned kTensorW8A8BandMaxRows = 128U;

// Which images may run the row band above kTensorW8A16MaxRows rows. A by-rows image with 8-bit wide activations binds
// it only under the TURBO band lever: its wide rows leave the W8A16 body, so the bits change. A fixed INT8 image
// (the fixed W8A8 head) binds it in every tier: its wide rows already run the 32 x 32 staged W8A8 tile, whose INT32
// chain and scale epilogue the band repeats (tests/cuda_core/row_weight_mma_cuda.cu: bitwise at 17..512 rows), so the
// band only stages one weight panel for up to 128 rows instead of streaming the whole image once per 32 rows.
enum class TensorW8A8BandBind : std::uint8_t { none, turbo_lever, always };
[[nodiscard]] constexpr TensorW8A8BandBind tensor_w8a8_band_bind(TensorActivationPolicy policy,
                                                                 TensorActivation wide) noexcept {
    if (wide == TensorActivation::bf16) return TensorW8A8BandBind::none;
    if (policy == TensorActivationPolicy::by_rows) return TensorW8A8BandBind::turbo_lever;
    return policy == TensorActivationPolicy::fixed_int8 && wide == TensorActivation::int8_row
        ? TensorW8A8BandBind::always : TensorW8A8BandBind::none;
}

[[nodiscard]] constexpr unsigned tensor_w8a8_band_rows(std::size_t rows, std::size_t outputs, unsigned units) noexcept {
    unsigned band = rows <= kTensorW8A8BandMinRows ? kTensorW8A8BandMinRows :
        rows <= 2U * kTensorW8A8BandMinRows ? 2U * kTensorW8A8BandMinRows : kTensorW8A8BandMaxRows;
    const auto columns = (outputs + kTensorW8A8BandCols - 1U) / kTensorW8A8BandCols;
    while (band > kTensorW8A8BandMinRows && units != 0U && columns * ((rows + band - 1U) / band) < units) band /= 2U;
    return band;
}

[[nodiscard]] constexpr unsigned tensor_projection_chunk_rows(TensorActivation activation) noexcept {
    return activation == TensorActivation::bf16 ? kTensorProjectionMaxRows : kTensorW8A8MaxRows;
}

// Rows of the 8-bit activation codes a resident workspace plans (WorkspaceShape::chunk_rows reads them back as the
// wide chunk). When every image on the workspace binds the row band, a wide call runs one quantiser and one band
// launch per projection at any height up to the shared chunk (the widest captured verify width), so the codes cover
// kTensorW8A8MaxRows rows; otherwise the binder's planned rows stay (a 512-row call then takes 512 / 64 chunks).
[[nodiscard]] constexpr unsigned tensor_w8a8_workspace_rows(bool band, unsigned planned) noexcept {
    return band ? kTensorW8A8MaxRows : std::min(planned, kTensorW8A8MaxRows);
}

// Rows one prepared BF16 image takes in a single launch of a tiled W6 HIP projection whose K split is 1 at every height.
// Its launch covers any height with ceil(rows / tile rows) row blocks, and every f16_tile_gemm schedule form stores the
// same bits per row (TileSchedule), so a taller chunk changes no row. An 80-row served round (8 lanes) then runs one
// launch with two concurrent row blocks instead of a 64-row launch followed by a 16-row launch, each latency-bound.
inline constexpr unsigned kTensorW6TiledMaxRows = 2U * kTensorW6HipTile;

[[nodiscard]] constexpr bool tensor_projection_split_free(TensorSchedule schedule, unsigned inputs,
    unsigned incumbent, bool attention_candidate) noexcept {
    // tensor_projection_live_splits branches on rows <= kTensorW6SmallRows only: these heights cover every case.
    for (const unsigned rows : {1U, kTensorW6SmallRows, kTensorW6SmallRows + 1U, kTensorW6TiledMaxRows})
        if (tensor_projection_live_splits(schedule, rows, inputs, incumbent, attention_candidate) != 1U) return false;
    return true;
}

[[nodiscard]] constexpr unsigned tensor_projection_image_chunk_rows(TensorActivation activation, bool tiled_w6,
    TensorSchedule schedule, unsigned inputs, unsigned incumbent, bool attention_candidate) noexcept {
    const auto limit = tensor_projection_chunk_rows(activation);
    if (activation != TensorActivation::bf16 || !tiled_w6 ||
        !tensor_projection_split_free(schedule, inputs, incumbent, attention_candidate)) return limit;
    return kTensorW6TiledMaxRows;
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
