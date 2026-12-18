#pragma once

#include "core/bf16_lm_head.hpp"
#include "core/resident_row_plan.hpp"

#if defined(__HIPCC__)
#include "device/hip_current_device_arch.hpp"

#include "core/dense_linear.hpp"
#include "core/f16_tile_gemm_small.hpp"
#include "strix/hip/legacy_launch.hpp"
#else
#include "cuda/core/dense/dense_mma.hpp"
#include "strix/cuda_core/dense.hpp"
#include "strix/cuda_core/dense_big.hpp"
#endif

namespace strix::core {

#if defined(__HIPCC__)
namespace detail {
template <unsigned Bucket, weight_decode::Format Format = weight_decode::Format::q8_0>
void launch_q8_tight_rows(dense_linear::View weights, const float* input, float* output,
                         unsigned rows, row_transforms::Stream stream) {
    constexpr unsigned tile = Bucket <= 8U ? 2U : 4U;
    constexpr unsigned block_outputs = 4U * tile;
    dense_linear::kernel<Bucket, tile, Format, dense_linear::Epilogue::store_tight_rows>
        <<<(weights.outputs + block_outputs - 1U) / block_outputs, 128, 0, stream>>>(
            weights, weights, input, output, rows);
}
// The device gate binds the low-bit route plan (strix/device/lowbit_rows.hpp). When no plan is bound, the FP16 form
// uses the large tile at every row count.
inline LowBitRowPlan current_lowbit_row_plan(bool allow_profile) {
    int dev = 0;
    return hipGetDevice(&dev) == hipSuccess ? bound_lowbit_row_plan(dev, allow_profile) : LowBitRowPlan{};
}
inline bool sp4_m32_requested() {
    static const bool enabled = envcfg::flag("STRIX_HIP_SP4_BATCH_M32", false, EnvFlagMatch::exact);
    return enabled;
}

inline bool sp4_wide_block(unsigned live_rows, unsigned panels) {
    if (live_rows <= 16U) return false;
    if (lowbit_wide_block(live_rows, panels, current_lowbit_row_plan(false))) return true;
    if (!sp4_m32_requested() || live_rows > rows::kWideVerifyRows) return false;
    namespace arch = ::strix::hip::arch;
    const auto& device = arch::detail::current_device_caps();
    return sp4_m32_rows(live_rows, panels, device.processors.compute_units);
}

// Lever "sp4.head-wide" (bitwise; STRIX_HIP_SP4_HEAD_WIDE=0 restores the 16-row head launches): the SP4 head runs a
// whole wide pass in one launch with the row tiles of sp4_head_row_tiles, so its panels stream once per 64 rows.
inline bool sp4_head_wide_requested() {
    static const bool enabled = envcfg::flag("STRIX_HIP_SP4_HEAD_WIDE", true, EnvFlagMatch::exact);
    return enabled;
}
inline unsigned sp4_head_tiles(unsigned live_rows, unsigned panels) {
    if (!sp4_head_wide_requested()) return sp4_wide_block(live_rows, panels) ? 2U : 1U;
    namespace arch = ::strix::hip::arch;
    const auto& device = arch::detail::current_device_caps();
    return sp4_head_row_tiles(live_rows, panels, device.processors.compute_units);
}
// One SP4 small-M launch of a single resident matrix at `row_tiles` 16-row tiles per CTA (bits independent of it).
inline row_transforms::Status launch_resident_sp4_rows(const weight::ResidentMatrixView& matrix, unsigned live_outputs,
                                                       const float* input, unsigned rows, float* output,
                                                       row_transforms::Stream stream, unsigned row_tiles) {
    f16_tile_gemm::Q8WeightProjectionGroup<1> group{};
    group.append({matrix.bytes.data(), live_outputs, output});
    return f16_tile_gemm::small_m::gemm_sp4_tiles(
        input, rows, static_cast<unsigned>(matrix.columns), group,
        f16_tile_gemm::small_m::OuterScales<1>{{std::ldexp(1.0F, matrix.outer_exponent)}}, stream, row_tiles);
}
// Lever "lowbit.rows-select": this launch runs the FP32 sweep (core/resident_row_plan.hpp kLowBitSweepCells).
inline bool lowbit_rows_sweep(LowBitArithmetic arithmetic, weight::FormatId storage, unsigned outputs, unsigned width,
                              unsigned rows) {
    if (arithmetic != LowBitArithmetic::f16_rows_select) return false;
    const unsigned bits = storage == weight::kQ4G64WeightStorage ? 4U : storage == weight::kQ6G64WeightStorage ? 6U : 0U;
    return lowbit_sweep_cell(strix::hip::arch::current_device_arch_name(), bits, outputs, width, rows);
}
// Low-bit projections sharing one input: one launch of the planned route. Under f16_group_scale both routes compute
// the same bits; under f16_folded_scale the tile route folds the scale and the small-M route keeps the group scale
// (core/resident_row_plan.hpp LowBitArithmetic).
template <class Storage, unsigned Capacity>
row_transforms::Status launch_lowbit_group(const float* input, unsigned rows, unsigned width,
                                           const f16_tile_gemm::Q8WeightProjectionGroup<Capacity>& group,
                                           row_transforms::Stream stream, LowBitArithmetic arithmetic) {
    // The folded candidate uses different arithmetic on the large and small tiles of an explicit plan.
    const auto plan = current_lowbit_row_plan(arithmetic != LowBitArithmetic::f16_folded_scale);
    if (plan_lowbit_rows(rows, plan) == LowBitRoute::small_tile)
        return f16_tile_gemm::small_m::gemm_lowbit<Storage>(
            input, rows, width, group, stream, lowbit_wide_block(rows, group.first_panel[group.count], plan));
    if (arithmetic == LowBitArithmetic::f16_folded_scale)
        return f16_tile_gemm::gemm_lowbit_projections<Storage, Capacity, lowbit_f16::ScalePolicy::folded>(input, rows, width,
                                                                                                         group, stream);
    return f16_tile_gemm::gemm_lowbit_projections<Storage>(input, rows, width, group, stream);
}
template <weight_decode::Format Format>
row_transforms::Status launch_lowbit_rows(dense_linear::View weights, const float* input, float* output,
                                         unsigned rows, row_transforms::Stream stream) {
    if (rows == 1U) launch_q8_tight_rows<1, Format>(weights, input, output, rows, stream);
    else if (rows <= 2U) launch_q8_tight_rows<2, Format>(weights, input, output, rows, stream);
    else if (rows <= 4U) launch_q8_tight_rows<4, Format>(weights, input, output, rows, stream);
    else if (rows <= 8U) launch_q8_tight_rows<8, Format>(weights, input, output, rows, stream);
    else launch_q8_tight_rows<16, Format>(weights, input, output, rows, stream);
    return hipGetLastError();
}
// One small-M SP4 launch over admitted members, each scaled by its tensor's 2^base. Every output column runs the K
// chain of the standalone SP4 entry (enqueue_resident_lowbit_rows), so each row has its bits; Inputs selects the
// activation rows of each member (one shared input, or one per member). The split plan covers the whole group.
template <unsigned Capacity, class Member, class Inputs>
row_transforms::Status launch_resident_sp4_group(const float* input, unsigned width, unsigned rows, std::size_t count,
                                                 const Member& member, Inputs inputs, row_transforms::Stream stream,
                                                 Sp4SplitKWorkspace sp4_split_k) {
    f16_tile_gemm::Q8WeightProjectionGroup<Capacity> group{};
    f16_tile_gemm::small_m::OuterScales<Capacity> outer{};
    for (std::size_t m = 0; m < count; ++m) {
        const ResidentRowProjection projection = member(m);
        const auto& matrix = std::get<weight::ResidentMatrixView>(projection.weights);
        outer.value[group.count] = std::ldexp(1.0F, matrix.outer_exponent);
        group.append({matrix.bytes.data(), projection.outputs, projection.output});
    }
    const auto panels = group.first_panel[group.count];
    // Cohort targets use the same increasing-K chain in one-row,
    // batched, padded and verifier passes.
    const auto plan = plan_sp4_split_k(rows, panels, width, sp4_split_k.compute_units);
    namespace small = f16_tile_gemm::small_m;
    switch (plan.slices) {
        case 4U: return small::gemm_sp4_split<4U>(input, rows, width, group, outer, sp4_split_k.partials, stream, inputs);
        case 2U: return small::gemm_sp4_split<2U>(input, rows, width, group, outer, sp4_split_k.partials, stream, inputs);
        default: return small::gemm_sp4(input, rows, width, group, outer, stream, sp4_wide_block(rows, panels), inputs);
    }
}
}  // namespace detail
#endif

// The explicit FP16 policies bind the shared WMMA schedules. The rows-select candidate may use
// the FP32 sweep in its measured cells, and the folded candidate changes only the large tile.
inline row_transforms::Status enqueue_resident_lowbit_rows(
    const weight::ResidentMatrixView& matrix, unsigned live_outputs, const float* input,
    unsigned rows, float* output, row_transforms::Stream stream,
    LowBitArithmetic arithmetic = LowBitArithmetic::fp32_sweep) {
    if (!valid_resident_lowbit_rows(matrix, live_outputs, input, rows, output, arithmetic)) return row_transforms::invalid;
#if defined(__HIPCC__)
    const auto width = static_cast<unsigned>(matrix.columns);
    if (arithmetic == LowBitArithmetic::fp32_sweep ||
        detail::lowbit_rows_sweep(arithmetic, matrix.storage, live_outputs, width, rows)) {
        const dense_linear::View weights{matrix.bytes.data(), width, live_outputs, static_cast<std::size_t>(matrix.row_bytes)};
        return matrix.storage == weight::kQ4G64WeightStorage
                   ? detail::launch_lowbit_rows<weight_decode::Format::q4_g64>(weights, input, output, rows, stream)
                   : detail::launch_lowbit_rows<weight_decode::Format::q6_g64>(weights, input, output, rows, stream);
    }
    f16_tile_gemm::Q8WeightProjectionGroup<1> group{};
    group.append({matrix.bytes.data(), live_outputs, output});
    if (matrix.storage == weight::kSP4TWeightStorage)
        return detail::launch_resident_sp4_rows(matrix, live_outputs, input, rows, output, stream,
                                                detail::sp4_wide_block(rows, group.first_panel[group.count]) ? 2U : 1U);
    arithmetic = admitted_lowbit_arithmetic(arithmetic, matrix);
    return matrix.storage == weight::kQ4G64WeightStorage
               ? detail::launch_lowbit_group<weight::Q4G64Storage>(input, rows, width, group, stream, arithmetic)
               : detail::launch_lowbit_group<weight::Q6G64Storage>(input, rows, width, group, stream, arithmetic);
#else
    if (matrix.storage != weight::kSP4TWeightStorage) return row_transforms::invalid;
    return for_each_dense_chunk<kSp4Mma1MaxRows>(rows, cudaSuccess, [&](unsigned first, unsigned count) {
        Sp4Mma1Rows group{input + std::size_t{first} * matrix.columns, static_cast<unsigned>(matrix.columns), count};
        if (!bind_sp4_mma1_projection(group, matrix, live_outputs, output + std::size_t{first} * live_outputs))
            return cudaErrorInvalidValue;
        return cuda_core::dense_sp4t_mma1_rows(group, stream);
    });
#endif
}

// Bind compact resident weights to the native dense family. Only live output
// rows are projected. The caller owns the activation/output BF16 boundaries.
// CUDA callers can supply a reserved scratch context for aligned tall shapes.
inline row_transforms::Status enqueue_resident_q8_rows(
    const weight::ResidentMatrixView& matrix, unsigned live_outputs, const float* input,
    unsigned rows, float* output, row_transforms::Stream stream
#if !defined(__HIPCC__)
    , cuda_core::BigCtx* context = nullptr
#endif
    , LowBitArithmetic arithmetic = LowBitArithmetic::fp32_sweep
#if defined(__HIPCC__)
    , bool q8_decode_rows = false
#endif
) {
    if (matrix.storage == weight::kQ4G64WeightStorage || matrix.storage == weight::kQ6G64WeightStorage ||
        matrix.storage == weight::kSP4TWeightStorage)
        return enqueue_resident_lowbit_rows(matrix, live_outputs, input, rows, output, stream, arithmetic);
    if (!valid_resident_q8_rows(matrix, live_outputs, input, rows, output)) return row_transforms::invalid;

    const auto width = static_cast<unsigned>(matrix.columns);
#if defined(__HIPCC__)
    if (!q8_decode_rows && use_resident_q8_tile(rows)) {
        f16_tile_gemm::Q8WeightProjectionGroup<1> group{};
        group.append({matrix.bytes.data(), live_outputs, output});
        return f16_tile_gemm::gemm_q8_weight_projections(input, rows, width, group, stream);
    }
    const dense_linear::View weights{matrix.bytes.data(), width, live_outputs, static_cast<std::size_t>(matrix.row_bytes)};
    return for_each_dense_chunk<gemv_rows::max_rows>(rows, hipSuccess, [&](unsigned first, unsigned count) {
        const auto* x = input + std::size_t{first} * width;
        auto* y = output + std::size_t{first} * live_outputs;
        if (count == 1U) detail::launch_q8_tight_rows<1>(weights, x, y, count, stream);
        else if (count <= 2U) detail::launch_q8_tight_rows<2>(weights, x, y, count, stream);
        else if (count <= 4U) detail::launch_q8_tight_rows<4>(weights, x, y, count, stream);
        else if (count <= 8U) detail::launch_q8_tight_rows<8>(weights, x, y, count, stream);
        else detail::launch_q8_tight_rows<16>(weights, x, y, count, stream);
        return hipGetLastError();
    });
#else
    const cuda_core::DenseWeight weights{matrix.bytes.data(), cuda_core::WeightFormat::q8_0, live_outputs, width};
    if (context && rows > cuda_core::kMaxRows && cuda_core::dense_big_supported(weights)) {
        cuda_core::BigAct activation{};
        const auto status = cuda_core::dense_big_split(input, rows, width, weights.format, 3, &activation, stream, context);
        if (status != cudaSuccess) return status;
        return cuda_core::dense_big_gemm(weights, activation, output, nullptr, cuda_core::BigEpi::none, stream, context);
    }
    return for_each_dense_chunk<cuda_core::kMaxRows>(rows, cudaSuccess, [&](unsigned first, unsigned count) {
        return cuda_core::dense_rows(weights, input + std::size_t{first} * width,
            output + std::size_t{first} * live_outputs, count, nullptr, stream, cuda_core::DenseArith::mma3);
    });
#endif
}

// The grouped contract of a compact list, checked before anything is enqueued: one matrix row per output and the
// storage's own validator per descriptor, and the whole list's byte ranges. enqueue_resident_q8_weight_projections runs exactly this check; a mixed list
// (dispatch_resident_rows) runs it for every compact run before its first launch.
template <unsigned Capacity>
inline bool resident_q8_weight_projections_admitted(const float* input, unsigned width, unsigned rows,
                                             std::span<const ResidentRowProjection> projections,
                                             [[maybe_unused]] LowBitArithmetic arithmetic = LowBitArithmetic::fp32_sweep
#if defined(__HIPCC__)
                                             , Sp4SplitKWorkspace sp4_split_k = {}
#endif
) {
    if (projections.empty() || projections.size() > Capacity) return false;
    arithmetic = grouped_lowbit_arithmetic(arithmetic);
#if defined(__HIPCC__)
    unsigned sp4_panels = 0U;
#endif
    for (const auto& projection : projections) {
        const auto* matrix = std::get_if<weight::ResidentMatrixView>(&projection.weights);
        if (!matrix || matrix->columns != width || matrix->rows != projection.outputs) return false;
        const bool lowbit = matrix->storage == weight::kQ4G64WeightStorage || matrix->storage == weight::kQ6G64WeightStorage ||
                            matrix->storage == weight::kSP4TWeightStorage;
#if defined(__HIPCC__)
        // SP4 is admitted under the group-scale form only, as on the standalone entry.
        if (lowbit ? !lowbit_f16_form(arithmetic) ||
                         !valid_resident_lowbit_rows(*matrix, projection.outputs, input, rows, projection.output, arithmetic)
                   : !valid_resident_q8_rows(*matrix, projection.outputs, input, rows, projection.output))
            return false;
        if (sp4_split_k.compute_units && matrix->storage == weight::kSP4TWeightStorage)
            sp4_panels += sp4_projection_panels(projection.outputs);
#else
        if (matrix->storage == weight::kSP4TWeightStorage) {
            if (!valid_resident_lowbit_rows(*matrix, projection.outputs, input, rows, projection.output, arithmetic))
                return false;
        } else if (lowbit || !valid_resident_q8_rows(*matrix, projection.outputs, input, rows, projection.output)) {
            return false;
        }
#endif
    }
#if defined(__HIPCC__)
    const auto plan = plan_sp4_split_k(rows, sp4_panels, width, sp4_split_k.compute_units);
    if (sp4_split_k.partials.size() < sp4_split_k_partial_floats(rows, sp4_panels, plan.slices)) return false;
#endif
    return resident_list_ranges_disjoint(input, width, rows, projections);
}

// Resident linear projections have a common input and no stored output padding.
// The standalone matrix entry also supports projecting a live prefix (e.g. the LM head).
template <unsigned Capacity>
inline row_transforms::Status enqueue_resident_q8_weight_projections(
    const float* input, unsigned width, unsigned rows, std::span<const ResidentRowProjection> projections,
    row_transforms::Stream stream
#if !defined(__HIPCC__)
    , cuda_core::BigCtx* context = nullptr
#endif
    , LowBitArithmetic arithmetic = LowBitArithmetic::fp32_sweep
#if defined(__HIPCC__)
    , bool q8_decode_rows = false, Sp4SplitKWorkspace sp4_split_k = {}
#endif
) {
    // Every descriptor is checked before submission. A live prefix uses the standalone entry.
    if (!resident_q8_weight_projections_admitted<Capacity>(input, width, rows, projections, arithmetic
#if defined(__HIPCC__)
                                                   , sp4_split_k
#endif
        ))
        return row_transforms::invalid;
#if defined(__HIPCC__)
    constexpr auto success = hipSuccess;
    // SP4 members share one launch. Other storages retain their consecutive runs and dispatch rules.
    bool sp4_launched = false;
    for (std::size_t i = 0; i < projections.size();) {
        const auto first = i;
        const auto storage = std::get<weight::ResidentMatrixView>(projections[i].weights).storage;
        std::size_t end = i + 1U;
        while (end < projections.size() && std::get<weight::ResidentMatrixView>(projections[end].weights).storage == storage)
            ++end;
        const auto run = projections.subspan(i, end - i);
        i = end;
        if (storage == weight::kSP4TWeightStorage) {
            if (sp4_launched) continue;
            sp4_launched = true;
            std::array<ResidentRowProjection, Capacity> sp4{};
            const auto group_members = end == projections.size() ? run : gather_resident_sp4(projections.subspan(first), sp4);
            const auto status = detail::launch_resident_sp4_group<Capacity>(
                input, width, rows, group_members.size(), [&](std::size_t m) { return group_members[m]; },
                f16_tile_gemm::small_m::SharedInput{}, stream, sp4_split_k);
            if (status != success) return status;
            continue;
        }
        const bool q4 = storage == weight::kQ4G64WeightStorage;
        const bool tile = q4 || storage == weight::kQ6G64WeightStorage ||
                          (!q8_decode_rows && use_resident_q8_tile(rows));
        if (tile) {
            f16_tile_gemm::Q8WeightProjectionGroup<Capacity> group{};
            auto run_arithmetic = grouped_lowbit_arithmetic(arithmetic);
            for (const auto& projection : run) {
                const auto& matrix = std::get<weight::ResidentMatrixView>(projection.weights);
                group.append({matrix.bytes.data(), projection.outputs, projection.output});
                run_arithmetic = admitted_lowbit_arithmetic(run_arithmetic, matrix);
            }
            row_transforms::Status status;
            if (q4) status = detail::launch_lowbit_group<weight::Q4G64Storage>(input, rows, width, group, stream,
                                                                             run_arithmetic);
            else if (storage == weight::kQ6G64WeightStorage)
                status = detail::launch_lowbit_group<weight::Q6G64Storage>(input, rows, width, group, stream,
                                                                          run_arithmetic);
            else status = f16_tile_gemm::gemm_q8_weight_projections(input, rows, width, group, stream);
            if (status != success) return status;
        } else {
            for (const auto& projection : run) {
                const auto status = enqueue_resident_q8_rows(std::get<weight::ResidentMatrixView>(projection.weights),
                    projection.outputs, input, rows, projection.output, stream,
                    LowBitArithmetic::fp32_sweep, q8_decode_rows);
                if (status != success) return status;
            }
        }
    }
    return success;
#else
    for (std::size_t first = 0U; first < projections.size();) {
        const auto& projection = projections[first];
        const auto& matrix = std::get<weight::ResidentMatrixView>(projection.weights);
        if (matrix.storage != weight::kSP4TWeightStorage) {
            const auto status = enqueue_resident_q8_rows(matrix, projection.outputs, input, rows, projection.output,
                                                         stream, context);
            if (status != cudaSuccess) return status;
            ++first;
            continue;
        }
        auto end = first + 1U;
        while (end < projections.size() && end - first < kSp4Mma1MaxProjections &&
               std::get<weight::ResidentMatrixView>(projections[end].weights).storage == weight::kSP4TWeightStorage)
            ++end;
        const auto status = for_each_dense_chunk<kSp4Mma1MaxRows>(rows, cudaSuccess, [&](unsigned start, unsigned count) {
            Sp4Mma1Rows group{input + std::size_t{start} * width, width, count};
            for (const auto& member : projections.subspan(first, end - first)) {
                const auto& weight = std::get<weight::ResidentMatrixView>(member.weights);
                if (!bind_sp4_mma1_projection(group, weight, member.outputs,
                                              member.output + std::size_t{start} * member.outputs))
                    return cudaErrorInvalidValue;
            }
            return cuda_core::dense_sp4t_mma1_rows(group, stream);
        });
        if (status != cudaSuccess) return status;
        first = end;
    }
    return cudaSuccess;
#endif
}

#if defined(__HIPCC__)
// SP4 projections whose members read different activation rows (for example query, key and value inputs of one
// attention layer) in one small-M launch. Each member keeps the standalone K chain, so every output has the bits of
// enqueue_resident_q8_weight_projections on its own input. Admission: every member SP4, and the grouped contract of the
// whole list against every member's input, all before the launch.
template <unsigned Capacity>
inline row_transforms::Status enqueue_resident_sp4_member_inputs(
    unsigned width, unsigned rows, std::span<const InputRowProjection<ResidentRowProjection>> members,
    row_transforms::Stream stream, LowBitArithmetic arithmetic = LowBitArithmetic::fp32_sweep,
    Sp4SplitKWorkspace sp4_split_k = {}) {
    if (members.empty() || members.size() > Capacity) return row_transforms::invalid;
    std::array<ResidentRowProjection, Capacity> list{};
    f16_tile_gemm::small_m::MemberInputs<Capacity> inputs{};
    for (std::size_t m = 0; m < members.size(); ++m) {
        if (!is_resident_sp4(members[m].projection)) return row_transforms::invalid;
        list[m] = members[m].projection;
        inputs.a[m] = members[m].input;
    }
    const auto projections = std::span<const ResidentRowProjection>(list).first(members.size());
    for (const auto& member : members)
        if (!resident_q8_weight_projections_admitted<Capacity>(member.input, width, rows, projections, arithmetic, sp4_split_k))
            return row_transforms::invalid;
    return detail::launch_resident_sp4_group<Capacity>(
        members.front().input, width, rows, projections.size(), [&](std::size_t m) { return projections[m]; }, inputs,
        stream, sp4_split_k);
}

// One decode row of ONE resident SP4 projection, the separate Bf16Round of its output and a per-channel store tail
// (moe_core::r1_tail stage / finish, optionally residual_mix::ReadoutTail) as one launch
// (f16_tile_gemm::small_m::gemm_sp4_round_tail): the launch enqueue_resident_q8_weight_projections makes for this one-member
// list at one row (unsplit, partial tile), then the round's store and the tail. Admitted where that list is admitted
// and its split plan keeps the unsplit chain. The caller admits the tail's footprint and its disjointness from input,
// weights and projection.output.
// STRIX_HIP_SP4_ROW_TAIL=1 before startup lets a caller run its SP4 output projection with its store tail (bound by
// the turbo-wide plain preset); unset or 0 keeps the separate projection, round and tail launches.
inline bool sp4_row_tail_enabled() {
    static const bool enabled = envcfg::flag("STRIX_HIP_SP4_ROW_TAIL", false);
    return enabled;
}

inline bool resident_sp4_row_tail_admits(const float* input, unsigned width, const ResidentRowProjection& projection,
                                         LowBitArithmetic arithmetic, Sp4SplitKWorkspace sp4_split_k = {}) {
    if (!is_resident_sp4(projection) || sp4_split_k.compute_units != 0U ||
        !f16_tile_gemm::small_m::sp4_stage_live_rows(1U))
        return false;
    const std::array list{projection};
    return resident_q8_weight_projections_admitted<1U>(input, width, 1U, list, arithmetic, sp4_split_k);
}

template <class Tail>
inline std::optional<hipError_t> try_enqueue_resident_sp4_row_tail(const float* input, unsigned width,
                                                                  const ResidentRowProjection& projection,
                                                                  const Tail& tail, hipStream_t stream,
                                                                  LowBitArithmetic arithmetic,
                                                                  Sp4SplitKWorkspace sp4_split_k = {}) {
    if (!resident_sp4_row_tail_admits(input, width, projection, arithmetic, sp4_split_k)) return std::nullopt;
    const auto& matrix = std::get<weight::ResidentMatrixView>(projection.weights);
    return f16_tile_gemm::small_m::gemm_sp4_round_tail(
        input, width, f16_tile_gemm::Q8WeightProjection{matrix.bytes.data(), projection.outputs, projection.output},
        std::ldexp(1.0F, matrix.outer_exponent), tail, stream);
}
#endif

inline row_transforms::Status enqueue_resident_q8_softcap_head(
    const weight::ResidentMatrixView& matrix, unsigned live_outputs, const float* input,
    unsigned rows, std::span<float> logits, float cap, row_transforms::Stream stream,
    LowBitArithmetic arithmetic = LowBitArithmetic::fp32_sweep) {
    if (live_outputs == 0 || rows > logits.size() / live_outputs || !(cap > 0.0F))
        return row_transforms::invalid;
    const auto status = enqueue_resident_q8_rows(matrix, live_outputs, input, rows, logits.data(), stream
#if !defined(__HIPCC__)
                                               , nullptr
#endif
                                               , arithmetic);
#if defined(__HIPCC__)
    if (status != hipSuccess) return status;
#else
    if (status != cudaSuccess) return status;
#endif
    return enqueue_bf16_head_softcap(rows, live_outputs, logits.data(), cap, stream);
}

// Rows of one launch of the resident Q8_0 rows family that keep every row on its one-row arithmetic. HIP: the tight
// rows sweep up to gemv_rows::max_rows (each row's accumulators visit their chunks in the same ascending order for any
// row bucket; more rows switch to the F16 tile). CUDA: one row (the per-row identity of its multi-row dense rows is
// not established).
#if defined(__HIPCC__)
inline constexpr unsigned kResidentQ8RowBitsRows = gemv_rows::max_rows;
#else
inline constexpr unsigned kResidentQ8RowBitsRows = 1U;
#endif

#if defined(__HIPCC__)
inline unsigned resident_sp4_head_launch_limit(weight::FormatId storage, unsigned pitch, unsigned rows) {
    const unsigned wide = std::min(rows, rows::kWideVerifyRows);
    if (storage != weight::kSP4TWeightStorage || wide <= kResidentQ8RowBitsRows) return kResidentQ8RowBitsRows;
    if (detail::sp4_head_wide_requested() && detail::sp4_head_tiles(wide, sp4_projection_panels(pitch)) > 1U)
        return wide;
    if (detail::sp4_m32_requested() && ::strix::hip::arch::current_device_arch_name() == "gfx1151" &&
        detail::sp4_wide_block(wide, sp4_projection_panels(pitch))) return wide;
    return kResidentQ8RowBitsRows;
}

// Softcapped SP4 head rows of one launch at the row tiles of detail::sp4_head_tiles (each row keeps its one-row bits).
inline row_transforms::Status enqueue_resident_sp4_softcap_head(const weight::ResidentMatrixView& matrix, unsigned pitch,
                                                                const float* input, unsigned rows,
                                                                std::span<float> logits, float cap,
                                                                row_transforms::Stream stream,
                                                                LowBitArithmetic arithmetic) {
    if (rows > logits.size() / pitch ||
        !valid_resident_lowbit_rows(matrix, pitch, input, rows, logits.data(), arithmetic))
        return row_transforms::invalid;
    const unsigned tiles = detail::sp4_head_tiles(rows, sp4_projection_panels(pitch));
    const auto status = detail::launch_resident_sp4_rows(matrix, pitch, input, rows, logits.data(), stream, tiles);
    if (status != hipSuccess) return status;
    return enqueue_bf16_head_softcap(rows, pitch, logits.data(), cap, stream);
}
#endif

// Softcapped score rows of a compact Q8_0 head at a row pitch (cohort lanes, verify windows), the Q8_0 form of
// enqueue_bf16_softcap_head_rows: row r lands at head::logit_row_offset(r, pitch). Each launch projects `pitch`
// outputs per row (the live outputs plus stored pad rows nobody reads; live <= pitch <= stored head rows) for at most
// kResidentQ8RowBitsRows rows. An SP4 head takes a full wide pass per launch (M32 / M64 row blocks, the same K group
// chain per row), so its weights stream once per 64 rows instead of once per 16.
inline row_transforms::Status enqueue_resident_q8_softcap_head_rows(
    const weight::ResidentMatrixView& matrix, unsigned live_outputs, unsigned pitch, const float* input,
    unsigned rows, std::span<float> logits, float cap, row_transforms::Stream stream,
    LowBitArithmetic arithmetic = LowBitArithmetic::fp32_sweep) {
    if (matrix.columns == 0U || !(cap > 0.0F) ||
        !head::pitched_rows_fit(rows, live_outputs, pitch, matrix.rows, logits.size()))
        return row_transforms::invalid;
#if defined(__HIPCC__)
    constexpr auto success = hipSuccess;
    const unsigned launch_limit = resident_sp4_head_launch_limit(matrix.storage, pitch, rows);
#else
    constexpr auto success = cudaSuccess;
    constexpr unsigned launch_limit = kResidentQ8RowBitsRows;
#endif
    for (unsigned first = 0; first < rows;) {
        const auto launch = static_cast<unsigned>(head::logit_rows_launch(rows, first, launch_limit).rows);
#if defined(__HIPCC__)
        if (matrix.storage == weight::kSP4TWeightStorage && launch > kResidentQ8RowBitsRows) {
            const auto status = enqueue_resident_sp4_softcap_head(
                matrix, pitch, input + std::size_t{first} * matrix.columns, launch,
                logits.subspan(head::logit_row_offset(first, pitch), std::size_t{launch} * pitch), cap, stream,
                arithmetic);
            if (status != success) return status;
            first += launch;
            continue;
        }
#endif
        const auto status = enqueue_resident_q8_softcap_head(
            matrix, pitch, input + std::size_t{first} * matrix.columns, launch,
            logits.subspan(head::logit_row_offset(first, pitch), std::size_t{launch} * pitch), cap, stream, arithmetic);
        if (status != success) return status;
        first += launch;
    }
    return success;
}

}  // namespace strix::core
