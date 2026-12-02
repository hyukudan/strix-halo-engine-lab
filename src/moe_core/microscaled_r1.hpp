#pragma once

#include "strix/device/launch_geometry.hpp"
#include "strix/moe/expert_union.hpp"

#include "core/gemv_rows.hpp"
#include "moe_core/device_grouped_plan.hpp"
#include "moe_core/expert_activation.hpp"
#include "moe_core/grouped_rows.hpp"
#include "moe_core/r1_route.hpp"
#include "moe_core/r1_tail.hpp"

#include "moe_core/microscaled_r1_geometry.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/descriptor.hpp"
#include "strix/r1_rows_tiles.hpp"
#include "strix/serve/resident_tail.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <type_traits>

#if defined(__HIPCC__)
#include "core/nvfp4_bf16_table.hpp"
#include "core/streaming_weight_load.hpp"
#include "strix/profile/decline.hpp"

#include <cstdio>
#include <iostream>
#include <mutex>
#include <optional>
#elif defined(__CUDACC__) && !defined(STRIX_MOE_R1_SCALAR_DOT)
// CUDA runs the packed one-row body (same lane chunks, FMA order, BF16 rounds and butterfly; fixture
// microscaled_r1_cuda_fixture). Fixture translation units define STRIX_MOE_R1_SCALAR_DOT to keep the scalar
// body below as their reference.
#include "cuda/core/moe_microscaled_r1.cuh"
#define STRIX_MOE_R1_CUDA_PACKED_DOT 1
#endif
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include "cuda/core/resident_tail.cuh"
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_R1_HD __host__ __device__
#else
#define STRIX_R1_HD
#endif

namespace strix::moe_core::microscaled_r1 {

namespace packed = strix::weight::microscaled;
namespace verify_union = strix::moe::expert_union;

// Entry schedule of an R1 kernel (a trait of the one R1 family, not a second kernel).
// EntryComplete: launched after its predecessor completed; the kernel has no griddepcontrol (incumbent instructions).
// EntryPdl (CUDA): launched as a programmatic dependent. Every CTA waits before its first read and triggers right after:
// route ids, weights, failure words and activations are all predecessor output, and every expert weight address
// depends on the route, so nothing is read before the wait (cuda/core/common.cuh contract; bits unchanged).
struct EntryComplete {};
struct EntryPdl {};

// One token, already routed in selection order. Matrices refer to an admitted
// layer's device projections. The optional device failure words are the route
// status, one per routed row (kMaxRows). Keep all inputs, output and TopK * intermediate BF16 activations
// alive through stream completion. The intermediate buffer must be disjoint.
struct Args {
    const device_grouped::ExpertWeights* matrices;
    const unsigned* ids;
    const float* weights;
    const unsigned* failure;
    const float* input;
    std::uint16_t* activation;
    float* output;
    unsigned experts, hidden, intermediate;
    float gate_cap, up_cap;
    expert_activation::Form activation_form = expert_activation::Form::softcapped_swiglu;
    bool stream_weights = false;
};

struct StepArgs {
    const exec::StepBlock* step;
    // The matrix directory and geometry are shared. Other pointers are
    // contiguous row-major images, including one optional failure per row.
    Args batch;
};

inline constexpr unsigned kStepTopK = 8U;

// CUDA host launch thunk. The SDK-neutral stream handle keeps shared recipe
// argument packing in ordinary C++ even when the body is compiled by nvcc.
void enqueue_cuda_step(const StepArgs&, packed::MatrixFormat, unsigned rows, bool gate_up, void* stream);

template <packed::MatrixFormat Format, unsigned TopK>
inline bool fits(const Args& a) {
    static_assert(TopK > 0U && TopK <= 32U);
    constexpr auto k = packed::PackedOperand<Format>::kBlockColumns;
    constexpr auto max_columns = std::numeric_limits<unsigned>::max() / 2U;
    return a.matrices && a.ids && a.weights && a.input && a.activation && a.output &&
           a.experts >= TopK && a.hidden >= k && a.hidden <= max_columns && a.hidden % k == 0U &&
           a.intermediate >= k && a.intermediate <= max_columns && a.intermediate % k == 0U &&
           std::uint64_t{TopK} * a.intermediate <= std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) &&
           expert_activation::fits_form(a.activation_form, a.gate_cap, a.up_cap);
}

// Several routed rows in one launch (decode verify windows, short chunks): row r reads input + r * hidden, ids and
// weights + r * TopK, activation + r * TopK * intermediate and writes output + r * hidden. Every row runs the one-row
// body on its own TopK assignments (same lane chunks, FMA order, BF16 rounds and ascending-expert adds), so row r's
// output bits equal a one-row launch on row r. Experts shared by two rows are read once per row (no dedup): the one-row
// body beats the grouped tile kernel per routed expert while distinct experts / assignments stays high (verify widths).
inline constexpr unsigned kMaxRows = 8U;
// The plain kernels take the routed assignment and row from the grid, with a single instantiation per geometry.
// This permits up to kMaxLaunchRows rows per launch. HIP may tile the gate-up CTA order (RowsOrder) to reuse weights
// in cache. The forms whose shared arrays or admissions are sized by kMaxRows (inline route, tail, step and union
// forms) keep kMaxRows.
inline constexpr unsigned kMaxLaunchRows = 16U;
// A separate, opt-in cap for the eager rows kernels. Captures and the measured cache-budget table keep their caps.
inline constexpr unsigned kWideLaunchRows = r1_route::kWideUnionRows;
static_assert(kMaxLaunchRows >= kMaxRows && kMaxLaunchRows + 1U == r1_rows_tiles::table_rows,
              "the measured tile table holds one budget per row count of one rows launch");

// Element offsets of routed row `row` in a rows launch. gate_up runs assignment a = row * TopK + slot (grid y) and
// writes activation row a; down_combine (grid y = row) reads activation rows activation + slot * intermediate.
struct RowOffsets {
    std::size_t input, route, activation, output;
};
template <unsigned TopK>
STRIX_R1_HD constexpr RowOffsets row_offsets(unsigned row, unsigned hidden, unsigned intermediate) {
    return {std::size_t{row} * hidden, std::size_t{row} * TopK, std::size_t{row} * TopK * intermediate,
            std::size_t{row} * hidden};
}

// Tail legality against an R1 launch: the tail's own plan rules (r1_tail::admits) plus range checks against the
// launch's buffers. No tail store may touch any byte of the stored MoE output rows (the exact incumbent rows, written
// by other CTAs), of the input rows or, with top_k != 0, of the activation rows every CTA reads. No tail input may
// overlap the MoE output: the tail stages its inputs before the combined store, where the separate nodes would read
// the stored MoE row.
inline bool admits_tail_ranges(const Args& args, const r1_tail::Footprint& tail, unsigned rows, unsigned top_k) {
    const auto row_elements = std::uint64_t{rows} * args.hidden;
    const auto output = r1_tail::range_of(args.output, static_cast<std::size_t>(row_elements), sizeof(float));
    const auto input = r1_tail::range_of(args.input, static_cast<std::size_t>(row_elements), sizeof(float));
    const auto activation_elements = std::uint64_t{rows} * top_k * args.intermediate;
    const auto activation = r1_tail::range_of(args.activation, static_cast<std::size_t>(activation_elements),
                                              sizeof(std::uint16_t));
    if (!output.valid || !input.valid || !activation.valid) return false;
    for (const auto& write : tail.writes)
        if (r1_tail::overlap(write, output) || r1_tail::overlap(write, input) || r1_tail::overlap(write, activation))
            return false;
    for (const auto& read : tail.reads)
        if (r1_tail::overlap(read, output)) return false;
    return true;
}

template <class Tail>
inline bool admits_tail(const Args& args, const Tail& tail, unsigned rows, unsigned top_k = 0U) {
    if (rows == 0U || rows > kMaxRows || !r1_tail::admits(tail, rows, args.hidden)) return false;
    return admits_tail_ranges(args, r1_tail::footprint(tail, rows, args.hidden), rows, top_k);
}

// Inline route legality (r1_route.hpp) for a launch of `rows` routed rows with TopK picks: the policy routes exactly
// this launch (experts, top_k, checked status), the route publishes into the Args route buffers, and nothing the route
// writes overlaps anything a CTA of the launch reads (logits, bias, input, the other route buffers) or the activation
// rows it writes: CTAs read logits and write activations while one CTA per row publishes.
template <unsigned TopK, class Policy, class Math, class Traits>
inline bool admits_route(const Args& args, const r1_route::Inline<Policy, Math, Traits>& route, unsigned rows) {
    constexpr const moe::RoutePolicy& policy = Policy::value;
    if (moe::validate(policy) != nullptr || policy.top_k != TopK || policy.experts != args.experts ||
        !Traits::checked_status || rows == 0U || rows > kMaxRows)
        return false;
    if (!route.logits || !route.bias || route.ids != args.ids || route.weights != args.weights ||
        route.failure != args.failure || !route.failure)
        return false;
    const std::size_t assignments = std::size_t{rows} * TopK;
    const r1_tail::Range writes[] = {
        r1_tail::range_of(route.ids, assignments, sizeof(*route.ids)),
        r1_tail::range_of(route.weights, assignments, sizeof(*route.weights)),
        r1_tail::range_of(route.failure, rows, sizeof(*route.failure)),
    };
    const r1_tail::Range others[] = {
        r1_tail::range_of(route.logits, std::size_t{rows} * args.experts, sizeof(float)),
        r1_tail::range_of(route.bias, args.experts, sizeof(float)),
        r1_tail::range_of(args.input, std::size_t{rows} * args.hidden, sizeof(float)),
        r1_tail::range_of(args.activation, assignments * args.intermediate, sizeof(std::uint16_t)),
    };
    for (const auto& w : writes) {
        if (!w.valid) return false;
        for (const auto& o : others)
            if (!o.valid || r1_tail::overlap(w, o)) return false;
    }
    return !r1_tail::overlap(writes[0], writes[1]) && !r1_tail::overlap(writes[0], writes[2]) &&
           !r1_tail::overlap(writes[1], writes[2]);
}

#if defined(__HIPCC__)
inline constexpr Geometry kGeometry = kHipGeometry;
#else
inline constexpr Geometry kGeometry = kCudaGeometry;
#endif
// The descriptor-bound step kernels (verify windows of 1..16 rows, enqueue_step) are the rows launch of the decode
// kernels and use kGeometry: grid (gate_blocks, rows * TopK) for gate_up, (down_blocks, rows) for down_combine.

// The union caps live input accumulators per wave. HIP keeps its rows geometry. CUDA uses two weight rows per warp
// (one gate and one up, or two down) so a packed tile for high fanout fits in shared memory.
template <unsigned MaxRows>
inline constexpr Geometry kUnionGeometry =
#if defined(__HIPCC__)
    kHipGeometry;
#else
    Geometry{1U, 2U};
#endif
// Below eight rows the decode cohort usually shares too few expert weights to pay for a union plan.
inline constexpr unsigned kUnionMinRows = 8U;

constexpr unsigned decode_union_capacity(bool selected, unsigned rows, bool wide_rows = false) {
    const unsigned limit = wide_rows ? kWideLaunchRows : kMaxLaunchRows;
    if (!selected || rows < kUnionMinRows || rows > limit) return 0U;
    return rows <= 8U ? 8U : rows <= kMaxLaunchRows ? kMaxLaunchRows : kWideLaunchRows;
}

// A whole-expert HIP tile keeps one FP32 accumulator per routed row and lane.
inline constexpr unsigned hip_whole_expert_capacity(bool selected, unsigned rows) {
    if (!selected || rows < 2U || rows > kMaxLaunchRows) return 0U;
    return rows <= 4U ? 4U : rows <= 8U ? 8U : kMaxLaunchRows;
}

// A row can have several slots for one expert. Preserve their original
// slot order even when the assignment mask crosses a word boundary.
template <unsigned TopK, unsigned Words>
STRIX_R1_HD constexpr unsigned hip_expert_row_slots(const unsigned (&mask)[Words], unsigned row) {
    unsigned slots = 0U;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (unsigned slot = 0; slot < TopK; ++slot) {
        const unsigned a = row * TopK + slot;
        slots |= ((mask[a / 32U] >> (a % 32U)) & 1U) << slot;
    }
    return slots;
}

// Formats whose decode plan also runs down_combine as a union (launch). HIP: MXFP8 only (gfx1151 union bench, served-like
// routes, R = 8: MXFP8 down union 704 vs rows 800 us; the NVFP4 down union, half the bytes per FMA and global
// activation rows, ran 460-498 vs rows 390 us at either column count, so NVFP4 keeps the rows down after the union
// gate). Both backends use the same decode policy.
template <packed::MatrixFormat Format>
inline constexpr bool kUnionDown = Format == packed::MatrixFormat::mxfp8;

template <unsigned MaxRows>
inline constexpr unsigned kUnionInputs = MaxRows < 4U ? MaxRows : 4U;

// Bytes for CUDA's packed tile: a separate word-aligned code/scale plane per warp. The budget leaves space for the
// route plan and down-combine terms within the default shared-memory limit of the supported devices.
inline constexpr unsigned kCudaUnionStageMaxBytes = 40U * 1024U;
template <packed::MatrixFormat Format>
STRIX_R1_HD constexpr std::uint64_t cuda_union_warp_words(unsigned width, unsigned outputs) {
    using Operand = packed::PackedOperand<Format>;
    const auto codes = Operand::kNvfp4 ? width / 2U : width;
    const auto scales = width / Operand::kBlockColumns;
    return (std::uint64_t{outputs} * (codes + scales) + 3U) / 4U;
}

template <packed::MatrixFormat Format>
constexpr unsigned cuda_union_stage_bytes(unsigned width, unsigned outputs) {
    const auto bytes = cuda_union_warp_words<Format>(width, outputs) * kWavesPerBlock * sizeof(unsigned);
    return bytes <= kCudaUnionStageMaxBytes ? static_cast<unsigned>(bytes) : 0U;
}

// Wider verify windows take fewer output columns per wave. CUDA stages packed weights across
// four-input passes. HIP keeps all eight inputs in one pass.
template <unsigned Rows>
inline constexpr Geometry kVerifyUnionGeometry =
#if defined(__HIPCC__)
    Rows <= 4U ? kHipGeometry : Geometry{1U, 2U};
#else
    Rows <= 2U ? kCudaGeometry : (Rows <= 4U ? Geometry{2U, 2U} : Geometry{1U, 2U});
#endif

template <unsigned Rows>
inline constexpr unsigned kVerifyUnionInputs =
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    kUnionInputs<Rows>;
#else
    Rows;
#endif

inline bool verify_union_selected() {
    static const bool on = strix::envcfg::flag("STRIX_MOE_R1_VERIFY_UNION", false, strix::EnvFlagMatch::exact);
    return on;
}

// Launch-grid limits are backend data. The shared geometry is computed in 64 bits; every launch checks the grid(s) it
// submits against the limits of the backend that submits them before anything is enqueued (a call no form can
// represent is refused with an invalid-value status).
struct GridLimits {
    std::uint64_t x;                // CTAs on x
    std::uint64_t y;                // CTAs on y
    std::uint64_t axis_work_items;  // work-items (CTAs x threads) per axis
};
// HIP: x <= 0x7FFFFFFF and y <= 0xFFFF CTAs, and the AQL dispatch packet (hsa_kernel_dispatch_packet_t grid_size_x /
// grid_size_y, uint32_t) holds each axis's extent in work-items in 32 bits.
inline constexpr GridLimits kHipGridLimits{0x7FFFFFFFU, 0xFFFFU, 0xFFFFFFFFU};
// CUDA: gridDim.x <= 2^31 - 1 and gridDim.y <= 65535 CTAs, no per-axis work-item limit (the incumbent CUDA launch
// checks, cuda/core/select_spec.hpp max_grid_x / max_grid_yz).
inline constexpr GridLimits kCudaGridLimits{0x7FFFFFFFU, 0xFFFFU, std::numeric_limits<std::uint64_t>::max()};
// Work-items of one CTA: kWavesPerBlock waves of 32 lanes (wave32 HIP, CUDA warps; the devices launch() admits).
inline constexpr unsigned kBlockThreads = 32U * kWavesPerBlock;

constexpr device::LaunchGeometry gate_up_launch(unsigned intermediate, unsigned rows, unsigned top_k) {
    const auto grid = gate_up_grid(intermediate, rows, top_k, kGeometry.gate_columns);
    return {{grid.x, grid.y, 1}, {kBlockThreads, 1, 1}, 0};
}

constexpr device::LaunchGeometry down_combine_launch(unsigned hidden, unsigned rows) {
    const auto grid = down_combine_grid(hidden, rows, kGeometry.down_columns);
    return {{grid.x, grid.y, 1}, {kBlockThreads, 1, 1}, 0};
}
STRIX_R1_HD constexpr bool grid_launchable(std::uint64_t x, std::uint64_t y, unsigned threads,
                                           const GridLimits& limits) {
    return x >= 1U && y >= 1U && x <= limits.x && y <= limits.y && x * threads <= limits.axis_work_items &&
           y * threads <= limits.axis_work_items;
}
// The two-dimensional rows grids: gate_up (gate_blocks, rows x top_k) and down_combine (down_blocks, rows).
STRIX_R1_HD constexpr bool gate_grid_launchable(unsigned intermediate, unsigned rows, unsigned top_k, unsigned columns,
                                                unsigned threads, const GridLimits& limits) {
    return grid_launchable(gate_blocks(intermediate, columns), std::uint64_t{rows} * top_k, threads, limits);
}
STRIX_R1_HD constexpr bool down_grid_launchable(unsigned hidden, unsigned rows, unsigned columns, unsigned threads,
                                                const GridLimits& limits) {
    return grid_launchable(down_blocks(hidden, columns), rows, threads, limits);
}
// A combined launch (gate_up then down_combine) checks both grids up front.
STRIX_R1_HD constexpr bool rows_grids_launchable(unsigned hidden, unsigned intermediate, unsigned rows, unsigned top_k,
                                                 const Geometry& geometry, unsigned threads, const GridLimits& limits) {
    return gate_grid_launchable(intermediate, rows, top_k, geometry.gate_columns, threads, limits) &&
           down_grid_launchable(hidden, rows, geometry.down_columns, threads, limits);
}

// The grids one launch submits: its gate_up node, its down_combine node, or both (a combined launch).
enum class Grids { gate, down, both };

template <packed::MatrixFormat Format, unsigned TopK>
inline bool fits_rows(const Args& a, unsigned rows, const GridLimits& limits, Grids grids = Grids::both,
                      unsigned max_rows = kMaxRows) {
    return rows >= 1U && rows <= max_rows && max_rows <= kWideLaunchRows && fits<Format, TopK>(a) &&
           std::uint64_t{rows} * TopK * a.intermediate <=
               std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) &&
           std::uint64_t{rows} * a.hidden <= std::numeric_limits<unsigned>::max() &&
           (grids == Grids::down ||
            gate_grid_launchable(a.intermediate, rows, TopK, kGeometry.gate_columns, kBlockThreads, limits)) &&
           (grids == Grids::gate ||
            down_grid_launchable(a.hidden, rows, kGeometry.down_columns, kBlockThreads, limits));
}

// The CUDA plain projections use a grid coordinate per assignment or row, so they can
// accept the full chunk width. Inline routing and tail launches have their own admissions.
template <packed::MatrixFormat Format, unsigned TopK>
inline bool fits_cuda_plain_rows(const Args& a, unsigned rows, Grids grids) {
    return fits_rows<Format, TopK>(a, rows, kCudaGridLimits, grids, kWideLaunchRows);
}

// Expert-union launches (gate_up_union / down_union): rows <= MaxRows <= r1_route::kWideUnionRows routed rows laid out
// as a rows launch (row_offsets), the experts as a shared presence mask (r1_route::kMaxUnionExperts), the assignments
// of one expert in passes of at most MaxRows inputs. Grids: gate (gate_blocks, union_groups), down (down_blocks, 1);
// each launch checks the one it submits.
template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows>
inline bool fits_union(const Args& a, unsigned rows, const GridLimits& limits, Grids grids = Grids::both,
                       Geometry geometry = kUnionGeometry<MaxRows>) {
    static_assert(MaxRows >= 1U && MaxRows <= r1_route::kWideUnionRows && MaxRows * TopK <= 256U);
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    if ((grids != Grids::down && cuda_union_stage_bytes<Format>(a.hidden, 2U * geometry.gate_columns) == 0U) ||
        (grids != Grids::gate && cuda_union_stage_bytes<Format>(a.intermediate, geometry.down_columns) == 0U))
        return false;
#endif
    return rows >= 1U && rows <= MaxRows && a.experts <= r1_route::kMaxUnionExperts && fits<Format, TopK>(a) &&
           std::uint64_t{rows} * TopK * a.intermediate <=
               std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) &&
           std::uint64_t{rows} * a.hidden <= std::numeric_limits<unsigned>::max() &&
           (grids == Grids::down || grid_launchable(gate_blocks(a.intermediate, geometry.gate_columns),
                                                    r1_route::union_groups(rows, TopK, a.experts), kBlockThreads,
                                                    limits)) &&
           (grids == Grids::gate ||
            grid_launchable(down_blocks(a.hidden, geometry.down_columns), 1U, kBlockThreads, limits));
}
template <packed::MatrixFormat Format, unsigned TopK, unsigned Inputs>
inline bool fits_verify_union(const Args& a, unsigned rows, const GridLimits& limits) {
    static_assert(Inputs <= verify_union::max_rows && TopK <= verify_union::max_top_k);
    constexpr auto geometry = kVerifyUnionGeometry<Inputs>;
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    if constexpr (Inputs > kVerifyUnionInputs<Inputs>) {
        if (cuda_union_stage_bytes<Format>(a.hidden, 2U * geometry.gate_columns) == 0U ||
            cuda_union_stage_bytes<Format>(a.intermediate, geometry.down_columns) == 0U)
            return false;
    }
#endif
    return rows >= 2U && rows <= Inputs && fits_rows<Format, TopK>(a, rows, limits) &&
           grid_launchable(gate_blocks(a.intermediate, geometry.gate_columns), rows * TopK,
                           kBlockThreads, limits) &&
           grid_launchable(down_blocks(a.hidden, geometry.down_columns), 1U, kBlockThreads, limits);
}

// HIP gate_up input staging. Every wave of a gate_up CTA reads the same input row and rounds each value to BF16 before
// its FMAs; the CTA instead rounds the row once into LDS (the same input_bf16 values, as FP32) and the waves read them
// there. Layout: value v sits at v + kStagedInputPad * (v / chunk), chunk = one lane's code chunk (32 NVFP4 / 16 MXFP8
// values), so the float4 reads of the 32 lanes (lane stride one chunk) spread over the LDS banks. The dynamic LDS of
// the launch is staged_input_bytes(hidden); 0 (hidden not a whole number of chunks, or above the cap) keeps the
// per-wave rounding. Lane chunks, FMA order, tail and butterfly are unchanged, so no output bit moves.
inline constexpr unsigned kStagedInputPad = 4U;
inline constexpr unsigned kStagedInputMaxBytes = 32768U;
STRIX_R1_HD constexpr unsigned staged_input_chunk(packed::MatrixFormat format) {
    return format == packed::MatrixFormat::nvfp4 ? packed::PackedOperand<packed::MatrixFormat::nvfp4>::kLaneValues
                                                 : packed::PackedOperand<packed::MatrixFormat::mxfp8>::kLaneValues;
}
STRIX_R1_HD constexpr unsigned staged_input_slot(unsigned value, unsigned chunk) {
    return value + kStagedInputPad * (value / chunk);
}
template <packed::MatrixFormat Format>
inline constexpr bool kTablePacked = Format == packed::MatrixFormat::sp3 || Format == packed::MatrixFormat::affine4;

template <packed::MatrixFormat Format>
STRIX_R1_HD constexpr unsigned staged_input_bytes(unsigned hidden) {
    if constexpr (kTablePacked<Format>) return 0U;
    constexpr unsigned chunk = staged_input_chunk(Format);
    if (hidden == 0U || hidden % chunk != 0U || hidden > kStagedInputMaxBytes / sizeof(float)) return 0U;
    const unsigned bytes = staged_input_slot(hidden, chunk) * static_cast<unsigned>(sizeof(float));
    return bytes <= kStagedInputMaxBytes ? bytes : 0U;
}
// Expert-union gate_up passes on HIP (gate_up_union): the pass's inputs (at most Inputs routed rows) are rounded once
// per CTA into dynamic LDS as BF16 codes, the bits input_bf16 gives (bf16_round is the code shifted back), so the
// multi-entry body reads each rounded activation from LDS instead of loading and rounding it per wave and per quad.
// kUnionStagePad codes follow every chunk: lane l's quads sit 72 (NVFP4) / 40 (MXFP8) bytes apart, one bank pair per
// lane. 0 = not staged (the pass reads the global rows).
inline constexpr unsigned kUnionStagePad = 4U;
inline constexpr unsigned kUnionStageMaxBytes = 32768U;
STRIX_R1_HD constexpr unsigned union_stage_slot(unsigned value, unsigned chunk) {
    return value + kUnionStagePad * (value / chunk);
}
template <packed::MatrixFormat Format, unsigned Inputs>
STRIX_R1_HD constexpr unsigned union_stage_bytes(unsigned hidden) {
    if constexpr (kTablePacked<Format>) return 0U;
    constexpr unsigned chunk = staged_input_chunk(Format);
    if (hidden == 0U || hidden % chunk != 0U || hidden > kUnionStageMaxBytes) return 0U;
    const unsigned bytes = Inputs * union_stage_slot(hidden, chunk) * static_cast<unsigned>(sizeof(std::uint16_t));
    return bytes <= kUnionStageMaxBytes ? bytes : 0U;
}

// Paired down waves share the underfilled final K span. Stage at most one 128-bit BF16
// vector per lane and keep the full spans on the existing global vector path.
inline constexpr unsigned kPairedDownVectorValues = 8U;
inline constexpr unsigned kPairedDownMaxTopK = kWavesPerBlock;
template <packed::MatrixFormat Format>
STRIX_R1_HD constexpr unsigned paired_down_tail_values(unsigned width) {
    constexpr unsigned chunk = staged_input_chunk(Format);
    const unsigned tail = width % (32U * chunk);
    return width % chunk == 0U && tail <= 32U * kPairedDownVectorValues ? tail : 0U;
}
template <packed::MatrixFormat Format>
STRIX_R1_HD constexpr unsigned paired_down_stage_stride(unsigned width) {
    return union_stage_slot(paired_down_tail_values<Format>(width), staged_input_chunk(Format));
}
// Start order of the HIP gate_up rows kernel (gate_up_rows; one-dimensional grid of units x blocks CTAs, unit =
// routed assignment). CTAs start in linear order. The column blocks are cut into tiles of `tile` blocks; a tile runs
// every unit in turn, each unit's blocks of the tile consecutive. tile = blocks is the (block, unit) grid order of the
// one-row kernel: a unit's blocks all run before the next unit's, so assignments that share an expert (rows with a
// common routed expert) read it again up to a whole launch later, after the other experts' slices evicted it (gfx1151
// rows 8, uniform routes: ~64 expert reads from memory for ~51 distinct experts). Within one tile the shared reads are
// at most a tile's span apart and hit the cache while that span fits it; a larger tile keeps fewer experts streaming
// at once. Each CTA computes what it computed before (the body takes its unit and block as arguments): the order moves
// no bit. down_combine_rows keeps the (block, row) order: its CTAs read 8 experts each, and no tile measured faster.
struct RowsOrder {
    unsigned units, blocks, tile;
};
struct RowsCta {
    unsigned unit, block;
};
// CTA `linear` (< units * blocks) of a rows launch. Precondition: 1 <= tile <= blocks, units >= 1.
STRIX_R1_HD constexpr RowsCta rows_cta(const RowsOrder& order, unsigned linear) {
    const unsigned span = order.units * order.tile;  // CTAs of one full tile
    const unsigned full = order.blocks / order.tile;
    const unsigned index = linear / span;
    if (index < full) {
        const unsigned inner = linear % span;
        return {inner / order.tile, index * order.tile + inner % order.tile};
    }
    const unsigned width = order.blocks - full * order.tile;  // the last, narrower tile
    const unsigned inner = linear - full * span;
    return {inner / width, full * order.tile + inner % width};
}
// Tile policy: the largest tile whose span (units x tile CTAs of `cta_bytes` weight bytes) fits `cache_bytes`, the
// measured budget of the launch's (device, bank, format, row count) (strix/r1_rows_tiles.hpp; 0 = no measured plan).
// No plan, a span that fits whole, or a single block's span above the budget keep the (block, unit) order
// (tile = blocks).
STRIX_R1_HD constexpr RowsOrder rows_order(unsigned units, unsigned blocks, std::uint64_t cta_bytes,
                                           std::uint64_t cache_bytes) {
    if (cache_bytes == 0U) return {units, blocks, blocks};
    const std::uint64_t span = std::uint64_t{units} * (cta_bytes == 0U ? 1U : cta_bytes);
    const std::uint64_t fit = cache_bytes / span;
    if (fit == 0U || fit >= blocks) return {units, blocks, blocks};
    return {units, blocks, static_cast<unsigned>(fit)};
}
// The rows launch runs units x blocks CTAs on a one-dimensional grid (grid_launchable(units x blocks, 1)); a grid it
// cannot represent takes the two-dimensional one-row kernels instead (the same bits), which fits_rows has admitted.
STRIX_R1_HD constexpr bool rows_order_launchable(const RowsOrder& order, unsigned threads, const GridLimits& limits) {
    return grid_launchable(std::uint64_t{order.units} * order.blocks, 1U, threads, limits);
}
// Weight bytes one gate_up CTA reads: kWavesPerBlock waves x `columns` gate and up rows of `hidden` values each.
template <packed::MatrixFormat Format>
STRIX_R1_HD constexpr std::uint64_t gate_up_cta_bytes(unsigned hidden, unsigned columns) {
    const std::uint64_t row = packed::PackedOperand<Format>::row_bytes(hidden);
    return std::uint64_t{kWavesPerBlock} * 2U * columns * row;
}
template <packed::MatrixFormat Format>
STRIX_R1_HD constexpr RowsOrder gate_up_rows_order(unsigned intermediate, unsigned hidden, unsigned rows,
                                                   unsigned top_k, unsigned columns, std::uint64_t cache_bytes) {
    return rows_order(rows * top_k, gate_blocks(intermediate, columns), gate_up_cta_bytes<Format>(hidden, columns),
                      cache_bytes);
}
// A batch of more than `cap` routed rows (cap = rows_chunk_cap(scratch rows), kMaxRows by default) runs as consecutive
// rows launches of at most `cap` rows. Chunk `first`
// sees rows [first, first + count): input, ids, weights, failure words and output start at row `first`; the
// activation scratch restarts at its base (count * TopK * intermediate elements), so the chunks run in stream order.
// Every row still runs the one-row body, so a row's bits do not depend on the batch size or on its chunk.
template <unsigned TopK>
STRIX_R1_HD constexpr Args rows_chunk(const Args& a, unsigned first) {
    const auto at = row_offsets<TopK>(first, a.hidden, a.intermediate);
    Args chunk = a;
    chunk.ids = a.ids + at.route;
    chunk.weights = a.weights + at.route;
    chunk.failure = a.failure ? a.failure + first : nullptr;
    chunk.input = a.input + at.input;
    chunk.output = a.output + at.output;
    return chunk;
}

// Rows of one chunk for a caller whose activation scratch holds `scratch_rows` rows (scratch_rows * TopK *
// intermediate elements): at most one rows launch (kMaxLaunchRows) and never more than the scratch; 0 for no scratch.
STRIX_R1_HD constexpr unsigned rows_chunk_cap(unsigned scratch_rows, bool wide_rows = false) {
    const unsigned limit = wide_rows ? kWideLaunchRows : kMaxLaunchRows;
    return scratch_rows < limit ? scratch_rows : limit;
}

// Number of chunks and size of the chunk starting at `first` (first < rows) for a chunk cap 1 <= cap <=
// kWideLaunchRows; no intermediate exceeds rows, so both stay exact up to UINT_MAX rows.
STRIX_R1_HD constexpr unsigned rows_chunk_count(unsigned rows, unsigned cap = kMaxRows) {
    return rows / cap + (rows % cap != 0U ? 1U : 0U);
}
STRIX_R1_HD constexpr unsigned rows_chunk_size(unsigned rows, unsigned first, unsigned cap = kMaxRows) {
    return rows - first < cap ? rows - first : cap;
}

// The one chunk iteration of launch_rows (HIP and CUDA): calls launch_chunk(first, count) for every chunk of at most
// `cap` rows (1 <= cap <= kWideLaunchRows) in order and returns its first status other than `ok` (else `ok`). The start
// advances by the chunk's own size, so the last chunk ends exactly at rows and the loop never wraps.
template <class Status, class LaunchChunk>
constexpr Status for_each_rows_chunk(unsigned rows, Status ok, LaunchChunk&& launch_chunk, unsigned cap = kMaxRows) {
    for (unsigned first = 0U; first < rows;) {
        const unsigned count = rows_chunk_size(rows, first, cap);
        if (const Status status = launch_chunk(first, count); status != ok) return status;
        first += count;
    }
    return ok;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
// The grid limits of the backend this translation unit launches on.
#if defined(__HIPCC__)
inline constexpr GridLimits kBackendGridLimits = kHipGridLimits;
#else
inline constexpr GridLimits kBackendGridLimits = kCudaGridLimits;
#endif

namespace detail {

namespace scalar = weight::scalar_float;
namespace activation = expert_activation::detail;
namespace combine = grouped_rows::detail;
namespace gemv = core::gemv_rows;

inline constexpr unsigned kWarp = gemv::wave_size;
inline constexpr unsigned kWarps = kWavesPerBlock;
inline constexpr unsigned kThreads = kWarp * kWarps;
static_assert(kThreads == kBlockThreads, "fits_rows checks the grids at kBlockThreads work-items per CTA");
#if defined(__HIPCC__)
// HIP launch bounds express the occupancy target in waves per execution unit.
inline constexpr unsigned kMinWavesPerEu = 8;
// The single-row NVFP4 decoder limits live tables to one output so it can
// target 12 waves without using scratch for the streamed dot.
template <packed::MatrixFormat Format>
inline constexpr unsigned kSingleRowMinWavesPerEu = Format == packed::MatrixFormat::nvfp4 ? 12U : kMinWavesPerEu;
#endif
inline constexpr unsigned kGateColumns = kGeometry.gate_columns;
inline constexpr unsigned kDownColumns = kGeometry.down_columns;

template <class Entry>
__device__ __forceinline__ void enter() {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if constexpr (std::is_same_v<Entry, EntryPdl>) (void)cuda_core::resident_tail::enter();
#else
    static_assert(!std::is_same_v<Entry, EntryPdl>, "the PDL entry schedule is a CUDA schedule");
#endif
}

__device__ __forceinline__ float widen(std::uint16_t value) {
    return scalar::u2f(std::uint32_t{value} << 16U);
}

__device__ __forceinline__ float input_bf16(std::uint16_t value) { return widen(value); }
__device__ __forceinline__ float input_bf16(float value) { return activation::round_linear(value); }

#if defined(__HIPCC__)
using CodeChunk = std::uint32_t __attribute__((ext_vector_type(4), may_alias));
using InputQuad = float __attribute__((ext_vector_type(4), may_alias));
using Bf16Quad = std::uint32_t __attribute__((ext_vector_type(2), may_alias));
using LocalBf16Quad = const Bf16Quad __attribute__((address_space(3)));

__device__ __forceinline__ InputQuad load_inputs(const float* input) {
    const auto x = *reinterpret_cast<const InputQuad*>(input);
    return {input_bf16(x[0]), input_bf16(x[1]), input_bf16(x[2]), input_bf16(x[3])};
}

__device__ __forceinline__ InputQuad unpack_inputs(Bf16Quad x) {
    return {widen(static_cast<std::uint16_t>(x[0])), scalar::u2f(x[0] & 0xffff0000U),
            widen(static_cast<std::uint16_t>(x[1])), scalar::u2f(x[1] & 0xffff0000U)};
}

__device__ __forceinline__ InputQuad load_inputs(const std::uint16_t* input) {
    return unpack_inputs(*reinterpret_cast<const Bf16Quad*>(input));
}

// Input views of the streamed body: a global row (FP32, rounded per read, or BF16) or the CTA's staged row in LDS
// (staged_input_bytes comment). `at` is a multiple of 4 inside one chunk, so a staged quad is contiguous and aligned.
template <class Value>
__device__ __forceinline__ InputQuad load_inputs(const Value* input, unsigned at) {
    return load_inputs(input + at);
}

template <unsigned Chunk>
struct StagedInput {
    const float* values;
};

template <unsigned Chunk>
__device__ __forceinline__ InputQuad load_inputs(StagedInput<Chunk> input, unsigned at) {
    return *reinterpret_cast<const InputQuad*>(input.values + staged_input_slot(at, Chunk));
}

// One staged union input (union_stage_bytes comment): the BF16 codes of a routed row in LDS.
template <unsigned Chunk>
struct StagedUnionInput {
    const std::uint16_t* codes;
};

template <unsigned Chunk>
__device__ __forceinline__ InputQuad load_inputs(StagedUnionInput<Chunk> input, unsigned at) {
    return load_inputs(input.codes + union_stage_slot(at, Chunk));
}

template <unsigned Chunk>
struct DownTailInput {
    const std::uint16_t* global;
    const std::uint16_t* staged;
    unsigned start;
};

template <unsigned Chunk>
__device__ __forceinline__ InputQuad load_inputs(DownTailInput<Chunk> input, unsigned at) {
    if (input.staged != nullptr) {
        const auto* values = input.staged + union_stage_slot(at - input.start, Chunk);
        return unpack_inputs(*(LocalBf16Quad*)values);
    }
    return load_inputs(input.global, at);
}

// One lane chunk of each row: the 16 code bytes and the chunk's block scale codes, loaded together before any decode.
template <class Operand, unsigned Outputs>
struct LaneChunk {
    static constexpr unsigned kScales = Operand::kLaneScales;
    CodeChunk codes[Outputs];
    std::uint32_t scales[Outputs];  // block b's scale code in byte b (shifted out, never indexed at run time)
};

// The two NVFP4 block scale codes of a chunk are adjacent: one 16-bit load leaves block b's code in byte b with no
// repacking (byte loads combined after the load made the wave wait for its scale loads before it could issue the next
// load, gfx1151). The load is a byte copy, defined at any address: a scale plane at an odd address reads the same
// codes, so it takes the same streamed arithmetic (gfx1151: one global_load_u16 either way).
using ScalePair = std::uint16_t __attribute__((may_alias));

template <class Operand, unsigned Outputs>
__device__ __forceinline__ void load_chunk(const typename Operand::Tile16Address (&rows)[Outputs], unsigned k,
                                           LaneChunk<Operand, Outputs>& chunk, bool stream_weights) {
    constexpr unsigned values_per_byte = Operand::kValuesPerCodeByte;
    static_assert(LaneChunk<Operand, Outputs>::kScales == Operand::kLaneScales);
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) {
        const auto* code = reinterpret_cast<const CodeChunk*>(rows[i].codes + k / values_per_byte);
        chunk.codes[i] = core::streaming_weight_load(code, stream_weights);
        const std::uint8_t* scale = rows[i].scale_code + k / Operand::kBlockColumns;
        if constexpr (Operand::kNvfp4) {
            ScalePair pair;
            __builtin_memcpy(&pair, scale, sizeof(pair));
            chunk.scales[i] = pair;
        } else {
            chunk.scales[i] = *scale;
        }
    }
}

// Decode one loaded chunk (values k .. k + chunk - 1) of each row into its accumulator, in ascending K.
template <bool Trim = false, class Operand, unsigned Outputs, class Input>
__device__ __forceinline__ void decode_chunk(const Operand& weights, LaneChunk<Operand, Outputs>& chunk,
                                             Input input, unsigned k, float (&out)[Outputs]) {
    // Keep only one NVFP4 scale table live at a time. The weight loads
    // are still issued together and each output keeps its own K order.
    if constexpr (Trim && Operand::kNvfp4 && Outputs > 1U) {
#pragma unroll
        for (unsigned i = 0; i < Outputs; ++i) {
            LaneChunk<Operand, 1U> one{{chunk.codes[i]}, {chunk.scales[i]}};
            float acc[]{out[i]};
            decode_chunk(weights, one, input, k, acc);
            out[i] = acc[0];
        }
        return;
    }
    constexpr unsigned codes_per_pair = Operand::kCodesPerPair;
    constexpr unsigned values_per_word = 8U / codes_per_pair;
    constexpr unsigned scale_count = LaneChunk<Operand, Outputs>::kScales;
    constexpr unsigned words_per_scale = 4U / scale_count;
    auto& codes = chunk.codes;
#pragma unroll 1
    for (unsigned block = 0; block < scale_count; ++block) {
        float scales[Outputs];
#pragma unroll
        for (unsigned i = 0; i < Outputs; ++i) {
            scales[i] = Operand::decode_scale(static_cast<std::uint8_t>(chunk.scales[i] >> (8U * block)));
        }
        const auto stream_words = [&](const auto& tables) {
            // Keep the code and rounded activations live one word at a time.
#pragma unroll 1
            for (unsigned w = 0; w < words_per_scale; ++w) {
                const unsigned word = block * words_per_scale + w;
#pragma unroll
                for (unsigned quad = 0; quad < values_per_word / 4U; ++quad) {
                    const auto x = load_inputs(input, k + word * values_per_word + quad * 4U);
#pragma unroll
                    for (unsigned i = 0; i < Outputs; ++i) {
                        const std::uint32_t code = codes[i][0];
                        if constexpr (Operand::kNvfp4) {
                            const auto decoded = tables[i].decode_quad(code >> (quad * 16U));
                            out[i] = __fmaf_rn(decoded.template widen<0U>(), x[0], out[i]);
                            out[i] = __fmaf_rn(decoded.template widen<1U>(), x[1], out[i]);
                            out[i] = __fmaf_rn(decoded.template widen<2U>(), x[2], out[i]);
                            out[i] = __fmaf_rn(decoded.template widen<3U>(), x[3], out[i]);
                        } else {
                            const auto* bytes = reinterpret_cast<const std::uint8_t*>(&code);
#pragma unroll
                            for (unsigned p = 0; p < 2U; ++p) {
                                const auto pair = weights.decode_pair(bytes + (quad * 2U + p) * codes_per_pair, tables[i]);
                                out[i] = __fmaf_rn(widen(static_cast<std::uint16_t>(pair)), x[2U * p], out[i]);
                                out[i] = __fmaf_rn(widen(static_cast<std::uint16_t>(pair >> 16U)), x[2U * p + 1U], out[i]);
                            }
                        }
                    }
                }
#pragma unroll
                for (unsigned i = 0; i < Outputs; ++i) codes[i] = codes[i].yzww;
            }
        };
        if constexpr (Operand::kNvfp4) {
            bool sign_symmetric = true;
#pragma unroll
            for (unsigned i = 0; i < Outputs; ++i) {
                sign_symmetric &= core::Nvfp4Bf16Table::sign_symmetric(scales[i], weights.matrix.outer_scale);
            }
            const auto build_and_stream = [&]<class Table>() {
                Table tables[Outputs];
#pragma unroll
                for (unsigned i = 0; i < Outputs; ++i) tables[i] = Table::build(weights, scales[i]);
                stream_words(tables);
            };
            if (sign_symmetric) {
                build_and_stream.template operator()<core::Nvfp4Bf16Table>();
            } else {
                build_and_stream.template operator()<core::Nvfp4Bf16SignedTable>();
            }
        } else {
            stream_words(scales);
        }
    }
}

// The weight rows of a wave: output slot i reads row slot_row(col, i, Columns, stride, live). The address of a slot
// chosen at run time (the tail row of a lane) is computed from its index, not selected from an array of addresses:
// on gfx1151 that array went to scratch, and the scratch read of the tail address waited for every weight load
// issued before it, so the tail load started one memory latency late.
template <class Operand, unsigned Columns>
struct WaveRows {
    const Operand& weights;
    unsigned col, stride, live;
    bool stream_weights = false;
    __device__ __forceinline__ typename Operand::Tile16Address operator()(unsigned i) const {
        return weights.tile16_address(slot_row(col, i, Columns, stride, live), 0);
    }
};

// The tail chunk at k of row `row` (0 .. Outputs - 1) of the wave's rows.
template <class Operand, unsigned Columns>
__device__ __forceinline__ void load_tail_chunk(const WaveRows<Operand, Columns>& row_of, unsigned row, unsigned k,
                                                LaneChunk<Operand, 1U>& chunk) {
    const typename Operand::Tile16Address address[1] = {row_of(row)};
    load_chunk<Operand>(address, k, chunk, row_of.stream_weights);
}

// Lane l owns chunks l, l + 32, l + 64, ... of every row (the lane_chunks partition) and accumulates them in that
// order. The iterations where every lane owns a chunk run for all rows together. The partial last iteration owns
// `rem` chunks per row (lanes 0 .. rem - 1); instead of the whole wave decoding all rows for those few lanes, the
// tails of 32 / rem rows run in one pass: lane L takes row-lane (row L / rem, lane L % rem), receives that row-lane's
// accumulator by a shuffle, adds its last chunk with the same decode, and the sum is shuffled back. Every row-lane
// keeps its own FMA chain in ascending K and the butterfly is unchanged, so the bits are those of the plain loop.
// TailAhead: a wave owns only a few chunks per row (1152 NVFP4 values: one full chunk and a tail), so loading the tail
// chunk after the full chunks were decoded serialises two load latencies. With TailAhead the first tail pass's chunk is
// loaded together with the first full chunk; only the time of that load changes, not what is accumulated. It costs
// VGPRs (gfx1151 NVFP4 gate_up 133 -> 146), so the rows launch takes it and the one-row launch does not (launch()).
// Each full chunk is loaded one iteration ahead (before the previous chunk is decoded), so a wave keeps its next
// weight loads in flight during its decode instead of waiting one memory latency per iteration; the chunks are still
// decoded in the same order into the same accumulators.
template <bool TailAhead, class Operand, unsigned Columns, unsigned Outputs, class Input,
          class TailInput = std::nullptr_t>
__device__ __forceinline__ void stream_rows(const Operand& weights, const WaveRows<Operand, Columns>& row_of,
                                           const typename Operand::Tile16Address (&rows)[Outputs],
                                           Input input, unsigned width, unsigned lane, float (&out)[Outputs],
                                           TailInput tail_input = nullptr) {
    constexpr unsigned chunk_values = Operand::kLaneValues;
    constexpr unsigned span = chunk_values * kWarp;
    const unsigned full = width / span * span;
    const unsigned rem = (width - full) / chunk_values;
    const unsigned divisor = rem == 0U ? 1U : rem;
    const unsigned rows_per_pass = kWarp / divisor;
    const unsigned sub = lane / divisor, owner = lane % divisor;
    const unsigned tail_k = full + chunk_values * owner;
    LaneChunk<Operand, 1U> tail{};
    const bool ahead = TailAhead && rem != 0U && sub < rows_per_pass && sub < Outputs;
    // k < full is uniform over the wave (full is a multiple of span and lane * chunk_values < span). The first two
    // chunks and the tail are requested together; `next` moves into `chunk` only after `chunk` was decoded, so that
    // copy (which waits for the loaded words) never delays a load.
    LaneChunk<Operand, Outputs> chunk, next;
    unsigned k = chunk_values * lane;
    if (k < full) load_chunk<Operand>(rows, k, chunk, row_of.stream_weights);
    if (ahead) load_tail_chunk<Operand>(row_of, sub, tail_k, tail);
    if (k + span < full) load_chunk<Operand>(rows, k + span, next, row_of.stream_weights);
    while (k < full) {
        if constexpr (!TailAhead && std::is_same_v<Operand, packed::PackedOperand<packed::MatrixFormat::nvfp4>>) {
            decode_chunk<true>(weights, chunk, input, k, out);
        } else {
            decode_chunk(weights, chunk, input, k, out);
        }
        k += span;
        if (k < full) {
            chunk = next;
            if (k + span < full) load_chunk<Operand>(rows, k + span, next, row_of.stream_weights);
        }
    }
    if (rem == 0U) return;
    for (unsigned first = 0; first < Outputs; first += rows_per_pass) {
        const unsigned row = first + sub;
        float acc = 0.0F;
#pragma unroll
        for (unsigned i = 0; i < Outputs; ++i) {
            const float moved = __shfl(out[i], static_cast<int>(owner), static_cast<int>(kWarp));
            if (row == i) acc = moved;
        }
        if (sub < rows_per_pass && row < Outputs) {
            if (!TailAhead || first != 0U) load_tail_chunk<Operand>(row_of, row, tail_k, tail);
            float one[1] = {acc};
            if constexpr (std::is_same_v<TailInput, std::nullptr_t>) {
                decode_chunk(weights, tail, input, tail_k, one);
            } else {
                decode_chunk(weights, tail, tail_input, tail_k, one);
            }
            acc = one[0];
        }
#pragma unroll
        for (unsigned i = 0; i < Outputs; ++i) {
            const unsigned source = (i - first) * rem + owner;
            const float moved = __shfl(acc, static_cast<int>(source % kWarp), static_cast<int>(kWarp));
            if (i >= first && i < first + rows_per_pass && lane < rem) out[i] = moved;
        }
    }
}

// decode_chunk for `count` <= Inputs inputs against the same loaded chunk (the expert union): each block scale, table
// and weight quad is decoded once and widened once, then every input n < count accumulates it into out[n] with the
// FMAs decode_chunk issues for that input (same decoded value, same rounded activation, same order per accumulator).
template <class Operand, unsigned Outputs, unsigned Inputs, class Input>
__device__ __forceinline__ void decode_chunk_inputs(const Operand& weights, LaneChunk<Operand, Outputs>& chunk,
                                                    const Input (&inputs)[Inputs], unsigned count, unsigned k,
                                                    float (&out)[Inputs][Outputs]) {
    constexpr unsigned codes_per_pair = Operand::kCodesPerPair;
    constexpr unsigned values_per_word = 8U / codes_per_pair;
    constexpr unsigned scale_count = LaneChunk<Operand, Outputs>::kScales;
    constexpr unsigned words_per_scale = 4U / scale_count;
    auto& codes = chunk.codes;
#pragma unroll 1
    for (unsigned block = 0; block < scale_count; ++block) {
        float scales[Outputs];
#pragma unroll
        for (unsigned i = 0; i < Outputs; ++i) {
            scales[i] = Operand::decode_scale(static_cast<std::uint8_t>(chunk.scales[i] >> (8U * block)));
        }
        const auto stream_words = [&](const auto& tables) {
#pragma unroll 1
            for (unsigned w = 0; w < words_per_scale; ++w) {
                const unsigned word = block * words_per_scale + w;
#pragma unroll
                for (unsigned quad = 0; quad < values_per_word / 4U; ++quad) {
                    float values[Outputs][4];
#pragma unroll
                    for (unsigned i = 0; i < Outputs; ++i) {
                        const std::uint32_t code = codes[i][0];
                        if constexpr (Operand::kNvfp4) {
                            const auto decoded = tables[i].decode_quad(code >> (quad * 16U));
                            values[i][0] = decoded.template widen<0U>();
                            values[i][1] = decoded.template widen<1U>();
                            values[i][2] = decoded.template widen<2U>();
                            values[i][3] = decoded.template widen<3U>();
                        } else {
                            const auto* bytes = reinterpret_cast<const std::uint8_t*>(&code);
#pragma unroll
                            for (unsigned p = 0; p < 2U; ++p) {
                                const auto pair = weights.decode_pair(bytes + (quad * 2U + p) * codes_per_pair, tables[i]);
                                values[i][2U * p] = widen(static_cast<std::uint16_t>(pair));
                                values[i][2U * p + 1U] = widen(static_cast<std::uint16_t>(pair >> 16U));
                            }
                        }
                    }
#pragma unroll
                    for (unsigned n = 0; n < Inputs; ++n) {
                        if (n >= count) break;
                        const auto x = load_inputs(inputs[n], k + word * values_per_word + quad * 4U);
#pragma unroll
                        for (unsigned i = 0; i < Outputs; ++i) {
                            out[n][i] = __fmaf_rn(values[i][0], x[0], out[n][i]);
                            out[n][i] = __fmaf_rn(values[i][1], x[1], out[n][i]);
                            out[n][i] = __fmaf_rn(values[i][2], x[2], out[n][i]);
                            out[n][i] = __fmaf_rn(values[i][3], x[3], out[n][i]);
                        }
                    }
                }
#pragma unroll
                for (unsigned i = 0; i < Outputs; ++i) codes[i] = codes[i].yzww;
            }
        };
        if constexpr (Operand::kNvfp4) {
            bool sign_symmetric = true;
#pragma unroll
            for (unsigned i = 0; i < Outputs; ++i) {
                sign_symmetric &= core::Nvfp4Bf16Table::sign_symmetric(scales[i], weights.matrix.outer_scale);
            }
            const auto build_and_stream = [&]<class Table>() {
                Table tables[Outputs];
#pragma unroll
                for (unsigned i = 0; i < Outputs; ++i) tables[i] = Table::build(weights, scales[i]);
                stream_words(tables);
            };
            if (sign_symmetric) {
                build_and_stream.template operator()<core::Nvfp4Bf16Table>();
            } else {
                build_and_stream.template operator()<core::Nvfp4Bf16SignedTable>();
            }
        } else {
            stream_words(scales);
        }
    }
}

// stream_rows for `count` <= Inputs inputs (the expert union, multi-entry body): every lane loads each of its weight
// chunks once (one chunk ahead; the first tail chunk with the first full chunk) and decodes it once for all inputs
// (decode_chunk_inputs). Lane chunk partition, tail passes, shuffles and per-accumulator FMA order are stream_rows'
// applied per input, so out[n] is bitwise stream_rows on inputs[n].
template <class Operand, unsigned Columns, unsigned Outputs, unsigned Inputs, class Input>
__device__ __forceinline__ void stream_inputs(const Operand& weights, const WaveRows<Operand, Columns>& row_of,
                                              const typename Operand::Tile16Address (&rows)[Outputs],
                                              const Input (&inputs)[Inputs], unsigned count, unsigned width,
                                              unsigned lane, float (&out)[Inputs][Outputs]) {
    constexpr unsigned chunk_values = Operand::kLaneValues;
    constexpr unsigned span = chunk_values * kWarp;
    const unsigned full = width / span * span;
    const unsigned rem = (width - full) / chunk_values;
    const unsigned divisor = rem == 0U ? 1U : rem;
    const unsigned rows_per_pass = kWarp / divisor;
    const unsigned sub = lane / divisor, owner = lane % divisor;
    const unsigned tail_k = full + chunk_values * owner;
    LaneChunk<Operand, 1U> tail{};
    const bool ahead = rem != 0U && sub < rows_per_pass && sub < Outputs;
    LaneChunk<Operand, Outputs> chunk, next;
    unsigned k = chunk_values * lane;
    if (k < full) load_chunk<Operand>(rows, k, chunk, row_of.stream_weights);
    if (ahead) load_tail_chunk<Operand>(row_of, sub, tail_k, tail);
    if (k + span < full) load_chunk<Operand>(rows, k + span, next, row_of.stream_weights);
    while (k < full) {
        decode_chunk_inputs(weights, chunk, inputs, count, k, out);
        k += span;
        if (k < full) {
            chunk = next;
            if (k + span < full) load_chunk<Operand>(rows, k + span, next, row_of.stream_weights);
        }
    }
    if (rem == 0U) return;
    for (unsigned first = 0; first < Outputs; first += rows_per_pass) {
        const unsigned row = first + sub;
        float acc[Inputs][1];
#pragma unroll
        for (unsigned n = 0; n < Inputs; ++n) {
            acc[n][0] = 0.0F;
            if (n >= count) continue;
#pragma unroll
            for (unsigned i = 0; i < Outputs; ++i) {
                const float moved = __shfl(out[n][i], static_cast<int>(owner), static_cast<int>(kWarp));
                if (row == i) acc[n][0] = moved;
            }
        }
        if (sub < rows_per_pass && row < Outputs) {
            if (first != 0U) load_tail_chunk<Operand>(row_of, row, tail_k, tail);
            decode_chunk_inputs(weights, tail, inputs, count, tail_k, acc);
        }
#pragma unroll
        for (unsigned n = 0; n < Inputs; ++n) {
            if (n >= count) break;
#pragma unroll
            for (unsigned i = 0; i < Outputs; ++i) {
                const unsigned source = (i - first) * rem + owner;
                const float moved = __shfl(acc[n][0], static_cast<int>(source % kWarp), static_cast<int>(kWarp));
                if (i >= first && i < first + rows_per_pass && lane < rem) out[n][i] = moved;
            }
        }
    }
}
#endif

#if defined(__HIPCC__)
// The streamed body needs whole chunks and 16-byte code and input quad loads (base and row pitch); the scale plane may
// sit at any byte (ScalePair comment).
template <class Operand, class Value>
__device__ __forceinline__ bool streams(const packed::PackedMatrix& matrix, const Value* input, unsigned width) {
    constexpr unsigned chunk = Operand::kLaneValues;
    return matrix.columns % chunk == 0U && width % chunk == 0U &&
           reinterpret_cast<std::uintptr_t>(matrix.codes) % alignof(CodeChunk) == 0U &&
           reinterpret_cast<std::uintptr_t>(input) % (4U * sizeof(Value)) == 0U;
}

// CTA-wide (every thread of the CTA calls it): round the gate_up input row once into the launch's dynamic LDS
// (staged_input_bytes comment) with the per-wave rounding function. Returns the staged row, or nullptr when the row
// keeps the per-wave rounding (no LDS, or the row does not take the streamed body).
template <packed::MatrixFormat Format>
__device__ __forceinline__ const float* stage_input(const packed::PackedMatrix& matrix, const float* input,
                                                    unsigned width) {
    using Operand = packed::PackedOperand<Format>;
    extern __shared__ InputQuad staged_input_quads[];
    if (staged_input_bytes<Format>(width) == 0U || !streams<Operand>(matrix, input, width)) return nullptr;
    auto* staged = reinterpret_cast<float*>(staged_input_quads);
    constexpr unsigned chunk = staged_input_chunk(Format);
    for (unsigned at = 4U * threadIdx.x; at < width; at += 4U * kThreads) {
        *reinterpret_cast<InputQuad*>(staged + staged_input_slot(at, chunk)) = load_inputs(input + at);
    }
    __syncthreads();
    return staged;
}
#endif

#if defined(__HIPCC__)
// Table-indexed operands decode one K16 per lane and reuse it across the
// input rows of an expert union.
template <packed::MatrixFormat Format, unsigned Columns, unsigned Inputs, unsigned Outputs, class Input>
__device__ __forceinline__ void dot_table_packed(const packed::PackedMatrix& matrix, unsigned col, unsigned stride,
                                        unsigned live, const Input* const (&input)[Inputs], unsigned count,
                                        unsigned width, unsigned lane, float (&out)[Inputs][Outputs]) {
    using Operand = packed::PackedOperand<Format>;
    const Operand weights{matrix};
    unsigned rows[Outputs];
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) {
        rows[i] = slot_row(col, i, Columns, stride, live);
#pragma unroll
        for (unsigned n = 0; n < Inputs; ++n) out[n][i] = 0.0F;
    }
    gemv::lane_chunks<Operand::kTileColumns>(width, lane, [&](unsigned k) {
#pragma unroll
        for (unsigned i = 0; i < Outputs; ++i) {
            std::uint32_t pairs[8];
            weights.decode_bf16(weights.template load_tile16<true>(rows[i], k), pairs);
#pragma unroll
            for (unsigned n = 0; n < Inputs; ++n) {
                if (n >= count) break;
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) {
                    const auto a = input_bf16(input[n][k + 2U * j]);
                    const auto b = input_bf16(input[n][k + 2U * j + 1U]);
                    out[n][i] = __fmaf_rn(widen(static_cast<std::uint16_t>(pairs[j])), a, out[n][i]);
                    out[n][i] = __fmaf_rn(widen(static_cast<std::uint16_t>(pairs[j] >> 16U)), b, out[n][i]);
                }
            }
        }
    });
#pragma unroll
    for (unsigned n = 0; n < Inputs; ++n) {
        if (n >= count) break;
#pragma unroll
        for (unsigned i = 0; i < Outputs; ++i) out[n][i] = gemv::butterfly_sum(out[n][i]);
    }
}
#endif

// Each lane accumulates its own K chunks in order, then the wave reduces
// each output separately. CUDA and unaligned operands keep pair-sized chunks.
// `staged` (HIP gate_up, stage_input) replaces the global input reads of the streamed body by the CTA's staged row;
// TailAhead: stream_rows comment.
template <packed::MatrixFormat Format, unsigned Columns, bool TailAhead, unsigned Outputs, class Input,
          class TailInput = std::nullptr_t>
#if defined(__HIPCC__)
    requires (!kTablePacked<Format>)
#endif
__device__ __forceinline__ void dot_rows_with(const packed::PackedMatrix& matrix, unsigned col, unsigned stride,
                                              unsigned live, const Input* input, unsigned width, unsigned lane,
                                              float (&out)[Outputs], [[maybe_unused]] const float* staged,
                                              [[maybe_unused]] TailInput tail_input = nullptr,
                                              [[maybe_unused]] bool stream_weights = false) {
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    cuda_body::dot_rows<Format, Columns>(matrix, col, stride, live, input, width, lane, out, stream_weights);
#else
    using Operand = packed::PackedOperand<Format>;
    const Operand weights{matrix};
    typename Operand::Tile16Address rows[Outputs];
#if defined(__HIPCC__)
    const WaveRows<Operand, Columns> row_of{weights, col, stride, live, stream_weights};
#endif
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) {
        // Reuse the first valid row for unused columns in the final wave.
        rows[i] = weights.tile16_address(slot_row(col, i, Columns, stride, live), 0);
        out[i] = 0.0F;
    }
#if defined(__HIPCC__)
    if (staged != nullptr) {
        stream_rows<TailAhead>(weights, row_of, rows, StagedInput<Operand::kLaneValues>{staged}, width, lane,
                               out);
    } else if (streams<Operand>(matrix, input, width)) {
        stream_rows<TailAhead>(weights, row_of, rows, input, width, lane, out, tail_input);
    } else
#endif
    {
        gemv::lane_chunks<2U>(width, lane, [&](unsigned k) {
            const float a0 = input_bf16(input[k]);
            const float a1 = input_bf16(input[k + 1U]);
            const auto code = k / Operand::kValuesPerCodeByte;
            const auto scale = k / Operand::kBlockColumns;
#pragma unroll
            for (unsigned i = 0; i < Outputs; ++i) {
                const auto pair = weights.decode_pair(rows[i].codes + code, Operand::decode_scale(rows[i].scale_code[scale]));
                out[i] = __fmaf_rn(widen(static_cast<std::uint16_t>(pair)), a0, out[i]);
                out[i] = __fmaf_rn(widen(static_cast<std::uint16_t>(pair >> 16U)), a1, out[i]);
            }
        });
    }
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) out[i] = gemv::butterfly_sum(out[i]);
#endif
}

#if defined(__HIPCC__)
template <packed::MatrixFormat Format, unsigned Columns, bool TailAhead, unsigned Outputs, class Input>
    requires (kTablePacked<Format>)
__device__ __forceinline__ void dot_rows_with(const packed::PackedMatrix& matrix, unsigned col, unsigned stride,
                                              unsigned live, const Input* input, unsigned width, unsigned lane,
                                              float (&out)[Outputs], const float*, std::nullptr_t = nullptr,
                                              bool = false) {
    const Input* const inputs[]{input};
    float sums[1][Outputs];
    dot_table_packed<Format, Columns>(matrix, col, stride, live, inputs, 1U, width, lane, sums);
#pragma unroll
    for (unsigned i = 0; i < Outputs; ++i) out[i] = sums[0][i];
}
#endif

template <packed::MatrixFormat Format, unsigned Columns, unsigned Outputs, class Input>
__device__ __forceinline__ void dot_rows(const packed::PackedMatrix& matrix, unsigned col, unsigned stride,
                                         unsigned live, const Input* input, unsigned width, unsigned lane,
                                         float (&out)[Outputs], bool stream_weights = false) {
    dot_rows_with<Format, Columns, false>(matrix, col, stride, live, input, width, lane, out, nullptr, nullptr,
                                          stream_weights);
}

#if defined(__HIPCC__)
// The HIP multi-entry body (stream_inputs + the butterfly) for `count` <= Inputs input views (global rows or staged
// union inputs); the caller admitted the streamed body (streams / streams_weights).
template <packed::MatrixFormat Format, unsigned Columns, unsigned Inputs, unsigned Outputs, class View>
__device__ __forceinline__ void dot_inputs_streamed(const packed::PackedMatrix& matrix, unsigned col, unsigned stride,
                                                    unsigned live, const View (&inputs)[Inputs], unsigned count,
                                                    unsigned width, unsigned lane, float (&out)[Inputs][Outputs]) {
    // Table-indexed operands consume the original input rows without LDS staging.
    if constexpr (!kTablePacked<Format>) {
        using Operand = packed::PackedOperand<Format>;
        const Operand weights{matrix};
        const WaveRows<Operand, Columns> row_of{weights, col, stride, live};
        typename Operand::Tile16Address rows[Outputs];
#pragma unroll
        for (unsigned i = 0; i < Outputs; ++i) rows[i] = row_of(i);
#pragma unroll
        for (unsigned n = 0; n < Inputs; ++n) {
#pragma unroll
            for (unsigned i = 0; i < Outputs; ++i) out[n][i] = 0.0F;
        }
        stream_inputs(weights, row_of, rows, inputs, count, width, lane, out);
#pragma unroll
        for (unsigned n = 0; n < Inputs; ++n) {
            if (n >= count) break;
#pragma unroll
            for (unsigned i = 0; i < Outputs; ++i) out[n][i] = gemv::butterfly_sum(out[n][i]);
        }
    }
}

// The weight half of streams (whole chunks, 16-byte code loads): what a staged union input (always aligned) needs.
template <class Operand>
__device__ __forceinline__ bool streams_weights(const packed::PackedMatrix& matrix, unsigned width) {
    constexpr unsigned chunk = Operand::kLaneValues;
    return matrix.columns % chunk == 0U && width % chunk == 0U &&
           reinterpret_cast<std::uintptr_t>(matrix.codes) % alignof(CodeChunk) == 0U;
}
#endif

// dot_rows for `count` <= Inputs inputs against the same weight rows; out[n] is bitwise dot_rows on inputs[n]. The
// CUDA packed body and the HIP streamed body (stream_inputs) read and decode each weight word once for all inputs (the
// expert union); the other bodies run dot_rows per input (same bits, no read sharing).
template <packed::MatrixFormat Format, unsigned Columns, unsigned Inputs, unsigned Outputs, class Input>
#if defined(__HIPCC__)
    requires (!kTablePacked<Format>)
#endif
__device__ __forceinline__ void dot_inputs(const packed::PackedMatrix& matrix, unsigned col, unsigned stride,
                                           unsigned live, const Input* const (&inputs)[Inputs], unsigned count,
                                           unsigned width, unsigned lane, float (&out)[Inputs][Outputs]) {
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    cuda_body::dot_inputs<Format, Columns>(matrix, col, stride, live, inputs, count, width, lane, out);
#else
#if defined(__HIPCC__)
    using Operand = packed::PackedOperand<Format>;
    bool streamed = true;
#pragma unroll
    for (unsigned n = 0; n < Inputs; ++n) streamed &= n >= count || streams<Operand>(matrix, inputs[n], width);
    if (streamed) {
        dot_inputs_streamed<Format, Columns>(matrix, col, stride, live, inputs, count, width, lane, out);
        return;
    }
#endif
#pragma unroll
    for (unsigned n = 0; n < Inputs; ++n) {
        if (n < count) dot_rows<Format, Columns>(matrix, col, stride, live, inputs[n], width, lane, out[n]);
    }
#endif
}

#if defined(__HIPCC__)
template <packed::MatrixFormat Format, unsigned Columns, unsigned Inputs, unsigned Outputs, class Input>
    requires (kTablePacked<Format>)
__device__ __forceinline__ void dot_inputs(const packed::PackedMatrix& matrix, unsigned col, unsigned stride,
                                          unsigned live, const Input* const (&inputs)[Inputs], unsigned count,
                                          unsigned width, unsigned lane, float (&out)[Inputs][Outputs]) {
    dot_table_packed<Format, Columns>(matrix, col, stride, live, inputs, count, width, lane, out);
}
#endif

// Inline route of the CTA's own row (wave 0) into shared ids / weights / status (r1_route.hpp).
template <class Policy, class Math, class Traits>
__device__ __forceinline__ void route_inline(const r1_route::Inline<Policy, Math, Traits>& route, std::uint32_t* ids,
                                             float* weights, unsigned* status, unsigned rows, unsigned row) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    r1_route::route_rows(route, ids, weights, status, rows, r1_route::CtaRow{row, rows});
#else
    static_assert(sizeof(Policy) == 0U, "the inline R1 route is a CUDA route source");
    (void)route, (void)ids, (void)weights, (void)status, (void)rows, (void)row;
#endif
}

// Inline route of every row of a union launch: wave w routes row w (rows <= kWarps).
template <class Policy, class Math, class Traits>
__device__ __forceinline__ void route_union(const r1_route::Inline<Policy, Math, Traits>& route, std::uint32_t* ids,
                                            float* weights, unsigned* status, unsigned rows) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    r1_route::route_rows(route, ids, weights, status, rows, r1_route::WaveRows<kWarps>{});
#else
    static_assert(sizeof(Policy) == 0U, "the inline R1 route is a CUDA route source");
    (void)route, (void)ids, (void)weights, (void)status, (void)rows;
#endif
}

// Publish routed row `row` (TopK ids and weights, the status word) from shared memory to the route buffers.
template <unsigned TopK, class Policy, class Math, class Traits>
__device__ __forceinline__ void publish_row(const r1_route::Inline<Policy, Math, Traits>& route,
                                            const std::uint32_t* ids, const float* weights, const unsigned* status,
                                            unsigned row) {
    for (unsigned k = threadIdx.x; k < TopK; k += kThreads) {
        route.ids[row * TopK + k] = ids[row * TopK + k];
        route.weights[row * TopK + k] = weights[row * TopK + k];
    }
    if (threadIdx.x == 0U) route.failure[row] = status[row];
}

// Paired gate and up GEMV share the input loads. Store only the BF16
// activation made with the same pre-activation BF16 rounding as grouped GEMM.
// assignment = row * TopK + slot (kMaxRows comment): the routed assignment, which also indexes ids and activation.
// GateColumns: launch geometry (Geometry comment); the default is the backend geometry.
// Route (r1_route.hpp, at most one): an Inline source. The CTA routes its own row before reading any weight (wave 0, the
// checked route body), takes its expert from that route, and CTA x == 0 of slot 0 publishes the row's route (ids,
// weights, status) to the Args buffers for down_combine. The empty pack is the incumbent kernel (route from Args).
// The body (assignment = blockIdx.y, block = blockIdx.x; the HIP rows launch takes both from rows_cta) is shared by
// the rows launch (gate_up) and the descriptor-bound verify launch (gate_up_step): one CTA per assignment in both, so
// a verify row runs the decode row's arithmetic.
template <packed::MatrixFormat Format, unsigned TopK, unsigned GateColumns, bool TailAhead = false, class... Route>
__device__ __forceinline__ void gate_up_assignment(Args args, unsigned assignment, unsigned block, Route... route) {
    static_assert(sizeof...(Route) <= 1U);
    unsigned expert;
    if constexpr (sizeof...(Route) == 1U) {
        // Routed launches keep the (block, assignment) grid.
        const unsigned row = assignment / TopK, rows = gridDim.y / TopK;
        __shared__ std::uint32_t ids[kMaxRows * TopK];
        __shared__ float weights[kMaxRows * TopK];
        __shared__ unsigned status[kMaxRows];
        (route_inline(route, ids, weights, status, rows, row), ...);
        __syncthreads();
        if (block == 0U && assignment % TopK == 0U) (publish_row<TopK>(route, ids, weights, status, row), ...);
        if (status[row] != 0U) return;
        expert = ids[assignment];
    } else {
        if (args.failure && args.failure[assignment / TopK] != 0U) return;
        expert = args.ids[assignment];
    }
    const unsigned col = gate_first_column(block, threadIdx.x / kWarp, GateColumns);
#if defined(__HIPCC__)
    // The route checks are uniform over the CTA; the column check is per wave, so it follows the CTA-wide staging.
    if (expert >= args.experts) return;
    const float* staged = stage_input<Format>(
        args.matrices[expert].gate_up,
        args.input + row_offsets<TopK>(assignment / TopK, args.hidden, args.intermediate).input, args.hidden);
    if (col >= args.intermediate) return;
#else
    if (expert >= args.experts || col >= args.intermediate) return;
#endif
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned live = args.intermediate - col;
    const auto at = row_offsets<TopK>(assignment / TopK, args.hidden, args.intermediate);
    const float* input = args.input + at.input;
    auto* activation_row = args.activation + at.activation + std::size_t{assignment % TopK} * args.intermediate;
    float pair[2U * GateColumns];
#if defined(__HIPCC__)
    dot_rows_with<Format, GateColumns, TailAhead>(args.matrices[expert].gate_up, col, args.intermediate, live,
                                                  input, args.hidden, lane, pair, staged, nullptr, args.stream_weights);
#else
    dot_rows<Format, GateColumns>(args.matrices[expert].gate_up, col, args.intermediate, live,
                                  input, args.hidden, lane, pair, args.stream_weights);
#endif
    if (lane == 0U) {
        const moe::SoftcappedSwiglu<activation::DeviceMath> swiglu{args.gate_cap, args.up_cap};
#pragma unroll
        for (unsigned i = 0; i < GateColumns; ++i) {
            if (i >= live) break;
            activation_row[col + i] =
                args.activation_form == expert_activation::Form::gelu_tanh
                    ? expert_activation::encode<expert_activation::Form::gelu_tanh, activation::DeviceMath>(
                          pair[i], pair[GateColumns + i], 0.0F, 0.0F)
                    : activation::activate_bf16(swiglu, pair[i], pair[GateColumns + i]);
        }
    }
}

// HIP launches pass staged_input_bytes(hidden) of dynamic LDS (enqueue_gate_up).
template <packed::MatrixFormat Format, unsigned TopK, unsigned GateColumns = kGateColumns, class Entry = EntryComplete,
          class... Route>
#if defined(__HIPCC__)
__global__ __launch_bounds__(kThreads, kSingleRowMinWavesPerEu<Format>)
#else
__global__ __launch_bounds__(kThreads)
#endif
void gate_up(Args args, Route... route) {
    enter<Entry>();
    gate_up_assignment<Format, TopK, GateColumns>(args, blockIdx.y, blockIdx.x, route...);
}

#if defined(__HIPCC__)
// The rows launch (2 .. kMaxLaunchRows rows) of gate_up / down_combine: the same body with the tail chunk loaded ahead
// (stream_rows comment), started in the tile order `order` (RowsOrder comment) on a one-dimensional grid of
// order.units * order.blocks CTAs. Every output bit equals the one-row kernels'.
template <packed::MatrixFormat Format, unsigned TopK, unsigned GateColumns = kGateColumns>
__global__ __launch_bounds__(kThreads, kMinWavesPerEu) void gate_up_rows(Args args, RowsOrder order) {
    const auto cta = rows_cta(order, blockIdx.x);
    gate_up_assignment<Format, TopK, GateColumns, true>(args, cta.unit, cta.block);
}
#endif

// One CTA owns kDownColumns hidden output columns. Each warp projects down one or more
// routed experts. Store weighted terms in ascending expert order, then
// consume them with separate FP32 adds. No down-projection image is needed.
// blockIdx.y = routed row: the row's ids, weights, activations and output (kMaxRows comment).
// Tail (r1_tail.hpp, at most one): a per-channel consumer of the stored combined value. Thread i < DownColumns owns
// column col + i: it stages that channel's operands before the barrier, then sums, stores and finishes it. Each column
// keeps the incumbent ascending-slot FP32 sum, so the stored value and the tail inputs are the incumbent bits; the
// columns run side by side (one serial thread with every column staged held 4x the registers and serialized the tail
// stores). The empty pack is the incumbent kernel (signature (Args), same machine code).
// The body (blockIdx.y = row) is shared by the rows launch (down_combine) and the verify launch (down_combine_step).
struct StableExpertRank {
    template <unsigned TopK>
    __device__ __forceinline__ unsigned position(const Args& args, unsigned slot, unsigned expert) const {
        unsigned rank = 0;
#pragma unroll
        for (unsigned i = 0; i < TopK; ++i) {
            const auto other = args.ids[i];
            rank += other < expert || (other == expert && i < slot);
        }
        return rank;
    }
};

#if defined(__HIPCC__)
template <packed::MatrixFormat Format>
__device__ __forceinline__ DownTailInput<staged_input_chunk(Format)> stage_down_tail(
    const std::uint16_t* input, unsigned width, unsigned slot, unsigned group, unsigned lane, unsigned stride,
    bool valid) {
    extern __shared__ CodeChunk down_stage_vectors[];
    if (stride == 0U) return {input, nullptr, 0U};
    auto* stage = reinterpret_cast<std::uint16_t*>(down_stage_vectors) + slot * stride;
    constexpr unsigned chunk = staged_input_chunk(Format);
    const unsigned values = paired_down_tail_values<Format>(width);
    const unsigned start = width - values;
    const unsigned offset = lane * kPairedDownVectorValues;
    if (group == 0U && offset < values && valid) {
        const auto packed_values = *reinterpret_cast<const CodeChunk*>(input + start + offset);
        auto* out = reinterpret_cast<Bf16Quad*>(stage + union_stage_slot(offset, chunk));
        out[0] = {packed_values[0], packed_values[1]};
        out[1] = {packed_values[2], packed_values[3]};
    }
    __syncthreads();
    return {input, stage, start};
}
#endif

template <packed::MatrixFormat Format, unsigned TopK, unsigned DownColumns, bool TailAhead, bool Paired,
          class Rank, class... Tail>
__device__ __forceinline__ void down_combine_ranked(Args args, Rank rank_of, [[maybe_unused]] unsigned stage_stride,
                                                   Tail... tail) {
    static_assert(sizeof...(Tail) <= 1U);
    static_assert(!Paired || TopK <= kPairedDownMaxTopK);
    constexpr bool kTail = sizeof...(Tail) == 1U;
    constexpr unsigned kColumns = DownColumns * (Paired ? kPairedDownGroups : 1U);
    if (args.failure && args.failure[blockIdx.y] != 0U) return;
    const auto at = row_offsets<TopK>(blockIdx.y, args.hidden, args.intermediate);
    args.ids += at.route;
    args.weights += at.route;
    args.activation += at.activation;
    args.output += at.output;
    __shared__ float terms[kColumns][TopK];
    const unsigned col = blockIdx.x * kColumns;
    const unsigned live = args.hidden - col;
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned wave = threadIdx.x / kWarp;
    const unsigned group = Paired ? paired_down_group(wave) : 0U;
    const unsigned offset = group * DownColumns;
#if defined(__HIPCC__)
    DownTailInput<staged_input_chunk(Format)> staged_input{};
    if constexpr (Paired) {
        const unsigned slot = paired_down_slot(wave);
        const auto* input = args.activation + std::size_t{slot} * args.intermediate;
        staged_input = stage_down_tail<Format>(input, args.intermediate, slot, group, lane, stage_stride,
                                               args.ids[slot] < args.experts);
    }
#endif
    for (unsigned slot = Paired ? paired_down_slot(wave) : wave; slot < TopK; slot += kWarps) {
        if constexpr (Paired) {
            if (offset >= live) break;
        }
        const unsigned expert = args.ids[slot];
        if (expert >= args.experts) continue;
        const auto* input = args.activation + std::size_t{slot} * args.intermediate;
        float projected[DownColumns];
#if defined(__HIPCC__)
        if constexpr (Paired) {
            dot_rows_with<Format, DownColumns, TailAhead>(args.matrices[expert].down, col + offset, 0U, live - offset,
                                                          input, args.intermediate, lane, projected, nullptr,
                                                          staged_input, args.stream_weights);
        } else {
            dot_rows_with<Format, DownColumns, TailAhead>(args.matrices[expert].down, col, 0U, live,
                                                          input, args.intermediate, lane, projected, nullptr, nullptr, args.stream_weights);
        }
#else
        dot_rows<Format, DownColumns>(args.matrices[expert].down, col, 0U, live,
                                      input, args.intermediate, lane, projected, args.stream_weights);
#endif
        if (lane == 0U) {
            const unsigned rank = rank_of.template position<TopK>(args, slot, expert);
#pragma unroll
            for (unsigned i = 0; i < DownColumns; ++i) {
                terms[offset + i][rank] = combine::weighted_bf16<false>(args.weights[slot], projected[i]);
            }
        }
    }
    if constexpr (kTail || Paired) {
        const unsigned i = threadIdx.x;
        const bool owner = i < kColumns && i < live;
        r1_tail::StagedOf<Tail...> staged{};
        if constexpr (kTail) {
            if (owner) staged = (tail.stage(blockIdx.y, col + i), ...);
        }
        __syncthreads();
        if (!owner) return;
        bool routed = true;
#pragma unroll
        for (unsigned slot = 0; slot < TopK; ++slot) routed &= args.ids[slot] < args.experts;
        if (!routed) return;
        float result = 0.0F;
#pragma unroll
        for (unsigned slot = 0; slot < TopK; ++slot) result = __fadd_rn(result, terms[i][slot]);
        const float combined = combine::rounded_bf16<false>(result);
        args.output[col + i] = combined;
        if constexpr (kTail) (tail.finish(staged, blockIdx.y, col + i, combined), ...);
        return;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
#pragma unroll
        for (unsigned slot = 0; slot < TopK; ++slot) {
            if (args.ids[slot] >= args.experts) return;
        }
#pragma unroll
        for (unsigned i = 0; i < DownColumns; ++i) {
            if (i >= live) break;
            float result = 0.0F;
#pragma unroll
            for (unsigned slot = 0; slot < TopK; ++slot) result = __fadd_rn(result, terms[i][slot]);
            const float combined = combine::rounded_bf16<false>(result);
            args.output[col + i] = combined;
        }
    }
}


template <packed::MatrixFormat Format, unsigned TopK, unsigned DownColumns, bool TailAhead = false, class... Tail>
__device__ __forceinline__ void down_combine_row(Args args, Tail... tail) {
    down_combine_ranked<Format, TopK, DownColumns, TailAhead, false>(args, StableExpertRank{}, 0U, tail...);
}


// ---- Expert union of a routed rows launch (r1_route.hpp; CUDA and HIP bodies) ----
// Both backends are wave32 (kWarp == 32: 32-bit masks of one wave).
__device__ __forceinline__ unsigned wave_ballot(bool predicate) {
    static_assert(kWarp == 32U, "the union masks are one 32-bit word per wave");
#if defined(__HIPCC__)
    return static_cast<unsigned>(__ballot(predicate));
#else
    return __ballot_sync(0xffffffffU, predicate);
#endif
}

// Materialize the small-window schedule once after routing. A wave ballots the first occurrence of each expert;
// the earlier ballots give that occurrence's compact index. Failed rows contribute no assignments.
template <unsigned TopK>
__global__ __launch_bounds__(verify_union::max_assignments)
void build_verify_union(Args args, unsigned rows, verify_union::Plan* out) {
    constexpr unsigned assignments = verify_union::max_rows * TopK;
    constexpr unsigned words = (assignments + kWarp - 1U) / kWarp;
    __shared__ unsigned ids[assignments], firsts[words];
    const unsigned a = threadIdx.x;
    const unsigned n = rows * TopK;
    const unsigned lane = a % kWarp, word = a / kWarp;
    const unsigned expert = a < n && (!args.failure || args.failure[a / TopK] == 0U)
                                ? args.ids[a] : args.experts;
    if (a < assignments) ids[a] = expert;
    __syncthreads();
    bool first = expert < args.experts;
    bool repeated_slot = false;
    if (first) {
        const unsigned row_start = a - a % TopK;
        for (unsigned i = 0; i < a; ++i) {
            if (ids[i] == expert) {
                first = false;
                repeated_slot |= i >= row_start;
            }
        }
    }
    // A checked router never repeats an id within a row. Keep any replayed duplicate as a
    // separate assignment so it still receives the same projection and stable combine rank.
    first |= repeated_slot;
    const unsigned ballot = wave_ballot(first);
    if (lane == 0U && word < words) firsts[word] = ballot;
    __syncthreads();
    if (first) {
        unsigned rank = static_cast<unsigned>(__popc(ballot & ((1U << lane) - 1U)));
        for (unsigned i = 0; i < word; ++i) rank += static_cast<unsigned>(__popc(firsts[i]));
        auto entry = verify_union::collect_entry(ids, expert, rows, TopK);
        if (repeated_slot) {
            for (auto& slot : entry.slot) slot = verify_union::no_slot;
            entry.slot[a / TopK] = static_cast<std::uint8_t>(a % TopK);
        }
        out->entries[rank] = entry;
    }
    if (a == 0U) {
        unsigned count = 0U;
        for (unsigned i = 0; i < words; ++i) count += static_cast<unsigned>(__popc(firsts[i]));
        out->header = {count, rows, TopK, 0U};
    }
}

// Shared plan: the route of every row, the live rows (valid step row, zero status) and the presence mask of the
// distinct experts. Group g of the union is the g-th distinct expert in ascending id (r1_route::expert_union).
template <unsigned TopK, unsigned MaxRows>
struct UnionPlan {
    static constexpr unsigned kAssignments = MaxRows * TopK;
    static constexpr unsigned kAssignmentWords = (kAssignments + 31U) / 32U;
    static constexpr unsigned kExpertWords = r1_route::kMaxUnionExperts / 32U;
    std::uint32_t ids[kAssignments];
    float weights[kAssignments];
    unsigned status[MaxRows];
    unsigned present[kExpertWords];
    unsigned group[kAssignmentWords];
    unsigned live;
    unsigned expert;
};

template <unsigned TopK, unsigned MaxRows>
__device__ __forceinline__ void union_clear(UnionPlan<TopK, MaxRows>& plan, unsigned experts) {
    using Plan = UnionPlan<TopK, MaxRows>;
    for (unsigned t = threadIdx.x; t < Plan::kExpertWords; t += kThreads) plan.present[t] = 0U;
    if (threadIdx.x < Plan::kAssignmentWords) plan.group[threadIdx.x] = 0U;
    if (threadIdx.x == 0U) plan.expert = experts;
}

// Route of every row from the Args route buffers (written by a route launch or published by an inline-routed gate_up).
template <unsigned TopK, unsigned MaxRows>
__device__ __forceinline__ void union_load(UnionPlan<TopK, MaxRows>& plan, const Args& args, unsigned rows) {
    for (unsigned t = threadIdx.x; t < rows * TopK; t += kThreads) {
        plan.ids[t] = args.ids[t];
        plan.weights[t] = args.weights[t];
    }
    if (threadIdx.x < rows) plan.status[threadIdx.x] = args.failure ? args.failure[threadIdx.x] : 0U;
}

// Wave 0, once the route is in shared memory: live rows = launched, valid in the step block (when bound), status 0.
template <unsigned TopK, unsigned MaxRows>
__device__ __forceinline__ void union_live(UnionPlan<TopK, MaxRows>& plan, unsigned rows, const exec::StepBlock* step) {
    if (threadIdx.x >= kWarp) return;
    const unsigned r = threadIdx.x;
    const bool live = r < rows && (step == nullptr || exec::step_row_valid(*step, r)) && plan.status[r] == 0U;
    const unsigned mask = wave_ballot(live);
    if (r == 0U) plan.live = mask;
}

template <unsigned TopK, unsigned MaxRows>
__device__ __forceinline__ bool union_member(const UnionPlan<TopK, MaxRows>& plan, unsigned a, unsigned experts) {
    return (plan.live >> (a / TopK) & 1U) != 0U && plan.ids[a] < experts;
}

template <unsigned TopK, unsigned MaxRows>
__device__ __forceinline__ void union_mark(UnionPlan<TopK, MaxRows>& plan, unsigned rows, unsigned experts) {
    for (unsigned a = threadIdx.x; a < rows * TopK; a += kThreads) {
        if (union_member(plan, a, experts)) atomicOr(&plan.present[plan.ids[a] / 32U], 1U << (plan.ids[a] % 32U));
    }
}

__device__ __forceinline__ unsigned popcount(unsigned bits) { return static_cast<unsigned>(__popc(bits)); }

template <unsigned Words>
__device__ __forceinline__ unsigned union_assignment_count(const unsigned (&mask)[Words]) {
    unsigned count = 0U;
#pragma unroll
    for (unsigned w = 0; w < Words; ++w) count += popcount(mask[w]);
    return count;
}

// Group of expert e: the number of distinct experts below it.
template <unsigned TopK, unsigned MaxRows>
__device__ __forceinline__ unsigned union_rank(const UnionPlan<TopK, MaxRows>& plan, unsigned e) {
    unsigned rank = popcount(plan.present[e / 32U] & ((1U << (e % 32U)) - 1U));
    for (unsigned w = 0; w < e / 32U; ++w) rank += popcount(plan.present[w]);
    return rank;
}

template <unsigned TopK, unsigned MaxRows>
__device__ __forceinline__ unsigned union_groups(const UnionPlan<TopK, MaxRows>& plan, unsigned experts) {
    unsigned groups = 0U;
    for (unsigned w = 0; w < (experts + 31U) / 32U; ++w) groups += popcount(plan.present[w]);
    return groups;
}

// Expert of group g (g < union_groups).
template <unsigned TopK, unsigned MaxRows>
__device__ __forceinline__ unsigned union_expert(const UnionPlan<TopK, MaxRows>& plan, unsigned g) {
    for (unsigned w = 0;; ++w) {
        unsigned bits = plan.present[w];
        const unsigned count = popcount(bits);
        if (g < count) {
            for (unsigned i = 0; i < g; ++i) bits &= bits - 1U;
            return w * 32U + static_cast<unsigned>(__ffs(static_cast<int>(bits)) - 1);
        }
        g -= count;
    }
}

// Next pass of at most MaxRows assignments from the mask words, ascending (taken[n] for n < count; static indices, so
// the pass stays in registers). Returns the count taken.
template <unsigned Words, unsigned MaxRows>
__device__ __forceinline__ unsigned union_take(unsigned (&mask)[Words], unsigned (&taken)[MaxRows]) {
    unsigned count = 0U;
#pragma unroll
    for (unsigned n = 0; n < MaxRows; ++n) {
        bool found = false;
#pragma unroll
        for (unsigned w = 0; w < Words; ++w) {
            if (!found && mask[w] != 0U) {
                taken[n] = w * 32U + static_cast<unsigned>(__ffs(static_cast<int>(mask[w])) - 1);
                mask[w] &= mask[w] - 1U;
                found = true;
            }
        }
        if (!found) taken[n] = 0U;
        count += found ? 1U : 0U;
    }
    return count;
}

template <packed::MatrixFormat Format, unsigned TopK, unsigned GateColumns, unsigned kInputs, bool CanStageCuda,
          class Assignments>
__device__ __forceinline__ void project_grouped_gate_up(Args args, unsigned expert, Assignments assignments) {
    const unsigned col = gate_first_column(blockIdx.x, threadIdx.x / kWarp, GateColumns);
#if defined(__HIPCC__)
    // Staged passes (union_stage_bytes; the launcher sized the dynamic LDS with the same rule): every wave of the CTA
    // stages, so a wave past the columns stays for the barriers and skips its dot.
    constexpr unsigned kChunk = staged_input_chunk(Format);
    const bool staged = union_stage_bytes<Format, kInputs>(args.hidden) != 0U &&
                        reinterpret_cast<std::uintptr_t>(args.input) % alignof(InputQuad) == 0U;
#else
    constexpr bool staged = false;
#endif
    const bool active = col < args.intermediate;
    if (!staged && !active) return;
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned live = active ? args.intermediate - col : 0U;
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    extern __shared__ unsigned packed_tiles[];
    constexpr unsigned kOutputs = 2U * GateColumns;
    const cuda_body::UnionWeightTile<Format, GateColumns, kOutputs, CanStageCuda> tile{
        args.matrices[expert].gate_up, col, args.intermediate, live, args.hidden, lane,
        assignments.size() > kInputs, packed_tiles,
        static_cast<unsigned>(cuda_union_warp_words<Format>(args.hidden, kOutputs))};
#endif
    const moe::SoftcappedSwiglu<activation::DeviceMath> swiglu{args.gate_cap, args.up_cap};
    for (;;) {
        unsigned taken[kInputs];
        const unsigned count = assignments.take(taken);
        if (count == 0U) break;
        const float* inputs[kInputs];
#pragma unroll
        for (unsigned n = 0; n < kInputs; ++n) {
            inputs[n] = args.input + row_offsets<TopK>(n < count ? taken[n] / TopK : 0U, args.hidden,
                                                       args.intermediate).input;
        }
        float pair[kInputs][2U * GateColumns];
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
        tile.dot(inputs, count, lane, pair);
#else
#if defined(__HIPCC__)
        if (staged) {
            // Round the pass's rows once into LDS as BF16 codes (input_bf16's bits), then stream from LDS.
            extern __shared__ InputQuad staged_input_quads[];
            auto* codes = reinterpret_cast<std::uint16_t*>(staged_input_quads);
            const unsigned slots = union_stage_slot(args.hidden, kChunk);
            __syncthreads();  // the previous pass's reads are done
#pragma unroll
            for (unsigned n = 0; n < kInputs; ++n) {
                if (n >= count) break;
                for (unsigned at = 4U * threadIdx.x; at < args.hidden; at += 4U * kThreads) {
                    const auto x = *reinterpret_cast<const InputQuad*>(inputs[n] + at);
                    const Bf16Quad quad = {
                        std::uint32_t{scalar::bf16_encode(x[0])} | (std::uint32_t{scalar::bf16_encode(x[1])} << 16U),
                        std::uint32_t{scalar::bf16_encode(x[2])} | (std::uint32_t{scalar::bf16_encode(x[3])} << 16U)};
                    *reinterpret_cast<Bf16Quad*>(codes + n * slots + union_stage_slot(at, kChunk)) = quad;
                }
            }
            __syncthreads();
            if (!active) continue;
            const auto& matrix = args.matrices[expert].gate_up;
            if (streams_weights<packed::PackedOperand<Format>>(matrix, args.hidden)) {
                StagedUnionInput<kChunk> views[kInputs];
#pragma unroll
                for (unsigned n = 0; n < kInputs; ++n) views[n] = {codes + n * slots};
                dot_inputs_streamed<Format, GateColumns>(matrix, col, args.intermediate, live, views, count,
                                                         args.hidden, lane, pair);
            } else {
                dot_inputs<Format, GateColumns>(matrix, col, args.intermediate, live, inputs, count, args.hidden, lane,
                                                pair);
            }
        } else
#endif
        {
            dot_inputs<Format, GateColumns>(args.matrices[expert].gate_up, col, args.intermediate, live, inputs, count,
                                            args.hidden, lane, pair);
        }
#endif
        if (lane == 0U) {
#pragma unroll
            for (unsigned n = 0; n < kInputs; ++n) {
                if (n >= count) break;
                auto* activation_row = args.activation + std::size_t{taken[n]} * args.intermediate;
#pragma unroll
                for (unsigned i = 0; i < GateColumns; ++i) {
                    if (i >= live) break;
                    activation_row[col + i] = args.activation_form == expert_activation::Form::gelu_tanh
                        ? expert_activation::encode<expert_activation::Form::gelu_tanh, activation::DeviceMath>(
                              pair[n][i], pair[n][GateColumns + i], 0.0F, 0.0F)
                        : activation::activate_bf16(swiglu, pair[n][i], pair[n][GateColumns + i]);
                }
            }
        }
    }
}

#if defined(__HIPCC__)
template <unsigned TopK, unsigned MaxRows>
struct HipExpertRows {
    unsigned lane;
    unsigned slots;
    unsigned rows;

    template <unsigned Words>
    __device__ __forceinline__ explicit HipExpertRows(const unsigned (&mask)[Words])
        : lane(threadIdx.x % kWarp), slots(lane < MaxRows ? hip_expert_row_slots<TopK>(mask, lane) : 0U),
          rows(wave_ballot(slots != 0U)) {}

    __device__ __forceinline__ unsigned slots_for(unsigned row) const {
        return __shfl(slots, static_cast<int>(row), static_cast<int>(kWarp));
    }
};

// One column per wave. Each K16 fragment stays packed as BF16 pairs in
// registers while all routed rows consume it. LDS holds lane-private FP32
// accumulators across fragments. No weight data is staged there.
template <packed::MatrixFormat Format, class Partial, class EachRow, class Input, class Finish>
__device__ __forceinline__ void project_hip_expert_rows(
    const packed::PackedMatrix& matrix, unsigned col, unsigned width, unsigned lane,
    Partial& partial, const EachRow& each_row, const Input& input, const Finish& finish) {
    using Operand = packed::PackedOperand<Format>;
    const Operand weights{matrix};
    const auto address = weights.tile16_address(col, 0U);
    const unsigned tid = threadIdx.x;
    each_row([&](unsigned row) { partial[row][tid] = 0.0F; });

    // Match dot_rows_with's per-lane K sequence for both storage layouts.
    if (streams<Operand>(matrix, input(0U), width)) {
        gemv::lane_chunks<Operand::kLaneValues>(width, lane, [&](unsigned k) {
#pragma unroll
            for (unsigned block = 0; block < Operand::kLaneValues / Operand::kTileColumns; ++block) {
                const unsigned at = k + block * Operand::kTileColumns;
                std::uint32_t pairs[8];
                core::decode_tile_bf16(weights, weights.template load_tile16<true>(col, at), pairs);
                each_row([&](unsigned row) {
                    const auto* x = input(row) + at;
                    float sum = partial[row][tid];
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j) {
                        sum = __fmaf_rn(widen(static_cast<std::uint16_t>(pairs[j])), input_bf16(x[2U * j]), sum);
                        sum = __fmaf_rn(widen(static_cast<std::uint16_t>(pairs[j] >> 16U)), input_bf16(x[2U * j + 1U]), sum);
                    }
                    partial[row][tid] = sum;
                });
            }
        });
    } else {
        gemv::lane_chunks<2U>(width, lane, [&](unsigned k) {
            const auto code = k / Operand::kValuesPerCodeByte;
            const auto scale = Operand::decode_scale(address.scale_code[k / Operand::kBlockColumns]);
            const auto pair = weights.decode_pair(address.codes + code, scale);
            each_row([&](unsigned row) {
                const auto* x = input(row) + k;
                float sum = __fmaf_rn(widen(static_cast<std::uint16_t>(pair)), input_bf16(x[0]), partial[row][tid]);
                sum = __fmaf_rn(widen(static_cast<std::uint16_t>(pair >> 16U)), input_bf16(x[1]), sum);
                partial[row][tid] = sum;
            });
        });
    }
    each_row([&](unsigned row) {
        const float sum = gemv::butterfly_sum(partial[row][tid]);
        finish(row, sum);
    });
}

template <packed::MatrixFormat Format, unsigned MaxRows, class Routed, class Input, class Finish>
__device__ __forceinline__ void project_hip_whole_expert(
    const packed::PackedMatrix& matrix, unsigned col, unsigned width,
    const Routed& routed, float (&partial)[MaxRows][kThreads],
    const Input& input, const Finish& finish) {
    const auto each_row = [&](const auto& operation) {
        for (unsigned active = routed.rows; active != 0U; active &= active - 1U) {
            operation(static_cast<unsigned>(__ffs(static_cast<int>(active))) - 1U);
        }
    };
    project_hip_expert_rows<Format>(matrix, col, width, routed.lane, partial, each_row, input,
        [&](unsigned row, float sum) {
            // Every lane participates in reading the slot mask.
            const unsigned slots = routed.slots_for(row);
            if (routed.lane == 0U) finish(row, slots, sum);
        });
}

template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows, unsigned Words>
__device__ __forceinline__ void gate_up_hip_whole_expert(Args args, unsigned expert, const unsigned (&mask)[Words]) {
    const unsigned wave = threadIdx.x / kWarp;
    const unsigned col = gate_first_column(blockIdx.x, wave, 1U);
    if (col >= args.intermediate) return;
    const HipExpertRows<TopK, MaxRows> routed{mask};
    const auto input = [&](unsigned row) { return args.input + std::size_t{row} * args.hidden; };
    const auto& matrix = args.matrices[expert].gate_up;
    __shared__ float partial[MaxRows][kThreads];
    __shared__ float gate[MaxRows][kWarps];
    project_hip_whole_expert<Format>(matrix, col, args.hidden, routed, partial, input,
        [&](unsigned row, unsigned, float sum) { gate[row][wave] = sum; });
    project_hip_whole_expert<Format>(matrix, col + args.intermediate, args.hidden, routed, partial, input,
        [&](unsigned row, unsigned slots, float up) {
            const moe::SoftcappedSwiglu<activation::DeviceMath> swiglu{args.gate_cap, args.up_cap};
            const auto encoded = args.activation_form == expert_activation::Form::gelu_tanh
                ? expert_activation::encode<expert_activation::Form::gelu_tanh, activation::DeviceMath>(
                      gate[row][wave], up, 0.0F, 0.0F)
                : activation::activate_bf16(swiglu, gate[row][wave], up);
            for (; slots != 0U; slots &= slots - 1U) {
                const unsigned slot = static_cast<unsigned>(__ffs(static_cast<int>(slots))) - 1U;
                args.activation[std::size_t{row * TopK + slot} * args.intermediate + col] = encoded;
            }
        });
}
#endif

template <unsigned Words>
struct MaskAssignments {
    unsigned (&mask)[Words];

    __device__ unsigned size() const { return union_assignment_count(mask); }
    template <unsigned Inputs>
    __device__ unsigned take(unsigned (&taken)[Inputs]) { return union_take(mask, taken); }
};

template <packed::MatrixFormat Format, unsigned TopK, unsigned GateColumns, unsigned Inputs,
          bool CanStageCuda = true, unsigned Words>
__device__ __forceinline__ void gate_up_union_expert(Args args, unsigned expert, unsigned (&mask)[Words]) {
    project_grouped_gate_up<Format, TopK, GateColumns, Inputs, CanStageCuda>(args, expert, MaskAssignments<Words>{mask});
}

// ROCm 7.2.4 (the CI image) cannot fully unroll some constant-trip loops of the union kernels after inlining and
// reports -Wpass-failed; the loops then stay rolled (same results). The gfx1151 nodes' compiler unrolls them.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif
// gate_up over the expert union of `rows` <= MaxRows routed rows: blockIdx.y = union group g (the g-th distinct expert
// of the live assignments, ascending id); CTAs past the union exit. Each warp streams its columns of that expert once
// for all assignments that selected it and stores each assignment's activation row exactly as gate_up does (same dot
// per input, same rounding), so every activation equals the rows launch. Route: an Inline source; waves w < rows route
// row w (MaxRows <= kWarps) and CTA (0, 0) publishes every row's route. step (may be null): rows invalid in the step block
// take no part (their activations are not written).
template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows,
          unsigned GateColumns, bool WholeExpert, class Entry, class... Route>
__device__ __forceinline__ void gate_up_union_body(Args args, unsigned rows, const exec::StepBlock* step,
                                                  Route... route) {
    static_assert(sizeof...(Route) <= 1U && (sizeof...(Route) == 0U || MaxRows <= kWarps));
    using Plan = UnionPlan<TopK, MaxRows>;
    enter<Entry>();
    __shared__ Plan plan;
    union_clear(plan, args.experts);
    if constexpr (sizeof...(Route) == 1U) {
        (route_union(route, plan.ids, plan.weights, plan.status, rows), ...);
    } else {
        union_load(plan, args, rows);
    }
    __syncthreads();
    if constexpr (sizeof...(Route) == 1U) {
        if (blockIdx.x == 0U && blockIdx.y == 0U) {
            for (unsigned row = 0; row < rows; ++row) (publish_row<TopK>(route, plan.ids, plan.weights, plan.status, row), ...);
        }
    }
    union_live(plan, rows, step);
    __syncthreads();
    union_mark(plan, rows, args.experts);
    __syncthreads();
    for (unsigned a = threadIdx.x; a < rows * TopK; a += kThreads) {
        if (union_member(plan, a, args.experts) && union_rank(plan, plan.ids[a]) == blockIdx.y) {
            atomicOr(&plan.group[a / 32U], 1U << (a % 32U));
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
            atomicExch(&plan.expert, plan.ids[a]);
#else
#if defined(__HIPCC__)
            if constexpr (WholeExpert) atomicExch(&plan.expert, plan.ids[a]);
            else
#endif
                plan.expert = plan.ids[a];
#endif
        }
    }
    __syncthreads();
    const unsigned expert = plan.expert;
    if (expert >= args.experts) return;
    unsigned mask[Plan::kAssignmentWords];
#pragma unroll
    for (unsigned w = 0; w < Plan::kAssignmentWords; ++w) mask[w] = plan.group[w];
#if defined(__HIPCC__)
    if constexpr (WholeExpert) {
        gate_up_hip_whole_expert<Format, TopK, MaxRows>(args, expert, mask);
    } else
#endif
    {
        gate_up_union_expert<Format, TopK, GateColumns, kUnionInputs<MaxRows>>(args, expert, mask);
    }
}

template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows,
          unsigned GateColumns = kUnionGeometry<MaxRows>.gate_columns, class Entry = EntryComplete, class... Route>
__global__ __launch_bounds__(kThreads) void gate_up_union(Args args, unsigned rows, const exec::StepBlock* step,
                                                           Route... route) {
    gate_up_union_body<Format, TopK, MaxRows, GateColumns, false, Entry>(args, rows, step, route...);
}

#if defined(__HIPCC__)
template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows>
__global__ __launch_bounds__(kThreads, 12U) void gate_up_whole_expert(Args args, unsigned rows) {
    gate_up_union_body<Format, TopK, MaxRows, 1U, true, EntryComplete>(args, rows, nullptr);
}
#endif

template <packed::MatrixFormat Format, unsigned TopK, unsigned Inputs>
__global__ __launch_bounds__(kThreads)
void gate_up_verify_union(Args args, const verify_union::Plan* plan) {
    if (blockIdx.y >= plan->header.count) return;
    const auto& entry = plan->entries[blockIdx.y];
    unsigned mask[(Inputs * TopK + 31U) / 32U];
    verify_union::assignment_mask<TopK, Inputs>(entry, mask);
    constexpr unsigned pass_inputs = kVerifyUnionInputs<Inputs>;
    gate_up_union_expert<Format, TopK, kVerifyUnionGeometry<Inputs>.gate_columns, pass_inputs, (Inputs > pass_inputs)>(
        args, entry.expert, mask);
}

template <packed::MatrixFormat Format, unsigned DownColumns, unsigned Inputs, bool CanStageCuda,
          class Assignments, class Store>
__device__ __forceinline__ void project_grouped_down(Args args, unsigned expert, unsigned col, unsigned live,
                                                    unsigned lane, Assignments assignments, Store store) {
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    extern __shared__ unsigned packed_tiles[];
    const cuda_body::UnionWeightTile<Format, DownColumns, DownColumns, CanStageCuda> tile{
        args.matrices[expert].down, col, 0U, live, args.intermediate, lane,
        assignments.size() > Inputs, packed_tiles,
        static_cast<unsigned>(cuda_union_warp_words<Format>(args.intermediate, DownColumns))};
#endif
    for (;;) {
        unsigned taken[Inputs];
        const unsigned count = assignments.take(taken);
        if (count == 0U) break;
        const std::uint16_t* inputs[Inputs];
#pragma unroll
        for (unsigned n = 0; n < Inputs; ++n) {
            inputs[n] = args.activation + std::size_t{n < count ? taken[n] : 0U} * args.intermediate;
        }
        float projected[Inputs][DownColumns];
#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
        tile.dot(inputs, count, lane, projected);
#else
        dot_inputs<Format, DownColumns>(args.matrices[expert].down, col, 0U, live, inputs, count,
                                        args.intermediate, lane, projected);
#endif
        if (lane == 0U) {
#pragma unroll
            for (unsigned n = 0; n < Inputs; ++n) {
                if (n >= count) break;
                store(taken[n], projected[n]);
            }
        }
    }
}

template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows, unsigned DownColumns, unsigned Inputs,
          bool CanStageCuda = true, unsigned Words>
__device__ __forceinline__ void down_union_expert(Args args, const unsigned* route_ids, const float* route_weights,
                                                 float (&terms)[MaxRows][DownColumns][TopK], unsigned expert,
                                                 unsigned col, unsigned live, unsigned lane, unsigned (&mask)[Words]) {
    project_grouped_down<Format, DownColumns, Inputs, CanStageCuda>(
        args, expert, col, live, lane, MaskAssignments<Words>{mask},
        [&](unsigned assignment, const float (&projected)[DownColumns]) {
            const unsigned row = assignment / TopK, slot = assignment % TopK;
            const auto* ids = route_ids + row * TopK;
            unsigned rank = 0;
#pragma unroll
            for (unsigned i = 0; i < TopK; ++i) rank += ids[i] < expert || (ids[i] == expert && i < slot);
#pragma unroll
            for (unsigned i = 0; i < DownColumns; ++i) {
                terms[row][i][rank] = combine::weighted_bf16<false>(route_weights[assignment], projected[i]);
            }
        });
}

#if defined(__HIPCC__)
template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows, unsigned Words>
__device__ __forceinline__ void down_hip_whole_expert(
    Args args, const unsigned* ids, const float* weights, float (&terms)[MaxRows][1][TopK],
    unsigned expert, unsigned col, const unsigned (&mask)[Words]) {
    const HipExpertRows<TopK, MaxRows> routed{mask};
    // A combined launch wrote the same activation for duplicate slots.
    // Ballot the representative slot before the K loop can mask off lanes.
    const unsigned first = routed.slots == 0U ? 0U
        : static_cast<unsigned>(__ffs(static_cast<int>(routed.slots))) - 1U;
    constexpr unsigned slot_bits = std::bit_width(TopK - 1U);
    std::array<unsigned, slot_bits> slot_planes{};
#pragma unroll
    for (unsigned bit = 0; bit < slot_bits; ++bit)
        slot_planes[bit] = wave_ballot(((first >> bit) & 1U) != 0U);
    const auto input = [&](unsigned row) {
        unsigned slot = 0U;
#pragma unroll
        for (unsigned bit = 0; bit < slot_bits; ++bit) slot |= ((slot_planes[bit] >> row) & 1U) << bit;
        return args.activation + std::size_t{row * TopK + slot} * args.intermediate;
    };
    __shared__ float partial[MaxRows][kThreads];
    project_hip_whole_expert<Format>(args.matrices[expert].down, col, args.intermediate, routed, partial, input,
        [&](unsigned row, unsigned slots, float sum) {
            for (; slots != 0U; slots &= slots - 1U) {
                const unsigned slot = static_cast<unsigned>(__ffs(static_cast<int>(slots))) - 1U;
                const auto* row_ids = ids + row * TopK;
                unsigned rank = 0U;
#pragma unroll
                for (unsigned i = 0; i < TopK; ++i) rank += row_ids[i] < expert || (row_ids[i] == expert && i < slot);
                terms[row][0][rank] = combine::weighted_bf16<false>(weights[row * TopK + slot], sum);
            }
        });
}
#endif

template <unsigned TopK, unsigned MaxRows, unsigned DownColumns>
__device__ __forceinline__ void store_union_row(Args args, const float (&terms)[MaxRows][DownColumns][TopK],
                                               unsigned row, unsigned col, unsigned live) {
    float* output = args.output + row_offsets<TopK>(row, args.hidden, args.intermediate).output;
#pragma unroll
    for (unsigned i = 0; i < DownColumns; ++i) {
        if (i >= live) break;
        float result = 0.0F;
#pragma unroll
        for (unsigned slot = 0; slot < TopK; ++slot) result = __fadd_rn(result, terms[row][i][slot]);
        output[col + i] = combine::rounded_bf16<false>(result);
    }
}

// down_combine over the expert union of `rows` <= MaxRows routed rows: one CTA owns DownColumns hidden columns of every
// row. Its warps take the union groups in turn and stream each expert's columns once for all assignments that selected
// it; lane 0 stores each assignment's weighted term at the rank down_combine gives it (ascending expert, slot on ties).
// Thread r then adds row r's terms in that order and stores the combined value: every live row's output equals the rows
// launch (and the one-row launch) bit for bit. Rows that are not live, or route an invalid id, are not stored.
template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows, unsigned DownColumns,
          bool ShortExpertTiles = false, bool WholeExpert = false>
__device__ __forceinline__ void down_union_body(Args args, unsigned rows, const exec::StepBlock* step) {
    static_assert(MaxRows <= kWarp);
    using Plan = UnionPlan<TopK, MaxRows>;
    __shared__ Plan plan;
    __shared__ float terms[MaxRows][DownColumns][TopK];
    union_clear(plan, args.experts);
    union_load(plan, args, rows);
    __syncthreads();
    union_live(plan, rows, step);
    __syncthreads();
    union_mark(plan, rows, args.experts);
    __syncthreads();
    const unsigned col = blockIdx.x * DownColumns;
    const unsigned live = args.hidden - col;
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned groups = union_groups(plan, args.experts);
    for (unsigned g = threadIdx.x / kWarp; g < groups; g += kWarps) {
        const unsigned expert = union_expert(plan, g);
        unsigned mask[Plan::kAssignmentWords];
#pragma unroll
        for (unsigned w = 0; w < Plan::kAssignmentWords; ++w) {
            const unsigned a = w * kWarp + lane;
            mask[w] = wave_ballot(a < rows * TopK && union_member(plan, a, args.experts) && plan.ids[a] == expert);
        }
#if defined(__HIPCC__)
        if constexpr (WholeExpert) {
            down_hip_whole_expert<Format>(args, plan.ids, plan.weights, terms, expert, col, mask);
        } else
#endif
        {
            if constexpr (ShortExpertTiles && kUnionInputs<MaxRows> > 2U) {
                if (union_assignment_count(mask) <= 2U) {
                    down_union_expert<Format, TopK, MaxRows, DownColumns, 2U, false>(
                        args, plan.ids, plan.weights, terms, expert, col, live, lane, mask);
                    continue;
                }
            }
            // A short row tile typically fits in one pass. Replayed duplicate
            // slots can still take more passes without reserving packed staging.
            down_union_expert<Format, TopK, MaxRows, DownColumns, kUnionInputs<MaxRows>, !ShortExpertTiles>(
                args, plan.ids, plan.weights, terms, expert, col, live, lane, mask);
        }
    }
    __syncthreads();
    const unsigned row = threadIdx.x;
    if (row >= rows || (plan.live >> row & 1U) == 0U) return;
#pragma unroll
    for (unsigned slot = 0; slot < TopK; ++slot) {
        if (plan.ids[row * TopK + slot] >= args.experts) return;
    }
    store_union_row<TopK>(args, terms, row, col, live);
}

template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows,
          unsigned DownColumns = kUnionGeometry<MaxRows>.down_columns, class Entry = EntryComplete>
__global__ __launch_bounds__(kThreads) void down_union(Args args, unsigned rows, const exec::StepBlock* step) {
    enter<Entry>();
    down_union_body<Format, TopK, MaxRows, DownColumns>(args, rows, step);
}

#if defined(__HIPCC__)
template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows>
__global__ __launch_bounds__(kThreads, 12U) void down_whole_expert(Args args, unsigned rows) {
    down_union_body<Format, TopK, MaxRows, 1U, false, true>(args, rows, nullptr);
}
#endif

template <packed::MatrixFormat Format, unsigned TopK, unsigned Inputs>
__global__ __launch_bounds__(kThreads)
void down_verify_union(Args args, unsigned rows, const verify_union::Plan* plan) {
    constexpr unsigned columns = kVerifyUnionGeometry<Inputs>.down_columns;
    __shared__ float terms[Inputs][columns][TopK];
    __shared__ unsigned ids[Inputs * TopK];
    __shared__ float weights[Inputs * TopK];
    for (unsigned a = threadIdx.x; a < rows * TopK; a += kThreads) {
        ids[a] = args.ids[a];
        weights[a] = args.weights[a];
    }
    __syncthreads();
    const unsigned col = blockIdx.x * columns;
    const unsigned live = args.hidden - col;
    const unsigned lane = threadIdx.x % kWarp;
    for (unsigned g = threadIdx.x / kWarp; g < plan->header.count; g += kWarps) {
        const auto& entry = plan->entries[g];
        unsigned mask[(Inputs * TopK + 31U) / 32U];
        verify_union::assignment_mask<TopK, Inputs>(entry, mask);
        constexpr unsigned pass_inputs = kVerifyUnionInputs<Inputs>;
        down_union_expert<Format, TopK, Inputs, columns, pass_inputs, (Inputs > pass_inputs)>(
            args, ids, weights, terms, entry.expert, col, live, lane, mask);
    }
    __syncthreads();
    const unsigned row = threadIdx.x;
    if (row >= rows || (args.failure && args.failure[row] != 0U)) return;
#pragma unroll
    for (unsigned slot = 0; slot < TopK; ++slot) {
        if (ids[row * TopK + slot] >= args.experts) return;
    }
    store_union_row<TopK>(args, terms, row, col, live);
}
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

template <packed::MatrixFormat Format, unsigned TopK, unsigned DownColumns = kDownColumns, class Entry = EntryComplete,
          class... Tail>
#if defined(__HIPCC__)
__global__ __launch_bounds__(kThreads, kSingleRowMinWavesPerEu<Format>)
#else
__global__ __launch_bounds__(kThreads)
#endif
void down_combine(Args args, Tail... tail) {
    enter<Entry>();
    down_combine_row<Format, TopK, DownColumns>(args, tail...);
}

#if defined(__HIPCC__)
template <packed::MatrixFormat Format, unsigned TopK, unsigned DownColumns = kDownColumns>
__global__ __launch_bounds__(kThreads, kMinWavesPerEu) void down_combine_rows(Args args) {
    down_combine_row<Format, TopK, DownColumns, true>(args);
}

template <unsigned TopK>
inline constexpr unsigned kPairedDownThreads = kPairedDownGroups * TopK * kWarp;

template <packed::MatrixFormat Format, unsigned TopK, class... Tail>
__global__ __launch_bounds__(kPairedDownThreads<TopK>, kSingleRowMinWavesPerEu<Format>)
void down_combine_paired(Args args, unsigned stage_stride, Tail... tail) {
    down_combine_ranked<Format, TopK, kDownColumns, false, true>(args, StableExpertRank{}, stage_stride, tail...);
}

// Pending native qualification of the alternate schedules, use the same compiled kernels for NVFP4/MXFP8 at
// every per-row batch width. The different tail-ahead and union bodies can propagate different NaN bits.
template <packed::MatrixFormat Format>
inline constexpr bool kHipReferenceRows =
    Format == packed::MatrixFormat::nvfp4 || Format == packed::MatrixFormat::mxfp8;

inline bool hip_whole_expert_selected() {
    static const bool enabled = envcfg::flag("STRIX_MOE_R1_WHOLE_EXPERT", false, EnvFlagMatch::exact);
    return enabled;
}

inline void record_hip_rows_decline() {
    static const bool recorded = [] {
        profile::record_decline({"STRIX_MOE_R1_WHOLE_EXPERT", "0", "one-row-kernels",
                                 profile::DeclineOrigin::backend, {},
                                 "HIP microscaled R1 alternate multi-row schedules lack bitwise identity on non-finite rows"},
                                std::cerr);
        return true;
    }();
    (void)recorded;
}

struct HipRowsDeviceKey {
    std::array<char, sizeof(hipDeviceProp_t::gcnArchName)> arch{};
    unsigned multiprocessors = 0U;
    std::size_t shared_per_block = 0U;
};

inline const HipRowsDeviceKey& rows_device_key(int device) {
    static std::array<std::once_flag, r1_rows_tiles::ordinals> once;
    static std::array<HipRowsDeviceKey, r1_rows_tiles::ordinals> keys{};
    const auto index = static_cast<std::size_t>(device);
    std::call_once(once[index], [device, index] {
        hipDeviceProp_t properties{};
        if (hipGetDeviceProperties(&properties, device) != hipSuccess || properties.multiProcessorCount <= 0) return;
        for (std::size_t i = 0U; i + 1U < sizeof(properties.gcnArchName) && properties.gcnArchName[i] != '\0'; ++i) {
            keys[index].arch[i] = properties.gcnArchName[i];
        }
        keys[index].multiprocessors = static_cast<unsigned>(properties.multiProcessorCount);
        keys[index].shared_per_block = properties.sharedMemPerBlock;
    });
    return keys[index];
}

// The measured tile budget for a launch's format, bank and row count. The device key
// (architecture and multiprocessor count) is read once per device.
inline std::uint64_t current_rows_cache_bytes(packed::MatrixFormat format, const Args& args, unsigned top_k,
                                              unsigned rows) {
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= r1_rows_tiles::ordinals) return 0U;
    const auto tables = r1_rows_tiles::binding_tables({r1_rows_tiles::Runtime::hip, device});
    if (tables.empty()) return 0U;
    const auto& key = rows_device_key(device);
    return r1_rows_tiles::gate_up_cache_bytes(tables, std::string_view{key.arch.data()}, key.multiprocessors, format,
                                              args.experts, args.hidden, args.intermediate, top_k, rows);
}

inline bool paired_down_selected() {
    // Default-on candidate for the integrated decode measurement.
    static const bool on = strix::envcfg::flag("STRIX_MOE_R1_DOWN_PAIR", true, strix::EnvFlagMatch::exact);
    if (!on) return false;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= r1_rows_tiles::ordinals) return false;
    const std::string_view arch{rows_device_key(device).arch.data()};
    return arch == "gfx1151" || arch.starts_with("gfx1151:");
}

// The paired candidate keeps each expert's K order and the stable combine, while
// doubling the weight rows in flight per expert and sharing its last activation span.
template <packed::MatrixFormat Format, unsigned TopK, class... Tail>
inline hipError_t enqueue_down_combine(const Args& args, hipStream_t stream, unsigned rows, Tail... tail) {
    constexpr bool kTail = sizeof...(Tail) != 0U;
    if constexpr (TopK <= kPairedDownMaxTopK && !kTablePacked<Format>) {
        const unsigned blocks = down_blocks(args.hidden, kPairedDownColumns);
        constexpr auto threads = kPairedDownThreads<TopK>;
        if ((rows == 1U || kHipReferenceRows<Format>) &&
            grid_launchable(blocks, rows, threads, kHipGridLimits) && paired_down_selected()) {
            const auto address = reinterpret_cast<std::uintptr_t>(args.activation);
            // A nonzero staging stride requires a chunk-aligned width. Every row then has the same alignment.
            const unsigned stride =
                address % alignof(CodeChunk) == 0U ? paired_down_stage_stride<Format>(args.intermediate) : 0U;
            const auto bytes = std::size_t{stride} * TopK * sizeof(std::uint16_t);
            down_combine_paired<Format, TopK, Tail...><<<dim3(blocks, rows), threads, bytes, stream>>>(
                args, stride, tail...);
            return hipGetLastError();
        }
    }
    const auto grid = dim3(down_blocks(args.hidden, kDownColumns), rows);
    if constexpr (kTail || kHipReferenceRows<Format>) {
        down_combine<Format, TopK, kDownColumns, EntryComplete, Tail...><<<grid, kThreads, 0, stream>>>(args, tail...);
    } else if (rows == 1U) {
        down_combine<Format, TopK><<<grid, kThreads, 0, stream>>>(args);
    } else {
        down_combine_rows<Format, TopK><<<grid, kThreads, 0, stream>>>(args);
    }
    return hipGetLastError();
}

// The HIP gate-up launch of launch() and launch_tail(): every HIP gate_up / gate_up_rows launch passes
// staged_input_bytes(hidden) of dynamic LDS (the CTA stages its input row there).
template <packed::MatrixFormat Format, unsigned TopK>
inline hipError_t enqueue_gate_up(const Args& args, hipStream_t stream, unsigned rows) {
    const unsigned columns = gate_blocks(args.intermediate, kGateColumns);
    const unsigned staged = staged_input_bytes<Format>(args.hidden);
    if constexpr (!kHipReferenceRows<Format>) {
        if (rows > 1U) {
            const auto budget = current_rows_cache_bytes(Format, args, TopK, rows);
            const auto order = gate_up_rows_order<Format>(args.intermediate, args.hidden, rows, TopK,
                                                         kGateColumns, budget);
            if (rows_order_launchable(order, kThreads, kBackendGridLimits)) {
                gate_up_rows<Format, TopK><<<order.units * order.blocks, kThreads, staged, stream>>>(args, order);
                return hipGetLastError();
            }
        }
    }
    // Each CTA reads exactly one (row, slot) or returns on its failure/invalid route.
    gate_up<Format, TopK><<<dim3(columns, rows * TopK), kThreads, staged, stream>>>(args);
    return hipGetLastError();
}
#endif

} // namespace detail

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Individual nodes use the same packed kernels and geometry as the combined
// launch. The caller orders gate-up before the down projection.
template <packed::MatrixFormat Format, unsigned TopK, class Entry = EntryComplete>
inline cudaError_t launch_gate_up(const Args& args, cudaStream_t stream, unsigned rows = 1U) {
    if (!fits_cuda_plain_rows<Format, TopK>(args, rows, Grids::gate)) return cudaErrorInvalidValue;
    const auto shape = gate_up_launch(args.intermediate, rows, TopK);
    if constexpr (std::is_same_v<Entry, EntryComplete>) {
        return cuda_core::resident_tail::launch_variants(
            detail::gate_up<Format, TopK, detail::kGateColumns, EntryComplete>,
            detail::gate_up<Format, TopK, detail::kGateColumns, EntryPdl>,
            shape.template grid<dim3>(), shape.template block<dim3>(), shape.shared_bytes, stream, args);
    } else {
        detail::gate_up<Format, TopK, detail::kGateColumns, Entry><<<shape.template grid<dim3>(), shape.template block<dim3>(), shape.shared_bytes, stream>>>(args);
        return cudaGetLastError();
    }
}

template <packed::MatrixFormat Format, unsigned TopK, class Entry = EntryComplete>
inline cudaError_t launch_down_combine(const Args& args, cudaStream_t stream, unsigned rows = 1U) {
    if (!fits_cuda_plain_rows<Format, TopK>(args, rows, Grids::down)) return cudaErrorInvalidValue;
    const auto shape = down_combine_launch(args.hidden, rows);
    if constexpr (std::is_same_v<Entry, EntryComplete>) {
        return cuda_core::resident_tail::launch_variants(
            detail::down_combine<Format, TopK, detail::kDownColumns, EntryComplete>,
            detail::down_combine<Format, TopK, detail::kDownColumns, EntryPdl>,
            shape.template grid<dim3>(), shape.template block<dim3>(), shape.shared_bytes, stream, args);
    } else {
        detail::down_combine<Format, TopK, detail::kDownColumns, Entry><<<shape.template grid<dim3>(), shape.template block<dim3>(), shape.shared_bytes, stream>>>(args);
        return cudaGetLastError();
    }
}

// down_combine with a tail (r1_tail.hpp) that consumes the stored combined row inside the same launch.
template <packed::MatrixFormat Format, unsigned TopK, class Entry = EntryComplete, class Tail>
inline cudaError_t launch_down_combine_tail(const Args& args, const Tail& tail, cudaStream_t stream,
                                            unsigned rows = 1U) {
    if (!fits_rows<Format, TopK>(args, rows, kBackendGridLimits, Grids::down) || !admits_tail(args, tail, rows, TopK))
        return cudaErrorInvalidValue;
    const auto shape = down_combine_launch(args.hidden, rows);
    if constexpr (std::is_same_v<Entry, EntryComplete>) {
        return cuda_core::resident_tail::launch_variants(
            detail::down_combine<Format, TopK, detail::kDownColumns, EntryComplete, Tail>,
            detail::down_combine<Format, TopK, detail::kDownColumns, EntryPdl, Tail>,
            shape.template grid<dim3>(), shape.template block<dim3>(), shape.shared_bytes, stream, args, tail);
    } else {
        detail::down_combine<Format, TopK, detail::kDownColumns, Entry, Tail><<<shape.template grid<dim3>(), shape.template block<dim3>(), shape.shared_bytes, stream>>>(args, tail);
        return cudaGetLastError();
    }
}

// gate_up that routes its rows itself (r1_route::Inline): no checked route launch runs before it, and the route it
// publishes is the one down_combine reads.
template <packed::MatrixFormat Format, unsigned TopK, class Entry = EntryComplete, class Route>
inline cudaError_t launch_gate_up_routed(const Args& args, const Route& route, cudaStream_t stream,
                                         unsigned rows = 1U) {
    if (!fits_rows<Format, TopK>(args, rows, kBackendGridLimits, Grids::gate) || !admits_route<TopK>(args, route, rows))
        return cudaErrorInvalidValue;
    const auto shape = gate_up_launch(args.intermediate, rows, TopK);
    if constexpr (std::is_same_v<Entry, EntryComplete>) {
        return cuda_core::resident_tail::launch_variants(
            detail::gate_up<Format, TopK, detail::kGateColumns, EntryComplete, Route>,
            detail::gate_up<Format, TopK, detail::kGateColumns, EntryPdl, Route>,
            shape.template grid<dim3>(), shape.template block<dim3>(), shape.shared_bytes, stream, args, route);
    } else {
        detail::gate_up<Format, TopK, detail::kGateColumns, Entry, Route><<<shape.template grid<dim3>(), shape.template block<dim3>(), shape.shared_bytes, stream>>>(args, route);
        return cudaGetLastError();
    }
}

// Expert-union rows launches (decode verify windows): gate_up / down_combine of `rows` <= MaxRows routed rows that read
// each distinct expert once. step: optional step block; rows it marks invalid take no part. The gate grid has one
// group per possible distinct expert (r1_route::union_groups); groups past the union exit at once.
template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows, class Entry = EntryComplete>
inline cudaError_t launch_gate_up_union(const Args& args, unsigned rows, cudaStream_t stream,
                                        const exec::StepBlock* step = nullptr) {
    if (!fits_union<Format, TopK, MaxRows>(args, rows, kBackendGridLimits, Grids::gate)) return cudaErrorInvalidValue;
    constexpr auto geometry = kUnionGeometry<MaxRows>;
    const auto columns = gate_blocks(args.intermediate, geometry.gate_columns);
    const auto groups = r1_route::union_groups(rows, TopK, args.experts);
    const unsigned staged = cuda_union_stage_bytes<Format>(args.hidden, 2U * geometry.gate_columns);
    if constexpr (std::is_same_v<Entry, EntryComplete>) {
        return cuda_core::resident_tail::launch_variants(
            detail::gate_up_union<Format, TopK, MaxRows, geometry.gate_columns, EntryComplete>,
            detail::gate_up_union<Format, TopK, MaxRows, geometry.gate_columns, EntryPdl>,
            dim3(columns, groups), detail::kThreads, staged, stream, args, rows, step);
    } else {
        detail::gate_up_union<Format, TopK, MaxRows, geometry.gate_columns, Entry><<<dim3(columns, groups), detail::kThreads, staged, stream>>>(args, rows, step);
        return cudaGetLastError();
    }
}

template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows, class Entry = EntryComplete, class Route>
inline cudaError_t launch_gate_up_union_routed(const Args& args, const Route& route, unsigned rows,
                                               cudaStream_t stream, const exec::StepBlock* step = nullptr) {
    if (!fits_union<Format, TopK, MaxRows>(args, rows, kBackendGridLimits, Grids::gate) ||
        !admits_route<TopK>(args, route, rows))
        return cudaErrorInvalidValue;
    constexpr auto geometry = kUnionGeometry<MaxRows>;
    const auto columns = gate_blocks(args.intermediate, geometry.gate_columns);
    const auto groups = r1_route::union_groups(rows, TopK, args.experts);
    const unsigned staged = cuda_union_stage_bytes<Format>(args.hidden, 2U * geometry.gate_columns);
    if constexpr (std::is_same_v<Entry, EntryComplete>) {
        return cuda_core::resident_tail::launch_variants(
            detail::gate_up_union<Format, TopK, MaxRows, geometry.gate_columns, EntryComplete, Route>,
            detail::gate_up_union<Format, TopK, MaxRows, geometry.gate_columns, EntryPdl, Route>,
            dim3(columns, groups), detail::kThreads, staged, stream, args, rows, step, route);
    } else {
        detail::gate_up_union<Format, TopK, MaxRows, geometry.gate_columns, Entry, Route><<<dim3(columns, groups), detail::kThreads, staged, stream>>>(args, rows, step, route);
        return cudaGetLastError();
    }
}

template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows, class Entry = EntryComplete>
inline cudaError_t launch_down_union(const Args& args, unsigned rows, cudaStream_t stream,
                                     const exec::StepBlock* step = nullptr) {
    if (!fits_union<Format, TopK, MaxRows>(args, rows, kBackendGridLimits, Grids::down)) return cudaErrorInvalidValue;
    constexpr auto geometry = kUnionGeometry<MaxRows>;
    const auto blocks = down_blocks(args.hidden, geometry.down_columns);
    const unsigned staged = cuda_union_stage_bytes<Format>(args.intermediate, geometry.down_columns);
    if constexpr (std::is_same_v<Entry, EntryComplete>) {
        return cuda_core::resident_tail::launch_variants(
            detail::down_union<Format, TopK, MaxRows, geometry.down_columns, EntryComplete>,
            detail::down_union<Format, TopK, MaxRows, geometry.down_columns, EntryPdl>,
            blocks, detail::kThreads, staged, stream, args, rows, step);
    } else {
        detail::down_union<Format, TopK, MaxRows, geometry.down_columns, Entry><<<blocks, detail::kThreads, staged, stream>>>(args, rows, step);
        return cudaGetLastError();
    }
}

#if defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
namespace detail {

// Descriptor-bound verify launches (rows 1..16 of a step block): the rows launch of the decode kernels above. One CTA
// per routed assignment (gate_up) or per row (down_combine) runs the decode body with the decode geometry, so every
// verify row is the decode row bit for bit; a row that is not valid in the step block takes no part (nothing stored).
// An earlier form looped each slot's distinct experts serially inside one CTA with one column per warp; it cost
// 2.4x (2 rows) / 5.3x (4 rows) the decode visit, the rows launch 3.1x at 4 rows (sw_drafter6-STATE).
template <packed::MatrixFormat Format, unsigned TopK>
__global__ __launch_bounds__(kThreads) void gate_up_step(StepArgs args, bool overlap) {
    cuda_core::resident_tail::enter_if(overlap);
    if (!exec::step_row_valid(*args.step, blockIdx.y / TopK)) return;
    gate_up_assignment<Format, TopK, kGateColumns>(args.batch, blockIdx.y, blockIdx.x);
}

template <packed::MatrixFormat Format, unsigned TopK>
__global__ __launch_bounds__(kThreads) void down_combine_step(StepArgs args, bool overlap) {
    cuda_core::resident_tail::enter_if(overlap);
    if (!exec::step_row_valid(*args.step, blockIdx.y)) return;
    down_combine_row<Format, TopK, kDownColumns>(args.batch);
}

}  // namespace detail

template <unsigned Rows, packed::MatrixFormat Format, unsigned TopK, bool GateUp>
inline cudaError_t enqueue_step(const StepArgs& args, cudaStream_t stream) {
    static_assert(Rows <= 16U && session::is_step_replay_width(Rows));
    const auto& a = args.batch;
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t);
    // Each step node submits one grid and checks that one.
    const bool grid_ok = GateUp ? gate_grid_launchable(a.intermediate, Rows, TopK, detail::kGateColumns, detail::kThreads,
                                                    kBackendGridLimits)
                             : down_grid_launchable(a.hidden, Rows, detail::kDownColumns, detail::kThreads,
                                                    kBackendGridLimits);
    if (!args.step || !fits<Format, TopK>(a) || a.intermediate > limit / Rows / TopK || !grid_ok)
        return cudaErrorInvalidValue;
    StepArgs request = args;
    request.batch.stream_weights = serve::resident_tail_overlap_enabled();
    if constexpr (GateUp) {
        const auto shape = gate_up_launch(a.intermediate, Rows, TopK);
        return cuda_core::resident_tail::launch_step(detail::gate_up_step<Format, TopK>,
            shape.template grid<dim3>(), shape.template block<dim3>(), shape.shared_bytes, stream, request);
    } else {
        const auto shape = down_combine_launch(a.hidden, Rows);
        return cuda_core::resident_tail::launch_step(detail::down_combine_step<Format, TopK>,
            shape.template grid<dim3>(), shape.template block<dim3>(), shape.shared_bytes, stream, request);
    }
}
#endif
#endif

#if defined(__HIPCC__)
// Only the combined entry can reuse one activation for all duplicate
// slots. The independent down launch accepts caller-owned activation rows.
template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows>
inline hipError_t enqueue_hip_whole_expert(const Args& args, unsigned rows, hipStream_t stream) {
    static const bool reported = [rows] {
        std::fprintf(stderr, "strix-r1-whole-expert/v1 format=%s rows=%u capacity=%u\n",
                     Format == packed::MatrixFormat::nvfp4 ? "nvfp4" : "mxfp8", rows, MaxRows);
        return true;
    }();
    (void)reported;
    const unsigned groups = r1_route::union_groups(rows, TopK, args.experts);
    const unsigned gate = gate_blocks(args.intermediate, 1U);
    detail::gate_up_whole_expert<Format, TopK, MaxRows><<<dim3(gate, groups), detail::kThreads, 0U, stream>>>(
        args, rows);
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    detail::down_whole_expert<Format, TopK, MaxRows><<<args.hidden, detail::kThreads, 0U, stream>>>(args, rows);
    return hipGetLastError();
}

template <packed::MatrixFormat Format, unsigned TopK>
inline std::optional<hipError_t> try_launch_hip_whole_expert(const Args& args, unsigned rows, hipStream_t stream,
                                                          bool selected) {
    if constexpr (TopK <= 256U / kMaxLaunchRows &&
                  (Format == packed::MatrixFormat::nvfp4 || Format == packed::MatrixFormat::mxfp8)) {
        const unsigned capacity = hip_whole_expert_capacity(selected, rows);
        if (capacity != 0U && fits_union<Format, TopK, kMaxLaunchRows>(
                args, rows, kHipGridLimits, Grids::both, Geometry{1U, 1U})) {
            if (capacity == 4U) return enqueue_hip_whole_expert<Format, TopK, 4U>(args, rows, stream);
            if (capacity == 8U) return enqueue_hip_whole_expert<Format, TopK, 8U>(args, rows, stream);
            return enqueue_hip_whole_expert<Format, TopK, kMaxLaunchRows>(args, rows, stream);
        }
    }
    return std::nullopt;
}

// Expert-union rows launches on HIP (the CUDA forms above): gate_up / down_combine of `rows` <= MaxRows routed rows
// (row_offsets layout, checked route) with one CTA group per distinct expert; every output equals the rows launch bit
// for bit. Opt-in forms, not the served default: the HIP dot_inputs re-reads each expert per input from cache.
template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows>
inline hipError_t launch_gate_up_union(const Args& args, unsigned rows, hipStream_t stream,
                                       const exec::StepBlock* step = nullptr) {
    if (!fits_union<Format, TopK, MaxRows>(args, rows, kBackendGridLimits, Grids::gate)) return hipErrorInvalidValue;
    constexpr auto geometry = kUnionGeometry<MaxRows>;
    const auto columns = gate_blocks(args.intermediate, geometry.gate_columns);
    const auto groups = r1_route::union_groups(rows, TopK, args.experts);
    const unsigned staged = union_stage_bytes<Format, kUnionInputs<MaxRows>>(args.hidden);
    detail::gate_up_union<Format, TopK, MaxRows, geometry.gate_columns>
        <<<dim3(columns, groups), detail::kThreads, staged, stream>>>(args, rows, step);
    return hipGetLastError();
}

template <packed::MatrixFormat Format, unsigned TopK, unsigned MaxRows>
inline hipError_t launch_down_union(const Args& args, unsigned rows, hipStream_t stream,
                                    const exec::StepBlock* step = nullptr) {
    if (!fits_union<Format, TopK, MaxRows>(args, rows, kBackendGridLimits, Grids::down)) return hipErrorInvalidValue;
    constexpr auto geometry = kUnionGeometry<MaxRows>;
    const auto blocks = down_blocks(args.hidden, geometry.down_columns);
    detail::down_union<Format, TopK, MaxRows, geometry.down_columns>
        <<<blocks, detail::kThreads, 0, stream>>>(args, rows, step);
    return hipGetLastError();
}
#endif

// Read once per process. HIP's measured plan defaults on. CUDA is opt-in pending the device identity and timing gates.
inline bool expert_union_selected() {
#if defined(__HIPCC__)
    constexpr bool default_on = true;
#else
    constexpr bool default_on = false;
#endif
    static const bool on = strix::envcfg::flag("STRIX_MOE_R1_UNION", default_on, strix::EnvFlagMatch::exact);
    return on;
}

// Read once per process. Wide eager groups require a separate device receipt.
inline bool wide_rows_selected() {
    static const bool on = strix::envcfg::flag("STRIX_MOE_R1_WIDE_ROWS", false, strix::EnvFlagMatch::exact);
    return on;
}

// The checked verify route and the activation workspace stay live on this stream through both projections.
// A width-specialized body reuses a weight stream across all participating rows.
#if defined(__HIPCC__)
using VerifyUnionError = hipError_t;
using VerifyUnionStream = hipStream_t;
inline constexpr auto kVerifyUnionSuccess = hipSuccess;
inline constexpr auto kVerifyUnionInvalid = hipErrorInvalidValue;
inline VerifyUnionError verify_union_last_error() { return hipGetLastError(); }
#else
using VerifyUnionError = cudaError_t;
using VerifyUnionStream = cudaStream_t;
inline constexpr auto kVerifyUnionSuccess = cudaSuccess;
inline constexpr auto kVerifyUnionInvalid = cudaErrorInvalidValue;
inline VerifyUnionError verify_union_last_error() { return cudaGetLastError(); }
#endif

template <packed::MatrixFormat Format, unsigned TopK, unsigned Inputs>
inline VerifyUnionError enqueue_verify_union(const Args& args, unsigned rows, verify_union::Plan* plan,
                                             VerifyUnionStream stream) {
    if (!plan || !fits_verify_union<Format, TopK, Inputs>(args, rows, kBackendGridLimits)) return kVerifyUnionInvalid;
    constexpr auto geometry = kVerifyUnionGeometry<Inputs>;
    constexpr unsigned threads = detail::kThreads;
    constexpr unsigned planner_threads = ((verify_union::max_rows * TopK + detail::kWarp - 1U) / detail::kWarp) * detail::kWarp;
    detail::build_verify_union<TopK><<<1U, planner_threads, 0U, stream>>>(args, rows, plan);
    if (const auto status = verify_union_last_error(); status != kVerifyUnionSuccess) return status;
    const auto groups = rows * TopK;
    const auto blocks = gate_blocks(args.intermediate, geometry.gate_columns);
    unsigned gate_stage = 0U, down_stage = 0U;
#if defined(__HIPCC__)
    gate_stage = union_stage_bytes<Format, kVerifyUnionInputs<Inputs>>(args.hidden);
#elif defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    if constexpr (Inputs > kVerifyUnionInputs<Inputs>) {
        gate_stage = cuda_union_stage_bytes<Format>(args.hidden, 2U * geometry.gate_columns);
        down_stage = cuda_union_stage_bytes<Format>(args.intermediate, geometry.down_columns);
    }
#endif
    detail::gate_up_verify_union<Format, TopK, Inputs><<<dim3(blocks, groups), threads, gate_stage, stream>>>(args, plan);
    if (const auto status = verify_union_last_error(); status != kVerifyUnionSuccess) return status;
    detail::down_verify_union<Format, TopK, Inputs>
        <<<down_blocks(args.hidden, geometry.down_columns), threads, down_stage, stream>>>(args, rows, plan);
    return verify_union_last_error();
}

template <packed::MatrixFormat Format, unsigned TopK>
inline VerifyUnionError launch_verify_union(const Args& args, VerifyUnionStream stream, unsigned rows,
                                            verify_union::Plan* plan) {
    if (rows <= 2U) return enqueue_verify_union<Format, TopK, 2U>(args, rows, plan, stream);
    if (rows <= 4U) return enqueue_verify_union<Format, TopK, 4U>(args, rows, plan, stream);
    return enqueue_verify_union<Format, TopK, 8U>(args, rows, plan, stream);
}

// Decode plan for 1 .. kMaxLaunchRows routed rows (one gate_up and one down_combine launch), or up to kWideLaunchRows with the opt-in. The caller admits a wave32
// HIP device or CUDA sm_80+, supplies prevalidated weights and a checked route for every row, and an activation scratch
// of rows * TopK * intermediate elements.
template <packed::MatrixFormat Format, unsigned TopK>
#if defined(__HIPCC__)
inline hipError_t launch(const Args& source, hipStream_t stream, unsigned rows = 1U,
                         bool expert_union = expert_union_selected(), bool wide_rows = false) {
    Args args = source;
    [[maybe_unused]] constexpr auto success = hipSuccess;
    constexpr auto invalid = hipErrorInvalidValue;
#else
inline cudaError_t launch(const Args& source, cudaStream_t stream, unsigned rows = 1U,
                          bool expert_union = expert_union_selected(), bool wide_rows = false) {
    Args args = source;
    constexpr auto success = cudaSuccess;
    constexpr auto invalid = cudaErrorInvalidValue;
#endif
    const auto row_limit = wide_rows ? kWideLaunchRows : kMaxLaunchRows;
    if (!fits_rows<Format, TopK>(args, rows, kBackendGridLimits, Grids::both, row_limit)) return invalid;

#if defined(__HIPCC__)
    if constexpr (detail::kHipReferenceRows<Format>) {
        const bool whole_expert = detail::hip_whole_expert_selected();
        if constexpr (TopK <= 256U / kMaxLaunchRows) {
            if (const auto status = try_launch_hip_whole_expert<Format, TopK>(args, rows, stream, whole_expert))
                return *status;
        }
        if (rows > 1U && !whole_expert) detail::record_hip_rows_decline();
    }
#endif

    // Both downs read the same activation layout. Select the capacity and format policy in this plan for either backend.
    bool union_gate = false;
    args.stream_weights = serve::resident_tail_overlap_enabled();
#if defined(__HIPCC__) || defined(STRIX_MOE_R1_CUDA_PACKED_DOT)
    if constexpr (TopK <= 256U / kMaxLaunchRows
#if defined(__HIPCC__)
                  && !detail::kHipReferenceRows<Format>
#endif
    ) {
        const auto try_union = [&]<unsigned Capacity>() {
            constexpr auto grids = kUnionDown<Format> ? Grids::both : Grids::gate;
            if (!fits_union<Format, TopK, Capacity>(args, rows, kBackendGridLimits, grids)) return success;
            union_gate = true;
            if (const auto status = launch_gate_up_union<Format, TopK, Capacity>(args, rows, stream); status != success)
                return status;
            if constexpr (kUnionDown<Format>) return launch_down_union<Format, TopK, Capacity>(args, rows, stream);
            else return success;  // one return per instantiation (MSVC C4702 under /WX)
        };
        const unsigned capacity = decode_union_capacity(expert_union, rows, wide_rows);
        auto status = success;
        if (capacity == 8U) status = try_union.template operator()<8U>();
        if (capacity == kMaxLaunchRows) status = try_union.template operator()<kMaxLaunchRows>();
        if constexpr (TopK <= 256U / kWideLaunchRows) {
            if (capacity == kWideLaunchRows) status = try_union.template operator()<kWideLaunchRows>();
        }
        if (status != success || (union_gate && kUnionDown<Format>)) return status;
    }
#else
    (void)expert_union;
    (void)success;
#endif
#if defined(__HIPCC__)
    if (!union_gate) {
        if (const auto status = detail::enqueue_gate_up<Format, TopK>(args, stream, rows); status != hipSuccess)
            return status;
    }
    return detail::enqueue_down_combine<Format, TopK>(args, stream, rows);
#else
    if (!union_gate) {
        if (const auto status = launch_gate_up<Format, TopK>(args, stream, rows); status != cudaSuccess)
            return status;
    }
    return launch_down_combine<Format, TopK>(args, stream, rows);
#endif
}

// The same plan with a tail folded into the down launch (r1_tail.hpp): two launches instead of two plus the tail nodes.
template <packed::MatrixFormat Format, unsigned TopK, class Tail>
#if defined(__HIPCC__)
inline hipError_t launch_tail(const Args& source, const Tail& tail, hipStream_t stream, unsigned rows = 1U) {
    Args args = source;
    if (!fits_rows<Format, TopK>(args, rows, kBackendGridLimits) || !admits_tail(args, tail, rows, TopK))
        return hipErrorInvalidValue;
#else
inline cudaError_t launch_tail(const Args& source, const Tail& tail, cudaStream_t stream, unsigned rows = 1U) {
    Args args = source;
    if (!fits_rows<Format, TopK>(args, rows, kBackendGridLimits) || !admits_tail(args, tail, rows, TopK))
        return cudaErrorInvalidValue;
#endif
    args.stream_weights = serve::resident_tail_overlap_enabled();
#if defined(__HIPCC__)
    if (const auto status = detail::enqueue_gate_up<Format, TopK>(args, stream, rows); status != hipSuccess) return status;
    return detail::enqueue_down_combine<Format, TopK>(args, stream, rows, tail);
#else
    if (const auto status = launch_gate_up<Format, TopK>(args, stream, rows); status != cudaSuccess)
        return status;
    return launch_down_combine_tail<Format, TopK>(args, tail, stream, rows);
#endif
}

// Any number of routed rows (cohort decode): rows_chunk_count(rows, cap) rows launches of at most
// cap = rows_chunk_cap(scratch_rows) rows, in stream order (rows_chunk). Same kernels and per-row bits as launch() for
// any cap. The activation scratch holds scratch_rows * TopK * intermediate elements (default kMaxRows rows: the
// incumbent chunks); a caller whose scratch holds kMaxLaunchRows rows runs up to 16 rows as one launch.
template <packed::MatrixFormat Format, unsigned TopK>
#if defined(__HIPCC__)
inline hipError_t launch_rows(const Args& args, hipStream_t stream, unsigned rows, unsigned scratch_rows = kMaxRows,
                             bool expert_union = expert_union_selected(), bool wide_rows = wide_rows_selected()) {
    constexpr auto success = hipSuccess;
    constexpr auto invalid = hipErrorInvalidValue;
#else
inline cudaError_t launch_rows(const Args& args, cudaStream_t stream, unsigned rows, unsigned scratch_rows = kMaxRows,
                              bool expert_union = expert_union_selected(), bool wide_rows = wide_rows_selected()) {
    constexpr auto success = cudaSuccess;
    constexpr auto invalid = cudaErrorInvalidValue;
#endif
    const unsigned cap = rows_chunk_cap(scratch_rows, wide_rows);
    if (rows == 0U || cap == 0U) return invalid;
    return for_each_rows_chunk(rows, success, [&](unsigned first, unsigned count) {
        return launch<Format, TopK>(rows_chunk<TopK>(args, first), stream, count, expert_union, wide_rows);
    }, cap);
}
#endif

} // namespace strix::moe_core::microscaled_r1
