#pragma once
// Grouped expert GEMM over row-sweep images (FAST): the expert-major plan of moe_core/expert_rows_plan.hpp (a CSR by
// expert built on the device from a device route, no host read) run on the packed-operand tile core of the f16 tile
// family (core/f16_tile_gemm.hpp gemm_packed_bf16<Binding, Sched>) with the MXFP4 row-image operand
// (core/mxfp4_rows_operand.hpp), under the grouped schedules of moe_core/grouped_microscaled.hpp (tall 256-row CTAs, narrow
// 32-row CTAs, the incumbent 128-row CTA; resolve_schedule picks one from the tile rows). Same expert bytes as the row
// sweep (core/dense_linear enqueue_expert_rows / enqueue_slot_rows), which keeps decode and verify widths.
//
// Plan (expert_rows::Tables, cap = rows per tile): tile t = expert experts[t], assignments [begins[t], begins[t] + n),
// n = min(cap, offsets[expert + 1] - begins[t]); assignment a = (rows[a] token row, slots[a] rank in the row's top-k);
// its flat slot is rows[a] * top_k + slots[a]. Two launch sides:
//   gather  (gate / up): A row r of tile t = token row rows[begins[t] + r] of a BF16 image [rows][inputs]; output row
//           = assignment begins[t] + r of [assignments][outputs] (plan order: the activation that follows is per element,
//           so it runs on plan order and feeds the scatter side contiguously);
//   scatter (down): A row r = assignment begins[t] + r of a BF16 image [assignments][inputs] (plan order); output row =
//           the flat slot of that assignment in [rows * top_k][outputs] (the combine's slot order).
// Up to two projections per launch share the plan and the A rows (gate and up of one expert). round_bf16 stores the
// BF16-rounded (RNE) FP32 sum (the sweep's BF16 store). Bits: weights exact (operand contract), A exact BF16, products
// exact; the FP32 summation order is the tile's (K16 WMMA chains), not the sweep's: FAST, not batch-invariant against
// the sweep widths (a row's bits do not depend on the other rows of its tile or on the schedule).
#include "moe_core/expert_rows_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strix::moe_core::grouped_row_image {

inline constexpr unsigned kProjectionsMax = 2U;
enum class Side : std::uint8_t { gather, scatter };

struct Plan {
    const std::uint32_t *offsets, *experts, *begins, *rows, *slots, *tile_count;
};

struct Args {
    const std::uint8_t* const* table[kProjectionsMax]{};  // per projection: device table [experts] of row images
    float* out[kProjectionsMax]{};                        // per projection: FP32 output rows (see the sides)
    const std::uint16_t* a16{};                           // BF16 operand image rows (see the sides)
    Plan plan{};
    std::size_t row_bytes{};                              // bytes of one weight row image (inputs / 32 * 17)
    unsigned inputs{}, outputs{}, top_k{}, projections{}, cap{};
    unsigned tile_bound{};    // grid bound on live tiles (expert_rows::tile_capacity of the plan)
    unsigned max_tile_rows{}, mean_tile_rows{};  // host-known bounds for the schedule choice (resolve_schedule)
    bool round_bf16{};
};

// Shape admission shared by every backend (the tile family's K stage and 128-output CTAs; descriptor grid limits).
constexpr bool fits(const Args& a, unsigned stage_k = 64U) {
    return a.projections >= 1U && a.projections <= kProjectionsMax && a.inputs >= stage_k && a.inputs % stage_k == 0U &&
           a.inputs % 32U == 0U && a.outputs >= 128U && a.outputs % 128U == 0U && a.top_k >= 1U && a.cap >= 1U &&
           a.tile_bound >= 1U && std::uint64_t{a.tile_bound} * a.projections <= 65535U &&
           a.row_bytes == std::size_t{a.inputs} / 32U * 17U;
}

// Route rule (backend-neutral): a FAST / TURBO expert launch runs the grouped tile when its experts average at least
// min_mean_rows rows; fewer rows per expert stay on the row sweep's expert tiles (core/dense_linear
// enqueue_expert_rows), as do every EXACT launch and the decode / verify widths. Measured on gfx1151 (MXFP4 2048 x 2048
// experts, top-10, gate + up + down, tile vs sweep): 2.5 rows per expert 1.05x, 10 rows 2.84x, 40 rows 4.08x, 160 rows
// 10.55x (22.2 TF/s): the tile ties at 2.5 and wins from there, so the rule starts at 4.
inline constexpr unsigned kMinMeanRows = 4U;
constexpr bool use_grouped_tile(bool fast_arithmetic, std::uint64_t slots, unsigned experts,
                                unsigned min_mean_rows = kMinMeanRows) {
    return fast_arithmetic && experts != 0U && slots >= std::uint64_t{experts} * min_mean_rows;
}

// Host reference of the row maps (tests): A row and output row of tile-row r of tile t, or false past the tile.
struct RowPair {
    std::size_t a, out;
};
constexpr bool tile_row(Side side, const std::uint32_t* offsets, const std::uint32_t* experts, const std::uint32_t* begins,
                        const std::uint32_t* rows, const std::uint32_t* slots, unsigned top_k, unsigned cap, unsigned t,
                        unsigned r, RowPair& at) {
    const unsigned begin = begins[t], left = offsets[experts[t] + 1U] - begin, n = left < cap ? left : cap;
    if (r >= n) return false;
    const unsigned a = begin + r;
    if (side == Side::gather) at = {rows[a], a};
    else at = {a, std::size_t{rows[a]} * top_k + slots[a]};
    return true;
}

}  // namespace strix::moe_core::grouped_row_image

#if defined(__HIPCC__)
#include "core/mxfp4_rows_operand.hpp"
#include "moe_core/grouped_microscaled.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::moe_core::grouped_row_image {

namespace gemm = strix::core::f16_tile_gemm;

// Output rows in plan order (gather side): row r of the tile is row `first + r`.
struct PlanStore {
    float* y;
    std::size_t first, y_row;
    bool round_bf16;
    __device__ __forceinline__ void put(unsigned, unsigned r, unsigned n, float v) const {
        y[(first + r) * y_row + n] = round_bf16 ? weight::scalar_float::bf16_round(v) : v;
    }
};

// Output rows at the flat slot of each assignment (scatter side).
struct SlotStore {
    float* y;
    const std::uint32_t *rows, *slots;  // advanced to the tile's first assignment
    std::size_t y_row;
    unsigned top_k;
    bool round_bf16;
    __device__ __forceinline__ void put(unsigned, unsigned r, unsigned n, float v) const {
        const std::size_t flat = std::size_t{rows[r]} * top_k + slots[r];
        y[flat * y_row + n] = round_bf16 ? weight::scalar_float::bf16_round(v) : v;
    }
};

template <Side S>
struct Binding {
    using Args = grouped_row_image::Args;
    using Store = std::conditional_t<S == Side::gather, PlanStore, SlotStore>;
    struct DirectTile {
        gemm::Args shape;
        Store store;
        core::Mxfp4RowsOperand weights;
    };
    struct MappedTile : DirectTile {
        gemm::MappedRows rows;
    };
    using Tile = std::conditional_t<S == Side::gather, MappedTile, DirectTile>;

    __device__ static __forceinline__ bool active(const Args& args, unsigned z) {
        return z / args.projections < *args.plan.tile_count;
    }

    __device__ static __forceinline__ Tile bind(const Args& args, unsigned z) {
        const unsigned t = z / args.projections, p = z % args.projections;
        const unsigned expert = args.plan.experts[t], begin = args.plan.begins[t];
        const unsigned left = args.plan.offsets[expert + 1U] - begin;
        gemm::Args shape{};
        shape.rows = left < args.cap ? left : args.cap;
        shape.K = args.inputs;
        shape.N = args.outputs;
        shape.a_row = args.inputs;
        const core::Mxfp4RowsOperand weights{args.table[p][expert], args.row_bytes};
        if constexpr (S == Side::gather) {
            shape.a16 = args.a16;
            Tile tile{};
            static_cast<DirectTile&>(tile) = {shape, {args.out[p], begin, args.outputs, args.round_bf16}, weights};
            tile.rows = {args.plan.rows + begin};
            return tile;
        } else {
            shape.a16 = args.a16 + std::size_t{begin} * args.inputs;
            return {shape, {args.out[p], args.plan.rows + begin, args.plan.slots + begin, args.outputs, args.top_k,
                            args.round_bf16}, weights};
        }
    }
};

// One launch over every live tile of the plan and every projection: grid x = 128-output CTAs, y = row slices of the
// chosen schedule, z = tile_bound x projections (tiles past *tile_count leave before any barrier).
template <Side S>
inline hipError_t launch(const Args& args, hipStream_t stream,
                         grouped_microscaled::Schedule requested = grouped_microscaled::Schedule::automatic) {
    namespace gm = grouped_microscaled;
    if (!fits(args) || !args.a16 || !args.plan.tile_count) return hipErrorInvalidValue;
    for (unsigned p = 0; p < args.projections; ++p)
        if (!args.table[p] || !args.out[p]) return hipErrorInvalidValue;
    const unsigned count = args.tile_bound * args.projections;
    const unsigned max_rows = args.max_tile_rows == 0U || args.max_tile_rows > args.cap ? args.cap : args.max_tile_rows;
    const bool k64 = args.inputs % gm::TallSchedule::kStageK == 0U;
    switch (gm::resolve_schedule(requested, max_rows, gm::NarrowSchedule::kRows, k64, args.mean_tile_rows)) {
    case gm::Schedule::tall:
        return gemm::gemm_packed_bf16<Binding<S>, gm::TallSchedule>(
            args, args.inputs, args.outputs, count, stream, gm::tile_row_slices(max_rows, args.cap, gm::TallSchedule::kRows));
    case gm::Schedule::narrow:
        return gemm::gemm_packed_bf16<Binding<S>, gm::NarrowSchedule>(
            args, args.inputs, args.outputs, count, stream, gm::tile_row_slices(max_rows, args.cap, gm::NarrowSchedule::kRows));
    default:
        return gemm::gemm_packed_bf16<Binding<S>>(args, args.inputs, args.outputs, count, stream,
                                                 gm::tile_row_slices(max_rows, args.cap, gemm::kBM));
    }
}

}  // namespace strix::moe_core::grouped_row_image
#endif
