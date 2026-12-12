#pragma once
// Operands a bound rot-lut matrix needs around the evaluations of core/lowprec_hip/rot_lut4_g32_kernels.hpp when an
// existing family (vocabulary head, routed experts, dense rows) launches it on rows it already owns:
//   stage_rows<Input>   pack_a8 for rows addressed one pointer each (BF16 or FP32), same codes and scales;
//   routed_valu<Bits>   the M = 1 lane schedule of rows_valu with the output row, the row scale and the level table
//                       selected by a device-side route (one wave per output and slot), same FP32 steps and order;
//   routed_glu_valu<Bits>  gate and up of one output and slot in one wave (two routed_valu chains over one read of the
//                       activation words) followed by the routed family's activation (routed_glu below), so the plain
//                       step writes its activated [gate | up] slots in one launch instead of three;
//   The shared rot_lut_lane load, decode and tile_dot also serve the grouped MoE kernels.
//   routed_accumulate   the weighted, slot-ordered sum of the routed down results (routed_accumulate_step: one
//                       uncontracted step of it, shared with the grouped trait);
//   scatter_rows        a batched result written back to rows that are not consecutive in memory.
// No model, no registry: strix/hip_rot_lut_binding.hpp (src/hip_rot_lut_binding.hip) launches them. Every kernel is a
// template, so this header can sit in a translation unit beside the one that instantiates the evaluations.
// Home: shared (HIP backend core).
#include "core/lowprec_hip/rot_lut_lane.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/weight/formats/rot_lut_g32.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strix::core::rot_lut_bound {

namespace fmt = weight::rot_lut;

inline constexpr unsigned kMaxBoundRows = 64U;  // rows of one bound launch (tile_iu8_multi: 64 rows per workgroup)
inline constexpr unsigned kBoundTableWords = 8U;  // level table words of one expert (four used at 4 bits)

static_assert(sizeof(iu4r_a8::ActivationWords) == 2U * sizeof(std::uint32_t) &&
              alignof(iu4r_a8::ActivationWords) == alignof(std::uint32_t));
static_assert(sizeof(fmt::Lut4Table) == 4U * sizeof(std::uint32_t) &&
              sizeof(fmt::Lut6Table) == kBoundTableWords * sizeof(std::uint32_t));

struct StageRowsArgs {
    const void* row[kMaxBoundRows];
    iu4r_a8::ActivationWords* codes;  // rows x width / 8
    float* scales;                    // rows x width / 256
    unsigned width;
};
// Grid (width / 256, rows), one wave each: block b of row r, rotated and coded as pack_a8 does.
template <class Input>
__global__ __launch_bounds__(32) void stage_rows(StageRowsArgs p) {
    const unsigned r = blockIdx.y;
    const auto* x = static_cast<const Input*>(p.row[r]);
    iu4r::stage_row_block(
        [x](unsigned k) {
            if constexpr (sizeof(Input) == 2U) return __builtin_bit_cast(float, static_cast<std::uint32_t>(x[k]) << 16U);
            else return x[k];
        },
        threadIdx.x, blockIdx.x, p.codes + static_cast<std::size_t>(r) * (p.width / 8U),
        p.scales + static_cast<std::size_t>(r) * (p.width / fmt::kTile));
}

inline constexpr unsigned kValuAhead = rot_lut_lane::kAhead;

struct RoutedArgs {
    const std::uint8_t* tiles;               // experts x expert_rows rows
    const float* row_scale;                  // experts x expert_rows
    const std::uint32_t* tables;             // experts x kBoundTableWords
    const std::uint32_t* routes;             // slots
    const iu4r_a8::ActivationWords* codes;   // slot s reads codes + s * code_stride (0: one input row for every slot)
    const float* scales;                     // slot s reads scales + s * scale_stride
    float* out;                              // slot s writes out + s * out_stride
    std::size_t out_stride;
    unsigned expert_rows, experts, width, code_stride, scale_stride;
};
// Grid (expert_rows, slots), one wave each. A route outside the bank reads expert 0 (the family's own route check
// reports it; nothing is read out of bounds). Ahead > 1 issues that many tile loads before decoding the first; the
// memory subsystem pipelines them while the wave applies the previous group.  Ahead = 1 is the original schedule.
template <unsigned Bits, unsigned Ahead = kValuAhead>
__global__ __launch_bounds__(32) void routed_valu(RoutedArgs p) {
    using S = fmt::Storage<Bits>;
    const unsigned lane = threadIdx.x, output = blockIdx.x, slot = blockIdx.y;
    const std::uint32_t route = p.routes[slot];
    const std::uint32_t expert = route < p.experts ? route : 0U;
    fmt::DeviceTable<Bits> table;
    __builtin_memcpy(&table, p.tables + static_cast<std::size_t>(expert) * kBoundTableWords, sizeof(table));
    const std::size_t matrix_row = static_cast<std::size_t>(expert) * p.expert_rows + output;
    const std::uint8_t* row = p.tiles + matrix_row * S::row_bytes(p.width);
    const float row_scale = rot_lut_lane::load_scale(p.row_scale + matrix_row);
    const iu4r_a8::ActivationWords* codes = p.codes + static_cast<std::size_t>(slot) * p.code_stride;
    const float* scales = p.scales + static_cast<std::size_t>(slot) * p.scale_stride;
    const unsigned blocks = p.width / fmt::kTile;
    struct InputTile {
        rot_lut_lane::TileWords<Bits> weights;
        iu4r_a8::ActivationWords codes;
        float scale;
    };
    float acc = 0.0F;
    rot_lut_lane::pipeline<Ahead>(blocks,
        [&](unsigned b) {
            return InputTile{rot_lut_lane::load_tile<Bits, (Ahead > 1U)>(row + static_cast<std::size_t>(b) * S::tile_bytes, lane),
                             codes[b * 32U + lane], rot_lut_lane::load_scale(scales + b)};
        },
        [&](unsigned, const InputTile& data) {
            const auto tile = rot_lut_lane::decode_tile(data.weights, lane, table);
            acc = fmt::fold_tile(rot_lut_lane::tile_dot(tile, data.codes), row_scale,
                                 data.scale, acc);
        });
    if (lane == 0U) p.out[static_cast<std::size_t>(slot) * p.out_stride + output] = acc;
}

// The routed family's activation of one [gate | up] pair, (g / (1 + expf(-g))) * u: the expression of the MoE
// launcher's routed_activation_value, evaluated in the same order with no contraction. The pragma states it for every
// unit that includes this header: the binding unit compiles with -ffp-contract=off, the MoE launcher (the grouped
// trait, moe_core/hip_moe_rot_lut_rows.inc) with the HIP default, which contracts.
__device__ __forceinline__ float routed_glu(float gate, float up) {
#pragma clang fp contract(off)
    return (gate / (1.0F + expf(-gate))) * up;
}

struct RoutedGluArgs {
    const std::uint8_t* gate_tiles;          // experts x expert_rows rows (gate bank)
    const float* gate_row_scale;
    const std::uint32_t* gate_tables;        // experts x kBoundTableWords
    const std::uint8_t* up_tiles;            // the up bank, same shape and width
    const float* up_row_scale;
    const std::uint32_t* up_tables;
    const std::uint32_t* routes;             // slots
    const iu4r_a8::ActivationWords* codes;   // one input row for every slot
    const float* scales;
    const std::uint32_t* status;             // the step's route status (null: always valid)
    float* out;                              // slot s: gate / activation at out + s * out_stride, up at + expert_rows
    std::size_t out_stride;
    unsigned expert_rows, experts, width;
};
// Grid (expert_rows, slots), one wave each. Gate and up are the two routed_valu chains of this output and slot (same
// tile steps, folds and order; the activation words are read once for both). Lane 0 stores up as routed_valu does and,
// where the gate went, the activation of the pair -- or the gate itself when the step's status already reports an
// invalid route (the separate activation kernel leaves its slots untouched then). The slots hold the same bytes as
// routed_valu(gate), routed_valu(up) and the family's activation kernel in sequence.
// Ahead > 1: pre-load Ahead tiles of BOTH banks (four loads per group), scheduling barrier, then decode and apply in
// order.  Ahead = 1 is the original tile-at-a-time schedule.
template <unsigned Bits, unsigned Ahead = kValuAhead>
__global__ __launch_bounds__(32) void routed_glu_valu(RoutedGluArgs p) {
    using S = fmt::Storage<Bits>;
    const unsigned lane = threadIdx.x, output = blockIdx.x, slot = blockIdx.y;
    const std::uint32_t route = p.routes[slot];
    const std::uint32_t expert = route < p.experts ? route : 0U;
    fmt::DeviceTable<Bits> gate_table, up_table;
    __builtin_memcpy(&gate_table, p.gate_tables + static_cast<std::size_t>(expert) * kBoundTableWords, sizeof(gate_table));
    __builtin_memcpy(&up_table, p.up_tables + static_cast<std::size_t>(expert) * kBoundTableWords, sizeof(up_table));
    const std::size_t matrix_row = static_cast<std::size_t>(expert) * p.expert_rows + output;
    const std::uint8_t* gate_row = p.gate_tiles + matrix_row * S::row_bytes(p.width);
    const std::uint8_t* up_row = p.up_tiles + matrix_row * S::row_bytes(p.width);
    const float gate_scale = rot_lut_lane::load_scale(p.gate_row_scale + matrix_row);
    const float up_scale = rot_lut_lane::load_scale(p.up_row_scale + matrix_row);
    const unsigned blocks = p.width / fmt::kTile;
    float gate = 0.0F, up = 0.0F;
    struct Pair {
        rot_lut_lane::TileWords<Bits> gate, up;
        iu4r_a8::ActivationWords codes;
        float scale;
    };
    rot_lut_lane::pipeline<Ahead>(blocks,
        [&](unsigned b) {
            const std::size_t at = static_cast<std::size_t>(b) * S::tile_bytes;
            return Pair{rot_lut_lane::load_tile<Bits, (Ahead > 1U)>(gate_row + at, lane), rot_lut_lane::load_tile<Bits, (Ahead > 1U)>(up_row + at, lane),
                        p.codes[b * 32U + lane], rot_lut_lane::load_scale(p.scales + b)};
        },
        [&](unsigned, const Pair& words) {
            const auto a = words.codes;
            const float scale = words.scale;
            const auto g = rot_lut_lane::decode_tile(words.gate, lane, gate_table);
            const auto u = rot_lut_lane::decode_tile(words.up, lane, up_table);
            gate = fmt::fold_tile(rot_lut_lane::tile_dot(g, a), gate_scale, scale, gate);
            up = fmt::fold_tile(rot_lut_lane::tile_dot(u, a), up_scale, scale, up);
        });
    if (lane == 0U) {
        float* out = p.out + static_cast<std::size_t>(slot) * p.out_stride;
        const bool valid = p.status == nullptr || *p.status == 0U;
        out[output] = valid ? routed_glu(gate, up) : gate;
        out[p.expert_rows + output] = up;
    }
}

// One step of the family's accumulation chain, current + down * weight: an IEEE product, then an IEEE sum. Never a
// fused multiply-add, in any unit: a unit that contracts by default (the MoE launcher) would otherwise round the
// product and the sum once where the plain step (routed_accumulate, compiled with -ffp-contract=off) rounds twice,
// and a row would differ between its plain step and its grouped step in the last place.
__device__ __forceinline__ float routed_accumulate_step(float current, float down, float weight) {
#pragma clang fp contract(off)
    const float product = down * weight;
    return current + product;
}

// output[h] += down[s * width + h] * route_weights[s], slots in ascending order (the family's accumulation).
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void routed_accumulate(const float* down, const float* route_weights, unsigned slots,
                                                             unsigned width, float* output) {
    const unsigned h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= width) return;
    float current = output[h];
    for (unsigned s = 0; s < slots; ++s)
        current = routed_accumulate_step(current, down[static_cast<std::size_t>(s) * width + h], route_weights[s]);
    output[h] = current;
}

struct ScatterRowsArgs {
    float* row[kMaxBoundRows];
};
// Grid (outputs / 256, rows).
template <unsigned Threads>
__global__ __launch_bounds__(Threads) void scatter_rows(const float* in, ScatterRowsArgs out, unsigned outputs) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < outputs) out.row[blockIdx.y][i] = in[static_cast<std::size_t>(blockIdx.y) * outputs + i];
}

}  // namespace strix::core::rot_lut_bound
