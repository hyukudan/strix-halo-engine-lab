#pragma once
// HIP bodies of rot-lut4-g32-v1 and rot-lut6-g32-v1 (strix/weight/formats/rot_lut_g32.hpp): one weight image, three
// evaluations, and the input pack that feeds them. 32-lane waves throughout; Bits = 4 or 6 is a template argument of
// the same bodies (the two widths differ only in the word decode and in the size of the FP16 table).
//
//   pack_a8          the hoisted input pack: every 256-block of every input row is rotated once (iu4r-h256-v1) and
//                    coded as signed A8 with one FP32 scale (core::iu4r::stage_row_block, the existing shared body).
//                    Both integer evaluations read this image; nothing rotates inside an output loop.
//   rows_valu<M>     M = 1 .. 4 input rows. One wave per output: lane l decodes word l of the tile into eight signed
//                    level bytes (lut4: the nibble is the selector of a 16-entry signed codebook, four byte selects and
//                    no sign step; lut6: two magnitude codebooks, a byte-mask pick and an in-byte sign) and takes two
//                    signed 4-byte dots per input row; two quad reductions make the eight K32 sums.
//   tile_iu8_multi<T> the tensor schedule, any row count. A workgroup of four waves covers 64 outputs x 16 T input rows
//                    (T = 1 .. 4 input tiles; more rows take more workgroups along y). The same words are decoded into
//                    the B operand of the signed 8-bit 16 x 16 x 16 tensor step, two steps per K32 group, ONCE per
//                    wave for all T input tiles: only the A operand, the two steps and the group fold repeat per input
//                    tile. Data movement is the plan of strix/weight/formats/rot_lut_tile_plan.hpp: per half tile each
//                    wave stages the stored words of its 16 output rows in its own part of the shared stage (every
//                    load reads consecutive addresses), the group stages the A8 fragments and block scales of its
//                    input rows once for its four waves, a lane decodes one K16 step and the half-wave exchange
//                    supplies the other. Elements keep the even / odd byte order of the A8 image inside a K8 word on
//                    both operands (an integer sum has no order). The group sum becomes FP32 through
//                    tile_plan::group_dot_float (exact for every possible sum).
//   Both end every group and every tile with weight::rot_lut::fold_group / fold_tile, so each output element sees the
//   same FP32 operations in the same order: rows_valu and tile_iu8_multi are bitwise equal for the same input row,
//   whatever T and whatever the row count (tests/hip_rot_lut_g32_parity_tests.hip; the host statement is
//   reference_dot_lanes == reference_tile16 == tile_plan::reference_tile_multi).
//
//   pack_f16         rotated input rows as FP16 (RNE), for the FP16 evaluation.
//   tile_f16<Waves>  large M. A workgroup of 1, 2, 4 or 8 waves covers 16 outputs x 16 * Waves input rows. Per
//                    256-block the group decodes the 16 x 16 weight fragments (16 outputs x 16 K16 steps, 16 FP16
//                    values each) once from the (tier, code) FP16 table held in LDS (512 B lut4, 2 KB lut6) into an
//                    LDS stage that every wave then reads as its B operand: one decode serves all the input tiles of
//                    the group and the K loop holds no table lookup and no scale arithmetic. Two stages alternate, so
//                    one barrier per block separates the writers of a stage from its readers. Every output element
//                    is acc = wmma(a, b, acc) over ascending K16 steps whatever Waves is (bitwise the one-wave
//                    result); the row scale multiplies the FP32 sum once. Its own numerical identity (FP16
//                    operands), not bit-equal to the integer evaluations.
//
// Targets. The packs and rows_valu run on every wave32 target (the 4-byte dot is emulated where the instruction is
// missing). tile_iu8_multi and tile_f16 need the RDNA3 / RDNA3.5 tensor instructions and fragment layout: their launchers
// return hipErrorNotSupported on any other device (tensor_schedules_refusal() gives the reason) and launch nothing,
// so launch_integer has no route beyond 4 rows there.
//
// These are operand bodies and no-model kernels (fixture and bench). A model path binds them as an operand trait of
// its existing shared family (dense rows, grouped MoE, head), it does not launch these kernels as a second family.
// Home: shared (HIP backend core).
#include "core/lds_barrier.hpp"
#include "core/lowprec_hip/rot_lut_lane.hpp"
#include "core/lowprec_hip/iu8_wmma.hpp"
#include "ops/glu/glu.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/weight/formats/rot_lut_g32.hpp"
#include "strix/weight/formats/rot_lut_tile_plan.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strix::core::rot_lut_g32 {

namespace fmt = weight::rot_lut;
namespace plan = weight::rot_lut::tile_plan;
using Float8 = float __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Bits16x16 = std::uint16_t __attribute__((ext_vector_type(16)));

// kMaxRowsValu: rows one lane-schedule launch takes. kLaneScheduleRows: the row count up to which launch_integer
// takes the lane schedule when the tensor schedule is available (a default an owner may replace with its own
// measurement; both schedules are the same identity, so the choice never changes a bit). kMaxRowsInteger: the grid
// limit of the tensor schedule.
inline constexpr unsigned kMaxRowsValu = 8U, kLaneScheduleRows = 3U, kMaxRowsInteger = 65535U, kMaxWavesF16 = 8U;

// Input pack (A8): codes[row * width / 8 + block * 32 + lane], scales[row * width / 256 + block].
struct PackA8Args {
    const float* input;                // rows x width
    iu4r_a8::ActivationWords* codes;   // rows x width / 8
    float* scales;                     // rows x width / 256
    unsigned rows, width;
};
// Input pack (A8) fused with clamped FP32 SwiGLU (ops::glu::DeclaredExp, Round::none): exact same bits as
// enqueue_swiglu_f32 followed by pack_a8, without materializing the FP32 intermediate buffer.
struct PackSwigluA8Args {
    const float* gate;                 // rows x width
    const float* up;                   // rows x width
    float limit;
    iu4r_a8::ActivationWords* codes;   // rows x width / 8
    float* scales;                     // rows x width / 256
    unsigned rows, width;
};
// Input pack (A8) from two split row halves: first[row][0 .. half_width), second[row][0 .. half_width) forming
// contiguous logical rows of width = 2 * half_width (even when half_width is not a multiple of 256).
struct PackA8HalvesArgs {
    const float* first;                // rows x half_width
    const float* second;               // rows x half_width
    iu4r_a8::ActivationWords* codes;   // rows x (2 * half_width) / 8
    float* scales;                     // rows x (2 * half_width) / 256
    unsigned rows, half_width;
};
// Input pack (FP16): rows x width rotated values.
struct PackF16Args {
    const float* input;
    std::uint16_t* output;
    unsigned rows, width;
};
// Integer evaluations. out[input * outputs + output].
template <unsigned Bits>
struct IntegerArgs {
    // outputs rows of width / 256 tiles. The tensor schedule needs the address 4-byte aligned (it loads stored words
    // as aligned words); launch_tile_iu8 refuses any other. The lane schedule reads through unaligned word loads.
    const std::uint8_t* tiles;
    const float* row_scale;                    // outputs
    fmt::DeviceTable<Bits> table;              // weight::rot_lut::device_table(header)
    const iu4r_a8::ActivationWords* codes;     // PackA8Args::codes
    const float* scales;                       // PackA8Args::scales
    float* out;
    unsigned outputs, inputs, width;
};
// FP16 evaluation. out[input * outputs + output].
struct F16Args {
    const std::uint8_t* tiles;
    const float* row_scale;
    const std::uint16_t* lut;                  // weight::rot_lut::fp16_lut(header), 16 << Bits entries
    const std::uint16_t* input;                // PackF16Args::output
    float* out;
    unsigned outputs, inputs, width;
};

using rot_lut_lane::load_word;
__device__ __forceinline__ std::uint32_t load_aligned_word(const std::uint8_t* p) {
    return load_word(static_cast<const std::uint8_t*>(__builtin_assume_aligned(p, 4)));
}
// The value the lane 16 away holds (lanes l and l ^ 16 exchange): one instruction, no shared memory.
__device__ __forceinline__ std::uint32_t other_half(std::uint32_t value) {
    std::uint32_t old;
    asm volatile("" : "=v"(old));
    return STRIX_HIP_EXCHANGE16(old, value, false, false);
}

__global__ __launch_bounds__(32) void pack_a8(PackA8Args p) {
    const unsigned row = blockIdx.y;
    const float* x = p.input + static_cast<std::size_t>(row) * p.width;
    iu4r::stage_row_block([x](unsigned k) { return x[k]; }, threadIdx.x, blockIdx.x,
                          p.codes + static_cast<std::size_t>(row) * (p.width / 8U),
                          p.scales + static_cast<std::size_t>(row) * (p.width / fmt::kTile));
}

__global__ __launch_bounds__(32) void pack_swiglu_a8(PackSwigluA8Args p) {
    const unsigned row = blockIdx.y;
    const std::size_t offset = static_cast<std::size_t>(row) * p.width;
    const float* gate = p.gate + offset;
    const float* up = p.up + offset;
    const float limit = p.limit;
    iu4r::stage_row_block(
        [gate, up, limit](unsigned k) {
            return ops::glu::swiglu<ops::glu::DeclaredExp, ops::glu::Round::none>(gate[k], up[k], limit);
        },
        threadIdx.x, blockIdx.x,
        p.codes + static_cast<std::size_t>(row) * (p.width / 8U),
        p.scales + static_cast<std::size_t>(row) * (p.width / fmt::kTile));
}

__global__ __launch_bounds__(32) void pack_a8_halves(PackA8HalvesArgs p) {
    const unsigned row = blockIdx.y;
    const unsigned half = p.half_width;
    const unsigned width = 2U * half;
    const std::size_t offset = static_cast<std::size_t>(row) * half;
    const float* first = p.first + offset;
    const float* second = p.second + offset;
    iu4r::stage_row_block(
        [first, second, half](unsigned k) { return k < half ? first[k] : second[k - half]; },
        threadIdx.x, blockIdx.x,
        p.codes + static_cast<std::size_t>(row) * (width / 8U),
        p.scales + static_cast<std::size_t>(row) * (width / fmt::kTile));
}

__global__ __launch_bounds__(32) void pack_f16(PackF16Args p) {
    const unsigned lane = threadIdx.x;
    const std::size_t at = static_cast<std::size_t>(blockIdx.y) * p.width + blockIdx.x * fmt::kTile + lane * 8U;
    float x[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) x[j] = p.input[at + j];
    iu4r::rotate256_lane8(x, lane);
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) p.output[at + j] = __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(x[j]));
}

inline constexpr unsigned kRowsValuAhead = rot_lut_lane::kAhead;

// M = 1 .. kMaxRowsValu (8): grid = outputs, one wave each. A single weight decode serves all M rows.
template <unsigned Bits, unsigned M, unsigned Ahead = kRowsValuAhead>
__global__ __launch_bounds__(32) void rows_valu(IntegerArgs<Bits> p) {
    static_assert(M >= 1U && M <= kMaxRowsValu);
    using S = fmt::Storage<Bits>;
    const unsigned lane = threadIdx.x, output = blockIdx.x;
    const unsigned blocks = p.width / fmt::kTile;
    const std::uint8_t* row = p.tiles + static_cast<std::size_t>(output) * S::row_bytes(p.width);
    const float row_scale = rot_lut_lane::load_scale(p.row_scale + output);
    struct InputTile {
        rot_lut_lane::TileWords<Bits> weights;
        iu4r_a8::ActivationWords codes[M];
        float scales[M];
    };
    float acc[M]{};
    rot_lut_lane::pipeline<Ahead>(blocks,
        [&](unsigned b) {
            InputTile data;
            data.weights = rot_lut_lane::load_tile<Bits, (Ahead > 1U)>(row + static_cast<std::size_t>(b) * S::tile_bytes, lane);
#pragma unroll
            for (unsigned m = 0; m < M; ++m) {
                const auto at = static_cast<std::size_t>(m) * blocks + b;
                data.codes[m] = p.codes[at * 32U + lane];
                data.scales[m] = rot_lut_lane::load_scale(p.scales + at);
            }
            return data;
        },
        [&](unsigned, const InputTile& data) {
            const auto tile = rot_lut_lane::decode_tile(data.weights, lane, p.table);
#pragma unroll
            for (unsigned m = 0; m < M; ++m) {
                acc[m] = fmt::fold_tile(rot_lut_lane::tile_dot(tile, data.codes[m]), row_scale, data.scales[m], acc[m]);
            }
        });
    if (lane == 0U) {
#pragma unroll
        for (unsigned m = 0; m < M; ++m) p.out[static_cast<std::size_t>(m) * p.outputs + output] = acc[m];
    }
}

// The tensor schedule: grid = (outputs / 64, inputs / (16 TM)), rounded up, four waves each. Thread, lane and stage
// maps: strix/weight/formats/rot_lut_tile_plan.hpp. Wave v carries outputs n0 + 16 v + l % 16 (B); input tile t carries
// inputs m0 + 16 t + l % 16 (A) and element e of its accumulator is input m0 + 16 t + l / 16 + 2 e.
// Rows outside the matrix: an output row beyond the last reads the wave's last row inside the matrix (row 0 for a
// wave wholly outside). Out-of-range inputs reuse row zero. An element of the integer product depends on
// its own output and input row only and an integer sum cannot fault, so what those lanes compute reaches no stored
// element (the stores skip them). All 32 lanes reach both WMMA steps.
// Stage use. The weight stage of a wave is written and read by that wave only, in program order, so it needs no
// barrier. The activation stage and the block scales are written by the whole group: one barrier separates their
// writers from the readers of the phase and one the readers from the writers of the next phase.
template <unsigned Bits, unsigned TM>
__global__ __launch_bounds__(128) void tile_iu8_multi(IntegerArgs<Bits> p) {
    static_assert(TM >= 1U && TM <= plan::kMaxInputTiles);
    using S = fmt::Storage<Bits>;
    constexpr unsigned kRows = 16U * TM;
    __shared__ std::uint32_t low[plan::kWaves][plan::kWaveOutputs][plan::kPhaseLowWords];
    __shared__ std::uint32_t high[plan::kWaves][plan::kWaveOutputs][Bits == 6U ? plan::kPhaseHighWords : 1U];
    __shared__ iu8_wmma::Fragment activation[kRows][plan::kPhaseFragments];
    __shared__ float activation_scale[kRows];
    const unsigned thread = threadIdx.x, wave = thread / 32U, lane = thread % 32U;
    const unsigned lane_column = lane % 16U, lane_row = lane / 16U;
    const bool upper = plan::lane_step(lane) != 0U;
    const unsigned first_output = blockIdx.x * plan::kOutputs + wave * plan::kWaveOutputs, output = first_output + lane_column;
    const unsigned first_input = blockIdx.y * kRows;
    const unsigned blocks = p.width / fmt::kTile;
    const bool wave_live = first_output < p.outputs, has_output = output < p.outputs;
    const unsigned last_row = wave_live ? (p.outputs - 1U - first_output < 15U ? p.outputs - 1U - first_output : 15U) : 0U;
    // launch_tile_iu8 admits only widths whose 15 rows of bytes fit 32 bits: the offset of a row of the wave is one
    // 32-bit product.
    const auto row_bytes = static_cast<std::uint32_t>(S::row_bytes(p.width));
    const auto row_offset = [last_row, row_bytes](unsigned r) { return (r < last_row ? r : last_row) * row_bytes; };
    const std::uint8_t* wave_rows = p.tiles + static_cast<std::size_t>(wave_live ? first_output : 0U) * row_bytes;
    const std::uint32_t own_row = row_offset(lane_column);
    const float row_scale = p.row_scale[plan::row_or_zero(output, p.outputs)];
    Float8 acc[TM];
#pragma unroll
    for (unsigned t = 0; t < TM; ++t) acc[t] = Float8{};
    for (unsigned block = 0; block < blocks; ++block) {
        const std::uint8_t* tiles = wave_rows + static_cast<std::size_t>(block) * S::tile_bytes;
        const std::uint32_t tiers = load_aligned_word(tiles + own_row + S::tier_offset);
        Float8 tile_sum[TM];
#pragma unroll
        for (unsigned t = 0; t < TM; ++t) tile_sum[t] = Float8{};
        // One loop body for the two phases and one for the four K32 groups of a phase: unrolled, the live vector
        // registers of the T accumulators and of several decoded groups add up and the occupancy falls.
#pragma unroll 1
        for (unsigned phase = 0; phase < plan::kPhases; ++phase) {
            // Keep the staging indices local to this phase. Hoisted swizzled addresses
            // otherwise occupy registers across every WMMA in the K loop.
            unsigned slot_thread = thread;
            asm volatile("" : "+v"(slot_thread));
            const unsigned slot_lane = slot_thread % 32U;
#pragma unroll
            for (unsigned i = 0; i < plan::kLowLoads; ++i) {
                const plan::WeightSlot at = plan::low_load(slot_lane, i);
                low[wave][at.row][plan::low_slot(at.row, at.word)] =
                    load_aligned_word(tiles + row_offset(at.row) + phase * (4U * plan::kPhaseLowWords) + 4U * at.word);
            }
            if constexpr (Bits == 6U) {
#pragma unroll
                for (unsigned i = 0; i < plan::kHighLoads; ++i) {
                    const plan::WeightSlot at = plan::high_load(slot_lane, i);
                    high[wave][at.row][plan::high_slot(at.row, at.word)] = load_aligned_word(tiles + row_offset(at.row) + S::low_bytes +
                                                                    phase * (4U * plan::kPhaseHighWords) + 4U * at.word);
                }
            }
#pragma unroll
            for (unsigned i = 0; i < TM; ++i) {
                const plan::FragmentSlot at = plan::fragment_load(slot_thread, i);
                const unsigned m = first_input + at.row;
                const auto* source = p.codes + static_cast<std::size_t>(plan::row_or_zero(m, p.inputs)) * (p.width / 8U) + block * 32U +
                                     phase * plan::kPhaseLowWords + 2U * at.fragment;
                iu8_wmma::Fragment fragment;
                __builtin_memcpy(&fragment, source, sizeof(fragment));  // two K8 words: even, odd, even, odd
                activation[at.row][plan::fragment_slot(at.row, at.fragment)] = fragment;
            }
            if (phase == 0U && thread < kRows) {
                const unsigned m = first_input + thread;
                activation_scale[thread] = p.scales[static_cast<std::size_t>(plan::row_or_zero(m, p.inputs)) * blocks + block];
            }
            lds_barrier();
#pragma unroll 1
            for (unsigned g = 0; g < plan::kPhaseGroups; ++g) {
                // This lane's K16 step of the group (lanes 0 .. 15 the first, 16 .. 31 the second), then the other
                // one from the lane 16 away: every K8 word of the wave's 16 outputs is decoded once.
                const unsigned slot = plan::low_slot(lane_column, plan::lane_low_word(lane, g));
                const std::uint32_t words[2] = {low[wave][lane_column][slot], low[wave][lane_column][slot + 1U]};
                std::uint32_t pair[1] = {0U};
                if constexpr (Bits == 6U)
                    pair[0] = high[wave][lane_column][plan::high_slot(lane_column, plan::lane_high_word(lane, g))];
                const fmt::LevelWords w0 = fmt::decode_group_word(words, pair, 0U, p.table);
                const fmt::LevelWords w1 = fmt::decode_group_word(words, pair, 1U, p.table);
                const std::uint32_t own[4] = {w0.even, w0.odd, w1.even, w1.odd};
                iu8_wmma::Fragment b0, b1;
#pragma unroll
                for (unsigned i = 0; i < 4U; ++i) {
                    b0[i] = __builtin_bit_cast(int, own[i]);
                    b1[i] = __builtin_bit_cast(int, other_half(own[i]));
                }
                // RDNA 3/3.5 WMMA requires identical A and B in lanes l and l+16. Restore the upper
                // lanes' K order in place, keeping only the two fragments live across the exchange.
                if (upper) {
#pragma unroll
                    for (unsigned i = 0; i < 4U; ++i) {
                        int x = b0[i], y = b1[i];
                        STRIX_HIP_RDNA3_ASM(asm volatile("v_swap_b32 %0, %1" : "+v"(x), "+v"(y)));
                        b0[i] = x;
                        b1[i] = y;
                    }
                }
                const float tier = fmt::tier_value((tiers >> (4U * (phase * plan::kPhaseGroups + g))) & 15U);
#pragma unroll
                for (unsigned t = 0; t < TM; ++t) {
                    const unsigned row = 16U * t + lane_column;
                    const auto a0 = activation[row][plan::fragment_slot(row, 2U * g)];
                    const auto a1 = activation[row][plan::fragment_slot(row, 2U * g + 1U)];
                    iu8_wmma::Accumulator sum = iu8_wmma::signed_k16(a0, b0, iu8_wmma::Accumulator{});
                    sum = iu8_wmma::signed_k16(a1, b1, sum);
#pragma unroll
                    for (unsigned e = 0; e < 8U; ++e) tile_sum[t][e] = plan::fold_group_exact(tier, sum[e], tile_sum[t][e]);
                }
            }
            if (phase + 1U == plan::kPhases) {
#pragma unroll
                for (unsigned t = 0; t < TM; ++t) {
#pragma unroll
                    for (unsigned e = 0; e < 8U; ++e)
                        acc[t][e] = fmt::fold_tile(tile_sum[t][e], row_scale, activation_scale[16U * t + lane_row + 2U * e], acc[t][e]);
                }
            }
            lds_barrier();
        }
    }
    if (!has_output) return;
#pragma unroll
    for (unsigned t = 0; t < TM; ++t) {
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) {
            const unsigned m = first_input + 16U * t + lane_row + 2U * e;
            if (m < p.inputs) p.out[static_cast<std::size_t>(m) * p.outputs + output] = acc[t][e];
        }
    }
}

// The B fragment of one output and one K16 step of a tile: 16 FP16 values in ascending K, each one table read at
// tier << Bits | code. lut is the table in LDS.
template <unsigned Bits>
__device__ __forceinline__ Bits16x16 f16_fragment(const std::uint8_t* tile, unsigned step, const std::uint16_t* lut) {
    using S = fmt::Storage<Bits>;
    const std::uint32_t base = ((load_word(tile + S::tier_offset) >> (4U * (step / 2U))) & 15U) << Bits;
    const std::uint32_t w0 = load_word(tile + step * 8U), w1 = load_word(tile + step * 8U + 4U);
    std::uint32_t high = 0U;  // lut6: half-words 2 step and 2 step + 1 of the high plane
    if constexpr (Bits == 6U) high = load_word(tile + S::low_bytes + step * 4U);
    Bits16x16 b;
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) {
        b[j] = lut[base | ((w0 >> (4U * j)) & 15U) | (((high >> (2U * j)) & 3U) << 4U)];
        b[8U + j] = lut[base | ((w1 >> (4U * j)) & 15U) | (((high >> (16U + 2U * j)) & 3U) << 4U)];
    }
    return b;
}

// Large M: grid = (outputs / 16, inputs / (16 Waves)), rounded up, Waves waves each. Wave v of a group carries the
// input tile blockIdx.y * Waves + v; lanes and accumulator elements as in tile_iu8, operand elements in ascending K.
template <unsigned Bits, unsigned Waves>
__global__ __launch_bounds__(32 * Waves) void tile_f16(F16Args p) {
    static_assert(Waves == 1U || Waves == 2U || Waves == 4U || Waves == 8U);
    using S = fmt::Storage<Bits>;
    constexpr unsigned kThreads = 32U * Waves, kEntries = fmt::kTiers << Bits, kFragments = 256U;  // 16 outputs x 16 steps
    // The table is copied kThreads entries at a time: it must be a whole number of such rounds.
    static_assert(kEntries >= kThreads && kEntries % kThreads == 0U);
    __shared__ std::uint16_t lut[kEntries];
    __shared__ Bits16x16 stage[2][kFragments];  // [block parity][step * 16 + output column]
    const unsigned thread = threadIdx.x, lane = thread % 32U, wave = thread / 32U;
    const unsigned lane_column = lane % 16U, lane_row = lane / 16U;
#pragma unroll
    for (unsigned i = 0; i < kEntries / kThreads; ++i) lut[i * kThreads + thread] = p.lut[i * kThreads + thread];
    lds_barrier();
    const unsigned input_tile = blockIdx.y * Waves + wave;
    const unsigned output = blockIdx.x * 16U + lane_column, input = input_tile * 16U + lane_column;
    const unsigned first_input = input_tile * 16U + lane_row;
    const bool has_output = output < p.outputs, has_input = input < p.inputs;
    // Rows outside the matrix read row 0 (always present); their sums are never stored.
    const std::uint16_t* x = p.input + static_cast<std::size_t>(has_input ? input : 0U) * p.width;
    const unsigned blocks = p.width / fmt::kTile;
    Float8 acc{};
    for (unsigned block = 0; block < blocks; ++block) {
        Bits16x16* fragments = stage[block % 2U];
        // Decode: fragment f = step * 16 + column, kFragments / kThreads per thread. The readers of this stage (two
        // blocks ago) all passed the barrier of the previous block, so it is free to overwrite.
        const auto decode = [&](unsigned i) {
            const unsigned f = i * kThreads + thread, row = blockIdx.x * 16U + f % 16U;
            const std::uint8_t* tile = p.tiles + static_cast<std::size_t>(row < p.outputs ? row : 0U) * S::row_bytes(p.width) +
                                       static_cast<std::size_t>(block) * S::tile_bytes;
            fragments[f] = f16_fragment<Bits>(tile, f / 16U, lut);
        };
        if constexpr (kFragments / kThreads <= 2U) {
#pragma unroll
            for (unsigned i = 0; i < kFragments / kThreads; ++i) decode(i);
        } else {  // 4 or 8 fragments per thread: a rolled loop keeps the registers of one fragment
#pragma nounroll
            for (unsigned i = 0; i < kFragments / kThreads; ++i) decode(i);
        }
        lds_barrier();
        const std::uint16_t* block_input = x + static_cast<std::size_t>(block) * fmt::kTile;
#pragma unroll 4
        for (unsigned step = 0; step < 16U; ++step) {
            Bits16x16 a;
            __builtin_memcpy(&a, block_input + step * 16U, sizeof(a));
            acc = STRIX_HIP_WMMA_F16(__builtin_bit_cast(Half16, a), __builtin_bit_cast(Half16, fragments[step * 16U + lane_column]), acc);
        }
    }
    if (!has_output) return;
    const float row_scale = p.row_scale[output];
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) {
        const unsigned m = first_input + 2U * e;
        if (m < p.inputs) p.out[static_cast<std::size_t>(m) * p.outputs + output] = acc[e] * row_scale;
    }
}

constexpr bool shape_admitted(unsigned outputs, unsigned inputs, unsigned width) {
    return outputs != 0U && inputs != 0U && fmt::admits(width) && outputs <= 65535U * 16U && inputs <= 65535U;
}

// Why the current device cannot run the tensor schedules (tile_iu8, tile_f16), or empty when it can. The answer comes
// from the device the process runs on, not from the build (one binary carries code for several architectures): the
// same per-device record the launch macros consult, so a query costs no device call after the first.
inline std::string_view tensor_schedules_refusal() { return hip::arch::detail::current_device_caps().rdna3_refusal; }
inline bool tensor_schedules_available() { return tensor_schedules_refusal().empty(); }

inline hipError_t launch_pack_a8(const PackA8Args& p, hipStream_t stream) {
    if (!shape_admitted(1U, p.rows, p.width)) return hipErrorInvalidValue;
    STRIX_HIP_LAUNCH_GGL(Wave32, pack_a8, dim3(p.width / fmt::kTile, p.rows), dim3(32U), 0U, stream, p);
    return hipGetLastError();
}
inline hipError_t launch_pack_swiglu_a8(const PackSwigluA8Args& p, hipStream_t stream) {
    if (!shape_admitted(1U, p.rows, p.width)) return hipErrorInvalidValue;
    STRIX_HIP_LAUNCH_GGL(Wave32, pack_swiglu_a8, dim3(p.width / fmt::kTile, p.rows), dim3(32U), 0U, stream, p);
    return hipGetLastError();
}
inline hipError_t launch_pack_a8_halves(const PackA8HalvesArgs& p, hipStream_t stream) {
    if (p.half_width == 0U || p.half_width > (~0U / 2U)) return hipErrorInvalidValue;
    const unsigned width = 2U * p.half_width;
    if (!shape_admitted(1U, p.rows, width)) return hipErrorInvalidValue;
    STRIX_HIP_LAUNCH_GGL(Wave32, pack_a8_halves, dim3(width / fmt::kTile, p.rows), dim3(32U), 0U, stream, p);
    return hipGetLastError();
}
inline hipError_t launch_pack_f16(const PackF16Args& p, hipStream_t stream) {
    if (!shape_admitted(1U, p.rows, p.width)) return hipErrorInvalidValue;
    STRIX_HIP_LAUNCH_GGL(Wave32, pack_f16, dim3(p.width / fmt::kTile, p.rows), dim3(32U), 0U, stream, p);
    return hipGetLastError();
}
// The lane schedule for exactly p.inputs = 1 .. kMaxRowsValu (8) rows. Ahead selects the tile load-ahead depth
// for M <= 4 (2 = default); M = 5 .. 8 cap load-ahead to 1 to keep VGPR occupancy high with zero spills.
template <unsigned Bits, unsigned Ahead = kRowsValuAhead>
inline hipError_t launch_rows_valu(const IntegerArgs<Bits>& p, hipStream_t stream) {
    if (!shape_admitted(p.outputs, p.inputs, p.width) || p.inputs > kMaxRowsValu) return hipErrorInvalidValue;
    if constexpr (Ahead > 1U) {
        if ((reinterpret_cast<std::uintptr_t>(p.tiles) & 3U) != 0U) return launch_rows_valu<Bits, 1U>(p, stream);
    }
    switch (p.inputs) {
    case 1U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<Bits, 1U, Ahead>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    case 2U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<Bits, 2U, Ahead>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    case 3U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<Bits, 3U, Ahead>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    case 4U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<Bits, 4U, Ahead>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    case 5U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<Bits, 5U, 1U>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    case 6U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<Bits, 6U, 1U>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    case 7U: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<Bits, 7U, 1U>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    default: STRIX_HIP_LAUNCH_GGL(Wave32, (rows_valu<Bits, 8U, 1U>), dim3(p.outputs), dim3(32U), 0U, stream, p); break;
    }
    return hipGetLastError();
}
// The tensor schedule for any number of rows up to kMaxRowsInteger (the fixture also runs it at M = 1 .. 4 against the
// lane schedule): tile_plan::input_tiles(inputs) input tiles per workgroup, more workgroups along y beyond 64 rows.
// hipErrorInvalidValue for tiles that are not 4-byte aligned (the kernel loads stored words as aligned words) and for
// a width whose row offsets inside a wave do not fit 32 bits.
// hipErrorNotSupported, and no launch, on a device without the RDNA3-layout tensor instructions.
template <unsigned Bits>
inline hipError_t launch_tile_iu8(const IntegerArgs<Bits>& p, hipStream_t stream) {
    if (!shape_admitted(p.outputs, p.inputs, p.width) || p.inputs > kMaxRowsInteger) return hipErrorInvalidValue;
    if ((reinterpret_cast<std::uintptr_t>(p.tiles) & 3U) != 0U) return hipErrorInvalidValue;
    if (fmt::Storage<Bits>::row_bytes(p.width) > 0x0fffffffU) return hipErrorInvalidValue;
    if (!tensor_schedules_available()) return hipErrorNotSupported;
    const dim3 grid(plan::grid_outputs(p.outputs), plan::grid_inputs(p.inputs)), group(plan::kThreads);
    switch (plan::input_tiles(p.inputs)) {
    case 1U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tile_iu8_multi<Bits, 1U>), grid, group, 0U, stream, p); break;
    case 2U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tile_iu8_multi<Bits, 2U>), grid, group, 0U, stream, p); break;
    case 3U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tile_iu8_multi<Bits, 3U>), grid, group, 0U, stream, p); break;
    default: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tile_iu8_multi<Bits, 4U>), grid, group, 0U, stream, p); break;
    }
    return hipGetLastError();
}
// One identity, the schedule follows the row count: up to lane_rows rows (at most kMaxRowsValu) the lane schedule,
// above it the tensor schedule. Where the tensor schedule is not supported, up to kMaxRowsValu rows take the lane
// schedule and more return hipErrorNotSupported (the caller splits them into launches of at most kMaxRowsValu rows).
template <unsigned Bits>
inline hipError_t launch_integer(const IntegerArgs<Bits>& p, hipStream_t stream, unsigned lane_rows = kLaneScheduleRows) {
    if (p.inputs > kMaxRowsInteger) return hipErrorInvalidValue;
    const unsigned limit = !tensor_schedules_available() || lane_rows > kMaxRowsValu ? kMaxRowsValu : lane_rows;
    return p.inputs <= limit ? launch_rows_valu(p, stream) : launch_tile_iu8(p, stream);
}

// Waves of a tile_f16 group for a row count: the smallest of 1, 2, 4, 8 that holds every input tile, 8 beyond that.
constexpr unsigned f16_waves(unsigned inputs) noexcept {
    const unsigned tiles = (inputs + 15U) / 16U;
    return tiles <= 1U ? 1U : tiles <= 2U ? 2U : tiles <= 4U ? 4U : kMaxWavesF16;
}
// waves = 0 chooses f16_waves(p.inputs); the result does not depend on it. hipErrorNotSupported, and no launch, on a
// device without the RDNA3-layout tensor instructions.
template <unsigned Bits>
inline hipError_t launch_tile_f16(const F16Args& p, hipStream_t stream, unsigned waves = 0U) {
    if (!shape_admitted(p.outputs, p.inputs, p.width)) return hipErrorInvalidValue;
    if (!tensor_schedules_available()) return hipErrorNotSupported;
    if (waves == 0U) waves = f16_waves(p.inputs);
    const dim3 grid((p.outputs + 15U) / 16U, (p.inputs + 16U * waves - 1U) / (16U * waves));
    switch (waves) {
    case 1U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tile_f16<Bits, 1U>), grid, dim3(32U), 0U, stream, p); break;
    case 2U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tile_f16<Bits, 2U>), grid, dim3(64U), 0U, stream, p); break;
    case 4U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tile_f16<Bits, 4U>), grid, dim3(128U), 0U, stream, p); break;
    case 8U: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (tile_f16<Bits, 8U>), grid, dim3(256U), 0U, stream, p); break;
    default: return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

}  // namespace strix::core::rot_lut_g32
