#pragma once
// Tile plan of the integer tensor schedule of rot-lut4-g32-v1 / rot-lut6-g32-v1 (strix/weight/formats/rot_lut_g32.hpp):
// which thread of a workgroup moves which stored word where, how a row count maps to a grid, and the host statement of
// the whole schedule. Backend-neutral: a backend's kernel body reads these maps, so the host tests of the plan are
// tests of the data movement of that body (HIP: core/lowprec_hip/rot_lut4_g32_kernels.hpp, tile_iu8_multi).
//
// Workgroup. Four 32-lane waves cover 64 outputs x 16 T input rows, T = 1 .. 4 input tiles. Wave v owns outputs
// 16 v .. 16 v + 15 of the group; lane l of a wave carries output column l % 16 on the weight operand and input row
// l % 16 of each input tile on the activation operand, and element e of its accumulator is input row l / 16 + 2 e (the
// fragment layout of the 16 x 16 x 16 tensor step). The weights of an output are loaded and decoded once per K32 group
// for all T input tiles; only the activation operand, the two tensor steps and the group fold repeat per input tile.
//
// Phase. A 256-tile is worked in two phases of four K32 groups. Per phase:
//   weights      every wave copies the phase's 64 bytes of the low plane (lut6: and 32 bytes of the high plane) of its
//                16 output rows into its own part of the stage, one row pair (row quad) per load so that the 32 lanes
//                of a load read consecutive addresses;
//   activations  the group copies the phase's 128 A8 bytes of its 16 T input rows as eight 16-byte K16 fragments per
//                row (thread t, load i: row 16 i + t / 8, fragment t % 8), and in phase 0 the T x 16 block scales;
//   decode       a lane reads the two K8 words of ONE K16 step of its output (lanes 0 .. 15 step 0, lanes 16 .. 31
//                step 1) and decodes them; the half-wave exchange gives every lane the other step, so each word is
//                decoded once per wave instead of twice.
// The group sum is exact in int32 and exactly representable in FP32, including +0. Every output sees fold_group's fused
// multiply-add in ascending g and fold_tile in ascending tile: the integer identity of the format, for any T and any
// row count.
// Home: shared (backend-neutral plan).
#include "strix/weight/formats/rot_lut_g32.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ROT_LUT_PLAN_HD __host__ __device__ __forceinline__
#else
#define STRIX_ROT_LUT_PLAN_HD inline
#endif

namespace strix::weight::rot_lut::tile_plan {

inline constexpr unsigned kWaves = 4U, kThreads = 32U * kWaves, kWaveOutputs = 16U, kOutputs = kWaves * kWaveOutputs;
inline constexpr unsigned kMaxInputTiles = 4U, kPhases = 2U, kPhaseGroups = kGroups / kPhases;
inline constexpr unsigned kPhaseLowWords = kPhaseGroups * 4U, kPhaseHighWords = kPhaseGroups * 2U;
inline constexpr unsigned kPhaseFragments = kPhaseGroups * 2U;  // K16 steps of a phase
static_assert(kPhaseLowWords == 16U && kPhaseHighWords == 8U && kPhaseFragments * 16U == kThreads);

// Input tiles per workgroup and the grid of a launch.
constexpr unsigned input_tiles(unsigned inputs) noexcept { return std::min(kMaxInputTiles, (inputs + 15U) / 16U); }
constexpr unsigned grid_outputs(unsigned outputs) noexcept { return (outputs + kOutputs - 1U) / kOutputs; }
constexpr unsigned grid_inputs(unsigned inputs) noexcept {
    const unsigned rows = 16U * input_tiles(inputs);
    return rows == 0U ? 0U : (inputs + rows - 1U) / rows;
}
static_assert(input_tiles(1U) == 1U && input_tiles(16U) == 1U && input_tiles(17U) == 2U && input_tiles(33U) == 3U &&
              input_tiles(49U) == 4U && input_tiles(96U) == 4U && grid_inputs(64U) == 1U && grid_inputs(65U) == 2U &&
              grid_inputs(96U) == 2U && grid_inputs(33U) == 1U);

// Stage sizes of a workgroup in bytes (the kernel's shared memory).
template <unsigned Bits>
constexpr unsigned stage_bytes(unsigned input_tiles_) noexcept {
    const unsigned weights = kWaves * kWaveOutputs * (kPhaseLowWords + (Bits == 6U ? kPhaseHighWords : 0U)) * 4U;
    return weights + input_tiles_ * 16U * (kPhaseFragments * 16U + 4U);
}
static_assert(stage_bytes<4>(4U) == 12544U && stage_bytes<6>(4U) == 14592U && stage_bytes<4>(1U) == 6208U);

// Where load i of a lane (weights) or of a thread (activations) reads and writes.
struct WeightSlot {
    unsigned row, word;  // output row of the wave (0 .. 15), 32-bit word of the phase's plane
};
struct FragmentSlot {
    unsigned row, fragment;  // input row of the group (0 .. 16 T - 1), K16 step of the phase (0 .. 7)
};
inline constexpr unsigned kLowLoads = 8U, kHighLoads = 4U;
STRIX_ROT_LUT_PLAN_HD constexpr WeightSlot low_load(unsigned lane, unsigned i) noexcept { return {2U * i + lane / 16U, lane % 16U}; }
STRIX_ROT_LUT_PLAN_HD constexpr WeightSlot high_load(unsigned lane, unsigned i) noexcept { return {4U * i + lane / 8U, lane % 8U}; }
STRIX_ROT_LUT_PLAN_HD constexpr FragmentSlot fragment_load(unsigned thread, unsigned i) noexcept {
    return {16U * i + thread / 8U, thread % 8U};
}
// What a lane reads back for K32 group g of the phase (0 .. 3): the first of its two low words, its high word (the
// two half-words of those K8 words), and which K16 step of the group they are.
STRIX_ROT_LUT_PLAN_HD constexpr unsigned lane_step(unsigned lane) noexcept { return lane / 16U; }
STRIX_ROT_LUT_PLAN_HD constexpr unsigned lane_low_word(unsigned lane, unsigned g) noexcept { return 4U * g + 2U * lane_step(lane); }
STRIX_ROT_LUT_PLAN_HD constexpr unsigned lane_high_word(unsigned lane, unsigned g) noexcept { return 2U * g + lane_step(lane); }

// Physical stage indices only. Keep the low words in aligned pairs. Each of 16 lanes reads a different
// bank pair, each of 32 lanes reads a different high bank, and eight rows use eight distinct sets of
// four banks. The stores use the same involutions. The packed image and the step order never change.
STRIX_ROT_LUT_PLAN_HD constexpr unsigned low_slot(unsigned row, unsigned word) noexcept {
    return word ^ (row & 14U);
}
STRIX_ROT_LUT_PLAN_HD constexpr unsigned high_slot(unsigned row, unsigned word) noexcept {
    return word ^ ((row / 4U) * 2U);
}
STRIX_ROT_LUT_PLAN_HD constexpr unsigned fragment_slot(unsigned row, unsigned fragment) noexcept {
    return fragment ^ (row & 7U);
}

// Admitted row counts and padded indices are below 2^31. The high bit of the
// unsigned difference is the borrow, so an out-of-range lane reads row zero.
STRIX_ROT_LUT_PLAN_HD constexpr unsigned row_or_zero(unsigned row, unsigned count) noexcept {
    return row * ((row - count) >> 31U);
}

inline constexpr int kGroupDotBound = static_cast<int>(kGroup) * 127 * 127;
static_assert(kGroupDotBound < (1 << 24));
STRIX_ROT_LUT_PLAN_HD float group_dot_float(int group_dot) noexcept {
    return static_cast<float>(group_dot);
}
STRIX_ROT_LUT_PLAN_HD float fold_group_exact(float tier, int group_dot, float tile_sum) noexcept {
    return __builtin_fmaf(tier, group_dot_float(group_dot), tile_sum);
}

// ---------------------------------------------------------------------------------------------------------------------
// Host statement of the schedule: the stages are filled and read through the maps above, thread by thread, and the
// tensor step is the integer product of the fragment layout. out[input * w.rows + output] for every input row of `a`;
// equal bit for bit to reference_tile16 and reference_dot_lanes.

namespace detail {
struct Fragment {
    std::array<std::uint32_t, 4> word{};
    friend bool operator==(const Fragment&, const Fragment&) = default;
};
constexpr int fragment_dot(const Fragment& a, const Fragment& b) noexcept {
    int sum = 0;
    for (unsigned i = 0; i < 4U; ++i) sum += rot_lut::detail::dot4(a.word[i], b.word[i]);
    return sum;
}
template <unsigned Bits>
inline LevelWords decode_word(std::uint32_t low, std::uint32_t high16, const DeviceTable<Bits>& table) noexcept {
    if constexpr (Bits == 4U) return decode8(low, table);
    else return decode8(low, high16, table);
}
}  // namespace detail

template <unsigned Bits>
inline std::vector<float> reference_tile_multi(const Image<Bits>& w, const ActivationPack& a) {
    using S = Storage<Bits>;
    if (a.columns != w.columns || a.rows == 0U || a.rows > 0xffffffffU) throw std::invalid_argument("rot-lut: activation shape");
    const auto inputs = static_cast<unsigned>(a.rows);
    const unsigned outputs = w.rows, tm = input_tiles(inputs), rows = 16U * tm;
    const std::size_t blocks = w.columns / kTile;
    const auto table = device_table(w.header);
    std::vector<float> out(std::size_t{inputs} * outputs, 0.0F);
    // One activation fragment: 16 codes as even / odd byte words of two K8 words (core::iu4r_a8::ActivationWords).
    const auto fragment_of = [&a](std::size_t row, std::size_t first) {
        detail::Fragment f;
        const std::int8_t* codes = a.codes.data() + row * a.columns + first;
        for (unsigned j = 0; j < 16U; ++j)
            f.word[(j / 8U) * 2U + j % 2U] |= std::uint32_t{static_cast<std::uint8_t>(codes[j])} << (8U * ((j % 8U) / 2U));
        return f;
    };
    for (unsigned gy = 0; gy < grid_inputs(inputs); ++gy)
        for (unsigned gx = 0; gx < grid_outputs(outputs); ++gx) {
            const unsigned first_input = gy * rows;
            std::vector<std::array<float, 8>> acc(kThreads * tm), tile_sum(kThreads * tm);
            for (auto& v : acc) v.fill(0.0F);
            for (std::size_t block = 0; block < blocks; ++block) {
                for (auto& v : tile_sum) v.fill(0.0F);
                std::vector<float> scale(rows, 0.0F);
                for (unsigned phase = 0; phase < kPhases; ++phase) {
                    // Stages. Pad ragged inputs from row zero, ragged outputs from the last live row of the wave.
                    std::vector<std::uint32_t> low(kWaves * 16U * kPhaseLowWords, 0xdeadbeefU), high(kWaves * 16U * kPhaseHighWords, 0xdeadbeefU);
                    std::vector<detail::Fragment> a8(rows * kPhaseFragments);
                    std::vector<std::uint8_t> written(rows * kPhaseFragments, 0U);
                    for (unsigned thread = 0; thread < kThreads; ++thread) {
                        const unsigned wave = thread / 32U, lane = thread % 32U, first_output = gx * kOutputs + wave * 16U;
                        const bool live = first_output < outputs;
                        const unsigned last_row = live ? std::min(15U, outputs - 1U - first_output) : 0U;
                        const auto tile_of = [&](unsigned row) {
                            return w.tile((live ? first_output : 0U) + std::min(row, last_row), block);
                        };
                        for (unsigned i = 0; i < kLowLoads; ++i) {
                            const auto at = low_load(lane, i);
                            low[(wave * 16U + at.row) * kPhaseLowWords + low_slot(at.row, at.word)] =
                                rot_lut::detail::load32(tile_of(at.row) + phase * 4U * kPhaseLowWords + 4U * at.word);
                        }
                        if constexpr (Bits == 6U)
                            for (unsigned i = 0; i < kHighLoads; ++i) {
                                const auto at = high_load(lane, i);
                                high[(wave * 16U + at.row) * kPhaseHighWords + high_slot(at.row, at.word)] = rot_lut::detail::load32(
                                    tile_of(at.row) + S::low_bytes + phase * 4U * kPhaseHighWords + 4U * at.word);
                            }
                        for (unsigned i = 0; i < tm; ++i) {
                            const auto at = fragment_load(thread, i);
                            const unsigned m = first_input + at.row;
                            a8[at.row * kPhaseFragments + fragment_slot(at.row, at.fragment)] =
                                fragment_of(m < inputs ? m : 0U, block * kTile + phase * (kTile / kPhases) + 16U * at.fragment);
                            ++written[at.row * kPhaseFragments + fragment_slot(at.row, at.fragment)];
                        }
                        if (phase == 0U && thread < rows) {
                            const unsigned m = first_input + thread;
                            scale[thread] = a.scales[std::size_t{m < inputs ? m : 0U} * blocks + block];
                        }
                    }
                    for (const auto n : written)
                        if (n != 1U) throw std::logic_error("rot-lut tile plan: an activation fragment is not staged exactly once");
                    for (unsigned wave = 0; wave < kWaves; ++wave)
                        for (unsigned g = 0; g < kPhaseGroups; ++g) {
                            // Decode: one K16 step per lane, then the exchange with the lane 16 away.
                            std::array<detail::Fragment, 32> own{}, b0{}, b1{};
                            std::array<std::uint32_t, 32> tiers{};
                            for (unsigned lane = 0; lane < 32U; ++lane) {
                                const unsigned column = lane % 16U, first_output = gx * kOutputs + wave * 16U;
                                const bool live = first_output < outputs;
                                const unsigned last_row = live ? std::min(15U, outputs - 1U - first_output) : 0U;
                                const std::uint32_t* words = low.data() + (wave * 16U + column) * kPhaseLowWords +
                                                             low_slot(column, lane_low_word(lane, g));
                                const std::uint32_t pair = Bits == 6U
                                    ? high[(wave * 16U + column) * kPhaseHighWords + high_slot(column, lane_high_word(lane, g))]
                                    : 0U;
                                const auto l0 = detail::decode_word<Bits>(words[0], pair & 0xffffU, table);
                                const auto l1 = detail::decode_word<Bits>(words[1], pair >> 16U, table);
                                own[lane].word = {l0.even, l0.odd, l1.even, l1.odd};
                                tiers[lane] = rot_lut::detail::load32(
                                    w.tile((live ? first_output : 0U) + std::min(column, last_row), block) + S::tier_offset);
                            }
                            for (unsigned lane = 0; lane < 32U; ++lane) {
                                const auto& other = own[lane ^ 16U];
                                b0[lane] = lane_step(lane) != 0U ? other : own[lane];
                                b1[lane] = lane_step(lane) != 0U ? own[lane] : other;
                            }
                            // The tensor step reads an operand row / column from lanes l and l + 16 alike.
                            for (unsigned lane = 0; lane < 16U; ++lane)
                                if (!(b0[lane] == b0[lane + 16U]) || !(b1[lane] == b1[lane + 16U]))
                                    throw std::logic_error("rot-lut tile plan: the two half-waves hold different weight operands");
                            for (unsigned t = 0; t < tm; ++t)
                                for (unsigned lane = 0; lane < 32U; ++lane) {
                                    const unsigned column = lane % 16U;
                                    const float tier = tier_value((tiers[lane] >> (4U * (phase * kPhaseGroups + g))) & 15U);
                                    auto& sum = tile_sum[(wave * 32U + lane) * tm + t];
                                    for (unsigned e = 0; e < 8U; ++e) {
                                        const unsigned row = 16U * t + lane / 16U + 2U * e;  // operand row of this element
                                        const int dot = detail::fragment_dot(a8[row * kPhaseFragments + fragment_slot(row, 2U * g)], b0[column]) +
                                                        detail::fragment_dot(a8[row * kPhaseFragments + fragment_slot(row, 2U * g + 1U)], b1[column]);
                                        sum[e] = fold_group_exact(tier, dot, sum[e]);
                                    }
                                }
                        }
                }
                for (unsigned thread = 0; thread < kThreads; ++thread) {
                    const unsigned wave = thread / 32U, lane = thread % 32U, output = gx * kOutputs + wave * 16U + lane % 16U;
                    const float row_scale = w.row_scale[output < outputs ? output : 0U];
                    for (unsigned t = 0; t < tm; ++t)
                        for (unsigned e = 0; e < 8U; ++e) {
                            auto& value = acc[thread * tm + t][e];
                            value = fold_tile(tile_sum[thread * tm + t][e], row_scale, scale[16U * t + lane / 16U + 2U * e], value);
                        }
                }
            }
            for (unsigned thread = 0; thread < kThreads; ++thread) {
                const unsigned wave = thread / 32U, lane = thread % 32U, output = gx * kOutputs + wave * 16U + lane % 16U;
                if (output >= outputs) continue;
                for (unsigned t = 0; t < tm; ++t)
                    for (unsigned e = 0; e < 8U; ++e) {
                        const unsigned m = first_input + 16U * t + lane / 16U + 2U * e;
                        if (m < inputs) out[std::size_t{m} * outputs + output] = acc[thread * tm + t][e];
                    }
            }
        }
    return out;
}

}  // namespace strix::weight::rot_lut::tile_plan

#undef STRIX_ROT_LUT_PLAN_HD
