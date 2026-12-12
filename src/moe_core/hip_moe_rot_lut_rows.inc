// Shared MoE core: the rot-lut weight-operand trait of the exact window union (hip_moe_exact_rows.inc). A step of a
// layer whose gate, up and down banks are a bound rot-lut pack (strix/hip_rot_lut_binding.hpp) runs on the union's own
// plan words (touched list, offsets, pair lists, Summary, status); only the weight operand differs.
//   rot_lut_rows_stage_hidden_kernel    A8 input stage of the step's rows (the pack_a8 block step), once per step;
//   rot_lut_rows_glu_kernel             gate, up and the family's activation of every (row, slot) pair, grouped by
//                                       touched expert: one read of the activation words for both matrices;
//   rot_lut_rows_stage_slots_kernel     A8 input stage of every pair's activation row;
//   rot_lut_rows_down_by_expert_kernel  down of every pair, one block per (64 outputs, touched expert): every touched
//                                       expert is read once per step whatever the row count, no LDS;
//   rot_lut_rows_accum_commit_kernel    each row's slot-ordered sum of its pairs' down rows and its BF16 commit.
// The schedule before it stays as the off arm of STRIX_ROT_LUT_ROWS_FUSED (same bits): rot_lut_rows_project_kernel
// (gate or up alone, the family's activation kernel after both), rot_lut_rows_down_kernel (the touched experts walked
// inside every block of a row band, pair sums in LDS) and the family's commit kernel.
// Single read. A wave owns output rows of one touched expert. It walks a matrix row once per pass of at most
// kRotLutRowsPass pairs: every tile is decoded once and applied to all the pairs of the pass
// (rot_lut_rows_tile_step). Lane j keeps the running sum of pair j (a register; a pair's row and sum reach the other
// lanes via a scalar lane read). The first pair is prefetched with the weights. Any other pairs in the pass
// reuse the decoded words and tier values in the same full-wave dot.
// Loads ahead. The storage words of the next tiles (kl::load_tile) are issued before the first of them is decoded,
// so a wave keeps several weight loads in flight; the tiles are then applied in order (same bits).
// One identity. Each (pair, output) element is the lane schedule of core::rot_lut_bound::routed_valu on the same
// staged row: tile_dot per tile, fold_tile from +0 in ascending tile order; the activation is kb::routed_glu and the
// accumulation kb::routed_accumulate_step, the statements of the plain step, neither contracted. The value of a row
// does not depend on the step, the pass or the lane group it ran in, so the plain step, a window and a cohort agree
// bit for bit.
// Lane groups. After the first pair, the fused kernels walk Lane owners at a time, guarding a partial group.
// The off arm repeats the group's first pair at a position past the pass and stores nothing for that position.
// Scalars. In the fused kernels everything the lanes of a wave share is one scalar (rot_lut_rows_uniform,
// rot_lut_rows_of): the wave's output row, so its matrix rows, row scales and tile addresses, and a pair's staged row
// and prior sum, read from the lane that owns the pair. A weight or activation load then takes a scalar base and the
// lane offset, and no address is kept once per lane: the kernels fit the register budget of the device's full wave
// occupancy (read in the generated code; the values and their order are unchanged).
// Textual fragment included inside the launcher's namespace after hip_moe_exact_rows.inc; the including file provides
// the Addr forms, q51_known_rows::Summary, store_activation and core/lowprec_hip/rot_lut_bound_kernels.hpp. Model
// launchers only bind and launch.
inline constexpr std::uint32_t kRotLutRowsPass = 32U;  // pairs of one walk of a matrix row (one per lane)
inline constexpr std::uint32_t kRotLutRowsLane = 4U;   // pairs of one unrolled group (the kernels of the off arm)
inline constexpr std::uint32_t kRotLutRowsFusedLane = 2U;  // the same for the fused kernels (most experts hold 1 .. 3 pairs)
inline constexpr std::uint32_t kRotLutRowsAhead = 2U;  // gate / up: tiles of each matrix loaded ahead (four loads in flight)
inline constexpr std::uint32_t kRotLutRowsDownOutputs = 8U;  // down: output rows of one wave (64 outputs per block)
inline constexpr std::uint32_t kRotLutRowsDownAhead = 4U;    // down: tiles loaded ahead (two rows of a 512-wide bank)

// A bank on the device: experts x outputs rows of `width` columns, each expert with its own level table.
struct RotLutRowsBank {
    const std::uint8_t* tiles;
    const float* row_scale;
    const std::uint32_t* tables;  // experts x core::rot_lut_bound::kBoundTableWords
};
// Staged A8 rows: row i reads codes + i * (width / 8) and scales + i * (width / 256).
struct RotLutRowsInput {
    const core::iu4r_a8::ActivationWords* codes;
    const float* scales;
};

// Grid (width / 256, rows), one wave each: block b of row r of the step, rotated and coded as pack_a8 does.
template <template <class> class Addr>
__global__ __launch_bounds__(32) void rot_lut_rows_stage_hidden_kernel(Addr<const std::uint16_t> hidden, std::uint32_t width,
    core::iu4r_a8::ActivationWords* codes, float* scales) {
    const std::uint32_t r = blockIdx.y;
    const std::uint16_t* x = hidden.at(r, 0U);
    core::iu4r::stage_row_block(
        [x](unsigned k) { return __builtin_bit_cast(float, static_cast<std::uint32_t>(x[k]) << 16U); },
        threadIdx.x, blockIdx.x, codes + static_cast<std::size_t>(r) * (width / 8U),
        scales + static_cast<std::size_t>(r) * (width / weight::rot_lut::kTile));
}
// Grid (width / 256, rows x top_k), one wave each: block b of the activation row of pair p (the gate half of its
// [gate | up] slot after the family's activation).
template <template <class> class Addr>
__global__ __launch_bounds__(32) void rot_lut_rows_stage_slots_kernel(Addr<const float> slots, std::uint32_t top_k,
    std::uint32_t width, core::iu4r_a8::ActivationWords* codes, float* scales, const std::uint32_t* status) {
    if (*status != 0U) return;
    const std::uint32_t p = blockIdx.y;
    const float* x = slots.at(p / top_k, p % top_k);
    core::iu4r::stage_row_block([x](unsigned k) { return x[k]; }, threadIdx.x, blockIdx.x,
        codes + static_cast<std::size_t>(p) * (width / 8U), scales + static_cast<std::size_t>(p) * (width / weight::rot_lut::kTile));
}

// A value every lane of the wave holds, as one scalar: what is computed from it (a matrix row's address, a pair's
// staged row) is then scalar too, and a load through it takes its base from a scalar register.
__device__ __forceinline__ std::uint32_t rot_lut_rows_uniform(std::uint32_t v) {
    return static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
}
// The value lane `owner` holds, as one scalar (the value __shfl(v, owner, 32) gives every lane).
__device__ __forceinline__ std::uint32_t rot_lut_rows_of(std::uint32_t v, std::uint32_t owner) {
    return static_cast<std::uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), static_cast<int>(owner)));
}
__device__ __forceinline__ float rot_lut_rows_of(float v, std::uint32_t owner) {
    return __builtin_bit_cast(float, rot_lut_rows_of(__builtin_bit_cast(std::uint32_t, v), owner));
}

// The first pair is known before the K loop. Fetch it with the tile instead of
// serializing its VMEM behind the next weights. Other pairs reuse the same decode.
struct RotLutRowsActivation {
    core::iu4r_a8::ActivationWords codes;
    float scale;
};
__device__ __forceinline__ RotLutRowsActivation rot_lut_rows_activation(RotLutRowsInput input,
    std::size_t row, std::uint32_t blocks, std::uint32_t block, std::uint32_t lane) {
    const auto at = row * blocks + block;
    return {input.codes[at * 32U + lane], core::rot_lut_lane::load_scale(input.scales + at)};
}

// A lane owns one running sum per matrix. The dot and its ordered FP32 fold
// execute on the full wave, then just the owner takes the new sum.
template <unsigned N, unsigned Lane>
__device__ __forceinline__ void rot_lut_rows_tile_step(const core::rot_lut_lane::DecodedTile (&tile)[N],
    const float (&row_scale)[N], RotLutRowsInput input, RotLutRowsActivation first, std::uint32_t blocks, std::uint32_t block,
    std::uint32_t lane, std::uint32_t count, std::uint32_t input_row, float (&sum)[N]) {
    namespace fmt = weight::rot_lut;
    namespace kl = core::rot_lut_lane;
    static_assert(N != 0U && Lane != 0U);
    const auto apply = [&](unsigned owner, RotLutRowsActivation a) {
#pragma unroll
        for (unsigned n = 0; n < N; ++n) {
            const float prior = rot_lut_rows_of(sum[n], owner);
            const float value = fmt::fold_tile(kl::tile_dot(tile[n], a.codes), row_scale[n], a.scale, prior);
            if (lane == owner) sum[n] = value;
        }
    };
    apply(0U, first);
    for (unsigned base = 1U; base < count; base += Lane) {
#pragma unroll
        for (unsigned j = 0; j < Lane; ++j) {
            const unsigned owner = base + j;
            if (owner < count)
                apply(owner, rot_lut_rows_activation(input, rot_lut_rows_of(input_row, owner), blocks, block, lane));
        }
    }
}

// Gate, up and the family's activation of the step's pairs in one launch. Grid ((outputs + 7) / 8, touched experts
// upper bound); wave w of block x owns output 8 x + w of touched expert y in both matrices. `input` holds the step's
// staged rows (row index = cohort row). Pair p stores, at slots.at(row, slot), the activation of its (gate, up) at
// [output] and its up at [outputs + output]: the bytes rot_lut_rows_project_kernel(gate), (up) and the family's
// activation kernel leave there, and the bytes of the plain step's routed_glu_valu.
template <unsigned GateBits, unsigned UpBits, template <class> class Addr, unsigned Lane = kRotLutRowsFusedLane,
    unsigned Ahead = kRotLutRowsAhead>
__global__ __launch_bounds__(256) void rot_lut_rows_glu_kernel(RotLutRowsBank gate, RotLutRowsBank up, RotLutRowsInput input,
    std::uint32_t width, std::uint32_t outputs, std::uint32_t top_k, const std::uint32_t* touched_list,
    const q51_known_rows::Summary* summary, const std::uint32_t* offsets, const std::uint32_t* pairs, Addr<float> slots,
    const std::uint32_t* status) {
    namespace fmt = weight::rot_lut;
    namespace kb = core::rot_lut_bound;
    namespace kl = core::rot_lut_lane;
    using SG = fmt::Storage<GateBits>;
    using SU = fmt::Storage<UpBits>;
    static_assert(Ahead != 0U && kRotLutRowsPass == 32U);
    if (*status != 0U || blockIdx.y >= summary->touched) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    const auto wave = rot_lut_rows_uniform(static_cast<std::uint32_t>(threadIdx.x) / 32U);
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * 8U + wave;
    if (out >= outputs) return;  // wave-uniform
    const auto expert = touched_list[blockIdx.y];
    fmt::DeviceTable<GateBits> gate_table;
    fmt::DeviceTable<UpBits> up_table;
    __builtin_memcpy(&gate_table, gate.tables + static_cast<std::size_t>(expert) * kb::kBoundTableWords, sizeof(gate_table));
    __builtin_memcpy(&up_table, up.tables + static_cast<std::size_t>(expert) * kb::kBoundTableWords, sizeof(up_table));
    const std::size_t matrix_row = static_cast<std::size_t>(expert) * outputs + out;
    const std::uint8_t* gate_row = gate.tiles + matrix_row * SG::row_bytes(width);
    const std::uint8_t* up_row = up.tiles + matrix_row * SU::row_bytes(width);
    const float row_scale[2] = {kl::load_scale(gate.row_scale + matrix_row), kl::load_scale(up.row_scale + matrix_row)};
    const std::uint32_t blocks = width / fmt::kTile;
    const auto begin = offsets[expert], end = offsets[expert + 1U];
    for (auto first = begin; first < end; first += kRotLutRowsPass) {
        const std::uint32_t count = end - first < kRotLutRowsPass ? end - first : kRotLutRowsPass;
        // Lane j owns pair first + j of the pass: its row, its sums from +0 and its stores. A lane past the pass
        // holds the first pair and stores nothing; with one pair every lane holds it.
        const std::uint32_t pair = pairs[first + (lane < count ? lane : 0U)];
        const std::uint32_t pair_row = pair / top_k;
        float sum[2] = {0.0F, 0.0F};
        const auto first_row = rot_lut_rows_uniform(pair_row);
        struct Weights {
            RotLutRowsActivation activation;
            kl::TileWords<GateBits> gate;
            kl::TileWords<UpBits> up;
        };
        kl::pipeline<Ahead>(blocks,
            [&](unsigned b) {
                const auto k = static_cast<std::size_t>(b);
                const auto g = kl::load_tile<GateBits>(gate_row + k * SG::tile_bytes, lane);
                const auto u = kl::load_tile<UpBits>(up_row + k * SU::tile_bytes, lane);
                // Issue both planes before the activation so decoding need not drain VMEM.
                __builtin_amdgcn_sched_barrier(0);
                return Weights{rot_lut_rows_activation(input, first_row, blocks, b, lane), g, u};
            },
            [&](unsigned b, const Weights& w) {
                const kl::DecodedTile tile[2] = {kl::decode_tile(w.gate, lane, gate_table), kl::decode_tile(w.up, lane, up_table)};
                rot_lut_rows_tile_step<2U, Lane>(tile, row_scale, input, w.activation, blocks, b, lane, count, pair_row, sum);
            });
        if (lane < count) {
            float* slot = slots.at(pair_row, pair - pair_row * top_k);
            slot[out] = kb::routed_glu(sum[0], sum[1]);
            slot[outputs + out] = sum[1];
        }
    }
}

// Down of the step's pairs, one block per (8 x Outputs outputs, touched expert). Grid
// ((outputs + 8 Outputs - 1) / (8 Outputs), touched experts upper bound): wave w of block x owns the Outputs output
// rows 8 Outputs x + w + 8 o of touched expert y, so the eight waves of a block read eight neighbouring matrix rows at
// a time and every touched expert's bank is read exactly once per step. `input` holds the staged activation rows (row
// index = pair). The wave walks its rows as one sequence of tiles, Ahead tiles loaded before the first is decoded; a
// pair's sum starts from +0 at the first tile of each row and is stored at the last, at pair_down[pair * outputs +
// output]. Every (pair, output) is written by exactly one wave (a pair belongs to one expert); no LDS.
template <unsigned Bits, unsigned Lane = kRotLutRowsFusedLane, unsigned Outputs = kRotLutRowsDownOutputs,
    unsigned Ahead = kRotLutRowsDownAhead>
__global__ __launch_bounds__(256) void rot_lut_rows_down_by_expert_kernel(RotLutRowsBank bank, RotLutRowsInput input,
    std::uint32_t width, std::uint32_t outputs, const std::uint32_t* touched_list, const q51_known_rows::Summary* summary,
    const std::uint32_t* offsets, const std::uint32_t* pairs, float* pair_down, const std::uint32_t* status) {
    namespace fmt = weight::rot_lut;
    namespace kb = core::rot_lut_bound;
    namespace kl = core::rot_lut_lane;
    using S = fmt::Storage<Bits>;
    static_assert(Outputs != 0U && Ahead != 0U && kRotLutRowsPass == 32U);
    if (*status != 0U || blockIdx.y >= summary->touched) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    const auto wave = rot_lut_rows_uniform(static_cast<std::uint32_t>(threadIdx.x) / 32U);
    const auto first_out = static_cast<std::uint32_t>(blockIdx.x) * (8U * Outputs) + wave;
    if (first_out >= outputs) return;  // wave-uniform
    const std::uint32_t left = (outputs - first_out + 7U) / 8U, rows = left < Outputs ? left : Outputs;
    const auto expert = touched_list[blockIdx.y];
    fmt::DeviceTable<Bits> table;
    __builtin_memcpy(&table, bank.tables + static_cast<std::size_t>(expert) * kb::kBoundTableWords, sizeof(table));
    const std::size_t matrix_row = static_cast<std::size_t>(expert) * outputs + first_out;
    const std::uint8_t* row = bank.tiles + matrix_row * S::row_bytes(width);
    const std::size_t row_step = 8U * static_cast<std::size_t>(S::row_bytes(width));
    const float* row_scale = bank.row_scale + matrix_row;
    const std::uint32_t blocks = width / fmt::kTile, tiles = rows * blocks;
    const auto begin = offsets[expert], end = offsets[expert + 1U];
    for (auto first = begin; first < end; first += kRotLutRowsPass) {
        const std::uint32_t count = end - first < kRotLutRowsPass ? end - first : kRotLutRowsPass;
        const std::uint32_t pair = pairs[first + (lane < count ? lane : 0U)];  // lane j: pair first + j (see the glu kernel)
        float sum[1] = {0.0F};
        std::uint32_t load_row = 0, load_block = 0, apply_row = 0, apply_block = 0;
        const auto first_row = rot_lut_rows_uniform(pair);
        struct Weights {
            RotLutRowsActivation activation;
            kl::TileWords<Bits> words;
            float scale;
        };
        kl::pipeline<Ahead>(tiles,
            [&](unsigned) {
                const auto* tile = row + load_row * row_step + static_cast<std::size_t>(load_block) * S::tile_bytes;
                const auto words = kl::load_tile<Bits>(tile, lane);
                __builtin_amdgcn_sched_barrier(0);
                const Weights w{rot_lut_rows_activation(input, first_row, blocks, load_block, lane),
                                words, kl::load_scale(row_scale + 8U * load_row)};
                if (++load_block == blocks) {
                    load_block = 0U;
                    ++load_row;
                }
                return w;
            },
            [&](unsigned, const Weights& w) {
                if (apply_block == 0U) sum[0] = 0.0F;
                const kl::DecodedTile tile[1] = {kl::decode_tile(w.words, lane, table)};
                const float tile_scale[1] = {w.scale};
                rot_lut_rows_tile_step<1U, Lane>(tile, tile_scale, input, w.activation, blocks, apply_block, lane, count, pair, sum);
                if (++apply_block == blocks) {
                    if (lane < count) pair_down[static_cast<std::size_t>(pair) * outputs + first_out + 8U * apply_row] = sum[0];
                    apply_block = 0U;
                    ++apply_row;
                }
            });
    }
}

// Each row's routed output from its pairs' down rows, and its commit. Grid ((outputs + 255) / 256, rows of the
// step): the chain current = routed_accumulate_step(current, down_s, w_s) over the row's slots in slot order from +0
// (the family's accumulation, the statement of the plain step's routed_accumulate), stored once in the accumulation
// row and once as BF16 (the family's commit; a row from `active` on is left out of the union and commits zero).
template <template <class> class Addr>
__global__ __launch_bounds__(256) void rot_lut_rows_accum_commit_kernel(const float* pair_down, Addr<const float> route_weights,
    std::uint32_t top_k, std::uint32_t outputs, std::uint32_t active, Addr<float> accumulation, Addr<std::uint16_t> output,
    const std::uint32_t* status) {
    namespace kb = core::rot_lut_bound;
    if (*status != 0U) return;
    const auto index = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x, r = static_cast<std::uint32_t>(blockIdx.y);
    if (index >= outputs) return;
    float current = 0.0F;
    if (r < active) {
        const float* w = route_weights.at(r, 0U);
        const float* down = pair_down + static_cast<std::size_t>(r) * top_k * outputs + index;
        for (std::uint32_t s = 0; s < top_k; ++s)
            current = kb::routed_accumulate_step(current, down[static_cast<std::size_t>(s) * outputs], w[s]);
        accumulation.at(r, 0U)[index] = current;
    }
    store_activation(&output.at(r, 0U)[index], current);
}

// The schedule before the fused one (the off arm of STRIX_ROT_LUT_ROWS_FUSED), same bits.
// Gate or up of the step's pairs. Grid ((outputs + 7) / 8, touched experts upper bound); wave w of block x owns output
// 8 x + w of touched expert y. `input` holds the step's staged rows (row index = cohort row); pair p writes
// slots.at(row, slot)[role_offset + output].
template <unsigned Bits, template <class> class Addr, unsigned Lane = kRotLutRowsLane>
__global__ __launch_bounds__(256) void rot_lut_rows_project_kernel(RotLutRowsBank bank, RotLutRowsInput input,
    std::uint32_t width, std::uint32_t outputs, std::uint32_t top_k, std::uint32_t role_offset,
    const std::uint32_t* touched_list, const q51_known_rows::Summary* summary, const std::uint32_t* offsets,
    const std::uint32_t* pairs, Addr<float> slots, const std::uint32_t* status) {
    namespace fmt = weight::rot_lut;
    namespace kb = core::rot_lut_bound;
    namespace kl = core::rot_lut_lane;
    using S = fmt::Storage<Bits>;
    static_assert(Lane != 0U && kRotLutRowsPass == 32U);
    if (*status != 0U || blockIdx.y >= summary->touched) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    const auto wave = rot_lut_rows_uniform(static_cast<std::uint32_t>(threadIdx.x) / 32U);
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * 8U + wave;
    if (out >= outputs) return;  // wave-uniform
    const auto expert = touched_list[blockIdx.y];
    fmt::DeviceTable<Bits> table;
    __builtin_memcpy(&table, bank.tables + static_cast<std::size_t>(expert) * kb::kBoundTableWords, sizeof(table));
    const std::size_t matrix_row = static_cast<std::size_t>(expert) * outputs + out;
    const std::uint8_t* row = bank.tiles + matrix_row * S::row_bytes(width);
    const float row_scale = kl::load_scale(bank.row_scale + matrix_row);
    const std::uint32_t blocks = width / fmt::kTile, code_stride = width / 8U;
    const auto begin = offsets[expert], end = offsets[expert + 1U];
    for (auto first = begin; first < end; first += kRotLutRowsPass) {
        const std::uint32_t count = end - first < kRotLutRowsPass ? end - first : kRotLutRowsPass;
        // Lane j owns pair first + j of the pass: its row, its sum from +0 and its store.
        std::uint32_t pair = 0, pair_row = 0;
        if (lane < count) {
            pair = pairs[first + lane];
            pair_row = pair / top_k;
        }
        float sum = 0.0F;
        for (std::uint32_t block = 0; block < blocks; ++block) {
            const kl::DecodedTile tile = kl::decode_tile<Bits>(row + static_cast<std::size_t>(block) * S::tile_bytes, lane, table);
            for (std::uint32_t base = 0; base < count; base += Lane) {
                float next[Lane];
#pragma unroll
                for (unsigned l = 0; l < Lane; ++l) {
                    const auto owner = base + l < count ? base + l : base;
                    const std::size_t r = rot_lut_rows_of(pair_row, owner);
                    const float tile_sum = kl::tile_dot(tile, input.codes[r * code_stride + block * 32U + lane]);
                    next[l] = fmt::fold_tile(tile_sum, row_scale, kl::load_scale(input.scales + r * blocks + block), rot_lut_rows_of(sum, owner));
                }
#pragma unroll
                for (unsigned l = 0; l < Lane; ++l)
                    if (lane == base + l && base + l < count) sum = next[l];
            }
        }
        if (lane < count) slots.at(pair_row, pair - pair_row * top_k)[role_offset + out] = sum;
    }
}

// Down of the step's pairs on the same lists. Grid ((outputs + 7) / 8, row bands), dynamic LDS of 8 x band_rows x
// top_k floats: wave w of block x owns output 8 x + w for the rows of band y. `input` holds the staged activation
// rows (row index = pair). The pair sums wait in LDS (lane 0 owns them; a pair belongs to one expert, so its sum
// starts from +0 at that expert's first tile); then each row's chain current = current + sum_s * w_s runs over its
// slots in slot order from +0 and is stored once (the family's accumulation, kb::routed_accumulate_step: a product
// and a sum, not a fused multiply-add).
template <unsigned Bits, template <class> class Addr, unsigned Lane = kRotLutRowsLane>
__global__ __launch_bounds__(256) void rot_lut_rows_down_kernel(RotLutRowsBank bank, RotLutRowsInput input,
    Addr<const float> route_weights, std::uint32_t top_k, std::uint32_t width, std::uint32_t outputs,
    const std::uint32_t* touched_list, const q51_known_rows::Summary* summary, const std::uint32_t* offsets,
    const std::uint32_t* pairs, std::uint32_t active, std::uint32_t band_rows, Addr<float> accumulation,
    const std::uint32_t* status) {
    namespace fmt = weight::rot_lut;
    namespace kb = core::rot_lut_bound;
    namespace kl = core::rot_lut_lane;
    using S = fmt::Storage<Bits>;
    static_assert(Lane != 0U);
    extern __shared__ float band_sums[];
    if (*status != 0U) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    const auto wave = rot_lut_rows_uniform(static_cast<std::uint32_t>(threadIdx.x) / 32U);
    const auto out = static_cast<std::uint32_t>(blockIdx.x) * 8U + wave;
    if (out >= outputs) return;  // wave-uniform
    const auto band_begin = static_cast<std::uint32_t>(blockIdx.y) * band_rows;
    const auto band_end = band_begin + band_rows < active ? band_begin + band_rows : active;
    const auto pair_begin = band_begin * top_k, pair_end = band_end * top_k;
    float* const sums = band_sums + wave * band_rows * top_k;  // only lane 0 of this wave reads and writes its slice
    const std::uint32_t blocks = width / fmt::kTile, code_stride = width / 8U;
    const auto touched = summary->touched;
    for (std::uint32_t t = 0; t < touched; ++t) {
        const auto expert = touched_list[t];
        fmt::DeviceTable<Bits> table;
        __builtin_memcpy(&table, bank.tables + static_cast<std::size_t>(expert) * kb::kBoundTableWords, sizeof(table));
        const std::size_t matrix_row = static_cast<std::size_t>(expert) * outputs + out;
        const std::uint8_t* row = bank.tiles + matrix_row * S::row_bytes(width);
        const float row_scale = kl::load_scale(bank.row_scale + matrix_row);
        const auto begin = offsets[expert], end = offsets[expert + 1U];
        for (std::uint32_t block = 0; block < blocks; ++block) {
            const kl::DecodedTile tile = kl::decode_tile<Bits>(row + static_cast<std::size_t>(block) * S::tile_bytes, lane, table);
            for (auto base = begin; base < end; base += Lane) {
                std::uint32_t index[Lane];
                bool live[Lane];
                float next[Lane];
#pragma unroll
                for (unsigned l = 0; l < Lane; ++l) {
                    const std::size_t p = pairs[base + l < end ? base + l : base];
                    live[l] = base + l < end && p >= pair_begin && p < pair_end;
                    index[l] = live[l] ? static_cast<std::uint32_t>(p) - pair_begin : 0U;
                    const float tile_sum = kl::tile_dot(tile, input.codes[p * code_stride + block * 32U + lane]);
                    // Lane 0 carries the sum; the other lanes' value is never stored.
                    const float prior = block == 0U || lane != 0U ? 0.0F : sums[index[l]];
                    next[l] = fmt::fold_tile(tile_sum, row_scale, kl::load_scale(input.scales + p * blocks + block), prior);
                }
#pragma unroll
                for (unsigned l = 0; l < Lane; ++l)
                    if (lane == 0U && live[l]) sums[index[l]] = next[l];
            }
        }
    }
    if (lane != 0U) return;
    for (std::uint32_t r = band_begin; r < band_end; ++r) {
        const float* w = route_weights.at(r, 0U);
        float current = 0.0F;
        for (std::uint32_t s = 0; s < top_k; ++s)
            current = kb::routed_accumulate_step(current, sums[(r - band_begin) * top_k + s], w[s]);
        accumulation.at(r, 0U)[out] = current;
    }
}
