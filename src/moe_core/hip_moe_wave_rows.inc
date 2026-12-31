// Shared MoE decode core: the moe-wave-rows expert kernels (one wave per output row, Rows output rows per wave) for
// the gate/up projection and the routed down accumulation. Textual fragment included inside the launcher's namespace;
// the including file provides WeightKind, Q4KBlock, Q51Block, k_group_factors, load_activation, load_weight<Kind> and
// virtual256_tree. Model launchers only select Rows / Input / Kind and launch.
// Whole-block chunks of the wave leaves (chunk % 256 == 0, chunk + 256 <= width). Leaves 8 * lane + j (j < 8) of a
// chunk share one 32-feature group, so the group factors and the scale halves are read once per lane and the eight
// codes are adjacent bytes; each weight is load_k_weight's / load_weight<q5_1>'s expression on the same operands and
// each leaf adds `a * w` in the incumbent order, so the bits are the per-feature loaders'.
// Rows (STRIX_QWEN_MOE_WAVE_PAIR: 2): the wave owns Rows output rows of the same tensor; the activation is read once
// per leaf and every row's leaf keeps its own `partial[r][j] += a * w` chain, so each row's bits are the Rows = 1 bits.
// Q4_K and Q5_K share the block layout up to the fifth bit plane: Q5_K adds bit `group` of qh[(8 * lane + j) % 32]
// (load_k_weight's code), eight adjacent bytes per lane, packed beside the low codes.
// Leaf schedule trait of the shared wave-rows and exact-rows kernels: ONE template parameter for every schedule knob
// of the leaf loop, so traits compose instead of stacking positional parameters. Every field defaults to the
// incumbent loop. stage_h32: the H32 leaves read an FP32 activation already rotated into the H32 basis by
// wave_rows_stage_h32_input_kernel (decode input) or the slot producer (down), instead of rotating each K32 per row.
// ahead > 0: the loads-ahead schedule (STRIX_MOE_WAVE_AHEAD): `ahead` whole 256-feature chunks issued, then applied in
// order (same bits); admitted only for wave_ahead_kind formats with Rows == 1, no Dot2 and no stage_h32.
// fused_activation (gate/up kernel, Q4_K, Rows == 1, no Dot2): one wave owns one output of one slot and reads the gate
// and up tensors together (paired_weights in kquant_wave_chunk: row 1 of the pair reads the up tensor), reduces both
// with the incumbent trees and stores routed_activation_value(gate, up) at slot offset 2 * slot * width, which the
// down kernel reads: the same bits as the separate gate/up launch plus batched_routed_activation_kernel.
struct WaveLeaf {
    bool stage_h32 = false;
    unsigned ahead = 0U;
    bool fused_activation = false;
    bool paired_weights = false;  // kquant_wave_chunk only: the second of two rows reads up_weights
    bool h256_a8 = false;         // staged H256-A8 activation and calibrated signed Q4 K64 rows
};
inline constexpr WaveLeaf kWaveLeafIncumbent{};
inline constexpr WaveLeaf kWaveLeafStageH32{true, 0U};
inline constexpr WaveLeaf kWaveLeafFusedActivation{false, 0U, true, false};
inline constexpr WaveLeaf kWaveLeafFusedAhead{false, 4U, true, false};
inline constexpr WaveLeaf kWaveLeafPairedWeights{false, 0U, false, true};
inline constexpr WaveLeaf kWaveLeafH256A8{false, 0U, true, false, true};

// H256 preparation is shared by the token image and the post-activation slot images.
template <class Input>
__global__ void wave_rows_stage_h256_a8_kernel(const Input* input, unsigned input_stride, void* output,
    unsigned output_stride, unsigned width, const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto* row = input + std::size_t(blockIdx.y) * input_stride;
    auto* out = static_cast<std::uint8_t*>(output) + std::size_t(blockIdx.y) * output_stride;
    auto* codes = reinterpret_cast<core::iu4r_a8::ActivationWords*>(out);
    auto* scales = reinterpret_cast<float*>(codes + width / 8U);
    core::iu4r::stage_row_block([&](unsigned k) { return load_activation(row + k); },
        threadIdx.x, blockIdx.x, codes, scales);
}

// One wave per input K32 block. The same transform serves serial, striped and cohort rows.
template <class InputView, class OutputView>
__global__ void wave_rows_stage_h32_input_kernel(InputView input, OutputView output, std::uint32_t width,
    const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto index = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= width) return;  // only whole K32 blocks are admitted
    const auto row = static_cast<std::uint32_t>(blockIdx.y);
    output.at(row, 0U)[index] = moe_core::h32::lane_value(load_activation(input.at(row, 0U) + index), index);
}

// The serial activation expression (routed_activation_element) on every (row, slot) [gate | up] slot.
template <template <class> class Addr, bool StageH32 = false>
__global__ void exact_grouped_activation_kernel(Addr<float> slots, std::uint32_t top_k, std::uint32_t intermediate_size,
    const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto index = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= intermediate_size) return;
    const auto p = static_cast<std::uint32_t>(blockIdx.y);
    if constexpr (requires { slots.owns(p); }) {
        if (!slots.owns(p)) return;
    }
    auto* workspace = slots.at(p / top_k, p % top_k);
    routed_activation_element<StageH32>(workspace, index, intermediate_size);
    if constexpr (requires { slots.send(p, index, intermediate_size, workspace[index]); })
        slots.send(p, index, intermediate_size, workspace[index]);
}

template <typename Word, unsigned Alignment>
__device__ __forceinline__ Word wave_load_packed(const std::uint8_t* source) {
    Word word;
    __builtin_memcpy(&word, __builtin_assume_aligned(source, Alignment), sizeof(word));
    return word;
}

template <unsigned Rows, typename Block, WaveLeaf Leaf = kWaveLeafIncumbent, typename Input>
__device__ __forceinline__ void kquant_wave_chunk(const Input* input, const void* weights, std::uint32_t width,
    const std::uint64_t (&rows)[Rows], std::uint32_t chunk, std::uint32_t lane, float (&partial)[Rows][8],
    const void* up_weights = nullptr) {
    static_assert(!Leaf.paired_weights || Rows == 2U);
    constexpr bool five_bit = std::is_same_v<Block, Q5KBlock>;
    const auto group = lane / 4U;  // ((8 * lane + j) % 256) / 32 for every j < 8
    float a[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) a[j] = load_activation(&input[chunk + 8U * lane + j]);
    std::uint32_t scale[Rows], minimum[Rows];
    float d[Rows], dmin[Rows];
    std::uint64_t packed[Rows];
    [[maybe_unused]] std::uint64_t high[Rows];
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {  // every row's factors and codes issued before the first FMA
        const auto* tensor = static_cast<const Block*>(Leaf.paired_weights && r == 1U ? up_weights : weights);
        const auto& block = tensor[rows[r] * (width / 256U) + chunk / 256U];
        scale[r] = 0; minimum[r] = 0;
        k_group_factors(block.scales, group, scale[r], minimum[r]);
        d[r] = __half2float(block.d); dmin[r] = __half2float(block.dmin);
        const auto* codes = block.qs + (group / 2U) * 32U + (8U * lane) % 32U;
        const bool aligned = (reinterpret_cast<std::uintptr_t>(&block) & 3U) == 0U;
        packed[r] = aligned ? wave_load_packed<std::uint64_t, 4U>(codes) : wave_load_packed<std::uint64_t, 2U>(codes);
        if constexpr (five_bit) {
            const auto* planes = block.qh + (8U * lane) % 32U;
            high[r] = aligned ? wave_load_packed<std::uint64_t, 4U>(planes) : wave_load_packed<std::uint64_t, 2U>(planes);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const auto byte = static_cast<std::uint32_t>(packed[r] >> (8U * j)) & 255U;
            auto code = group % 2U == 0U ? byte & 15U : byte >> 4U;
            if constexpr (five_bit) code |= ((static_cast<std::uint32_t>(high[r] >> (8U * j)) >> group) & 1U) << 4U;
            partial[r][j] += a[j] *
                ((d[r] * static_cast<float>(scale[r])) * static_cast<float>(code) - dmin[r] * static_cast<float>(minimum[r]));
        }
    }
}

// Q6_K (210-byte blocks: ql[128], qh[64], int8 scales[16], d at byte 208). Leaves 8 * lane + j of a whole-block chunk
// share one 128-half (lane / 16), one quarter ((lane % 16) / 4) and one 16-feature scale, so a lane reads one scale,
// eight adjacent ql bytes and eight adjacent qh bytes with fixed shifts. Each weight is the per-element decoder's
// (d * scale) * (q - 32) with the same rounding steps, and each leaf adds `a * w` in the incumbent order.
struct WaveQ6Words {
    float d;
    std::int8_t scale;
    std::uint64_t low, high;

    __device__ __forceinline__ void load(const void* weights, std::uint32_t width, std::uint64_t row,
        std::uint32_t chunk, std::uint32_t lane) {
        constexpr std::uint64_t block_bytes = 210U;
        const auto half = lane / 16U, quarter = (lane % 16U) / 4U, first = 8U * (lane % 4U);
        const auto low_at = half * 64U + first + (quarter & 1U) * 32U;
        const auto high_at = 128U + half * 32U + first;
        const auto scale_at = 192U + half * 8U + first / 16U + 2U * quarter;
        const auto* x = static_cast<const std::uint8_t*>(weights) + (row * (width / 256U) + chunk / 256U) * block_bytes;
        d = hip_ggml::half_bits(x + 208U);
        scale = static_cast<std::int8_t>(x[scale_at]);
        // The 210-byte stride preserves 2-byte alignment. The dword arm never crosses this block.
        if ((reinterpret_cast<std::uintptr_t>(x) & 3U) == 0U) {
            low = wave_load_packed<std::uint64_t, 4U>(x + low_at);
            high = wave_load_packed<std::uint64_t, 4U>(x + high_at);
        } else {
            const auto read_word = [](const std::uint8_t* p) {
                const auto lo = wave_load_packed<std::uint16_t, 2U>(p);
                const auto mid = wave_load_packed<std::uint32_t, 4U>(p + 2U);
                const auto hi = wave_load_packed<std::uint16_t, 2U>(p + 6U);
                return static_cast<std::uint64_t>(lo) | (static_cast<std::uint64_t>(mid) << 16U) |
                    (static_cast<std::uint64_t>(hi) << 48U);
            };
            low = read_word(x + low_at);
            high = read_word(x + high_at);
        }
    }

    __device__ __forceinline__ void apply(const float (&a)[8], unsigned lane, float (&partial)[8]) const {
        const auto quarter = (lane % 16U) / 4U;
        const auto low_shift = 4U * (quarter >> 1U), high_shift = 2U * quarter;
        const float factor = __fmul_rn(d, static_cast<float>(scale));
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const auto l = (static_cast<std::uint32_t>(low >> (8U * j)) >> low_shift) & 15U;
            const auto h = (static_cast<std::uint32_t>(high >> (8U * j)) >> high_shift) & 3U;
            const int q = static_cast<int>(l | (h << 4U)) - 32;
            partial[j] += a[j] * __fmul_rn(factor, static_cast<float>(q));
        }
    }
};

template <unsigned Rows, typename Input>
__device__ __forceinline__ void q6k_wave_chunk(const Input* input, const void* weights, std::uint32_t width,
    const std::uint64_t (&rows)[Rows], std::uint32_t chunk, std::uint32_t lane, float (&partial)[Rows][8]) {
    float a[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) a[j] = load_activation(&input[chunk + 8U * lane + j]);
    WaveQ6Words words[Rows];
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) words[r].load(weights, width, rows[r], chunk, lane);
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) words[r].apply(a, lane, partial[r]);
}

// One leaf of the wave chains: partial + a * w with ONE rounding. Written as an explicit fma because leaving the
// contraction to the backend is per basic block: when a rotated or peeled loop puts the product and the add in
// different blocks the leaf rounds twice (seen: IQ4_NL rows = 2, BF16 input, per-feature tail). Every contracted
// leaf already executes this fma, so the bits are the incumbent's.
__device__ __forceinline__ void wave_leaf_fma(float& partial, float a, float w) { partial = __builtin_fmaf(a, w, partial); }

// For the rotated basis a wave consumes one complete IQ4_NL block at a time.
// With the staged H32 trait, the FP32 operands already hold the same lane transform.
// A whole 256-feature chunk (eight K32 blocks) issues every activation, code word and scale of all rows before the
// first FMA and looks the code up in the register codebook (strix::iq4_nl::codebook_value, the same int8 as the
// memory table), so the chunk waits on memory once instead of twice per block; a tail chunk keeps the per-block
// loop. Each leaf is the same `partial[r][j] += a * (d * value)` with the same operands, so the bits do not change.
// The unrotated form keeps the virtual-256 leaf mapping and decodes four bytes
// from its lane's half of a 32-feature block.
template <bool Rotated, bool StageH32, unsigned Rows, typename Input>
__device__ __forceinline__ void iq4nl_wave_chunk(const Input* input, const void* weights, std::uint32_t width,
    const std::uint64_t (&rows)[Rows], std::uint32_t chunk, std::uint32_t lane, float (&partial)[Rows][8]) {
    static_assert(!StageH32 || (Rotated && std::is_same_v<Input, float>));
    const auto* blocks = static_cast<const IQ4NLBlock*>(weights);
    if constexpr (Rotated) {
        const auto within = lane % 16U;
        const auto shift = 8U * (within % 4U) + (lane >= 16U ? 4U : 0U);
        if (chunk + 256U <= width) {
            float a[8];
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) {
                a[j] = load_activation(&input[chunk + 32U * j + lane]);
                if constexpr (!StageH32) a[j] = moe_core::h32::lane_value(a[j], lane);
            }
            std::uint32_t packed[Rows][8];
            __half scale[Rows][8];
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                const auto* row = blocks + rows[r] * (width / 32U) + chunk / 32U;
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) {
                    packed[r][j] = wave_load_packed<std::uint32_t, 2U>(row[j].qs + (within & ~3U));
                    scale[r][j] = row[j].d;
                }
            }
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) {
                    const auto value = strix::iq4_nl::codebook_value((packed[r][j] >> shift) & 15U);
                    wave_leaf_fma(partial[r][j], a[j], __half2float(scale[r][j]) * static_cast<float>(value));
                }
            }
            return;
        }
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const auto first = chunk + 32U * j;
            if (first >= width) break;
            float a = load_activation(&input[first + lane]);
            if constexpr (!StageH32) a = moe_core::h32::lane_value(a, lane);
#pragma unroll
            for (unsigned r = 0; r < Rows; ++r) {
                const auto& block = blocks[rows[r] * (width / 32U) + first / 32U];
                const auto packed = wave_load_packed<std::uint32_t, 2U>(block.qs + (within & ~3U));
                const auto value = strix::iq4_nl::codebook_value((packed >> shift) & 15U);
                wave_leaf_fma(partial[r][j], a, __half2float(block.d) * static_cast<float>(value));
            }
        }
    } else {
        const auto first = chunk + 8U * lane;
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            const auto& block = blocks[rows[r] * (width / 32U) + first / 32U];
            const auto within = first % 32U;
            const auto low = wave_load_packed<std::uint32_t, 2U>(block.qs + within % 16U);
            const auto high = wave_load_packed<std::uint32_t, 2U>(block.qs + within % 16U + 4U);
            const auto scale = __half2float(block.d);
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) {
                const auto packed = j < 4U ? low : high;
                const auto code = (packed >> (8U * (j % 4U) + (within >= 16U ? 4U : 0U))) & 15U;
                wave_leaf_fma(partial[r][j], load_activation(&input[first + j]),
                    scale * static_cast<float>(strix::iq4_nl::codebook_value(code)));
            }
        }
    }
}

template <unsigned Rows, typename Input>
__device__ __forceinline__ void q51_wave_chunk(const Input* intermediate, const void* weights, std::uint32_t width,
    const std::uint64_t (&rows)[Rows], std::uint32_t chunk, std::uint32_t lane, float (&partial)[Rows][8]) {
    const auto first = (8U * lane) % 32U;  // in-block position of leaf j = 0
    float a[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) a[j] = load_activation(&intermediate[chunk + 8U * lane + j]);
    const Q51Block* blocks[Rows];
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r)
        blocks[r] = &static_cast<const Q51Block*>(weights)[rows[r] * (width / 32U) + (chunk + 8U * lane) / 32U];
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        const auto& block = *blocks[r];
        const float d = __half2float(block.d), m = __half2float(block.m);
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const auto position = first + j;
            const auto byte = block.qs[position % 16U];
            const auto low = position < 16U ? byte & 15U : byte >> 4U;
            const auto high = (block.qh[position / 8U] >> (position % 8U)) & 1U;
            partial[r][j] += a[j] * (d * static_cast<float>(low | (high << 4U)) + m);
        }
    }
}

// Whole-block chunk decoder of a weight kind (the WeightKind trait of the wave leaves): Q4_K, Q5_K, Q6_K and Q5_1
// decode a lane's eight leaves of a 256-feature chunk at once; other kinds, or widths that are not whole 256-feature
// chunks, return false and keep the per-feature load_weight<Kind> leaves. Same operands and order, so the same bits.
template <WeightKind Kind>
inline constexpr bool wave_block_decoder = Kind == WeightKind::q4_k || Kind == WeightKind::q5_k ||
    Kind == WeightKind::q6_k || Kind == WeightKind::q5_1 || Kind == WeightKind::iq4_nl || Kind == WeightKind::h32_iq4_nl;

template <WeightKind Kind, bool StageH32 = false, unsigned Rows, typename Input>
__device__ __forceinline__ bool wave_block_chunk(const Input* input, const void* weights, std::uint32_t width,
    const std::uint64_t (&rows)[Rows], std::uint32_t chunk, std::uint32_t lane, float (&partial)[Rows][8]) {
    if constexpr (!wave_block_decoder<Kind>) {
        return false;
    } else {
        if constexpr (Kind == WeightKind::h32_iq4_nl) {
            if (width % 32U != 0U) return false;
        } else if (width % 256U != 0U) return false;
        if constexpr (Kind == WeightKind::q4_k)
            kquant_wave_chunk<Rows, Q4KBlock>(input, weights, width, rows, chunk, lane, partial);
        else if constexpr (Kind == WeightKind::q5_k)
            kquant_wave_chunk<Rows, Q5KBlock>(input, weights, width, rows, chunk, lane, partial);
        else if constexpr (Kind == WeightKind::q6_k) q6k_wave_chunk<Rows>(input, weights, width, rows, chunk, lane, partial);
        else if constexpr (Kind == WeightKind::iq4_nl || Kind == WeightKind::h32_iq4_nl)
            iq4nl_wave_chunk<Kind == WeightKind::h32_iq4_nl, StageH32>(input, weights, width, rows, chunk, lane, partial);
        else q51_wave_chunk<Rows>(input, weights, width, rows, chunk, lane, partial);
        return true;
    }
}

// FAST arithmetic. Eight consecutive values in each lane share one affine
// group. Pair exact integer codes with BF16 activations, then apply the group's
// scale and offset once to that lane's dot and activation sum.
template <WeightKind Kind, typename Input>
__device__ __forceinline__ float wave_bf16_dot(const Input* input, const void* weights, unsigned width,
                                              std::uint64_t row, unsigned lane) {
    using strix::moe_core::hip_bf16_dot2;
    using strix::moe_core::pack_bf16_pair;
    constexpr bool symmetric = Kind == WeightKind::q8_0 || Kind == WeightKind::q6_k;  // no group offset
    float partial = 0.0F;
    for (unsigned first = 8U * lane; first < width; first += 256U) {
        float scale;
        [[maybe_unused]] float offset;
        int codes[8];
        if constexpr (Kind == WeightKind::q4_k || Kind == WeightKind::q5_k) {
            using Block = std::conditional_t<Kind == WeightKind::q4_k, Q4KBlock, Q5KBlock>;
            const auto& block = static_cast<const Block*>(weights)[row * (width / 256U) + first / 256U];
            const unsigned group = (first % 256U) / 32U, start = first % 32U;
            unsigned sc = 0U, mn = 0U;
            k_group_factors(block.scales, group, sc, mn);
            scale = __half2float(block.d) * static_cast<float>(sc);
            offset = -__half2float(block.dmin) * static_cast<float>(mn);
#pragma unroll
            for (unsigned j = 0U; j < 8U; ++j) {
                const auto byte = block.qs[(group / 2U) * 32U + start + j];
                unsigned code = group % 2U == 0U ? byte & 15U : byte >> 4U;
                if constexpr (Kind == WeightKind::q5_k)
                    code |= ((block.qh[start + j] >> group) & 1U) << 4U;
                codes[j] = static_cast<int>(code);
            }
        } else if constexpr (Kind == WeightKind::q5_1) {
            const auto& block = static_cast<const Q51Block*>(weights)[row * (width / 32U) + first / 32U];
            const unsigned start = first % 32U;
            scale = __half2float(block.d);
            offset = __half2float(block.m);
#pragma unroll
            for (unsigned j = 0U; j < 8U; ++j) {
                const unsigned k = start + j;
                const auto byte = block.qs[k % 16U];
                const unsigned lo = k < 16U ? byte & 15U : byte >> 4U;
                const unsigned hi = (block.qh[k / 8U] >> (k % 8U)) & 1U;
                codes[j] = static_cast<int>(lo | (hi << 4U));
            }
        } else if constexpr (Kind == WeightKind::q6_k) {
            const auto* x = static_cast<const std::uint8_t*>(weights) + (row * (width / 256U) + first / 256U) * 210ULL;
            const unsigned e = first % 256U, half = e / 128U, quarter = (e % 128U) / 32U, l = e % 32U;
            scale = hip_ggml::half_bits(x + 208U) *
                static_cast<float>(static_cast<std::int8_t>(x[192U + half * 8U + l / 16U + 2U * quarter]));
            offset = 0.0F;
#pragma unroll
            for (unsigned j = 0U; j < 8U; ++j) {
                const unsigned lo = (x[half * 64U + l + j + (quarter & 1U) * 32U] >> (4U * (quarter >> 1U))) & 15U;
                const unsigned hi = (x[128U + half * 32U + l + j] >> (2U * quarter)) & 3U;
                codes[j] = static_cast<int>(lo | (hi << 4U)) - 32;
            }
        } else {
            static_assert(Kind == WeightKind::q8_0);
            const auto& block = static_cast<const Q8Block*>(weights)[row * (width / 32U) + first / 32U];
            scale = __half2float(block.scale);
            offset = 0.0F;
#pragma unroll
            for (unsigned j = 0U; j < 8U; ++j) codes[j] = block.values[first % 32U + j];
        }
        const auto activation = [&](unsigned index) -> std::uint16_t {
            if constexpr (std::is_same_v<Input, std::uint16_t>) return input[index];
            else return strix::moe_route_bf16_bits(__float_as_uint(input[index]));
        };
        const auto code_bf16 = [](int code) {
            return static_cast<std::uint16_t>(__float_as_uint(static_cast<float>(code)) >> 16U);
        };
        float dot = 0.0F;
        float sum = 0.0F;
#pragma unroll
        for (unsigned j = 0U; j < 8U; j += 2U) {
            const auto a = pack_bf16_pair(activation(first + j), activation(first + j + 1U));
            const auto q = pack_bf16_pair(code_bf16(codes[j]), code_bf16(codes[j + 1U]));
            dot = hip_bf16_dot2(q, a, dot);
            if constexpr (!symmetric) sum = hip_bf16_dot2(0x3f803f80U, a, sum);
        }
        if constexpr (symmetric) partial = __fmaf_rn(scale, dot, partial);
        else partial = __fmaf_rn(scale, dot, __fmaf_rn(offset, sum, partial));
    }
#pragma unroll
    for (unsigned distance = 16U; distance != 0U; distance >>= 1U) {
        const float other = strix::hip_wave32_dpp::down_tree32(partial, distance);
        if (lane < distance) partial += other;
    }
    return partial;
}

// Loads-ahead trait of the wave-rows kernels (WaveLeaf::ahead > 0; two chunks for STRIX_MOE_WAVE_KQUANT_AHEAD).
// The chunk loop keeps one 256-feature chunk of a row in flight per wave and waits one DRAM round trip per chunk (a
// Q4_K gate/up row of 2048 features: 8 round trips; a Q5_1 down row: 2 per slot x top_k slots), which held the Qwen4
// decode experts at 119-147 GB/s of 228. Here a wave first issues the raw words of Ahead chunks (codes, scale bytes,
// d / dmin, activations) into registers, then decodes and applies them chunk by chunk in the incumbent order with the
// incumbent float expressions; wave_raw_decode.hpp turns the words into the byte decoders' integers. Same operands,
// same order: the bits of kquant_wave_chunk / q51_wave_chunk at Rows = 1. An index past the last chunk re-reads the
// last chunk (loads stay unconditional) and is not applied.
template <WeightKind Kind, typename Input>
struct WaveRawChunk;
template <typename Input>
struct WaveRawChunk<WeightKind::q4_k, Input> {
    std::uint64_t codes;
    __half d, dmin;
    std::uint32_t b0, b1, b2;  // scales[g & 3], scales[(g & 3) + 4], scales[(g & 3) + 8]
    Input act[8];
};
template <typename Input>
struct WaveRawChunk<WeightKind::q5_1, Input> {
    std::uint64_t codes;  // qs[(8 * lane) % 16 ...+8)
    std::uint32_t qh;
    __half d, m;
    Input act[8];
};
template <typename Input>
struct WaveRawChunk<WeightKind::q5_k, Input> : WaveRawChunk<WeightKind::q4_k, Input> {
    std::uint64_t high;
};
template <typename Input>
struct WaveRawChunk<WeightKind::q6_k, Input> : WaveQ6Words {
    Input act[8];
};
template <typename Input>
struct WaveRawChunk<WeightKind::q8_0, Input> {
    __half d;
    std::int8_t values[8];
    Input act[8];
};
template <typename Input>
struct WaveRawChunk<WeightKind::iq4_nl, Input> {
    __half d;
    std::uint64_t codes;
    Input act[8];
};
template <WeightKind Kind>
inline constexpr bool wave_ahead_kind = Kind == WeightKind::q4_k || Kind == WeightKind::q5_1 ||
    Kind == WeightKind::q5_k || Kind == WeightKind::q6_k || Kind == WeightKind::q8_0 || Kind == WeightKind::iq4_nl;

template <WeightKind Kind, bool LaneInput = false, typename Input>
__device__ __forceinline__ void wave_raw_load(const Input* input, const void* weights, std::uint32_t width,
    std::uint64_t row, std::uint32_t chunk, std::uint32_t lane, WaveRawChunk<Kind, Input>& raw) {
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) raw.act[j] = input[LaneInput ? j : chunk + 8U * lane + j];
    if constexpr (Kind == WeightKind::q4_k || Kind == WeightKind::q5_k) {
        const auto group = lane / 4U, g4 = group & 3U;
        using Block = std::conditional_t<Kind == WeightKind::q4_k, Q4KBlock, Q5KBlock>;
        const auto& block = static_cast<const Block*>(weights)[row * (width / 256U) + chunk / 256U];
        raw.d = block.d; raw.dmin = block.dmin;
        raw.b0 = block.scales[g4]; raw.b1 = block.scales[g4 + 4U]; raw.b2 = block.scales[g4 + 8U];
        const auto* codes = block.qs + (group / 2U) * 32U + (8U * lane) % 32U;
        const bool aligned = (reinterpret_cast<std::uintptr_t>(&block) & 3U) == 0U;
        raw.codes = aligned ? wave_load_packed<std::uint64_t, 4U>(codes) : wave_load_packed<std::uint64_t, 2U>(codes);
        if constexpr (Kind == WeightKind::q5_k) {
            const auto* planes = block.qh + (8U * lane) % 32U;
            raw.high = aligned ? wave_load_packed<std::uint64_t, 4U>(planes) : wave_load_packed<std::uint64_t, 2U>(planes);
        }
    } else if constexpr (Kind == WeightKind::q6_k) {
        raw.load(weights, width, row, chunk, lane);
    } else if constexpr (Kind == WeightKind::q8_0 || Kind == WeightKind::iq4_nl) {
        using Block = std::conditional_t<Kind == WeightKind::q8_0, Q8Block, IQ4NLBlock>;
        const auto& block = static_cast<const Block*>(weights)[row * (width / 32U) + (chunk + 8U * lane) / 32U];
        if constexpr (Kind == WeightKind::q8_0) {
            raw.d = block.scale;
            __builtin_memcpy(raw.values, block.values + (8U * lane) % 32U, sizeof(raw.values));
        } else {
            raw.d = block.d;
            raw.codes = wave_load_packed<std::uint64_t, 2U>(block.qs + (8U * lane) % 16U);
        }
    } else {
        static_assert(Kind == WeightKind::q5_1);
        const auto& block = static_cast<const Q51Block*>(weights)[row * (width / 32U) + (chunk + 8U * lane) / 32U];
        raw.d = block.d; raw.m = block.m;
        const auto* codes = block.qs + (8U * lane) % 16U;
        const bool aligned = (reinterpret_cast<std::uintptr_t>(&block) & 3U) == 0U;
        raw.qh = aligned ? wave_load_packed<std::uint32_t, 4U>(block.qh) : wave_load_packed<std::uint32_t, 2U>(block.qh);
        raw.codes = aligned ? wave_load_packed<std::uint64_t, 4U>(codes) : wave_load_packed<std::uint64_t, 2U>(codes);
    }
}

template <WeightKind Kind, typename Input>
__device__ __forceinline__ void wave_raw_apply(const WaveRawChunk<Kind, Input>& raw, std::uint32_t lane,
    float (&partial)[8]) {
    if constexpr (Kind == WeightKind::q4_k || Kind == WeightKind::q5_k) {
        const auto group = lane / 4U;
        std::uint32_t scale = 0, minimum = 0;
        ::strix::moe_core::wave_raw::kquant_group_factors(raw.b0, raw.b1, raw.b2, group, scale, minimum);
        const float d = __half2float(raw.d), dmin = __half2float(raw.dmin);
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const auto byte = static_cast<std::uint32_t>(raw.codes >> (8U * j)) & 255U;
            auto code = group % 2U == 0U ? byte & 15U : byte >> 4U;
            if constexpr (Kind == WeightKind::q5_k) code |= (static_cast<unsigned>(raw.high >> (8U * j + group)) & 1U) << 4U;
            const float a = load_activation(&raw.act[j]);
            partial[j] += a * ((d * static_cast<float>(scale)) * static_cast<float>(code) - dmin * static_cast<float>(minimum));
        }
    } else if constexpr (Kind == WeightKind::q6_k) {
        float a[8];
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) a[j] = load_activation(&raw.act[j]);
        raw.apply(a, lane, partial);
    } else if constexpr (Kind == WeightKind::q8_0 || Kind == WeightKind::iq4_nl) {
        const float d = __half2float(raw.d);
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            int value;
            if constexpr (Kind == WeightKind::q8_0) value = raw.values[j];
            else {
                const auto code = static_cast<unsigned>(raw.codes >> (8U * j + (lane & 2U) * 2U)) & 15U;
                value = strix::iq4_nl::codebook_value(code);
            }
            wave_leaf_fma(partial[j], load_activation(&raw.act[j]), d * static_cast<float>(value));
        }
    } else {
        const auto first = (8U * lane) % 32U;
        const float d = __half2float(raw.d), m = __half2float(raw.m);
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const float a = load_activation(&raw.act[j]);
            partial[j] += a * (d * static_cast<float>(::strix::moe_core::wave_raw::q51_code(raw.codes, raw.qh, first, j)) + m);
        }
    }
}

// moe-wave-rows (STRIX_QWEN_LEVER_EXT, default all; 0 = off): selected_projection_kernel with one wave per output row. Leaf
// t = 8 * lane + j accumulates features t, t + 256, ... ascending from +0 with the incumbent's `sum += a * w` and the
// same load_activation / load_weight<Kind>; virtual256_tree reproduces the block tree. Eight waves per 256-thread
// block; blockIdx.y = 2 slot + role: role 0 runs the gate tensor into slots[slot][0, width), role 1 the up tensor
// into slots[slot][width, 2 width) (the batched_routed_activation_kernel layout, 2 width floats per slot).
// Rows = 2 (STRIX_QWEN_MOE_WAVE_PAIR=1, default off): each wave owns output rows 2 w and 2 w + 1 (an odd tail row
// repeats the first row and is not stored); each row's chain, tree and store are the Rows = 1 ones.
template <WeightKind Kind>
__device__ __forceinline__ unsigned wave_feature(unsigned chunk, unsigned lane, unsigned leaf) {
    if constexpr (Kind == WeightKind::h32_iq4_nl) return chunk + 32U * leaf + lane;
    else return chunk + 8U * lane + leaf;
}

template <WeightKind Kind, bool Scatter = false>
__device__ __forceinline__ void wave_reduce_expert(float (&partial)[8], unsigned lane) {
    if constexpr (Kind == WeightKind::h32_iq4_nl) {
        partial[0] += partial[4]; partial[1] += partial[5];
        partial[2] += partial[6]; partial[3] += partial[7];
        partial[0] += partial[2]; partial[1] += partial[3];
        partial[0] += partial[1];
#pragma unroll
        for (unsigned stride = 16U; stride != 0U; stride /= 2U)
            partial[0] += __shfl_down(partial[0], stride, 32);
    } else virtual256_tree<Scatter>(partial, lane);
}

template <WeightKind Kind, bool StageH32, unsigned Rows, typename Input>
__device__ __forceinline__ void wave_projection_leaves(const Input* input, const void* weights, unsigned input_width,
    const std::uint64_t (&rows)[Rows], unsigned lane, float (&partial)[Rows][8]) {
    for (std::uint32_t chunk = 0; chunk < input_width; chunk += 256U) {
        if (wave_block_chunk<Kind, StageH32>(input, weights, input_width, rows, chunk, lane, partial)) continue;
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const auto feature = wave_feature<Kind>(chunk, lane, j);
            if (feature < input_width) {
                const float a = load_expert_activation<Kind>(input, feature);
#pragma unroll
                for (unsigned r = 0; r < Rows; ++r)
                    wave_leaf_fma(partial[r][j], a, load_weight<Kind>(weights, input_width, rows[r], feature));
            }
        }
    }
}

template <unsigned Rows, typename Input, WeightKind Kind, bool Dot2 = false, WaveLeaf Leaf = kWaveLeafIncumbent, bool Scatter = false>
__global__ __launch_bounds__(256) void wave_rows_gate_up_kernel(
    const Input* input, const std::uint32_t* route_indices,
    const void* gate, const void* up, std::uint32_t input_width, std::uint32_t output_width,
    std::uint32_t expert_count, float* slots, const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    const auto out = (static_cast<std::uint32_t>(blockIdx.x) * 8U + static_cast<std::uint32_t>(threadIdx.x) / 32U) * Rows;
    if (out >= output_width) return;  // wave-uniform: complete waves leave together
    const auto y = static_cast<std::uint32_t>(blockIdx.y);
    const auto slot = Leaf.fused_activation ? y : y / 2U, role = y % 2U;
    const auto expert = route_indices[slot];
    if (expert >= expert_count) return;
    if constexpr (Leaf.fused_activation) {
        static_assert(Rows == 1U && Kind == WeightKind::q4_k && !Dot2 && !Leaf.stage_h32);
        static_assert(Leaf.ahead == 0U || (!Leaf.h256_a8 && Leaf.ahead == 4U));
        // One wave, one output, two tensors. Down consumes the post-activation slot.
        // Down reads only the first half of each slot, so the up projection stays in registers.
        const std::uint64_t row = static_cast<std::uint64_t>(expert) * output_width + out;
        if constexpr (Leaf.h256_a8) {
            const auto offset = row * weight::Q4G64Storage::row_bytes(input_width);
            const float g = core::iu4r::dot_row(static_cast<const std::uint8_t*>(gate) + offset, input, input_width, lane);
            const float u = core::iu4r::dot_row(static_cast<const std::uint8_t*>(up) + offset, input, input_width, lane);
            if (lane == 0U) slots[2ULL * slot * output_width + out] = routed_activation_value(g, u);
        } else {
            float partial[2][8] = {};
            if constexpr (Leaf.ahead > 0U) {
                const auto chunks = input_width / 256U;
                for (std::uint32_t base = 0; base < chunks; base += Leaf.ahead) {
                    WaveRawChunk<Kind, Input> g[Leaf.ahead], u[Leaf.ahead];
#pragma unroll
                    for (unsigned i = 0; i < Leaf.ahead; ++i) {
                        const auto idx = base + i < chunks ? base + i : chunks - 1U;
                        const auto chunk = 256U * idx;
                        wave_raw_load<Kind>(input, gate, input_width, row, chunk, lane, g[i]);
                        // Reuse the lane's eight activation values for the up projection.
                        wave_raw_load<Kind, true>(g[i].act, up, input_width, row, chunk, lane, u[i]);
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
                    for (unsigned i = 0; i < Leaf.ahead; ++i) {
                        if (base + i >= chunks) break;
                        wave_raw_apply<Kind>(g[i], lane, partial[0]);
                        wave_raw_apply<Kind>(u[i], lane, partial[1]);
                    }
                }
            } else {
                const std::uint64_t pair[2] = {row, row};
                for (std::uint32_t chunk = 0; chunk < input_width; chunk += 256U)
                    kquant_wave_chunk<2U, Q4KBlock, kWaveLeafPairedWeights>(input, gate, input_width, pair, chunk, lane, partial, up);
            }
            wave_reduce_expert<Kind, Scatter>(partial[0], lane);
            wave_reduce_expert<Kind, Scatter>(partial[1], lane);
            if (lane == 0U)
                slots[2ULL * slot * output_width + out] = routed_activation_value(partial[0][0], partial[1][0]);
        }
        return;
    }
    const void* weights = role == 0U ? gate : up;
    std::uint64_t rows[Rows];
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r)
        rows[r] = static_cast<std::uint64_t>(expert) * output_width + (out + r < output_width ? out + r : out);
    if constexpr (Dot2) {
        static_assert(Rows == 1U);
        const float dot = wave_bf16_dot<Kind>(input, weights, input_width, rows[0], lane);
        if (lane == 0U) slots[static_cast<std::uint64_t>(blockIdx.y) * output_width + out] = dot;
        return;
    }
    if constexpr (Leaf.ahead > 0U) {
        // Loads-ahead trait (launch admits input_width % 256 == 0): Leaf.ahead chunks issued, then applied in order.
        static_assert(Rows == 1U && !Dot2 && !Leaf.stage_h32 && wave_ahead_kind<Kind>);
        const auto chunks = input_width / 256U;
        float partial[8] = {};
        for (std::uint32_t base = 0; base < chunks; base += Leaf.ahead) {
            WaveRawChunk<Kind, Input> raw[Leaf.ahead];
#pragma unroll
            for (unsigned i = 0; i < Leaf.ahead; ++i)
                wave_raw_load<Kind>(input, weights, input_width, rows[0], 256U * min(base + i, chunks - 1U), lane, raw[i]);
            __builtin_amdgcn_sched_barrier(0);  // every load of the group before the first FMA
#pragma unroll
            for (unsigned i = 0; i < Leaf.ahead; ++i)
                if (base + i < chunks) wave_raw_apply<Kind>(raw[i], lane, partial);
        }
        wave_reduce_expert<Kind, Scatter>(partial, lane);
        if (lane == 0U) slots[static_cast<std::uint64_t>(blockIdx.y) * output_width + out] = partial[0];
        return;
    }
    float partial[Rows][8] = {};
    wave_projection_leaves<Kind, Leaf.stage_h32>(input, weights, input_width, rows, lane, partial);
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        wave_reduce_expert<Kind, Scatter>(partial[r], lane);
        if (lane == 0U && out + r < output_width)
            slots[static_cast<std::uint64_t>(blockIdx.y) * output_width + out + r] = partial[r][0];
    }
}

// Same 256-leaf dot as the ordered down path. Only the independent slot dots run concurrently.
template <WeightKind Kind, WaveLeaf Leaf, bool Scatter>
__global__ __launch_bounds__(256) void wave_rows_grouped_k_down_kernel(
    const float* slots, const std::uint32_t* routes, const float* route_weights, std::uint32_t top_k,
    const void* weights, std::uint32_t width, std::uint32_t hidden_size, std::uint32_t experts,
    float* output, const std::uint32_t* status) {
    static_assert((Kind == WeightKind::q5_k || Kind == WeightKind::q6_k) && Leaf.ahead > 0U);
    __shared__ float dots[kThreads / 32U];
    const unsigned slot = threadIdx.x / 32U, lane = threadIdx.x % 32U, out = blockIdx.x;
    const auto expert = routes[slot];
    // No wave may exit before the barrier. The writer rejects invalid routes before reading their dots.
    if (*status == 0U && expert < experts) {
        const auto row = static_cast<std::uint64_t>(expert) * hidden_size + out;
        const auto* input = slots + 2ULL * slot * width;
        const auto chunks = width / 256U;
        float partial[8] = {};
        for (unsigned base = 0; base < chunks; base += Leaf.ahead) {
            WaveRawChunk<Kind, float> raw[Leaf.ahead];
#pragma unroll
            for (unsigned i = 0; i < Leaf.ahead; ++i)
                wave_raw_load<Kind>(input, weights, width, row, 256U * min(base + i, chunks - 1U), lane, raw[i]);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (unsigned i = 0; i < Leaf.ahead; ++i)
                if (base + i < chunks) wave_raw_apply<Kind>(raw[i], lane, partial);
        }
        wave_reduce_expert<Kind, Scatter>(partial, lane);
        if (lane == 0U) dots[slot] = partial[0];
    }
    __syncthreads();
    if (threadIdx.x == 0U && *status == 0U) {
        float current = 0.0F;
        for (unsigned s = 0; s < top_k; ++s) {
            if (routes[s] >= experts) return;
            current = current + dots[s] * route_weights[s];
        }
        output[out] = current;
    }
}

// moe-wave-rows: the top_k selected_down_accumulate_kernel launches as one wave per output row looping the slots in
// launch order. The incumbent chain o = o + dot_s * w_s from the cleared (+0) FP32 accumulation is kept in a register
// (current starts at +0.0F) with the same leaves, tree and epilogue expression; one store at the end.
// Rows = 2 (STRIX_QWEN_MOE_WAVE_PAIR): two output rows per wave, one chain each, slots in the same order.
template <unsigned Rows, WeightKind Kind, bool Dot2 = false, WaveLeaf Leaf = kWaveLeafIncumbent, bool Scatter = false>
__global__ __launch_bounds__(256) void wave_rows_down_accumulate_kernel(
    const float* slots, const std::uint32_t* route_indices, const float* route_weights,
    std::uint32_t top_k, const void* weights, std::uint32_t intermediate_size, std::uint32_t hidden_size,
    std::uint32_t expert_count, float* output, const std::uint32_t* status) {
    if (*status != 0U) return;
    const auto lane = static_cast<std::uint32_t>(threadIdx.x) % 32U;
    const auto out = (static_cast<std::uint32_t>(blockIdx.x) * 8U + static_cast<std::uint32_t>(threadIdx.x) / 32U) * Rows;
    if (out >= hidden_size) return;
    if constexpr (Leaf.h256_a8) {
        static_assert(Rows == 1U && !Dot2);
        float current = 0.0F;
        for (std::uint32_t slot = 0U; slot < top_k; ++slot) {
            const auto expert = route_indices[slot];
            if (expert >= expert_count) return;
            const auto row = static_cast<std::uint64_t>(expert) * hidden_size + out;
            const auto offset = row * weight::Q4G64Storage::row_bytes(intermediate_size);
            const auto* a8 = slots + (2ULL * slot + 1U) * intermediate_size;
            const float dot = core::iu4r::dot_row(static_cast<const std::uint8_t*>(weights) + offset, a8,
                intermediate_size, lane);
            if (lane == 0U) current = current + dot * route_weights[slot];
        }
        if (lane == 0U) output[out] = current;
        return;
    }
    if constexpr (Leaf.ahead > 0U) {
        // Loads-ahead trait (launch admits intermediate_size % 256 == 0): the (slot, chunk) payloads in launch order,
        // Leaf.ahead at a time; per slot the incumbent's cleared partial, leaves, tree and `current + dot * weight`.
        static_assert(Rows == 1U && !Dot2 && !Leaf.stage_h32 && wave_ahead_kind<Kind>);
        for (std::uint32_t slot = 0; slot < top_k; ++slot)
            if (route_indices[slot] >= expert_count) return;  // the incumbent stops at the first invalid slot, unstored
        const auto chunks = intermediate_size / 256U, total = top_k * chunks;
        float current = 0.0F;
        float partial[8] = {};
        for (std::uint32_t base = 0; base < total; base += Leaf.ahead) {
            WaveRawChunk<Kind, float> raw[Leaf.ahead];
            float weight[Leaf.ahead];
#pragma unroll
            for (unsigned i = 0; i < Leaf.ahead; ++i) {
                const auto t = min(base + i, total - 1U), slot = t / chunks;
                weight[i] = route_weights[slot];
                const auto row = static_cast<std::uint64_t>(route_indices[slot]) * hidden_size + out;
                wave_raw_load<Kind>(slots + 2ULL * slot * intermediate_size, weights, intermediate_size, row,
                    256U * (t % chunks), lane, raw[i]);
            }
            __builtin_amdgcn_sched_barrier(0);  // every load of the group before the first FMA
#pragma unroll
            for (unsigned i = 0; i < Leaf.ahead; ++i) {
                const auto t = base + i;
                if (t >= total) break;
                const auto chunk = t % chunks;
                if (chunk == 0U) {
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j) partial[j] = 0.0F;
                }
                wave_raw_apply<Kind>(raw[i], lane, partial);
                if (chunk + 1U == chunks) {
                    wave_reduce_expert<Kind, Scatter>(partial, lane);
                    if (lane == 0U) current = current + partial[0] * weight[i];
                }
            }
        }
        if (lane == 0U) output[out] = current;
        return;
    }
    float current[Rows];
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) current[r] = 0.0F;
    for (std::uint32_t slot = 0; slot < top_k; ++slot) {
        const auto expert = route_indices[slot];
        if (expert >= expert_count) return;  // the same-stream validator has already set status
        std::uint64_t rows[Rows];
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r)
            rows[r] = static_cast<std::uint64_t>(expert) * hidden_size + (out + r < hidden_size ? out + r : out);
        const float* intermediate = slots + 2ULL * slot * intermediate_size;
        if constexpr (Dot2) {
            static_assert(Rows == 1U);
            const float dot = wave_bf16_dot<Kind>(intermediate, weights, intermediate_size, rows[0], lane);
            if (lane == 0U) current[0] = current[0] + dot * route_weights[slot];
            continue;
        }
        float partial[Rows][8] = {};
        for (std::uint32_t chunk = 0; chunk < intermediate_size; chunk += 256U) {
            if (wave_block_chunk<Kind, Leaf.stage_h32>(intermediate, weights, intermediate_size, rows, chunk, lane, partial)) continue;
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) {
                const auto feature = wave_feature<Kind>(chunk, lane, j);
                if (feature < intermediate_size) {
                    const float a = load_expert_activation<Kind>(intermediate, feature);
#pragma unroll
                    for (unsigned r = 0; r < Rows; ++r)
                        wave_leaf_fma(partial[r][j], a, load_weight<Kind>(weights, intermediate_size, rows[r], feature));
                }
            }
        }
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            wave_reduce_expert<Kind, Scatter>(partial[r], lane);
            if (lane == 0U) current[r] = current[r] + partial[r][0] * route_weights[slot];
        }
    }
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r)
        if (lane == 0U && out + r < hidden_size) output[out + r] = current[r];
}
