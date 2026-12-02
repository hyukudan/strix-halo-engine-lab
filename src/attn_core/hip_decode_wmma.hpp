#pragma once

#include "prepared_bf16_packed_decode.hpp"
#include "strix/attn/hip_decode_wmma.hpp"
#include "strix/hip/legacy_launch.hpp"

#include <bit>
#include <cstdio>

namespace strix::attn_core::dense::packed_decode {

inline attn::HipDecodeWmma resolve_hip_decode_wmma(profile::Name tier) {
    const bool trial = envcfg::flag(attn::kHipDecodeWmmaLever.env.data(), false, EnvFlagMatch::exact);
    if (!trial || (tier != profile::Name::fast && tier != profile::Name::turbo)) return {};
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) return {};
    const std::string_view target = properties.gcnArchName;
    return attn::HipDecodeWmma::resolve(tier, target.substr(0U, target.find(':')), trial);
}

template <class Policy>
inline constexpr kv::Form wmma_kv_form = [] {
    if constexpr (DensePagedPieces<Policy>) return Policy::kv_form;
    else return kv::Form::bf16;
}();

template <class Policy>
inline constexpr bool wmma_supported = [] {
    if constexpr (!requires { Policy::kHipDecodeWmma; }) return false;
    else if constexpr (!Policy::kHipDecodeWmma || !supported<Policy> || Policy::Shape::dim != 128U) return false;
    else if constexpr (wmma_kv_form<Policy> == kv::Form::int8_token) return Policy::kPairedPagedKv;
    else return wmma_kv_form<Policy> == kv::Form::bf16;
}();

template <kv::Form Form, unsigned Pack>
inline void note_hip_decode_wmma() {
    static const int receipt = std::fprintf(stderr, "strix-hip-decode-wmma/v1 identity=%s kv=%s query_pack=%u event=enqueue\n",
        attn::HipDecodeWmma::identity, Form == kv::Form::int8_token ? "int8" : "bf16", Pack);
    static_cast<void>(receipt);
}

// Cooperating waves fill one tile for both 16-query panels. Each wave keeps
// its own softmax and V^T P^T accumulators, with query in the WMMA column.
// A single-panel launch uses the same schedule with one wave.
template <unsigned Panels, class Policy, class BaseArgs, class Lanes>
__global__ __launch_bounds__(Panels * wave_width) void flash_wmma(
    BaseArgs base, Lanes lanes, unsigned count, float* workspace, std::size_t lane_ws) {
    using S = typename Policy::Shape;
    constexpr unsigned D = S::dim, G = S::group, F = S::frags;
    constexpr unsigned pieces = D / 8U, query_pitch = D + 8U;
    constexpr unsigned pack = Panels * columns, block_threads = Panels * wave_width;
    constexpr auto operand = tile::Operand::bf16;
    constexpr bool int8 = wmma_kv_form<Policy> == kv::Form::int8_token;
    static_assert(G <= columns && wmma_supported<Policy> && (pack == 16U || pack == attn::HipDecodeWmma::query_pack));
    // A power-of-two segment keeps consecutive 8-row GQA3 windows whole when
    // several verify windows share a launch. Short real windows still end at
    // their cache boundary, and arbitrary wider windows span segments.
    constexpr unsigned segment_rows = Panels == 1U ? pack / G : std::bit_floor(pack / G);
    const unsigned first = blockIdx.x, kv_head = blockIdx.y, split = blockIdx.z;
    const unsigned rows = DecodeLaneTile::count<segment_rows>(first, count, [&](unsigned i) {
        return lanes.continues_window(i);
    });
    if (rows == 0U || skip_unreadable_prepared_lane<Policy>(base, lanes, first)) return;

    auto args = prepared_lane_args<Policy>(base, lanes, first);
    args.rows = rows;
    if (!Policy::valid(args)) {
        if (threadIdx.x == 0U && split == 0U) atomicOr(base.failure, 2U);
        return;
    }
    const unsigned begin = args.first_position, window = args.window;
    unsigned first_tile = UINT_MAX, last_tile = 0U;
    bool owns_split = false;
    for (unsigned r = 0U; r < rows; ++r) {
        const auto partition = decode_key_partition(begin + r, window);
        if (split >= partition.splits) continue;
        owns_split = true;
        const auto range = split_tiles(partition, split);
        if (range.begin == range.end) continue;
        first_tile = min(first_tile, range.begin);
        last_tile = max(last_tile, range.end);
    }
    if (!owns_split) return;

    const unsigned lane = threadIdx.x % wave_width, column = lane % columns, half = lane / columns;
    const unsigned query_index = threadIdx.x / wave_width * columns + column;
    const unsigned row = query_index / G, head = kv_head * G + query_index % G;
    const unsigned position = begin + min(row, rows - 1U);
    const auto partition = decode_key_partition(position, window);
    const auto range = split_tiles(partition, split);
    const bool write = row < rows && split < partition.splits;
    const unsigned lo = mask::window_lo(position, window);

    __shared__ __attribute__((aligned(16))) std::uint16_t q[pack * query_pitch];
    __shared__ tile::U4 k[columns * pieces];
    __shared__ __attribute__((aligned(16))) std::uint16_t v[D * columns];
    __shared__ float key_scale[int8 ? columns : 1U], value_scale[int8 ? columns : 1U];
    auto* const query = q + query_index * query_pitch;
    bool bad_query = false;
    if (write) {
        const auto* src = reinterpret_cast<const float4*>(Policy::query(args, row, head));
#pragma unroll
        for (unsigned f = 0U; f < F; ++f) {
            const unsigned d = f * 16U + half * 8U;
            const auto packet = tile::pack8<operand>(src[d / 4U], src[d / 4U + 1U]);
            *reinterpret_cast<tile::U4*>(query + d) = packet;
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i)
                bad_query |= (packet[i] & 0x7f800000U) == 0x7f800000U || (packet[i] & 0x7f80U) == 0x7f80U;
        }
    } else {
#pragma unroll
        for (unsigned f = 0U; f < F; ++f)
            *reinterpret_cast<tile::U4*>(query + f * 16U + half * 8U) = tile::U4{};
    }

    if (bad_query) atomicOr(base.failure, 4U);

    constexpr float neg_inf = -__builtin_huge_valf();
    float maximum = neg_inf, denominator = 0.0F;
    tile::Acc numerator[F];
#pragma unroll
    for (unsigned f = 0U; f < F; ++f) numerator[f] = tile::acc_zero();

    for (unsigned t = first_tile; t < last_tile; ++t) {
        const unsigned key_begin = t * columns;
        // Adjacent lanes read adjacent 8-component packets. Resolve each
        // page exactly as for the existing prepared flash, including wraps.
        const auto stage = [&](const auto& load) {
#pragma unroll 1
            for (unsigned i = threadIdx.x; i < columns * pieces; i += block_threads) {
                const unsigned key = i / pieces, piece = i % pieces;
                const auto [key_piece, value_piece] = load(key, piece);
                k[tile::piece_slot(key, piece, pieces)] = key_piece;
                stage_value_piece(v, key, piece, value_piece);
            }
        };
        struct PacketPair { tile::U4 k, v; };
        if constexpr (DensePagedPieces<Policy>) {
            const auto page = Policy::read_kv_tile_pieces(args, key_begin, kv_head);
            stage([&](unsigned key, unsigned piece) -> PacketPair {
                const bool valid = key >= page.begin && key < page.end;
                const auto pointer = [&](bool value) {
                    return !valid ? nullptr : page.block ? page.template row_pointer<true>(key, value)
                                                        : page.template row_pointer<false>(key, value);
                };
                const auto* k_row = pointer(false);
                const auto* v_row = pointer(true);
                if constexpr (int8) {
                    const auto key_head = HipPagedInt8Head::bind(page.layout, k_row, kv_head);
                    const auto value_head = HipPagedInt8Head::bind(page.layout, v_row, kv_head);
                    if (piece == 0U) {
                        key_scale[key] = key_head.scale;
                        value_scale[key] = value_head.scale;
                    }
                    return {key_head.template load_unscaled<tile::U4>(piece * 8U),
                            value_head.template load_unscaled<tile::U4>(piece * 8U)};
                } else {
                    const auto load = [&](const std::uint8_t* src) -> tile::U4 {
                        return src ? reinterpret_cast<const tile::U4*>(page.layout.codes(src, kv_head))[piece]
                                   : tile::U4{};
                    };
                    return {load(k_row), load(v_row)};
                }
            });
        } else {
            stage([&](unsigned key, unsigned piece) -> PacketPair {
                return {reinterpret_cast<const tile::U4*>(Policy::key(args, key_begin + key, kv_head))[piece],
                        reinterpret_cast<const tile::U4*>(Policy::value(args, key_begin + key, kv_head))[piece]};
            });
        }
        __syncthreads();

        // A whole wave skips an unused query panel. Within a live panel all
        // lanes execute the shuffles and WMMA, even on a partially live tile.
        if (query_index - column < rows * G) {
            tile::Acc even_score = tile::acc_zero(), odd_score = tile::acc_zero();
#pragma unroll 1
            for (unsigned f = 0U; f < F; f += 2U) {
                even_score = tile::mma<operand>(tile::frag_swz(k, column, f, pieces),
                    tile::frag32(query + f * 16U), even_score);
                odd_score = tile::mma<operand>(tile::frag_swz(k, column, f + 1U, pieces),
                    tile::frag32(query + (f + 1U) * 16U), odd_score);
            }
            auto score = even_score + odd_score;

            const bool active = write && t >= range.begin && t < range.end;
            const bool whole = active && key_begin >= lo && key_begin + columns - 1U <= position;
            const unsigned last_key = key_begin + columns - 1U;
            const bool bias_tile = args.relative_bias.extent != 0U &&
                (last_key >= position || position - last_key < args.relative_bias.extent);
            float next_max = maximum;
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) {
                const unsigned offset = tile::acc_row(e, lane), key = key_begin + offset;
                const bool visible = whole || (active && key >= lo && key <= position);
                if (visible) {
                    float scale = Policy::kScaleLog2;
                    if constexpr (int8) scale *= key_scale[offset];
                    score[e] *= scale;
                    if constexpr (DenseScoreBias<Policy>) {
                        if (bias_tile) score[e] += Policy::score_bias(args, row, head, position, key) * 1.4426950408889634F;
                    }
                } else {
                    score[e] = neg_inf;
                }
                next_max = max(next_max, score[e]);
            }
            next_max = max(next_max, __shfl_xor(next_max, 16, 32));
            const float alpha = active ? __builtin_amdgcn_exp2f(maximum - next_max) : 1.0F;
            float sum = 0.0F;
            std::uint32_t pair[4];
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i) {
                float a = active ? __builtin_amdgcn_exp2f(score[2U * i] - next_max) : 0.0F;
                float b = active ? __builtin_amdgcn_exp2f(score[2U * i + 1U] - next_max) : 0.0F;
                sum += a + b;
                if constexpr (int8) {
                    a *= value_scale[4U * i + half];
                    b *= value_scale[4U * i + half + 2U];
                }
                pair[i] = tile::pack2<operand>(a, b);
            }
            denominator = denominator * alpha + (sum + __shfl_xor(sum, 16, 32));
            maximum = next_max;
            tile::Frag p;
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i) {
                const auto other = __shfl_xor(pair[i], 16, 32);
                const auto even = half == 0U ? pair[i] : other;
                const auto odd = half == 0U ? other : pair[i];
                p[4U * i] = static_cast<std::uint16_t>(even);
                p[4U * i + 1U] = static_cast<std::uint16_t>(odd);
                p[4U * i + 2U] = static_cast<std::uint16_t>(even >> 16U);
                p[4U * i + 3U] = static_cast<std::uint16_t>(odd >> 16U);
            }
#pragma unroll
            for (unsigned f = 0U; f < F; ++f) {
                numerator[f] = tile::mma<operand>(tile::frag_slot32(v, f * 16U + column), p, numerator[f] * alpha);
                // Keep one V fragment live while advancing the accumulator file.
                asm volatile("" : "+v"(numerator[f]));
            }
        }
        __syncthreads();
    }

    if (!write) return;
    SinkRebase sink;
    float* output = nullptr;
    const bool partial = partition.splits > 1U;
    if (partial) {
        const unsigned heads = args.kv_heads * G;
        auto* scratch = workspace + std::size_t(first + row) * lane_ws;
        const auto record = std::size_t(split) * heads + head;
        output = scratch + record * D;
        if (half == 0U) {
            auto* stats = scratch + std::size_t(partition.splits) * heads * D + record * 2U;
            stats[0] = maximum;
            stats[1] = denominator;
        }
    } else {
        output = Policy::out(args, row, head);
        if constexpr (DenseRebasedSink<Policy>) {
            sink.add(Policy::sink(args, row, head) * 1.4426950408889634F - maximum, denominator);
        } else if constexpr (DenseSink<Policy>) {
            denominator += __builtin_amdgcn_exp2f(Policy::sink(args, row, head) * 1.4426950408889634F - maximum);
        }
    }

    bool bad_value = false;
#pragma unroll
    for (unsigned f = 0U; f < F; ++f) {
#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) {
            float value = numerator[f][e];
            if (!partial) {
                value = sink.divide(value, denominator);
                bad_value |= (__builtin_bit_cast(unsigned, value) & 0x7f800000U) == 0x7f800000U;
            }
            output[f * columns + tile::acc_row(e, lane)] = value;
        }
    }
    if (bad_value) atomicOr(base.failure, 1U);
}

template <class Policy, class BaseArgs, class Lanes>
hipError_t launch_wmma(BaseArgs base, Lanes lanes, unsigned count, unsigned splits, hipStream_t stream,
                       float* workspace, std::size_t lane_ws) {
    const dim3 grid(count, base.kv_heads, splits);
    const auto launch = [&]<unsigned Panels> {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_wmma<Panels, Policy, BaseArgs, Lanes>),
                            grid, dim3(Panels * wave_width), 0, stream, base, lanes, count, workspace, lane_ws);
        const auto status = hipGetLastError();
        if (status == hipSuccess) note_hip_decode_wmma<wmma_kv_form<Policy>, Panels * columns>();
        return status;
    };
    return count > columns / Policy::Shape::group ? launch.template operator()<2U>() : launch.template operator()<1U>();
}

} // namespace strix::attn_core::dense::packed_decode
