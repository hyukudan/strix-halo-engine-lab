#pragma once

#include "decode_lane_tile.hpp"
#include "dense_flash_prefill.hpp"
#include "hip_decode_wmma_plan.hpp"
#include "hip_paged_lowbit_read.hpp"
#include "strix/env_flags.hpp"
#include "strix/kv_storage.hpp"

namespace strix::attn_core::dense {

inline bool packed_hip_decode_attention_enabled(bool lowbit_paged = false) {
    static const bool enabled = envcfg::flag("STRIX_HIP_PACKED_DECODE_ATTENTION", true, EnvFlagMatch::exact);
    if (!enabled || !lowbit_paged) return enabled;
    static const bool lowbit = envcfg::flag("STRIX_HIP_PACKED_LOWBIT_KV", true, EnvFlagMatch::exact);
    return lowbit;
}

template <class Lanes>
__device__ __forceinline__ bool prepared_lane_reads(const Lanes& lanes, unsigned index) {
    if constexpr (requires { lanes.reads(index); }) return lanes.reads(index);
    else return true;
}

// Captured paged padding can name a slot that has no KV allocation. Publish
// its output before any address resolution. The corresponding combine exits.
template <class Policy, class BaseArgs, class Lanes>
__device__ __forceinline__ bool skip_unreadable_prepared_lane(const BaseArgs& base, const Lanes& lanes, unsigned index) {
    if (prepared_lane_reads(lanes, index)) return false;
    if (blockIdx.y == 0U && blockIdx.z == 0U) {
        constexpr unsigned per_head = Policy::Shape::group * Policy::Shape::dim;
        const auto width = std::size_t(base.kv_heads) * per_head;
        auto* output = base.output + std::size_t(index) * width;
        for (auto col = std::size_t(threadIdx.x); col < width; col += blockDim.x) output[col] = 0.0F;
    }
    return true;
}

namespace packed_decode {

inline constexpr unsigned wave_width = 32U;
inline constexpr unsigned columns = 16U;
inline constexpr unsigned value_fragments = 4U;

template <class Policy>
inline constexpr unsigned waves = 1U + (Policy::Shape::frags - 1U) / value_fragments;

template <class Policy>
inline constexpr unsigned threads = wave_width * waves<Policy>;

// Select the incumbent flash only for singleton windows below the WMMA
// crossover. The WMMA launch owns padding in a mixed dispatch.
template <class Lanes>
struct WmmaShortLanes : Lanes {
    static constexpr bool kWmmaShortSingletons = true;
    bool independent;
    unsigned short_keys;  // HipDecodeWmma::short_keys() of the paired WMMA launch

    __device__ bool continues_window(unsigned index) const {
        return !independent && Lanes::continues_window(index);
    }
};

template <class Policy>
inline constexpr bool lowbit_paged = [] {
    if constexpr (DensePagedPieces<Policy> && requires { Policy::kv_form; }) {
        // The E4M3 group-32 form decodes through the same read_piece as the 4-bit forms; without it the FP8 KV
        // (--kv fp8) took the spilling flash_lanes fallback.
        return Policy::kv_form == kv::Form::int4_g16 || Policy::kv_form == kv::Form::nvfp4_g16_row ||
               Policy::kv_form == kv::Form::nvfp4_g16_paged || Policy::kv_form == kv::Form::e4m3_e8m0_g32;
    }
    return false;
}();

// Keep the incumbent prepared row split, including its empty tail splits.
__device__ __forceinline__ mask::Range split_tiles(DecodeKeyPartition p, unsigned split) {
    if (split >= p.splits) return {p.end, p.end};
    return {split == 0U ? p.begin : p.split_end(split - 1U), p.split_end(split)};
}

template <class Policy>
inline constexpr bool supported = [] {
    if constexpr (requires { Policy::kv_form; }) {
        if (Policy::kv_form != kv::Form::bf16 && Policy::kv_form != kv::Form::int8_token && !lowbit_paged<Policy>)
            return false;
    }
    return threads<Policy> <= 1024U && Policy::Shape::group <= columns && Policy::Shape::split == 1U &&
           Policy::kOp == tile::Operand::bf16 && DenseValueRows<Policy> && !DenseProjectedBias<Policy> &&
           !DenseRopeKey<Policy> && !DenseCanonicalDecode<Policy> && terms_of<Policy>::value == 1U;
}();

// A and B have the same K-fragment layout in both half-waves. The two
// independent accumulation chains match the ordinary prepared row kernel.
template <unsigned Frags, bool SplitKeys, class Load>
__device__ __forceinline__ tile::Acc score(const std::uint16_t* query, const Load& load, unsigned lane) {
    constexpr auto operand = tile::Operand::bf16;
    tile::Acc even = tile::acc_zero(), odd = tile::acc_zero();
    const auto key_fragment = [&](unsigned f) {
        tile::U4 lo, hi;
        if constexpr (SplitKeys) {
            // Both halves of wave32 need identical K fragments. Each half
            // decodes eight columns, then shares them across the wave.
            const auto part = load(f * 16U + (lane / columns) * 8U, false);
            const int column = static_cast<int>(lane % columns);
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i) {
                lo[i] = __shfl(part[i], column, 32);
                hi[i] = __shfl(part[i], column + static_cast<int>(columns), 32);
            }
        } else {
            lo = load(f * 16U, false);
            hi = load(f * 16U + 8U, false);
        }
        tile::Frag k;
        __builtin_memcpy(&k, &lo, 16U);
        __builtin_memcpy(reinterpret_cast<char*>(&k) + 16U, &hi, 16U);
        return k;
    };
    const auto accumulate = [&](unsigned f) {
        even = tile::mma<operand>(key_fragment(f), tile::frag32(query + f * 16U), even);
        if (f + 1U < Frags) odd = tile::mma<operand>(key_fragment(f + 1U), tile::frag32(query + (f + 1U) * 16U), odd);
    };
    if constexpr (SplitKeys) {
        // Bound the dequantization live range between the two score chains.
#pragma unroll 1
        for (unsigned f = 0U; f < Frags; f += 2U) accumulate(f);
    } else {
#pragma unroll
        for (unsigned f = 0U; f < Frags; f += 2U) accumulate(f);
    }
    return even + odd;
}

// At an edge, different query positions may require different zero padding
// in the V operand. Select only the accumulator cells owned by this mask.
__device__ __forceinline__ void accumulate_values(tile::Acc& result, tile::Acc prior, tile::Frag probability,
                                                tile::Frag value, unsigned owners, unsigned lane) {
    const auto next = tile::mma<tile::Operand::bf16>(probability, value, prior);
#pragma unroll
    for (unsigned e = 0U; e < 8U; ++e) {
        if ((owners >> tile::acc_row(e, lane)) & 1U) result[e] = next[e];
    }
}

// Each work-group owns one KV head, query-window segment and split. Its
// score wave reads K straight into WMMA registers. The waves share the
// probability fragment and own different V dimensions of the same tile.
template <class Policy, class BaseArgs, class Lanes>
__global__ __launch_bounds__(threads<Policy>) void flash(BaseArgs base, Lanes lanes, unsigned count,
                                                        float* workspace, std::size_t lane_ws) {
    using S = typename Policy::Shape;
    constexpr unsigned D = S::dim, G = S::group, F = S::frags;
    constexpr unsigned VF = F < value_fragments ? F : value_fragments;
    constexpr auto operand = tile::Operand::bf16;
    const unsigned first = blockIdx.x, kv_head = blockIdx.y, split = blockIdx.z;
    const unsigned rows = [&] {
        if constexpr (requires { Lanes::kWmmaShortSingletons; }) {
            if (!prepared_lane_reads(lanes, first) || (first != 0U && lanes.continues_window(first)) ||
                (first + 1U < count && lanes.continues_window(first + 1U))) return 0U;
            return 1U;
        } else {
            return DecodeLaneTile::count<columns / G>(first, count, [&](unsigned i) {
                return lanes.continues_window(i);
            });
        }
    }();
    if (rows == 0U || skip_unreadable_prepared_lane<Policy>(base, lanes, first)) return;

    auto args = prepared_lane_args<Policy>(base, lanes, first);
    args.rows = rows;
    if constexpr (requires { Lanes::kWmmaShortSingletons; }) {
        if (!hip_decode_wmma_short(args.first_position, args.window, lanes.short_keys)) return;
    }
    if (!Policy::valid(args)) {
        if (threadIdx.x == 0U && split == 0U) atomicOr(base.failure, 2U);
        return;
    }
    const unsigned begin = args.first_position, window = args.window;
    unsigned first_tile = UINT_MAX, last_tile = 0U;
    bool owns_split = false;
    for (unsigned row = 0U; row < rows; ++row) {
        const auto partition = decode_key_partition(begin + row, window, args.split_fill);
        if (split >= partition.splits) continue;
        owns_split = true;
        const auto tiles = split_tiles(partition, split);
        if (tiles.begin == tiles.end) continue;
        first_tile = min(first_tile, tiles.begin);
        last_tile = max(last_tile, tiles.end);
    }
    if (!owns_split) return;

    const unsigned lane = threadIdx.x % wave_width, column = lane % columns, half = lane / columns;
    const unsigned wave = threadIdx.x / wave_width, first_value_frag = wave * VF;
    const bool live = column < rows * G;
    const unsigned row = column / G, head = kv_head * G + column % G;
    const unsigned position = begin + min(row, rows - 1U);
    const auto partition = decode_key_partition(position, window, args.split_fill);
    const auto tiles = split_tiles(partition, split);
    const bool write = live && split < partition.splits;
    const unsigned lo = mask::window_lo(position, window), hi = position + 1U;
    bool bad_query = false;
    constexpr unsigned q_pitch = D + 8U;
    __shared__ __attribute__((aligned(16))) std::uint16_t query_tile[columns * q_pitch];
    if (wave == 0U) {
        const auto* query = write ? reinterpret_cast<const float4*>(Policy::query(args, row, head)) : nullptr;
#pragma unroll
        for (unsigned f = 0U; f < F; ++f) {
            const unsigned d = 2U * (2U * f + half);
            const auto piece = write ? tile::pack8<operand>(query[d], query[d + 1U]) : tile::U4{};
            *reinterpret_cast<tile::U4*>(query_tile + column * q_pitch + 8U * (2U * f + half)) = piece;
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i)
                bad_query |= (piece[i] & 0x7f800000U) == 0x7f800000U || (piece[i] & 0x7f80U) == 0x7f80U;
        }
    }
    __syncthreads();
    tile::Acc values[VF];
#pragma unroll
    for (unsigned f = 0U; f < VF; ++f) values[f] = tile::acc_zero();

    constexpr float neg_inf = -__builtin_huge_valf();
    float maximum = neg_inf, denominator = 0.0F;
    __shared__ __attribute__((aligned(16))) std::uint16_t value_tile[D * columns];
    __shared__ __attribute__((aligned(16))) tile::Frag probability_tile[columns];
    __shared__ float row_scale[columns];
    [[maybe_unused]] PagedTileCursor page_cursor;
    for (unsigned t = first_tile; t < last_tile; ++t) {
        const unsigned key_begin = t * columns, key_end = key_begin + columns;
        const bool active = write && t >= tiles.begin && t < tiles.end;
        const auto tile_score = [&]<bool SplitKeys = false>(const auto& load) {
            const auto stage = [&](unsigned step) {
                const unsigned f = first_value_frag + step;
                if (f >= F) return;
                const unsigned chunk = f * 2U + half;
                stage_value_piece(value_tile, column, chunk, load(chunk * 8U, true));
            };
            if constexpr (SplitKeys) {
#pragma unroll 1
                for (unsigned step = 0U; step < VF; ++step) stage(step);
            } else {
#pragma unroll
                for (unsigned step = 0U; step < VF; ++step) stage(step);
            }
            return wave == 0U ? score<F, SplitKeys>(query_tile + column * q_pitch, load, lane) : tile::acc_zero();
        };
        const auto direct = [&](const std::uint16_t* k, const std::uint16_t* v) {
            return tile_score([&](unsigned d, bool value) {
                return *reinterpret_cast<const tile::U4*>((value ? v : k) + d);
            });
        };
        const auto scores = [&] {
            if constexpr (DenseCachedPagedInt8<Policy>) {
                const auto page = Policy::read_kv_tile_pieces(args, key_begin, kv_head, page_cursor);
                const auto* token = page.int8_token_base(column);
                const auto key = HipPagedInt8Head::bind(page.layout,
                    wave == 0U && token ? token + page.pages.key_offset : nullptr, kv_head);
                const auto value = HipPagedInt8Head::bind(page.layout,
                    token ? token + page.pages.value_offset : nullptr, kv_head);
                return tile_score.template operator()<true>([&](unsigned d, bool values) {
                    return (values ? value : key).template load<tile::U4>(d);
                });
            } else if constexpr (DensePagedPieces<Policy>) {
                const auto page = Policy::read_kv_tile_pieces(args, key_begin, kv_head);
                const auto pointer = [&](bool value) -> const std::uint8_t* {
                    if (column < page.begin || column >= page.end) return nullptr;
                    return page.block ? page.template row_pointer<true>(column, value)
                                      : page.template row_pointer<false>(column, value);
                };
                const auto* v = pointer(true);
                const auto* k = wave == 0U ? pointer(false) : nullptr;
                if constexpr (Policy::kv_form == kv::Form::bf16) {
                    const auto head_row = [&](const std::uint8_t* src) {
                        return src ? reinterpret_cast<const std::uint16_t*>(page.layout.codes(src, kv_head))
                                   : args.zero_padding;
                    };
                    return direct(head_row(k), head_row(v));
                } else if constexpr (requires { requires Policy::kPairedPagedKv; }) {
                    const auto key = HipPagedHead<Policy::kv_form>::bind(page.layout, k, kv_head);
                    const auto value = HipPagedHead<Policy::kv_form>::bind(page.layout, v, kv_head);
                    return tile_score.template operator()<true>([&](unsigned d, bool values) {
                        return (values ? value : key).template load<tile::U4>(d);
                    });
                } else {
                    return tile_score([&](unsigned d, bool value) {
                        const auto* src = value ? v : k;
                        return src ? attn::kv_grouped_rows::read_piece<tile::U4>(page.layout, src, kv_head, d) : tile::U4{};
                    });
                }
            } else {
                const auto* v = Policy::value(args, key_begin + column, kv_head);
                const auto* k = wave == 0U ? Policy::key(args, key_begin + column, kv_head) : nullptr;
                return direct(k, v);
            }
        }();
        if (wave == 0U) {
            float logits[8];
            lane_score_order(scores, half, logits);
            float next_max = maximum;
#pragma unroll
            for (unsigned i = 0U; i < 8U; ++i) {
                const unsigned key = key_begin + half * 8U + i;
                const bool visible = active && key >= lo && key < hi;
                logits[i] = visible ? logits[i] * Policy::kScaleLog2 : neg_inf;
                if constexpr (DenseScoreBias<Policy>) {
                    if (visible) logits[i] += Policy::score_bias(args, row, head, position, key) * 1.4426950408889634F;
                }
                next_max = logits[i] > next_max ? logits[i] : next_max;
            }
            const auto other_max = __shfl_xor(next_max, 16, 32);
            next_max = other_max > next_max ? other_max : next_max;
            const float alpha = active ? __builtin_amdgcn_exp2f(maximum - next_max) : 1.0F;
            float weights[8];
#pragma unroll
            for (unsigned i = 0U; i < 8U; ++i)
                weights[i] = active ? __builtin_amdgcn_exp2f(logits[i] - next_max) : 0.0F;
            float sum = 0.0F;
            const auto probability = lane_probability_fragment<operand>(weights, half, sum);
            if (active) {
                denominator = denominator * alpha + sum;
                maximum = next_max;
            }
            if (half == 0U) {
                probability_tile[column] = probability;
                row_scale[column] = alpha;
            }
        }
        __syncthreads();
        const auto probability = probability_tile[column];
        const float alpha = row_scale[column];

        const bool rescale = __any(alpha != 1.0F);
        float scale[8];
        if (rescale) {
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) scale[e] = tile::row_bcast(alpha, e, lane);
        }
        constexpr unsigned column_mask = (1U << columns) - 1U;
        const auto active_columns = static_cast<unsigned>(__ballot(active)) & column_mask;
        const auto whole_columns = static_cast<unsigned>(__ballot(active && lo <= key_begin && hi >= key_end)) & column_mask;
        const unsigned edge_columns = active_columns ^ whole_columns;
#pragma unroll
        for (unsigned f = 0U; f < VF; ++f) {
            const unsigned out_frag = first_value_frag + f;
            if (out_frag >= F) continue;
            auto prior = values[f];
            if (rescale) {
#pragma unroll
                for (unsigned e = 0U; e < 8U; ++e) prior[e] *= scale[e];
            }
            const auto v = tile::frag_slot32(value_tile, out_frag * 16U + column);
            if (whole_columns != 0U) accumulate_values(values[f], prior, probability, v, whole_columns, lane);
            if (edge_columns != 0U) {
                constexpr unsigned one_row = (1U << G) - 1U;
                for (unsigned r = 0U; r < rows; ++r) {
                    const unsigned owners = edge_columns & (one_row << (r * G));
                    if (owners == 0U) continue;
                    const unsigned end = begin + r + 1U, start = mask::window_lo(end - 1U, window);
                    auto masked = v;
#pragma unroll
                    for (unsigned k = 0U; k < columns; ++k) {
                        if (key_begin + k < start || key_begin + k >= end) masked[k] = 0U;
                    }
                    accumulate_values(values[f], prior, probability, masked, owners, lane);
                }
            }
        }
        __syncthreads();
    }

    struct OutputRow {
        float* output;
        float denominator;
        float half_scale;
        bool partial;
    };
    __shared__ OutputRow outputs[columns];
    if (wave == 0U && half == 0U) {
        OutputRow out{nullptr, denominator, 1.0F, partition.splits > 1U};
        if (write) {
            if (out.partial) {
                // The partial plane follows the local launch grid, just
                // like flash_lanes and combine_lanes. The cache keeps
                // its full row stride for a subrange of KV groups.
                const unsigned heads = gridDim.y * G;
                auto* scratch = workspace + std::size_t(first + row) * lane_ws;
                out.output = scratch + (std::size_t(split) * heads + head) * D;
                auto* st = scratch + std::size_t(partition.splits) * heads * D + (std::size_t(split) * heads + head) * 2U;
                st[0] = maximum;
                st[1] = denominator;
            } else {
                out.output = Policy::out(args, row, head);
                if constexpr (DenseRebasedSink<Policy>) {
                    SinkRebase rebase;
                    rebase.add(Policy::sink(args, row, head) * 1.4426950408889634F - maximum, out.denominator);
                    out.half_scale = rebase.half_scale;
                } else if constexpr (DenseSink<Policy>) {
                    out.denominator += __builtin_amdgcn_exp2f(
                        Policy::sink(args, row, head) * 1.4426950408889634F - maximum);
                }
            }
        }
        outputs[column] = out;
    }
    __syncthreads();

    bool bad_value = false;
#pragma unroll
    for (unsigned e = 0U; e < 8U; ++e) {
        const auto out = outputs[tile::acc_row(e, lane)];
        if (!out.output) continue;
#pragma unroll
        for (unsigned f = 0U; f < VF; ++f) {
            const unsigned out_frag = first_value_frag + f;
            if (out_frag >= F) continue;
            float value = values[f][e];
            if (!out.partial) {
                if constexpr (DenseRebasedSink<Policy>) value = SinkRebase{out.half_scale}.divide(value, out.denominator);
                else value /= out.denominator;
                bad_value |= (__builtin_bit_cast(unsigned, value) & 0x7f800000U) == 0x7f800000U;
            }
            out.output[16U * out_frag + column] = value;
        }
    }
    if (bad_value) atomicOr(base.failure, 1U);
    if (bad_query) atomicOr(base.failure, 4U);
}

} // namespace packed_decode
} // namespace strix::attn_core::dense
