#pragma once

#include "strix/lowprec/contract.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_KV_Q_DEVICE __device__ __forceinline__
#define STRIX_KV_Q_HD __host__ __device__
#else
#define STRIX_KV_Q_DEVICE inline
#define STRIX_KV_Q_HD
#endif

namespace strix::lowprec::kv_q {

// Numerical contract of the tiled candidate. Native Q has one FP32 scale
// per query row. K uses its stored scales at each group boundary. PV folds
// each token's V scale into P before a second quantization per query row,
// key tile and value scale group. The denominator uses unrounded FP32 P.
// The fallback rounds Q, expanded K/V and P to BF16 before the products.
// Published rows and computed scale products and scores must be finite.
inline constexpr unsigned tile_rows = 16U;
inline constexpr unsigned group_size = format_info(Format::nvfp4).default_scale.group_size;

inline constexpr Operand int8_g16{Format::int8, {ScaleGranularity::group, ScaleEncoding::fp32, group_size}};
inline constexpr Operand int4_g16{Format::int4, {ScaleGranularity::group, ScaleEncoding::fp32, group_size}};
inline constexpr Operand fp8_token{Format::fp8_e4m3, {ScaleGranularity::token_head, ScaleEncoding::fp32}};
inline constexpr Operand nvfp4{Format::nvfp4};
inline constexpr Operand bf16{Format::bf16};

inline constexpr bool supported(Operand op) {
    return op == bf16 || op == int8_g16 || op == int4_g16 || op == nvfp4 || op == fp8_token ||
           op == Operand{Format::fp8_e4m3, {ScaleGranularity::row, ScaleEncoding::fp32}};
}

STRIX_KV_Q_HD inline constexpr bool key_visible(const auto& args, std::size_t query_row, std::size_t key_row) {
    if (args.selection.key_limits && key_row >= args.selection.key_limits[query_row]) return false;
    const std::uint64_t q = args.query_position + query_row;
    const std::uint64_t k = args.kv_position + key_row;
    if (k > q) return !args.causal;
    return args.window == 0U || q - k < args.window;
}

STRIX_KV_Q_HD inline constexpr unsigned tiles(unsigned rows) {
    return rows / tile_rows + (rows % tile_rows != 0U ? 1U : 0U);
}

inline bool bind_plane(OperandView& view, Operand op, std::size_t rows, std::size_t cols, std::size_t heads) {
    operand::Bound bound;
    if (!operand::bind(op, view, rows, cols, bound, heads)) return false;
    view = bound.view;
    return true;
}

inline bool bind_read(const KvQReadContract& contract, KvQReadArgs& args) {
    const auto& selection = args.selection;
    constexpr auto limit = std::numeric_limits<unsigned>::max() - 63U;
    const bool q_supported = contract.q == Operand{Format::fp32} || contract.q == bf16;
    if (!q_supported || contract.output != Format::fp32 || !supported(contract.k) || !supported(contract.v) ||
        !valid(contract) || !std::isfinite(args.softmax_scale) || args.head_dim == 0U || args.head_dim > limit ||
        args.value_dim == 0U || args.value_dim > limit || args.query_rows > limit || args.kv_rows > limit ||
        args.query_heads == 0U || args.query_heads > 65535U || args.kv_heads == 0U ||
        args.query_heads % args.kv_heads != 0U ||
        (selection.map && args.kv_rows != 0U && selection.physical_rows == 0U) ||
        selection.physical_rows > limit ||
        (args.query_rows != 0U && args.query_rows - 1U > UINT64_MAX - args.query_position) ||
        (args.kv_rows != 0U && args.kv_rows - 1U > UINT64_MAX - args.kv_position)) return false;
    if (args.query_rows == 0U) return true;
    const auto physical_rows = selection.map ? selection.physical_rows : args.kv_rows;
    if (args.kv_rows != 0U && (!bind_plane(args.k, contract.k, physical_rows, args.head_dim, args.kv_heads) ||
                              !bind_plane(args.v, contract.v, physical_rows, args.value_dim, args.kv_heads))) return false;
    const auto value_bytes = args.value_dim * sizeof(float);
    if (!args.output.data || reinterpret_cast<std::uintptr_t>(args.output.data) % alignof(float) != 0U ||
        args.output.row_stride_bytes % alignof(float) != 0U || args.output.plane_stride_bytes % alignof(float) != 0U)
        return false;
    return operand::detail::bind_bytes(args.output.data, args.query_rows, args.query_heads, value_bytes,
                                       args.output.row_stride_bytes, args.output.plane_stride_bytes) &&
           bind_plane(args.q, contract.q, args.query_rows, args.head_dim, args.query_heads);
}

inline bool valid_read(const KvQReadContract& contract, KvQReadArgs args) {
    return bind_read(contract, args);
}

inline constexpr bool native_contract(const KvQReadContract& contract, Format format) {
    if (contract.k.format != format || contract.v.format != format) return false;
    if (format == Format::bf16)
        return contract.q == bf16 && contract.accumulate == Accumulate::fp32 &&
               contract.rounding == Rounding::nearest_even;
    const bool integer = format == Format::int4 || format == Format::int8;
    return contract.accumulate == (integer ? Accumulate::i32_then_fp32 : Accumulate::fp32) &&
           contract.rounding == Rounding::nearest_even_saturate;
}

namespace detail {
namespace sf = weight::scalar_float;

struct Read {
    operand::Bound query, k, v;
    OutputView output;
    KvQRowSelection selection;
    unsigned query_rows, key_rows, key_width, value_width, physical_rows;
    std::uint64_t query_position, kv_position, window;
    float score_scale;
    bool causal;
};

STRIX_KV_Q_DEVICE const void* byte_offset(const void* address, std::size_t offset) {
    return address ? static_cast<const std::uint8_t*>(address) + offset : nullptr;
}

STRIX_KV_Q_DEVICE OperandView plane(OperandView view, unsigned index) {
    view.data = byte_offset(view.data, std::size_t(index) * view.plane_stride_bytes);
    view.scales = byte_offset(view.scales, std::size_t(index) * view.scale_plane_stride_bytes);
    return view;
}

STRIX_KV_Q_DEVICE Read bind_head(const KvQReadArgs& args, const KvQReadContract& contract, unsigned query_head) {
    const auto& selection = args.selection;
    const auto kv_head = static_cast<unsigned>(query_head / (args.query_heads / args.kv_heads));
    OutputView output = args.output;
    output.data = static_cast<std::uint8_t*>(output.data) + std::size_t(query_head) * output.plane_stride_bytes;
    return {{contract.q, plane(args.q, query_head)}, {contract.k, plane(args.k, kv_head)},
            {contract.v, plane(args.v, kv_head)}, output, selection,
            static_cast<unsigned>(args.query_rows), static_cast<unsigned>(args.kv_rows),
            static_cast<unsigned>(args.head_dim), static_cast<unsigned>(args.value_dim),
            static_cast<unsigned>(selection.map ? selection.physical_rows : args.kv_rows),
            args.query_position, args.kv_position, args.window, args.softmax_scale, args.causal};
}

template <Format F>
STRIX_KV_Q_DEVICE float value_scale(const operand::Bound& bound, unsigned row, unsigned d) {
    const float scale = operand::scale(bound, row, d);
    if constexpr (F == Format::nvfp4) return scale * *bound.view.outer_scales;
    else return scale;
}

struct Scratch {
    float scores[tile_rows * tile_rows];
    float product[tile_rows * tile_rows];
    float folded[tile_rows * tile_rows];
    float query_scale[tile_rows], running_max[tile_rows], sum[tile_rows], alpha[tile_rows];
    float probability_scale[tile_rows];
    std::uint32_t physical[tile_rows];
    bool live[tile_rows];
};

inline constexpr std::size_t shared_bytes(unsigned value_width) {
    return sizeof(Scratch) + sizeof(float) * tile_rows * static_cast<std::size_t>(value_width);
}

template <Format F>
STRIX_KV_Q_DEVICE constexpr unsigned code_word_bits() {
    if constexpr (F == Format::bf16) return 16U;
    if constexpr (F == Format::int4 || F == Format::nvfp4) return 4U;
    return 8U;
}

template <Format F>
STRIX_KV_Q_DEVICE unsigned pack_code(float x, float s) {
    if constexpr (F == Format::bf16) {
        return sf::bf16_encode(x);
    } else {
        const float u = s == 0.0F ? 0.0F : x / s;
        if constexpr (F == Format::fp8_e4m3) return sf::e4m3_encode(u);
        if constexpr (F == Format::nvfp4) return sf::e2m1_encode(u);
        constexpr int limit = F == Format::int4 ? 7 : 127;
        const float clamped = fminf(static_cast<float>(limit), fmaxf(static_cast<float>(-limit), u));
        const auto integer = static_cast<int>(rintf(clamped));
        return static_cast<unsigned>(integer) & ((1U << code_word_bits<F>()) - 1U);
    }
}

template <Format F>
STRIX_KV_Q_DEVICE float amplitude_scale(float amax) {
    if constexpr (F == Format::bf16) return 1.0F;
    if constexpr (F == Format::int4) return amax / 7.0F;
    if constexpr (F == Format::fp8_e4m3) return amax / 448.0F;
    if constexpr (F == Format::nvfp4) return amax / 6.0F;
    return amax / 127.0F;
}

template <Format F>
STRIX_KV_Q_DEVICE std::uint32_t word(const auto& values, unsigned row, unsigned start) {
    constexpr unsigned bits = code_word_bits<F>();
    std::uint32_t out = 0;
    for (unsigned j = 0; j < 32U / bits; ++j) out |= values(row, start + j) << (bits * j);
    return out;
}

// Scalar BF16 product for targets without a supported BF16 fragment ABI.
STRIX_KV_Q_DEVICE void scalar_bf16(unsigned lane, const auto& a, const auto& b, float* product) {
    for (unsigned i = lane; i < tile_rows * tile_rows; i += 32U) {
        float sum = 0.0F;
        for (unsigned k = 0; k < tile_rows; ++k) {
            const float x = sf::u2f(a(i / tile_rows, k) << 16U);
            const float y = sf::u2f(b(i % tile_rows, k) << 16U);
            sum = fmaf(x, y, sum);
        }
        product[i] = sum;
    }
}

STRIX_KV_Q_DEVICE float maximum(float a, float b) { return fmaxf(a, b); }


#if defined(__HIPCC__) || defined(__CUDACC__)
// Backend supplies one 16x16 product with a format-specific K step. The inputs
// are indexed as rows of A and rows of B^T. The warp publishes FP32 partials
// (exactly widened i32 for signed integer products) in row-major order.
template <class Backend, Format F>
STRIX_KV_Q_DEVICE void run_tile(const Read& args, unsigned first_query, unsigned lane, Scratch& s, float* accum) {
    constexpr bool fallback = F == Format::bf16;
    constexpr unsigned key_step = Backend::template key_step<F>();
    const float negative_infinity = sf::u2f(0xff800000U);
    const unsigned live_queries = args.query_rows - first_query;
    const unsigned rows = live_queries < tile_rows ? live_queries : tile_rows;
    const auto kv_index = [](unsigned row, unsigned column) { return row * tile_rows + column; };
    const auto no_scale = [](unsigned, unsigned) { return 0x38U; }; // E4M3 one
    const auto query_live = [&](unsigned row) { return first_query + row < args.query_rows; };
    const auto query = [&](unsigned row, unsigned feature) {
        return query_live(row) && feature < args.key_width
                   ? operand::value(args.query, first_query + row, feature)
                   : 0.0F;
    };
    const auto visible = [&](unsigned row, unsigned key) {
        return query_live(row) && key_visible(args, first_query + row, key);
    };

    if (lane < tile_rows) {
        float amax = 0.0F;
        if constexpr (!fallback)
            for (unsigned d = 0; d < args.key_width; ++d) amax = maximum(amax, fabsf(query(lane, d)));
        s.query_scale[lane] = amplitude_scale<F>(amax);
        s.running_max[lane] = negative_infinity;
        s.sum[lane] = 0.0F;
    }
    const std::size_t output_elements = std::size_t(tile_rows) * args.value_width;
    for (std::size_t i = lane; i < output_elements; i += 32U) accum[i] = 0.0F;
    Backend::sync();

    const std::uint64_t earliest = args.query_position + first_query;
    const std::uint64_t latest = earliest + (rows - 1U);
    std::uint64_t end = args.key_rows;
    if (args.causal) {
        if (latest < args.kv_position) end = 0;
        else if (latest - args.kv_position < end) end = latest - args.kv_position + 1U;
    }
    const std::uint64_t past = earliest > args.kv_position ? earliest - args.kv_position : 0U;
    const std::uint64_t begin = args.window != 0U && past >= args.window ? past - args.window + 1U : 0U;
    for (unsigned block = begin >= end ? tiles(static_cast<unsigned>(end))
                                      : static_cast<unsigned>(begin) / tile_rows;
         block < tiles(static_cast<unsigned>(end)); ++block) {
        const unsigned first_key = block * tile_rows;
        if (lane < tile_rows) {
            const unsigned row = first_key + lane;
            bool used = false;
            if (row >= begin && row < end) {
                for (unsigned q = 0; q < rows; ++q) used = used || visible(q, row);
            }
            const unsigned physical = used && args.selection.map ? args.selection.map[row] : row;
            s.physical[lane] = physical;
            s.live[lane] = used && physical < args.physical_rows;
        }
        for (unsigned i = lane; i < tile_rows * tile_rows; i += 32U) s.scores[i] = 0.0F;
        Backend::sync();

        const unsigned k_steps = args.key_width / key_step + (args.key_width % key_step != 0U ? 1U : 0U);
        for (unsigned step = 0; step < k_steps; ++step) {
            const unsigned feature = step * key_step;
            const auto qa = [&](unsigned row, unsigned d) {
                return pack_code<F>(query(row, feature + d), s.query_scale[row]);
            };
            const auto kb = [&](unsigned key, unsigned d) {
                if (!s.live[key] || feature + d >= args.key_width) return 0U;
                if constexpr (fallback)
                    return static_cast<unsigned>(sf::bf16_encode(operand::value(args.k, s.physical[key], feature + d)));
                else return operand::raw_code(args.k, s.physical[key], feature + d);
            };
            const auto ks = [&](unsigned key, unsigned group) {
                const unsigned d = feature + group * group_size;
                return s.live[key] && d < args.key_width ? operand::raw_scale(args.k, s.physical[key], d) : 0U;
            };
            Backend::template product<F>(lane, qa, kb, no_scale, ks, s.product);
            Backend::sync();
            for (unsigned i = lane; i < tile_rows * tile_rows; i += 32U) {
                const unsigned row = i / tile_rows, key = i % tile_rows;
                if constexpr (fallback) {
                    s.scores[i] += s.product[i];
                } else if (s.live[key]) {
                    const float scale = F == Format::nvfp4 ? *args.k.view.outer_scales
                                                         : value_scale<F>(args.k, s.physical[key], feature);
                    s.scores[i] = fmaf(s.product[i], s.query_scale[row] * scale, s.scores[i]);
                }
            }
            Backend::sync();
        }

        if (lane < tile_rows) {
            auto* p = s.scores + lane * tile_rows;
            float tile_max = negative_infinity;
            for (unsigned j = 0; j < tile_rows; ++j) {
                p[j] = s.live[j] && visible(lane, first_key + j) ? p[j] * args.score_scale : negative_infinity;
                tile_max = maximum(tile_max, p[j]);
            }
            const float next_max = maximum(s.running_max[lane], tile_max);
            const float alpha = tile_max == negative_infinity ? 1.0F : expf(s.running_max[lane] - next_max);
            float sum = 0.0F;
            for (unsigned j = 0; j < tile_rows; ++j) {
                p[j] = p[j] == negative_infinity ? 0.0F : expf(p[j] - next_max);
                sum += p[j];
            }
            s.alpha[lane] = alpha;
            s.sum[lane] = s.sum[lane] * alpha + sum;
            s.running_max[lane] = next_max;
        }
        Backend::sync();

        for (unsigned output_tile = 0; output_tile < tiles(args.value_width); ++output_tile) {
            const unsigned feature = output_tile * tile_rows;
            if constexpr (!fallback) {
                // A V scale depends on token and feature group. Multiply it into
                // P before quantizing; factoring one scale out of V's dot would
                // change the answer. The softmax denominator is always FP32 P.
                if (lane < tile_rows) {
                    float amax = 0.0F;
                    for (unsigned j = 0; j < tile_rows; ++j) {
                        const auto i = kv_index(lane, j);
                        const float p = s.scores[i];
                        const float folded = p == 0.0F ? 0.0F : p * value_scale<F>(args.v, s.physical[j], feature);
                        s.folded[i] = folded;
                        amax = maximum(amax, fabsf(folded));
                    }
                    s.probability_scale[lane] = amplitude_scale<F>(amax);
                }
                Backend::sync();
            }
            const auto pa = [&](unsigned row, unsigned key) {
                if (key >= tile_rows) return 0U;
                const unsigned i = kv_index(row, key);
                if constexpr (fallback) return pack_code<F>(s.scores[i], 1.0F);
                else return pack_code<F>(s.folded[i], s.probability_scale[row]);
            };
            const auto vb = [&](unsigned column, unsigned key) {
                const unsigned d = feature + column;
                if (key >= tile_rows || !s.live[key] || d >= args.value_width) return 0U;
                if constexpr (fallback)
                    return static_cast<unsigned>(sf::bf16_encode(operand::value(args.v, s.physical[key], d)));
                else return operand::raw_code(args.v, s.physical[key], d);
            };
            Backend::template product<F>(lane, pa, vb, no_scale, no_scale, s.product);
            Backend::sync();
            for (unsigned i = lane; i < tile_rows * tile_rows; i += 32U) {
                const unsigned row = i / tile_rows, column = feature + i % tile_rows;
                if (column >= args.value_width) continue;
                auto& out = accum[std::size_t(row) * args.value_width + column];
                const float scale = fallback ? 1.0F : s.probability_scale[row];
                out = fmaf(s.product[i], scale, s.alpha[row] * out);
            }
            Backend::sync();
        }
    }

    for (std::size_t i = lane; i < std::size_t(rows) * args.value_width; i += 32U) {
        const std::size_t row = i / args.value_width;
        auto* dst = static_cast<std::uint8_t*>(args.output.data) + (first_query + row) * args.output.row_stride_bytes;
        reinterpret_cast<float*>(dst)[i % args.value_width] =
            s.sum[row] == 0.0F ? 0.0F : accum[i] / s.sum[row];
    }
}
#endif
} // namespace detail
} // namespace strix::lowprec::kv_q

#undef STRIX_KV_Q_HD
#undef STRIX_KV_Q_DEVICE
