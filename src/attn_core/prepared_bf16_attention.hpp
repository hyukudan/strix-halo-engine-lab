#pragma once

#include "cache_rows.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "dense_flash_prefill.hpp"
#include "attn_core/paged_prepared_kv.hpp"
#include "strix/attn/paged_step_lanes.hpp"
#include "masks.hpp"
#include "prepared_bf16_lanes_plan.hpp"
#include "hip_decode_wmma.hpp"
#include "prepared_gqa_attention.hpp"
#include "relative_bias.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/state/lane_view.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>

namespace strix::attn_core::dense {

struct PreparedBf16Args {
    const float* queries;              // [query row][query head][dim]
    float* output;                     // [query row][query head][dim]
    const std::uint16_t* keys;         // [cache slot][KV head][dim]
    const std::uint16_t* values;       // [cache slot][KV head][dim]
    const std::uint16_t* zero_padding; // One zero BF16 head row for masked tile loads.
    unsigned* failure;
    unsigned rows;
    unsigned kv_heads;
    unsigned first_position;
    unsigned window;                   // Zero means full causal attention.
    unsigned cache_slots;
    bool wrapped;                      // Wrapped slot = absolute position % cache_slots.
    RelativeBiasRows relative_bias;
    AttentionSinkRows sinks;
};

struct PreparedBf16Cache {
    std::uint16_t* keys;    // [slot][KV head][dim] BF16
    std::uint16_t* values;  // [slot][KV head][dim] BF16
    const std::uint16_t* zero_padding;  // One zero BF16 head row for masked tile loads.
    unsigned slots;
    bool wrapped;
};

// FAST attention over prepared operands. The binding supplies kScaleLog2.
// All rows visible to the chunk must be resident before launch. Align Q, K, V,
// zero padding and any Split-K workspace to 16 bytes.
template <unsigned Dim, unsigned Group, bool WithBias, bool WithSink, unsigned Split = 1, unsigned Positions = 16,
          bool Bidirectional = false, bool Fp16QueryTwo = false, bool RowWindow = false>
struct PreparedBf16Policy {
    static_assert(Dim > 0 && Group > 0 && Positions > 0);
    static_assert(!Bidirectional || (!WithBias && !WithSink));
    static_assert(!RowWindow || Bidirectional);
    using Args = PreparedBf16Args;
    using Shape = dense::Shape<Dim, Group, Split, Positions>;
    static constexpr auto kOp = Fp16QueryTwo ? tile::Operand::f16 : tile::Operand::bf16;
    static constexpr bool kQueryTwo = Fp16QueryTwo;
    static constexpr bool kValueRows = true;
    static constexpr bool kRebaseSink = WithSink;

    __host__ __device__ static bool valid(const Args& a) {
        return a.keys && a.values && valid_geometry(a);
    }

    __host__ __device__ static bool valid_geometry(const Args& a) {
        constexpr unsigned last_tile_end = UINT_MAX - 15U;
        if (!a.queries || !a.output || !a.zero_padding || !a.failure ||
            a.rows == 0 || a.rows > UINT_MAX - (Positions - 1U) || a.kv_heads == 0 ||
            a.kv_heads > UINT_MAX / Group || a.first_position > last_tile_end ||
            a.rows > last_tile_end - a.first_position) return false;
        if constexpr (WithBias) {
            if (a.relative_bias.extent != 0 &&
                (!a.relative_bias.logits || a.relative_bias.heads != a.kv_heads * Group)) return false;
        }
        if constexpr (WithSink) {
            if (!a.sinks.logits || a.sinks.heads != a.kv_heads * Group) return false;
        }
        const unsigned end = a.first_position + a.rows;
        const unsigned first_visible = visible_begin(a);
        return a.wrapped ? a.window != 0 && a.cache_slots >= end - first_visible : a.cache_slots >= end;
    }

    __host__ __device__ static unsigned rows(const Args& a) { return a.rows; }
    __device__ static unsigned position(const Args& a) { return a.first_position; }
    __device__ static unsigned window(const Args& a) { return a.window; }
    __host__ __device__ static mask::Range key_range(const Args& a) requires(Bidirectional) {
        return mask::block_tile_range(a.first_position, a.rows, a.window, RowWindow);
    }
    __device__ static mask::Range row_key_range(const Args& a, unsigned row) requires(RowWindow) {
        return mask::block_row_range(a.first_position, a.rows, row, a.window);
    }
    __device__ static unsigned* failure(const Args& a) { return a.failure; }
    __device__ static const float* query(const Args& a, unsigned row, unsigned head) {
        return a.queries + query_offset(a, row, head);
    }
    __device__ static float* out(const Args& a, unsigned row, unsigned head) {
        return a.output + query_offset(a, row, head);
    }
    __device__ static const std::uint16_t* key(const Args& a, unsigned pos, unsigned head) {
        return cache_row(a, a.keys, pos, head);
    }
    __device__ static const std::uint16_t* value(const Args& a, unsigned pos, unsigned head) {
        return cache_row(a, a.values, pos, head);
    }
    __device__ static float score_bias(const Args& a, unsigned row, unsigned head, unsigned p, unsigned k)
        requires(WithBias) {
        return a.relative_bias.score_bias(row, head, p, k);
    }
    __device__ static float sink(const Args& a, unsigned row, unsigned head) requires(WithSink) {
        return a.sinks.sink(row, head);
    }

private:
    __host__ __device__ static unsigned visible_begin(const Args& a) {
        if constexpr (Bidirectional) return key_range(a).begin;
        else return mask::window_lo(a.first_position, a.window);
    }

    __device__ static std::size_t query_offset(const Args& a, unsigned row, unsigned head) {
        return (std::size_t(row) * a.kv_heads * Group + head) * Dim;
    }
    __device__ static const std::uint16_t* cache_row(const Args& a, const std::uint16_t* cache,
                                                    unsigned pos, unsigned head) {
        if (pos < visible_begin(a) || pos >= a.first_position + a.rows) {
            return a.zero_padding;
        }
        const unsigned slot = a.wrapped ? pos % a.cache_slots : pos;
        return cache + (std::size_t(slot) * a.kv_heads + head) * Dim;
    }
};

// The relative bias projected inside the flash (dense::DenseProjectedBias) instead of read from a
// [row][head][distance] image. Base is a PreparedBf16Policy without the image bias (WithBias false); its descriptor
// is the incumbent one plus the projection (PreparedBf16Args and the policies that use it are unchanged). Same
// logits and the same failure bit as the image and its producer (dense_flash_prefill.hpp).
struct PreparedBf16ProjectedArgs : PreparedBf16Args {
    RelativeBiasProjection relative_projection;
};

template <class Base, unsigned Width, unsigned MaxExtent>
struct PreparedBf16ProjectedBias : Base {
    static_assert(!dense::DenseScoreBias<Base>, "the base policy reads no bias image");
    using Args = PreparedBf16ProjectedArgs;
    static constexpr unsigned kBiasWidth = Width, kBiasMaxExtent = MaxExtent;

    __host__ __device__ static bool valid(const Args& a) {
        return Base::valid(a) && valid_projection(a);
    }
    __host__ __device__ static bool valid_projection(const Args& a) {
        const RelativeBiasProjection& p = a.relative_projection;
        return p.extent == 0U ||
            (p.features && p.weights && p.extent <= MaxExtent && p.extent % 8U == 0U &&
             p.heads == a.kv_heads * Base::Shape::group &&
             reinterpret_cast<std::uintptr_t>(p.features) % 16U == 0U &&
             reinterpret_cast<std::uintptr_t>(p.weights) % 16U == 0U);
    }
    __device__ static RelativeBiasProjection bias_projection(const Args& a) { return a.relative_projection; }
};

// Replay keeps the eager tile partition and merge order. The captured grid
// covers the maximum visible prefix and excess split blocks do no work.
template <class Policy>
struct PreparedBf16StepPolicy : Policy {
    struct Args : Policy::Args {
        const std::uint32_t* device_position;
    };

    __device__ static unsigned bind_device_step(Args& args) {
        args.first_position = *args.device_position;
        return small_row_key_splits(args.first_position, args.rows, args.window);
    }
};

// Position-indirect binding for bidirectional blocks. Enable Split only
// for a qualified numerical route. Both kernels derive the same live splits.
template <class Policy, bool RowWindow, bool Split>
struct PreparedBf16BlockPolicy : Policy {
    struct Args : PreparedBf16Args {
        const std::uint32_t* position;
    };
    static_assert(kKeySplitTargetKeys % 16U == 0U);

    __device__ static auto key_split_plan(const Args& args) requires(Split) {
        return block_key_split_plan(args.first_position, args.rows, args.window, RowWindow);
    }

    __device__ static unsigned bind_device_step(Args& args) {
        if (args.position) args.first_position = *args.position;
        if (!Policy::valid(args)) return 0U;
        if constexpr (Split) return key_split_plan(args).splits;
        else return 1U;
    }
};

// The caller enqueues the K/V stores for the descriptor's positions first.
template <class Policy, bool RowWindow>
hipError_t launch_prepared_bf16_block_replay(PreparedBf16Args args, const std::uint32_t* position,
    hipStream_t stream, std::span<float> workspace = {}) {
    if (!Policy::valid(args) || !position) return hipErrorInvalidValue;
    const auto heads = args.kv_heads * Policy::Shape::group;
    if (workspace.empty()) {
        using Replay = PreparedBf16BlockPolicy<Policy, RowWindow, false>;
        return launch<Replay, true>({args, position}, heads, stream);
    }
    const auto splits = block_key_split_capacity(args.rows, args.window);
    if (splits == 0U || workspace.size() / splits / heads / (Policy::Shape::dim + 2U) < args.rows)
        return hipErrorInvalidValue;
    using Replay = PreparedBf16BlockPolicy<Policy, RowWindow, true>;
    return launch<Replay, true>({args, position}, heads, stream, workspace.data(), splits);
}

template <class Policy>
bool can_launch_prepared_bf16(const typename Policy::Args& args, std::size_t workspace_size, unsigned splits) {
    if (!Policy::valid(args) || splits == 0) return false;
    using Shape = typename Policy::Shape;
    const unsigned heads = args.kv_heads * Shape::group;
    return splits == 1U || workspace_size / splits / heads / (Shape::dim + 2U) >= args.rows;
}

template <class Policy>
hipError_t launch_prepared_bf16(const typename Policy::Args& args, hipStream_t stream,
                                std::span<float> workspace = {}, unsigned splits = 1) {
    if (!can_launch_prepared_bf16<Policy>(args, workspace.size(), splits)) return hipErrorInvalidValue;
    using Shape = typename Policy::Shape;
    const unsigned heads = args.kv_heads * Shape::group;
    return launch<Policy, true>(args, heads, stream, workspace.data(), splits);
}

template <class Policy>
PreparedBf16Args bind_prepared_bf16(unsigned kv_heads, unsigned window, unsigned relative_extent,
                                    const PreparedGqaAttentionRows& rows, const PreparedBf16Cache& cache,
                                    unsigned* failure) {
    const unsigned heads = kv_heads * Policy::Shape::group;
    return {rows.queries, rows.output, cache.keys, cache.values, cache.zero_padding, failure,
            rows.count, kv_heads, rows.first_position, window, cache.slots, cache.wrapped,
            {rows.relative_logits, heads, relative_extent}, {rows.sinks, heads}};
}

template <class Policy, class Lanes>
hipError_t launch_prepared_lane_attention(PreparedBf16Args base, Lanes lanes, unsigned count,
    unsigned splits, hipStream_t stream, float* workspace, std::size_t lane_ws, attn::HipDecodeWmma wmma);

// Eager and captured scalar appends use the same lane arguments and combine
// records as a prepared cohort. The device position belongs to the replay.
struct PreparedSequenceLaneTable {
    const std::uint32_t* device_position;
    attn::kv_grouped_rows::Pages pages;

    __device__ bool continues_window(unsigned) const { return true; }

    template <class Policy>
    __device__ typename Policy::Args bind(const PreparedBf16Args& base, unsigned row) const {
        const unsigned position = device_position ? *device_position : base.first_position;
        using Shape = typename Policy::Shape;
        auto a = prepared_bf16_lane_args(base,
            {nullptr, nullptr, position + row, base.cache_slots, base.wrapped ? 1U : 0U},
            row, base.kv_heads * Shape::group, Shape::dim);
        a.keys = base.keys;
        a.values = base.values;
        if constexpr (DensePagedPieces<Policy>) return {a, pages};
        else return a;
    }
};

template <class Policy>
std::optional<hipError_t> try_launch_prepared_sequence_wmma(const typename Policy::Args& args, unsigned splits,
    const std::uint32_t* device_position, hipStream_t stream, std::span<float> workspace, attn::HipDecodeWmma wmma) {
    if constexpr (packed_decode::wmma_supported<Policy>) {
        using Shape = typename Policy::Shape;
        if (!wmma.admits(packed_decode::wmma_kv_form<Policy>) || !packed_hip_decode_attention_enabled() ||
            args.rows > attn::HipDecodeWmma::query_pack / Shape::group) return std::nullopt;
        const auto lane_ws = lane_workspace_floats(args.kv_heads * Shape::group, Shape::dim);
        const auto lane_splits = device_position ? splits : lane_key_splits(args.first_position + args.rows - 1U, args.window);
        if (lane_splits > splits || (args.rows > 1U && lane_splits > 1U && workspace.size() / args.rows < lane_ws))
            return std::nullopt;
        PreparedSequenceLaneTable table{device_position, {}};
        if constexpr (DensePagedPieces<Policy>) table.pages = args.pages;
        return launch_prepared_lane_attention<Policy>(args, table, args.rows, lane_splits, stream,
                                                      workspace.data(), lane_ws, wmma);
    }
    return std::nullopt;
}

// The K/V append and attention share the same cache view and stream. The caller
// owns the committed prefix and must discard or restore the append on failure.
template <class Policy, bool ProducersCheckBiasAndSinks = false>
hipError_t append_prepared_bf16(unsigned kv_heads, unsigned window, unsigned relative_extent,
                                 const PreparedGqaAttentionRows& rows, const PreparedBf16Cache& cache,
                                 unsigned* failure, hipStream_t stream, std::span<float> workspace,
                                 unsigned splits, const std::uint32_t* device_position = nullptr, bool kv_written = false,
                                 attn::HipDecodeWmma wmma = {}) {
    const auto attention = bind_prepared_bf16<Policy>(kv_heads, window, relative_extent, rows, cache, failure);
    if (!can_launch_prepared_bf16<Policy>(attention, workspace.size(), splits)) return hipErrorInvalidValue;

    const unsigned heads = kv_heads * Policy::Shape::group;
    const unsigned bound = window == 0U ? cache.slots : std::min(window, cache.slots);
    const unsigned max_splits = device_position ? small_row_key_splits(bound - 1U, 1U, window) : splits;
    if (device_position && (rows.count != 1U ||
        !can_launch_prepared_bf16<Policy>(attention, workspace.size(), max_splits))) return hipErrorInvalidValue;

    constexpr unsigned dim = Policy::Shape::dim;
    const unsigned width = kv_heads * dim;
    if (!kv_written) {
        const attn::cache_rows::Rows layout{width, cache.wrapped ? cache.slots : 0U};
        const auto status = attn_core::cache_rows::store_pair(
            {rows.keys, width, device_position, rows.first_position, rows.count, layout, cache.keys, failure},
            {rows.values, width, device_position, rows.first_position, rows.count, layout, cache.values, failure}, stream);
        if (status != hipSuccess) return status;
    }
    using Step = PreparedBf16StepPolicy<Policy>;
    const auto launched = [&] {
        if (const auto wmma_status = try_launch_prepared_sequence_wmma<Policy>(
                attention, max_splits, device_position, stream, workspace, wmma)) return *wmma_status;
        return device_position
            ? launch<Step, true>({attention, device_position}, heads, stream, workspace.data(), max_splits)
            : launch_prepared_bf16<Policy>(attention, stream, workspace, splits);
    }();
    if (launched != hipSuccess) return launched;
    // Cache stores check K/V. Flash checks Q and output. Unchecked external
    // producers also need a scan for relative logits and sinks hidden by masks.
    if constexpr (!ProducersCheckBiasAndSinks) {
        return enqueue_validate_prepared_finite(rows, kv_heads * Policy::Shape::group, kv_heads, dim,
                                                relative_extent, failure, stream);
    }
    return hipSuccess;
}

// The shared flash loop still owns the mask, score order, bias and sinks.
template <class Base, kv::Form F, bool PairedPagedKv = false>
struct PreparedPagedRowPolicy : Base {
    static_assert(!PairedPagedKv || ((F == kv::Form::int8_token || paged_kv::hip_paged_4bit(F)) &&
                                     Base::Shape::dim % 8U == 0U));
    struct Args : Base::Args {
        attn::kv_grouped_rows::Pages pages;
    };
    static constexpr auto kv_form = F;
    static constexpr bool kPagedPieces = true;
    static constexpr bool kPairedPagedKv = PairedPagedKv;
    static constexpr bool kKvStoreCanSkip = F != kv::Form::bf16;
    static constexpr bool kCacheInt8Pages = PairedPagedKv && F == kv::Form::int8_token;
    static constexpr bool kPrefetchPacked = PairedPagedKv;
    using KvPrefetchPiece = std::conditional_t<kCacheInt8Pages, HipPagedInt8Packet,
        std::conditional_t<kPrefetchPacked, HipPaged4BitPacket, U4>>;

    __device__ __forceinline__ static U4 expand_kv_piece(KvPrefetchPiece packet) requires kPrefetchPacked {
        return HipPagedHead<F>::template expand<U4>(packet);
    }

    __host__ __device__ static bool valid(const Args& a) {
        if (!a.pages || !Base::valid_geometry(a)) return false;
        if constexpr (DenseProjectedBias<Base>) {
            if (!Base::valid_projection(a)) return false;
        }
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (kKvStoreCanSkip) return *a.failure == 0U;
#endif
        return true;
    }

    struct Tile {
        attn::kv_grouped_rows::Pages pages;
        attn::kv_grouped_rows::Row<F> layout;
        std::uint8_t* block;
        unsigned slot, ring, head, begin, end;

        // Bind a key in [begin, end) once, before reading its fragments.
        template <bool Contiguous>
        __device__ __forceinline__ const std::uint8_t* row_pointer(unsigned row, bool value) const {
            namespace grouped = attn::kv_grouped_rows;
            if constexpr (Contiguous) {
                return pages.row_in_block(block, pages.row_index(slot) + row, value, layout.bytes());
            } else {
                return pages.row(grouped::physical_slot(slot + row, ring), value, layout.bytes());
            }
        }

        template <bool Contiguous>
        __device__ __forceinline__ HipPagedInt8Head int8_head(unsigned row, bool value) const requires kCacheInt8Pages {
            return row < begin || row >= end ? HipPagedInt8Head{}
                : HipPagedInt8Head::bind(layout, row_pointer<Contiguous>(row, value), head);
        }

        // Packed decode consumes K and V from the same token. Even when a
        // tile straddles a ring wrap, use one directory entry per token.
        __device__ __forceinline__ const std::uint8_t* int8_token_base(unsigned row) const requires kCacheInt8Pages {
            if (row < begin || row >= end) return nullptr;
            const auto physical = block ? slot + row : attn::kv_grouped_rows::physical_slot(slot + row, ring);
            const auto* page = block ? block : pages.block(physical);
            return page + pages.row_index(physical) * layout.bytes();
        }

        template <bool Contiguous>
        __device__ __forceinline__ KvPrefetchPiece piece(unsigned row, unsigned col, bool value) const {
            if (row < begin || row >= end) return {};
            const auto* src = row_pointer<Contiguous>(row, value);
            if constexpr (kPrefetchPacked)
                return HipPagedHead<F>::bind(layout, src, head).prefetch(col);
            else
                return attn::kv_grouped_rows::read_piece<U4>(layout, src, head, col);
        }
    };

    template <bool CachePage = false>
    __device__ __forceinline__ static Tile bind_kv_tile(const Args& a, unsigned key, unsigned head,
                                                       PagedTileCursor* cursor = nullptr) {
        namespace grouped = attn::kv_grouped_rows;
        constexpr unsigned rows = kDecodeKeyTileRows;
        const unsigned ring = a.wrapped ? a.cache_slots : 0U;
        const unsigned slot = grouped::physical_slot(key, ring);
        const unsigned lo = mask::window_lo(a.first_position, a.window);
        const unsigned end = a.first_position + a.rows;
        const unsigned begin = min(rows, max(key, lo) - key);
        const unsigned live = min(rows, max(key, end) - key);
        // Aligned tiles fit in one page in the full cache and standard window
        // rings. Small or unaligned rings can wrap inside a tile.
        const bool one_block = (ring == 0U || ring - slot >= rows) &&
                               a.pages.block_rows - a.pages.row_index(slot) >= rows;
        std::uint8_t* block = nullptr;
        if (one_block && begin < live) {
            if constexpr (CachePage) {
                // Consecutive aligned tiles reuse the same directory entry.
                const unsigned page = slot - a.pages.row_index(slot);
                if (cursor->page != page) {
                    cursor->block = a.pages.block(slot);
                    cursor->page = page;
                }
                block = cursor->block;
            } else {
                block = a.pages.block(slot);
            }
        }
        return {a.pages, {a.kv_heads, Base::Shape::dim}, block, slot, ring, head, begin, live};
    }

    __device__ static Tile read_kv_tile_pieces(const Args& a, unsigned key, unsigned head) {
        return bind_kv_tile(a, key, head);
    }

    __device__ __forceinline__ static Tile read_kv_tile_pieces(const Args& a, unsigned key, unsigned head,
                                                              PagedTileCursor& cursor) requires kCacheInt8Pages {
        return bind_kv_tile<true>(a, key, head, &cursor);
    }
};

template <unsigned Dim, class Run>
hipError_t dispatch_prepared_hip_pages(kv::Form form, const Run& run) {
    return attn::kv_grouped_rows::dispatch(form, [&]<kv::Form Form> {
        if constexpr (Form == kv::Form::int8_token && Dim % 8U == 0U) {
            if (hip_paged_int8_read_enabled()) return run.template operator()<Form, true>();
        } else if constexpr (paged_kv::hip_paged_4bit(Form) && Dim % 16U == 0U) {
            if (hip_paged_4bit_read_enabled()) return run.template operator()<Form, true>();
        }
        return run.template operator()<Form>();
    }, hipErrorNotSupported);
}

template <class Base, bool ProducersCheckBiasAndSinks = false>
hipError_t append_prepared_paged_rows(unsigned kv_heads, unsigned window, unsigned relative_extent,
                                      const PreparedGqaAttentionRows& rows, const PreparedBf16Cache& cache,
                                      attn::kv_grouped_rows::Pages pages, kv::Form form, unsigned* failure,
                                      hipStream_t stream, std::span<float> workspace, unsigned splits,
                                      const std::uint32_t* device_position = nullptr,
                                      RelativeBiasProjection projection = {}, bool kv_written = false,
                                      attn::HipDecodeWmma wmma = {}) {
    constexpr unsigned dim = Base::Shape::dim;
    const unsigned heads = kv_heads * Base::Shape::group;
    const auto base = bind_prepared_bf16<Base>(kv_heads, window, relative_extent, rows, cache, failure);
    const auto attention = [&] {
        if constexpr (DenseProjectedBias<Base>) return typename Base::Args{base, projection};
        else return base;
    }();
    if (kv_written && ((form != kv::Form::int8_token && !paged_kv::hip_paged_4bit(form)) ||
                       rows.count != 1U || dim != 128U)) return hipErrorInvalidValue;
    const paged_kv::Append store{pages, rows.keys, rows.values, rows.first_position, rows.count,
                                 kv_heads, dim, cache.slots, cache.wrapped, failure};
    if (!paged_kv::valid(store)) return hipErrorInvalidValue;
    const auto run = [&]<kv::Form F, bool PairedPagedKv = false>() {
        using Policy = PreparedPagedRowPolicy<Base, F, PairedPagedKv>;
        const typename Policy::Args args{attention, pages};
        const auto enqueue = [&] {
            const unsigned bound = window == 0U ? cache.slots : std::min(window, cache.slots);
            const unsigned max_splits = device_position ? small_row_key_splits(bound - 1U, 1U, window) : splits;
            if constexpr (DenseProjectedBias<Base>) {
                if (device_position) return hipErrorInvalidValue;
            }
            if (!can_launch_prepared_bf16<Policy>(args, workspace.size(), max_splits)) return hipErrorInvalidValue;
            if (!kv_written) {
                const auto status = paged_kv::enqueue<F>(store, stream, device_position);
                if (status != hipSuccess) return status;
            }
            if (const auto wmma_status = try_launch_prepared_sequence_wmma<Policy>(
                    args, max_splits, device_position, stream, workspace, wmma)) return *wmma_status;
            const auto dense = [&] {
                if constexpr (!DenseProjectedBias<Base>) {
                    if (device_position) {
                        using Step = PreparedBf16StepPolicy<Policy>;
                        return launch<Step, true>({args, device_position}, heads, stream, workspace.data(), max_splits);
                    }
                }
                return launch_prepared_bf16<Policy>(args, stream, workspace, splits);
            }();
            if constexpr (paged_kv::can_fuse<F>) {
                if (dense == hipSuccess) note_hip_paged_read<F, false, PairedPagedKv>();
            }
            return dense;
        };
        const auto result = enqueue();
        if (result != hipSuccess) return result;
        if constexpr (!ProducersCheckBiasAndSinks) {
            return enqueue_validate_prepared_finite(rows, heads, kv_heads, dim, relative_extent, failure, stream);
        }
        return hipSuccess;
    };
    if constexpr (DenseProjectedBias<Base>) {
        if (form != kv::Form::bf16) return hipErrorNotSupported;
        return run.template operator()<kv::Form::bf16>();
    } else {
        return dispatch_prepared_hip_pages<dim>(form, run);
    }
}

// Decode lanes (prepared_bf16_lanes_plan.hpp): lane l = blockIdx.x binds its one-row arguments and runs the single-row
// flash body with row block 0 and its own split count; work-groups above that count exit, as the step replay does.
struct PreparedBf16LaneTable {
    PreparedBf16Lane lane[kMaxPreparedBf16Lanes];
    __device__ const PreparedBf16Lane& operator[](unsigned l) const { return lane[l]; }
    __device__ bool continues_window(unsigned l) const {
        const auto& a = lane[l - 1U];
        const auto& b = lane[l];
        return a.keys == b.keys && a.values == b.values && a.cache_slots == b.cache_slots && a.wrapped == b.wrapped &&
               b.first_position == a.first_position + 1U;
    }
};

// Captured K/V planes are offsets in a stable slot directory. The descriptor
// supplies both the slot and the position on every execution.
struct PreparedBf16StepLanes {
    state::LaneView view;
    state::LanePlane keys, values;
    unsigned cache_slots;
    bool wrapped;
    unsigned first_lane = 0U;

    __device__ bool writes(unsigned l) const { return state::lane_writes(view, l + first_lane); }
    __device__ bool continues_window(unsigned l) const {
        return state::lane_continues_window(view, first_lane + l);
    }
    __device__ PreparedBf16Lane operator[](unsigned l) const {
        l += first_lane;
        return {state::lane_plane<std::uint16_t>(view, keys, l),
                state::lane_plane<std::uint16_t>(view, values, l),
                state::lane_position(view, l), cache_slots, wrapped ? 1U : 0U};
    }
};

struct PreparedBf16StepStores {
    PreparedBf16StepLanes lanes;
    unsigned width;

    __device__ bool writes(unsigned l) const { return lanes.writes(l); }
    __device__ cache_rows::LaneStore operator[](unsigned l) const {
        const auto lane = lanes[l];
        return {lane.keys, lane.values, lane.first_position, {width, lane.wrapped ? lane.cache_slots : 0U}};
    }
};

template <class Lanes>
struct PreparedPagedLaneTable {
    Lanes block;

    __device__ bool continues_window(unsigned i) const {
        const auto& a = block[i - 1U];
        const auto& b = block[i];
        return b.position == a.position + 1U && a.pages.blocks == b.pages.blocks &&
               a.pages.key_offset == b.pages.key_offset && a.pages.value_offset == b.pages.value_offset &&
               a.pages.affine.base == b.pages.affine.base && a.pages.affine.stride == b.pages.affine.stride &&
               a.pages.affine.blocks == b.pages.affine.blocks;
    }

    template <class Policy>
    __host__ __device__ typename Policy::Args bind(const PreparedBf16Args& base, unsigned index) const {
        const auto lane = block[index];
        return {prepared_bf16_lane_args(base, {nullptr, nullptr, lane.position, base.cache_slots,
                    base.wrapped ? 1U : 0U}, block.first_row + index,
                    base.kv_heads * Policy::Shape::group, Policy::Shape::dim), lane.pages};
    }
};

// The slot directory contains the stable page-table address. A graph binds
// the visit's offsets once and reads each replay's slot and position on device.
struct PreparedPagedStepLanes {
    state::LaneView view;
    state::LanePlane table;
    attn::kv_grouped_rows::Pages geometry;
    unsigned cache_slots;
    bool wrapped;
    unsigned first_lane = 0U;

    __device__ bool writes(unsigned index) const { return state::lane_writes(view, first_lane + index); }
    __device__ bool reads(unsigned index) const { return writes(index); }
    __device__ bool continues_window(unsigned index) const {
        return state::lane_continues_window(view, first_lane + index);
    }
    __device__ attn::kv_grouped_rows::Lane operator[](unsigned index) const {
        return attn::PagedStepLanes{view, table, geometry, first_lane, 0U}[index];
    }

    template <class Policy>
    __device__ typename Policy::Args bind(const PreparedBf16Args& base, unsigned index) const {
        const auto lane = (*this)[index];
        return {prepared_bf16_lane_args(base, {nullptr, nullptr, lane.position, cache_slots, wrapped ? 1U : 0U},
                    index, base.kv_heads * Policy::Shape::group, Policy::Shape::dim), lane.pages};
    }
};

template <class Policy, class Lanes>
__device__ auto prepared_lane_args(PreparedBf16Args base, const Lanes& lanes, unsigned index) {
    if constexpr (requires { lanes.template bind<Policy>(base, index); })
        return lanes.template bind<Policy>(base, index);
    else
        return prepared_bf16_lane_args(base, lanes[index], index, base.kv_heads * Policy::Shape::group,
                                        Policy::Shape::dim);
}

template <class Policy, class Lanes = PreparedBf16LaneTable>
__global__ __launch_bounds__(Policy::Shape::threads) __attribute__((amdgpu_waves_per_eu(waves_per_eu<Policy>())))
void flash_lanes(PreparedBf16Args base, Lanes table, float* ws, std::size_t lane_ws) {
    const unsigned index = blockIdx.x;
    if (skip_unreadable_prepared_lane<Policy>(base, table, index)) return;
    const auto a = prepared_lane_args<Policy>(base, table, index);
    const unsigned splits = lane_key_splits(a.first_position, a.window);
    if (blockIdx.z >= splits) return;
    flash_body<Policy>(a, splits > 1U ? ws + index * lane_ws : nullptr, splits, 0U, 0U);
}

template <class Policy, class Lanes = PreparedBf16LaneTable>
__global__ __launch_bounds__(Policy::Shape::dim / 4U)
void combine_lanes(PreparedBf16Args base, Lanes table, const float* ws, std::size_t lane_ws) {
    const unsigned index = blockIdx.x;
    if (!prepared_lane_reads(table, index)) return;
    const auto a = prepared_lane_args<Policy>(base, table, index);
    const unsigned splits = lane_key_splits(a.first_position, a.window);
    if (splits <= 1U) return;
    combine_body<Policy>(a, ws + index * lane_ws, splits, 0U, blockIdx.y, gridDim.y);
}

template <class Policy, class Lanes>
hipError_t launch_prepared_lane_attention(PreparedBf16Args base, Lanes lanes, unsigned count,
    unsigned splits, hipStream_t stream, float* workspace, std::size_t lane_ws, attn::HipDecodeWmma wmma) {
    using Shape = typename Policy::Shape;
    const dim3 grid(count, base.kv_heads, splits);
    constexpr bool can_pack = packed_decode::supported<Policy> &&
        requires(const Lanes& table) { table.continues_window(1U); };
    const bool packed = can_pack && packed_hip_decode_attention_enabled(packed_decode::lowbit_paged<Policy>);
    bool used_wmma = false;
    auto status = hipSuccess;
    if constexpr (can_pack) {
        if constexpr (packed_decode::wmma_supported<Policy>) {
            used_wmma = packed && wmma.admits(packed_decode::wmma_kv_form<Policy>);
            if (used_wmma) {
                status = packed_decode::launch_wmma<Policy>(base, lanes, count, splits, stream, workspace, lane_ws);
            }
        }
        if (packed && !used_wmma) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed_decode::flash<Policy, PreparedBf16Args, Lanes>),
                                 grid, dim3(packed_decode::threads<Policy>), 0, stream, base, lanes, count, workspace, lane_ws);
        }
    }
    if (!packed) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_lanes<Policy, Lanes>), grid, dim3(Shape::threads),
                             0, stream, base, lanes, workspace, lane_ws);
    }
    if (!used_wmma) status = hipGetLastError();
    if constexpr (DensePagedPieces<Policy> && requires { Policy::kPairedPagedKv; }) {
        if constexpr (paged_kv::can_fuse<Policy::kv_form>) {
            if (status == hipSuccess && !used_wmma) {
                if (packed) note_hip_paged_read<Policy::kv_form, true, Policy::kPairedPagedKv>();
                else note_hip_paged_read<Policy::kv_form, false, Policy::kPairedPagedKv>();
            }
        }
    }
    if (status != hipSuccess || splits <= 1U) return status;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (combine_lanes<Policy, Lanes>), dim3(count, base.kv_heads * Shape::group),
                         dim3(Shape::dim / 4U), 0, stream, base, lanes, static_cast<const float*>(workspace), lane_ws);
    return hipGetLastError();
}

// append_prepared_bf16<Policy, true> for every lane, in one store, one flash and (when a lane splits) one combine
// launch per kMaxPreparedBf16Lanes lanes. `image` is the packed lane image: lane l at row l of queries, keys, values,
// relative logits, sinks and output (image.count == lanes.size(); image.first_position is unused: every lane is
// bound and checked at its own first_position). The producers
// checked the relative logits and sinks (ProducersCheckBiasAndSinks). Each lane owns lane_workspace_floats of the
// Split-K workspace. Lanes write distinct caches, or one sequence's consecutive rows on one cache whose ring holds
// them (sequence_lane_caches). Every lane's output and cache bits are those of its one-lane
// append (prepared_bf16_lanes_plan.hpp): the cohort width changes the launch count, not the arithmetic.
template <class Policy>
hipError_t append_prepared_bf16_lanes(unsigned kv_heads, unsigned window, unsigned relative_extent,
                                       const PreparedGqaAttentionRows& image, std::span<const PreparedBf16Lane> lanes,
                                       const std::uint16_t* zero_padding, unsigned* failure, hipStream_t stream,
                                       std::span<float> workspace, attn::HipDecodeWmma wmma = {}) {
    using Shape = typename Policy::Shape;
    constexpr unsigned dim = Shape::dim;
    const unsigned heads = kv_heads * Shape::group;
    const unsigned width = kv_heads * dim;
    if (lanes.empty()) return hipSuccess;
    if (image.count != lanes.size() || !sequence_lane_caches(lanes, window)) return hipErrorInvalidValue;
    const std::size_t lane_ws = lane_workspace_floats(heads, dim);
    const unsigned per_launch = lanes_per_launch(workspace.size(), heads, dim);
    const unsigned max_splits = max_lane_key_splits(lanes, window);
    const unsigned step = max_splits > 1U ? per_launch : kMaxPreparedBf16Lanes;
    if (step == 0U) return hipErrorInvalidValue;

    PreparedGqaAttentionRows first = image;
    first.count = 1U;
    const auto bind_base = [&](std::size_t lane) {
        first.queries = image.queries + lane * heads * dim;
        first.output = image.output + lane * heads * dim;
        first.relative_logits = image.relative_logits ? image.relative_logits + lane * heads * relative_extent : nullptr;
        first.sinks = image.sinks ? image.sinks + lane * heads : nullptr;
        const auto& l = lanes[lane];
        first.first_position = l.first_position;  // Admission checks this lane's slot, not the image's.
        return bind_prepared_bf16<Policy>(kv_heads, window, relative_extent, first,
                                          {l.keys, l.values, zero_padding, l.cache_slots, l.wrapped != 0U}, failure);
    };
    // Admit every lane before any store.
    for (std::size_t lane = 0; lane < lanes.size(); ++lane) {
        const unsigned splits = lane_key_splits(lanes[lane].first_position, window);
        if (!can_launch_prepared_bf16<Policy>(bind_base(lane), splits > 1U ? lane_ws : 0U, splits))
            return hipErrorInvalidValue;
    }
    for (std::size_t begin = 0; begin < lanes.size(); begin += step) {
        const auto count = static_cast<unsigned>(std::min<std::size_t>(step, lanes.size() - begin));
        const auto chunk = lanes.subspan(begin, count);
        PreparedBf16LaneTable table{};
        attn_core::cache_rows::LaneStores stores{};
        for (unsigned l = 0; l < count; ++l) {
            table.lane[l] = chunk[l];
            stores.lane[l] = {chunk[l].keys, chunk[l].values, chunk[l].first_position,
                              {width, chunk[l].wrapped ? chunk[l].cache_slots : 0U}};
        }
        const auto base = bind_base(begin);
        auto status = attn_core::cache_rows::store_lanes(image.keys + begin * width, image.values + begin * width,
                                                         width, stores, count, failure, stream);
        if (status != hipSuccess) return status;
        const unsigned splits = max_lane_key_splits(chunk, window);
        auto* ws = splits > 1U ? workspace.data() : nullptr;
        status = launch_prepared_lane_attention<Policy>(base, table, count, splits, stream, ws, lane_ws, wmma);
        if (status != hipSuccess) return status;
    }
    return hipSuccess;
}

template <class Base, bool ProducersCheckBiasAndSinks = false>
hipError_t append_prepared_paged_lanes(unsigned kv_heads, unsigned window, unsigned relative_extent,
                                       const PreparedGqaAttentionRows& image, const PreparedBf16Cache& cache,
                                       std::span<const attn::kv_grouped_rows::Lane> lanes, kv::Form form,
                                       unsigned* failure, hipStream_t stream, std::span<float> workspace,
                                       attn::kv_grouped_rows::DeviceLaneBlock metadata = {},
                                       attn::HipDecodeWmma wmma = {}) {
    namespace grouped = attn::kv_grouped_rows;
    using Shape = typename Base::Shape;
    constexpr unsigned dim = Shape::dim;
    const unsigned heads = kv_heads * Shape::group;
    if (lanes.empty() || image.count != lanes.size() || !image.queries || !image.output ||
        (metadata.lanes ? metadata.count != image.count :
         !grouped::valid_lanes(lanes, cache.slots, cache.wrapped, window))) return hipErrorInvalidValue;
    const paged_kv::Append store{lanes.front().pages, image.keys, image.values, 0U, 1U,
                                 kv_heads, dim, cache.slots, cache.wrapped, failure};
    if (!paged_kv::valid(store)) return hipErrorInvalidValue;
    const auto base = bind_prepared_bf16<Base>(kv_heads, window, relative_extent, image, cache, failure);
    const auto lane_ws = lane_workspace_floats(heads, dim);
    unsigned max_splits = 1U;
    for (const auto& lane : lanes) max_splits = std::max(max_splits, lane_key_splits(lane.position, window));
    const auto step = max_splits > 1U ? lanes_per_launch(workspace.size(), heads, dim) : grouped::lane_block_width;
    if (step == 0U) return hipErrorInvalidValue;
    return dispatch_prepared_hip_pages<Base::Shape::dim>(form, [&]<kv::Form F, bool PairedPagedKv = false>() {
        using Policy = PreparedPagedRowPolicy<Base, F, PairedPagedKv>;
        const auto count = static_cast<unsigned>(lanes.size());
        for (const auto& lane : lanes) {
            auto geometry = base;
            geometry.rows = 1U;
            geometry.first_position = lane.position;
            if (!Policy::valid({geometry, lane.pages})) return hipErrorInvalidValue;
        }
        const auto enqueue_store = [&]<class Lanes>(const Lanes& block) {
            return paged_kv::enqueue_lanes<F>(store, block, stream);
        };
        // All lanes own their append positions before this call. The Split-KV
        // workspace limits attention batches, but the writer needs no workspace.
        const bool visit_store = step < count && paged_kv::hip_visit_store_enabled(F, dim);
        if (visit_store) {
            for (unsigned first = 0U; first < count;) {
                const unsigned width = std::min(count - first, grouped::lane_block_width);
                metadata.first_row = first;
                metadata.count = width;
                const auto status = metadata.lanes ? enqueue_store(metadata) :
                    enqueue_store(grouped::lane_block(lanes, first, width));
                if (status != hipSuccess) return status;
                first += width;
            }
            if constexpr (paged_kv::can_fuse<F>) paged_kv::note_hip_visit_store<F>();
        }
        const auto launch = [&]<class Lanes>(const Lanes& block, unsigned splits) {
            using Table = PreparedPagedLaneTable<Lanes>;
            const Table table{block};
            if (!visit_store) {
                const auto status = enqueue_store(block);
                if (status != hipSuccess) return status;
            }
            auto* ws = splits > 1U ? workspace.data() : nullptr;
            return launch_prepared_lane_attention<Policy>(base, table, block.count, splits, stream, ws, lane_ws, wmma);
        };
        for (unsigned first = 0U; first < count;) {
            const auto width = std::min({count - first, step, grouped::lane_block_width});
            unsigned splits = 1U;
            for (const auto& lane : lanes.subspan(first, width))
                splits = std::max(splits, lane_key_splits(lane.position, window));
            metadata.first_row = first;
            metadata.count = width;
            const auto status = metadata.lanes ? launch(metadata, splits) : launch(grouped::lane_block(lanes, first, width), splits);
            if (status != hipSuccess) return status;
            first += width;
        }
        if constexpr (!ProducersCheckBiasAndSinks) {
            return enqueue_validate_prepared_finite(image, heads, kv_heads, dim, relative_extent, failure, stream);
        }
        return hipSuccess;
    });
}

// Replay dispatch covers the largest visible key span. Eager callers with
// known positions may pass their live split ceiling. Each lane still derives
// its own partition and ascending merge order from the device position.
// The caller admits the per-slot geometry and all concurrent K/V writes.
template <class Policy, class Lanes = PreparedBf16StepLanes>
hipError_t append_prepared_bf16_step_lanes(unsigned kv_heads, unsigned window, unsigned relative_extent,
                                          const PreparedGqaAttentionRows& image, Lanes lanes,
                                          const std::uint16_t* zero_padding, unsigned* failure, hipStream_t stream,
                                          std::span<float> workspace, unsigned eager_splits = 0U,
                                          attn::HipDecodeWmma wmma = {}) {
    using Shape = typename Policy::Shape;
    constexpr unsigned dim = Shape::dim;
    const unsigned heads = kv_heads * Shape::group;
    const unsigned width = kv_heads * dim;
    if (image.count == 0U || image.count != lanes.view.lanes || lanes.cache_slots == 0U ||
        !image.queries || !image.output || !image.keys || !image.values || !zero_padding || !failure)
        return hipErrorInvalidValue;
    const unsigned visible = window == 0U ? lanes.cache_slots : std::min(window, lanes.cache_slots);
    const unsigned splits = eager_splits ? eager_splits : lane_key_splits(visible - 1U, window);
    const auto lane_ws = lane_workspace_floats(heads, dim);
    const unsigned per_launch = splits > 1U ? lanes_per_launch(workspace.size(), heads, dim) : kMaxPreparedBf16Lanes;
    if (per_launch == 0U) return hipErrorInvalidValue;
    constexpr bool paged = std::is_same_v<Lanes, PreparedPagedStepLanes>;
    const auto enqueue_paged = [&](unsigned begin, unsigned count) {
        if constexpr (paged) {
            const paged_kv::Append store{{}, image.keys, image.values, 0U, count, kv_heads, dim,
                                         lanes.cache_slots, lanes.wrapped, failure};
            return paged_kv::enqueue_lanes<Policy::kv_form>(store,
                attn::PagedStepLanes{lanes.view, lanes.table, lanes.geometry, begin, count}, stream);
        } else {
            return hipErrorNotSupported;
        }
    };
    bool visit_store = false;
    if constexpr (paged) {
        if constexpr (paged_kv::can_fuse<Policy::kv_form>) {
            visit_store = per_launch < image.count && image.count <= 65535U &&
                          paged_kv::hip_visit_store_enabled(Policy::kv_form, dim);
            if (visit_store) {
                const auto status = enqueue_paged(0U, image.count);
                if (status != hipSuccess) return status;
                paged_kv::note_hip_visit_store<Policy::kv_form>();
            }
        }
    }
    for (unsigned begin = 0; begin < image.count; begin += per_launch) {
        const unsigned count = std::min(per_launch, image.count - begin);
        lanes.first_lane = begin;
        const auto row = std::size_t{begin};
        const PreparedBf16Args base{image.queries + row * heads * dim, image.output + row * heads * dim,
            nullptr, nullptr, zero_padding, failure, 1U, kv_heads, 0U, window, lanes.cache_slots, lanes.wrapped,
            {image.relative_logits ? image.relative_logits + row * heads * relative_extent : nullptr, heads, relative_extent},
            {image.sinks ? image.sinks + row * heads : nullptr, heads}};
        auto status = [&] {
            if constexpr (paged) {
                return visit_store ? hipSuccess : enqueue_paged(begin, count);
            } else {
                constexpr unsigned kBlock = 128U;
                cache_rows::store_lanes_kernel<kBlock><<<dim3(count, 2U), dim3(kBlock), 0, stream>>>(
                    image.keys + row * width, image.values + row * width, width, PreparedBf16StepStores{lanes, width}, failure);
                return hipGetLastError();
            }
        }();
        if (status != hipSuccess) return status;
        auto* ws = splits > 1U ? workspace.data() : nullptr;
        status = launch_prepared_lane_attention<Policy>(base, lanes, count, splits, stream, ws, lane_ws, wmma);
        if (status != hipSuccess) return status;
    }
    return hipSuccess;
}

template <class Base>
hipError_t append_prepared_paged_step_lanes(unsigned kv_heads, unsigned window, unsigned relative_extent,
                                           const PreparedGqaAttentionRows& image, PreparedPagedStepLanes lanes,
                                           kv::Form form, const std::uint16_t* zero_padding, unsigned* failure,
                                           hipStream_t stream, std::span<float> workspace, unsigned eager_splits = 0U,
                                          attn::HipDecodeWmma wmma = {}) {
    return dispatch_prepared_hip_pages<Base::Shape::dim>(form, [&]<kv::Form F, bool PairedPagedKv = false>() {
        return append_prepared_bf16_step_lanes<PreparedPagedRowPolicy<Base, F, PairedPagedKv>>(
            kv_heads, window, relative_extent, image, lanes, zero_padding, failure, stream, workspace, eager_splits, wmma);
    });
}

// append_prepared_bf16 for a projected-bias policy: prefill rows with one split (no key-split workspace, no
// device position). The bias has no image: the flash computes and flags it, so the finite scan skips it.
template <class Policy, bool ProducersCheckBiasAndSinks = false>
hipError_t append_prepared_bf16_projected(unsigned kv_heads, unsigned window, const PreparedGqaAttentionRows& rows,
                                           const PreparedBf16Cache& cache, RelativeBiasProjection projection,
                                           unsigned* failure, hipStream_t stream) {
    static_assert(DenseProjectedBias<Policy>);
    PreparedBf16ProjectedArgs attention{bind_prepared_bf16<Policy>(kv_heads, window, 0U, rows, cache, failure), {}};
    attention.relative_projection = projection;
    if (!Policy::valid(attention)) return hipErrorInvalidValue;
    constexpr unsigned dim = Policy::Shape::dim;
    const unsigned width = kv_heads * dim;
    const attn::cache_rows::Rows layout{width, cache.wrapped ? cache.slots : 0U};
    const auto status = attn_core::cache_rows::store_pair(
        {rows.keys, width, nullptr, rows.first_position, rows.count, layout, cache.keys, failure},
        {rows.values, width, nullptr, rows.first_position, rows.count, layout, cache.values, failure}, stream);
    if (status != hipSuccess) return status;
    const auto launched = launch<Policy, true>(attention, kv_heads * Policy::Shape::group, stream, nullptr, 1U);
    if (launched != hipSuccess) return launched;
    if constexpr (!ProducersCheckBiasAndSinks) {
        return enqueue_validate_prepared_finite(rows, kv_heads * Policy::Shape::group, kv_heads, dim, 0U, failure,
                                                stream);
    }
    return hipSuccess;
}

struct PreparedBf16PrefillGroup {
    PreparedGqaAttentionRows rows;
    PreparedBf16Cache cache;
    RelativeBiasProjection projection;
};

template <class Policy>
struct PreparedBf16PrefillGrid {
    unsigned end_tile[kMaxPreparedBf16Lanes];
    typename Policy::Args attention[kMaxPreparedBf16Lanes];
};

template <class Policy>
__global__ __launch_bounds__(Policy::Shape::threads)
    __attribute__((amdgpu_waves_per_eu(waves_per_eu<Policy>()))) void flash_prefill_groups(
        PreparedBf16PrefillGrid<Policy> grid) {
    unsigned group = 0U;
    while (blockIdx.x >= grid.end_tile[group]) ++group;
    const unsigned first_tile = group == 0U ? 0U : grid.end_tile[group - 1U];
    flash_body<Policy>(grid.attention[group], nullptr, 1U, 0U, blockIdx.x - first_tile);
}

// Every member owns its KV destination, causal range and query tile geometry.
// Prefix sums cover the real query tiles only. The final tile of each member
// keeps the same partial-row mask as its standalone flash.
template <class Policy, bool ProducersCheckBiasAndSinks = false>
hipError_t append_prepared_bf16_projected_groups(unsigned kv_heads, unsigned window,
    std::span<const PreparedBf16PrefillGroup> groups, unsigned* failure, hipStream_t stream) {
    static_assert(DenseProjectedBias<Policy>);
    using Shape = typename Policy::Shape;
    constexpr unsigned tile_rows = positions_per_block<Policy>();
    if (groups.empty() || groups.size() > kMaxPreparedBf16Lanes || kv_heads > UINT_MAX / Shape::dim)
        return hipErrorInvalidValue;

    PreparedBf16PrefillGrid<Policy> grid{};
    static_assert(sizeof(grid) <= 4096U);
    unsigned tiles = 0U;
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto& [rows, cache, projection] = groups[i];
        const PreparedBf16ProjectedArgs args{
            bind_prepared_bf16<Policy>(kv_heads, window, 0U, rows, cache, failure), projection};
        if (!Policy::valid(args) || !rows.keys || !rows.values || cache.keys == cache.values)
            return hipErrorInvalidValue;
        const unsigned count = 1U + (rows.count - 1U) / tile_rows;
        if (count > UINT_MAX - tiles) return hipErrorInvalidValue;
        tiles += count;
        grid.end_tile[i] = tiles;
        grid.attention[i] = args;
    }

    const unsigned width = kv_heads * Shape::dim;
    for (const auto& [rows, cache, projection] : groups) {
        const attn::cache_rows::Rows layout{width, cache.wrapped ? cache.slots : 0U};
        const auto status = cache_rows::store_pair(
            {rows.keys, width, nullptr, rows.first_position, rows.count, layout, cache.keys, failure},
            {rows.values, width, nullptr, rows.first_position, rows.count, layout, cache.values, failure}, stream);
        if (status != hipSuccess) return status;
    }
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, flash_prefill_groups<Policy>, dim3(tiles, kv_heads),
                         dim3(Shape::threads), 0, stream, grid);
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    if constexpr (!ProducersCheckBiasAndSinks) {
        for (const auto& group : groups) {
            const auto status = enqueue_validate_prepared_finite(group.rows, kv_heads * Shape::group, kv_heads,
                Shape::dim, 0U, failure, stream);
            if (status != hipSuccess) return status;
        }
    }
    return hipSuccess;
}

}  // namespace strix::attn_core::dense
