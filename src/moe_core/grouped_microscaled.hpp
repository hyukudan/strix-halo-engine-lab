#pragma once

#include "core/f16_tile_gemm.hpp"
#if defined(__HIPCC__)
#include "core/f16_tile_gemm_small.hpp"
#include "core/hip_block_arrival.hpp"
#include "moe_core/grouped_rows.hpp"
#include "core/microscaled_f16_staging.hpp"
#include "moe_core/hip_microscaled_wmma.hpp"
#include "moe_core/r1_tail.hpp"
#endif
#include "moe_core/expert_activation.hpp"
#include "moe_core/grouped_microscaled_rows.hpp"
#include "core/work_submission.hpp"
#include "strix/env_flags.hpp"
#include "strix/lowprec/expert_batch_decode.hpp"

#include <type_traits>
#include <utility>

namespace strix::moe_core::grouped_microscaled {

namespace gemm = strix::core::f16_tile_gemm;

// Rows per descriptor tile of the HIP plan: one CTA of the tall schedule (below). Inputs that are not a multiple of its
// stage, and Schedule::staged, run the incumbent 128-row CTA over row slices of the same tiles (same bits).
inline constexpr unsigned kRowsPerTile = 256U;

inline bool fits(const Args& args) {
    const bool fp16 = is_fp16(args.arithmetic);
    const bool wide = pretile_descriptor_rows(args.schedule) != 0U;
    if ((fp16 || args.schedule == Schedule::register_decode || args.register_selected || wide) &&
        (args.form != Form::bf16_tile || args.inputs % kRegisterDecodeStageK != 0U)) return false;
    if (fp16 && (!args.nvfp4_pretile || (!wide && args.schedule != Schedule::short_wmma))) return false;
    if ((args.nvfp4_scales || args.nvfp4_pretile) && !args.descriptor_experts) return false;
    return args.form == Form::small_f16 ? fits_small(args) : fits_args(args, gemm::kBK, gemm::kBN);
}

inline bool fits_indirect(const IndirectArgs& args) {
    return fits(args) && args.gather_rows && args.gather_from &&
           reinterpret_cast<std::uintptr_t>(args.gather_from) % 16U == 0U;
}

template <packed::MatrixFormat Format>
inline bool fits_tile(const TileRows& tile, unsigned inputs, unsigned outputs) {
    return fits_rows<Format>(tile, inputs, outputs, gemm::kBK, kRowsPerTile);
}

#if defined(__HIPCC__)

// Tall schedule (EXACT, placement only): 256 rows x 128 outputs per CTA, 16 waves of 32 x 64 wave tiles, K stage 64, so
// each decoded weight stage feeds twice the rows of the incumbent (gemm::IncumbentSchedule: 128 rows, 8 waves, K32).
using TallSchedule = gemm::TileSchedule<2, 8, 64>;
static_assert(TallSchedule::kRows == kRowsPerTile);

// Narrow schedule (EXACT, placement only): 32 rows x 128 outputs per CTA, 4 waves of 16 x 64 wave tiles, K stage 64
// (23 KB LDS against 55 KB tall): decode launches, whose expert tiles hold 1..32 live rows, stage no padding rows past
// the CTA and keep more CTAs resident. Chosen by resolve_schedule when max_tile_rows or mean_tile_rows <= 32.
using NarrowSchedule = gemm::TileSchedule<1, 2, 64>;
static_assert(NarrowSchedule::kStageK == TallSchedule::kStageK);

template <packed::MatrixFormat Format>
struct TileBinding {
    using Args = grouped_microscaled::Args;
    using Store = gemm::RawStore;
    struct Tile {
        gemm::Args shape;
        Store store;
        packed::PackedOperand<Format> weights;
    };

    __device__ static __forceinline__ bool active(const Args& args, unsigned tile) {
        return (!args.failure || *args.failure == 0U) && (!args.tile_count || tile < *args.tile_count);
    }

    __device__ static __forceinline__ Tile bind(const Args& args, unsigned tile) {
        const TileRows rows = args.tiles[tile];
        gemm::Args shape{};
        shape.a16 = args.rebase_to ? args.rebase_to + (rows.input - args.rebase_from) : rows.input;
        shape.a_row = rows.input_row;
        shape.y_row = rows.output_row;
        shape.rows = rows.rows;
        shape.K = args.inputs;
        shape.N = args.outputs;
        return {shape, {rows.output, rows.output_row, 0U}, {rows.weights}};
    }
};

// Args of a down projection that stores the BF16 image of its sums for grouped_rows::combine_image: a tile whose FP32
// output is image_from + i stores bf16_encode(sum) at image + i, and a NaN sum also whole at image_from + i with
// *nan_seen raised (gemm::Bf16NanExactStore). image holds as many elements as the FP32 region the tiles address.
struct DownImageArgs : Args {
    const float* image_from{};
    std::uint16_t* image{};
    unsigned* nan_seen{};
};

struct DownCombineArgs : Args {
    grouped_rows::CombineArgs combine{};
    unsigned* arrivals{};  // One zeroed device word per output panel; written by the sparse CSR.
};

template <packed::MatrixFormat Format>
struct DownCombineBinding : TileBinding<Format> {
    using Args = DownCombineArgs;

    template<unsigned Columns>
    __device__ static __forceinline__ void finish(const Args& args) {
        if (!core::hip_last_arrival(args.arrivals + blockIdx.x, *args.tile_count)) return;
        const unsigned column = blockIdx.x * Columns + threadIdx.x;
        for (unsigned row = 0U; row < args.combine.rows; ++row)
            grouped_rows::detail::combine_column<grouped_rows::detail::Fp32Operand>(args.combine, {}, row, column);
    }
};

inline bool sparse_down_combine() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_SPARSE_DOWN_COMBINE", false, EnvFlagMatch::exact);
    return enabled;
}

inline unsigned sparse_output_panel() {
    return register_wmma::sparse_workgroup() ? gemm::kBN : register_wmma::kWaveThreads;
}

// TileBinding storing through gemm::Bf16NanExactStore: the same tiles, operands and accumulation chain.
template <packed::MatrixFormat Format>
struct ImageTileBinding {
    using Args = DownImageArgs;
    using Store = gemm::Bf16NanExactStore;
    struct Tile {
        gemm::Args shape;
        Store store;
        packed::PackedOperand<Format> weights;
    };

    __device__ static __forceinline__ bool active(const Args& args, unsigned tile) {
        return TileBinding<Format>::active(args, tile);
    }

    __device__ static __forceinline__ Tile bind(const Args& args, unsigned tile) {
        const auto base = TileBinding<Format>::bind(args, tile);
        const TileRows rows = args.tiles[tile];
        return {base.shape, {args.image + (rows.output - args.image_from), rows.output, args.nan_seen, rows.output_row, 0U},
                base.weights};
    }
};

// The short-WMMA down (ImageTileBinding stores, unchanged) with grouped_rows::combine_image and, for one routed row, the
// MoE post convolution + residual add (r1_tail::ConvResidualTail, the causal_conv decode node + add node) as the
// epilogue of the last CTA to finish each output panel. A panel's columns are written only by its own CTAs (one per live
// tile), so after the agent-scope arrival chain the last one reads every expert sum of its columns: combine_column runs
// the combine node's expressions in plan order on the same image operands, and the tail continues from the stored value
// in the thread that owns the channel (ConvResidualTail's contract). arrivals: one zeroed word per panel (the sparse
// planner clears them). Weighted = false is combine_down_image<false> (FP16 pretile arithmetic, weights in gate-up).
// STRIX_HIP_MOE_IMAGE_COMBINE ("0" off): EXACT, same stores as the separate combine / convolution / add nodes.
inline bool image_combine_enabled() {
    static const bool enabled = envcfg::flag("STRIX_HIP_MOE_IMAGE_COMBINE", true, EnvFlagMatch::exact);
    return enabled;
}

inline constexpr unsigned kDownTailTaps = 4U;
using DownTail = r1_tail::ConvResidualTail<kDownTailTaps>;

struct DownImageCombineArgs : DownImageArgs {
    grouped_rows::CombineImageArgs combine{};
    unsigned* arrivals{};
    DownTail tail{};
    bool has_tail = false;
};

template <packed::MatrixFormat Format, bool Weighted>
struct ImageCombineBinding : ImageTileBinding<Format> {
    using Args = DownImageCombineArgs;
    static constexpr bool kPanelFinish = true;  // one CTA per (tile, panel): never the persistent short grid

    template <unsigned Columns>
    __device__ static __forceinline__ void finish(const Args& args) {
        const unsigned panel = blockIdx.x % (args.outputs / Columns);
        if (!core::hip_last_arrival(args.arrivals + panel, *args.tile_count)) return;
        const unsigned column = panel * Columns + threadIdx.x;
        using Operand = grouped_rows::detail::ImageOperand;
        const auto state = Operand::begin(args.combine);
        if (args.has_tail) {
            const auto staged = args.tail.stage(0U, column);
            const float moe = grouped_rows::detail::combine_column<Operand, Weighted>(args.combine, state, 0U, column);
            args.tail.finish(staged, 0U, column, moe);
            return;
        }
        for (unsigned row = 0U; row < args.combine.rows; ++row)
            grouped_rows::detail::combine_column<Operand, Weighted>(args.combine, state, row, column);
    }
};

// Gate-up with the expert activation as the tile epilogue: the CTA owns gate columns [64 x, 64 x + 64) and the matching
// up columns (+ outputs / 2), and stores activate_bf16(gate sum, up sum) -- the bits the FP32 [gate | up] image plus
// expert_activation::launch would store -- at row r, column c of the tile's activation rows.
inline bool fits_activated_form(const Args& args) {
    return args.activation == expert_activation::Form::gelu_tanh ||
           (args.activation == expert_activation::Form::softcapped_swiglu &&
            args.gate_cap > 0.0F && args.up_cap > 0.0F);
}

template <expert_activation::Form Activation>
struct ActivationPair {
    static constexpr bool kPaired = true;
    unsigned half;
    std::uint16_t* output;
    std::size_t output_row;
    float gate_cap, up_cap;
    const float* gamma;
    __device__ void put(unsigned row, unsigned column, float gate, float up) const {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
        output[std::size_t{row} * output_row + column] =
            expert_activation::encode<Activation, expert_activation::detail::DeviceMath>(gate, up, gate_cap, up_cap);
    }

    template <bool Weighted = false>
    __device__ __forceinline__ void put_interleaved(unsigned row, unsigned physical_column, float value) const {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
        const float up = hip_wave32_dpp::xor32<1>(value);
        std::uint32_t mid = 0U;
        if ((physical_column & 1U) == 0U) {
            const float weight = Weighted ? gamma[row] : 1.0F;
            mid = expert_activation::encode<Activation, expert_activation::detail::DeviceMath, Weighted>(
                value, up, gate_cap, up_cap, weight);
        }
        const auto next = hip_wave32_dpp::xor32<2>(mid);
        if ((physical_column & 3U) == 0U) {
            const auto word = mid | (next << 16U);
            auto* destination = output + std::size_t{row} * output_row + physical_column / 2U;
            __builtin_memcpy(__builtin_assume_aligned(destination, alignof(std::uint32_t)), &word, sizeof(word));
        }
    }
};

template <packed::MatrixFormat Format, expert_activation::Form Activation>
struct ActivatedTileBinding {
    using Args = grouped_microscaled::Args;
    using Store = gemm::RawStore;
    struct Tile {
        gemm::Args shape;
        Store store;
        packed::PackedOperand<Format> weights;
        ActivationPair<Activation> pair;
    };

    __device__ static __forceinline__ bool active(const Args& args, unsigned tile) {
        return TileBinding<Format>::active(args, tile);
    }

    __device__ static __forceinline__ Tile bind(const Args& args, unsigned tile) {
        const TileRows rows = args.tiles[tile];
        const TileRows paired = args.pair_rows[tile];
        gemm::Args shape{};
        shape.a16 = rows.input;
        shape.a_row = rows.input_row;
        shape.y_row = rows.output_row;
        shape.rows = rows.rows;
        shape.K = args.inputs;
        shape.N = args.outputs;
        const auto* gamma = args.activation_weights ? args.activation_weights + args.activation_begins[tile] : nullptr;
        return {shape, {rows.output, rows.output_row, 0U}, {rows.weights},
                {args.outputs / 2U, args.rebase_to + (paired.input - args.rebase_from), paired.input_row, args.gate_cap,
                 args.up_cap, gamma}};
    }
};

// A binding (TileBinding or ActivatedTileBinding) with its tiles' A rows read through IndirectArgs::gather_rows.
template <class Base>
struct IndirectRows {
    using Args = IndirectArgs;
    using Store = typename Base::Store;
    struct Tile : Base::Tile {
        gemm::MappedRows rows;
    };

    __device__ static __forceinline__ bool active(const Args& args, unsigned tile) { return Base::active(args, tile); }

    __device__ static __forceinline__ Tile bind(const Args& args, unsigned tile) {
        Tile bound{Base::bind(args, tile), {}};
        const TileRows rows = args.tiles[tile];
        const auto first = static_cast<std::size_t>(rows.input - args.gather_from) / rows.input_row;
        bound.shape.a16 = args.gather_from;
        bound.rows.map = args.gather_rows + first;
        return bound;
    }
};

// Small form (Form::small_f16, FAST): one CTA per (64-column panel, tile, row block); the tile's rows read in place
// (map: the gathered row r is gather_from + map[r] x input_row) or from its own input rows (rebased like TileBinding).
template <packed::MatrixFormat Format>
struct SmallTile {
    using Operand = core::microscaled_f16::Operand<Format>;
    struct AChunk {
        gemm::U4 v;
    };
    unsigned K, rows, outputs, first_row;
    packed::PackedMatrix weights;
    const std::uint16_t* input;
    std::size_t input_row;
    const std::uint32_t* map;
    float* output;
    std::size_t output_row;
    unsigned* bf16_rows;
    mutable unsigned range_mask{};

    __device__ __forceinline__ unsigned columns() const { return outputs; }
    __device__ __forceinline__ typename Operand::Row row(unsigned column) const { return Operand::row(weights, column); }
    __device__ __forceinline__ AChunk load_a(unsigned r, unsigned k, unsigned kl, bool in) const {
        if (!in) return {};  // a row past the tile stages zeros
        const std::size_t base = (map ? std::size_t{map[r]} : std::size_t{r}) * input_row;
        return {*reinterpret_cast<const gemm::U4*>(input + base + k + kl)};
    }
    // Record rows that need the original BF16 operands while staging the small form.
    __device__ __forceinline__ gemm::U4 pack_a(const AChunk& x, unsigned row) const {
        gemm::U4 out;
        bool needs_bf16 = false;
#pragma unroll
        for (unsigned i = 0; i < 4U; ++i) {
            needs_bf16 = needs_bf16 || small_f16_needs_bf16(static_cast<std::uint16_t>(x.v[i])) ||
                         small_f16_needs_bf16(static_cast<std::uint16_t>(x.v[i] >> 16U));
            out[i] = gemm::detail::pack(__builtin_bit_cast(float, x.v[i] << 16U),
                                        __builtin_bit_cast(float, x.v[i] & 0xFFFF0000U));
        }
        if (needs_bf16) {
            if (row < rows - first_row) atomicOr(bf16_rows, 1U << row);
            return {};
        }
        return out;
    }
    __device__ __forceinline__ void before_store() const {
        __syncthreads();
        range_mask = *bf16_rows;
    }
    __device__ __forceinline__ void store(unsigned r, unsigned column, float sum) const {
        if ((range_mask & (1U << (r - first_row))) == 0U)
            output[std::size_t{r} * output_row + column] = sum * weights.outer_scale;
    }
};

// Only the exceptional rows of this 64-column panel store from the packed BF16 tile.
struct SmallBf16Store {
    gemm::RawStore raw;
    unsigned mask, first_row, first_column;
    __device__ __forceinline__ void put(unsigned b, unsigned r, unsigned column, float sum) const {
        if (column - first_column < kSmallOutputs && (mask & (1U << (r - first_row))) != 0U)
            raw.put(b, r, column, sum);
    }
};

struct SmallInputRows {
    const std::uint32_t* map;
    __device__ unsigned operator()(unsigned row) const { return map ? map[row] : row; }
};

template <packed::MatrixFormat Format, unsigned RowTiles>
__global__ __launch_bounds__(128) void small_kernel(Args args, const std::uint32_t* gather_rows,
                                                    const std::uint16_t* gather_from, unsigned row_blocks) {
    const unsigned tile = blockIdx.y / row_blocks, r0 = blockIdx.y % row_blocks * (16U * RowTiles);
    if (!TileBinding<Format>::active(args, tile)) return;
    const TileRows rows = args.tiles[tile];
    if (r0 >= rows.rows) return;
    __shared__ unsigned bf16_rows;
    if (threadIdx.x == 0U) bf16_rows = 0U;  // published by the small loop's first stage barrier
    SmallTile<Format> t{args.inputs, rows.rows, args.outputs, r0, rows.weights, rows.input, rows.input_row, nullptr,
                        rows.output, rows.output_row, &bf16_rows};
    if (gather_rows) {
        t.map = gather_rows + static_cast<std::size_t>(rows.input - gather_from) / rows.input_row;
        t.input = gather_from;
    } else if (args.rebase_to) {
        t.input = args.rebase_to + (rows.input - args.rebase_from);
    }
    const unsigned col0 = blockIdx.x * kSmallOutputs;
    gemm::small_m::run<typename SmallTile<Format>::Operand, RowTiles>(t, blockIdx.y % row_blocks, col0);
    const unsigned mask = t.range_mask;
    if (mask != 0U) {
        static_assert(NarrowSchedule::kThreads == 128U && NarrowSchedule::kRows >= 16U * RowTiles);
        __shared__ NarrowSchedule::Storage lds;
        gemm::Args shape{};
        shape.a16 = t.input;
        shape.a_row = t.input_row;
        const unsigned end = r0 + 16U * RowTiles;
        shape.rows = t.rows < end ? t.rows : end;
        shape.K = t.K;
        shape.N = t.outputs;
        const SmallBf16Store store{{t.output, t.output_row, 0U}, mask, r0, col0};
        using Weights = packed::PackedOperand<Format>;
        gemm::core<gemm::Layout::NK, SmallBf16Store, true, Weights, gemm::UnpairedColumns, SmallInputRows,
                   NarrowSchedule, true>(shape, lds, store, Weights{t.weights}, {}, {t.map},
                                         {r0, col0 / gemm::kBN * gemm::kBN});
    }
}

template <packed::MatrixFormat Format>
inline hipError_t launch_small(const Args& args, const std::uint32_t* gather_rows, const std::uint16_t* gather_from,
                               hipStream_t stream) {
    static_assert(kSmallOutputs == gemm::kProjectionPanel);
    if (!fits_small(args)) return hipErrorInvalidValue;  // the predicate the dispatcher preflights a visit with
    const auto plan = small_rows(args.max_tile_rows);
    const dim3 grid(args.outputs / gemm::kProjectionPanel, args.count * plan.row_blocks);
    if (plan.row_tiles == 1U)
        STRIX_HIP_LAUNCH(Rdna3Layout, small_kernel<Format, 1U><<<grid, 128, 0, stream>>>(args, gather_rows, gather_from, plan.row_blocks));
    else
        STRIX_HIP_LAUNCH(Rdna3Layout, small_kernel<Format, 2U><<<grid, 128, 0, stream>>>(args, gather_rows, gather_from, plan.row_blocks));
    return hipGetLastError();
}

// Schedule selection of a tile launch (resolve_schedule): narrow for max_tile_rows or mean_tile_rows 1..32, else tall
// where the inputs are a multiple of their K64 stage (both refused when explicitly requested otherwise; narrow covers
// taller tiles with ceil(max tile rows / 32) row slices); Schedule::staged or a narrower K: the incumbent over
// ceil(max tile rows / 128) row slices.
inline unsigned bounded_grid_tiles(const Args& args, unsigned slices, unsigned columns = gemm::kBN) {
    if (!args.tile_count) return 0U;
    static const bool requested = envcfg::flag("STRIX_HIP_MOE_BOUNDED_GRID", false);
    if (!requested) return 0U;
    const auto& device = hip::arch::detail::current_device_caps();
    if (hip::arch::target_from_name(device.arch) != hip::arch::Target::Gfx1151) return 0U;
    // Four CTAs per WGP (two per CU): core::bounded_grid_resident_blocks. gfx1151 reports WGPs.
    return core::bounded_tile_grid(args.count, args.outputs / columns, slices,
                                   core::bounded_grid_resident_blocks(device.processors.workgroup_processors));
}

template <class Binding, class Sched = gemm::IncumbentSchedule, class A>
inline hipError_t launch_tile_schedule(const A& args, hipStream_t stream) {
    const unsigned slices = tile_row_slices(args.max_tile_rows, kRowsPerTile, Sched::kRows);
    return gemm::gemm_packed_bf16<Binding, Sched, true>(
        args, args.inputs, args.outputs, args.count, stream, slices, bounded_grid_tiles(args, slices));
}

// The verdict lives in the same graph-owned arena as the CSR. Launch both
// existing bodies when calibrated; only the selected body enters its tiles.
template <class Binding, bool Register>
struct HistogramBinding : Binding {
    using Args = typename Binding::Args;
    __device__ static __forceinline__ bool active(const Args& args, unsigned tile) {
        return Binding::active(args, tile) && (*args.register_selected != 0U) == Register;
    }
};

template <class Binding, class A>
inline hipError_t launch_tiles(const A& args, hipStream_t stream) {
    const bool adaptive = args.schedule == Schedule::histogram && args.register_selected;
    if (args.schedule == Schedule::register_decode || adaptive) {
        using Operand = decltype(std::declval<typename Binding::Tile>().weights);
        if constexpr (std::is_same_v<Operand, packed::PackedOperand<packed::MatrixFormat::nvfp4>> ||
                      std::is_same_v<Operand, packed::PackedOperand<packed::MatrixFormat::mxfp8>>) {
            const auto& device = hip::arch::detail::current_device_caps();
            if (!lowprec::hip_register_decode_capability(device.arch).register_wmma) return hipErrorInvalidValue;
            if (!adaptive) return register_wmma::launch_decode<Binding>(args, stream);
            const auto status = launch_tile_schedule<HistogramBinding<Binding, false>, NarrowSchedule>(args, stream);
            if (status != hipSuccess) return status;
            return register_wmma::launch_decode<HistogramBinding<Binding, true>>(args, stream);
        }
        return hipErrorInvalidValue;
    }
    const bool k64 = args.inputs % TallSchedule::kStageK == 0U;
    if (const unsigned rows = pretile_descriptor_rows(args.schedule)) {
        using Operand = decltype(std::declval<typename Binding::Tile>().weights);
        if constexpr (std::is_same_v<Operand, packed::PackedOperand<packed::MatrixFormat::nvfp4>>) {
            if (args.form == Form::bf16_tile && args.nvfp4_pretile && args.descriptor_experts &&
                args.max_tile_rows != 0U && args.max_tile_rows <= rows &&
                core::microscaled_pretile::matrix_bytes(args.inputs, args.outputs,
                    core::microscaled_pretile::kWideColumns) != 0U && register_wmma::sparse_device())
                return register_wmma::launch_wide_pretile<Binding>(args, stream);
        }
        return hipErrorInvalidValue;
    }
    if (args.schedule == Schedule::short_wmma) {
        using Operand = decltype(std::declval<typename Binding::Tile>().weights);
        if constexpr (std::is_same_v<Operand, packed::PackedOperand<packed::MatrixFormat::sp3>>) {
            // SP3 format trait: the same short program on the SP3 N128 image (register_wmma::launch_short_sp3).
            if (k64 && args.outputs % core::microscaled_pretile::kWideColumns == 0U &&
                args.max_tile_rows != 0U && args.max_tile_rows <= kSparseDecodeRows && register_wmma::sparse_device())
                return register_wmma::launch_short_sp3<Binding>(args, stream);
        }
        if constexpr (std::is_same_v<Operand, packed::PackedOperand<packed::MatrixFormat::nvfp4>> ||
                      std::is_same_v<Operand, packed::PackedOperand<packed::MatrixFormat::mxfp8>>) {
            if constexpr (!Operand::kNvfp4)
                if (is_fp16(args.arithmetic)) return hipErrorInvalidValue;
            if (k64 && args.outputs % core::microscaled_pretile::kWideColumns == 0U &&
                args.max_tile_rows != 0U && args.max_tile_rows <= kSparseDecodeRows &&
                register_wmma::sparse_device())
                return register_wmma::launch_short<Binding>(args, stream);
        }
        return hipErrorInvalidValue;
    }
    if (args.schedule == Schedule::sparse_decode && k64 && args.max_tile_rows != 0U &&
        args.max_tile_rows <= kSparseDecodeRows && register_wmma::sparse_device()) {
        using Operand = decltype(std::declval<typename Binding::Tile>().weights);
        if constexpr (std::is_same_v<Operand, packed::PackedOperand<packed::MatrixFormat::nvfp4>> ||
                      std::is_same_v<Operand, packed::PackedOperand<packed::MatrixFormat::mxfp8>>) {
            if (register_wmma::sparse_workgroup())
                return register_wmma::launch_sparse<Binding, register_wmma::kSparseWorkgroupWaves>(args, stream);
            return register_wmma::launch_sparse<Binding, 1U>(args, stream);
        }
    }
    const auto requested = args.schedule == Schedule::histogram || args.schedule == Schedule::sparse_decode
        ? Schedule::automatic : args.schedule;
    switch (resolve_schedule(requested, args.max_tile_rows, NarrowSchedule::kRows, k64, args.mean_tile_rows)) {
    case Schedule::tall:
        if (!k64) return hipErrorInvalidValue;
        return launch_tile_schedule<Binding, TallSchedule>(args, stream);
    case Schedule::narrow:
        if (!k64) return hipErrorInvalidValue;
        return launch_tile_schedule<Binding, NarrowSchedule>(args, stream);
    default:
        return launch_tile_schedule<Binding>(args, stream);
    }
}

// Host admission checks the tile descriptors before upload with fits_tile().
// Invoke on a stream for a supported gfx11 device after device admission.
template <packed::MatrixFormat Format>
inline hipError_t launch(const Args& args, hipStream_t stream) {
    if (!fits(args)) return hipErrorInvalidValue;
    if constexpr (Format == packed::MatrixFormat::sp3 || Format == packed::MatrixFormat::affine4) {
        if (args.form != Form::bf16_tile || args.inputs % packed::PackedOperand<Format>::kBlockColumns != 0U)
            return hipErrorInvalidValue;
    } else if (args.form == Form::small_f16) {
        return launch_small<Format>(args, nullptr, nullptr, stream);
    }
    return launch_tiles<TileBinding<Format>>(args, stream);
}

// launch() storing the BF16 image of each sum (ImageTileBinding; same sums, same bits once widened, NaN sums kept whole).
template <packed::MatrixFormat Format>
inline hipError_t launch_image(const DownImageArgs& args, hipStream_t stream) {
    if (!fits(args) || !args.image_from || !args.image || !args.nan_seen ||
        reinterpret_cast<std::uintptr_t>(args.image) %
            (args.schedule == Schedule::short_wmma || pretile_descriptor_rows(args.schedule) != 0U
                ? alignof(std::uint32_t) : alignof(std::uint16_t)) != 0U)
        return hipErrorInvalidValue;
    return launch_tiles<ImageTileBinding<Format>>(args, stream);
}

// launch_image on the short schedule with the combine (and the one-row tail) as the per-panel epilogue
// (ImageCombineBinding). Host checks: the short body with one 128-column CTA per panel, the combine geometry of the
// incumbent combine_image, and the tail's own legality (r1_tail::admits) with its writes clear of every buffer the
// down or the combine reads or writes (other CTAs still read those while a panel finishes).
inline bool admits_image_combine(const DownImageCombineArgs& args) {
    const auto& c = args.combine;
    if (args.schedule != Schedule::short_wmma || !args.arrivals || !args.tile_count ||
        args.outputs % core::microscaled_pretile::kWideColumns != 0U ||
        register_wmma::kSparseWorkgroupWaves * register_wmma::kWaveThreads != core::microscaled_pretile::kWideColumns ||
        !c.grouped || !c.exact || !c.nan_seen || !c.combine_rows || !c.output || c.top_k == 0U || c.rows == 0U ||
        c.width != args.outputs || c.grouped_stride < args.outputs || c.output_stride < args.outputs ||
        c.grouped != args.image || c.exact != args.image_from || c.nan_seen != args.nan_seen || c.failure != args.failure ||
        (!folds_router_weight(args.arithmetic) && !c.assignment_weights) || c.rows > kSparseDecodeRows)
        return false;
    if (!args.has_tail) return true;
    if (c.rows != 1U || !r1_tail::admits(args.tail, 1U, args.outputs)) return false;
    const auto tail = r1_tail::footprint(args.tail, 1U, args.outputs);
    const auto rows = std::size_t{c.rows} * c.top_k;
    const r1_tail::Range used[] = {
        r1_tail::range_of(c.grouped, r1_tail::strided_elements(static_cast<unsigned>(rows), c.grouped_stride, c.width),
                          sizeof(std::uint16_t)),
        r1_tail::range_of(c.exact, r1_tail::strided_elements(static_cast<unsigned>(rows), c.grouped_stride, c.width),
                          sizeof(float)),
        r1_tail::range_of(c.output, c.width, sizeof(float)),
        r1_tail::range_of(c.combine_rows, rows, sizeof(std::uint32_t)),
        r1_tail::range_of(c.assignment_weights, rows, sizeof(float)),
        r1_tail::range_of(c.nan_seen, 1U, sizeof(unsigned)),
        r1_tail::range_of(args.arrivals, args.outputs / core::microscaled_pretile::kWideColumns, sizeof(unsigned)),
    };
    for (const auto& w : tail.writes) {
        if (!w.valid) return false;
        for (const auto& u : used)
            if (!u.valid || r1_tail::overlap(w, u)) return false;
    }
    // The tail reads (weights, residual) must not be a range the down or the combine writes.
    for (const auto& r : tail.reads)
        for (unsigned i = 0U; i < 3U; ++i)
            if (!r.valid || r1_tail::overlap(r, used[i])) return false;
    return true;
}

template <packed::MatrixFormat Format>
inline hipError_t launch_image_combine(const DownImageCombineArgs& args, hipStream_t stream) {
    static_assert(Format == packed::MatrixFormat::nvfp4 || Format == packed::MatrixFormat::mxfp8 ||
                  Format == packed::MatrixFormat::sp3);
    if (!fits(args) || !args.image_from || !args.image || !args.nan_seen ||
        reinterpret_cast<std::uintptr_t>(args.image) % alignof(std::uint32_t) != 0U || !admits_image_combine(args))
        return hipErrorInvalidValue;
    if (folds_router_weight(args.arithmetic)) return launch_tiles<ImageCombineBinding<Format, false>>(args, stream);
    return launch_tiles<ImageCombineBinding<Format, true>>(args, stream);
}

// The CSR bounds every live descriptor to one M16 panel and clears the
// arrival words. The down store is the ordinary FP32 projection store.
template <packed::MatrixFormat Format>
inline hipError_t launch_down_combine(const DownCombineArgs& args, hipStream_t stream) {
    static_assert(Format == packed::MatrixFormat::nvfp4 || Format == packed::MatrixFormat::mxfp8);
    if (!fits(args) || args.schedule != Schedule::sparse_decode || args.form != Form::bf16_tile ||
        !args.arrivals || !args.tile_count || !args.failure || !args.combine.grouped || !args.combine.output ||
        !args.combine.combine_rows || !args.combine.assignment_weights ||
        !sparse_down_combine_rows(args.combine.rows, args.max_tile_rows) || args.combine.top_k == 0U ||
        args.inputs % kRegisterDecodeStageK != 0U ||
        args.combine.width != args.outputs || args.combine.grouped_stride < args.outputs ||
        args.combine.output_stride < args.outputs || !register_wmma::sparse_device())
        return hipErrorInvalidValue;
    using Binding = DownCombineBinding<Format>;
    if (register_wmma::sparse_workgroup())
        return register_wmma::launch_sparse<Binding, register_wmma::kSparseWorkgroupWaves>(args, stream);
    return register_wmma::launch_sparse<Binding, 1U>(args, stream);
}

// Same tiles; needs pair_rows (the down tiles of the same plan, row for row), the rebase pointers and outputs / 2 a
// multiple of 64 (one CTA per 64 gate columns: outputs / kBN CTAs).
template <packed::MatrixFormat Format>
inline hipError_t launch_activated(const Args& args, hipStream_t stream) {
    if (folds_router_weight(args.arithmetic) && (!args.activation_weights || !args.activation_begins))
        return hipErrorInvalidValue;
    if (!fits(args) || !args.pair_rows || !args.rebase_from || !args.rebase_to || (args.outputs / 2U) % 64U != 0U ||
        !fits_activated_form(args) || args.form != Form::bf16_tile)
        return hipErrorInvalidValue;
    if (args.activation == expert_activation::Form::gelu_tanh)
        return launch_tiles<ActivatedTileBinding<Format, expert_activation::Form::gelu_tanh>>(args, stream);
    return launch_tiles<ActivatedTileBinding<Format, expert_activation::Form::softcapped_swiglu>>(args, stream);
}

// launch / launch_activated with the input rows read in place (IndirectArgs): the same bits as on the gathered copy.
template <packed::MatrixFormat Format>
inline hipError_t launch_indirect(const IndirectArgs& args, hipStream_t stream) {
    if (!fits_indirect(args)) return hipErrorInvalidValue;
    if constexpr (Format == packed::MatrixFormat::sp3 || Format == packed::MatrixFormat::affine4) {
        if (args.form != Form::bf16_tile || args.inputs % packed::PackedOperand<Format>::kBlockColumns != 0U)
            return hipErrorInvalidValue;
    } else if (args.form == Form::small_f16) {
        return launch_small<Format>(args, args.gather_rows, args.gather_from, stream);
    }
    return launch_tiles<IndirectRows<TileBinding<Format>>>(args, stream);
}

template <packed::MatrixFormat Format>
inline hipError_t launch_activated_indirect(const IndirectArgs& args, hipStream_t stream) {
    if (folds_router_weight(args.arithmetic) && (!args.activation_weights || !args.activation_begins))
        return hipErrorInvalidValue;
    if (!fits_indirect(args) || !args.pair_rows || !args.rebase_from || !args.rebase_to || (args.outputs / 2U) % 64U != 0U ||
        !fits_activated_form(args) || args.form != Form::bf16_tile)
        return hipErrorInvalidValue;
    if (args.activation == expert_activation::Form::gelu_tanh)
        return launch_tiles<IndirectRows<ActivatedTileBinding<Format, expert_activation::Form::gelu_tanh>>>(args, stream);
    return launch_tiles<IndirectRows<ActivatedTileBinding<Format, expert_activation::Form::softcapped_swiglu>>>(args, stream);
}

#endif

}  // namespace strix::moe_core::grouped_microscaled
