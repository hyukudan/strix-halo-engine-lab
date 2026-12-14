#pragma once

#include "head_shape_members.hpp"
#include "hip_decode_wmma_plan.hpp"
#include "prepared_bf16_packed_decode.hpp"
#include "strix/attn/decode_split_fill.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "strix/serve/resident_arithmetic.hpp"

#include <cstdio>
#include <iostream>

namespace strix::attn_core::dense::packed_decode {

// STRIX_HIP_DECODE_SPLIT_FILL (default off): the lane decode launches take the batch split planner
// (strix/attn/decode_split_fill.hpp). It changes the split count, hence the merge order, so only FAST and TURBO
// bind it; EXACT keeps the incumbent rule whatever the variable says. One receipt line when the variable is set.
// Budget unit: the planner (fill_splits) multiplies kProgramsPerCu by the count this binding returns, and this
// binding has always returned HIP's reported processor count (split_fill_budget_units). On RDNA that counts WGPs, so
// the launch holds kProgramsPerCu programs per WGP, half that per CU (gfx1151: 20 units, C1 fill 5 over 8 KV heads;
// the planner's own table at 40 CUs gives 10). The receipt states the unit and the CU count.
inline unsigned split_fill_budget_units(const hip::arch::ProcessorUnits& processors) noexcept {
    // Incumbent unit, kept until the FAST gate and a device A/B qualify processors.compute_units: the split count
    // sets the merge order, so the unit is part of the lever's numerical identity.
    return processors.reported;
}
inline unsigned resolve_hip_decode_split_fill(profile::Name tier) {
    const bool requested = envcfg::flag("STRIX_HIP_DECODE_SPLIT_FILL", false, EnvFlagMatch::exact);
    const bool lossy = tier == profile::Name::fast || tier == profile::Name::turbo;
    hip::arch::ProcessorUnits processors{};
    int device = 0;
    hipDeviceProp_t properties{};
    if (requested && hipGetDevice(&device) == hipSuccess && hipGetDeviceProperties(&properties, device) == hipSuccess &&
        properties.multiProcessorCount > 0)
        processors = hip::arch::processor_units_from(properties.gcnArchName,
                                                     static_cast<unsigned>(properties.multiProcessorCount));
    const unsigned units = split_fill_budget_units(processors);
    const unsigned bound = requested && lossy ? units : 0U;
    static bool reported = false;
    if (requested && !reported) {
        reported = true;
        const auto unit = hip::arch::reported_unit_name(processors);
        std::fprintf(stderr, "strix-hip-decode-split-fill/v2 enabled=%u programs_per_unit=%u units=%u unit=%.*s "
                     "compute_units=%u tier=%s%s\n",
                     bound != 0U ? 1U : 0U, attn::split_fill::kProgramsPerCu, units, static_cast<int>(unit.size()),
                     unit.data(), processors.compute_units, lossy ? "fast-class" : "exact-class",
                     lossy ? "" : " refused=exact-profile");
    }
    return bound;
}

// STRIX_HIP_DECODE_STEP_SPLITS (default 0 = off; TURBO only, attn.hip.decode-step-splits@1): key splits of a captured
// one-row step flash (PreparedBf16StepPolicy) that no WMMA or lane route takes, clamped to [2, kMaxSplits]. The
// incumbent rule (one split per 128 keys) gives a 1024-key sliding window 8 splits x 8 KV heads = 64 work-groups, each
// walking 8 serial key tiles; 16 splits give 128 work-groups of 4 tiles. The split count changes the merge order, so
// FAST and EXACT keep the incumbent rule. One receipt line when the variable is set.
inline unsigned resolve_hip_decode_step_splits(profile::Name tier) {
    const int requested = envcfg::number<int>("STRIX_HIP_DECODE_STEP_SPLITS", 0, 0,
                                              static_cast<int>(attn::split_fill::kMaxSplits));
    const bool turbo = tier == profile::Name::turbo;
    const unsigned bound = requested >= 2 && turbo ? static_cast<unsigned>(requested) : 0U;
    static bool reported = false;
    if (requested != 0 && !reported) {
        reported = true;
        std::fprintf(stderr, "strix-hip-decode-step-splits/v1 identity=attn.hip.decode-step-splits@1 enabled=%u "
                     "splits=%u%s\n", bound != 0U ? 1U : 0U, bound, turbo ? "" : " refused=not-turbo");
    }
    return bound;
}

// STRIX_HIP_DECODE_FP8_RING (default off; TURBO only): the contiguous decode KV ring of a visit stores E4M3 group-32
// rows (kv-e4m3-e8m0-g32-pow2-v1), written by the prepared GQA glue and read by the step flash and the WMMA route.
inline bool resolve_hip_decode_fp8_ring(profile::Name tier) {
    const bool requested = envcfg::flag("STRIX_HIP_DECODE_FP8_RING", false, EnvFlagMatch::exact);
    const bool turbo = tier == profile::Name::turbo;
    static bool reported = false;
    if (requested && !reported) {
        reported = true;
        std::fprintf(stderr, "strix-hip-decode-fp8-ring/v1 identity=kv-e4m3-e8m0-g32-pow2-v1 enabled=%u%s\n",
                     turbo ? 1U : 0U, turbo ? "" : " refused=not-turbo");
    }
    return requested && turbo;
}

// `unset`: the value when the switch is not set, i.e. the profile cell the engine resolved with the device named (its
// startup ladder row: FAST window on gfx1151); an explicit switch, including a preset member, always wins.
inline attn::HipDecodeWmma resolve_hip_decode_wmma(profile::Name tier,
                                                    serve::ResidentArithmeticPolicy arithmetic = {},
                                                    std::string_view unset = "0") {
    const auto wmma = [&]() -> attn::HipDecodeWmma {
        const auto* raw = envcfg::text(attn::kHipDecodeWmmaLever.env.data());
        const std::string_view setting = raw ? raw : unset;
        const bool row = setting == "row";
        // Row and window modes reduce every row as a one-row tile: no width trial.
        const bool window = setting == "window";
        const bool trial = row || window || arithmetic.allow_width_dependent_trial(setting == "1",
            attn::kHipDecodeWmmaLever.env, std::cerr);
        if (!trial || (tier != profile::Name::fast && tier != profile::Name::turbo)) return {};
        int device = 0;
        hipDeviceProp_t properties{};
        if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) return {};
        const std::string_view target = properties.gcnArchName;
        return attn::HipDecodeWmma::resolve(tier, target.substr(0U, target.find(':')), trial, row, window);
    };
    auto result = wmma();
    result.split_fill_cus = resolve_hip_decode_split_fill(tier);
    result.step_splits = resolve_hip_decode_step_splits(tier);
    result.fp8_rows = resolve_hip_decode_fp8_ring(tier);
    return result;
}

template <class Policy>
inline constexpr kv::Form wmma_kv_form = [] {
    if constexpr (DensePagedPieces<Policy>) return Policy::kv_form;
    else return kv::Form::bf16;
}();

template <class Policy>
inline constexpr bool wmma_supported = [] {
    if constexpr (!requires { Policy::kHipDecodeWmma; }) return false;
    else if constexpr (!Policy::kHipDecodeWmma || !supported<Policy> ||
                       !head_members::HipDecodeWmma::contains_dim(Policy::Shape::dim))
        return false;
    else if constexpr (wmma_kv_form<Policy> == kv::Form::int8_token) return Policy::kPairedPagedKv;
    // E4M3 group-32 rows (HipDecodeWmma::fp8_rows admits them at run time): each 8-column piece decodes to the BF16
    // operand the paged flash stages (kv_grouped_rows::Row::read8, the read_piece path), so K and V enter the same
    // WMMA operands as a BF16 cache holding the decoded values.
    else if constexpr (wmma_kv_form<Policy> == kv::Form::e4m3_e8m0_g32) return !Policy::kPairedPagedKv;
    else return wmma_kv_form<Policy> == kv::Form::bf16;
}();

template <class Page>
__device__ __forceinline__ const std::uint8_t* wmma_page_row(const Page& page, unsigned key, bool value) {
    if (key < page.begin || key >= page.end) return nullptr;
    return page.block ? page.template row_pointer<true>(key, value) : page.template row_pointer<false>(key, value);
}

// row_equivalent: one BQ16 panel and four key streams, as `one`, but tiles of at most 16/G rows of one window
// and a reduction that gives each row the bits of a one-row tile (window mode, HipDecodeWmma::window_identity).
enum class WmmaPanels { one, two, per_window, row_equivalent };
inline constexpr unsigned wmma_waves = 4U;

struct WmmaBf16Head {
    const std::uint16_t* codes;

    __device__ __forceinline__ tile::U4 load(unsigned d) const {
        return codes ? *reinterpret_cast<const tile::U4*>(codes + d) : tile::U4{};
    }
};

// A compact paged row head (E4M3 group 32): the eight BF16 operands of an 8-column piece from the paged flash's own
// reader (kv_grouped_rows::read_piece: one 8-byte code load and one E8M0 scale per piece, Row::read8).
template <kv::Form Form>
struct WmmaRowHead {
    attn::kv_grouped_rows::Row<Form> layout;
    const std::uint8_t* row;
    unsigned head;

    __device__ __forceinline__ tile::U4 load(unsigned d) const {
        return row ? attn::kv_grouped_rows::read_piece<tile::U4>(layout, row, head, d) : tile::U4{};
    }
};

__device__ __forceinline__ tile::Frag wmma_fragment(tile::U4 lo, tile::U4 hi) {
    tile::Frag fragment;
    __builtin_memcpy(&fragment, &lo, sizeof(lo));
    __builtin_memcpy(reinterpret_cast<char*>(&fragment) + sizeof(lo), &hi, sizeof(hi));
    return fragment;
}

// A V operand fragment (16 keys in order, two BF16 per word) with keys a and b zeroed; 16 or more = none.
__device__ __forceinline__ tile::Frag wmma_zero_keys(tile::Frag fragment, unsigned a, unsigned b) {
    std::uint32_t words[8];
    static_assert(sizeof(words) == sizeof(tile::Frag));
    __builtin_memcpy(words, &fragment, sizeof(words));
#pragma unroll
    for (unsigned i = 0U; i < 8U; ++i) {
        std::uint32_t keep = 0xffffffffU;
        if (a / 2U == i) keep &= a % 2U != 0U ? 0x0000ffffU : 0xffff0000U;
        if (b / 2U == i) keep &= b % 2U != 0U ? 0x0000ffffU : 0xffff0000U;
        words[i] &= keep;
    }
    __builtin_memcpy(&fragment, words, sizeof(words));
    return fragment;
}

// Store one plane of 64 V dimensions, with two adjacent keys per word.
// Keep each half of a D row aligned, with neighboring dimensions rotated
// across LDS banks by the four-word stride.
struct WmmaValuePlane {
    static constexpr unsigned dimensions = 64U;
    alignas(16) std::uint32_t words[2][dimensions][4];

    __device__ __forceinline__ void stage(unsigned key, unsigned chunk, tile::U4 value) {
        tile::U4 adjacent;
#pragma unroll
        for (unsigned i = 0U; i < 4U; ++i) adjacent[i] = hip_wave32_dpp::xor32<1>(value[i]);
        if (key % 2U != 0U) return;

        auto& rows = words[key / 8U];
        const unsigned pair = (key % 8U) / 2U;
#pragma unroll
        for (unsigned i = 0U; i < 4U; ++i) {
            rows[chunk + 2U * i][pair] = (value[i] & 0xffffU) | (adjacent[i] << 16U);
            rows[chunk + 2U * i + 1U][pair] = (value[i] >> 16U) | (adjacent[i] & 0xffff0000U);
        }
    }

    __device__ __forceinline__ tile::Frag fragment(unsigned d) const {
        return wmma_fragment(*reinterpret_cast<const tile::U4*>(words[0][d]),
                             *reinterpret_cast<const tile::U4*>(words[1][d]));
    }
};

template <kv::Form Form, WmmaPanels Mode>
inline void note_hip_decode_wmma(bool row_schedule) {
    constexpr auto panels = Mode == WmmaPanels::one ? "bq16" : Mode == WmmaPanels::row_equivalent ? "bq16-window" :
        Mode == WmmaPanels::two ? "bq32" : "window-bq16-or-bq32";
    const auto* const kv = Form == kv::Form::int8_token ? "int8" : Form == kv::Form::e4m3_e8m0_g32 ? "fp8" : "bf16";
    if (row_schedule) {
        static const int receipt = std::fprintf(stderr,
            "strix-hip-decode-wmma/v5 identity=%s kv=%s panel_policy=bq16-row event=enqueue\n",
            attn::HipDecodeWmma::row_identity, kv);
        static_cast<void>(receipt);
    } else {
        static const int receipt = std::fprintf(stderr,
            "strix-hip-decode-wmma/v4 identity=%s kv=%s panel_policy=%s event=enqueue\n",
            Mode == WmmaPanels::row_equivalent ? attn::HipDecodeWmma::window_identity : attn::HipDecodeWmma::identity,
            kv, panels);
        static_cast<void>(receipt);
    }
}

template <class Lanes>
inline constexpr bool wmma_contiguous_window = [] {
    if constexpr (requires { Lanes::kWmmaContiguousWindow; }) return Lanes::kWmmaContiguousWindow;
    else return false;
}();

// One workgroup owns a KV head, a query window (or segment), and a
// Split-KV record. BQ16 assigns four independent key streams to a query
// panel. BQ32 assigns two streams to each panel and shares K/V across panels.
template <WmmaPanels Mode, class Policy, class BaseArgs, class Lanes>
__global__ __launch_bounds__(wmma_waves * wave_width) void flash_wmma(
    BaseArgs base, Lanes lanes, unsigned count, float* workspace, std::size_t lane_ws,
    bool singletons, unsigned short_keys) {
    using S = typename Policy::Shape;
    constexpr bool row_equivalent = Mode == WmmaPanels::row_equivalent;
    using Tile = HipDecodeWmmaTile<S::group, row_equivalent ? attn::HipDecodeWmma::panel_queries
                                                            : attn::HipDecodeWmma::query_pack>;
    constexpr unsigned D = S::dim, G = S::group, F = S::frags;
    constexpr unsigned pieces = D / 8U, query_pitch = D + 8U;
    constexpr bool one_panel = Mode == WmmaPanels::one || row_equivalent;
    constexpr unsigned query_columns = one_panel ? columns : 2U * columns;
    constexpr auto operand = tile::Operand::bf16;
    constexpr bool int8 = wmma_kv_form<Policy> == kv::Form::int8_token;
    constexpr bool may_share = !one_panel;
    constexpr unsigned value_plane_dims = WmmaValuePlane::dimensions;
    constexpr unsigned value_plane_frags = value_plane_dims / columns;
    constexpr unsigned value_planes = D / value_plane_dims;
    static_assert(wmma_supported<Policy> && columns == attn::HipDecodeWmma::panel_queries);
    const unsigned kv_head = blockIdx.y, split = blockIdx.z;
    constexpr bool contiguous = wmma_contiguous_window<Lanes>;
    const unsigned first = contiguous && !singletons ? blockIdx.x * Tile::tile_rows : blockIdx.x;
    const unsigned rows = [&] {
        if (singletons) return 1U;
        if constexpr (contiguous) {
            const unsigned remaining = count - first;
            return remaining < Tile::tile_rows ? remaining : Tile::tile_rows;
        } else {
            return Tile::count(first, count, [&](unsigned i) { return lanes.continues_window(i); });
        }
    }();
    if (rows == 0U || skip_unreadable_prepared_lane<Policy>(base, lanes, first)) return;

    auto args = prepared_lane_args<Policy>(base, lanes, first);
    args.rows = rows;
    if (short_keys != 0U && rows == 1U && hip_decode_wmma_short(args.first_position, args.window, short_keys)) {
        // A singleton tile can also be the tail of a multi-tile verify window.
        // Its fallback launch sees the whole window and will skip that row.
        const bool verify_tail = !singletons && first != 0U && lanes.continues_window(first);
        if (!verify_tail) return;
    }
    if (!Policy::valid(args)) {
        if (threadIdx.x == 0U && split == 0U) atomicOr(base.failure, 2U);
        return;
    }
    const unsigned begin = args.first_position, window = args.window;
    unsigned first_tile = UINT_MAX, last_tile = 0U;
    unsigned interior_begin = 0U, interior_end = UINT_MAX;
    bool owns_split = false;
    for (unsigned r = 0U; r < rows; ++r) {
        const auto partition = decode_key_partition(begin + r, window);
        if (split >= partition.splits) continue;
        owns_split = true;
        const auto range = split_tiles(partition, split);
        interior_begin = max(interior_begin, range.begin);
        interior_end = min(interior_end, range.end);
        if (range.begin == range.end) continue;
        first_tile = min(first_tile, range.begin);
        last_tile = max(last_tile, range.end);
    }
    if (!owns_split) return;
    const unsigned last_lo = mask::window_lo(begin + rows - 1U, window);
    interior_begin = max(interior_begin, (last_lo + columns - 1U) / columns);
    unsigned unbiased_end = begin + 1U;
    if constexpr (DenseScoreBias<Policy>) {
        const unsigned extent = args.relative_bias.extent;
        unbiased_end -= min(unbiased_end, extent);
    }
    interior_end = min(interior_end, unbiased_end / columns);

    const unsigned wave = threadIdx.x / wave_width;
    const unsigned lane = threadIdx.x % wave_width, column = lane % columns, half = lane / columns;
    const bool two_panels = Mode == WmmaPanels::two || (Mode == WmmaPanels::per_window && Tile::uses_two_panels(rows));
    const unsigned key_waves = two_panels ? 2U : wmma_waves;
    const unsigned key_wave = wave % key_waves, panel = wave / key_waves;
    const unsigned query_index = panel * columns + column;
    const unsigned row = query_index / G, head = kv_head * G + query_index % G;
    const unsigned position = begin + min(row, rows - 1U);
    const auto partition = decode_key_partition(position, window);
    const auto range = split_tiles(partition, split);
    const bool write = row < rows && split < partition.splits;
    const unsigned lo = mask::window_lo(position, window);

    struct PanelStage {
        alignas(16) tile::U4 keys[may_share ? 2U : 1U][may_share ? columns * pieces : 1U];
        WmmaValuePlane values[may_share ? 2U : 1U][may_share ? value_planes : 1U];
    };
    constexpr unsigned merge_frags = may_share ? 4U : 2U;
    struct Partial {
        float maximum[columns], denominator[columns];
        tile::Acc numerator[merge_frags][wave_width];
    };
    union Scratch {
        WmmaValuePlane private_value[Mode == WmmaPanels::two ? 1U : wmma_waves];
        PanelStage panel;
        Partial partial[wmma_waves - 1U];
    };
    __shared__ Scratch scratch;
    alignas(16) __shared__ std::uint16_t q[query_columns * query_pitch];
    auto* const query = q + query_index * query_pitch;
    if (key_wave == 0U) {
        bool bad_query = false;
        const auto* src = write ? reinterpret_cast<const float4*>(Policy::query(args, row, head)) : nullptr;
#pragma unroll
        for (unsigned f = 0U; f < F; ++f) {
            const unsigned d = f * columns + half * 8U;
            const auto packet = src ? tile::pack8<operand>(src[d / 4U], src[d / 4U + 1U]) : tile::U4{};
            *reinterpret_cast<tile::U4*>(query + d) = packet;
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i)
                bad_query |= (packet[i] & 0x7f800000U) == 0x7f800000U || (packet[i] & 0x7f80U) == 0x7f80U;
        }
        if (bad_query) atomicOr(base.failure, 4U);
    }
    __syncthreads();

    constexpr float neg_inf = -__builtin_huge_valf();
    float maximum = neg_inf, denominator = 0.0F;
    tile::Acc numerator[F];
#pragma unroll
    for (unsigned f = 0U; f < F; ++f) numerator[f] = tile::acc_zero();

    for (unsigned step = first_tile; step < last_tile; step += key_waves) {
        const unsigned t = step + key_wave;
        const unsigned key_begin = t * columns;
        const bool present = t < last_tile;
        if (!two_panels && !present) continue;

        // Both score and value reuse one page descriptor. An odd last
        // iteration still requires both panels to reach CTA barriers.
        const auto page = [&] {
            if constexpr (DensePagedPieces<Policy>) return Policy::read_kv_tile_pieces(args, key_begin, kv_head);
            else return false;
        }();
        const auto load_head = [&](unsigned key, bool value) {
            if constexpr (DensePagedPieces<Policy>) {
                const auto* src = present ? wmma_page_row(page, key, value) : nullptr;
                if constexpr (int8) {
                    return HipPagedInt8Head::bind(page.layout, src, kv_head);
                } else if constexpr (wmma_kv_form<Policy> == kv::Form::e4m3_e8m0_g32) {
                    return WmmaRowHead<kv::Form::e4m3_e8m0_g32>{page.layout, src, kv_head};
                } else {
                    return WmmaBf16Head{src ? reinterpret_cast<const std::uint16_t*>(page.layout.codes(src, kv_head))
                                            : nullptr};
                }
            } else {
                return WmmaBf16Head{!present ? nullptr : value ? Policy::value(args, key_begin + key, kv_head)
                                                               : Policy::key(args, key_begin + key, kv_head)};
            }
        };
        const auto load_piece = [](const auto& source, unsigned d) -> tile::U4 {
            if constexpr (int8) return source.template load_unscaled<tile::U4>(d);
            else return source.load(d);
        };

        const auto v_head = load_head(column, true);
        const auto stage_values = [&](WmmaValuePlane& values, unsigned plane) {
#pragma unroll
            for (unsigned f = 0U; f < value_plane_frags; ++f) {
                const unsigned d = f * columns + half * 8U;
                values.stage(column, d, load_piece(v_head, plane * value_plane_dims + d));
            }
        };

        // BQ32 coalesces K over both panels. Stage both V planes before
        // the same barrier so two panels can reuse K and V with one fence.
        if (two_panels) {
            if (present) {
#pragma unroll
                for (unsigned i = 0U; i < columns * pieces / (2U * wave_width); ++i) {
                    const unsigned packet = panel * wave_width + lane + i * (2U * wave_width);
                    const unsigned key = packet / pieces, piece = packet % pieces;
                    auto& keys = scratch.panel.keys[key_wave];
                    keys[tile::piece_slot(key, piece, pieces)] = load_piece(load_head(key, false), piece * 8U);
                }
                if (panel == 0U) {
#pragma unroll
                    for (unsigned plane = 0U; plane < value_planes; ++plane) {
                        stage_values(scratch.panel.values[key_wave][plane], plane);
                    }
                }
            }
            __syncthreads();
        }
        tile::Frag probability{};
        if (present) {
            const auto k_head = load_head(column, false);
            const auto fragment = [&](unsigned f) {
                if (two_panels) return tile::frag_swz(scratch.panel.keys[key_wave], column, f, pieces);

                const auto own = load_piece(k_head, f * columns + half * 8U);
                tile::U4 lo, hi;
#pragma unroll
                for (unsigned i = 0U; i < 4U; ++i) {
                    const auto other = hip_wave32_dpp::xor32<16>(own[i]);
                    lo[i] = half == 0U ? own[i] : other;
                    hi[i] = half == 0U ? other : own[i];
                }
                return wmma_fragment(lo, hi);
            };
            tile::Acc even_score = tile::acc_zero(), odd_score = tile::acc_zero();
#pragma unroll 1
            for (unsigned f = 0U; f < F; f += 2U) {
                even_score = tile::mma<operand>(fragment(f), tile::frag32(query + f * columns), even_score);
                odd_score = tile::mma<operand>(fragment(f + 1U), tile::frag32(query + (f + 1U) * columns), odd_score);
            }
            auto logits = even_score + odd_score;

            // Interior tiles are in every live row's split and outside the
            // relative-bias band. The dummy query columns have no stores.
            const bool interior = t >= interior_begin && t < interior_end;
            const bool active = interior || (write && t >= range.begin && t < range.end);
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) {
                float scale = Policy::kScaleLog2;
                if constexpr (int8) {
                    const auto src = static_cast<int>(tile::acc_row(e, lane));
                    scale *= __shfl(k_head.scale, src, wave_width);
                }
                logits[e] *= scale;
            }
            if (!interior) {
#pragma unroll
                for (unsigned e = 0U; e < 8U; ++e) {
                    const unsigned key = key_begin + tile::acc_row(e, lane);
                    if (active && key >= lo && key <= position) {
                        if constexpr (DenseScoreBias<Policy>) {
                            logits[e] += Policy::score_bias(args, row, head, position, key) * 1.4426950408889634F;
                        }
                    } else {
                        logits[e] = neg_inf;
                    }
                }
            }
            float next_max = maximum;
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) next_max = max(next_max, logits[e]);
            next_max = max(next_max, hip_wave32_dpp::xor32<16>(next_max));
            const float alpha = active ? __builtin_amdgcn_exp2f(maximum - next_max) : 1.0F;
            if (__any(alpha != 1.0F)) {
#pragma unroll
                for (unsigned f = 0U; f < F; ++f) numerator[f] *= alpha;
            }

            float sum = 0.0F;
#pragma unroll
            for (unsigned i = 0U; i < 4U; ++i) {
                float a = active ? __builtin_amdgcn_exp2f(logits[2U * i] - next_max) : 0.0F;
                float b = active ? __builtin_amdgcn_exp2f(logits[2U * i + 1U] - next_max) : 0.0F;
                sum += a + b;
                if constexpr (int8) {
                    a *= __shfl(v_head.scale, static_cast<int>(4U * i + half), wave_width);
                    b *= __shfl(v_head.scale, static_cast<int>(4U * i + half + 2U), wave_width);
                }
                const auto pair = tile::pack2<operand>(a, b);
                const auto other = hip_wave32_dpp::xor32<16>(pair);
                const auto even = half == 0U ? pair : other;
                const auto odd = half == 0U ? other : pair;
                probability[4U * i] = static_cast<std::uint16_t>(even);
                probability[4U * i + 1U] = static_cast<std::uint16_t>(odd);
                probability[4U * i + 2U] = static_cast<std::uint16_t>(even >> 16U);
                probability[4U * i + 3U] = static_cast<std::uint16_t>(odd >> 16U);
            }
            denominator = denominator * alpha + (sum + hip_wave32_dpp::xor32<16>(sum));
            maximum = next_max;
        }

        // Row-invariant windows: a WMMA key pair (2i, 2i + 1) whose P is zero on one side still rounds with that
        // key's V (src/core/chunk_contract.hpp, item 4). A one-row tile reads zero padding beyond its own position
        // and below its own window start; a window tile reads the neighbours' real V there. A row whose edge key
        // pairs fall in this tile takes its product from a V operand with those keys zeroed, as a one-row tile.
        unsigned edge_rows = 0U;
        unsigned edge_hi[Tile::panel_rows], edge_lo[Tile::panel_rows];
        if constexpr (row_equivalent) {
            const unsigned tile_lo = mask::window_lo(begin, window);
#pragma unroll
            for (unsigned r = 0U; r < Tile::panel_rows; ++r) {
                edge_hi[r] = edge_lo[r] = columns;
                if (r >= rows) continue;
                const unsigned at = begin + r, row_lo = mask::window_lo(at, window);
                // Real V above: key at + 1 belongs to a later row of this tile.
                if (at % 2U == 0U && r + 1U < rows && at + 1U - key_begin < columns) edge_hi[r] = at + 1U - key_begin;
                // Real V below: key row_lo - 1 is at or above the first row's window start.
                if (row_lo % 2U != 0U && row_lo > tile_lo && row_lo - 1U - key_begin < columns)
                    edge_lo[r] = row_lo - 1U - key_begin;
                if (edge_hi[r] != columns || edge_lo[r] != columns) edge_rows |= 1U << r;
            }
        }

        // A BQ16 wave reuses its own plane under wave32 lockstep.
        // Compiler fences keep its stores and LDS operand reads ordered.
        if (present) {
#pragma unroll
            for (unsigned plane = 0U; plane < value_planes; ++plane) {
                auto& values = two_panels ? scratch.panel.values[key_wave][plane] : scratch.private_value[wave];
                if (!two_panels) {
                    stage_values(values, plane);
                    asm volatile("" ::: "memory");
                }
#pragma unroll
                for (unsigned f = 0U; f < value_plane_frags; ++f) {
                    auto& acc = numerator[plane * value_plane_frags + f];
                    const auto value = values.fragment(f * columns + column);
                    if constexpr (row_equivalent) {
                        if (edge_rows != 0U) {
                            const auto prior = acc;
                            acc = tile::mma<operand>(value, probability, prior);
#pragma unroll
                            for (unsigned r = 0U; r < Tile::panel_rows; ++r) {
                                if ((edge_rows >> r & 1U) == 0U) continue;
                                const auto edge = tile::mma<operand>(
                                    wmma_zero_keys(value, edge_hi[r], edge_lo[r]), probability, prior);
                                if (row == r) acc = edge;
                            }
                            asm volatile("" : "+v"(acc));
                            continue;
                        }
                    }
                    acc = tile::mma<operand>(value, probability, acc);
                    asm volatile("" : "+v"(acc));
                }
                if (!two_panels) asm volatile("" ::: "memory");
            }
        }
        if (two_panels) __syncthreads();
    }

    // Reuse the staging allocation for the wave merge, output fragments in groups.
    // Only live queries publish or read a partial.
    __syncthreads();
    const unsigned partial_index = two_panels ? panel : key_wave - 1U;
    if (key_wave != 0U && write && half == 0U) {
        auto& partial = scratch.partial[partial_index];
        partial.maximum[column] = maximum;
        partial.denominator[column] = denominator;
    }
    __syncthreads();

    const bool owner = key_wave == 0U && write;
    const unsigned first_partial = two_panels ? panel : 0U;
    float own_weight = 0.0F, weights[wmma_waves - 1U]{};
    // Row-invariant windows: wave w streamed the tiles first_tile + w (mod 4), a one-row tile streams from its own
    // first tile. Summing the streams from the one that holds this row's first tile gives the one-row order.
    static_assert(!row_equivalent || wmma_waves == 4U);
    const unsigned rotation = row_equivalent ? (range.begin - first_tile) % wmma_waves : 0U;
    const auto pick = [](unsigned w, float s0, float s1, float s2, float s3) {
        return w == 0U ? s0 : w == 1U ? s1 : w == 2U ? s2 : s3;
    };
    if (owner && row_equivalent) {
        float merged_max = maximum, sums[wmma_waves], scales[wmma_waves];
        sums[0] = denominator;
#pragma unroll
        for (unsigned w = 1U; w < wmma_waves; ++w) {
            merged_max = max(merged_max, scratch.partial[w - 1U].maximum[column]);
            sums[w] = scratch.partial[w - 1U].denominator[column];
        }
        scales[0] = denominator != 0.0F ? __builtin_amdgcn_exp2f(maximum - merged_max) : 0.0F;
#pragma unroll
        for (unsigned w = 1U; w < wmma_waves; ++w)
            scales[w] = sums[w] != 0.0F ? __builtin_amdgcn_exp2f(scratch.partial[w - 1U].maximum[column] - merged_max)
                                        : 0.0F;
#pragma unroll
        for (unsigned j = 0U; j < wmma_waves; ++j) {
            const unsigned w = (rotation + j) % wmma_waves;
            const float sum = pick(w, sums[0], sums[1], sums[2], sums[3]);
            const float scale = pick(w, scales[0], scales[1], scales[2], scales[3]);
            if (j == 0U) denominator = sum * scale;
            else if (sum != 0.0F) denominator += sum * scale;
        }
        maximum = merged_max;
        own_weight = scales[0];
#pragma unroll
        for (unsigned w = 1U; w < wmma_waves; ++w) weights[w - 1U] = scales[w];
    } else if (owner) {
        float merged_max = maximum;
#pragma unroll
        for (unsigned w = 1U; w < wmma_waves; ++w) {
            if (w < key_waves) merged_max = max(merged_max, scratch.partial[first_partial + w - 1U].maximum[column]);
        }
        if (denominator != 0.0F) own_weight = __builtin_amdgcn_exp2f(maximum - merged_max);
        denominator *= own_weight;
        maximum = merged_max;
#pragma unroll
        for (unsigned w = 1U; w < wmma_waves; ++w) {
            if (w >= key_waves) continue;
            const auto& partial = scratch.partial[first_partial + w - 1U];
            const float sum = partial.denominator[column];
            if (sum == 0.0F) continue;
            weights[w - 1U] = __builtin_amdgcn_exp2f(partial.maximum[column] - maximum);
            denominator += sum * weights[w - 1U];
        }
    }
#pragma unroll
    for (unsigned f = 0U; f < F; f += merge_frags) {
        if (key_wave != 0U && write) {
#pragma unroll
            for (unsigned i = 0U; i < merge_frags; ++i) {
                scratch.partial[partial_index].numerator[i][lane] = numerator[f + i];
            }
        }
        __syncthreads();
        if (owner && row_equivalent) {
#pragma unroll
            for (unsigned i = 0U; i < merge_frags; ++i) {
                tile::Acc value = tile::acc_zero();
#pragma unroll
                for (unsigned j = 0U; j < wmma_waves; ++j) {
                    const unsigned w = (rotation + j) % wmma_waves;
                    const float scale = pick(w, own_weight, weights[0], weights[1], weights[2]);
                    const auto term = (w == 0U ? numerator[f + i]
                                               : scratch.partial[w == 0U ? 0U : w - 1U].numerator[i][lane]) * scale;
                    if (j == 0U) value = term;
                    else value += term;
                }
                numerator[f + i] = value;
            }
        } else if (owner) {
#pragma unroll
            for (unsigned i = 0U; i < merge_frags; ++i) {
                auto value = numerator[f + i] * own_weight;
#pragma unroll
                for (unsigned w = 1U; w < wmma_waves; ++w) {
                    if (w >= key_waves) continue;
                    value += scratch.partial[first_partial + w - 1U].numerator[i][lane] * weights[w - 1U];
                }
                numerator[f + i] = value;
            }
        }
        if (f + merge_frags < F) __syncthreads();
    }

    if (!owner) return;
    SinkRebase sink;
    float* output = nullptr;
    const bool partial = partition.splits > 1U;
    if (partial) {
        const unsigned heads = args.kv_heads * G;
        auto* partials = workspace + std::size_t(first + row) * lane_ws;
        const auto record = std::size_t(split) * heads + head;
        output = partials + record * D;
        if (half == 0U) {
            auto* stats = partials + std::size_t(partition.splits) * heads * D + record * 2U;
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
                       float* workspace, std::size_t lane_ws, attn::HipDecodeWmma wmma,
                       bool filter_short = false) {
    if (count == 0U) return hipSuccess;
    using Tile = HipDecodeWmmaTile<Policy::Shape::group>;
    using RowTile = HipDecodeWmmaTile<Policy::Shape::group, attn::HipDecodeWmma::panel_queries>;
    const bool contiguous = wmma_contiguous_window<Lanes> && !wmma.row_schedule;
    const unsigned tile_rows = wmma.invariant_window ? RowTile::tile_rows : Tile::tile_rows;
    const unsigned grid_rows = contiguous ? 1U + (count - 1U) / tile_rows : count;
    const dim3 grid(grid_rows, base.kv_heads, splits);
    const unsigned max_rows = wmma.row_schedule ? 1U :
        (contiguous || wmma.max_window_rows == 0U ? count : wmma.max_window_rows);
    const auto launch = [&]<WmmaPanels Mode> {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_wmma<Mode, Policy, BaseArgs, Lanes>),
                            grid, dim3(wmma_waves * wave_width), 0, stream, base, lanes, count, workspace, lane_ws,
                            max_rows == 1U, filter_short ? wmma.short_keys() : 0U);
        const auto status = hipGetLastError();
        if (status == hipSuccess) note_hip_decode_wmma<wmma_kv_form<Policy>, Mode>(wmma.row_schedule);
        return status;
    };
    if (wmma.invariant_window) return launch.template operator()<WmmaPanels::row_equivalent>();
    if (!Tile::uses_two_panels(max_rows)) return launch.template operator()<WmmaPanels::one>();
    if constexpr (wmma_contiguous_window<Lanes>) {
        const unsigned tail = 1U + (count - 1U) % Tile::tile_rows;
        if (Tile::uses_two_panels(tail)) return launch.template operator()<WmmaPanels::two>();
    }
    return launch.template operator()<WmmaPanels::per_window>();
}

} // namespace strix::attn_core::dense::packed_decode
