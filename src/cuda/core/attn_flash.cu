#include "strix/attention_split_plan.hpp"
#include "strix/attn/query_residual.hpp"
#include "strix/attn/kv_grouped_rows.hpp"
// Prefill attention (FAST class): causal flash attention, head_dim 256, GQA, BF16 KV cache, tensor cores (mma.sync m16n8k16 bf16, FP32
// accumulate). See attention.hpp attention_prefill_flash for the contract (NOT bitwise equal to attention_decode).
//
// CTA = 128 query rows x 1 query head, 8 warps of 16 query rows. Key tiles of 32 keys through a 2-stage cp.async pipeline. Q lives in
// registers as bf16 A fragments (the head-dimension k permutation: k step ks, quad lane q holds d = 16 ks + 4 q .. +3, the same
// permutation on the K side, so a thread reads its 4 K values with one LDS.64). S = Q K^T; online softmax in FP32 (exp2); P (bf16) feeds
// O += P V with V B-fragments from ldmatrix.trans. K rows are padded to 544 B (conflict-free LDS.64), V rows to 528 B (conflict-free ldmatrix).
#include "strix/device/decode_geometry.hpp"
#include "strix/exec/cohort_limits.hpp"
#include "attn_decode.cuh"
#include <cuda_fp16.h>
#include "attn_lanes.cuh"
#include "attn_flash_smem.hpp"

#include "common.cuh"
#include "resident_tail.cuh"
#include "attn_core/causal_prefill_order.hpp"
#include "attn_core/masks.hpp"
#include "attn_core/decode_lane_tile.hpp"
#include "attn_core/dense_flash_keysplit.hpp"
#include "attn_core/prepared_step.hpp"
#include "attn_core/relative_bias.hpp"
#include "core/byte_range.hpp"
#include "core/row_transforms.hpp"
#include "strix/env_flags.hpp"
#include "strix/lowprec/kv_q.hpp"
#include "strix/session/kv_pages.hpp"

#include <algorithm>
#include <atomic>
#include <bitset>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <iterator>
#include <utility>

namespace strix::cuda_core {

bool use_prepared_flash_bias_ahead(const PreparedBf16Flash& p) {
    static const bool enabled = envcfg::flag("STRIX_CUDA_FLASH_BIAS_AHEAD", true, EnvFlagMatch::exact);
    return enabled && prepared_flash_bias_ahead(p);
}

namespace {

constexpr int QB = 128, KT = 32;
namespace head_shapes = ::strix::attn::head_shapes;
// Head width of the prepared BF16 forms (layouts, KV writer, split workspace): the prepared-path users' width.
constexpr unsigned kPreparedDim = head_shapes::kPreparedHeadDim;
static_assert(QB == static_cast<int>(kPrefillFlashRowsPerTile) && KT == static_cast<int>(kPrefillFlashKeysPerTile));
constexpr auto step_position_limit = std::numeric_limits<unsigned>::max() - QB - KT;

[[nodiscard]] constexpr bool is_block_flash(const PreparedBf16Flash& p) noexcept {
    return p.bidirectional || p.row_window;
}

bool four_stage_prompt(std::uint32_t rows) {
    // One four-stage lever: the prepared-flash SWZ4 opt-in and its eligibility rule (causal prompt, no device position).
    static const bool enabled = envcfg::flag("STRIX_CUDA_PREPARED_FLASH_SWZ4", false, EnvFlagMatch::exact);
    return prepared_flash_swz4_eligible(enabled, rows, false, false);
}

// Shared-memory layouts of one K/V tile stage (byte offsets inside a stage). Both give conflict-free K LDS.64 and V ldmatrix;
// the arithmetic per row is identical (same tiles, same order), so every layout produces the same bits.
template <int Dim, int Keys = 32>
struct PadLayoutShape : device::decode_geometry::PaddedFlashStorage<Dim, Keys> {
    using Storage = device::decode_geometry::PaddedFlashStorage<Dim, Keys>;
    using Storage::KB;
    using Storage::VB;
    using Storage::K_TILE;
    __device__ static std::uint32_t k_chunk(std::uint32_t r, std::uint32_t ch) { return r * KB + ch * 16; }
    __device__ static std::uint32_t k_read(std::uint32_t r, int ks, int q4) { return r * KB + 32 * ks + 8 * q4; }
    __device__ static std::uint32_t v_chunk(std::uint32_t key, std::uint32_t ch) { return K_TILE + key * VB + ch * 16; }
};
template <int Dim, int Stages = 3, int Keys = 32>
struct SwzLayoutShape : device::decode_geometry::SwizzledFlashStorage<Dim, Stages, Keys> {
    using Storage = device::decode_geometry::SwizzledFlashStorage<Dim, Stages, Keys>;
    using Storage::BYTES;
    using Storage::K_TILE;
    __device__ static std::uint32_t k_chunk(std::uint32_t r, std::uint32_t ch) { return r * BYTES + ((((ch >> 1) ^ (r & 3)) << 5) | ((ch & 1) << 4)); }
    __device__ static std::uint32_t k_read(std::uint32_t r, int ks, int q4) { return r * BYTES + ((ks ^ (r & 3)) << 5) + 8 * q4; }
    __device__ static std::uint32_t v_chunk(std::uint32_t key, std::uint32_t ch) { return K_TILE + key * BYTES + ((ch ^ (key & 7)) << 4); }
};
struct PadLayout : PadLayoutShape<kPrefillFlashHeadDim> {};
struct SwzLayout : SwzLayoutShape<kPrefillFlashHeadDim> {};

template <class LY>
constexpr int smem_bytes() { return LY::STAGES * LY::STAGE; }

__device__ __forceinline__ void cp16(std::uint32_t smem_addr, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_addr), "l"(g));
}
template <bool Fp16 = false>
__device__ __forceinline__ void mma16(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    if constexpr (Fp16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <bool Fp16 = false>
__device__ __forceinline__ std::uint32_t pack2(float lo, float hi) {
    if constexpr (Fp16) {
        const __half2_raw bits = __floats2half2_rn(lo, hi);
        return std::uint32_t{bits.x} | (std::uint32_t{bits.y} << 16U);
    } else {
        std::uint32_t r;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
        return r;
    }
}
__device__ __forceinline__ float query_residual(float x) {
    const float rounded = __half2float(__float2half_rn(x));
    return ::strix::attn::query_residual(x, rounded);
}

__device__ __forceinline__ void ldsm_x4_trans(std::uint32_t (&r)[4], std::uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

struct ContiguousFlashKeys {
    static constexpr bool step = false;
    static constexpr bool projected = true;
};

struct StepFlashKeys {
    static constexpr bool step = true;
    const attn_core::PreparedStepCache& cache;
    const exec::StepBlock& descriptor;
    const state::SlotEntry& keys;
    const state::SlotEntry& values;
    unsigned row;

    __device__ __forceinline__ unsigned pending(unsigned position) const {
        return core::decode_state::pending_row(descriptor, row, position);
    }
    __device__ __forceinline__ bool visible(unsigned position) const {
        return position < keys.frontier || pending(position) != exec::kStepNoParent;
    }
    __device__ __forceinline__ void load(unsigned smem_k, unsigned smem_v, unsigned position,
                                         unsigned column, unsigned stride) const {
        if (position < keys.frontier) {
            cp16(smem_k, reinterpret_cast<const __nv_bfloat16*>(cache.keys.address(keys, position)) + column);
            cp16(smem_v, reinterpret_cast<const __nv_bfloat16*>(cache.values.address(values, position)) + column);
            return;
        }
        const unsigned source = pending(position);
        const bool present = source != exec::kStepNoParent;
        const auto offset = std::size_t{present ? source : row} * stride + column;
        const unsigned bytes = present ? 16U : 0U;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                     "r"(smem_k), "l"(cache.pending_keys + offset), "r"(bytes));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                     "r"(smem_v), "l"(cache.pending_values + offset), "r"(bytes));
    }
};

template <unsigned D>
struct PagedFlashKeys {
    static constexpr bool step = true;
    lowprec::KvQRowSelection selection;
    const __nv_bfloat16* keys;
    const __nv_bfloat16* values;
    __device__ __forceinline__ bool visible(unsigned position) const {
        return attn::kv_pages::row(selection, position) < selection.physical_rows;
    }
    __device__ __forceinline__ void load(unsigned smem_k, unsigned smem_v, unsigned position,
                                         unsigned column, unsigned) const {
        const auto page_offset = attn::kv_pages::bf16_offset(selection, position, column / D, D);
        const bool present = page_offset != SIZE_MAX;
        const auto offset = (present ? page_offset : 0U) + column % D;
        const unsigned bytes = present ? 16U : 0U;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                     "r"(smem_k), "l"(keys + offset), "r"(bytes));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                     "r"(smem_v), "l"(values + offset), "r"(bytes));
    }
};

// Fp8 = void reads BF16 rows; attn::kv_grouped_rows::Fp8 (E8M0 group scales) or Fp8Unit (unit scale,
// kv-fp8-e4m3-unit-v1) select the E4M3 decode of the same load body.
template <class Fp8>
struct FlashKvView {
    static constexpr bool step = true;
    const std::uint8_t* keys;
    const std::uint8_t* values;
    unsigned slots;
    bool wrapped;
    PreparedKvTail tail;

    __device__ __forceinline__ bool visible(unsigned) const { return true; }

    __device__ __forceinline__ void load(unsigned smem_k, unsigned smem_v, unsigned position,
                                         unsigned column, unsigned width) const {
        const bool mapped = tail.keys && position >= tail.device_rows;
        const auto slot = wrapped ? position % slots : session::kv_tail_local_row(position, tail.device_rows);
        const auto* k = mapped ? static_cast<const std::uint8_t*>(tail.keys) : keys;
        const auto* v = mapped ? static_cast<const std::uint8_t*>(tail.values) : values;
        if constexpr (!std::is_void_v<Fp8>) {
            const Fp8 layout{width};
            const auto row = layout.offset(slot);
            load_fp8(smem_k, k + row, column, layout.scale_offset(column));
            load_fp8(smem_v, v + row, column, layout.scale_offset(column));
        } else {
            const auto offset = (std::size_t{slot} * width + column) * sizeof(std::uint16_t);
            if (mapped) {
                store(smem_k, *reinterpret_cast<const uint4*>(k + offset));
                store(smem_v, *reinterpret_cast<const uint4*>(v + offset));
            } else {
                cp16(smem_k, k + offset);
                cp16(smem_v, v + offset);
            }
        }
    }

    __device__ __forceinline__ static void store(unsigned shared, uint4 words) {
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::
                     "r"(shared), "r"(words.x), "r"(words.y), "r"(words.z), "r"(words.w) : "memory");
    }

    __device__ __forceinline__ static void load_fp8(unsigned shared, const std::uint8_t* row, unsigned column,
                                                    std::size_t scale_offset) {
        std::uint8_t scale = 0U;
        if constexpr (Fp8::scaled) scale = row[scale_offset];
        const auto packed = *reinterpret_cast<const uint2*>(row + column);
        const auto decode = [scale](unsigned pair) {
            using Layout = Fp8;
            const auto low = Layout::decode(static_cast<std::uint8_t>(pair), scale);
            const auto high = Layout::decode(static_cast<std::uint8_t>(pair >> 8U), scale);
            return std::uint32_t{low} | std::uint32_t{high} << 16U;
        };
        store(shared, {decode(packed.x), decode(packed.x >> 16U), decode(packed.y), decode(packed.y >> 16U)});
    }
};

template <kv::Form F, bool SharePageAddress = false>
struct FlashPagedRows {
    static constexpr bool step = true;
    static constexpr bool projected = true;
    attn::kv_grouped_rows::Pages pages;
    unsigned slots;
    bool wrapped;

    __device__ __forceinline__ bool visible(unsigned) const { return true; }

    __device__ __forceinline__ void load(unsigned smem_k, unsigned smem_v, unsigned position,
                                         unsigned column, unsigned width) const {
        constexpr unsigned dim = kPreparedDim;
        const attn::kv_grouped_rows::Row<F> layout{width / dim, dim};
        const auto slot = wrapped ? position % slots : position;
        const std::uint8_t* key;
        const std::uint8_t* value;
        if constexpr (SharePageAddress) {
            auto* const page = pages.block(slot);
            const auto row = pages.row_index(slot);
            key = pages.row_in_block(page, row, false, layout.bytes());
            value = pages.row_in_block(page, row, true, layout.bytes());
        } else {
            key = pages.row(slot, false, layout.bytes());
            value = pages.row(slot, true, layout.bytes());
        }
        if constexpr (F == kv::Form::bf16) {
            cp16(smem_k, key + 2U * column);
            cp16(smem_v, value + 2U * column);
        } else {
            const auto head = column / dim;
            const auto col = column % dim;
            FlashKvView<void>::store(smem_k, attn::kv_grouped_rows::read_piece<uint4>(layout, key, head, col));
            FlashKvView<void>::store(smem_v, attn::kv_grouped_rows::read_piece<uint4>(layout, value, head, col));
        }
    }
};

template <class LY, bool Prepared, unsigned Threads, bool DecodeLanes, class Keys, class Cache>
__device__ __forceinline__ void load_kv_tile(std::uint32_t smem_stage, const Cache* kbase, const Cache* vbase,
                                             std::uint32_t key0, std::uint32_t nkeys_total, std::uint32_t first_key,
                                             std::uint32_t kvh, const AttentionDims& d, bool wrapped, const Keys& keys) {
    constexpr std::uint32_t D = LY::D, chunks = D / 8;
#pragma unroll
    for (unsigned i = 0; i < LY::keys * chunks / Threads; ++i) {
        const std::uint32_t idx = threadIdx.x + Threads * i, r = idx / chunks, ch = idx % chunks;
        if constexpr (DecodeLanes) {
            // Every consumer clamps its shared-memory addresses to its own window.
            if (key0 + r < first_key || key0 + r >= nkeys_total) continue;
        }
        if constexpr (Keys::step) {
            const auto key = min(max(key0 + r, first_key), nkeys_total - 1U);
            keys.load(smem_stage + LY::k_chunk(r, ch), smem_stage + LY::v_chunk(r, ch), key,
                      kvh * D + ch * 8U, d.kv_heads * D);
        } else if constexpr (Prepared) {
            // Tile edges may load any finite row for absent keys. The score mask drops them.
            const std::uint32_t key = min(max(key0 + r, first_key), nkeys_total - 1);
            const std::uint32_t slot = wrapped ? key % d.max_positions : key;
            const std::size_t offset = (static_cast<std::size_t>(slot) * d.kv_heads + kvh) * D + ch * 8;
            cp16(smem_stage + LY::k_chunk(r, ch), kbase + offset);
            cp16(smem_stage + LY::v_chunk(r, ch), vbase + offset);
        } else {
            const std::uint32_t key = min(key0 + r, nkeys_total - 1);
            cp16(smem_stage + LY::k_chunk(r, ch), kbase + static_cast<std::size_t>(key) * D + ch * 8);
            cp16(smem_stage + LY::v_chunk(r, ch), vbase + static_cast<std::size_t>(key) * D + ch * 8);
        }
    }
}

// Projected relative bias of the prompt flash (PreparedBf16Projection) plus the device flag of its finite check.
struct FlashProjection {
    const float* features = nullptr;
    const std::uint16_t* weights = nullptr;
    unsigned* failure = nullptr;
};
constexpr std::uint32_t kPW = kPreparedProjectedBiasWidth;
static_assert(kPW == 16U && kPreparedProjectedBiasMaxExtent % 8U == 0U, "projected rows are two 16-byte pieces");
// Dynamic smem past the K/V stages: the weights transposed to [distance][kPW] BF16, then one word (largest |w|).
constexpr std::uint32_t projected_smem_bytes(std::uint32_t extent) { return extent * kPW * 2U + 16U; }

using DecodeLaneTile = attn_core::DecodeLaneTile;
using DecodeLaneLayout = SwzLayoutShape<kPreparedDim, 2>;
constexpr unsigned paged_decode_lane_threads = DecodeLaneTile::legacy_rows * 32U;
constexpr unsigned decode_lane_smem = smem_bytes<DecodeLaneLayout>();
static_assert(decode_lane_smem == 32U * 1024U);
static_assert(attn_core::DecodeStepKeySplit::key_unit % KT == 0U);

struct DecodeLanePartials {
    attn_core::DecodeLaneKeySplit plan{};
    float* records = nullptr;
    unsigned pitch_rows = 0U;
    unsigned tile_row = 0U;
    unsigned active_splits = 1U;
    unsigned shard = 0U;  // read only by the compact row split (flash_body WorkShard)
};

bool packed_decode_lanes() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_PACKED_DECODE_ATTENTION", true, EnvFlagMatch::exact);
    return enabled;
}

// Launch geometry of the row split only (attn::RowSplitWork): the arithmetic and
// the attention identity are those of the row grid. A packed launch takes the
// compact grid: its row grid gives every follower row of a tile (up to 7 of 8)
// and every shard past a row's splits a CTA that only reads the lane words and
// exits. Unset: compact for packed launches, row grid otherwise; 1: compact
// always; 0: row grid always (the same-build control).
bool row_split_compact_grid(bool pack) {
    static const int mode = [] {
        const int m = envcfg::integer("STRIX_CUDA_ROW_SPLIT_COMPACT", -1);
        std::fprintf(stderr, "cuda_row_split_grid=%s (STRIX_CUDA_ROW_SPLIT_COMPACT)\n",
                     m == 1 ? "compact" : m == 0 ? "rows" : "packed-compact");
        return m;
    }();
    return mode == 1 || (mode != 0 && pack);
}

bool wide_decode_lane_tiles() {
    static const bool enabled = envcfg::flag(attn_core::kDecodeLaneRows8Env, attn_core::kDecodeLaneRows8Default,
                                             EnvFlagMatch::exact);
    return enabled;
}

template <class LY, bool Prepared, bool Bf16Gate = false, bool Bidirectional = false, class Keys = ContiguousFlashKeys,
          bool Projected = false, bool BiasAhead = false, bool Fp16 = false, bool QueryTwo = false, bool HeadRows = false,
          bool LongestFirst = false, bool RowWindow = false, bool SplitKeys = false, bool DecodeLanes = false,
          bool SplitDecodeLanes = false, unsigned DecodeLaneThreads = paged_decode_lane_threads,
          unsigned DecodeQueryGroup = 0U, bool StridedDecodeKeys = false, unsigned DecodeQueryPanels = 2U, bool DirectDecodeBf16 = false,
          bool RowSplitDecode = false, bool WorkShard = false>
__device__ __forceinline__ void flash_body(AttentionDims d, const float* q, GroupedView qv, const float* gate, GroupedView gv,
                                           const std::conditional_t<HeadRows, __half, __nv_bfloat16>* kc,
                                           const std::conditional_t<HeadRows, __half, __nv_bfloat16>* vc, std::uint32_t pos0,
                                           std::uint32_t rows, float* out, std::uint32_t nqb, std::uint32_t n_full,
                                           std::uint32_t tail_w, const PreparedBf16Flash& prepared, const Keys& keys = {},
                                           const FlashProjection& projection = {}, unsigned char* lane_storage = nullptr,
                                           DecodeLanePartials lane_partials = {}, std::uint16_t* direct_bf16 = nullptr) {
    constexpr bool BlockFlash = Bidirectional || RowWindow;
    static_assert(!SplitDecodeLanes || DecodeLanes);
    static_assert(!DecodeLanes || (Prepared && !HeadRows && !BlockFlash && !Projected && !BiasAhead && !Fp16 &&
                                   !SplitKeys && !Bf16Gate && LY::D == DecodeLaneLayout::D));
    constexpr bool PackDecodeQueries = DecodeQueryGroup != 0U;
    static_assert(!PackDecodeQueries || DecodeLanes);
    static_assert(!StridedDecodeKeys || (SplitDecodeLanes && PackDecodeQueries));
    static_assert(!RowSplitDecode || (StridedDecodeKeys && LY::keys == attn::DecodeRowSplit::key_block));
    static_assert(!DirectDecodeBf16 || (PackDecodeQueries && !SplitDecodeLanes));
    using QueryPanel = attn_core::DecodeQueryPanel<PackDecodeQueries ? DecodeQueryGroup : 1U, 16U>;
    constexpr unsigned threads = DecodeLanes ? DecodeLaneThreads : 256U;
    static_assert(DecodeQueryPanels == 1U || DecodeQueryPanels == 2U);
    constexpr bool KeysAllowProjected = [] {
        if constexpr (requires { Keys::projected; }) return Keys::projected;
        else return false;
    }();
    static_assert(!Projected || (Prepared && !BlockFlash && KeysAllowProjected), "projected bias: prompt rows only");
    static_assert(!QueryTwo || Fp16);
    static_assert(!SplitKeys || HeadRows || BlockFlash);
    // HeadRows: decode with the MMA rows = the query heads sharing one K/V head (block = K/V head), FP16 cache and query residual.
    static_assert(!HeadRows || (Prepared && Fp16 && QueryTwo && !Bf16Gate && !BlockFlash && !Keys::step && !Projected && !BiasAhead));
    constexpr int D = LY::D, KT = LY::keys;
    constexpr bool SliceValues = HeadRows && D == 512;
    constexpr int VD = SliceValues ? device::decode_geometry::F16ResidualFlashStorage<D>::value_width : D;
    extern __shared__ __align__(16) unsigned char dynamic_smem[];
    unsigned char* const smem = DecodeLanes ? lane_storage : dynamic_smem;
    // job -> tile (linear order = the former 2D grid: head-major, x fastest). Jobs below n_full are whole tiles (8 warps); the rest
    // split the remaining tiles into 8 / tail_w jobs of tail_w active warps (inactive warps still copy K/V and meet every barrier).
    std::uint32_t tile = blockIdx.x, wlo = 0, wn = 8;
    if (!DecodeLanes && blockIdx.x >= n_full) {
        const std::uint32_t k = blockIdx.x - n_full, per = 8 / tail_w;
        tile = n_full + k / per;
        wlo = (k % per) * tail_w;
        wn = tail_w;
    }
    const auto mapped = [&] {
        // Windowless ranges only: a windowed range does not grow with the query position (per-lane in the paged form).
        if constexpr (DecodeLanes) return attn_core::CausalPrefillTile{0U, 0U};
        else if constexpr (LongestFirst) {
            if (prepared.window == 0U) return attn_core::longest_first_tile(tile, nqb, d.heads);
            return attn_core::CausalPrefillTile{nqb - 1U - tile % nqb, tile / nqb};
        }
        else return attn_core::CausalPrefillTile{nqb - 1U - tile % nqb, tile / nqb};
    }();
    const std::uint32_t qb = mapped.row_block, head = mapped.head;
    const std::uint32_t G = PackDecodeQueries ? DecodeQueryGroup : d.heads / d.kv_heads;
    const std::uint32_t kvh = HeadRows || DecodeLanes ? tile : head / G;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q4 = lane & 3;
    const std::uint32_t row_base = qb * QB, wrow0 = row_base + warp * 16;
    // Prepared forms: a warp whose 16 rows all lie at or past `rows` (the one-row step, verify-row and lane forms, planned
    // calls, a prompt's last tile) has every score masked and stores nothing, and no other warp reads its registers: it only
    // copies K/V and meets the barriers, so each stored row runs the same instructions on the same tiles while the tile's
    // mma work shrinks (one row: 1/8). This live-row predicate is prepared-only: the plain prompt flash keeps every warp
    // active, but its pad2 machine code still changed, because every pad2 tile now ends on one unconditional barrier.
    const unsigned panel_first = QueryPanel::row(static_cast<unsigned>(warp), 0U);
    const bool act = PackDecodeQueries ? panel_first < rows && (DecodeQueryPanels == 2U || warp == 0) :
        DecodeLanes ? static_cast<unsigned>(warp) < rows : SliceValues ? warp < D / VD :
        static_cast<std::uint32_t>(warp) - wlo < wn && (!Prepared || wrow0 < rows);  // warp-uniform
    const auto fixed = attn_core::mask::block_tile_range(pos0, rows, prepared.window, RowWindow);
    std::uint32_t nkeys = BlockFlash ? fixed.end : pos0 + min(rows, row_base + QB);
    std::uint32_t first_key = BlockFlash ? fixed.begin :
        (Prepared ? attn_core::mask::window_lo(pos0 + row_base, prepared.window) : 0U);
    if constexpr (SplitKeys) {
        const auto plan = [&] {
            if constexpr (BlockFlash)
                return attn_core::dense::block_key_split_plan(pos0, rows, prepared.window, RowWindow);
            else
                return attn_split::decode_split_plan(pos0, prepared.window);
        }();
        if (blockIdx.y >= plan.splits) return;
        first_key = plan.chunk_begin(blockIdx.y);
        nkeys = plan.chunk_end(blockIdx.y);
    }
    [[maybe_unused]] unsigned shard = 0U;
    if constexpr (SplitDecodeLanes && !StridedDecodeKeys) {
        const auto plan = lane_partials.plan;
        shard = plan.shard(first_key) + blockIdx.z;
        if (shard > plan.shard(nkeys - 1U)) return;
        first_key = max(first_key, shard * plan.keys_per_split);
        const auto end = std::uint64_t{shard + 1U} * plan.keys_per_split;
        if (end < nkeys) nkeys = static_cast<unsigned>(end);
    }
    std::uint32_t tile_start = first_key / KT * KT;
    std::uint32_t ntiles = (nkeys - tile_start + KT - 1) / KT;
    std::uint32_t key_step = KT;
    if constexpr (StridedDecodeKeys) {
        const auto key_blocks = attn::DecodeKeyBlocks::cover(first_key, nkeys, KT);
        // The compact row split takes the shard from its work item.
        if constexpr (WorkShard) shard = lane_partials.shard;
        else shard = blockIdx.z;
        const auto offset = RowSplitDecode ? attn::DecodeRowSplit::at(pos0, prepared.window).block_offset(shard) : shard;
        tile_start = key_blocks.begin + offset * KT;
        ntiles = key_blocks.for_split(offset, lane_partials.active_splits);
        key_step = KT * lane_partials.active_splits;
    }
    const auto* kbase = Prepared ? kc : kc + static_cast<std::size_t>(kvh) * d.max_positions * D;
    const auto* vbase = Prepared ? vc : vc + static_cast<std::size_t>(kvh) * d.max_positions * D;
    const std::uint32_t smem_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));

    // prefetch tiles 0 .. STAGES - 2 (one commit group per tile slot; empty groups past the end keep the count uniform)
#pragma unroll
    for (int st = 0; st < LY::STAGES - 1; ++st) {
        if (st < static_cast<int>(ntiles)) {
            load_kv_tile<LY, Prepared, threads, DecodeLanes>(smem_base + st * LY::STAGE, kbase, vbase, tile_start + st * key_step,
                                       nkeys, first_key, kvh, d, prepared.wrapped, keys);
        }
        asm volatile("cp.async.commit_group;");
    }

    const unsigned query0 = static_cast<unsigned>(g), query1 = query0 + 8U;
    const unsigned packed_row0 = QueryPanel::row(static_cast<unsigned>(warp), query0);
    const unsigned packed_row1 = QueryPanel::row(static_cast<unsigned>(warp), query1);
    // HeadRows uses the GQA heads of one position. Packed decode uses
    // complete groups of heads from consecutive positions in the window.
    const std::uint32_t h0 = PackDecodeQueries ? kvh * G + QueryPanel::head(query0) :
        HeadRows || DecodeLanes ? kvh * G + min(static_cast<unsigned>(g), G - 1U) : head;
    const std::uint32_t h1 = PackDecodeQueries ? kvh * G + QueryPanel::head(query1) :
        HeadRows ? kvh * G + min(static_cast<unsigned>(g + 8), G - 1U) : h0;
    // Wide HeadRows keeps the once-rounded query image in shared memory (past the K/V stages), so the output
    // fragment fits in registers. Each 32-lane stripe spans all banks.
    constexpr bool StagePackedQuery = PackDecodeQueries && KT == 128;
    constexpr bool StageQuery = (HeadRows && D >= 256) || StagePackedQuery;
    [[maybe_unused]] const auto packed_q_index = [&](int ks, int i) { return ((warp * (D / 16) + ks) * 4 + i) * 32 + lane; };
    [[maybe_unused]] auto* staged_q = reinterpret_cast<std::uint32_t*>(smem + LY::STAGES * LY::STAGE);
    // Q fragments (rows g and g + 8 of the warp's 16)
    std::uint32_t qa[StageQuery ? 1 : D / 16][4];
    [[maybe_unused]] std::uint32_t qlo[QueryTwo && !StageQuery ? D / 16 : 1][4];
    if constexpr (!HeadRows) {
        if (!PackDecodeQueries || act) {
            const std::uint32_t r0 = PackDecodeQueries ? packed_row0 :
                DecodeLanes ? static_cast<unsigned>(warp) : wrow0 + g;
            const std::uint32_t r1 = PackDecodeQueries ? packed_row1 : DecodeLanes ? r0 : wrow0 + g + 8;
            const float* p0 = q + static_cast<std::size_t>(min(r0, rows - 1)) * qv.rs() + static_cast<std::size_t>(h0) * qv.gs() + 4 * q4;
            const float* p1 = q + static_cast<std::size_t>(min(r1, rows - 1)) * qv.rs() + static_cast<std::size_t>(h1) * qv.gs() + 4 * q4;
#pragma unroll
            for (int ks = 0; ks < D / 16; ++ks) {
                const float4 a = *reinterpret_cast<const float4*>(p0 + 16 * ks), b = *reinterpret_cast<const float4*>(p1 + 16 * ks);
                if constexpr (StagePackedQuery) {
                    staged_q[packed_q_index(ks, 0)] = pack2<Fp16>(a.x, a.y);
                    staged_q[packed_q_index(ks, 1)] = pack2<Fp16>(b.x, b.y);
                    staged_q[packed_q_index(ks, 2)] = pack2<Fp16>(a.z, a.w);
                    staged_q[packed_q_index(ks, 3)] = pack2<Fp16>(b.z, b.w);
                } else {
                    qa[ks][0] = pack2<Fp16>(a.x, a.y);
                    qa[ks][1] = pack2<Fp16>(b.x, b.y);
                    qa[ks][2] = pack2<Fp16>(a.z, a.w);
                    qa[ks][3] = pack2<Fp16>(b.z, b.w);
                }
                if constexpr (QueryTwo) {
                    qlo[ks][0] = pack2<true>(query_residual(a.x), query_residual(a.y));
                    qlo[ks][1] = pack2<true>(query_residual(b.x), query_residual(b.y));
                    qlo[ks][2] = pack2<true>(query_residual(a.z), query_residual(a.w));
                    qlo[ks][3] = pack2<true>(query_residual(b.z), query_residual(b.w));
                }
            }
        }
    } else if (act && (!SliceValues || warp == 0)) {
        const float* p0 = q + static_cast<std::size_t>(h0) * qv.gs() + 4 * q4;
        const float* p1 = q + static_cast<std::size_t>(h1) * qv.gs() + 4 * q4;
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) {
            const float4 a = *reinterpret_cast<const float4*>(p0 + 16 * ks), b = *reinterpret_cast<const float4*>(p1 + 16 * ks);
            const std::uint32_t hi[4] = {pack2<true>(a.x, a.y), pack2<true>(b.x, b.y), pack2<true>(a.z, a.w), pack2<true>(b.z, b.w)};
            const std::uint32_t lo[4] = {
                pack2<true>(query_residual(a.x), query_residual(a.y)), pack2<true>(query_residual(b.x), query_residual(b.y)),
                pack2<true>(query_residual(a.z), query_residual(a.w)), pack2<true>(query_residual(b.z), query_residual(b.w))};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (StageQuery) {
                    staged_q[(ks * 8 + i) * 32 + lane] = hi[i];
                    staged_q[(ks * 8 + 4 + i) * 32 + lane] = lo[i];
                } else {
                    qa[ks][i] = hi[i];
                    qlo[ks][i] = lo[i];
                }
            }
        }
    }
    if constexpr (SliceValues) __syncthreads();
    const unsigned value_base = SliceValues ? warp * VD : 0U;
    float o[VD / 8][4];
#pragma unroll
    for (int i = 0; i < VD / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = attn_core::mask::excluded_score, m1 = attn_core::mask::excluded_score, l0 = 0.0f, l1 = 0.0f;
    constexpr float log2e = 1.4426950408889634f;
    const float sl2 = d.scale * log2e;
    const std::uint32_t qpos0 = PackDecodeQueries ? pos0 + packed_row0 :
        DecodeLanes ? pos0 + static_cast<unsigned>(warp) : HeadRows ? pos0 : pos0 + wrow0 + g;
    const std::uint32_t qpos1 = PackDecodeQueries ? pos0 + packed_row1 : HeadRows || DecodeLanes ? qpos0 : qpos0 + 8;
    const std::uint32_t qrow0 = PackDecodeQueries ? (QueryPanel::valid(query0) ? packed_row0 : rows) :
        DecodeLanes ? (static_cast<unsigned>(g) < G ? static_cast<unsigned>(warp) : rows) :
        HeadRows ? static_cast<unsigned>(g) >= G : wrow0 + g;
    const std::uint32_t qrow1 = PackDecodeQueries ? (QueryPanel::valid(query1) ? packed_row1 : rows) :
        DecodeLanes ? rows : HeadRows ? static_cast<unsigned>(g + 8) >= G : qrow0 + 8;
    const std::uint32_t decode_lo = DecodeLanes
        ? attn_core::mask::window_lo(PackDecodeQueries ? pos0 + panel_first : qpos0, prepared.window) : 0U;
    const std::uint32_t decode_hi = PackDecodeQueries
        ? pos0 + min(panel_first + QueryPanel::positions, rows) - 1U : qpos0;
    [[maybe_unused]] unsigned first_shard = 0U, first_shard1 = 0U;
    if constexpr (SplitDecodeLanes && !StridedDecodeKeys) {
        if constexpr (PackDecodeQueries) {
            first_shard = lane_partials.plan.shard(attn_core::mask::window_lo(qpos0, prepared.window));
            first_shard1 = lane_partials.plan.shard(attn_core::mask::window_lo(qpos1, prepared.window));
        } else {
            first_shard = lane_partials.plan.shard(decode_lo);
        }
    }
    [[maybe_unused]] const auto row_keys0 = RowWindow
        ? (Bidirectional
               ? attn_core::mask::block_row_range(pos0, rows, min(qrow0, rows - 1U), prepared.window)
               : attn_core::mask::block_causal_row_range(pos0, rows, min(qrow0, rows - 1U), prepared.window, true))
        : fixed;
    [[maybe_unused]] const auto row_keys1 = RowWindow
        ? (Bidirectional
               ? attn_core::mask::block_row_range(pos0, rows, min(qrow1, rows - 1U), prepared.window)
               : attn_core::mask::block_causal_row_range(pos0, rows, min(qrow1, rows - 1U), prepared.window, true))
        : fixed;
    [[maybe_unused]] const attn_core::RelativeBiasRows bias{prepared.relative_bias, d.heads, prepared.relative_extent};
    if constexpr (Prepared && !SplitKeys && !StridedDecodeKeys) {
        if constexpr (PackDecodeQueries && SplitDecodeLanes) {
            if (prepared.sinks != nullptr) {
                const attn_core::AttentionSinkRows sinks{prepared.sinks, d.heads};
                if (qrow0 < rows && shard == first_shard) { m0 = sinks.sink(qrow0, h0) * log2e; l0 = q4 == 0 ? 1.0f : 0.0f; }
                if (qrow1 < rows && shard == first_shard1) { m1 = sinks.sink(qrow1, h1) * log2e; l1 = q4 == 0 ? 1.0f : 0.0f; }
            }
        } else if (!BlockFlash && prepared.sinks != nullptr && (!SplitDecodeLanes || shard == first_shard)) {
            const attn_core::AttentionSinkRows sinks{prepared.sinks, d.heads};
            if (qrow0 < rows) { m0 = sinks.sink(qrow0, h0) * log2e; l0 = q4 == 0 ? 1.0f : 0.0f; }
            if (qrow1 < rows) { m1 = sinks.sink(qrow1, h1) * log2e; l1 = q4 == 0 ? 1.0f : 0.0f; }
        }
    }
    // Projected bias: the BF16 weights transposed to [distance][kPW] in the smem past the K/V stages (lanes walk k
    // fastest), the features of this thread's rows qrow0 / qrow1 in registers. Distances outside the extent stay 0.
    [[maybe_unused]] float bx0[kPW] = {}, bx1[kPW] = {};
    [[maybe_unused]] const std::uint16_t* wl = nullptr;
    if constexpr (Projected) {
        const std::uint32_t extent = prepared.relative_extent, per_k = extent / 8U;
        auto* table = reinterpret_cast<std::uint16_t*>(smem + LY::STAGES * LY::STAGE);
        auto* top_word = reinterpret_cast<unsigned*>(table + extent * kPW);
        if (threadIdx.x == 0) *top_word = 0U;
        __syncthreads();
        unsigned top = 0U;  // largest |w| as BF16 magnitude bits (>= 0x7f80 when a weight is not finite)
        for (std::uint32_t idx = threadIdx.x; idx < kPW * per_k; idx += 256U) {
            const std::uint32_t k = idx % kPW, d0 = 8U * (idx / kPW);
            const uint4 w = *reinterpret_cast<const uint4*>(projection.weights + static_cast<std::size_t>(k) * extent + d0);
            const std::uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::uint32_t lo = words[j] & 0xFFFFU, hi = words[j] >> 16U;
                table[(d0 + 2U * j) * kPW + k] = static_cast<std::uint16_t>(lo);
                table[(d0 + 2U * j + 1U) * kPW + k] = static_cast<std::uint16_t>(hi);
                top = max(top, max(lo & 0x7FFFU, hi & 0x7FFFU));
            }
        }
        if (top) atomicMax(top_word, top);
        const auto features = [&](std::uint32_t row, float (&x)[kPW]) {
            const float* f = projection.features + (static_cast<std::size_t>(row) * d.heads + head) * kPW;
#pragma unroll
            for (std::uint32_t k = 0; k < kPW; k += 4U) {
                const float4 piece = *reinterpret_cast<const float4*>(f + k);
                x[k] = piece.x; x[k + 1U] = piece.y; x[k + 2U] = piece.z; x[k + 3U] = piece.w;
            }
        };
        if (act && qrow0 < rows) features(qrow0, bx0);
        if (act && qrow1 < rows) features(qrow1, bx1);
        __syncthreads();
        wl = table;
        // The image's finite check covers every distance of every (row, head), masked or not: one lane per row here.
        // relative_bias_bounded proves a row finite at once; otherwise every distance is evaluated.
        if (projection.failure != nullptr && act && q4 == 0) {
            const float w_max = ::strix::weight::scalar_float::u2f(*top_word << 16U);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const std::uint32_t qr = h ? qrow1 : qrow0;
                const float* x = h ? bx1 : bx0;
                if (qr >= rows || attn_core::relative_bias_bounded<kPW>(x, w_max)) continue;
                for (std::uint32_t dist = 0; dist < extent; ++dist) {
                    const float b = attn_core::relative_bias_chain<kPW>(
                        x, reinterpret_cast<const std::uint32_t*>(table + dist * kPW));
                    if (!isfinite(b)) { atomicOr(projection.failure, 1U); break; }
                }
            }
        }
    }

    // BiasAhead (a compile-time trait; the host picks the instance per launch): the relative bias of a key tile is
    // loaded one tile ahead. Same values (score_bias guards the extent and the causal side, qr < rows the row) and the
    // same arithmetic, but the load latency overlaps the previous tile instead of following this tile's scores. Masked
    // keys load a value that is never added. BiasAhead = false is the incumbent body (no look-ahead code is emitted).
    constexpr bool kTileBias = Prepared && !BlockFlash && !Projected && BiasAhead;
    [[maybe_unused]] float bias_next[4][4] = {};
    [[maybe_unused]] const auto load_bias = [&](std::uint32_t key0, float (&dst)[4][4]) {
#pragma unroll
        for (int nt = 0; nt < KT / 8; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::uint32_t kp = key0 + nt * 8 + 2 * q4 + (j & 1);
                const std::uint32_t qp = j < 2 ? qpos0 : qpos1, qr = j < 2 ? qrow0 : qrow1;
                dst[nt][j] = qr < rows ? bias.score_bias(qr, j < 2 ? h0 : h1, qp, kp) : 0.0f;
            }
    };
    if constexpr (kTileBias)
        if (act && ntiles != 0) load_bias(tile_start, bias_next);

    std::uint32_t stage_idx = 0;  // t % STAGES
    for (std::uint32_t t = 0; t < ntiles; ++t) {
        const std::uint32_t stage = stage_idx * LY::STAGE;
        if constexpr (LY::STAGES == 1) {
            load_kv_tile<LY, Prepared, threads, DecodeLanes>(smem_base, kbase, vbase, tile_start + t * key_step,
                                                            nkeys, first_key, kvh, d, prepared.wrapped, keys);
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        } else if constexpr (LY::STAGES == 2) {
            if (t + 1 < ntiles) {
                load_kv_tile<LY, Prepared, threads, DecodeLanes>(smem_base + (stage_idx ^ 1) * LY::STAGE, kbase, vbase,
                                           tile_start + (t + 1) * key_step, nkeys, first_key, kvh, d, prepared.wrapped, keys);
                asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();
        } else {
            // committed groups: tiles 0 .. t + STAGES - 2; tile t has landed once at most STAGES - 2 groups are pending
            asm volatile("cp.async.wait_group %0;" ::"n"(LY::STAGES - 2) : "memory");
            __syncthreads();  // tile t visible to every warp, and every warp is done with tile t - 1, whose stage is refilled now
            const std::uint32_t t_load = t + LY::STAGES - 1;
            if (t_load < ntiles) {
                const std::uint32_t ls = stage_idx == 0 ? LY::STAGES - 1 : stage_idx - 1;  // (t + STAGES - 1) % STAGES
                load_kv_tile<LY, Prepared, threads, DecodeLanes>(smem_base + ls * LY::STAGE, kbase, vbase,
                                           tile_start + t_load * key_step, nkeys, first_key, kvh, d, prepared.wrapped, keys);
            }
            asm volatile("cp.async.commit_group;");
        }
        stage_idx = stage_idx + 1 == static_cast<std::uint32_t>(LY::STAGES) ? 0 : stage_idx + 1;
        // Inactive warps only copy K/V: they skip the compute, and every warp meets the end-of-tile barrier
        // (pad2) at this one call site.
        const std::uint32_t key0 = tile_start + t * key_step;
        if (act && (!DecodeLanes || (key0 <= decode_hi && key0 + KT > decode_lo))) {
            const auto key_row = [&](unsigned r) {
                // Clamp shared reads to the live interval of this warp. The
                // legacy layout's interval belongs to one query position.
                if constexpr (DecodeLanes) return min(max(key0 + r, decode_lo), decode_hi) - key0;
                return r;
            };
            const unsigned char* sK = smem + stage;
            const std::uint32_t sV = smem_base + stage;
            float s[KT / 8][4];
            [[maybe_unused]] float bias_tile[4][4];
            if constexpr (kTileBias) {
#pragma unroll
                for (int nt = 0; nt < KT / 8; ++nt)
#pragma unroll
                    for (int j = 0; j < 4; ++j) bias_tile[nt][j] = bias_next[nt][j];
                if (t + 1 < ntiles) load_bias(tile_start + (t + 1) * KT, bias_next);
            }
#pragma unroll
            for (int nt = 0; nt < KT / 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            if constexpr (StageQuery) {
#pragma unroll 1
                for (int ks = 0; ks < D / 16; ++ks) {
                    std::uint32_t hi[4], lo[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if constexpr (StagePackedQuery) {
                            hi[i] = staged_q[packed_q_index(ks, i)];
                        } else {
                            hi[i] = staged_q[(ks * 8 + i) * 32 + lane];
                            lo[i] = staged_q[(ks * 8 + 4 + i) * 32 + lane];
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < KT / 8; ++nt) {
                        const uint2 b = *reinterpret_cast<const uint2*>(sK + LY::k_read(key_row(nt * 8 + g), ks, q4));
                        if constexpr (StagePackedQuery) {
                            mma16<Fp16>(s[nt], hi, b.x, b.y);
                        } else {
                            mma16<true>(s[nt], lo, b.x, b.y);
                            mma16<true>(s[nt], hi, b.x, b.y);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < D / 16; ++ks) {
#pragma unroll
                    for (int nt = 0; nt < KT / 8; ++nt) {
                        const uint2 b = *reinterpret_cast<const uint2*>(sK + LY::k_read(key_row(nt * 8 + g), ks, q4));
                        if constexpr (QueryTwo) mma16<true>(s[nt], qlo[ks], b.x, b.y);
                        mma16<Fp16>(s[nt], qa[ks], b.x, b.y);
                    }
                }
            }
            // scale (log2 domain) and causal mask
            const bool need_mask = key0 + KT - 1 > pos0 + wrow0;
            [[maybe_unused]] bool bias0 = true, bias1 = true;
            if constexpr (PackDecodeQueries && KT > 32) {
                const auto last_key = key0 + KT - 1U;
                const auto has_bias = [&](unsigned position) {
                    return prepared.relative_bias != nullptr && prepared.relative_extent != 0U &&
                        (position < last_key || position - last_key < prepared.relative_extent);
                };
                bias0 = has_bias(RowSplitDecode ? qpos0 : pos0 + panel_first);
                bias1 = RowSplitDecode ? has_bias(qpos1) : bias0;
            }
#pragma unroll
            for (int nt = 0; nt < KT / 8; ++nt)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v = s[nt][j] * sl2;
                    if constexpr (Prepared) {
                        const std::uint32_t kp = key0 + nt * 8 + 2 * q4 + (j & 1);
                        const std::uint32_t qp = j < 2 ? qpos0 : qpos1, qr = j < 2 ? qrow0 : qrow1;
                        if constexpr (BlockFlash) {
                            const auto live_keys = j < 2 ? row_keys0 : row_keys1;
                            bool visible = qr < rows && live_keys.contains(kp);
                            if constexpr (SplitKeys) visible = visible && kp >= first_key && kp < nkeys;
                            if (!visible) v = attn_core::mask::excluded_score;
                        } else {
                            const auto lo = attn_core::mask::window_lo(qp, prepared.window);
                            bool visible = qr < rows && attn_core::mask::causal_ok(kp, qp, lo);
                            if constexpr (SplitKeys) visible = visible && kp >= first_key && kp < nkeys;
                            if constexpr (Keys::step) visible = visible && keys.visible(kp);
                            if (!visible) {
                                v = attn_core::mask::excluded_score;
                            } else if constexpr (Projected) {
                                // score_bias of the projected image: kp <= qp here, 0 past the extent
                                const std::uint32_t dist = qp - kp;
                                float b = 0.0f;
                                if (dist < prepared.relative_extent) {
                                    const uint4* wp = reinterpret_cast<const uint4*>(wl + dist * kPW);
                                    const uint4 w0 = wp[0], w1 = wp[1];
                                    const std::uint32_t pairs[kPW / 2] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                                    b = attn_core::relative_bias_chain<kPW>(j < 2 ? bx0 : bx1, pairs);
                                }
                                v += b * log2e;
                            } else if constexpr (kTileBias) {
                                v += bias_tile[nt][j] * log2e;
                            } else if (j < 2 ? bias0 : bias1) {
                                v += bias.score_bias(qr, j < 2 ? h0 : h1, qp, kp) * log2e;
                            }
                        }
                    } else if (need_mask) {
                        const std::uint32_t kp = key0 + nt * 8 + 2 * q4 + (j & 1), qp = j < 2 ? qpos0 : qpos1;
                        if (kp > qp) v = attn_core::mask::excluded_score;
                    }
                    s[nt][j] = v;
                }
            float mx0 = attn_core::mask::excluded_score, mx1 = attn_core::mask::excluded_score;
#pragma unroll
            for (int nt = 0; nt < KT / 8; ++nt) {
                mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
                mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
            const float n0s = n0 == attn_core::mask::excluded_score ? 0.0f : n0, n1s = n1 == attn_core::mask::excluded_score ? 0.0f : n1;
            const float al0 = exp2f(m0 - n0s), al1 = exp2f(m1 - n1s);  // m = -inf -> 0
            m0 = n0;
            m1 = n1;
            l0 *= al0;
            l1 *= al1;
#pragma unroll
            for (int i = 0; i < VD / 8; ++i) {
                o[i][0] *= al0; o[i][1] *= al0; o[i][2] *= al1; o[i][3] *= al1;
            }
            std::uint32_t pa[KT / 16][4];
#pragma unroll
            for (int nt = 0; nt < KT / 8; ++nt) {
                const float p00 = exp2f(s[nt][0] - n0s), p01 = exp2f(s[nt][1] - n0s), p10 = exp2f(s[nt][2] - n1s), p11 = exp2f(s[nt][3] - n1s);
                l0 += p00 + p01;
                l1 += p10 + p11;
                const std::uint32_t lo = pack2<Fp16>(p00, p01), hi = pack2<Fp16>(p10, p11);
                pa[nt >> 1][(nt & 1) * 2 + 0] = lo;
                pa[nt >> 1][(nt & 1) * 2 + 1] = hi;
            }
            // O += P V : a0 = (row g, keys 2q..) of n-tile 2j, a1 = (row g+8, n-tile 2j), a2 = (row g, n-tile 2j+1), a3 = (g+8, 2j+1)
#pragma unroll
            for (int j = 0; j < KT / 16; ++j) {
                const std::uint32_t a[4] = {pa[j][0], pa[j][1], pa[j][2], pa[j][3]};
#pragma unroll
                for (int np = 0; np < VD / 16; ++np) {
                    std::uint32_t b[4];
                    const std::uint32_t key = 16 * j + ((lane >> 3) & 1) * 8 + (lane & 7), dcol = value_base + 8 * (2 * np + (lane >> 4));
                    ldsm_x4_trans(b, sV + LY::v_chunk(key_row(key), dcol / 8));
                    mma16<Fp16>(o[2 * np], a, b[0], b[1]);
                    mma16<Fp16>(o[2 * np + 1], a, b[2], b[3]);
                }
            }
        }
        if constexpr (LY::STAGES <= 2) __syncthreads();
    }
    if (!act) return;  // no barrier below
    // finalize
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if constexpr (StridedDecodeKeys) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned row = half == 0 ? qrow0 : qrow1;
            if (row >= rows) continue;
            const auto record = std::size_t{shard} * lane_partials.pitch_rows + lane_partials.tile_row + row;
            auto* part = lane_partials.records + (record * d.heads + (half == 0 ? h0 : h1)) * (D + 2U);
            const float sum = half == 0 ? l0 : l1;
            const float inverse = sum != 0.0F ? 1.0F / sum : 0.0F;
            if (q4 == 0) {
                part[0] = sum != 0.0F ? (half == 0 ? m0 : m1) + log2f(sum) : attn_core::mask::excluded_score;
                part[1] = sum != 0.0F ? 1.0F : 0.0F;
            }
#pragma unroll
            for (int nt = 0; nt < D / 8; ++nt)
                *reinterpret_cast<float2*>(part + 2U + 8U * nt + 2U * q4) =
                    make_float2(o[nt][2 * half] * inverse, o[nt][2 * half + 1] * inverse);
        }
        return;
    } else if constexpr (SplitDecodeLanes && PackDecodeQueries) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const auto row = half == 0 ? qrow0 : qrow1;
            const auto pos = half == 0 ? qpos0 : qpos1;
            const auto start = half == 0 ? first_shard : first_shard1;
            if (row >= rows || shard < start || shard > lane_partials.plan.shard(pos)) continue;
            const auto record = std::size_t{shard - start} * lane_partials.pitch_rows + lane_partials.tile_row + row;
            auto* part = lane_partials.records + (record * d.heads + (half == 0 ? h0 : h1)) * (D + 2U);
            if (q4 == 0) {
                part[0] = half == 0 ? m0 : m1;
                part[1] = half == 0 ? l0 : l1;
            }
#pragma unroll
            for (int nt = 0; nt < D / 8; ++nt)
                *reinterpret_cast<float2*>(part + 2U + 8U * nt + 2U * q4) = make_float2(o[nt][2 * half], o[nt][2 * half + 1]);
        }
        return;
    }
    if constexpr (SplitDecodeLanes) {
        // A contiguous replay can bind a single shard without partials. The
        // paged split always publishes a record using its existing policy.
        if (!std::is_same_v<Keys, ContiguousFlashKeys> || lane_partials.records) {
            if (qrow0 >= rows || shard < first_shard || shard > lane_partials.plan.shard(qpos0)) return;
            const auto record = std::size_t{shard - first_shard} * lane_partials.pitch_rows + lane_partials.tile_row + qrow0;
            auto* part = lane_partials.records + (record * d.heads + h0) * (D + 2U);
            if (q4 == 0) {
                part[0] = m0;
                part[1] = l0;
            }
#pragma unroll
            for (int nt = 0; nt < D / 8; ++nt)
                *reinterpret_cast<float2*>(part + 2U + 8U * nt + 2U * q4) = make_float2(o[nt][0], o[nt][1]);
            return;
        }
    }
    if constexpr (SplitKeys) {
        constexpr unsigned stride = D + 2U;
        const unsigned row0 = BlockFlash ? qrow0 : 0U;
        const unsigned row1 = BlockFlash ? qrow1 : 0U;
        const auto query0 = std::size_t{row0} * d.heads + h0;
        const auto query1 = std::size_t{row1} * d.heads + h1;
        float* part = out + std::size_t{blockIdx.y} * (BlockFlash ? rows : 1U) * d.heads * stride;
        if ((!SliceValues || warp == 0) && q4 == 0) {
            if (qrow0 < rows) { part[query0 * stride] = m0; part[query0 * stride + 1] = l0; }
            if (qrow1 < rows) { part[query1 * stride] = m1; part[query1 * stride + 1] = l1; }
        }
#pragma unroll
        for (int nt = 0; nt < VD / 8; ++nt) {
            const unsigned col = value_base + 8 * nt + 2 * q4;
            if (qrow0 < rows) *reinterpret_cast<float2*>(part + query0 * stride + 2 + col) =
                make_float2(o[nt][0], o[nt][1]);
            if (qrow1 < rows) *reinterpret_cast<float2*>(part + query1 * stride + 2 + col) =
                make_float2(o[nt][2], o[nt][3]);
        }
        return;
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
#pragma unroll
    for (int nt = 0; nt < VD / 8; ++nt) {
        const std::uint32_t dd = value_base + 8 * nt + 2 * q4;
        for (int h = 0; h < 2; ++h) {
            const std::uint32_t r = h ? qrow1 : qrow0;
            const std::uint32_t output_head = h ? h1 : h0;
            if (r >= rows) continue;
            float v0 = o[nt][2 * h] * (h ? i1 : i0), v1 = o[nt][2 * h + 1] * (h ? i1 : i0);
            if constexpr (Bf16Gate) {
                const auto index = (static_cast<std::size_t>(r) * d.heads + head) * D + dd;
                using ::strix::core::row_transforms::Bf16SigmoidProduct;
                Bf16SigmoidProduct{&v0, gate + index, &v0}(0);
                Bf16SigmoidProduct{&v1, gate + index + 1U, &v1}(0);
            } else if (gate != nullptr) {
                const float2 gt = *reinterpret_cast<const float2*>(gate + static_cast<std::size_t>(r) * gv.rs() + static_cast<std::size_t>(head) * gv.gs() + dd);
                v0 *= cc_sigmoid(gt.x);
                v1 *= cc_sigmoid(gt.y);
            }
            if constexpr (DirectDecodeBf16) {
                if (direct_bf16 != nullptr) {
                    const auto index = (static_cast<std::size_t>(r) * d.heads + output_head) * D + dd;
                    *reinterpret_cast<std::uint32_t*>(direct_bf16 + index) = pack2(v0, v1);
                    continue;
                }
            }
            *reinterpret_cast<float2*>(out + (static_cast<std::size_t>(r) * d.heads + output_head) * D + dd) = make_float2(v0, v1);
        }
    }
}

template <class LY>
__global__ void __launch_bounds__(256, 1)
    flash_kernel(AttentionDims d, const float* q, GroupedView qv, const float* gate, GroupedView gv,
                 const __nv_bfloat16* kc, const __nv_bfloat16* vc, std::uint32_t pos0,
                 std::uint32_t rows, float* out, std::uint32_t nqb, std::uint32_t n_full, std::uint32_t tail_w) {
    flash_body<LY, false>(d, q, qv, gate, gv, kc, vc, pos0, rows, out, nqb, n_full, tail_w, {});
}

template <class LY, bool Bidirectional, bool LongestFirst = false, bool RowWindow = false>
__global__ void __launch_bounds__(256, 1)
    flash_prepared_kernel(AttentionDims d, PreparedBf16Flash prepared, const float* q,
                          const __nv_bfloat16* kc, const __nv_bfloat16* vc, std::uint32_t pos0,
                          std::uint32_t rows, float* out, std::uint32_t tiles, bool overlap) {
    resident_tail::enter_if(overlap);
    flash_body<LY, true, false, Bidirectional, ContiguousFlashKeys, false, false, false, false, false, LongestFirst, RowWindow>(
        d, q, {rows, d.heads, d.head_dim}, nullptr, {}, kc, vc, pos0, rows, out, tiles, tiles * d.heads, 8, prepared);
}

template <class Fp8>
__global__ void __launch_bounds__(256, 1)
flash_kv_view_kernel(AttentionDims d, PreparedBf16Flash prepared, const float* q,
                     const void* keys, const void* values, std::uint32_t first, std::uint32_t rows,
                     float* out, std::uint32_t tiles, const unsigned* failure, PreparedKvTail tail, bool overlap) {
    resident_tail::enter_if(overlap);
    if (*failure != 0U) return;
    const FlashKvView<Fp8> view{static_cast<const std::uint8_t*>(keys), static_cast<const std::uint8_t*>(values),
                               d.max_positions, prepared.wrapped, tail};
    flash_body<PadLayoutShape<kPreparedDim>, true, false, false, FlashKvView<Fp8>>(
        d, q, {rows, d.heads, d.head_dim}, nullptr, {}, nullptr, nullptr,
        first, rows, out, tiles, tiles * d.heads, 8U, prepared, view);
}

template <kv::Form F>
__global__ void __launch_bounds__(256, 1)
flash_paged_rows_kernel(AttentionDims d, PreparedBf16Flash prepared, const float* q,
                        attn::kv_grouped_rows::Pages pages, std::uint32_t first, std::uint32_t rows,
                        float* out, std::uint32_t tiles, const unsigned* failure,
                        const std::uint32_t* device_position, bool overlap) {
    resident_tail::enter_if(overlap);
    if (*failure != 0U) return;
    if (device_position) first = *device_position;
    const FlashPagedRows<F> view{pages, d.max_positions, prepared.wrapped};
    flash_body<PadLayoutShape<kPreparedDim>, true, false, false, FlashPagedRows<F>>(
        d, q, {rows, d.heads, d.head_dim}, nullptr, {}, nullptr, nullptr,
        first, rows, out, tiles, tiles * d.heads, 8U, prepared, view);
}

// Lane layouts share a K/V head per CTA. Legacy keeps one position per warp
// with the one-row operands. The FAST trait packs several positions per MMA.
template <bool Split, unsigned Threads, unsigned QueryGroup = 0U, class Keys = ContiguousFlashKeys>
__device__ __forceinline__ void flash_decode_lane_tile(AttentionDims d, PreparedBf16Flash shape, const float* q,
    const __nv_bfloat16* k, const __nv_bfloat16* v, unsigned position, unsigned rows, float* out, const Keys& keys = {},
    DecodeLanePartials partials = {}) {
    __shared__ __align__(16) unsigned char storage[decode_lane_smem];
    flash_body<DecodeLaneLayout, true, false, false, Keys,
               false, false, false, false, false, false, false, false, true, Split, Threads, QueryGroup>(
        d, q, {rows, d.heads, d.head_dim}, nullptr, {}, k, v, position, rows, out, 1U, d.kv_heads, 8U, shape, keys,
        {}, storage, partials);
}

template <class Lanes>
__host__ __device__ __forceinline__ bool decode_lane_writes(const Lanes& block, unsigned row) {
    if constexpr (requires { block.writes(row); }) return block.writes(row);
    return true;
}

__device__ __forceinline__ void clear_decode_lane(AttentionDims d, float* out, std::size_t row, unsigned heads) {
    const unsigned width = d.head_dim * heads;
    out += row * d.heads * d.head_dim + blockIdx.x * width;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) out[i] = 0.0F;
}

template <kv::Form F, bool Split, class Lanes>
__global__ void __launch_bounds__(paged_decode_lane_threads, 3)
flash_paged_decode_lane_tiles(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                              Lanes block, const unsigned* failure, DecodeLanePartials partials) {
    if (*failure != 0U) return;
    const auto first = blockIdx.y;
    const auto row = std::size_t{block.first_row} + first;
    if (!decode_lane_writes(block, first)) {
        if constexpr (!Split) clear_decode_lane(d, images.out, row, d.heads / d.kv_heads);
        return;
    }
    const auto lane = block[first];
    const unsigned rows = DecodeLaneTile::count<DecodeLaneTile::legacy_rows>(first, block.count, [&](unsigned i) {
        if (!decode_lane_writes(block, i) || !decode_lane_writes(block, i - 1U)) return false;
        const auto a = block[i];
        const auto b = block[i - 1U];
        return a.pages.blocks == b.pages.blocks && a.pages.key_offset == b.pages.key_offset &&
               a.pages.value_offset == b.pages.value_offset && a.position == b.position + 1U;
    });
    if (rows == 0U) return;
    const auto offset = row * d.heads * d.head_dim;
    if (images.relative_bias) shape.relative_bias = images.relative_bias + row * d.heads * shape.relative_extent;
    if (images.sinks) shape.sinks = images.sinks + row * d.heads;
    const FlashPagedRows<F, true> view{lane.pages, d.max_positions, shape.wrapped};
    partials.tile_row = first;
    flash_decode_lane_tile<Split, paged_decode_lane_threads>(d, shape, images.q + offset, nullptr, nullptr,
        lane.position, rows, images.out + offset, view, partials);
}

template <kv::Form F, class Lanes>
__global__ void __launch_bounds__(256, 1)
flash_paged_lanes_kernel(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                         Lanes block, const unsigned* failure, bool overlap) {
    resident_tail::enter_if(overlap);
    if (*failure != 0U) return;
    const auto row = std::size_t{block.first_row} + blockIdx.y;
    const auto offset = row * d.heads * d.head_dim;
    if constexpr (requires { block.writes(blockIdx.y); }) {
        if (!block.writes(blockIdx.y)) {
            const auto head_offset = offset + blockIdx.x * d.head_dim;
            for (unsigned col = threadIdx.x; col < d.head_dim; col += blockDim.x)
                images.out[head_offset + col] = 0.0F;
            return;
        }
    }
    const auto lane = block[blockIdx.y];
    if (images.relative_bias) shape.relative_bias = images.relative_bias + row * d.heads * shape.relative_extent;
    if (images.sinks) shape.sinks = images.sinks + row * d.heads;
    const FlashPagedRows<F> view{lane.pages, d.max_positions, shape.wrapped};
    flash_body<PadLayoutShape<kPreparedDim>, true, false, false, FlashPagedRows<F>>(
        d, images.q + offset, {1U, d.heads, d.head_dim}, nullptr, {}, nullptr, nullptr,
        lane.position, 1U, images.out + offset, 1U, d.heads, 8U, shape, view);
}

template <class LY, bool RowWindow, bool Bidirectional = true>
__global__ void __launch_bounds__(256, 1)
flash_prepared_block_at_position_kernel(AttentionDims d, PreparedBf16Flash prepared, const float* q,
                                        const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                        const std::uint32_t* position, std::uint32_t rows, float* out,
                                        std::uint32_t tiles, bool overlap) {
    resident_tail::enter_if(overlap);
    const auto first = *position;
    constexpr std::uint32_t limit = UINT32_MAX - QB - KT;
    if (first > limit - rows) return;
    const auto keys = attn_core::mask::block_tile_range(first, rows, prepared.window, RowWindow);
    if (prepared.wrapped ? keys.end - keys.begin > d.max_positions : keys.end > d.max_positions) return;
    flash_body<LY, true, false, Bidirectional, ContiguousFlashKeys, false, false, false, false, false, false, RowWindow>(
        d, q, {rows, d.heads, d.head_dim}, nullptr, {}, kc, vc, first, rows, out, tiles, tiles * d.heads, 8U, prepared);
}

// The same tile body as the unsplit block, with per-(row, head) records.
template <bool RowWindow, bool Bidirectional = true>
__global__ void __launch_bounds__(256, 1)
flash_prepared_block_split_kernel(AttentionDims d, PreparedBf16Flash prepared, const float* q,
                                  const __nv_bfloat16* kc, const __nv_bfloat16* vc, std::uint32_t pos,
                                  const std::uint32_t* position, unsigned rows, float* partial, float* out, bool overlap) {
    resident_tail::enter_if(overlap);
    if (position) pos = *position;
    if (pos > step_position_limit - rows) return;
    const auto plan = attn_core::dense::block_key_split_plan(pos, rows, prepared.window, RowWindow);
    if (blockIdx.y >= plan.splits ||
        (prepared.wrapped ? plan.keys > d.max_positions : plan.last >= d.max_positions)) return;
    using LY = PadLayoutShape<kPreparedDim>;
    const GroupedView layout{rows, d.heads, d.head_dim};
    if (plan.splits == 1U) {
        flash_body<LY, true, false, Bidirectional, ContiguousFlashKeys, false, false, false, false, false, false, RowWindow>(
            d, q, layout, nullptr, {}, kc, vc, pos, rows, out, 1U, d.heads, 8U, prepared);
    } else {
        flash_body<LY, true, false, Bidirectional, ContiguousFlashKeys, false, false, false, false, false, false, RowWindow, true>(
            d, q, layout, nullptr, {}, kc, vc, pos, rows, partial, 1U, d.heads, 8U, prepared);
    }
}

struct BlockSplitMath {
    __host__ __device__ static float exp2(float x) { return exp2f(x); }
    __host__ __device__ static float fma(float a, float b, float c) { return fmaf(a, b, c); }
};

__global__ void merge_prepared_block_split(AttentionDims d, PreparedBf16Flash prepared, std::uint32_t pos,
                                           const std::uint32_t* position, unsigned rows, const float* partial,
                                           float* out, bool overlap) {
    resident_tail::enter_if(overlap);
    if (position) pos = *position;
    if (pos > step_position_limit - rows) return;
    const auto plan = attn_core::dense::block_key_split_plan(pos, rows, prepared.window, prepared.row_window);
    if (plan.splits <= 1U ||
        (prepared.wrapped ? plan.keys > d.max_positions : plan.last >= d.max_positions)) return;
    const auto query = std::size_t{blockIdx.y} * d.heads + blockIdx.x;
    const unsigned stride = d.head_dim + 2U;
    const attn_core::dense::BlockSplitRecords records{
        partial + query * stride, std::size_t{rows} * d.heads * stride, plan.splits};
    const unsigned component = threadIdx.x;
    out[query * d.head_dim + component] =
        attn_core::dense::merge_block_split_component<BlockSplitMath>(records, component);
}

template <class LY, bool LongestFirst = false>
__global__ void __launch_bounds__(256, 1)
    flash_prepared_projected_kernel(AttentionDims d, PreparedBf16Flash prepared, FlashProjection projection,
                                    const float* q, const __nv_bfloat16* kc, const __nv_bfloat16* vc, std::uint32_t pos0,
                                    std::uint32_t rows, float* out, std::uint32_t tiles, bool overlap) {
    resident_tail::enter_if(overlap);
    flash_body<LY, true, false, false, ContiguousFlashKeys, true, false, false, false, false, LongestFirst>(
        d, q, {rows, d.heads, d.head_dim}, nullptr, {}, kc, vc, pos0, rows, out, tiles, tiles * d.heads, 8, prepared,
        {}, projection);
}

template <class LY, kv::Form F, bool LongestFirst = false>
__global__ void __launch_bounds__(256, 1)
    flash_prepared_projected_paged_kernel(AttentionDims d, PreparedBf16Flash prepared, FlashProjection projection,
                                          const float* q, attn::kv_grouped_rows::Pages pages, std::uint32_t pos0,
                                          std::uint32_t rows, float* out, std::uint32_t tiles, bool overlap) {
    resident_tail::enter_if(overlap);
    if (projection.failure && *projection.failure != 0U) return;
    const FlashPagedRows<F> view{pages, d.max_positions, prepared.wrapped};
    flash_body<LY, true, false, false, FlashPagedRows<F>, true, false, false, false, false, LongestFirst>(
        d, q, {rows, d.heads, d.head_dim}, nullptr, {}, nullptr, nullptr, pos0, rows, out, tiles, tiles * d.heads, 8,
        prepared, view, projection);
}

template <class LY, bool LongestFirst>
__global__ void __launch_bounds__(256, 1)
flash_prepared_paged_kernel(AttentionDims dims, unsigned max_chunk, const lowprec::kv_q::Lane* lanes,
                            const std::uint64_t* generations, const unsigned* failure) {
    const auto& lane = lanes[blockIdx.y];
    const auto& a = lane.read;
    const auto& s = a.selection;
    if ((failure && *failure != 0U) || lane.generation == 0U || lane.generation != generations[blockIdx.y] ||
        a.query_rows == 0U || a.query_rows > max_chunk || a.query_position >= dims.max_positions ||
        a.query_rows > dims.max_positions - a.query_position || a.window > UINT32_MAX ||
        !lowprec::kv_q::prepared_paged_bf16(lane, dims.heads, dims.kv_heads, dims.head_dim)) return;
    const auto rows = static_cast<unsigned>(a.query_rows);
    const auto tiles = (rows + QB - 1U) / QB;
    if (blockIdx.x >= tiles * dims.heads) return;
    const PreparedBf16Flash prepared{lane.options.bias.logits, lane.options.sinks.logits, lane.options.bias.extent,
                                     static_cast<unsigned>(a.window), false};
    const auto* q = static_cast<const float*>(a.q.data);
    auto* out = static_cast<float*>(a.output.data);
    const auto* keys = static_cast<const __nv_bfloat16*>(a.k.data);
    const auto* values = static_cast<const __nv_bfloat16*>(a.v.data);
    flash_body<LY, true, false, false, PagedFlashKeys<LY::D>, false, false, false, false, false, LongestFirst>(
                         dims, q, {rows, dims.heads, LY::D}, nullptr, {}, keys, values,
                         static_cast<unsigned>(a.query_position), rows, out, tiles, tiles * dims.heads, 8,
                         prepared, PagedFlashKeys<LY::D>{s, keys, values});
}

template <class LY>
__global__ __launch_bounds__(256, 1)
void flash_prepared_step_kernel(AttentionDims d, PreparedBf16Flash prepared, const float* q,
                                const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                const std::uint32_t* position, float* out, bool overlap) {
    resident_tail::enter_if(overlap);
    flash_body<LY, true>(d, q, {1U, d.heads, d.head_dim}, nullptr, {}, kc, vc,
                         *position, 1U, out, 1U, d.heads, 8, prepared);
}

// Experimental FP16-cache decode: one block per K/V head, the MMA rows are its query heads (HeadRows).
template <class LY, bool SplitKeys>
__global__ __launch_bounds__(256, 1)
void flash_prepared_f16x2_step_kernel(AttentionDims d, PreparedBf16Flash prepared, const float* q,
                                     const __half* k, const __half* v, std::uint32_t pos,
                                     const std::uint32_t* device_position, float* out) {
    if (device_position) {
        const auto actual = *device_position;
        if (actual > pos) return;
        pos = actual;
    }
    flash_body<LY, true, false, false, ContiguousFlashKeys, false, false, true, true, true, false, false, SplitKeys>(
        d, q, {1U, d.heads, d.head_dim}, nullptr, {}, k, v, pos, 1U, out, 1U, d.kv_heads, 8, prepared);
}

template <int D, bool SplitKeys>
cudaError_t launch_flash_prepared_f16x2_step(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                             const float* q, const __half* k, const __half* v,
                                             std::uint32_t pos, const std::uint32_t* device_position,
                                             float* out, cudaStream_t stream, unsigned splits) {
    using Storage = device::decode_geometry::F16ResidualFlashStorage<D>;
    using Layout = PadLayoutShape<D, Storage::keys>;
    constexpr int shared = Storage::shared_bytes;
    static_assert(shared <= 99 * 1024);
    const auto kernel = flash_prepared_f16x2_step_kernel<Layout, SplitKeys>;
    if (auto e = flash_smem::reserve<shared>(kernel);
        e != cudaSuccess) return e;
    kernel<<<dim3(d.kv_heads, splits), 256, shared, stream>>>(d, prepared, q, k, v, pos, device_position, out);
    return cudaGetLastError();
}

__global__ void merge_f16x2_splits(AttentionDims d, PreparedBf16Flash p, std::uint32_t pos,
                                    const std::uint32_t* position, const float* partial, float* out, bool overlap) {
    resident_tail::enter_if(overlap);
    if (position) {
        const auto actual = *position;
        if (actual > pos) return;
        pos = actual;
    }
    const unsigned splits = attn_split::decode_split_plan(pos, p.window).splits;
    const unsigned head = blockIdx.x, width = d.head_dim, stride = width + 2U;
    constexpr float log2e = 1.4426950408889634f;
    const float sink = p.sinks ? p.sinks[head] * log2e : attn_core::mask::excluded_score;
    const std::size_t pitch = std::size_t{d.heads} * stride;
    const float* first = partial + std::size_t{head} * stride;
    float m = sink;
    for (unsigned i = 0; i < splits; ++i) m = fmaxf(m, first[i * pitch]);
    for (unsigned col = threadIdx.x; col < width; col += blockDim.x) {
        float den = p.sinks ? exp2f(sink - m) : 0.0f, num = 0.0f;
        for (unsigned i = 0; i < splits; ++i) {
            const float* src = first + i * pitch;
            const float factor = exp2f(src[0] - m);
            den = fmaf(factor, src[1], den);
            num = fmaf(factor, src[2U + col], num);
        }
        out[std::size_t{head} * width + col] = num / den;
    }
}

// The same step with the relative bias loaded one key tile ahead (use_prepared_flash_bias_ahead picks it per launch).
template <class LY>
__global__ __launch_bounds__(256, 1)
void flash_prepared_step_bias_ahead_kernel(AttentionDims d, PreparedBf16Flash prepared, const float* q,
                                           const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                           const std::uint32_t* position, float* out, bool overlap) {
    resident_tail::enter_if(overlap);
    flash_body<LY, true, false, false, ContiguousFlashKeys, false, true>(d, q, {1U, d.heads, d.head_dim}, nullptr, {}, kc, vc,
                                                                 *position, 1U, out, 1U, d.heads, 8, prepared);
}

template <unsigned Rows, class LY, bool Fp16, bool QueryTwo>
__global__ __launch_bounds__(256, 1) void flash_prepared_step_rows(attn_core::PreparedStepFlash args, bool overlap) {
    resident_tail::enter_if(overlap);
    const unsigned r = blockIdx.y;
    if (r >= Rows || !exec::step_row_valid(*args.step, r)) return;
    const auto& row = args.step->row[r];
    const auto* keys = args.cache.keys.slots.entry(row.slot);
    const auto* values = args.cache.values.slots.entry(row.slot);
    using core::decode_state::accepts;
    if (!accepts(keys, row.position) || !accepts(values, row.position) || keys->frontier != values->frontier ||
        row.position > step_position_limit) return;

    const AttentionDims dims{args.heads, args.kv_heads, LY::D, args.score_scale, keys->capacity};
    const auto heads = std::size_t{r} * args.heads;
    const auto first = heads * LY::D;
    const PreparedBf16Flash prepared{
        args.relative_logits ? args.relative_logits + heads * args.relative_extent : nullptr,
        args.sinks ? args.sinks + heads : nullptr, args.relative_extent, args.window, false};
    flash_body<LY, true, false, false, StepFlashKeys, false, false, Fp16, QueryTwo>(dims, args.queries + first, {1U, args.heads, LY::D}, nullptr, {}, nullptr, nullptr,
        row.position, 1U, args.output + first, 1U, args.heads, 8U,
        prepared, StepFlashKeys{args.cache, *args.step, *keys, *values, r});
}

template <class LY, bool Bidirectional = false>
cudaError_t launch_flash_prepared(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                 const float* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                 std::uint32_t pos0, std::uint32_t rows, float* out, cudaStream_t stream,
                                 const std::uint32_t* device_position) {
    if (device_position) {
        if constexpr (Bidirectional) {
            const auto tiles = (rows + QB - 1U) / QB;
            const auto kernel = prepared.row_window ? flash_prepared_block_at_position_kernel<LY, true, true>
                                                    : flash_prepared_block_at_position_kernel<LY, false, true>;
            if (auto e = flash_smem::reserve<smem_bytes<LY>()>(kernel);
                e != cudaSuccess) return e;
            const auto geometry = device::decode_geometry::prepared_flash(tiles * d.heads, 1, smem_bytes<LY>());
            return resident_tail::launch_step(kernel, geometry.grid<dim3>(), geometry.block<dim3>(), geometry.shared_bytes, stream,
                d, prepared, q, k_cache, v_cache, device_position, rows, out, tiles);
        }
        if (prepared.row_window) {
            const auto tiles = (rows + QB - 1U) / QB;
            const auto kernel = flash_prepared_block_at_position_kernel<LY, true, false>;
            if (auto e = flash_smem::reserve<smem_bytes<LY>()>(kernel);
                e != cudaSuccess) return e;
            const auto geometry = device::decode_geometry::prepared_flash(tiles * d.heads, 1, smem_bytes<LY>());
            return resident_tail::launch_step(kernel, geometry.grid<dim3>(), geometry.block<dim3>(), geometry.shared_bytes, stream,
                d, prepared, q, k_cache, v_cache, device_position, rows, out, tiles);
        }
        const auto kernel = !Bidirectional && use_prepared_flash_bias_ahead(prepared) ? flash_prepared_step_bias_ahead_kernel<LY>
                                                                                   : flash_prepared_step_kernel<LY>;
        if (auto e = flash_smem::reserve<smem_bytes<LY>()>(kernel); e != cudaSuccess)
            return e;
        const device::LaunchGeometry geometry = device::decode_geometry::prepared_flash(d.heads, 1, smem_bytes<LY>());
        return resident_tail::launch_step(kernel, geometry.grid<dim3>(), geometry.block<dim3>(), geometry.shared_bytes, stream,
            d, prepared, q, k_cache, v_cache, device_position, out);
    }
    const auto tiles = (rows + QB - 1U) / QB;
    auto kernel = flash_prepared_kernel<LY, Bidirectional>;
    if constexpr (Bidirectional) {
        if (prepared.row_window) kernel = flash_prepared_kernel<LY, true, false, true>;
    } else if (prepared.row_window) {
        kernel = flash_prepared_kernel<LY, false, false, true>;
    } else {
        if (tiles > 1 && d.heads > 1 && prepared.window == 0 && attn_core::longest_first_prefill())
            kernel = flash_prepared_kernel<LY, false, true>;
    }
    if (auto e = flash_smem::reserve<smem_bytes<LY>()>(kernel);
        e != cudaSuccess) return e;
    const auto geometry = device::decode_geometry::prepared_flash(tiles * d.heads, 1, smem_bytes<LY>());
    return resident_tail::launch_step(kernel, geometry.grid<dim3>(), geometry.block<dim3>(), geometry.shared_bytes, stream,
        d, prepared, q, k_cache, v_cache, pos0, rows, out, tiles);
}

template <bool Bf16Gate>
__global__ void __launch_bounds__(256, 1)
flash_planned_kernel(AttentionDims d, PreparedBf16Flash prepared, const float* q,
                     const __nv_bfloat16* k, const __nv_bfloat16* v,
                     cuda::core::attn::detail::PlanPosition position,
                     std::uint32_t rows, const float* gate, float* out, bool overlap) {
    resident_tail::enter_if(overlap);
    const auto first = position.device ? *position.device : position.host;
    if (first > position.last_start) return;
    // K4c plans admit at most 32 query rows, within a single Q tile.
    flash_body<PadLayoutShape<kPreparedDim>, true, Bf16Gate>(d, q, {rows, d.heads, d.head_dim}, gate, {},
        k, v, first, rows, out, 1U, d.heads, 8, prepared);
}

template <bool Bf16Gate>
cudaError_t launch_flash_planned(const AttentionDims& dims, const PreparedBf16Flash& prepared,
                                 const float* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                                 cuda::core::attn::detail::PlanPosition position, std::uint32_t rows,
                                 const float* gate, float* out, cudaStream_t stream) {
    constexpr auto smem = smem_bytes<PadLayoutShape<kPreparedDim>>();
    if (auto status = flash_smem::reserve<smem>(flash_planned_kernel<Bf16Gate>); status != cudaSuccess) return status;
    return resident_tail::launch_step(flash_planned_kernel<Bf16Gate>, dims.heads, 256, smem, stream,
        dims, prepared, q, k, v,
                                                                     position, rows, gate, out);
}

__global__ void iota_kernel(std::uint32_t* p, std::uint32_t n, std::uint32_t base, std::uint32_t step) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = base + step * i;
}

}  // namespace

cudaError_t flash_prepared_kv_view(const AttentionDims& d, const PreparedBf16Flash& prepared, const float* q,
                                  const void* keys, const void* values, std::uint32_t first, std::uint32_t rows,
                                  float* out, const unsigned* failure, cudaStream_t stream, PreparedKvTail tail,
                                  bool fp8) {
    return flash_prepared_kv_view(d, prepared, q, keys, values, first, rows, out, failure, stream, tail,
                                  fp8 ? KvViewForm::fp8_g32 : KvViewForm::bf16);
}

cudaError_t flash_prepared_kv_view(const AttentionDims& d, const PreparedBf16Flash& prepared, const float* q,
                                  const void* keys, const void* values, std::uint32_t first, std::uint32_t rows,
                                  float* out, const unsigned* failure, cudaStream_t stream, PreparedKvTail tail,
                                  KvViewForm form) {
    constexpr auto bytes = smem_bytes<PadLayoutShape<kPreparedDim>>();
    const auto kernel = form == KvViewForm::fp8_g32 ? flash_kv_view_kernel<attn::kv_grouped_rows::Fp8>
                      : form == KvViewForm::fp8_unit ? flash_kv_view_kernel<attn::kv_grouped_rows::Fp8Unit>
                                                     : flash_kv_view_kernel<void>;
    if (const auto status = flash_smem::reserve<bytes>(kernel);
        status != cudaSuccess) return status;
    const auto tiles = (rows + QB - 1U) / QB;
    return resident_tail::launch_step(kernel, tiles * d.heads, 256U, bytes, stream,
        d, prepared, q, keys, values, first, rows, out, tiles, failure, tail);
}

struct PagedRowRange {
    attn::kv_grouped_rows::Pages pages;
    unsigned position;
    const unsigned* device_position;
    unsigned first_row = 0U;
    unsigned count;

    __device__ attn::kv_grouped_rows::Lane operator[](unsigned row) const {
        return {pages, (device_position ? *device_position : position) + row};
    }
};

template <class Block>
cudaError_t launch_paged_row_split(const AttentionDims& d, const PreparedBf16Flash& shape,
    const PreparedBf16LaneImages& images, const Block& block, kv::Form form, const unsigned* failure,
    cudaStream_t stream, PreparedPagedRowSplit row_split);

cudaError_t flash_prepared_paged_rows(const AttentionDims& d, const PreparedBf16Flash& prepared, const float* q,
                                      attn::kv_grouped_rows::Pages pages, kv::Form form, std::uint32_t first,
                                      std::uint32_t rows, float* out, const unsigned* failure, cudaStream_t stream,
                                      const std::uint32_t* device_position, PreparedPagedRowSplit row_split) {
    if (!row_split.workspace.empty())
        return launch_paged_row_split(d, prepared, {q, nullptr, nullptr, prepared.relative_bias, prepared.sinks, out},
            PagedRowRange{pages, first, device_position, 0U, rows}, form, failure, stream, row_split);
    constexpr auto bytes = smem_bytes<PadLayoutShape<kPreparedDim>>();
    const auto tiles = (rows + QB - 1U) / QB;
    return attn::kv_grouped_rows::dispatch(form, [&]<kv::Form F>() {
        const auto kernel = flash_paged_rows_kernel<F>;
        const auto status = flash_smem::reserve<bytes>(kernel);
        if (status != cudaSuccess) return status;
        return resident_tail::launch_step(kernel, tiles * d.heads, 256U, bytes, stream,
            d, prepared, q, pages, first, rows, out, tiles, failure, device_position);
    }, cudaErrorNotSupported);
}

template <class Lanes>
__global__ void merge_paged_decode_lane_tiles(AttentionDims d, unsigned window, float* out, Lanes block,
                                               const unsigned* failure, DecodeLanePartials partials) {
    if (*failure != 0U) return;
    const unsigned row = blockIdx.y, head = blockIdx.x, component = threadIdx.x;
    if (!decode_lane_writes(block, row)) {
        clear_decode_lane(d, out, std::size_t{block.first_row} + row, 1U);
        return;
    }
    const auto position = block[row].position;
    const auto first = attn_core::mask::window_lo(position, window);
    const auto shards = partials.plan.shard(position) - partials.plan.shard(first) + 1U;
    const unsigned stride = d.head_dim + 2U;
    const auto* record = partials.records + (std::size_t{row} * d.heads + head) * stride;
    const attn_core::dense::BlockSplitRecords records{record, std::size_t{block.count} * d.heads * stride, shards};
    // With only one shard, use exactly the unsplit output normalization.
    const float value = shards == 1U ? record[2U + component] * (1.0F / record[1]) :
        attn_core::dense::merge_block_split_component<BlockSplitMath>(records, component);
    out[((std::size_t{block.first_row} + row) * d.heads + head) * d.head_dim + component] = value;
}

template <class Lanes>
static cudaError_t launch_paged_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                     const PreparedBf16LaneImages& images, const Lanes& block,
                                     kv::Form form, const unsigned* failure, cudaStream_t stream,
                                     float* split_records = nullptr, unsigned split_grid = 1U,
                                     PreparedPagedRowSplit row_split = {}) {
    if (!row_split.workspace.empty())
        return launch_paged_row_split(d, shape, images, block, form, failure, stream, row_split);
    constexpr auto bytes = smem_bytes<PadLayoutShape<kPreparedDim>>();
    return attn::kv_grouped_rows::dispatch(form, [&]<kv::Form F>() {
        if (packed_decode_lanes()) {
            if (split_records && split_grid > 1U) {
                const DecodeLanePartials partials{attn_core::DecodeLaneKeySplit::for_capacity(d.max_positions, shape.window),
                                                   split_records, block.count};
                flash_paged_decode_lane_tiles<F, true><<<dim3(d.kv_heads, block.count, split_grid), paged_decode_lane_threads,
                                                        0, stream>>>(d, shape, images, block, failure, partials);
                if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
                merge_paged_decode_lane_tiles<<<dim3(d.heads, block.count), d.head_dim, 0, stream>>>(
                    d, shape.window, images.out, block, failure, partials);
                return cudaGetLastError();
            }
            flash_paged_decode_lane_tiles<F, false><<<dim3(d.kv_heads, block.count), paged_decode_lane_threads, 0, stream>>>(
                d, shape, images, block, failure, {});
            return cudaGetLastError();
        }
        const auto kernel = flash_paged_lanes_kernel<F, Lanes>;
        const auto status = flash_smem::reserve<bytes>(kernel);
        if (status != cudaSuccess) return status;
        return resident_tail::launch_step(kernel, dim3(d.heads, block.count), 256U, bytes, stream,
            d, shape, images, block, failure);
    }, cudaErrorNotSupported);
}

cudaError_t flash_prepared_paged_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                       const PreparedBf16LaneImages& images,
                                       const attn::kv_grouped_rows::LaneBlock& block, kv::Form form,
                                       const unsigned* failure, cudaStream_t stream, float* split_records,
                                       unsigned split_grid, PreparedPagedRowSplit row_split) {
    return launch_paged_lanes(d, shape, images, block, form, failure, stream, split_records, split_grid, row_split);
}

cudaError_t flash_prepared_paged_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                       const PreparedBf16LaneImages& images,
                                       const attn::kv_grouped_rows::DeviceLaneBlock& block, kv::Form form,
                                       const unsigned* failure, cudaStream_t stream, float* split_records,
                                       unsigned split_grid, PreparedPagedRowSplit row_split) {
    return launch_paged_lanes(d, shape, images, block, form, failure, stream, split_records, split_grid, row_split);
}

cudaError_t flash_prepared_paged_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                       const PreparedBf16LaneImages& images, const attn::PagedStepLanes& block,
                                       kv::Form form, const unsigned* failure, cudaStream_t stream,
                                       PreparedPagedRowSplit row_split) {
    return launch_paged_lanes(d, shape, images, block, form, failure, stream, nullptr, 1U, row_split);
}

cudaError_t attention_prefill_flash(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate, const GroupedView& gv,
                                    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, std::uint32_t pos0, std::uint32_t rows,
                                    float* out, cudaStream_t stream, FlashPipe pipe, FlashTail tail, std::uint32_t tail_warps) {
    static_assert(PadLayout::D == static_cast<int>(kPrefillFlashHeadDim) && SwzLayout::D == static_cast<int>(kPrefillFlashHeadDim));
    if (!can_launch_prefill_flash(d, pos0, rows)) return cudaErrorInvalidValue;
    int sms = 0;
    if (tail != FlashTail::off) {
        int dev = 0;
        if (auto e = cudaGetDevice(&dev); e != cudaSuccess) return e;
        if (auto e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev); e != cudaSuccess) return e;
    }
    const FlashPlan pl = flash_plan(rows, d.heads, static_cast<std::uint32_t>(sms), tail, tail_warps);
    const std::uint32_t nqb = (rows + QB - 1) / QB;
    const dim3 grid(pl.jobs);
    if (pipe == FlashPipe::swz3) {
        if (auto e = flash_smem::reserve<smem_bytes<SwzLayout>()>(flash_kernel<SwzLayout>);
            e != cudaSuccess)
            return e;
        flash_kernel<SwzLayout><<<grid, 256, smem_bytes<SwzLayout>(), stream>>>(d, q, qv, gate, gv, k_cache, v_cache, pos0, rows, out, nqb,
                                                                                 pl.full, pl.tail_warps);
    } else {
        if (auto e = flash_smem::reserve<smem_bytes<PadLayout>()>(flash_kernel<PadLayout>);
            e != cudaSuccess)
            return e;
        flash_kernel<PadLayout><<<grid, 256, smem_bytes<PadLayout>(), stream>>>(d, q, qv, gate, gv, k_cache, v_cache, pos0, rows, out, nqb,
                                                                                 pl.full, pl.tail_warps);
    }
    return cudaGetLastError();
}

static bool valid_flash_geometry(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                         const float* q, std::uint32_t pos0, std::uint32_t rows,
                                         float* out, FlashPipe pipe, unsigned expected_dim) {
    constexpr std::uint32_t limit = UINT32_MAX - QB - KT;
    constexpr auto grid_limit = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    constexpr auto max_floats = std::numeric_limits<std::size_t>::max() / sizeof(float);
    constexpr auto max_bf16 = std::numeric_limits<std::size_t>::max() / sizeof(__nv_bfloat16);
    const auto aligned = [](const void* ptr) { return ptr && reinterpret_cast<std::uintptr_t>(ptr) % 16U == 0; };
    if (d.head_dim != expected_dim || rows == 0 || d.heads == 0 || d.kv_heads == 0 || d.heads % d.kv_heads != 0 ||
        d.heads / d.kv_heads > head_shapes::kPreparedGroupCapacity || !std::isfinite(d.scale) || d.heads > limit / d.head_dim ||
        pos0 > limit || rows > limit - pos0 || d.heads > grid_limit / ((rows + QB - 1U) / QB) ||
        !aligned(q) || !aligned(out) || q == out ||
        (pipe != FlashPipe::pad2 && pipe != FlashPipe::swz3) || d.max_positions == 0 ||
        d.heads > max_floats / rows / d.head_dim || d.kv_heads > max_bf16 / d.max_positions / d.head_dim ||
        (prepared.relative_extent != 0 &&
            (!prepared.relative_bias || d.heads > max_floats / rows / prepared.relative_extent))) return false;

    const auto end = pos0 + rows;
    if (is_block_flash(prepared) && (prepared.relative_bias || prepared.relative_extent || prepared.sinks))
        return false;
    const auto begin = is_block_flash(prepared)
        ? attn_core::mask::block_tile_range(pos0, rows, prepared.window, prepared.row_window).begin
        : attn_core::mask::window_lo(pos0, prepared.window);
    return prepared.wrapped ? prepared.window != 0 && d.max_positions >= end - begin : d.max_positions >= end;
}

bool can_launch_prepared_flash_geometry(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                         const float* q, std::uint32_t pos0, std::uint32_t rows,
                                         float* out, FlashPipe pipe) {
    return valid_flash_geometry(d, prepared, q, pos0, rows, out, pipe, kPreparedDim);
}

namespace {
__global__ void unpack_flash_qkv(const float* x, float* q, __nv_bfloat16* k, __nv_bfloat16* v,
                                 unsigned width, std::size_t count) {
    const auto i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto src = i + 2 * (i / width) * width;
    q[i] = x[src];
    k[i] = __float2bfloat16_rn(x[src + width]);
    v[i] = __float2bfloat16_rn(x[src + 2 * width]);
}
}  // namespace

cudaError_t try_bidirectional_qkv_flash(const AttentionDims& d, const float* qkv, float* out,
                                        void* scratch, cudaStream_t stream, bool& launched) {
    launched = false;
    const unsigned rows = d.max_positions;
    PreparedBf16Flash prepared{};
    prepared.bidirectional = true;
    auto* q = static_cast<float*>(scratch);
    if ((d.head_dim != 64U && d.head_dim != kPreparedDim) || d.heads != d.kv_heads ||
        !qkv || reinterpret_cast<std::uintptr_t>(qkv) % 16U || qkv == q || qkv == out ||
        !valid_flash_geometry(d, prepared, q, 0, rows, out, FlashPipe::pad2, d.head_dim))
        return cudaSuccess;

    const unsigned width = d.heads * d.head_dim;
    const auto count = std::size_t{rows} * width;
    const auto blocks = (count + 255U) / 256U;
    if (blocks > static_cast<unsigned>(std::numeric_limits<int>::max())) return cudaSuccess;
    // Both supported widths keep each contiguous plane 16-byte aligned.
    auto* k = reinterpret_cast<__nv_bfloat16*>(q + count);
    auto* v = k + count;
    launched = true;
    unpack_flash_qkv<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(qkv, q, k, v, width, count);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    if (d.head_dim == 64U)
        return launch_flash_prepared<PadLayoutShape<64>, true>(d, prepared, q, k, v, 0, rows, out, stream, nullptr);
    return launch_flash_prepared<PadLayoutShape<kPreparedDim>, true>(d, prepared, q, k, v, 0, rows, out, stream, nullptr);
}

bool can_launch_prepared_bf16_flash(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                    const float* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                    std::uint32_t pos0, std::uint32_t rows, float* out, FlashPipe pipe) {
    const auto aligned = [](const void* ptr) { return ptr && reinterpret_cast<std::uintptr_t>(ptr) % 16U == 0U; };
    return aligned(k_cache) && aligned(v_cache) && k_cache != v_cache &&
           can_launch_prepared_flash_geometry(d, prepared, q, pos0, rows, out, pipe);
}

cudaError_t attention_prefill_prepared_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                            const float* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                            std::uint32_t pos0, std::uint32_t rows, float* out, cudaStream_t stream,
                                            FlashPipe pipe, const std::uint32_t* device_position) {
    if ((device_position && rows != 1U && !is_block_flash(prepared)) ||
        !can_launch_prepared_bf16_flash(d, prepared, q, k_cache, v_cache, pos0, rows, out, pipe)) {
        return cudaErrorInvalidValue;
    }
    static const bool four_stages = envcfg::flag("STRIX_CUDA_PREPARED_FLASH_SWZ4", false, EnvFlagMatch::exact);
    if (prepared_flash_swz4_eligible(four_stages, rows, device_position != nullptr, is_block_flash(prepared)))
        return launch_flash_prepared<SwzLayoutShape<kPreparedDim, 4>>(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream,
                                                           nullptr);
    if (pipe == FlashPipe::swz3) {
        if (prepared.bidirectional)
            return launch_flash_prepared<SwzLayoutShape<kPreparedDim>, true>(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream,
                                                                   device_position);
        return launch_flash_prepared<SwzLayoutShape<kPreparedDim>>(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream,
                                                        device_position);
    }
    if (prepared.bidirectional)
        return launch_flash_prepared<PadLayoutShape<kPreparedDim>, true>(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream,
                                                               device_position);
    return launch_flash_prepared<PadLayoutShape<kPreparedDim>>(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream,
                                                     device_position);
}

std::size_t prepared_bf16_block_split_workspace_floats(const AttentionDims& d, unsigned rows, unsigned window) {
    const unsigned capacity = attn_core::dense::block_key_split_capacity(rows, window);
    if (capacity <= 1U || d.head_dim != kPreparedDim ||
        d.heads > std::numeric_limits<std::size_t>::max() / sizeof(float) / capacity / rows / (d.head_dim + 2U)) return 0U;
    return attn_core::dense::workspace_floats(rows, d.heads, d.head_dim, capacity);
}

cudaError_t attention_prefill_prepared_bf16_split_block(
    const AttentionDims& d, const PreparedBf16Flash& prepared, const float* q,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, std::uint32_t pos0, std::uint32_t rows,
    float* out, std::span<float> workspace, cudaStream_t stream, const std::uint32_t* device_position) {
    const auto needed = prepared_bf16_block_split_workspace_floats(d, rows, prepared.window);
    if (!is_block_flash(prepared) || !prepared.window || !workspace.data() ||
        reinterpret_cast<std::uintptr_t>(workspace.data()) % 16U || needed == 0U || workspace.size() < needed ||
        !can_launch_prepared_bf16_flash(d, prepared, q, k_cache, v_cache, pos0, rows, out, FlashPipe::pad2))
        return cudaErrorInvalidValue;
    const auto output_bytes = std::size_t{rows} * d.heads * d.head_dim * sizeof(float);
    const auto cache_bytes = std::size_t{d.max_positions} * d.kv_heads * d.head_dim * sizeof(__nv_bfloat16);
    if (!core::reads_disjoint_from_writes(
            {{q, output_bytes}, {out, output_bytes}, {k_cache, cache_bytes}, {v_cache, cache_bytes},
             {device_position, device_position ? sizeof(*device_position) : 0U}},
            {{workspace.data(), needed * sizeof(float)}})) return cudaErrorInvalidValue;
    static_assert(attn_core::dense::kKeySplitTargetKeys % PadLayoutShape<kPreparedDim>::keys == 0U);
    if (!device_position && attn_core::dense::block_key_split_plan(pos0, rows, prepared.window, prepared.row_window).splits == 1U)
        return attention_prefill_prepared_bf16(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream);
    const auto capacity = attn_core::dense::block_key_split_capacity(rows, prepared.window);
    const dim3 grid(d.heads, capacity);
    const auto kernel = prepared.bidirectional
        ? (prepared.row_window ? flash_prepared_block_split_kernel<true, true>
                               : flash_prepared_block_split_kernel<false, true>)
        : flash_prepared_block_split_kernel<true, false>;
    if (const auto status = resident_tail::launch_step(kernel, grid, 256, smem_bytes<PadLayoutShape<kPreparedDim>>(), stream,
            d, prepared, q, k_cache, v_cache, pos0, device_position, rows, workspace.data(), out);
        status != cudaSuccess) return status;
    return resident_tail::launch_step(merge_prepared_block_split, dim3(d.heads, rows), d.head_dim, 0, stream,
        d, prepared, pos0, device_position, rows, workspace.data(), out);
}

namespace {
cudaError_t attention_decode_prepared_f16x2_impl(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                             const float* q, const __half* k, const __half* v,
                                             std::uint32_t pos, float* out, cudaStream_t stream,
                                             const std::uint32_t* device_position,
                                             float* partial, std::size_t partial_floats) {
    constexpr std::uint32_t limit = UINT32_MAX - QB - KT;
    constexpr auto max_floats = std::numeric_limits<std::size_t>::max() / sizeof(float);
    constexpr auto max_halves = std::numeric_limits<std::size_t>::max() / sizeof(__half);
    const auto aligned = [](const void* ptr) { return ptr && reinterpret_cast<std::uintptr_t>(ptr) % 16U == 0; };
    if (!head_shapes::f16x2_admits_head_dim(d.head_dim) || !d.kv_heads || !d.heads || d.heads % d.kv_heads ||
        d.heads / d.kv_heads > head_shapes::kF16x2GroupCapacity || d.heads > limit / d.head_dim || d.heads > max_floats / d.head_dim || !std::isfinite(d.scale) ||
        !d.max_positions || d.kv_heads > max_halves / d.max_positions / d.head_dim || pos > limit ||
        is_block_flash(prepared) || !aligned(q) || !aligned(k) || !aligned(v) || !aligned(out) || q == out ||
        (prepared.relative_extent && (!prepared.relative_bias || d.heads > max_floats / prepared.relative_extent))) {
        return cudaErrorInvalidValue;
    }
    if (prepared.wrapped ? !prepared.window || d.max_positions < (prepared.window < pos + 1U ? prepared.window : pos + 1U)
                         : d.max_positions <= pos) return cudaErrorInvalidValue;
    const unsigned capacity = partial ? attn_split::decode_split_capacity(d.max_positions, prepared.window) : 1U;
    if (partial && (d.max_positions > limit || !aligned(partial) || partial == q || partial == out || capacity == 0U ||
                    std::size_t{d.heads} > partial_floats / capacity / (d.head_dim + 2U)))
        return cudaErrorInvalidValue;
    // One compiled member per head_shapes::kF16x2HeadDims entry (the admission above accepts only those).
    const auto submit = [&]<bool SplitKeys>(float* dst) {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            cudaError_t status = cudaErrorInvalidValue;
            static_cast<void>(((d.head_dim == head_shapes::kF16x2HeadDims[I] &&
                                (status = launch_flash_prepared_f16x2_step<head_shapes::kF16x2HeadDims[I], SplitKeys>(
                                     d, prepared, q, k, v, pos, device_position, dst, stream, capacity), true)) || ...));
            return status;
        }(std::make_index_sequence<std::size(head_shapes::kF16x2HeadDims)>{});
    };
    if (!partial) return submit.template operator()<false>(out);
    if (const auto status = submit.template operator()<true>(partial); status != cudaSuccess) return status;
    return resident_tail::launch_step(merge_f16x2_splits, d.heads, 128, 0, stream,
        d, prepared, pos, device_position, partial, out);
}
}  // namespace

cudaError_t attention_decode_prepared_f16x2(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                             const float* q, const __half* k, const __half* v,
                                             std::uint32_t pos, float* out, cudaStream_t stream,
                                             const std::uint32_t* device_position) {
    return attention_decode_prepared_f16x2_impl(d, prepared, q, k, v, pos, out, stream, device_position, nullptr, 0U);
}

cudaError_t attention_decode_prepared_split_f16x2(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                                   const float* q, const __half* k, const __half* v,
                                                   std::uint32_t pos, float* out, float* partial, std::size_t partial_floats,
                                                   cudaStream_t stream, const std::uint32_t* device_position) {
    if (!partial) return cudaErrorInvalidValue;
    return attention_decode_prepared_f16x2_impl(d, prepared, q, k, v, pos, out, stream, device_position, partial, partial_floats);
}

cudaError_t PreparedPagedBf16Prefill::prepare(const AttentionDims& dims, unsigned lanes, unsigned max_chunk,
                                               FlashPipe pipe, PreparedPagedBf16Prefill& result) {
    result = {};
    constexpr auto limit = UINT32_MAX - QB - KT;
    if (dims.head_dim != kPreparedDim || !dims.kv_heads || !dims.heads || dims.heads % dims.kv_heads != 0U ||
        dims.heads / dims.kv_heads > head_shapes::kPreparedGroupCapacity || !std::isfinite(dims.scale) || dims.max_positions > limit ||
        lanes == 0U || lanes > 65535U || max_chunk == 0U || max_chunk > dims.max_positions ||
        dims.heads > static_cast<unsigned>(std::numeric_limits<int>::max()) / ((max_chunk + QB - 1U) / QB) ||
        (pipe != FlashPipe::pad2 && pipe != FlashPipe::swz3)) return cudaErrorInvalidValue;
    bool four_stage = false;
    // The prepared-flash four-stage lever and eligibility rule (STRIX_CUDA_PREPARED_FLASH_SWZ4), shared with the contiguous form.
    if (prepared_flash_swz4_eligible(envcfg::flag("STRIX_CUDA_PREPARED_FLASH_SWZ4", false, EnvFlagMatch::exact),
                                     max_chunk, false, false)) {
        int device = 0, optin_bytes = 0;
        auto err = cudaGetDevice(&device);
        if (err != cudaSuccess) return err;
        err = cudaDeviceGetAttribute(&optin_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        if (err != cudaSuccess) return err;
        four_stage = optin_bytes >= smem_bytes<SwzLayoutShape<kPreparedDim, 4>>();
    }
    const bool longest_first = max_chunk > QB && dims.heads > 1U && attn_core::longest_first_prefill();
    const auto reserve = [longest_first]<class Layout> {
        if (longest_first)
            return flash_smem::reserve<smem_bytes<Layout>()>(flash_prepared_paged_kernel<Layout, true>, /*validate=*/true);
        return flash_smem::reserve<smem_bytes<Layout>()>(flash_prepared_paged_kernel<Layout, false>, /*validate=*/true);
    };
    const auto err = four_stage ? reserve.template operator()<SwzLayoutShape<kPreparedDim, 4>>()
                     : pipe == FlashPipe::swz3 ? reserve.template operator()<SwzLayoutShape<kPreparedDim>>()
                                               : reserve.template operator()<PadLayoutShape<kPreparedDim>>();
    if (err != cudaSuccess) return err;
    result.dims_ = dims;
    result.lanes_ = lanes;
    result.max_chunk_ = max_chunk;
    result.pipe_ = pipe;
    result.four_stage_ = four_stage;
    result.longest_first_ = longest_first;
    return cudaSuccess;
}

cudaError_t PreparedPagedBf16Prefill::enqueue(const lowprec::kv_q::Lane* device_lanes,
                                               const std::uint64_t* generations, cudaStream_t stream,
                                               const unsigned* failure) const {
    if (!device_lanes || !generations || !lanes_) return cudaErrorInvalidValue;
    const dim3 grid((max_chunk_ + QB - 1U) / QB * dims_.heads, lanes_);
    const auto launch = [&]<class Layout> {
        if (longest_first_)
            flash_prepared_paged_kernel<Layout, true><<<grid, 256U, smem_bytes<Layout>(), stream>>>(
                dims_, max_chunk_, device_lanes, generations, failure);
        else
            flash_prepared_paged_kernel<Layout, false><<<grid, 256U, smem_bytes<Layout>(), stream>>>(
                dims_, max_chunk_, device_lanes, generations, failure);
    };
    if (four_stage_) launch.template operator()<SwzLayoutShape<kPreparedDim, 4>>();
    else if (pipe_ == FlashPipe::swz3) launch.template operator()<SwzLayoutShape<kPreparedDim>>();
    else launch.template operator()<PadLayoutShape<kPreparedDim>>();
    return cudaGetLastError();
}

bool can_launch_prepared_bf16_projected(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                        const PreparedBf16Projection& projection, const float* q,
                                        const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                        std::uint32_t pos0, std::uint32_t rows, float* out, FlashPipe pipe) {
    constexpr auto max_floats = std::numeric_limits<std::size_t>::max() / sizeof(float);
    const auto aligned = [](const void* ptr) { return ptr && reinterpret_cast<std::uintptr_t>(ptr) % 16U == 0; };
    const auto extent = prepared.relative_extent;
    if (!aligned(projection.features) || !aligned(projection.weights) || prepared.relative_bias != nullptr ||
        is_block_flash(prepared) || extent == 0 || extent > kPreparedProjectedBiasMaxExtent || extent % 8U != 0 ||
        rows == 0 || d.heads == 0 || d.heads > max_floats / rows / kPW) return false;
    auto geometry = prepared;  // every other operand is admitted as the image route admits it
    geometry.relative_extent = 0;
    if (!can_launch_prepared_bf16_flash(d, geometry, q, k_cache, v_cache, pos0, rows, out, pipe)) return false;
    // Live-through-launch operands vs everything the append and the launch write: the output image and both whole caches
    // (the geometry admission above bounds each product below).
    const std::size_t cache_bytes = std::size_t{d.max_positions} * d.kv_heads * d.head_dim * sizeof(__nv_bfloat16);
    return core::reads_disjoint_from_writes(
        {{projection.features, std::size_t{rows} * d.heads * kPW * sizeof(float)},
         {projection.weights, std::size_t{extent} * kPW * sizeof(std::uint16_t)}},
        {{out, std::size_t{rows} * d.heads * d.head_dim * sizeof(float)}, {k_cache, cache_bytes}, {v_cache, cache_bytes}});
}

namespace {
std::atomic<int> projected_optin_override{0};  // test seam: a smaller opt-in limit than the device's (0 = none)

// Reserve the widest supported extent once per context so concurrent streams
// can launch this specialization with different extents.
template <class LY, bool LongestFirst>
cudaError_t projected_ceiling(int& ceiling) {
    const auto kernel = flash_prepared_projected_kernel<LY, LongestFirst>;
    const auto setup = [kernel](int& size) {
        int device = 0, optin = 0;
        if (auto e = cudaGetDevice(&device); e != cudaSuccess) return e;
        if (auto e = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device); e != cudaSuccess) return e;
        constexpr int widest = smem_bytes<LY>() + static_cast<int>(projected_smem_bytes(kPreparedProjectedBiasMaxExtent));
        size = widest < optin ? widest : optin;
        return flash_smem::set_ceiling(reinterpret_cast<const void*>(kernel), size);
    };
    if (const auto status = flash_smem::context_ceiling(kernel, setup, ceiling); status != cudaSuccess) return status;
    if (const int cap = projected_optin_override.load(); cap != 0 && cap < ceiling) ceiling = cap;
    return cudaSuccess;
}

// Every fallible host step of the projected launch: the dynamic shared memory of this extent must fit the ceiling.
// A runtime failure is returned; `fits` false (with cudaSuccess) is the predictable refusal of a too-wide extent.
template <class LY>
cudaError_t projected_setup(std::uint32_t extent, int& smem, bool& fits, bool longest_first) {
    smem = smem_bytes<LY>() + static_cast<int>(projected_smem_bytes(extent));
    fits = false;
    int ceiling = 0;
    const auto status = longest_first ? projected_ceiling<LY, true>(ceiling) : projected_ceiling<LY, false>(ceiling);
    if (status != cudaSuccess) return status;
    fits = smem <= ceiling;
    return cudaSuccess;
}
template <class LY, kv::Form F, bool LongestFirst>
cudaError_t projected_paged_ceiling(int& ceiling) {
    const auto kernel = flash_prepared_projected_paged_kernel<LY, F, LongestFirst>;
    const auto setup = [kernel](int& size) {
        int device = 0, optin = 0;
        if (auto e = cudaGetDevice(&device); e != cudaSuccess) return e;
        if (auto e = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device); e != cudaSuccess) return e;
        constexpr int widest = smem_bytes<LY>() + static_cast<int>(projected_smem_bytes(kPreparedProjectedBiasMaxExtent));
        size = widest < optin ? widest : optin;
        return flash_smem::set_ceiling(reinterpret_cast<const void*>(kernel), size);
    };
    if (const auto status = flash_smem::context_ceiling(kernel, setup, ceiling); status != cudaSuccess) return status;
    if (const int cap = projected_optin_override.load(); cap != 0 && cap < ceiling) ceiling = cap;
    return cudaSuccess;
}

template <class LY, kv::Form F>
cudaError_t projected_paged_setup(std::uint32_t extent, int& smem, bool& fits, bool longest_first) {
    smem = smem_bytes<LY>() + static_cast<int>(projected_smem_bytes(extent));
    fits = false;
    int ceiling = 0;
    const auto status = longest_first ? projected_paged_ceiling<LY, F, true>(ceiling)
                                      : projected_paged_ceiling<LY, F, false>(ceiling);
    if (status != cudaSuccess) return status;
    fits = smem <= ceiling;
    return cudaSuccess;
}
}  // namespace

// Test seam (declared by the fixture only): behave as if the device's shared-memory opt-in limit were `bytes` (0 = real).
void set_projected_optin_limit_for_test(int bytes) { projected_optin_override.store(bytes); }

// Enqueue only: the dynamic shared memory was fixed by projected_setup when the launch was prepared.
template <class LY>
cudaError_t launch_flash_projected(int smem, const AttentionDims& d, const PreparedBf16Flash& prepared,
                                   const FlashProjection& projection, const float* q, const __nv_bfloat16* k_cache,
                                   const __nv_bfloat16* v_cache, std::uint32_t pos0, std::uint32_t rows, float* out,
                                   cudaStream_t stream, bool longest_first) {
    const auto tiles = (rows + QB - 1U) / QB;
    const auto kernel = longest_first ? flash_prepared_projected_kernel<LY, true> : flash_prepared_projected_kernel<LY>;
    return resident_tail::launch_step(kernel, tiles * d.heads, 256, smem, stream,
        d, prepared, projection, q, k_cache, v_cache, pos0, rows, out, tiles);
}

template <class LY, kv::Form F>
cudaError_t launch_flash_projected_paged(int smem, const AttentionDims& d, const PreparedBf16Flash& prepared,
                                         const FlashProjection& projection, const float* q,
                                         attn::kv_grouped_rows::Pages pages, std::uint32_t pos0, std::uint32_t rows,
                                         float* out, cudaStream_t stream, bool longest_first) {
    const auto tiles = (rows + QB - 1U) / QB;
    const auto kernel = longest_first ? flash_prepared_projected_paged_kernel<LY, F, true>
                                      : flash_prepared_projected_paged_kernel<LY, F, false>;
    return resident_tail::launch_step(kernel, tiles * d.heads, 256, smem, stream,
        d, prepared, projection, q, pages, pos0, rows, out, tiles);
}

namespace {
// The failure word is raised atomically by the flash (and by the append's finite check after it): it must be aligned and
// share no byte with any operand the launch reads or writes. Runs after the geometry admission has bounded every size.
bool projected_failure_admitted(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                const PreparedBf16Projection& projection, const float* q, const __nv_bfloat16* k_cache,
                                const __nv_bfloat16* v_cache, std::uint32_t rows, const float* out, const unsigned* failure) {
    if (failure == nullptr) return true;
    if (reinterpret_cast<std::uintptr_t>(failure) % alignof(unsigned) != 0) return false;
    const std::size_t image = std::size_t{rows} * d.heads;
    const std::size_t cache_bytes = std::size_t{d.max_positions} * d.kv_heads * d.head_dim * sizeof(__nv_bfloat16);
    return core::reads_disjoint_from_writes(
        {{q, image * d.head_dim * sizeof(float)}, {prepared.sinks, image * sizeof(float)},
         {projection.features, image * kPW * sizeof(float)},
         {projection.weights, std::size_t{prepared.relative_extent} * kPW * sizeof(std::uint16_t)},
         {out, image * d.head_dim * sizeof(float)}, {k_cache, cache_bytes}, {v_cache, cache_bytes}},
        {{failure, sizeof(unsigned)}});
}
}  // namespace

cudaError_t prepare_prepared_bf16_projected(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                            const PreparedBf16Projection& projection, const float* q,
                                            const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                            std::uint32_t pos0, std::uint32_t rows, float* out, FlashPipe pipe,
                                            unsigned* failure, PreparedProjectedLaunch& launch, bool& declined) {
    launch = {};
    declined = true;
    if (!can_launch_prepared_bf16_projected(d, prepared, projection, q, k_cache, v_cache, pos0, rows, out, pipe) ||
        !projected_failure_admitted(d, prepared, projection, q, k_cache, v_cache, rows, out, failure))
        return cudaSuccess;
    int smem = 0;
    bool fits = false;
    const bool longest_first = rows > QB && d.heads > 1 && prepared.window == 0 && attn_core::longest_first_prefill();
    bool four_stages = four_stage_prompt(rows);
    auto status = cudaSuccess;
    if (four_stages) {
        status = projected_setup<SwzLayoutShape<kPreparedDim, 4>>(prepared.relative_extent, smem, fits, longest_first);
        four_stages = fits;
    }
    if (!four_stages && status == cudaSuccess) {
        status = pipe == FlashPipe::swz3
            ? projected_setup<SwzLayoutShape<kPreparedDim>>(prepared.relative_extent, smem, fits, longest_first)
            : projected_setup<PadLayoutShape<kPreparedDim>>(prepared.relative_extent, smem, fits, longest_first);
    }
    if (status != cudaSuccess) {
        declined = false;  // a runtime error, not a refusal
        return status;
    }
    if (!fits) return cudaSuccess;
    declined = false;
    launch.pipe_ = pipe;
    launch.smem_bytes_ = smem;
    launch.four_stages_ = four_stages;
    launch.longest_first_ = longest_first;
    launch.dims_ = d;
    launch.prepared_ = prepared;
    launch.projection_ = projection;
    launch.q_ = q;
    launch.k_cache_ = k_cache;
    launch.v_cache_ = v_cache;
    launch.pos0_ = pos0;
    launch.rows_ = rows;
    launch.out_ = out;
    launch.failure_ = failure;
    return cudaSuccess;
}

cudaError_t prepare_prepared_bf16_projected(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                            const PreparedBf16Projection& projection, const float* q,
                                            attn::kv_grouped_rows::Pages pages, kv::Form form, std::uint32_t pos0,
                                            std::uint32_t rows, float* out, FlashPipe pipe, unsigned* failure,
                                            PreparedProjectedLaunch& launch, bool& declined) {
    launch = {};
    declined = true;
    constexpr auto max_floats = std::numeric_limits<std::size_t>::max() / sizeof(float);
    const auto aligned = [](const void* ptr) { return ptr && reinterpret_cast<std::uintptr_t>(ptr) % 16U == 0U; };
    const auto extent = prepared.relative_extent;
    if (!pages || !aligned(projection.features) || !aligned(projection.weights) || prepared.relative_bias != nullptr ||
        is_block_flash(prepared) || extent == 0U || extent > kPreparedProjectedBiasMaxExtent || extent % 8U != 0U ||
        rows == 0U || d.heads == 0U || d.heads > max_floats / rows / kPW)
        return cudaSuccess;
    auto geometry = prepared;
    geometry.relative_extent = 0U;
    if (!can_launch_prepared_flash_geometry(d, geometry, q, pos0, rows, out, pipe)) return cudaSuccess;
    const std::size_t image = std::size_t{rows} * d.heads;
    const std::size_t features_bytes = image * kPW * sizeof(float);
    const std::size_t weights_bytes = std::size_t{extent} * kPW * sizeof(std::uint16_t);
    const std::size_t out_bytes = image * d.head_dim * sizeof(float);
    if (!core::reads_disjoint_from_writes({{projection.features, features_bytes}, {projection.weights, weights_bytes}},
                                          {{out, out_bytes}}))
        return cudaSuccess;
    if (failure != nullptr) {
        if (reinterpret_cast<std::uintptr_t>(failure) % alignof(unsigned) != 0U ||
            !core::reads_disjoint_from_writes(
                {{q, out_bytes}, {prepared.sinks, image * sizeof(float)},
                 {projection.features, features_bytes}, {projection.weights, weights_bytes}, {out, out_bytes}},
                {{failure, sizeof(unsigned)}}))
            return cudaSuccess;
    }
    int smem = 0;
    bool fits = false;
    const bool longest_first = rows > QB && d.heads > 1U && prepared.window == 0U && attn_core::longest_first_prefill();
    bool four_stages = form == kv::Form::bf16 && four_stage_prompt(rows);
    const FlashPipe effective_pipe = form == kv::Form::bf16 ? pipe : FlashPipe::pad2;
    const auto status = attn::kv_grouped_rows::dispatch(form, [&]<kv::Form F>() {
        auto err = cudaSuccess;
        if constexpr (F == kv::Form::bf16) {
            if (four_stages) {
                err = projected_paged_setup<SwzLayoutShape<kPreparedDim, 4>, F>(extent, smem, fits, longest_first);
                four_stages = fits;
            }
            if (!four_stages && err == cudaSuccess) {
                err = effective_pipe == FlashPipe::swz3
                    ? projected_paged_setup<SwzLayoutShape<kPreparedDim>, F>(extent, smem, fits, longest_first)
                    : projected_paged_setup<PadLayoutShape<kPreparedDim>, F>(extent, smem, fits, longest_first);
            }
        } else {
            err = projected_paged_setup<PadLayoutShape<kPreparedDim>, F>(extent, smem, fits, longest_first);
        }
        return err;
    }, cudaErrorNotSupported);
    if (status == cudaErrorNotSupported) return cudaSuccess;
    if (status != cudaSuccess) {
        declined = false;
        return status;
    }
    if (!fits) return cudaSuccess;
    declined = false;
    launch.pipe_ = effective_pipe;
    launch.smem_bytes_ = smem;
    launch.four_stages_ = four_stages;
    launch.longest_first_ = longest_first;
    launch.dims_ = d;
    launch.prepared_ = prepared;
    launch.projection_ = projection;
    launch.q_ = q;
    launch.pages_ = pages;
    launch.kv_form_ = form;
    launch.pos0_ = pos0;
    launch.rows_ = rows;
    launch.out_ = out;
    launch.failure_ = failure;
    return cudaSuccess;
}

cudaError_t prepare_prepared_bf16_projected(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                            const PreparedBf16Projection& projection, const float* q,
                                            const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                            std::uint32_t pos0, std::uint32_t rows, float* out, FlashPipe pipe,
                                            unsigned* failure, PreparedProjectedLaunch& launch) {
    bool declined = false;
    const auto status = prepare_prepared_bf16_projected(d, prepared, projection, q, k_cache, v_cache, pos0, rows, out, pipe,
                                                        failure, launch, declined);
    return status != cudaSuccess ? status : declined ? cudaErrorInvalidValue : cudaSuccess;
}

cudaError_t launch_prepared_bf16_projected(const PreparedProjectedLaunch& launch, cudaStream_t stream) {
    if (!launch.admitted()) return cudaErrorInvalidValue;  // never prepared, or the preparation was refused
    const FlashProjection bound{launch.projection_.features, launch.projection_.weights, launch.failure_};
    if (launch.pages_) {
        return attn::kv_grouped_rows::dispatch(launch.kv_form_, [&]<kv::Form F>() {
            if constexpr (F == kv::Form::bf16) {
                if (launch.four_stages_)
                    return launch_flash_projected_paged<SwzLayoutShape<kPreparedDim, 4>, F>(
                        launch.smem_bytes_, launch.dims_, launch.prepared_, bound, launch.q_, launch.pages_,
                        launch.pos0_, launch.rows_, launch.out_, stream, launch.longest_first_);
                if (launch.pipe_ == FlashPipe::swz3)
                    return launch_flash_projected_paged<SwzLayoutShape<kPreparedDim>, F>(
                        launch.smem_bytes_, launch.dims_, launch.prepared_, bound, launch.q_, launch.pages_,
                        launch.pos0_, launch.rows_, launch.out_, stream, launch.longest_first_);
            }
            return launch_flash_projected_paged<PadLayoutShape<kPreparedDim>, F>(
                launch.smem_bytes_, launch.dims_, launch.prepared_, bound, launch.q_, launch.pages_, launch.pos0_,
                launch.rows_, launch.out_, stream, launch.longest_first_);
        }, cudaErrorNotSupported);
    }
    if (launch.four_stages_)
        return launch_flash_projected<SwzLayoutShape<kPreparedDim, 4>>(launch.smem_bytes_, launch.dims_, launch.prepared_, bound,
                                                              launch.q_, launch.k_cache_, launch.v_cache_, launch.pos0_,
                                                              launch.rows_, launch.out_, stream, launch.longest_first_);
    if (launch.pipe_ == FlashPipe::swz3)
        return launch_flash_projected<SwzLayoutShape<kPreparedDim>>(launch.smem_bytes_, launch.dims_, launch.prepared_, bound,
                                                           launch.q_, launch.k_cache_, launch.v_cache_, launch.pos0_,
                                                           launch.rows_, launch.out_, stream, launch.longest_first_);
    return launch_flash_projected<PadLayoutShape<kPreparedDim>>(launch.smem_bytes_, launch.dims_, launch.prepared_, bound, launch.q_,
                                                       launch.k_cache_, launch.v_cache_, launch.pos0_, launch.rows_,
                                                       launch.out_, stream, launch.longest_first_);
}

cudaError_t attention_prefill_prepared_bf16(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                            const PreparedBf16Projection& projection, const float* q,
                                            const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                            std::uint32_t pos0, std::uint32_t rows, float* out, cudaStream_t stream,
                                            FlashPipe pipe, unsigned* failure) {
    PreparedProjectedLaunch launch;
    if (auto refused = prepare_prepared_bf16_projected(d, prepared, projection, q, k_cache, v_cache, pos0, rows, out, pipe,
                                                       failure, launch);
        refused != cudaSuccess) return refused;
    return launch_prepared_bf16_projected(launch, stream);
}

template <unsigned Rows>
cudaError_t prepared_step_flash(const attn_core::PreparedStepFlash& a, cudaStream_t stream) {
    using Layout = PadLayoutShape<kPreparedDim>;
    const auto aligned = [](const void* p) { return p && reinterpret_cast<std::uintptr_t>(p) % 16U == 0U; };
    const auto covers = [&](unsigned ring) { return ring == 0U || (a.window != 0U && ring >= a.window); };
    if (!a.step || a.kv_heads == 0U || a.heads == 0U || a.heads % a.kv_heads != 0U || a.heads / a.kv_heads > head_shapes::kPreparedGroupCapacity ||
        a.heads > static_cast<unsigned>(std::numeric_limits<int>::max()) / Layout::D || !std::isfinite(a.score_scale) ||
        !aligned(a.queries) || !aligned(a.output) || a.queries == a.output ||
        !aligned(a.cache.pending_keys) || !aligned(a.cache.pending_values) ||
        !attn_core::valid_prepared_cache(a.cache, a.kv_heads, Layout::D) ||
        !covers(a.cache.keys.ring) || !covers(a.cache.values.ring) ||
        (a.relative_extent && !a.relative_logits)) return cudaErrorInvalidValue;
    using Operands = attn_core::PreparedOperands;
    auto kernel = flash_prepared_step_rows<Rows, Layout, false, false>;
    switch (a.cache.operands) {
    case Operands::bf16: break;
    case Operands::fp16: kernel = flash_prepared_step_rows<Rows, Layout, true, false>; break;
    case Operands::fp16_query_two: kernel = flash_prepared_step_rows<Rows, Layout, true, true>; break;
    }
    if (auto e = flash_smem::reserve<smem_bytes<Layout>()>(kernel); e != cudaSuccess) return e;
    const auto geometry = device::decode_geometry::prepared_flash128(a.heads, Rows);
    static_assert(smem_bytes<Layout>() == device::decode_geometry::prepared_flash128(1, 1).shared_bytes);
    return resident_tail::launch_step(kernel, geometry.grid<dim3>(), geometry.block<dim3>(), geometry.shared_bytes, stream,
        a);
}

template cudaError_t prepared_step_flash<1>(const attn_core::PreparedStepFlash&, cudaStream_t);
template cudaError_t prepared_step_flash<2>(const attn_core::PreparedStepFlash&, cudaStream_t);
template cudaError_t prepared_step_flash<4>(const attn_core::PreparedStepFlash&, cudaStream_t);
template cudaError_t prepared_step_flash<8>(const attn_core::PreparedStepFlash&, cudaStream_t);
template cudaError_t prepared_step_flash<16>(const attn_core::PreparedStepFlash&, cudaStream_t);

namespace {

template <unsigned TileRows, class ContinuesWindow>
__device__ __forceinline__ unsigned contiguous_tile_rows(unsigned first, unsigned limit, ContinuesWindow continues) {
    if constexpr (TileRows == DecodeLaneTile::rows) return DecodeLaneTile::count(first, limit, continues);
    else return DecodeLaneTile::count<TileRows>(first, limit, continues);
}

constexpr unsigned packed_decode_query_group = head_shapes::kPackedQueryGroup;
template <unsigned TileRows, bool Packed>
constexpr unsigned contiguous_decode_threads = (Packed ? DecodeLaneTile::legacy_rows : TileRows) * 32U;

template <unsigned TileRows, bool Packed = false>
__global__ void __launch_bounds__((contiguous_decode_threads<TileRows, Packed>), Packed || TileRows != DecodeLaneTile::rows ? 3 : 1)
flash_prepared_decode_lane_tiles(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                                 attn::lanes::LaneBlock block) {
    const unsigned first = blockIdx.y;
    const unsigned rows = contiguous_tile_rows<TileRows>(first, block.count, [&](unsigned i) {
        const auto& a = block.lane[i];
        const auto& b = block.lane[i - 1U];
        return a.keys == b.keys && a.values == b.values && a.cache_slots == b.cache_slots && a.wrapped == b.wrapped &&
               a.first_position == b.first_position + 1U;
    });
    if (rows == 0U) return;
    const auto b = lanes_detail::bind_lane(d, shape, images, block.lane[first], std::size_t{block.first_row} + first);
    flash_decode_lane_tile<false, contiguous_decode_threads<TileRows, Packed>, Packed ? packed_decode_query_group : 0U>(
        b.dims, b.prepared, b.q, b.k_cache, b.v_cache, b.pos0, rows, b.out);
}

struct EagerDecodeTiles {
    attn::DecodeRequestTile tile[attn::lanes::kMaxPreparedBf16Lanes]{};
};

template <unsigned Panels>
__global__ void __launch_bounds__(128, 3)
flash_planned_eager_tiles(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                          attn::lanes::LaneBlock block, EagerDecodeTiles tiles) {
    const auto tile = tiles.tile[blockIdx.y];
    const auto b = lanes_detail::bind_lane(d, shape, images, block.lane[tile.first_row],
                                          std::size_t{block.first_row} + tile.first_row);
    __shared__ __align__(16) unsigned char storage[decode_lane_smem];
    flash_body<DecodeLaneLayout, true, false, false, ContiguousFlashKeys, false, false, false, false, false, false, false,
               false, true, false, kPreparedDim, packed_decode_query_group, false, Panels>(
        b.dims, b.q, {tile.live_rows, d.heads, d.head_dim}, nullptr, {}, b.k_cache, b.v_cache, b.pos0,
        tile.live_rows, b.out, 1U, d.kv_heads, 8U, b.prepared, {}, {}, storage);
}

template <unsigned TileRows, bool Split, bool Packed = false>
__global__ void __launch_bounds__((contiguous_decode_threads<TileRows, Packed>), Packed || TileRows != DecodeLaneTile::rows ? 3 : 1)
flash_prepared_step_lane_tiles(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                               PreparedBf16StepLanes step, float* workspace) {
    const unsigned first = blockIdx.y;
    if (!state::lane_writes(step.lanes, first)) {
        // Padded graph rows can feed subsequent elementwise kernels and the finite check.
        if constexpr (!Split) clear_decode_lane(d, images.out, first, d.heads / d.kv_heads);
        return;
    }
    const unsigned rows = contiguous_tile_rows<TileRows>(first, step.lanes.lanes, [&](unsigned i) {
        return state::lane_continues_window(step.lanes, i);
    });
    if (rows == 0U) return;
    const auto b = lanes_detail::bind_lane(d, shape, images, lanes_detail::resolve_step_lane(step, first), first);
    DecodeLanePartials partials{};
    if constexpr (Split) {
        using attn_core::mask::window_lo;
        const auto begin = window_lo(b.pos0, shape.window), last = b.pos0 + rows - 1U;
        const auto plan = attn_core::DecodeStepKeySplit::plan(begin, last, gridDim.z);
        // The packed epilogue owns its partials; only the per-row layout
        // takes the direct output when one shard holds the whole window.
        const bool merge = Packed || plan.shard(begin) != plan.shard(last);
        if (!merge && blockIdx.z != 0U) return;
        partials = {plan, merge ? workspace + 2U * step.lanes.lanes : nullptr, step.lanes.lanes, first};
        // The merge needs each row's own shard count, including differences
        // across a shard boundary inside the window. Write once per row.
        if (blockIdx.z == 0U && blockIdx.x == 0U && threadIdx.x < rows) {
            const auto position = b.pos0 + threadIdx.x;
            const auto shards = merge ? plan.shard(position) - plan.shard(window_lo(position, shape.window)) + 1U : 0U;
            workspace[first + threadIdx.x] = static_cast<float>(shards);
        }
    }
    flash_decode_lane_tile<Split, contiguous_decode_threads<TileRows, Packed>, Packed ? packed_decode_query_group : 0U>(
        b.dims, b.prepared, b.q, b.k_cache, b.v_cache, b.pos0, rows, b.out, ContiguousFlashKeys{}, partials);
}

__global__ void merge_prepared_step_lane_tiles(AttentionDims d, PreparedBf16LaneImages images,
                                               state::LaneView lanes, const float* workspace) {
    (void)pdl_wait();  // programmatic launch: the split tiles' workspace is read after the wait
    const unsigned row = blockIdx.y, head = blockIdx.x, component = threadIdx.x;
    if (!state::lane_writes(lanes, row)) {
        clear_decode_lane(d, images.out, row, 1U);
        return;
    }
    const auto shards = static_cast<unsigned>(workspace[row]);
    if (shards == 0U) return;  // the single-shard tile already normalized and stored this row
    const unsigned stride = d.head_dim + 2U;
    const auto query = std::size_t{row} * d.heads + head;
    const auto* record = workspace + 2U * lanes.lanes + query * stride;
    const attn_core::dense::BlockSplitRecords records{record, std::size_t{lanes.lanes} * d.heads * stride, shards};
    images.out[query * d.head_dim + component] = shards == 1U ? record[2U + component] * (1.0F / record[1]) :
        attn_core::dense::merge_block_split_component<BlockSplitMath>(records, component);
}

template <int KeyBlock>
using PlannedDecodeLayout = SwzLayoutShape<kPreparedDim, KeyBlock == 32 ? 2 : 1, KeyBlock>;

template <int KeyBlock, unsigned Panels>
constexpr int planned_decode_smem() {
    using LY = PlannedDecodeLayout<KeyBlock>;
    constexpr int query_bytes = KeyBlock == 128 ? static_cast<int>(Panels) * (LY::D / 16) * 4 * 32 * 4 : 0;
    return smem_bytes<LY>() + query_bytes;
}

template <int KeyBlock, unsigned Panels, bool Split>
__global__ void __launch_bounds__(128, KeyBlock == 32 ? 2 : 1)
flash_planned_step_tiles(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                         PreparedBf16StepLanes lanes, const attn::DecodeRequestTile* tiles, float* scratch,
                         unsigned partial_rows, std::uint16_t* direct_bf16_output, bool overlap) {
    resident_tail::enter_if(overlap);
    using LY = PlannedDecodeLayout<KeyBlock>;
    const auto tile = tiles ? tiles[blockIdx.y] : attn::DecodeRequestTile{0U, lanes.lanes.lanes};
    if (tile.live_rows == 0U) return;
    const auto b = lanes_detail::bind_lane(d, shape, images, lanes_detail::resolve_step_lane(lanes, tile.first_row),
                                          tile.first_row);
    DecodeLanePartials partials{};
    if constexpr (Split) {
        const auto keys = b.pos0 - attn_core::mask::window_lo(b.pos0, shape.window) + tile.live_rows;
        const auto splits = attn::DecodePlan::useful_splits(keys, KeyBlock, gridDim.z);
        if (blockIdx.z >= splits) return;
        const unsigned width = lanes.lanes.lanes;
        const auto partial_row = tiles ? static_cast<unsigned>(scratch[width + tile.first_row]) : tile.first_row;
        partials = {{}, scratch + 2U * width, partial_rows, partial_row, splits};
        if (blockIdx.x == 0U && blockIdx.z == 0U && threadIdx.x < tile.live_rows)
            scratch[tile.first_row + threadIdx.x] = static_cast<float>(splits);
    }
    extern __shared__ __align__(16) unsigned char storage[];
    flash_body<LY, true, false, false, ContiguousFlashKeys, false, false, false, false, false, false, false, false,
               true, Split, kPreparedDim, packed_decode_query_group, Split, Panels, !Split>(
        b.dims, b.q, {tile.live_rows, d.heads, d.head_dim}, nullptr, {}, b.k_cache, b.v_cache, b.pos0,
        tile.live_rows, b.out, 1U, d.kv_heads, 8U, b.prepared, {}, {}, storage, partials,
        direct_bf16_output ? direct_bf16_output + std::size_t{tile.first_row} * d.heads * d.head_dim : nullptr);
}

// STRIX_CUDA_ATTN_FUSED_GATE: a split merge (planned or row split) may also store the output gate of every row it
// covers, element for element the separate gate kernel (core::row_transforms::Bf16SigmoidProduct over the attended
// FP32 rows, read back from the value this thread just stored), so the gated rows keep their bits. Gate = false is
// the incumbent merge instance.
struct FusedOutputGate {
    const float* logits = nullptr;
    float* gated = nullptr;
    __device__ void store(const float* attended, std::size_t element) const {
        gated[element] = ::strix::core::row_transforms::Bf16SigmoidProduct::value(attended, logits, element);
    }
};

template <bool Gate>
__global__ void merge_planned_step_tiles(AttentionDims d, PreparedBf16LaneImages images,
                                        state::LaneView lanes, const float* workspace, unsigned partial_rows,
                                        bool one_full_window, FusedOutputGate gate) {
    (void)pdl_wait();  // programmatic launch: the split tiles' workspace is read after the wait
    const unsigned row = blockIdx.y, head = blockIdx.x, component = threadIdx.x;
    if (!state::lane_writes(lanes, row)) {  // already cleared by the cache store
        // The fused output gate covers every row as the separate gate does: here it reads the cleared value.
        if constexpr (Gate) gate.store(images.out, (std::size_t{row} * d.heads + head) * d.head_dim + component);
        return;
    }
    const auto query = std::size_t{row} * d.heads + head;
    const unsigned stride = d.head_dim + 2U;
    const unsigned partial_row = one_full_window ? row : static_cast<unsigned>(workspace[lanes.lanes + row]);
    const auto* record = workspace + 2U * lanes.lanes + (std::size_t{partial_row} * d.heads + head) * stride;
    const attn_core::dense::BlockSplitRecords records{record, std::size_t{partial_rows} * d.heads * stride,
                                                    static_cast<unsigned>(workspace[row])};
    constexpr float log2e = 1.4426950408889634f;
    const float sink = images.sinks ? images.sinks[query] * log2e : attn_core::mask::excluded_score;
    images.out[query * d.head_dim + component] =
        attn_core::dense::merge_block_split_component<BlockSplitMath, true>(records, component, sink);
    if constexpr (Gate) gate.store(images.out, query * d.head_dim + component);
}

// The shared tile planner is host/device, so its continuation must be too.
template <class Lanes>
struct RowSplitContinuation {
    const Lanes& lanes;
    attn::DecodeRowSplit plan;
    unsigned first;
    unsigned window;

    __host__ __device__ bool operator()(unsigned local) const {
        const unsigned next = first + local;
        return lanes.continues(next) && plan.shares_key_scan(attn::DecodeRowSplit::at(lanes.position(next), window)) &&
               plan.shares_key_scan(attn::DecodeRowSplit::at(lanes.position(next - 1U), window));
    }
};

// These CTAs can pack adjacent rows only when each row would visit the
// identical key blocks in isolation. Runtime width never chooses S or N.
template <kv::Form Form, class Block>
struct PagedCanonicalLanes {
    static constexpr auto format = Form;
    Block block;
    const unsigned* failure;

    __host__ __device__ bool writes(unsigned row) const { return decode_lane_writes(block, row); }
    __host__ __device__ unsigned position(unsigned row) const { return block[row].position; }
    __device__ unsigned image_row(unsigned row) const { return block.first_row + row; }
    __device__ auto pages(unsigned row) const { return block[row].pages; }

    __host__ __device__ bool continues(unsigned row) const {
        if (row == 0U || !writes(row - 1U) || !writes(row)) return false;
        const auto current = block[row];
        const auto previous = block[row - 1U];
        return current.pages.blocks == previous.pages.blocks && current.pages.key_offset == previous.pages.key_offset &&
            current.pages.value_offset == previous.pages.value_offset && current.position == previous.position + 1U;
    }
};

template <class Lanes>
__global__ void __launch_bounds__(128, 1)
flash_row_split_decode_tiles(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                             Lanes lanes, unsigned first, unsigned width, bool pack, float* records, bool overlap) {
    resident_tail::enter_if(overlap);
    if constexpr (requires { lanes.failure; })
        if (*lanes.failure != 0U) return;
    using Row = attn::DecodeRowSplit;
    using LY = PlannedDecodeLayout<Row::key_block>;
    const unsigned row = first + blockIdx.y;
    if (!lanes.writes(row)) {
        if (blockIdx.z == 0U) clear_decode_lane(d, images.out, lanes.image_row(row), packed_decode_query_group);
        return;
    }
    const auto plan = Row::at(lanes.position(row), shape.window);
    if (blockIdx.z >= plan.splits) return;
    const RowSplitContinuation<Lanes> continues{lanes, plan, first, shape.window};
    const unsigned rows = attn::row_split_tile_rows(blockIdx.y, width, pack, continues);
    if (rows == 0U) return;
    const DecodeLanePartials partials{{}, records, width, blockIdx.y, plan.splits};
    extern __shared__ __align__(16) unsigned char storage[];
    const auto submit = [&](const auto& keys, const auto& dims, const auto& prepared, const float* q,
                            const __nv_bfloat16* k, const __nv_bfloat16* v, unsigned position, float* out) {
        using Keys = std::remove_cvref_t<decltype(keys)>;
        flash_body<LY, true, false, false, Keys, false, false, false, false, false, false, false, false,
                   true, true, kPreparedDim, packed_decode_query_group, true, 2U, false, true>(
            dims, q, {rows, d.heads, d.head_dim}, nullptr, {}, k, v, position,
            rows, out, 1U, d.kv_heads, 8U, prepared, keys, {}, storage, partials);
    };
    if constexpr (requires { lanes.pages(row); }) {
        const auto image_row = std::size_t{lanes.image_row(row)};
        if (images.relative_bias) shape.relative_bias = images.relative_bias + image_row * d.heads * shape.relative_extent;
        if (images.sinks) shape.sinks = images.sinks + image_row * d.heads;
        const auto offset = image_row * d.heads * d.head_dim;
        const FlashPagedRows<Lanes::format, true> keys{lanes.pages(row), d.max_positions, shape.wrapped};
        submit(keys, d, shape, images.q + offset, nullptr, nullptr, lanes.position(row), images.out + offset);
    } else {
        const auto b = lanes_detail::bind_lane(d, shape, images, lanes.read(row), lanes.image_row(row));
        submit(ContiguousFlashKeys{}, b.dims, b.prepared, b.q, b.k_cache, b.v_cache, b.pos0, b.out);
    }
}

// The same row split on a compact grid (kv head, Y): attn::RowSplitWork lists
// the CTAs of flash_row_split_decode_tiles that do work (tile heads x shards,
// and the clears of non-writing rows), and CTA y runs items y, y + Y, ... with
// the body, rows, shard and record slot of that row-grid CTA. Same bits for any
// Y; the empty CTAs of the row grid (followers, shards past a row's splits) are
// not launched.
constexpr unsigned row_split_work_threads = 128U;

template <class LY, class Lanes>
__global__ void __launch_bounds__(row_split_work_threads, 1)
flash_row_split_decode_work(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                            Lanes lanes, unsigned first, unsigned width, unsigned bound, bool pack, float* records,
                            bool overlap) {
    resident_tail::enter_if(overlap);
    if constexpr (requires { lanes.failure; })
        if (*lanes.failure != 0U) return;
    using Row = attn::DecodeRowSplit;
    using Work = attn::RowSplitWork;
    constexpr unsigned warps = row_split_work_threads / 32U;
    constexpr unsigned all = 0xffffffffU;
    __shared__ unsigned words[Work::max_rows];
    __shared__ unsigned prefix[Work::max_rows];
    __shared__ unsigned run_carry[warps];
    __shared__ unsigned item_carry[warps];
    const unsigned lane = threadIdx.x & 31U, warp = threadIdx.x >> 5U;
    const unsigned per = Work::chunk_rows(width, row_split_work_threads);
    const unsigned lo = min(threadIdx.x * per, width), hi = min(lo + per, width);
    // 1. One word per row of the slice (the inputs of the row-grid CTA).
    for (unsigned y = lo; y < hi; ++y) {
        const unsigned row = first + y;
        const bool writes = lanes.writes(row);
        unsigned splits = 0U;
        bool joins = false;
        if (writes) {
            const auto plan = Row::at(lanes.position(row), shape.window);
            splits = plan.splits;
            joins = y != 0U && lanes.continues(row) &&
                plan.shares_key_scan(Row::at(lanes.position(row - 1U), shape.window));
        }
        words[y] = Work::word(writes, joins, splits, bound);
    }
    __syncthreads();
    // 2. Run start before this chunk: max over earlier chunks of (last break + 1).
    unsigned mark = 0U;
    for (unsigned y = lo; y < hi; ++y)
        if (!Work::continues(words[y])) mark = y + 1U;
    unsigned inclusive = mark;
    for (unsigned offset = 1U; offset < 32U; offset <<= 1U) {
        const unsigned other = __shfl_up_sync(all, inclusive, offset);
        if (lane >= offset) inclusive = max(inclusive, other);
    }
    if (lane == 31U) run_carry[warp] = inclusive;
    unsigned exclusive = __shfl_up_sync(all, inclusive, 1U);
    if (lane == 0U) exclusive = 0U;
    __syncthreads();
    for (unsigned w = 0U; w < warp; ++w) exclusive = max(exclusive, run_carry[w]);
    // 3. Items per row and their inclusive prefix.
    unsigned start = exclusive == 0U ? 0U : exclusive - 1U, sum = 0U;
    for (unsigned y = lo; y < hi; ++y) {
        if (!Work::continues(words[y])) start = y;
        sum += Work::items(words[y], y - start, pack);
        prefix[y] = sum;
    }
    unsigned total = sum;
    for (unsigned offset = 1U; offset < 32U; offset <<= 1U) {
        const unsigned other = __shfl_up_sync(all, total, offset);
        if (lane >= offset) total += other;
    }
    if (lane == 31U) item_carry[warp] = total;
    __syncthreads();
    unsigned before = total - sum;
    for (unsigned w = 0U; w < warp; ++w) before += item_carry[w];
    for (unsigned y = lo; y < hi; ++y) prefix[y] += before;
    __syncthreads();
    const unsigned items = width == 0U ? 0U : prefix[width - 1U];
    // 4. The row-grid bodies.
    extern __shared__ __align__(16) unsigned char storage[];
    for (unsigned k = blockIdx.y; k < items; k += gridDim.y) {
        const unsigned y = Work::find(prefix, width, k);
        const unsigned shard = k - (y == 0U ? 0U : prefix[y - 1U]);
        const unsigned row = first + y;
        __syncthreads();  // the previous item is done with `storage`
        if (!Work::writes(words[y])) {
            clear_decode_lane(d, images.out, lanes.image_row(row), packed_decode_query_group);
            continue;
        }
        const unsigned rows = Work::tile_rows(words, y, width, pack);
        const auto plan = Row::at(lanes.position(row), shape.window);
        DecodeLanePartials partials{{}, records, width, y, plan.splits};
        partials.shard = shard;
        auto item = shape;
        const auto submit = [&](const auto& keys, const auto& dims, const auto& prepared, const float* q,
                                const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, unsigned position,
                                float* out) {
            using Keys = std::remove_cvref_t<decltype(keys)>;
            flash_body<LY, true, false, false, Keys, false, false, false, false, false, false, false, false,
                       true, true, kPreparedDim, packed_decode_query_group, true, 2U, false, true, true>(
                dims, q, {rows, d.heads, d.head_dim}, nullptr, {}, k_cache, v_cache, position,
                rows, out, 1U, d.kv_heads, 8U, prepared, keys, {}, storage, partials);
        };
        if constexpr (requires { lanes.pages(row); }) {
            const auto image_row = std::size_t{lanes.image_row(row)};
            if (images.relative_bias) item.relative_bias = images.relative_bias + image_row * d.heads * item.relative_extent;
            if (images.sinks) item.sinks = images.sinks + image_row * d.heads;
            const auto offset = image_row * d.heads * d.head_dim;
            const FlashPagedRows<Lanes::format, true> keys{lanes.pages(row), d.max_positions, item.wrapped};
            submit(keys, d, item, images.q + offset, nullptr, nullptr, lanes.position(row), images.out + offset);
        } else {
            const auto b = lanes_detail::bind_lane(d, item, images, lanes.read(row), lanes.image_row(row));
            submit(ContiguousFlashKeys{}, b.dims, b.prepared, b.q, b.k_cache, b.v_cache, b.pos0, b.out);
        }
    }
}

template <class Lanes, bool Gate = false>
__global__ void merge_row_split_decode_tiles(AttentionDims d, unsigned window, PreparedBf16LaneImages images,
                                             Lanes lanes, unsigned first, unsigned width, const float* workspace,
                                             FusedOutputGate gate, bool overlap) {
    resident_tail::enter_if(overlap);
    // A failure exit would leave gated rows unwritten: the gate rides only on lanes without a failure word.
    static_assert(!Gate || !requires { lanes.failure; });
    if constexpr (requires { lanes.failure; })
        if (*lanes.failure != 0U) return;
    const unsigned row = first + blockIdx.y, head = blockIdx.x, component = threadIdx.x;
    if (!lanes.writes(row)) {
        if constexpr (Gate)  // the cleared row, as the separate gate reads it
            gate.store(images.out, (std::size_t{lanes.image_row(row)} * d.heads + head) * d.head_dim + component);
        return;
    }
    const unsigned stride = d.head_dim + 2U;
    const auto query = std::size_t{lanes.image_row(row)} * d.heads + head;
    const auto* record = workspace + (std::size_t{blockIdx.y} * d.heads + head) * stride;
    const auto plan = attn::DecodeRowSplit::at(lanes.position(row), window);
    const attn_core::dense::BlockSplitRecords records{record, std::size_t{width} * d.heads * stride, plan.splits};
    constexpr float log2e = 1.4426950408889634f;
    const float sink = images.sinks ? images.sinks[query] * log2e : attn_core::mask::excluded_score;
    images.out[query * d.head_dim + component] =
        attn_core::dense::merge_block_split_component<BlockSplitMath, true>(records, component, sink);
    if constexpr (Gate) gate.store(images.out, query * d.head_dim + component);
}

bool decode_plan_receipt_enabled() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_DECODE_PLAN_RECEIPT", false, EnvFlagMatch::exact);
    return enabled;
}

__host__ __device__ void print_decode_plan(const char* route, attn::DecodePlan plan, unsigned physical,
                                           unsigned live, unsigned requests, unsigned max_keys,
                                           unsigned window, unsigned long long ctas4, unsigned sms, unsigned used_s) {
    using enum attn::DecodePlanReason;
    const char* reason = "unavailable";
    switch (plan.reason) {
        case unavailable: break;
        case shape: reason = "shape"; break;
        case full_wave: reason = "full-wave"; break;
        case width_band: reason = "width-band"; break;
        case cta_supply: reason = "cta-supply"; break;
        case packed: reason = "packed"; break;
        case long_context: reason = "long-context"; break;
        case fixed_grid: reason = "fixed-grid"; break;
    }
    const char* path = plan.matrix_rows == 0U ? "incumbent" : plan.splits > 1U ? "packed-split" : "packed-direct";
    printf("cuda_decode_plan route=%s rows=%u physical=%u reqs=%u keys=%u key_bound=%u window=%u ctas4=%llu sm=%u "
           "M=%u N=%u S=%u used_S=%u tiles=%u path=%s reason=%s\n",
           route, live, physical, requests, max_keys, plan.key_bound, window, ctas4, sms, plan.matrix_rows,
           plan.key_block, plan.splits, used_s, plan.tiles, path, reason);
}

// An opt-in node also runs on graph replays. Reading the lane columns
// here distinguishes the captured grid from the active windows and splits.
__global__ void receipt_decode_step(state::LaneView lanes, attn::DecodePlan plan, unsigned kv_heads,
                                    unsigned sms, unsigned window, const float* split_counts, bool standalone) {
    unsigned live = 0U, requests = 0U, tiles4 = 0U, request_rows = 0U;
    unsigned first = 0U, max_keys = 0U, used_s = 0U;
    for (unsigned row = 0U; row < lanes.lanes; ++row) {
        if (!state::lane_writes(lanes, row)) continue;
        ++live;
        const auto position = state::lane_position(lanes, row);
        if (!state::lane_continues_window(lanes, row)) {
            ++requests;
            request_rows = 0U;
            first = attn_core::mask::window_lo(position, window);
        }
        if (request_rows++ % attn::DecodeRequestShape::fallback_rows == 0U) ++tiles4;
        const auto keys = position - first + 1U;
        if (keys > max_keys) max_keys = keys;
        const auto used = split_counts ? static_cast<unsigned>(split_counts[row]) : 1U;
        if (used > used_s) used_s = used;
    }
    if (plan.matrix_rows == 0U) plan.tiles = tiles4;
    print_decode_plan(standalone ? "standalone" : "replay", plan, lanes.lanes, live, requests, max_keys, window,
                      static_cast<unsigned long long>(tiles4) * kv_heads, sms, used_s);
}

__global__ void receipt_row_split_decode(lanes_detail::RowSplitLanes lanes, unsigned count, unsigned window,
                                         unsigned split_bound, bool pack) {
    unsigned live = 0U, used = 0U;
    for (unsigned row = 0U; row < count; ++row) {
        if (!lanes.writes(row)) continue;
        ++live;
        used = max(used, attn::DecodeRowSplit::at(lanes.position(row), window).splits);
    }
    printf("cuda_decode_plan path=row-split route=%s rows=%u physical=%u window=%u N=%u S=%u used_S=%u rows8=%u\n",
           lanes.indirect() ? "step-lanes" : lanes.device_position ? "scalar-position" : "eager-lanes",
           live, count, window, attn::DecodeRowSplit::key_block, split_bound, used, unsigned{pack});
}

template <int KeyBlock, unsigned Panels>
cudaError_t launch_planned_step_tiles(const AttentionDims& d, const PreparedBf16Flash& shape,
                                       const PreparedBf16LaneImages& images, const PreparedBf16StepLanes& lanes,
                                       const attn::DecodePlan& plan, const PreparedBf16DecodePlanning& planning,
                                       cudaStream_t stream) {
    const auto kernel = plan.splits > 1U ? flash_planned_step_tiles<KeyBlock, Panels, true> :
                                           flash_planned_step_tiles<KeyBlock, Panels, false>;
    constexpr auto bytes = planned_decode_smem<KeyBlock, Panels>();
    if (const auto status = flash_smem::reserve<bytes>(kernel); status != cudaSuccess) return status;
    // A full-window replay has no descriptor buffer. Resolve the host spans here.
    const auto* tiles = planning.one_full_window ? nullptr : planning.tiles.data();
    auto* workspace = lanes.split.workspace.data();
    const auto partial_rows = planning.requests.partial_rows(lanes.lanes.lanes);
    const auto status = resident_tail::launch_step(kernel, dim3(d.kv_heads, plan.tiles, plan.splits), 128U, bytes,
        stream, d, shape, images, lanes, tiles, workspace, partial_rows, planning.direct_bf16_output);
    if (status != cudaSuccess || plan.splits == 1U) return status;
    const FusedOutputGate gate{planning.gate_logits, planning.gated_output};
    if (gate.logits)
        return launch_pdl(merge_planned_step_tiles<true>, dim3(d.heads, lanes.lanes.lanes), dim3(d.head_dim), stream,
                          d, images, lanes.lanes, static_cast<const float*>(workspace), partial_rows,
                          planning.one_full_window, gate);
    return launch_pdl(merge_planned_step_tiles<false>, dim3(d.heads, lanes.lanes.lanes), dim3(d.head_dim), stream,
                      d, images, lanes.lanes, static_cast<const float*>(workspace), partial_rows,
                      planning.one_full_window, gate);
}

template <int KeyBlock>
cudaError_t launch_planned_step_tiles(const AttentionDims& d, const PreparedBf16Flash& shape,
                                       const PreparedBf16LaneImages& images, const PreparedBf16StepLanes& lanes,
                                       const attn::DecodePlan& plan, const PreparedBf16DecodePlanning& planning,
                                       cudaStream_t stream) {
    if (plan.matrix_rows == 16U) return launch_planned_step_tiles<KeyBlock, 1U>(d, shape, images, lanes, plan, planning, stream);
    return launch_planned_step_tiles<KeyBlock, 2U>(d, shape, images, lanes, plan, planning, stream);
}

// blockIdx.y = lane of the block, blockIdx.x = query head: each block runs the prepared flash body with
// exactly the arguments flash_prepared_kernel receives for that lane's row alone (one query tile).
template <class LY>
__global__ void __launch_bounds__(256, 1)
    flash_prepared_lanes_kernel(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                                attn::lanes::LaneBlock block, bool overlap) {
    resident_tail::enter_if(overlap);
    const auto b = lanes_detail::bind_lane(d, shape, images, block.lane[blockIdx.y],
                                           std::size_t{block.first_row} + blockIdx.y);
    flash_body<LY, true, false, false>(b.dims, b.q, {1U, d.heads, d.head_dim}, nullptr, {}, b.k_cache, b.v_cache,
                                       b.pos0, 1U, b.out, 1U, d.heads, 8, b.prepared);
}

// Each y slice runs the unsplit block body (bidirectional or causal-block row_window).
template <bool RowWindow, bool Indirect, bool Bidirectional = true>
__global__ void __launch_bounds__(256, 1)
flash_prepared_blocks_kernel(AttentionDims dims, PreparedBf16Flash shape, PreparedBf16LaneImages image,
                             attn::lanes::BlockLaneBlock block, unsigned rows, unsigned tiles,
                             attn::lanes::DeviceLanePositions positions, attn::lanes::DeviceLaneCaches caches,
                             bool overlap) {
    resident_tail::enter_if(overlap);
    const auto index = std::size_t{block.first_row} + blockIdx.y;
    const auto lane = Indirect ? caches.resolve(index) : block.lane[blockIdx.y];
    auto b = lanes_detail::bind_lane(dims, shape, image, lane, index * rows);
    b.pos0 = positions.resolve(index, b.pos0);
    flash_body<PadLayoutShape<kPreparedDim>, true, false, Bidirectional, ContiguousFlashKeys, false, false, false, false, false,
               false, RowWindow>(
        b.dims, b.q, {rows, dims.heads, dims.head_dim}, nullptr, {}, b.k_cache, b.v_cache, b.pos0,
        rows, b.out, tiles, tiles * dims.heads, 8U, b.prepared);
}

// The lanes with the relative bias loaded one key tile ahead (lanes_bias_ahead picks it per launch; same bits).
template <class LY>
__global__ void __launch_bounds__(256, 1)
    flash_prepared_lanes_bias_ahead_kernel(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                                           attn::lanes::LaneBlock block, bool overlap) {
    resident_tail::enter_if(overlap);
    const auto b = lanes_detail::bind_lane(d, shape, images, block.lane[blockIdx.y],
                                           std::size_t{block.first_row} + blockIdx.y);
    flash_body<LY, true, false, false, ContiguousFlashKeys, false, true>(b.dims, b.q, {1U, d.heads, d.head_dim}, nullptr, {},
                                                                 b.k_cache, b.v_cache, b.pos0, 1U, b.out, 1U, d.heads,
                                                                 8, b.prepared);
}

// Every lane binds its bias rows from images.relative_bias with the launch's window and extent, so the one-row
// step's rule (use_prepared_flash_bias_ahead) holds for all lanes of a launch alike.
[[nodiscard]] bool lanes_bias_ahead(PreparedBf16Flash shape, const PreparedBf16LaneImages& images) {
    shape.relative_bias = images.relative_bias;
    return use_prepared_flash_bias_ahead(shape);
}

bool packs_contiguous_queries(const AttentionDims& d, PreparedDecodeLanes layout) {
    return layout == PreparedDecodeLanes::packed_queries && d.heads / d.kv_heads == packed_decode_query_group;
}

template <class LY>
cudaError_t launch_flash_prepared_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                        const PreparedBf16LaneImages& images, const attn::lanes::LaneBlock& block,
                                        cudaStream_t stream, PreparedDecodeLanes layout, attn::DecodePlan plan) {
    if (block.count == 0U) return cudaErrorInvalidValue;
    if (packed_decode_lanes()) {
        const dim3 grid(d.kv_heads, block.count);
        if (plan.matrix_rows != 0U) {
            EagerDecodeTiles tiles{};
            const auto count = attn::describe_prepared_decode_tiles({block.lane, block.count},
                [&](unsigned index, attn::DecodeRequestTile tile) { tiles.tile[index] = tile; });
            const auto kernel = plan.matrix_rows == 16U ? flash_planned_eager_tiles<1U> : flash_planned_eager_tiles<2U>;
            kernel<<<dim3(d.kv_heads, count), 128U, 0U, stream>>>(d, shape, images, block, tiles);
            return cudaGetLastError();
        }
        if (layout == PreparedDecodeLanes::legacy && block.count > DecodeLaneTile::legacy_rows && wide_decode_lane_tiles())
            flash_prepared_decode_lane_tiles<DecodeLaneTile::rows><<<grid, DecodeLaneTile::rows * 32U, 0, stream>>>(
                d, shape, images, block);
        else
            flash_prepared_decode_lane_tiles<DecodeLaneTile::legacy_rows><<<grid, paged_decode_lane_threads, 0, stream>>>(
                d, shape, images, block);
        return cudaGetLastError();
    }
    const auto kernel = lanes_bias_ahead(shape, images) ? flash_prepared_lanes_bias_ahead_kernel<LY>
                                                        : flash_prepared_lanes_kernel<LY>;
    if (auto e = flash_smem::reserve<smem_bytes<LY>()>(kernel);
        e != cudaSuccess) return e;
    return resident_tail::launch_step(kernel, dim3(d.heads, block.count), 256, smem_bytes<LY>(), stream,
        d, shape, images, block);
}

// blockIdx.y = lane of a replayed step, resolved on the device; the body and its arguments are those of
// flash_prepared_lanes_kernel for the same lane (bind_lane), so a lane's bits equal its one-row call.
template <class LY>
__global__ void __launch_bounds__(256, 1)
    flash_prepared_step_lanes_kernel(AttentionDims d, PreparedBf16Flash shape, PreparedBf16LaneImages images,
                                     PreparedBf16StepLanes lanes, bool overlap) {
    resident_tail::enter_if(overlap);
    const auto b = lanes_detail::bind_lane(d, shape, images, lanes_detail::resolve_step_lane(lanes, blockIdx.y),
                                           blockIdx.y);
    flash_body<LY, true, false, false>(b.dims, b.q, {1U, d.heads, d.head_dim}, nullptr, {}, b.k_cache, b.v_cache,
                                       b.pos0, 1U, b.out, 1U, d.heads, 8, b.prepared);
}

template <class LY>
__global__ void __launch_bounds__(256, 1)
    flash_prepared_step_lanes_bias_ahead_kernel(AttentionDims d, PreparedBf16Flash shape,
                                                PreparedBf16LaneImages images, PreparedBf16StepLanes lanes, bool overlap) {
    resident_tail::enter_if(overlap);
    const auto b = lanes_detail::bind_lane(d, shape, images, lanes_detail::resolve_step_lane(lanes, blockIdx.y),
                                           blockIdx.y);
    flash_body<LY, true, false, false, ContiguousFlashKeys, false, true>(b.dims, b.q, {1U, d.heads, d.head_dim}, nullptr, {},
                                                                 b.k_cache, b.v_cache, b.pos0, 1U, b.out, 1U, d.heads,
                                                                 8, b.prepared);
}

template <unsigned TileRows, bool Packed = false>
cudaError_t launch_packed_prepared_step_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                             const PreparedBf16LaneImages& images, const PreparedBf16StepLanes& lanes,
                                             unsigned splits, cudaStream_t stream) {
    const unsigned rows = lanes.lanes.lanes;
    constexpr auto threads = contiguous_decode_threads<TileRows, Packed>;
    if (splits == 1U) {
        flash_prepared_step_lane_tiles<TileRows, false, Packed><<<dim3(d.kv_heads, rows), threads, 0, stream>>>(
            d, shape, images, lanes, nullptr);
        return cudaGetLastError();
    }
    auto* workspace = lanes.split.workspace.data();
    flash_prepared_step_lane_tiles<TileRows, true, Packed><<<dim3(d.kv_heads, rows, splits), threads, 0, stream>>>(
        d, shape, images, lanes, workspace);
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    const auto status = launch_pdl(merge_prepared_step_lane_tiles, dim3(d.heads, rows), dim3(d.head_dim), stream,
                                   d, images, lanes.lanes, static_cast<const float*>(workspace));
    static const bool trace = envcfg::flag("STRIX_DECODE_GRAPH_STATS", false);
    if (trace && status == cudaSuccess) {
        static thread_local std::bitset<DecodeLaneTile::rows> seen[2];
        auto& widths = seen[shape.window != 0U];
        if (!widths.test(rows - 1U)) {
            widths.set(rows - 1U);
            std::fprintf(stderr, "strix-cuda-step-attention/v1 path=split-capable rows=%u window=%u grid=%u\n",
                         rows, shape.window, splits);
        }
    }
    return status;
}

unsigned step_split_grid(const AttentionDims& d, const PreparedBf16Flash& shape,
                         const PreparedBf16StepLanes& lanes) {
    using Split = attn_core::DecodeStepKeySplit;
    const unsigned rows = lanes.lanes.lanes;
    const auto& split = lanes.split;
    const unsigned cap = shape.window == 0U ? lanes.cache_slots : std::min(shape.window, lanes.cache_slots);
    const bool can_split = rows != 0U && rows <= DecodeLaneTile::rows && split.grid >= Split::min_splits &&
        split.grid <= Split::max_splits && cap >= Split::crossover_keys &&
        split.workspace.size() >= Split::workspace_floats(rows, d.heads, d.head_dim, split.grid) &&
        reinterpret_cast<std::uintptr_t>(split.workspace.data()) % alignof(float2) == 0U;
    return can_split ? Split::grid_for_keys(split.grid, cap, rows) : 1U;
}

template <class LY>
cudaError_t launch_flash_prepared_step_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                             const PreparedBf16LaneImages& images, const PreparedBf16StepLanes& lanes,
                                             cudaStream_t stream, PreparedDecodeLanes layout) {
    const unsigned rows = lanes.lanes.lanes;
    if (rows == 0U) return cudaErrorInvalidValue;
    if (packed_decode_lanes()) {
        const unsigned splits = step_split_grid(d, shape, lanes);
        if (splits > 1U && packs_contiguous_queries(d, layout))
            return launch_packed_prepared_step_lanes<DecodeLaneTile::rows, true>(d, shape, images, lanes, splits, stream);
        if (layout == PreparedDecodeLanes::legacy && rows > DecodeLaneTile::legacy_rows && wide_decode_lane_tiles())
            return launch_packed_prepared_step_lanes<DecodeLaneTile::rows>(d, shape, images, lanes, splits, stream);
        return launch_packed_prepared_step_lanes<DecodeLaneTile::legacy_rows>(d, shape, images, lanes, splits, stream);
    }
    const auto kernel = lanes_bias_ahead(shape, images) ? flash_prepared_step_lanes_bias_ahead_kernel<LY>
                                                        : flash_prepared_step_lanes_kernel<LY>;
    if (auto e = flash_smem::reserve<smem_bytes<LY>()>(kernel);
        e != cudaSuccess) return e;
    return resident_tail::launch_step(kernel, dim3(d.heads, lanes.lanes.lanes), 256, smem_bytes<LY>(), stream,
        d, shape, images, lanes);
}

}  // namespace

attn::DecodePlan lanes_detail::plan_prepared_bf16_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                        std::span<const attn::lanes::PreparedBf16Lane> lanes,
                                                        PreparedDecodeLanes layout, unsigned multiprocessors) {
    if (!packed_decode_lanes() || !packs_contiguous_queries(d, layout)) return {};
    const auto request = attn::describe_prepared_decode_visit(lanes);
    const auto keys = request.visible_keys(request.last_key, shape.window);
    // Eager launch blocks own no split scratch. Decide the band once for the visit.
    const auto plan = attn::plan_decode(request, d.heads / d.kv_heads, keys, d.kv_heads, multiprocessors, 1U, 32U);
    if (decode_plan_receipt_enabled()) {
        const auto rows = static_cast<unsigned>(lanes.size());
        print_decode_plan("eager", plan, rows, rows, request.num_reqs, keys, shape.window,
                          static_cast<unsigned long long>(request.four_row_tiles) * d.kv_heads, multiprocessors, 1U);
    }
    return plan;
}

attn::DecodePlan lanes_detail::plan_prepared_bf16_step_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                               const PreparedBf16StepLanes& lanes,
                                                               PreparedDecodeLanes layout,
                                                               const PreparedBf16DecodePlanning& planning) {
    const auto request = planning.requests;
    const auto& split = lanes.split;
    const auto rows = lanes.lanes.lanes;
    if (!packed_decode_lanes() || !packs_contiguous_queries(d, layout) || request.max_q_len > rows ||
        request.num_reqs == 0U || request.num_reqs > rows || request.four_row_tiles > rows || request.max_q_len == 0U)
        return {};
    if (planning.one_full_window) {
        if (request.num_reqs != 1U || request.max_q_len != rows) return {};
    } else if (planning.tiles.size() < request.num_reqs) {
        return {};
    }
    const unsigned keys = request.key_bound(lanes.cache_slots, shape.window);
    unsigned capacity = 1U;
    if (planning.plan_splits && reinterpret_cast<std::uintptr_t>(split.workspace.data()) % alignof(float2) == 0U &&
        split.workspace.size() > 2U * rows) {
        const auto records = std::size_t{request.partial_rows(rows)} * d.heads * (d.head_dim + 2U);
        const auto fit = (split.workspace.size() - 2U * rows) / records;
        capacity = static_cast<unsigned>(std::min<std::size_t>(fit, attn::DecodePlan::max_splits));
    }
    constexpr unsigned key_blocks[] = {0U, 32U, 64U, 128U};
    static const auto requested = key_blocks[envcfg::choice("STRIX_CUDA_DECODE_KEY_BLOCK", {"auto", "32", "64", "128"}, 0)];
    constexpr unsigned panel = 16U / packed_decode_query_group;
    const auto n128_bytes = static_cast<unsigned>(request.max_q_len > panel ? planned_decode_smem<128, 2U>() :
                                                                              planned_decode_smem<128, 1U>());
    const auto n64_bytes = static_cast<unsigned>(planned_decode_smem<64, 1U>());
    const unsigned max_key_block = planning.max_shared_bytes >= n128_bytes ? 128U :
                                   planning.max_shared_bytes >= n64_bytes ? 64U : 32U;
    return attn::plan_decode(request, d.heads / d.kv_heads, keys, d.kv_heads, planning.multiprocessors, capacity,
                             requested, max_key_block);
}

unsigned lanes_detail::row_split_slice_rows(const AttentionDims& d, std::span<float> workspace, unsigned splits) {
    if (d.head_dim != kPreparedDim || d.kv_heads == 0U || d.heads / d.kv_heads != packed_decode_query_group ||
        reinterpret_cast<std::uintptr_t>(workspace.data()) % alignof(float2) != 0U)
        return 0U;
    const auto per_row = attn::DecodeRowSplit::workspace_floats(1U, splits, d.heads, d.head_dim);
    return static_cast<unsigned>(std::min<std::size_t>(workspace.size() / per_row, exec::kCohortTableMaxRows));
}

// {SMs, resident CTAs per SM} of one row-split layout, from the device only. Call after the layout's
// shared-memory opt-in (flash_smem::reserve), or the occupancy query sees the 48 KiB default.
template <class LY, class Lanes>
std::pair<unsigned, unsigned> row_split_residency() {
    constexpr auto bytes = smem_bytes<LY>();
    // The CUDA device belongs to the calling thread and can change between submissions.
    static thread_local int cached_device = -1;
    static thread_local std::pair<unsigned, unsigned> resident{};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        return {1U, 1U};
    }
    if (device != cached_device) {
        int sms = 0, per_sm = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, flash_row_split_decode_work<LY, Lanes>,
                static_cast<int>(row_split_work_threads), bytes) != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
            return {1U, 1U};
        }
        if (decode_plan_receipt_enabled()) {
            std::fprintf(stderr, "cuda_row_split_pipeline stages=%d dynamic_smem=%d resident_ctas=%d sm=%d\n",
                         LY::STAGES, bytes, per_sm, sms);
        }
        resident = {static_cast<unsigned>(std::max(sms, 1)), static_cast<unsigned>(std::max(per_sm, 1))};
        cached_device = device;
    }
    return resident;
}

// The row-split merge, with the fused output gate when the producer asked for it (never on lanes with a failure word).
template <class Lanes>
cudaError_t launch_row_split_merge(const AttentionDims& d, unsigned window, const PreparedBf16LaneImages& images,
    Lanes lanes, unsigned first, unsigned width, float* records, FusedOutputGate gate, cudaStream_t stream) {
    const dim3 grid(d.heads, width);
    if (!gate.logits)
        return resident_tail::launch_step(merge_row_split_decode_tiles<Lanes>, grid, d.head_dim, 0, stream, d, window,
                                          images, lanes, first, width, records, gate);
    if constexpr (requires { lanes.failure; }) return cudaErrorInvalidValue;
    else return resident_tail::launch_step(merge_row_split_decode_tiles<Lanes, true>, grid, d.head_dim, 0, stream, d,
                                           window, images, lanes, first, width, records, gate);
}

template <class LY, class Lanes>
cudaError_t launch_compact_row_split(const AttentionDims& d, const PreparedBf16Flash& shape,
    const PreparedBf16LaneImages& images, Lanes lanes, unsigned count, unsigned slice, float* records,
    unsigned split_bound, bool pack, cudaStream_t stream, FusedOutputGate gate) {
    constexpr auto kernel = flash_row_split_decode_work<LY, Lanes>;
    constexpr auto bytes = smem_bytes<LY>();
    // CTAs per KV head from the device only (SMs x resident CTAs): never from live rows' arithmetic.
    const auto resident = row_split_residency<LY, Lanes>();
    const unsigned compact_slice = std::min(slice, attn::RowSplitWork::max_rows);
    for (unsigned first = 0U; first < count;) {
        const unsigned width = std::min(compact_slice, count - first);
        const unsigned ctas = attn::RowSplitWork::grid(width, split_bound, resident.second, resident.first,
                                                       d.kv_heads);
        if (const auto status = resident_tail::launch_step(kernel, dim3(d.kv_heads, ctas),
                row_split_work_threads, bytes, stream, d, shape, images, lanes, first, width, split_bound, pack,
                records); status != cudaSuccess) return status;
        if (const auto status = launch_row_split_merge(d, shape.window, images, lanes, first, width, records, gate, stream);
            status != cudaSuccess) return status;
        first += width;
    }
    return cudaSuccess;
}

template <class Lanes>
cudaError_t launch_canonical_row_split(const AttentionDims& d, const PreparedBf16Flash& shape,
    const PreparedBf16LaneImages& images, Lanes lanes, unsigned count, std::span<float> workspace,
    unsigned split_bound, bool pack, cudaStream_t stream, FusedOutputGate gate = {}) {
    const unsigned slice = lanes_detail::row_split_slice_rows(d, workspace, split_bound);
    if (slice == 0U) return cudaErrorInvalidValue;
    pack = pack && packed_decode_lanes();
    using Row = attn::DecodeRowSplit;
    using Baseline = PlannedDecodeLayout<Row::key_block>;
    constexpr auto bytes = smem_bytes<Baseline>();
    if (row_split_compact_grid(pack)) {
        if (split_bound > attn::RowSplitWork::max_shards) return cudaErrorInvalidValue;  // 8-bit shard field
        if constexpr (requires { requires (Lanes::format == kv::Form::bf16); }) {
            // Paged BF16 uses cp.async. The alternate layout overlaps the next tile with the current
            // tile's math without changing its keys, shard order, partials or the merge.
            static const bool pipeline = envcfg::flag("STRIX_CUDA_ROW_SPLIT_PIPELINE", true, EnvFlagMatch::exact);
            if (pipeline && pack) {
                using Pipelined = SwzLayoutShape<kPreparedDim, 2, Row::key_block>;
                constexpr auto kernel = flash_row_split_decode_work<Pipelined, Lanes>;
                const auto status = flash_smem::reserve<smem_bytes<Pipelined>()>(kernel);
                if (status == cudaSuccess) {
                    if (const auto shallow = flash_smem::reserve<bytes>(flash_row_split_decode_work<Baseline, Lanes>);
                        shallow != cudaSuccess) return shallow;
                    // Either layout gives the same bits; pick the one that keeps the grid's CTAs (first slice).
                    const auto deep = row_split_residency<Pipelined, Lanes>();
                    const auto base = row_split_residency<Baseline, Lanes>();
                    const unsigned rows = std::min({count, slice, attn::RowSplitWork::max_rows});
                    const bool deeper = attn::RowSplitWork::deeper_fills(rows, split_bound, deep.second,
                                                                         base.second, deep.first, d.kv_heads);
                    if (decode_plan_receipt_enabled()) {
                        static bool seen[2]{};
                        if (!seen[deeper ? 1 : 0]) {
                            seen[deeper ? 1 : 0] = true;
                            std::fprintf(stderr, "cuda_row_split_layout stages=%d rows=%u bound=%u resident=%u/%u\n",
                                         deeper ? Pipelined::STAGES : Baseline::STAGES, rows, split_bound,
                                         deep.second, base.second);
                        }
                    }
                    if (deeper)
                        return launch_compact_row_split<Pipelined>(d, shape, images, lanes, count, slice,
                            workspace.data(), split_bound, pack, stream, gate);
                    return launch_compact_row_split<Baseline>(d, shape, images, lanes, count, slice,
                        workspace.data(), split_bound, pack, stream, gate);
                }
                if (status != cudaErrorInvalidValue) return status;
                // The device cannot opt in to this much shared memory. No work has been enqueued.
                static_cast<void>(cudaGetLastError());
            }
        }
        if (const auto status = flash_smem::reserve<bytes>(flash_row_split_decode_work<Baseline, Lanes>);
            status != cudaSuccess) return status;
        return launch_compact_row_split<Baseline>(d, shape, images, lanes, count, slice,
            workspace.data(), split_bound, pack, stream, gate);
    }
    if (const auto status = flash_smem::reserve<bytes>(flash_row_split_decode_tiles<Lanes>); status != cudaSuccess)
        return status;
    for (unsigned first = 0U; first < count;) {
        const unsigned width = std::min(slice, count - first);
        if (const auto status = resident_tail::launch_step(flash_row_split_decode_tiles<Lanes>,
                dim3(d.kv_heads, width, split_bound), 128U, bytes, stream, d, shape, images, lanes, first, width, pack,
                workspace.data()); status != cudaSuccess) return status;
        if (const auto status = launch_row_split_merge(d, shape.window, images, lanes, first, width, workspace.data(),
                                                       gate, stream); status != cudaSuccess) return status;
        first += width;
    }
    return cudaSuccess;
}

cudaError_t lanes_detail::launch_prepared_bf16_row_split(const AttentionDims& d, const PreparedBf16Flash& shape,
    const PreparedBf16LaneImages& images, RowSplitLanes lanes, std::span<float> workspace,
    unsigned split_bound, bool pack, cudaStream_t stream, const float* gate_logits, float* gated_output) {
    const unsigned count = lanes.indirect() ? lanes.step.lanes.lanes : lanes.eager.count;
    const auto status = launch_canonical_row_split(d, shape, images, lanes, count, workspace, split_bound, pack, stream,
                                                   {gate_logits, gated_output});
    if (status != cudaSuccess || !decode_plan_receipt_enabled()) return status;
    receipt_row_split_decode<<<1, 1, 0, stream>>>(lanes, count, shape.window, split_bound, pack && packed_decode_lanes());
    return cudaGetLastError();
}

template <class Block>
cudaError_t launch_paged_row_split(const AttentionDims& d, const PreparedBf16Flash& shape,
    const PreparedBf16LaneImages& images, const Block& block, kv::Form form, const unsigned* failure,
    cudaStream_t stream, PreparedPagedRowSplit row_split) {
    const unsigned splits = attn::DecodeRowSplit::capacity(shape.window == 0U ? d.max_positions : shape.window);
    const auto launch = [&]<kv::Form Form>() {
        return launch_canonical_row_split(d, shape, images, PagedCanonicalLanes<Form, Block>{block, failure},
            block.count, row_split.workspace, splits, row_split.pack_queries && packed_decode_lanes(), stream);
    };
    return attn::kv_grouped_rows::dispatch_row_split_paged(form, launch, cudaErrorNotSupported);
}

cudaError_t lanes_detail::launch_prepared_bf16_step_lanes_flash(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                                const PreparedBf16LaneImages& images,
                                                                const PreparedBf16StepLanes& lanes,
                                                                cudaStream_t stream, FlashPipe pipe, PreparedDecodeLanes layout,
                                                                attn::DecodePlan plan,
                                                                const PreparedBf16DecodePlanning& planning) {
    // With no replay geometry, an explicit fixed grid still selects the
    // standalone split. Its tiles and per-row shard counts follow each replay.
    const bool standalone_packed_split = packs_contiguous_queries(d, layout) &&
        planning.requests.num_reqs == 0U && lanes.split.grid > 1U;
    const auto launch = [&] {
        if (plan.matrix_rows != 0U) {
            if (plan.key_block == 128U)
                return launch_planned_step_tiles<128>(d, shape, images, lanes, plan, planning, stream);
            if (plan.key_block == 64U)
                return launch_planned_step_tiles<64>(d, shape, images, lanes, plan, planning, stream);
            return launch_planned_step_tiles<32>(d, shape, images, lanes, plan, planning, stream);
        }
        auto fallback = lanes;
        // A declined packed plan must not inherit the standalone split grid.
        if (layout == PreparedDecodeLanes::packed_queries && !standalone_packed_split) fallback.split.grid = 1U;
        return pipe == FlashPipe::swz3
            ? launch_flash_prepared_step_lanes<SwzLayoutShape<kPreparedDim>>(d, shape, images, fallback, stream, layout)
            : launch_flash_prepared_step_lanes<PadLayoutShape<kPreparedDim>>(d, shape, images, fallback, stream, layout);
    };
    const auto status = launch();
    if (status != cudaSuccess || layout != PreparedDecodeLanes::packed_queries || !decode_plan_receipt_enabled())
        return status;
    if (standalone_packed_split) {
        const auto grid = packed_decode_lanes() ? step_split_grid(d, shape, lanes) : 1U;
        plan = {.reason = attn::DecodePlanReason::shape};
        if (grid > 1U) {
            plan = {.matrix_rows = 16U, .tile_rows = DecodeLaneTile::rows, .tiles = lanes.lanes.lanes,
                    .splits = grid, .key_block = KT, .reason = attn::DecodePlanReason::fixed_grid,
                    .key_bound = shape.window == 0U ? lanes.cache_slots : std::min(shape.window, lanes.cache_slots)};
        }
    }
    const auto* counts = plan.splits > 1U ? lanes.split.workspace.data() : nullptr;
    receipt_decode_step<<<1, 1, 0, stream>>>(lanes.lanes, plan, d.kv_heads, planning.multiprocessors,
                                              shape.window, counts, standalone_packed_split);
    return cudaGetLastError();
}

cudaError_t lanes_detail::launch_prepared_bf16_lanes_flash(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                           const PreparedBf16LaneImages& images,
                                                           const attn::lanes::LaneBlock& block, cudaStream_t stream,
                                                           FlashPipe pipe, PreparedDecodeLanes layout, attn::DecodePlan plan) {
    return pipe == FlashPipe::swz3
        ? launch_flash_prepared_lanes<SwzLayoutShape<kPreparedDim>>(d, shape, images, block, stream, layout, plan)
        : launch_flash_prepared_lanes<PadLayoutShape<kPreparedDim>>(d, shape, images, block, stream, layout, plan);
}

cudaError_t attention_prefill_prepared_bf16_blocks(const AttentionDims& dims, const PreparedBf16Flash& shape,
    const PreparedBf16LaneImages& image, unsigned rows, std::span<const attn::lanes::PreparedBf16Lane> lanes,
    cudaStream_t stream, attn::lanes::DeviceLanePositions positions, attn::lanes::DeviceLaneCaches caches) {
    if (!is_block_flash(shape) || rows == 0U || lanes.empty() || lanes.size() > UINT_MAX / rows ||
        !image.q || !image.out || image.relative_bias || image.sinks) return cudaErrorInvalidValue;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        const auto b = lanes_detail::bind_lane(dims, shape, image, lanes[i], i * rows);
        if (!can_launch_prepared_bf16_flash(b.dims, b.prepared, b.q, b.k_cache, b.v_cache, b.pos0, rows, b.out,
                                           FlashPipe::pad2)) return cudaErrorInvalidValue;
    }
    using Layout = PadLayoutShape<kPreparedDim>;
    const auto kernel = shape.bidirectional
        ? (caches.directory
               ? (shape.row_window ? flash_prepared_blocks_kernel<true, true, true>
                                   : flash_prepared_blocks_kernel<false, true, true>)
               : (shape.row_window ? flash_prepared_blocks_kernel<true, false, true>
                                   : flash_prepared_blocks_kernel<false, false, true>))
        : (caches.directory ? flash_prepared_blocks_kernel<true, true, false>
                            : flash_prepared_blocks_kernel<true, false, false>);
    if (const auto status = flash_smem::reserve<smem_bytes<Layout>()>(kernel); status != cudaSuccess) return status;
    const auto tiles = (rows + QB - 1U) / QB;
    constexpr auto band = attn::lanes::kMaxPreparedBf16BlockLanes;
    const auto launches = attn::lanes::launch_count(lanes.size(), band);
    for (unsigned i = 0; i < launches; ++i) {
        const auto block = attn::lanes::make_block<band>(lanes, i);
        if (const auto status = resident_tail::launch_step(kernel, dim3(tiles * dims.heads, block.count), 256, smem_bytes<Layout>(), stream,
            dims, shape, image, block, rows, tiles, positions, caches); status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

bool can_launch_prepared_bf16_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                    const PreparedBf16LaneImages& images,
                                    std::span<const attn::lanes::PreparedBf16Lane> lanes, FlashPipe pipe) {
    // Distinct caches, or one sequence's consecutive rows on one cache whose ring holds them (a verify window at the
    // one-row decode geometry): the backend-neutral lanes cache rule the HIP lanes form admits as well.
    if (lanes.empty() || is_block_flash(shape) || !attn::lanes::sequence_lane_caches(lanes, shape.window)) return false;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const auto b = lanes_detail::bind_lane(d, shape, images, lanes[row], row);
        if (!can_launch_prepared_bf16_flash(b.dims, b.prepared, b.q, b.k_cache, b.v_cache, b.pos0, 1U, b.out, pipe))
            return false;
    }
    return true;
}

FlashPlan flash_plan(std::uint32_t rows, std::uint32_t heads, std::uint32_t sms, FlashTail tail, std::uint32_t tail_warps) {
    FlashPlan p;
    p.tiles = (rows + QB - 1) / QB * heads;
    p.full = p.jobs = p.tiles;
    if (tail == FlashTail::off || sms == 0 || p.tiles <= sms) return p;  // no partial wave behind a full one
    const std::uint32_t r = p.tiles % sms;
    if (r == 0) return p;
    std::uint32_t w = 0;
    if (tail_warps == 1 || tail_warps == 2 || tail_warps == 4) {
        w = tail_warps;
    } else {
        for (std::uint32_t c : {1u, 2u, 4u})
            if (r * (8 / c) <= sms) {
                w = c;
                break;
            }
    }
    if (w == 0) return p;
    p.full = p.tiles - r;
    p.tail_tiles = r;
    p.tail_warps = w;
    p.jobs = p.full + r * (8 / w);
    return p;
}

cudaError_t attention_prefill_flash_grid(const AttentionDims& d, FlashPipe pipe, int device, FlashGrid* out) {
    if (out == nullptr || d.heads == 0) return cudaErrorInvalidValue;
    int sms = 0, per_sm = 0;
    if (auto e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device); e != cudaSuccess) return e;
    cudaError_t e = cudaSuccess;
    if (pipe == FlashPipe::swz3) {
        e = flash_smem::reserve<smem_bytes<SwzLayout>()>(flash_kernel<SwzLayout>);
        if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, flash_kernel<SwzLayout>, 256, smem_bytes<SwzLayout>());
    } else {
        e = flash_smem::reserve<smem_bytes<PadLayout>()>(flash_kernel<PadLayout>);
        if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, flash_kernel<PadLayout>, 256, smem_bytes<PadLayout>());
    }
    if (e != cudaSuccess) return e;
    *out = FlashGrid{static_cast<std::uint32_t>(QB), d.heads, static_cast<std::uint32_t>(sms), static_cast<std::uint32_t>(per_sm)};
    return cudaSuccess;
}

cudaError_t iota_u32(std::uint32_t* p, std::uint32_t n, std::uint32_t base, std::uint32_t step, cudaStream_t stream) {
    iota_kernel<<<(n + 127) / 128, 128, 0, stream>>>(p, n, base, step);
    return cudaGetLastError();
}

}  // namespace strix::cuda_core

namespace strix::cuda::core::attn::detail {

cudaError_t decode_prepared(const cuda_core::AttentionDims& dims,
                            const cuda_core::PreparedBf16Flash& prepared, const float* q,
                            const __nv_bfloat16* k, const __nv_bfloat16* v, PlanPosition position,
                            std::uint32_t rows, const float* gate, float* out, cudaStream_t stream) {
    if (!gate && !position.device) {
        return cuda_core::attention_prefill_prepared_bf16(dims, prepared, q, k, v, position.host,
                                                         rows, out, stream);
    }
    if (gate)
        return cuda_core::launch_flash_planned<true>(dims, prepared, q, k, v, position, rows, gate, out, stream);
    return cuda_core::launch_flash_planned<false>(dims, prepared, q, k, v, position, rows, gate, out, stream);
}

}  // namespace strix::cuda::core::attn::detail
