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
#include <climits>
#include <cmath>
#include <limits>
#include <type_traits>

namespace strix::cuda_core {

bool use_prepared_flash_bias_ahead(const PreparedBf16Flash& p) {
    static const bool enabled = envcfg::flag("STRIX_CUDA_FLASH_BIAS_AHEAD", false, EnvFlagMatch::exact);
    return enabled && prepared_flash_bias_ahead(p);
}

namespace {

constexpr int QB = 128, KT = 32;
static_assert(QB == static_cast<int>(kPrefillFlashRowsPerTile) && KT == static_cast<int>(kPrefillFlashKeysPerTile));
constexpr auto step_position_limit = std::numeric_limits<unsigned>::max() - QB - KT;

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
template <int Dim, int Stages = 3>
struct SwzLayoutShape : device::decode_geometry::SwizzledFlashStorage<Dim, Stages> {
    using Storage = device::decode_geometry::SwizzledFlashStorage<Dim, Stages>;
    using Storage::BYTES;
    using Storage::K_TILE;
    __device__ static std::uint32_t k_chunk(std::uint32_t r, std::uint32_t ch) { return r * BYTES + ((((ch >> 1) ^ (r & 3)) << 5) | ((ch & 1) << 4)); }
    __device__ static std::uint32_t k_read(std::uint32_t r, int ks, int q4) { return r * BYTES + ((ks ^ (r & 3)) << 5) + 8 * q4; }
    __device__ static std::uint32_t v_chunk(std::uint32_t key, std::uint32_t ch) { return K_TILE + key * BYTES + ((ch ^ (key & 7)) << 4); }
};
struct PadLayout : PadLayoutShape<256> {};
struct SwzLayout : SwzLayoutShape<256> {};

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

struct ContiguousFlashKeys { static constexpr bool step = false; };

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

template <bool Fp8>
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
        if constexpr (Fp8) {
            const attn::kv_grouped_rows::Fp8 layout{width};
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
        const auto scale = row[scale_offset];
        const auto packed = *reinterpret_cast<const uint2*>(row + column);
        const auto decode = [scale](unsigned pair) {
            using Layout = attn::kv_grouped_rows::Fp8;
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
    attn::kv_grouped_rows::Pages pages;
    unsigned slots;
    bool wrapped;

    __device__ __forceinline__ bool visible(unsigned) const { return true; }

    __device__ __forceinline__ void load(unsigned smem_k, unsigned smem_v, unsigned position,
                                         unsigned column, unsigned width) const {
        constexpr unsigned dim = 128U;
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
            FlashKvView<false>::store(smem_k, attn::kv_grouped_rows::read_piece<uint4>(layout, key, head, col));
            FlashKvView<false>::store(smem_v, attn::kv_grouped_rows::read_piece<uint4>(layout, value, head, col));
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
using DecodeLaneLayout = SwzLayoutShape<128, 2>;
constexpr unsigned paged_decode_lane_threads = DecodeLaneTile::legacy_rows * 32U;
constexpr unsigned decode_lane_smem = smem_bytes<DecodeLaneLayout>();
static_assert(decode_lane_smem == 32U * 1024U);
static_assert(attn_core::DecodeStepKeySplit::key_unit % KT == 0U);

struct DecodeLanePartials {
    attn_core::DecodeLaneKeySplit plan{};
    float* records = nullptr;
    unsigned pitch_rows = 0U;
    unsigned tile_row = 0U;
};

bool packed_decode_lanes() {
    static const bool enabled = envcfg::flag("STRIX_CUDA_PACKED_DECODE_ATTENTION", true, EnvFlagMatch::exact);
    return enabled;
}

bool wide_decode_lane_tiles() {
    static const bool enabled = envcfg::flag(attn_core::kDecodeLaneRows8Env, true, EnvFlagMatch::exact);
    return enabled;
}

template <class LY, bool Prepared, bool Bf16Gate = false, bool Bidirectional = false, class Keys = ContiguousFlashKeys,
          bool Projected = false, bool BiasAhead = false, bool Fp16 = false, bool QueryTwo = false, bool HeadRows = false,
          bool LongestFirst = false, bool RowWindow = false, bool SplitKeys = false, bool DecodeLanes = false,
          bool SplitDecodeLanes = false, unsigned DecodeLaneThreads = paged_decode_lane_threads>
__device__ __forceinline__ void flash_body(AttentionDims d, const float* q, GroupedView qv, const float* gate, GroupedView gv,
                                           const std::conditional_t<HeadRows, __half, __nv_bfloat16>* kc,
                                           const std::conditional_t<HeadRows, __half, __nv_bfloat16>* vc, std::uint32_t pos0,
                                           std::uint32_t rows, float* out, std::uint32_t nqb, std::uint32_t n_full,
                                           std::uint32_t tail_w, const PreparedBf16Flash& prepared, const Keys& keys = {},
                                           const FlashProjection& projection = {}, unsigned char* lane_storage = nullptr,
                                           DecodeLanePartials lane_partials = {}) {
    static_assert(!SplitDecodeLanes || DecodeLanes);
    static_assert(!DecodeLanes || (Prepared && !HeadRows && !Bidirectional && !Projected && !BiasAhead && !Fp16 &&
                                   !SplitKeys && !Bf16Gate && LY::D == DecodeLaneLayout::D));
    constexpr unsigned threads = DecodeLanes ? DecodeLaneThreads : 256U;
    static_assert(!Projected || (Prepared && !Bidirectional && !Keys::step), "projected bias: prompt rows only");
    static_assert(!QueryTwo || Fp16);
    static_assert(!SplitKeys || HeadRows || Bidirectional);
    // HeadRows: decode with the MMA rows = the query heads sharing one K/V head (block = K/V head), FP16 cache and query residual.
    static_assert(!HeadRows || (Prepared && Fp16 && QueryTwo && !Bf16Gate && !Bidirectional && !Keys::step && !Projected && !BiasAhead));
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
    const std::uint32_t G = d.heads / d.kv_heads, kvh = HeadRows || DecodeLanes ? tile : head / G;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q4 = lane & 3;
    const std::uint32_t row_base = qb * QB, wrow0 = row_base + warp * 16;
    // Prepared forms: a warp whose 16 rows all lie at or past `rows` (the one-row step, verify-row and lane forms, planned
    // calls, a prompt's last tile) has every score masked and stores nothing, and no other warp reads its registers: it only
    // copies K/V and meets the barriers, so each stored row runs the same instructions on the same tiles while the tile's
    // mma work shrinks (one row: 1/8). This live-row predicate is prepared-only: the plain prompt flash keeps every warp
    // active, but its pad2 machine code still changed, because every pad2 tile now ends on one unconditional barrier.
    const bool act = DecodeLanes ? static_cast<unsigned>(warp) < rows : SliceValues ? warp < D / VD :
        static_cast<std::uint32_t>(warp) - wlo < wn && (!Prepared || wrow0 < rows);  // warp-uniform
    static_assert(!RowWindow || Bidirectional);
    const auto fixed = attn_core::mask::block_tile_range(pos0, rows, prepared.window, RowWindow);
    std::uint32_t nkeys = Bidirectional ? fixed.end : pos0 + min(rows, row_base + QB);
    std::uint32_t first_key = Bidirectional ? fixed.begin :
        (Prepared ? attn_core::mask::window_lo(pos0 + row_base, prepared.window) : 0U);
    if constexpr (SplitKeys) {
        const auto plan = [&] {
            if constexpr (Bidirectional)
                return attn_core::dense::block_key_split_plan(pos0, rows, prepared.window, RowWindow);
            else
                return attn_split::decode_split_plan(pos0, prepared.window);
        }();
        if (blockIdx.y >= plan.splits) return;
        first_key = plan.chunk_begin(blockIdx.y);
        nkeys = plan.chunk_end(blockIdx.y);
    }
    [[maybe_unused]] unsigned shard = 0U;
    if constexpr (SplitDecodeLanes) {
        const auto plan = lane_partials.plan;
        shard = plan.shard(first_key) + blockIdx.z;
        if (shard > plan.shard(nkeys - 1U)) return;
        first_key = max(first_key, shard * plan.keys_per_split);
        const auto end = std::uint64_t{shard + 1U} * plan.keys_per_split;
        if (end < nkeys) nkeys = static_cast<unsigned>(end);
    }
    const std::uint32_t tile_start = first_key / KT * KT;
    const std::uint32_t ntiles = (nkeys - tile_start + KT - 1) / KT;
    const auto* kbase = Prepared ? kc : kc + static_cast<std::size_t>(kvh) * d.max_positions * D;
    const auto* vbase = Prepared ? vc : vc + static_cast<std::size_t>(kvh) * d.max_positions * D;
    const std::uint32_t smem_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));

    // prefetch tiles 0 .. STAGES - 2 (one commit group per tile slot; empty groups past the end keep the count uniform)
#pragma unroll
    for (int st = 0; st < LY::STAGES - 1; ++st) {
        if (st < static_cast<int>(ntiles)) {
            load_kv_tile<LY, Prepared, threads, DecodeLanes>(smem_base + st * LY::STAGE, kbase, vbase, tile_start + st * KT,
                                       nkeys, first_key, kvh, d, prepared.wrapped, keys);
        }
        asm volatile("cp.async.commit_group;");
    }

    // HeadRows: the MMA rows are the query heads sharing this K/V head; otherwise consecutive positions of one head.
    const std::uint32_t h0 = HeadRows || DecodeLanes ? kvh * G + min(static_cast<unsigned>(g), G - 1U) : head;
    const std::uint32_t h1 = HeadRows ? kvh * G + min(static_cast<unsigned>(g + 8), G - 1U) : h0;
    // Wide HeadRows keeps the once-rounded query image in shared memory (past the K/V stages), so the output
    // fragment fits in registers. Each 32-lane stripe spans all banks.
    constexpr bool StageQuery = HeadRows && D >= 256;
    [[maybe_unused]] auto* staged_q = reinterpret_cast<std::uint32_t*>(smem + LY::STAGES * LY::STAGE);
    // Q fragments (rows g and g + 8 of the warp's 16)
    std::uint32_t qa[StageQuery ? 1 : D / 16][4];
    [[maybe_unused]] std::uint32_t qlo[QueryTwo && !StageQuery ? D / 16 : 1][4];
    if constexpr (!HeadRows) {
        const std::uint32_t r0 = DecodeLanes ? static_cast<unsigned>(warp) : wrow0 + g;
        const std::uint32_t r1 = DecodeLanes ? r0 : wrow0 + g + 8;
        const float* p0 = q + static_cast<std::size_t>(min(r0, rows - 1)) * qv.rs() + static_cast<std::size_t>(h0) * qv.gs() + 4 * q4;
        const float* p1 = q + static_cast<std::size_t>(min(r1, rows - 1)) * qv.rs() + static_cast<std::size_t>(h1) * qv.gs() + 4 * q4;
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) {
            const float4 a = *reinterpret_cast<const float4*>(p0 + 16 * ks), b = *reinterpret_cast<const float4*>(p1 + 16 * ks);
            qa[ks][0] = pack2<Fp16>(a.x, a.y);
            qa[ks][1] = pack2<Fp16>(b.x, b.y);
            qa[ks][2] = pack2<Fp16>(a.z, a.w);
            qa[ks][3] = pack2<Fp16>(b.z, b.w);
            if constexpr (QueryTwo) {
                qlo[ks][0] = pack2<true>(query_residual(a.x), query_residual(a.y));
                qlo[ks][1] = pack2<true>(query_residual(b.x), query_residual(b.y));
                qlo[ks][2] = pack2<true>(query_residual(a.z), query_residual(a.w));
                qlo[ks][3] = pack2<true>(query_residual(b.z), query_residual(b.w));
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
    const std::uint32_t qpos0 = DecodeLanes ? pos0 + static_cast<unsigned>(warp) : HeadRows ? pos0 : pos0 + wrow0 + g;
    const std::uint32_t qpos1 = HeadRows || DecodeLanes ? qpos0 : qpos0 + 8;
    // Decode lanes put one position's GQA heads in the first half of each warp's MMA rows.
    const std::uint32_t qrow0 = DecodeLanes ? (static_cast<unsigned>(g) < G ? static_cast<unsigned>(warp) : rows) :
        HeadRows ? static_cast<unsigned>(g) >= G : wrow0 + g;
    const std::uint32_t qrow1 = DecodeLanes ? rows : HeadRows ? static_cast<unsigned>(g + 8) >= G : qrow0 + 8;
    const std::uint32_t decode_lo = DecodeLanes ? attn_core::mask::window_lo(qpos0, prepared.window) : 0U;
    [[maybe_unused]] unsigned first_shard = 0U;
    if constexpr (SplitDecodeLanes) first_shard = lane_partials.plan.shard(decode_lo);
    [[maybe_unused]] const auto row_keys0 = RowWindow
        ? attn_core::mask::block_row_range(pos0, rows, min(qrow0, rows - 1U), prepared.window) : fixed;
    [[maybe_unused]] const auto row_keys1 = RowWindow
        ? attn_core::mask::block_row_range(pos0, rows, min(qrow1, rows - 1U), prepared.window) : fixed;
    [[maybe_unused]] const attn_core::RelativeBiasRows bias{prepared.relative_bias, d.heads, prepared.relative_extent};
    if constexpr (Prepared && !SplitKeys) {
        if (!Bidirectional && prepared.sinks != nullptr && (!SplitDecodeLanes || shard == first_shard)) {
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
    constexpr bool kTileBias = Prepared && !Bidirectional && !Projected && BiasAhead;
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
        if constexpr (LY::STAGES == 2) {
            if (t + 1 < ntiles) {
                load_kv_tile<LY, Prepared, threads, DecodeLanes>(smem_base + (stage_idx ^ 1) * LY::STAGE, kbase, vbase,
                                           tile_start + (t + 1) * KT, nkeys, first_key, kvh, d, prepared.wrapped, keys);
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
                                           tile_start + t_load * KT, nkeys, first_key, kvh, d, prepared.wrapped, keys);
            }
            asm volatile("cp.async.commit_group;");
        }
        stage_idx = stage_idx + 1 == static_cast<std::uint32_t>(LY::STAGES) ? 0 : stage_idx + 1;
        // Inactive warps only copy K/V: they skip the compute, and every warp meets the end-of-tile barrier
        // (pad2) at this one call site.
        const std::uint32_t key0 = tile_start + t * KT;
        if (act && (!DecodeLanes || (key0 <= qpos0 && key0 + KT > decode_lo))) {
            const auto key_row = [&](unsigned r) {
                // Recreate the one-row clamped operands at the shared reads,
                // including masked V operands, since 0 * Inf is a NaN.
                if constexpr (DecodeLanes) return min(max(key0 + r, decode_lo), qpos0) - key0;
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
                        hi[i] = staged_q[(ks * 8 + i) * 32 + lane];
                        lo[i] = staged_q[(ks * 8 + 4 + i) * 32 + lane];
                    }
#pragma unroll
                    for (int nt = 0; nt < KT / 8; ++nt) {
                        const uint2 b = *reinterpret_cast<const uint2*>(sK + LY::k_read(nt * 8 + g, ks, q4));
                        mma16<true>(s[nt], lo, b.x, b.y);
                        mma16<true>(s[nt], hi, b.x, b.y);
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
#pragma unroll
            for (int nt = 0; nt < KT / 8; ++nt)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v = s[nt][j] * sl2;
                    if constexpr (Prepared) {
                        const std::uint32_t kp = key0 + nt * 8 + 2 * q4 + (j & 1);
                        const std::uint32_t qp = j < 2 ? qpos0 : qpos1, qr = j < 2 ? qrow0 : qrow1;
                        const auto lo = attn_core::mask::window_lo(qp, prepared.window);
                        if constexpr (Bidirectional) {
                            const auto live_keys = j < 2 ? row_keys0 : row_keys1;
                            bool visible = qr < rows && live_keys.contains(kp);
                            if constexpr (SplitKeys) visible = visible && kp >= first_key && kp < nkeys;
                            if (!visible) v = attn_core::mask::excluded_score;
                        } else {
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
                            } else {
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
        if constexpr (LY::STAGES == 2) __syncthreads();
    }
    if (!act) return;  // no barrier below
    // finalize
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if constexpr (SplitDecodeLanes) {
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
    if constexpr (SplitKeys) {
        constexpr unsigned stride = D + 2U;
        const unsigned row0 = Bidirectional ? qrow0 : 0U;
        const unsigned row1 = Bidirectional ? qrow1 : 0U;
        const auto query0 = std::size_t{row0} * d.heads + h0;
        const auto query1 = std::size_t{row1} * d.heads + h1;
        float* part = out + std::size_t{blockIdx.y} * (Bidirectional ? rows : 1U) * d.heads * stride;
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

template <bool Fp8>
__global__ void __launch_bounds__(256, 1)
flash_kv_view_kernel(AttentionDims d, PreparedBf16Flash prepared, const float* q,
                     const void* keys, const void* values, std::uint32_t first, std::uint32_t rows,
                     float* out, std::uint32_t tiles, const unsigned* failure, PreparedKvTail tail, bool overlap) {
    resident_tail::enter_if(overlap);
    if (*failure != 0U) return;
    const FlashKvView<Fp8> view{static_cast<const std::uint8_t*>(keys), static_cast<const std::uint8_t*>(values),
                               d.max_positions, prepared.wrapped, tail};
    flash_body<PadLayoutShape<128>, true, false, false, FlashKvView<Fp8>>(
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
    flash_body<PadLayoutShape<128>, true, false, false, FlashPagedRows<F>>(
        d, q, {rows, d.heads, d.head_dim}, nullptr, {}, nullptr, nullptr,
        first, rows, out, tiles, tiles * d.heads, 8U, prepared, view);
}

// All lane paths bind the same MMA, tile masks and accumulation order as the one-row flash.
// Each warp handles one position and shares a K/V head with the other warps in its CTA.
template <bool Split, unsigned Threads, class Keys = ContiguousFlashKeys>
__device__ __forceinline__ void flash_decode_lane_tile(AttentionDims d, PreparedBf16Flash shape, const float* q,
    const __nv_bfloat16* k, const __nv_bfloat16* v, unsigned position, unsigned rows, float* out, const Keys& keys = {},
    DecodeLanePartials partials = {}) {
    __shared__ __align__(16) unsigned char storage[decode_lane_smem];
    flash_body<DecodeLaneLayout, true, false, false, Keys,
               false, false, false, false, false, false, false, false, true, Split, Threads>(
        d, q, {rows, d.heads, d.head_dim}, nullptr, {}, k, v, position, rows, out, 1U, d.kv_heads, 8U, shape, keys,
        {}, storage, partials);
}

template <class Lanes>
__device__ __forceinline__ bool decode_lane_writes(const Lanes& block, unsigned row) {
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
    flash_body<PadLayoutShape<128>, true, false, false, FlashPagedRows<F>>(
        d, images.q + offset, {1U, d.heads, d.head_dim}, nullptr, {}, nullptr, nullptr,
        lane.position, 1U, images.out + offset, 1U, d.heads, 8U, shape, view);
}

template <class LY, bool RowWindow>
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
    flash_body<LY, true, false, true, ContiguousFlashKeys, false, false, false, false, false, false, RowWindow>(
        d, q, {rows, d.heads, d.head_dim}, nullptr, {}, kc, vc, first, rows, out, tiles, tiles * d.heads, 8U, prepared);
}

// The same tile body as the unsplit block, with per-(row, head) records.
template <bool RowWindow>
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
    using LY = PadLayoutShape<128>;
    const GroupedView layout{rows, d.heads, d.head_dim};
    if (plan.splits == 1U) {
        flash_body<LY, true, false, true, ContiguousFlashKeys, false, false, false, false, false, false, RowWindow>(
            d, q, layout, nullptr, {}, kc, vc, pos, rows, out, 1U, d.heads, 8U, prepared);
    } else {
        flash_body<LY, true, false, true, ContiguousFlashKeys, false, false, false, false, false, false, RowWindow, true>(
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
            const auto kernel = prepared.row_window ? flash_prepared_block_at_position_kernel<LY, true>
                                                    : flash_prepared_block_at_position_kernel<LY, false>;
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
    flash_body<PadLayoutShape<128>, true, Bf16Gate>(d, q, {rows, d.heads, d.head_dim}, gate, {},
        k, v, first, rows, out, 1U, d.heads, 8, prepared);
}

template <bool Bf16Gate>
cudaError_t launch_flash_planned(const AttentionDims& dims, const PreparedBf16Flash& prepared,
                                 const float* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                                 cuda::core::attn::detail::PlanPosition position, std::uint32_t rows,
                                 const float* gate, float* out, cudaStream_t stream) {
    constexpr auto smem = smem_bytes<PadLayoutShape<128>>();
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
    constexpr auto bytes = smem_bytes<PadLayoutShape<128>>();
    const auto kernel = fp8 ? flash_kv_view_kernel<true> : flash_kv_view_kernel<false>;
    if (const auto status = flash_smem::reserve<bytes>(kernel);
        status != cudaSuccess) return status;
    const auto tiles = (rows + QB - 1U) / QB;
    return resident_tail::launch_step(kernel, tiles * d.heads, 256U, bytes, stream,
        d, prepared, q, keys, values, first, rows, out, tiles, failure, tail);
}

cudaError_t flash_prepared_paged_rows(const AttentionDims& d, const PreparedBf16Flash& prepared, const float* q,
                                      attn::kv_grouped_rows::Pages pages, kv::Form form, std::uint32_t first,
                                      std::uint32_t rows, float* out, const unsigned* failure, cudaStream_t stream,
                                      const std::uint32_t* device_position) {
    constexpr auto bytes = smem_bytes<PadLayoutShape<128>>();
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
                                     float* split_records = nullptr, unsigned split_grid = 1U) {
    constexpr auto bytes = smem_bytes<PadLayoutShape<128>>();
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
                                       unsigned split_grid) {
    return launch_paged_lanes(d, shape, images, block, form, failure, stream, split_records, split_grid);
}

cudaError_t flash_prepared_paged_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                       const PreparedBf16LaneImages& images,
                                       const attn::kv_grouped_rows::DeviceLaneBlock& block, kv::Form form,
                                       const unsigned* failure, cudaStream_t stream, float* split_records,
                                       unsigned split_grid) {
    return launch_paged_lanes(d, shape, images, block, form, failure, stream, split_records, split_grid);
}

cudaError_t flash_prepared_paged_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                       const PreparedBf16LaneImages& images, const attn::PagedStepLanes& block,
                                       kv::Form form, const unsigned* failure, cudaStream_t stream) {
    return launch_paged_lanes(d, shape, images, block, form, failure, stream);
}

cudaError_t attention_prefill_flash(const AttentionDims& d, const float* q, const GroupedView& qv, const float* gate, const GroupedView& gv,
                                    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, std::uint32_t pos0, std::uint32_t rows,
                                    float* out, cudaStream_t stream, FlashPipe pipe, FlashTail tail, std::uint32_t tail_warps) {
    static_assert(PadLayout::D == static_cast<int>(kPrefillFlashHeadDim) && SwzLayout::D == static_cast<int>(kPrefillFlashHeadDim));
    if (!can_launch_prefill_flash(d, pos0, rows)) return cudaErrorInvalidValue;
    static int sms = 0;
    if (sms == 0 && tail != FlashTail::off) {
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

bool can_launch_prepared_flash_geometry(const AttentionDims& d, const PreparedBf16Flash& prepared,
                                         const float* q, std::uint32_t pos0, std::uint32_t rows,
                                         float* out, FlashPipe pipe) {
    constexpr std::uint32_t limit = UINT32_MAX - QB - KT;
    constexpr auto grid_limit = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    constexpr auto max_floats = std::numeric_limits<std::size_t>::max() / sizeof(float);
    constexpr auto max_bf16 = std::numeric_limits<std::size_t>::max() / sizeof(__nv_bfloat16);
    const auto aligned = [](const void* ptr) { return ptr && reinterpret_cast<std::uintptr_t>(ptr) % 16U == 0; };
    if (d.head_dim != 128 || rows == 0 || d.heads == 0 || d.kv_heads == 0 || d.heads % d.kv_heads != 0 ||
        d.heads / d.kv_heads > 8 || !std::isfinite(d.scale) || d.heads > limit / d.head_dim ||
        pos0 > limit || rows > limit - pos0 || d.heads > grid_limit / ((rows + QB - 1U) / QB) ||
        !aligned(q) || !aligned(out) || q == out ||
        (pipe != FlashPipe::pad2 && pipe != FlashPipe::swz3) || d.max_positions == 0 ||
        d.heads > max_floats / rows / d.head_dim || d.kv_heads > max_bf16 / d.max_positions / d.head_dim ||
        (prepared.relative_extent != 0 &&
            (!prepared.relative_bias || d.heads > max_floats / rows / prepared.relative_extent))) return false;

    const auto end = pos0 + rows;
    if (prepared.bidirectional && (prepared.relative_bias || prepared.relative_extent || prepared.sinks)) return false;
    if (prepared.row_window && !prepared.bidirectional) return false;
    const auto begin = prepared.bidirectional
        ? attn_core::mask::block_tile_range(pos0, rows, prepared.window, prepared.row_window).begin
        : attn_core::mask::window_lo(pos0, prepared.window);
    return prepared.wrapped ? prepared.window != 0 && d.max_positions >= end - begin : d.max_positions >= end;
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
    if ((device_position && rows != 1U && !prepared.bidirectional) ||
        !can_launch_prepared_bf16_flash(d, prepared, q, k_cache, v_cache, pos0, rows, out, pipe)) {
        return cudaErrorInvalidValue;
    }
    static const bool four_stages = envcfg::flag("STRIX_CUDA_PREPARED_FLASH_SWZ4", false, EnvFlagMatch::exact);
    if (prepared_flash_swz4_eligible(four_stages, rows, device_position != nullptr, prepared.bidirectional))
        return launch_flash_prepared<SwzLayoutShape<128, 4>>(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream,
                                                           nullptr);
    if (pipe == FlashPipe::swz3) {
        if (prepared.bidirectional)
            return launch_flash_prepared<SwzLayoutShape<128>, true>(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream,
                                                                   device_position);
        return launch_flash_prepared<SwzLayoutShape<128>>(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream,
                                                        device_position);
    }
    if (prepared.bidirectional)
        return launch_flash_prepared<PadLayoutShape<128>, true>(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream,
                                                               device_position);
    return launch_flash_prepared<PadLayoutShape<128>>(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream,
                                                     device_position);
}

std::size_t prepared_bf16_block_split_workspace_floats(const AttentionDims& d, unsigned rows, unsigned window) {
    const unsigned capacity = attn_core::dense::block_key_split_capacity(rows, window);
    if (capacity <= 1U || d.head_dim != 128U ||
        d.heads > std::numeric_limits<std::size_t>::max() / sizeof(float) / capacity / rows / (d.head_dim + 2U)) return 0U;
    return attn_core::dense::workspace_floats(rows, d.heads, d.head_dim, capacity);
}

cudaError_t attention_prefill_prepared_bf16_split_block(
    const AttentionDims& d, const PreparedBf16Flash& prepared, const float* q,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, std::uint32_t pos0, std::uint32_t rows,
    float* out, std::span<float> workspace, cudaStream_t stream, const std::uint32_t* device_position) {
    const auto needed = prepared_bf16_block_split_workspace_floats(d, rows, prepared.window);
    if (!prepared.bidirectional || !prepared.window || !workspace.data() ||
        reinterpret_cast<std::uintptr_t>(workspace.data()) % 16U || needed == 0U || workspace.size() < needed ||
        !can_launch_prepared_bf16_flash(d, prepared, q, k_cache, v_cache, pos0, rows, out, FlashPipe::pad2))
        return cudaErrorInvalidValue;
    const auto output_bytes = std::size_t{rows} * d.heads * d.head_dim * sizeof(float);
    const auto cache_bytes = std::size_t{d.max_positions} * d.kv_heads * d.head_dim * sizeof(__nv_bfloat16);
    if (!core::reads_disjoint_from_writes(
            {{q, output_bytes}, {out, output_bytes}, {k_cache, cache_bytes}, {v_cache, cache_bytes},
             {device_position, device_position ? sizeof(*device_position) : 0U}},
            {{workspace.data(), needed * sizeof(float)}})) return cudaErrorInvalidValue;
    static_assert(attn_core::dense::kKeySplitTargetKeys % PadLayoutShape<128>::keys == 0U);
    if (!device_position && attn_core::dense::block_key_split_plan(pos0, rows, prepared.window, prepared.row_window).splits == 1U)
        return attention_prefill_prepared_bf16(d, prepared, q, k_cache, v_cache, pos0, rows, out, stream);
    const auto capacity = attn_core::dense::block_key_split_capacity(rows, prepared.window);
    const dim3 grid(d.heads, capacity);
    const auto kernel = prepared.row_window ? flash_prepared_block_split_kernel<true>
                                            : flash_prepared_block_split_kernel<false>;
    if (const auto status = resident_tail::launch_step(kernel, grid, 256, smem_bytes<PadLayoutShape<128>>(), stream,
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
    if ((d.head_dim != 128U && d.head_dim != 256U && d.head_dim != 512U) || !d.kv_heads || !d.heads || d.heads % d.kv_heads ||
        d.heads / d.kv_heads > 16U || d.heads > limit / d.head_dim || d.heads > max_floats / d.head_dim || !std::isfinite(d.scale) ||
        !d.max_positions || d.kv_heads > max_halves / d.max_positions / d.head_dim || pos > limit ||
        prepared.bidirectional || !aligned(q) || !aligned(k) || !aligned(v) || !aligned(out) || q == out ||
        (prepared.relative_extent && (!prepared.relative_bias || d.heads > max_floats / prepared.relative_extent))) {
        return cudaErrorInvalidValue;
    }
    if (prepared.wrapped ? !prepared.window || d.max_positions < (prepared.window < pos + 1U ? prepared.window : pos + 1U)
                         : d.max_positions <= pos) return cudaErrorInvalidValue;
    const unsigned capacity = partial ? attn_split::decode_split_capacity(d.max_positions, prepared.window) : 1U;
    if (partial && (d.max_positions > limit || !aligned(partial) || partial == q || partial == out || capacity == 0U ||
                    std::size_t{d.heads} > partial_floats / capacity / (d.head_dim + 2U)))
        return cudaErrorInvalidValue;
    const auto submit = [&]<bool SplitKeys>(float* dst) {
        if (d.head_dim == 128U)
            return launch_flash_prepared_f16x2_step<128, SplitKeys>(d, prepared, q, k, v, pos, device_position, dst, stream, capacity);
        if (d.head_dim == 512U)
            return launch_flash_prepared_f16x2_step<512, SplitKeys>(d, prepared, q, k, v, pos, device_position, dst, stream, capacity);
        return launch_flash_prepared_f16x2_step<256, SplitKeys>(d, prepared, q, k, v, pos, device_position, dst, stream, capacity);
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
    if (dims.head_dim != 128U || !dims.kv_heads || !dims.heads || dims.heads % dims.kv_heads != 0U ||
        dims.heads / dims.kv_heads > 8U || !std::isfinite(dims.scale) || dims.max_positions > limit ||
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
        four_stage = optin_bytes >= smem_bytes<SwzLayoutShape<128, 4>>();
    }
    const bool longest_first = max_chunk > QB && dims.heads > 1U && attn_core::longest_first_prefill();
    const auto reserve = [longest_first]<class Layout> {
        if (longest_first)
            return flash_smem::reserve<smem_bytes<Layout>()>(flash_prepared_paged_kernel<Layout, true>, /*validate=*/true);
        return flash_smem::reserve<smem_bytes<Layout>()>(flash_prepared_paged_kernel<Layout, false>, /*validate=*/true);
    };
    const auto err = four_stage ? reserve.template operator()<SwzLayoutShape<128, 4>>()
                     : pipe == FlashPipe::swz3 ? reserve.template operator()<SwzLayoutShape<128>>()
                                               : reserve.template operator()<PadLayoutShape<128>>();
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
    if (four_stage_) launch.template operator()<SwzLayoutShape<128, 4>>();
    else if (pipe_ == FlashPipe::swz3) launch.template operator()<SwzLayoutShape<128>>();
    else launch.template operator()<PadLayoutShape<128>>();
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
        prepared.bidirectional || extent == 0 || extent > kPreparedProjectedBiasMaxExtent || extent % 8U != 0 ||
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
        status = projected_setup<SwzLayoutShape<128, 4>>(prepared.relative_extent, smem, fits, longest_first);
        four_stages = fits;
    }
    if (!four_stages && status == cudaSuccess) {
        status = pipe == FlashPipe::swz3
            ? projected_setup<SwzLayoutShape<128>>(prepared.relative_extent, smem, fits, longest_first)
            : projected_setup<PadLayoutShape<128>>(prepared.relative_extent, smem, fits, longest_first);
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
    if (launch.four_stages_)
        return launch_flash_projected<SwzLayoutShape<128, 4>>(launch.smem_bytes_, launch.dims_, launch.prepared_, bound,
                                                              launch.q_, launch.k_cache_, launch.v_cache_, launch.pos0_,
                                                              launch.rows_, launch.out_, stream, launch.longest_first_);
    if (launch.pipe_ == FlashPipe::swz3)
        return launch_flash_projected<SwzLayoutShape<128>>(launch.smem_bytes_, launch.dims_, launch.prepared_, bound,
                                                           launch.q_, launch.k_cache_, launch.v_cache_, launch.pos0_,
                                                           launch.rows_, launch.out_, stream, launch.longest_first_);
    return launch_flash_projected<PadLayoutShape<128>>(launch.smem_bytes_, launch.dims_, launch.prepared_, bound, launch.q_,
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
    using Layout = PadLayoutShape<128>;
    const auto aligned = [](const void* p) { return p && reinterpret_cast<std::uintptr_t>(p) % 16U == 0U; };
    const auto covers = [&](unsigned ring) { return ring == 0U || (a.window != 0U && ring >= a.window); };
    if (!a.step || a.kv_heads == 0U || a.heads == 0U || a.heads % a.kv_heads != 0U || a.heads / a.kv_heads > 8U ||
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

template <unsigned TileRows>
__global__ void __launch_bounds__(TileRows * 32U, TileRows == DecodeLaneTile::rows ? 1 : 3)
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
    flash_decode_lane_tile<false, TileRows * 32U>(b.dims, b.prepared, b.q, b.k_cache, b.v_cache, b.pos0, rows, b.out);
}

template <unsigned TileRows, bool Split>
__global__ void __launch_bounds__(TileRows * 32U, TileRows == DecodeLaneTile::rows ? 1 : 3)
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
        const auto plan = attn_core::DecodeStepKeySplit::plan(window_lo(b.pos0, shape.window), b.pos0 + rows - 1U,
                                                             gridDim.z);
        partials = {plan, workspace + 2U * step.lanes.lanes, step.lanes.lanes, first};
        // The merge needs each row's own shard count, including differences
        // across a shard boundary inside the window. Write once per row.
        if (blockIdx.z == 0U && blockIdx.x == 0U && threadIdx.x < rows) {
            const auto position = b.pos0 + threadIdx.x;
            const auto shards = plan.shard(position) - plan.shard(window_lo(position, shape.window)) + 1U;
            workspace[first + threadIdx.x] = static_cast<float>(shards);
        }
    }
    flash_decode_lane_tile<Split, TileRows * 32U>(b.dims, b.prepared, b.q, b.k_cache, b.v_cache, b.pos0, rows,
        b.out, ContiguousFlashKeys{}, partials);
}

__global__ void merge_prepared_step_lane_tiles(AttentionDims d, PreparedBf16LaneImages images,
                                               state::LaneView lanes, const float* workspace) {
    const unsigned row = blockIdx.y, head = blockIdx.x, component = threadIdx.x;
    if (!state::lane_writes(lanes, row)) {
        clear_decode_lane(d, images.out, row, 1U);
        return;
    }
    const unsigned stride = d.head_dim + 2U;
    const auto query = std::size_t{row} * d.heads + head;
    const auto* record = workspace + 2U * lanes.lanes + query * stride;
    const auto shards = static_cast<unsigned>(workspace[row]);
    const attn_core::dense::BlockSplitRecords records{record, std::size_t{lanes.lanes} * d.heads * stride, shards};
    images.out[query * d.head_dim + component] = shards == 1U ? record[2U + component] * (1.0F / record[1]) :
        attn_core::dense::merge_block_split_component<BlockSplitMath>(records, component);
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

// Each y slice runs the incumbent unsplit bidirectional block body.
template <bool RowWindow>
__global__ void __launch_bounds__(256, 1)
flash_prepared_blocks_kernel(AttentionDims dims, PreparedBf16Flash shape, PreparedBf16LaneImages image,
                             attn::lanes::LaneBlock block, unsigned rows, unsigned tiles,
                             attn::lanes::DeviceLanePositions positions, bool overlap) {
    resident_tail::enter_if(overlap);
    const auto index = std::size_t{block.first_row} + blockIdx.y;
    auto b = lanes_detail::bind_lane(dims, shape, image, block.lane[blockIdx.y], index * rows);
    b.pos0 = positions.resolve(index, b.pos0);
    flash_body<PadLayoutShape<128>, true, false, true, ContiguousFlashKeys, false, false, false, false, false,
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

template <class LY>
cudaError_t launch_flash_prepared_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                        const PreparedBf16LaneImages& images, const attn::lanes::LaneBlock& block,
                                        cudaStream_t stream) {
    if (block.count == 0U) return cudaErrorInvalidValue;
    if (packed_decode_lanes()) {
        const dim3 grid(d.kv_heads, block.count);
        if (block.count > DecodeLaneTile::legacy_rows && wide_decode_lane_tiles())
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

template <unsigned TileRows>
cudaError_t launch_packed_prepared_step_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                             const PreparedBf16LaneImages& images, const PreparedBf16StepLanes& lanes,
                                             unsigned splits, cudaStream_t stream) {
    const unsigned rows = lanes.lanes.lanes;
    if (splits == 1U) {
        flash_prepared_step_lane_tiles<TileRows, false><<<dim3(d.kv_heads, rows), TileRows * 32U, 0, stream>>>(
            d, shape, images, lanes, nullptr);
        return cudaGetLastError();
    }
    auto* workspace = lanes.split.workspace.data();
    flash_prepared_step_lane_tiles<TileRows, true><<<dim3(d.kv_heads, rows, splits), TileRows * 32U, 0, stream>>>(
        d, shape, images, lanes, workspace);
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    merge_prepared_step_lane_tiles<<<dim3(d.heads, rows), d.head_dim, 0, stream>>>(d, images, lanes.lanes, workspace);
    return cudaGetLastError();
}

template <class LY>
cudaError_t launch_flash_prepared_step_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                             const PreparedBf16LaneImages& images, const PreparedBf16StepLanes& lanes,
                                             cudaStream_t stream) {
    const unsigned rows = lanes.lanes.lanes;
    if (rows == 0U) return cudaErrorInvalidValue;
    if (packed_decode_lanes()) {
        using Split = attn_core::DecodeStepKeySplit;
        const auto& split = lanes.split;
        const unsigned cap = shape.window == 0U ? lanes.cache_slots : std::min(shape.window, lanes.cache_slots);
        const bool can_split = rows <= DecodeLaneTile::rows && split.grid >= Split::min_splits &&
            split.grid <= Split::max_splits && cap >= Split::crossover_keys &&
            split.workspace.size() >= Split::workspace_floats(rows, d.heads, d.head_dim, split.grid) &&
            reinterpret_cast<std::uintptr_t>(split.workspace.data()) % alignof(float2) == 0U;
        const unsigned splits = can_split ? split.grid : 1U;
        if (rows > DecodeLaneTile::legacy_rows && wide_decode_lane_tiles())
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

cudaError_t lanes_detail::launch_prepared_bf16_step_lanes_flash(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                                const PreparedBf16LaneImages& images,
                                                                const PreparedBf16StepLanes& lanes,
                                                                cudaStream_t stream, FlashPipe pipe) {
    return pipe == FlashPipe::swz3 ? launch_flash_prepared_step_lanes<SwzLayoutShape<128>>(d, shape, images, lanes, stream)
                                   : launch_flash_prepared_step_lanes<PadLayoutShape<128>>(d, shape, images, lanes, stream);
}

cudaError_t lanes_detail::launch_prepared_bf16_lanes_flash(const AttentionDims& d, const PreparedBf16Flash& shape,
                                                           const PreparedBf16LaneImages& images,
                                                           const attn::lanes::LaneBlock& block, cudaStream_t stream,
                                                           FlashPipe pipe) {
    return pipe == FlashPipe::swz3 ? launch_flash_prepared_lanes<SwzLayoutShape<128>>(d, shape, images, block, stream)
                                   : launch_flash_prepared_lanes<PadLayoutShape<128>>(d, shape, images, block, stream);
}

cudaError_t attention_prefill_prepared_bf16_blocks(const AttentionDims& dims, const PreparedBf16Flash& shape,
    const PreparedBf16LaneImages& image, unsigned rows, std::span<const attn::lanes::PreparedBf16Lane> lanes,
    cudaStream_t stream, attn::lanes::DeviceLanePositions positions) {
    if (!shape.bidirectional || rows == 0U || lanes.empty() || lanes.size() > UINT_MAX / rows ||
        !image.q || !image.out || image.relative_bias || image.sinks) return cudaErrorInvalidValue;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        const auto b = lanes_detail::bind_lane(dims, shape, image, lanes[i], i * rows);
        if (!can_launch_prepared_bf16_flash(b.dims, b.prepared, b.q, b.k_cache, b.v_cache, b.pos0, rows, b.out,
                                           FlashPipe::pad2)) return cudaErrorInvalidValue;
    }
    using Layout = PadLayoutShape<128>;
    const auto kernel = shape.row_window ? flash_prepared_blocks_kernel<true> : flash_prepared_blocks_kernel<false>;
    if (const auto status = flash_smem::reserve<smem_bytes<Layout>()>(kernel); status != cudaSuccess) return status;
    const auto tiles = (rows + QB - 1U) / QB;
    const auto launches = attn::lanes::launch_count(lanes.size());
    for (unsigned i = 0; i < launches; ++i) {
        const auto block = attn::lanes::make_block(lanes, i);
        if (const auto status = resident_tail::launch_step(kernel, dim3(tiles * dims.heads, block.count), 256, smem_bytes<Layout>(), stream,
            dims, shape, image, block, rows, tiles, positions); status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

bool can_launch_prepared_bf16_lanes(const AttentionDims& d, const PreparedBf16Flash& shape,
                                    const PreparedBf16LaneImages& images,
                                    std::span<const attn::lanes::PreparedBf16Lane> lanes, FlashPipe pipe) {
    // Distinct caches, or one sequence's consecutive rows on one cache whose ring holds them (a verify window at the
    // one-row decode geometry): the backend-neutral lanes cache rule the HIP lanes form admits as well.
    if (lanes.empty() || shape.bidirectional || !attn::lanes::sequence_lane_caches(lanes, shape.window)) return false;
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
