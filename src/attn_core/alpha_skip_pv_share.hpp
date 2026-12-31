#pragma once
// SDK-free, deterministic online-softmax optimization header combining:
//   1. Warp/Wave-Monotonic `alpha == 1.0f` Skip + `l *= alpha` Skip + `m` rewrite Skip
//      via `__ballot_sync` (CUDA) / `__ballot` (HIP) unified mask check.
//   2. Bit-exact `online_softmax_update_tile<TilesM, HeadDim>` with telemetry counters
//      for causal, SWA (sliding window attention), and sink + SWA attention in prefill
//      and `verify B >= 8`.
//   3. `VPanelSharePlan` scheduling contract to share one staged LDS/SMEM `V` panel
//      across 2 (dual) or 4 (quad) `Q` fragments, reducing V-panel LDS/SMEM traffic 2x-4x.
//
// Zero SDK includes or SDK types (passes tests/shared_headers_sdk_free.py).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_ASPV_HD __host__ __device__ __forceinline__
#define STRIX_ASPV_D __device__ __forceinline__
#else
#define STRIX_ASPV_HD inline
#define STRIX_ASPV_D inline
#endif

namespace strix::attn_core::alpha_skip_pv {

inline constexpr std::uint32_t kF32PosOneBits = 0x3f800000U;
inline constexpr std::uint32_t kF32NegInfBits = 0xff800000U;
inline constexpr float kLog2E = 1.44269504088896340736F;
inline constexpr std::uint32_t kCudaWarpSize = 32U;
inline constexpr std::uint32_t kHipWave32Size = 32U;
inline constexpr std::uint32_t kHipWave64Size = 64U;

// ----------------------------------------------------------------------------
// IEEE-754 bit helpers (strict-aliasing safe, zero UB on host and device)
// ----------------------------------------------------------------------------

STRIX_ASPV_HD std::uint32_t f32_to_bits(float x) noexcept {
    std::uint32_t u = 0U;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    u = static_cast<std::uint32_t>(__float_as_uint(x));
#else
    std::memcpy(&u, &x, sizeof(u));
#endif
    return u;
}

STRIX_ASPV_HD float bits_to_f32(std::uint32_t u) noexcept {
    float x = 0.0F;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    x = __uint_as_float(u);
#else
    std::memcpy(&x, &u, sizeof(x));
#endif
    return x;
}

STRIX_ASPV_HD bool is_f32_pos_one(float x) noexcept {
    return f32_to_bits(x) == kF32PosOneBits;
}

STRIX_ASPV_HD bool is_f32_neg_inf(float x) noexcept {
    return f32_to_bits(x) == kF32NegInfBits;
}

STRIX_ASPV_HD bool is_f32_nan(float x) noexcept {
    const std::uint32_t u = f32_to_bits(x);
    return ((u & 0x7f800000U) == 0x7f800000U) && ((u & 0x007fffffU) != 0U);
}

STRIX_ASPV_HD float f32_max_preserve_old(float old_val, float new_val) noexcept {
    // Returns old_val (exact bit pattern) whenever new_val <= old_val.
    // Preserves -0.0f / +0.0f and avoids rewriting m when unchanged.
    return (new_val > old_val) ? new_val : old_val;
}

// ----------------------------------------------------------------------------
// Warp/Wave ballot primitives (CUDA __ballot_sync / HIP __ballot / CPU fallback)
// ----------------------------------------------------------------------------

STRIX_ASPV_D std::uint64_t warp_ballot_mask(std::uint64_t active_mask, bool predicate) noexcept {
#if defined(__CUDA_ARCH__)
    const unsigned int mask32 = static_cast<unsigned int>(active_mask & 0xffffffffULL);
    return static_cast<std::uint64_t>(__ballot_sync(mask32, predicate ? 1 : 0));
#elif defined(__HIP_DEVICE_COMPILE__)
    return static_cast<std::uint64_t>(__ballot(predicate ? 1 : 0)) & active_mask;
#else
    return predicate ? active_mask : 0ULL;
#endif
}

// Compute the `max_unchanged` bitmask across `lane_count` lanes (<= 64).
// Used on CPU / host simulation and matches CUDA/HIP warp ballot bit layout.
STRIX_ASPV_HD std::uint64_t build_max_unchanged_ballot(
    const bool* lane_unchanged,
    int lane_count) noexcept {
    std::uint64_t mask = 0ULL;
    const int n = (lane_count > 64) ? 64 : ((lane_count < 0) ? 0 : lane_count);
    for (int i = 0; i < n; ++i) {
        if (lane_unchanged[i]) {
            mask |= (1ULL << static_cast<unsigned>(i));
        }
    }
    return mask;
}

STRIX_ASPV_HD bool all_lanes_max_unchanged(
    std::uint64_t unchanged_ballot,
    std::uint64_t active_mask) noexcept {
    return (active_mask != 0ULL) && ((unchanged_ballot & active_mask) == active_mask);
}

STRIX_ASPV_D bool warp_all_max_unchanged(
    std::uint64_t active_mask,
    bool lane_unchanged) noexcept {
    return all_lanes_max_unchanged(warp_ballot_mask(active_mask, lane_unchanged), active_mask);
}

// Exact bit-for-bit condition under which a row's running max does not change
// and alpha == exp(m_old - m_new) == exp(+0.0f) == 1.0f (0x3f800000U).
// Empty/fully-masked tiles (tile_max == -inf) are also safe to skip.
STRIX_ASPV_HD bool lane_is_alpha_one_skip(float m_old, float tile_max) noexcept {
    if (is_f32_neg_inf(tile_max)) {
        return true;
    }
    if (is_f32_neg_inf(m_old) || is_f32_nan(m_old) || is_f32_nan(tile_max)) {
        return false;
    }
    return tile_max <= m_old;
}

// ----------------------------------------------------------------------------
// Exponent policies (host + device)
// ----------------------------------------------------------------------------

struct NaturalExp {
    STRIX_ASPV_HD float operator()(float x) const noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return expf(x);
#else
        return std::expf(x);
#endif
    }
};

struct Base2Exp {
    float scale_log2 = kLog2E;
    STRIX_ASPV_HD float operator()(float x) const noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return exp2f(x * scale_log2);
#else
        return std::exp2f(x * scale_log2);
#endif
    }
};

// ----------------------------------------------------------------------------
// Telemetry / profiling counters
// ----------------------------------------------------------------------------

struct SkipStats {
    std::uint64_t tiles_total = 0ULL;
    std::uint64_t tiles_all_empty = 0ULL;
    std::uint64_t tiles_alpha_skip = 0ULL;
    std::uint64_t row_o_rescales_total = 0ULL;
    std::uint64_t row_o_rescales_skipped = 0ULL;
    std::uint64_t row_l_rescales_total = 0ULL;
    std::uint64_t row_l_rescales_skipped = 0ULL;
    std::uint64_t row_m_writes_skipped = 0ULL;

    STRIX_ASPV_HD double alpha_skip_ratio() const noexcept {
        return (tiles_total == 0ULL)
            ? 0.0
            : static_cast<double>(tiles_alpha_skip) / static_cast<double>(tiles_total);
    }

    STRIX_ASPV_HD double empty_tile_ratio() const noexcept {
        return (tiles_total == 0ULL)
            ? 0.0
            : static_cast<double>(tiles_all_empty) / static_cast<double>(tiles_total);
    }

    STRIX_ASPV_HD double o_rescale_skip_ratio() const noexcept {
        return (row_o_rescales_total == 0ULL)
            ? 0.0
            : static_cast<double>(row_o_rescales_skipped) / static_cast<double>(row_o_rescales_total);
    }

    STRIX_ASPV_HD double l_rescale_skip_ratio() const noexcept {
        return (row_l_rescales_total == 0ULL)
            ? 0.0
            : static_cast<double>(row_l_rescales_skipped) / static_cast<double>(row_l_rescales_total);
    }

    STRIX_ASPV_HD void merge(const SkipStats& other) noexcept {
        tiles_total += other.tiles_total;
        tiles_all_empty += other.tiles_all_empty;
        tiles_alpha_skip += other.tiles_alpha_skip;
        row_o_rescales_total += other.row_o_rescales_total;
        row_o_rescales_skipped += other.row_o_rescales_skipped;
        row_l_rescales_total += other.row_l_rescales_total;
        row_l_rescales_skipped += other.row_l_rescales_skipped;
        row_m_writes_skipped += other.row_m_writes_skipped;
    }
};

struct TileUpdateResult {
    std::uint64_t max_unchanged_ballot = 0ULL;
    std::uint64_t empty_ballot = 0ULL;
    bool tile_all_empty = false;
    bool tile_all_alpha_one = false;
};

// ----------------------------------------------------------------------------
// Row/tile initialization & finalization helpers (standard, causal, SWA, sink)
// ----------------------------------------------------------------------------

template <int TilesM, int HeadDim>
STRIX_ASPV_HD void init_tile_state(
    float (&o_acc)[TilesM][HeadDim],
    float (&m_state)[TilesM],
    float (&l_state)[TilesM],
    const float* sink_logits = nullptr) noexcept {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int t = 0; t < TilesM; ++t) {
        if (sink_logits != nullptr && !is_f32_neg_inf(sink_logits[t])) {
            m_state[t] = sink_logits[t];
            l_state[t] = 1.0F;
        } else {
            m_state[t] = neg_inf;
            l_state[t] = 0.0F;
        }
        for (int d = 0; d < HeadDim; ++d) {
            o_acc[t][d] = 0.0F;
        }
    }
}

template <int HeadDim>
STRIX_ASPV_HD void finalize_row(
    const float (&o_acc_row)[HeadDim],
    float l_val,
    float* out_row) noexcept {
    if (l_val == 0.0F || is_f32_nan(l_val)) {
        for (int d = 0; d < HeadDim; ++d) {
            out_row[d] = 0.0F;
        }
        return;
    }
    const float inv_l = 1.0F / l_val;
    for (int d = 0; d < HeadDim; ++d) {
        out_row[d] = o_acc_row[d] * inv_l;
    }
}

// ----------------------------------------------------------------------------
// State-only monotonic skip step (for register-resident WMMA/MMA accumulators)
// ----------------------------------------------------------------------------

struct RowAlphaState {
    float m_new = 0.0F;
    float alpha = 1.0F;
    bool skip_o_rescale = false;
    bool skip_l_rescale = false;
    bool skip_m_write = false;
    bool row_empty = false;
};

template <class ExpFn = NaturalExp>
STRIX_ASPV_HD RowAlphaState compute_row_alpha_state(
    float m_old,
    float tile_max,
    const ExpFn& exp_fn = {}) noexcept {
    RowAlphaState st{};
    if (is_f32_neg_inf(tile_max)) {
        st.m_new = m_old;
        st.alpha = 1.0F;
        st.skip_o_rescale = true;
        st.skip_l_rescale = true;
        st.skip_m_write = true;
        st.row_empty = true;
        return st;
    }
    if (lane_is_alpha_one_skip(m_old, tile_max)) {
        st.m_new = m_old;
        st.alpha = 1.0F;
        st.skip_o_rescale = true;
        st.skip_l_rescale = true;
        st.skip_m_write = true;
        st.row_empty = false;
        return st;
    }
    st.m_new = f32_max_preserve_old(m_old, tile_max);
    st.alpha = is_f32_neg_inf(m_old) ? 0.0F : exp_fn(m_old - st.m_new);
    // Double-check exact IEEE-754 1.0f bit pattern in case of underflow/rounding edge.
    const bool alpha_one = is_f32_pos_one(st.alpha);
    st.skip_o_rescale = alpha_one;
    st.skip_l_rescale = alpha_one;
    st.skip_m_write = alpha_one && (f32_to_bits(st.m_new) == f32_to_bits(m_old));
    st.row_empty = false;
    return st;
}

// ----------------------------------------------------------------------------
// Core generic tile update: warp/wave-monotonic alpha==1 skip (bit-exact)
// ----------------------------------------------------------------------------

template <int TilesM, int HeadDim, class ExpFn = NaturalExp>
STRIX_ASPV_HD TileUpdateResult online_softmax_update_tile(
    const float* tile_scores,       // [TilesM, tile_n], masked positions = -inf
    int tile_n,                     // number of keys in this tile
    const float* v_panel,           // [tile_n, HeadDim]
    float (&o_acc)[TilesM][HeadDim],
    float (&m_state)[TilesM],
    float (&l_state)[TilesM],
    SkipStats* stats = nullptr,
    const ExpFn& exp_fn = {}) noexcept {
    static_assert(TilesM >= 1 && TilesM <= 64, "TilesM must fit in a 64-bit wave ballot");
    static_assert(HeadDim >= 1, "HeadDim must be positive");

    TileUpdateResult res{};
    if (tile_n <= 0) {
        res.tile_all_empty = true;
        res.tile_all_alpha_one = true;
        return res;
    }

    const std::uint64_t active_mask =
        (TilesM == 64) ? ~0ULL : ((1ULL << static_cast<unsigned>(TilesM)) - 1ULL);
    const float neg_inf = -std::numeric_limits<float>::infinity();

    float row_max[TilesM];
    bool row_empty[TilesM];
    bool row_unchanged[TilesM];

    for (int t = 0; t < TilesM; ++t) {
        const float* s_row = tile_scores + static_cast<std::size_t>(t) * static_cast<std::size_t>(tile_n);
        float tm = neg_inf;
        for (int j = 0; j < tile_n; ++j) {
            const float v = s_row[j];
            if (v > tm) {
                tm = v;
            }
        }
        row_max[t] = tm;
        row_empty[t] = is_f32_neg_inf(tm);
        row_unchanged[t] = lane_is_alpha_one_skip(m_state[t], tm);
    }

    res.max_unchanged_ballot = build_max_unchanged_ballot(row_unchanged, TilesM);
    res.empty_ballot = build_max_unchanged_ballot(row_empty, TilesM);
    res.tile_all_empty = all_lanes_max_unchanged(res.empty_ballot, active_mask);
    res.tile_all_alpha_one = all_lanes_max_unchanged(res.max_unchanged_ballot, active_mask);

    if (stats != nullptr) {
        ++stats->tiles_total;
        stats->row_o_rescales_total += static_cast<std::uint64_t>(TilesM);
        stats->row_l_rescales_total += static_cast<std::uint64_t>(TilesM);
    }

    // Fast path 1: entire tile is masked out (causal / SWA exterior).
    // Preserves O, l, m bit-for-bit without touching accumulators or V panel.
    if (res.tile_all_empty) {
        if (stats != nullptr) {
            ++stats->tiles_all_empty;
            ++stats->tiles_alpha_skip;
            stats->row_o_rescales_skipped += static_cast<std::uint64_t>(TilesM);
            stats->row_l_rescales_skipped += static_cast<std::uint64_t>(TilesM);
            stats->row_m_writes_skipped += static_cast<std::uint64_t>(TilesM);
        }
        return res;
    }

    // Fast path 2: warp/wave-uniform alpha == 1.0f across all rows of the tile.
    // Skips O *= alpha, l *= alpha, and m = m_new for every row without divergence.
    if (res.tile_all_alpha_one) {
        if (stats != nullptr) {
            ++stats->tiles_alpha_skip;
            stats->row_o_rescales_skipped += static_cast<std::uint64_t>(TilesM);
            stats->row_l_rescales_skipped += static_cast<std::uint64_t>(TilesM);
            stats->row_m_writes_skipped += static_cast<std::uint64_t>(TilesM);
        }
        for (int t = 0; t < TilesM; ++t) {
            if (row_empty[t]) {
                continue;
            }
            const float m_ref = m_state[t];
            const float* s_row =
                tile_scores + static_cast<std::size_t>(t) * static_cast<std::size_t>(tile_n);
            float l_acc = l_state[t];
            for (int j = 0; j < tile_n; ++j) {
                const float s = s_row[j];
                if (is_f32_neg_inf(s)) {
                    continue;
                }
                const float p = exp_fn(s - m_ref);
                l_acc += p;
                const float* v_row =
                    v_panel + static_cast<std::size_t>(j) * static_cast<std::size_t>(HeadDim);
                for (int d = 0; d < HeadDim; ++d) {
                    o_acc[t][d] += p * v_row[d];
                }
            }
            l_state[t] = l_acc;
        }
        return res;
    }

    // General path: at least one row raised its running max.
    // Rows that individually satisfy alpha == 1.0f still skip O/l rescale and m rewrite.
    for (int t = 0; t < TilesM; ++t) {
        if (row_empty[t]) {
            if (stats != nullptr) {
                ++stats->row_o_rescales_skipped;
                ++stats->row_l_rescales_skipped;
                ++stats->row_m_writes_skipped;
            }
            continue;
        }

        const RowAlphaState st = compute_row_alpha_state(m_state[t], row_max[t], exp_fn);
        float l_acc = l_state[t];

        if (st.skip_o_rescale) {
            if (stats != nullptr) {
                ++stats->row_o_rescales_skipped;
            }
        } else {
            for (int d = 0; d < HeadDim; ++d) {
                o_acc[t][d] *= st.alpha;
            }
        }

        if (st.skip_l_rescale) {
            if (stats != nullptr) {
                ++stats->row_l_rescales_skipped;
            }
        } else {
            l_acc *= st.alpha;
        }

        if (st.skip_m_write) {
            if (stats != nullptr) {
                ++stats->row_m_writes_skipped;
            }
        } else {
            m_state[t] = st.m_new;
        }

        const float* s_row =
            tile_scores + static_cast<std::size_t>(t) * static_cast<std::size_t>(tile_n);
        for (int j = 0; j < tile_n; ++j) {
            const float s = s_row[j];
            if (is_f32_neg_inf(s)) {
                continue;
            }
            const float p = exp_fn(s - st.m_new);
            l_acc += p;
            const float* v_row =
                v_panel + static_cast<std::size_t>(j) * static_cast<std::size_t>(HeadDim);
            for (int d = 0; d < HeadDim; ++d) {
                o_acc[t][d] += p * v_row[d];
            }
        }
        l_state[t] = l_acc;
    }

    return res;
}

// ----------------------------------------------------------------------------
// Dual / Quad-Fragment V-Panel Sharing helper & scheduling contract
// ----------------------------------------------------------------------------

// Execute online softmax across QFrags (2 = dual, 4 = quad) Q fragments that
// share one staged LDS/SMEM `v_panel` ([tile_n, HeadDim]).
template <int QFrags, int TilesM, int HeadDim, class ExpFn = NaturalExp>
STRIX_ASPV_HD void online_softmax_update_tile_shared_v(
    const float* const (&frag_scores)[QFrags], // each [TilesM, tile_n]
    int tile_n,
    const float* v_panel,                      // shared [tile_n, HeadDim]
    float (&o_acc)[QFrags][TilesM][HeadDim],
    float (&m_state)[QFrags][TilesM],
    float (&l_state)[QFrags][TilesM],
    SkipStats* stats = nullptr,
    const ExpFn& exp_fn = {}) noexcept {
    static_assert(QFrags == 1 || QFrags == 2 || QFrags == 4,
                  "QFrags must be 1 (single), 2 (dual), or 4 (quad) V-panel sharing");
    for (int f = 0; f < QFrags; ++f) {
        (void)online_softmax_update_tile<TilesM, HeadDim, ExpFn>(
            frag_scores[f], tile_n, v_panel, o_acc[f], m_state[f], l_state[f], stats, exp_fn);
    }
}

enum class VPanelShareMode : std::uint8_t {
    Single = 1,
    Dual   = 2,
    Quad   = 4,
};

struct VPanelRange {
    int k_lo = 0;   // inclusive
    int k_hi = -1;  // inclusive; empty if k_hi < k_lo

    STRIX_ASPV_HD bool empty() const noexcept { return k_hi < k_lo; }
    STRIX_ASPV_HD int count() const noexcept { return empty() ? 0 : (k_hi - k_lo + 1); }
};

struct VPanelSharePlan {
    VPanelShareMode mode = VPanelShareMode::Single;
    std::uint32_t q_frags_per_v = 1U;          // 1, 2, or 4
    std::uint32_t q_frag_m = 16U;              // rows per Q fragment
    std::uint32_t effective_q_tile_m = 16U;    // q_frag_m * q_frags_per_v
    std::uint32_t tile_n = 64U;                // keys per V panel
    std::uint32_t head_dim = 128U;             // elements per V head row
    std::uint32_t elem_bytes = 2U;             // bytes per element (FP16/BF16=2, FP8=1, FP32=4)
    std::uint32_t v_panel_stride_elems = 128U; // padded stride to reduce bank conflicts
    std::uint32_t stages = 2U;                 // pipeline stages in LDS/SMEM
    std::uint32_t v_panel_bytes = 0U;          // single V panel footprint
    std::uint32_t total_v_smem_bytes = 0U;     // stages * v_panel_bytes
    std::uint32_t v_smem_traffic_factor = 1U;  // 1x, 2x, or 4x fewer V panel loads per Q frag

    STRIX_ASPV_HD bool valid() const noexcept {
        return (q_frags_per_v == 1U || q_frags_per_v == 2U || q_frags_per_v == 4U) &&
               tile_n > 0U && head_dim > 0U && elem_bytes > 0U;
    }

    // Union of key indices required by the shared Q-group [q_start, q_end]
    // under causal + optional SWA (window_size == 0 disables SWA).
    STRIX_ASPV_HD VPanelRange group_key_range(
        int q_start,
        int seq_q,
        int kv_len,
        int kv_offset,
        int window_size = 0) const noexcept {
        if (kv_len <= 0 || seq_q <= 0 || q_start >= seq_q) {
            return VPanelRange{0, -1};
        }
        const int q_end_raw = q_start + static_cast<int>(effective_q_tile_m) - 1;
        const int q_end = (q_end_raw < seq_q) ? q_end_raw : (seq_q - 1);
        const int abs_q_start = kv_offset + q_start;
        const int abs_q_end = kv_offset + q_end;

        int k_hi = abs_q_end;
        if (k_hi >= kv_len) {
            k_hi = kv_len - 1;
        }
        int k_lo = 0;
        if (window_size > 0) {
            const int swa_lo = abs_q_start - window_size + 1;
            if (swa_lo > 0) {
                k_lo = swa_lo;
            }
        }
        if (k_lo > k_hi) {
            return VPanelRange{0, -1};
        }
        return VPanelRange{k_lo, k_hi};
    }

    // Check if a V panel [p_lo, p_hi] overlaps a single Q fragment [frag_q_lo, frag_q_hi]
    // under causal + SWA constraints.
    STRIX_ASPV_HD bool panel_overlaps_fragment(
        int p_lo,
        int p_hi,
        int frag_q_lo,
        int frag_q_hi,
        int kv_offset,
        int window_size = 0) const noexcept {
        const int abs_lo = kv_offset + frag_q_lo;
        const int abs_hi = kv_offset + frag_q_hi;
        if (p_lo > abs_hi) {
            return false;  // entirely past causal diagonal
        }
        if (window_size > 0 && p_hi < (abs_lo - window_size + 1)) {
            return false;  // entirely before SWA window
        }
        return true;
    }

    // Check if every (q, k) pair in a Q fragment x V panel tile is strictly valid
    // (no causal or SWA masking needed inside the inner loop).
    STRIX_ASPV_HD bool panel_fully_valid_for_fragment(
        int p_lo,
        int p_hi,
        int frag_q_lo,
        int frag_q_hi,
        int kv_offset,
        int window_size = 0) const noexcept {
        const int abs_lo = kv_offset + frag_q_lo;
        const int abs_hi = kv_offset + frag_q_hi;
        if (p_hi > abs_lo) {
            return false;  // crosses causal diagonal
        }
        if (window_size > 0 && p_lo < (abs_hi - window_size + 1)) {
            return false;  // crosses SWA lower boundary
        }
        return true;
    }
};

STRIX_ASPV_HD std::uint32_t pad_v_stride(std::uint32_t head_dim, std::uint32_t elem_bytes) noexcept {
    // Add a small bank-conflict avoidance pad (16 bytes) when head_dim is already aligned.
    const std::uint32_t pad_elems = (elem_bytes > 0U && elem_bytes <= 16U) ? (16U / elem_bytes) : 0U;
    return ((head_dim % 32U) == 0U && pad_elems > 0U) ? (head_dim + pad_elems) : head_dim;
}

// Select Single/Dual/Quad V-panel sharing plan for causal+SWA prefill or verify B>=8.
STRIX_ASPV_HD VPanelSharePlan select_v_panel_share_plan(
    std::uint32_t seq_q,
    std::uint32_t head_dim,
    std::uint32_t q_frag_m,
    std::uint32_t tile_n,
    std::uint32_t elem_bytes,
    std::uint32_t smem_budget_bytes,
    std::uint32_t stages = 2U,
    bool is_verify_batch = false) noexcept {
    VPanelSharePlan plan{};
    plan.q_frag_m = q_frag_m;
    plan.tile_n = tile_n;
    plan.head_dim = head_dim;
    plan.elem_bytes = elem_bytes;
    plan.stages = (stages == 0U) ? 1U : stages;
    plan.v_panel_stride_elems = pad_v_stride(head_dim, elem_bytes);
    plan.v_panel_bytes = tile_n * plan.v_panel_stride_elems * elem_bytes;
    plan.total_v_smem_bytes = plan.v_panel_bytes * plan.stages;

    // If staged V alone exceeds SMEM budget, drop to single-stage unshared fallback.
    if (plan.total_v_smem_bytes > smem_budget_bytes) {
        plan.stages = 1U;
        plan.total_v_smem_bytes = plan.v_panel_bytes;
    }

    // Prefer Quad (4x) for large prefill or verify B >= 8 when sequence covers 4 Q fragments.
    // Otherwise Dual (2x) when sequence covers 2 Q fragments; Single (1x) as fallback.
    const bool allow_quad =
        (seq_q >= q_frag_m * 4U) || (is_verify_batch && seq_q >= 8U);
    const bool allow_dual =
        (seq_q >= q_frag_m * 2U) || (is_verify_batch && seq_q >= 4U);

    if (allow_quad && plan.total_v_smem_bytes <= smem_budget_bytes) {
        plan.mode = VPanelShareMode::Quad;
        plan.q_frags_per_v = 4U;
    } else if (allow_dual && plan.total_v_smem_bytes <= smem_budget_bytes) {
        plan.mode = VPanelShareMode::Dual;
        plan.q_frags_per_v = 2U;
    } else {
        plan.mode = VPanelShareMode::Single;
        plan.q_frags_per_v = 1U;
    }

    plan.effective_q_tile_m = q_frag_m * plan.q_frags_per_v;
    plan.v_smem_traffic_factor = plan.q_frags_per_v;
    return plan;
}

STRIX_ASPV_HD bool finite(float x) noexcept {
    return (f32_to_bits(x) & 0x7f800000U) != 0x7f800000U;
}

STRIX_ASPV_HD bool can_skip_alpha(float m_max, float score) noexcept {
    return finite(m_max) && finite(score) && lane_is_alpha_one_skip(m_max, score);
}
}  // namespace strix::attn_core::alpha_skip_pv
