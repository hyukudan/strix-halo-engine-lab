// MiniMax H3 dense non-causal flash attention, head dim 128 (gfx1151, wave32, bf16 WMMA 16x16x16 -> fp32).
// Contract: attn_ref.hpp (arithmetic), attn.hpp (layouts). Design notes: one work-group = 256 (default, 16 waves) or 128
// (8 waves) query rows of one head, 16 rows per wave, 64-key steps; the grid runs row tiles fastest so the resident
// work-groups stream one head's K/V together (L2 serves the re-reads).
//
// Transposed products keep the softmax lane-local:
//   S^T = K Q^T  (A = K tile from LDS, B = Q^T in registers)   C lane l: query l % 16, keys 8 (l / 16) + e
//   O^T = V^T P^T (A = V^T tile from LDS, B = P^T in registers) C lane l: query l % 16, dims 8 (l / 16) + e
// The A operands read their 16 rows in the order 8 (m & 1) + (m >> 1), which makes each lane's 8 C values 8
// consecutive keys (dims) of one query. P^T (B: lane = query, 16 keys) is assembled from the packed bf16 P of the
// two half-waves with ds_swizzle broadcasts.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "h3/attn/flash.hpp"
#include "strix/hip_check.hpp"

#include <hip/hip_runtime.h>
#include "strix/env_flags.hpp"

#include <cstdlib>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace strix::h3::attn {
namespace {

using flash::f4;
using flash::normalise;
using flash::slot_weight;
using flash::store_out8;

struct Args {
    Queries q;
    KeyBlock blocks[kMaxBlocksPerLaunch];
    Partials p;
    unsigned slot0;
    Output out;
    unsigned nz;     // key blocks of this launch (persistent schedule)
    unsigned tile0;  // starting query tile for tail-pooled launches (0 otherwise)
};

struct DenseTiles {
    unsigned index = 0, count = 0;
    __device__ void begin(const Args&, unsigned, unsigned, unsigned keys) { count = (keys + 63U) / 64U; }
    __device__ int next() { return index < count ? static_cast<int>(index++) : -1; }
    __device__ void finish(const Args&) const {}
};

template <unsigned D, bool Fused, unsigned Ablate = 0, unsigned W = 8, bool Early = false, bool Persistent = false, bool PP = false,
          unsigned Tune = 0>
__global__ __launch_bounds__(32 * W) void flash_kernel(Args a) {
    flash::run<D, Fused, Ablate, W, Early, Persistent, PP, Tune, DenseTiles, Args, true>(a);
}

// One thread per (row, head, 8 dims); slots merged in index order.
__global__ __launch_bounds__(256) void merge_kernel(Partials p, unsigned nslots, Output out) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * 256U + threadIdx.x;
    const unsigned groups = p.dim / 8U;
    const std::uint64_t total = static_cast<std::uint64_t>(p.rows) * p.heads * groups;
    if (idx >= total) return;
    const unsigned g = static_cast<unsigned>(idx % groups);
    const std::uint64_t rh = idx / groups;
    const unsigned head = static_cast<unsigned>(rh % p.heads), row = static_cast<unsigned>(rh / p.heads);
    const std::uint64_t slot_stride = static_cast<std::uint64_t>(p.heads) * p.rows, pr0 = static_cast<std::uint64_t>(head) * p.rows + row;
    float M = p.ml[2U * pr0];
    for (unsigned b = 1; b < nslots; ++b) M = __builtin_fmaxf(M, p.ml[2U * (pr0 + b * slot_stride)]);
    float O[8], L = 0.0F;
    for (unsigned b = 0; b < nslots; ++b) {
        const std::uint64_t pr = pr0 + b * slot_stride;
        const float eb = slot_weight(p.ml[2U * pr], M), lb = p.ml[2U * pr + 1U] * eb;
        const float* op = p.o + pr * p.dim + 8U * g;
        const f4 lo = *reinterpret_cast<const f4*>(op), hi = *reinterpret_cast<const f4*>(op + 4);
        const float ov[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        if (b == 0) {
            L = lb;
#pragma unroll
            for (unsigned e = 0; e < 8; ++e) O[e] = ov[e] * eb;
        } else {
            L = L + lb;
#pragma unroll
            for (unsigned e = 0; e < 8; ++e) {
                const float t = ov[e] * eb;
                O[e] = O[e] + t;
            }
        }
    }
    float v[8];
#pragma unroll
    for (unsigned e = 0; e < 8; ++e) v[e] = normalise(O[e], L);
    store_out8(out, static_cast<std::uint64_t>(row) * out.out_rs + head * p.dim + 8U * g, v);
}

// 32 keys x 32 dims per block through LDS.
__global__ __launch_bounds__(256) void transpose_kernel(const std::uint16_t* v, std::uint64_t v_hs, std::uint64_t v_rs, unsigned keys,
                                                        std::uint16_t* vt, std::uint64_t vt_hs, std::uint64_t vt_ds) {
    __shared__ std::uint16_t tile[32][33];
    const unsigned tx = threadIdx.x & 31U, ty = threadIdx.x >> 5U;
    const unsigned j0 = blockIdx.x * 32U, d0 = blockIdx.y * 32U, head = blockIdx.z;
    for (unsigned i = ty; i < 32U; i += 8U) {
        const unsigned j = j0 + i;
        tile[i][tx] = j < keys ? v[head * v_hs + j * v_rs + d0 + tx] : static_cast<std::uint16_t>(0);
    }
    core::lds_barrier();
    for (unsigned i = ty; i < 32U; i += 8U) {
        const unsigned j = j0 + tx;
        if (j < keys) vt[head * vt_hs + (d0 + i) * vt_ds + j] = tile[tx][i];
    }
}

// Strict environment switches (strix::env_choice): unset -> default; otherwise the value must be exactly one of the
// documented decimal strings, else std::invalid_argument at first use (before anything is enqueued).
// STRIX_H3_ATTN_WAVES: 16 = 256-row query tiles (default), 8 = 128-row tiles.
unsigned g_waves = 0;  // 0: from the environment
int g_early = -1;      // -1: from the environment (default on; STRIX_H3_ATTN_EARLY=0 restores the late schedule)
bool early_loads() {
    static const bool env = strix::env_choice("STRIX_H3_ATTN_EARLY", 1, {"0", "1"}) == 1;
    return g_early < 0 ? env : g_early == 1;
}
unsigned waves_per_wg() {
    static const unsigned env = strix::env_choice("STRIX_H3_ATTN_WAVES", 1, {"8", "16"}) == 1 ? 16U : 8U;
    return g_waves ? g_waves : env;
}
int g_persist = -1;  // -1: from the environment (STRIX_H3_ATTN_PERSIST=1)
bool persistent() {
    static const bool env = strix::env_choice("STRIX_H3_ATTN_PERSIST", 0, {"0", "1"}) == 1;
    return g_persist < 0 ? env : g_persist == 1;
}
template <class K> unsigned resident_groups(K kernel, unsigned threads) {
    int per = 0, dev = 0;
    hipDeviceProp_t prop;
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, kernel, static_cast<int>(threads), 0) != hipSuccess || per < 1)
        return 0;
    return static_cast<unsigned>(per) * static_cast<unsigned>(prop.multiProcessorCount);
}
int g_pingpong = -1;  // -1: from the environment (STRIX_H3_ATTN_PINGPONG=1)
bool pingpong() {
    static const bool env = strix::env_choice("STRIX_H3_ATTN_PINGPONG", 0, {"0", "1"}) == 1;
    return g_pingpong < 0 ? env : g_pingpong == 1;
}
template <unsigned D, bool Fused, bool Early, unsigned W, bool PP> void launch_flash_wp(const Args& a, unsigned nblocks, hipStream_t s) {
    const unsigned rows_wg = 16U * W, items = (a.q.rows + rows_wg - 1U) / rows_wg * a.q.heads * nblocks;
    if (persistent()) {
        static const unsigned groups = resident_groups(flash_kernel<D, Fused, 0, W, Early, true, PP>, 32U * W);
        if (groups) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<D, Fused, 0, W, Early, true, PP>), dim3(groups < items ? groups : items), dim3(32U * W), 0, s, a);
            return;
        }
    }
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<D, Fused, 0, W, Early, false, PP>), dim3((a.q.rows + rows_wg - 1U) / rows_wg, a.q.heads, nblocks), dim3(32U * W), 0, s, a);
}
int g_tune = -1;  // -1: from the environment (STRIX_H3_ATTN_TUNE = bit mask, default 0)
unsigned tune() {
    static const unsigned env = static_cast<unsigned>(strix::env_choice("STRIX_H3_ATTN_TUNE", 0, {"0", "1", "2", "3", "4"}));
    return g_tune < 0 ? env : static_cast<unsigned>(g_tune);
}
template <unsigned D, bool Fused, bool Early, unsigned W> void launch_flash_ww(const Args& a, unsigned nblocks, hipStream_t s) {
    // tuned variants exist for the early-load grid single-buffer schedule at 8 or 16 waves
    if (Early && !pingpong() && !persistent() && tune() != 0U) {
        const dim3 grid((a.q.rows + 16U * W - 1U) / (16U * W), a.q.heads, nblocks), threads(32U * W);
        switch (tune()) {
            case 1: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<D, Fused, 0, W, true, false, false, 1>), grid, threads, 0, s, a); return;
            case 2: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<D, Fused, 0, W, true, false, false, 2>), grid, threads, 0, s, a); return;
            case 3: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<D, Fused, 0, W, true, false, false, 3>), grid, threads, 0, s, a); return;
            default: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<D, Fused, 0, W, true, false, false, 4>), grid, threads, 0, s, a); return;
        }
    }
    // ping-pong has its own load timing (the Early flag is irrelevant there): one instantiation per (W, persistent)
    if (pingpong()) launch_flash_wp<D, Fused, true, W, true>(a, nblocks, s);
    else launch_flash_wp<D, Fused, Early, W, false>(a, nblocks, s);
}
template <unsigned D, bool Fused, bool Early> void launch_flash_w(const Args& a, unsigned nblocks, hipStream_t s) {
    if (waves_per_wg() == 16U) launch_flash_ww<D, Fused, Early, 16>(a, nblocks, s);
    else launch_flash_ww<D, Fused, Early, 8>(a, nblocks, s);
}
template <unsigned D, bool Fused> void launch_flash(const Args& a, unsigned nblocks, hipStream_t s) {
    if (early_loads()) launch_flash_w<D, Fused, true>(a, nblocks, s);
    else launch_flash_w<D, Fused, false>(a, nblocks, s);
}

// STRIX_H3_ATTN_TAIL_POOL: default 1 = split head-split launches into full wave-aligned per-head launches plus one
// pooled launch of the leftover tail tiles across all heads (same kernel body and arithmetic, bitwise exact; 0 opt-out).
int g_tail_pool = -1;
unsigned g_tail_wave_override = 0;
bool tail_pool() {
    static const bool env = strix::env_choice("STRIX_H3_ATTN_TAIL_POOL", 1, {"0", "1"}) == 1;
    return g_tail_pool < 0 ? env : g_tail_pool == 1;
}
template <unsigned D, bool Fused, bool Early, unsigned W, bool PP>
unsigned tail_wave_groups_k() {
    static const unsigned groups = resident_groups(flash_kernel<D, Fused, 0, W, Early, false, PP>, 32U * W);
    return groups;
}
template <unsigned D, bool Fused> unsigned tail_wave_groups() {
    if (g_tail_wave_override > 0U) return g_tail_wave_override;
    if (waves_per_wg() == 16U) {
        if (pingpong()) return tail_wave_groups_k<D, Fused, true, 16, true>();
        return early_loads() ? tail_wave_groups_k<D, Fused, true, 16, false>() : tail_wave_groups_k<D, Fused, false, 16, false>();
    }
    if (pingpong()) return tail_wave_groups_k<D, Fused, true, 8, true>();
    return early_loads() ? tail_wave_groups_k<D, Fused, true, 8, false>() : tail_wave_groups_k<D, Fused, false, 8, false>();
}
template <unsigned D, bool Fused, bool Early, unsigned W, bool PP>
void launch_flash_grid_wp(const Args& a, unsigned grid_x, hipStream_t s) {
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<D, Fused, 0, W, Early, false, PP>), dim3(grid_x, a.q.heads, 1), dim3(32U * W), 0, s, a);
}
template <unsigned D, bool Fused, bool Early, unsigned W>
void launch_flash_grid_ww(const Args& a, unsigned grid_x, hipStream_t s) {
    if (Early && !pingpong() && tune() != 0U) {
        const dim3 grid(grid_x, a.q.heads, 1), threads(32U * W);
        switch (tune()) {
            case 1: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<D, Fused, 0, W, true, false, false, 1>), grid, threads, 0, s, a); return;
            case 2: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<D, Fused, 0, W, true, false, false, 2>), grid, threads, 0, s, a); return;
            case 3: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<D, Fused, 0, W, true, false, false, 3>), grid, threads, 0, s, a); return;
            default: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<D, Fused, 0, W, true, false, false, 4>), grid, threads, 0, s, a); return;
        }
    }
    if (pingpong()) launch_flash_grid_wp<D, Fused, true, W, true>(a, grid_x, s);
    else launch_flash_grid_wp<D, Fused, Early, W, false>(a, grid_x, s);
}
template <unsigned D, bool Fused, bool Early>
void launch_flash_grid_w(const Args& a, unsigned grid_x, hipStream_t s) {
    if (waves_per_wg() == 16U) launch_flash_grid_ww<D, Fused, Early, 16>(a, grid_x, s);
    else launch_flash_grid_ww<D, Fused, Early, 8>(a, grid_x, s);
}
template <unsigned D, bool Fused>
void launch_flash_grid(const Args& a, unsigned grid_x, hipStream_t s) {
    if (early_loads()) launch_flash_grid_w<D, Fused, true>(a, grid_x, s);
    else launch_flash_grid_w<D, Fused, false>(a, grid_x, s);
}

void check(hipError_t e, const char* what) {
    ::strix::hip_check_prefixed("h3 attn ", e, what);
}
bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U; }
// Head dims qualified against a host reference: 128 only (the D64 kernels are built but rejected until a
// D-generic reference and tests exist).
bool qualified_dim(unsigned dim) { return dim == 128U; }
void validate(const Queries& q, const KeyBlock& b) {
    if (!qualified_dim(q.dim) || !q.q || !q.heads || !q.rows || !aligned16(q.q) || q.q_hs % 8U || q.q_rs % 8U) throw std::invalid_argument("h3 attn: queries");
    if (b.keys && (!b.k || !b.vt || !aligned16(b.k) || !aligned16(b.vt) || b.k_hs % 8U || b.k_rs % 8U || b.vt_hs % 8U || b.vt_ds % 8U ||
                   b.vt_ds < (b.keys + 7ULL) / 8ULL * 8ULL))
        throw std::invalid_argument("h3 attn: key block layout");
}

}  // namespace

void set_waves_per_wg(unsigned waves) { g_waves = waves == 16U || waves == 8U ? waves : 0U; }
unsigned waves_per_wg_resolved() { return waves_per_wg(); }
void set_early_loads(int early) { g_early = early < 0 ? -1 : early ? 1 : 0; }
void set_persistent(int on) { g_persist = on < 0 ? -1 : on ? 1 : 0; }
void set_pingpong(int on) { g_pingpong = on < 0 ? -1 : on ? 1 : 0; }
void set_tune(int mask) { g_tune = mask < 0 || mask > 4 ? -1 : mask; }

// Head split (scheduling only, same bits): a launch whose key block holds more than kHeadSplitKeys keys (> 12 MiB of
// K/V per head at D128) is issued as one launch per (block, head). With all heads in one grid, the resident
// work-groups straddle two heads at every head transition, and two heads' K/V no longer fit the 32 MB last-level
// cache (fused 37910^2 measured 19.5 TF in one launch vs 34.0 TF as 56 one-head launches).
constexpr unsigned kHeadSplitKeys = 8192;
static int g_head_split = -2;  // -2: environment (STRIX_H3_ATTN_HEAD_SPLIT=0/1; unset = automatic), -1 automatic, 0 off, 1 on
static bool head_split(const KeyBlock* blocks, unsigned nblocks) {
    static const int env = [] {
        const std::size_t i = strix::env_choice("STRIX_H3_ATTN_HEAD_SPLIT", 2, {"0", "1"});  // 2 = unset = automatic
        return i == 2U ? -1 : static_cast<int>(i);
    }();
    const int mode = g_head_split == -2 ? env : g_head_split;
    if (mode >= 0) return mode == 1;
    for (unsigned b = 0; b < nblocks; ++b)
        if (blocks[b].keys > kHeadSplitKeys) return true;
    return false;
}
void set_head_split(int mode) { g_head_split = mode < -1 ? -2 : mode > 1 ? 1 : mode; }
void set_tail_pool(int on) { g_tail_pool = on < 0 ? -1 : on ? 1 : 0; }
void set_tail_wave_override(unsigned groups) { g_tail_wave_override = groups; }

void launch_partials(const Queries& q, const KeyBlock* blocks, unsigned nblocks, const Partials& p, unsigned slot0, void* stream) {
    if (!nblocks || nblocks > kMaxBlocksPerLaunch || p.rows != q.rows || p.heads != q.heads || p.dim != q.dim || !p.o || !p.ml ||
        !aligned16(p.o) || (reinterpret_cast<std::uintptr_t>(p.ml) & 7U))
        throw std::invalid_argument("h3 attn: partials");
    for (unsigned b = 0; b < nblocks; ++b) validate(q, blocks[b]);
    const auto s = static_cast<hipStream_t>(stream);
    if (q.heads > 1U && head_split(blocks, nblocks)) {
        if (tail_pool() && !persistent()) {
            const unsigned rows_wg = 16U * waves_per_wg();
            const unsigned q_tiles = (q.rows + rows_wg - 1U) / rows_wg;
            const unsigned wave_groups = tail_wave_groups<128, false>();
            const unsigned full_tiles = wave_groups > 0U ? (q_tiles / wave_groups) * wave_groups : 0U;
            const unsigned tail_tiles = q_tiles - full_tiles;
            if (full_tiles > 0U) {
                for (unsigned b = 0; b < nblocks; ++b) {
                    for (unsigned h = 0; h < q.heads; ++h) {
                        Args a{};
                        a.q = q;
                        a.q.q += h * q.q_hs;
                        a.q.heads = 1;
                        a.blocks[0] = blocks[b];
                        a.blocks[0].k += h * blocks[b].k_hs;
                        a.blocks[0].vt += h * blocks[b].vt_hs;
                        const std::size_t pr = (std::size_t(slot0 + b) * p.heads + h) * p.rows;
                        a.p = Partials{p.o + pr * p.dim, p.ml + 2U * pr, p.rows, 1, p.dim, p.bound_rows};
                        a.slot0 = 0;
                        a.nz = 1;
                        a.tile0 = 0;
                        launch_flash_grid<128, false>(a, full_tiles, s);
                    }
                    if (tail_tiles > 0U) {
                        Args a{};
                        a.q = q;
                        a.blocks[0] = blocks[b];
                        a.p = p;
                        a.slot0 = slot0 + b;
                        a.nz = 1;
                        a.tile0 = full_tiles;
                        launch_flash_grid<128, false>(a, tail_tiles, s);
                    }
                }
                check(hipGetLastError(), "partials launch (head split + tail pool)");
                return;
            }
        }
        for (unsigned b = 0; b < nblocks; ++b)
            for (unsigned h = 0; h < q.heads; ++h) {
                Args a{};
                a.q = q;
                a.q.q += h * q.q_hs;
                a.q.heads = 1;
                a.blocks[0] = blocks[b];
                a.blocks[0].k += h * blocks[b].k_hs;
                a.blocks[0].vt += h * blocks[b].vt_hs;
                const std::size_t pr = (std::size_t(slot0 + b) * p.heads + h) * p.rows;
                a.p = Partials{p.o + pr * p.dim, p.ml + 2U * pr, p.rows, 1, p.dim, p.bound_rows};
                a.slot0 = 0;
                a.nz = 1;
                launch_flash<128, false>(a, 1, s);
            }
        check(hipGetLastError(), "partials launch (head split)");
        return;
    }
    Args a{};
    a.q = q;
    for (unsigned b = 0; b < nblocks; ++b) a.blocks[b] = blocks[b];
    a.p = p;
    a.slot0 = slot0;
    a.nz = nblocks;
    launch_flash<128, false>(a, nblocks, s);  // dim 128 only (validated); D64 not instantiated
    check(hipGetLastError(), "partials launch");
}

void launch_partials_ablate(const Queries& q, const KeyBlock* blocks, unsigned nblocks, const Partials& p, unsigned ablate, void* stream) {
    Args a{};
    a.q = q;
    for (unsigned b = 0; b < nblocks; ++b) { validate(q, blocks[b]); a.blocks[b] = blocks[b]; }
    a.p = p;
    a.nz = nblocks;
    const dim3 grid((q.rows + 127U) / 128U, q.heads, nblocks), threads(256);
    const auto s = static_cast<hipStream_t>(stream);
    switch (ablate) {
        case 1: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<128, false, 1>), grid, threads, 0, s, a); break;
        case 2: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<128, false, 2>), grid, threads, 0, s, a); break;
        case 3: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<128, false, 3>), grid, threads, 0, s, a); break;
        case 4: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<128, false, 4>), grid, threads, 0, s, a); break;
        case 7: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<128, false, 7>), grid, threads, 0, s, a); break;
        case 11: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_kernel<128, false, 11>), grid, threads, 0, s, a); break;
        default: throw std::invalid_argument("h3 attn: ablation");
    }
    check(hipGetLastError(), "ablation launch");
}

void launch_fused_single(const Queries& q, const KeyBlock& block, const Output& out, void* stream) {
    validate(q, block);
    if (!block.keys || !out.out || !aligned16(out.out) || out.out_rs % 8U || out.out_rs < std::uint64_t(q.heads) * q.dim ||
        (out.out_f32 && !aligned16(out.out_f32)))
        throw std::invalid_argument("h3 attn: fused output");
    const auto s = static_cast<hipStream_t>(stream);
    const bool split = q.heads > 1U && head_split(&block, 1);
    if (split && tail_pool() && !persistent()) {
        const unsigned rows_wg = 16U * waves_per_wg();
        const unsigned q_tiles = (q.rows + rows_wg - 1U) / rows_wg;
        const unsigned wave_groups = tail_wave_groups<128, true>();
        const unsigned full_tiles = wave_groups > 0U ? (q_tiles / wave_groups) * wave_groups : 0U;
        const unsigned tail_tiles = q_tiles - full_tiles;
        if (full_tiles > 0U) {
            for (unsigned h = 0; h < q.heads; ++h) {
                Args a{};
                a.q = q;
                a.q.q += h * q.q_hs;
                a.q.heads = 1;
                a.blocks[0] = block;
                a.blocks[0].k += h * block.k_hs;
                a.blocks[0].vt += h * block.vt_hs;
                a.out = out;
                a.out.out += h * q.dim;
                if (a.out.out_f32) a.out.out_f32 += h * q.dim;
                a.nz = 1;
                a.tile0 = 0;
                launch_flash_grid<128, true>(a, full_tiles, s);
            }
            if (tail_tiles > 0U) {
                Args a{};
                a.q = q;
                a.blocks[0] = block;
                a.out = out;
                a.nz = 1;
                a.tile0 = full_tiles;
                launch_flash_grid<128, true>(a, tail_tiles, s);
            }
            check(hipGetLastError(), "fused launch (head split + tail pool)");
            return;
        }
    }
    for (unsigned h = 0; h < (split ? q.heads : 1U); ++h) {
        Args a{};
        a.q = q;
        a.blocks[0] = block;
        a.out = out;
        if (split) {
            a.q.q += h * q.q_hs;
            a.q.heads = 1;
            a.blocks[0].k += h * block.k_hs;
            a.blocks[0].vt += h * block.vt_hs;
            a.out.out += h * q.dim;
            if (a.out.out_f32) a.out.out_f32 += h * q.dim;
        }
        a.nz = 1;
        launch_flash<128, true>(a, 1, s);  // dim 128 only (validated)
    }
    check(hipGetLastError(), "fused launch");
}

void launch_merge(const Partials& p, unsigned nslots, const Output& out, void* stream) {
    if (!qualified_dim(p.dim) || !nslots || !p.o || !p.ml || !aligned16(p.o) || (reinterpret_cast<std::uintptr_t>(p.ml) & 7U) || !out.out ||
        !aligned16(out.out) || out.out_rs % 8U || out.out_rs < std::uint64_t(p.heads) * p.dim || (out.out_f32 && !aligned16(out.out_f32)))
        throw std::invalid_argument("h3 attn: merge");
    const std::uint64_t total = static_cast<std::uint64_t>(p.rows) * p.heads * (p.dim / 8U);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, merge_kernel, dim3(static_cast<unsigned>((total + 255U) / 256U)), dim3(256), 0, static_cast<hipStream_t>(stream), p, nslots, out);
    check(hipGetLastError(), "merge launch");
}

std::size_t attention_scratch_floats(std::uint32_t rows, std::uint32_t heads, std::uint32_t dim, std::uint32_t nblocks) {
    return std::size_t(nblocks) * heads * rows * (dim + 2U);
}

void attention(const AttentionCall& c, void* stream) {
    // Everything is validated before anything is enqueued.
    if (!qualified_dim(c.dim) || !c.heads || !c.rows || !c.cuts || !c.nblocks || c.nblocks > kMaxBlocksPerLaunch || c.cuts[0] != 0U ||
        c.cuts[c.nblocks] != c.keys)
        throw std::invalid_argument("h3 attn: call");
    const std::uint64_t width = std::uint64_t(c.heads) * c.dim, out_rs = c.out_rs ? c.out_rs : width;
    if (c.vt_pitch % 8U || c.vt_pitch < (std::uint64_t(c.keys) + 7U) / 8U * 8U)
        throw std::invalid_argument("h3 attn: vt_pitch must be a multiple of 8 and >= round8(keys)");
    if (!c.out || !aligned16(c.out) || out_rs % 8U || out_rs < width) throw std::invalid_argument("h3 attn: output (out_rs >= heads * dim)");
    if (!c.scratch || !aligned16(c.scratch)) throw std::invalid_argument("h3 attn: scratch (16-byte aligned)");
    const Queries q{c.q, c.dim, width, c.rows, c.heads, c.dim};
    KeyBlock blocks[kMaxBlocksPerLaunch];
    for (unsigned b = 0; b < c.nblocks; ++b) {
        const std::uint32_t j0 = c.cuts[b], j1 = c.cuts[b + 1];
        if (j1 < j0 || (b > 0 && j0 % 64U)) throw std::invalid_argument("h3 attn: cut table (cuts must be multiples of 64)");
        blocks[b] = KeyBlock{c.k + j0 * width, c.vt + j0, c.dim, width, std::uint64_t(c.dim) * c.vt_pitch, c.vt_pitch, j1 - j0};
    }
    float* o = c.scratch;
    float* ml = o + std::size_t(c.nblocks) * c.heads * c.rows * c.dim;
    const Partials p{o, ml, c.rows, c.heads, c.dim, c.bound_rows};
    for (unsigned b = 0; b < c.nblocks; ++b) validate(q, blocks[b]);
    launch_partials(q, blocks, c.nblocks, p, 0, stream);
    launch_merge(p, c.nblocks, Output{c.out, nullptr, out_rs}, stream);
}

void launch_transpose_v(const std::uint16_t* v, std::uint64_t v_hs, std::uint64_t v_rs, std::uint32_t keys, std::uint32_t heads,
                        std::uint16_t* vt, std::uint64_t vt_hs, std::uint64_t vt_ds, void* stream, std::uint32_t dim) {
    if (!keys) return;
    if (dim % 32U) throw std::invalid_argument("h3 attn: transpose dim");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, transpose_kernel, dim3((keys + 31U) / 32U, dim / 32U, heads), dim3(256), 0, static_cast<hipStream_t>(stream),
                       v, v_hs, v_rs, keys, vt, vt_hs, vt_ds);
    check(hipGetLastError(), "transpose launch");
}

}  // namespace strix::h3::attn
