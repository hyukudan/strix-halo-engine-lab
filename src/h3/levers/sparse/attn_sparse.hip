// H3 K1 sparse key iterator (h3-attn-sparse-thr-v1). Dense and sparse
// launches share every arithmetic operation through attn/flash.hpp.
#include "h3/attn/flash.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "h3/levers/sparse/attn_sparse.hpp"

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

namespace strix::h3::levers::sparse {
namespace {

using attn::KeyBlock;
using attn::kMaxBlocksPerLaunch;
using attn::Partials;
using attn::Queries;

constexpr unsigned kLutStage = 1024U;

struct Args {
    Queries q;
    KeyBlock blocks[kMaxBlocksPerLaunch];
    BlockLut luts[kMaxBlocksPerLaunch];
    Partials p;
    attn::Output out;
    unsigned slot0;
    unsigned* lut_errors;
    unsigned lut_heads;  // original head count when head-split launches one head at a time (0 = a.q.heads)
    unsigned lut_head;   // head index within lut_heads when head-split is active
};

// Uniform traversal. A list can be empty, shorter than the LDS stage
// or arbitrarily longer. Count and skip invalid entries as in the host walk.
template <unsigned Stage> struct LutTiles {
    const std::int32_t* entries = nullptr;
    int* staged = nullptr;
    unsigned base = 0, count = 0, index = 0, tile0 = 0, tiles = 0, bad = 0;
    int previous = -1;

    __device__ __forceinline__ void begin(const Args& a, unsigned z, unsigned list, unsigned keys) {
        __shared__ int cache[Stage];
        staged = cache;
        const BlockLut& lut = a.luts[z];
        entries = lut.entries;
        tile0 = lut.tile0;
        tiles = (keys + 63U) / 64U;
        const unsigned heads = a.lut_heads ? a.lut_heads : a.q.heads;
        const unsigned list_idx = (list / a.q.heads) * heads + a.lut_head + (list % a.q.heads);
        base = lut.offsets[list_idx];
        const unsigned end = lut.offsets[list_idx + 1U];
        if (end < base || (end != base && !entries)) ++bad;
        else count = end - base;
        for (unsigned i = threadIdx.x; i < count && i < Stage; i += 256U) staged[i] = entries[base + i];
        core::lds_barrier();
    }
    __device__ __forceinline__ int next() {
        while (index < count) {
            const unsigned i = index++;
            const int j = __builtin_amdgcn_readfirstlane(i < Stage ? staged[i] : entries[base + i]);
            const unsigned local = static_cast<unsigned>(j) - tile0;
            if (j >= 0 && local < tiles && static_cast<int>(local) > previous) {
                previous = static_cast<int>(local);
                return previous;
            }
            ++bad;
        }
        return -1;
    }
    __device__ __forceinline__ void finish(const Args& a) const {
        if (bad && threadIdx.x == 0U && a.lut_errors) atomicAdd(a.lut_errors, bad);
    }
};

template <unsigned Stage, bool Fused = false>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6))) void sparse_flash_kernel(Args a) {
    attn::flash::run<128U, Fused, 0U, 8U, true, false, false, 0U, LutTiles<Stage>>(a);
}

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U; }

// Per-head launch matches dense attn.hip: identical tile walk, accumulation order and bits.
// Default 1 (exact bit-identical); set STRIX_H3_SPARSE_HEAD_SPLIT=0 to restore single-grid multi-head launch.
bool sparse_head_split() {
    static const bool on = [] {
        const char* v = strix::envcfg::lookup_unrecorded("STRIX_H3_SPARSE_HEAD_SPLIT");
        if (!v || !*v) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        throw std::invalid_argument(std::string("STRIX_H3_SPARSE_HEAD_SPLIT=") + v + ": expected 0 or 1");
    }();
    return on;
}

}  // namespace

static void launch_sparse_partials_stage(const Queries& q, const KeyBlock* blocks, const BlockLut* luts, unsigned nblocks, const Partials& p, unsigned slot0,
                                  unsigned* lut_errors, void* stream, unsigned stage, unsigned first_row) {
    if (!nblocks || nblocks > kMaxBlocksPerLaunch || q.dim != 128U || !q.q || !q.rows || !q.heads || !aligned16(q.q) || q.q_hs % 8U || q.q_rs % 8U ||
        p.rows != q.rows || p.heads != q.heads || p.dim != q.dim || !p.o || !p.ml || !aligned16(p.o) || (reinterpret_cast<std::uintptr_t>(p.ml) & 7U))
        throw std::invalid_argument("h3 sparse attn: queries / partials");
    if (first_row > q.rows || (first_row < q.rows && first_row % 128U))
        throw std::invalid_argument("h3 sparse attn: prefix must end on a query tile");
    Args a{};
    a.q = q;
    for (unsigned b = 0; b < nblocks; ++b) {
        const KeyBlock& kb = blocks[b];
        if (kb.keys && (!kb.k || !kb.vt || !aligned16(kb.k) || !aligned16(kb.vt) || kb.k_hs % 8U || kb.k_rs % 8U || kb.vt_hs % 8U || kb.vt_ds % 8U ||
                        kb.vt_ds < (kb.keys + 7ULL) / 8ULL * 8ULL))
            throw std::invalid_argument("h3 sparse attn: key block layout");
        if (!luts[b].entries && !luts[b].offsets) throw std::invalid_argument("h3 sparse attn: missing LUT");
        if (!luts[b].offsets) throw std::invalid_argument("h3 sparse attn: missing LUT offsets");
        a.blocks[b] = kb;
        a.luts[b] = luts[b];
    }
    a.p = p;
    a.slot0 = slot0;
    a.lut_errors = lut_errors;
    if (first_row == q.rows) return;
    a.q.q += first_row * q.q_rs;
    a.q.rows -= first_row;
    a.p.o += std::uint64_t{first_row} * p.dim;
    a.p.ml += std::uint64_t{first_row} * 2U;
    for (unsigned b = 0; b < nblocks; ++b)
        a.luts[b].offsets += std::uint64_t{first_row / 128U} * q.heads;
    const auto s = static_cast<hipStream_t>(stream);
    static_cast<void>(hipGetLastError());
    if (q.heads > 1U && sparse_head_split()) {
        const Args base = a;
        const dim3 grid((base.q.rows + 127U) / 128U, 1U, 1U);
        for (unsigned b = 0; b < nblocks; ++b) {
            for (unsigned h = 0; h < q.heads; ++h) {
                Args ha{};
                ha.q = base.q;
                ha.q.q += h * q.q_hs;
                ha.q.heads = 1U;
                ha.blocks[0] = base.blocks[b];
                ha.blocks[0].k += h * base.blocks[b].k_hs;
                ha.blocks[0].vt += h * base.blocks[b].vt_hs;
                ha.luts[0] = base.luts[b];
                const std::size_t pr = (std::size_t(slot0 + b) * p.heads + h) * p.rows;
                ha.p = Partials{base.p.o + pr * p.dim, base.p.ml + 2U * pr, p.rows, 1U, p.dim, p.bound_rows};
                ha.slot0 = 0U;
                ha.lut_errors = lut_errors;
                ha.lut_heads = q.heads;
                ha.lut_head = h;
                if (stage == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, sparse_flash_kernel<4U>, grid, dim3(256), 0, s, ha);
                else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, sparse_flash_kernel<kLutStage>, grid, dim3(256), 0, s, ha);
            }
        }
    } else {
        const dim3 grid((a.q.rows + 127U) / 128U, q.heads, nblocks);
        if (stage == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, sparse_flash_kernel<4U>, grid, dim3(256), 0, s, a);
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, sparse_flash_kernel<kLutStage>, grid, dim3(256), 0, s, a);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(std::string("h3 sparse attn: launch: ") + hipGetErrorString(e));
}

void launch_sparse_partials(const Queries& q, const KeyBlock* blocks, const BlockLut* luts, unsigned nblocks, const Partials& p, unsigned slot0,
                            unsigned* lut_errors, void* stream, unsigned first_row) {
    launch_sparse_partials_stage(q, blocks, luts, nblocks, p, slot0, lut_errors, stream, kLutStage, first_row);
}
void launch_sparse_fused(const Queries& q, const KeyBlock& block, const BlockLut& lut, const attn::Output& out,
                         unsigned* lut_errors, void* stream) {
    if (q.dim != 128U || !q.q || !q.rows || !q.heads || !aligned16(q.q) || q.q_hs % 8U || q.q_rs % 8U)
        throw std::invalid_argument("h3 sparse attn: fused queries");
    if (!block.keys || !block.k || !block.vt || !aligned16(block.k) || !aligned16(block.vt) || block.k_hs % 8U || block.k_rs % 8U ||
        block.vt_hs % 8U || block.vt_ds % 8U || block.vt_ds < (block.keys + 7ULL) / 8ULL * 8ULL)
        throw std::invalid_argument("h3 sparse attn: fused key block layout");
    if (!lut.offsets) throw std::invalid_argument("h3 sparse attn: fused missing LUT offsets");
    if (!out.out || !aligned16(out.out) || out.out_rs % 8U || out.out_rs < std::uint64_t(q.heads) * q.dim ||
        (out.out_f32 && !aligned16(out.out_f32)))
        throw std::invalid_argument("h3 sparse attn: fused output");
    Args a{};
    a.q = q;
    a.blocks[0] = block;
    a.luts[0] = lut;
    a.out = out;
    a.lut_errors = lut_errors;
    const auto s = static_cast<hipStream_t>(stream);
    static_cast<void>(hipGetLastError());
    const bool split = q.heads > 1U && sparse_head_split();
    const dim3 grid((q.rows + 127U) / 128U, split ? 1U : q.heads, 1U);
    for (unsigned h = 0; h < (split ? q.heads : 1U); ++h) {
        Args ha = a;
        if (split) {
            ha.q.q += h * q.q_hs;
            ha.q.heads = 1U;
            ha.blocks[0].k += h * block.k_hs;
            ha.blocks[0].vt += h * block.vt_hs;
            ha.out.out += h * q.dim;
            if (ha.out.out_f32) ha.out.out_f32 += h * q.dim;
            ha.lut_heads = q.heads;
            ha.lut_head = h;
        }
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (sparse_flash_kernel<kLutStage, true>), grid, dim3(256), 0, s, ha);
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(std::string("h3 sparse attn: fused launch: ") + hipGetErrorString(e));
}
void launch_sparse_partials_small_stage_for_test(const Queries& q, const KeyBlock* blocks, const BlockLut* luts, unsigned nblocks, const Partials& p,
                                                 unsigned slot0, unsigned* lut_errors, void* stream) {
    launch_sparse_partials_stage(q, blocks, luts, nblocks, p, slot0, lut_errors, stream, 4U, 0U);
}

}  // namespace strix::h3::levers::sparse
