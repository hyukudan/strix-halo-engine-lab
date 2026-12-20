// H3 K1 sparse key iterator (h3-attn-sparse-thr-v1). Dense and sparse
// launches share every arithmetic operation through attn/flash.hpp.
#include "h3/attn/flash.hpp"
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
        base = lut.offsets[list];
        const unsigned end = lut.offsets[list + 1U];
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
    const dim3 grid((a.q.rows + 127U) / 128U, q.heads, nblocks);
    if (stage == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, sparse_flash_kernel<4U>, grid, dim3(256), 0, s, a);
    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, sparse_flash_kernel<kLutStage>, grid, dim3(256), 0, s, a);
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
    const dim3 grid((q.rows + 127U) / 128U, q.heads, 1U);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (sparse_flash_kernel<kLutStage, true>), grid, dim3(256), 0, s, a);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) throw std::runtime_error(std::string("h3 sparse attn: fused launch: ") + hipGetErrorString(e));
}
void launch_sparse_partials_small_stage_for_test(const Queries& q, const KeyBlock* blocks, const BlockLut* luts, unsigned nblocks, const Partials& p,
                                                 unsigned slot0, unsigned* lut_errors, void* stream) {
    launch_sparse_partials_stage(q, blocks, luts, nblocks, p, slot0, lut_errors, stream, 4U, 0U);
}

}  // namespace strix::h3::levers::sparse
