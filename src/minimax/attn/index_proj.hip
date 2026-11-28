#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/hip_check.hpp"
#include "minimax/engine/route_identity.hpp"
// minimax-m3 index projections in one launch, exact dense_t order (src/minimax/attn/index_proj.hpp).
#include "index_proj.hpp"
#include "core/fma_rows_chunked.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strix::minimax::attn {
namespace {

namespace packed = strix::core::fma_rows_chunked;
namespace tall = strix::core::f16_dense_tall;
using packed::kLdsWaves;
using packed::kTokPerWave;
using packed::kWaves;
constexpr unsigned kWmmaTiles = kProjOut / 16U;
static_assert(kFastTilesRows == tall::kX16Rows);

using strix::hip_check;

template <unsigned D> void launch_decode(const IndexProjView& v, unsigned rpw, hipStream_t stream) {
    const unsigned blocks = (kProjOut - v.first_out) / 32;  // first_out = kProjQ: the 4 index-key blocks only
    if (rpw == 2 && v.rows > 2) {  // row split: pairs of rows per wave
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 2, D>), dim3(blocks, (v.rows + 1) / 2), dim3(32), 0, stream, v);
        return;
    }
    const dim3 grid(blocks);
    switch (v.rows) {
    case 1: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 1, D>), grid, dim3(32), 0, stream, v); break;
    case 2: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 2, D>), grid, dim3(32), 0, stream, v); break;
    case 3: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 3, D>), grid, dim3(32), 0, stream, v); break;
    case 4: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 4, D>), grid, dim3(32), 0, stream, v); break;
    case 5: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 5, D>), grid, dim3(32), 0, stream, v); break;
    case 6: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 6, D>), grid, dim3(32), 0, stream, v); break;
    case 7: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 7, D>), grid, dim3(32), 0, stream, v); break;
    default: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 8, D>), grid, dim3(32), 0, stream, v); break;
    }
}

unsigned split_default() {  // STRIX_MMATTN_PROJ_SPLIT=0 disables the row split (measurements determine the default)
    static const unsigned r = [] {
        const char* e = std::getenv("STRIX_MMATTN_PROJ_SPLIT");
        return e != nullptr && e[0] == '0' ? 0U : 2U;
    }();
    return r;
}

// OFF by default (measurement, ABA x3: exact but 1.8-2.2x slower at R2..R8, attn_proj seq +20-27 %). Root cause from the ISA:
// __syncthreads lowers to s_waitcnt vmcnt(0) + s_barrier, so every barrier waits for the stage just prefetched (no
// load overlap across barriers); the per-thread chunk index lands in the buffer load's SGPR soffset -> a readfirstlane
// waterfall loop per load; the wave-dependent activation row turns the scalar x loads into vector loads that share
// the in-order vmcnt with the weight stream. STRIX_MMATTN_PROJ_LDS=1 opts in (benches).
unsigned lds_default() {
    static const unsigned r = [] {
        const char* e = std::getenv("STRIX_MMATTN_PROJ_LDS");
        return e != nullptr && e[0] == '1' ? 1U : 0U;
    }();
    return r;
}

unsigned ring_override() {  // STRIX_MMATTN_PROJ_RING (8/16/32/48) overrides the measured choice; 0 = none
    static const unsigned r = [] {
        const char* e = std::getenv("STRIX_MMATTN_PROJ_RING");
        const long x = e != nullptr ? std::strtol(e, nullptr, 10) : 0;
        return x == 8 || x == 16 || x == 32 || x == 48 ? static_cast<unsigned>(x) : 0U;
    }();
    return r;
}

}  // namespace

std::vector<_Float16> pack_index_proj(const float* wq_rows, const float* wk_rows) {
    std::vector<_Float16> p(static_cast<std::size_t>(kProjOut) * kProjIn);
    for (unsigned o = 0; o < kProjOut; ++o) {
        const float* row = o < kProjQ ? wq_rows + static_cast<std::size_t>(o) * kProjIn
                                      : wk_rows + static_cast<std::size_t>(o - kProjQ) * kProjIn;
        for (unsigned i = 0; i < kProjIn; ++i) {
            const auto h = static_cast<_Float16>(row[i]);
            if (static_cast<float>(h) != row[i]) throw std::invalid_argument("pack_index_proj: weight is not an F16 value");
            p[IndexProjView::weight_offset(i, o)] = h;
        }
    }
    return p;
}

void enqueue_index_proj_decode(const IndexProjView& v, unsigned ring, hipStream_t stream, unsigned rows_per_wave) {
    if (rows_per_wave != 0 && rows_per_wave != 2) throw std::invalid_argument("index_proj decode: rows_per_wave must be 0 or 2");
    if (v.rows == 0 || v.rows > 8) throw std::invalid_argument("index_proj decode: rows must be 1..8");
    if (v.first_out != 0 && v.first_out != kProjQ) throw std::invalid_argument("index_proj decode: first_out must be 0 or kProjQ");
    switch (ring) {
    case 8: launch_decode<8>(v, rows_per_wave, stream); break;
    case 16: launch_decode<16>(v, rows_per_wave, stream); break;
    case 32: launch_decode<32>(v, rows_per_wave, stream); break;
    case 48: launch_decode<48>(v, rows_per_wave, stream); break;
    default: throw std::invalid_argument("index_proj decode: ring must be 8, 16, 32 or 48");
    }
    hip_check(hipGetLastError(), "index_proj decode");
}

void enqueue_index_proj_diag(const IndexProjView& v, int mode, hipStream_t stream) {
    if (v.first_out != 0) throw std::invalid_argument("index_proj diag: every output (first_out 0)");
    const dim3 g1(kProjOut / 32), g2(kProjOut / 32, (v.rows + 1) / 2);
    if (v.rows == 1) {
        switch (mode) {
        case 1: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 1, 32, 1>), g1, dim3(32), 0, stream, v); break;
        case 2: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 1, 32, 2>), g1, dim3(32), 0, stream, v); break;
        case 3: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 1, 32, 3>), g1, dim3(32), 0, stream, v); break;
        default: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 1, 32, 0>), g1, dim3(32), 0, stream, v); break;
        }
    } else {
        switch (mode) {
        case 1: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 2, 16, 1>), g2, dim3(32), 0, stream, v); break;
        case 2: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 2, 16, 2>), g2, dim3(32), 0, stream, v); break;
        case 3: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 2, 16, 3>), g2, dim3(32), 0, stream, v); break;
        default: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_kernel<IndexProjView, 2, 16, 0>), g2, dim3(32), 0, stream, v); break;
        }
    }
    hip_check(hipGetLastError(), "index_proj diag");
}

void enqueue_index_proj_decode_lds(const IndexProjView& v, hipStream_t stream) {
    if (v.rows < 2 || v.rows > 8) throw std::invalid_argument("index_proj decode lds: rows must be 2..8");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_decode_lds_kernel<IndexProjView>), dim3(kProjOut / 32), dim3(kLdsWaves * 32), 0, stream, v);
    hip_check(hipGetLastError(), "index_proj decode lds");
}

void enqueue_index_proj_tiled(const IndexProjView& v, hipStream_t stream) {
    if (v.rows < kTokPerWave) throw std::invalid_argument("index_proj tiled: rows must be >= 8 (use the decode kernel)");
    const dim3 grid(kProjOut / 32, (v.rows + kWaves * kTokPerWave - 1) / (kWaves * kTokPerWave));
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_tiled_kernel<IndexProjView>), grid, dim3(kWaves * 32), 0, stream, v);
    hip_check(hipGetLastError(), "index_proj tiled");
}

void enqueue_index_proj_slab(const IndexProjView& v, hipStream_t stream) {
    if (v.rows < kTokPerWave) throw std::invalid_argument("index_proj slab: rows must be >= 8 (use the decode kernel)");
    const dim3 grid(kProjOut / 32, (v.rows + kWaves * kTokPerWave - 1) / (kWaves * kTokPerWave));
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_slab_kernel<IndexProjView, kTokPerWave, 8>), grid, dim3(kWaves * 32), 0, stream, v);
    hip_check(hipGetLastError(), "index_proj slab");
}

template <unsigned TC> void launch_wmma(const IndexProjView& v, hipStream_t stream, bool rows_fast) {
    const unsigned rb = (v.rows + tall::kRows - 1U) / tall::kRows, cb = kWmmaTiles / TC;
    if (rows_fast) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_wmma_kernel<IndexProjView, TC, false>), dim3(rb, cb), dim3(256), 0, stream, v);
    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_wmma_kernel<IndexProjView, TC, true>), dim3(cb, rb), dim3(256), 0, stream, v);
}
void enqueue_index_proj_wmma(const IndexProjView& v, hipStream_t stream, unsigned tc, bool rows_fast) {
    if (v.rows == 0 || static_cast<std::uint64_t>(v.rows) * kProjIn * 4U >= (std::uint64_t{1} << 32U))
        throw std::invalid_argument("index_proj wmma: rows must be 1 .. 174762");
    switch (tc) {
    case 4: launch_wmma<4>(v, stream, rows_fast); break;
    case 2: launch_wmma<2>(v, stream, rows_fast); break;
    case 1: launch_wmma<1>(v, stream, rows_fast); break;
    default: throw std::invalid_argument("index_proj wmma: tc must be 4, 2 or 1");
    }
    hip_check(hipGetLastError(), "index_proj wmma");
}
void enqueue_index_proj_wmma_x16(const IndexProjView& v, _Float16* xt, hipStream_t stream, bool convert) {
    if (v.rows == 0 || static_cast<std::uint64_t>(v.rows) * kProjIn * 4U >= (std::uint64_t{1} << 32U))
        throw std::invalid_argument("index_proj wmma x16: rows must be 1 .. 174762");
    if (convert) {
        tall::enqueue_x16_tiles(v.x, xt, v.rows, kProjIn, stream);
    }
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_wmma_x16_kernel<IndexProjView>), dim3(kWmmaTiles / 4U, (v.rows + tall::kRows - 1U) / tall::kRows), dim3(256), 0, stream, v,
                       static_cast<const _Float16*>(xt));
    hip_check(hipGetLastError(), "index_proj wmma x16");
}
bool index_proj_fast_tiles(unsigned rows) { return rows >= kFastTilesRows; }
void enqueue_index_proj_fast(const IndexProjView& v, _Float16* xt, hipStream_t stream) {
    if (index_proj_fast_tiles(v.rows)) enqueue_index_proj_wmma_x16(v, xt, stream);
    else enqueue_index_proj_wmma(v, stream);
}
void enqueue_index_proj_wmma_diag(const IndexProjView& v, int mode, hipStream_t stream) {
    if (v.rows == 0 || static_cast<std::uint64_t>(v.rows) * kProjIn * 4U >= (std::uint64_t{1} << 32U))
        throw std::invalid_argument("index_proj wmma diag: rows must be 1 .. 174762");
    const dim3 grid(kWmmaTiles / 4U, (v.rows + tall::kRows - 1U) / tall::kRows);
    if (mode == 1) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_wmma_xcached_kernel<IndexProjView>), grid, dim3(256), 0, stream, v);
    else if (mode == 2) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_wmma_cap_kernel<IndexProjView>), grid, dim3(256), 0, stream, v);
    else if (mode == 3) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (packed::proj_wmma_kernel<IndexProjView, 4, true>), dim3(1, grid.y), dim3(256), 0, stream, v);
    else throw std::invalid_argument("index_proj wmma diag: mode must be 1, 2 or 3");
    hip_check(hipGetLastError(), "index_proj wmma diag");
}

void enqueue_index_proj(const IndexProjView& v, hipStream_t stream) {
    // Measured (ABA x3): one row = ring 32; two or more rows = ring 16, row pairs per wave (never slower).
    // Preserve the original lazy environment capture order: prefill must not
    // initialize the decode-only LDS/split defaults before the first decode.
    const unsigned ring = ring_override();
    const unsigned lds = v.rows >= 2 && v.rows <= 8 ? lds_default() : 0U;
    const unsigned split = v.rows <= 8 && v.rows > 2 && lds == 0 ? split_default() : 0U;
    const auto choice = route::index_route(v.rows, ring, split, lds, v.first_out != 0);
    if (choice.lds) enqueue_index_proj_decode_lds(v, stream);
    else if (!choice.tiled) enqueue_index_proj_decode(v, choice.ring, stream, choice.rows_per_wave);
    else enqueue_index_proj_slab(v, stream);  // same bits as enqueue_index_proj_tiled
}

void index_proj_fork(const IndexProjView& v, hipStream_t main, hipStream_t side, hipEvent_t forked, _Float16* fast_xt) {
    hip_check(hipEventRecord(forked, main), "index_proj fork record");
    hip_check(hipStreamWaitEvent(side, forked, 0), "index_proj fork wait");
    if (fast_xt != nullptr) enqueue_index_proj_fast(v, fast_xt, side);
    else enqueue_index_proj(v, side);
}

void index_proj_join(hipStream_t main, hipStream_t side, hipEvent_t joined) {
    hip_check(hipEventRecord(joined, side), "index_proj join record");
    hip_check(hipStreamWaitEvent(main, joined, 0), "index_proj join wait");
}

}  // namespace strix::minimax::attn
