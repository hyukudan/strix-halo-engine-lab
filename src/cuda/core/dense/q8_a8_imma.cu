// Shared CUDA dense core: Q8_0 x A8 sites on the int8 tensor cores (mma.m16n8k32.s8), bitwise product_q8_0.
//
// Tiled weights: a Q8_0 tensor is repacked once into 16-row tiles; per (tile, group) 32 lanes x 16 bytes in the
// fragment order of the A operand plus the 16 FP16 scales. One mma gives the exact integer dot of one 32-weight group
// for 16 outputs x 8 activation rows (the k order inside a group is permuted identically in A and B, which leaves the
// integer sum unchanged). The FP32 arithmetic is the declared one: term = float(dot) * (scale * delta); lane class
// c (groups c, c + 32, ...) is summed in ascending group order from 0; the 32 class sums are combined in the
// butterfly's tree (v[l] = v[l] + v[l + d], d = 16, 8, 4, 2, 1; result v[0]).
// Work split: unit u (of U = 8 * S: warp w of block s) owns the classes u, u + U, ... and runs their groups in
// ascending order; the tree levels d >= U are taken inside the unit, the levels d < U across units (in shared memory
// for S = 1, through a scratch buffer and a second kernel for S > 1).

#include "../../arch/capability.hpp"
#include "../ptx.cuh"
#include "a8_helpers.cuh"

#include "strix/cuda/core/dense.hpp"
#include "strix/moe/declared_exp.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <cstdio>

#define STRIX_CUDA_CORE_CHECK(call) ::strix::cuda::core::dense::detail::check((call), #call, __FILE__, __LINE__)

namespace strix::cuda::core::dense {

namespace {

using ::strix::moe::declared_math::swiglu_clamped;
using ::strix::weight::ieee_half::decode;
using detail::require;

// Contract validation is host bookkeeping only; it never probes, allocates or synchronises a device.
void require_plan(const DensePlan& plan, std::uint32_t count, std::uint32_t width, std::uint32_t rows) {
    require(plan.count == count && plan.width == width && plan.rows == rows,
            "tiled Q8_0 x A8 plan shape");
    require(plan.format == DenseWeightFormat::q8_0_tiled_16x32_a8 &&
                plan.identity == DenseNumericIdentity::product_q8_0_bitwise &&
                plan.required_sm_major == 8 && plan.required_sm_minor == 6,
            "tiled Q8_0 x A8 plan identity and capability");
    require(plan.mode == (rows <= 8U ? DenseMode::decode : DenseMode::prefill),
            "tiled Q8_0 x A8 plan mode");
}

// ---- repack -----------------------------------------------------------------------------------------------------------
// Lane L (gid = L / 4, tig = L % 4) of tile t, group g: {W[gid][8 tig .. +3], W[gid + 8][8 tig ..], W[gid][8 tig + 4 ..],
// W[gid + 8][8 tig + 4 ..]} with W[m][k] the code k of row 16 t + m in group g; B is read as {x[8 tig .. +3],
// x[8 tig + 4 .. +7]} of the activation group, the same permutation of k.
__global__ void repack_kernel(const std::uint8_t* __restrict__ q8, std::uint32_t tiles, std::uint32_t groups, std::uint32_t* __restrict__ codes,
                              std::uint16_t* __restrict__ scales) {
    const std::size_t idx = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (idx >= std::size_t{tiles} * groups * 32U) return;
    const std::uint32_t lane = static_cast<std::uint32_t>(idx % 32U);
    const std::size_t tg = idx / 32U;
    const std::uint32_t g = static_cast<std::uint32_t>(tg % groups), t = static_cast<std::uint32_t>(tg / groups);
    const std::uint32_t gid = lane / 4U, tig = lane % 4U;
    const std::size_t row_bytes = std::size_t{groups} * 34U;
    auto word = [&](std::uint32_t m, std::uint32_t k0) {
        const std::uint8_t* b = q8 + (std::size_t{t} * 16U + m) * row_bytes + std::size_t{g} * 34U + 2U + k0;
        return static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 8U) | (static_cast<std::uint32_t>(b[2]) << 16U) |
               (static_cast<std::uint32_t>(b[3]) << 24U);
    };
    std::uint32_t* out = codes + idx * 4U;
    out[0] = word(gid, 8U * tig);
    out[1] = word(gid + 8U, 8U * tig);
    out[2] = word(gid, 8U * tig + 4U);
    out[3] = word(gid + 8U, 8U * tig + 4U);
    if (lane < 16U) {
        const std::uint8_t* b = q8 + (std::size_t{t} * 16U + lane) * row_bytes + std::size_t{g} * 34U;
        scales[tg * 16U + lane] = static_cast<std::uint16_t>(b[0] | (b[1] << 8U));
    }
}

#include "../lowprec/bound_int8.cuh"

int g_pdl_mode = 1;

}  // namespace

void set_q8_pdl_prefetch(bool on) { g_pdl_mode = on ? 1 : 0; }
void set_q8_occupancy(int blocks) { g_q8_occ = blocks == 3 ? 3 : 1; }
void set_q8_r1(bool on) { g_q8_r1 = on; }
void set_q8_r1_pad(bool on) { g_q8_r1_pad = on; }
void set_q8_pdl_mode(int mode) { g_pdl_mode = mode == 0 || mode == 2 ? mode : 1; }

std::size_t q8_tiled_code_bytes(std::uint32_t rows, std::uint32_t width) { return std::size_t{rows} / 16U * (width / 32U) * 512U; }
std::size_t q8_tiled_scale_count(std::uint32_t rows, std::uint32_t width) { return std::size_t{rows} / 16U * (width / 32U) * 16U; }

void enqueue_q8_tiled_repack(const std::uint8_t* q8, std::uint8_t* codes, std::uint16_t* scales,
                             std::uint32_t rows, std::uint32_t width, cudaStream_t stream) {
    require(rows % 16U == 0 && width % 32U == 0 && rows > 0, "tiled Q8_0 geometry (rows % 16, width % 32)");
    const std::size_t n = std::size_t{rows} / 16U * (width / 32U) * 32U;
    repack_kernel<<<static_cast<unsigned>((n + 255U) / 256U), 256, 0, stream>>>(q8, rows / 16U, width / 32U,
                                                                                reinterpret_cast<std::uint32_t*>(codes), scales);
    STRIX_CUDA_CORE_CHECK(cudaGetLastError());
}

std::size_t q8_0_a8_split_scratch_floats(std::uint32_t count, std::uint32_t rows, std::uint32_t split) {
    return std::size_t{count} / 16U * 8U * split * rows * 16U;
}

void enqueue_swiglu_a8_down(const float* gate_up, float limit, Q8Tiled down,
                            float* out, std::uint32_t out_stride, A8Rows tap, const DensePlan& plan) {
    const auto rows = plan.rows;
    const auto stream = plan.stream;
    require_plan(plan, down.rows, down.width, rows);
    require(gate_up && rows > 0U && down.codes && down.scales && down.rows > 0U && down.rows % 16U == 0U &&
                down.width > 0U && down.width % 32U == 0U && down.width <= 4096U && out && (!out_stride || out_stride >= down.rows),
            "SwiGLU A8 down geometry");
    require(!tap.codes || (tap.rows == rows && tap.width == down.width && tap.stride >= down.width &&
                          tap.stride % 32U == 0U && tap.deltas && tap.sums), "SwiGLU A8 down tap geometry");
    MmaArgs a{reinterpret_cast<const uint4*>(down.codes), down.scales, down.width / 32U, 0U, down.width / 32U,
              0U, down.rows / 16U, down.width, nullptr, nullptr, down.width, rows, out,
              out_stride ? out_stride : down.rows, false, nullptr};
    a.gate_up = gate_up; a.inter = down.width; a.limit = limit; a.act = tap;
    const std::size_t smem = 8U * down.width + 8U * (down.width / 32U) * sizeof(float);
    q8_mma_kernel<1, 1, true><<<dim3(down.rows / 16U, 1U, (rows + 7U) / 8U), 256, smem, stream>>>(a);
    STRIX_CUDA_CORE_CHECK(cudaGetLastError());
}

void enqueue_q8_0_a8_tiled(const Q8A8View& v, const DensePlan& plan) {
    const auto stream = plan.stream;
    const std::uint32_t width = v.width ? v.width : v.tiled.width, per_group = v.per_group ? v.per_group : v.count;
    const std::uint32_t out_stride = v.out_stride ? v.out_stride : v.count;
    require_plan(plan, v.count, width, v.x.rows);
    require(v.tiled.codes && v.first % 16U == 0 && v.count % 16U == 0 && per_group % 16U == 0 && v.count % per_group == 0 &&
                v.first + v.count <= v.tiled.rows && width % 32U == 0 && v.k_offset % 32U == 0 && v.k_offset + width <= v.tiled.width &&
                v.x.rows > 0 && v.x.stride % 8U == 0 && reinterpret_cast<std::uintptr_t>(v.x.codes) % 8U == 0,
            "tiled Q8_0 x A8 geometry");
    require((v.count / per_group - 1U) * width + width <= v.x.stride, "tiled Q8_0 x A8 activation stride");
    MmaArgs a{reinterpret_cast<const uint4*>(v.tiled.codes), v.tiled.scales, v.tiled.width / 32U, v.k_offset / 32U, width / 32U,
              v.first / 16U, per_group / 16U, width, v.x.codes, v.x.deltas, v.x.stride, v.x.rows, v.out, out_stride, v.accumulate,
              plan.split_scratch};
    // PDL needs sm_90 (the device's image); elsewhere a normal launch
    // PDL needs compute capability 9.0+: cached per device ordinal, API errors fail closed (no PDL)
    a.pdl = v.pdl && ::strix::cuda::arch::has_pdl();
    a.occ = v.occupancy ? v.occupancy : g_q8_occ;
    require(!v.hc_out || (v.hc_residual && v.hc_mixes && v.hc_hidden == v.count && v.first == 0U && !v.accumulate && v.k_halves <= 2U),
            "tiled Q8_0 x A8: the hc_expand epilogue needs count = hidden, first 0, no accumulate");
    a.hc_residual = v.hc_residual;
    a.hc_mixes = v.hc_mixes;
    a.hc_out = v.hc_out;
    a.hc_hidden = v.hc_hidden;
    a.pdl_mode = g_pdl_mode;
    a.halves = v.k_halves;
    require(v.k_halves == 1U || (v.k_halves == 2U && !v.accumulate && v.k_offset + 2U * width <= v.tiled.width &&
                                 (v.count / per_group - 1U) * width + 2U * width <= v.x.stride && per_group == v.count),
            "tiled Q8_0 x A8: two K-halves need one group, room for both halves, no accumulate");
    const std::uint32_t tiles = v.count / 16U;
    std::uint32_t split = v.split;
    if (split == 0) split = tiles >= 256U || !plan.split_scratch ? 1U : tiles >= 96U ? 2U : 4U;
    if (v.k_halves == 2U || v.hc_out) split = 1U;  // the second half / hc_expand run in the S = 1 epilogue
    require(split == 1U || (plan.split_scratch && plan.split_scratch_floats >= q8_0_a8_split_scratch_floats(v.count, v.x.rows, split)),
            "tiled Q8_0 x A8 split scratch");
    const bool big = plan.mode == DenseMode::prefill;
    if (g_q8_r1 && !(a.rows == 1U && split == 1U && a.halves == 1U && !a.accumulate && !a.hc_out)) {
        static bool noticed = false;
        if (!noticed) {
            std::fprintf(stderr, "q8-r1: shape requires generic Q8; using exact fallback\n");
            noticed = true;
        }
    }
    if (g_q8_r1 && a.rows == 1U && split == 1U && a.halves == 1U && !a.accumulate && !a.hc_out)
        enqueue_bound_int8<1, 1, true>(a, tiles, stream);  // no SwiGLU preparation on this entry point
    else if (split == 1U) big ? enqueue_bound_int8<4, 1>(a, tiles, stream) : enqueue_bound_int8<1, 1>(a, tiles, stream);
    else if (split == 2U) big ? enqueue_bound_int8<4, 2>(a, tiles, stream) : enqueue_bound_int8<1, 2>(a, tiles, stream);
    else if (split == 4U) big ? enqueue_bound_int8<4, 4>(a, tiles, stream) : enqueue_bound_int8<1, 4>(a, tiles, stream);
    else require(false, "tiled Q8_0 x A8 split must be 1, 2 or 4");
}

}  // namespace strix::cuda::core::dense
