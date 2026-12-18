#pragma once
// EXL3 trellis experts as a Source of the rotated integer W4A4 CSR binding (moe_core/grouped_iu4a4_csr.hpp), for engines
// whose routed experts are stored as EXL3 trellis tiles in the had128 basis with a per-expert input scale suh [K] and
// output scale svh [N] (FP16 bits): GLM and MiniMax.
//
// Identity (the exact path's linear: core/lowprec_hip/exl3_device.hip input_body / output_values, moe_core/exl3_trellis.hpp):
//     t = H(suh (.) x)          per 128-input block, H = hadamard128 (the orthonormal Sylvester transform, symmetric)
//     y = svh (.) H(D^T t)      per 128-output block, D[k][n] = trellis_codec reference_bits(k, n) (FP16 value, input k, output n)
// so the plain-basis weight W of y[n] = sum_j W[n][j] x[j] is, with k and j in input block bi and n and n' in output block bo,
//     W[n][j] = svh[n] * suh[j] * sum_{n'} sum_k H[n][n'] D[k][n'] H[k][j]          (all indices local to the 128 blocks)
// i.e. a 2-D H128 transform of the decoded 128 x 128 block, then the per-expert scales. The shared body wants W (its token
// image is one rotated copy of the prompt rows shared by every expert, so a per-expert suh cannot ride on the activation
// side), and then rotates it per 128 inputs as for every format: weight = H W[n][.] (rot::requantise_values).
//
// Why a kernel of this file and not a per-element column() functor of grouped_iu4a4_csr::hip::enqueue_stream_matrix: one real
// row of one input block depends on the whole 128 x 128 decoded block (the output transform mixes 128 columns), so a functor
// per (column, block) would decode and transform 128 times the data. Here one workgroup decodes a block once, takes the output
// transform (a wave per decoded row, columns across lanes), transposes through LDS, takes the input transform, the suh scale and
// the rot rotation (a half-wave per real row, 8 values per lane: a4_tiles::Emu<32, true>::fwht, as stream_codes_kernel),
// and then either searches the block's step under the weight rule (load time, build mode: steps) or encodes the codes at
// the resident steps (stream mode). Both modes run the same real-weight arithmetic, so the codes are the ones the steps were
// searched on. FAST / TURBO class only.
//
// Cost (prediction, not a measurement): a layer's image is decoded and transformed once per run of passes of that layer
// on one stream (the experts are not resident in this form; exl3_rot_residency.hpp CodesResidency reuses the codes for
// the next chunk of a layer-major group): about 70 integer / FP32 operations per weight element, plus the 4-bit trellis
// read, for every expert of the bank whatever the chunk's rows.
#include "core/iu4a4_rot.hpp"
#include "moe_core/exl3_rot_residency.hpp"
#include "moe_core/grouped_iu4a4_csr.hpp"
#include "moe_core/routed_iu4a4.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strix::moe_core::exl3_rot {

namespace csr = grouped_iu4a4_csr;
namespace rot = strix::core::iu4a4_rot;

// One expert's matrix (device pointers; suh [K] and svh [N] as FP16 bits; bits 2..8 = trellis width).
struct Matrix {
    const std::uint32_t* trellis;
    const std::uint16_t* suh;
    const std::uint16_t* svh;
    std::uint32_t bits;
    std::uint32_t pad;
};
static_assert(sizeof(Matrix) == 32U, "Matrix is a 32-byte table entry");
// The layer's matrices, device tables [experts]; down may be null (a gate / up only pass).
struct Bank {
    const Matrix* gate{};
    const Matrix* up{};
    const Matrix* down{};
};
inline constexpr unsigned kRows = 128U;  // output block = one workgroup tile

[[nodiscard]] constexpr bool supported(unsigned hidden, unsigned inter) noexcept {
    return csr::supported(hidden, inter) && hidden % 128U == 0U && inter % 128U == 0U;
}
// Rotated column of source row r of a paired gate / up image (the inverse of rot::paired_column, up = 0 gate, 1 up).
[[nodiscard]] constexpr unsigned paired_index(unsigned r, unsigned up) noexcept { return 32U * (r / 16U) + r % 16U + 16U * up; }

}  // namespace strix::moe_core::exl3_rot

#if defined(__HIPCC__)
#include "core/hadamard.hpp"
#include "core/trellis_codec.hpp"
#include "moe_core/route_wave_kernel.hpp"
#include "strix/moe/combine.hpp"

namespace strix::moe_core::exl3_rot {

// FP16 value (as float) of weight (input k, output n) of an `outputs`-wide matrix: the decoder of trellis_codec
// reference_bits with the ring wrap by one conditional subtraction (the widths are runtime here; the indices stay below
// twice the ring). Bitwise reference_bits (the host test compares every position of every width).
__host__ __device__ inline float decoded(const Matrix& m, unsigned outputs, unsigned k, unsigned n) {
    namespace tr = strix::core::trellis;
    const unsigned bits = m.bits, count = 8U * bits;
    const std::uint32_t* ring = m.trellis + tr::Format::tile(k / 16U, n / 16U, outputs / 16U, static_cast<int>(bits));
    const unsigned pos = tr::Format::position(k % 16U, n % 16U);
    const unsigned end = (pos + 1U) * bits + 256U * bits, start = end - 16U;
    unsigned ia = start / 32U, ib = (end - 1U) / 32U;
    ia = ia >= count ? ia - count : ia;
    ib = ib >= count ? ib - count : ib;
    const std::uint64_t pair = (static_cast<std::uint64_t>(ring[ia]) << 32U) | ring[ib];
    const std::uint32_t state = static_cast<std::uint32_t>(pair >> ((32U - (end & 31U)) & 31U)) & 65535U;
    return tr::Mul1::value(state);
}

// Host twin of one block of the kernel (the same operations in the same order, a4_tiles::fwht128 for the lane-parallel
// transforms): real[r][j] = W of source row ob * 128 + r, input b * 128 + j (plain basis, FP32).
inline void real_block(const Matrix& m, unsigned out, unsigned ob, unsigned b, float (&real)[kRows][128]) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    float mid[kRows][128];  // [output n][input k]
    for (unsigned kk = 0; kk < 128U; ++kk) {
        float v[128];
        for (unsigned n = 0; n < 128U; ++n) v[n] = decoded(m, out, b * 128U + kk, ob * 128U + n);
        core::a4_tiles::fwht128(v);
        for (unsigned n = 0; n < 128U; ++n) mid[n][kk] = v[n] * core::trellis::half_bits_to_float(m.svh[ob * 128U + n]);
    }
    for (unsigned n = 0; n < 128U; ++n) {
        core::a4_tiles::fwht128(mid[n]);
        for (unsigned j = 0; j < 128U; ++j) real[n][j] = mid[n][j] * core::trellis::half_bits_to_float(m.suh[b * 128U + j]);
    }
}

namespace detail {

// Pass 1 of exl3_rot_kernel at trellis width Bits, run form: wave `wave` takes the input tile b * 8 + wave (16 decoded
// rows kk = 16 wave + r), lane `lane` the outputs n = lane + 32 j of the block (j < 4, output tiles ob * 8 + lane / 16 + 2 j,
// tile column lane % 16 for every j). Each (input tile, n) is one run of 16 states: the shared Fragment reader
// (core/trellis_codec.hpp, lane = output column, its 16 input coordinates) loads Fragment::kLoads words per run (kNL:
// 6 at 3 and 4 bits, 10 at 8 bits) and takes state r with compile-time word and shift, where decoded() read two
// dependent ring words per element (128 loads per lane). The values are Mul1::value of the same 16-bit states, so every
// row kk is the same 4 floats per lane as the element form; hadamard128, the svh scale and the swizzled store are the
// element form's operations on them (the rows only move between waves: each row's transform is lane-local per row).
// Host check of the geometry against Format::state for every width, column and r: tests/moe_core/exl3_rot_run_decoder_host_tests.cpp.
template <int Bits>
__device__ __forceinline__ void pass1_runs(const Matrix& m, unsigned out, unsigned ob, unsigned b, unsigned wave, unsigned lane,
                                           float* tile, const float (&scale)[4]) {
#pragma clang fp contract(off)
    namespace tr = strix::core::trellis;
    using Reader = tr::Fragment<Bits>;
    static_assert(Reader::kLoads == ((47 + 27 * Bits) >> 5) + 2, "the run window the host test checks");
    const Reader reader(static_cast<int>(lane % 16U));
    std::uint32_t nrm[4][Reader::kNormalized];
    {  // all 4 x kLoads loads issue before the first normalize
        std::uint32_t raw[4][Reader::kLoads];
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j)
            reader.issue(m.trellis + tr::Format::tile(b * 8U + wave, ob * 8U + lane / 16U + 2U * j, out / 16U, Bits), raw[j]);
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) reader.normalize(raw[j], nrm[j]);
    }
    const auto row = [&]<int R>() __attribute__((always_inline)) {  // inlined: nrm stays in registers
        float v[4];
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) v[j] = tr::Mul1::value(Reader::template state<R>(nrm[j]));
        core::hadamard128(v, lane);
        const unsigned kk = 16U * wave + static_cast<unsigned>(R);
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            const unsigned n = lane + 32U * j;
            tile[n * 128U + (kk ^ (n & 31U))] = v[j] * scale[j];
        }
    };
    [&]<int... R>(std::integer_sequence<int, R...>) __attribute__((always_inline)) {
        (row.template operator()<R>(), ...);  // rows r = 0..15 in order
    }(std::make_integer_sequence<int, 16>{});
}

// One workgroup: expert blockIdx.y (or touched_list[blockIdx.y] when Touched == true), output block ob and input block b
// from blockIdx.x. kind: 0 gate, 1 up (rows of the paired image, rot columns paired_index), 2 down (rot column = row).
// Build = true: search the block's step under `rule` and store it; false: encode the codes at the stored step.
// n_total = outputs of the rotated image (2 inter or hidden).
template <bool Build, bool Touched = false>
__global__ __launch_bounds__(256) void exl3_rot_kernel(const Matrix* __restrict__ mats, unsigned experts, unsigned in, unsigned out,
                                                       unsigned kind, unsigned n_total, std::uint8_t* __restrict__ codes,
                                                       std::size_t code_stride, float* __restrict__ steps, std::size_t step_stride,
                                                       rot::WeightRule rule,
                                                       [[maybe_unused]] const unsigned* __restrict__ touched_list = nullptr,
                                                       [[maybe_unused]] const unsigned* __restrict__ touched_count = nullptr) {
#pragma clang fp contract(off)
    unsigned e = blockIdx.y;
    if constexpr (Touched) {
        static_assert(!Build, "touched encode is stream mode only");
        if (blockIdx.y >= *touched_count) return;
        e = touched_list[blockIdx.y];
        if (e >= experts) return;
    } else {
        (void)experts;
    }
    __shared__ float tile[kRows * 128U];  // [output row][input], column index xor (row & 31): conflict-free for both passes
    const unsigned blocks_in = in / 128U;
    const unsigned ob = blockIdx.x / blocks_in, b = blockIdx.x % blocks_in;
    const Matrix m = mats[e];
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U;
    // Pass 1: each decoded input row kk (lanes = outputs lane + 32 j): output transform, svh. Run form per width
    // (pass1_runs: wave w = input tile w, 16 states per (tile, output) from one window); m.bits is uniform per workgroup.
    float scale[4];
#pragma unroll
    for (unsigned j = 0; j < 4U; ++j) scale[j] = core::trellis::half_bits_to_float(m.svh[ob * 128U + lane + 32U * j]);
    switch (m.bits) {
        case 2U: pass1_runs<2>(m, out, ob, b, wave, lane, tile, scale); break;
        case 3U: pass1_runs<3>(m, out, ob, b, wave, lane, tile, scale); break;
        case 4U: pass1_runs<4>(m, out, ob, b, wave, lane, tile, scale); break;
        case 5U: pass1_runs<5>(m, out, ob, b, wave, lane, tile, scale); break;
        case 6U: pass1_runs<6>(m, out, ob, b, wave, lane, tile, scale); break;
        case 7U: pass1_runs<7>(m, out, ob, b, wave, lane, tile, scale); break;
        case 8U: pass1_runs<8>(m, out, ob, b, wave, lane, tile, scale); break;
        default:  // not admitted (matrix_ok: 2..8); the element form, a wave per row kk = wave + 8 i
            for (unsigned kk = wave; kk < 128U; kk += 8U) {
                float v[4];
#pragma unroll
                for (unsigned j = 0; j < 4U; ++j) v[j] = decoded(m, out, b * 128U + kk, ob * 128U + lane + 32U * j);
                core::hadamard128(v, lane);
#pragma unroll
                for (unsigned j = 0; j < 4U; ++j) {
                    const unsigned n = lane + 32U * j;
                    tile[n * 128U + (kk ^ (n & 31U))] = v[j] * scale[j];
                }
            }
            break;
    }
    __syncthreads();
    // Pass 2: a half-wave per real row (8 inputs per lane): input transform, suh, rot rotation, step / codes.
    const unsigned sub = threadIdx.x % 16U, half = threadIdx.x / 16U;
    float suh[8];
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) suh[j] = core::trellis::half_bits_to_float(m.suh[b * 128U + sub * 8U + j]);
    for (unsigned i = 0; i < 8U; ++i) {
        const unsigned nl = half + 16U * i, n = ob * 128U + nl;
        float v[8];
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) v[j] = tile[nl * 128U + ((sub * 8U + j) ^ (nl & 31U))];
        core::a4_tiles::Emu<32U, true>::fwht(v);  // plain-basis real weight = suh (.) (H v)
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            float t = v[j] * suh[j];
            asm volatile("" : "+v"(t));
            v[j] = t;
        }
        core::a4_tiles::Emu<32U, true>::fwht(v);  // the rot body's weight rotation (requantise_values)
        const unsigned col = kind == 2U ? n : paired_index(n, kind);
        const std::size_t at = std::size_t{e} * step_stride + csr::step_index(b, col, n_total);
        float step;
        if constexpr (Build) {
            float amax = 0.0F;
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) amax = core::a4_tiles::fabs_(v[j]) > amax ? core::a4_tiles::fabs_(v[j]) : amax;
#pragma unroll
            for (unsigned d = 1; d < 16U; d *= 2U) {
                const float o = __shfl_xor(amax, static_cast<int>(d), 32);
                amax = o > amax ? o : amax;
            }
            step = core::integer_math::a4_step_f(amax);
            if (rule == rot::WeightRule::mse_clip) {  // uniform over the launch: every thread meets every barrier
                // rot::weight_step, bit for bit (the form of grouped_iu4a4_csr stream_steps_kernel): the rotated block goes
                // to LDS in place of the tile row it came from (only this half-wave reads row nl, once), then lane `sub`
                // sums candidates sub and sub + 16 serially (rot::candidate_error: ascending k from 0, a4_code_f's codes)
                // with the block maximum it already holds, the errors go to the head of the same dead row, and
                // rot::pick_step takes the first least error. No LDS beyond the 64 KB tile. The replaced form summed
                // each candidate as a 16-hop __shfl chain on all 16 lanes (each lane re-adding its 8 terms per hop).
                constexpr unsigned kCand = rot::weight_candidates(rot::WeightRule::mse_clip);
                static_assert(kCand <= 32U && kCand <= rot::kBlock, "two candidates per lane; the errors fit one row");
                float* row = tile + nl * 128U;
                __syncthreads();  // every lane of the half-wave has read its swizzled inputs of row nl
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) row[sub * 8U + j] = v[j];
                __syncthreads();
                float err[2] = {0.0F, 0.0F};
#pragma unroll
                for (unsigned r = 0; r < 2U; ++r)
                    if (sub + 16U * r < kCand) err[r] = rot::candidate_error(row, rot::weight_candidate(amax, sub + 16U * r, rule), rule);
                __syncthreads();  // the row's values are dead: its head takes the errors in candidate order
#pragma unroll
                for (unsigned r = 0; r < 2U; ++r)
                    if (sub + 16U * r < kCand) row[sub + 16U * r] = err[r];
                __syncthreads();
                step = rot::pick_step(amax, row, rule);
            }
            if (sub == 0U) steps[at] = step;
        } else {
            step = steps[at];
            std::uint32_t word = 0;
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j)
                word |= (static_cast<std::uint32_t>(core::integer_math::a4_code_f(v[j], step)) & 15U) << (4U * j);
            *reinterpret_cast<std::uint32_t*>(codes + std::size_t{e} * code_stride + rot::pack_byte(b * 128U + sub * 8U, col, n_total)) = word;
        }
    }
}

template <bool Build, bool Touched = false>
inline hipError_t launch_matrix(const Matrix* mats, unsigned experts, unsigned in, unsigned out, unsigned kind, unsigned n_total,
                                std::uint8_t* codes, float* steps, rot::WeightRule rule, hipStream_t s,
                                unsigned grid_experts = 0U, const unsigned* touched_list = nullptr,
                                const unsigned* touched_count = nullptr) {
    const unsigned y_blocks = Touched ? grid_experts : experts;
    if (!mats || experts == 0U || experts > 65535U || y_blocks == 0U || y_blocks > 65535U || !steps || (!Build && !codes) ||
        in % 128U != 0U || out % 128U != 0U || !rot::dense_shape(in, n_total) || reinterpret_cast<std::uintptr_t>(codes) % 4U != 0U ||
        (Touched && (!touched_list || !touched_count)))
        return hipErrorInvalidValue;
    const unsigned grid = (out / 128U) * (in / 128U);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (exl3_rot_kernel<Build, Touched>), dim3(grid, y_blocks), dim3(256), 0, s, mats, experts, in, out,
                         kind, n_total, codes, grouped_iu4_g64::code_bytes(in, n_total), steps,
                         grouped_iu4_g64::rot_step_count(in, n_total), rule, touched_list, touched_count);
    return hipGetLastError();
}

template <bool Build, bool Touched = false>
inline hipError_t run_layer(const Bank& w, unsigned experts, unsigned hidden, unsigned inter, bool down, std::uint8_t* scratch,
                            float* steps, rot::WeightRule rule, hipStream_t s, unsigned max_touched = 0U,
                            const unsigned* touched_list = nullptr, const unsigned* touched_count = nullptr) {
    // The 16-level rule (rot::WeightRule::mse_s16) is not bound here: this source searches amax / mse_clip only.
    if (!supported(hidden, inter) || !w.gate || !w.up || (down && !w.down) || (!Build && (!scratch || reinterpret_cast<std::uintptr_t>(scratch) % 256U != 0U)) ||
        rule == rot::WeightRule::mse_s16)
        return hipErrorInvalidValue;
    const csr::StreamLayout l = csr::stream_layout(experts, hidden, inter, down);
    std::uint8_t* gu = Build ? nullptr : scratch + l.gate_up_codes;
    std::uint8_t* dn = Build || !down ? nullptr : scratch + l.down_codes;
    float* down_steps = steps + std::size_t{experts} * grouped_iu4_g64::rot_step_count(hidden, 2U * inter);
    if (const hipError_t r = launch_matrix<Build, Touched>(w.gate, experts, hidden, inter, 0U, 2U * inter, gu, steps, rule, s,
                                                           max_touched, touched_list, touched_count);
        r != hipSuccess)
        return r;
    if (const hipError_t r = launch_matrix<Build, Touched>(w.up, experts, hidden, inter, 1U, 2U * inter, gu, steps, rule, s,
                                                           max_touched, touched_list, touched_count);
        r != hipSuccess)
        return r;
    if (!down) return hipSuccess;
    return launch_matrix<Build, Touched>(w.down, experts, inter, hidden, 2U, hidden, dn, down_steps, rule, s,
                                         max_touched, touched_list, touched_count);
}

}  // namespace detail

// Load time (once per layer, any stream order before the first pass): search the resident steps of the layer's experts under
// `rule` into `steps` (csr::step_table_floats floats, device; gate / up then down, the order of csr::stream_image).
inline hipError_t enqueue_steps(const Bank& w, unsigned experts, unsigned hidden, unsigned inter, bool down, float* steps,
                                rot::WeightRule rule, hipStream_t s) {
    return detail::run_layer<true>(w, experts, hidden, inter, down, nullptr, steps, rule, s);
}
// Per pass: encode the layer's codes into `scratch` (csr::stream_layout bytes, 256-byte aligned) at the resident steps.
inline hipError_t enqueue_codes(const Bank& w, unsigned experts, unsigned hidden, unsigned inter, bool down, const float* steps,
                                std::uint8_t* scratch, hipStream_t s) {
    return detail::run_layer<false>(w, experts, hidden, inter, down, scratch, const_cast<float*>(steps),  // read only in this mode
                                     rot::WeightRule::amax, s);
}
// Sparse pass: encode only the experts listed in `touched_list[0..*touched_count - 1]` into their original offsets
// in `scratch`, launching at most `max_touched` expert planes. Caller must not mark `scratch` as holding the full layer.
inline hipError_t enqueue_touched_codes(const Bank& w, unsigned experts, unsigned hidden, unsigned inter, bool down, const float* steps,
                                        std::uint8_t* scratch, unsigned max_touched, const unsigned* touched_list,
                                        const unsigned* touched_count, hipStream_t s) {
    return detail::run_layer<false, true>(w, experts, hidden, inter, down, scratch, const_cast<float*>(steps),
                                          rot::WeightRule::amax, s, max_touched, touched_list, touched_count);
}


// ---- Per-layer state and the routed pass, for an engine binding (host code; Slices = the engine's per-expert
// {gate, up, down} of {trellis, suh, svh, input, output, bits}, the same layout in GLM and MiniMax).
//
// Layer: the resident part of one layer = the matrix tables and the step table (build_layer, once, synchronous: it searches
// every block's step on the device under the policy rule). The codes are encoded per pass into the one shared scratch.
struct Layer {
    Matrix* tables{};  // device [3][experts]: gate, up, down
    float* steps{};    // device csr::step_table_floats
    unsigned experts{}, hidden{}, inter{};
    std::uint64_t serial{};  // next_layer_serial() of build_layer (the CodesResidency key); 0 = not built
    [[nodiscard]] Bank bank() const noexcept { return {tables, tables + experts, tables + 2U * std::size_t{experts}}; }
    [[nodiscard]] bool built() const noexcept { return tables != nullptr; }
};

template <class Exl3>
[[nodiscard]] inline bool matrix_ok(const Exl3& x, unsigned in, unsigned out) noexcept {
    return x.trellis && x.suh && x.svh && x.input == in && x.output == out && x.bits >= 2U && x.bits <= 8U;
}
template <class Slices>
inline hipError_t build_layer(Layer& layer, const Slices* host, unsigned experts, unsigned hidden, unsigned inter, rot::WeightRule rule,
                              hipStream_t s) {
    if (!host || experts == 0U || !supported(hidden, inter) || layer.built()) return hipErrorInvalidValue;
    std::vector<Matrix> table(std::size_t{3} * experts);
    for (unsigned e = 0; e < experts; ++e) {
        const auto& x = host[e];
        if (!matrix_ok(x.gate, hidden, inter) || !matrix_ok(x.up, hidden, inter) || !matrix_ok(x.down, inter, hidden))
            return hipErrorInvalidValue;
        const auto put = [&](unsigned m, const auto& v) { table[std::size_t{m} * experts + e] = {v.trellis, v.suh, v.svh, v.bits, 0U}; };
        put(0U, x.gate);
        put(1U, x.up);
        put(2U, x.down);
    }
    Layer l{nullptr, nullptr, experts, hidden, inter};
    hipError_t r = hipMalloc(reinterpret_cast<void**>(&l.tables), table.size() * sizeof(Matrix));
    if (r == hipSuccess) r = hipMalloc(reinterpret_cast<void**>(&l.steps), csr::step_table_floats(experts, hidden, inter, true) * sizeof(float));
    if (r == hipSuccess) r = hipMemcpyAsync(l.tables, table.data(), table.size() * sizeof(Matrix), hipMemcpyHostToDevice, s);
    if (r == hipSuccess) r = enqueue_steps(l.bank(), experts, hidden, inter, true, l.steps, rule, s);
    if (r == hipSuccess) r = hipStreamSynchronize(s);  // `table` dies here
    if (r != hipSuccess) {
        (void)hipFree(l.tables);
        (void)hipFree(l.steps);
        return r;
    }
    l.serial = next_layer_serial();
    layer = l;
    return hipSuccess;
}
inline void release_layer(Layer& layer) {
    (void)hipFree(layer.tables);
    (void)hipFree(layer.steps);
    layer = {};
}

// Failed plan / non-finite word of a pass -> the engine's own device flag (atomicOr of `mask`).
template <unsigned = 0U>
__global__ void status_flag_kernel(const unsigned* status, unsigned* flag, unsigned mask) {
    if (threadIdx.x == 0U && *status != 0U) atomicOr(flag, mask);
}

// Device buffers of the routed pass of an engine (Experts, TopK) for at most `capacity` prompt rows, and the layer codes
// scratch; shared by every layer (one pass at a time on the stream). create: one hipMalloc.
template <unsigned Experts, unsigned TopK>
struct Pass {
    using Sizes = routed_iu4a4::Sizes<Experts, TopK>;
    std::uint8_t* base{};
    unsigned capacity{}, hidden{}, inter{};
    std::size_t off_ws{}, off_eo{}, off_status{}, off_codes{}, bytes{};
    mutable CodesResidency held{};  // the layer whose codes the scratch holds (stream-ordered, one owner)
    // Resident layer codes (opt-in, reserve_slots): one device buffer of codes_bytes() per slot; CodesSlots says which
    // layer each holds. A slotted layer's passes read its slot and never encode again; other layers use the scratch.
    std::vector<std::uint8_t*> slot_codes;
    mutable CodesSlots slots{};
    static constexpr std::size_t align(std::size_t v) noexcept { return csr::align256(v); }
    // Bytes of one layer's codes (= the scratch's codes region and one slot).
    [[nodiscard]] std::size_t codes_bytes() const noexcept { return csr::stream_layout(Experts, hidden, inter, true).bytes; }
    hipError_t create(unsigned cap, unsigned h, unsigned i) {
        if (base || cap == 0U || !supported(h, i)) return hipErrorInvalidValue;
        capacity = cap, hidden = h, inter = i;
        off_ws = Sizes::plan(cap);
        off_eo = off_ws + align(Sizes::workspace(cap, h, i));
        off_status = off_eo + align(Sizes::eo(cap, h));
        off_codes = off_status + 256U;
        bytes = off_codes + csr::stream_layout(Experts, h, i, true).bytes;
        return hipMalloc(reinterpret_cast<void**>(&base), bytes);
    }
    // `count` resident slots, all or none (fail closed: on any allocation failure every slot is freed, the error is
    // returned and cleared, and the passes keep the one scratch). Replaces earlier slots. create() first.
    hipError_t reserve_slots(unsigned count) {
        release_slots();
        if (!base) return hipErrorInvalidValue;
        slot_codes.reserve(count);
        for (unsigned i = 0; i < count; ++i) {
            std::uint8_t* p = nullptr;
            if (const hipError_t e = hipMalloc(reinterpret_cast<void**>(&p), codes_bytes()); e != hipSuccess) {
                release_slots();
                (void)hipGetLastError();
                return e;
            }
            slot_codes.push_back(p);
        }
        slots.reset(count);
        return hipSuccess;
    }
    void release_slots() {
        for (std::uint8_t* p : slot_codes) (void)hipFree(p);
        slot_codes.clear();
        slots.reset(0U);
    }
    void release() {
        release_slots();
        (void)hipFree(base);
        *this = {};
    }
    // Raw slot rows of the last pass: eo[row * TopK + slot][hidden] (FP32, unweighted).
    [[nodiscard]] const float* eo() const noexcept { return reinterpret_cast<const float*>(base + off_eo); }
    [[nodiscard]] bool admits(const Layer& layer) const noexcept {
        return base && layer.built() && layer.experts == Experts && layer.hidden == hidden && layer.inter == inter;
    }
    // The layer's codes: a layer with a resident slot on this stream is already encoded there; a layer that can take a
    // free slot is encoded into it (once, CodesSlots); any other layer goes to the scratch, enqueued unless the scratch
    // already holds this layer's codes from this stream (CodesResidency; same bytes). *encoded (optional) says whether
    // this call enqueued an encode.
    hipError_t encode(const Layer& layer, hipStream_t s, bool* encoded = nullptr) const {
        if (encoded) *encoded = false;
        if (!admits(layer)) return hipErrorInvalidValue;
        if (slots.find(layer.serial, s) >= 0) return hipSuccess;
        if (const int slot = slots.claim(layer.serial, s); slot >= 0) {
            if (const hipError_t e = enqueue_codes(layer.bank(), Experts, hidden, inter, true, layer.steps, slot_codes[static_cast<std::size_t>(slot)], s);
                e != hipSuccess) {
                slots.drop(slot);  // a failed encode holds nothing
                return e;
            }
            if (encoded) *encoded = true;
            return hipSuccess;
        }
        if (held.holds(layer.serial, s)) return hipSuccess;
        held.clear();  // the scratch is being overwritten: a failure below leaves it holding nothing
        if (const hipError_t e = enqueue_codes(layer.bank(), Experts, hidden, inter, true, layer.steps, base + off_codes, s); e != hipSuccess)
            return e;
        held.hold(layer.serial, s);
        if (encoded) *encoded = true;
        return hipSuccess;
    }
    // Where the layer's codes are for a pass on stream s (after encode): its slot, else the scratch.
    [[nodiscard]] std::uint8_t* codes_of(const Layer& layer, hipStream_t s) const noexcept {
        const int slot = slots.find(layer.serial, s);
        return slot >= 0 ? slot_codes[static_cast<std::size_t>(slot)] : base + off_codes;
    }
    // Sparse scratch encode: encode only the experts touched by a CSR plan into their original scratch offsets.
    // Clears `held` so a partial scratch image is never treated as a complete layer image on a later call.
    hipError_t encode_touched(const Layer& layer, unsigned max_touched, const unsigned* touched_list,
                              const unsigned* touched_count, hipStream_t s) const {
        if (!admits(layer) || max_touched == 0U || !touched_list || !touched_count) return hipErrorInvalidValue;
        held.clear();
        return enqueue_touched_codes(layer.bank(), Experts, hidden, inter, true, layer.steps, base + off_codes,
                                     max_touched, touched_list, touched_count, s);
    }
    // Encode the layer's codes (resident slot / full scratch reuse, or CSR-planned touched-only scratch encode on
    // sparse misses), run the routed pass over `rows` prompt rows (ids device [rows][TopK]) and publish a bad status
    // as `mask` in `flag`. Input / Act as routed_iu4a4::enqueue.
    template <class Input, class Act>
    hipError_t run(const Layer& layer, const std::uint32_t* ids, unsigned rows, const Input& input, const Act& act, unsigned* flag,
                   unsigned mask, hipStream_t s) const {
        if (!admits(layer) || rows == 0U || rows > capacity) return hipErrorInvalidValue;
        auto* status = reinterpret_cast<unsigned*>(base + off_status);
        const routed_iu4a4::Buffers b{reinterpret_cast<unsigned*>(base), base + off_ws, reinterpret_cast<float*>(base + off_eo), status};
        const bool resident_or_slot = slots.find(layer.serial, s) >= 0 || held.holds(layer.serial, s) || slots.can_claim(layer.serial);
        const unsigned assignments = rows * TopK;
        if (!resident_or_slot && assignments < Experts) {
            if (const hipError_t e = hipMemsetAsync(status, 0, sizeof(unsigned), s); e != hipSuccess) return e;
            expert_rows::Tables tables{};
            if (const hipError_t e = routed_iu4a4::enqueue_plan<Experts, TopK>(ids, rows, capacity, b.plan, b.status, tables, s);
                e != hipSuccess)
                return e;
            if (const hipError_t e = encode_touched(layer, assignments, tables.touched, tables.touched_count, s); e != hipSuccess)
                return e;
            const csr::Image image = csr::stream_image(base + off_codes, layer.steps, Experts, hidden, inter, true);
            if (const hipError_t e = routed_iu4a4::enqueue_planned<Experts, TopK>(tables, rows, input, act, image, b, s); e != hipSuccess)
                return e;
        } else {
            if (const hipError_t e = encode(layer, s); e != hipSuccess) return e;
            auto* codes = codes_of(layer, s);
            if (const hipError_t e = hipMemsetAsync(status, 0, sizeof(unsigned), s); e != hipSuccess) return e;
            const csr::Image image = csr::stream_image(codes, layer.steps, Experts, hidden, inter, true);
            if (const hipError_t e = routed_iu4a4::enqueue<Experts, TopK>(ids, rows, capacity, input, act, image, b, s); e != hipSuccess)
                return e;
        }
        if (flag) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (status_flag_kernel<0U>), dim3(1), dim3(32), 0, s, static_cast<const unsigned*>(status), flag, mask);
            return hipGetLastError();
        }
        return hipSuccess;
    }
};

// Routes [rows][TopK] ids then [rows][TopK] FP32 weights (the layout of an engine's device route table) -> ids and weights of
// each row in ascending expert id (the order of the engines' own combine; ids of a valid row are distinct).
template <unsigned TopK>
__global__ __launch_bounds__(256) void sort_routes_kernel(const std::uint32_t* routes, unsigned rows, std::uint32_t* ids_out,
                                                                 float* w_out) {
    const unsigned r = blockIdx.x * 256U + threadIdx.x;
    if (r >= rows) return;
    std::uint32_t id[TopK];
    float w[TopK];
#pragma unroll
    for (unsigned k = 0; k < TopK; ++k) {
        id[k] = routes[std::size_t{r} * TopK + k];
        w[k] = __uint_as_float(routes[std::size_t{rows} * TopK + std::size_t{r} * TopK + k]);
    }
#pragma unroll
    for (unsigned i = 1; i < TopK; ++i)
#pragma unroll
        for (unsigned j = i; j > 0; --j)
            if (id[j - 1U] > id[j]) {
                const std::uint32_t ti = id[j - 1U];
                id[j - 1U] = id[j];
                id[j] = ti;
                const float tw = w[j - 1U];
                w[j - 1U] = w[j];
                w[j] = tw;
            }
#pragma unroll
    for (unsigned k = 0; k < TopK; ++k) {
        ids_out[std::size_t{r} * TopK + k] = id[k];
        w_out[std::size_t{r} * TopK + k] = w[k];
    }
}

// Routed experts and ONE shared expert (an engine whose incumbent call cannot run the shared expert alone), both on the rotated
// body, then the engine's ordered combine: y = (sum over the row's experts in ascending id of fma(w, e, .)) + shared, the
// CombineForm::fma_f32 of moe_core/route_wave_kernel.hpp. The shared expert is a one-expert bank (Pass<1, 1>, every row to
// expert 0). Buffers for at most `capacity` rows; routes as sort_routes_kernel.
template <unsigned Experts, unsigned TopK, unsigned Hidden>
struct RoutedWithShared {
    Pass<Experts, TopK> routed;
    Pass<1U, 1U> shared;
    std::uint8_t* aux{};  // sorted ids [cap][TopK], sorted weights [cap][TopK], zero ids [cap]
    unsigned capacity{};
    hipError_t create(unsigned cap, unsigned inter) {
        if (aux || cap == 0U) return hipErrorInvalidValue;
        hipError_t e = routed.create(cap, Hidden, inter);
        if (e == hipSuccess) e = shared.create(cap, Hidden, inter);
        if (e == hipSuccess) e = hipMalloc(reinterpret_cast<void**>(&aux), std::size_t{cap} * (2U * TopK + 1U) * 4U);
        if (e == hipSuccess) e = hipMemset(aux + std::size_t{cap} * 2U * TopK * 4U, 0, std::size_t{cap} * 4U);
        if (e != hipSuccess) {
            release();
            return e;
        }
        capacity = cap;
        return hipSuccess;
    }
    void release() {
        routed.release();
        shared.release();
        (void)hipFree(aux);
        aux = nullptr;
        capacity = 0;
    }
    [[nodiscard]] bool ready() const noexcept { return aux != nullptr; }
    // Resident codes of `count` layers in both banks (Pass::reserve_slots, all or none); slot_bytes() per layer.
    [[nodiscard]] std::size_t slot_bytes() const noexcept { return routed.codes_bytes() + shared.codes_bytes(); }
    hipError_t reserve_slots(unsigned count) {
        hipError_t e = routed.reserve_slots(count);
        if (e == hipSuccess) e = shared.reserve_slots(count);
        if (e != hipSuccess) {
            routed.release_slots();
            shared.release_slots();
        }
        return e;
    }
    [[nodiscard]] unsigned slots_used() const noexcept { return routed.slots.used(); }
    // Both banks' codes (Pass::encode: once per layer and stream). run() calls it too; an engine calls it first to time the
    // encode apart from the pass. *encoded (optional): whether any bank enqueued an encode.
    hipError_t encode(const Layer& routed_layer, const Layer& shared_layer, hipStream_t s, bool* encoded = nullptr) const {
        bool r = false, sh = false;
        hipError_t e = routed.encode(routed_layer, s, &r);
        if (e == hipSuccess) e = shared.encode(shared_layer, s, &sh);
        if (encoded) *encoded = r || sh;
        return e;
    }
    template <class Input, class Act>
    hipError_t run(const Layer& routed_layer, const Layer& shared_layer, const std::uint32_t* routes, unsigned rows, const Input& input,
                   const Act& act, unsigned* flag, unsigned mask, float* out, hipStream_t s) const {
        if (!aux || !routes || !out || rows == 0U || rows > capacity) return hipErrorInvalidValue;
        auto* ids = reinterpret_cast<std::uint32_t*>(aux);
        auto* w = reinterpret_cast<float*>(aux + std::size_t{capacity} * TopK * 4U);
        const auto* zeros = reinterpret_cast<const std::uint32_t*>(aux + std::size_t{capacity} * 2U * TopK * 4U);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (sort_routes_kernel<TopK>), dim3((rows + 255U) / 256U), dim3(256), 0, s, routes, rows, ids, w);
        if (const hipError_t e = hipGetLastError(); e != hipSuccess) return e;
        if (const hipError_t e = routed.run(routed_layer, ids, rows, input, act, flag, mask, s); e != hipSuccess) return e;
        if (const hipError_t e = shared.run(shared_layer, zeros, rows, input, act, flag, mask, s); e != hipSuccess) return e;
        moe_core::enqueue_combine<moe::CombineForm::fma_f32, TopK, Hidden>(w, routed.eo(), shared.eo(), out, rows, s);
        return hipGetLastError();
    }
};

}  // namespace strix::moe_core::exl3_rot
#endif
