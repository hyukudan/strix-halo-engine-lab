#pragma once
// CSR binding of the rotated integer W4A4 expert class (grouped-iu4a4-rot, contract core/iu4a4_rot.hpp) for engines whose
// routed prefill plan is an expert-major CSR of (prompt row, slot) assignments and whose experts are stored in any format
// the host can dequantise (GGUF banks). No kernel of its own for the GEMMs: gate / up and down are the grouped trait of
// core/iu4a4_dense.hpp (v_wmma_i32_16x16x16_iu4), the body Inkling2 (moe_core/grouped_iu4a4.hpp) and ERNIE
// (moe_core/grouped_row_iu4.hpp) run. FAST / TURBO class only: bits differ from every FP16 form; tier by gate v2.
//
//   weights      once at load, on the host: every expert matrix is dequantised to FP32 (the format's reference
//                arithmetic), optionally smoothed (lowprec::a4 folds), and requantised per output and 128-input block by
//                iu4a4_rot::requantise_values (fwht128, then the amax or mse_clip step, codes in [-7, 7]). Gate and up
//                form ONE image of 2 x intermediate outputs in the paired column order (iu4a4_rot::paired_column), so the
//                SwiGLU epilogue meets gate and up of an output in one lane.
//   activations  iu4a4_rot::quantise_row per row: the prompt rows once per call (gate / up read them through the plan's
//                assignment -> row map), then the activated rows h in plan order (down).
//   product      iu4a4_rot::dot per output: per activation group of 32 inputs one integer multiply-add, per 128-input
//                block one convert and one FMA with the weight step, one multiply by the row base at the end.
//   passes       full: prologue (FP32 token rows, destination map), token image, gate / up (h = activation(gate, up), FP32,
//                plan order), h image, non-finite check, down (round(y) stored at the destination row of each position).
//                gate / up only (a layer whose down keeps its incumbent kernel): after gate / up one launch copies each
//                h row to its destination row and hands the max |h| of every position to the view.
#include "core/iu4a4_rot.hpp"
#include "strix/msvc_math_builtins.hpp"
#include "strix/moe/grouped_iu4_g64_class.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strix::moe_core::grouped_iu4a4_csr {

namespace rot = strix::core::iu4a4_rot;
inline constexpr unsigned kTileRows = 128U;  // rows per plan tile = one CTA of the grouped GEMM

[[nodiscard]] constexpr rot::WeightRule weight_rule(lowprec::a4::WeightRule rule) noexcept {
    return rule == lowprec::a4::WeightRule::mse_clip ? rot::WeightRule::mse_clip : rot::WeightRule::amax;
}
// Widest activation row of a pass: the row quantiser the binding runs (enqueue_quantise_rows, row_schedule: one wave per
// row up to 512 inputs, one CTA per row above) keeps a row in one CTA up to core::iu4a4_dense
// kCtaInputs = 24,576 inputs (checked by a static_assert in the HIP section).
inline constexpr unsigned kMaxWidth = grouped_iu4_g64::kRotMaxWidth;
[[nodiscard]] constexpr bool supported(unsigned hidden, unsigned intermediate) noexcept {
    return rot::dense_shape(hidden, 2U * intermediate) && (2U * intermediate) % 32U == 0U && rot::dense_shape(intermediate, hidden) &&
           hidden <= kMaxWidth && intermediate <= kMaxWidth;
}
// Step of output n, block b, in the order the GEMM stages them (= core::iu4a4_dense::step_index; the device test checks it).
[[nodiscard]] constexpr std::size_t step_index(unsigned b, unsigned n, unsigned outputs) noexcept {
    return ((std::size_t{b} * (outputs / 16U) + n / 16U) * 2U + (n % 2U)) * 8U + (n % 16U) / 2U;
}
// Rotated image of one matrix of `in` inputs and n outputs. row(source_row, out): the `in` FP32 values of a stored row;
// rotated column c reads source row paired_column(c, pair_rows) (pair_rows = 0: row c). codes: in * n / 2 bytes, zeroed
// by the caller; steps: n * (in / 128) floats.
template <class Row>
inline void build_matrix(const Row& row, unsigned in, unsigned n, unsigned pair_rows, rot::WeightRule rule, std::uint8_t* codes,
                         float* steps) {
    std::vector<float> w(in);
    for (unsigned c = 0; c < n; ++c) {
        row(pair_rows != 0U ? rot::paired_column(c, pair_rows) : c, w.data());
        for (unsigned b = 0; b < in / rot::kBlock; ++b) {
            const float* block = w.data() + std::size_t{b} * rot::kBlock;
            steps[step_index(b, c, n)] = rot::requantise_values([block](unsigned i) { return block[i]; }, b, c, n, codes, rule);
        }
    }
}
// The steps of build_matrix only (no codes): the same rotated block and the same weight_step, so every step is bitwise
// build_matrix's (a streamed image encodes its codes at these steps on the device).
template <class Row>
inline void build_steps(const Row& row, unsigned in, unsigned n, unsigned pair_rows, rot::WeightRule rule, float* steps) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    std::vector<float> w(in);
    float v[rot::kBlock];
    for (unsigned c = 0; c < n; ++c) {
        row(pair_rows != 0U ? rot::paired_column(c, pair_rows) : c, w.data());
        for (unsigned b = 0; b < in / rot::kBlock; ++b) {
            for (unsigned i = 0; i < rot::kBlock; ++i) v[i] = w[std::size_t{b} * rot::kBlock + i];
            core::a4_tiles::fwht128(v);
            steps[step_index(b, c, n)] = rot::weight_step(v, rule);
        }
    }
}
// CPU reference of one output (iu4a4_rot::dot on an image in the staged step order). Compile without FP contraction.
[[nodiscard]] inline float dot(const std::int8_t* acodes, const std::uint8_t* u, float base, const std::uint8_t* codes,
                               const float* steps, unsigned in, unsigned n, unsigned col) {
    std::int32_t c = 0;
    float acc = 0.0F;
    for (unsigned b = 0; b < in / rot::kBlock; ++b) {
        const rot::BlockCoef bc = rot::block_coef(u + b * rot::kGroupsPerBlock);
        std::int32_t t = bc.lead * c;
        for (unsigned g = 0; g < rot::kGroupsPerBlock; ++g) {
            for (unsigned i = 0; i < rot::kGroupA; ++i) {
                const unsigned k = b * rot::kBlock + g * rot::kGroupA + i;
                c += int{acodes[k]} * rot::pack_code(codes, k, col, n);
            }
            t += bc.e[g] * c;
        }
        acc = ::fmaf(static_cast<float>(t), steps[step_index(b, col, n)], acc);
    }
    return acc * base;
}

// Resident image of one layer's experts (device addresses). gate_up: expert e at codes + e * code_bytes(hidden, 2 I),
// steps + e * rot_step_count(hidden, 2 I); down likewise with (I, hidden), null when the layer's down is not in the class.
struct Image {
    const std::uint8_t* gate_up_codes{};
    const float* gate_up_steps{};
    const std::uint8_t* down_codes{};
    const float* down_steps{};
    const float* gate_inv_s{};  // optional [hidden]: the 1 / s of a gate / up smoothing fold, multiplied into the token rows
    unsigned experts{}, hidden{}, intermediate{};
};

// Device workspace of one pass over `rows` prompt rows and `assignments` positions, 256-byte aligned parts.
constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255U) / 256U * 256U; }
constexpr std::size_t padded(std::size_t rows) noexcept { return (rows + 15U) / 16U * 16U; }
struct Workspace {
    std::size_t x{}, token_codes{}, token_u{}, token_base{}, inner_codes{}, inner_u{}, inner_base{}, h{}, map{}, bytes{};
};
[[nodiscard]] constexpr Workspace workspace(unsigned rows, unsigned assignments, unsigned hidden, unsigned intermediate) noexcept {
    Workspace w{};
    std::size_t at = 0;
    const auto take = [&](std::size_t bytes) { const std::size_t o = at; at += align256(bytes); return o; };
    w.x = take(std::size_t{rows} * hidden * 4U);
    w.token_codes = take(padded(rows) * hidden / 2U);
    w.token_u = take(padded(rows) * (hidden / rot::kBlock) * 4U);
    w.token_base = take(padded(rows) * 4U);
    w.inner_codes = take(padded(assignments) * intermediate / 2U);
    w.inner_u = take(padded(assignments) * (intermediate / rot::kBlock) * 4U);
    w.inner_base = take(padded(assignments) * 4U);
    w.h = take(std::size_t{assignments} * intermediate * 4U);
    w.map = take(std::size_t{assignments} * 4U);
    w.bytes = at;
    return w;
}
// Streamed image (HIP section: enqueue_stream_gguf): the weight steps of a layer (one FP32 per output and 128 inputs, the
// only part of the image that needs the weight rule's search) stay resident, built at load; the 4-bit codes are encoded
// right before each pass, from the stored experts at those steps, into one layer scratch. Bitwise the resident image.
struct StreamLayout {
    std::size_t gate_up_codes{}, down_codes{}, bytes{};
};
[[nodiscard]] constexpr StreamLayout stream_layout(unsigned experts, unsigned hidden, unsigned inter, bool down) noexcept {
    StreamLayout l{};
    std::size_t at = 0;
    const auto take = [&](std::size_t bytes) { const std::size_t o = at; at += align256(bytes); return o; };
    l.gate_up_codes = take(std::size_t{experts} * grouped_iu4_g64::code_bytes(hidden, 2U * inter));
    if (down) l.down_codes = take(std::size_t{experts} * grouped_iu4_g64::code_bytes(inter, hidden));
    l.bytes = at;
    return l;
}
// Resident step table of one layer: gate / up steps (experts x rot_step_count(hidden, 2 inter)), then down steps.
[[nodiscard]] constexpr std::size_t step_table_floats(unsigned experts, unsigned hidden, unsigned inter, bool down) noexcept {
    return std::size_t{experts} *
           (grouped_iu4_g64::rot_step_count(hidden, 2U * inter) + (down ? grouped_iu4_g64::rot_step_count(inter, hidden) : 0U));
}
// The Image of a layer scratch (codes) and its resident step table.
[[nodiscard]] inline Image stream_image(std::uint8_t* scratch, const float* steps, unsigned experts, unsigned hidden, unsigned inter,
                                        bool down, const float* gate_inv_s = nullptr) {
    const StreamLayout l = stream_layout(experts, hidden, inter, down);
    const float* down_steps = steps + std::size_t{experts} * grouped_iu4_g64::rot_step_count(hidden, 2U * inter);
    return {scratch + l.gate_up_codes, steps, down ? scratch + l.down_codes : nullptr, down ? down_steps : nullptr, gate_inv_s, experts,
            hidden, inter};
}
// GGUF types the device decodes (hip_ggml block_element): X(ggml type).
#define STRIX_W4A4_STREAM_GGUF_TYPES(X) X(2) X(6) X(8) X(10) X(11) X(12) X(13) X(14) X(16) X(18) X(20) X(21) X(22) X(23) X(42)
[[nodiscard]] constexpr bool gguf_streamable(std::uint32_t type) noexcept {
    switch (type) {
#define STRIX_W4A4_STREAM_CASE(T) case T:
        STRIX_W4A4_STREAM_GGUF_TYPES(STRIX_W4A4_STREAM_CASE) return true;
#undef STRIX_W4A4_STREAM_CASE
        default: return false;
    }
}
#if defined(__HIPCC__)
#define STRIX_CSR_HD __host__ __device__
#else
#define STRIX_CSR_HD
#endif
// The A4 code of a rounded quotient q = rint(value / step), the clamp of core::integer_math::a4_code_f by max / min: q in
// [-7, 7] as is, beyond it +-7, a NaN quotient 0. a4_code_f(value, step) == a4_code_of_rint(rint(value / step)) for every
// value and step, bit for bit (host test). The scalar statement of the min / max clamp that integer_math::a4_codes_f (the
// stream encoder's filtered division) applies to its non-NaN quotients.
STRIX_CSR_HD inline int a4_code_of_rint(float q) {
#if defined(_MSC_VER) && !defined(__clang__)
    const float c = std::fmin(std::fmax(q, -7.0F), 7.0F);
#else
    const float c = __builtin_fminf(__builtin_fmaxf(q, -7.0F), 7.0F);
#endif
    return q == q ? static_cast<int>(c) : 0;
}
// Codes c[0 .. 7] in [-8, 7] as the nibbles of one word (code j at bits 4 j .. 4 j + 3, two's complement): the codes summed
// in base 16 by Horner, then every digit moved from [-8, 7] to [0, 15] by one biased add (no carry crosses a biased digit)
// and back by an xor of the bias. Equals the OR of (c[j] & 15) << 4 j for every such c (host test).
STRIX_CSR_HD constexpr std::uint32_t pack_codes8(const int (&c)[8]) {
    std::uint32_t w = 0;
    for (unsigned j = 8U; j-- > 0U;) w = (w << 4U) + static_cast<std::uint32_t>(c[j]);
    return (w + 0x88888888U) ^ 0x88888888U;
}
#undef STRIX_CSR_HD
[[nodiscard]] constexpr unsigned max_tiles(unsigned assignments, unsigned experts) noexcept {
    const unsigned whole = experts + (assignments + kTileRows - 1U) / kTileRows;
    return assignments < whole ? assignments : whole;
}

}  // namespace strix::moe_core::grouped_iu4a4_csr

// A device TU that needs the host contract above only defines STRIX_GROUPED_IU4A4_CSR_CONTRACT_ONLY: the launchers below
// and of core/iu4a4_dense.hpp are not templates, so every TU that sees them emits the kernels they name.
#if defined(__HIPCC__) && !defined(STRIX_GROUPED_IU4A4_CSR_CONTRACT_ONLY)
#include "core/iu4a4_dense.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/hip_ggml_weight_formats.hpp"

// View (the model adapter; trivially copyable, device members):
//   unsigned tile_count() const                 tiles of the plan, 0 when the plan failed
//   Tile tile(unsigned t) const                 {expert, first position, rows <= kTileRows}
//   const std::uint32_t* token_rows() const     position -> prompt row
//   float input(unsigned row, unsigned k) const FP32 value of input k of prompt row `row`
//   void fail_row(unsigned row) const           a non-finite input / activation of that prompt row
//   void fail_plan() const                      a tile outside the image or the positions (nothing of it is stored)
//   float activation(float gate, float up) const
//   float round(float v) const                  the stored form of one down output
//   std::uint32_t destination(unsigned pos) const   destination row index of position pos (see Destination)
//   void slot_max(unsigned pos, float m) const  gate / up only passes: max |h| of position pos
namespace strix::moe_core::grouped_iu4a4_csr::hip {

namespace dense = core::iu4a4_dense;
// step_index equals dense::step_index (not a constant expression there): the device test compares them.
static_assert(kTileRows == dense::kCtaTilesM * 16U, "a plan tile is one CTA of the grouped GEMM");

struct Tile { std::uint32_t expert, first, rows; };

// Two sources, as the kernel keeps what a source reads live across its K loop (it sits at 256 VGPRs): the gather side
// (gate / up: activation rows through the position -> prompt row map, outputs in plan order) and the scatter side (down:
// activation rows in plan order, outputs at the destination row of each position).
template <class View>
struct Operands {
    View v;
    const std::uint8_t* codes;
    const float* steps;
    std::size_t code_stride, step_stride;
    unsigned in, n, experts, assignments;
    float* out;
    std::size_t out_row;
    __device__ __forceinline__ bool active(unsigned t) const { return t < v.tile_count(); }
    // The tile, or rows = 0 when it names an expert outside the image or positions outside the pass.
    __device__ __forceinline__ Tile admit(unsigned t) const {
        const auto tile = v.tile(t);
        if (tile.expert < experts && tile.rows != 0U && tile.rows <= kTileRows && tile.first <= assignments &&
            tile.rows <= assignments - tile.first)
            return {tile.expert, tile.first, tile.rows};
        v.fail_plan();
        return {0U, 0U, 0U};
    }
    __device__ __forceinline__ dense::Weights weights(unsigned expert) const {
        return {codes + std::size_t{expert} * code_stride, steps + std::size_t{expert} * step_stride, in, n};
    }
};
template <class View>
struct GatherSource : Operands<View> {
    __device__ __forceinline__ dense::GroupCta bind(unsigned t) const {
        const Tile tile = this->admit(t);
        if (tile.rows == 0U) return {};  // no rows: the CTA leaves before its first barrier
        return {this->weights(tile.expert), this->v.token_rows(), tile.first, tile.rows,
                this->out + std::size_t{tile.first} * this->out_row, this->out_row, nullptr};
    }
};
template <class View>
struct ScatterSource : Operands<View> {
    const std::uint32_t* out_map;  // destination row of a position
    __device__ __forceinline__ dense::GroupCta bind(unsigned t) const {
        const Tile tile = this->admit(t);
        if (tile.rows == 0U) return {};
        return {this->weights(tile.expert), nullptr, tile.first, tile.rows, this->out, this->out_row, nullptr};
    }
    __device__ __forceinline__ std::size_t output_row(const dense::GroupCta& g, unsigned r) const { return out_map[g.first + r]; }
};
template <class View>
struct Swiglu {
    static constexpr bool kPaired = true;
    View v;
    __device__ __forceinline__ float operator()(float gate, float up) const { return v.activation(gate, up); }
};
template <class View>
struct Rounded : dense::PlainOut {
    View v;
    __device__ __forceinline__ float round(float value) const { return v.round(value); }
};

// Token rows as FP32 (times the optional 1 / s of a gate / up smoothing fold) and the destination map of the positions.
template <class View>
__global__ __launch_bounds__(256) void prologue_kernel(View v, unsigned rows, unsigned hidden, unsigned assignments,
                                                       const float* inv_s, float* x, std::uint32_t* map) {
#pragma clang fp contract(off)
    const std::size_t id = std::size_t{blockIdx.x} * 256U + threadIdx.x;
    if (id < assignments) map[id] = v.destination(static_cast<unsigned>(id));
    const std::size_t quads = std::size_t{rows} * (hidden / 4U);
    for (std::size_t q = id; q < quads; q += std::size_t{gridDim.x} * 256U) {
        const unsigned r = static_cast<unsigned>(q / (hidden / 4U)), k = static_cast<unsigned>(q % (hidden / 4U)) * 4U;
        bool bad = false;
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            const float value = v.input(r, k + j);
            bad = bad || !isfinite(value);
            x[std::size_t{r} * hidden + k + j] = inv_s ? value * inv_s[k + j] : value;
        }
        if (bad) v.fail_row(r);
    }
}
// A non-finite activated row has a non-finite base (iu4a4_rot::quantise_row): fail its prompt row.
template <class View>
__global__ __launch_bounds__(256) void check_kernel(View v, unsigned assignments, const float* base) {
    const unsigned a = blockIdx.x * 256U + threadIdx.x;
    if (a < assignments && !isfinite(base[a])) v.fail_row(v.token_rows()[a]);
}
// Gate / up only passes: one wave per position copies its h row (plan order) to its destination row and hands max |h|
// to the view.
template <class View>
__global__ __launch_bounds__(256) void slot_rows_kernel(View v, unsigned assignments, unsigned intermediate, const float* h,
                                                        float* dest, std::size_t unit, const std::uint32_t* map) {
    const unsigned a = blockIdx.x * 8U + threadIdx.x / 32U, lane = threadIdx.x & 31U;
    if (a >= assignments) return;
    const float* row = h + std::size_t{a} * intermediate;
    float* out = dest + std::size_t{map[a]} * unit;
    float m = 0.0F;
    bool bad = false;
    for (unsigned k = lane; k < intermediate; k += 32U) {
        const float value = row[k];
        out[k] = value;
        bad = bad || !isfinite(value);
        m = fmaxf(m, fabsf(value));
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta /= 2) m = fmaxf(m, __shfl_xor(m, delta));
    if (bad) v.fail_row(v.token_rows()[a]);
    if (lane == 0U) v.slot_max(a, m);
}

struct Status {
    hipError_t status;
    const char* stage;
};
// Destination rows of a pass: row of position p at base + view.destination(p) * unit floats (unit * 4 bytes and base
// 16-byte aligned keep the 16-byte stores of the epilogue).
struct Destination {
    float* base;
    std::size_t unit;
};

// One pass on stream s (see the header). down = true: full pass, `dest` takes the down outputs (hidden values per
// position). down = false: `dest` takes h (intermediate values per position) and the view receives slot_max.
// ws: workspace(rows, assignments, hidden, intermediate).bytes, 256-byte aligned. tiles: grid bound on live tiles
// (max_tiles). between(): after the gate / up launch is enqueued (full passes).
template <class View, class Between>
inline Status launch(const View& view, const Image& image, unsigned rows, unsigned assignments, unsigned tiles, bool down,
                     Destination dest, std::uint8_t* ws, hipStream_t s, Between between) {
    const unsigned hidden = image.hidden, inter = image.intermediate;
    if (!ws || reinterpret_cast<std::uintptr_t>(ws) % 256U != 0U || rows == 0U || assignments == 0U || tiles == 0U ||
        !supported(hidden, inter) || image.experts == 0U || !image.gate_up_codes || !image.gate_up_steps ||
        (down && (!image.down_codes || !image.down_steps)) || !dest.base || dest.unit == 0U ||
        !dense::grouped_supported(hidden, 2U * inter, true, tiles, kTileRows) ||
        !dense::grouped_supported(inter, hidden, false, tiles, kTileRows))
        return {hipErrorInvalidValue, "w4a4 rot admission"};
    const Workspace w = workspace(rows, assignments, hidden, inter);
    auto* x = reinterpret_cast<float*>(ws + w.x);
    auto* h = reinterpret_cast<float*>(ws + w.h);
    auto* map = reinterpret_cast<std::uint32_t*>(ws + w.map);
    const dense::Act tokens{ws + w.token_codes, reinterpret_cast<std::uint32_t*>(ws + w.token_u),
                            reinterpret_cast<float*>(ws + w.token_base), rows, hidden};
    const dense::Act inner{ws + w.inner_codes, reinterpret_cast<std::uint32_t*>(ws + w.inner_u),
                           reinterpret_cast<float*>(ws + w.inner_base), assignments, inter};
    const std::size_t work = std::size_t{rows} * (hidden / 4U) > assignments ? std::size_t{rows} * (hidden / 4U) : assignments;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (prologue_kernel<View>), dim3(static_cast<unsigned>((work + 255U) / 256U)), dim3(256), 0, s,
                         view, rows, hidden, assignments, image.gate_inv_s, x, map);
    if (const auto e = hipGetLastError(); e != hipSuccess) return {e, "w4a4 rot prologue"};
    dense::enqueue_quantise_rows(x, hidden, tokens, s);
    if (const auto e = hipGetLastError(); e != hipSuccess) return {e, "w4a4 rot token image"};
    GatherSource<View> gate{};
    static_cast<Operands<View>&>(gate) = {view, image.gate_up_codes, image.gate_up_steps, grouped_iu4_g64::code_bytes(hidden, 2U * inter),
                                          grouped_iu4_g64::rot_step_count(hidden, 2U * inter), hidden, 2U * inter, image.experts,
                                          assignments, h, inter};
    dense::enqueue_grouped_gemm(gate, tiles, kTileRows, 2U * inter, tokens, s, Swiglu<View>{view});
    if (const auto e = hipGetLastError(); e != hipSuccess) return {e, "w4a4 rot paired gate/up"};
    if (!down) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (slot_rows_kernel<View>), dim3((assignments + 7U) / 8U), dim3(256), 0, s, view, assignments,
                             inter, static_cast<const float*>(h), dest.base, dest.unit, static_cast<const std::uint32_t*>(map));
        return {hipGetLastError(), "w4a4 rot slot rows"};
    }
    between();
    dense::enqueue_quantise_rows(h, inter, inner, s);
    if (const auto e = hipGetLastError(); e != hipSuccess) return {e, "w4a4 rot h image"};
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (check_kernel<View>), dim3((assignments + 255U) / 256U), dim3(256), 0, s, view, assignments,
                         static_cast<const float*>(inner.base));
    if (const auto e = hipGetLastError(); e != hipSuccess) return {e, "w4a4 rot h check"};
    ScatterSource<View> dn{};
    static_cast<Operands<View>&>(dn) = {view, image.down_codes, image.down_steps, grouped_iu4_g64::code_bytes(inter, hidden),
                                        grouped_iu4_g64::rot_step_count(inter, hidden), inter, hidden, image.experts, assignments,
                                        dest.base, dest.unit};
    dn.out_map = map;
    Rounded<View> rounded{};
    rounded.v = view;
    dense::enqueue_grouped_gemm(dn, tiles, kTileRows, hidden, inner, s, rounded);
    return {hipGetLastError(), "w4a4 rot down"};
}

// ---- Streamed image: the codes of the layer's rot image encoded right before its pass, from the stored experts, at the
// layer's resident steps (see stream_layout). The rule is the resident build's (build_matrix: the source row of rotated
// column c, the folds in the host order; codes = a4_code_f of the rotated value at the block's step, the codes
// requantise_values left at that step); only the element decode runs on the device (hip_ggml block_element, or the
// engine's own Source).
//
// One half-wave per (column, block) and expert, in the lane form of the rotation the activation quantisers run
// (a4_tiles::Emu<32, true>::fwht, bitwise iu4a4_rot's fwht128): lane l of the half holds inputs 8 l .. 8 l + 7 of the
// block, so a lane decodes 8 values, rotates them with its 15 partners and writes its 8 codes as the 4 adjacent bytes
// pack_byte gives them. No lane holds a whole block (no scratch); the step is read, never searched.
// Src::column(e, col, b) -> a functor f(i) = input b * kBlock + i of the source column that becomes rotated column col of
// expert e (folds applied).
static_assert(kMaxWidth <= dense::detail::kCtaInputs, "the binding's row quantiser holds a row of kMaxWidth inputs in one CTA");
// The 8 inputs i0 .. i0 + 7 of a lane: a column with run8 (the stored GGUF sources: one scale decode per run) fills them at
// once, any other column value by value; both give the same bits.
template <class Column>
__device__ __forceinline__ auto column_run8(const Column& c, unsigned i0, float (&v)[8], int) -> decltype(c.run8(i0, v), void()) {
    c.run8(i0, v);
}
template <class Column>
__device__ __forceinline__ void column_run8(const Column& c, unsigned i0, float (&v)[8], long) {
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) v[j] = c(i0 + j);
}
// One CTA = 16 rotated columns of one block of one expert (grid n / 16 x in / 128 x experts, n % 16 == 0 by dense_shape): col,
// b and e come from the grid (the traversal order of a flat item = b * n + col), every half-wave is live. In-expert code and
// step offsets are 32-bit (enqueue_stream_matrix checks the expert's code bytes and step count).
// Lo: the image's lowest weight code (rot::weight_code_min of its rule: -7, or -8 for mse_s16).
template <class Src, int Lo = -7>
__global__ __launch_bounds__(256) void stream_codes_kernel(Src src, unsigned n, std::uint8_t* __restrict__ codes,
                                                           const float* __restrict__ steps, std::size_t code_stride,
                                                           std::size_t step_stride) {
#pragma clang fp contract(off)
    const unsigned col = blockIdx.x * 16U + threadIdx.x / 16U, sub = threadIdx.x % 16U, b = blockIdx.y, e = blockIdx.z;
    float v[8];
    column_run8(src.column(e, col, b), sub * 8U, v, 0);
    core::a4_tiles::Emu<32U, true>::fwht(v);
    const float step = steps[std::size_t{e} * step_stride + static_cast<std::uint32_t>(step_index(b, col, n))];
    int c[8];
    core::integer_math::a4_codes_f<Lo>(v, step, c);  // rot::weight_code of each value, one division per lane
    // Inputs k .. k + 7 (k = b * 128 + 8 sub, k % 16 = 0 or 8) are bytes pack_byte(k) .. + 3 of the column: nibble k & 1.
    *reinterpret_cast<std::uint32_t*>(codes + std::size_t{e} * code_stride +
                                      static_cast<std::uint32_t>(rot::pack_byte(b * rot::kBlock + sub * 8U, col, n))) = pack_codes8(c);
}
// The kernels' grid and 32-bit in-expert offsets: one expert's codes and steps below 2^32.
[[nodiscard]] inline bool stream_grid_fits(unsigned experts, unsigned in, unsigned n) {
    return experts != 0U && experts <= 65535U && rot::dense_shape(in, n) && grouped_iu4_g64::code_bytes(in, n) <= 0xFFFFFFFFULL &&
           grouped_iu4_g64::rot_step_count(in, n) <= 0xFFFFFFFFULL;
}
// rule: the rule the steps were searched under (only its code range enters the encode; amax and mse_clip share [-7, 7]).
template <class Src>
inline hipError_t enqueue_stream_matrix(const Src& src, unsigned experts, unsigned in, unsigned n, std::uint8_t* codes,
                                        const float* steps, hipStream_t s, rot::WeightRule rule = rot::WeightRule::amax) {
    if (!stream_grid_fits(experts, in, n) || !codes || !steps || reinterpret_cast<std::uintptr_t>(codes) % 4U != 0U)
        return hipErrorInvalidValue;
    if (rot::weight_code_min(rule) == -8)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (stream_codes_kernel<Src, -8>), dim3(n / 16U, in / rot::kBlock, experts), dim3(256), 0, s, src,
                             n, codes, steps, grouped_iu4_g64::code_bytes(in, n), grouped_iu4_g64::rot_step_count(in, n));
    else
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (stream_codes_kernel<Src>), dim3(n / 16U, in / rot::kBlock, experts), dim3(256), 0, s, src, n,
                             codes, steps, grouped_iu4_g64::code_bytes(in, n), grouped_iu4_g64::rot_step_count(in, n));
    return hipGetLastError();
}

// iu4a4_rot::weight_step in the lane form of the rotation (a half-wave holds one rotated block, lane `sub` its inputs
// 8 sub .. 8 sub + 7; all 16 lanes active), bit for bit: the block maximum is order-free (a NaN never wins a comparison),
// and every candidate's error is summed in ascending input order, one running sum handed from lane to lane (lane l extends
// it by its 8 terms, in order). Every lane returns the block's step.
__device__ __forceinline__ float lane_weight_step(const float (&v)[8], rot::WeightRule rule) {
#pragma clang fp contract(off)
    float amax = 0.0F;
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) amax = core::a4_tiles::fabs_(v[j]) > amax ? core::a4_tiles::fabs_(v[j]) : amax;
#pragma unroll
    for (unsigned d = 1; d < 16U; d *= 2U) {
        const float o = __shfl_xor(amax, static_cast<int>(d), 32);
        amax = o > amax ? o : amax;
    }
    float step = core::integer_math::a4_step_f(amax);
    if (rule == rot::WeightRule::amax) return step;
    float best = 0.0F;
    for (unsigned c = 0; c < rot::weight_candidates(rule); ++c) {
        const float s = rot::weight_candidate(amax, c, rule);
        int code[8];
        if (rule == rot::WeightRule::mse_s16) core::integer_math::a4_codes_f<-8>(v, s, code);  // rot::weight_code, one division
        else core::integer_math::a4_codes_f(v, s, code);  // a4_code_f of each value, one division per lane and candidate
        float dd[8];
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const float d = v[j] - s * static_cast<float>(code[j]);
            dd[j] = d * d;
        }
        float acc = 0.0F;
        for (unsigned l = 0; l < 16U; ++l) {
            float t = acc;
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) t += dd[j];
            acc = __shfl(t, static_cast<int>(l), 16);
        }
        if (c == 0U || acc < best) {  // strict: the first (widest) candidate wins a tie; a NaN error never wins
            best = acc;
            step = s;
        }
    }
    return step;
}
// The resident steps of a streamed image on the device: stream_codes_kernel's items (the same source decode and lane
// rotation), the step of each block searched under `rule` (lane_weight_step) instead of read. Bitwise build_matrix's steps
// on the same source values, so the codes the pass encodes at them are the resident build's codes.
template <class Src>
__global__ __launch_bounds__(256) void stream_steps_kernel(Src src, unsigned n, float* __restrict__ steps, std::size_t step_stride,
                                                           rot::WeightRule rule) {
#pragma clang fp contract(off)
    // stream_codes_kernel's grid: every half-wave is live, so the shuffles below stay inside live halves.
    const unsigned col = blockIdx.x * 16U + threadIdx.x / 16U, sub = threadIdx.x % 16U, b = blockIdx.y, e = blockIdx.z;
    float v[8];
    column_run8(src.column(e, col, b), sub * 8U, v, 0);
    core::a4_tiles::Emu<32U, true>::fwht(v);
    const float step = lane_weight_step(v, rule);
    if (sub == 0U) steps[std::size_t{e} * step_stride + static_cast<std::uint32_t>(step_index(b, col, n))] = step;
}
template <class Src>
inline hipError_t enqueue_stream_steps_matrix(const Src& src, unsigned experts, unsigned in, unsigned n, float* steps,
                                              rot::WeightRule rule, hipStream_t s) {
    if (!stream_grid_fits(experts, in, n) || !steps) return hipErrorInvalidValue;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (stream_steps_kernel<Src>), dim3(n / 16U, in / rot::kBlock, experts), dim3(256), 0, s, src, n,
                         steps, grouped_iu4_g64::rot_step_count(in, n), rule);
    return hipGetLastError();
}

// The alignment hip_ggml::block_run8 assumes of a stored block of `type` (__builtin_assume_aligned): 4 bytes for Q2_K
// (84-byte blocks), 2 for IQ2_XXS (66-byte blocks), 1 (byte loads) for every other streamable type.
[[nodiscard]] constexpr std::size_t gguf_block_align(std::uint32_t type) noexcept {
    return type == strix::hip_ggml::type_q2_k ? 4U : (type == strix::hip_ggml::type_iq2_xxs ? 2U : 1U);
}
// Stored GGUF expert banks: expert e, row r of a matrix at base + e * expert_bytes + r * row_bytes (row = one output). The
// in-expert offset is 32-bit (enqueue_stream_gguf checks rows * row_bytes < 2^32).
struct StoredMatrix {
    const std::uint8_t* base{};
    std::size_t expert_bytes{}, row_bytes{};
    __device__ __forceinline__ const std::uint8_t* row(unsigned e, unsigned r) const {
        return base + std::size_t{e} * expert_bytes + r * static_cast<std::uint32_t>(row_bytes);
    }
    [[nodiscard]] bool rows_fit32(unsigned rows) const { return rows == 0U || row_bytes <= 0xFFFFFFFFULL / rows; }
    // Every row address on the block alignment block_run8 assumes (gguf_block_align): base, expert and row strides.
    [[nodiscard]] bool aligned_for(std::uint32_t type) const {
        const std::size_t a = gguf_block_align(type);
        return reinterpret_cast<std::uintptr_t>(base) % a == 0U && expert_bytes % a == 0U && row_bytes % a == 0U;
    }
};
// The smoothing folds of the image, in the host build's order (lowprec::a4 fold_gate_up_smoothing, then
// fold_down_smoothing): gate / up input k times gate_s[k]; up row i times down_inv[e * inter + i] (= 1 / s_i, the host's
// reciprocal); down input i times down_s[e * inter + i]. Null: no fold.
struct Folds {
    const float* gate_s{};
    const float* down_inv{};
    const float* down_s{};
};
template <std::uint32_t Type>
struct GgufPairedSource {  // rotated column c of the paired image reads source row paired_column(c, inter): gate rows, then up
    StoredMatrix gate, up;
    unsigned hidden, inter;
    Folds folds;
    struct Column {
        const std::uint8_t* p;
        const float* gs;  // gate / up input fold, or null
        float inv;        // the up row's down fold (1 / s), applied when `fold`
        bool fold;        // an up row with a down fold: a gate row or no fold skips the product (times 1 is the identity)
        unsigned k0;
        __device__ __forceinline__ float operator()(unsigned i) const {
            const unsigned k = k0 + i;
            float v = strix::hip_ggml::row_element<Type>(p, k);
            if (gs) v *= gs[k];
            return fold ? v * inv : v;  // the host fold order (gate / up fold, then the down fold)
        }
        __device__ __forceinline__ void run8(unsigned i0, float (&v)[8]) const {  // == operator()(i0 + j), bit for bit
            const unsigned k = k0 + i0;
            strix::hip_ggml::row_run8<Type>(p, k, v);
            if (gs) {
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) v[j] *= gs[k + j];
            }
            if (fold) {
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) v[j] = v[j] * inv;
            }
        }
    };
    __device__ __forceinline__ Column column(unsigned e, unsigned col, unsigned b) const {
        const unsigned r = rot::paired_column(col, inter);
        const bool is_up = r >= inter;
        const unsigned row = is_up ? r - inter : r;
        // The matrix is selected before the row address is formed (one product, not one per matrix).
        const StoredMatrix m{is_up ? up.base : gate.base, is_up ? up.expert_bytes : gate.expert_bytes,
                             is_up ? up.row_bytes : gate.row_bytes};
        const bool fold = is_up && folds.down_inv != nullptr;
        const float inv = fold ? folds.down_inv[std::size_t{e} * inter + row] : 1.0F;
        return {m.row(e, row), folds.gate_s, inv, fold, b * rot::kBlock};
    }
};
template <std::uint32_t Type>
struct GgufDownSource {
    StoredMatrix down;
    unsigned inter;
    Folds folds;
    struct Column {
        const std::uint8_t* p;
        const float* s;  // this expert's down fold, or null
        unsigned k0;
        __device__ __forceinline__ float operator()(unsigned i) const {
            const unsigned k = k0 + i;
            const float v = strix::hip_ggml::row_element<Type>(p, k);
            return s ? v * s[k] : v;
        }
        __device__ __forceinline__ void run8(unsigned i0, float (&v)[8]) const {  // == operator()(i0 + j), bit for bit
            const unsigned k = k0 + i0;
            strix::hip_ggml::row_run8<Type>(p, k, v);
            if (s) {
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) v[j] = v[j] * s[k + j];
            }
        }
    };
    __device__ __forceinline__ Column column(unsigned e, unsigned col, unsigned b) const {
        return {down.row(e, col), folds.down_s ? folds.down_s + std::size_t{e} * inter : nullptr, b * rot::kBlock};
    }
};
// The stored routed experts of one layer and their types (gate and up share one type).
struct StoredExperts {
    StoredMatrix gate, up, down;
    std::uint32_t gate_up_type{}, down_type{};
    Folds folds{};
};
// Encode the layer's codes into `scratch` (stream_layout bytes, 256-byte aligned) at its resident steps (step_table_floats,
// the order of stream_image) on stream s; down = false: gate / up only.
// gate_up_rule / down_rule: the rules the resident steps were searched under (enqueue_stream_gguf_steps); only the code
// range of a rule enters the encode, so amax and mse_clip images take the defaults.
inline hipError_t enqueue_stream_gguf(const StoredExperts& w, unsigned experts, unsigned hidden, unsigned inter, bool down,
                                      const float* steps, std::uint8_t* scratch, hipStream_t s,
                                      rot::WeightRule gate_up_rule = rot::WeightRule::amax,
                                      rot::WeightRule down_rule = rot::WeightRule::amax) {
    if (!scratch || !steps || reinterpret_cast<std::uintptr_t>(scratch) % 256U != 0U || !supported(hidden, inter) || !w.gate.base ||
        !w.up.base || (down && !w.down.base) || !gguf_streamable(w.gate_up_type) || (down && !gguf_streamable(w.down_type)) ||
        !w.gate.rows_fit32(inter) || !w.up.rows_fit32(inter) || (down && !w.down.rows_fit32(hidden)) ||
        !w.gate.aligned_for(w.gate_up_type) || !w.up.aligned_for(w.gate_up_type) || (down && !w.down.aligned_for(w.down_type)))
        return hipErrorInvalidValue;
    const StreamLayout l = stream_layout(experts, hidden, inter, down);
    const float* down_steps = steps + std::size_t{experts} * grouped_iu4_g64::rot_step_count(hidden, 2U * inter);
    hipError_t status = hipErrorInvalidValue;
    switch (w.gate_up_type) {
#define STRIX_W4A4_STREAM_CASE(T)                                                                                              \
    case T:                                                                                                                    \
        status = enqueue_stream_matrix(GgufPairedSource<T>{w.gate, w.up, hidden, inter, w.folds}, experts, hidden, 2U * inter, \
                                       scratch + l.gate_up_codes, steps, s, gate_up_rule);                                     \
        break;
        STRIX_W4A4_STREAM_GGUF_TYPES(STRIX_W4A4_STREAM_CASE)
#undef STRIX_W4A4_STREAM_CASE
        default: break;
    }
    if (status != hipSuccess || !down) return status;
    switch (w.down_type) {
#define STRIX_W4A4_STREAM_CASE(T)                                                                                              \
    case T:                                                                                                                    \
        return enqueue_stream_matrix(GgufDownSource<T>{w.down, inter, w.folds}, experts, inter, hidden, scratch + l.down_codes, \
                                     down_steps, s, down_rule);
        STRIX_W4A4_STREAM_GGUF_TYPES(STRIX_W4A4_STREAM_CASE)
#undef STRIX_W4A4_STREAM_CASE
        default: return hipErrorInvalidValue;
    }
}
// The layer's resident step table (step_table_floats floats, the order of stream_image) searched on the device from the
// stored experts on stream s: gate / up under gate_up_rule, down under down_rule (down = false: gate / up only). The
// steps of a host build_matrix (or step_table_from_gguf) of the same decoded values (folds in the host order), bit for
// bit; no host copy of the experts, no synchronisation. A template, so a translation unit that never calls it emits none
// of its kernels.
template <class = void>
inline hipError_t enqueue_stream_gguf_steps(const StoredExperts& w, unsigned experts, unsigned hidden, unsigned inter, bool down,
                                            rot::WeightRule gate_up_rule, rot::WeightRule down_rule, float* steps, hipStream_t s) {
    if (!steps || !supported(hidden, inter) || !w.gate.base || !w.up.base || (down && !w.down.base) || !gguf_streamable(w.gate_up_type) ||
        (down && !gguf_streamable(w.down_type)) || !w.gate.rows_fit32(inter) || !w.up.rows_fit32(inter) ||
        (down && !w.down.rows_fit32(hidden)) || !w.gate.aligned_for(w.gate_up_type) || !w.up.aligned_for(w.gate_up_type) ||
        (down && !w.down.aligned_for(w.down_type)))
        return hipErrorInvalidValue;
    float* down_steps = steps + std::size_t{experts} * grouped_iu4_g64::rot_step_count(hidden, 2U * inter);
    hipError_t status = hipErrorInvalidValue;
    switch (w.gate_up_type) {
#define STRIX_W4A4_STREAM_CASE(T)                                                                                                    \
    case T:                                                                                                                          \
        status = enqueue_stream_steps_matrix(GgufPairedSource<T>{w.gate, w.up, hidden, inter, w.folds}, experts, hidden, 2U * inter, \
                                             steps, gate_up_rule, s);                                                                \
        break;
        STRIX_W4A4_STREAM_GGUF_TYPES(STRIX_W4A4_STREAM_CASE)
#undef STRIX_W4A4_STREAM_CASE
        default: break;
    }
    if (status != hipSuccess || !down) return status;
    switch (w.down_type) {
#define STRIX_W4A4_STREAM_CASE(T)                                                                                            \
    case T:                                                                                                                  \
        return enqueue_stream_steps_matrix(GgufDownSource<T>{w.down, inter, w.folds}, experts, inter, hidden, down_steps, \
                                           down_rule, s);
        STRIX_W4A4_STREAM_GGUF_TYPES(STRIX_W4A4_STREAM_CASE)
#undef STRIX_W4A4_STREAM_CASE
        default: return hipErrorInvalidValue;
    }
}

}  // namespace strix::moe_core::grouped_iu4a4_csr::hip
#endif
