#pragma once
// Named policy dense-q8a8-f16-v1 of the shared FP16 dense core (f16_dense_tall.hpp): Q8_0 weights x A8 activations in
// ONE FP16 WMMA chain per output, y[r][o] = sum_k a16[r][k] * w16[o][k] (FP32 accumulation, k ascending, from +0).
//
// Class: FAST (not the bits of the integer Q8_0 x A8 products: those scale an exact integer sum per 32-k group).
// Arithmetic contract:
//   w16[o][k] = fp16_rne(float(code_w) * float(d))   d = the FP16 scale of the weight's Q8_0 block (product exact in FP32)
//   a16[r][k] = fp16_rne(float(code_a) * delta)       delta = the FP32 step of the row's 32-k group
// Weights are decoded by the CTA's stagers once per (CTA, stage of 64 k) into LDS: a Q8_0 byte is read once per
// 16 * Waves rows (34 bytes per 32 weights, about half the bytes of an FP16 mirror) and no FP16 copy of the weights
// exists. Activations are converted in registers (lane = row). Any engine with Q8_0 rows and A8 codes binds it by
// filling View; nothing here names a model.
// Limits (callers check with supported()): in % 64 == 0, x_stride % 32 == 0, in <= x_stride.
#include "f16_dense_tall.hpp"
#include "../ops/a8/a8_group_device.hpp"
#include "register_schedule.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "wmma_tiled_panel_hip.hpp"
#include "../attn_core/wmma_types.hpp"  // the operand-image epilogue rounds with the attention cores' to_operand
#include "../hip/weight/ggml_sources.hpp"
#include "../ops/glu/glu.hpp"  // epilogue<Round::bf16>: the Linear store epilogue (View::round_bf16, StoreRounded)

namespace strix::core::f16_dense_tall::q8a8 {
inline constexpr char kPolicyName[] = "dense-q8a8-f16-v1";

struct View {
    const std::uint8_t* weight;  // Q8_0 rows: per 32 weights {FP16 scale, 32 x int8}; output o at weight + o * row_bytes
    const std::int8_t* codes;    // A8 codes: row r at codes + r * x_stride
    const float* deltas;         // deltas[r * (x_stride / 32) + k / 32]
    float* out;                  // out[r * out_stride + o]
    std::uint32_t row_bytes;     // bytes between consecutive weight rows
    std::uint32_t k_bytes;       // byte offset of the first used block inside a weight row (a K part)
    std::uint32_t in, count, rows, x_stride, out_stride;
    std::uint32_t tile0;         // first column tile of the launch (set by enqueue)
    std::uint32_t accumulate;    // out += sum
    // Batched form (grid z): `batch` independent products of the same shape in ONE launch; product z reads
    // weight + z * batch_weight_bytes, codes + z * batch_in, deltas + z * batch_in / 32 and writes out + z * batch_out.
    // Each product's bits are those of its own call (scheduling only). 0 or 1 = one product (the fields are not read).
    // Caller guarantees disjoint output regions across products (including every row, also when accumulating).
    // supported() checks shape admission only; it does not check output overlap or allocation extents.
    std::uint32_t batch = 0U, batch_in = 0U, batch_out = 0U;
    std::uint64_t batch_weight_bytes = 0U;
    // Linear epilogue in the store (round_bf16 != 0): out[r][o] = ops::glu::epilogue<Round::bf16>(total, bias, o), total =
    // the value Store writes today (sum, or out + sum when accumulating), bias == nullptr = no bias. Same bits as the plain
    // store followed by a separate glu::launch_epilogue<Round::bf16>(out, bias, count, rows * count, out) when out_stride
    // == count; enqueue_parts applies it on the last K part only. Not with the operand-image form. Batched form (batch > 1):
    // product z rounds its own columns out + z * batch_out (same function per element); a bias is refused there.
    const float* bias = nullptr;
    std::uint32_t round_bf16 = 0U;
};

// Forms (bits of the kernel template; every form gives the contract's bits):
//   kWPacked : the stagers decode weights two at a time in packed FP16 (w16_pair) instead of one FP32 product each.
//   kRows2   : (16-tile CTA columns only) each wave owns two row tiles and 8 column tiles (core's kWaveRowTiles = 2), so
//              one staged B fragment feeds two WMMAs: half the LDS B reads per WMMA. Same chains, same bits.
//   kStageA  : (16-tile CTA columns, 8 waves, with kWPacked) the core's kStageA: the CTA's A fragments are decoded once per
//              (CTA, stage) into LDS and the waves read them there. With kRows2 it removes that form's second load and
//              decode of every A row (two waves share each row tile) and its 256-VGPR register file. Same chains, same bits.
//   kColFast : (with kStageA) column-fast CTA order (the core's kColumnFast): the CTAs of one row block run together.
//   kRows4   : (with kStageA) each wave owns four row tiles and 4 column tiles (core's kWaveRowTiles = 4): one staged B
//              fragment and one staged A fragment each feed four WMMAs. Same chains, same bits.
//   kStage32 : (with kStageA and kRows2 or kRows4) the core's 32-k stages (StorageA<16, 128, 32>): 30,720 bytes of LDS
//              instead of 55,296, so three or four CTAs fit a work group's LDS instead of two. Each thread stages one
//              weight block and one A fragment per stage; twice the barriers. Same chains, same bits.
//   kLate    : (with kStage32) the core's kStageLate: the next stage's loads are issued after the stage's WMMAs. Under 192
//              VGPRs, so four CTAs per work group instead of three. kStage32 | kRows2 runs in this form only.
//   kColAuto : (launch rule, not a kernel bit; with kStageA) picks kColFast per launch by col_fast_rule().
//   kStage32Auto : (launch rule, not a kernel bit; with kStageA) picks kStage32 / kStage32 | kLate per launch on
//              high-CTA wide-output bounded-K shapes where 30,720 B LDS occupancy wins on gfx1151 (resolve_grid()).
//   kHold    : (with kRows4, 64-k stages) the core's kStageHold: the next stage's loads are issued with no branch around
//              them, so no stager waits for its weight load ahead of the stage's WMMAs (the kRows4 form does: ISA,
//              s_waitcnt vmcnt(4) directly after the weight load clause). The kStage32 forms without kLate always run
//              this way (no bit, no second kernel). Same chains, same bits.
inline constexpr unsigned kWPacked = 1U, kRows2 = 2U, kStageA = 4U, kColFast = 8U, kRows4 = 16U, kStage32 = 32U, kColAuto = 64U,
                          kLate = 128U, kHold = 256U, kStage32Auto = 512U;
// The schedule bits of the 16-tile launch (the remainder launches keep the one-row-tile form).
inline constexpr unsigned kSchedule = kRows2 | kStageA | kColFast | kRows4 | kStage32 | kLate | kHold;

// Compatibility names forward to the architecture's existing operand operations.
namespace detail { using namespace ::strix::weight::hip::gfx1151; }


template <unsigned Waves, unsigned Form = 0U> struct Cols {
    using WeightSource = ::strix::weight::hip::Q8F16Source;
    static constexpr unsigned kWaves = Waves;
    View v;
    __device__ __forceinline__ ColumnTile tile(unsigned i) const {
        const unsigned o = 16U * (v.tile0 + i);
        return {nullptr, v.out + o, v.out_stride, o < v.count};
    }
    // 64 weights = two Q8_0 blocks (68 bytes) of the stager's column; columns past count read the last one (never stored)
    __device__ __forceinline__ const std::uint8_t* stage_at(unsigned tile, unsigned col, unsigned unit) const {
        const unsigned o0 = 16U * (v.tile0 + tile) + col, o = o0 < v.count ? o0 : v.count - 1U;
        return v.weight + static_cast<std::size_t>(o) * v.row_bytes + v.k_bytes + (unit / 2U) * 34U;
    }
    // Split schedule of the core (ColsStageSplit / ColsFragmentSplit): the loads are issued one stage / one k unit
    // ahead and decoded after the WMMAs in between, so neither the stagers' weight loads nor the A8 loads are waited
    // for right next to their issue. stage() and fragment() stay the compositions (same bits).
    __device__ __forceinline__ WeightSource::StageRaw stage_load(unsigned tile, unsigned col, unsigned unit) const {
        return WeightSource::stage_load(stage_at(tile, col, unit));
    }
    __device__ __forceinline__ void stage_decode(const WeightSource::StageRaw& raw, U4* nb) const {
        WeightSource::template stage_decode<Form>(raw, nb);
    }
    // One 32-weight block (the core's ColsStageHalf, the 32-k stage of kStage32): packed pair decode, the bits of
    // stage_decode<kWPacked> for every weight.
    __device__ __forceinline__ WeightSource::BlockRaw stage_half_load(unsigned tile, unsigned col, unsigned unit) const {
        return WeightSource::block_load(stage_at(tile, col, unit));
    }
    __device__ __forceinline__ void stage_half_decode(const WeightSource::BlockRaw& raw, U4* nb) const {
        WeightSource::block_decode(raw, nb);
    }
    __device__ __forceinline__ void stage(unsigned tile, unsigned col, unsigned unit, U4* nb) const {
        stage_decode(stage_load(tile, col, unit), nb);
    }
    __device__ __forceinline__ WeightSource::ActivationRaw fragment_load(unsigned row, unsigned unit) const {
        return WeightSource::activation_load(v.codes,v.deltas,v.x_stride,row,unit);
    }
    __device__ __forceinline__ Half16 fragment_half(const WeightSource::ActivationRaw& raw) const {
        return WeightSource::activation_half(raw);
    }
    __device__ __forceinline__ Half16 fragment(unsigned row, unsigned unit) const { return fragment_half(fragment_load(row, unit)); }
};
// kRows2 form of a 16-tile CTA column: Groups = 2 column halves of 8 tiles, Waves / 2 row waves of 32 rows (the CTA keeps
// 16 * Waves rows, the grid and the staging of the one-row-tile form).
template <unsigned Waves, unsigned Form> struct Rows2Cols : Cols<Waves, Form> {
    static constexpr unsigned kWaveTiles = 8U, kWaveRowTiles = 2U;
};
template <class Base, unsigned Form> struct StagedCols : Base {
    static constexpr bool kStageA = true, kColumnFast = (Form & kColFast) != 0U, kStageLate = (Form & kLate) != 0U,
                          kStageHold = (Form & (kStage32 | kHold)) != 0U;
};
// kRows4 form (with kStageA): Groups = 4 column quarters of 4 tiles, Waves / 4 row waves of 64 rows.
template <unsigned Waves, unsigned Form> struct Rows4Cols : Cols<Waves, Form> {
    static constexpr unsigned kWaveTiles = 4U, kWaveRowTiles = 4U;
};
template <unsigned Waves, unsigned Form>
using GeometryOf = std::conditional_t<(Form & kRows4) != 0U, Rows4Cols<Waves, Form & kWPacked>,
                   std::conditional_t<(Form & kRows2) != 0U, Rows2Cols<Waves, Form & kWPacked>, Cols<Waves, Form & kWPacked>>>;
template <unsigned Waves, unsigned Form>
using ColsOf = std::conditional_t<(Form & kStageA) != 0U, StagedCols<GeometryOf<Waves, Form>, Form>,
                                  std::conditional_t<(Form & kRows2) != 0U, Rows2Cols<Waves, Form & kWPacked>, Cols<Waves, Form>>>;
// LDS of a kernel form: the weight stage, plus the A stage for kStageA (16 * Waves rows); both of 32 k for kStage32.
template <unsigned TC, unsigned Waves, unsigned Form>
using LdsOf = std::conditional_t<(Form & kStageA) == 0U, Storage<TC>,
                                 std::conditional_t<(Form & kStage32) != 0U, StorageA<TC, 16U * Waves, 32U>, StorageA<TC, 16U * Waves>>>;
static_assert(sizeof(LdsOf<16U, 8U, kWPacked | kStageA | kRows4>) == 55296 && sizeof(LdsOf<16U, 8U, kWPacked | kStageA | kRows4 | kStage32>) == 30720);
template <class Base> struct SingleStageCols : Base {
    static constexpr bool kSingleStage = true;
};
template <unsigned Waves, unsigned Form, bool SingleStage = false>
using ColsFor = std::conditional_t<SingleStage, SingleStageCols<ColsOf<Waves, Form>>, ColsOf<Waves, Form>>;
template <unsigned Waves, unsigned Form> __device__ __forceinline__ ColsOf<Waves, Form> cols_of(const View& v) {
    ColsOf<Waves, Form> c{};
    c.v = v;
    return c;
}
template <unsigned Waves, unsigned Form, bool SingleStage = false>
__device__ __forceinline__ ColsFor<Waves, Form, SingleStage> cols_for(const View& v) {
    ColsFor<Waves, Form, SingleStage> c{};
    c.v = v;
    return c;
}
// Without the split the core waits for every weight and A8 load right after issuing it (ISA: 24 of 24 global loads per
// 128-WMMA loop body at 0 WMMAs from their wait; with it 16 sit 16 WMMAs ahead): keep both hooks on every form.
static_assert(ColsStageSplit<Cols<8U, 0U>> && ColsStageSplit<Cols<16U, kWPacked>> && ColsFragmentSplit<Cols<8U, 0U>> &&
              ColsFragmentSplit<Cols<16U, kWPacked>>);

// Stores only outputs below count (the last column tile may be partial); accumulate adds to what is there.
struct Store {
    std::uint32_t count, tile0, accumulate;
    struct Tile {
        float* y;
        unsigned stride, c;
        bool live;
    };
    __device__ __forceinline__ Tile open(unsigned i, const ColumnTile& ct, unsigned c) const {
        return {f16_dense_tall::detail::uniform(ct.y), f16_dense_tall::detail::uni(ct.stride), c, 16U * (tile0 + i) + c < count};
    }
    __device__ __forceinline__ void put(const Tile& t, unsigned r, float value) const {
        if (!t.live) return;
        float* dst = t.y + static_cast<std::size_t>(r) * t.stride + t.c;
        *dst = accumulate ? *dst + value : value;
    }
    __device__ __forceinline__ void close() const {}
    template <class F> __device__ __forceinline__ void run(F&& f) { f(*this); }
};
// Store plus the View's Linear epilogue (round_bf16 != 0, kernel_linear): the value Store would write goes through
// ops::glu::epilogue<Round::bf16>(total, bias, o), the function of the separate epilogue pass, on the same register.
struct StoreRounded {
    std::uint32_t count, tile0, accumulate;
    const float* bias;
    struct Tile {
        float* y;
        unsigned stride, c, o;
        bool live;
    };
    __device__ __forceinline__ Tile open(unsigned i, const ColumnTile& ct, unsigned c) const {
        const unsigned o = 16U * (tile0 + i) + c;
        return {f16_dense_tall::detail::uniform(ct.y), f16_dense_tall::detail::uni(ct.stride), c, o, o < count};
    }
    __device__ __forceinline__ void put(const Tile& t, unsigned r, float value) const {
        if (!t.live) return;
        float* dst = t.y + static_cast<std::size_t>(r) * t.stride + t.c;
        const float total = accumulate ? *dst + value : value;
        *dst = ::strix::ops::glu::epilogue<::strix::ops::glu::Round::bf16>(total, bias, t.o);
    }
    __device__ __forceinline__ void close() const {}
    template <class F> __device__ __forceinline__ void run(F&& f) { f(*this); }
};

// Operand-image epilogue: the producer side of attn_core's query_op hook (attn_core/sparse_flash_wmma.hpp). Each
// output's FP32 sum, after the engine's pair transform E::pair(e, r, o, x0, x1) on the column pair (o, o + 1) (o even;
// e.g. RoPE), is stored as tile::to_operand<E::kOp>(x) into image[r * out_stride + o] instead of out (out is not
// written). A consumer that applied the same transform and rounding to the FP32 outputs gets the same bits: the sum
// is the same register value either way and to_operand is the consumer's rounding function. Halves the output bytes.
// Policy E: using Args; static constexpr tile::Operand kOp; static __device__ void pair(const Args&, unsigned r,
// unsigned o, float& x0, float& x1). Limits (supported_image()): one K part, no accumulate, count even. Batched form:
// product z writes image + z * batch_out (batch_out even), r and o are the product's own row and column.
template <class E> struct StoreImage {
    std::uint32_t count, tile0;
    std::uint16_t* image;
    typename E::Args e;
    struct Tile {
        std::uint16_t* y;
        unsigned stride, o;
        bool live;
    };
    __device__ __forceinline__ Tile open(unsigned i, const ColumnTile& ct, unsigned c) const {
        const unsigned o = 16U * (tile0 + i) + c;
        return {f16_dense_tall::detail::uniform(image + 16U * (tile0 + i)), f16_dense_tall::detail::uni(ct.stride), o, o < count};
    }
    // lanes (c, c ^ 1) hold columns (o, o ^ 1) of the same row and call put together (the row depends on lane / 16)
    __device__ __forceinline__ void put(const Tile& t, unsigned r, float value) const {
        const float partner = __shfl_xor(value, 1, 32);
        if (!t.live || (t.o & 1U) != 0U) return;
        float x0 = value, x1 = partner;
        E::pair(e, r, t.o, x0, x1);
        *reinterpret_cast<std::uint32_t*>(t.y + static_cast<std::size_t>(r) * t.stride + (t.o & 15U)) =
            static_cast<std::uint32_t>(attn_core::tile::to_operand<E::kOp>(x0)) |
            (static_cast<std::uint32_t>(attn_core::tile::to_operand<E::kOp>(x1)) << 16U);
    }
    __device__ __forceinline__ void close() const {}
    template <class F> __device__ __forceinline__ void run(F&& f) { f(*this); }
};

// Direct coalesced 16-bit BF16 store epilogue (identical CFG to StoreRounded: all 16 lanes store contiguous
// uint16_t with zero __shfl_xor, zero lane divergence, and zero finite-flag / atomicOr overhead).
struct StoreBf16 {
    std::uint32_t count, tile0;
    std::uint16_t* image;
    struct Tile {
        std::uint16_t* y;
        unsigned stride, c;
        bool live;
    };
    __device__ __forceinline__ Tile open(unsigned i, const ColumnTile& ct, unsigned c) const {
        const unsigned o = 16U * (tile0 + i) + c;
        return {f16_dense_tall::detail::uniform(image + 16U * (tile0 + i)), f16_dense_tall::detail::uni(ct.stride), c, o < count};
    }
    __device__ __forceinline__ void put(const Tile& t, unsigned r, float value) const {
        if (!t.live) return;
        t.y[static_cast<std::size_t>(r) * t.stride + t.c] = attn_core::tile::to_bf16(value);
    }
    __device__ __forceinline__ void close() const {}
    template <class F> __device__ __forceinline__ void run(F&& f) { f(*this); }
};

// Product blockIdx.z of a batched launch (CTA-uniform): its weight, A8 rows and output columns.
__device__ __forceinline__ void select_product(View& v) {
    if (v.batch > 1U) {
        const unsigned z = blockIdx.z;
        v.weight += static_cast<std::size_t>(z) * v.batch_weight_bytes;
        v.codes += static_cast<std::size_t>(z) * v.batch_in;
        v.deltas += static_cast<std::size_t>(z) * (v.batch_in / 32U);
        v.out += static_cast<std::size_t>(z) * v.batch_out;
    }
}
template <unsigned TC, unsigned Waves, unsigned Form, bool SingleStage = false>
__global__ __launch_bounds__(32 * Waves) void kernel(View v) {
    __shared__ LdsOf<TC, Waves, Form> lds;
    select_product(v);
    core<TC>(nullptr, v.in, v.rows, cols_for<Waves, Form, SingleStage>(v), lds, Store{v.count, v.tile0, v.accumulate});
}
// A half-wave owns a row of two adjacent output tiles. For SwiGLU, the
// second pair of tiles stages the matching columns of the up projection.
struct A8Output {
    std::int8_t* codes;
    float* deltas;
    std::int32_t* sums;
    unsigned stride;
    __device__ __forceinline__ void write(unsigned group, unsigned r, unsigned c, float lo, float hi) const {
        float m = fmaxf(fabsf(lo), fabsf(hi));
#pragma unroll
        for (int d = 8; d; d >>= 1) m = fmaxf(m, __shfl_xor(m, d, 16));
        const auto scale = ops::a8::group_scale(m);
        const int a = ops::a8::code_of(lo, scale), b = ops::a8::code_of(hi, scale);
        int sum = a + b;
#pragma unroll
        for (int d = 8; d; d >>= 1) sum += __shfl_xor(sum, d, 16);
        const auto g = static_cast<std::size_t>(r) * (stride / 32U) + group;
        codes[g * 32U + c] = static_cast<std::int8_t>(a);
        codes[g * 32U + c + 16U] = static_cast<std::int8_t>(b);
        if (!c) deltas[g] = scale.delta, sums[g] = sum;
    }
};
// Each 4x4 wave owns four adjacent column tiles. Dense writes two A8
// groups, while gate/gate/up/up writes one. Only whole groups are admitted.
// RoundBf16 = true applies the Linear BF16 epilogue to each GEMM output and
// uses Round::bf16 inside SwiGLU (0-ULP identical to separate Linear(bf16) + SwiGLU(bf16) + A8 quantize).
template <bool Glu, bool RoundBf16 = false> struct StoreA8 {
    A8Output dst;
    float* out;
    unsigned count, stride;
    float limit;
    __device__ __forceinline__ void put_wave(const Float8* acc, unsigned tile, unsigned row0, unsigned nr, unsigned lane) const {
        const unsigned c = lane & 15U;
#pragma unroll
        for (unsigned t = 0; t < (Glu ? 1U : 2U); ++t) {
            const unsigned group = tile / (Glu ? 4U : 2U) + t;
            if (group >= count / 32U) continue;
#pragma unroll
            for (unsigned rt = 0; rt < 4U; ++rt) {
                const unsigned a = rt * 4U + t * 2U;
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) {
                    const unsigned r = row0 + 16U * rt + 2U * j + (lane >> 4U);
                    if (r >= nr) continue;
                    float lo = acc[a][j], hi = acc[a + 1U][j];
                    if constexpr (Glu) {
                        using namespace ::strix::ops::glu;
                        float ulo = acc[a + 2U][j], uhi = acc[a + 3U][j];
                        if constexpr (RoundBf16) {
                            lo = epilogue<Round::bf16>(lo, nullptr, 0U);
                            hi = epilogue<Round::bf16>(hi, nullptr, 0U);
                            ulo = epilogue<Round::bf16>(ulo, nullptr, 0U);
                            uhi = epilogue<Round::bf16>(uhi, nullptr, 0U);
                        }
                        lo = swiglu<DeclaredExp, RoundBf16 ? Round::bf16 : Round::none>(lo, ulo, limit);
                        hi = swiglu<DeclaredExp, RoundBf16 ? Round::bf16 : Round::none>(hi, uhi, limit);
                    } else {
                        if constexpr (RoundBf16) {
                            using namespace ::strix::ops::glu;
                            lo = epilogue<Round::bf16>(lo, nullptr, 0U);
                            hi = epilogue<Round::bf16>(hi, nullptr, 0U);
                        }
                        if (out != nullptr) {
                            float* y = out + static_cast<std::size_t>(r) * stride + group * 32U + c;
                            y[0] = lo;
                            y[16] = hi;
                        }
                    }
                    dst.write(group, r, c, lo, hi);
                }
            }
        }
    }
    template <class F> __device__ void run(F&& f) { f(*this); }
    __device__ void close() const {}
};
// Stage one Q8 block at a time and issue the next loads after the WMMAs.
// This keeps the next raw operands out of the 4x4 wave's peak live set.
inline constexpr unsigned kA8Form = kWPacked | kStageA | kColFast | kRows4 | kStage32 | kLate;
using A8Cols = ColsOf<8, kA8Form>;
struct GluCols : A8Cols {
    const std::uint8_t* up;
    __device__ __forceinline__ WeightSource::BlockRaw stage_half_load(unsigned t, unsigned c, unsigned unit) const {
        auto src = static_cast<const A8Cols&>(*this);
        if (t & 2U) src.v.weight = up;
        return src.stage_half_load((t / 4U) * 2U + (t & 1U), c, unit);
    }
};
template <bool Glu, bool RoundBf16 = false>
__global__ __launch_bounds__(256) void kernel_a8(View v, A8Output dst, const std::uint8_t* up, float limit) {
    __shared__ LdsOf<16, 8, kA8Form> lds;
    select_product(v);
    const unsigned offset = blockIdx.z * v.count;
    dst.codes += offset;
    dst.deltas += offset / 32U;
    dst.sums += offset / 32U;
    const auto cols = cols_of<8, kA8Form>(v);
    const StoreA8<Glu, RoundBf16> store{dst, v.out, v.count, v.out_stride, limit};
    if constexpr (Glu) core<16>(nullptr, v.in, v.rows, GluCols{cols, up}, lds, store);
    else core<16>(nullptr, v.in, v.rows, cols, lds, store);
}
// Admitted whole groups only, one K part without accumulation (in % 128 == 0).
template <bool Glu, bool RoundBf16 = false>
inline void enqueue_a8(View v, A8Output dst, const std::uint8_t* up, float limit, hipStream_t stream) {
    constexpr unsigned width = Glu ? 128U : 256U;
    const dim3 grid((v.count + width - 1U) / width, (v.rows + kRows - 1U) / kRows, v.batch ? v.batch : 1U);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_a8<Glu, RoundBf16>), grid, dim3(256), 0, stream, v, dst, up, limit);
}

// Fused SigmoidGate (BF16 gate) + A8 quantize store epilogue for single/batched Q8A8 projections (e.g. attn_v_b):
// 0-ULP identical to StoreRounded(bf16) + ops::a8::SigmoidGate<Exp, R> + A8 quantize (skips FP32 output roundtrip).
// Burst-preloads all 8 rows' gate BF16 pairs per (t, rt) before sigmoid_gate to overlap DRAM latency across rows.
template <class Exp = ::strix::ops::glu::DeclaredExp, ::strix::ops::glu::Round R = ::strix::ops::glu::Round::bf16>
struct StoreSigmoidGateA8 {
    A8Output dst;
    const std::uint16_t* gate;  // BF16 [rows][gate_stride], already offset by blockIdx.z * batch_out
    unsigned count, gate_stride;
    __device__ __forceinline__ void put_wave(const Float8* acc, unsigned tile, unsigned row0, unsigned nr, unsigned lane) const {
        const unsigned c = lane & 15U;
#pragma unroll
        for (unsigned t = 0U; t < 2U; ++t) {
            const unsigned group = tile / 2U + t;
            if (group >= count / 32U) continue;
#pragma unroll
            for (unsigned rt = 0U; rt < 4U; ++rt) {
                const unsigned a = rt * 4U + t * 2U;
#pragma unroll
                for (unsigned j = 0U; j < 8U; ++j) {
                    const unsigned r = row0 + 16U * rt + 2U * j + (lane >> 4U);
                    if (r >= nr) continue;
                    const std::uint16_t* gp = gate + static_cast<std::size_t>(r) * gate_stride + group * 32U + c;
                    const float glo = __builtin_bit_cast(float, static_cast<std::uint32_t>(gp[0]) << 16U);
                    const float ghi = __builtin_bit_cast(float, static_cast<std::uint32_t>(gp[16]) << 16U);
                    const float lo = ::strix::ops::glu::sigmoid_gate<Exp, R>(acc[a][j], glo);
                    const float hi = ::strix::ops::glu::sigmoid_gate<Exp, R>(acc[a + 1U][j], ghi);
                    dst.write(group, r, c, lo, hi);
                }
            }
        }
    }
    template <class F> __device__ void run(F&& f) { f(*this); }
    __device__ void close() const {}
};
// 32-k stages with kLate load staging (form 189: 30,720 B LDS, <= 192 VGPRs -> 4 CTAs/WGP, 0 scratch).
inline constexpr unsigned kSigmoidA8Form = kWPacked | kStageA | kColFast | kRows4 | kStage32 | kLate;
template <class Exp = ::strix::ops::glu::DeclaredExp, ::strix::ops::glu::Round R = ::strix::ops::glu::Round::bf16>
__global__ __launch_bounds__(256) void kernel_sigmoid_gate_a8(View v, A8Output dst, const std::uint16_t* gate_bf16) {
    __shared__ LdsOf<16, 8, kSigmoidA8Form> lds;
    select_product(v);
    const std::size_t out_off = v.batch > 1U ? static_cast<std::size_t>(blockIdx.z) * v.batch_out : 0U;
    dst.codes += out_off;
    dst.deltas += out_off / 32U;
    dst.sums += out_off / 32U;
    gate_bf16 += out_off;
    const auto cols = cols_of<8, kSigmoidA8Form>(v);
    const StoreSigmoidGateA8<Exp, R> store{dst, gate_bf16, v.count, v.out_stride};
    core<16>(nullptr, v.in, v.rows, cols, lds, store);
}
template <class Exp = ::strix::ops::glu::DeclaredExp, ::strix::ops::glu::Round R = ::strix::ops::glu::Round::bf16>
inline void enqueue_sigmoid_gate_a8(View v, A8Output dst, const std::uint16_t* gate_bf16, hipStream_t stream) {
    v.tile0 = 0U;
    const dim3 grid((v.count + 255U) / 256U, (v.rows + kRows - 1U) / kRows, v.batch ? v.batch : 1U);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_sigmoid_gate_a8<Exp, R>), grid, dim3(256), 0, stream, v, dst, gate_bf16);
}
// Direct coalesced BF16 store kernels (same grid/schedule as kernel_linear, zero __shfl_xor / atomicOr).
template <unsigned TC, unsigned Waves, unsigned Form, bool SingleStage = false>
__global__ __launch_bounds__(32 * Waves) void kernel_bf16(View v, std::uint16_t* image) {
    __shared__ LdsOf<TC, Waves, Form> lds;
    if (v.batch > 1U) image += static_cast<std::size_t>(blockIdx.z) * v.batch_out;
    select_product(v);
    core<TC>(nullptr, v.in, v.rows, cols_for<Waves, Form, SingleStage>(v), lds, StoreBf16{v.count, v.tile0, image});
}
template <unsigned Form, unsigned R16Waves = kR16Waves>
__global__ __launch_bounds__(32 * R16Waves) void kernel_bf16_r16(View v, std::uint16_t* image, unsigned total_tiles) {
    if (v.batch > 1U) image += static_cast<std::size_t>(blockIdx.z) * v.batch_out;
    select_product(v);
    core_r16<R16Waves, (Form & kWPacked) != 0U>(nullptr, v.in, v.rows, total_tiles, Cols<R16Waves, Form>{v}, StoreBf16{v.count, v.tile0, image});
}
// The same chains with the View's Linear epilogue in the store (round_bf16 != 0; batched form without a bias).
template <unsigned TC, unsigned Waves, unsigned Form, bool SingleStage = false>
__global__ __launch_bounds__(32 * Waves) void kernel_linear(View v) {
    __shared__ LdsOf<TC, Waves, Form> lds;
    select_product(v);
    core<TC>(nullptr, v.in, v.rows, cols_for<Waves, Form, SingleStage>(v), lds, StoreRounded{v.count, v.tile0, v.accumulate, v.bias});
}
// The operand-image form; batched (batch > 1): product z stores its columns at image + z * batch_out.
template <unsigned TC, unsigned Waves, unsigned Form, class E, bool SingleStage = false>
__global__ __launch_bounds__(32 * Waves) void kernel_image(View v, std::uint16_t* image, typename E::Args e) {
    __shared__ LdsOf<TC, Waves, Form> lds;
    if (v.batch > 1U) image += static_cast<std::size_t>(blockIdx.z) * v.batch_out;
    select_product(v);
    core<TC>(nullptr, v.in, v.rows, cols_for<Waves, Form, SingleStage>(v), lds, StoreImage<E>{v.count, v.tile0, image, e});
}
// Specialized M <= 16 (zero-LDS, zero-barrier) kernels sharing core_r16: bit-identical to kernel / kernel_linear / kernel_image.
template <unsigned Form, unsigned R16Waves = kR16Waves>
__global__ __launch_bounds__(32 * R16Waves) void kernel_r16(View v, unsigned total_tiles) {
    select_product(v);
    core_r16<R16Waves, (Form & kWPacked) != 0U>(nullptr, v.in, v.rows, total_tiles, Cols<R16Waves, Form>{v}, Store{v.count, v.tile0, v.accumulate});
}
template <unsigned Form, unsigned R16Waves = kR16Waves>
__global__ __launch_bounds__(32 * R16Waves) void kernel_linear_r16(View v, unsigned total_tiles) {
    select_product(v);
    core_r16<R16Waves, (Form & kWPacked) != 0U>(nullptr, v.in, v.rows, total_tiles, Cols<R16Waves, Form>{v}, StoreRounded{v.count, v.tile0, v.accumulate, v.bias});
}
template <unsigned Form, class E, unsigned R16Waves = kR16Waves>
__global__ __launch_bounds__(32 * R16Waves) void kernel_image_r16(View v, std::uint16_t* image, typename E::Args e, unsigned total_tiles) {
    if (v.batch > 1U) image += static_cast<std::size_t>(blockIdx.z) * v.batch_out;
    select_product(v);
    core_r16<R16Waves, (Form & kWPacked) != 0U>(nullptr, v.in, v.rows, total_tiles, Cols<R16Waves, Form>{v}, StoreImage<E>{v.count, v.tile0, image, e});
}

template <wmma_panel::Width Width>
using Q8Panel = wmma_panel::Tile<wmma_panel::WeightClass::dense_q8, Width>;

template <wmma_panel::Width Width, unsigned Form> struct PanelCols : Cols<Q8Panel<Width>::waves, Form> {
    using Base = Cols<Q8Panel<Width>::waves, Form>;
    static constexpr unsigned kWaveTiles = Q8Panel<Width>::dense_wave_tiles;
    __device__ __forceinline__ void stage_block(unsigned tile, unsigned col, unsigned unit, U4* lds) const {
        Base::WeightSource::template stage_block<Form>(this->stage_at(tile, col, unit), lds);
    }
};

template <wmma_panel::Width Width, unsigned Form, class S>
__global__ __launch_bounds__(Q8Panel<Width>::threads) void kernel_panel(View v, S store) {
    using Tile = Q8Panel<Width>;
    __shared__ Storage<Tile::column_tiles, Tile::staged_k> lds;
    static_assert(sizeof(lds) == Tile::lds_bytes);
    if constexpr (requires { store.image; }) {
        if (v.batch > 1U) store.image += static_cast<std::size_t>(blockIdx.z) * v.batch_out;
    }
    select_product(v);
    core<Tile::column_tiles>(nullptr, v.in, v.rows,
                             PanelCols<Width, Form>{Cols<Tile::waves, Form>{v}}, lds, store);
}

template <wmma_panel::Width Width, unsigned Form, class S>
void launch_panel(const View& v, S store, hipStream_t stream) {
    using Tile = Q8Panel<Width>;
    const dim3 grid(v.rows / Tile::rows + unsigned(v.rows % Tile::rows != 0U),
                    v.count / Tile::outputs, v.batch > 1U ? v.batch : 1U);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_panel<Width, Form, S>), grid, dim3(Tile::threads), 0, stream, v, store);
}

template <unsigned Form, class S>
bool try_panel(View v, S store, const char* site, hipStream_t stream) {
    using wmma_panel::WeightClass;
    using wmma_panel::Width;
    const auto width = wmma_panel::hip::select<WeightClass::dense_q8,
        kernel_panel<Width::rows64, Form, S>, kernel_panel<Width::rows128, Form, S>>(site, v.count, v.in, v.rows);
    v.tile0 = 0U;
    if (width == Width::rows128) launch_panel<Width::rows128, Form>(v, store, stream);
    else if (width == Width::rows64) launch_panel<Width::rows64, Form>(v, store, stream);
    return width != Width::legacy;
}

inline bool supported(const View& v) {
    return ::strix::weight::hip::Q8F16Source::supported(v) &&
           (v.batch <= 1U || (v.batch <= 65535U && v.batch_in % 32U == 0U)) &&
           (v.round_bf16 == 0U ? v.bias == nullptr : v.batch <= 1U || v.bias == nullptr);  // bias: store epilogue, one product
}

inline bool supported_a8(const View& v) {
    // kernel_a8 stages 128-k panels (kA8Form = ... | kStage32 | kLate) without accumulation.
    return supported(v) && v.in % 128U == 0U && v.accumulate == 0U;
}

inline bool supported_sigmoid_gate_a8(const View& v, const std::uint16_t* gate_bf16) {
    return supported_a8(v) && gate_bf16 != nullptr && v.count % 32U == 0U &&
           (v.batch <= 1U || v.batch_out % 32U == 0U);
}

// Rows per weight read = 16 * waves (the same bits either way). waves 0 = the rule: STRIX_F16_Q8A8_WAVES (8 or 16) when
// set, else the measured one (gfx1151, ms per call 128-row / 256-row CTAs): in 1024: 512 rows 0.186 / 0.165, 1024 rows
// equal, 2048-4096 rows 1.48 / 1.72 and 3.48 / 3.91; in 8192: 2048 rows 1.70 / 1.30. So 256-row CTAs for wide inputs
// (in >= 8192) and for 512-1023 rows, 128-row CTAs elsewhere.
inline unsigned waves_for(unsigned rows, unsigned in, unsigned waves = 0U) {
    static const unsigned env = static_cast<unsigned>(envcfg::integer("STRIX_F16_Q8A8_WAVES", 0));
    if (!waves) waves = env;
    return waves == 8U || waves == 16U ? waves : rows >= 512U && (in >= 8192U || rows < 1024U) ? 16U : 8U;
}

/// Form of a call (bits kWPacked | kRows2 | kStageA | kColFast; the same bits of every output either way). kFormRule =
// the rules:
//   kWPacked: STRIX_F16_Q8A8_WPACK (default on; 0 = the scalar FP32 decode of every weight, the previous form)
//   kRows2  : STRIX_F16_Q8A8_ROWS2 (default off until its device receipt; an EXACT schedule switch). It applies to the
//             16-tile CTA columns; remainder launches keep the one-row-tile waves.
//   kStageA : STRIX_F16_Q8A8_STAGE_A (default off until its device receipt; an EXACT schedule switch). With kWPacked only
//             (dropped otherwise); its calls run 128-row CTAs (8 waves) on the 16-tile launch.
//   kColFast: STRIX_F16_Q8A8_COLFAST (default on, 0 = the rows-fast grid; an EXACT schedule switch). With kStageA only (dropped otherwise).
//   kRows4  : STRIX_F16_Q8A8_ROWS4 (default on, 0 = the one-row-tile form; an EXACT schedule switch). Implies kStageA and replaces kRows2.
//   kStage32: STRIX_F16_Q8A8_STAGE32 (default -1 = auto per-launch selection; 0 = rollback/off; an EXACT schedule switch).
//   kLate     1 = force 32-k stages, 2 = force 32-k stages with late loads (kLate). With kStageA and kRows2 or kRows4 only
//             (dropped otherwise); kRows2 takes the late form at either explicit value.
//   kHold   : STRIX_F16_Q8A8_STAGE_HOLD (default on, 0 = the kRows4 kernel; an EXACT schedule switch). With kRows4 and the 64-k stages only
//             (dropped otherwise; the 32-k stages without kLate hold their loads already).
//   kColAuto: STRIX_F16_Q8A8_COLFAST_AUTO (default on unless STRIX_F16_Q8A8_COLFAST is set; an EXACT schedule switch). With kStageA only; it then decides
//             kColFast per launch (col_fast_rule) whatever STRIX_F16_Q8A8_COLFAST says.
// The default rule is therefore kWPacked | kRows4 (with its A stage) | kHold | kColFast | kColAuto | kStage32Auto: the
// device-verified form (no scratch, bitwise against the one-row-tile form). Setting STRIX_F16_Q8A8_STAGE32=0 restores
// 64-k staging on every launch; setting ROWS4=0, STAGE_HOLD=0, COLFAST=0 restores kWPacked alone.
// An explicit form (a test, a bench) names its bits itself (the same admission applies).
inline constexpr unsigned kFormRule = ~0U;
inline unsigned form_for(unsigned form = kFormRule) {
    static const int stage32 = envcfg::integer("STRIX_F16_Q8A8_STAGE32", -1);
    static const bool colfast_explicit = [] {
        const char* raw = envcfg::lookup_unrecorded("STRIX_F16_Q8A8_COLFAST");
        return raw != nullptr && raw[0] != '\0';
    }();
    static const bool colfast_auto = envcfg::flag("STRIX_F16_Q8A8_COLFAST_AUTO", !colfast_explicit);
    static const unsigned rule = (envcfg::flag("STRIX_F16_Q8A8_WPACK", true) ? kWPacked : 0U) |
                                 (envcfg::flag("STRIX_F16_Q8A8_ROWS2", false) ? kRows2 : 0U) |
                                 (envcfg::flag("STRIX_F16_Q8A8_STAGE_A", false) ? kStageA : 0U) |
                                 (envcfg::flag("STRIX_F16_Q8A8_COLFAST", true) ? kColFast : 0U) |
                                 (envcfg::flag("STRIX_F16_Q8A8_ROWS4", true) ? kRows4 : 0U) |
                                 (stage32 < 0 ? kStage32Auto : (stage32 >= 1 ? kStage32 : 0U) | (stage32 >= 2 ? kLate : 0U)) |
                                 (envcfg::flag("STRIX_F16_Q8A8_STAGE_HOLD", true) ? kHold : 0U) |
                                 (colfast_auto ? kColAuto : 0U);
    unsigned f = (form == kFormRule ? rule : form) & (kWPacked | kSchedule | kColAuto | kStage32Auto);
    if ((f & kRows4) != 0U) f = (f & ~kRows2) | kStageA;
    if ((f & kWPacked) == 0U) f &= ~(kStageA | kColFast | kRows4);  // kStageA binds the packed stagers only
    if ((f & kStageA) == 0U) f &= ~(kColFast | kColAuto | kStage32 | kStage32Auto);
    // The in-register kRows2 form (no A stage) is built under kCapRegisterForms only (register_schedule.hpp); elsewhere
    // the request runs the one-row-tile form (same bits).
    if (!kCapRegisterForms && (f & kStageA) == 0U) f &= ~kRows2;
    if ((f & (kRows2 | kRows4)) == 0U) f &= ~(kStage32 | kStage32Auto);
    if ((f & kStage32) == 0U) f &= ~kLate;
    else {
        f &= ~kStage32Auto;
        if ((f & kRows2) != 0U) f |= kLate;
    }
    if ((f & kRows4) == 0U || (f & kStage32) != 0U) f &= ~kHold;
    return f;
}
// kColAuto's MALL-aware grid rule (gfx1151: 32 MiB MALL). A rows-fast grid runs the row blocks of one column block
// together (reusing its weights and streaming A); a column-fast grid runs the column blocks of one row block together
// (reusing its A rows in L2/MALL and streaming weights).
//   - Single column or row block (count <= 256 || rows <= 128): rows-fast (1D grid).
//   - Batched launches (batch > 1): column-fast (per-product weights are small).
//   - Small-row wide single-product shapes (rows <= 1024 && count > rows): rows-fast (activations fit in L2/MALL).
//   - MALL-exceeding single-product weights (w_bytes > 20 MiB && w_bytes + a_bytes > 32 MiB && w_bytes > a_bytes):
//     sweeping all columns per 128-row block evicts the weight matrix from the 32 MiB MALL on every row block (e.g.
//     R=2048 51 MiB attn_output/attn_gate and 43 MiB L0 FFN); rows-fast streams each weight column block once.
inline bool col_fast_rule(const View& v) {
    if (v.count <= 256U || v.rows <= 128U) return false;
    if (v.batch > 1U) return true;
    if (v.rows <= 1024U && v.count > v.rows) return false;
    const std::size_t w_bytes = static_cast<std::size_t>(v.count) * (v.in / 32U) * 34U;
    const std::size_t a_bytes = static_cast<std::size_t>(v.rows) * (v.in / 32U) * 34U;
    constexpr std::size_t kMallFitBytes = 20ULL << 20U;
    constexpr std::size_t kMallBytes = 32ULL << 20U;
    return !(w_bytes > kMallFitBytes && w_bytes + a_bytes > kMallBytes && w_bytes > a_bytes);
}
// Resolves per-launch auto rules (kColAuto and kStage32Auto) into concrete schedule bits in kSchedule.
inline unsigned resolve_grid(const View& v, unsigned sched) {
    if ((sched & kColAuto) != 0U) {
        sched = col_fast_rule(v) ? (sched | kColFast) : (sched & ~kColFast);
    }
    if ((sched & kStage32Auto) != 0U && (sched & kStageA) != 0U && (sched & kStage32) == 0U && v.batch <= 1U &&
        v.in <= 4096U && v.rows >= 2048U) {
        const unsigned col_blocks = v.count / 256U;
        const unsigned row_blocks = (v.rows + 127U) / 128U;
        const unsigned ctas = col_blocks * row_blocks;
        // 32-k stages (30,720 B LDS vs 55,296 B -> 3-4 CTAs/WGP = 1.5-2 CTAs/CU on gfx1151) win on high-CTA
        // wide-output bounded-K launches (deep-K / low-CTA launches keep 64-k stages to avoid 2x barriers):
        //   - Ultra-wide (col_blocks >= 64, ctas >= 1024): kRows2 | kStage32 | kLate hits 192 VGPRs (8 waves/SIMD,
        //     2 CTAs/CU, 0 spills) with kAhead=1 B-fragment prefetching.
        //   - Wide MALL-resident col-fast (col_blocks >= 32, ctas >= 512): kRows4 | kStage32 hits 215 VGPRs
        //     (7 waves/SIMD, 1.5 CTAs/CU, 0 spills) while keeping kHold load-hiding.
        // Honor an explicit STRIX_F16_Q8A8_COLFAST=0 (kColAuto off, kColFast off) without overriding the grid.
        if (col_blocks >= 64U && ctas >= 1024U && ((sched & kColAuto) != 0U || (sched & kColFast) != 0U)) {
            sched = (sched & ~(kRows4 | kHold)) | kRows2 | kStage32 | kLate | kColFast;
        } else if (col_blocks >= 32U && ctas >= 512U && (sched & kRows4) != 0U && (sched & kColFast) != 0U) {
            sched = (sched & ~kHold) | kStage32;
        }
    }
    return sched;
}
// CTA waves of a call: kStageA runs 128-row CTAs (its weight and A stages take 55,296 bytes of LDS, 30,720 with kStage32;
// 256 rows would need 73,728 / 40,960 and 16 waves per CTA), every other form the rule of waves_for.
inline unsigned waves_of(const View& v, unsigned waves, unsigned form) {
    return (form & kStageA) != 0U ? 8U : waves_for(v.rows, v.in, waves);
}

// Calls l.template operator()<F>() with the 16-tile kernel form F = Form | the admitted schedule bits of `sched`.
template <unsigned Waves, unsigned Form, class L> inline void with_schedule(unsigned sched, const L& l) {
    if constexpr (Waves == 8U && Form == kWPacked) {
        switch (sched & kSchedule) {
        case kStageA: l.template operator()<Form | kStageA>(); return;
        case kStageA | kRows2: l.template operator()<Form | kStageA | kRows2>(); return;
        case kStageA | kColFast: l.template operator()<Form | kStageA | kColFast>(); return;
        case kStageA | kRows2 | kColFast: l.template operator()<Form | kStageA | kRows2 | kColFast>(); return;
        case kStageA | kRows4: l.template operator()<Form | kStageA | kRows4>(); return;
        case kStageA | kRows4 | kColFast: l.template operator()<Form | kStageA | kRows4 | kColFast>(); return;
        case kStageA | kRows4 | kHold: l.template operator()<Form | kStageA | kRows4 | kHold>(); return;
        case kStageA | kRows4 | kHold | kColFast: l.template operator()<Form | kStageA | kRows4 | kHold | kColFast>(); return;
        case kStageA | kRows4 | kStage32: l.template operator()<Form | kStageA | kRows4 | kStage32>(); return;
        case kStageA | kRows4 | kStage32 | kColFast: l.template operator()<Form | kStageA | kRows4 | kStage32 | kColFast>(); return;
        case kStageA | kRows4 | kStage32 | kLate: l.template operator()<Form | kStageA | kRows4 | kStage32 | kLate>(); return;
        case kStageA | kRows4 | kStage32 | kLate | kColFast:
            l.template operator()<Form | kStageA | kRows4 | kStage32 | kLate | kColFast>();
            return;
        case kStageA | kRows2 | kStage32 | kLate: l.template operator()<Form | kStageA | kRows2 | kStage32 | kLate>(); return;
        case kStageA | kRows2 | kStage32 | kLate | kColFast:
            l.template operator()<Form | kStageA | kRows2 | kStage32 | kLate | kColFast>();
            return;
        default: break;
        }
    }
    if constexpr (kCapRegisterForms) {
        if ((sched & kRows2) != 0U) {
            l.template operator()<Form | kRows2>();
            return;
        }
    }
    l.template operator()<Form>();
}
// Compact schedule table for single-stage K64 launches (in % 128 != 0, e.g. in = 192) and MultiView.
template <unsigned Waves, unsigned Form, class L> inline void with_schedule_k64(unsigned sched, const L& l) {
    if constexpr (Waves == 8U && Form == kWPacked) {
        switch (sched & kSchedule) {
        case kStageA | kRows4 | kHold: l.template operator()<Form | kStageA | kRows4 | kHold>(); return;
        case kStageA | kRows4 | kHold | kColFast: l.template operator()<Form | kStageA | kRows4 | kHold | kColFast>(); return;
        case kStageA | kRows4 | kStage32: l.template operator()<Form | kStageA | kRows4 | kStage32>(); return;
        case kStageA | kRows4 | kStage32 | kColFast: l.template operator()<Form | kStageA | kRows4 | kStage32 | kColFast>(); return;
        case kStageA | kRows4 | kStage32 | kLate: l.template operator()<Form | kStageA | kRows4 | kStage32 | kLate>(); return;
        case kStageA | kRows4 | kStage32 | kLate | kColFast:
            l.template operator()<Form | kStageA | kRows4 | kStage32 | kLate | kColFast>();
            return;
        case kStageA | kRows2 | kStage32 | kLate: l.template operator()<Form | kStageA | kRows2 | kStage32 | kLate>(); return;
        case kStageA | kRows2 | kStage32 | kLate | kColFast:
            l.template operator()<Form | kStageA | kRows2 | kStage32 | kLate | kColFast>();
            return;
        default: break;
        }
    }
    l.template operator()<Form>();
}
// Grid of a 16-tile launch: column-fast forms put the column blocks on x (the core's kColumnFast).
template <unsigned F> inline dim3 full_grid(unsigned gx, unsigned full, unsigned gz) {
    return (F & kColFast) != 0U ? dim3(full, gx, gz) : dim3(gx, full, gz);
}

template <unsigned Waves, unsigned Form> inline void launch(View v, unsigned sched, hipStream_t stream) {
    sched = resolve_grid(v, sched);
    const unsigned tiles = (v.count + 15U) / 16U, gx = (v.rows + 16U * Waves - 1U) / (16U * Waves);
    const Plan pl = plan(tiles, v.rows, true);
    const unsigned gz = v.batch > 1U ? v.batch : 1U;  // batched form: one product per grid z
    v.tile0 = 0U;
    if (v.in % 128U != 0U) {
        if (v.round_bf16 != 0U) {
            if (pl.full) with_schedule_k64<Waves, Form>(sched, [&]<unsigned F>() {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_linear<16, Waves, F, true>), full_grid<F>(gx, pl.full, gz), dim3(32U * Waves), 0, stream, v);
            });
            v.tile0 = 16U * pl.full;
            if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_linear<1, Waves, Form, true>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v);
            if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_linear<2, Waves, Form, true>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v);
            if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_linear<4, Waves, Form, true>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v);
            return;
        }
        if (pl.full) with_schedule_k64<Waves, Form>(sched, [&]<unsigned F>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel<16, Waves, F, true>), full_grid<F>(gx, pl.full, gz), dim3(32U * Waves), 0, stream, v);
        });
        v.tile0 = 16U * pl.full;
        if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel<1, Waves, Form, true>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v);
        if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel<2, Waves, Form, true>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v);
        if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel<4, Waves, Form, true>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v);
        return;
    }
    if (v.round_bf16 != 0U) {  // the store-epilogue entry: same grid and chains (batched: no bias, supported())
        if (pl.full) with_schedule<Waves, Form>(sched, [&]<unsigned F>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_linear<16, Waves, F>), full_grid<F>(gx, pl.full, gz), dim3(32U * Waves), 0, stream, v);
        });
        v.tile0 = 16U * pl.full;
        if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_linear<1, Waves, Form>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v);
        if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_linear<2, Waves, Form>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v);
        if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_linear<4, Waves, Form>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v);
        return;
    }
    if (pl.full) with_schedule<Waves, Form>(sched, [&]<unsigned F>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel<16, Waves, F>), full_grid<F>(gx, pl.full, gz), dim3(32U * Waves), 0, stream, v);
    });
    v.tile0 = 16U * pl.full;
    if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel<1, Waves, Form>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v);
    if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel<2, Waves, Form>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v);
    if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel<4, Waves, Form>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v);
}
template <unsigned Waves> inline void launch_form(const View& v, unsigned form, hipStream_t stream) {
    const unsigned sched = form & (kSchedule | kColAuto | kStage32Auto);
    if ((form & kWPacked) != 0U) launch<Waves, kWPacked>(v, sched, stream);
    else launch<Waves, 0U>(v, sched, stream);
}

// Caller checks supported(v) and the launch error (hipGetLastError).
inline void enqueue(const View& v, hipStream_t stream, unsigned waves = 0U, unsigned form = kFormRule) {
    const unsigned f = form_for(form);
    if (waves == 0U && v.rows <= 16U && r16_wmma_enabled()) {
        View w = v;
        w.tile0 = 0U;
        const unsigned tiles = (w.count + 15U) / 16U, gz = w.batch > 1U ? w.batch : 1U;
        const dim3 grid((tiles + kR16Waves - 1U) / kR16Waves, 1U, gz);
        if (w.round_bf16 != 0U) {
            if ((f & kWPacked) != 0U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_linear_r16<kWPacked>), grid, dim3(32U * kR16Waves), 0, stream, w, tiles);
            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_linear_r16<0U>), grid, dim3(32U * kR16Waves), 0, stream, w, tiles);
        } else {
            if ((f & kWPacked) != 0U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_r16<kWPacked>), grid, dim3(32U * kR16Waves), 0, stream, w, tiles);
            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_r16<0U>), grid, dim3(32U * kR16Waves), 0, stream, w, tiles);
        }
        return;
    }
    if (waves == 0U && v.in % 128U == 0U && wmma_panel::hip::requested() != wmma_panel::Width::legacy) {
        const auto panel = [&]<unsigned Form>() {
            if (v.round_bf16 != 0U)
                return try_panel<Form>(v, StoreRounded{v.count, 0U, v.accumulate, v.bias}, "dense_q8_linear", stream);
            return try_panel<Form>(v, Store{v.count, 0U, v.accumulate}, "dense_q8_raw", stream);
        };
        if ((f & kWPacked) != 0U ? panel.template operator()<kWPacked>() : panel.template operator()<0U>()) return;
    }
    if (waves_of(v, waves, f) == 16U) launch_form<16>(v, f, stream);
    else launch_form<8>(v, f, stream);
}

// The operand-image form (StoreImage): same grid, same chains, same CTA rule as enqueue.
inline bool supported_image(const View& v, const std::uint16_t* image) {
    return supported(v) && image != nullptr && v.accumulate == 0U && v.round_bf16 == 0U && v.count % 2U == 0U &&
           v.out_stride % 2U == 0U && reinterpret_cast<std::uintptr_t>(image) % 4U == 0U &&
           (v.batch <= 1U || v.batch_out % 2U == 0U);  // batched: every product's image columns start 4-byte aligned
}
template <unsigned Waves, unsigned Form, class E>
inline void launch_image(View v, std::uint16_t* image, typename E::Args e, unsigned sched, hipStream_t stream) {
    sched = resolve_grid(v, sched);
    const unsigned tiles = (v.count + 15U) / 16U, gx = (v.rows + 16U * Waves - 1U) / (16U * Waves);
    const Plan pl = plan(tiles, v.rows, true);
    const unsigned gz = v.batch > 1U ? v.batch : 1U;  // batched form: one product per grid z
    v.tile0 = 0U;
    if (v.in % 128U != 0U) {
        if (pl.full) with_schedule_k64<Waves, Form>(sched, [&]<unsigned F>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_image<16, Waves, F, E, true>), full_grid<F>(gx, pl.full, gz), dim3(32U * Waves), 0, stream, v, image, e);
        });
        v.tile0 = 16U * pl.full;
        if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_image<1, Waves, Form, E, true>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v, image, e);
        if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_image<2, Waves, Form, E, true>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v, image, e);
        if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_image<4, Waves, Form, E, true>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v, image, e);
        return;
    }
    if (pl.full) with_schedule<Waves, Form>(sched, [&]<unsigned F>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_image<16, Waves, F, E>), full_grid<F>(gx, pl.full, gz), dim3(32U * Waves), 0, stream, v, image, e);
    });
    v.tile0 = 16U * pl.full;
    if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_image<1, Waves, Form, E>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v, image, e);
    if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_image<2, Waves, Form, E>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v, image, e);
    if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_image<4, Waves, Form, E>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v, image, e);
}
template <unsigned Waves, class E>
inline void launch_image_form(const View& v, std::uint16_t* image, typename E::Args e, unsigned form, hipStream_t stream) {
    const unsigned sched = form & (kSchedule | kColAuto | kStage32Auto);
    if ((form & kWPacked) != 0U) launch_image<Waves, kWPacked, E>(v, image, e, sched, stream);
    else launch_image<Waves, 0U, E>(v, image, e, sched, stream);
}
// Caller checks supported_image(v, image) and the launch error. waves / form: the rules of enqueue (same bits either way).
template <class E>
inline void enqueue_image(const View& v, std::uint16_t* image, typename E::Args e, hipStream_t stream, unsigned waves = 0U,
                          unsigned form = kFormRule) {
    const unsigned f = form_for(form);
    if (waves == 0U && v.rows <= 16U && r16_wmma_enabled()) {
        View w = v;
        w.tile0 = 0U;
        const unsigned tiles = (w.count + 15U) / 16U, gz = w.batch > 1U ? w.batch : 1U;
        const dim3 grid((tiles + kR16Waves - 1U) / kR16Waves, 1U, gz);
        if ((f & kWPacked) != 0U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_image_r16<kWPacked, E>), grid, dim3(32U * kR16Waves), 0, stream, w, image, e, tiles);
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_image_r16<0U, E>), grid, dim3(32U * kR16Waves), 0, stream, w, image, e, tiles);
        return;
    }
    if (waves == 0U && v.in % 128U == 0U && wmma_panel::hip::requested() != wmma_panel::Width::legacy) {
        const StoreImage<E> store{v.count, 0U, image, e};
        if ((f & kWPacked) != 0U ? try_panel<kWPacked>(v, store, "dense_q8_image", stream)
                          : try_panel<0U>(v, store, "dense_q8_image", stream)) return;
    }
    if (waves_of(v, waves, f) == 16U) launch_image_form<16, E>(v, image, e, f, stream);
    else launch_image_form<8, E>(v, image, e, f, stream);
}
template <unsigned Waves, unsigned Form>
inline void launch_bf16(View v, std::uint16_t* image, unsigned sched, hipStream_t stream) {
    sched = resolve_grid(v, sched);
    const unsigned tiles = (v.count + 15U) / 16U, gx = (v.rows + 16U * Waves - 1U) / (16U * Waves);
    const Plan pl = plan(tiles, v.rows, true);
    const unsigned gz = v.batch > 1U ? v.batch : 1U;
    v.tile0 = 0U;
    if (v.in % 128U != 0U) {
        if (pl.full) with_schedule_k64<Waves, Form>(sched, [&]<unsigned F>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_bf16<16, Waves, F, true>), full_grid<F>(gx, pl.full, gz), dim3(32U * Waves), 0, stream, v, image);
        });
        v.tile0 = 16U * pl.full;
        if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_bf16<1, Waves, Form, true>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v, image);
        if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_bf16<2, Waves, Form, true>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v, image);
        if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_bf16<4, Waves, Form, true>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v, image);
        return;
    }
    if (pl.full) with_schedule<Waves, Form>(sched, [&]<unsigned F>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_bf16<16, Waves, F>), full_grid<F>(gx, pl.full, gz), dim3(32U * Waves), 0, stream, v, image);
    });
    v.tile0 = 16U * pl.full;
    if (pl.tc == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_bf16<1, Waves, Form>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v, image);
    if (pl.tc == 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_bf16<2, Waves, Form>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v, image);
    if (pl.tc == 4U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_bf16<4, Waves, Form>), dim3(gx, pl.gy, gz), dim3(32U * Waves), 0, stream, v, image);
}
template <unsigned Waves>
inline void launch_bf16_form(const View& v, std::uint16_t* image, unsigned form, hipStream_t stream) {
    const unsigned sched = form & (kSchedule | kColAuto | kStage32Auto);
    if ((form & kWPacked) != 0U) launch_bf16<Waves, kWPacked>(v, image, sched, stream);
    else launch_bf16<Waves, 0U>(v, image, sched, stream);
}
inline void enqueue_bf16(const View& v, std::uint16_t* image, hipStream_t stream, unsigned waves = 0U,
                         unsigned form = kFormRule) {
    const unsigned f = form_for(form);
    if (waves == 0U && v.rows <= 16U && r16_wmma_enabled()) {
        View w = v;
        w.tile0 = 0U;
        const unsigned tiles = (w.count + 15U) / 16U, gz = w.batch > 1U ? w.batch : 1U;
        const dim3 grid((tiles + kR16Waves - 1U) / kR16Waves, 1U, gz);
        if ((f & kWPacked) != 0U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_bf16_r16<kWPacked>), grid, dim3(32U * kR16Waves), 0, stream, w, image, tiles);
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_bf16_r16<0U>), grid, dim3(32U * kR16Waves), 0, stream, w, image, tiles);
        return;
    }
    if (waves_of(v, waves, f) == 16U) launch_bf16_form<16>(v, image, f, stream);
    else launch_bf16_form<8>(v, image, f, stream);
}
// Independent FP32 chains per K part, added in unfused order by Store.
// Caller validates each equal-width part; the stream orders the output additions. The store epilogue (round_bf16, bias)
// runs on the last part only, on the full sum: the bits of the unfused parts followed by one epilogue pass.
inline void enqueue_parts(View v, unsigned parts, hipStream_t stream, unsigned form = kFormRule) {
    const std::uint32_t round = v.round_bf16;
    const float* bias = v.bias;
    for (unsigned part = 0; part < parts; ++part) {
        const bool last = part + 1U == parts;
        v.round_bf16 = last ? round : 0U;
        v.bias = last ? bias : nullptr;
        enqueue(v, stream, 0U, form);
        if (last) break;
        v.k_bytes += v.in / 32U * 34U;
        v.codes += v.in;
        v.deltas += v.in / 32U;
        v.accumulate = 1U;
    }
}
// Zero-copy sibling projection concatenation (MultiView): fuses up to 4 Q8_0 projections sharing the same A8
// activation rows into ONE 16-tile launch without copying or repacking weights. Flat scalar segment fields
// (no dynamic array indexing -> 0 scratch spills on gfx1151). Each segment's output count must be a multiple of 16;
// every output runs the exact same ascending K16 FP16 WMMA chain and epilogue as its separate launch.
struct MultiView {
    static constexpr unsigned kMaxSegments = 4U;
    const std::uint8_t *w0 = nullptr, *w1 = nullptr, *w2 = nullptr, *w3 = nullptr;
    float *out0 = nullptr, *out1 = nullptr, *out2 = nullptr, *out3 = nullptr;
    std::uint32_t stride0 = 0U, stride1 = 0U, stride2 = 0U, stride3 = 0U;
    std::uint32_t end0 = 0xffffffffU, end1 = 0xffffffffU, end2 = 0xffffffffU;
    std::uint32_t seg_count = 0U;
    const std::int8_t* codes = nullptr;
    const float* deltas = nullptr;
    std::uint32_t row_bytes = 0U, k_bytes = 0U;
    std::uint32_t in = 0U, count = 0U, rows = 0U, x_stride = 0U;
    std::uint32_t tile0 = 0U, round_bf16 = 0U;
};

struct MultiIn {
    const std::uint8_t *w0, *w1, *w2, *w3;
    std::uint32_t end0, end1, end2;
    const std::int8_t* codes;
    const float* deltas;
    std::uint32_t row_bytes, k_bytes, count, x_stride, tile0;
};
struct MultiOut {
    float *out0, *out1, *out2, *out3;
    std::uint32_t stride0, stride1, stride2, stride3;
    std::uint32_t end0, end1, end2, count, tile0;
};

template <unsigned Waves, unsigned Form = 0U> struct MultiCols {
    using WeightSource = ::strix::weight::hip::Q8F16Source;
    static constexpr unsigned kWaves = Waves;
    // Per-thread stager weight row resolved once at kernel entry (uniform segment pointers -> 0 private scratch).
    const std::uint8_t* w_row;
    const std::int8_t* codes;
    const float* deltas;
    std::uint32_t count, x_stride, tile0;
    __device__ __forceinline__ ColumnTile tile(unsigned i) const {
        const unsigned o = 16U * (tile0 + i);
        return {nullptr, nullptr, 0U, o < count};
    }
    __device__ __forceinline__ const std::uint8_t* stage_at(unsigned, unsigned, unsigned unit) const {
        return w_row + (unit / 2U) * 34U;
    }
    __device__ __forceinline__ WeightSource::StageRaw stage_load(unsigned tile, unsigned col, unsigned unit) const {
        return WeightSource::stage_load(stage_at(tile, col, unit));
    }
    __device__ __forceinline__ void stage_decode(const WeightSource::StageRaw& raw, U4* nb) const {
        WeightSource::template stage_decode<Form>(raw, nb);
    }
    __device__ __forceinline__ WeightSource::BlockRaw stage_half_load(unsigned tile, unsigned col, unsigned unit) const {
        return WeightSource::block_load(stage_at(tile, col, unit));
    }
    __device__ __forceinline__ void stage_half_decode(const WeightSource::BlockRaw& raw, U4* nb) const {
        WeightSource::block_decode(raw, nb);
    }
    __device__ __forceinline__ void stage(unsigned tile, unsigned col, unsigned unit, U4* nb) const {
        stage_decode(stage_load(tile, col, unit), nb);
    }
    __device__ __forceinline__ WeightSource::ActivationRaw fragment_load(unsigned row, unsigned unit) const {
        return WeightSource::activation_load(codes, deltas, x_stride, row, unit);
    }
    __device__ __forceinline__ Half16 fragment_half(const WeightSource::ActivationRaw& raw) const {
        return WeightSource::activation_half(raw);
    }
    __device__ __forceinline__ Half16 fragment(unsigned row, unsigned unit) const {
        return fragment_half(fragment_load(row, unit));
    }
};
template <unsigned Waves, unsigned Form> struct MultiRows2Cols : MultiCols<Waves, Form> {
    static constexpr unsigned kWaveTiles = 8U, kWaveRowTiles = 2U;
};
template <unsigned Waves, unsigned Form> struct MultiRows4Cols : MultiCols<Waves, Form> {
    static constexpr unsigned kWaveTiles = 4U, kWaveRowTiles = 4U;
};
template <unsigned Waves, unsigned Form>
using MultiGeometryOf =
    std::conditional_t<(Form & kRows4) != 0U, MultiRows4Cols<Waves, Form & kWPacked>,
                       std::conditional_t<(Form & kRows2) != 0U, MultiRows2Cols<Waves, Form & kWPacked>,
                                          MultiCols<Waves, Form & kWPacked>>>;
template <unsigned Waves, unsigned Form>
using MultiColsOf = std::conditional_t<(Form & kStageA) != 0U, StagedCols<MultiGeometryOf<Waves, Form>, Form>,
                                       std::conditional_t<(Form & kRows2) != 0U, MultiRows2Cols<Waves, Form & kWPacked>,
                                                          MultiCols<Waves, Form>>>;
template <unsigned TC, unsigned Waves, unsigned Form>
__device__ __forceinline__ MultiColsOf<Waves, Form> multi_cols_of(const MultiIn& v) {
    using ColsT = MultiColsOf<Waves, Form>;
    const unsigned tid = threadIdx.x;
    const unsigned cblock = kColumnFast<ColsT> ? blockIdx.x : blockIdx.y;
    const unsigned stile = cblock * TC + (tid < 16U * TC ? tid / 16U : 0U);
    const unsigned o0 = 16U * (v.tile0 + stile) + (tid & 15U);
    const unsigned o = o0 < v.count ? o0 : v.count - 1U;
    // Uniform segment bases prevent LLVM from folding pointer selects into an indexed alloca load of MultiIn.
    const std::uint8_t* base = f16_dense_tall::detail::uniform(v.w0);
    unsigned lo = o;
    if (o >= v.end0) { base = f16_dense_tall::detail::uniform(v.w1); lo = o - v.end0; }
    if (o >= v.end1) { base = f16_dense_tall::detail::uniform(v.w2); lo = o - v.end1; }
    if (o >= v.end2) { base = f16_dense_tall::detail::uniform(v.w3); lo = o - v.end2; }
    ColsT c{};
    c.w_row = base + static_cast<std::size_t>(lo) * v.row_bytes + v.k_bytes;
    c.codes = v.codes;
    c.deltas = v.deltas;
    c.count = v.count;
    c.x_stride = v.x_stride;
    c.tile0 = v.tile0;
    return c;
}

template <bool RoundBf16> struct StoreMulti {
    MultiOut v;
    struct Tile {
        float* y;
        unsigned stride;
        bool live;
    };
    __device__ __forceinline__ Tile open(unsigned i, const ColumnTile&, unsigned c) const {
        // Every segment width is a multiple of 16, so all 16 columns of tile i share one uniform segment.
        const unsigned o_tile = f16_dense_tall::detail::uni(16U * (v.tile0 + i));
        if (o_tile >= v.count) return {nullptr, 0U, false};
        float* base = f16_dense_tall::detail::uniform(v.out0);
        unsigned st = f16_dense_tall::detail::uni(v.stride0);
        unsigned lo_tile = o_tile;
        if (o_tile >= v.end0) { base = f16_dense_tall::detail::uniform(v.out1); st = f16_dense_tall::detail::uni(v.stride1); lo_tile = o_tile - v.end0; }
        if (o_tile >= v.end1) { base = f16_dense_tall::detail::uniform(v.out2); st = f16_dense_tall::detail::uni(v.stride2); lo_tile = o_tile - v.end1; }
        if (o_tile >= v.end2) { base = f16_dense_tall::detail::uniform(v.out3); st = f16_dense_tall::detail::uni(v.stride3); lo_tile = o_tile - v.end2; }
        return {base + lo_tile + c, st, o_tile + c < v.count};
    }
    __device__ __forceinline__ void put(const Tile& t, unsigned r, float value) const {
        if (!t.live) return;
        float* dst = t.y + static_cast<std::size_t>(r) * t.stride;
        if constexpr (RoundBf16) *dst = ::strix::ops::glu::epilogue<::strix::ops::glu::Round::bf16>(value, nullptr, 0U);
        else *dst = value;
    }
    __device__ __forceinline__ void close() const {}
    template <class F> __device__ __forceinline__ void run(F&& f) { f(*this); }
};

template <unsigned TC, unsigned Waves, unsigned Form, bool RoundBf16>
__global__ __launch_bounds__(32 * Waves) void kernel_multi(MultiIn in_v, MultiOut out_v, unsigned in_k, unsigned rows) {
    __shared__ LdsOf<TC, Waves, Form> lds;
    core<TC>(nullptr, in_k, rows, multi_cols_of<TC, Waves, Form>(in_v), lds, StoreMulti<RoundBf16>{out_v});
}

inline bool supported_multi(const MultiView& v) {
    if (v.seg_count == 0U || v.seg_count > MultiView::kMaxSegments || !v.codes || !v.deltas || !v.rows || !v.count || !v.in ||
        v.in % 128U != 0U || v.x_stride % 32U != 0U || v.in > v.x_stride)
        return false;
    const std::uint8_t* ws[4] = {v.w0, v.w1, v.w2, v.w3};
    float* outs[4] = {v.out0, v.out1, v.out2, v.out3};
    const std::uint32_t strides[4] = {v.stride0, v.stride1, v.stride2, v.stride3};
    const std::uint32_t ends[4] = {v.seg_count == 1U ? v.count : v.end0,
                                   v.seg_count == 2U ? v.count : v.end1,
                                   v.seg_count == 3U ? v.count : v.end2,
                                   v.count};
    std::uint32_t prev = 0U;
    for (std::uint32_t m = 0U; m < v.seg_count; ++m) {
        if (!ws[m] || !outs[m] || ends[m] <= prev) return false;
        const std::uint32_t width = ends[m] - prev;
        if (width % 16U != 0U || strides[m] < width) return false;
        prev = ends[m];
    }
    return prev == v.count;
}

template <unsigned Waves, unsigned Form>
inline void launch_multi(MultiView v, unsigned sched, hipStream_t stream) {
    View proxy{};
    proxy.in = v.in;
    proxy.count = v.count;
    proxy.rows = v.rows;
    proxy.batch = 1U;
    sched = resolve_grid(proxy, sched);
    const unsigned tiles = (v.count + 15U) / 16U;
    // 0 = padded TC=16, 1 = TC=4 tail when rest <= 8 (avoids >=50% wasted TC=16 CTA; keeps 1 launch when >50% live),
    // 2 = always TC=4 tail (plan(tiles, rows, false)).
    static const int multi_tail = envcfg::integer("STRIX_F16_Q8A8_MULTI_TAIL", 1);
    const unsigned gx = (v.rows + 16U * Waves - 1U) / (16U * Waves);
    v.tile0 = 0U;
    const std::uint32_t end0 = v.seg_count > 1U ? v.end0 : ~0U;
    const std::uint32_t end1 = v.seg_count > 2U ? v.end1 : ~0U;
    const std::uint32_t end2 = v.seg_count > 3U ? v.end2 : ~0U;
    MultiIn in_v{v.w0, v.w1, v.w2, v.w3, end0, end1, end2,
                 v.codes, v.deltas, v.row_bytes, v.k_bytes, v.count, v.x_stride, 0U};
    MultiOut out_v{v.out0, v.out1, v.out2, v.out3,
                   v.stride0, v.stride1, v.stride2, v.stride3, end0, end1, end2, v.count, 0U};
    const unsigned rest = tiles % 16U;
    const bool split_tail = rest != 0U && (multi_tail >= 2 || (multi_tail == 1 && rest <= 8U));
    const unsigned full = split_tail ? (tiles / 16U) : ((tiles + 15U) / 16U);
    const unsigned tail_gy = split_tail ? ((rest + 3U) / 4U) : 0U;
    if (v.round_bf16 != 0U) {
        if (full) with_schedule_k64<Waves, Form>(sched, [&]<unsigned F>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_multi<16, Waves, F, true>), full_grid<F>(gx, full, 1U), dim3(32U * Waves), 0, stream, in_v, out_v, v.in, v.rows);
        });
        if (tail_gy) {
            in_v.tile0 = out_v.tile0 = 16U * full;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_multi<4, Waves, Form, true>), dim3(gx, tail_gy, 1U), dim3(32U * Waves), 0, stream, in_v, out_v, v.in, v.rows);
        }
    } else {
        if (full) with_schedule_k64<Waves, Form>(sched, [&]<unsigned F>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_multi<16, Waves, F, false>), full_grid<F>(gx, full, 1U), dim3(32U * Waves), 0, stream, in_v, out_v, v.in, v.rows);
        });
        if (tail_gy) {
            in_v.tile0 = out_v.tile0 = 16U * full;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel_multi<4, Waves, Form, false>), dim3(gx, tail_gy, 1U), dim3(32U * Waves), 0, stream, in_v, out_v, v.in, v.rows);
        }
    }
}

inline void enqueue_multi(const MultiView& v, hipStream_t stream, unsigned form = kFormRule) {
    const unsigned f = form_for(form);
    const unsigned sched = f & (kSchedule | kColAuto | kStage32Auto);
    if ((f & kWPacked) != 0U) {
        if ((f & kStageA) != 0U || waves_for(v.rows, v.in, 0U) == 8U) launch_multi<8, kWPacked>(v, sched, stream);
        else launch_multi<16, kWPacked>(v, sched, stream);
    } else {
        if (waves_for(v.rows, v.in, 0U) == 16U) launch_multi<16, 0U>(v, sched, stream);
        else launch_multi<8, 0U>(v, sched, stream);
    }
}
}  // namespace strix::core::f16_dense_tall::q8a8
