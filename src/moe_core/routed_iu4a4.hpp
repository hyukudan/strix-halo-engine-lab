#pragma once
// Routed integer W4A4 prefill for engines whose router leaves device top-k ids [rows][TopK] (DS41, GLM, MiniMax, and any
// engine without the Qwen known-rows plan): the shared device planner (moe_core/expert_rows_plan.hpp, tiles of at most
// grouped_iu4a4_csr::kTileRows assignments of one expert) feeds the rot binding (moe_core/grouped_iu4a4_csr.hpp, the
// grouped trait of core/iu4a4_dense.hpp). Output: the raw slot rows eo[row * TopK + slot][hidden] (FP32, unweighted), which
// the engine's own combine weights and sums (moe_core/route_wave_kernel.hpp enqueue_combine or the engine's equivalent),
// so the shared expert, the route scale and the combine order stay the engine's. FAST / TURBO class only (bits differ from
// every FP16 / A8 form); the tier is the engine's, the recipe is its [moe.a4_policy].
//
// An engine supplies:
//   Input   float operator()(unsigned row, unsigned k) const  - the FP32 value of input k of prompt row `row`
//   Act     float operator()(float gate, float up) const      - its activation (clamp, alpha, ...), FP32
// and the layer image (resident, or a streamed layer scratch, grouped_iu4a4_csr::enqueue_stream_gguf / its own Source).
#include "moe_core/expert_rows_plan.hpp"
#include "moe_core/grouped_iu4a4_csr.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>

namespace strix::moe_core::routed_iu4a4 {

namespace csr = grouped_iu4a4_csr;
// The planner's expert table is a power of two of at least one wave (device_plan.hpp); a bank of 288 or 384 experts plans over 512. An id past
// the bank is refused at tile admission (fail_plan), as an id past the table is by the planner.
template <unsigned Experts>
inline constexpr unsigned kPlanExperts = std::bit_ceil(Experts) < 32U ? 32U : std::bit_ceil(Experts);  // whole waves (csr_scan)
// Status word bits (device, cleared by the caller; the engine decides what a set bit means for its rows).
inline constexpr unsigned kPlanFailed = 1U, kNonFinite = 2U;

// The experts one rank holds under expert parallelism: expert_rows::OwnerRange [first, end) of the bank of Experts (the
// planner's own range, moe_core/expert_rows_plan.hpp). The image of an owned pass holds end - first experts, expert id at
// local index id - first; a route to an expert outside the range is another rank's and is left out of this rank's plan
// (its slot rows are not written), not a plan failure. An id past the bank still fails the plan. [0, Experts) is the whole
// bank: the engine calls enqueue (the plan of every slot) for it.
using Owned = expert_rows::OwnerRange;

// Device bytes of one call over at most `capacity` prompt rows.
template <unsigned Experts, unsigned TopK>
struct Sizes {
    static constexpr std::size_t plan(unsigned capacity) {
        return csr::align256(expert_rows::words<kPlanExperts<Experts>, TopK>(capacity, csr::kTileRows) * sizeof(unsigned));
    }
    static constexpr std::size_t workspace(unsigned capacity, unsigned hidden, unsigned inter) {
        return csr::workspace(capacity, capacity * TopK, hidden, inter).bytes;
    }
    static constexpr std::size_t eo(unsigned capacity, unsigned hidden) { return std::size_t{capacity} * TopK * hidden * 4U; }
};
static_assert(Sizes<128U, 4U>::plan(4096U) % 256U == 0U, "the plan part keeps the 256-byte alignment of the workspace");

}  // namespace strix::moe_core::routed_iu4a4

#if defined(__HIPCC__)
namespace strix::moe_core::routed_iu4a4 {

// A failed plan (an id >= Experts, a repeated expert in a row) leaves no tile: the pass stores nothing, the status says so.
template <unsigned = 0U>
__global__ void plan_status_kernel(const unsigned* failure, unsigned* status) {
    if (threadIdx.x == 0U && *failure != 0U) atomicOr(status, kPlanFailed);
}

template <class Input, class Act>
struct View {
    Input in;
    Act act;
    expert_rows::Tables t;
    unsigned* status;
    unsigned top_k;
    __device__ __forceinline__ unsigned tile_count() const { return *t.tile_count; }
    __device__ __forceinline__ csr::hip::Tile tile(unsigned i) const {
        const unsigned begin = t.begins[i];
        return {t.experts[i], begin, t.begins[i + 1U] - begin};
    }
    __host__ __device__ __forceinline__ const std::uint32_t* token_rows() const { return t.rows; }
    __device__ __forceinline__ float input(unsigned r, unsigned k) const { return in(r, k); }
    __device__ __forceinline__ void fail_row(unsigned) const { atomicOr(status, kNonFinite); }
    __device__ __forceinline__ void fail_plan() const { atomicOr(status, kPlanFailed); }
    __device__ __forceinline__ float activation(float gate, float up) const { return act(gate, up); }
    __device__ __forceinline__ float round(float v) const { return v; }
    __device__ __forceinline__ std::uint32_t destination(unsigned pos) const { return t.rows[pos] * top_k + t.slots[pos]; }
    __device__ __forceinline__ void slot_max(unsigned, float) const {}
};
// Owned pass (enqueue_owned): the planner's tiles name bank ids of the held range only; the image is indexed locally.
template <class Input, class Act>
struct OwnedView : View<Input, Act> {
    unsigned first;
    __device__ __forceinline__ csr::hip::Tile tile(unsigned i) const {
        const unsigned begin = this->t.begins[i];
        return {this->t.experts[i] - first, begin, this->t.begins[i + 1U] - begin};
    }
};
// The common input forms.
struct F32Rows {  // FP32 rows, `stride` floats apart
    const float* x;
    std::size_t stride;
    __device__ __forceinline__ float operator()(unsigned r, unsigned k) const { return x[std::size_t{r} * stride + k]; }
};
struct Bf16Rows {  // BF16 rows, `stride` elements apart
    const std::uint16_t* x;
    std::size_t stride;
    __device__ __forceinline__ float operator()(unsigned r, unsigned k) const {
        return __uint_as_float(static_cast<unsigned>(x[std::size_t{r} * stride + k]) << 16U);
    }
};
struct A8Rows {  // int8 codes [rows][width] with one FP32 step per 32 inputs [rows][width / 32] (the A8 row image)
    const std::int8_t* codes;
    const float* steps;
    unsigned width;
    __device__ __forceinline__ float operator()(unsigned r, unsigned k) const {
        return static_cast<float>(codes[std::size_t{r} * width + k]) * steps[std::size_t{r} * (width / 32U) + k / 32U];
    }
};

// Device buffers of one call: plan (Sizes::plan), workspace (Sizes::workspace, 256-byte aligned), eo (Sizes::eo floats
// of the call's rows), status (one word, cleared by the caller).
struct Buffers {
    unsigned* plan;
    std::uint8_t* workspace;
    float* eo;
    unsigned* status;
};

// Build the CSR route plan into `plan` and mirror any plan failure into `status`.
template <unsigned Experts, unsigned TopK>
inline hipError_t enqueue_plan(const std::uint32_t* ids, unsigned rows, unsigned capacity, unsigned* plan, unsigned* status,
                               expert_rows::Tables& tables, hipStream_t s) {
    if (!ids || rows == 0U || rows > capacity || capacity > 65535U || !plan || !status) return hipErrorInvalidValue;
    tables = {};
    if (const hipError_t e = expert_rows::enqueue<kPlanExperts<Experts>, TopK>(ids, rows, capacity, csr::kTileRows, csr::kTileRows, plan, tables, s);
        e != hipSuccess)
        return e;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, plan_status_kernel<>, dim3(1), dim3(32), 0, s, static_cast<const unsigned*>(tables.failure), status);
    return hipGetLastError();
}

// Launch the routed W4A4 body against a CSR plan already built by `enqueue_plan`.
template <unsigned Experts, unsigned TopK, class Input, class Act>
inline hipError_t enqueue_planned(const expert_rows::Tables& tables, unsigned rows, const Input& input, const Act& act,
                                  const csr::Image& image, const Buffers& b, hipStream_t s) {
    if (rows == 0U || image.experts != Experts || !image.down_codes || !csr::supported(image.hidden, image.intermediate) ||
        !b.workspace || !b.eo || !b.status)
        return hipErrorInvalidValue;
    const unsigned assignments = rows * TopK;
    const unsigned tiles = expert_rows::tile_capacity(rows, TopK, kPlanExperts<Experts>, csr::kTileRows);
    const View<Input, Act> view{input, act, tables, b.status, TopK};
    const unsigned tile_cap = rows < csr::kTileRows ? rows : csr::kTileRows;
    const auto status = csr::hip::launch(view, image, rows, assignments, tiles, true, {b.eo, image.hidden}, b.workspace, s, [] {}, tile_cap);
    return status.status;
}

// One routed pass over `rows` <= capacity prompt rows (ids: device [rows][TopK], every id < Experts, no repeat in a row).
// The image holds Experts experts of (hidden, inter); down must be in the image (full pass). A rank that holds part of the
// bank calls enqueue_owned.
template <unsigned Experts, unsigned TopK, class Input, class Act>
inline hipError_t enqueue(const std::uint32_t* ids, unsigned rows, unsigned capacity, const Input& input, const Act& act,
                          const csr::Image& image, const Buffers& b, hipStream_t s) {
    if (!ids || rows == 0U || rows > capacity || capacity > 65535U || image.experts != Experts || !image.down_codes ||
        !csr::supported(image.hidden, image.intermediate) || !b.plan || !b.workspace || !b.eo || !b.status)
        return hipErrorInvalidValue;
    expert_rows::Tables tables{};
    if (const hipError_t e = enqueue_plan<Experts, TopK>(ids, rows, capacity, b.plan, b.status, tables, s); e != hipSuccess) return e;
    return enqueue_planned<Experts, TopK>(tables, rows, input, act, image, b, s);
}

namespace detail {
template <unsigned Experts, unsigned TopK, class Input, class Act>
inline hipError_t enqueue_owned_pass(const std::uint32_t* ids, unsigned rows, unsigned capacity, Owned owned, const Input& input,
                                     const Act& act, const csr::Image& image, const Buffers& b, bool down, hipStream_t s) {
    if (!ids || rows == 0U || rows > capacity || capacity > 65535U || !expert_rows::admits(owned, Experts) ||
        image.experts != owned.count() || (down && !image.down_codes) || !csr::supported(image.hidden, image.intermediate) || !b.plan ||
        !b.workspace || !b.eo || !b.status)
        return hipErrorInvalidValue;
    const unsigned assignments = rows * TopK;
    // The plan table is padded past the bank (kPlanExperts): the planner's bank policy fails an id at or past Experts
    // (kPlanFailed below), as the whole-bank pass refuses such an id at tile admission.
    expert_rows::Tables tables{};
    if (const hipError_t e = expert_rows::enqueue<kPlanExperts<Experts>, TopK, Experts>(ids, rows, capacity, csr::kTileRows, csr::kTileRows,
                                                                                        b.plan, tables, s, owned);
        e != hipSuccess)
        return e;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, plan_status_kernel<>, dim3(1), dim3(32), 0, s, static_cast<const unsigned*>(tables.failure), b.status);
    if (const hipError_t e = hipGetLastError(); e != hipSuccess) return e;
    const unsigned tiles = expert_rows::tile_capacity(rows, TopK, kPlanExperts<Experts>, csr::kTileRows);
    const OwnedView<Input, Act> view{{input, act, tables, b.status, TopK}, owned.first};
    const csr::hip::Destination dest{b.eo, down ? image.hidden : image.intermediate};
    const unsigned tile_cap = rows < csr::kTileRows ? rows : csr::kTileRows;
    const auto status = csr::hip::launch(view, image, rows, assignments, tiles, down, dest, b.workspace, s, [] {}, tile_cap);
    return status.status;
}
}  // namespace detail

// One routed pass of the experts this rank holds (`owned`, inside the bank of Experts) over `rows` <= capacity prompt
// rows: the same plan buffers and sizes as enqueue (Sizes<Experts, TopK>), the planner keeps only the assignments of the
// held experts (in the order enqueue plans them), the image holds owned.count() experts (local index id - first). Writes
// the slot rows eo[row * TopK + slot] of held experts only; every other slot row is left as it was. A tile runs the same
// body on the same rows as in enqueue, so a held slot's row is enqueue's row for that slot.
template <unsigned Experts, unsigned TopK, class Input, class Act>
inline hipError_t enqueue_owned(const std::uint32_t* ids, unsigned rows, unsigned capacity, Owned owned, const Input& input,
                                const Act& act, const csr::Image& image, const Buffers& b, hipStream_t s) {
    return detail::enqueue_owned_pass<Experts, TopK>(ids, rows, capacity, owned, input, act, image, b, true, s);
}
// Gate / up only form of enqueue_owned (a layer whose down keeps the engine's incumbent kernel, moe-a4-policy-v1
// ":down" fallback): the same plan and W4A4 gate / up, then b.eo[row * TopK + slot] takes the activated row h
// (image.intermediate FP32 values, unweighted) of each held slot instead of its down output; every other slot row is
// left as it was. The image's down part is not read (it may be absent). Non-finite h sets kNonFinite.
template <unsigned Experts, unsigned TopK, class Input, class Act>
inline hipError_t enqueue_owned_gate_up(const std::uint32_t* ids, unsigned rows, unsigned capacity, Owned owned, const Input& input,
                                        const Act& act, const csr::Image& image, const Buffers& b, hipStream_t s) {
    return detail::enqueue_owned_pass<Experts, TopK>(ids, rows, capacity, owned, input, act, image, b, false, s);
}

}  // namespace strix::moe_core::routed_iu4a4
#endif
