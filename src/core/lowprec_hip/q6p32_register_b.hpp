#pragma once

// Register-B W6 decode projection on the resident tiled Q6P32 image (TURBO lever, see profile::tensor_w6).
//
// Mechanism: one CTA owns 64 output columns (four waves of 16 = four tiled panels) and all 16/32/48/64 activation
// rows. Activations go through LDS once per K64 stage (FP32 rows are rounded to BF16 while staging); the weights never
// do. Lane half h reads the whole K32 block h of its column for the stage straight from the tiled image (16 B codes,
// 8 B high bits, FP16 scale) and unpacks exact BF16 codes; the two halves then swap words and scale (v_permlanex16,
// VALU, no LDS) so every lane holds both blocks. Weight words of the next two stages are in flight during the current
// stage's WMMAs. Each K32 block is a two-WMMA chain from zero scaled by its group scale into the FP32 accumulator
// (scale after accumulate; the format has one scale per 32 inputs). K is cut into shape-only logical slices: rows <= 16
// run them on separate CTAs and the last CTA of a column tile to arrive sums them in ascending order (integer ticket);
// taller heights fold them in-CTA in the same order. A row's bits never depend on the live height or the chunking.
// Lossy versus the incumbent BF16(d x code) operand: TURBO only.

#include "core/round_store.hpp"
#include "core/row_transforms.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/device/runtime.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/lowprec/q6p32.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "strix/q6p_registry.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace strix::lowprec::hip_backend::w6_register_b {

namespace gpu = strix::device::native;

inline constexpr std::string_view kIdentity = lowprec::w6::kRegisterBIdentity;
inline constexpr unsigned kStageK = 64U, kCtaColumns = 64U, kMaxRows = 64U, kSplitRows = 16U;

// Logical K slices of one tensor: a function of its shape (and the device's compute-unit count) only, so a row's bits
// never depend on the live height. The most slices (<= kMaxSlices) that divide the K64 stages, leave each slice
// >= kMinSliceStages stages (two prefetched stages plus work) and keep tiles x slices <= units x kCtasPerUnit, where
// units is hipDeviceAttributeMultiprocessorCount (20 on gfx1151: work-group processors). Measured on gfx1151 (quiet
// turns w6portQ3/Q4, hot R1 kernel): q 3072 x 2304 at 6 slices (288 CTAs) 20-21 us, at 2 slices (96 CTAs) 18-19 us,
// the reference kernel 18.2 us; kv 1024 x 2304 at 6 slices (96 CTAs) 8 us (reference 10.0).
// On 20 units (120 CTAs): kv -> 6, q -> 2, wo 2304 x 3072 (36 tiles, 48 stages) -> 3.
// The unit count is an input, so the bits are stable per device but differ between devices with another unit count
// (TURBO lever): never compare W6 register-B receipts across such devices as bit-identical.
inline constexpr unsigned kMaxSlices = 6U, kMinSliceStages = 4U, kCtasPerUnit = 6U;
[[nodiscard]] constexpr unsigned tensor_slices(unsigned outputs, unsigned inputs, unsigned compute_units) noexcept {
    const unsigned stages = inputs / kStageK, tiles = (outputs + kCtaColumns - 1U) / kCtaColumns;
    for (unsigned slices = kMaxSlices; slices > 1U; --slices)
        if (stages % slices == 0U && stages / slices >= kMinSliceStages &&
            std::size_t{tiles} * slices <= std::size_t{compute_units} * kCtasPerUnit)
            return slices;
    return 1U;
}
static_assert(tensor_slices(1024U, 2304U, 20U) == 6U && tensor_slices(3072U, 2304U, 20U) == 2U &&
              tensor_slices(2304U, 3072U, 20U) == 3U);

struct Sink {
    float* data;
    unsigned pitch, columns;
    TensorEpilogue epilogue;
    float softcap;

    __device__ __forceinline__ void store(unsigned row, unsigned column, float value) const {
        if (column >= columns) return;
        if (epilogue == TensorEpilogue::bf16_softcap) value = core::row_transforms::bf16_softcap(value, softcap);
        else if (epilogue == TensorEpilogue::bf16) value = core::round_stored<core::RoundStore::separate>(value);
        data[std::size_t{row} * pitch + column] = value;
    }
};

namespace kernel {

using Bf16x16 = short __attribute__((ext_vector_type(16)));
using F32x8 = float __attribute__((ext_vector_type(8)));

// One projection of a launch.
struct Job {
    const std::uint8_t* tiled;  // resident tiled Q6P32 image
    Sink sink;
    unsigned first_cta;         // first CTA of this job in the launch grid
    unsigned slices;            // logical K slices of this tensor (tensor_slices)
    float* partials;            // [slice][rows][64 x launch CTAs], split launches only
    // One per 64-column tile; zero between launches (the last arriver resets it). Launches of one image must be
    // stream-ordered (one resident stream per image, as every resident projection here): two launches of the same
    // image in flight on different streams would share these counters.
    unsigned* tickets;
};

inline constexpr unsigned kMaxJobs = 8U;

struct Batch {
    Job jobs[kMaxJobs];
    unsigned count;
};

// Exact BF16 of the 16 codes of one tiled K16 unit (code - 32 is an integer in [-32, 31]); the same values as
// q6p::tile_code. Element e sits in byte e % 4 of: low0 low nibbles (e < 4), low0 high nibbles (e < 8), low1 low
// (e < 12), low1 high; its two high bits in byte e % 4 of `high`, bit pair e / 4. Four whole codes per word, then one
// byte-to-float conversion per element.
__device__ __forceinline__ void unit_codes(std::uint32_t low0, std::uint32_t low1, std::uint32_t high,
                                           std::uint32_t (&out)[8]) {
    constexpr std::uint32_t kNibbles = 0x0f0f0f0fU, kPairs = 0x03030303U;
    const std::uint32_t words[4] = {
        (low0 & kNibbles) | ((high & kPairs) << 4U),
        ((low0 >> 4U) & kNibbles) | (((high >> 2U) & kPairs) << 4U),
        (low1 & kNibbles) | (((high >> 4U) & kPairs) << 4U),
        ((low1 >> 4U) & kNibbles) | (((high >> 6U) & kPairs) << 4U)};
#pragma unroll
    for (unsigned i = 0U; i < 8U; ++i) {
        const std::uint32_t word = words[i / 2U], shift = 16U * (i % 2U);
        const float a = static_cast<float>((word >> shift) & 0xffU) - 32.0F;
        const float b = static_cast<float>((word >> (shift + 8U)) & 0xffU) - 32.0F;
        out[i] = (__builtin_bit_cast(std::uint32_t, a) >> 16U) | (__builtin_bit_cast(std::uint32_t, b) & 0xffff0000U);
    }
}

// Word of the same column in the other lane half (lane xor 16): one v_permlanex16 (VALU, no LDS queue entry).
__device__ __forceinline__ std::uint32_t other_half(std::uint32_t word) {
    return STRIX_HIP_EXCHANGE16(word, word, false, false);
}

__device__ __forceinline__ Bf16x16 fragment(const std::uint32_t (&words)[8]) {
    Bf16x16 out;
    __builtin_memcpy(&out, words, sizeof(out));
    return out;
}

__device__ __forceinline__ Bf16x16 lds_fragment(const std::uint16_t* row) {
    Bf16x16 out;
    __builtin_memcpy(&out, row, sizeof(out));
    return out;
}

// Eight activations of one row, loaded raw (the load stays in flight) and packed as BF16 words when staged (FP32 rows
// are rounded as the BF16 row copy rounds them).
struct RawRow {
    uint4 lo, hi;
};
__device__ __forceinline__ RawRow load_row(const std::uint16_t* row) {
    return {*reinterpret_cast<const uint4*>(row), {}};
}
__device__ __forceinline__ RawRow load_row(const float* row) {
    return {*reinterpret_cast<const uint4*>(row), *reinterpret_cast<const uint4*>(row + 4)};
}
template <class Activation>
__device__ __forceinline__ uint4 stage_words(const RawRow& raw) {
    if constexpr (sizeof(Activation) == sizeof(std::uint16_t)) {
        return raw.lo;
    } else {
        const auto pack = [](std::uint32_t lo, std::uint32_t hi) {
            return std::uint32_t{attn::cache_rows::encode(__builtin_bit_cast(float, lo))} |
                   (std::uint32_t{attn::cache_rows::encode(__builtin_bit_cast(float, hi))} << 16U);
        };
        return make_uint4(pack(raw.lo.x, raw.lo.y), pack(raw.lo.z, raw.lo.w), pack(raw.hi.x, raw.hi.y),
                          pack(raw.hi.z, raw.hi.w));
    }
}

// All jobs read the same activation rows; grid x = concatenated 64-column CTAs of the jobs, z = physical slices.
template <class Activation, unsigned RowTile, bool Split>
__global__ __launch_bounds__(128, 6) void project(const Activation* __restrict__ x, Batch batch, unsigned rows,
                                                 unsigned inputs) {
    constexpr unsigned kFragments = RowTile / 16U, kPitch = kStageK + 8U;
    static_assert(!Split || RowTile == kSplitRows);
    __shared__ std::uint16_t xs[RowTile][kPitch];
    __shared__ unsigned last_arriver;
    unsigned index = 0U;
    while (index + 1U < batch.count && blockIdx.x >= batch.jobs[index + 1U].first_cta) ++index;
    const Job& job = batch.jobs[index];
    const unsigned tile = blockIdx.x - job.first_cta;
    const unsigned tid = threadIdx.x, wave = tid / 32U, lane = tid % 32U, c = lane % 16U, half = lane / 16U;
    const unsigned column = tile * kCtaColumns + 16U * wave + c;
    // Columns past the matrix read its last column (never stored); the tiled image covers whole 16-column panels.
    const unsigned source_column = column < job.sink.columns ? column : job.sink.columns - 1U;
    const unsigned row0 = blockIdx.y * RowTile;
    const unsigned stages = inputs / kStageK, per_logical = stages / job.slices;
    // Split: z = logical slice (jobs with fewer slices than the grid's z extent leave the extra CTAs at once).
    if (Split && blockIdx.z >= job.slices) return;
    const unsigned first = Split ? blockIdx.z * per_logical : 0U, last = Split ? first + per_logical : stages;
    const unsigned pitch = gridDim.x * kCtaColumns;  // partial row pitch (split launches)
    const unsigned slot = blockIdx.x * kCtaColumns + 16U * wave + c;

    // Lane half h reads K32 block 2 stage + h of its column.
    const auto fetch = [&](unsigned stage, uint4& q, uint2& h, std::uint16_t& d) {
        const auto at = lowprec::w6::tiled_block_offsets(inputs, source_column, 2U * stage + half);
        q = *reinterpret_cast<const uint4*>(job.tiled + at.qs);
        h = *reinterpret_cast<const uint2*>(job.tiled + at.qh);
        d = *reinterpret_cast<const std::uint16_t*>(job.tiled + at.d);
    };

    F32x8 acc[kFragments], total[kFragments];
#pragma unroll
    for (unsigned f = 0U; f < kFragments; ++f) acc[f] = total[f] = F32x8{};
    // Two stages of weight words in flight (stage + 1 and stage + 2).
    uint4 q_next, q_after{};
    uint2 h_next, h_after{};
    std::uint16_t d_next, d_after{};
    fetch(first, q_next, h_next, d_next);
    if (first + 1U < last) fetch(first + 1U, q_after, h_after, d_after);
    const unsigned stage_row = tid / 8U, stage_col = (tid % 8U) * 8U;
    // Activation words of the next stage are loaded one stage ahead (issued before the weight prefetch), so the stage
    // barrier waits only for the LDS store, not for a global load issued right before it.
    RawRow x_next[kFragments];
    const auto load_x = [&](unsigned stage) {
#pragma unroll
        for (unsigned f = 0U; f < kFragments; ++f) {
            const unsigned row = row0 + 16U * f + stage_row;
            x_next[f] = row < rows ? load_row(x + std::size_t{row} * inputs + stage * kStageK + stage_col) : RawRow{};
        }
    };
    load_x(first);

    // Outer loop: logical slices of this CTA's K range; inner loop: their K64 stages (no per-stage slice test).
    for (unsigned slice_end = first + per_logical; slice_end <= last; slice_end += per_logical) {
        for (unsigned stage = slice_end - per_logical; stage < slice_end; ++stage) {
#pragma unroll
            for (unsigned f = 0U; f < kFragments; ++f)
                *reinterpret_cast<uint4*>(&xs[16U * f + stage_row][stage_col]) = stage_words<Activation>(x_next[f]);
            __syncthreads();
            if (stage + 1U < last) load_x(stage + 1U);
            const uint4 q = q_next;
            const uint2 h = h_next;
            const std::uint32_t d_own = d_next;
            q_next = q_after;
            h_next = h_after;
            d_next = d_after;
            if (stage + 2U < last) fetch(stage + 2U, q_after, h_after, d_after);
            // This half decodes its block (units 0 and 1); the other half's block arrives by one lane-half exchange per
            // word (v_permlanex16: VALU, so the 34 ds_bpermute per stage no longer queue on LDS issue). Block b's
            // fragments: own words on half b, exchanged words on the other half (the same values as before).
            std::uint32_t own0[8], own1[8], other0[8], other1[8];
            unit_codes(q.x, q.y, h.x, own0);
            unit_codes(q.z, q.w, h.y, own1);
#pragma unroll
            for (unsigned i = 0U; i < 8U; ++i) {
                other0[i] = other_half(own0[i]);
                other1[i] = other_half(own1[i]);
            }
            const std::uint32_t d_other = other_half(d_own);
#pragma unroll
            for (unsigned block = 0U; block < 2U; ++block) {
                const bool mine = half == block;
                std::uint32_t words0[8], words1[8];
#pragma unroll
                for (unsigned i = 0U; i < 8U; ++i) {
                    words0[i] = mine ? own0[i] : other0[i];
                    words1[i] = mine ? own1[i] : other1[i];
                }
                const Bf16x16 w0 = fragment(words0), w1 = fragment(words1);
                const auto d = static_cast<float>(
                    __builtin_bit_cast(_Float16, static_cast<std::uint16_t>(mine ? d_own : d_other)));
#pragma unroll
                for (unsigned f = 0U; f < kFragments; ++f) {
                    const std::uint16_t* xr = &xs[16U * f + c][32U * block];
                    F32x8 sum{};
                    sum = STRIX_HIP_WMMA_BF16(lds_fragment(xr), w0, sum);
                    sum = STRIX_HIP_WMMA_BF16(lds_fragment(xr + 16U), w1, sum);
#pragma unroll
                    for (unsigned j = 0U; j < 8U; ++j) acc[f][j] = __builtin_fmaf(sum[j], d, acc[f][j]);
                }
            }
            __syncthreads();
        }
        // End of a logical slice inside this CTA: fold it in ascending slice order (the split path's order).
        if constexpr (!Split) {
            const bool lead = slice_end == per_logical;
#pragma unroll
            for (unsigned f = 0U; f < kFragments; ++f) {
#pragma unroll
                for (unsigned j = 0U; j < 8U; ++j) total[f][j] = lead ? acc[f][j] : total[f][j] + acc[f][j];
                acc[f] = F32x8{};
            }
        }
    }
    // acc[f][j] -> row row0 + 16 f + 2 j + half, this lane's column.
    if constexpr (!Split) {
#pragma unroll
        for (unsigned f = 0U; f < kFragments; ++f)
#pragma unroll
            for (unsigned j = 0U; j < 8U; ++j) {
                const unsigned row = row0 + 16U * f + 2U * j + half;
                if (row < rows) job.sink.store(row, column, total[f][j]);
            }
    } else {
        // Publish this slice; the last CTA of the tile to arrive sums the slices in ascending order and stores.
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) {
            const unsigned row = 2U * j + half;
            if (row < rows) job.partials[(std::size_t{blockIdx.z} * rows + row) * pitch + slot] = acc[0][j];
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (tid == 0U) {
            const unsigned seen = atomicAdd(&job.tickets[tile], 1U);
            last_arriver = seen == job.slices - 1U ? 1U : 0U;
            if (last_arriver != 0U) job.tickets[tile] = 0U;
        }
        __syncthreads();
        if (last_arriver == 0U) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#pragma unroll
        for (unsigned j = 0U; j < 8U; ++j) {
            const unsigned row = 2U * j + half;
            if (row >= rows) continue;
            const float* cell = job.partials + std::size_t{row} * pitch + slot;
            float sum = __builtin_nontemporal_load(cell);
            for (unsigned s = 1U; s < job.slices; ++s)
                sum += __builtin_nontemporal_load(cell + std::size_t{s} * rows * pitch);
            job.sink.store(row, column, sum);
        }
    }
}

}  // namespace kernel

// Per projection state of the lever: the tiled image it reads and its ticket counters (no weight copy).
class Binding {
public:
    [[nodiscard]] static std::unique_ptr<Binding> bind(const std::uint8_t* tiled, unsigned outputs, unsigned inputs,
                                                       gpu::Stream stream) {
        if (!tiled || outputs == 0U || inputs == 0U || inputs % kStageK != 0U) return {};
        const unsigned tiles = (outputs + kCtaColumns - 1U) / kCtaColumns;
        int device = 0, units = 0;
        if (hipGetDevice(&device) != hipSuccess ||
            hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess || units <= 0)
            return {};
        auto binding = std::unique_ptr<Binding>(new Binding(tiled, outputs, inputs, tiles,
            tensor_slices(outputs, inputs, static_cast<unsigned>(units))));
        const std::vector<unsigned> zero(tiles, 0U);
        gpu::copy(binding->tickets_.data(), zero.data(), zero.size() * sizeof(unsigned), gpu::host_to_device, stream);
        gpu::synchronize(stream);
        return binding;
    }

    [[nodiscard]] unsigned inputs() const noexcept { return inputs_; }
    [[nodiscard]] unsigned slices() const noexcept { return slices_; }

    // Grid z extent of a launch: the most slices of its tensors at split heights, 1 above them.
    [[nodiscard]] static unsigned launch_slices(std::span<const Binding* const> bindings, unsigned rows) noexcept {
        unsigned slices = 1U;
        if (rows <= kSplitRows)
            for (const auto* binding : bindings) slices = std::max(slices, binding->slices_);
        return slices;
    }

    // Split scratch of one launch over `bindings` at `rows` (pitch = all CTAs of the launch).
    [[nodiscard]] static std::size_t partial_floats(std::span<const Binding* const> bindings, unsigned rows) noexcept {
        const unsigned slices = launch_slices(bindings, rows);
        if (slices == 1U) return 0U;
        unsigned tiles = 0U;
        for (const auto* binding : bindings) tiles += binding->tiles_;
        return std::size_t{slices} * rows * tiles * kCtaColumns;
    }

    // Rows of the next launch: up to kMaxRows unsplit; a split height shrinks until its scratch fits. 0 = no fit.
    [[nodiscard]] static unsigned launch_rows(std::span<const Binding* const> bindings, unsigned rows,
                                              std::size_t partial_capacity) noexcept {
        if (rows > kSplitRows) return std::min(rows, kMaxRows);
        for (unsigned live = rows; live != 0U; --live)
            if (partial_floats(bindings, live) <= partial_capacity) return live;
        return 0U;
    }

    // One launch for all bindings (same inputs, <= kernel::kMaxJobs, rows from launch_rows). x: FP32 or BF16 rows of
    // pitch `inputs`; outputs[i] FP32 rows of pitch pitches[i]; partials >= partial_floats(bindings, rows).
    template <class Activation>
    [[nodiscard]] static hipError_t launch(std::span<const Binding* const> bindings, const Activation* x, unsigned rows,
        std::span<float* const> outputs, std::span<const unsigned> pitches, TensorEpilogue epilogue, float softcap,
        float* partials, gpu::Stream stream) {
        if (bindings.empty() || bindings.size() > kernel::kMaxJobs || rows == 0U || rows > kMaxRows ||
            outputs.size() != bindings.size() || pitches.size() != bindings.size())
            return hipErrorInvalidValue;
        const unsigned inputs = bindings.front()->inputs_;
        kernel::Batch batch{};
        unsigned ctas = 0U;
        for (std::size_t i = 0U; i < bindings.size(); ++i) {
            const auto& binding = *bindings[i];
            if (binding.inputs_ != inputs) return hipErrorInvalidValue;
            batch.jobs[i] = {binding.tiled_, {outputs[i], pitches[i], binding.outputs_, epilogue, softcap}, ctas,
                             binding.slices_, partials, binding.tickets_.data()};
            ctas += binding.tiles_;
        }
        batch.count = static_cast<unsigned>(bindings.size());
        const unsigned slices = launch_slices(bindings, rows);
        const auto run = [&]<unsigned RowTile, bool Split>() {
            const dim3 grid(ctas, (rows + RowTile - 1U) / RowTile, Split ? slices : 1U);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (kernel::project<Activation, RowTile, Split>), grid, dim3(128), 0, stream, x, batch,
                               rows, inputs);
            return hipGetLastError();
        };
        if (slices > 1U) return run.template operator()<kSplitRows, true>();
        if (rows <= 16U) return run.template operator()<16U, false>();
        // One row tile holds every row (rows <= kMaxRows = 64): each column tile's weights are read once per launch,
        // not once per 32-row tile. Same bits as the 32-row route: a row's WMMA output element depends only on its
        // own activation row and the column, and its K32 scale FMAs and in-CTA slice fold run in the same ascending
        // order whichever 16-row strip (f) or tile (blockIdx.y) holds it.
        static_assert(kMaxRows == 64U);
        if (rows <= 32U) return run.template operator()<32U, false>();
        if (rows <= 48U) return run.template operator()<48U, false>();
        return run.template operator()<64U, false>();
    }

private:
    Binding(const std::uint8_t* tiled, unsigned outputs, unsigned inputs, unsigned tiles, unsigned slices)
        : tiled_(tiled), outputs_(outputs), inputs_(inputs), tiles_(tiles), slices_(slices), tickets_(tiles) {}

    const std::uint8_t* tiled_;
    unsigned outputs_, inputs_, tiles_, slices_;
    gpu::Buffer<unsigned> tickets_;
};

}  // namespace strix::lowprec::hip_backend::w6_register_b
