#pragma once

#include "moe_core/grouped_microscaled_rows.hpp"
#include "strix/env_flags.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

namespace strix::moe_core::device_grouped {

using grouped_microscaled::TileRows;
using weight::microscaled::PackedMatrix;

struct ExpertWeights { PackedMatrix gate_up, down; };

struct CsrTables {
    unsigned* offsets;  // [experts + 1]
    unsigned* touched;  // [experts]
    unsigned* experts;  // [tile_capacity]
    unsigned* begins;   // [tile_capacity + 1]
    unsigned* rows;     // [rows * top_k], also the gather permutation
    unsigned* slots;    // [rows * top_k], original token-major route slot
};

enum class Publication { separate, scatter };

inline Publication prefill_publication(bool prefill) {
    if (!prefill) return Publication::separate;
    static const bool enabled = envcfg::flag("STRIX_MOE_PREFILL_CSR_PUBLISH", false);
    return enabled ? Publication::scatter : Publication::separate;
}

struct Output {
    float* assignment_weights;  // [rows * top_k], expert-major
    unsigned* combine_rows;     // [rows * top_k], token-major in ascending expert order
    TileRows* gate_up;            // [tile_capacity]
    TileRows* down;               // [tile_capacity]
    unsigned* tile_count;
    unsigned* failure;
    unsigned tile_capacity;
    Publication publication = Publication::separate;
};

struct Workspace {
    std::uint16_t* bf16;  // [assignments * max(hidden, intermediate)]
    float* fp32;          // [assignments * max(hidden, 2 * intermediate)]
    unsigned hidden;
    unsigned intermediate;
};

struct Args {
    const unsigned* ids;      // [rows * top_k], token-major selection order
    const float* weights;      // same order as ids
    const unsigned* route_status;  // optional [rows], zero on success
    unsigned rows, top_k, experts, rows_per_tile;
    const ExpertWeights* matrices;  // [experts], validates before upload
    CsrTables csr;
    Output out;
    Workspace workspace;
    unsigned register_crossover{};
    unsigned* register_selected{};
    unsigned* sparse_arrivals{};
    unsigned sparse_panels{};
    const float* sparse_token_input{};  // Optional token image produced alongside the CSR.
    unsigned* sparse_nan_seen{};        // Clear in the planner before the compact down store.
};

inline constexpr unsigned kSparseAssignments = 64U;
constexpr bool fits_sparse_decode(const Args& a) {
    return a.rows != 0U && a.top_k != 0U && a.rows <= grouped_microscaled::kSparseDecodeRows &&
           a.rows <= a.rows_per_tile && std::uint64_t{a.rows} * a.top_k <= kSparseAssignments;
}

// Number of launch descriptors sufficient for any routing of the chunk.
constexpr unsigned tile_bound(unsigned rows, unsigned top_k, unsigned experts, unsigned rows_per_tile) {
    const auto assignments = std::uint64_t(rows) * top_k;
    if (assignments == 0U || assignments > std::numeric_limits<unsigned>::max() || rows_per_tile == 0U) return 0U;
    const auto bound = std::uint64_t(experts) + (assignments - 1U) / rows_per_tile;
    return static_cast<unsigned>(std::min(assignments, bound));
}

inline bool fits(const Args& a) {
    const auto tiles = tile_bound(a.rows, a.top_k, a.experts, a.rows_per_tile);
    constexpr auto max_fp32 = std::numeric_limits<std::size_t>::max() / sizeof(float);
    const auto& w = a.workspace;
    return a.rows != 0U && a.rows <= 65535U && a.top_k != 0U && a.top_k <= a.experts &&
           a.ids && a.weights && a.matrices && a.csr.offsets && a.csr.touched &&
           a.csr.experts && a.csr.begins && a.csr.rows && a.csr.slots &&
           a.out.assignment_weights && a.out.combine_rows && a.out.gate_up && a.out.down &&
           a.out.tile_count && a.out.failure && a.out.failure != a.out.tile_count &&
           tiles != 0U && a.out.tile_capacity >= tiles && a.out.tile_capacity <= grouped_microscaled::kMaxTiles &&
           w.bf16 && w.fp32 && w.hidden != 0U && w.intermediate != 0U &&
           w.intermediate <= std::numeric_limits<unsigned>::max() / 2U &&
           std::uint64_t(a.rows) * a.top_k <= max_fp32 / std::max(w.hidden, 2U * w.intermediate);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GROUPED_PLAN_HD __host__ __device__ __forceinline__
#else
#define STRIX_GROUPED_PLAN_HD inline
#endif

// Both publication paths write the same expert-major weight and token-major
// inverse permutation. The scatter already has the source and destination.
template<unsigned TopK>
STRIX_GROUPED_PLAN_HD void publish_assignment(const Args& a, unsigned assignment, unsigned row, unsigned slot,
                                              unsigned expert) {
    const auto at = std::size_t(row) * TopK;
    unsigned rank = 0U;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (unsigned i = 0; i < TopK; ++i) rank += a.ids[at + i] < expert ? 1U : 0U;
    a.out.assignment_weights[assignment] = a.weights[at + slot];
    a.out.combine_rows[at + rank] = assignment;
}

// Descriptors depend on the scan's expert counts, never on a scatter store.
STRIX_GROUPED_PLAN_HD void publish_tile(const Args& a, unsigned tile) {
    const unsigned expert = a.csr.experts[tile];
    const unsigned base = a.csr.begins[tile];
    const unsigned remaining = a.csr.offsets[expert + 1U] - base;
    const unsigned count = remaining < a.rows_per_tile ? remaining : a.rows_per_tile;
    const auto& weights = a.matrices[expert];
    const auto hidden = a.workspace.hidden;
    const auto intermediate = a.workspace.intermediate;
    const unsigned gate_width = 2U * intermediate;
    const auto input_offset = std::size_t(base) * hidden;
    const auto activation_offset = std::size_t(base) * intermediate;
    a.out.gate_up[tile] = {weights.gate_up, a.workspace.bf16 + input_offset,
        a.workspace.fp32 + std::size_t(base) * gate_width, hidden, gate_width, count};
    a.out.down[tile] = {weights.down, a.workspace.bf16 + activation_offset,
        a.workspace.fp32 + input_offset, intermediate, hidden, count};
}

#undef STRIX_GROUPED_PLAN_HD

}  // namespace strix::moe_core::device_grouped

#if defined(__HIPCC__) || defined(__CUDACC__)
#include "moe_core/device_plan.hpp"

namespace strix::moe_core::device_grouped {

// Bind the existing packed three-phase CSR planner. No new route counting,
// prefix scan or scatter is needed to build the grouped operand views.
template<unsigned Experts, unsigned TopK, bool SelectRegister = false>
struct CsrPolicy {
    static constexpr unsigned kExperts = Experts, kTopK = TopK;
    static constexpr unsigned kThreads = Experts < 256U ? 256U : Experts;
    static constexpr unsigned kAssignmentsPerWave = 128U, kCountLimit = 65535U;
    static constexpr unsigned kHistogramBins = SelectRegister ? 3U : 1U, kInvalid = 2U;
    static constexpr bool kCheckLaunch = true;
    static constexpr bool kSingleWriterScatter = true;
    using View = Args;

    __device__ static const CsrTables& tables(const View& v) { return v.csr; }
    __device__ static const unsigned* routes(const View& v, unsigned row) {
        return v.ids + std::size_t(row) * TopK;
    }
    __device__ static unsigned expert(const View& v, unsigned row, unsigned slot) { return routes(v, row)[slot]; }
    __device__ static unsigned status(const View& v, unsigned row) {
        return v.route_status ? v.route_status[row] : 0U;
    }
    template<bool Certificate>
    __device__ static bool invalid(const View& v, unsigned row, unsigned slot, unsigned id, unsigned experts, bool&) {
        return id >= experts || status(v, row) != 0U ||
               !isfinite(v.weights[std::size_t(row) * TopK + slot]);
    }
    __device__ static void certificate(const View&) {}
    __device__ static void failure(const View& v, unsigned tid, unsigned bits, unsigned, unsigned) {
        if (tid == 0U) {
            *v.out.failure = bits;
            *v.out.tile_count = 0U;
        }
    }
    __device__ static void summary(const View& v, unsigned tid, unsigned status_bits, unsigned active, unsigned tiles,
                                   unsigned assignments, unsigned duplicates, unsigned, unsigned, const unsigned* bins) {
        if (tid == 0U) {
            const unsigned bits = duplicates == 0U ? status_bits : status_bits | kInvalid;
            *v.out.failure = bits;
            *v.out.tile_count = bits == 0U ? tiles : 0U;
            if constexpr (SelectRegister) {
                const grouped_microscaled::DecodeHistogram histogram{assignments, active, bins[0], bins[1]};
                *v.register_selected = bits == 0U && histogram.use_register(v.register_crossover);
            }
        }
    }
};

template<unsigned Experts, unsigned TopK>
struct PublishingCsrPolicy : CsrPolicy<Experts, TopK> {
    __device__ static bool publish(const Args& a) { return *a.out.failure == 0U; }
    __device__ static void publish_assignment(const Args& a, unsigned destination, unsigned row, unsigned slot,
                                              unsigned expert) {
        device_grouped::publish_assignment<TopK>(a, destination, row, slot, expert);
    }
    __device__ static void publish_tiles(const Args& a) {
        const unsigned count = *a.out.tile_count;
        const unsigned stride = gridDim.x * blockDim.x;
        for (unsigned tile = blockIdx.x * blockDim.x + threadIdx.x; tile < count; tile += stride)
            publish_tile(a, tile);
    }
};

// One thread owns one assignment and, if present, one descriptor. The stream
// dependency on completed CSR scatter makes both device-resident permutations
// deterministic and avoids a host read of the number of live tiles.
template<unsigned TopK>
__device__ __forceinline__ void write_assignment(const Args& a, unsigned assignment,
                                                 unsigned row, unsigned slot, unsigned expert) {
    const auto at = std::size_t(row) * TopK;
    unsigned rank = 0U;
#pragma unroll
    for (unsigned i = 0; i < TopK; ++i) rank += a.ids[at + i] < expert ? 1U : 0U;
    a.out.assignment_weights[assignment] = a.weights[at + slot];
    a.out.combine_rows[at + rank] = assignment;
}

__device__ __forceinline__ void write_tile(const Args& a, unsigned assignment, unsigned expert_id,
                                          unsigned base, unsigned count) {
    const auto& weights = a.matrices[expert_id];
    const auto hidden = a.workspace.hidden;
    const auto intermediate = a.workspace.intermediate;
    const unsigned gate_width = 2U * intermediate;
    const auto input_offset = std::size_t(base) * hidden;
    const auto activation_offset = std::size_t(base) * intermediate;
    a.out.gate_up[assignment] = {weights.gate_up, a.workspace.bf16 + input_offset,
        a.workspace.fp32 + std::size_t(base) * gate_width, hidden, gate_width, count};
    a.out.down[assignment] = {weights.down, a.workspace.bf16 + activation_offset,
        a.workspace.fp32 + input_offset, intermediate, hidden, count};
}

// One thread owns one assignment and, if present, one descriptor. The stream
// dependency on completed CSR scatter makes both device-resident permutations
// deterministic and avoids a host read of the number of live tiles.
template<unsigned TopK>
__global__ void materialize(Args a) {
    if (*a.out.failure != 0U) return;
    const unsigned assignment = blockIdx.x * blockDim.x + threadIdx.x;
    if (assignment >= a.rows * TopK) return;
    const unsigned row = a.csr.rows[assignment];
    const unsigned slot = a.csr.slots[assignment];
    write_assignment<TopK>(a, assignment, row, slot, a.ids[std::size_t{row} * TopK + slot]);
    if (assignment >= *a.out.tile_count) return;
    const unsigned expert = a.csr.experts[assignment];
    const unsigned base = a.csr.begins[assignment];
    const unsigned remaining = a.csr.offsets[expert + 1U] - base;
    write_tile(a, assignment, expert, base, remaining < a.rows_per_tile ? remaining : a.rows_per_tile);
}

#if defined(__HIPCC__)
// At most 64 token-major assignments fit in two bit planes. An expert's
// popcount gives its CSR length, and the popcount below an assignment gives
// its source-order rank. The expert scan and descriptor writes need one CTA.
inline constexpr unsigned sparse_plan_threads(unsigned experts) {
    return experts < kSparseAssignments ? kSparseAssignments : experts;
}

// One chunk of the BF16 token image (blockDim.x elements): the extra CTAs of materialize_sparse<TokenImage>.
__device__ __forceinline__ void sparse_token_image_chunk(const Args& a, unsigned chunk) {
    const auto index = std::size_t{chunk} * blockDim.x + threadIdx.x;
    if (index < std::size_t{a.rows} * a.workspace.hidden)
        a.workspace.bf16[index] = weight::scalar_float::bf16_encode(a.sparse_token_input[index]);
}

// The planning CTA of materialize_sparse (blockDim.x == sparse_plan_threads(Experts)). Also bound as the last-arrival
// epilogue of the grouped router/top-k launch (SparsePlanAfterRoute below): same body, same stores.
template<unsigned Experts, unsigned TopK, bool ClearArrivals>
__device__ __forceinline__ void sparse_plan_block(const Args& a) {
    using Policy = CsrPolicy<Experts, TopK>;
    constexpr unsigned kWaves = Experts / 32U;
    __shared__ unsigned masks[2][Experts], starts[Experts], totals[2][kWaves], failure;
    const unsigned t = threadIdx.x;
    if constexpr (ClearArrivals)
        for (unsigned panel = t; panel < a.sparse_panels; panel += blockDim.x)
            a.sparse_arrivals[panel] = 0U;
    if (t < Experts) masks[0][t] = masks[1][t] = 0U;
    if (t == 0U) {
        failure = 0U;
        if (a.sparse_nan_seen) *a.sparse_nan_seen = 0U;
    }
    __syncthreads();

    const unsigned assignments = a.rows * TopK;
    const unsigned row = t / TopK, slot = t % TopK;
    const unsigned bit = 1U << (t & 31U);
    unsigned expert = 0U;
    if (t < assignments) {
        expert = Policy::expert(a, row, slot);
        bool unsafe = false;
        bool invalid = Policy::template invalid<false>(a, row, slot, expert, Experts, unsafe);
        const auto* ids = Policy::routes(a, row);
#pragma unroll
        for (unsigned i = 0; i < TopK; ++i) invalid |= i < slot && ids[i] == expert;
        if (invalid) atomicOr(&failure, Policy::kInvalid | Policy::status(a, row));
        else atomicOr(&masks[t / 32U][expert], bit);
    }
    __syncthreads();
    if (failure != 0U) {
        Policy::failure(a, t, failure, assignments, a.rows);
        return;
    }

    unsigned n = 0U, count = 0U, tiles = 0U;
    if (t < Experts) {
        const unsigned lane = t & 31U, wave = t / 32U;
        n = static_cast<unsigned>(__popc(masks[0][t]) + __popc(masks[1][t]));
        count = core::ordered_reduce::wave_inclusive_scan(n, lane);
        tiles = core::ordered_reduce::wave_inclusive_scan(static_cast<unsigned>(n != 0U), lane);
        if (lane == 31U) {
            totals[0][wave] = count;
            totals[1][wave] = tiles;
        }
    }
    __syncthreads();
    if (t < Experts) {
        for (unsigned w = 0; w < t / 32U; ++w) {
            count += totals[0][w];
            tiles += totals[1][w];
        }
        const unsigned start = count - n;
        starts[t] = a.csr.offsets[t] = start;
        if (n != 0U) {
            const unsigned tile = tiles - 1U;
            a.csr.touched[tile] = a.csr.experts[tile] = t;
            a.csr.begins[tile] = start;
            write_tile(a, tile, t, start, n);
        }
        if (t == Experts - 1U) {
            a.csr.offsets[Experts] = a.csr.begins[tiles] = assignments;
            *a.out.tile_count = tiles;
            *a.out.failure = 0U;
        }
    }
    __syncthreads();
    if (t < assignments) {
        const unsigned earlier = masks[t / 32U][expert] & (bit - 1U);
        const unsigned lower_wave = t >= 32U ? masks[0][expert] : 0U;
        const unsigned position = starts[expert] + static_cast<unsigned>(__popc(lower_wave) + __popc(earlier));
        a.csr.rows[position] = row;
        a.csr.slots[position] = slot;
        write_assignment<TopK>(a, position, row, slot, expert);
    }
}

template<unsigned Experts, unsigned TopK, bool TokenImage, bool ClearArrivals>
__global__ __launch_bounds__(sparse_plan_threads(Experts))
void materialize_sparse(Args a) {
    if constexpr (TokenImage) {
        if (blockIdx.x != 0U) {
            sparse_token_image_chunk(a, blockIdx.x - 1U);
            return;
        }
    }
    sparse_plan_block<Experts, TopK, ClearArrivals>(a);
}

// materialize_sparse as the epilogue of the grouped BF16 router/top-k launch (route_wave_kernel.hpp
// bf16_route_topk_hip, After hook): CTA b < image_chunks writes token-image chunk b before its projection; the
// last-arrival CTA runs sparse_plan_block after the selection. Same expressions and stores as the separate launch.
// Admission (host): enqueue_sparse's checks (down panel arrivals cleared by the same block), the planner's failure word is the router's
// arrival ticket (the plan then writes its verdict there, as the separate launch did), and the CTA shape matches.
template<unsigned Experts, unsigned TopK>
struct SparsePlanAfterRoute {
    Args args;
    unsigned image_chunks;  // 0 without a token image
    static constexpr unsigned kThreads = sparse_plan_threads(Experts);
    __device__ void before() const {
        if (blockIdx.x < image_chunks) sparse_token_image_chunk(args, blockIdx.x);
    }
    // The plan's one read that is not this launch's own output is the expert table (cold in decode: GBs of expert
    // weights stream between two visits). Thread t < Experts reads the first and last dword of matrices[t] before
    // the selection and consumes them after it, so the table lines arrive while the selection runs and the plan's own
    // loads hit. Same plan body, same stores.
    template <class Select>
    __device__ void after(const Select& select) const {
        std::uint32_t warm = 0U;
        if (threadIdx.x < Experts) {
            const auto* words = reinterpret_cast<const std::uint32_t*>(args.matrices + threadIdx.x);
            warm = words[0] ^ words[sizeof(ExpertWeights) / sizeof(std::uint32_t) - 1U];
        }
        select();
        __syncthreads();  // the selection's ids / weights / status stores, block scope
        asm volatile("" ::"v"(warm));
        sparse_plan_block<Experts, TopK, true>(args);  // clears sparse_panels words (none when 0)
    }
    static std::optional<SparsePlanAfterRoute> bind(const Args& a, const unsigned* arrivals, unsigned blocks,
                                                    unsigned threads) {
        if (!fits(a) || a.experts != Experts || a.top_k != TopK || a.register_selected || !fits_sparse_decode(a) ||
            (a.sparse_panels != 0U && !a.sparse_arrivals) || a.out.failure != arrivals || threads != kThreads)
            return std::nullopt;
        unsigned chunks = 0U;
        if (a.sparse_token_input) {
            const auto need = (std::uint64_t{a.rows} * a.workspace.hidden - 1U) / kThreads + 1U;
            if (need > blocks) return std::nullopt;
            chunks = static_cast<unsigned>(need);
        }
        return SparsePlanAfterRoute{a, chunks};
    }
};

template<unsigned Experts, unsigned TopK>
inline hipError_t enqueue_sparse(const Args& a, hipStream_t stream) {
    if (!fits(a) || a.experts != Experts || a.top_k != TopK || a.register_selected || !fits_sparse_decode(a))
        return hipErrorInvalidValue;
    constexpr unsigned threads = sparse_plan_threads(Experts);
    if (a.sparse_panels != 0U && !a.sparse_arrivals) return hipErrorInvalidValue;
    const auto blocks = a.sparse_token_input
        ? (std::uint64_t{a.rows} * a.workspace.hidden - 1U) / threads + 2U : 1U;
    if (blocks > std::numeric_limits<unsigned>::max()) return hipErrorInvalidValue;
    const auto launch = [&]<bool TokenImage, bool ClearArrivals>() {
        hipLaunchKernelGGL((materialize_sparse<Experts, TopK, TokenImage, ClearArrivals>),
                           dim3(static_cast<unsigned>(blocks)), dim3(threads), 0, stream, a);
        return hipGetLastError();
    };
    if (a.sparse_token_input) {
        if (a.sparse_panels != 0U) return launch.template operator()<true, true>();
        return launch.template operator()<true, false>();
    }
    if (a.sparse_panels != 0U) return launch.template operator()<false, true>();
    return launch.template operator()<false, false>();
}
#endif

template<unsigned Experts, unsigned TopK>
using Planner = device_plan::PackedPlan<CsrPolicy<Experts, TopK>>;

// PackedPlan uses word 1 for count status through scan. After the summary,
// scatter and materialization only read failure, offsets and block prefixes.
// The two projections can read the verdict until the next reuse of this arena.
inline constexpr unsigned kRegisterVerdictWord = 1U;

template<unsigned Experts, unsigned TopK>
#if defined(__HIPCC__)
hipError_t enqueue(const Args& a, std::span<unsigned> scratch, hipStream_t stream) {
    constexpr auto invalid_value = hipErrorInvalidValue;
    constexpr auto success = hipSuccess;
#else
cudaError_t enqueue(const Args& a, std::span<unsigned> scratch, cudaStream_t stream) {
    constexpr auto invalid_value = cudaErrorInvalidValue;
    constexpr auto success = cudaSuccess;
#endif
    using Plan = Planner<Experts, TopK>;
    if (!fits(a) || a.experts != Experts || a.top_k != TopK ||
        scratch.size() < Plan::scratch_bytes(a.rows) / sizeof(unsigned)) return invalid_value;
    if (a.out.publication == Publication::scatter)
        return Plan::template enqueue<PublishingCsrPolicy<Experts, TopK>>(
            a, a.rows, Experts, TopK, a.rows_per_tile, scratch.data(), stream);
#if defined(__HIPCC__)
    using HistogramPlan = device_plan::PackedPlan<CsrPolicy<Experts, TopK, true>>;
    static_assert(Plan::kHead == HistogramPlan::kHead && Plan::kSpan == HistogramPlan::kSpan);
    const auto status = a.register_selected
        ? HistogramPlan::enqueue(a, a.rows, Experts, TopK, a.rows_per_tile, scratch.data(), stream)
        : Plan::enqueue(a, a.rows, Experts, TopK, a.rows_per_tile, scratch.data(), stream);
#else
    const auto status = Plan::enqueue(a, a.rows, Experts, TopK, a.rows_per_tile, scratch.data(), stream);
#endif
    if (status != success) return status;
    constexpr unsigned threads = 256U;
    const auto blocks = (a.rows * TopK - 1U) / threads + 1U;
#if defined(__HIPCC__)
    hipLaunchKernelGGL(materialize<TopK>, dim3(blocks), dim3(threads), 0, stream, a);
    return hipGetLastError();
#else
    materialize<TopK><<<blocks, threads, 0, stream>>>(a);
    return cudaGetLastError();
#endif
}

}  // namespace strix::moe_core::device_grouped
#endif
