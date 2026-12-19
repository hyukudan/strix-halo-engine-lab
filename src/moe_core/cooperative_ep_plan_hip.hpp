#pragma once

#include <hip/hip_runtime.h>
#include "moe_core/expert_window_scan_hip.hpp"
#include "moe_core/grouped_rows.hpp"
#include "strix/dist/cooperative_channel_hip.hpp"
#include "strix/dist/cooperative_slots.hpp"
#include "xport/int8_g256_wire_hip.hpp"

namespace strix::moe_core::cooperative_ep {
namespace coop = dist::coop;
namespace dg = device_grouped;
namespace scalar = weight::scalar_float;

struct Assignment {
    unsigned expert, row;
    float scale;
};

// One bit per token in each expert's mask. The popcount below a token is
// its stable position in the expert tile. Both ranks keep dense prefixes
// of their own tiles, with the helper's slots last in the global order.
template<unsigned MaxRows, unsigned TopK, unsigned Experts>
__global__ __launch_bounds__(256) void partition_window_experts_kernel(
    dg::Args a, const float* input, unsigned layer, unsigned extra, coop::WireMode mode,
    unsigned* local_count, coop::Transaction job) {
    static_assert(MaxRows <= 16 && TopK * MaxRows <= 256);
    constexpr unsigned waves = (Experts + 31U) / 32U;
    __shared__ unsigned masks[Experts], starts[Experts], totals[waves + 1U];
    __shared__ unsigned invalid, cut, local;
    const unsigned i = threadIdx.x, n = a.rows * TopK;
    const auto scan = scan_window<MaxRows, TopK, Experts>(a, masks, starts, totals, invalid);
    const unsigned id = i < n ? a.ids[i] : 0U;
    const unsigned row = i / TopK, bit = 1U << (row % MaxRows);
    if (!i) {
        cut = invalid ? 0U : coop::local_experts(scan >> 16U, extra);
        local = 0;
    }
    __syncthreads();
    for (unsigned e = i; e < Experts; e += blockDim.x) {
        const auto sum = starts[e] + totals[e / 32U];
        const unsigned count = static_cast<unsigned>(__popc(masks[e]));
        const unsigned base = (sum & 65535U) - count;
        starts[e] = base;
        if (count && !invalid) {
            const unsigned tile = (sum >> 16U) - 1U;
            if (tile == cut) local = base;
            if (tile < cut) {
                a.csr.experts[tile] = e;
                dg::write_tile(a, tile, e, base, count);
            }
        }
    }
    __syncthreads();
    if (!i) {
        *a.out.failure = invalid;
        *a.out.tile_count = cut;
        *local_count = local;
        const unsigned peer = invalid ? 0U : n - local;
        const unsigned bytes = a.rows * a.workspace.hidden * 2U + peer * static_cast<unsigned>(sizeof(Assignment));
        const unsigned reply = invalid ? 4U : coop::reply_bytes_for(mode, a.rows, peer, a.workspace.hidden);
        *job.header = {job.tx.token, layer, a.rows, bytes, reply, peer, static_cast<unsigned>(mode)};
    }
    __syncthreads();
    auto* hidden = static_cast<std::uint16_t*>(job.tx.data);
    const unsigned elements = a.rows * a.workspace.hidden;
    if (i < n && !invalid) {
        const unsigned at = starts[id] + static_cast<unsigned>(__popc(masks[id] & (bit - 1U)));
        dg::publish_assignment<TopK>(a, at, row, i % TopK, id);
        if (at < local) a.csr.rows[at] = row;
        else reinterpret_cast<Assignment*>(hidden + elements)[at - local] = {id, row, a.weights[i]};
    }
    for (unsigned j = i; j < elements; j += blockDim.x) {
        const auto value = scalar::bf16_encode(input[j]);
        hidden[j] = value;
        a.workspace.bf16[j] = value;
    }
    coop::publish_frame(job.tx);
}

// The sender already sorted and deduplicated the work. Rebase descriptors
// against the helper's own resident bank, never a pointer from the wire.
static __global__ void install_window(dg::Args a, const std::uint16_t* hidden, unsigned slots,
                                      dist::ProducerStage tx) {
    __shared__ Assignment records[256];
    __shared__ unsigned totals[8], invalid;
    const unsigned i = threadIdx.x, elements = a.rows * a.workspace.hidden;
    if (!i) {
        invalid = 0;
        __hip_atomic_store(&tx.flag->ready, tx.token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (i < slots) records[i] = reinterpret_cast<const Assignment*>(hidden + elements)[i];
    for (unsigned j = i; j < elements; j += blockDim.x) a.workspace.bf16[j] = hidden[j];
    __syncthreads();
    const bool first = i < slots && (!i || records[i].expert != records[i - 1U].expert);
    unsigned prefix = core::ordered_reduce::wave_inclusive_scan(first ? 1U : 0U, i % 32U);
    if (i % 32U == 31U) totals[i / 32U] = prefix;
    if (i < slots) {
        const auto v = records[i];
        if (v.expert >= a.experts || v.row >= a.rows || !isfinite(v.scale) ||
            (i && (v.expert < records[i - 1U].expert || (!first && v.row <= records[i - 1U].row))))
            atomicOr(&invalid, 1U);
        a.csr.rows[i] = v.row;
        a.out.assignment_weights[i] = v.scale;
    }
    __syncthreads();
    for (unsigned w = 0; w < i / 32U; ++w) prefix += totals[w];
    if (first && !invalid) {
        const unsigned e = records[i].expert;
        unsigned end = i + 1U;
        while (end < slots && records[end].expert == e) ++end;
        a.csr.experts[prefix - 1U] = e;
        dg::write_tile(a, prefix - 1U, e, i, end - i);
    }
    if (i == 255U) {
        *a.out.failure = invalid;
        *a.out.tile_count = invalid ? 0U : prefix;
    }
    // A compact ordered list for the explicit partial-row reduction.
    if (i < a.rows) {
        unsigned count = 0;
        for (unsigned j = 0; j < slots; ++j)
            if (records[j].row == i && count < a.top_k) a.out.combine_rows[i * a.top_k + count++] = j;
        a.csr.begins[i] = count;
    }
}

static __global__ void return_window(dg::Args a, unsigned slots, coop::WireMode mode, dist::ProducerStage tx) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, width = a.workspace.hidden;
    // A malformed frame must not turn stale workspace contents into a valid reply.
    if (*a.out.failure) __builtin_trap();
    if (!slots) {
        if (!i) *static_cast<unsigned*>(tx.data) = 0;
    } else if (mode == coop::WireMode::exact_slots) {
        if (i < slots * width) static_cast<unsigned*>(tx.data)[i] = scalar::f2u(a.workspace.fp32[i]);
    } else if (i < a.rows * width) {
        const unsigned row = i / width;
        float sum = 0;
        for (unsigned j = 0; j < a.csr.begins[row]; ++j) {
            const unsigned at = a.out.combine_rows[row * a.top_k + j];
            sum = __fadd_rn(sum, grouped_rows::detail::weighted_bf16<true>(
                a.out.assignment_weights[at], a.workspace.fp32[at * width + i % width]));
        }
        static_cast<std::uint16_t*>(tx.data)[i] = scalar::bf16_encode(sum);
    }
    dist::publish_staged_block_lean(tx.flag, tx.counter, tx.token, gridDim.x);
}

static __global__ void reduce_partial_fp32_window(dg::Args a, unsigned slots, float* partial) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, width = a.workspace.hidden;
    // A malformed frame must not turn stale workspace contents into a valid reply.
    if (*a.out.failure) __builtin_trap();
    if (!slots || i >= a.rows * width) return;
    const unsigned row = i / width;
    float sum = 0.0F;
    for (unsigned j = 0; j < a.csr.begins[row]; ++j) {
        const unsigned at = a.out.combine_rows[row * a.top_k + j];
        sum = __fadd_rn(sum, grouped_rows::detail::weighted_bf16<true>(
            a.out.assignment_weights[at], a.workspace.fp32[at * width + i % width]));
    }
    partial[i] = sum;
}

static __global__ void publish_stage_window(dist::ProducerStage tx) {
    dist::publish_staged_block_lean(tx.flag, tx.counter, tx.token, 1U);
}

// The native combine still owns the ordered FP32 arithmetic. Only the
// source of a down element changes, including the original NaN bits.
struct SplitOperand {
    using Args = grouped_rows::CombineArgs;
    struct State { const float* peer; std::size_t first; };
    __device__ static float load(const Args& a, State state, std::size_t at) {
        return at < state.first ? a.grouped[at] : state.peer[at - state.first];
    }
};

static __global__ void join_window(grouped_rows::CombineArgs a, const unsigned* local_count,
                                   unsigned* failure, dist::ConsumerStage rx, coop::WireMode mode) {
    __shared__ std::uint64_t observed;
    if (!threadIdx.x)
        observed = __hip_atomic_load(&rx.flag->ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (observed != rx.token) {
        if (!threadIdx.x && !blockIdx.x && !blockIdx.y) *failure = 1;
        return;
    }
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= a.width || *failure) return;
    const unsigned local = *local_count;
    if (mode == coop::WireMode::exact_slots) {
        grouped_rows::detail::combine_column<SplitOperand>(a, {static_cast<const float*>(rx.data),
            local * a.grouped_stride}, row, col);
    } else {
        float sum = 0.0F;
        for (unsigned j = 0; j < a.top_k; ++j) {
            const auto slot = a.combine_rows[row * a.top_k + j];
            if (slot >= local) break;
            sum = __fadd_rn(sum, grouped_rows::detail::weighted_bf16<true>(
                a.assignment_weights[slot], a.grouped[slot * a.grouped_stride + col]));
        }
        const unsigned at = row * a.width + col;
        if (mode == coop::WireMode::fast_int8_g256_reduce) {
            float peer = 0.0F;
            if (local < a.rows * a.top_k) {
                const std::size_t g_count = coop::int8_g256_groups(std::size_t{a.rows} * a.width);
                peer = xport::int8_g256_wire::decode_at(static_cast<const std::uint32_t*>(rx.data), g_count, at);
            }
            a.output[at] = scalar::bf16_round(__fadd_rn(sum, peer));
        } else {
            const auto peer = static_cast<const std::uint16_t*>(rx.data)[at];
            a.output[at] = scalar::bf16_round(__fadd_rn(sum, scalar::u2f(unsigned{peer} << 16U)));
        }
    }
}
} // namespace strix::moe_core::cooperative_ep
