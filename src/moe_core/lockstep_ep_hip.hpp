#pragma once
#include "moe_core/lockstep_partition_hip.hpp"
#include "moe_core/grouped_rows.hpp"
#include "strix/dist/lockstep_ep.hpp"

namespace strix::moe_core::lockstep_ep {
namespace ls = dist::lockstep;
namespace dg = device_grouped;
namespace scalar = weight::scalar_float;

// The scan and combine permutations are global. Only tile descriptors,
// gather rows and the projection storage are rebased onto the local half.
template<unsigned MaxRows, unsigned TopK, unsigned Experts>
__global__ __launch_bounds__(256) void partition_lockstep_experts_kernel(
    dg::Args a, const float* input, unsigned rank, unsigned balance_tiles,
    unsigned* slot_owner_map, unsigned* left_count) {
    static_assert(MaxRows <= 16 && TopK * MaxRows <= 256);
    constexpr unsigned waves = (Experts + 31U) / 32U;
    __shared__ unsigned masks[Experts], starts[Experts], totals[waves + 1U], invalid, boundary;
    const unsigned i = threadIdx.x, n = a.rows * TopK;
    if (!i) boundary = 0;
    const auto scan = scan_window<MaxRows, TopK, Experts>(a, masks, starts, totals, invalid);
    for (unsigned e = i; e < Experts; e += blockDim.x) {
        const auto count = static_cast<unsigned>(__popc(masks[e]));
        const auto sum = starts[e] + totals[e / 32U];
        starts[e] = sum;
        if (count) {
            const unsigned end = sum & 65535U;
            if (balance_tiles) {
                const auto offer = ls::TileCut::offer(end, sum >> 16U, n, scan >> 16U, ls::exact_slot_cap(a.rows, TopK));
                if (offer) atomicMax(&boundary, offer);
            } else if (ls::left_of_cut(end - count, count, n, 0U)) {
                atomicMax(&boundary, sum);
            }
        }
    }
    __syncthreads();
    const unsigned left = balance_tiles ? ls::TileCut::left(boundary) : boundary & 65535U;
    const unsigned cut = balance_tiles ? ls::TileCut::cut(boundary) : boundary >> 16U;
    if (!i) {
        *a.out.failure = invalid;
        *a.out.tile_count = invalid ? 0U : rank ? (scan >> 16U) - cut : cut;
        *left_count = left;
    }
    if (invalid) return;
    if (i < n) {
        const unsigned id = a.ids[i], row = i / TopK;
        const auto mask = masks[id];
        const unsigned sum = starts[id], tile = (sum >> 16U) - 1U;
        const unsigned base = (sum & 65535U) - static_cast<unsigned>(__popc(mask));
        const auto offset = static_cast<unsigned>(__popc(mask & ((1U << row) - 1U)));
        const auto at = base + offset;
        const unsigned code = ls::owner_slot(at, left);
        slot_owner_map[at] = code;
        dg::publish_assignment<TopK>(a, at, row, i % TopK, id);
        if ((code >> 16U) == rank) {
            const unsigned local = code & 65535U;
            a.csr.rows[local] = row;
            if (!offset) {
                const auto t = rank ? tile - cut : tile;
                a.csr.experts[t] = id;
                dg::write_tile(a, t, id, local, static_cast<unsigned>(__popc(mask)));
            }
        }
    }
    for (unsigned j = i; j < a.rows * a.workspace.hidden; j += blockDim.x)
        a.workspace.bf16[j] = scalar::bf16_encode(input[j]);
}

template<unsigned MaxRows, unsigned TopK, unsigned Experts>
__global__ __launch_bounds__(256) void partition_lockstep_rows_kernel(
    dg::Args a, const float* input, unsigned rank, unsigned* slot_owner_map) {
    static_assert(MaxRows <= 16 && TopK * MaxRows <= 256);
    __shared__ RowPartition<Experts> plan;
    const auto item = plan.build(a.rows, TopK, rank, [=](unsigned i) { return a.ids[i]; },
        [=](unsigned i) { return !a.route_status[i / TopK] && isfinite(a.weights[i]); });
    const unsigned i = threadIdx.x;
    if (!i) {
        *a.out.failure = plan.invalid;
        *a.out.tile_count = plan.invalid ? 0U : plan.touched();
    }
    if (plan.invalid) return;
    if (item.row < a.rows) {
        const auto code = plan.code(item, rank);
        slot_owner_map[i] = code;
        a.out.assignment_weights[i] = a.weights[i];
        a.out.combine_rows[item.row * TopK + item.position] = i;
        if (item.owner == rank) {
            const unsigned local = code & 65535U;
            a.csr.rows[local] = item.row;
            if (!plan.offset(item)) {
                const auto t = plan.tile(item.expert);
                a.csr.experts[t] = item.expert;
                dg::write_tile(a, t, item.expert, local, plan.count(item.expert));
            }
        }
    }
    for (unsigned j = i; j < a.rows * a.workspace.hidden; j += blockDim.x)
        a.workspace.bf16[j] = scalar::bf16_encode(input[j]);
}

[[maybe_unused]] static __global__ void pack_lockstep_slots_kernel(dg::Args a, unsigned rank, const unsigned* left,
                                                   unsigned* tx, unsigned words, bool rounded = false) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned count = rank ? a.rows * a.top_k - *left : *left;
    if (!i) tx[0] = *a.out.failure ? 0x80000000U : count;
    if (i + 1U >= words) return;
    if (rounded) {
        // Bf16Combine rounds every dot before multiplying by the weight.
        // Narrow exactly there. A non-finite result has no compact contract
        // (FP32 NaN payloads need not fit) and poisons the visit.
        const bool live = !*a.out.failure && i * 2U < count * a.workspace.hidden;
        const float even = live ? a.workspace.fp32[i * 2U] : 0.F;
        const float odd = live ? a.workspace.fp32[i * 2U + 1U] : 0.F;
        if (!isfinite(even) || !isfinite(odd)) atomicOr(a.out.failure, 1U);
        tx[i + 1U] = unsigned{scalar::bf16_encode(even)} | (unsigned{scalar::bf16_encode(odd)} << 16U);
    } else {
        tx[i + 1U] = !*a.out.failure && i < count * a.workspace.hidden ? scalar::f2u(a.workspace.fp32[i]) : 0U;
    }
}

struct LockstepSlotOperand {
    using Args = grouped_rows::CombineArgs;
    struct State {
        const unsigned *rank0, *rank1, *map;
        std::size_t hidden;
        bool rounded = false;
    };
    __device__ static float load(const Args&, State s, std::size_t at) {
        const unsigned code = s.map[at / s.hidden];
        const auto* src = code >> 16U ? s.rank1 : s.rank0;
        const auto i = (code & 65535U) * s.hidden + at % s.hidden;
        if (s.rounded) {
            const auto v = src[1U + i / 2U];
            return scalar::u2f(i & 1U ? v & 0xffff0000U : v << 16U);
        }
        return scalar::u2f(src[1U + i]);
    }
};

[[maybe_unused]] static __global__ void lockstep_combine_exact_kernel(grouped_rows::CombineArgs a, LockstepSlotOperand::State s,
                                                      const unsigned* left, unsigned* failure) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (s.rank0[0] != *left || s.rank1[0] != a.rows * a.top_k - *left) {
        if (!col && !blockIdx.y) *failure = 1U;
        return;
    }
    if (col < a.width && !*failure) {
        const auto value = grouped_rows::detail::combine_column<LockstepSlotOperand>(a, s, blockIdx.y, col);
        if (s.rounded && !isfinite(value)) atomicOr(failure, 1U);
    }
}

template<class WireScalar>
__global__ __launch_bounds__(256) void pack_lockstep_reduce_kernel(
    dg::Args a, const unsigned* map, unsigned rank, WireScalar* tx, unsigned elements) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, width = a.workspace.hidden;
    if (i >= elements) return;
    float sum = 0;
    if (*a.out.failure) sum = scalar::u2f(0x7fc00000U);
    else if (i < a.rows * width) {
        for (unsigned j = 0; j < a.top_k; ++j) {
            const auto at = a.out.combine_rows[i / width * a.top_k + j];
            const unsigned code = map[at];
            if (code >> 16U == rank)
                sum = __fadd_rn(sum, grouped_rows::detail::weighted_bf16<true>(
                    a.out.assignment_weights[at], a.workspace.fp32[(code & 65535U) * width + i % width]));
        }
    }
    if constexpr (sizeof(WireScalar) == 2) tx[i] = scalar::bf16_encode(sum);
    else tx[i] = sum;
}

template<class WireScalar, bool RoundBf16Out>
__global__ __launch_bounds__(256) void lockstep_combine_reduce_kernel(
    const WireScalar* part0, const WireScalar* part1, float* out, unsigned elements, unsigned* failure) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const auto widen = [](WireScalar x) {
        if constexpr (sizeof(WireScalar) == 2) return scalar::u2f(unsigned{x} << 16U);
        else return x;
    };
    const float sum = __fadd_rn(widen(part0[i]), widen(part1[i]));
    if (!isfinite(sum)) atomicOr(failure, 1U);
    out[i] = RoundBf16Out ? scalar::bf16_round(sum) : sum;
}
} // namespace strix::moe_core::lockstep_ep
