#pragma once
#include "moe_core/expert_window_scan_hip.hpp"

namespace strix::moe_core::lockstep_ep {

// Reassociating a row's weighted sum makes ownership numerical. Its cut
// must depend on that row alone, including during partial acceptance.
// Split at the median expert id within each row, then coalesce all local
// assignments of a given expert. The high mask validates *both* owners.
template<unsigned Experts>
struct RowPartition {
    static constexpr unsigned waves = (Experts + 31U) / 32U;
    unsigned masks[Experts], starts[Experts], totals[waves + 1U], invalid;

    struct Assignment {
        unsigned expert, position, owner, row;
    };

    // One 256-thread block. rows <= 16 and rows * top_k <= 256.
    template<class Id, class Valid>
    __device__ Assignment build(unsigned rows, unsigned top_k, unsigned rank, Id id, Valid valid) {
        const unsigned i = threadIdx.x, row = i / top_k;
        for (unsigned e = i; e < Experts; e += blockDim.x) masks[e] = 0;
        if (!i) invalid = 0;
        __syncthreads();
        Assignment a{0, 0, 0, row};
        if (row < rows) {
            a.expert = id(i);
            for (unsigned s = 0; s < top_k; ++s) a.position += id(row * top_k + s) < a.expert;
            a.owner = static_cast<unsigned>(a.position >= top_k / 2U);
            const unsigned bit = 1U << row, all = bit << 16U;
            if (a.expert >= Experts || !valid(i) ||
                (atomicOr(&masks[a.expert], all | (a.owner == rank ? bit : 0U)) & all))
                atomicOr(&invalid, 1U);
        }
        __syncthreads();
        scan_expert_masks<Experts, 65535U>(masks, starts, totals);
        return a;
    }

    __device__ unsigned touched() const { return totals[waves] >> 16U; }
    __device__ unsigned size() const { return totals[waves] & 65535U; }
    __device__ unsigned sum(unsigned e) const { return starts[e] + totals[e / 32U]; }
    __device__ unsigned count(unsigned e) const { return static_cast<unsigned>(__popc(masks[e] & 65535U)); }
    __device__ unsigned base(unsigned e) const { return (sum(e) & 65535U) - count(e); }
    __device__ unsigned offset(Assignment a) const {
        return static_cast<unsigned>(__popc(masks[a.expert] & ((1U << a.row) - 1U)));
    }
    __device__ unsigned tile(unsigned e) const { return (sum(e) >> 16U) - 1U; }
    // Reduced wires never load individual peer slots.
    __device__ unsigned code(Assignment a, unsigned rank) const {
        return (a.owner << 16U) | (a.owner == rank ? base(a.expert) + offset(a) : 0U);
    }
};
} // namespace strix::moe_core::lockstep_ep
