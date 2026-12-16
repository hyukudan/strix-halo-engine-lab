// Shared device kernels for expert-parallel MoE route construction, local reduction, and canonical combine
// (included in the caller's anonymous namespace alongside moe_core/lane_routes_kernel.inc).
__global__ void build_ep_routes_kernel(const std::uint32_t* ids, unsigned rows, unsigned k_top, unsigned expert_first,
                                       unsigned expert_count, unsigned slot_rows, unsigned max_slots,
                                       std::uint32_t* experts_out, std::uint32_t* begins, std::uint32_t* rows_out,
                                       std::uint32_t* slots, std::uint32_t* order, std::uint32_t* local_counts) {
    if (threadIdx.x != 0U || k_top > top_k || expert_count > max_experts) return;
    batch::build_ep_lane_routes(ids, 0U, rows, k_top, expert_first, expert_count, slot_rows, 0U, max_slots,
                                experts_out, begins, rows_out, slots, order, local_counts);
}

// Weighted sum of this rank's local routed expert outputs into ep_local [rows][hidden], preserving ascending expert order.
__global__ __launch_bounds__(256) void ep_reduce_local_kernel(const float* __restrict__ raw,
                                                              const float* __restrict__ weights,
                                                              const std::uint32_t* __restrict__ order,
                                                              const std::uint32_t* __restrict__ local_counts,
                                                              unsigned k_top, unsigned hidden_dim,
                                                              float* __restrict__ out) {
    const unsigned o = blockIdx.x * 256U + threadIdx.x, r = blockIdx.y;
    if (o >= hidden_dim) return;
    float sum = 0.0F;
    const unsigned cnt = local_counts[r];
    for (unsigned k = 0; k < cnt; ++k) {
        const unsigned long long slot = order[r * k_top + k];
        const float term = weights[slot] * raw[slot * hidden_dim + o];
        sum = sum + term;
    }
    out[static_cast<unsigned long long>(r) * hidden_dim + o] = sum;
}

// Combines shared + low + high in the exact FP32 order of combine_body ((shared + low) + high).
__global__ __launch_bounds__(256) void ep_combine_kernel(const float* __restrict__ shared,
                                                         const float* __restrict__ local_half,
                                                         const float* __restrict__ remote_half,
                                                         bool local_is_low, unsigned hidden_dim,
                                                         float* __restrict__ out) {
    const unsigned o = blockIdx.x * 256U + threadIdx.x, r = blockIdx.y;
    if (o >= hidden_dim) return;
    const unsigned long long at = static_cast<unsigned long long>(r) * hidden_dim + o;
    const float lo = local_is_low ? local_half[at] : remote_half[at];
    const float hi = local_is_low ? remote_half[at] : local_half[at];
    out[at] = (shared[at] + lo) + hi;
}
