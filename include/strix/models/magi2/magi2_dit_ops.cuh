#pragma once
#include "magi2_cuda_block.cuh"
#include "magi2_dit_ops.hpp"
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

namespace strix::magi2::dit_ops {
// Adapter for DeviceState::Binding::enqueue. Borrow all buffers through
// stream completion. One state contains one unpadded sequence.
struct Device {
    cuda_block::DeviceState &state;
    cudaStream_t stream;
    size_t rows() const {
        if (!state.hidden || !state.elements || state.elements % wide)
            throw std::invalid_argument("invalid MAGI-2 stream extent");
        return state.elements / wide;
    }
    template <class Op> void apply(size_t n, Op op) const {
        thrust::for_each_n(thrust::cuda::par_nosync.on(stream), thrust::counting_iterator<size_t>(0), n, op);
    }
    void project(Project p) const { apply(rows() * p.out, p); }
    void norm(Norm p) const { apply(rows(), p); }
    // Scratch [T,24576], [T,24], [T] and branch [T,6144].
    void pre(Bank proj, const float *bias, float *normalized, float *logits, Mix *mixes,
             float *branch) const {
        norm({{}, state.hidden, normalized, wide});
        project({proj, normalized, logits, wide, 24, false});
        apply(rows(), Prepare{logits, bias, mixes});
        apply(rows() * width, Streams{state.hidden, branch, mixes, false});
    }
    void post(const Mix *mixes, float *branch) const {
        apply(rows() * width, Streams{state.hidden, branch, mixes, true});
    }
    struct Attention {
        Bank qkv, gate, q_norm, k_norm, out;
        const float *rope, *sinks;
        float *packed_rows, *gate_logits, *context;
    };
    void attention(const Attention &a, const float *normalized, float *branch) const {
        project({a.qkv, normalized, a.packed_rows, width, packed});
        project({a.gate, normalized, a.gate_logits, width, queries, false});
        apply(rows() * (queries + groups), Rotate{a.packed_rows, a.q_norm, a.k_norm, a.rope});
        apply(rows() * queries * 4, Attend{a.packed_rows, a.sinks, a.gate_logits, a.context, rows()});
        project({a.out, a.context, branch, q_width, width});
    }
    void final_projection(Final f, float *scratch) const {
        norm({{}, state.hidden, scratch, wide});
        f.normalized = scratch;
        apply(rows() * 64, f);
    }
    void router(const float *split, const float *weights, const float *bias, unsigned *ids,
                float *probs) const {
        apply(rows() * router_heads, Route{split, weights, bias, ids, probs, rows()});
    }
};
} // namespace strix::magi2::dit_ops
