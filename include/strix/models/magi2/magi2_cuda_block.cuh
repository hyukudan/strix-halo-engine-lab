#pragma once
#include "magi2_dit_step.hpp"
#include "magi2_nvfp4_cuda.cuh"
#include "moe_high_even_grouped.cuh"

namespace strix::magi2::cuda_block {
namespace core = cuda_core::high_even;

// File planes need not be adjacent or aligned. Each output slot is
// contiguous because every plane length is already a multiple of 16.
inline const unsigned char *stage_slot(core::Arena &arena, const std::array<const void *, 4> &planes,
                                       cudaStream_t stream) {
    static_assert([] {
        for (auto bytes : span_bytes)
            if (bytes % 16) return false;
        return true;
    }());
    auto *base = arena.stage(planes[0], span_bytes[0], stream);
    for (size_t i = 1; i < planes.size(); ++i)
        arena.stage(planes[i], span_bytes[i], stream);
    return base;
}

struct Activation {
    __device__ static float apply(float gate, float up) {
        auto c = moe::swiglu_clamp(gate, up, 7.f);
        return c.gate * (1.f / (1.f + expf(-1.702f * c.gate))) * (c.up + 1.f);
    }
};

// All pointers borrow device storage through stream completion. IDs index
// landed slots, not file ordinals. A head may reuse the previous head's arena.
struct Head {
    Nvfp4Slot bank;
    core::Groups groups;
    core::Scratch scratch;
    const float *split;
    float *merged_input;
};

struct DeviceState {
    float *hidden;
    size_t elements;
    unsigned *error;
    // Family binding enqueues mHC, norms, attention, dense branches and
    // router on the supplied stream. bind_head stages the selected bank.
    struct Binding {
        virtual void enqueue(Bytes, dit::Op, DeviceState &, cudaStream_t) = 0;
        virtual Head bind_head(Bytes block, Bytes head, DeviceState &, cudaStream_t) = 0;
        virtual ~Binding() = default;
    };
    Binding &binding;
};

inline void run_block(Bytes block, DeviceState &d, cudaStream_t s) {
    if (block >= dit::layers || !d.hidden || !d.elements || !d.error)
        throw std::invalid_argument("invalid MAGI-2 device block");
    using enum dit::Op;
    auto run = [&](dit::Op op) { d.binding.enqueue(block, op, d, s); };
    run(mhc_attn_pre);
    run(attention_norm);
    run(attention);
    run(mhc_attn_post);
    run(mhc_mlp_pre);
    run(mlp_norm);
    if (block < dit::first_moe || block >= dit::first_moe + moe_layers) {
        run(dense);
    } else {
        run(split);
        run(router);
        for (Bytes i = 0; i < uma::heads; ++i) {
            auto h = d.binding.bind_head(block, i, d, s);
            if (!h.bank.slots || !h.bank.secondary || uintptr_t(h.bank.slots) % 16 ||
                uintptr_t(h.bank.secondary) % alignof(float2) ||
                (h.bank.slot_map && uintptr_t(h.bank.slot_map) % alignof(std::int32_t)) ||
                h.groups.experts > uma::width)
                throw std::invalid_argument("invalid MAGI-2 expert bank");
            core::grouped<Activation>(h.bank, h.groups, h.scratch, h.split, h.merged_input, d.error, s);
        }
        run(merge);
        run(shared);
        run(modality);
    }
    run(mhc_mlp_post);
}

// One status word per evaluation. Caller consumes after stream completion
// and rejects nonzero (bit 0 nonfinite, bit 1 out-of-range route).
inline void run_step(DeviceState &d, cudaStream_t s) {
    if (!d.error || !d.hidden)
        throw std::invalid_argument("missing MAGI-2 step storage");
    unsigned grid = core::blocks(d.elements);
    core::checked(cudaMemsetAsync(d.error, 0, sizeof(unsigned), s));
    for (Bytes b = 0; b < dit::layers; ++b)
        run_block(b, d, s);
    core::check_finite<<<grid, 256, 0, s>>>(d.hidden, d.elements, d.error);
    core::checked(cudaGetLastError());
}

// dit::evaluate dispatch for adapters returning DeviceState from embed.
template <class Adapter> void stack(DeviceState &d, Adapter &adapter) {
    auto stream = adapter.stream();
    run_step(d, stream);
    unsigned status = 0;
    core::checked(cudaMemcpyAsync(&status, d.error, sizeof(status), cudaMemcpyDeviceToHost, stream));
    core::checked(cudaStreamSynchronize(stream));
    if (status)
        throw std::runtime_error("invalid MAGI-2 route or nonfinite hidden state");
}
} // namespace strix::magi2::cuda_block
