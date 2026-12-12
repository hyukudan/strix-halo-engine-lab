#pragma once
#include <hip/hip_runtime.h>
#include "strix/dist/lockstep_ep.hpp"
#include "strix/dist/lockstep_link_hip.hpp"
#include "strix/hip_generation_output.hpp"

namespace strix::dist::lockstep {
class LockstepHead {
public:
    using Greedy = std::function<void(coop::Slice, const void*, unsigned, ExecutionBufferAddress, hipStream_t)>;
    LockstepHead(LockstepLink& link, unsigned vocabulary, unsigned row_bytes, Greedy greedy);
    ~LockstepHead();
    // Optional resident plane over just the local vocab slice. The fused
    // greedy projection remains the fallback for an inadmissible screen.
    bool bind_bf16_screen(const std::uint16_t* matrix, unsigned width, float cap, hipStream_t stream);
    void enqueue(const void* hidden, unsigned rows, std::uint64_t step, std::size_t next_hint,
                 HipGreedyRowsReply* replies, hipStream_t stream);
    [[nodiscard]] unsigned divergence_traps() const;
private:
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace strix::dist::lockstep
